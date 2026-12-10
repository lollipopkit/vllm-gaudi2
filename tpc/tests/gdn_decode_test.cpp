// SPDX-License-Identifier: Apache-2.0
// Simulator (or device, TPC_RUNNER=1) test of gdn_decode and gdn_verify (f32 / f16 / bf16 state pools)
// against a double-precision reference.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gdn_decode_gaudi2.hpp"
#include "gdn_verify_gaudi2.hpp"
#include "gdn_verify_replay_gaudi2.hpp"
#include "habana/tensor.h"
#include "tpc_test_core_api.h"

extern "C" tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(tpc_lib_api::HabanaKernelParams* params,
                                                            tpc_lib_api::HabanaKernelInstantiation* instance);

namespace
{
constexpr int D = GdnDecodeGaudi2::kDim;

template <typename T>
struct PoolTraits;

template <>
struct PoolTraits<float>
{
    static constexpr tpc_lib_api::TensorDataType kDt = tpc_lib_api::DATA_F32;
    static constexpr const char* kName = "f32";
    static constexpr double kStateTol = 1e-5;
    static float FromFloat(float v) { return v; }
    static double ToDouble(float v) { return (double)v; }
    static bool BitEq(float a, float b) { return a == b; }
};

template <>
struct PoolTraits<float16>
{
    static constexpr tpc_lib_api::TensorDataType kDt = tpc_lib_api::DATA_F16;
    static constexpr const char* kName = "f16";
    static constexpr double kStateTol = 1e-3;
    static float16 FromFloat(float v) { return float16(v); }
    static double ToDouble(float16 v) { return (double)float16ToFP32(v); }
    static bool BitEq(float16 a, float16 b) { return a.val == b.val; }
};

template <>
struct PoolTraits<bfloat16>
{
    static constexpr tpc_lib_api::TensorDataType kDt = tpc_lib_api::DATA_BF16;
    static constexpr const char* kName = "bf16";
    static constexpr double kStateTol = 8e-3;
    static bfloat16 FromFloat(float v) { return bfloat16(v); }
    static double ToDouble(bfloat16 v) { return (double)bf16ToFloat(v.val); }
    static bool BitEq(bfloat16 a, bfloat16 b) { return a.val == b.val; }
};

template <typename T, int N>
void Describe(tpc_lib_api::Tensor* t, tpc_lib_api::TensorDataType dt, const test::Tensor<T, N>& src)
{
    t->geometry.dims = N;
    t->geometry.dataType = dt;
    for (int i = 0; i < N; i++)
        t->geometry.maxSizes[i] = t->geometry.minSizes[i] = src.Size(i);
}

template <typename PoolT>
int Run(int heads, int batch, int heads_per_key, int sentinel_mode = 0)
{
    using Tr = PoolTraits<PoolT>;
    const int keys = heads / heads_per_key;
    const int slots = batch + 4;  // larger pool with untouched slots and sentinel at slots - 1
    const uint64_t state_sz[] = {D, D, (uint64_t)heads, (uint64_t)slots};
    const uint64_t qk_sz[] = {D, 2 * (uint64_t)keys, (uint64_t)batch};
    const uint64_t rows_sz[] = {D, (uint64_t)heads, (uint64_t)batch};
    const uint64_t head_sz[] = {(uint64_t)heads, (uint64_t)batch};
    const uint64_t key_sz[] = {(uint64_t)keys, (uint64_t)batch};
    const uint64_t slot_sz[] = {(uint64_t)batch};
    const float scale = 1.f / std::sqrt((float)D);
    test::Tensor<PoolT, 4> state(state_sz);
    test::Tensor<float, 3> qk(qk_sz), value(rows_sz), out(rows_sz);
    test::Tensor<float, 2> decay(head_sz), beta(head_sz), kqdot(key_sz);
    test::Tensor<int32_t, 1> slot_ids(slot_sz);

    // Non-contiguous / permuted slot assignment (e.g. reversed order inside [1..slots-2]);
    // sentinel_mode 1 sets the last batch item to -1, mode 2 sets it to slots + 5 (positive OOB).
    std::vector<int> eff_slot(batch);
    std::vector<bool> touched(slots, false);
    for (int b = 0; b < batch; b++)
    {
        if (sentinel_mode != 0 && b == batch - 1)
        {
            slot_ids.Data()[b] = (sentinel_mode == 1) ? -1 : (slots + 5);
            eff_slot[b] = slots - 1;
        }
        else
        {
            slot_ids.Data()[b] = 1 + (batch - 1 - b);
            eff_slot[b] = slot_ids.Data()[b];
        }
        touched[eff_slot[b]] = true;
    }

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(-1.f, 1.f), pos(0.f, 1.f);
    for (PoolT* p = state.Data(); p != state.Data() + (size_t)D * D * heads * slots; ++p)
        *p = Tr::FromFloat(0.1f * u(rng));
    for (float* p = value.Data(); p != value.Data() + (size_t)D * heads * batch; ++p)
        *p = u(rng);
    for (int i = 0; i < heads * batch; i++)
    {
        decay.Data()[i] = 0.5f + 0.5f * pos(rng);
        beta.Data()[i] = pos(rng);
    }
    // L2-normalized, unscaled q (heads 0..keys-1) and k (heads keys..2 keys-1).
    for (int b = 0; b < batch; b++)
        for (int hh = 0; hh < 2 * keys; hh++)
        {
            float* v = qk.Data() + ((size_t)b * 2 * keys + hh) * D;
            double n = 0;
            for (int i = 0; i < D; i++)
            {
                v[i] = u(rng);
                n += (double)v[i] * v[i];
            }
            for (int i = 0; i < D; i++)
                v[i] = (float)(v[i] / std::sqrt(n));
        }
    auto q_of = [&](int b, int kh) { return qk.Data() + ((size_t)b * 2 * keys + kh) * D; };
    auto k_of = [&](int b, int kh) { return qk.Data() + ((size_t)b * 2 * keys + keys + kh) * D; };
    for (int b = 0; b < batch; b++)
        for (int kh = 0; kh < keys; kh++)
        {
            float dot = 0;
            for (int i = 0; i < D; i++)
                dot += k_of(b, kh)[i] * q_of(b, kh)[i];
            kqdot.Data()[b * keys + kh] = dot;
        }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(7), outs(1);
    std::vector<tpc_lib_api::TensorAccessPattern> in_ap(7), out_ap(1);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, GdnDecodeGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 7;
    in.outputTensors = outs.data();
    in.outputTensorNr = 1;
    Describe(&ins[0], Tr::kDt, state);
    Describe(&ins[1], tpc_lib_api::DATA_F32, qk);
    Describe(&ins[2], tpc_lib_api::DATA_F32, value);
    Describe(&ins[3], tpc_lib_api::DATA_F32, decay);
    Describe(&ins[4], tpc_lib_api::DATA_F32, beta);
    Describe(&ins[5], tpc_lib_api::DATA_F32, kqdot);
    Describe(&ins[6], tpc_lib_api::DATA_I32, slot_ids);
    Describe(&outs[0], tpc_lib_api::DATA_F32, out);
    GdnDecodeGaudi2::Params params = {scale};
    in.nodeParams.nodeParams = &params;
    in.nodeParams.nodeParamsSize = sizeof(params);
    inst.inputTensorAccessPattern = in_ap.data();
    inst.outputTensorAccessPattern = out_ap.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("[%s] glue code failed\n", Tr::kName);
        return 1;
    }
    std::vector<TensorDesc2> descs = {state.GetTensorDescriptor(), qk.GetTensorDescriptor(),
                                      value.GetTensorDescriptor(), decay.GetTensorDescriptor(),
                                      beta.GetTensorDescriptor(), kqdot.GetTensorDescriptor(),
                                      slot_ids.GetTensorDescriptor(), out.GetTensorDescriptor()};
    const std::vector<PoolT> initial(state.Data(), state.Data() + (size_t)D * D * heads * slots);
    VPEStats stats;
    const unsigned cycles = tpc_tests::RunSimulation(in, inst, descs, stats);
    const PoolT* result = state.Data();  // updated in place

    double max_err_s = 0, max_err_o = 0, max_ref_s = 0, max_ref_o = 0;
    bool all_finite = true;
    for (int b = 0; b < batch; b++)
        for (int h = 0; h < heads; h++)
        {
            const float* k = k_of(b, h / heads_per_key);
            const float* q = q_of(b, h / heads_per_key);
            const double dk = decay.Data()[b * heads + h], bt = beta.Data()[b * heads + h];
            const size_t base = ((size_t)eff_slot[b] * heads + h) * D * D;  // KV-major: S[i][v] at base + i * D + v
            // When multiple batch items clamp to the same sentinel row, only check the final written state
            // if this is the last batch item mapped to that row.
            bool check_state = true;
            for (int b2 = b + 1; b2 < batch; b2++)
                if (eff_slot[b2] == eff_slot[b])
                    check_state = false;
            for (int v = 0; v < D; v++)
            {
                double sk = 0;
                for (int i = 0; i < D; i++)
                    sk += Tr::ToDouble(initial[base + (size_t)i * D + v]) * k[i];
                const double delta = (value.Data()[((size_t)b * heads + h) * D + v] - dk * sk) * bt;
                double o = 0;
                for (int i = 0; i < D; i++)
                {
                    const size_t at = base + (size_t)i * D + v;
                    const double s_new = dk * Tr::ToDouble(initial[at]) + delta * k[i];
                    o += s_new * q[i] * scale;
                    if (check_state)
                    {
                        const double got_s = Tr::ToDouble(result[at]);
                        if (!std::isfinite(got_s))
                            all_finite = false;
                        max_err_s = std::fmax(max_err_s, std::fabs(s_new - got_s));
                        max_ref_s = std::fmax(max_ref_s, std::fabs(s_new));
                    }
                }
                if (check_state)
                {
                    const double got_o = out.Data()[((size_t)b * heads + h) * D + v];
                    if (!std::isfinite(got_o))
                        all_finite = false;
                    max_err_o = std::fmax(max_err_o, std::fabs(o - got_o));
                    max_ref_o = std::fmax(max_ref_o, std::fabs(o));
                }
            }
        }
    const double rel_s = max_err_s / max_ref_s, rel_o = max_err_o / max_ref_o;
    const bool ok = all_finite && rel_s < Tr::kStateTol && rel_o < 1e-4;
    // Slots outside the batch must be untouched.
    for (int sl = 0; sl < slots; sl++)
    {
        if (touched[sl])
            continue;
        for (size_t i = 0; i < (size_t)heads * D * D; i++)
            if (!Tr::BitEq(state.Data()[(size_t)sl * heads * D * D + i], initial[(size_t)sl * heads * D * D + i]))
            {
                printf("[%s] slot %d modified\n", Tr::kName, sl);
                return 1;
            }
    }
    printf("decode[%s] heads=%d hpk=%d batch=%d sentinel=%d cycles=%u state rel err %.2e out rel err %.2e -> %s\n",
           Tr::kName, heads, heads_per_key, batch, sentinel_mode, cycles, rel_s, rel_o, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

template <typename PoolT>
int RunVerify(int heads, int batch, int tokens, int heads_per_key, bool test_sentinel = false)
{
    using Tr = PoolTraits<PoolT>;
    const int keys = heads / heads_per_key;
    const int stride = tokens + 2;
    const int slots = batch * stride + 2;  // extra untouched slots + sentinel at slots - 1
    const uint64_t state_sz[] = {D, D, (uint64_t)heads, (uint64_t)slots};
    const uint64_t kq_sz[] = {D, 2, (uint64_t)keys, (uint64_t)tokens, (uint64_t)batch};
    const uint64_t rows4_sz[] = {D, (uint64_t)heads, (uint64_t)tokens, (uint64_t)batch};
    const uint64_t head3_sz[] = {(uint64_t)heads, (uint64_t)tokens, (uint64_t)batch};
    const uint64_t key3_sz[] = {(uint64_t)keys, (uint64_t)tokens, (uint64_t)batch};
    const uint64_t row_idx_sz[] = {(uint64_t)(tokens + 1), (uint64_t)batch};
    const float scale = 1.f / std::sqrt((float)D);
    test::Tensor<PoolT, 4> state(state_sz);
    test::Tensor<float, 4> value(rows4_sz), out(rows4_sz);
    test::Tensor<float, 5> kq(kq_sz);
    test::Tensor<float, 3> decay(head3_sz), beta(head3_sz), kqdot(key3_sz);
    test::Tensor<int32_t, 2> row_ids(row_idx_sz);

    std::vector<int> eff_load(batch);
    std::vector<std::vector<int>> eff_store(batch, std::vector<int>(tokens));
    std::vector<bool> touched(slots, false);
    for (int b = 0; b < batch; b++)
    {
        if (test_sentinel && b == batch - 1)
        {
            row_ids.Data()[b * (tokens + 1) + 0] = -1;
            eff_load[b] = slots - 1;
            for (int t = 0; t < tokens; t++)
            {
                row_ids.Data()[b * (tokens + 1) + 1 + t] = -1;
                eff_store[b][t] = slots - 1;
                touched[slots - 1] = true;
            }
        }
        else
        {
            const int base = b * stride + 1;
            row_ids.Data()[b * (tokens + 1) + 0] = base;
            eff_load[b] = base;
            for (int t = 0; t < tokens; t++)
            {
                const int sr = base + 1 + t;
                row_ids.Data()[b * (tokens + 1) + 1 + t] = sr;
                eff_store[b][t] = sr;
                touched[sr] = true;
            }
        }
    }

    std::mt19937 rng(5678 + tokens);
    std::uniform_real_distribution<float> u(-1.f, 1.f), pos(0.f, 1.f);
    for (PoolT* p = state.Data(); p != state.Data() + (size_t)D * D * heads * slots; ++p)
        *p = Tr::FromFloat(0.1f * u(rng));
    for (float* p = value.Data(); p != value.Data() + (size_t)D * heads * tokens * batch; ++p)
        *p = u(rng);
    for (int i = 0; i < heads * tokens * batch; i++)
    {
        decay.Data()[i] = 0.5f + 0.5f * pos(rng);
        beta.Data()[i] = pos(rng);
    }
    auto k_of = [&](int b, int t, int kh) {
        return kq.Data() + (((((size_t)b * tokens + t) * keys + kh) * 2 + 0) * D);
    };
    auto q_of = [&](int b, int t, int kh) {
        return kq.Data() + (((((size_t)b * tokens + t) * keys + kh) * 2 + 1) * D);
    };
    for (int b = 0; b < batch; b++)
        for (int t = 0; t < tokens; t++)
            for (int kh = 0; kh < keys; kh++)
            {
                float* kv = k_of(b, t, kh);
                float* qv = q_of(b, t, kh);
                double nk = 0, nq = 0;
                for (int i = 0; i < D; i++)
                {
                    kv[i] = u(rng);
                    qv[i] = u(rng);
                    nk += (double)kv[i] * kv[i];
                    nq += (double)qv[i] * qv[i];
                }
                float dot = 0;
                for (int i = 0; i < D; i++)
                {
                    kv[i] = (float)(kv[i] / std::sqrt(nk));
                    qv[i] = (float)(qv[i] / std::sqrt(nq)) * scale;
                    dot += kv[i] * qv[i];
                }
                kqdot.Data()[((size_t)b * tokens + t) * keys + kh] = dot;
            }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(7), outs(1);
    std::vector<tpc_lib_api::TensorAccessPattern> in_ap(7), out_ap(1);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, GdnVerifyGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 7;
    in.outputTensors = outs.data();
    in.outputTensorNr = 1;
    Describe(&ins[0], Tr::kDt, state);
    Describe(&ins[1], tpc_lib_api::DATA_F32, kq);
    Describe(&ins[2], tpc_lib_api::DATA_F32, value);
    Describe(&ins[3], tpc_lib_api::DATA_F32, decay);
    Describe(&ins[4], tpc_lib_api::DATA_F32, beta);
    Describe(&ins[5], tpc_lib_api::DATA_F32, kqdot);
    Describe(&ins[6], tpc_lib_api::DATA_I32, row_ids);
    Describe(&outs[0], tpc_lib_api::DATA_F32, out);
    inst.inputTensorAccessPattern = in_ap.data();
    inst.outputTensorAccessPattern = out_ap.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("verify[%s] glue code failed\n", Tr::kName);
        return 1;
    }
    std::vector<TensorDesc2> descs = {state.GetTensorDescriptor(), kq.GetTensorDescriptor(),
                                      value.GetTensorDescriptor(), decay.GetTensorDescriptor(),
                                      beta.GetTensorDescriptor(), kqdot.GetTensorDescriptor(),
                                      row_ids.GetTensorDescriptor(), out.GetTensorDescriptor()};
    const std::vector<PoolT> initial(state.Data(), state.Data() + (size_t)D * D * heads * slots);
    VPEStats stats;
    const unsigned cycles = tpc_tests::RunSimulation(in, inst, descs, stats);
    const PoolT* result = state.Data();

    double max_err_s = 0, max_err_o = 0, max_ref_s = 0, max_ref_o = 0;
    bool all_finite = true;
    for (int b = 0; b < batch; b++)
        for (int h = 0; h < heads; h++)
        {
            std::vector<double> cur((size_t)D * D);
            const size_t init_base = ((size_t)eff_load[b] * heads + h) * D * D;
            for (size_t idx = 0; idx < (size_t)D * D; idx++)
                cur[idx] = Tr::ToDouble(initial[init_base + idx]);
            for (int t = 0; t < tokens; t++)
            {
                const float* k = k_of(b, t, h / heads_per_key);
                const float* q = q_of(b, t, h / heads_per_key);
                const size_t h_idx = ((size_t)b * tokens + t) * heads + h;
                const double dk = decay.Data()[h_idx], bt = beta.Data()[h_idx];
                const size_t dst_base = ((size_t)eff_store[b][t] * heads + h) * D * D;
                // When sentinel overwrites the same row across tokens, only check final stored state on t == tokens - 1.
                const bool check_state = !(test_sentinel && b == batch - 1 && t < tokens - 1);
                for (int v = 0; v < D; v++)
                {
                    double sk = 0;
                    for (int i = 0; i < D; i++)
                        sk += cur[(size_t)i * D + v] * k[i];
                    const double delta = (value.Data()[h_idx * D + v] - dk * sk) * bt;
                    double o = 0;
                    for (int i = 0; i < D; i++)
                    {
                        const double s_new = dk * cur[(size_t)i * D + v] + delta * k[i];
                        cur[(size_t)i * D + v] = s_new;
                        o += s_new * q[i];
                        if (check_state)
                        {
                            const double got_s = Tr::ToDouble(result[dst_base + (size_t)i * D + v]);
                            if (!std::isfinite(got_s))
                                all_finite = false;
                            max_err_s = std::fmax(max_err_s, std::fabs(s_new - got_s));
                            max_ref_s = std::fmax(max_ref_s, std::fabs(s_new));
                        }
                    }
                    const double got_o = out.Data()[h_idx * D + v];
                    if (!std::isfinite(got_o))
                        all_finite = false;
                    max_err_o = std::fmax(max_err_o, std::fabs(o - got_o));
                    max_ref_o = std::fmax(max_ref_o, std::fabs(o));
                }
            }
        }
    const double rel_s = max_err_s / max_ref_s, rel_o = max_err_o / max_ref_o;
    const bool ok = all_finite && rel_s < Tr::kStateTol && rel_o < 1e-4;
    for (int sl = 0; sl < slots; sl++)
    {
        if (touched[sl])
            continue;
        for (size_t i = 0; i < (size_t)heads * D * D; i++)
            if (!Tr::BitEq(state.Data()[(size_t)sl * heads * D * D + i], initial[(size_t)sl * heads * D * D + i]))
            {
                printf("verify[%s] slot %d modified\n", Tr::kName, sl);
                return 1;
            }
    }
    printf("verify[%s] heads=%d hpk=%d batch=%d T=%d sentinel=%d cycles=%u state rel err %.2e out rel err %.2e -> %s\n",
           Tr::kName, heads, heads_per_key, batch, tokens, test_sentinel ? 1 : 0, cycles, rel_s, rel_o,
           ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
template <typename PoolT>
int RunVerifyReplay(int heads, int batch, int tokens, int heads_per_key)
{
    using Tr = PoolTraits<PoolT>;
    const int keys = heads / heads_per_key;
    const int slots = batch + 3;  // 1 row per request + untouched slots + sentinel at slots - 1
    const uint64_t state_sz[] = {D, D, (uint64_t)heads, (uint64_t)slots};
    const uint64_t kq_sz[] = {D, 2, (uint64_t)keys, (uint64_t)tokens, (uint64_t)batch};
    const uint64_t rows4_sz[] = {D, (uint64_t)heads, (uint64_t)tokens, (uint64_t)batch};
    const uint64_t head3_sz[] = {(uint64_t)heads, (uint64_t)tokens, (uint64_t)batch};
    const uint64_t key3_sz[] = {(uint64_t)keys, (uint64_t)tokens, (uint64_t)batch};
    const uint64_t b1_sz[] = {(uint64_t)batch};
    const uint64_t rb_sz[] = {GdnVerifyReplayGaudi2::kReplayWidth, (uint64_t)tokens, (uint64_t)heads, (uint64_t)slots};
    const uint64_t dummy_sz[] = {1};
    const float scale = 1.f / std::sqrt((float)D);

    test::Tensor<PoolT, 4> state(state_sz);
    test::Tensor<float, 4> value(rows4_sz), out1(rows4_sz), out2(rows4_sz), replay_buf(rb_sz);
    test::Tensor<float, 5> kq1(kq_sz), kq2(kq_sz);
    test::Tensor<float, 4> val2(rows4_sz);
    test::Tensor<float, 3> decay1(head3_sz), beta1(head3_sz), kqdot1(key3_sz);
    test::Tensor<float, 3> decay2(head3_sz), beta2(head3_sz), kqdot2(key3_sz);
    test::Tensor<int32_t, 1> slot_ids(b1_sz), rep_n1(b1_sz), rep_n2(b1_sz), rep_n3(b1_sz);
    test::Tensor<float, 1> dummy_out(dummy_sz);

    // Assign each batch item a distinct slot (last item = -1 sentinel if batch >= 4) and distinct n_acc in 1..tokens.
    std::vector<bool> touched(slots, false);
    for (int b = 0; b < batch; b++)
    {
        if (batch >= 5 && b == batch - 1)
            slot_ids.Data()[b] = -1;
        else
        {
            slot_ids.Data()[b] = 1 + b;
            touched[1 + b] = true;
        }
        rep_n1.Data()[b] = 0;
        rep_n2.Data()[b] = (tokens > 4 && batch <= 2) ? (tokens - 1 + b) : (1 + (b % tokens));
        rep_n3.Data()[b] = (tokens > 4 && batch <= 2) ? (tokens - b) : (1 + ((b + 1) % tokens));
    }

    std::mt19937 rng(9101 + tokens);
    std::uniform_real_distribution<float> u(-1.f, 1.f), pos(0.f, 1.f);
    for (PoolT* p = state.Data(); p != state.Data() + (size_t)D * D * heads * slots; ++p)
        *p = Tr::FromFloat(0.1f * u(rng));
    auto fill_step = [&](test::Tensor<float, 5>& kq, test::Tensor<float, 4>& val,
                         test::Tensor<float, 3>& dec, test::Tensor<float, 3>& bet, test::Tensor<float, 3>& kqd) {
        for (float* p = val.Data(); p != val.Data() + (size_t)D * heads * tokens * batch; ++p)
            *p = u(rng);
        for (int i = 0; i < heads * tokens * batch; i++)
        {
            dec.Data()[i] = 0.5f + 0.5f * pos(rng);
            bet.Data()[i] = pos(rng);
        }
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < tokens; t++)
                for (int kh = 0; kh < keys; kh++)
                {
                    float* kv = kq.Data() + (((((size_t)b * tokens + t) * keys + kh) * 2 + 0) * D);
                    float* qv = kq.Data() + (((((size_t)b * tokens + t) * keys + kh) * 2 + 1) * D);
                    double nk = 0, nq = 0;
                    for (int i = 0; i < D; i++)
                    {
                        kv[i] = u(rng); qv[i] = u(rng);
                        nk += (double)kv[i] * kv[i]; nq += (double)qv[i] * qv[i];
                    }
                    float dot = 0;
                    for (int i = 0; i < D; i++)
                    {
                        kv[i] = (float)(kv[i] / std::sqrt(nk));
                        qv[i] = (float)(qv[i] / std::sqrt(nq)) * scale;
                        dot += kv[i] * qv[i];
                    }
                    kqd.Data()[((size_t)b * tokens + t) * keys + kh] = dot;
                }
    };
    fill_step(kq1, value, decay1, beta1, kqdot1);
    fill_step(kq2, val2, decay2, beta2, kqdot2);

    const std::vector<PoolT> initial(state.Data(), state.Data() + (size_t)D * D * heads * slots);
    std::vector<char> elf(1 << 20);
    auto run_vr = [&](test::Tensor<float, 5>& kq, test::Tensor<float, 4>& val, test::Tensor<float, 3>& dec,
                      test::Tensor<float, 3>& bet, test::Tensor<float, 3>& kqd, test::Tensor<int32_t, 1>& rn,
                      test::Tensor<float, 4>& out, unsigned& cycles_out) -> int {
        tpc_lib_api::HabanaKernelParams in = {};
        tpc_lib_api::HabanaKernelInstantiation inst = {};
        std::vector<tpc_lib_api::Tensor> ins(9), outs(1);
        std::vector<tpc_lib_api::TensorAccessPattern> in_ap(9), out_ap(1);
        in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
        strcpy(in.guid.name, GdnVerifyReplayGaudi2::kGuid);
        in.inputTensors = ins.data(); in.inputTensorNr = 9;
        in.outputTensors = outs.data(); in.outputTensorNr = 1;
        Describe(&ins[0], Tr::kDt, state);
        Describe(&ins[1], tpc_lib_api::DATA_F32, kq);
        Describe(&ins[2], tpc_lib_api::DATA_F32, val);
        Describe(&ins[3], tpc_lib_api::DATA_F32, dec);
        Describe(&ins[4], tpc_lib_api::DATA_F32, bet);
        Describe(&ins[5], tpc_lib_api::DATA_F32, kqd);
        Describe(&ins[6], tpc_lib_api::DATA_I32, slot_ids);
        Describe(&ins[7], tpc_lib_api::DATA_I32, rn);
        Describe(&ins[8], tpc_lib_api::DATA_F32, replay_buf);
        Describe(&outs[0], tpc_lib_api::DATA_F32, out);
        inst.inputTensorAccessPattern = in_ap.data(); inst.outputTensorAccessPattern = out_ap.data();
        inst.kernel.kernelElf = elf.data(); inst.kernel.elfSize = elf.size();
        if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
            return 1;
        std::vector<TensorDesc2> descs = {state.GetTensorDescriptor(), kq.GetTensorDescriptor(),
                                          val.GetTensorDescriptor(), dec.GetTensorDescriptor(),
                                          bet.GetTensorDescriptor(), kqd.GetTensorDescriptor(),
                                          slot_ids.GetTensorDescriptor(), rn.GetTensorDescriptor(),
                                          replay_buf.GetTensorDescriptor(), out.GetTensorDescriptor()};
        VPEStats stats;
        cycles_out = tpc_tests::RunSimulation(in, inst, descs, stats);
        return 0;
    };

    unsigned cyc1 = 0, cyc2 = 0, cyc3 = 0;
    if (run_vr(kq1, value, decay1, beta1, kqdot1, rep_n1, out1, cyc1) != 0)
        return 1;
    if (run_vr(kq2, val2, decay2, beta2, kqdot2, rep_n2, out2, cyc2) != 0)
        return 1;
    // Also test standalone gdn_replay_commit after step 2!
    {
        tpc_lib_api::HabanaKernelParams in = {};
        tpc_lib_api::HabanaKernelInstantiation inst = {};
        std::vector<tpc_lib_api::Tensor> ins(4), outs(1);
        std::vector<tpc_lib_api::TensorAccessPattern> in_ap(4), out_ap(1);
        in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
        strcpy(in.guid.name, GdnReplayCommitGaudi2::kGuid);
        in.inputTensors = ins.data(); in.inputTensorNr = 4;
        in.outputTensors = outs.data(); in.outputTensorNr = 1;
        Describe(&ins[0], Tr::kDt, state);
        Describe(&ins[1], tpc_lib_api::DATA_I32, slot_ids);
        Describe(&ins[2], tpc_lib_api::DATA_I32, rep_n3);
        Describe(&ins[3], tpc_lib_api::DATA_F32, replay_buf);
        Describe(&outs[0], tpc_lib_api::DATA_F32, dummy_out);
        inst.inputTensorAccessPattern = in_ap.data(); inst.outputTensorAccessPattern = out_ap.data();
        inst.kernel.kernelElf = elf.data(); inst.kernel.elfSize = elf.size();
        if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
            return 1;
        std::vector<TensorDesc2> descs = {state.GetTensorDescriptor(), slot_ids.GetTensorDescriptor(),
                                          rep_n3.GetTensorDescriptor(), replay_buf.GetTensorDescriptor(),
                                          dummy_out.GetTensorDescriptor()};
        VPEStats stats;
        cyc3 = tpc_tests::RunSimulation(in, inst, descs, stats);
    }

    // Double-precision reference across step 1 -> accept rep_n2 -> step 2 -> commit rep_n3
    double max_err_o = 0, max_ref_o = 0, max_err_s = 0, max_ref_s = 0;
    bool all_finite = true;
    for (int b = 0; b < batch; b++)
    {
        const int sl = slot_ids.Data()[b];
        if (sl < 0 || sl >= slots)
            continue;
        for (int h = 0; h < heads; h++)
        {
            std::vector<double> cur((size_t)D * D);
            const size_t base = ((size_t)sl * heads + h) * D * D;
            for (size_t idx = 0; idx < (size_t)D * D; idx++)
                cur[idx] = Tr::ToDouble(initial[base + idx]);
            std::vector<double> saved_after_s1((size_t)D * D);
            // Step 1
            for (int t = 0; t < tokens; t++)
            {
                const float* k = kq1.Data() + (((((size_t)b * tokens + t) * keys + h / heads_per_key) * 2 + 0) * D);
                const float* q = kq1.Data() + (((((size_t)b * tokens + t) * keys + h / heads_per_key) * 2 + 1) * D);
                const size_t h_idx = ((size_t)b * tokens + t) * heads + h;
                const double dk = decay1.Data()[h_idx], bt = beta1.Data()[h_idx];
                for (int v = 0; v < D; v++)
                {
                    double sk = 0;
                    for (int i = 0; i < D; i++) sk += cur[(size_t)i * D + v] * k[i];
                    const double delta = (value.Data()[h_idx * D + v] - dk * sk) * bt;
                    double o = 0;
                    for (int i = 0; i < D; i++)
                    {
                        cur[(size_t)i * D + v] = dk * cur[(size_t)i * D + v] + delta * k[i];
                        o += cur[(size_t)i * D + v] * q[i];
                    }
                    const double got_o = out1.Data()[h_idx * D + v];
                    if (!std::isfinite(got_o)) all_finite = false;
                    max_err_o = std::fmax(max_err_o, std::fabs(o - got_o));
                    max_ref_o = std::fmax(max_ref_o, std::fabs(o));
                }
                if (t + 1 == rep_n2.Data()[b])
                    saved_after_s1 = cur;
            }
            cur = saved_after_s1;
            // Step 2
            std::vector<double> saved_after_s2((size_t)D * D);
            for (int t = 0; t < tokens; t++)
            {
                const float* k = kq2.Data() + (((((size_t)b * tokens + t) * keys + h / heads_per_key) * 2 + 0) * D);
                const float* q = kq2.Data() + (((((size_t)b * tokens + t) * keys + h / heads_per_key) * 2 + 1) * D);
                const size_t h_idx = ((size_t)b * tokens + t) * heads + h;
                const double dk = decay2.Data()[h_idx], bt = beta2.Data()[h_idx];
                for (int v = 0; v < D; v++)
                {
                    double sk = 0;
                    for (int i = 0; i < D; i++) sk += cur[(size_t)i * D + v] * k[i];
                    const double delta = (val2.Data()[h_idx * D + v] - dk * sk) * bt;
                    double o = 0;
                    for (int i = 0; i < D; i++)
                    {
                        cur[(size_t)i * D + v] = dk * cur[(size_t)i * D + v] + delta * k[i];
                        o += cur[(size_t)i * D + v] * q[i];
                    }
                    const double got_o = out2.Data()[h_idx * D + v];
                    if (!std::isfinite(got_o)) all_finite = false;
                    max_err_o = std::fmax(max_err_o, std::fabs(o - got_o));
                    max_ref_o = std::fmax(max_ref_o, std::fabs(o));
                }
                if (t + 1 == rep_n3.Data()[b])
                    saved_after_s2 = cur;
            }
            for (size_t idx = 0; idx < (size_t)D * D; idx++)
            {
                const double got_s = Tr::ToDouble(state.Data()[base + idx]);
                if (!std::isfinite(got_s)) all_finite = false;
                max_err_s = std::fmax(max_err_s, std::fabs(saved_after_s2[idx] - got_s));
                max_ref_s = std::fmax(max_ref_s, std::fabs(saved_after_s2[idx]));
            }
        }
    }
    for (int sl = 0; sl < slots; sl++)
    {
        if (touched[sl])
            continue;
        for (size_t i = 0; i < (size_t)heads * D * D; i++)
            if (!Tr::BitEq(state.Data()[(size_t)sl * heads * D * D + i], initial[(size_t)sl * heads * D * D + i]))
            {
                printf("verify_replay[%s] untouched slot %d modified\n", Tr::kName, sl);
                return 1;
            }
    }
    const double rel_s = max_err_s / max_ref_s, rel_o = max_err_o / max_ref_o;
    // Note: in 16-bit modes, step 2 commits step 1's state into 16-bit pool before continuing, so step 2's out
    // reflects 16-bit state quantization (same bound as state tol for 16-bit, 1e-4 for f32).
    const double out_tol = (Tr::kDt == tpc_lib_api::DATA_F32) ? 1e-4 : (Tr::kStateTol * 2.0);
    const double st_tol = (Tr::kDt == tpc_lib_api::DATA_F32) ? 1e-5 : (Tr::kStateTol * 2.5);
    const bool ok = all_finite && rel_s < st_tol && rel_o < out_tol;
    printf("verify_replay[%s] heads=%d hpk=%d batch=%d T=%d cyc=(%u,%u,%u) state rel %.2e out rel %.2e -> %s\n",
           Tr::kName, heads, heads_per_key, batch, tokens, cyc1, cyc2, cyc3, rel_s, rel_o, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestInvalidPoolDtype()
{
    const uint64_t state_sz[] = {D, D, 4, 4};
    const uint64_t qk_sz[] = {D, 4, 2};
    const uint64_t rows_sz[] = {D, 4, 2};
    const uint64_t head_sz[] = {4, 2};
    const uint64_t key_sz[] = {2, 2};
    const uint64_t slot_sz[] = {2};
    test::Tensor<int32_t, 4> bad_pool(state_sz);
    test::Tensor<float, 3> qk(qk_sz), value(rows_sz), out(rows_sz);
    test::Tensor<float, 2> decay(head_sz), beta(head_sz), kqdot(key_sz);
    test::Tensor<int32_t, 1> slots(slot_sz);
    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(7), outs(1);
    std::vector<tpc_lib_api::TensorAccessPattern> in_ap(7), out_ap(1);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, GdnDecodeGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 7;
    in.outputTensors = outs.data();
    in.outputTensorNr = 1;
    Describe(&ins[0], tpc_lib_api::DATA_I32, bad_pool);
    Describe(&ins[1], tpc_lib_api::DATA_F32, qk);
    Describe(&ins[2], tpc_lib_api::DATA_F32, value);
    Describe(&ins[3], tpc_lib_api::DATA_F32, decay);
    Describe(&ins[4], tpc_lib_api::DATA_F32, beta);
    Describe(&ins[5], tpc_lib_api::DATA_F32, kqdot);
    Describe(&ins[6], tpc_lib_api::DATA_I32, slots);
    Describe(&outs[0], tpc_lib_api::DATA_F32, out);
    GdnDecodeGaudi2::Params params = {1.0f};
    in.nodeParams.nodeParams = &params;
    in.nodeParams.nodeParamsSize = sizeof(params);
    inst.inputTensorAccessPattern = in_ap.data();
    inst.outputTensorAccessPattern = out_ap.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    const auto rc = InstantiateTpcKernel(&in, &inst);
    const bool ok = (rc == tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE);
    printf("invalid_pool_dtype rc=%d -> %s\n", (int)rc, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestFp16Saturation()
{
    const uint64_t state_sz[] = {D, D, 2, 2};
    const uint64_t qk_sz[] = {D, 2, 1};
    const uint64_t rows_sz[] = {D, 2, 1};
    const uint64_t head_sz[] = {2, 1};
    const uint64_t key_sz[] = {1, 1};
    const uint64_t slot_sz[] = {1};
    test::Tensor<float16, 4> state(state_sz);
    test::Tensor<float, 3> qk(qk_sz), value(rows_sz), out(rows_sz);
    test::Tensor<float, 2> decay(head_sz), beta(head_sz), kqdot(key_sz);
    test::Tensor<int32_t, 1> slots(slot_sz);
    slots.Data()[0] = 0;
    for (size_t i = 0; i < (size_t)D * D * 2 * 2; i++)
        state.Data()[i] = float16(0.0f);
    for (int i = 0; i < D; i++)
    {
        qk.Data()[i] = (i == 0) ? 1.0f : 0.0f;          // q
        qk.Data()[D + i] = (i == 0) ? 1.0f : 0.0f;      // k
    }
    for (int i = 0; i < 2 * D; i++)
        value.Data()[i] = (i & 1) ? -100000.0f : 100000.0f;  // exceeds FP16 max 65504
    for (int i = 0; i < 2; i++)
    {
        decay.Data()[i] = 1.0f;
        beta.Data()[i] = 1.0f;
    }
    kqdot.Data()[0] = 1.0f;
    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(7), outs(1);
    std::vector<tpc_lib_api::TensorAccessPattern> in_ap(7), out_ap(1);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, GdnDecodeGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 7;
    in.outputTensors = outs.data();
    in.outputTensorNr = 1;
    Describe(&ins[0], tpc_lib_api::DATA_F16, state);
    Describe(&ins[1], tpc_lib_api::DATA_F32, qk);
    Describe(&ins[2], tpc_lib_api::DATA_F32, value);
    Describe(&ins[3], tpc_lib_api::DATA_F32, decay);
    Describe(&ins[4], tpc_lib_api::DATA_F32, beta);
    Describe(&ins[5], tpc_lib_api::DATA_F32, kqdot);
    Describe(&ins[6], tpc_lib_api::DATA_I32, slots);
    Describe(&outs[0], tpc_lib_api::DATA_F32, out);
    GdnDecodeGaudi2::Params params = {1.0f};
    in.nodeParams.nodeParams = &params;
    in.nodeParams.nodeParamsSize = sizeof(params);
    inst.inputTensorAccessPattern = in_ap.data();
    inst.outputTensorAccessPattern = out_ap.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
        return 1;
    std::vector<TensorDesc2> descs = {state.GetTensorDescriptor(), qk.GetTensorDescriptor(),
                                      value.GetTensorDescriptor(), decay.GetTensorDescriptor(),
                                      beta.GetTensorDescriptor(), kqdot.GetTensorDescriptor(),
                                      slots.GetTensorDescriptor(), out.GetTensorDescriptor()};
    VPEStats stats;
    tpc_tests::RunSimulation(in, inst, descs, stats);
    bool ok = true;
    for (int v = 0; v < D; v++)
    {
        const float got = float16ToFP32(state.Data()[v]);
        const float want = (v & 1) ? -65504.0f : 65504.0f;
        if (!std::isfinite(got) || got != want)
            ok = false;
    }
    printf("fp16_saturation (SW_CLIP_FP) -> %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestReplayEdgeCases()
{
    // 1. Verify tokens > kMaxReplay (9) is rejected by GdnVerifyReplayGaudi2 glue.
    {
        const uint64_t state_sz[] = {D, D, 2, 2};
        const uint64_t kq_sz[] = {D, 2, 1, 9, 1};
        const uint64_t val_sz[] = {D, 2, 9, 1};
        const uint64_t hd_sz[] = {2, 9, 1};
        const uint64_t kd_sz[] = {1, 9, 1};
        const uint64_t b_sz[] = {1};
        const uint64_t rb_sz[] = {320, 9, 2, 2};
        test::Tensor<float, 4> pool(state_sz), val(val_sz), out(val_sz), rbuf(rb_sz);
        test::Tensor<float, 5> kq(kq_sz);
        test::Tensor<float, 3> dec(hd_sz), bet(hd_sz), kqd(kd_sz);
        test::Tensor<int32_t, 1> sl(b_sz), rn(b_sz);
        tpc_lib_api::HabanaKernelParams in = {};
        tpc_lib_api::HabanaKernelInstantiation inst = {};
        std::vector<tpc_lib_api::Tensor> ins(9), outs(1);
        std::vector<tpc_lib_api::TensorAccessPattern> in_ap(9), out_ap(1);
        std::vector<char> elf(1 << 20);
        in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
        strcpy(in.guid.name, GdnVerifyReplayGaudi2::kGuid);
        in.inputTensors = ins.data();
        in.inputTensorNr = 9;
        in.outputTensors = outs.data();
        in.outputTensorNr = 1;
        Describe(&ins[0], tpc_lib_api::DATA_F32, pool);
        Describe(&ins[1], tpc_lib_api::DATA_F32, kq);
        Describe(&ins[2], tpc_lib_api::DATA_F32, val);
        Describe(&ins[3], tpc_lib_api::DATA_F32, dec);
        Describe(&ins[4], tpc_lib_api::DATA_F32, bet);
        Describe(&ins[5], tpc_lib_api::DATA_F32, kqd);
        Describe(&ins[6], tpc_lib_api::DATA_I32, sl);
        Describe(&ins[7], tpc_lib_api::DATA_I32, rn);
        Describe(&ins[8], tpc_lib_api::DATA_F32, rbuf);
        Describe(&outs[0], tpc_lib_api::DATA_F32, out);
        inst.inputTensorAccessPattern = in_ap.data();
        inst.outputTensorAccessPattern = out_ap.data();
        inst.kernel.kernelElf = elf.data();
        inst.kernel.elfSize = elf.size();
        const auto rc = InstantiateTpcKernel(&in, &inst);
        if (rc != tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE)
        {
            printf("replay_max_tokens_reject rc=%d -> FAIL\n", (int)rc);
            return 1;
        }
    }
    // 2. FP16 ReplaySSM SW_CLIP_FP saturation + gdn_replay_commit n_rep==0 no-op.
    const uint64_t state_sz[] = {D, D, 2, 2};
    const uint64_t kq_sz[] = {D, 2, 1, 1, 1};
    const uint64_t val_sz[] = {D, 2, 1, 1};
    const uint64_t hd_sz[] = {2, 1, 1};
    const uint64_t kd_sz[] = {1, 1, 1};
    const uint64_t b_sz[] = {1};
    const uint64_t rb_sz[] = {320, 2, 2, 2};
    const uint64_t d_sz[] = {1};
    test::Tensor<float16, 4> pool(state_sz);
    test::Tensor<float, 5> kq(kq_sz);
    test::Tensor<float, 4> val(val_sz), out(val_sz), rbuf(rb_sz);
    test::Tensor<float, 3> dec(hd_sz), bet(hd_sz), kqd(kd_sz);
    test::Tensor<float, 1> dummy(d_sz);
    test::Tensor<int32_t, 1> sl(b_sz), rn(b_sz);
    sl.Data()[0] = 0;
    rn.Data()[0] = 0;
    for (size_t i = 0; i < (size_t)D * D * 2 * 2; i++) pool.Data()[i] = float16(0.25f);
    for (size_t i = 0; i < (size_t)320 * 2 * 2 * 2; i++) rbuf.Data()[i] = 0.0f;
    for (int i = 0; i < D; i++) { kq.Data()[i] = (i == 0) ? 1.0f : 0.0f; kq.Data()[D + i] = (i == 0) ? 1.0f : 0.0f; }
    for (int i = 0; i < 2 * D; i++) val.Data()[i] = (i & 1) ? -100000.0f : 100000.0f;
    for (int i = 0; i < 2; i++) { dec.Data()[i] = 1.0f; bet.Data()[i] = 1.0f; }
    kqd.Data()[0] = 1.0f;
    std::vector<char> elf(1 << 20);
    auto run_commit = [&](int n_val) -> int {
        rn.Data()[0] = n_val;
        tpc_lib_api::HabanaKernelParams in = {};
        tpc_lib_api::HabanaKernelInstantiation inst = {};
        std::vector<tpc_lib_api::Tensor> ins(4), outs(1);
        std::vector<tpc_lib_api::TensorAccessPattern> in_ap(4), out_ap(1);
        in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
        strcpy(in.guid.name, GdnReplayCommitGaudi2::kGuid);
        in.inputTensors = ins.data(); in.inputTensorNr = 4;
        in.outputTensors = outs.data(); in.outputTensorNr = 1;
        Describe(&ins[0], tpc_lib_api::DATA_F16, pool);
        Describe(&ins[1], tpc_lib_api::DATA_I32, sl);
        Describe(&ins[2], tpc_lib_api::DATA_I32, rn);
        Describe(&ins[3], tpc_lib_api::DATA_F32, rbuf);
        Describe(&outs[0], tpc_lib_api::DATA_F32, dummy);
        inst.inputTensorAccessPattern = in_ap.data();
        inst.outputTensorAccessPattern = out_ap.data();
        inst.kernel.kernelElf = elf.data(); inst.kernel.elfSize = elf.size();
        if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS) return 1;
        std::vector<TensorDesc2> descs = {pool.GetTensorDescriptor(), sl.GetTensorDescriptor(),
                                          rn.GetTensorDescriptor(), rbuf.GetTensorDescriptor(),
                                          dummy.GetTensorDescriptor()};
        VPEStats stats;
        tpc_tests::RunSimulation(in, inst, descs, stats);
        return 0;
    };
    // n_rep == 0 commit must be a bit-exact no-op and emit 0.0f in dummy.
    if (run_commit(0) != 0 || dummy.Data()[0] != 0.0f) return 1;
    for (size_t i = 0; i < (size_t)D * D * 2; i++)
        if (float16ToFP32(pool.Data()[i]) != 0.25f) return 1;
    // Run verify_replay (T=1, n_rep=0) to record ±100000 delta into rbuf, then commit (n_rep=1) -> ±65504!
    {
        tpc_lib_api::HabanaKernelParams in = {};
        tpc_lib_api::HabanaKernelInstantiation inst = {};
        std::vector<tpc_lib_api::Tensor> ins(9), outs(1);
        std::vector<tpc_lib_api::TensorAccessPattern> in_ap(9), out_ap(1);
        in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
        strcpy(in.guid.name, GdnVerifyReplayGaudi2::kGuid);
        in.inputTensors = ins.data(); in.inputTensorNr = 9;
        in.outputTensors = outs.data(); in.outputTensorNr = 1;
        Describe(&ins[0], tpc_lib_api::DATA_F16, pool);
        Describe(&ins[1], tpc_lib_api::DATA_F32, kq);
        Describe(&ins[2], tpc_lib_api::DATA_F32, val);
        Describe(&ins[3], tpc_lib_api::DATA_F32, dec);
        Describe(&ins[4], tpc_lib_api::DATA_F32, bet);
        Describe(&ins[5], tpc_lib_api::DATA_F32, kqd);
        Describe(&ins[6], tpc_lib_api::DATA_I32, sl);
        Describe(&ins[7], tpc_lib_api::DATA_I32, rn);
        Describe(&ins[8], tpc_lib_api::DATA_F32, rbuf);
        Describe(&outs[0], tpc_lib_api::DATA_F32, out);
        inst.inputTensorAccessPattern = in_ap.data();
        inst.outputTensorAccessPattern = out_ap.data();
        inst.kernel.kernelElf = elf.data(); inst.kernel.elfSize = elf.size();
        if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS) return 1;
        std::vector<TensorDesc2> descs = {pool.GetTensorDescriptor(), kq.GetTensorDescriptor(),
                                          val.GetTensorDescriptor(), dec.GetTensorDescriptor(),
                                          bet.GetTensorDescriptor(), kqd.GetTensorDescriptor(),
                                          sl.GetTensorDescriptor(), rn.GetTensorDescriptor(),
                                          rbuf.GetTensorDescriptor(), out.GetTensorDescriptor()};
        VPEStats stats;
        tpc_tests::RunSimulation(in, inst, descs, stats);
    }
    if (run_commit(1) != 0) return 1;
    bool ok = true;
    for (int v = 0; v < D; v++)
    {
        const float got = float16ToFP32(pool.Data()[v]);
        const float want = (v & 1) ? -65504.0f : 65504.0f;
        if (!std::isfinite(got) || got != want) ok = false;
    }
    printf("replay_edge_cases (T>8 reject, commit n=0 noop, f16 SW_CLIP_FP) -> %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv)
{
    const int heads = argc > 1 ? atoi(argv[1]) : 6;
    const int batch = argc > 2 ? atoi(argv[2]) : 2;
    const int hpk = argc > 3 ? atoi(argv[3]) : ((heads % 3 == 0) ? 3 : 2);
    int rc = 0;
    rc |= Run<float>(heads, batch, hpk, 0);
    rc |= Run<float16>(heads, batch, hpk, 0);
    rc |= Run<bfloat16>(heads, batch, hpk, 0);
    rc |= Run<float>(heads, batch, hpk, 1);
    rc |= Run<float16>(heads, batch, hpk, 1);
    rc |= Run<bfloat16>(heads, batch, hpk, 1);
    if (argc == 1)
    {
        rc |= Run<float>(4, 3, 2, 2);     // 2:1 Qwen4 ratio with permuted slots + positive OOB sentinel
        rc |= Run<float16>(4, 3, 2, 2);
        rc |= Run<bfloat16>(4, 3, 2, 2);
        rc |= Run<float16>(2, 2, 1, 0);   // 1:1 heads_per_key == 1
        rc |= RunVerify<float>(4, 2, 1, 2, false);
        rc |= RunVerify<float16>(4, 2, 1, 2, false);
        rc |= RunVerify<bfloat16>(4, 2, 1, 2, false);
        rc |= RunVerify<float>(4, 2, 3, 2, true);  // 2:1 Qwen4 spec verify (k=2 -> T=3) with sentinel
        rc |= RunVerify<float16>(4, 2, 3, 2, true);
        rc |= RunVerify<bfloat16>(4, 2, 3, 2, true);
        rc |= RunVerify<float>(6, 2, 3, 3, false); // 3:1 Qwen3.8 spec verify
        rc |= RunVerify<float16>(6, 2, 3, 3, false);
        rc |= RunVerify<bfloat16>(6, 2, 3, 3, false);
        rc |= RunVerifyReplay<float>(4, 5, 4, 2);     // Qwen4 k=3 (T=4), tests n_acc = 1,2,3,4 + sentinel!
        rc |= RunVerifyReplay<float16>(4, 5, 4, 2);
        rc |= RunVerifyReplay<bfloat16>(4, 5, 4, 2);
        rc |= RunVerifyReplay<float>(4, 2, 1, 2);     // T=1 edge case
        rc |= RunVerifyReplay<float>(6, 2, 6, 3);     // hpk=3 + n_acc=5..6 generic replay loop
        rc |= RunVerifyReplay<float16>(6, 2, 6, 3);
        rc |= TestInvalidPoolDtype();
        rc |= TestFp16Saturation();
        rc |= TestReplayEdgeCases();
    }
    return rc;
}
