// SPDX-License-Identifier: Apache-2.0
// Simulator (or device, TPC_RUNNER=1) test of gdn_decode_f32_gaudi2 against a double-precision reference.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gdn_decode_gaudi2.hpp"
#include "gdn_verify_gaudi2.hpp"
#include "habana/tensor.h"
#include "tpc_test_core_api.h"

extern "C" tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(tpc_lib_api::HabanaKernelParams* params,
                                                            tpc_lib_api::HabanaKernelInstantiation* instance);

namespace
{
constexpr int D = GdnDecodeGaudi2::kDim;

template <typename T, int N>
void Describe(tpc_lib_api::Tensor* t, tpc_lib_api::TensorDataType dt, const test::Tensor<T, N>& src)
{
    t->geometry.dims = N;
    t->geometry.dataType = dt;
    for (int i = 0; i < N; i++)
        t->geometry.maxSizes[i] = t->geometry.minSizes[i] = src.Size(i);
}

int Run(int heads, int batch, int heads_per_key, bool test_sentinel = false)
{
    const int keys = heads / heads_per_key;
    const int slots = batch + 4;  // larger pool with untouched slots and sentinel at slots - 1
    const uint64_t state_sz[] = {D, D, (uint64_t)heads, (uint64_t)slots};
    const uint64_t qk_sz[] = {D, 2 * (uint64_t)keys, (uint64_t)batch};
    const uint64_t rows_sz[] = {D, (uint64_t)heads, (uint64_t)batch};
    const uint64_t head_sz[] = {(uint64_t)heads, (uint64_t)batch};
    const uint64_t key_sz[] = {(uint64_t)keys, (uint64_t)batch};
    const uint64_t slot_sz[] = {(uint64_t)batch};
    const float scale = 1.f / std::sqrt((float)D);
    test::Tensor<float, 4> state(state_sz);
    test::Tensor<float, 3> qk(qk_sz), value(rows_sz), out(rows_sz);
    test::Tensor<float, 2> decay(head_sz), beta(head_sz), kqdot(key_sz);
    test::Tensor<int32_t, 1> slot_ids(slot_sz);

    // Non-contiguous / permuted slot assignment (e.g. reversed order inside [1..slots-2]);
    // optionally set the last batch item to -1 to verify clamping to sentinel (slots - 1).
    std::vector<int> eff_slot(batch);
    std::vector<bool> touched(slots, false);
    for (int b = 0; b < batch; b++)
    {
        if (test_sentinel && b == batch - 1)
        {
            slot_ids.Data()[b] = -1;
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
    for (float* p = state.Data(); p != state.Data() + (size_t)D * D * heads * slots; ++p)
        *p = 0.1f * u(rng);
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
    Describe(&ins[0], tpc_lib_api::DATA_F32, state);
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
        printf("glue code failed\n");
        return 1;
    }
    std::vector<TensorDesc2> descs = {state.GetTensorDescriptor(), qk.GetTensorDescriptor(),
                                      value.GetTensorDescriptor(), decay.GetTensorDescriptor(),
                                      beta.GetTensorDescriptor(), kqdot.GetTensorDescriptor(),
                                      slot_ids.GetTensorDescriptor(), out.GetTensorDescriptor()};
    const std::vector<float> initial(state.Data(), state.Data() + (size_t)D * D * heads * slots);
    VPEStats stats;
    const unsigned cycles = tpc_tests::RunSimulation(in, inst, descs, stats);
    const float* result = state.Data();  // updated in place

    double max_err_s = 0, max_err_o = 0, max_ref_s = 0, max_ref_o = 0;
    for (int b = 0; b < batch; b++)
        for (int h = 0; h < heads; h++)
        {
            const float* k = k_of(b, h / heads_per_key);
            const float* q = q_of(b, h / heads_per_key);
            const double dk = decay.Data()[b * heads + h], bt = beta.Data()[b * heads + h];
            const size_t base = ((size_t)eff_slot[b] * heads + h) * D * D;  // KV-major: S[i][v] at base + i * D + v
            for (int v = 0; v < D; v++)
            {
                double sk = 0;
                for (int i = 0; i < D; i++)
                    sk += (double)initial[base + (size_t)i * D + v] * k[i];
                const double delta = (value.Data()[((size_t)b * heads + h) * D + v] - dk * sk) * bt;
                double o = 0;
                for (int i = 0; i < D; i++)
                {
                    const size_t at = base + (size_t)i * D + v;
                    const double s_new = dk * initial[at] + delta * k[i];
                    o += s_new * q[i] * scale;
                    max_err_s = std::fmax(max_err_s, std::fabs(s_new - result[at]));
                    max_ref_s = std::fmax(max_ref_s, std::fabs(s_new));
                }
                max_err_o = std::fmax(max_err_o, std::fabs(o - out.Data()[((size_t)b * heads + h) * D + v]));
                max_ref_o = std::fmax(max_ref_o, std::fabs(o));
            }
        }
    const double rel_s = max_err_s / max_ref_s, rel_o = max_err_o / max_ref_o;
    const bool ok = rel_s < 1e-5 && rel_o < 1e-4;
    // Slots outside the batch must be untouched.
    for (int sl = 0; sl < slots; sl++)
    {
        if (touched[sl])
            continue;
        for (size_t i = 0; i < (size_t)heads * D * D; i++)
            if (state.Data()[sl * heads * D * D + i] != initial[sl * heads * D * D + i])
            {
                printf("slot %d modified\n", sl);
                return 1;
            }
    }
    printf("heads=%d hpk=%d batch=%d sentinel=%d cycles=%u state rel err %.2e out rel err %.2e -> %s\n", heads,
           heads_per_key, batch, test_sentinel ? 1 : 0, cycles, rel_s, rel_o, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int RunVerify(int heads, int batch, int tokens, int heads_per_key, bool test_sentinel = false)
{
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
    test::Tensor<float, 4> state(state_sz), value(rows4_sz), out(rows4_sz);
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
    for (float* p = state.Data(); p != state.Data() + (size_t)D * D * heads * slots; ++p)
        *p = 0.1f * u(rng);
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
    Describe(&ins[0], tpc_lib_api::DATA_F32, state);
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
        printf("verify glue code failed\n");
        return 1;
    }
    std::vector<TensorDesc2> descs = {state.GetTensorDescriptor(), kq.GetTensorDescriptor(),
                                      value.GetTensorDescriptor(), decay.GetTensorDescriptor(),
                                      beta.GetTensorDescriptor(), kqdot.GetTensorDescriptor(),
                                      row_ids.GetTensorDescriptor(), out.GetTensorDescriptor()};
    const std::vector<float> initial(state.Data(), state.Data() + (size_t)D * D * heads * slots);
    VPEStats stats;
    const unsigned cycles = tpc_tests::RunSimulation(in, inst, descs, stats);
    const float* result = state.Data();

    double max_err_s = 0, max_err_o = 0, max_ref_s = 0, max_ref_o = 0;
    for (int b = 0; b < batch; b++)
        for (int h = 0; h < heads; h++)
        {
            std::vector<double> cur((size_t)D * D);
            const size_t init_base = ((size_t)eff_load[b] * heads + h) * D * D;
            for (size_t idx = 0; idx < (size_t)D * D; idx++)
                cur[idx] = initial[init_base + idx];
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
                            max_err_s = std::fmax(max_err_s, std::fabs(s_new - result[dst_base + (size_t)i * D + v]));
                            max_ref_s = std::fmax(max_ref_s, std::fabs(s_new));
                        }
                    }
                    max_err_o = std::fmax(max_err_o, std::fabs(o - out.Data()[h_idx * D + v]));
                    max_ref_o = std::fmax(max_ref_o, std::fabs(o));
                }
            }
        }
    const double rel_s = max_err_s / max_ref_s, rel_o = max_err_o / max_ref_o;
    const bool ok = rel_s < 1e-5 && rel_o < 1e-4;
    for (int sl = 0; sl < slots; sl++)
    {
        if (touched[sl])
            continue;
        for (size_t i = 0; i < (size_t)heads * D * D; i++)
            if (state.Data()[sl * heads * D * D + i] != initial[sl * heads * D * D + i])
            {
                printf("verify slot %d modified\n", sl);
                return 1;
            }
    }
    printf("verify heads=%d hpk=%d batch=%d T=%d sentinel=%d cycles=%u state rel err %.2e out rel err %.2e -> %s\n",
           heads, heads_per_key, batch, tokens, test_sentinel ? 1 : 0, cycles, rel_s, rel_o, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv)
{
    const int heads = argc > 1 ? atoi(argv[1]) : 6;
    const int batch = argc > 2 ? atoi(argv[2]) : 2;
    const int hpk = argc > 3 ? atoi(argv[3]) : ((heads % 3 == 0) ? 3 : 2);
    int rc = 0;
    rc |= Run(heads, batch, hpk, false);
    rc |= Run(heads, batch, hpk, true);
    if (argc == 1)
    {
        rc |= Run(4, 3, 2, true);  // 2:1 Qwen4 ratio with permuted slots + sentinel
        rc |= RunVerify(4, 2, 1, 2, false);
        rc |= RunVerify(4, 2, 3, 2, true);  // 2:1 Qwen4 spec verify (k=2 -> T=3) with sentinel
        rc |= RunVerify(6, 2, 3, 3, false); // 3:1 Qwen3.8 spec verify
    }
    return rc;
}
