// SPDX-License-Identifier: Apache-2.0
// Double-precision simulator tests for Gaudi2 FP8, Qwen3.8 GDN, and LFM3 ShortConv TPC kernels.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "gaudi2_fp8_ops_gaudi2.hpp"
#include "habana/tensor.h"
#include "tpc_test_core_api.h"

extern "C" tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(tpc_lib_api::HabanaKernelParams* params,
                                                            tpc_lib_api::HabanaKernelInstantiation* instance);

namespace
{
template <class T, int N>
void Describe(tpc_lib_api::Tensor* t, tpc_lib_api::TensorDataType dt, const test::Tensor<T, N>& src)
{
    t->geometry.dims = N;
    t->geometry.dataType = dt;
    for (int i = 0; i < N; i++)
        t->geometry.maxSizes[i] = t->geometry.minSizes[i] = src.Size(i);
}

// Exact IEEE-754 round-half-to-nearest-even (RHNE) FP32 -> BF16 (matches Gaudi2 v_convert_f32_to_bf16_b).
uint16_t FloatToBf16Rhne(float x)
{
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

// Gaudi2 FP8 E4M3 (F8_143: bias=7, max finite=240).
double F8ToF64(uint8_t b)
{
    const int sg = (b >> 7) & 1;
    const int ex = (b >> 3) & 0xF;
    const int mn = b & 0x7;
    if (ex == 0 && mn == 0)
        return 0.0;
    const double v = (ex == 0) ? (mn / 8.0) * std::ldexp(1.0, -6) : (1.0 + mn / 8.0) * std::ldexp(1.0, ex - 7);
    return sg ? -v : v;
}

double RefSigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double RefSilu(double x) { return x * RefSigmoid(x); }
double RefSoftplus(double x)
{
    if (x > 20.0)
        return x;
    if (x < -20.0)
        return std::exp(x);
    return std::log1p(std::exp(x));
}

int TestAddRmsNormF8(int D, int M, bool wF32, bool outBf16, bool zeroRow0 = false)
{
    const float eps = 1e-6f;
    const float fp8Max = 240.0f;
    std::mt19937 rng(1000 + D + M * 7 + (wF32 ? 13 : 0) + (outBf16 ? 29 : 0) + (zeroRow0 ? 53 : 0));
    std::normal_distribution<float> nd(0.0f, 1.2f);

    const uint64_t matSz[] = {(uint64_t)D, (uint64_t)M};
    const uint64_t wSz[] = {(uint64_t)D};
    const uint64_t scSz[] = {1, (uint64_t)M};

    test::Tensor<uint16_t, 2> x(matSz), res(matSz), outRes(matSz), outBf(matSz);
    test::Tensor<float, 1> wf(wSz);
    test::Tensor<uint16_t, 1> wb(wSz);
    test::Tensor<uint8_t, 2> outF8(matSz);
    test::Tensor<float, 2> outSc(scSz);

    for (int m = 0; m < M; m++)
    {
        for (int d = 0; d < D; d++)
        {
            const float xv = (zeroRow0 && m == 0) ? 0.0f : nd(rng);
            const float rv = (zeroRow0 && m == 0) ? 0.0f : nd(rng);
            x.Data()[m * D + d] = floatToBf16(xv);
            res.Data()[m * D + d] = floatToBf16(rv);
        }
    }
    for (int d = 0; d < D; d++)
    {
        const float wv = 1.0f + 0.3f * nd(rng);
        wf.Data()[d] = wv;
        wb.Data()[d] = floatToBf16(wv);
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    const int nOut = outBf16 ? 4 : 3;
    std::vector<tpc_lib_api::Tensor> ins(3), outs(nOut);
    std::vector<tpc_lib_api::TensorAccessPattern> inAp(3), outAp(nOut);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, Gaudi2AddRmsNormF8Gaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 3;
    in.outputTensors = outs.data();
    in.outputTensorNr = nOut;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, x);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, res);
    if (wF32)
        Describe(&ins[2], tpc_lib_api::DATA_F32, wf);
    else
        Describe(&ins[2], tpc_lib_api::DATA_BF16, wb);
    Describe(&outs[0], tpc_lib_api::DATA_F8_143, outF8);
    Describe(&outs[1], tpc_lib_api::DATA_F32, outSc);
    Describe(&outs[2], tpc_lib_api::DATA_BF16, outRes);
    if (outBf16)
        Describe(&outs[3], tpc_lib_api::DATA_BF16, outBf);

    Gaudi2AddRmsNormF8Gaudi2::Params p = {eps, fp8Max};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = inAp.data();
    inst.outputTensorAccessPattern = outAp.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("add_rms_norm_f8 instantiate failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {x.GetTensorDescriptor(), res.GetTensorDescriptor(),
                                      wF32 ? wf.GetTensorDescriptor() : wb.GetTensorDescriptor(),
                                      outF8.GetTensorDescriptor(), outSc.GetTensorDescriptor(),
                                      outRes.GetTensorDescriptor()};
    if (outBf16)
        descs.push_back(outBf.GetTensorDescriptor());
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    double errRes = 0, refRes = 0, errBf = 0, errF8 = 0, refY = 0, errSc = 0;
    for (int m = 0; m < M; m++)
    {
        std::vector<double> sum(D), y(D);
        double msq = 0;
        for (int d = 0; d < D; d++)
        {
            sum[d] = bf16ToFloat(res.Data()[m * D + d]) + bf16ToFloat(x.Data()[m * D + d]);
            errRes = std::max(errRes, std::fabs(bf16ToFloat(outRes.Data()[m * D + d]) - sum[d]));
            refRes = std::max(refRes, std::fabs(sum[d]));
            msq += sum[d] * sum[d];
        }
        const double rstd = 1.0 / std::sqrt(msq / D + eps);
        double amax = 0;
        for (int d = 0; d < D; d++)
        {
            const double wv = wF32 ? (double)wf.Data()[d] : (double)bf16ToFloat(wb.Data()[d]);
            y[d] = bf16ToFloat(floatToBf16((float)(sum[d] * rstd * wv)));
            amax = std::max(amax, std::fabs(y[d]));
            refY = std::max(refY, std::fabs(y[d]));
            if (outBf16)
                errBf = std::max(errBf, std::fabs(bf16ToFloat(outBf.Data()[m * D + d]) - y[d]));
        }
        const double refSc = (amax + 1e-8) / fp8Max;
        const double gotSc = outSc.Data()[m];
        if (!std::isfinite(gotSc) || gotSc <= 0.0)
        {
            printf("add_rms_norm_f8 non-positive/non-finite scale: %g\n", gotSc);
            return 1;
        }
        errSc = std::max(errSc, std::fabs(gotSc - refSc) / refSc);
        for (int d = 0; d < D; d++)
        {
            const double gotF8 = F8ToF64(outF8.Data()[m * D + d]) * gotSc;
            errF8 = std::max(errF8, std::fabs(gotF8 - y[d]));
        }
    }
    const double rRes = errRes / std::max(refRes, 1e-12);
    const double rBf = errBf / std::max(refY, 1e-12);
    const double rF8 = errF8 / std::max(refY, 1e-12);
    const bool ok = rRes < 0.005 && (!outBf16 || rBf < 0.01) && rF8 < 0.07 && errSc < 1e-2;
    printf("add_rms_norm_f8(D=%d,M=%d,wF32=%d,bf16=%d,z0=%d) | cyc=%u | res=%.5f bf=%.5f f8=%.4f sc=%.2e -> %s\n",
           D, M, (int)wF32, (int)outBf16, (int)zeroRow0, cyc, rRes, rBf, rF8, errSc, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestSandwichRmsNormF8(int D, int M)
{
    const float eps = 1e-6f;
    const float fp8Max = 240.0f;
    std::mt19937 rng(1500 + D + M * 17);
    std::normal_distribution<float> nd(0.0f, 1.2f);

    const uint64_t matSz[] = {(uint64_t)D, (uint64_t)M};
    const uint64_t wSz[] = {(uint64_t)D};
    const uint64_t scSz[] = {1, (uint64_t)M};

    test::Tensor<uint16_t, 2> x(matSz), res(matSz), outRes(matSz);
    test::Tensor<uint16_t, 1> pw(wSz), nw(wSz);
    test::Tensor<uint8_t, 2> outF8(matSz);
    test::Tensor<float, 2> outSc(scSz);

    for (size_t i = 0; i < (size_t)D * M; i++)
    {
        x.Data()[i] = floatToBf16(nd(rng));
        res.Data()[i] = floatToBf16(nd(rng));
    }
    for (int d = 0; d < D; d++)
    {
        pw.Data()[d] = floatToBf16(1.0f + 0.3f * nd(rng));
        nw.Data()[d] = floatToBf16(1.0f + 0.3f * nd(rng));
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(4), outs(3);
    std::vector<tpc_lib_api::TensorAccessPattern> inAp(4), outAp(3);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, Gaudi2SandwichRmsNormF8Gaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 4;
    in.outputTensors = outs.data();
    in.outputTensorNr = 3;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, x);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, res);
    Describe(&ins[2], tpc_lib_api::DATA_BF16, pw);
    Describe(&ins[3], tpc_lib_api::DATA_BF16, nw);
    Describe(&outs[0], tpc_lib_api::DATA_F8_143, outF8);
    Describe(&outs[1], tpc_lib_api::DATA_F32, outSc);
    Describe(&outs[2], tpc_lib_api::DATA_BF16, outRes);

    Gaudi2SandwichRmsNormF8Gaudi2::Params p = {eps, fp8Max};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = inAp.data();
    inst.outputTensorAccessPattern = outAp.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("sandwich_rms_norm_f8 instantiate failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {x.GetTensorDescriptor(), res.GetTensorDescriptor(), pw.GetTensorDescriptor(),
                                      nw.GetTensorDescriptor(), outF8.GetTensorDescriptor(),
                                      outSc.GetTensorDescriptor(), outRes.GetTensorDescriptor()};
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    double errRes = 0, refRes = 0, errF8 = 0, refY = 0, errSc = 0;
    for (int m = 0; m < M; m++)
    {
        std::vector<double> rnew(D), y(D);
        double msq1 = 0;
        for (int d = 0; d < D; d++)
        {
            const double xv = bf16ToFloat(x.Data()[m * D + d]);
            msq1 += xv * xv;
        }
        const double rstd1 = 1.0 / std::sqrt(msq1 / D + eps);
        double msq2 = 0;
        for (int d = 0; d < D; d++)
        {
            const double xp = bf16ToFloat(FloatToBf16Rhne((float)(bf16ToFloat(x.Data()[m * D + d]) * rstd1 *
                                                                  bf16ToFloat(pw.Data()[d]))));
            rnew[d] = bf16ToFloat(FloatToBf16Rhne((float)(bf16ToFloat(res.Data()[m * D + d]) + xp)));
            errRes = std::max(errRes, std::fabs(bf16ToFloat(outRes.Data()[m * D + d]) - rnew[d]));
            refRes = std::max(refRes, std::fabs(rnew[d]));
            msq2 += rnew[d] * rnew[d];
        }
        const double rstd2 = 1.0 / std::sqrt(msq2 / D + eps);
        double amax = 0;
        for (int d = 0; d < D; d++)
        {
            y[d] = bf16ToFloat(FloatToBf16Rhne((float)(rnew[d] * rstd2 * bf16ToFloat(nw.Data()[d]))));
            amax = std::max(amax, std::fabs(y[d]));
            refY = std::max(refY, std::fabs(y[d]));
        }
        const double refSc = (amax + 1e-8) / fp8Max;
        const double gotSc = outSc.Data()[m];
        errSc = std::max(errSc, std::fabs(gotSc - refSc) / refSc);
        for (int d = 0; d < D; d++)
            errF8 = std::max(errF8, std::fabs(F8ToF64(outF8.Data()[m * D + d]) * gotSc - y[d]));
    }
    const double rRes = errRes / std::max(refRes, 1e-12);
    const double rF8 = errF8 / std::max(refY, 1e-12);
    const bool ok = rRes < 0.005 && rF8 < 0.07 && errSc < 1e-2;
    printf("sandwich_rms_norm_f8(D=%d,M=%d) | cyc=%u | res=%.5f f8=%.4f sc=%.2e -> %s\n", D, M, cyc, rRes, rF8, errSc,
           ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestSiluMulF8(int N, int M)
{
    const float fp8Max = 240.0f;
    std::mt19937 rng(2000 + N + M * 11);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    const uint64_t guSz[] = {(uint64_t)(2 * N), (uint64_t)M};
    const uint64_t outSz[] = {(uint64_t)N, (uint64_t)M};
    const uint64_t scSz[] = {1, (uint64_t)M};

    test::Tensor<uint16_t, 2> gu(guSz);
    test::Tensor<uint8_t, 2> outF8(outSz);
    test::Tensor<float, 2> outSc(scSz);

    for (int m = 0; m < M; m++)
    {
        for (int i = 0; i < 2 * N; i++)
            gu.Data()[m * 2 * N + i] = floatToBf16(nd(rng));
        // Inject extreme gate values to exercise exp clamping in silu_zero_lut.
        gu.Data()[m * 2 * N + 0] = floatToBf16(-35.0f);
        gu.Data()[m * 2 * N + 1] = floatToBf16(35.0f);
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(1), outs(2);
    std::vector<tpc_lib_api::TensorAccessPattern> inAp(1), outAp(2);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, Gaudi2SiluMulF8Gaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 1;
    in.outputTensors = outs.data();
    in.outputTensorNr = 2;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, gu);
    Describe(&outs[0], tpc_lib_api::DATA_F8_143, outF8);
    Describe(&outs[1], tpc_lib_api::DATA_F32, outSc);

    Gaudi2SiluMulF8Gaudi2::Params p = {fp8Max};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = inAp.data();
    inst.outputTensorAccessPattern = outAp.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("silu_mul_f8 instantiate failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {gu.GetTensorDescriptor(), outF8.GetTensorDescriptor(),
                                      outSc.GetTensorDescriptor()};
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    double errF8 = 0, refY = 0, errSc = 0;
    for (int m = 0; m < M; m++)
    {
        std::vector<double> y(N);
        double amax = 0;
        for (int n = 0; n < N; n++)
        {
            const double g = bf16ToFloat(gu.Data()[m * 2 * N + n]);
            const double u = bf16ToFloat(gu.Data()[m * 2 * N + N + n]);
            y[n] = bf16ToFloat(floatToBf16((float)(RefSilu(g) * u)));
            amax = std::max(amax, std::fabs(y[n]));
            refY = std::max(refY, std::fabs(y[n]));
        }
        const double refSc = (amax + 1e-8) / fp8Max;
        const double gotSc = outSc.Data()[m];
        errSc = std::max(errSc, std::fabs(gotSc - refSc) / refSc);
        for (int n = 0; n < N; n++)
        {
            const double gotF8 = F8ToF64(outF8.Data()[m * N + n]) * gotSc;
            errF8 = std::max(errF8, std::fabs(gotF8 - y[n]));
        }
    }
    const double rF8 = errF8 / std::max(refY, 1e-12);
    const bool ok = rF8 < 0.07 && errSc < 1e-2;
    printf("silu_mul_f8(N=%d,M=%d) | cyc=%u | f8=%.4f sc=%.2e -> %s\n", N, M, cyc, rF8, errSc, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestGdnPrepDecode(int H, int HV, int B, int hasBias, int convColOffset, int rowOffset, bool testSentinel = false)
{
    const int D = 128;
    const int W = (2 * H + HV) * D;
    const int cacheLen = convColOffset + 3;
    const int slots = rowOffset + B + 3;
    std::mt19937 rng(3000 + H * 3 + HV * 5 + B * 7 + hasBias * 13 + convColOffset * 17);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const uint64_t qkvSz[] = {(uint64_t)W, (uint64_t)B};
    const uint64_t abSz[] = {(uint64_t)HV, (uint64_t)B};
    const uint64_t hv1Sz[] = {(uint64_t)HV};
    const uint64_t csSz[] = {(uint64_t)W, (uint64_t)cacheLen, (uint64_t)slots};
    const uint64_t tapsSz[] = {(uint64_t)W, 4};
    const uint64_t biasSz[] = {(uint64_t)W};
    const uint64_t slotIdxSz[] = {(uint64_t)B};
    const uint64_t qkOutSz[] = {(uint64_t)D, (uint64_t)(2 * H), (uint64_t)B};
    const uint64_t vOutSz[] = {(uint64_t)D, (uint64_t)HV, (uint64_t)B};
    const uint64_t kqdSz[] = {(uint64_t)H, (uint64_t)B};

    test::Tensor<uint16_t, 2> qkv(qkvSz), aIn(abSz), bIn(abSz);
    test::Tensor<float, 1> negExpA(hv1Sz), dtBias(hv1Sz), convBias(biasSz);
    test::Tensor<uint16_t, 3> convState(csSz);
    test::Tensor<int32_t, 1> slotIds(slotIdxSz);
    test::Tensor<float, 2> convTaps(tapsSz), decayOut(abSz), betaOut(abSz), kqdotOut(kqdSz);
    test::Tensor<float, 3> qkOut(qkOutSz), vOut(vOutSz);

    std::vector<int> effSlot(B);
    std::vector<int> slotOwner(slots, -1);
    for (int b = 0; b < B; b++)
    {
        if (testSentinel && b == B - 1)
        {
            slotIds.Data()[b] = -1;
            effSlot[b] = slots - 1;
        }
        else
        {
            slotIds.Data()[b] = rowOffset + (B - 1 - b);  // permuted order
            effSlot[b] = slotIds.Data()[b];
        }
        slotOwner[effSlot[b]] = b;
    }

    for (size_t i = 0; i < (size_t)W * B; i++) qkv.Data()[i] = floatToBf16(nd(rng));
    for (int b = 0; b < B; b++)
    {
        for (int h = 0; h < HV; h++)
        {
            aIn.Data()[b * HV + h] = floatToBf16(nd(rng) * 3.0f);
            bIn.Data()[b * HV + h] = floatToBf16(nd(rng) * 3.0f);
        }
        // Test softplus branches (>20 and <-20) explicitly on heads 0 and 1.
        aIn.Data()[b * HV + 0] = floatToBf16(25.0f);
        aIn.Data()[b * HV + 1] = floatToBf16(-25.0f);
    }
    for (int h = 0; h < HV; h++)
    {
        negExpA.Data()[h] = -std::exp(nd(rng) * 0.3f);
        dtBias.Data()[h] = nd(rng) * 0.5f;
    }
    for (size_t i = 0; i < (size_t)W * cacheLen * slots; i++) convState.Data()[i] = floatToBf16(nd(rng));
    for (size_t i = 0; i < (size_t)W * 4; i++) convTaps.Data()[i] = nd(rng) * 0.5f;
    for (int i = 0; i < W; i++) convBias.Data()[i] = nd(rng) * 0.2f;

    std::vector<uint16_t> origState(convState.Data(), convState.Data() + (size_t)W * cacheLen * slots);

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(9), outs(5);
    std::vector<tpc_lib_api::TensorAccessPattern> inAp(9), outAp(5);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, GdnPrepDecodeGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 9;
    in.outputTensors = outs.data();
    in.outputTensorNr = 5;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, qkv);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, aIn);
    Describe(&ins[2], tpc_lib_api::DATA_BF16, bIn);
    Describe(&ins[3], tpc_lib_api::DATA_F32, negExpA);
    Describe(&ins[4], tpc_lib_api::DATA_F32, dtBias);
    Describe(&ins[5], tpc_lib_api::DATA_BF16, convState);
    Describe(&ins[6], tpc_lib_api::DATA_F32, convTaps);
    Describe(&ins[7], tpc_lib_api::DATA_F32, convBias);
    Describe(&ins[8], tpc_lib_api::DATA_I32, slotIds);
    Describe(&outs[0], tpc_lib_api::DATA_F32, qkOut);
    Describe(&outs[1], tpc_lib_api::DATA_F32, vOut);
    Describe(&outs[2], tpc_lib_api::DATA_F32, decayOut);
    Describe(&outs[3], tpc_lib_api::DATA_F32, betaOut);
    Describe(&outs[4], tpc_lib_api::DATA_F32, kqdotOut);

    GdnPrepDecodeGaudi2::Params p = {convColOffset, hasBias};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = inAp.data();
    inst.outputTensorAccessPattern = outAp.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("gdn_prep_decode instantiate failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {
        qkv.GetTensorDescriptor(),      aIn.GetTensorDescriptor(),      bIn.GetTensorDescriptor(),
        negExpA.GetTensorDescriptor(),  dtBias.GetTensorDescriptor(),   convState.GetTensorDescriptor(),
        convTaps.GetTensorDescriptor(), convBias.GetTensorDescriptor(), slotIds.GetTensorDescriptor(),
        qkOut.GetTensorDescriptor(),    vOut.GetTensorDescriptor(),     decayOut.GetTensorDescriptor(),
        betaOut.GetTensorDescriptor(),  kqdotOut.GetTensorDescriptor()};
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    // Check untouched slots/columns and exact shift on updated rows.
    for (int s = 0; s < slots; s++)
    {
        const int b = slotOwner[s];
        const bool active = (b >= 0);
        for (int c = 0; c < cacheLen; c++)
        {
            for (int w = 0; w < W; w++)
            {
                const size_t idx = ((size_t)s * cacheLen + c) * W + w;
                uint16_t exp = origState[idx];
                if (active && c >= convColOffset && c < convColOffset + 3)
                {
                    if (c == convColOffset + 0)
                        exp = origState[((size_t)s * cacheLen + convColOffset + 1) * W + w];
                    else if (c == convColOffset + 1)
                        exp = origState[((size_t)s * cacheLen + convColOffset + 2) * W + w];
                    else
                        exp = qkv.Data()[(size_t)b * W + w];
                }
                if (convState.Data()[idx] != exp)
                {
                    printf("gdn_prep_decode conv_state mismatch at s=%d c=%d w=%d\n", s, c, w);
                    return 1;
                }
            }
        }
    }

    double errDecay = 0, errBeta = 0, errQK = 0, errV = 0, refV = 0, errDot = 0;
    for (int b = 0; b < B; b++)
    {
        const int row = effSlot[b];
        for (int h = 0; h < HV; h++)
        {
            const double av = bf16ToFloat(aIn.Data()[b * HV + h]);
            const double bv = bf16ToFloat(bIn.Data()[b * HV + h]);
            const double decRef = std::exp((double)negExpA.Data()[h] * RefSoftplus(av + (double)dtBias.Data()[h]));
            const double betRef = bf16ToFloat(floatToBf16((float)RefSigmoid(bv)));
            errDecay = std::max(errDecay, std::fabs(decayOut.Data()[b * HV + h] - decRef));
            errBeta = std::max(errBeta, std::fabs(betaOut.Data()[b * HV + h] - betRef));
        }

        auto evalConvSilu = [&](int col) -> double {
            const double s0 = bf16ToFloat(origState[((size_t)row * cacheLen + convColOffset + 0) * W + col]);
            const double s1 = bf16ToFloat(origState[((size_t)row * cacheLen + convColOffset + 1) * W + col]);
            const double s2 = bf16ToFloat(origState[((size_t)row * cacheLen + convColOffset + 2) * W + col]);
            const double xv = bf16ToFloat(qkv.Data()[(size_t)b * W + col]);
            double acc = s0 * convTaps.Data()[0 * W + col] + s1 * convTaps.Data()[1 * W + col] +
                         s2 * convTaps.Data()[2 * W + col] + xv * convTaps.Data()[3 * W + col];
            if (hasBias)
                acc += convBias.Data()[col];
            const double cb = bf16ToFloat(floatToBf16((float)acc));
            return bf16ToFloat(floatToBf16((float)RefSilu(cb)));
        };

        for (int kh = 0; kh < H; kh++)
        {
            std::vector<double> q(D), k(D);
            double qsq = 0, ksq = 0;
            for (int d = 0; d < D; d++)
            {
                q[d] = evalConvSilu(kh * D + d);
                k[d] = evalConvSilu((H + kh) * D + d);
                qsq += q[d] * q[d];
                ksq += k[d] * k[d];
            }
            const double qi = 1.0 / std::sqrt(qsq + 1e-6);
            const double ki = 1.0 / std::sqrt(ksq + 1e-6);
            double dotRef = 0;
            for (int d = 0; d < D; d++)
            {
                const double qn = q[d] * qi;
                const double kn = k[d] * ki;
                dotRef += kn * qn;
                errQK = std::max(errQK, std::fabs(qkOut.Data()[((size_t)b * 2 * H + kh) * D + d] - qn));
                errQK = std::max(errQK, std::fabs(qkOut.Data()[((size_t)b * 2 * H + H + kh) * D + d] - kn));
            }
            errDot = std::max(errDot, std::fabs(kqdotOut.Data()[b * H + kh] - dotRef));
        }

        for (int vh = 0; vh < HV; vh++)
        {
            for (int d = 0; d < D; d++)
            {
                const double rv = evalConvSilu((2 * H + vh) * D + d);
                const double gv = vOut.Data()[((size_t)b * HV + vh) * D + d];
                errV = std::max(errV, std::fabs(gv - rv));
                refV = std::max(refV, std::fabs(rv));
            }
        }
    }
    const double rV = errV / std::max(refV, 1e-12);
    const bool ok = errDecay < 1e-5 && errBeta < 1e-2 && errQK < 2e-3 && rV < 1e-2 && errDot < 2e-3;
    printf("gdn_prep_decode(H=%d,HV=%d,B=%d,bias=%d,coff=%d) | cyc=%u | dec=%.2e bet=%.4f qk=%.4f v=%.4f dot=%.4f -> %s\n",
           H, HV, B, hasBias, convColOffset, cyc, errDecay, errBeta, errQK, rV, errDot, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestGdnGatedRmsNormF8(int HV, int B, int useSigmoid = 0)
{
    const int D = 128;
    const float eps = 1e-6f;
    const float fp8Max = 240.0f;
    std::mt19937 rng(4000 + HV * 7 + B * 13 + useSigmoid * 31);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    const uint64_t xSz[] = {(uint64_t)D, (uint64_t)HV, (uint64_t)B};
    const uint64_t zSz[] = {(uint64_t)(HV * D), (uint64_t)B};
    const uint64_t wSz[] = {(uint64_t)D};
    const uint64_t scSz[] = {1, (uint64_t)B};

    test::Tensor<float, 3> x(xSz);
    test::Tensor<uint16_t, 2> z(zSz);
    test::Tensor<float, 1> w(wSz);
    test::Tensor<uint8_t, 2> outF8(zSz);
    test::Tensor<float, 2> outSc(scSz);

    for (size_t i = 0; i < (size_t)D * HV * B; i++) x.Data()[i] = nd(rng);
    for (size_t i = 0; i < (size_t)D * HV * B; i++) z.Data()[i] = floatToBf16(nd(rng) * 2.0f);
    // Exercise extreme gate clamping and zero point in both SiLU and sigmoid modes.
    z.Data()[0] = floatToBf16(-100.0f);
    z.Data()[1] = floatToBf16(100.0f);
    z.Data()[2] = floatToBf16(0.0f);
    for (int d = 0; d < D; d++) w.Data()[d] = 0.8f + 0.3f * nd(rng);

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(3), outs(2);
    std::vector<tpc_lib_api::TensorAccessPattern> inAp(3), outAp(2);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, GdnGatedRmsNormF8Gaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 3;
    in.outputTensors = outs.data();
    in.outputTensorNr = 2;
    Describe(&ins[0], tpc_lib_api::DATA_F32, x);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, z);
    Describe(&ins[2], tpc_lib_api::DATA_F32, w);
    Describe(&outs[0], tpc_lib_api::DATA_F8_143, outF8);
    Describe(&outs[1], tpc_lib_api::DATA_F32, outSc);

    GdnGatedRmsNormF8Gaudi2::Params p = {eps, fp8Max, useSigmoid};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = inAp.data();
    inst.outputTensorAccessPattern = outAp.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("gdn_gated_rms_norm_f8 instantiate failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {x.GetTensorDescriptor(), z.GetTensorDescriptor(), w.GetTensorDescriptor(),
                                      outF8.GetTensorDescriptor(), outSc.GetTensorDescriptor()};
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    double errF8 = 0, refY = 0, errSc = 0;
    for (int b = 0; b < B; b++)
    {
        std::vector<double> y(HV * D);
        double amax = 0;
        for (int h = 0; h < HV; h++)
        {
            double ssq = 0;
            for (int d = 0; d < D; d++)
            {
                const double xv = x.Data()[((size_t)b * HV + h) * D + d];
                ssq += xv * xv;
            }
            const double rstd = 1.0 / std::sqrt(ssq / D + eps);
            for (int d = 0; d < D; d++)
            {
                const int idx = h * D + d;
                const double xv = x.Data()[((size_t)b * HV + h) * D + d];
                const double zv = bf16ToFloat(z.Data()[(size_t)b * HV * D + idx]);
                const double gate = useSigmoid ? RefSigmoid(zv) : RefSilu(zv);
                const double val = ((xv * rstd) * w.Data()[d]) * gate;
                y[idx] = bf16ToFloat(floatToBf16((float)val));
                amax = std::max(amax, std::fabs(y[idx]));
                refY = std::max(refY, std::fabs(y[idx]));
            }
        }
        const double refSc = (amax + 1e-8) / fp8Max;
        const double gotSc = outSc.Data()[b];
        errSc = std::max(errSc, std::fabs(gotSc - refSc) / refSc);
        for (int i = 0; i < HV * D; i++)
        {
            const double gotF8 = F8ToF64(outF8.Data()[(size_t)b * HV * D + i]) * gotSc;
            errF8 = std::max(errF8, std::fabs(gotF8 - y[i]));
        }
    }
    const double rF8 = errF8 / std::max(refY, 1e-12);
    const bool ok = rF8 < 0.07 && errSc < 1e-2;
    printf("gdn_gated_rms_norm_f8(HV=%d,B=%d,sig=%d) | cyc=%u | f8=%.4f sc=%.2e -> %s\n", HV, B, useSigmoid, cyc, rF8,
           errSc, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestLfm3ShortConvDecode(int D, int B, int K, int cacheLen, int hasBias)
{
    const int slots = 6;
    const int stateLen = K - 1;
    const int colOff = cacheLen - stateLen;
    std::mt19937 rng(5000 + D + B * 13 + K * 19 + hasBias * 23);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const uint64_t bcxSz[] = {(uint64_t)(3 * D), (uint64_t)B};
    const uint64_t csSz[] = {(uint64_t)D, (uint64_t)cacheLen, (uint64_t)slots};
    const uint64_t idxSz[] = {(uint64_t)B};
    const uint64_t tapsSz[] = {(uint64_t)D, (uint64_t)K};
    const uint64_t biasSz[] = {(uint64_t)D};
    const uint64_t outSz[] = {(uint64_t)D, (uint64_t)B};
    const uint64_t newStateSz[] = {(uint64_t)D, (uint64_t)stateLen, (uint64_t)B};

    test::Tensor<uint16_t, 2> bcx(bcxSz), out(outSz);
    test::Tensor<uint16_t, 3> convState(csSz), newState(newStateSz);
    test::Tensor<int32_t, 1> loadIdx(idxSz);
    test::Tensor<float, 2> taps(tapsSz);
    test::Tensor<float, 1> bias(biasSz);

    for (size_t i = 0; i < (size_t)3 * D * B; i++) bcx.Data()[i] = FloatToBf16Rhne(nd(rng));
    for (size_t i = 0; i < (size_t)D * cacheLen * slots; i++) convState.Data()[i] = FloatToBf16Rhne(nd(rng));
    for (size_t i = 0; i < (size_t)D * K; i++) taps.Data()[i] = nd(rng) * 0.4f;
    for (int d = 0; d < D; d++) bias.Data()[d] = nd(rng) * 0.2f;

    loadIdx.Data()[0] = 2;
    if (B > 1)
        loadIdx.Data()[1] = 2;  // duplicate load slot across batch items (prefix-cache / shared-slot safety)
    if (B > 2)
        loadIdx.Data()[2] = -1;  // out-of-range padding slot -> zero out & zero new_state

    std::vector<uint16_t> origState(convState.Data(), convState.Data() + (size_t)D * cacheLen * slots);

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(5), outs(2);
    std::vector<tpc_lib_api::TensorAccessPattern> inAp(5), outAp(2);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, Lfm3ShortConvDecodeGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 5;
    in.outputTensors = outs.data();
    in.outputTensorNr = 2;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, bcx);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, convState);
    Describe(&ins[2], tpc_lib_api::DATA_I32, loadIdx);
    Describe(&ins[3], tpc_lib_api::DATA_F32, taps);
    Describe(&ins[4], tpc_lib_api::DATA_F32, bias);
    Describe(&outs[0], tpc_lib_api::DATA_BF16, out);
    Describe(&outs[1], tpc_lib_api::DATA_BF16, newState);

    Lfm3ShortConvDecodeGaudi2::Params p = {hasBias};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = inAp.data();
    inst.outputTensorAccessPattern = outAp.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("lfm3_short_conv_decode instantiate failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {bcx.GetTensorDescriptor(),      convState.GetTensorDescriptor(),
                                      loadIdx.GetTensorDescriptor(),  taps.GetTensorDescriptor(),
                                      bias.GetTensorDescriptor(),     out.GetTensorDescriptor(),
                                      newState.GetTensorDescriptor()};
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    // Verify conv_state input is strictly read-only.
    for (size_t i = 0; i < origState.size(); i++)
    {
        if (convState.Data()[i] != origState[i])
        {
            printf("lfm3_short_conv_decode unexpectedly mutated conv_state at idx=%zu\n", i);
            return 1;
        }
    }

    double maxErr = 0, maxRef = 0;
    for (int b = 0; b < B; b++)
    {
        const int ls = loadIdx.Data()[b];
        if (ls < 0 || ls >= slots)
        {
            for (int d = 0; d < D; d++)
            {
                if (out.Data()[b * D + d] != 0)
                {
                    printf("lfm3_short_conv_decode padding row b=%d d=%d not zero\n", b, d);
                    return 1;
                }
                for (int k = 0; k < stateLen; k++)
                {
                    if (newState.Data()[((size_t)b * stateLen + k) * D + d] != 0)
                    {
                        printf("lfm3_short_conv_decode padding new_state b=%d k=%d d=%d not zero\n", b, k, d);
                        return 1;
                    }
                }
            }
            continue;
        }
        for (int d = 0; d < D; d++)
        {
            const float bg = bf16ToFloat(bcx.Data()[(size_t)b * 3 * D + d]);
            const float cg = bf16ToFloat(bcx.Data()[(size_t)b * 3 * D + D + d]);
            const float xv = bf16ToFloat(bcx.Data()[(size_t)b * 3 * D + 2 * D + d]);
            const uint16_t bxBf16 = FloatToBf16Rhne(bg * xv);
            const double bx = bf16ToFloat(bxBf16);
            double acc = 0.0;
            for (int k = 0; k < stateLen; k++)
            {
                const uint16_t svBf16 = origState[((size_t)ls * cacheLen + colOff + k) * D + d];
                acc += bf16ToFloat(svBf16) * taps.Data()[(size_t)k * D + d];
                if (k > 0)
                {
                    const uint16_t gotNs = newState.Data()[((size_t)b * stateLen + (k - 1)) * D + d];
                    if (gotNs != svBf16)
                    {
                        printf("lfm3_short_conv_decode new_state shift mismatch b=%d k=%d d=%d\n", b, k, d);
                        return 1;
                    }
                }
            }
            acc += bx * taps.Data()[(size_t)stateLen * D + d];
            if (hasBias)
                acc += bias.Data()[d];
            const uint16_t gotLast = newState.Data()[((size_t)b * stateLen + (stateLen - 1)) * D + d];
            if (gotLast != bxBf16)
            {
                printf("lfm3_short_conv_decode new_state bx mismatch b=%d d=%d (got=%u exp=%u)\n", b, d,
                       (unsigned)gotLast, (unsigned)bxBf16);
                return 1;
            }
            const double ref = cg * bf16ToFloat(FloatToBf16Rhne((float)acc));
            const double got = bf16ToFloat(out.Data()[b * D + d]);
            maxErr = std::max(maxErr, std::fabs(got - ref));
            maxRef = std::max(maxRef, std::fabs(ref));
        }
    }

    const double rel = maxErr / std::max(maxRef, 1e-12);
    const bool ok = rel < 0.01;
    printf("lfm3_short_conv_decode(D=%d,B=%d,K=%d,cl=%d,bias=%d) | cyc=%u | rel=%.6f -> %s\n", D, B, K, cacheLen,
           hasBias, cyc, rel, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestQwen4HcGateMixF8(int H, int HC, int B)
{
    const float fp8Max = 240.0f;
    std::mt19937 rng(6000 + H * 3 + HC * 17 + B * 31);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    const uint64_t inSz[] = {(uint64_t)(HC * H), (uint64_t)B};
    const uint64_t outSz[] = {(uint64_t)H, (uint64_t)B};
    const uint64_t scSz[] = {1, (uint64_t)B};

    test::Tensor<uint16_t, 2> xn(inSz), gate(inSz), blockIn(outSz);
    test::Tensor<uint8_t, 2> outF8(outSz);
    test::Tensor<float, 2> outSc(scSz);

    for (size_t i = 0; i < (size_t)HC * H * B; i++)
    {
        xn.Data()[i] = floatToBf16(nd(rng));
        gate.Data()[i] = floatToBf16(nd(rng));
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(2), outs(3);
    std::vector<tpc_lib_api::TensorAccessPattern> inAp(2), outAp(3);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, Qwen4HcGateMixF8Gaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 2;
    in.outputTensors = outs.data();
    in.outputTensorNr = 3;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, xn);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, gate);
    Describe(&outs[0], tpc_lib_api::DATA_F8_143, outF8);
    Describe(&outs[1], tpc_lib_api::DATA_F32, outSc);
    Describe(&outs[2], tpc_lib_api::DATA_BF16, blockIn);

    Qwen4HcGateMixF8Gaudi2::Params p = {HC, fp8Max};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = inAp.data();
    inst.outputTensorAccessPattern = outAp.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("qwen4_hc_gate_mix_f8 instantiate failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {xn.GetTensorDescriptor(), gate.GetTensorDescriptor(),
                                      outF8.GetTensorDescriptor(), outSc.GetTensorDescriptor(),
                                      blockIn.GetTensorDescriptor()};
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    double errBf16 = 0, errF8 = 0, refY = 0, errSc = 0;
    for (int b = 0; b < B; b++)
    {
        std::vector<double> y(H);
        double amax = 0;
        for (int d = 0; d < H; d++)
        {
            double acc = 0.0;
            for (int s = 0; s < HC; s++)
            {
                const size_t idx = (size_t)b * HC * H + (size_t)s * H + d;
                acc += RefSigmoid(bf16ToFloat(gate.Data()[idx])) * bf16ToFloat(xn.Data()[idx]);
            }
            const double val = bf16ToFloat(floatToBf16((float)(acc / (double)HC)));
            y[d] = val;
            amax = std::max(amax, std::fabs(val));
            refY = std::max(refY, std::fabs(val));
            const double gotBf = bf16ToFloat(blockIn.Data()[(size_t)b * H + d]);
            errBf16 = std::max(errBf16, std::fabs(gotBf - val));
        }
        const double refSc = (amax + 1e-8) / fp8Max;
        const double gotSc = outSc.Data()[b];
        errSc = std::max(errSc, std::fabs(gotSc - refSc) / refSc);
        for (int d = 0; d < H; d++)
        {
            const double gotF8 = F8ToF64(outF8.Data()[(size_t)b * H + d]) * gotSc;
            errF8 = std::max(errF8, std::fabs(gotF8 - y[d]));
        }
    }
    const double rBf16 = errBf16 / std::max(refY, 1e-12);
    const double rF8 = errF8 / std::max(refY, 1e-12);
    const bool ok = rBf16 < 1e-2 && rF8 < 0.07 && errSc < 1e-2;
    printf("qwen4_hc_gate_mix_f8(H=%d,HC=%d,B=%d) | cyc=%u | bf16=%.4f f8=%.4f sc=%.2e -> %s\n", H, HC, B, cyc,
           rBf16, rF8, errSc, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestQwen4MoeSoftmaxTopk(int E, int topK, int B, bool isBf16)
{
    const uint64_t lgSz[] = {(uint64_t)E, (uint64_t)B};
    const uint64_t tkSz[] = {(uint64_t)topK, (uint64_t)B};
    test::Tensor<uint16_t, 2> lgBf16(lgSz);
    test::Tensor<float, 2> lgF32(lgSz);
    test::Tensor<int32_t, 2> outIds(tkSz);
    test::Tensor<float, 2> outWts(tkSz);

    std::mt19937 rng(4242 + E + B * 17 + (isBf16 ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (int b = 0; b < B; b++)
    {
        for (int e = 0; e < E; e++)
        {
            const float v = nd(rng);
            lgBf16.Data()[(size_t)b * E + e] = floatToBf16(v);
            lgF32.Data()[(size_t)b * E + e] = v;
        }
    }
    // Inject exact tie across 64-lane chunks (lowest id must win) and extreme spread on row 0.
    const int tie2 = (E > 64) ? 133 : 21;
    lgBf16.Data()[7] = floatToBf16(12.0f);
    lgBf16.Data()[tie2] = floatToBf16(12.0f);
    lgF32.Data()[7] = 12.0f;
    lgF32.Data()[tie2] = 12.0f;
    if (B > 1)
    {
        // Row 1: large positive offset + one huge negative outlier (tests diff < -87 flush).
        for (int e = 0; e < E; e++)
        {
            const float v = (e == 3) ? 120.0f : (e == 99 ? 119.5f : -50.0f);
            lgBf16.Data()[(size_t)E + e] = floatToBf16(v);
            lgF32.Data()[(size_t)E + e] = v;
        }
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(1), outs(2);
    std::vector<tpc_lib_api::TensorAccessPattern> iap(1), oap(2);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, Qwen4MoeSoftmaxTopkGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 1;
    in.outputTensors = outs.data();
    in.outputTensorNr = 2;
    if (isBf16)
        Describe(&ins[0], tpc_lib_api::DATA_BF16, lgBf16);
    else
        Describe(&ins[0], tpc_lib_api::DATA_F32, lgF32);
    Describe(&outs[0], tpc_lib_api::DATA_I32, outIds);
    Describe(&outs[1], tpc_lib_api::DATA_F32, outWts);
    Qwen4MoeSoftmaxTopkGaudi2::Params p = {topK};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = iap.data();
    inst.outputTensorAccessPattern = oap.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("qwen4_moe_softmax_topk glue failed\n");
        return 1;
    }
    std::vector<TensorDesc2> descs = {
        isBf16 ? lgBf16.GetTensorDescriptor() : lgF32.GetTensorDescriptor(),
        outIds.GetTensorDescriptor(),
        outWts.GetTensorDescriptor(),
    };
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    int idErr = 0;
    double maxWtErr = 0.0;
    for (int b = 0; b < B; b++)
    {
        std::vector<std::pair<double, int>> scores(E);
        for (int e = 0; e < E; e++)
        {
            const double v = isBf16 ? (double)bf16ToFloat(lgBf16.Data()[(size_t)b * E + e])
                                    : (double)lgF32.Data()[(size_t)b * E + e];
            scores[e] = {v, e};
        }
        std::stable_sort(scores.begin(), scores.end(), [](const auto& a, const auto& c) {
            return a.first != c.first ? a.first > c.first : a.second < c.second;
        });
        const double maxL = scores[0].first;
        double sumExp = 0.0;
        for (int k = 0; k < topK; k++)
            sumExp += std::exp(scores[k].first - maxL);
        for (int k = 0; k < topK; k++)
        {
            if (outIds.Data()[(size_t)b * topK + k] != scores[k].second)
                idErr++;
            const double refW = std::exp(scores[k].first - maxL) / sumExp;
            maxWtErr = std::max(maxWtErr, std::fabs((double)outWts.Data()[(size_t)b * topK + k] - refW));
        }
    }
    const bool ok = (idErr == 0) && (maxWtErr < 1e-4);
    printf("qwen4_moe_softmax_topk(E=%d,K=%d,B=%d,%s) | cyc=%u | id_err=%d wt_err=%.2e -> %s\n", E, topK, B,
           isBf16 ? "bf16" : "f32", cyc, idErr, maxWtErr, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestQwen4MoeSoftmaxTopkMasked(int E, int topK, int B, bool isBf16)
{
    const uint64_t lgSz[] = {(uint64_t)E, (uint64_t)B};
    const uint64_t tmSz[] = {(uint64_t)B};
    const uint64_t tkSz[] = {(uint64_t)topK, (uint64_t)B};
    test::Tensor<uint16_t, 2> lgBf16(lgSz);
    test::Tensor<float, 2> lgF32(lgSz);
    test::Tensor<uint8_t, 1> tmask(tmSz);
    test::Tensor<int32_t, 2> outIds(tkSz);
    test::Tensor<float, 2> outWts(tkSz);

    std::mt19937 rng(6101 + E * 7 + B * 13 + (isBf16 ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (int b = 0; b < B; b++)
    {
        tmask.Data()[b] = (b % 3 == 2) ? 0u : 1u;
        for (int e = 0; e < E; e++)
        {
            const float v = (tmask.Data()[b] == 0u) ? std::numeric_limits<float>::quiet_NaN() : nd(rng);
            lgF32.Data()[(size_t)b * E + e] = v;
            lgBf16.Data()[(size_t)b * E + e] = (tmask.Data()[b] == 0u) ? 0x7FC0u : FloatToBf16Rhne(v);
        }
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(2), outs(2);
    std::vector<tpc_lib_api::TensorAccessPattern> iap(2), oap(2);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    strcpy(in.guid.name, Qwen4MoeSoftmaxTopkMaskedGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 2;
    in.outputTensors = outs.data();
    in.outputTensorNr = 2;
    if (isBf16)
        Describe(&ins[0], tpc_lib_api::DATA_BF16, lgBf16);
    else
        Describe(&ins[0], tpc_lib_api::DATA_F32, lgF32);
    Describe(&ins[1], tpc_lib_api::DATA_U8, tmask);
    Describe(&outs[0], tpc_lib_api::DATA_I32, outIds);
    Describe(&outs[1], tpc_lib_api::DATA_F32, outWts);
    Qwen4MoeSoftmaxTopkMaskedGaudi2::Params p = {topK};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = iap.data();
    inst.outputTensorAccessPattern = oap.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("qwen4_moe_softmax_topk_masked glue failed\n");
        return 1;
    }
    std::vector<TensorDesc2> descs = {
        isBf16 ? lgBf16.GetTensorDescriptor() : lgF32.GetTensorDescriptor(),
        tmask.GetTensorDescriptor(),
        outIds.GetTensorDescriptor(),
        outWts.GetTensorDescriptor(),
    };
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    int idErr = 0;
    double maxWtErr = 0.0;
    for (int b = 0; b < B; b++)
    {
        if (tmask.Data()[b] == 0u)
        {
            for (int k = 0; k < topK; k++)
            {
                if (outIds.Data()[(size_t)b * topK + k] != -1)
                    idErr++;
                if (outWts.Data()[(size_t)b * topK + k] != 0.0f)
                    maxWtErr = 1.0;
            }
            continue;
        }
        std::vector<std::pair<double, int>> scores(E);
        for (int e = 0; e < E; e++)
        {
            const double v = isBf16 ? (double)bf16ToFloat(lgBf16.Data()[(size_t)b * E + e])
                                    : (double)lgF32.Data()[(size_t)b * E + e];
            scores[e] = {v, e};
        }
        std::stable_sort(scores.begin(), scores.end(), [](const auto& a, const auto& c) {
            return a.first != c.first ? a.first > c.first : a.second < c.second;
        });
        const double maxL = scores[0].first;
        double sumExp = 0.0;
        for (int k = 0; k < topK; k++)
            sumExp += std::exp(scores[k].first - maxL);
        for (int k = 0; k < topK; k++)
        {
            if (outIds.Data()[(size_t)b * topK + k] != scores[k].second)
                idErr++;
            const double refW = std::exp(scores[k].first - maxL) / sumExp;
            maxWtErr = std::max(maxWtErr, std::fabs((double)outWts.Data()[(size_t)b * topK + k] - refW));
        }
    }
    const bool ok = (idErr == 0) && (maxWtErr < 1e-4);
    printf("qwen4_moe_softmax_topk_masked(E=%d,K=%d,B=%d,%s) | cyc=%u | id_err=%d wt_err=%.2e -> %s\n", E, topK, B,
           isBf16 ? "bf16" : "f32", cyc, idErr, maxWtErr, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestQwen4QsaIndexerPrep(int B, int T, int totalBlocks, int attnBlockSize)
{
    const int headDim = 128;
    const int ringCap = 8;
    const int rotaryDim = 64;
    const int maxPos = 512;
    const int groupsPerBlock = attnBlockSize / 4;
    const int totalGroups = totalBlocks * groupsPerBlock;
    const int padBlock = totalBlocks - 1;
    const int padGroup = padBlock * groupsPerBlock;
    const int padSlotStart = padBlock * attnBlockSize;
    const float eps = 1e-6f;

    const uint64_t rawKSz[] = {(uint64_t)headDim, (uint64_t)T, (uint64_t)B};
    const uint64_t ringSz[] = {(uint64_t)headDim, (uint64_t)ringCap, (uint64_t)totalBlocks};
    const uint64_t btSz[] = {(uint64_t)T, (uint64_t)B};
    const uint64_t nwSz[] = {(uint64_t)headDim};
    const uint64_t csSz[] = {(uint64_t)rotaryDim, (uint64_t)maxPos};
    const uint64_t ringIdxSz[] = {(uint64_t)(B * T)};
    const uint64_t ccIdxSz[] = {(uint64_t)B};
    const uint64_t pooledSz[] = {(uint64_t)headDim, (uint64_t)B};

    test::Tensor<uint16_t, 3> rawK(rawKSz);
    test::Tensor<uint16_t, 3> rawKeyRing(ringSz);
    test::Tensor<int32_t, 2> slotMap(btSz);
    test::Tensor<int32_t, 2> posBt(btSz);
    test::Tensor<uint16_t, 1> normWeight(nwSz);
    test::Tensor<uint16_t, 2> cosSinCache(csSz);
    test::Tensor<int32_t, 1> outRingIdx(ringIdxSz);
    test::Tensor<int32_t, 1> outCcIdx(ccIdxSz);
    test::Tensor<uint16_t, 2> outPooled(pooledSz);

    std::mt19937 rng(9100 + B * 31 + T * 7);
    std::normal_distribution<float> nd(0.0f, 1.2f);
    for (int i = 0; i < B * T * headDim; i++)
        rawK.Data()[i] = FloatToBf16Rhne(nd(rng));
    for (int i = 0; i < totalBlocks * ringCap * headDim; i++)
        rawKeyRing.Data()[i] = FloatToBf16Rhne(nd(rng));
    for (int d = 0; d < headDim; d++)
        normWeight.Data()[d] = FloatToBf16Rhne(0.1f * nd(rng));
    for (int p = 0; p < maxPos; p++)
    {
        for (int i = 0; i < 32; i++)
        {
            const double angle = (double)p / std::pow(10000.0, (2.0 * i) / (double)rotaryDim);
            cosSinCache.Data()[(size_t)p * rotaryDim + i] = FloatToBf16Rhne((float)std::cos(angle));
            cosSinCache.Data()[(size_t)p * rotaryDim + 32 + i] = FloatToBf16Rhne((float)std::sin(angle));
        }
    }

    // Construct diverse slot/pos patterns covering commits, non-commits, 127->128 block straddling,
    // full in-step 4-token commit, invalid/pad slots, and clamped positions. Each request owns
    // disjoint physical blocks (2*b, 2*b+1) so ring writes never collide across requests.
    for (int b = 0; b < B; b++)
    {
        const int blkA = 2 * b;
        const int blkB = 2 * b + 1;
        const int mode = b % 6;
        for (int t = 0; t < T; t++)
        {
            int sm = 0;
            int pos = 20 + b * 7 + t;
            if (mode == 0)
            {
                // Commit at t = T - 1 (last token hits grp_rem == 3), mixing ring history + in-step tokens
                // (all 4 tokens in-step when T == 4).
                const int endSlot = blkA * attnBlockSize + 7;  // grp_rem == 3, commit_half == 4
                sm = endSlot - (T - 1 - t);
                pos = 3 + t;
            }
            else if (mode == 1)
            {
                // Non-commit (grp_rem stays in {0, 1, 2} when T <= 3; for T == 4 use invalid slot at grp_rem == 3).
                if (T == 4 && t == 3)
                    sm = -1;
                else
                    sm = blkA * attnBlockSize + t;
                pos = 16 + t;
            }
            else if (mode == 2)
            {
                // 127 -> 128 block boundary straddle: commit at slot 127 of blkA, then jump to blkB slot 0!
                const int commitAt = (T >= 2) ? 1 : 0;
                if (t <= commitAt)
                    sm = blkA * attnBlockSize + (attnBlockSize - 1) - (commitAt - t);
                else
                    sm = blkB * attnBlockSize + (t - commitAt - 1);
                pos = 127 - (commitAt - t);
            }
            else if (mode == 3)
            {
                // Commit at t = 0 (grp_rem == 3 -> 3 prior tokens from raw_key_ring, 1 from raw_k[0]),
                // with subsequent t > 0 writing to the opposite half of the 8-slot ring, and pos < 3 -> clamp 0.
                const int base = blkA * attnBlockSize + 3;  // grp_rem == 3, commit_half == 0
                sm = base + t;
                pos = 2 + t;
            }
            else if (mode == 4)
            {
                // Pad/invalid slots: mix of -1 and >= padSlotStart (never commits).
                sm = (t & 1) ? -1 : (padSlotStart + t);
                pos = 40 + t;
            }
            else
            {
                // Commit at t = T - 1 with pos >= maxPos + 3 (verifies upper clamp to maxPos - 1).
                const int endSlot = blkA * attnBlockSize + 15;  // grp_rem == 3, commit_half == 4
                sm = endSlot - (T - 1 - t);
                pos = maxPos + 5 + t;
            }
            slotMap.Data()[(size_t)b * T + t] = sm;
            posBt.Data()[(size_t)b * T + t] = pos;
        }
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(6), outs(3);
    std::vector<tpc_lib_api::TensorAccessPattern> iap(6), oap(3);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    in.maxAvailableTpc = 24;
    strcpy(in.guid.name, Qwen4QsaIndexerPrepGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 6;
    in.outputTensors = outs.data();
    in.outputTensorNr = 3;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, rawK);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, rawKeyRing);
    Describe(&ins[2], tpc_lib_api::DATA_I32, slotMap);
    Describe(&ins[3], tpc_lib_api::DATA_I32, posBt);
    Describe(&ins[4], tpc_lib_api::DATA_BF16, normWeight);
    Describe(&ins[5], tpc_lib_api::DATA_BF16, cosSinCache);
    Describe(&outs[0], tpc_lib_api::DATA_I32, outRingIdx);
    Describe(&outs[1], tpc_lib_api::DATA_I32, outCcIdx);
    Describe(&outs[2], tpc_lib_api::DATA_BF16, outPooled);
    Qwen4QsaIndexerPrepGaudi2::Params p = {eps, attnBlockSize, padSlotStart};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = iap.data();
    inst.outputTensorAccessPattern = oap.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("qwen4_qsa_indexer_prep glue failed (B=%d,T=%d)\n", B, T);
        return 1;
    }

    std::vector<TensorDesc2> descs = {
        rawK.GetTensorDescriptor(),        rawKeyRing.GetTensorDescriptor(), slotMap.GetTensorDescriptor(),
        posBt.GetTensorDescriptor(),       normWeight.GetTensorDescriptor(), cosSinCache.GetTensorDescriptor(),
        outRingIdx.GetTensorDescriptor(),  outCcIdx.GetTensorDescriptor(),   outPooled.GetTensorDescriptor(),
    };
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    // Exact CPU reference matching ring_flat.index_copy_ -> ring_flat.index_select -> mean -> GemmaRMSNorm -> RoPE.
    std::vector<uint16_t> ringAfter(rawKeyRing.Data(), rawKeyRing.Data() + (size_t)totalBlocks * ringCap * headDim);
    std::vector<int32_t> refRingIdx((size_t)B * T, 0);
    std::vector<int32_t> refCcIdx((size_t)B, 0);
    std::vector<int> refCommitFound(B, 0), refCommitBlk(B, padBlock), refCommitHalf(B, 0), refCommitFpos(B, 0);

    for (int b = 0; b < B; b++)
    {
        refCcIdx[b] = std::min(totalGroups - 1, padGroup + (b % groupsPerBlock));
        for (int t = 0; t < T; t++)
        {
            const int sm = slotMap.Data()[(size_t)b * T + t];
            const int pos = posBt.Data()[(size_t)b * T + t];
            const bool valid = (sm >= 0 && sm < padSlotStart);
            int rIdx = 0;
            if (valid)
            {
                const int pb = std::min(totalBlocks - 1, sm / attnBlockSize);
                const int pg = std::min(totalGroups - 1, sm >> 2);
                const int rr = sm & 7;
                const int gr = sm & 3;
                rIdx = pb * 8 + rr;
                if (gr == 3)
                {
                    refCommitFound[b] = 1;
                    refCommitBlk[b] = pb;
                    refCcIdx[b] = pg;
                    refCommitHalf[b] = (pg & 1) * 4;
                    refCommitFpos[b] = std::max(0, std::min(maxPos - 1, pos - 3));
                }
            }
            else
            {
                rIdx = padBlock * 8 + ((b * T + t) & 7);
            }
            refRingIdx[(size_t)b * T + t] = rIdx;
            // Apply this step's ring write into ringAfter (matches ring_flat.index_copy_).
            const uint16_t* srcK = &rawK.Data()[((size_t)b * T + t) * headDim];
            uint16_t* dstR = &ringAfter[(size_t)rIdx * headDim];
            memcpy(dstR, srcK, sizeof(uint16_t) * headDim);
        }
    }

    int ringErr = 0, ccErr = 0, zeroErr = 0, maxUlp = 0;
    double maxErr = 0.0, maxRef = 0.0;
    for (int i = 0; i < B * T; i++)
        if (outRingIdx.Data()[i] != refRingIdx[i])
            ringErr++;
    for (int b = 0; b < B; b++)
    {
        if (outCcIdx.Data()[b] != refCcIdx[b])
            ccErr++;
        if (!refCommitFound[b])
        {
            for (int d = 0; d < headDim; d++)
                if (outPooled.Data()[(size_t)b * headDim + d] != 0)
                    zeroErr++;
            continue;
        }
        double meanBf[128];
        double sumSq = 0.0;
        for (int d = 0; d < headDim; d++)
        {
            float s = 0.0f;
            for (int m = 0; m < 4; m++)
            {
                const size_t rSlot = (size_t)refCommitBlk[b] * ringCap + (size_t)(refCommitHalf[b] + m);
                s += bf16ToFloat(ringAfter[rSlot * headDim + d]);
            }
            const float mv = bf16ToFloat(FloatToBf16Rhne(s * 0.25f));
            meanBf[d] = mv;
            sumSq += (double)mv * (double)mv;
        }
        const double invRms = 1.0 / std::sqrt(sumSq / 128.0 + (double)eps);
        double normY[128];
        for (int d = 0; d < headDim; d++)
        {
            const double w = 1.0 + (double)bf16ToFloat(normWeight.Data()[d]);
            normY[d] = bf16ToFloat(FloatToBf16Rhne((float)(meanBf[d] * invRms * w)));
        }
        const uint16_t* csRow = &cosSinCache.Data()[(size_t)refCommitFpos[b] * rotaryDim];
        for (int d = 0; d < headDim; d++)
        {
            double refVal = normY[d];
            if (d < 32)
            {
                const double c = bf16ToFloat(csRow[d]);
                const double s = bf16ToFloat(csRow[32 + d]);
                refVal = normY[d] * c - normY[32 + d] * s;
            }
            else if (d < 64)
            {
                const int j = d - 32;
                const double c = bf16ToFloat(csRow[j]);
                const double s = bf16ToFloat(csRow[32 + j]);
                refVal = normY[j] * s + normY[32 + j] * c;
            }
            const uint16_t refBf = FloatToBf16Rhne((float)refVal);
            const uint16_t gotBf = outPooled.Data()[(size_t)b * headDim + d];
            const double rF = bf16ToFloat(refBf);
            const double gF = bf16ToFloat(gotBf);
            maxErr = std::max(maxErr, std::fabs(gF - rF));
            maxRef = std::max(maxRef, std::fabs(rF));
            if ((refBf & 0x8000u) == (gotBf & 0x8000u))
                maxUlp = std::max(maxUlp, std::abs((int)gotBf - (int)refBf));
            else if (std::fabs(gF - rF) > 1e-4)
                maxUlp = std::max(maxUlp, 2);
        }
    }

    const double rel = maxErr / std::max(maxRef, 1e-12);
    const bool ok = (ringErr == 0) && (ccErr == 0) && (zeroErr == 0) && (maxUlp <= 1) && (rel < 1e-2);
    printf("qwen4_qsa_indexer_prep(B=%d,T=%d) | cyc=%u | ring_err=%d cc_err=%d zero_err=%d max_ulp=%d rel=%.2e -> %s\n",
           B, T, cyc, ringErr, ccErr, zeroErr, maxUlp, rel, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestQwen4QsaQkvNormRope(int N, int numHeads, int numKvHeads, bool multimodal)
{
    const int headDim = 256;
    const int rotaryDim = 64;
    const int maxPos = 128;
    const int mropeS1 = 11;
    const int mropeS2 = 10;
    const float eps = 1e-6f;

    const int qSize = numHeads * headDim;
    const int kvSize = numKvHeads * headDim;
    const int qkvW = 2 * qSize + 2 * kvSize;

    const uint64_t qkvSz[] = {(uint64_t)qkvW, (uint64_t)N};
    const uint64_t wSz[] = {(uint64_t)headDim};
    const uint64_t posSz[] = {(uint64_t)N, 3};
    const uint64_t csSz[] = {(uint64_t)rotaryDim, (uint64_t)maxPos};
    const uint64_t qOutSz[] = {(uint64_t)qSize, (uint64_t)N};
    const uint64_t kvOutSz[] = {(uint64_t)kvSize, (uint64_t)N};

    test::Tensor<uint16_t, 2> qkv(qkvSz);
    test::Tensor<uint16_t, 1> qNormW(wSz);
    test::Tensor<uint16_t, 1> kNormW(wSz);
    test::Tensor<int32_t, 2> positions3d(posSz);
    test::Tensor<uint16_t, 2> cosSinCache(csSz);
    test::Tensor<uint16_t, 2> outQ(qOutSz);
    test::Tensor<uint16_t, 2> outK(kvOutSz);
    test::Tensor<uint16_t, 2> outV(kvOutSz);
    test::Tensor<uint16_t, 2> outGate(qOutSz);

    std::mt19937 rng(9500 + N * 37 + numHeads * 11 + (multimodal ? 101 : 0));
    std::normal_distribution<float> nd(0.0f, 1.3f);
    for (size_t i = 0; i < (size_t)N * qkvW; i++)
        qkv.Data()[i] = FloatToBf16Rhne(nd(rng));
    for (int d = 0; d < headDim; d++)
    {
        qNormW.Data()[d] = FloatToBf16Rhne(0.15f * nd(rng));
        kNormW.Data()[d] = FloatToBf16Rhne(0.15f * nd(rng));
    }
    for (int p = 0; p < maxPos; p++)
    {
        for (int c = 0; c < 32; c++)
        {
            const double angle = (double)p / std::pow(10000.0, (2.0 * c) / (double)rotaryDim);
            cosSinCache.Data()[(size_t)p * rotaryDim + c] = FloatToBf16Rhne((float)std::cos(angle));
            cosSinCache.Data()[(size_t)p * rotaryDim + 32 + c] = FloatToBf16Rhne((float)std::sin(angle));
        }
    }
    for (int t = 0; t < N; t++)
    {
        int p0 = (t * 7 + 3) % maxPos;
        int p1 = p0;
        int p2 = p0;
        if (multimodal)
        {
            if (t == N - 1 && N >= 4)
            {
                // Exercise clamp guards: negative (-1) and >= maxPos.
                p0 = -1;
                p1 = maxPos + 7;
                p2 = 5;
            }
            else if (t % 3 != 0 || N == 1)
            {
                p1 = (t * 13 + 19) % maxPos;
                p2 = (t * 23 + 41) % maxPos;
                if (p1 == p0)
                    p1 = (p1 + 1) % maxPos;
                if (p2 == p0)
                    p2 = (p2 + 2) % maxPos;
            }
        }
        positions3d.Data()[(size_t)0 * N + t] = p0;
        positions3d.Data()[(size_t)1 * N + t] = p1;
        positions3d.Data()[(size_t)2 * N + t] = p2;
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(5), outs(4);
    std::vector<tpc_lib_api::TensorAccessPattern> iap(5), oap(4);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    in.maxAvailableTpc = 24;
    strcpy(in.guid.name, Qwen4QsaQkvNormRopeGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 5;
    in.outputTensors = outs.data();
    in.outputTensorNr = 4;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, qkv);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, qNormW);
    Describe(&ins[2], tpc_lib_api::DATA_BF16, kNormW);
    Describe(&ins[3], tpc_lib_api::DATA_I32, positions3d);
    Describe(&ins[4], tpc_lib_api::DATA_BF16, cosSinCache);
    Describe(&outs[0], tpc_lib_api::DATA_BF16, outQ);
    Describe(&outs[1], tpc_lib_api::DATA_BF16, outK);
    Describe(&outs[2], tpc_lib_api::DATA_BF16, outV);
    Describe(&outs[3], tpc_lib_api::DATA_BF16, outGate);
    Qwen4QsaQkvNormRopeGaudi2::Params p = {eps, numHeads, numKvHeads, mropeS1, mropeS2};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = iap.data();
    inst.outputTensorAccessPattern = oap.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("qwen4_qsa_qkv_norm_rope glue failed (N=%d,H=%d,KV=%d,mm=%d)\n", N, numHeads, numKvHeads,
               multimodal ? 1 : 0);
        return 1;
    }

    std::vector<TensorDesc2> descs = {
        qkv.GetTensorDescriptor(),     qNormW.GetTensorDescriptor(), kNormW.GetTensorDescriptor(),
        positions3d.GetTensorDescriptor(), cosSinCache.GetTensorDescriptor(),
        outQ.GetTensorDescriptor(),    outK.GetTensorDescriptor(),   outV.GetTensorDescriptor(),
        outGate.GetTensorDescriptor(),
    };
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    int gateErr = 0, vErr = 0, rotErr = 0, maxUlp = 0;
    double maxErr = 0.0, maxRef = 0.0;

    auto bf16Ulp = [](double v) -> double {
        const double av = std::fabs(v);
        if (av < 1e-30)
            return 1e-6;
        int exp2 = 0;
        std::frexp(av, &exp2);
        // BF16 has 7 mantissa bits: ULP at [2^(e-1), 2^e) is 2^(e - 8).
        return std::ldexp(1.0, exp2 - 8);
    };

    auto checkHead = [&](const uint16_t* srcHead, const uint16_t* normW, const uint16_t* gotHead,
                         int p0, int p1, int p2) {
        double sumSq = 0.0;
        double xVals[256];
        for (int d = 0; d < headDim; d++)
        {
            xVals[d] = bf16ToFloat(srcHead[d]);
            sumSq += xVals[d] * xVals[d];
        }
        const double invRms = 1.0 / std::sqrt(sumSq / 256.0 + (double)eps);
        double normY[256];
        for (int d = 0; d < headDim; d++)
        {
            const double w = 1.0 + (double)bf16ToFloat(normW[d]);
            normY[d] = bf16ToFloat(FloatToBf16Rhne((float)(xVals[d] * invRms * w)));
        }
        for (int d = 0; d < headDim; d++)
        {
            double refVal = normY[d];
            double rotTol = 0.0;
            if (d < 64)
            {
                const int c = d & 31;
                int posSel = p0;
                if ((c % 3 == 2) && (c < 3 * mropeS2))
                    posSel = p2;
                else if ((c % 3 == 1) && (c < 3 * mropeS1))
                    posSel = p1;
                const uint16_t* csRow = &cosSinCache.Data()[(size_t)posSel * rotaryDim];
                const double cosC = bf16ToFloat(csRow[c]);
                const double sinC = bf16ToFloat(csRow[32 + c]);
                if (d < 32)
                {
                    refVal = normY[c] * cosC - normY[32 + c] * sinC;
                    rotTol = bf16Ulp(normY[c]) * std::fabs(cosC) + bf16Ulp(normY[32 + c]) * std::fabs(sinC);
                }
                else
                {
                    refVal = normY[c] * sinC + normY[32 + c] * cosC;
                    rotTol = bf16Ulp(normY[c]) * std::fabs(sinC) + bf16Ulp(normY[32 + c]) * std::fabs(cosC);
                }
            }
            const uint16_t refBf = FloatToBf16Rhne((float)refVal);
            const uint16_t gotBf = gotHead[d];
            const double rF = bf16ToFloat(refBf);
            const double gF = bf16ToFloat(gotBf);
            const double absErr = std::fabs(gF - rF);
            maxErr = std::max(maxErr, absErr);
            maxRef = std::max(maxRef, std::fabs(rF));
            if (d < 64)
            {
                // A 1-ULP tie-break in BF16-rounded normY propagates linearly through
                // cos/sin rotation and can amplify ULP count when the two terms cancel.
                if (absErr > rotTol + bf16Ulp(rF) + 1e-6)
                    rotErr++;
            }
            else if ((refBf & 0x8000u) == (gotBf & 0x8000u))
                maxUlp = std::max(maxUlp, std::abs((int)gotBf - (int)refBf));
            else if (absErr > 1e-4)
                maxUlp = std::max(maxUlp, 2);
        }
    };

    const int kvBase = numHeads * 512;
    const int vBase = kvBase + kvSize;
    for (int t = 0; t < N; t++)
    {
        const int p0 = std::max(0, std::min(maxPos - 1, positions3d.Data()[(size_t)0 * N + t]));
        const int p1 = std::max(0, std::min(maxPos - 1, positions3d.Data()[(size_t)1 * N + t]));
        const int p2 = std::max(0, std::min(maxPos - 1, positions3d.Data()[(size_t)2 * N + t]));
        const uint16_t* row = &qkv.Data()[(size_t)t * qkvW];

        for (int h = 0; h < numHeads; h++)
        {
            const uint16_t* srcQ = &row[h * 512];
            const uint16_t* srcG = &row[h * 512 + headDim];
            const uint16_t* gotQ = &outQ.Data()[(size_t)t * qSize + h * headDim];
            const uint16_t* gotG = &outGate.Data()[(size_t)t * qSize + h * headDim];
            checkHead(srcQ, qNormW.Data(), gotQ, p0, p1, p2);
            for (int d = 0; d < headDim; d++)
                if (gotG[d] != srcG[d])
                    gateErr++;
        }
        for (int kh = 0; kh < numKvHeads; kh++)
        {
            const uint16_t* srcK = &row[kvBase + kh * headDim];
            const uint16_t* srcV = &row[vBase + kh * headDim];
            const uint16_t* gotK = &outK.Data()[(size_t)t * kvSize + kh * headDim];
            const uint16_t* gotV = &outV.Data()[(size_t)t * kvSize + kh * headDim];
            checkHead(srcK, kNormW.Data(), gotK, p0, p1, p2);
            for (int d = 0; d < headDim; d++)
                if (gotV[d] != srcV[d])
                    vErr++;
        }
    }

    const double rel = maxErr / std::max(maxRef, 1e-12);
    const bool ok = (gateErr == 0) && (vErr == 0) && (rotErr == 0) && (maxUlp <= 1) && (rel < 1e-2);
    printf("qwen4_qsa_qkv_norm_rope(N=%d,H=%d,KV=%d,mm=%d) | cyc=%u | gate_err=%d v_err=%d rot_err=%d max_ulp=%d rel=%.2e -> %s\n",
           N, numHeads, numKvHeads, multimodal ? 1 : 0, cyc, gateErr, vErr, rotErr, maxUlp, rel, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestLfm3QkvNormRope(int N, int numHeads, int numKvHeads, bool partialRope)
{
    const int headDim = 128;
    const int maxPos = 256;
    const float eps = 1e-5f;
    const uint64_t qSize = (uint64_t)numHeads * headDim;
    const uint64_t kvSize = (uint64_t)numKvHeads * headDim;
    const uint64_t qkvW = qSize + 2 * kvSize;

    std::mt19937 rng(7000 + N * 19 + numHeads * 7 + (partialRope ? 101 : 0));
    std::normal_distribution<float> nd(0.0f, 1.1f);

    const uint64_t qkvSz[] = {qkvW, (uint64_t)N};
    const uint64_t wSz[] = {headDim};
    const uint64_t posSz[] = {(uint64_t)N};
    const uint64_t csSz[] = {headDim, maxPos};
    const uint64_t qSz[] = {qSize, (uint64_t)N};
    const uint64_t kvSz[] = {kvSize, (uint64_t)N};

    test::Tensor<uint16_t, 2> qkv(qkvSz), cosSin(csSz), outQ(qSz), outK(kvSz), outV(kvSz);
    test::Tensor<uint16_t, 1> qNormW(wSz), kNormW(wSz);
    test::Tensor<int32_t, 1> positions(posSz);

    for (size_t i = 0; i < (size_t)N * qkvW; i++)
        qkv.Data()[i] = FloatToBf16Rhne(nd(rng));
    for (int d = 0; d < headDim; d++)
    {
        qNormW.Data()[d] = FloatToBf16Rhne(1.0f + 0.25f * nd(rng));
        kNormW.Data()[d] = FloatToBf16Rhne(1.0f + 0.25f * nd(rng));
    }
    for (int t = 0; t < N; t++)
        positions.Data()[t] = (t == 0 && N > 2) ? -3 : ((t == N - 1 && N > 2) ? maxPos + 5 : (t * 17) % maxPos);
    const int activeAngles = partialRope ? 32 : 64;
    for (int p = 0; p < maxPos; p++)
    {
        for (int c = 0; c < 64; c++)
        {
            const double angle = (c < activeAngles) ? (p * std::pow(10000.0, -2.0 * c / headDim)) : 0.0;
            cosSin.Data()[p * headDim + c] = FloatToBf16Rhne((float)std::cos(angle));
            cosSin.Data()[p * headDim + 64 + c] = FloatToBf16Rhne((float)std::sin(angle));
        }
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(5), outs(3);
    std::vector<tpc_lib_api::TensorAccessPattern> inAp(5), outAp(3);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    in.maxAvailableTpc = 24;
    strcpy(in.guid.name, Lfm3QkvNormRopeGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 5;
    in.outputTensors = outs.data();
    in.outputTensorNr = 3;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, qkv);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, qNormW);
    Describe(&ins[2], tpc_lib_api::DATA_BF16, kNormW);
    Describe(&ins[3], tpc_lib_api::DATA_I32, positions);
    Describe(&ins[4], tpc_lib_api::DATA_BF16, cosSin);
    Describe(&outs[0], tpc_lib_api::DATA_BF16, outQ);
    Describe(&outs[1], tpc_lib_api::DATA_BF16, outK);
    Describe(&outs[2], tpc_lib_api::DATA_BF16, outV);

    Lfm3QkvNormRopeGaudi2::Params p = {eps, numHeads, numKvHeads};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = inAp.data();
    inst.outputTensorAccessPattern = outAp.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("lfm3_qkv_norm_rope instantiate failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {qkv.GetTensorDescriptor(), qNormW.GetTensorDescriptor(),
                                      kNormW.GetTensorDescriptor(), positions.GetTensorDescriptor(),
                                      cosSin.GetTensorDescriptor(), outQ.GetTensorDescriptor(),
                                      outK.GetTensorDescriptor(), outV.GetTensorDescriptor()};
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    int vErr = 0, rotErr = 0;
    double maxErr = 0.0, maxRef = 0.0;
    auto bf16Ulp = [](double v) { return std::max(1e-6, std::fabs(v) * (1.0 / 64.0)); };
    auto checkHead = [&](const uint16_t* src, const uint16_t* nw, const uint16_t* got, int pos) {
        double sumSq = 0.0;
        double x[128];
        for (int d = 0; d < 128; d++)
        {
            x[d] = bf16ToFloat(src[d]);
            sumSq += x[d] * x[d];
        }
        const double invRms = 1.0 / std::sqrt(sumSq / 128.0 + eps);
        double y[128];
        for (int d = 0; d < 128; d++)
            y[d] = bf16ToFloat(FloatToBf16Rhne((float)(x[d] * invRms * bf16ToFloat(nw[d]))));
        for (int c = 0; c < 64; c++)
        {
            const double cv = bf16ToFloat(cosSin.Data()[pos * 128 + c]);
            const double sv = bf16ToFloat(cosSin.Data()[pos * 128 + 64 + c]);
            const double ref0 = y[c] * cv - y[c + 64] * sv;
            const double ref1 = y[c + 64] * cv + y[c] * sv;
            const double r0F = bf16ToFloat(FloatToBf16Rhne((float)ref0));
            const double r1F = bf16ToFloat(FloatToBf16Rhne((float)ref1));
            const double g0 = bf16ToFloat(got[c]);
            const double g1 = bf16ToFloat(got[c + 64]);
            if (!std::isfinite(g0) || !std::isfinite(g1))
            {
                rotErr++;
                continue;
            }
            const double e0 = std::fabs(g0 - r0F);
            const double e1 = std::fabs(g1 - r1F);
            const double tol0 = bf16Ulp(y[c]) * std::fabs(cv) + bf16Ulp(y[c + 64]) * std::fabs(sv) + bf16Ulp(r0F) + 1e-6;
            const double tol1 = bf16Ulp(y[c + 64]) * std::fabs(cv) + bf16Ulp(y[c]) * std::fabs(sv) + bf16Ulp(r1F) + 1e-6;
            maxErr = std::max({maxErr, e0, e1});
            maxRef = std::max({maxRef, std::fabs(r0F), std::fabs(r1F)});
            if (e0 > tol0 || e1 > tol1)
                rotErr++;
        }
    };
    for (int t = 0; t < N; t++)
    {
        int pos = positions.Data()[t];
        pos = std::max(0, std::min(maxPos - 1, pos));
        const uint16_t* row = &qkv.Data()[(size_t)t * qkvW];
        for (int h = 0; h < numHeads; h++)
            checkHead(&row[h * 128], qNormW.Data(), &outQ.Data()[(size_t)t * qSize + h * 128], pos);
        for (int kh = 0; kh < numKvHeads; kh++)
        {
            checkHead(&row[qSize + kh * 128], kNormW.Data(), &outK.Data()[(size_t)t * kvSize + kh * 128], pos);
            const uint16_t* srcV = &row[qSize + kvSize + kh * 128];
            const uint16_t* gotV = &outV.Data()[(size_t)t * kvSize + kh * 128];
            for (int d = 0; d < 128; d++)
                if (gotV[d] != srcV[d])
                    vErr++;
        }
    }
    const double rel = maxErr / std::max(maxRef, 1e-12);
    const bool ok = (vErr == 0) && (rotErr == 0) && (rel < 1e-2);
    printf("lfm3_qkv_norm_rope(N=%d,H=%d,KV=%d,partial=%d) | cyc=%u | v_err=%d rot_err=%d rel=%.2e -> %s\n",
           N, numHeads, numKvHeads, partialRope ? 1 : 0, cyc, vErr, rotErr, rel, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestLfm3AttnGateF8(int H, int M, bool extremeEdge = false)
{
    const float fp8Max = 240.0f;
    const uint64_t D = (uint64_t)H * 128;
    std::mt19937 rng(8100 + H * 13 + M * 31);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    const uint64_t matSz[] = {D, (uint64_t)M};
    const uint64_t gSz[] = {(uint64_t)H, (uint64_t)M};
    const uint64_t scSz[] = {1, (uint64_t)M};

    test::Tensor<uint16_t, 2> attnOut(matSz), gate(gSz);
    test::Tensor<uint8_t, 2> outF8(matSz);
    test::Tensor<float, 2> outSc(scSz);

    for (size_t i = 0; i < (size_t)M * D; i++)
        attnOut.Data()[i] = FloatToBf16Rhne(nd(rng));
    for (size_t i = 0; i < (size_t)M * H; i++)
        gate.Data()[i] = FloatToBf16Rhne(nd(rng));
    if (extremeEdge && M >= 2)
    {
        for (size_t d = 0; d < D; d++)
            attnOut.Data()[d] = FloatToBf16Rhne(0.0f);  // zero row 0
        for (int h = 0; h < H; h++)
            gate.Data()[H + h] = FloatToBf16Rhne((h % 2 == 0) ? -100.0f : 100.0f);
    }

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(2), outs(2);
    std::vector<tpc_lib_api::TensorAccessPattern> inAp(2), outAp(2);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    in.maxAvailableTpc = 24;
    strcpy(in.guid.name, Lfm3AttnGateF8Gaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 2;
    in.outputTensors = outs.data();
    in.outputTensorNr = 2;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, attnOut);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, gate);
    Describe(&outs[0], tpc_lib_api::DATA_F8_143, outF8);
    Describe(&outs[1], tpc_lib_api::DATA_F32, outSc);

    Lfm3AttnGateF8Gaudi2::Params p = {fp8Max};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = inAp.data();
    inst.outputTensorAccessPattern = outAp.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("lfm3_attn_gate_f8 instantiate failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {attnOut.GetTensorDescriptor(), gate.GetTensorDescriptor(),
                                      outF8.GetTensorDescriptor(), outSc.GetTensorDescriptor()};
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    double errF8 = 0.0, refY = 0.0, errSc = 0.0;
    int nonFinite = 0;
    for (int m = 0; m < M; m++)
    {
        std::vector<double> y(D);
        double amax = 0.0;
        for (int h = 0; h < H; h++)
        {
            const double sg = bf16ToFloat(FloatToBf16Rhne((float)RefSigmoid(bf16ToFloat(gate.Data()[m * H + h]))));
            for (int d = 0; d < 128; d++)
            {
                const size_t idx = (size_t)h * 128 + d;
                y[idx] = bf16ToFloat(FloatToBf16Rhne((float)(bf16ToFloat(attnOut.Data()[(size_t)m * D + idx]) * sg)));
                amax = std::max(amax, std::fabs(y[idx]));
                refY = std::max(refY, std::fabs(y[idx]));
            }
        }
        const double refSc = (amax + 1e-8) / fp8Max;
        const double gotSc = outSc.Data()[m];
        if (!std::isfinite(gotSc) || gotSc <= 0.0)
        {
            nonFinite++;
            continue;
        }
        errSc = std::max(errSc, std::fabs(gotSc - refSc) / refSc);
        for (size_t d = 0; d < D; d++)
        {
            const double gotV = F8ToF64(outF8.Data()[(size_t)m * D + d]) * gotSc;
            if (!std::isfinite(gotV))
                nonFinite++;
            else
                errF8 = std::max(errF8, std::fabs(gotV - y[d]));
        }
    }
    const double relF8 = errF8 / std::max(refY, 1e-12);
    const bool ok = (nonFinite == 0) && (errSc < 1e-3) && (relF8 < 0.08);
    printf("lfm3_attn_gate_f8(H=%d,M=%d) | cyc=%u | nf=%d sc_rel=%.2e f8_rel=%.2e -> %s\n",
           H, M, cyc, nonFinite, errSc, relF8, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int TestLfm3GqaDecodeAttn(int B, int H, int Hkv, int cacheLen, int qPos, int slidingWindow, bool hasGate)
{
    const int headDim = 128;
    const float scale = 1.0f / std::sqrt((float)headDim);
    std::mt19937 rng(9200 + B * 17 + qPos * 13 + slidingWindow * 7 + (hasGate ? 3 : 0));
    std::normal_distribution<float> nd(0.0f, 0.7f);

    const uint64_t qSz[] = {(uint64_t)H * headDim, (uint64_t)B};
    const uint64_t kvSz[] = {(uint64_t)Hkv * headDim, (uint64_t)B};
    const uint64_t cacheSz[] = {headDim, (uint64_t)cacheLen, (uint64_t)Hkv, (uint64_t)B};
    const uint64_t posSz[] = {(uint64_t)B};
    const uint64_t gateSz[] = {(uint64_t)H, (uint64_t)B};

    test::Tensor<uint16_t, 2> q(qSz), kNew(kvSz), vNew(kvSz), gate(gateSz), out(qSz);
    test::Tensor<uint16_t, 4> kCache(cacheSz), vCache(cacheSz);
    test::Tensor<int32_t, 1> positions(posSz);

    for (size_t i = 0; i < (size_t)B * H * headDim; i++)
        q.Data()[i] = FloatToBf16Rhne(nd(rng));
    for (size_t i = 0; i < (size_t)B * Hkv * headDim; i++)
    {
        kNew.Data()[i] = FloatToBf16Rhne(nd(rng));
        vNew.Data()[i] = FloatToBf16Rhne(nd(rng));
    }
    for (size_t i = 0; i < (size_t)B * Hkv * cacheLen * headDim; i++)
    {
        kCache.Data()[i] = FloatToBf16Rhne(nd(rng));
        vCache.Data()[i] = FloatToBf16Rhne(nd(rng));
    }
    for (size_t i = 0; i < (size_t)B * H; i++)
        gate.Data()[i] = FloatToBf16Rhne(nd(rng));
    for (int b = 0; b < B; b++)
        positions.Data()[b] = (qPos < 0) ? qPos : std::max(0, qPos - b * 3);

    tpc_lib_api::HabanaKernelParams in = {};
    tpc_lib_api::HabanaKernelInstantiation inst = {};
    std::vector<tpc_lib_api::Tensor> ins(7), outs(1);
    std::vector<tpc_lib_api::TensorAccessPattern> inAp(7), outAp(1);
    std::vector<char> elf(1 << 20);
    in.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    in.maxAvailableTpc = 24;
    strcpy(in.guid.name, Lfm3GqaDecodeAttnGaudi2::kGuid);
    in.inputTensors = ins.data();
    in.inputTensorNr = 7;
    in.outputTensors = outs.data();
    in.outputTensorNr = 1;
    Describe(&ins[0], tpc_lib_api::DATA_BF16, q);
    Describe(&ins[1], tpc_lib_api::DATA_BF16, kCache);
    Describe(&ins[2], tpc_lib_api::DATA_BF16, vCache);
    Describe(&ins[3], tpc_lib_api::DATA_BF16, kNew);
    Describe(&ins[4], tpc_lib_api::DATA_BF16, vNew);
    Describe(&ins[5], tpc_lib_api::DATA_I32, positions);
    Describe(&ins[6], tpc_lib_api::DATA_BF16, gate);
    Describe(&outs[0], tpc_lib_api::DATA_BF16, out);

    Lfm3GqaDecodeAttnGaudi2::Params p = {scale, slidingWindow, hasGate ? 1 : 0};
    in.nodeParams.nodeParams = &p;
    in.nodeParams.nodeParamsSize = sizeof(p);
    inst.inputTensorAccessPattern = inAp.data();
    inst.outputTensorAccessPattern = outAp.data();
    inst.kernel.kernelElf = elf.data();
    inst.kernel.elfSize = elf.size();
    if (InstantiateTpcKernel(&in, &inst) != tpc_lib_api::GLUE_SUCCESS)
    {
        printf("lfm3_gqa_decode_attn instantiate failed\n");
        return 1;
    }

    std::vector<TensorDesc2> descs = {q.GetTensorDescriptor(), kCache.GetTensorDescriptor(),
                                      vCache.GetTensorDescriptor(), kNew.GetTensorDescriptor(),
                                      vNew.GetTensorDescriptor(), positions.GetTensorDescriptor(),
                                      gate.GetTensorDescriptor(), out.GetTensorDescriptor()};
    VPEStats st;
    const unsigned cyc = tpc_tests::RunSimulation(in, inst, descs, st);

    const int G = H / Hkv;
    double maxErr = 0.0, maxRef = 0.0;
    int nonFinite = 0;
    for (int b = 0; b < B; b++)
    {
        const int qp = std::max(0, positions.Data()[b]);
        int sp = (slidingWindow > 0 && qp >= slidingWindow) ? (qp - slidingWindow + 1) : 0;
        if (qp - sp >= cacheLen)
            sp = qp - cacheLen + 1;
        for (int h = 0; h < H; h++)
        {
            const int kh = h / G;
            const uint16_t* qPtr = &q.Data()[((size_t)b * H + h) * headDim];
            const int len = qp - sp + 1;
            std::vector<double> scores(len);
            double m = -1e30;
            for (int idx = 0; idx < len; idx++)
            {
                const int pos = sp + idx;
                const uint16_t* kPtr = (pos == qp)
                    ? &kNew.Data()[((size_t)b * Hkv + kh) * headDim]
                    : &kCache.Data()[((((size_t)b * Hkv + kh) * cacheLen) + (pos % cacheLen)) * headDim];
                double dot = 0.0;
                for (int d = 0; d < headDim; d++)
                    dot += (double)bf16ToFloat(qPtr[d]) * (double)bf16ToFloat(kPtr[d]);
                scores[idx] = dot * scale;
                m = std::max(m, scores[idx]);
            }
            double l = 0.0;
            for (int idx = 0; idx < len; idx++)
            {
                scores[idx] = std::exp(scores[idx] - m);
                l += scores[idx];
            }
            const double sg = hasGate
                ? (double)bf16ToFloat(FloatToBf16Rhne((float)RefSigmoid(bf16ToFloat(gate.Data()[b * H + h]))))
                : 1.0;
            const uint16_t* gotPtr = &out.Data()[((size_t)b * H + h) * headDim];
            for (int d = 0; d < headDim; d++)
            {
                double acc = 0.0;
                for (int idx = 0; idx < len; idx++)
                {
                    const int pos = sp + idx;
                    const uint16_t* vPtr = (pos == qp)
                        ? &vNew.Data()[((size_t)b * Hkv + kh) * headDim]
                        : &vCache.Data()[((((size_t)b * Hkv + kh) * cacheLen) + (pos % cacheLen)) * headDim];
                    acc += scores[idx] * (double)bf16ToFloat(vPtr[d]);
                }
                const double ref = (acc / l) * sg;
                const double got = bf16ToFloat(gotPtr[d]);
                if (!std::isfinite(got))
                    nonFinite++;
                else
                    maxErr = std::max(maxErr, std::fabs(got - ref));
                maxRef = std::max(maxRef, std::fabs(ref));
            }
        }
    }
    const double rel = maxErr / std::max(maxRef, 1e-12);
    const bool ok = (nonFinite == 0) && (rel < 1.2e-2);
    printf("lfm3_gqa_decode_attn(B=%d,H=%d,KV=%d,pos=%d,win=%d,gate=%d) | cyc=%u | nf=%d rel=%.2e -> %s\n",
           B, H, Hkv, qPos, slidingWindow, hasGate ? 1 : 0, cyc, nonFinite, rel, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
}  // namespace

int main()
{
    int rc = 0;
    rc |= TestAddRmsNormF8(64, 2, false, false);    // min dim, tail-only
    rc |= TestAddRmsNormF8(128, 2, true, true);     // 128-only tail
    rc |= TestAddRmsNormF8(5120, 2, true, false);   // hoist_w=1, F32w, 3-out
    rc |= TestAddRmsNormF8(5120, 1, true, false);   // hoist_w=0, F32w, 3-out
    rc |= TestAddRmsNormF8(5120, 2, true, true);    // hoist_w=1, F32w, 4-out
    rc |= TestAddRmsNormF8(7680, 2, true, false);   // max F32w VLM hoist limit
    rc |= TestAddRmsNormF8(8192, 2, true, false);   // hoist_w=0 (exceeds F32w VLM hoist limit), 3-out
    rc |= TestAddRmsNormF8(12288, 1, false, false); // max RMSNorm dim (48 KiB VLM)
    rc |= TestAddRmsNormF8(2048, 2, false, false);  // hoist_w=1, BF16w, 3-out
    rc |= TestAddRmsNormF8(2048, 1, false, true);   // hoist_w=0, BF16w, 4-out
    rc |= TestAddRmsNormF8(192, 2, false, true, /*zeroRow0=*/true);
    rc |= TestAddRmsNormF8(192, 1, true, true);     // tail + hoist_w=0

    rc |= TestSandwichRmsNormF8(64, 2);
    rc |= TestSandwichRmsNormF8(2048, 2);           // hoist_w=1
    rc |= TestSandwichRmsNormF8(2048, 1);           // hoist_w=0
    rc |= TestSandwichRmsNormF8(7680, 2);           // max sandwich VLM hoist limit
    rc |= TestSandwichRmsNormF8(8192, 2);           // hoist_w=0 (exceeds sandwich hoist limit)
    rc |= TestSandwichRmsNormF8(192, 2);
    rc |= TestSandwichRmsNormF8(192, 1);

    rc |= TestSiluMulF8(64, 2);
    rc |= TestSiluMulF8(7680, 2);
    rc |= TestSiluMulF8(17408, 2);
    rc |= TestSiluMulF8(192, 2);
    rc |= TestSiluMulF8(320, 2);
    rc |= TestSiluMulF8(28672, 1);  // max VLM capacity (56 KiB)

    rc |= TestGdnPrepDecode(16, 48, 2, 0, 0, 1, false);
    rc |= TestGdnPrepDecode(4, 12, 3, 1, 1, 2, true);   // permuted + sentinel (-1)

    rc |= TestGdnGatedRmsNormF8(1, 2, 0);    // min HV, silu
    rc |= TestGdnGatedRmsNormF8(48, 2, 0);   // Qwen3.5 HV=48, silu
    rc |= TestGdnGatedRmsNormF8(5, 2, 0);    // odd HV tail, silu
    rc |= TestGdnGatedRmsNormF8(128, 1, 0);  // max HV, silu
    rc |= TestGdnGatedRmsNormF8(32, 1, 1);   // Qwen4 HV=32 B=1, sigmoid
    rc |= TestGdnGatedRmsNormF8(32, 2, 1);   // Qwen4 HV=32 B=2, sigmoid
    rc |= TestGdnGatedRmsNormF8(32, 4, 1);   // Qwen4 HV=32 B=4, sigmoid
    rc |= TestGdnGatedRmsNormF8(32, 8, 1);   // Qwen4 HV=32 B=8, sigmoid
    rc |= TestGdnGatedRmsNormF8(5, 2, 1);    // odd HV tail, sigmoid

    rc |= TestLfm3ShortConvDecode(2048, 3, 7, 6, 0);
    rc |= TestLfm3ShortConvDecode(256, 2, 4, 6, 1);
    rc |= TestLfm3ShortConvDecode(64, 2, 2, 1, 1);  // min K=2, min D=64

    rc |= TestQwen4HcGateMixF8(64, 4, 2);    // tail-only (H=64)
    rc |= TestQwen4HcGateMixF8(192, 4, 2);   // 128 + 64 tail
    rc |= TestQwen4HcGateMixF8(2048, 4, 2);  // Qwen4 production shape
    rc |= TestQwen4HcGateMixF8(4096, 4, 1);  // max VLM capacity (8 KiB)

    rc |= TestQwen4MoeSoftmaxTopk(256, 8, 1, true);   // Qwen4 BF16 B=1
    rc |= TestQwen4MoeSoftmaxTopk(256, 8, 4, true);   // Qwen4 BF16 B=4
    rc |= TestQwen4MoeSoftmaxTopk(256, 8, 8, true);   // Qwen4 BF16 B=8
    rc |= TestQwen4MoeSoftmaxTopk(256, 8, 4, false);  // Qwen4 F32 B=4
    rc |= TestQwen4MoeSoftmaxTopkMasked(256, 8, 6, true);   // Qwen4 BF16 masked B=6
    rc |= TestQwen4MoeSoftmaxTopkMasked(256, 8, 6, false);  // Qwen4 F32 masked B=6

    rc |= TestQwen4QsaIndexerPrep(6, 1, 14, 128);  // T=1 (non-spec / MTP draft)
    rc |= TestQwen4QsaIndexerPrep(6, 2, 14, 128);  // T=2 (k=1 verify)
    rc |= TestQwen4QsaIndexerPrep(6, 3, 14, 128);  // T=3 (k=2 verify + 127->128 straddle)
    rc |= TestQwen4QsaIndexerPrep(8, 4, 18, 128);  // T=4 (k=3 verify + 127->128 straddle)

    rc |= TestQwen4QsaQkvNormRope(1, 16, 2, false);   // N=1 text-only
    rc |= TestQwen4QsaQkvNormRope(4, 16, 2, false);   // N=4 text-only
    rc |= TestQwen4QsaQkvNormRope(17, 16, 2, false);  // N=17 text-only
    rc |= TestQwen4QsaQkvNormRope(1, 16, 2, true);    // N=1 multimodal 3D M-RoPE
    rc |= TestQwen4QsaQkvNormRope(4, 16, 2, true);    // N=4 multimodal + clamp guards
    rc |= TestQwen4QsaQkvNormRope(17, 16, 2, true);   // N=17 multimodal mixed text/vision

    rc |= TestLfm3QkvNormRope(1, 16, 4, false);     // LFM3 sliding full RoPE B=1
    rc |= TestLfm3QkvNormRope(8, 16, 4, true);      // LFM3 full attn partial 0.5 RoPE B=8 + clamp guards
    rc |= TestLfm3AttnGateF8(1, 2, true);           // H=1 + zero row + extreme +/-100 gate
    rc |= TestLfm3AttnGateF8(16, 1);                // LFM3 H=16 B=1
    rc |= TestLfm3AttnGateF8(16, 8);                // LFM3 H=16 B=8
    rc |= TestLfm3AttnGateF8(15, 2);                // odd head count tail check
    rc |= TestLfm3AttnGateF8(64, 1);                // max H=64
    rc |= TestLfm3GqaDecodeAttn(1, 16, 4, 256, -1, 0, true);   // negative pos clamp guard
    rc |= TestLfm3GqaDecodeAttn(1, 16, 4, 1, 0, 0, true);      // min cache_len=1, pos=0
    rc |= TestLfm3GqaDecodeAttn(1, 16, 4, 256, 140, 0, true);  // multi-chunk full attention + sigmoid gate
    rc |= TestLfm3GqaDecodeAttn(2, 16, 4, 256, 300, 256, true); // ring wrap + sliding window=256
    rc |= TestLfm3GqaDecodeAttn(1, 8, 1, 64, 90, 0, false);    // G=8 max group + ring wrap without sliding window
    rc |= TestLfm3GqaDecodeAttn(1, 4, 4, 64, 30, 0, false);    // G=1 MHA
    rc |= TestLfm3GqaDecodeAttn(2, 16, 4, 128, 70, 0, false);  // ungated standard GQA-4
    return rc;
}
