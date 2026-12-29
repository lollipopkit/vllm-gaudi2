// SPDX-License-Identifier: Apache-2.0
// Shared parameter POD structs between Gaudi2 FP8/GDN/LFM3 TPC glue code and PT2 custom ops.
#pragma once

namespace gaudi2_fp8_params
{
struct AddRmsNormF8Params
{
    float eps;
    float fp8Max;
};

struct SiluMulF8Params
{
    float fp8Max;
};

struct GdnPrepDecodeParams
{
    int convColOffset;
    int hasBias;
};

struct GdnGatedRmsNormF8Params
{
    float eps;
    float fp8Max;
    int useSigmoid;
};

struct Lfm3ShortConvDecodeParams
{
    int hasBias;
};

struct Lfm3QkvNormRopeParams
{
    float eps;
    int numHeads;
    int numKvHeads;
};

struct Lfm3AttnGateF8Params
{
    float fp8Max;
};

struct Lfm3GqaDecodeAttnParams
{
    float scale;
    int slidingWindow;
    int hasGate;
};

struct Qwen4HcCombineNormParams
{
    float eps;
    int hcCount;
    int hasInjection;
};

struct Qwen4HcGateMixParams
{
    int hcCount;
};

struct Qwen4HcGateMixF8Params
{
    int hcCount;
    float fp8Max;
};

struct Qwen4MoeSoftmaxTopkParams
{
    int topK;
};

struct GdnPrepVerifyParams
{
    float scale;
    int hasBias;
};
}  // namespace gaudi2_fp8_params
