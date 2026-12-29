// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gaudi2_fp8_ops_params.hpp"
#ifndef GAUDI2_FP8_OPS_PARAMS_ONLY
#include "tpc_kernel_lib_interface.h"
#endif

namespace gaudi2_fp8_params
{
struct Qwen4QsaIndexerPrepParams
{
    float eps;
    int attnBlockSize;
    int padSlotStart;
};

struct Qwen4QsaQkvNormRopeParams
{
    float eps;
    int numHeads;
    int numKvHeads;
    int mropeS1;
    int mropeS2;
};
}  // namespace gaudi2_fp8_params

#ifndef GAUDI2_FP8_OPS_PARAMS_ONLY

class Gaudi2AddRmsNormF8Gaudi2
{
public:
    static constexpr const char* kGuid = "gaudi2_add_rms_norm_f8_gaudi2";
    static constexpr int kMaxDim = 12288;
    using Params = gaudi2_fp8_params::AddRmsNormF8Params;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Gaudi2SandwichRmsNormF8Gaudi2
{
public:
    static constexpr const char* kGuid = "gaudi2_sandwich_rms_norm_f8_gaudi2";
    static constexpr int kMaxDim = 12288;
    using Params = gaudi2_fp8_params::AddRmsNormF8Params;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Gaudi2SiluMulF8Gaudi2
{
public:
    static constexpr const char* kGuid = "gaudi2_silu_mul_f8_gaudi2";
    static constexpr int kMaxDim = 28672;
    using Params = gaudi2_fp8_params::SiluMulF8Params;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class GdnPrepDecodeGaudi2
{
public:
    static constexpr const char* kGuid = "gdn_prep_decode_gaudi2";
    static constexpr int kHeadDim = 128;
    using Params = gaudi2_fp8_params::GdnPrepDecodeParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class GdnGatedRmsNormF8Gaudi2
{
public:
    static constexpr const char* kGuid = "gdn_gated_rms_norm_f8_gaudi2";
    static constexpr int kHeadDim = 128;
    static constexpr int kMaxValueHeads = 128;
    using Params = gaudi2_fp8_params::GdnGatedRmsNormF8Params;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Lfm3ShortConvDecodeGaudi2
{
public:
    static constexpr const char* kGuid = "lfm3_short_conv_decode_gaudi2";
    using Params = gaudi2_fp8_params::Lfm3ShortConvDecodeParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Lfm3QkvNormRopeGaudi2
{
public:
    static constexpr const char* kGuid = "lfm3_qkv_norm_rope_gaudi2";
    static constexpr int kHeadDim = 128;
    using Params = gaudi2_fp8_params::Lfm3QkvNormRopeParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Lfm3AttnGateF8Gaudi2
{
public:
    static constexpr const char* kGuid = "lfm3_attn_gate_f8_gaudi2";
    static constexpr int kHeadDim = 128;
    static constexpr int kMaxHeads = 64;
    using Params = gaudi2_fp8_params::Lfm3AttnGateF8Params;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Lfm3GqaDecodeAttnGaudi2
{
public:
    static constexpr const char* kGuid = "lfm3_gqa_decode_attn_gaudi2";
    static constexpr int kHeadDim = 128;
    static constexpr int kMaxGroup = 8;
    static constexpr int kMaxHeads = 64;
    using Params = gaudi2_fp8_params::Lfm3GqaDecodeAttnParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4HcCombineNormGaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_hc_combine_norm_gaudi2";
    static constexpr int kMaxHidden = 4096;
    using Params = gaudi2_fp8_params::Qwen4HcCombineNormParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4HcGateMixGaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_hc_gate_mix_gaudi2";
    using Params = gaudi2_fp8_params::Qwen4HcGateMixParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4HcGateMixF8Gaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_hc_gate_mix_f8_gaudi2";
    static constexpr int kMaxHidden = 4096;
    using Params = gaudi2_fp8_params::Qwen4HcGateMixF8Params;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4MoeSoftmaxTopkGaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_moe_softmax_topk_gaudi2";
    static constexpr int kMaxExperts = 256;
    static constexpr int kMaxTopK = 16;
    using Params = gaudi2_fp8_params::Qwen4MoeSoftmaxTopkParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4MoeSoftmaxTopkMaskedGaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_moe_softmax_topk_masked_gaudi2";
    static constexpr int kMaxExperts = 256;
    static constexpr int kMaxTopK = 16;
    using Params = gaudi2_fp8_params::Qwen4MoeSoftmaxTopkParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class GdnPrepVerifyGaudi2
{
public:
    static constexpr const char* kGuid = "gdn_prep_verify_gaudi2";
    static constexpr int kHeadDim = 128;
    using Params = gaudi2_fp8_params::GdnPrepVerifyParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4QsaIndexerPrepGaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_qsa_indexer_prep_gaudi2";
    static constexpr int kHeadDim = 128;
    static constexpr int kRingCap = 8;
    static constexpr int kRotaryDim = 64;
    using Params = gaudi2_fp8_params::Qwen4QsaIndexerPrepParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4QsaQkvNormRopeGaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_qsa_qkv_norm_rope_gaudi2";
    static constexpr int kHeadDim = 256;
    static constexpr int kRotaryDim = 64;
    using Params = gaudi2_fp8_params::Qwen4QsaQkvNormRopeParams;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};
#endif
