// SPDX-License-Identifier: Apache-2.0
// PT2 custom ops running Gaudi2 FP8, Qwen3.8 GDN, and LFM3 ShortConv TPC kernels inside
// torch.compile(backend="hpu_backend"). Requires libgaudi2_tpc_proxy.so (or libgaudi2_tpc_kernels.so)
// on GC_KERNEL_PATH.
#include <torch/extension.h>

#include <cmath>
#include <limits>
#include <tuple>

#define GAUDI2_FP8_OPS_PARAMS_ONLY
#include "gaudi2_fp8_ops_gaudi2.hpp"
#include "hpu_custom_op_pt2.h"

namespace
{
// Keep all ops in the "custom_op" namespace so torch.compile(backend="hpu_backend")
// fuses them inside compiled graphs without eager fallbacks.
constexpr const char* kAddRmsNormF8Schema = "custom_op::gaudi2_add_rms_norm_f8";
constexpr const char* kAddRmsNormF8Bf16Schema = "custom_op::gaudi2_add_rms_norm_f8_bf16";
constexpr const char* kAddRmsNormF8Guid = "gaudi2_add_rms_norm_f8_gaudi2";

constexpr const char* kSandwichRmsNormF8Schema = "custom_op::gaudi2_sandwich_rms_norm_f8";
constexpr const char* kSandwichRmsNormF8Guid = "gaudi2_sandwich_rms_norm_f8_gaudi2";

constexpr const char* kSiluMulF8Schema = "custom_op::gaudi2_silu_mul_f8";
constexpr const char* kSiluMulF8Guid = "gaudi2_silu_mul_f8_gaudi2";

constexpr const char* kGdnPrepSchema = "custom_op::gdn_prep_decode";
constexpr const char* kGdnPrepGuid = "gdn_prep_decode_gaudi2";

constexpr const char* kGdnGatedRmsF8Schema = "custom_op::gdn_gated_rms_norm_f8";
constexpr const char* kGdnGatedRmsF8Guid = "gdn_gated_rms_norm_f8_gaudi2";

constexpr const char* kLfm3ShortConvSchema = "custom_op::lfm3_short_conv_decode";
constexpr const char* kLfm3ShortConvGuid = "lfm3_short_conv_decode_gaudi2";

constexpr const char* kQwen4HcCombineNormSchema = "custom_op::qwen4_hc_combine_norm";
constexpr const char* kQwen4HcCombineNormGuid = "qwen4_hc_combine_norm_gaudi2";

constexpr const char* kQwen4HcGateMixSchema = "custom_op::qwen4_hc_gate_mix";
constexpr const char* kQwen4HcGateMixGuid = "qwen4_hc_gate_mix_gaudi2";

constexpr const char* kQwen4HcGateMixF8Schema = "custom_op::qwen4_hc_gate_mix_f8";
constexpr const char* kQwen4HcGateMixF8Guid = "qwen4_hc_gate_mix_f8_gaudi2";

constexpr const char* kQwen4MoeSoftmaxTopkSchema = "custom_op::qwen4_moe_softmax_topk";
constexpr const char* kQwen4MoeSoftmaxTopkGuid = "qwen4_moe_softmax_topk_gaudi2";

constexpr const char* kQwen4MoeSoftmaxTopkMaskedSchema = "custom_op::qwen4_moe_softmax_topk_masked";
constexpr const char* kQwen4MoeSoftmaxTopkMaskedGuid = "qwen4_moe_softmax_topk_masked_gaudi2";

constexpr const char* kGdnPrepVerifySchema = "custom_op::gdn_prep_verify";
constexpr const char* kGdnPrepVerifyGuid = "gdn_prep_verify_gaudi2";

constexpr const char* kQwen4QsaIndexerPrepSchema = "custom_op::qwen4_qsa_indexer_prep";
constexpr const char* kQwen4QsaIndexerPrepGuid = "qwen4_qsa_indexer_prep_gaudi2";

constexpr const char* kQwen4QsaQkvNormRopeSchema = "custom_op::qwen4_qsa_qkv_norm_rope";
constexpr const char* kQwen4QsaQkvNormRopeGuid = "qwen4_qsa_qkv_norm_rope_gaudi2";

constexpr const char* kLfm3QkvNormRopeSchema = "custom_op::lfm3_qkv_norm_rope";
constexpr const char* kLfm3QkvNormRopeGuid = "lfm3_qkv_norm_rope_gaudi2";

constexpr const char* kLfm3AttnGateF8Schema = "custom_op::lfm3_attn_gate_f8";
constexpr const char* kLfm3AttnGateF8Guid = "lfm3_attn_gate_f8_gaudi2";

constexpr const char* kLfm3GqaDecodeAttnSchema = "custom_op::lfm3_gqa_decode_attn";
constexpr const char* kLfm3GqaDecodeAttnGuid = "lfm3_gqa_decode_attn_gaudi2";

constexpr int64_t kMaxRmsNormDim = 12288;
constexpr int64_t kMaxSiluMulDim = 28672;
constexpr int64_t kMaxGdnValueHeads = 128;

using gaudi2_fp8_params::AddRmsNormF8Params;
using gaudi2_fp8_params::GdnGatedRmsNormF8Params;
using gaudi2_fp8_params::GdnPrepDecodeParams;
using gaudi2_fp8_params::GdnPrepVerifyParams;
using gaudi2_fp8_params::Lfm3AttnGateF8Params;
using gaudi2_fp8_params::Lfm3GqaDecodeAttnParams;
using gaudi2_fp8_params::Lfm3QkvNormRopeParams;
using gaudi2_fp8_params::Lfm3ShortConvDecodeParams;
using gaudi2_fp8_params::Qwen4HcCombineNormParams;
using gaudi2_fp8_params::Qwen4HcGateMixF8Params;
using gaudi2_fp8_params::Qwen4HcGateMixParams;
using gaudi2_fp8_params::Qwen4MoeSoftmaxTopkParams;
using gaudi2_fp8_params::Qwen4QsaIndexerPrepParams;
using gaudi2_fp8_params::Qwen4QsaQkvNormRopeParams;
using gaudi2_fp8_params::SiluMulF8Params;

inline bool IsPosFinite(double v)
{
    return std::isfinite(v) && v > 0.0;
}

// ---- Output meta & param fillers ----

habana::PartialOutputMetaDataVector AddRmsNormF8OutputMeta(const at::Stack& inputs)
{
    const auto x = inputs[0].toTensor();  // [M, D]
    return {{c10::ScalarType::Float8_e4m3fn, {x.size(0), x.size(1)}},
            {c10::ScalarType::Float, {x.size(0), 1}},
            {c10::ScalarType::BFloat16, {x.size(0), x.size(1)}}};
}

habana::PartialOutputMetaDataVector AddRmsNormF8Bf16OutputMeta(const at::Stack& inputs)
{
    const auto x = inputs[0].toTensor();  // [M, D]
    return {{c10::ScalarType::Float8_e4m3fn, {x.size(0), x.size(1)}},
            {c10::ScalarType::Float, {x.size(0), 1}},
            {c10::ScalarType::BFloat16, {x.size(0), x.size(1)}},
            {c10::ScalarType::BFloat16, {x.size(0), x.size(1)}}};
}

std::shared_ptr<void> FillAddRmsNormF8Params(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(AddRmsNormF8Params);
    params->eps = static_cast<float>(inputs[3].toDouble());
    params->fp8Max = static_cast<float>(inputs[4].toDouble());
    return params;
}

std::shared_ptr<void> FillSandwichRmsNormF8Params(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(AddRmsNormF8Params);
    params->eps = static_cast<float>(inputs[4].toDouble());
    params->fp8Max = static_cast<float>(inputs[5].toDouble());
    return params;
}

habana::PartialOutputMetaDataVector SiluMulF8OutputMeta(const at::Stack& inputs)
{
    const auto gu = inputs[0].toTensor();  // [M, 2*N]
    return {{c10::ScalarType::Float8_e4m3fn, {gu.size(0), gu.size(1) / 2}},
            {c10::ScalarType::Float, {gu.size(0), 1}}};
}

std::shared_ptr<void> FillSiluMulF8Params(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(SiluMulF8Params);
    params->fp8Max = static_cast<float>(inputs[1].toDouble());
    return params;
}

habana::PartialOutputMetaDataVector GdnPrepOutputMeta(const at::Stack& inputs)
{
    const auto qkv = inputs[0].toTensor();   // [B, (2H + HV) * 128]
    const auto a_in = inputs[1].toTensor();  // [B, HV]
    const int64_t b = qkv.size(0);
    const int64_t hv = a_in.size(1);
    const int64_t total_heads = qkv.size(1) / 128;
    TORCH_CHECK(qkv.size(1) % 128 == 0 && total_heads > hv && ((total_heads - hv) % 2) == 0,
                "packed_qkv width must equal (2*H + HV) * 128 with H > 0");
    const int64_t h = (total_heads - hv) / 2;
    return {{c10::ScalarType::Float, {b, 2 * h, 128}},
            {c10::ScalarType::Float, {b, hv, 128}},
            {c10::ScalarType::Float, {b, hv}},
            {c10::ScalarType::Float, {b, hv}},
            {c10::ScalarType::Float, {b, h}}};
}

std::shared_ptr<void> FillGdnPrepParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(GdnPrepDecodeParams);
    params->convColOffset = static_cast<int>(inputs[9].toInt());
    params->hasBias = static_cast<int>(inputs[10].toInt());
    return params;
}

habana::PartialOutputMetaDataVector GdnGatedRmsF8OutputMeta(const at::Stack& inputs)
{
    const auto z = inputs[1].toTensor();  // [B, HV*128]
    return {{c10::ScalarType::Float8_e4m3fn, {z.size(0), z.size(1)}},
            {c10::ScalarType::Float, {z.size(0), 1}}};
}

std::shared_ptr<void> FillGdnGatedRmsF8Params(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(GdnGatedRmsNormF8Params);
    params->eps = static_cast<float>(inputs[3].toDouble());
    params->fp8Max = static_cast<float>(inputs[4].toDouble());
    params->useSigmoid = inputs[5].toInt() != 0 ? 1 : 0;
    return params;
}

habana::PartialOutputMetaDataVector Lfm3ShortConvOutputMeta(const at::Stack& inputs)
{
    const auto bcx = inputs[0].toTensor();   // [B, 3*D]
    const auto taps = inputs[3].toTensor();  // [K, D]
    TORCH_CHECK(taps.dim() == 2 && taps.size(0) >= 2, "taps must be [K, D] with K >= 2");
    return {{c10::ScalarType::BFloat16, {bcx.size(0), taps.size(1)}},
            {c10::ScalarType::BFloat16, {bcx.size(0), taps.size(0) - 1, taps.size(1)}}};
}

std::shared_ptr<void> FillLfm3ShortConvParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Lfm3ShortConvDecodeParams);
    params->hasBias = static_cast<int>(inputs[5].toInt());
    return params;
}

habana::PartialOutputMetaDataVector Qwen4HcCombineNormOutputMeta(const at::Stack& inputs)
{
    const auto res = inputs[0].toTensor();  // [B, HC*H]
    return {{c10::ScalarType::BFloat16, {res.size(0), res.size(1)}},
            {c10::ScalarType::BFloat16, {res.size(0), res.size(1)}}};
}

std::shared_ptr<void> FillQwen4HcCombineNormParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Qwen4HcCombineNormParams);
    params->eps = static_cast<float>(inputs[4].toDouble());
    params->hcCount = static_cast<int>(inputs[5].toInt());
    params->hasInjection = inputs[6].toInt() != 0 ? 1 : 0;
    return params;
}

habana::PartialOutputMetaDataVector Qwen4HcGateMixOutputMeta(const at::Stack& inputs)
{
    const auto xn = inputs[0].toTensor();  // [B, HC*H]
    const int64_t hc = inputs[2].toInt();
    return {{c10::ScalarType::BFloat16, {xn.size(0), xn.size(1) / hc}}};
}

std::shared_ptr<void> FillQwen4HcGateMixParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Qwen4HcGateMixParams);
    params->hcCount = static_cast<int>(inputs[2].toInt());
    return params;
}

habana::PartialOutputMetaDataVector Qwen4HcGateMixF8OutputMeta(const at::Stack& inputs)
{
    const auto xn = inputs[0].toTensor();  // [B, HC*H]
    const int64_t hc = inputs[2].toInt();
    const int64_t h = xn.size(1) / hc;
    return {{c10::ScalarType::Float8_e4m3fn, {xn.size(0), h}},
            {c10::ScalarType::Float, {xn.size(0), 1}},
            {c10::ScalarType::BFloat16, {xn.size(0), h}}};
}

std::shared_ptr<void> FillQwen4HcGateMixF8Params(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Qwen4HcGateMixF8Params);
    params->hcCount = static_cast<int>(inputs[2].toInt());
    params->fp8Max = static_cast<float>(inputs[3].toDouble());
    return params;
}

habana::PartialOutputMetaDataVector Qwen4MoeSoftmaxTopkOutputMeta(const at::Stack& inputs)
{
    const auto logits = inputs[0].toTensor();  // [B, E]
    const int64_t k = inputs[1].toInt();
    return {{c10::ScalarType::Int, {logits.size(0), k}},
            {c10::ScalarType::Float, {logits.size(0), k}}};
}

std::shared_ptr<void> FillQwen4MoeSoftmaxTopkParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Qwen4MoeSoftmaxTopkParams);
    params->topK = static_cast<int>(inputs[1].toInt());
    return params;
}

habana::PartialOutputMetaDataVector Qwen4MoeSoftmaxTopkMaskedOutputMeta(const at::Stack& inputs)
{
    const auto logits = inputs[0].toTensor();  // [B, E]
    const int64_t k = inputs[2].toInt();
    return {{c10::ScalarType::Int, {logits.size(0), k}},
            {c10::ScalarType::Float, {logits.size(0), k}}};
}

std::shared_ptr<void> FillQwen4MoeSoftmaxTopkMaskedParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Qwen4MoeSoftmaxTopkParams);
    params->topK = static_cast<int>(inputs[2].toInt());
    return params;
}

habana::PartialOutputMetaDataVector GdnPrepVerifyOutputMeta(const at::Stack& inputs)
{
    const auto qkv = inputs[0].toTensor();  // [B, T, W]
    const auto a = inputs[1].toTensor();    // [B, T, HV]
    const int64_t b = qkv.size(0);
    const int64_t t = qkv.size(1);
    const int64_t hv = a.size(2);
    const int64_t total_heads = qkv.size(2) / 128;
    TORCH_CHECK(qkv.size(2) % 128 == 0 && total_heads > hv && ((total_heads - hv) % 2) == 0,
                "packed_qkv width must equal (2*H + HV) * 128 with H > 0");
    const int64_t h = (total_heads - hv) / 2;
    return {{c10::ScalarType::Float, {b, t, h, 2, 128}},
            {c10::ScalarType::Float, {b, t, hv, 128}},
            {c10::ScalarType::Float, {b, t, hv}},
            {c10::ScalarType::Float, {b, t, hv}},
            {c10::ScalarType::Float, {b, t, h}}};
}

std::shared_ptr<void> FillGdnPrepVerifyParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(GdnPrepVerifyParams);
    params->scale = static_cast<float>(inputs[10].toDouble());
    params->hasBias = inputs[11].toInt() != 0 ? 1 : 0;
    return params;
}

habana::PartialOutputMetaDataVector Qwen4QsaIndexerPrepOutputMeta(const at::Stack& inputs)
{
    const auto raw_k = inputs[0].toTensor();  // [B, T, 128]
    const int64_t b = raw_k.size(0);
    const int64_t t = raw_k.size(1);
    return {{c10::ScalarType::Int, {b * t}},
            {c10::ScalarType::Int, {b}},
            {c10::ScalarType::BFloat16, {b, 128}}};
}

std::shared_ptr<void> FillQwen4QsaIndexerPrepParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Qwen4QsaIndexerPrepParams);
    params->eps = static_cast<float>(inputs[6].toDouble());
    params->attnBlockSize = static_cast<int>(inputs[7].toInt());
    params->padSlotStart = static_cast<int>(inputs[8].toInt());
    return params;
}

habana::PartialOutputMetaDataVector Qwen4QsaQkvNormRopeOutputMeta(const at::Stack& inputs)
{
    const auto qkv = inputs[0].toTensor();  // [N, (2*num_heads + 2*num_kv_heads) * 256]
    const int64_t n = qkv.size(0);
    const int64_t num_heads = inputs[6].toInt();
    const int64_t num_kv_heads = inputs[7].toInt();
    const int64_t q_size = num_heads * 256;
    const int64_t kv_size = num_kv_heads * 256;
    return {{c10::ScalarType::BFloat16, {n, q_size}},
            {c10::ScalarType::BFloat16, {n, kv_size}},
            {c10::ScalarType::BFloat16, {n, kv_size}},
            {c10::ScalarType::BFloat16, {n, q_size}}};
}

std::shared_ptr<void> FillQwen4QsaQkvNormRopeParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Qwen4QsaQkvNormRopeParams);
    params->eps = static_cast<float>(inputs[5].toDouble());
    params->numHeads = static_cast<int>(inputs[6].toInt());
    params->numKvHeads = static_cast<int>(inputs[7].toInt());
    params->mropeS1 = static_cast<int>(inputs[8].toInt());
    params->mropeS2 = static_cast<int>(inputs[9].toInt());
    return params;
}

habana::PartialOutputMetaDataVector Lfm3QkvNormRopeOutputMeta(const at::Stack& inputs)
{
    const auto qkv = inputs[0].toTensor();
    const int64_t n = qkv.size(0);
    const int64_t num_heads = inputs[6].toInt();
    const int64_t num_kv_heads = inputs[7].toInt();
    return {{c10::ScalarType::BFloat16, {n, num_heads * 128}},
            {c10::ScalarType::BFloat16, {n, num_kv_heads * 128}},
            {c10::ScalarType::BFloat16, {n, num_kv_heads * 128}}};
}

std::shared_ptr<void> FillLfm3QkvNormRopeParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Lfm3QkvNormRopeParams);
    params->eps = static_cast<float>(inputs[5].toDouble());
    params->numHeads = static_cast<int>(inputs[6].toInt());
    params->numKvHeads = static_cast<int>(inputs[7].toInt());
    return params;
}

habana::PartialOutputMetaDataVector Lfm3AttnGateF8OutputMeta(const at::Stack& inputs)
{
    const auto attn_out = inputs[0].toTensor();
    return {{c10::ScalarType::Float8_e4m3fn, {attn_out.size(0), attn_out.size(1)}},
            {c10::ScalarType::Float, {attn_out.size(0), 1}}};
}

std::shared_ptr<void> FillLfm3AttnGateF8Params(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Lfm3AttnGateF8Params);
    params->fp8Max = static_cast<float>(inputs[2].toDouble());
    return params;
}

habana::PartialOutputMetaDataVector Lfm3GqaDecodeAttnOutputMeta(const at::Stack& inputs)
{
    const auto q = inputs[0].toTensor();
    return {{c10::ScalarType::BFloat16, {q.size(0), q.size(1)}}};
}

std::shared_ptr<void> FillLfm3GqaDecodeAttnParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Lfm3GqaDecodeAttnParams);
    params->scale = static_cast<float>(inputs[7].toDouble());
    params->slidingWindow = static_cast<int>(inputs[8].toInt());
    params->hasGate = inputs[9].toInt() != 0 ? 1 : 0;
    return params;
}

bool Register()
{
    habana::custom_op::registerUserCustomOp(kAddRmsNormF8Schema, kAddRmsNormF8Guid, AddRmsNormF8OutputMeta,
                                            FillAddRmsNormF8Params);
    habana::custom_op::registerUserCustomOp(kAddRmsNormF8Bf16Schema, kAddRmsNormF8Guid, AddRmsNormF8Bf16OutputMeta,
                                            FillAddRmsNormF8Params);
    habana::custom_op::registerUserCustomOp(kSandwichRmsNormF8Schema, kSandwichRmsNormF8Guid, AddRmsNormF8OutputMeta,
                                            FillSandwichRmsNormF8Params);
    habana::custom_op::registerUserCustomOp(kSiluMulF8Schema, kSiluMulF8Guid, SiluMulF8OutputMeta,
                                            FillSiluMulF8Params);
    habana::custom_op::registerUserCustomOp(kGdnPrepSchema, kGdnPrepGuid, GdnPrepOutputMeta, FillGdnPrepParams);
    habana::custom_op::registerUserCustomOp(kGdnGatedRmsF8Schema, kGdnGatedRmsF8Guid, GdnGatedRmsF8OutputMeta,
                                            FillGdnGatedRmsF8Params);
    habana::custom_op::registerUserCustomOp(kLfm3ShortConvSchema, kLfm3ShortConvGuid, Lfm3ShortConvOutputMeta,
                                            FillLfm3ShortConvParams);
    habana::custom_op::registerUserCustomOp(kQwen4HcCombineNormSchema, kQwen4HcCombineNormGuid,
                                            Qwen4HcCombineNormOutputMeta, FillQwen4HcCombineNormParams);
    habana::custom_op::registerUserCustomOp(kQwen4HcGateMixSchema, kQwen4HcGateMixGuid, Qwen4HcGateMixOutputMeta,
                                            FillQwen4HcGateMixParams);
    habana::custom_op::registerUserCustomOp(kQwen4HcGateMixF8Schema, kQwen4HcGateMixF8Guid, Qwen4HcGateMixF8OutputMeta,
                                            FillQwen4HcGateMixF8Params);
    habana::custom_op::registerUserCustomOp(kQwen4MoeSoftmaxTopkSchema, kQwen4MoeSoftmaxTopkGuid,
                                            Qwen4MoeSoftmaxTopkOutputMeta, FillQwen4MoeSoftmaxTopkParams);
    habana::custom_op::registerUserCustomOp(kQwen4MoeSoftmaxTopkMaskedSchema, kQwen4MoeSoftmaxTopkMaskedGuid,
                                            Qwen4MoeSoftmaxTopkMaskedOutputMeta, FillQwen4MoeSoftmaxTopkMaskedParams);
    habana::custom_op::registerUserCustomOp(kGdnPrepVerifySchema, kGdnPrepVerifyGuid, GdnPrepVerifyOutputMeta,
                                            FillGdnPrepVerifyParams);
    habana::custom_op::registerUserCustomOp(kQwen4QsaIndexerPrepSchema, kQwen4QsaIndexerPrepGuid,
                                            Qwen4QsaIndexerPrepOutputMeta, FillQwen4QsaIndexerPrepParams);
    habana::custom_op::registerUserCustomOp(kQwen4QsaQkvNormRopeSchema, kQwen4QsaQkvNormRopeGuid,
                                            Qwen4QsaQkvNormRopeOutputMeta, FillQwen4QsaQkvNormRopeParams);
    habana::custom_op::registerUserCustomOp(kLfm3QkvNormRopeSchema, kLfm3QkvNormRopeGuid,
                                            Lfm3QkvNormRopeOutputMeta, FillLfm3QkvNormRopeParams);
    habana::custom_op::registerUserCustomOp(kLfm3AttnGateF8Schema, kLfm3AttnGateF8Guid,
                                            Lfm3AttnGateF8OutputMeta, FillLfm3AttnGateF8Params);
    habana::custom_op::registerUserCustomOp(kLfm3GqaDecodeAttnSchema, kLfm3GqaDecodeAttnGuid,
                                            Lfm3GqaDecodeAttnOutputMeta, FillLfm3GqaDecodeAttnParams);
    return true;
}

void CheckAddRmsNormInputs(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight, double eps,
                           double fp8_max)
{
    TORCH_CHECK(x.dim() == 2 && residual.dim() == 2 && weight.dim() == 1, "expected 2D x/residual and 1D weight");
    TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(),
                "x, residual, and weight must be contiguous");
    TORCH_CHECK(x.scalar_type() == c10::ScalarType::BFloat16 && residual.scalar_type() == c10::ScalarType::BFloat16,
                "x and residual must be bfloat16");
    TORCH_CHECK(weight.scalar_type() == c10::ScalarType::Float || weight.scalar_type() == c10::ScalarType::BFloat16,
                "weight must be float32 or bfloat16");
    TORCH_CHECK(x.sizes() == residual.sizes() && weight.size(0) == x.size(1),
                "x, residual, and weight shapes must match");
    TORCH_CHECK(x.size(0) > 0 && x.size(1) > 0 && (x.size(1) % 64) == 0 && x.size(1) <= kMaxRmsNormDim,
                "expected M > 0 and D in (0, 12288] divisible by 64");
    TORCH_CHECK(IsPosFinite(eps) && IsPosFinite(fp8_max), "eps and fp8_max must be positive finite");
}

// ---- HPU implementations & symbolic Meta kernels ----

std::tuple<at::Tensor, at::Tensor, at::Tensor> AddRmsNormF8(at::Tensor x, at::Tensor residual, at::Tensor weight,
                                                            double eps, double fp8_max)
{
    CheckAddRmsNormInputs(x, residual, weight, eps, fp8_max);
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kAddRmsNormF8Schema);
    auto outs = op.execute({x, residual, weight, eps, fp8_max});
    return {outs[0], outs[1], outs[2]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> AddRmsNormF8Meta(at::Tensor x, at::Tensor, at::Tensor, double, double)
{
    const auto m = x.sym_size(0), d = x.sym_size(1);
    return {x.new_empty_symint({m, d}, x.options().dtype(c10::ScalarType::Float8_e4m3fn)),
            x.new_empty_symint({m, 1}, x.options().dtype(c10::ScalarType::Float)),
            x.new_empty_symint({m, d}, x.options().dtype(c10::ScalarType::BFloat16))};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> AddRmsNormF8Bf16(at::Tensor x, at::Tensor residual,
                                                                            at::Tensor weight, double eps,
                                                                            double fp8_max)
{
    CheckAddRmsNormInputs(x, residual, weight, eps, fp8_max);
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kAddRmsNormF8Bf16Schema);
    auto outs = op.execute({x, residual, weight, eps, fp8_max});
    return {outs[0], outs[1], outs[2], outs[3]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> AddRmsNormF8Bf16Meta(at::Tensor x, at::Tensor, at::Tensor,
                                                                                double, double)
{
    const auto m = x.sym_size(0), d = x.sym_size(1);
    return {x.new_empty_symint({m, d}, x.options().dtype(c10::ScalarType::Float8_e4m3fn)),
            x.new_empty_symint({m, 1}, x.options().dtype(c10::ScalarType::Float)),
            x.new_empty_symint({m, d}, x.options().dtype(c10::ScalarType::BFloat16)),
            x.new_empty_symint({m, d}, x.options().dtype(c10::ScalarType::BFloat16))};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> SandwichRmsNormF8(at::Tensor x, at::Tensor residual, at::Tensor post_w,
                                                                 at::Tensor pre_w, double eps, double fp8_max)
{
    TORCH_CHECK(x.dim() == 2 && residual.dim() == 2 && post_w.dim() == 1 && pre_w.dim() == 1,
                "expected 2D x/residual and 1D post_w/pre_w");
    TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && post_w.is_contiguous() && pre_w.is_contiguous(),
                "x, residual, post_w, pre_w must be contiguous");
    TORCH_CHECK(x.scalar_type() == c10::ScalarType::BFloat16 && residual.scalar_type() == c10::ScalarType::BFloat16 &&
                    post_w.scalar_type() == c10::ScalarType::BFloat16 &&
                    pre_w.scalar_type() == c10::ScalarType::BFloat16,
                "x, residual, post_w, pre_w must be bfloat16");
    TORCH_CHECK(x.sizes() == residual.sizes() && post_w.size(0) == x.size(1) && pre_w.size(0) == x.size(1),
                "x, residual, post_w, pre_w shapes must match");
    TORCH_CHECK(x.size(0) > 0 && x.size(1) > 0 && (x.size(1) % 64) == 0 && x.size(1) <= kMaxRmsNormDim,
                "expected M > 0 and D in (0, 12288] divisible by 64");
    TORCH_CHECK(IsPosFinite(eps) && IsPosFinite(fp8_max), "eps and fp8_max must be positive finite");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kSandwichRmsNormF8Schema);
    auto outs = op.execute({x, residual, post_w, pre_w, eps, fp8_max});
    return {outs[0], outs[1], outs[2]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> SandwichRmsNormF8Meta(at::Tensor x, at::Tensor, at::Tensor, at::Tensor,
                                                                     double, double)
{
    const auto m = x.sym_size(0), d = x.sym_size(1);
    return {x.new_empty_symint({m, d}, x.options().dtype(c10::ScalarType::Float8_e4m3fn)),
            x.new_empty_symint({m, 1}, x.options().dtype(c10::ScalarType::Float)),
            x.new_empty_symint({m, d}, x.options().dtype(c10::ScalarType::BFloat16))};
}

std::tuple<at::Tensor, at::Tensor> SiluMulF8(at::Tensor gate_up, double fp8_max)
{
    TORCH_CHECK(gate_up.dim() == 2 && gate_up.is_contiguous() && gate_up.scalar_type() == c10::ScalarType::BFloat16,
                "gate_up must be contiguous 2D bfloat16 [M, 2*N]");
    TORCH_CHECK(gate_up.size(0) > 0 && gate_up.size(1) > 0 && (gate_up.size(1) % 128) == 0 &&
                    (gate_up.size(1) / 2) <= kMaxSiluMulDim,
                "expected M > 0 and N = gate_up.size(1)/2 in (0, 28672] divisible by 64");
    TORCH_CHECK(IsPosFinite(fp8_max), "fp8_max must be positive finite");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kSiluMulF8Schema);
    auto outs = op.execute({gate_up, fp8_max});
    return {outs[0], outs[1]};
}

std::tuple<at::Tensor, at::Tensor> SiluMulF8Meta(at::Tensor gate_up, double)
{
    const auto m = gate_up.sym_size(0), n = gate_up.sym_size(1) / 2;
    return {gate_up.new_empty_symint({m, n}, gate_up.options().dtype(c10::ScalarType::Float8_e4m3fn)),
            gate_up.new_empty_symint({m, 1}, gate_up.options().dtype(c10::ScalarType::Float))};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> GdnPrepDecode(
    at::Tensor packed_qkv, at::Tensor a_in, at::Tensor b_in, at::Tensor neg_exp_A, at::Tensor dt_bias,
    at::Tensor conv_state, at::Tensor conv_taps, at::Tensor conv_bias, at::Tensor slots, int64_t conv_col_offset,
    int64_t has_bias)
{
    TORCH_CHECK(packed_qkv.dim() == 2 && packed_qkv.is_contiguous() &&
                    packed_qkv.scalar_type() == c10::ScalarType::BFloat16,
                "packed_qkv must be contiguous [B, W] bfloat16");
    TORCH_CHECK(a_in.dim() == 2 && b_in.dim() == 2 && a_in.is_contiguous() && b_in.is_contiguous() &&
                    a_in.scalar_type() == c10::ScalarType::BFloat16 && b_in.scalar_type() == c10::ScalarType::BFloat16,
                "a_in and b_in must be contiguous [B, HV] bfloat16");
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.is_contiguous() &&
                    conv_state.scalar_type() == c10::ScalarType::BFloat16,
                "conv_state must be contiguous [slots, cache_len, W] bfloat16");
    TORCH_CHECK(neg_exp_A.dim() == 1 && dt_bias.dim() == 1 && conv_taps.dim() == 2 && conv_bias.dim() == 1 &&
                    neg_exp_A.is_contiguous() && dt_bias.is_contiguous() && conv_taps.is_contiguous() &&
                    conv_bias.is_contiguous() && neg_exp_A.scalar_type() == c10::ScalarType::Float &&
                    dt_bias.scalar_type() == c10::ScalarType::Float &&
                    conv_taps.scalar_type() == c10::ScalarType::Float &&
                    conv_bias.scalar_type() == c10::ScalarType::Float,
                "neg_exp_A, dt_bias, conv_taps, conv_bias must be contiguous float32");
    TORCH_CHECK(slots.dim() == 1 && slots.is_contiguous() && slots.scalar_type() == c10::ScalarType::Int,
                "slots must be contiguous 1D int32");
    const int64_t b = packed_qkv.size(0);
    const int64_t w = packed_qkv.size(1);
    const int64_t hv = a_in.size(1);
    TORCH_CHECK(b > 0 && hv > 0 && hv <= 64 && a_in.size(0) == b && b_in.sizes() == a_in.sizes() &&
                    slots.size(0) == b,
                "invalid B, HV, or slots for gdn_prep_decode");
    TORCH_CHECK(w % 128 == 0 && (w / 128) > hv && (((w / 128) - hv) % 2) == 0,
                "packed_qkv width must equal (2*H + HV) * 128 with H > 0");
    TORCH_CHECK(neg_exp_A.size(0) == hv && dt_bias.size(0) == hv && conv_state.size(0) > 0 &&
                    conv_state.size(2) == w && conv_taps.size(0) == 4 && conv_taps.size(1) == w &&
                    conv_bias.size(0) == w,
                "parameter shapes do not match packed_qkv/HV");
    TORCH_CHECK(conv_state.size(1) >= 3 && conv_col_offset >= 0 && conv_col_offset + 3 <= conv_state.size(1),
                "conv_state conv_col_offset out of bounds");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kGdnPrepSchema);
    auto outs = op.execute({packed_qkv, a_in, b_in, neg_exp_A, dt_bias, conv_state, conv_taps, conv_bias, slots,
                            conv_col_offset, has_bias});
    return {outs[0], outs[1], outs[2], outs[3], outs[4]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> GdnPrepDecodeMeta(
    at::Tensor packed_qkv, at::Tensor a_in, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, int64_t, int64_t)
{
    const auto b = packed_qkv.sym_size(0);
    const auto hv = a_in.sym_size(1);
    const auto h = (packed_qkv.sym_size(1) / 128 - hv) / 2;
    auto opts = packed_qkv.options().dtype(c10::ScalarType::Float);
    return {packed_qkv.new_empty_symint({b, h * 2, 128}, opts),
            packed_qkv.new_empty_symint({b, hv, 128}, opts),
            packed_qkv.new_empty_symint({b, hv}, opts),
            packed_qkv.new_empty_symint({b, hv}, opts),
            packed_qkv.new_empty_symint({b, h}, opts)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> GdnPrepVerify(
    at::Tensor packed_qkv, at::Tensor a_in, at::Tensor b_in, at::Tensor neg_exp_A, at::Tensor dt_bias,
    at::Tensor conv_state, at::Tensor conv_taps, at::Tensor conv_bias, at::Tensor conv_rows,
    at::Tensor num_accepted, double scale, int64_t has_bias)
{
    TORCH_CHECK(packed_qkv.scalar_type() == c10::ScalarType::BFloat16 &&
                    a_in.scalar_type() == c10::ScalarType::BFloat16 &&
                    b_in.scalar_type() == c10::ScalarType::BFloat16 &&
                    conv_state.scalar_type() == c10::ScalarType::BFloat16,
                "gdn_prep_verify expects bf16 packed_qkv/a/b/conv_state");
    TORCH_CHECK(neg_exp_A.scalar_type() == c10::ScalarType::Float &&
                    dt_bias.scalar_type() == c10::ScalarType::Float &&
                    conv_taps.scalar_type() == c10::ScalarType::Float &&
                    conv_bias.scalar_type() == c10::ScalarType::Float,
                "gdn_prep_verify expects f32 neg_exp_A/dt_bias/conv_taps/conv_bias");
    TORCH_CHECK(conv_rows.scalar_type() == c10::ScalarType::Int &&
                    num_accepted.scalar_type() == c10::ScalarType::Int,
                "gdn_prep_verify expects i32 conv_rows/num_accepted");
    TORCH_CHECK(packed_qkv.dim() == 3 && a_in.dim() == 3 && b_in.dim() == 3 && conv_state.dim() == 3 &&
                    conv_rows.dim() == 1 && num_accepted.dim() == 1,
                "gdn_prep_verify tensor rank mismatch");
    TORCH_CHECK(packed_qkv.is_contiguous() && a_in.is_contiguous() && b_in.is_contiguous() &&
                    conv_state.is_contiguous() && conv_taps.is_contiguous() && conv_bias.is_contiguous() &&
                    neg_exp_A.is_contiguous() && dt_bias.is_contiguous() && conv_rows.is_contiguous() &&
                    num_accepted.is_contiguous(),
                "gdn_prep_verify requires contiguous tensors");
    const int64_t b = packed_qkv.size(0);
    const int64_t t = packed_qkv.size(1);
    const int64_t w = packed_qkv.size(2);
    const int64_t hv = a_in.size(2);
    TORCH_CHECK(b > 0 && t > 0 && hv > 0 && hv <= 64 && w % 128 == 0 && (w / 128) > hv &&
                    ((w / 128 - hv) % 2) == 0,
                "gdn_prep_verify invalid batch/tokens/head dims");
    TORCH_CHECK(a_in.size(0) == b && a_in.size(1) == t && b_in.size(0) == b && b_in.size(1) == t &&
                    b_in.size(2) == hv && neg_exp_A.size(0) == hv && dt_bias.size(0) == hv &&
                    conv_state.size(1) >= 2 + t && conv_state.size(2) == w &&
                    conv_taps.dim() == 2 && conv_taps.size(0) == 4 && conv_taps.size(1) == w &&
                    conv_bias.size(0) == w && conv_rows.size(0) == b && num_accepted.size(0) == b,
                "gdn_prep_verify parameter shapes do not match packed_qkv/HV");
    TORCH_CHECK(IsPosFinite(scale), "gdn_prep_verify scale must be positive finite");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kGdnPrepVerifySchema);
    auto outs = op.execute({packed_qkv, a_in, b_in, neg_exp_A, dt_bias, conv_state, conv_taps, conv_bias, conv_rows,
                            num_accepted, scale, has_bias});
    return {outs[0], outs[1], outs[2], outs[3], outs[4]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> GdnPrepVerifyMeta(
    at::Tensor packed_qkv, at::Tensor a_in, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, double, int64_t)
{
    const auto b = packed_qkv.sym_size(0);
    const auto t = packed_qkv.sym_size(1);
    const auto hv = a_in.sym_size(2);
    const auto h = (packed_qkv.sym_size(2) / 128 - hv) / 2;
    auto opts = packed_qkv.options().dtype(c10::ScalarType::Float);
    return {packed_qkv.new_empty_symint({b, t, h, 2, 128}, opts),
            packed_qkv.new_empty_symint({b, t, hv, 128}, opts),
            packed_qkv.new_empty_symint({b, t, hv}, opts),
            packed_qkv.new_empty_symint({b, t, hv}, opts),
            packed_qkv.new_empty_symint({b, t, h}, opts)};
}

std::tuple<at::Tensor, at::Tensor> GdnGatedRmsNormF8(at::Tensor x, at::Tensor z, at::Tensor weight, double eps,
                                                     double fp8_max, int64_t use_sigmoid)
{
    TORCH_CHECK(x.dim() == 3 && x.is_contiguous() && x.size(2) == 128 && x.scalar_type() == c10::ScalarType::Float,
                "x must be contiguous [B, HV, 128] float32");
    TORCH_CHECK(z.dim() == 2 && z.is_contiguous() && z.scalar_type() == c10::ScalarType::BFloat16,
                "z must be contiguous [B, HV*128] bfloat16");
    TORCH_CHECK(weight.dim() == 1 && weight.is_contiguous() && weight.size(0) == 128 &&
                    weight.scalar_type() == c10::ScalarType::Float,
                "weight must be contiguous [128] float32");
    TORCH_CHECK(x.size(0) > 0 && x.size(1) > 0 && x.size(1) <= kMaxGdnValueHeads && z.size(0) == x.size(0) &&
                    z.size(1) == x.size(1) * 128,
                "x and z shapes must match with B > 0 and HV in (0, 128]");
    TORCH_CHECK(IsPosFinite(eps) && IsPosFinite(fp8_max), "eps and fp8_max must be positive finite");
    const int64_t use_sig = use_sigmoid != 0 ? 1 : 0;
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kGdnGatedRmsF8Schema);
    auto outs = op.execute({x, z, weight, eps, fp8_max, use_sig});
    return {outs[0], outs[1]};
}

std::tuple<at::Tensor, at::Tensor> GdnGatedRmsNormF8Meta(at::Tensor, at::Tensor z, at::Tensor, double, double, int64_t)
{
    const auto b = z.sym_size(0), d = z.sym_size(1);
    return {z.new_empty_symint({b, d}, z.options().dtype(c10::ScalarType::Float8_e4m3fn)),
            z.new_empty_symint({b, 1}, z.options().dtype(c10::ScalarType::Float))};
}

std::tuple<at::Tensor, at::Tensor> Lfm3ShortConvDecode(at::Tensor bcx, at::Tensor conv_state, at::Tensor load_idx,
                                                       at::Tensor taps, at::Tensor bias, int64_t has_bias)
{
    TORCH_CHECK(bcx.dim() == 2 && bcx.is_contiguous() && bcx.scalar_type() == c10::ScalarType::BFloat16,
                "bcx must be contiguous [B, 3*D] bfloat16");
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.is_contiguous() &&
                    conv_state.scalar_type() == c10::ScalarType::BFloat16,
                "conv_state must be contiguous [slots, cache_len, D] bfloat16");
    TORCH_CHECK(load_idx.dim() == 1 && load_idx.is_contiguous() && load_idx.scalar_type() == c10::ScalarType::Int,
                "load_idx must be contiguous 1D int32");
    TORCH_CHECK(taps.dim() == 2 && bias.dim() == 1 && taps.is_contiguous() && bias.is_contiguous() &&
                    taps.scalar_type() == c10::ScalarType::Float && bias.scalar_type() == c10::ScalarType::Float,
                "taps and bias must be contiguous float32");
    const int64_t b = bcx.size(0);
    const int64_t d = taps.size(1);
    const int64_t k = taps.size(0);
    TORCH_CHECK(b > 0 && d > 0 && (d % 64) == 0 && k >= 2 && conv_state.size(0) > 0 &&
                    conv_state.size(1) >= k - 1 && conv_state.size(2) == d && bcx.size(1) == 3 * d &&
                    load_idx.size(0) == b && bias.size(0) == d,
                "lfm3_short_conv_decode input shapes are incompatible");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kLfm3ShortConvSchema);
    auto outs = op.execute({bcx, conv_state, load_idx, taps, bias, has_bias});
    return {outs[0], outs[1]};
}

std::tuple<at::Tensor, at::Tensor> Lfm3ShortConvDecodeMeta(at::Tensor bcx, at::Tensor, at::Tensor, at::Tensor taps,
                                                           at::Tensor, int64_t)
{
    const auto b = bcx.sym_size(0);
    const auto d = taps.sym_size(1);
    const auto state_len = taps.sym_size(0) - 1;
    auto opts = bcx.options().dtype(c10::ScalarType::BFloat16);
    return {bcx.new_empty_symint({b, d}, opts), bcx.new_empty_symint({b, state_len, d}, opts)};
}

std::tuple<at::Tensor, at::Tensor> Qwen4HcCombineNorm(at::Tensor residual, at::Tensor block_output,
                                                      at::Tensor injection, at::Tensor norm_w, double eps,
                                                      int64_t hc_count, int64_t has_injection)
{
    TORCH_CHECK(residual.dim() == 2 && block_output.dim() == 2 && injection.dim() == 2 && norm_w.dim() == 1,
                "qwen4_hc_combine_norm expects 2D residual/block_output/injection and 1D norm_w");
    TORCH_CHECK(residual.is_contiguous() && block_output.is_contiguous() && injection.is_contiguous() &&
                    norm_w.is_contiguous(),
                "qwen4_hc_combine_norm inputs must be contiguous");
    TORCH_CHECK(residual.scalar_type() == c10::ScalarType::BFloat16 &&
                    block_output.scalar_type() == c10::ScalarType::BFloat16 &&
                    injection.scalar_type() == c10::ScalarType::BFloat16 &&
                    norm_w.scalar_type() == c10::ScalarType::BFloat16,
                "qwen4_hc_combine_norm inputs must be bfloat16");
    const int64_t b = block_output.size(0), h = block_output.size(1);
    TORCH_CHECK(b > 0 && h > 0 && (h % 64) == 0 && h <= 4096 && hc_count > 0 && hc_count <= 64 &&
                    residual.size(0) == b && residual.size(1) == hc_count * h && injection.size(0) == b &&
                    injection.size(1) == hc_count && norm_w.size(0) == hc_count * h && IsPosFinite(eps),
                "qwen4_hc_combine_norm input shapes or eps incompatible");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kQwen4HcCombineNormSchema);
    auto outs = op.execute({residual, block_output, injection, norm_w, eps, hc_count, has_injection});
    return {outs[0], outs[1]};
}

std::tuple<at::Tensor, at::Tensor> Qwen4HcCombineNormMeta(at::Tensor residual, at::Tensor, at::Tensor, at::Tensor,
                                                          double, int64_t, int64_t)
{
    const auto b = residual.sym_size(0), d = residual.sym_size(1);
    auto opts = residual.options().dtype(c10::ScalarType::BFloat16);
    return {residual.new_empty_symint({b, d}, opts), residual.new_empty_symint({b, d}, opts)};
}

at::Tensor Qwen4HcGateMix(at::Tensor xn, at::Tensor gate, int64_t hc_count)
{
    TORCH_CHECK(xn.dim() == 2 && gate.dim() == 2 && xn.is_contiguous() && gate.is_contiguous(),
                "qwen4_hc_gate_mix expects contiguous 2D xn and gate");
    TORCH_CHECK(xn.scalar_type() == c10::ScalarType::BFloat16 && gate.scalar_type() == c10::ScalarType::BFloat16,
                "qwen4_hc_gate_mix inputs must be bfloat16");
    const int64_t b = xn.size(0), hc_h = xn.size(1);
    TORCH_CHECK(b > 0 && hc_h > 0 && hc_count > 0 && hc_count <= 64 && (hc_h % hc_count) == 0 &&
                    ((hc_h / hc_count) % 64) == 0 && gate.sizes() == xn.sizes(),
                "qwen4_hc_gate_mix input shapes incompatible");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kQwen4HcGateMixSchema);
    return op.execute({xn, gate, hc_count})[0];
}

at::Tensor Qwen4HcGateMixMeta(at::Tensor xn, at::Tensor, int64_t hc_count)
{
    TORCH_CHECK(hc_count > 0, "qwen4_hc_gate_mix requires hc_count > 0");
    const auto b = xn.sym_size(0), h = xn.sym_size(1) / hc_count;
    return xn.new_empty_symint({b, h}, xn.options().dtype(c10::ScalarType::BFloat16));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> Qwen4HcGateMixF8(at::Tensor xn, at::Tensor gate, int64_t hc_count,
                                                                double fp8_max)
{
    TORCH_CHECK(xn.dim() == 2 && gate.dim() == 2 && xn.is_contiguous() && gate.is_contiguous(),
                "qwen4_hc_gate_mix_f8 expects contiguous 2D xn and gate");
    TORCH_CHECK(xn.scalar_type() == c10::ScalarType::BFloat16 && gate.scalar_type() == c10::ScalarType::BFloat16,
                "qwen4_hc_gate_mix_f8 inputs must be bfloat16");
    const int64_t b = xn.size(0), hc_h = xn.size(1);
    TORCH_CHECK(b > 0 && hc_h > 0 && hc_count > 0 && hc_count <= 64 && (hc_h % hc_count) == 0 &&
                    ((hc_h / hc_count) % 64) == 0 && (hc_h / hc_count) <= 4096 && gate.sizes() == xn.sizes() &&
                    IsPosFinite(fp8_max),
                "qwen4_hc_gate_mix_f8 input shapes or fp8_max incompatible");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kQwen4HcGateMixF8Schema);
    auto outs = op.execute({xn, gate, hc_count, fp8_max});
    return {outs[0], outs[1], outs[2]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> Qwen4HcGateMixF8Meta(at::Tensor xn, at::Tensor, int64_t hc_count, double)
{
    TORCH_CHECK(hc_count > 0, "qwen4_hc_gate_mix_f8 requires hc_count > 0");
    const auto b = xn.sym_size(0), h = xn.sym_size(1) / hc_count;
    return {xn.new_empty_symint({b, h}, xn.options().dtype(c10::ScalarType::Float8_e4m3fn)),
            xn.new_empty_symint({b, 1}, xn.options().dtype(c10::ScalarType::Float)),
            xn.new_empty_symint({b, h}, xn.options().dtype(c10::ScalarType::BFloat16))};
}

std::tuple<at::Tensor, at::Tensor> Qwen4MoeSoftmaxTopk(at::Tensor logits, int64_t top_k)
{
    TORCH_CHECK(logits.dim() == 2 && logits.is_contiguous(),
                "qwen4_moe_softmax_topk expects contiguous 2D logits [B, E]");
    TORCH_CHECK(logits.scalar_type() == c10::ScalarType::BFloat16 || logits.scalar_type() == c10::ScalarType::Float,
                "qwen4_moe_softmax_topk logits must be bfloat16 or float32");
    const int64_t b = logits.size(0), e = logits.size(1);
    TORCH_CHECK(b > 0 && e > 0 && (e % 64) == 0 && e <= 256 && top_k > 0 && top_k <= 16 && top_k <= e,
                "qwen4_moe_softmax_topk expects B > 0, E in {64, 128, 192, 256}, 1 <= top_k <= min(16, E)");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kQwen4MoeSoftmaxTopkSchema);
    auto outs = op.execute({logits, top_k});
    return {outs[0], outs[1]};
}

std::tuple<at::Tensor, at::Tensor> Qwen4MoeSoftmaxTopkMeta(at::Tensor logits, int64_t top_k)
{
    TORCH_CHECK(top_k > 0 && top_k <= 16, "qwen4_moe_softmax_topk requires 1 <= top_k <= 16");
    const auto b = logits.sym_size(0);
    return {logits.new_empty_symint({b, top_k}, logits.options().dtype(c10::ScalarType::Int)),
            logits.new_empty_symint({b, top_k}, logits.options().dtype(c10::ScalarType::Float))};
}

std::tuple<at::Tensor, at::Tensor> Qwen4MoeSoftmaxTopkMasked(at::Tensor logits, at::Tensor token_mask_u8,
                                                             int64_t top_k)
{
    TORCH_CHECK(logits.dim() == 2 && logits.is_contiguous(),
                "qwen4_moe_softmax_topk_masked expects contiguous 2D logits [B, E]");
    TORCH_CHECK(logits.scalar_type() == c10::ScalarType::BFloat16 || logits.scalar_type() == c10::ScalarType::Float,
                "qwen4_moe_softmax_topk_masked logits must be bfloat16 or float32");
    TORCH_CHECK(token_mask_u8.dim() == 1 && token_mask_u8.is_contiguous() &&
                    token_mask_u8.scalar_type() == c10::ScalarType::Byte,
                "qwen4_moe_softmax_topk_masked expects contiguous 1D uint8 token_mask [B]");
    const int64_t b = logits.size(0), e = logits.size(1);
    TORCH_CHECK(b > 0 && token_mask_u8.size(0) == b && e > 0 && (e % 64) == 0 && e <= 256 &&
                    top_k > 0 && top_k <= 16 && top_k <= e,
                "qwen4_moe_softmax_topk_masked expects B > 0 matching mask, E in {64, 128, 192, 256}, 1 <= top_k <= min(16, E)");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kQwen4MoeSoftmaxTopkMaskedSchema);
    auto outs = op.execute({logits, token_mask_u8, top_k});
    return {outs[0], outs[1]};
}

std::tuple<at::Tensor, at::Tensor> Qwen4MoeSoftmaxTopkMaskedMeta(at::Tensor logits, at::Tensor, int64_t top_k)
{
    TORCH_CHECK(top_k > 0 && top_k <= 16, "qwen4_moe_softmax_topk_masked requires 1 <= top_k <= 16");
    const auto b = logits.sym_size(0);
    return {logits.new_empty_symint({b, top_k}, logits.options().dtype(c10::ScalarType::Int)),
            logits.new_empty_symint({b, top_k}, logits.options().dtype(c10::ScalarType::Float))};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> Qwen4QsaIndexerPrep(
    at::Tensor raw_k, at::Tensor raw_key_ring, at::Tensor slot_mapping_bt, at::Tensor pos_bt,
    at::Tensor norm_weight, at::Tensor cos_sin_cache, double eps, int64_t attn_block_size, int64_t pad_slot_start)
{
    TORCH_CHECK(raw_k.dim() == 3 && raw_key_ring.dim() == 3 && slot_mapping_bt.dim() == 2 && pos_bt.dim() == 2 &&
                    norm_weight.dim() == 1 && cos_sin_cache.dim() == 2,
                "qwen4_qsa_indexer_prep tensor rank mismatch");
    TORCH_CHECK(raw_k.is_contiguous() && raw_key_ring.is_contiguous() && slot_mapping_bt.is_contiguous() &&
                    pos_bt.is_contiguous() && norm_weight.is_contiguous() && cos_sin_cache.is_contiguous(),
                "qwen4_qsa_indexer_prep requires contiguous tensors");
    TORCH_CHECK(raw_k.scalar_type() == c10::ScalarType::BFloat16 &&
                    raw_key_ring.scalar_type() == c10::ScalarType::BFloat16 &&
                    norm_weight.scalar_type() == c10::ScalarType::BFloat16 &&
                    cos_sin_cache.scalar_type() == c10::ScalarType::BFloat16,
                "qwen4_qsa_indexer_prep expects bf16 raw_k, raw_key_ring, norm_weight, cos_sin_cache");
    TORCH_CHECK(slot_mapping_bt.scalar_type() == c10::ScalarType::Int &&
                    pos_bt.scalar_type() == c10::ScalarType::Int,
                "qwen4_qsa_indexer_prep expects int32 slot_mapping_bt and pos_bt");
    const int64_t b = raw_k.size(0);
    const int64_t t = raw_k.size(1);
    const int64_t total_blocks = raw_key_ring.size(0);
    TORCH_CHECK(b > 0 && t >= 1 && t <= 4 && raw_k.size(2) == 128 && total_blocks >= 2 &&
                    raw_key_ring.size(1) == 8 && raw_key_ring.size(2) == 128 &&
                    slot_mapping_bt.size(0) == b && slot_mapping_bt.size(1) == t &&
                    pos_bt.size(0) == b && pos_bt.size(1) == t &&
                    norm_weight.size(0) == 128 && cos_sin_cache.size(0) > 0 && cos_sin_cache.size(1) == 64,
                "qwen4_qsa_indexer_prep input shapes are incompatible");
    TORCH_CHECK(IsPosFinite(eps) && attn_block_size > 0 && (attn_block_size % 8) == 0 && pad_slot_start >= 0 &&
                    pad_slot_start <= total_blocks * attn_block_size,
                "qwen4_qsa_indexer_prep invalid eps, attn_block_size, or pad_slot_start");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kQwen4QsaIndexerPrepSchema);
    auto outs = op.execute({raw_k, raw_key_ring, slot_mapping_bt, pos_bt, norm_weight, cos_sin_cache,
                            eps, attn_block_size, pad_slot_start});
    return {outs[0], outs[1], outs[2]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> Qwen4QsaIndexerPrepMeta(
    at::Tensor raw_k, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, double, int64_t, int64_t)
{
    const auto b = raw_k.sym_size(0);
    const auto t = raw_k.sym_size(1);
    auto i32_opts = raw_k.options().dtype(c10::ScalarType::Int);
    auto bf16_opts = raw_k.options().dtype(c10::ScalarType::BFloat16);
    return {raw_k.new_empty_symint({b * t}, i32_opts),
            raw_k.new_empty_symint({b}, i32_opts),
            raw_k.new_empty_symint({b, 128}, bf16_opts)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> Qwen4QsaQkvNormRope(
    at::Tensor qkv, at::Tensor q_norm_w, at::Tensor k_norm_w, at::Tensor positions_3d,
    at::Tensor cos_sin_cache, double eps, int64_t num_heads, int64_t num_kv_heads,
    int64_t mrope_s1, int64_t mrope_s2)
{
    TORCH_CHECK(qkv.dim() == 2 && q_norm_w.dim() == 1 && k_norm_w.dim() == 1 &&
                    positions_3d.dim() == 2 && cos_sin_cache.dim() == 2,
                "qwen4_qsa_qkv_norm_rope tensor rank mismatch");
    TORCH_CHECK(qkv.is_contiguous() && q_norm_w.is_contiguous() && k_norm_w.is_contiguous() &&
                    positions_3d.is_contiguous() && cos_sin_cache.is_contiguous(),
                "qwen4_qsa_qkv_norm_rope requires contiguous tensors");
    TORCH_CHECK(qkv.scalar_type() == c10::ScalarType::BFloat16 &&
                    q_norm_w.scalar_type() == c10::ScalarType::BFloat16 &&
                    k_norm_w.scalar_type() == c10::ScalarType::BFloat16 &&
                    cos_sin_cache.scalar_type() == c10::ScalarType::BFloat16,
                "qwen4_qsa_qkv_norm_rope expects bf16 qkv, q_norm_w, k_norm_w, cos_sin_cache");
    TORCH_CHECK(positions_3d.scalar_type() == c10::ScalarType::Int,
                "qwen4_qsa_qkv_norm_rope expects int32 positions_3d");
    const int64_t n = qkv.size(0);
    TORCH_CHECK(n > 0 && num_heads > 0 && num_kv_heads > 0 &&
                    qkv.size(1) == (2 * num_heads + 2 * num_kv_heads) * 256 &&
                    q_norm_w.size(0) == 256 && k_norm_w.size(0) == 256 &&
                    positions_3d.size(0) == 3 && positions_3d.size(1) == n &&
                    cos_sin_cache.size(0) > 0 && cos_sin_cache.size(1) == 64,
                "qwen4_qsa_qkv_norm_rope input shapes are incompatible");
    TORCH_CHECK(IsPosFinite(eps) && mrope_s1 >= 0 && mrope_s2 >= 0 && mrope_s1 <= 32 && mrope_s2 <= 32,
                "qwen4_qsa_qkv_norm_rope invalid eps or mrope_section");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kQwen4QsaQkvNormRopeSchema);
    auto outs = op.execute({qkv, q_norm_w, k_norm_w, positions_3d, cos_sin_cache,
                            eps, num_heads, num_kv_heads, mrope_s1, mrope_s2});
    return {outs[0], outs[1], outs[2], outs[3]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> Qwen4QsaQkvNormRopeMeta(
    at::Tensor qkv, at::Tensor, at::Tensor, at::Tensor, at::Tensor, double,
    int64_t num_heads, int64_t num_kv_heads, int64_t, int64_t)
{
    TORCH_CHECK(num_heads > 0 && num_kv_heads > 0, "qwen4_qsa_qkv_norm_rope requires positive head counts");
    const auto n = qkv.sym_size(0);
    auto bf16_opts = qkv.options().dtype(c10::ScalarType::BFloat16);
    return {qkv.new_empty_symint({n, num_heads * 256}, bf16_opts),
            qkv.new_empty_symint({n, num_kv_heads * 256}, bf16_opts),
            qkv.new_empty_symint({n, num_kv_heads * 256}, bf16_opts),
            qkv.new_empty_symint({n, num_heads * 256}, bf16_opts)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> Lfm3QkvNormRope(
    at::Tensor qkv, at::Tensor q_norm_w, at::Tensor k_norm_w, at::Tensor positions,
    at::Tensor cos_sin_cache, double eps, int64_t num_heads, int64_t num_kv_heads)
{
    TORCH_CHECK(qkv.dim() == 2 && q_norm_w.dim() == 1 && k_norm_w.dim() == 1 &&
                    positions.dim() == 1 && cos_sin_cache.dim() == 2,
                "lfm3_qkv_norm_rope tensor rank mismatch");
    TORCH_CHECK(qkv.is_contiguous() && q_norm_w.is_contiguous() && k_norm_w.is_contiguous() &&
                    positions.is_contiguous() && cos_sin_cache.is_contiguous(),
                "lfm3_qkv_norm_rope requires contiguous tensors");
    TORCH_CHECK(qkv.scalar_type() == c10::ScalarType::BFloat16 &&
                    q_norm_w.scalar_type() == c10::ScalarType::BFloat16 &&
                    k_norm_w.scalar_type() == c10::ScalarType::BFloat16 &&
                    cos_sin_cache.scalar_type() == c10::ScalarType::BFloat16 &&
                    positions.scalar_type() == c10::ScalarType::Int,
                "lfm3_qkv_norm_rope dtype mismatch");
    const int64_t n = qkv.size(0);
    const float eps_f = static_cast<float>(eps);
    TORCH_CHECK(n > 0 && num_heads > 0 && num_kv_heads > 0 &&
                    qkv.size(1) == (num_heads + 2 * num_kv_heads) * 128 &&
                    q_norm_w.size(0) == 128 && k_norm_w.size(0) == 128 &&
                    positions.size(0) == n && cos_sin_cache.size(0) > 0 && cos_sin_cache.size(1) == 128 &&
                    IsPosFinite(eps) && std::isfinite(eps_f) && eps_f > 0.0f,
                "lfm3_qkv_norm_rope shape/param mismatch");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kLfm3QkvNormRopeSchema);
    auto outs = op.execute({qkv, q_norm_w, k_norm_w, positions, cos_sin_cache, eps, num_heads, num_kv_heads});
    return {outs[0], outs[1], outs[2]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> Lfm3QkvNormRopeMeta(
    at::Tensor qkv, at::Tensor, at::Tensor, at::Tensor, at::Tensor, double,
    int64_t num_heads, int64_t num_kv_heads)
{
    TORCH_CHECK(num_heads > 0 && num_kv_heads > 0, "lfm3_qkv_norm_rope requires positive head counts");
    const auto n = qkv.sym_size(0);
    auto bf16_opts = qkv.options().dtype(c10::ScalarType::BFloat16);
    return {qkv.new_empty_symint({n, num_heads * 128}, bf16_opts),
            qkv.new_empty_symint({n, num_kv_heads * 128}, bf16_opts),
            qkv.new_empty_symint({n, num_kv_heads * 128}, bf16_opts)};
}

std::tuple<at::Tensor, at::Tensor> Lfm3AttnGateF8(at::Tensor attn_out, at::Tensor gate, double fp8_max)
{
    TORCH_CHECK(attn_out.dim() == 2 && gate.dim() == 2, "lfm3_attn_gate_f8 expects 2D tensors");
    TORCH_CHECK(attn_out.is_contiguous() && gate.is_contiguous(), "lfm3_attn_gate_f8 requires contiguous tensors");
    TORCH_CHECK(attn_out.scalar_type() == c10::ScalarType::BFloat16 && gate.scalar_type() == c10::ScalarType::BFloat16,
                "lfm3_attn_gate_f8 expects bf16 tensors");
    const int64_t m = gate.size(0);
    const int64_t h = gate.size(1);
    const float fp8_max_f = static_cast<float>(fp8_max);
    TORCH_CHECK(m > 0 && h > 0 && h <= 64 && attn_out.size(0) == m && attn_out.size(1) == h * 128 &&
                    IsPosFinite(fp8_max) && std::isfinite(fp8_max_f) && fp8_max_f > 0.0f,
                "lfm3_attn_gate_f8 shape/param mismatch");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kLfm3AttnGateF8Schema);
    auto outs = op.execute({attn_out, gate, fp8_max});
    return {outs[0], outs[1]};
}

std::tuple<at::Tensor, at::Tensor> Lfm3AttnGateF8Meta(at::Tensor attn_out, at::Tensor, double)
{
    const auto m = attn_out.sym_size(0);
    const auto d = attn_out.sym_size(1);
    return {attn_out.new_empty_symint({m, d}, attn_out.options().dtype(c10::ScalarType::Float8_e4m3fn)),
            attn_out.new_empty_symint({m, 1}, attn_out.options().dtype(c10::ScalarType::Float))};
}

at::Tensor Lfm3GqaDecodeAttn(at::Tensor q, at::Tensor k_cache, at::Tensor v_cache, at::Tensor k_new, at::Tensor v_new,
                             at::Tensor positions, at::Tensor gate, double scale, int64_t sliding_window,
                             int64_t has_gate)
{
    TORCH_CHECK(q.dim() == 2 && k_cache.dim() == 4 && v_cache.dim() == 4 && k_new.dim() == 2 && v_new.dim() == 2 &&
                    positions.dim() == 1 && gate.dim() == 2,
                "lfm3_gqa_decode_attn tensor rank mismatch");
    TORCH_CHECK(q.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous() && k_new.is_contiguous() &&
                    v_new.is_contiguous() && positions.is_contiguous() && gate.is_contiguous(),
                "lfm3_gqa_decode_attn requires contiguous tensors");
    TORCH_CHECK(q.scalar_type() == c10::ScalarType::BFloat16 && k_cache.scalar_type() == c10::ScalarType::BFloat16 &&
                    v_cache.scalar_type() == c10::ScalarType::BFloat16 && k_new.scalar_type() == c10::ScalarType::BFloat16 &&
                    v_new.scalar_type() == c10::ScalarType::BFloat16 && gate.scalar_type() == c10::ScalarType::BFloat16 &&
                    positions.scalar_type() == c10::ScalarType::Int,
                "lfm3_gqa_decode_attn dtype mismatch");
    const int64_t b = q.size(0);
    const int64_t h = q.size(1) / 128;
    const int64_t h_kv = k_new.size(1) / 128;
    const float scale_f = static_cast<float>(scale);
    TORCH_CHECK(b > 0 && h > 0 && h <= 64 && h_kv > 0 && (q.size(1) % 128) == 0 && (k_new.size(1) % 128) == 0 &&
                    (h % h_kv) == 0 && (h / h_kv) <= 8 && k_new.size(0) == b && v_new.sizes() == k_new.sizes() &&
                    k_cache.size(0) == b && k_cache.size(1) == h_kv && k_cache.size(2) > 0 && k_cache.size(3) == 128 &&
                    v_cache.sizes() == k_cache.sizes() && positions.size(0) == b &&
                    gate.size(0) == b && gate.size(1) == h &&
                    IsPosFinite(scale) && std::isfinite(scale_f) && scale_f > 0.0f &&
                    sliding_window >= 0 && sliding_window <= std::numeric_limits<int>::max(),
                "lfm3_gqa_decode_attn shape/param mismatch");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kLfm3GqaDecodeAttnSchema);
    auto outs = op.execute({q, k_cache, v_cache, k_new, v_new, positions, gate, scale, sliding_window, has_gate});
    return outs[0];
}

at::Tensor Lfm3GqaDecodeAttnMeta(at::Tensor q, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                 double, int64_t, int64_t)
{
    return q.new_empty_symint({q.sym_size(0), q.sym_size(1)}, q.options().dtype(c10::ScalarType::BFloat16));
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(custom_op, m)
{
    m.def("gaudi2_add_rms_norm_f8(Tensor x, Tensor residual, Tensor weight, float eps, float fp8_max) -> "
          "(Tensor, Tensor, Tensor)");
    m.def("gaudi2_add_rms_norm_f8_bf16(Tensor x, Tensor residual, Tensor weight, float eps, float fp8_max) -> "
          "(Tensor, Tensor, Tensor, Tensor)");
    m.def("gaudi2_sandwich_rms_norm_f8(Tensor x, Tensor residual, Tensor post_w, Tensor pre_w, float eps, "
          "float fp8_max) -> (Tensor, Tensor, Tensor)");
    m.def("gaudi2_silu_mul_f8(Tensor gate_up, float fp8_max) -> (Tensor, Tensor)");
    m.def("gdn_prep_decode(Tensor packed_qkv, Tensor a_in, Tensor b_in, Tensor neg_exp_A, Tensor dt_bias, "
          "Tensor conv_state, Tensor conv_taps, Tensor conv_bias, Tensor slots, int conv_col_offset, "
          "int has_bias) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("gdn_gated_rms_norm_f8(Tensor x, Tensor z, Tensor weight, float eps, float fp8_max, int use_sigmoid=0) -> "
          "(Tensor, Tensor)");
    m.def("lfm3_short_conv_decode(Tensor bcx, Tensor conv_state, Tensor load_idx, Tensor taps, Tensor bias, "
          "int has_bias) -> (Tensor, Tensor)");
    m.def("qwen4_hc_combine_norm(Tensor residual, Tensor block_output, Tensor injection, Tensor norm_w, "
          "float eps, int hc_count, int has_injection) -> (Tensor, Tensor)");
    m.def("qwen4_hc_gate_mix(Tensor xn, Tensor gate, int hc_count) -> Tensor");
    m.def("qwen4_hc_gate_mix_f8(Tensor xn, Tensor gate, int hc_count, float fp8_max) -> (Tensor, Tensor, Tensor)");
    m.def("qwen4_moe_softmax_topk(Tensor logits, int top_k) -> (Tensor, Tensor)");
    m.def("qwen4_moe_softmax_topk_masked(Tensor logits, Tensor token_mask_u8, int top_k) -> (Tensor, Tensor)");
    m.def("gdn_prep_verify(Tensor packed_qkv, Tensor a_in, Tensor b_in, Tensor neg_exp_A, Tensor dt_bias, "
          "Tensor conv_state, Tensor conv_taps, Tensor conv_bias, Tensor conv_rows, Tensor num_accepted, "
          "float scale, int has_bias) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("qwen4_qsa_indexer_prep(Tensor raw_k, Tensor raw_key_ring, Tensor slot_mapping_bt, Tensor pos_bt, "
          "Tensor norm_weight, Tensor cos_sin_cache, float eps, int attn_block_size, int pad_slot_start) -> "
          "(Tensor, Tensor, Tensor)");
    m.def("qwen4_qsa_qkv_norm_rope(Tensor qkv, Tensor q_norm_w, Tensor k_norm_w, Tensor positions_3d, "
          "Tensor cos_sin_cache, float eps, int num_heads, int num_kv_heads, int mrope_s1, int mrope_s2) -> "
          "(Tensor, Tensor, Tensor, Tensor)");
    m.def("lfm3_qkv_norm_rope(Tensor qkv, Tensor q_norm_w, Tensor k_norm_w, Tensor positions, "
          "Tensor cos_sin_cache, float eps, int num_heads, int num_kv_heads) -> (Tensor, Tensor, Tensor)");
    m.def("lfm3_attn_gate_f8(Tensor attn_out, Tensor gate, float fp8_max) -> (Tensor, Tensor)");
    m.def("lfm3_gqa_decode_attn(Tensor q, Tensor k_cache, Tensor v_cache, Tensor k_new, Tensor v_new, "
          "Tensor positions, Tensor gate, float scale, int sliding_window, int has_gate) -> Tensor");
}
TORCH_LIBRARY_IMPL(custom_op, HPU, m)
{
    m.impl("gaudi2_add_rms_norm_f8", AddRmsNormF8);
    m.impl("gaudi2_add_rms_norm_f8_bf16", AddRmsNormF8Bf16);
    m.impl("gaudi2_sandwich_rms_norm_f8", SandwichRmsNormF8);
    m.impl("gaudi2_silu_mul_f8", SiluMulF8);
    m.impl("gdn_prep_decode", GdnPrepDecode);
    m.impl("gdn_prep_verify", GdnPrepVerify);
    m.impl("gdn_gated_rms_norm_f8", GdnGatedRmsNormF8);
    m.impl("lfm3_short_conv_decode", Lfm3ShortConvDecode);
    m.impl("qwen4_hc_combine_norm", Qwen4HcCombineNorm);
    m.impl("qwen4_hc_gate_mix", Qwen4HcGateMix);
    m.impl("qwen4_hc_gate_mix_f8", Qwen4HcGateMixF8);
    m.impl("qwen4_moe_softmax_topk", Qwen4MoeSoftmaxTopk);
    m.impl("qwen4_moe_softmax_topk_masked", Qwen4MoeSoftmaxTopkMasked);
    m.impl("qwen4_qsa_indexer_prep", Qwen4QsaIndexerPrep);
    m.impl("qwen4_qsa_qkv_norm_rope", Qwen4QsaQkvNormRope);
    m.impl("lfm3_qkv_norm_rope", Lfm3QkvNormRope);
    m.impl("lfm3_attn_gate_f8", Lfm3AttnGateF8);
    m.impl("lfm3_gqa_decode_attn", Lfm3GqaDecodeAttn);
}
TORCH_LIBRARY_IMPL(custom_op, Meta, m)
{
    m.impl("gaudi2_add_rms_norm_f8", AddRmsNormF8Meta);
    m.impl("gaudi2_add_rms_norm_f8_bf16", AddRmsNormF8Bf16Meta);
    m.impl("gaudi2_sandwich_rms_norm_f8", SandwichRmsNormF8Meta);
    m.impl("gaudi2_silu_mul_f8", SiluMulF8Meta);
    m.impl("gdn_prep_decode", GdnPrepDecodeMeta);
    m.impl("gdn_prep_verify", GdnPrepVerifyMeta);
    m.impl("gdn_gated_rms_norm_f8", GdnGatedRmsNormF8Meta);
    m.impl("lfm3_short_conv_decode", Lfm3ShortConvDecodeMeta);
    m.impl("qwen4_hc_combine_norm", Qwen4HcCombineNormMeta);
    m.impl("qwen4_hc_gate_mix", Qwen4HcGateMixMeta);
    m.impl("qwen4_hc_gate_mix_f8", Qwen4HcGateMixF8Meta);
    m.impl("qwen4_moe_softmax_topk", Qwen4MoeSoftmaxTopkMeta);
    m.impl("qwen4_moe_softmax_topk_masked", Qwen4MoeSoftmaxTopkMaskedMeta);
    m.impl("qwen4_qsa_indexer_prep", Qwen4QsaIndexerPrepMeta);
    m.impl("qwen4_qsa_qkv_norm_rope", Qwen4QsaQkvNormRopeMeta);
    m.impl("lfm3_qkv_norm_rope", Lfm3QkvNormRopeMeta);
    m.impl("lfm3_attn_gate_f8", Lfm3AttnGateF8Meta);
    m.impl("lfm3_gqa_decode_attn", Lfm3GqaDecodeAttnMeta);
}

static const bool kRegistered = Register();
