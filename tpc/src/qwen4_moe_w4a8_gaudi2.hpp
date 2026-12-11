// SPDX-License-Identifier: Apache-2.0
// Glue code for Qwen4 W4A8 MoE Gaudi2 TPC kernels:
//   - qwen4_moe_w4a8_w13_gaudi2:       expert-grouped W4A8 w13 GEMV + zero-LUT SwiGLU + compact FP8 quant
//   - qwen4_moe_w4a8_w2_gaudi2:        expert-grouped W4A8 w2 GEMV -> BF16
//   - qwen4_moe_topk_sum_bf16_gaudi2:  fused BF16 MoE top-k reduction -> BF16
//   - qwen4_moe_bin_tiles_gaudi2:      pigeonhole fixed-tile router binning for MME prefill
//   - qwen4_moe_w4_unpack_w13_bf16_gaudi2: 24-core W4 -> BF16 unpack for MME w13
//   - qwen4_moe_w4_unpack_w2_bf16_gaudi2:  24-core W4 -> BF16 unpack for MME w2
#pragma once

#include <cstdint>

#ifndef QWEN4_MOE_W4A8_PARAMS_ONLY
#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"
#endif

namespace qwen4_w4a8_tpc
{
// 16-entry FP8 E4M3 (f8_143) codebooks packed as 4 little-endian int32 words.
// Every value in both signed INT4 [-8..+7] and OCP FP4 E2M1 is 100% bit-exact in f8_143.

// Signed 2's-complement INT4: nibble 0..7 -> 0..+7, nibble 8..15 -> -8..-1.
inline constexpr int32_t kInt4Lut[4] = {
    static_cast<int32_t>(0x44403800u),  // [ 0, +1, +2, +3]
    static_cast<int32_t>(0x4E4C4A48u),  // [+4, +5, +6, +7]
    static_cast<int32_t>(0xCACCCED0u),  // [-8, -7, -6, -5]
    static_cast<int32_t>(0xB8C0C4C8u),  // [-4, -3, -2, -1]
};

// OCP Microscaling FP4 E2M1: {+0, +0.5, +1, +1.5, +2, +3, +4, +6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}.
inline constexpr int32_t kFp4E2M1Lut[4] = {
    static_cast<int32_t>(0x3C383000u),  // [+0.0, +0.5, +1.0, +1.5]
    static_cast<int32_t>(0x4C484440u),  // [+2.0, +3.0, +4.0, +6.0]
    static_cast<int32_t>(0xBCB8B080u),  // [-0.0, -0.5, -1.0, -1.5]
    static_cast<int32_t>(0xCCC8C4C0u),  // [-2.0, -3.0, -4.0, -6.0]
};

struct W13Params
{
    float fp8Max;
    int32_t lut[4];
};

struct W2Params
{
    int32_t lut[4];
};

struct BinTilesParams
{
    int32_t numExperts;
    int32_t tileM;
    int32_t maxTiles;
};

struct CombineFinalizeParams
{
    int32_t hasShared;
    int32_t hasGate;
    int32_t hasMask;
};
}  // namespace qwen4_w4a8_tpc

#ifndef QWEN4_MOE_W4A8_PARAMS_ONLY
class Qwen4MoeW4A8W13Gaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_moe_w4a8_w13_gaudi2";
    using Params = qwen4_w4a8_tpc::W13Params;
    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4MoeW4A8W2Gaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_moe_w4a8_w2_gaudi2";
    using Params = qwen4_w4a8_tpc::W2Params;
    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4MoeTopkSumBf16Gaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_moe_topk_sum_bf16_gaudi2";
    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4MoeCombineFinalizeBf16Gaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_moe_combine_finalize_bf16_gaudi2";
    using Params = qwen4_w4a8_tpc::CombineFinalizeParams;
    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4MoeBinTilesGaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_moe_bin_tiles_gaudi2";
    using Params = qwen4_w4a8_tpc::BinTilesParams;
    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4MoeW4UnpackW13Bf16Gaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_moe_w4_unpack_w13_bf16_gaudi2";
    using Params = qwen4_w4a8_tpc::W2Params;
    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class Qwen4MoeW4UnpackW2Bf16Gaudi2
{
public:
    static constexpr const char* kGuid = "qwen4_moe_w4_unpack_w2_bf16_gaudi2";
    using Params = qwen4_w4a8_tpc::W2Params;
    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};
#endif
