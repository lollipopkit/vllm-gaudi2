// SPDX-License-Identifier: Apache-2.0
// Glue code for ReplaySSM Gated DeltaNet spec-verify and commit kernels (f32/f16/bf16 KV-major state).
#pragma once

#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

class GdnVerifyReplayGaudi2
{
public:
    static constexpr const char* kGuid = "gdn_verify_replay_gaudi2";
    static constexpr int kDim = 128;
    static constexpr int kMaxReplay = 8;
    static constexpr int kReplayWidth = 320;  // k[0..127], d[128..255], decay[256..319]

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};

class GdnReplayCommitGaudi2
{
public:
    static constexpr const char* kGuid = "gdn_replay_commit_gaudi2";
    static constexpr int kDim = 128;
    static constexpr int kReplayWidth = 320;

    tpc_lib_api::GlueCodeReturn GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]);
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation* out_defs);
};
