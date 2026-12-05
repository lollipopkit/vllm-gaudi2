// SPDX-License-Identifier: Apache-2.0
// Fused zero-LUT Qwen4 MoE router softmax + top-K + renorm (FP32 logits) on Gaudi2 TPC.
#define LOGITS_IS_BF16 0
#include "qwen4_moe_softmax_topk_common.h"
