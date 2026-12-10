// SPDX-License-Identifier: Apache-2.0
// Single-token Gated DeltaNet decode step: BF16 HBM state pool, FP32 recurrence math.
#define GDN_STATE_VEC_T bfloat128
#define GDN_LD_STATE_RAW(coord, tnsr) v_bf16_ld_tnsr_b((coord), (tnsr))
#define GDN_CVT_STATE_TO_F32(raw) v_convert_bf16_to_f32_all_b((raw))
#define GDN_ST_STATE_F32(coord, tnsr, pair) v_bf16_st_tnsr((coord), (tnsr), v_convert_f32_to_bf16_all_b((pair)))
#include "gdn_decode_16b_common.h"
