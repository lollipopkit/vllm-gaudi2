// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet spec-decode verification: FP16 HBM state pool, FP32 recurrence math.
#define GDN_STATE_VEC_T half128
#define GDN_LD_STATE_RAW(coord, tnsr) v_f16_ld_tnsr_b((coord), (tnsr))
#define GDN_CVT_STATE_TO_F32(raw) v_convert_f16_to_f32_all_b((raw))
#define GDN_ST_STATE_F32(coord, tnsr, pair) \
    v_f16_st_tnsr((coord), (tnsr), v_convert_f32_to_f16_all_b((pair), SW_CLIP_FP))
#include "gdn_verify_16b_common.h"
