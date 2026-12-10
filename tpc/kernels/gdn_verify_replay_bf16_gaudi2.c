// SPDX-License-Identifier: Apache-2.0
// ReplaySSM GDN verify kernel: BF16 state pool, FP32 compute.
#define GDN_IS_16B 1
static inline float64_pair_t gdn_ld_bf16_pair(int5 c0, int5 c1, int row, tensor pool)
{
    (void)c1;
    c0[1] = row;
    return v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, pool));
}
static inline void gdn_st_bf16_pair(int5 c0, int5 c1, int row, tensor pool, float64_pair_t p)
{
    (void)c1;
    c0[1] = row;
    v_bf16_st_tnsr(c0, pool, v_convert_f32_to_bf16_all_b(p));
}
#define GDN_LD_STATE_PAIR(c0, c1, row, pool) gdn_ld_bf16_pair((c0), (c1), (row), (pool))
#define GDN_ST_STATE_PAIR(c0, c1, row, pool, p) gdn_st_bf16_pair((c0), (c1), (row), (pool), (p))
#include "gdn_verify_replay_common.h"
