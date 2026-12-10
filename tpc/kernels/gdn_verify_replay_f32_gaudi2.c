// SPDX-License-Identifier: Apache-2.0
// ReplaySSM GDN verify kernel: FP32 state pool.
#define GDN_IS_16B 0
static inline float64_pair_t gdn_ld_f32_pair(int5 c0, int5 c1, int row, tensor pool)
{
    c0[1] = row;
    c1[1] = row;
    float64_pair_t p = {v_f32_ld_tnsr_b(c0, pool), v_f32_ld_tnsr_b(c1, pool)};
    return p;
}
static inline void gdn_st_f32_pair(int5 c0, int5 c1, int row, tensor pool, float64_pair_t p)
{
    c0[1] = row;
    c1[1] = row;
    v_f32_st_tnsr(c0, pool, p.v1);
    v_f32_st_tnsr(c1, pool, p.v2);
}
#define GDN_LD_STATE_PAIR(c0, c1, row, pool) gdn_ld_f32_pair((c0), (c1), (row), (pool))
#define GDN_ST_STATE_PAIR(c0, c1, row, pool, p) gdn_st_f32_pair((c0), (c1), (row), (pool), (p))
#include "gdn_verify_replay_common.h"
