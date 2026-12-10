// SPDX-License-Identifier: Apache-2.0
// Shared 16-bit (FP16 / BF16) recurrent-state storage + FP32 recurrence math helpers for Gaudi2 TPC
// Gated DeltaNet decode and spec-verify kernels.
//
// Gaudi2's 1-instruction v_convert_{f16,bf16}_to_f32_all_b(vec128) unpacks 128 contiguous 16-bit elements
// into float64_pair_t {v1 = even lanes (0, 2, ..., 126), v2 = odd lanes (1, 3, ..., 127)}, and
// v_convert_f32_to_{f16,bf16}_all_b packs {even, odd} back into 128 contiguous 16-bit elements in one
// instruction. Keeping slice0/slice1 in even/odd lane order throughout the 128-row recurrence eliminates all
// shuffling from the hot loops while halving HBM state traffic and load/store instruction count; value and
// out (FP32 natural order [0..63], [64..127]) are deinterleaved/interleaved once per head outside the loops.
//
// Note on Gaudi2 shuffle.f32: cross-group selection (bit 5) applies per source lane before the 8-lane
// crossbar, so all shuffles below stay strictly within each 8-lane group and cross groups via mov_g + pred.
#pragma once

#include "inkling2_bf16_common.h"

typedef struct
{
    uchar256 m_g_deint;  // within each 8-lane group: [0,2,4,6, 1,3,5,7]
    uchar256 m_g_int;    // within each 8-lane group: [0,4,1,5, 2,6,3,7]
    uchar256 m_xor4;     // within each 8-lane group: swap lo4 <-> hi4
    bool64 in_mid;       // lanes 4..11 of each 16-lane dual-group
} gdn_perm_masks_t;

static inline gdn_perm_masks_t gdn_make_perm_masks(uint64 lid)
{
    const uint64 g_bits = v_u32_shl_b(v_u32_and_b(v_u32_shr_b(lid, 3), 1u), 5) | (uint64)0x80u;
    const uint64 r3 = lid & (uint64)7u;
    const uint64 r4 = lid & (uint64)15u;

    // [0,1,2,3,4,5,6,7] -> [0,2,4,6,1,3,5,7]: local = ((r3 & 3) << 1) | (r3 >> 2)
    const uint64 l_deint = v_u32_shl_b(r3 & (uint64)3u, 1) | v_u32_shr_b(r3, 2);
    // [0,2,4,6,1,3,5,7] -> [0,1,2,3,4,5,6,7]: local = ((r3 & 1) << 2) | (r3 >> 1)
    const uint64 l_int = v_u32_shl_b(r3 & (uint64)1u, 2) | v_u32_shr_b(r3, 1);

    gdn_perm_masks_t m;
    m.m_g_deint = u32_byte_to_shuffle_mask(g_bits | l_deint);
    m.m_g_int = u32_byte_to_shuffle_mask(g_bits | l_int);
    m.m_xor4 = u32_byte_to_shuffle_mask(g_bits | (r3 ^ (uint64)4u));
    m.in_mid = v_u32_cmp_geq_b(r4, 4u) & v_u32_cmp_less_b(r4, 12u);
    return m;
}

// Within each 16-lane dual-group, permute [0..15] -> [0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15].
static inline float64 gdn_dg_deinterleave(float64 x, gdn_perm_masks_t m)
{
    const float64 t = v_f32_shuffle_b(x, m.m_g_deint, 0, x, 1, 0);
    const float64 t_sw = v_f32_mov_group_b(t, 0xFFFFFFFFu, TPC_SW_MOV_G_ALL, t, 1, 0);
    const float64 t_sw4 = v_f32_shuffle_b(t_sw, m.m_xor4, 0, t_sw, 1, 0);
    return v_f32_mov_vb(t_sw4, 0, t, m.in_mid, 0);
}

// Within each 16-lane dual-group, permute [0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15] -> [0..15].
static inline float64 gdn_dg_interleave(float64 x, gdn_perm_masks_t m)
{
    const float64 t_sw = v_f32_mov_group_b(x, 0xFFFFFFFFu, TPC_SW_MOV_G_ALL, x, 1, 0);
    const float64 t_sw4 = v_f32_shuffle_b(t_sw, m.m_xor4, 0, t_sw, 1, 0);
    const float64 blended = v_f32_mov_vb(t_sw4, 0, x, m.in_mid, 0);
    return v_f32_shuffle_b(blended, m.m_g_int, 0, blended, 1, 0);
}

// Convert natural-order [0..63], [64..127] FP32 pair to {even (0,2..126), odd (1,3..127)}.
static inline float64_pair_t gdn_deinterleave_64x2(float64 lo, float64 hi, gdn_perm_masks_t m)
{
    const float64 a = gdn_dg_deinterleave(lo, m);
    const float64 b = gdn_dg_deinterleave(hi, m);
    const float64 a_sw = v_f32_mov_group_b(a, 0xFFFFFFFFu, TPC_SW_MOV_G_ALL, a, 1, 0);
    const float64 b_sw = v_f32_mov_group_b(b, 0xFFFFFFFFu, TPC_SW_MOV_G_ALL, b, 1, 0);

    float64 even = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 0, 2, 0, 0,
                                              SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1, a, 1, 0);
    even = v_f32_mov_dual_group_all_b(a_sw, 0xFFFFFFFFu, 1, 3, 0, 0,
                                      SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1, even, 1, 0);
    even = v_f32_mov_dual_group_all_b(b, 0xFFFFFFFFu, 0, 0, 0, 2,
                                      SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, even, 1, 0);
    even = v_f32_mov_dual_group_all_b(b_sw, 0xFFFFFFFFu, 0, 0, 1, 3,
                                      SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, even, 1, 0);

    float64 odd = v_f32_mov_dual_group_all_b(a_sw, 0xFFFFFFFFu, 0, 2, 0, 0,
                                             SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1, a_sw, 1, 0);
    odd = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 1, 3, 0, 0,
                                     SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1, odd, 1, 0);
    odd = v_f32_mov_dual_group_all_b(b_sw, 0xFFFFFFFFu, 0, 0, 0, 2,
                                     SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, odd, 1, 0);
    odd = v_f32_mov_dual_group_all_b(b, 0xFFFFFFFFu, 0, 0, 1, 3,
                                     SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, odd, 1, 0);

    float64_pair_t out = {even, odd};
    return out;
}

// Convert {even (0,2..126), odd (1,3..127)} FP32 pair back to natural-order [0..63], [64..127].
static inline float64_pair_t gdn_interleave_64x2(float64 even, float64 odd, gdn_perm_masks_t m)
{
    const float64 e_sw = v_f32_mov_group_b(even, 0xFFFFFFFFu, TPC_SW_MOV_G_ALL, even, 1, 0);
    const float64 o_sw = v_f32_mov_group_b(odd, 0xFFFFFFFFu, TPC_SW_MOV_G_ALL, odd, 1, 0);

    float64 a = v_f32_mov_dual_group_all_b(even, 0xFFFFFFFFu, 0, 0, 1, 0,
                                           SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP2, even, 1, 0);
    a = v_f32_mov_dual_group_all_b(e_sw, 0xFFFFFFFFu, 0, 0, 0, 1,
                                   SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP3, a, 1, 0);
    a = v_f32_mov_dual_group_all_b(o_sw, 0xFFFFFFFFu, 0, 0, 1, 0,
                                   SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP2, a, 1, 0);
    a = v_f32_mov_dual_group_all_b(odd, 0xFFFFFFFFu, 0, 0, 0, 1,
                                   SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP3, a, 1, 0);

    float64 b = v_f32_mov_dual_group_all_b(even, 0xFFFFFFFFu, 2, 0, 3, 0,
                                           SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP2, even, 1, 0);
    b = v_f32_mov_dual_group_all_b(e_sw, 0xFFFFFFFFu, 0, 2, 0, 3,
                                   SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP3, b, 1, 0);
    b = v_f32_mov_dual_group_all_b(o_sw, 0xFFFFFFFFu, 2, 0, 3, 0,
                                   SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP2, b, 1, 0);
    b = v_f32_mov_dual_group_all_b(odd, 0xFFFFFFFFu, 0, 2, 0, 3,
                                   SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP3, b, 1, 0);

    float64_pair_t out = {
        gdn_dg_interleave(a, m),
        gdn_dg_interleave(b, m),
    };
    return out;
}
