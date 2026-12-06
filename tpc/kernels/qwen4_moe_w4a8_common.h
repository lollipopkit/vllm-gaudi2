// SPDX-License-Identifier: Apache-2.0
// Shared W4A8 (packed 2x4-bit weight -> 1-cycle v_u8_shuffle register LUT -> FP8 E4M3 -> v_f8_mac_acc32)
// helpers for Qwen4 MoE Gaudi2 TPC kernels.
//
// Design notes:
//   - Zero SFU LUTs (all transcendental math in w13 uses gaudi2_fp8_common.h silu_fast_bf16_x2).
//   - Packing: 2 consecutive K-steps per uint8 byte (low nibble [3:0] = k_even, high nibble [7:4] = k_odd),
//     cutting MoE weight HBM traffic exactly in half vs FP8.
//   - Register LUT: a 16-entry FP8 E4M3 codebook (4 scalar int32 params -> 16 bytes) is replicated 16x
//     across a single uchar256 VRF register in 4 instructions (zero VLM, zero memory loads).
//   - Both symmetric signed INT4 [-8..+7] and OCP FP4 E2M1 {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}
//     are 100% bit-exact in Gaudi2 FP8 E4M3 (f8_143), so one kernel supports both formats at zero loss.
//   - Gaudi2 SHUFFLE.U8 control byte within each 64-byte dual-group: 0x80 | (group << 5) | lane[4:0].
//     With the 16-entry LUT at lanes 0..15 of group 0 in every dual-group, 0x80 | nibble maps all 256
//     4-bit nibbles directly to FP8 E4M3 in 1 VPU cycle!
#pragma once

#include "gaudi2_fp8_common.h"

#ifndef W_LD_SW
#define W_LD_SW SW_L0CD
#endif

typedef struct
{
    minifloat256 w0;
    minifloat256 w1;
    minifloat256 w2;
    minifloat256 w3;
} w4_f8_quad_t;

static inline minifloat256 u8_to_f8_vec(uchar256 v)
{
    union {
        uchar256 u;
        minifloat256 f;
    } cvt;
    cvt.u = v;
    return cvt.f;
}

// Replicate a 16-byte FP8 E4M3 LUT (passed as 4 little-endian int32 words) 16x across all 256 bytes
// of a single uchar256 register so every 64-byte dual-group has lut[0..15] at group-0 lanes 0..15.
static inline uchar256 build_lut16_u8(int lut0, int lut1, int lut2, int lut3, uint64 lid)
{
    const int64 q = (int64)(lid & (uint64)3u);
    int64 v = (int64)lut0;
    v = v_i32_mov_vb(lut1, 0, v, v_i32_cmp_eq_b(q, 1), 0);
    v = v_i32_mov_vb(lut2, 0, v, v_i32_cmp_eq_b(q, 2), 0);
    v = v_i32_mov_vb(lut3, 0, v, v_i32_cmp_eq_b(q, 3), 0);
    union {
        int64 i;
        uchar256 c;
    } cvt;
    cvt.i = v;
    return cvt.c;
}

// Interleaved 4-way nibble unpack + 1-cycle 256-lane register LUT lookup -> 4x FP8 E4M3 vectors.
// Separating the 3 stages (extract -> set valid bit 0x80 -> shuffle) gives 4-way ILP, completely
// hiding Gaudi2's 4-cycle VPU latency between dependent instructions.
static inline w4_f8_quad_t w4_unpack_2x256(uchar256 p0, uchar256 p1, uchar256 lut_f8,
                                           uchar256 mask_0f, uchar256 mask_80, char256 shift_4)
{
    const uchar256 n0 = v_u8_and_b(p0, mask_0f);
    const uchar256 n1 = v_u8_shr_b(p0, shift_4);
    const uchar256 n2 = v_u8_and_b(p1, mask_0f);
    const uchar256 n3 = v_u8_shr_b(p1, shift_4);

    const uchar256 i0 = v_u8_or_b(n0, mask_80);
    const uchar256 i1 = v_u8_or_b(n1, mask_80);
    const uchar256 i2 = v_u8_or_b(n2, mask_80);
    const uchar256 i3 = v_u8_or_b(n3, mask_80);

    w4_f8_quad_t out;
    out.w0 = u8_to_f8_vec(v_u8_shuffle_b(lut_f8, i0, 0, lut_f8, 1, 0));
    out.w1 = u8_to_f8_vec(v_u8_shuffle_b(lut_f8, i1, 0, lut_f8, 1, 0));
    out.w2 = u8_to_f8_vec(v_u8_shuffle_b(lut_f8, i2, 0, lut_f8, 1, 0));
    out.w3 = u8_to_f8_vec(v_u8_shuffle_b(lut_f8, i3, 0, lut_f8, 1, 0));
    return out;
}
