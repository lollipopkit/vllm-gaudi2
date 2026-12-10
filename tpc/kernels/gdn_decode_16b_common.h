// SPDX-License-Identifier: Apache-2.0
// Single-token Gated DeltaNet decode step with 16-bit (FP16 or BF16) HBM state storage and FP32 compute.
// Included by gdn_decode_f16_gaudi2.c and gdn_decode_bf16_gaudi2.c with GDN_STATE_VEC_T /
// GDN_LD_STATE_RAW / GDN_CVT_STATE_TO_F32 / GDN_ST_STATE_F32.
#pragma once

#include "gdn_16b_common.h"

#define DIM 128
#define LANES 64

__local__ float64 slice0[DIM];  // even value columns 0, 2, ..., 126 (FP32)
__local__ float64 slice1[DIM];  // odd  value columns 1, 3, ..., 127 (FP32)

void main(tensor pool, tensor qk, tensor value, tensor decay_t, tensor beta_t, tensor kqdot_t, tensor slots_t,
          tensor out, float scale)
{
    const int key_heads = get_dim_size(qk, 1) / 2;
    const int heads = get_dim_size(value, 1);
    const int heads_per_key = heads / key_heads;
    const int max_slots = get_dim_size(pool, 3);
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    for (int b = is_start[2]; b < is_end[2]; b++)
    {
        int5 slc = {b, 0, 0, 0, 0};
        int row = s_i32_ld_g((__global__ int*)gen_addr(slc, slots_t));
        if (row < 0 || row >= max_slots)
            row = max_slots - 1;
        for (int h = is_start[1]; h < is_end[1]; h++)
        {
            const int kh = (heads_per_key == 2) ? (h >> 1) : (h / heads_per_key);
            int5 cc = {h, b, 0, 0, 0};
            const float64 decay = v_f32_ld_g((__global__ float*)gen_addr(cc, decay_t));
            const float64 beta = v_f32_ld_g((__global__ float*)gen_addr(cc, beta_t));
            cc[0] = kh;
            const float64 kq_dot = v_f32_ld_g((__global__ float*)gen_addr(cc, kqdot_t));

            float64_pair_t ka = {0.0f, 0.0f}, qa = {0.0f, 0.0f};  // even rows
            float64_pair_t kb = {0.0f, 0.0f}, qb = {0.0f, 0.0f};  // odd rows
            int5 sc = {0, 0, h, row, 0};
            int5 kc = {0, key_heads + kh, b, 0, 0};
            int5 qc = {0, kh, b, 0, 0};
            // Pass 1: branchless software-pipelined 1x 256B load + 1x convert + 2x mac.f32 x2 per row.
            sc[1] = 0;
            GDN_STATE_VEC_T raw0 = GDN_LD_STATE_RAW(sc, pool);
            sc[1] = 1;
            GDN_STATE_VEC_T raw1 = GDN_LD_STATE_RAW(sc, pool);
            for (int i = 0; i < DIM - 2; i += 2)
            {
                const float64_pair_t pa = GDN_CVT_STATE_TO_F32(raw0);
                const float64_pair_t pb = GDN_CVT_STATE_TO_F32(raw1);
                sc[1] = i + 2;
                raw0 = GDN_LD_STATE_RAW(sc, pool);
                sc[1] = i + 3;
                raw1 = GDN_LD_STATE_RAW(sc, pool);
                kc[0] = i;
                qc[0] = i;
                const float64 k0 = v_f32_ld_g((__global__ float*)gen_addr(kc, qk));
                const float64 q0 = v_f32_ld_g((__global__ float*)gen_addr(qc, qk));
                kc[0] = i + 1;
                qc[0] = i + 1;
                const float64 q1 = v_f32_ld_g((__global__ float*)gen_addr(qc, qk));
                const float64 k1 = v_f32_ld_g((__global__ float*)gen_addr(kc, qk));
                slice0[i] = pa.v1;
                slice1[i] = pa.v2;
                slice0[i + 1] = pb.v1;
                slice1[i + 1] = pb.v2;
                ka = v_f32_mac_x2_b(pa, k0, k0, ka);
                qa = v_f32_mac_x2_b(pa, q0, q0, qa);
                kb = v_f32_mac_x2_b(pb, k1, k1, kb);
                qb = v_f32_mac_x2_b(pb, q1, q1, qb);
            }
            {
                const float64_pair_t pa = GDN_CVT_STATE_TO_F32(raw0);
                const float64_pair_t pb = GDN_CVT_STATE_TO_F32(raw1);
                kc[0] = DIM - 2;
                qc[0] = DIM - 2;
                const float64 k0 = v_f32_ld_g((__global__ float*)gen_addr(kc, qk));
                const float64 q0 = v_f32_ld_g((__global__ float*)gen_addr(qc, qk));
                kc[0] = DIM - 1;
                qc[0] = DIM - 1;
                const float64 q1 = v_f32_ld_g((__global__ float*)gen_addr(qc, qk));
                const float64 k1 = v_f32_ld_g((__global__ float*)gen_addr(kc, qk));
                slice0[DIM - 2] = pa.v1;
                slice1[DIM - 2] = pa.v2;
                slice0[DIM - 1] = pb.v1;
                slice1[DIM - 1] = pb.v2;
                ka = v_f32_mac_x2_b(pa, k0, k0, ka);
                qa = v_f32_mac_x2_b(pa, q0, q0, qa);
                kb = v_f32_mac_x2_b(pb, k1, k1, kb);
                qb = v_f32_mac_x2_b(pb, q1, q1, qb);
            }

            // Deinterleave value [0..63],[64..127] -> {even, odd}, compute delta & out, interleave out back.
            const gdn_perm_masks_t pm = gdn_make_perm_masks(read_lane_id_4b_b());
            int5 vc = {0, h, b, 0, 0};
            const float64 v_lo = v_f32_ld_tnsr_b(vc, value);
            vc[0] = LANES;
            const float64 v_hi = v_f32_ld_tnsr_b(vc, value);
            const float64_pair_t vp = gdn_deinterleave_64x2(v_lo, v_hi, pm);
            const float64 d0 = (vp.v1 - decay * (ka.v1 + kb.v1)) * beta;
            const float64 d1 = (vp.v2 - decay * (ka.v2 + kb.v2)) * beta;
            const float64_pair_t dp = {d0, d1};
            const float64 o_even = v_f32_mac_b(d0, kq_dot, decay * (qa.v1 + qb.v1)) * scale;
            const float64 o_odd = v_f32_mac_b(d1, kq_dot, decay * (qa.v2 + qb.v2)) * scale;
            const float64_pair_t op = gdn_interleave_64x2(o_even, o_odd, pm);
            vc[0] = 0;
            v_f32_st_tnsr(vc, out, op.v1);
            vc[0] = LANES;
            v_f32_st_tnsr(vc, out, op.v2);

            // Pass 2: 1x mul.x2 + 1x mac.x2 + 1x convert + 1x st_tnsr per row (128 lanes/row).
            #pragma loop_unroll(4)
            for (int i = 0; i < DIM; i += 2)
            {
                kc[0] = i;
                const float64 k0 = v_f32_ld_g((__global__ float*)gen_addr(kc, qk));
                kc[0] = i + 1;
                const float64 k1 = v_f32_ld_g((__global__ float*)gen_addr(kc, qk));
                const float64_pair_t s0 = {slice0[i], slice1[i]};
                const float64_pair_t s1 = {slice0[i + 1], slice1[i + 1]};
                const float64_pair_t p0 = v_f32_mac_x2_b(dp, k0, k0, v_f32_mul_x2_b(s0, decay, decay));
                const float64_pair_t p1 = v_f32_mac_x2_b(dp, k1, k1, v_f32_mul_x2_b(s1, decay, decay));
                sc[1] = i;
                GDN_ST_STATE_F32(sc, pool, p0);
                sc[1] = i + 1;
                GDN_ST_STATE_F32(sc, pool, p1);
            }
        }
    }
}
