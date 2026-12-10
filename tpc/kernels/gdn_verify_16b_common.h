// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet spec-decode verification with 16-bit (FP16 or BF16) HBM state storage and FP32 compute.
// Included by gdn_verify_f16_gaudi2.c and gdn_verify_bf16_gaudi2.c with GDN_STATE_VEC_T /
// GDN_LD_STATE_RAW / GDN_CVT_STATE_TO_F32 / GDN_ST_STATE_F32.
#pragma once

#include "gdn_16b_common.h"

#define DIM 128
#define LANES 64

__local__ float64 slice0[DIM];  // even value columns 0, 2, ..., 126 (FP32)
__local__ float64 slice1[DIM];  // odd  value columns 1, 3, ..., 127 (FP32)

void main(tensor pool, tensor kq, tensor value, tensor decay_t, tensor beta_t, tensor kqdot_t, tensor rows, tensor out)
{
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;
    const int num_v_heads = get_dim_size(value, 1);
    const int num_k_heads = get_dim_size(kq, 2);
    const int heads_per_key = num_v_heads / num_k_heads;
    const int tokens = get_dim_size(value, 2);
    const int max_slots = get_dim_size(pool, 3);

    for (int b = is_start[2]; b < is_end[2]; b++)
    {
        int5 rc = {0, b, 0, 0, 0};
        int load_row = s_i32_ld_g((__global__ int*)gen_addr(rc, rows));
        if (load_row < 0 || load_row >= max_slots)
            load_row = max_slots - 1;

        for (int h = is_start[1]; h < is_end[1]; h++)
        {
            const int kh = (heads_per_key == 2) ? (h >> 1) : (h / heads_per_key);

            // Pass 0: branchless software-pipelined initial 16-bit state load fused with token 0 projections.
            float64_pair_t ka = {0.0f, 0.0f}, qa = {0.0f, 0.0f};
            float64_pair_t kb = {0.0f, 0.0f}, qb = {0.0f, 0.0f};
            int5 sc = {0, 0, h, load_row, 0};
            int5 kqc = {0, 0, kh, 0, b};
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
                kqc[0] = i;
                kqc[1] = 0;
                const float64 k0 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));
                kqc[1] = 1;
                const float64 q0 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));
                kqc[0] = i + 1;
                const float64 q1 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));
                kqc[1] = 0;
                const float64 k1 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));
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
                kqc[0] = DIM - 2;
                kqc[1] = 0;
                const float64 k0 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));
                kqc[1] = 1;
                const float64 q0 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));
                kqc[0] = DIM - 1;
                const float64 q1 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));
                kqc[1] = 0;
                const float64 k1 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));
                slice0[DIM - 2] = pa.v1;
                slice1[DIM - 2] = pa.v2;
                slice0[DIM - 1] = pb.v1;
                slice1[DIM - 1] = pb.v2;
                ka = v_f32_mac_x2_b(pa, k0, k0, ka);
                qa = v_f32_mac_x2_b(pa, q0, q0, qa);
                kb = v_f32_mac_x2_b(pb, k1, k1, kb);
                qb = v_f32_mac_x2_b(pb, q1, q1, qb);
            }

            // Intermediate tokens t = 0 .. tokens - 2: emit out[t], update S'_t in FP32 VLM and 16-bit pool,
            // and project token t + 1 from S'_t in VRF using dual-vector x2 ops. Keeping VLM in FP32 across
            // the T-token chain avoids intermediate 16-bit re-quantization drift while each pool checkpoint is
            // stored in 16-bit for rollback on the next step.
            for (int t = 0; t < tokens - 1; t++)
            {
                int5 hc = {h, t, b, 0, 0};
                const float64 decay = v_f32_ld_g((__global__ float*)gen_addr(hc, decay_t));
                const float64 beta = v_f32_ld_g((__global__ float*)gen_addr(hc, beta_t));
                int5 kc = {kh, t, b, 0, 0};
                const float64 kq_dot = v_f32_ld_g((__global__ float*)gen_addr(kc, kqdot_t));

                const gdn_perm_masks_t pm = gdn_make_perm_masks(read_lane_id_4b_b());
                int5 vc = {0, h, t, b, 0};
                const float64 v_lo = v_f32_ld_tnsr_b(vc, value);
                vc[0] = LANES;
                const float64 v_hi = v_f32_ld_tnsr_b(vc, value);
                const float64_pair_t vp = gdn_deinterleave_64x2(v_lo, v_hi, pm);
                const float64 d0 = (vp.v1 - decay * (ka.v1 + kb.v1)) * beta;
                const float64 d1 = (vp.v2 - decay * (ka.v2 + kb.v2)) * beta;
                const float64_pair_t dp = {d0, d1};
                const float64 o_even = v_f32_mac_b(d0, kq_dot, decay * (qa.v1 + qb.v1));
                const float64 o_odd = v_f32_mac_b(d1, kq_dot, decay * (qa.v2 + qb.v2));
                const float64_pair_t op = gdn_interleave_64x2(o_even, o_odd, pm);
                vc[0] = 0;
                v_f32_st_tnsr(vc, out, op.v1);
                vc[0] = LANES;
                v_f32_st_tnsr(vc, out, op.v2);

                rc[0] = t + 1;
                int store_row = s_i32_ld_g((__global__ int*)gen_addr(rc, rows));
                if (store_row < 0 || store_row >= max_slots)
                    store_row = max_slots - 1;
                sc[3] = store_row;

                ka.v1 = 0.0f; ka.v2 = 0.0f;
                qa.v1 = 0.0f; qa.v2 = 0.0f;
                kb.v1 = 0.0f; kb.v2 = 0.0f;
                qb.v1 = 0.0f; qb.v2 = 0.0f;
                int5 cur_k = {0, 0, kh, t, b};
                int5 nxt_kq = {0, 0, kh, t + 1, b};
                #pragma loop_unroll(2)
                for (int i = 0; i < DIM; i += 2)
                {
                    cur_k[0] = i;
                    const float64 k0 = v_f32_ld_g((__global__ float*)gen_addr(cur_k, kq));
                    const float64_pair_t s0 = {slice0[i], slice1[i]};
                    const float64_pair_t r0 = v_f32_mac_x2_b(dp, k0, k0, v_f32_mul_x2_b(s0, decay, decay));
                    slice0[i] = r0.v1;
                    slice1[i] = r0.v2;
                    sc[1] = i;
                    GDN_ST_STATE_F32(sc, pool, r0);
                    nxt_kq[0] = i;
                    nxt_kq[1] = 0;
                    const float64 nk0 = v_f32_ld_g((__global__ float*)gen_addr(nxt_kq, kq));
                    nxt_kq[1] = 1;
                    const float64 nq0 = v_f32_ld_g((__global__ float*)gen_addr(nxt_kq, kq));
                    ka = v_f32_mac_x2_b(r0, nk0, nk0, ka);
                    qa = v_f32_mac_x2_b(r0, nq0, nq0, qa);

                    cur_k[0] = i + 1;
                    const float64 k1 = v_f32_ld_g((__global__ float*)gen_addr(cur_k, kq));
                    const float64_pair_t s1 = {slice0[i + 1], slice1[i + 1]};
                    const float64_pair_t r1 = v_f32_mac_x2_b(dp, k1, k1, v_f32_mul_x2_b(s1, decay, decay));
                    slice0[i + 1] = r1.v1;
                    slice1[i + 1] = r1.v2;
                    sc[1] = i + 1;
                    GDN_ST_STATE_F32(sc, pool, r1);
                    nxt_kq[0] = i + 1;
                    nxt_kq[1] = 0;
                    const float64 nk1 = v_f32_ld_g((__global__ float*)gen_addr(nxt_kq, kq));
                    nxt_kq[1] = 1;
                    const float64 nq1 = v_f32_ld_g((__global__ float*)gen_addr(nxt_kq, kq));
                    kb = v_f32_mac_x2_b(r1, nk1, nk1, kb);
                    qb = v_f32_mac_x2_b(r1, nq1, nq1, qb);
                }
            }

            // Final token t = tokens - 1: emit out[t] and stream updated 16-bit state straight to pool.
            const int last_t = tokens - 1;
            int5 hc = {h, last_t, b, 0, 0};
            const float64 decay = v_f32_ld_g((__global__ float*)gen_addr(hc, decay_t));
            const float64 beta = v_f32_ld_g((__global__ float*)gen_addr(hc, beta_t));
            int5 kc = {kh, last_t, b, 0, 0};
            const float64 kq_dot = v_f32_ld_g((__global__ float*)gen_addr(kc, kqdot_t));

            const gdn_perm_masks_t pm = gdn_make_perm_masks(read_lane_id_4b_b());
            int5 vc = {0, h, last_t, b, 0};
            const float64 v_lo = v_f32_ld_tnsr_b(vc, value);
            vc[0] = LANES;
            const float64 v_hi = v_f32_ld_tnsr_b(vc, value);
            const float64_pair_t vp = gdn_deinterleave_64x2(v_lo, v_hi, pm);
            const float64 d0 = (vp.v1 - decay * (ka.v1 + kb.v1)) * beta;
            const float64 d1 = (vp.v2 - decay * (ka.v2 + kb.v2)) * beta;
            const float64_pair_t dp = {d0, d1};
            const float64 o_even = v_f32_mac_b(d0, kq_dot, decay * (qa.v1 + qb.v1));
            const float64 o_odd = v_f32_mac_b(d1, kq_dot, decay * (qa.v2 + qb.v2));
            const float64_pair_t op = gdn_interleave_64x2(o_even, o_odd, pm);
            vc[0] = 0;
            v_f32_st_tnsr(vc, out, op.v1);
            vc[0] = LANES;
            v_f32_st_tnsr(vc, out, op.v2);

            rc[0] = tokens;
            int store_row = s_i32_ld_g((__global__ int*)gen_addr(rc, rows));
            if (store_row < 0 || store_row >= max_slots)
                store_row = max_slots - 1;
            sc[3] = store_row;
            int5 last_k = {0, 0, kh, last_t, b};
            #pragma loop_unroll(4)
            for (int i = 0; i < DIM; i += 2)
            {
                last_k[0] = i;
                const float64 k0 = v_f32_ld_g((__global__ float*)gen_addr(last_k, kq));
                last_k[0] = i + 1;
                const float64 k1 = v_f32_ld_g((__global__ float*)gen_addr(last_k, kq));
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
