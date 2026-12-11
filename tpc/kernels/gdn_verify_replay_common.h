// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet speculative-decode verification with deferred closed-form rank-1 state replay (ReplaySSM).
//
// Each request owns ONLY 1 row in `pool` (instead of 1 + k rows) plus a tiny per-head replay buffer
// `replay_buf [320, T_cap, HV, slots] f32` storing (k[0..127], d[128..255], decay[256..319]) per token:
//   - Pass 0 reads pool[slot] once, applies the closed-form rank-n update for the previous step's
//     accepted tokens `n = replay_n[b]` (0..min(T_cap, 8)):
//       S_n = (prod_{j=0}^{n-1} g_j) * S_0 + sum_{r=0}^{n-1} ((prod_{j=r+1}^{n-1} g_j) * d_r) * k_r^T
//     writes S_n back to pool[slot] ONCE (skipped when n == 0), caches S_n in VLM, and projects token 0.
//   - Tokens t = 0 .. T - 2 update S in VLM only (ZERO HBM state writes), save (k_t, d_t, decay_t) to
//     replay_buf, and project token t + 1 from VRF.
//   - Final token t = T - 1 emits out[T - 1] and saves (k_{T-1}, d_{T-1}, decay_{T-1}) to replay_buf,
//     skipping the entire 128-row final state update loop.
//
// Included by gdn_verify_replay_{f32,f16,bf16}_gaudi2.c with GDN_IS_16B, GDN_LD_STATE_PAIR, GDN_ST_STATE_PAIR.
#pragma once

#if GDN_IS_16B
#include "gdn_16b_common.h"
#endif

#define DIM 128
#define LANES 64
#define MAX_REPLAY 8

__local__ float64 slice0[DIM];
__local__ float64 slice1[DIM];
__local__ float64 rep_d0[MAX_REPLAY];
__local__ float64 rep_d1[MAX_REPLAY];

static inline void gdn_save_replay_entry(tensor kq, tensor replay_buf, int kh, int h, int t, int b, int slot,
                                         float64 d0, float64 d1, float64 decay)
{
    int5 kc = {0, 0, kh, t, b};
    const float64 kt0 = v_f32_ld_tnsr_b(kc, kq);
    kc[0] = LANES;
    const float64 kt1 = v_f32_ld_tnsr_b(kc, kq);
    int5 rbc = {0, t, h, slot, 0};
    v_f32_st_tnsr(rbc, replay_buf, kt0);
    rbc[0] = LANES;
    v_f32_st_tnsr(rbc, replay_buf, kt1);
    rbc[0] = 128;
    v_f32_st_tnsr(rbc, replay_buf, d0);
    rbc[0] = 192;
    v_f32_st_tnsr(rbc, replay_buf, d1);
    rbc[0] = 256;
    v_f32_st_tnsr(rbc, replay_buf, decay);
}

#define GDN_PASS0_COMMIT_LOOP(REPLAY_BODY)                                                                \
    do                                                                                                    \
    {                                                                                                     \
        for (int i = 0; i < DIM; i += 2)                                                                  \
        {                                                                                                 \
            float64_pair_t pa = GDN_LD_STATE_PAIR(sc0, sc1, i, pool);                                     \
            float64_pair_t pb = GDN_LD_STATE_PAIR(sc0, sc1, i + 1, pool);                                 \
            pa = v_f32_mul_x2_b(pa, G, G);                                                                \
            pb = v_f32_mul_x2_b(pb, G, G);                                                                \
            REPLAY_BODY                                                                                   \
            kqc[0] = i;                                                                                   \
            kqc[1] = 0;                                                                                   \
            const float64 k0 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));                          \
            kqc[1] = 1;                                                                                   \
            const float64 q0 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));                          \
            kqc[0] = i + 1;                                                                               \
            const float64 q1 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));                          \
            kqc[1] = 0;                                                                                   \
            const float64 k1 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));                          \
            GDN_ST_STATE_PAIR(sc0, sc1, i, pool, pa);                                                     \
            GDN_ST_STATE_PAIR(sc0, sc1, i + 1, pool, pb);                                                 \
            slice0[i] = pa.v1;                                                                            \
            slice1[i] = pa.v2;                                                                            \
            slice0[i + 1] = pb.v1;                                                                        \
            slice1[i + 1] = pb.v2;                                                                        \
            ka = v_f32_mac_x2_b(pa, k0, k0, ka);                                                          \
            qa = v_f32_mac_x2_b(pa, q0, q0, qa);                                                          \
            kb = v_f32_mac_x2_b(pb, k1, k1, kb);                                                          \
            qb = v_f32_mac_x2_b(pb, q1, q1, qb);                                                          \
        }                                                                                                 \
    } while (0)

#define GDN_PASS0_COMMIT_LOOP_1ROW(REPLAY_BODY_1)                                                         \
    do                                                                                                    \
    {                                                                                                     \
        for (int i = 0; i < DIM; i++)                                                                     \
        {                                                                                                 \
            float64_pair_t pa = GDN_LD_STATE_PAIR(sc0, sc1, i, pool);                                     \
            pa = v_f32_mul_x2_b(pa, G, G);                                                                \
            REPLAY_BODY_1                                                                                 \
            kqc[0] = i;                                                                                   \
            kqc[1] = 0;                                                                                   \
            const float64 k0 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));                          \
            kqc[1] = 1;                                                                                   \
            const float64 q0 = v_f32_ld_g((__global__ float*)gen_addr(kqc, kq));                          \
            GDN_ST_STATE_PAIR(sc0, sc1, i, pool, pa);                                                     \
            slice0[i] = pa.v1;                                                                            \
            slice1[i] = pa.v2;                                                                            \
            ka = v_f32_mac_x2_b(pa, k0, k0, ka);                                                          \
            qa = v_f32_mac_x2_b(pa, q0, q0, qa);                                                          \
        }                                                                                                 \
    } while (0)

#define GDN_APPLY_R_1(R_IDX, D_PAIR)                                                                      \
    rkc[1] = (R_IDX);                                                                                     \
    rkc[0] = i;                                                                                           \
    {                                                                                                     \
        const float64 kr0 = v_f32_ld_g((__global__ float*)gen_addr(rkc, replay_buf));                     \
        pa = v_f32_mac_x2_b((D_PAIR), kr0, kr0, pa);                                                      \
    }

#define GDN_APPLY_R(R_IDX, D_PAIR)                                                                        \
    rkc[1] = (R_IDX);                                                                                     \
    rkc[0] = i;                                                                                           \
    {                                                                                                     \
        const float64 kr0 = v_f32_ld_g((__global__ float*)gen_addr(rkc, replay_buf));                     \
        rkc[0] = i + 1;                                                                                   \
        const float64 kr1 = v_f32_ld_g((__global__ float*)gen_addr(rkc, replay_buf));                     \
        pa = v_f32_mac_x2_b((D_PAIR), kr0, kr0, pa);                                                      \
        pb = v_f32_mac_x2_b((D_PAIR), kr1, kr1, pb);                                                      \
    }

void main(tensor pool, tensor kq, tensor value, tensor decay_t, tensor beta_t, tensor kqdot_t,
          tensor slots_t, tensor replay_n_t, tensor replay_buf, tensor out)
{
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;
    const int num_v_heads = get_dim_size(value, 1);
    const int num_k_heads = get_dim_size(kq, 2);
    const int heads_per_key = num_v_heads / num_k_heads;
    const int tokens = get_dim_size(value, 2);
    const int max_slots = get_dim_size(pool, 3);
    const int max_rslots = get_dim_size(replay_buf, 3);
    const int has_rslots = (get_dim_size(slots_t, 1) >= 2);
    const int t_cap = get_dim_size(replay_buf, 1);
    const int max_rep = (t_cap < MAX_REPLAY) ? t_cap : MAX_REPLAY;
#if GDN_IS_16B
    const gdn_perm_masks_t pm = gdn_make_perm_masks(read_lane_id_4b_b());
#endif

    for (int b = is_start[2]; b < is_end[2]; b++)
    {
        int5 bc = {b, 0, 0, 0, 0};
        const int raw_slot = s_i32_ld_g((__global__ int*)gen_addr(bc, slots_t));
        const int valid_slot = (raw_slot >= 0 && raw_slot < max_slots);
        const int slot = valid_slot ? raw_slot : (max_slots - 1);
        int raw_rslot = raw_slot;
        if (has_rslots)
        {
            int5 rsc = {b, 1, 0, 0, 0};
            raw_rslot = s_i32_ld_g((__global__ int*)gen_addr(rsc, slots_t));
        }
        const int valid_rslot = (raw_rslot >= 0 && raw_rslot < max_rslots);
        const int rslot = valid_rslot ? raw_rslot : (max_rslots - 1);
        int n_rep = (valid_slot && valid_rslot) ? s_i32_ld_g((__global__ int*)gen_addr(bc, replay_n_t)) : 0;
        if (n_rep < 0)
            n_rep = 0;
        if (n_rep > max_rep)
            n_rep = max_rep;

        for (int h = is_start[1]; h < is_end[1]; h++)
        {
            const int kh = (heads_per_key == 2) ? (h >> 1) : (h / heads_per_key);

            float64_pair_t ka = {0.0f, 0.0f}, qa = {0.0f, 0.0f};
            float64_pair_t kb = {0.0f, 0.0f}, qb = {0.0f, 0.0f};
            int5 sc0 = {0, 0, h, slot, 0};
            int5 sc1 = {LANES, 0, h, slot, 0};
            int5 kqc = {0, 0, kh, 0, b};

            if (n_rep == 0)
            {
                // Read-only initial state load fused with token 0 projections (zero HBM writeback).
                for (int i = 0; i < DIM; i += 2)
                {
                    const float64_pair_t pa = GDN_LD_STATE_PAIR(sc0, sc1, i, pool);
                    const float64_pair_t pb = GDN_LD_STATE_PAIR(sc0, sc1, i + 1, pool);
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
            }
            else
            {
                // Compute backwards suffix decay products once per head: D_r = (prod_{j=r+1}^{n-1} g_j) * d_r.
                float64 suf = 1.0f;
                int5 rbc = {0, 0, h, rslot, 0};
                for (int r = n_rep - 1; r >= 0; r--)
                {
                    rbc[1] = r;
                    rbc[0] = 128;
                    const float64 d0_r = v_f32_ld_tnsr_b(rbc, replay_buf);
                    rbc[0] = 192;
                    const float64 d1_r = v_f32_ld_tnsr_b(rbc, replay_buf);
                    rep_d0[r] = d0_r * suf;
                    rep_d1[r] = d1_r * suf;
                    rbc[0] = 256;
                    const float64 g_r = v_f32_ld_g((__global__ float*)gen_addr(rbc, replay_buf));
                    suf = suf * g_r;
                }
                const float64 G = suf;
                int5 rkc = {0, 0, h, rslot, 0};

                if (n_rep == 1)
                {
                    const float64_pair_t D0 = {rep_d0[0], rep_d1[0]};
                    GDN_PASS0_COMMIT_LOOP(GDN_APPLY_R(0, D0););
                }
                else if (n_rep == 2)
                {
                    const float64_pair_t D0 = {rep_d0[0], rep_d1[0]};
                    const float64_pair_t D1 = {rep_d0[1], rep_d1[1]};
                    GDN_PASS0_COMMIT_LOOP(GDN_APPLY_R(0, D0); GDN_APPLY_R(1, D1););
                }
                else if (n_rep == 3)
                {
                    const float64_pair_t D0 = {rep_d0[0], rep_d1[0]};
                    const float64_pair_t D1 = {rep_d0[1], rep_d1[1]};
                    const float64_pair_t D2 = {rep_d0[2], rep_d1[2]};
#if !GDN_IS_16B
                    GDN_PASS0_COMMIT_LOOP_1ROW(GDN_APPLY_R_1(0, D0); GDN_APPLY_R_1(1, D1); GDN_APPLY_R_1(2, D2););
#else
                    GDN_PASS0_COMMIT_LOOP(GDN_APPLY_R(0, D0); GDN_APPLY_R(1, D1); GDN_APPLY_R(2, D2););
#endif
                }
                else if (n_rep == 4)
                {
                    const float64_pair_t D0 = {rep_d0[0], rep_d1[0]};
                    const float64_pair_t D1 = {rep_d0[1], rep_d1[1]};
                    const float64_pair_t D2 = {rep_d0[2], rep_d1[2]};
                    const float64_pair_t D3 = {rep_d0[3], rep_d1[3]};
#if !GDN_IS_16B
                    GDN_PASS0_COMMIT_LOOP_1ROW(GDN_APPLY_R_1(0, D0); GDN_APPLY_R_1(1, D1); GDN_APPLY_R_1(2, D2);
                                               GDN_APPLY_R_1(3, D3););
#else
                    GDN_PASS0_COMMIT_LOOP(GDN_APPLY_R(0, D0); GDN_APPLY_R(1, D1); GDN_APPLY_R(2, D2);
                                          GDN_APPLY_R(3, D3););
#endif
                }
                else
                {
                    GDN_PASS0_COMMIT_LOOP(
                        for (int r = 0; r < n_rep; r++) {
                            float64_pair_t Dr;
                            Dr.v1 = rep_d0[r];
                            Dr.v2 = rep_d1[r];
                            GDN_APPLY_R(r, Dr);
                        });
                }
            }

            // Intermediate tokens t = 0 .. tokens - 2: emit out[t], save replay entry, update VLM ONLY
            // (zero HBM pool writes), and project token t + 1 from VRF.
            for (int t = 0; t < tokens - 1; t++)
            {
                int5 hc = {h, t, b, 0, 0};
                const float64 decay = v_f32_ld_g((__global__ float*)gen_addr(hc, decay_t));
                const float64 beta = v_f32_ld_g((__global__ float*)gen_addr(hc, beta_t));
                int5 kc = {kh, t, b, 0, 0};
                const float64 kq_dot = v_f32_ld_g((__global__ float*)gen_addr(kc, kqdot_t));

                int5 vc = {0, h, t, b, 0};
                const float64 v_lo = v_f32_ld_tnsr_b(vc, value);
                vc[0] = LANES;
                const float64 v_hi = v_f32_ld_tnsr_b(vc, value);
#if GDN_IS_16B
                const float64_pair_t vp = gdn_deinterleave_64x2(v_lo, v_hi, pm);
                const float64 d0 = (vp.v1 - decay * (ka.v1 + kb.v1)) * beta;
                const float64 d1 = (vp.v2 - decay * (ka.v2 + kb.v2)) * beta;
                const float64_pair_t op = gdn_interleave_64x2(
                    v_f32_mac_b(d0, kq_dot, decay * (qa.v1 + qb.v1)),
                    v_f32_mac_b(d1, kq_dot, decay * (qa.v2 + qb.v2)), pm);
                vc[0] = 0;
                v_f32_st_tnsr(vc, out, op.v1);
                vc[0] = LANES;
                v_f32_st_tnsr(vc, out, op.v2);
#else
                const float64 d0 = (v_lo - decay * (ka.v1 + kb.v1)) * beta;
                const float64 d1 = (v_hi - decay * (ka.v2 + kb.v2)) * beta;
                vc[0] = 0;
                v_f32_st_tnsr(vc, out, v_f32_mac_b(d0, kq_dot, decay * (qa.v1 + qb.v1)));
                vc[0] = LANES;
                v_f32_st_tnsr(vc, out, v_f32_mac_b(d1, kq_dot, decay * (qa.v2 + qb.v2)));
#endif
                if (valid_slot && valid_rslot)
                    gdn_save_replay_entry(kq, replay_buf, kh, h, t, b, rslot, d0, d1, decay);

                const float64_pair_t dp = {d0, d1};
                ka.v1 = 0.0f; ka.v2 = 0.0f;
                qa.v1 = 0.0f; qa.v2 = 0.0f;
                kb.v1 = 0.0f; kb.v2 = 0.0f;
                qb.v1 = 0.0f; qb.v2 = 0.0f;
                int5 cur_k = {0, 0, kh, t, b};
                int5 nxt_kq = {0, 0, kh, t + 1, b};
                for (int i = 0; i < DIM; i += 2)
                {
                    const float64_pair_t s0 = {slice0[i], slice1[i]};
                    const float64_pair_t s1 = {slice0[i + 1], slice1[i + 1]};
                    cur_k[0] = i;
                    const float64 k0 = v_f32_ld_g((__global__ float*)gen_addr(cur_k, kq));
                    cur_k[0] = i + 1;
                    const float64 k1 = v_f32_ld_g((__global__ float*)gen_addr(cur_k, kq));
                    nxt_kq[0] = i;
                    nxt_kq[1] = 0;
                    const float64 nk0 = v_f32_ld_g((__global__ float*)gen_addr(nxt_kq, kq));
                    nxt_kq[1] = 1;
                    const float64 nq0 = v_f32_ld_g((__global__ float*)gen_addr(nxt_kq, kq));
                    nxt_kq[0] = i + 1;
                    const float64 nq1 = v_f32_ld_g((__global__ float*)gen_addr(nxt_kq, kq));
                    nxt_kq[1] = 0;
                    const float64 nk1 = v_f32_ld_g((__global__ float*)gen_addr(nxt_kq, kq));
                    const float64_pair_t r0 = v_f32_mac_x2_b(dp, k0, k0, v_f32_mul_x2_b(s0, decay, decay));
                    const float64_pair_t r1 = v_f32_mac_x2_b(dp, k1, k1, v_f32_mul_x2_b(s1, decay, decay));
                    slice0[i] = r0.v1;
                    slice1[i] = r0.v2;
                    slice0[i + 1] = r1.v1;
                    slice1[i + 1] = r1.v2;
                    ka = v_f32_mac_x2_b(r0, nk0, nk0, ka);
                    qa = v_f32_mac_x2_b(r0, nq0, nq0, qa);
                    kb = v_f32_mac_x2_b(r1, nk1, nk1, kb);
                    qb = v_f32_mac_x2_b(r1, nq1, nq1, qb);
                }
            }

            // Final token t = tokens - 1: emit out[t] and save replay entry; skip final 128-row state update!
            const int last_t = tokens - 1;
            int5 hc = {h, last_t, b, 0, 0};
            const float64 decay = v_f32_ld_g((__global__ float*)gen_addr(hc, decay_t));
            const float64 beta = v_f32_ld_g((__global__ float*)gen_addr(hc, beta_t));
            int5 kc = {kh, last_t, b, 0, 0};
            const float64 kq_dot = v_f32_ld_g((__global__ float*)gen_addr(kc, kqdot_t));

            int5 vc = {0, h, last_t, b, 0};
            const float64 v_lo = v_f32_ld_tnsr_b(vc, value);
            vc[0] = LANES;
            const float64 v_hi = v_f32_ld_tnsr_b(vc, value);
#if GDN_IS_16B
            const float64_pair_t vp = gdn_deinterleave_64x2(v_lo, v_hi, pm);
            const float64 d0 = (vp.v1 - decay * (ka.v1 + kb.v1)) * beta;
            const float64 d1 = (vp.v2 - decay * (ka.v2 + kb.v2)) * beta;
            const float64_pair_t op = gdn_interleave_64x2(
                v_f32_mac_b(d0, kq_dot, decay * (qa.v1 + qb.v1)),
                v_f32_mac_b(d1, kq_dot, decay * (qa.v2 + qb.v2)), pm);
            vc[0] = 0;
            v_f32_st_tnsr(vc, out, op.v1);
            vc[0] = LANES;
            v_f32_st_tnsr(vc, out, op.v2);
#else
            const float64 d0 = (v_lo - decay * (ka.v1 + kb.v1)) * beta;
            const float64 d1 = (v_hi - decay * (ka.v2 + kb.v2)) * beta;
            vc[0] = 0;
            v_f32_st_tnsr(vc, out, v_f32_mac_b(d0, kq_dot, decay * (qa.v1 + qb.v1)));
            vc[0] = LANES;
            v_f32_st_tnsr(vc, out, v_f32_mac_b(d1, kq_dot, decay * (qa.v2 + qb.v2)));
#endif
            if (valid_slot && valid_rslot)
                gdn_save_replay_entry(kq, replay_buf, kh, h, last_t, b, rslot, d0, d1, decay);
        }
    }
}
