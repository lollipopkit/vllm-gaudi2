// SPDX-License-Identifier: Apache-2.0
// Standalone ReplaySSM commit kernel: materializes pending replay_n[b] accepted tokens from
// replay_buf [320, T_cap, HV, slots] into pool [128, 128, HV, slots] in place (no-op when replay_n == 0).
// Used when a request with a pending replay transitions to single-token decode or explicit commit.
#pragma once

#define DIM 128
#define LANES 64
#define MAX_REPLAY 8

__local__ float64 rep_d0[MAX_REPLAY];
__local__ float64 rep_d1[MAX_REPLAY];

void main(tensor pool, tensor slots_t, tensor replay_n_t, tensor replay_buf, tensor dummy_out)
{
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;
    const int max_slots = get_dim_size(pool, 3);
    const int max_rslots = get_dim_size(replay_buf, 3);
    const int has_rslots = (get_dim_size(slots_t, 1) >= 2);
    const int t_cap = get_dim_size(replay_buf, 1);
    const int max_rep = (t_cap < MAX_REPLAY) ? t_cap : MAX_REPLAY;

    for (int b = is_start[2]; b < is_end[2]; b++)
    {
        int5 bc = {b, 0, 0, 0, 0};
        const int slot = s_i32_ld_g((__global__ int*)gen_addr(bc, slots_t));
        if (slot < 0 || slot >= max_slots)
            continue;
        int rslot = slot;
        if (has_rslots)
        {
            int5 rsc = {b, 1, 0, 0, 0};
            rslot = s_i32_ld_g((__global__ int*)gen_addr(rsc, slots_t));
        }
        if (rslot < 0 || rslot >= max_rslots)
            continue;
        int n_rep = s_i32_ld_g((__global__ int*)gen_addr(bc, replay_n_t));
        if (n_rep <= 0)
            continue;
        if (n_rep > max_rep)
            n_rep = max_rep;

        for (int h = is_start[1]; h < is_end[1]; h++)
        {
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
            int5 sc0 = {0, 0, h, slot, 0};
            int5 sc1 = {LANES, 0, h, slot, 0};
            int5 rkc = {0, 0, h, rslot, 0};
            for (int i = 0; i < DIM; i += 2)
            {
                float64_pair_t pa = GDN_LD_STATE_PAIR(sc0, sc1, i, pool);
                float64_pair_t pb = GDN_LD_STATE_PAIR(sc0, sc1, i + 1, pool);
                pa = v_f32_mul_x2_b(pa, G, G);
                pb = v_f32_mul_x2_b(pb, G, G);
                for (int r = 0; r < n_rep; r++)
                {
                    const float64_pair_t Dr = {rep_d0[r], rep_d1[r]};
                    rkc[1] = r;
                    rkc[0] = i;
                    const float64 kr0 = v_f32_ld_g((__global__ float*)gen_addr(rkc, replay_buf));
                    rkc[0] = i + 1;
                    const float64 kr1 = v_f32_ld_g((__global__ float*)gen_addr(rkc, replay_buf));
                    pa = v_f32_mac_x2_b(Dr, kr0, kr0, pa);
                    pb = v_f32_mac_x2_b(Dr, kr1, kr1, pb);
                }
                GDN_ST_STATE_PAIR(sc0, sc1, i, pool, pa);
                GDN_ST_STATE_PAIR(sc0, sc1, i + 1, pool, pb);
            }
        }
    }
    if (is_start[1] == 0 && is_start[2] == 0)
    {
        int5 dc = {0, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(dc, dummy_out, (float64)0.0f, 0, 0);
    }
}
