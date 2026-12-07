// SPDX-License-Identifier: Apache-2.0
// Pigeonhole Fixed-Tile MoE Router Binning for Qwen4 MME Prefill on Gaudi2 TPC.
//
// Bins M * topK routed (token, expert, weight) assignments into fixed-size tile_m tiles
// per expert with static output shapes (zero dynamic shapes, zero host syncs):
//   max_tiles >= ceil(M * topK / tile_m) + num_experts
// Guaranteed >= sum_{e=0}^{E-1} ceil(cnt[e] / tile_m) for EVERY routing distribution
// (uniform, skewed, or 100%-collapsed).
//
// Tensors (TPC dim order, dim0 fastest):
//   local_ids   [topK, M]              i32  (PyTorch [M, topK])
//   local_w     [topK, M]              f32  (PyTorch [M, topK])
//   tile_expert [max_tiles]            i32  (PyTorch [max_tiles], 0 for unused trailing tiles)
//   gather_tok  [max_tiles * tile_m]   i32  (PyTorch [max_tiles * tile_m], 0 for padded slots)
//   unbin_pos   [topK, M]              i32  (PyTorch [M, topK], slot index p in [0, max_tiles * tile_m) for zero-collision gather)
//   tile_weight [max_tiles * tile_m]   f32  (PyTorch [max_tiles * tile_m], 0.0f for padded slots)
//
// Index space: [1] (single TPC core; 2 KiB SLM, zero VLM, zero SFU LUTs).

#define MAX_EXPERTS 256

void main(tensor local_ids, tensor local_w,
          tensor tile_expert, tensor gather_tok, tensor unbin_pos, tensor tile_weight,
          int num_experts, int tile_m, int max_tiles)
{
    const int topK = get_dim_size(local_ids, 0);
    const int M = get_dim_size(local_ids, 1);
    const int total_slots = max_tiles * tile_m;

    // 2 KiB static scalar local memory (well below Gaudi2's 16 KiB SLM limit).
    int cnt[MAX_EXPERTS];
    int cur[MAX_EXPERTS];

    // Pass 0: Vector-initialize static slot outputs so every padded slot and unused tile is deterministic.
    // unbin_pos [topK, M] is overwritten unconditionally for every (s, m) in Pass 3.
    const int64 v_zero_i = (int64)0;
    const float64 v_zero_f = (float64)0.0f;

    const int mt64 = max_tiles & ~63;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < mt64; i += 64)
    {
        int5 tc = {i, 0, 0, 0, 0};
        v_i32_st_tnsr(tc, tile_expert, v_zero_i);
    }
    if (mt64 < max_tiles)
    {
        int5 tc = {mt64, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(tc, tile_expert, v_zero_i, (unsigned short)(max_tiles - mt64 - 1), 0, 0, 1, 0);
    }

    const int ts64 = total_slots & ~63;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < ts64; i += 64)
    {
        int5 oc = {i, 0, 0, 0, 0};
        v_i32_st_tnsr(oc, gather_tok, v_zero_i);
        v_f32_st_tnsr(oc, tile_weight, v_zero_f);
    }
    if (ts64 < total_slots)
    {
        const unsigned short rem = (unsigned short)(total_slots - ts64 - 1);
        int5 oc = {ts64, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, gather_tok, v_zero_i, rem, 0, 0, 1, 0);
        v_f32_st_tnsr_partial(oc, tile_weight, v_zero_f, rem, 0, 0, 1, 0);
    }

    // Pass 1: Histogram routed assignments per expert.
    const int E4 = num_experts & ~3;
    #pragma clang loop unroll(disable)
    for (int e = 0; e < E4; e += 4)
    {
        cnt[e + 0] = 0;
        cnt[e + 1] = 0;
        cnt[e + 2] = 0;
        cnt[e + 3] = 0;
    }
    #pragma clang loop unroll(disable)
    for (int e = E4; e < num_experts; e++)
        cnt[e] = 0;

    const int topK4 = topK & ~3;
    #pragma clang loop unroll(disable)
    for (int m = 0; m < M; m++)
    {
        if ((m & 3) == 0 && m + 8 < M)
        {
            int5 pf = {0, m + 8, 0, 0, 0};
            prefetch(gen_addr(pf, local_ids));
        }
        int5 c0 = {0, m, 0, 0, 0}, c1 = {1, m, 0, 0, 0};
        int5 c2 = {2, m, 0, 0, 0}, c3 = {3, m, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int s = 0; s < topK4; s += 4)
        {
            int e0 = s_i32_ld_g((__global__ int*)gen_addr(c0, local_ids));
            int e1 = s_i32_ld_g((__global__ int*)gen_addr(c1, local_ids));
            int e2 = s_i32_ld_g((__global__ int*)gen_addr(c2, local_ids));
            int e3 = s_i32_ld_g((__global__ int*)gen_addr(c3, local_ids));
            c0[0] += 4; c1[0] += 4; c2[0] += 4; c3[0] += 4;
            if (e0 < 0 || e0 >= num_experts) e0 = 0;
            if (e1 < 0 || e1 >= num_experts) e1 = 0;
            if (e2 < 0 || e2 >= num_experts) e2 = 0;
            if (e3 < 0 || e3 >= num_experts) e3 = 0;
            cnt[e0]++;
            cnt[e1]++;
            cnt[e2]++;
            cnt[e3]++;
        }
        #pragma clang loop unroll(disable)
        for (int s = topK4; s < topK; s++)
        {
            c0[0] = s;
            int e = s_i32_ld_g((__global__ int*)gen_addr(c0, local_ids));
            if (e < 0 || e >= num_experts) e = 0;
            cnt[e]++;
        }
    }

    // Pass 2: Exclusive prefix sum of tile_m-padded tile counts and emit active tile_expert entries.
    int tile_cursor = 0;
    #pragma clang loop unroll(disable)
    for (int e = 0; e < num_experts; e++)
    {
        cur[e] = tile_cursor * tile_m;
        const int c = cnt[e];
        if (c > 0)
        {
            const int nt = (c + tile_m - 1) / tile_m;
            const int64 v_e = (int64)e;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < nt; k++)
            {
                if (tile_cursor < max_tiles)
                {
                    int5 tc = {tile_cursor, 0, 0, 0, 0};
                    v_i32_st_tnsr_partial(tc, tile_expert, v_e, 0, 0, 0, 1, 0);
                }
                tile_cursor++;
            }
        }
    }

    // Pass 3: Scatter valid (token, weight) assignments into each expert's tile-aligned slots.
    #pragma clang loop unroll(disable)
    for (int m = 0; m < M; m++)
    {
        if ((m & 3) == 0 && m + 8 < M)
        {
            int5 pf = {0, m + 8, 0, 0, 0};
            prefetch(gen_addr(pf, local_ids));
            prefetch(gen_addr(pf, local_w));
        }
        const int64 v_m = (int64)m;
        int5 c0 = {0, m, 0, 0, 0}, c1 = {1, m, 0, 0, 0};
        int5 c2 = {2, m, 0, 0, 0}, c3 = {3, m, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int s = 0; s < topK4; s += 4)
        {
            int e0 = s_i32_ld_g((__global__ int*)gen_addr(c0, local_ids));
            int e1 = s_i32_ld_g((__global__ int*)gen_addr(c1, local_ids));
            int e2 = s_i32_ld_g((__global__ int*)gen_addr(c2, local_ids));
            int e3 = s_i32_ld_g((__global__ int*)gen_addr(c3, local_ids));
            const float w0 = s_f32_ld_g((__global__ float*)gen_addr(c0, local_w));
            const float w1 = s_f32_ld_g((__global__ float*)gen_addr(c1, local_w));
            const float w2 = s_f32_ld_g((__global__ float*)gen_addr(c2, local_w));
            const float w3 = s_f32_ld_g((__global__ float*)gen_addr(c3, local_w));
            c0[0] += 4; c1[0] += 4; c2[0] += 4; c3[0] += 4;
            if (e0 < 0 || e0 >= num_experts) e0 = 0;
            if (e1 < 0 || e1 >= num_experts) e1 = 0;
            if (e2 < 0 || e2 >= num_experts) e2 = 0;
            if (e3 < 0 || e3 >= num_experts) e3 = 0;

            const int p0 = cur[e0]++;
            const int p1 = cur[e1]++;
            const int p2 = cur[e2]++;
            const int p3 = cur[e3]++;

            int up0 = 0, up1 = 0, up2 = 0, up3 = 0;
            if (p0 < total_slots)
            {
                up0 = p0;
                int5 oc = {p0, 0, 0, 0, 0};
                v_i32_st_tnsr_partial(oc, gather_tok, v_m, 0, 0, 0, 1, 0);
                v_f32_st_tnsr_partial(oc, tile_weight, (float64)w0, 0, 0);
            }
            if (p1 < total_slots)
            {
                up1 = p1;
                int5 oc = {p1, 0, 0, 0, 0};
                v_i32_st_tnsr_partial(oc, gather_tok, v_m, 0, 0, 0, 1, 0);
                v_f32_st_tnsr_partial(oc, tile_weight, (float64)w1, 0, 0);
            }
            if (p2 < total_slots)
            {
                up2 = p2;
                int5 oc = {p2, 0, 0, 0, 0};
                v_i32_st_tnsr_partial(oc, gather_tok, v_m, 0, 0, 0, 1, 0);
                v_f32_st_tnsr_partial(oc, tile_weight, (float64)w2, 0, 0);
            }
            if (p3 < total_slots)
            {
                up3 = p3;
                int5 oc = {p3, 0, 0, 0, 0};
                v_i32_st_tnsr_partial(oc, gather_tok, v_m, 0, 0, 0, 1, 0);
                v_f32_st_tnsr_partial(oc, tile_weight, (float64)w3, 0, 0);
            }
            int5 u0 = {s + 0, m, 0, 0, 0}, u1 = {s + 1, m, 0, 0, 0};
            int5 u2 = {s + 2, m, 0, 0, 0}, u3 = {s + 3, m, 0, 0, 0};
            v_i32_st_tnsr_partial(u0, unbin_pos, (int64)up0, 0, 0, 0, 1, 0);
            v_i32_st_tnsr_partial(u1, unbin_pos, (int64)up1, 0, 0, 0, 1, 0);
            v_i32_st_tnsr_partial(u2, unbin_pos, (int64)up2, 0, 0, 0, 1, 0);
            v_i32_st_tnsr_partial(u3, unbin_pos, (int64)up3, 0, 0, 0, 1, 0);
        }
        #pragma clang loop unroll(disable)
        for (int s = topK4; s < topK; s++)
        {
            c0[0] = s;
            int e = s_i32_ld_g((__global__ int*)gen_addr(c0, local_ids));
            const float w = s_f32_ld_g((__global__ float*)gen_addr(c0, local_w));
            if (e < 0 || e >= num_experts) e = 0;
            const int p = cur[e]++;
            int up = 0;
            if (p < total_slots)
            {
                up = p;
                int5 oc = {p, 0, 0, 0, 0};
                v_i32_st_tnsr_partial(oc, gather_tok, v_m, 0, 0, 0, 1, 0);
                v_f32_st_tnsr_partial(oc, tile_weight, (float64)w, 0, 0);
            }
            int5 u0 = {s, m, 0, 0, 0};
            v_i32_st_tnsr_partial(u0, unbin_pos, (int64)up, 0, 0, 0, 1, 0);
        }
    }
}
