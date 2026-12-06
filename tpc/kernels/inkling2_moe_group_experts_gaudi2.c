// SPDX-License-Identifier: Apache-2.0
// Zero-sync Compact 4-Bucket Cost-Weighted MoE Expert Grouper for Inkling 2 Mini on Gaudi2 TPC (B >= 2).
//
// Wave 9b upgrades:
//   - Mixed-batch calibrated unified tile cost weights {10, 14, 19, 25} (1.00 : 1.40 : 1.90 : 2.50)
//     with exact round-to-nearest tile boundaries.
//   - Single boundary pass + shared v_b vector store when n_w2_blks == n_w13_blks (100% of Inkling 2
//     Mini layers: 9 == 9), cutting group_experts latency nearly in half vs 2-pass.
//   - O(G) 4-bucket counting sort orders groups by ascending cnt (1 -> 2 -> 3 -> 4) so each TPC core
//     executes a single cnt specialization (minimal I-cache thrashing).
//   - 4x-unrolled e_to_grp init + 4x-unrolled topk_ids loads + compact non-unrolled boundary/pack loops.
//
// Tensors (TPC dim order, dim0 fastest):
//   topk_ids    [topK, B] i32          (PyTorch [B, topK], B * topK <= 1024)
//   group_meta  [meta_w, 8] i32        (PyTorch [8, meta_w], meta_w in {128, 256, 512};
//                                       rows: 0=e, 1=cnt, 2..5=rs0..3,
//                                       6=w13_core_bounds[0..num_cores], 7=w2_core_bounds[0..num_cores])
//   group_count [2] i32                (PyTorch [2]; [G, total_w])
//
// Index space: [1] (single TPC core, ZERO SFU LUTs).

#define MAX_EXPERTS 256
#define MAX_DRAWS 1024
#define MAX_GROUPS 512
#define MAX_CORES 64

#define INSERT_DRAW(e_in, rs_in)                     \
    do                                               \
    {                                                \
        int _e = (e_in);                             \
        if (_e < 0 || _e >= num_experts)             \
            _e = 0;                                  \
        int _g = e_to_grp[_e];                       \
        if (_g < 0 || (raw_e_cnt[_g] & 0xF) >= 4)    \
        {                                            \
            if (num_groups < group_limit)            \
            {                                        \
                _g = num_groups++;                   \
                e_to_grp[_e] = _g;                   \
                raw_e_cnt[_g] = _e << 4;             \
            }                                        \
            else                                     \
            {                                        \
                _g = -1;                             \
            }                                        \
        }                                            \
        if (_g >= 0)                                 \
        {                                            \
            const int _ec = raw_e_cnt[_g];           \
            const int _c = _ec & 0xF;                \
            const int _idx = _c >> 1;                \
            if (_c & 1)                              \
                raw_rs[_g][_idx] |= ((rs_in) << 16); \
            else                                     \
                raw_rs[_g][_idx] = (rs_in);          \
            raw_e_cnt[_g] = _ec + 1;                 \
        }                                            \
    } while (0)

void main(tensor topk_ids, tensor group_meta, tensor group_count,
          int num_experts, int n_w13_blks, int n_w2_blks, int num_cores)
{
    const int topK = get_dim_size(topk_ids, 0);
    const int B = get_dim_size(topk_ids, 1);
    const int meta_width = get_dim_size(group_meta, 0);
    const int group_limit = (meta_width < MAX_GROUPS) ? meta_width : MAX_GROUPS;

    // Bit-packed 32-bit int arrays keep static SLM at ~9.7 KiB (< 16 KiB Gaudi2 SLM limit):
    //   raw_e_cnt[g] = (e << 4) | cnt, raw_rs[g][0..1] = rs0|(rs1<<16), rs2|(rs3<<16),
    //   order_cnt[g] = (src << 4) | cnt.
    int e_to_grp[MAX_EXPERTS];
    int raw_e_cnt[MAX_GROUPS];
    int raw_rs[MAX_GROUPS][2];
    int order_cnt[MAX_GROUPS];
    int b_out[2][MAX_CORES + 1];

    #pragma clang loop unroll(disable)
    for (int b = 0; b < B; b += 4)
    {
        int5 pf = {0, b, 0, 0, 0};
        prefetch(gen_addr(pf, topk_ids));
    }

    const int E4 = num_experts & ~3;
    #pragma clang loop unroll(disable)
    for (int e = 0; e < E4; e += 4)
    {
        e_to_grp[e + 0] = -1;
        e_to_grp[e + 1] = -1;
        e_to_grp[e + 2] = -1;
        e_to_grp[e + 3] = -1;
    }
    #pragma clang loop unroll(disable)
    for (int e = E4; e < num_experts; e++)
        e_to_grp[e] = -1;

    // Stream topk_ids (4x-unrolled global loads) directly into cnt<=4 expert groups.
    const int topK4 = topK & ~3;
    int rs = 0;
    int num_groups = 0;
    #pragma clang loop unroll(disable)
    for (int b = 0; b < B; b++)
    {
        int5 c0 = {0, b, 0, 0, 0}, c1 = {1, b, 0, 0, 0}, c2 = {2, b, 0, 0, 0}, c3 = {3, b, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int s = 0; s < topK4; s += 4)
        {
            const int v0 = s_i32_ld_g((__global__ int*)gen_addr(c0, topk_ids));
            const int v1 = s_i32_ld_g((__global__ int*)gen_addr(c1, topk_ids));
            const int v2 = s_i32_ld_g((__global__ int*)gen_addr(c2, topk_ids));
            const int v3 = s_i32_ld_g((__global__ int*)gen_addr(c3, topk_ids));
            c0[0] += 4; c1[0] += 4; c2[0] += 4; c3[0] += 4;
            INSERT_DRAW(v0, rs + 0);
            INSERT_DRAW(v1, rs + 1);
            INSERT_DRAW(v2, rs + 2);
            INSERT_DRAW(v3, rs + 3);
            rs += 4;
        }
        #pragma clang loop unroll(disable)
        for (int s = topK4; s < topK; s++)
        {
            c0[0] = s;
            const int v = s_i32_ld_g((__global__ int*)gen_addr(c0, topk_ids));
            INSERT_DRAW(v, rs);
            rs++;
        }
    }

    // O(G) 4-bucket counting sort by ascending cnt (1, 2, 3, 4).
    int bc[4] = {0, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int g = 0; g < num_groups; g++)
        bc[(raw_e_cnt[g] & 0xF) - 1]++;

    int off[4];
    off[0] = 0;
    off[1] = bc[0];
    off[2] = off[1] + bc[1];
    off[3] = off[2] + bc[2];

    const int w_lut[5] = {0, 10, 14, 19, 25};
    int total_w = 0;
    #pragma clang loop unroll(disable)
    for (int g = 0; g < num_groups; g++)
    {
        const int c = raw_e_cnt[g] & 0xF;
        const int dst = off[c - 1]++;
        order_cnt[dst] = (g << 4) | c;
        total_w += w_lut[c];
    }

    // Single-pass exact boundary partitioning for both n_w13_blks and n_w2_blks:
    // the group index g where cw_g <= c * total_w / num_cores < cw_{g+1} is independent of n_blks,
    // so both w13 and w2 boundaries share one O(G + num_cores) integer walk with zero float/div ops.
    const int same_blks = (n_w2_blks == n_w13_blks) ? 1 : 0;
    const int total_tiles0 = num_groups * n_w13_blks;
    const int total_tiles1 = num_groups * n_w2_blks;
    b_out[0][0] = 0;
    b_out[1][0] = 0;

    int g = 0, cw = 0;
    int w = (num_groups > 0) ? w_lut[order_cnt[0] & 0xF] : 1;
    int target_w = 0;
    int prev_b0 = 0, prev_b1 = 0;
    #pragma clang loop unroll(disable)
    for (int c = 1; c < num_cores; c++)
    {
        target_w += total_w;
        #pragma clang loop unroll(disable)
        while (g < num_groups && (cw + w) * num_cores <= target_w)
        {
            cw += w;
            g++;
            if (g < num_groups)
                w = w_lut[order_cnt[g] & 0xF];
        }
        int b0, b1;
        if (g >= num_groups)
        {
            b0 = total_tiles0;
            b1 = total_tiles1;
        }
        else
        {
            const int rem_nc = target_w - cw * num_cores;
            const int w_nc = w * num_cores;
            const int half_w_nc = w_nc >> 1;

            int rem0 = rem_nc * n_w13_blks + half_w_nc;
            int blk0 = 0;
            #pragma clang loop unroll(disable)
            while (rem0 >= w_nc && blk0 < n_w13_blks)
            {
                rem0 -= w_nc;
                blk0++;
            }
            b0 = g * n_w13_blks + blk0;

            if (same_blks)
            {
                b1 = b0;
            }
            else
            {
                int rem1 = rem_nc * n_w2_blks + half_w_nc;
                int blk1 = 0;
                #pragma clang loop unroll(disable)
                while (rem1 >= w_nc && blk1 < n_w2_blks)
                {
                    rem1 -= w_nc;
                    blk1++;
                }
                b1 = g * n_w2_blks + blk1;
            }
        }
        if (b0 < prev_b0)
            b0 = prev_b0;
        if (b0 > total_tiles0)
            b0 = total_tiles0;
        b_out[0][c] = b0;
        prev_b0 = b0;

        if (!same_blks)
        {
            if (b1 < prev_b1)
                b1 = prev_b1;
            if (b1 > total_tiles1)
                b1 = total_tiles1;
            b_out[1][c] = b1;
            prev_b1 = b1;
        }
    }
    b_out[0][num_cores] = total_tiles0;
    b_out[1][num_cores] = total_tiles1;

    const int64 lane = (int64)read_lane_id_4b_b();
    int n_chunks = (num_groups + 63) >> 6;
    if (n_chunks < 1)
        n_chunks = 1;
    const int max_chunks = meta_width >> 6;
    if (n_chunks > max_chunks)
        n_chunks = max_chunks;
    #pragma clang loop unroll(disable)
    for (int ch = 0; ch < n_chunks; ch++)
    {
        const int g_base = ch << 6;
        int g_end = g_base + 64;
        if (g_end > num_groups)
            g_end = num_groups;
        int64 v_e = 0, v_cnt = 0, v_r0 = 0, v_r1 = 0, v_r2 = 0, v_r3 = 0;
        #pragma clang loop unroll(disable)
        for (int g = g_base; g < g_end; g++)
        {
            const int oc_v = order_cnt[g];
            const int src = oc_v >> 4;
            const int cnt = oc_v & 0xF;
            const int rs01 = raw_rs[src][0];
            const int r0 = rs01 & 0xFFFF;
            const int r1 = (cnt > 1) ? ((rs01 >> 16) & 0xFFFF) : r0;
            int r2 = r0, r3 = r0;
            if (cnt > 2)
            {
                const int rs23 = raw_rs[src][1];
                r2 = rs23 & 0xFFFF;
                if (cnt > 3)
                    r3 = (rs23 >> 16) & 0xFFFF;
            }
            const bool64 m = v_i32_cmp_eq_b(lane, g - g_base);
            v_e = v_i32_mov_vb(raw_e_cnt[src] >> 4, 0, v_e, m, 0);
            v_cnt = v_i32_mov_vb(cnt, 0, v_cnt, m, 0);
            v_r0 = v_i32_mov_vb(r0, 0, v_r0, m, 0);
            v_r1 = v_i32_mov_vb(r1, 0, v_r1, m, 0);
            v_r2 = v_i32_mov_vb(r2, 0, v_r2, m, 0);
            v_r3 = v_i32_mov_vb(r3, 0, v_r3, m, 0);
        }
        int5 oc = {g_base, 0, 0, 0, 0};
        v_i32_st_tnsr(oc, group_meta, v_e);
        oc[1] = 1; v_i32_st_tnsr(oc, group_meta, v_cnt);
        oc[1] = 2; v_i32_st_tnsr(oc, group_meta, v_r0);
        oc[1] = 3; v_i32_st_tnsr(oc, group_meta, v_r1);
        oc[1] = 4; v_i32_st_tnsr(oc, group_meta, v_r2);
        oc[1] = 5; v_i32_st_tnsr(oc, group_meta, v_r3);
    }

    {
        int64 v_b13 = 0, v_b2 = 0;
        const int c_end = (num_cores + 1 < 64) ? (num_cores + 1) : 64;
        if (same_blks)
        {
            #pragma clang loop unroll(disable)
            for (int c = 0; c < c_end; c++)
                v_b13 = v_i32_mov_vb(b_out[0][c], 0, v_b13, v_i32_cmp_eq_b(lane, c), 0);
            v_b2 = v_b13;
        }
        else
        {
            #pragma clang loop unroll(disable)
            for (int c = 0; c < c_end; c++)
            {
                const bool64 m = v_i32_cmp_eq_b(lane, c);
                v_b13 = v_i32_mov_vb(b_out[0][c], 0, v_b13, m, 0);
                v_b2 = v_i32_mov_vb(b_out[1][c], 0, v_b2, m, 0);
            }
        }
        int5 oc = {0, 6, 0, 0, 0};
        v_i32_st_tnsr(oc, group_meta, v_b13);
        oc[1] = 7;
        v_i32_st_tnsr(oc, group_meta, v_b2);
    }
    if (num_cores >= 64)
    {
        int5 oc = {64, 6, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, group_meta, (int64)b_out[0][64], 0, 0, 0, 1, 0);
        oc[1] = 7;
        v_i32_st_tnsr_partial(oc, group_meta, (int64)b_out[same_blks ? 0 : 1][64], 0, 0, 0, 1, 0);
    }

    int64 v_gc = v_i32_mov_vb(num_groups, 0, (int64)0, v_i32_cmp_eq_b(lane, 0), 0);
    v_gc = v_i32_mov_vb(total_w, 0, v_gc, v_i32_cmp_eq_b(lane, 1), 0);
    int5 cc = {0, 0, 0, 0, 0};
    v_i32_st_tnsr_partial(cc, group_count, v_gc, 1, 0, 0, 1, 0);
}
