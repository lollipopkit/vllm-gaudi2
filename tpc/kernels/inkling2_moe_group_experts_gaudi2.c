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

#include "inkling2_bf16_common.h"

// e_to_grp[e] stores (g << 4) | cnt (0 = unused, cnt in 1..4).
// (_gc & 3) == 0 detects BOTH unused (cnt==0) and full (cnt==4) in a single instruction,
// avoiding any raw_e_cnt[g] read on both the ~80% fast new-group path and the append path.
#define INSERT_DRAW(e_in, rs_in)                              \
    do                                                        \
    {                                                         \
        const int _e = (e_in);                                \
        if ((unsigned int)_e >= (unsigned int)eff_experts)    \
            break;                                            \
        const int _gc = e_to_grp[_e];                         \
        if ((_gc & 3) == 0)                                   \
        {                                                     \
            if (num_groups < group_limit)                     \
            {                                                 \
                const int _g = num_groups++;                  \
                e_to_grp[_e] = (_g << 4) | 1;                 \
                raw_e_cnt[_g] = (_e << 4) | 1;                \
                raw_rs[_g][0] = (rs_in);                      \
                raw_rs[_g][1] = 0;                            \
            }                                                 \
        }                                                     \
        else                                                  \
        {                                                     \
            const int _g = _gc >> 4;                          \
            const int _c = _gc & 0xF;                         \
            e_to_grp[_e] = _gc + 1;                           \
            raw_e_cnt[_g] = (_e << 4) | (_c + 1);             \
            if (_c == 1)                                      \
                raw_rs[_g][0] |= ((rs_in) << 16);             \
            else if (_c == 2)                                 \
                raw_rs[_g][1] = (rs_in);                      \
            else                                              \
                raw_rs[_g][1] |= ((rs_in) << 16);             \
        }                                                     \
    } while (0)

void main(tensor topk_ids, tensor group_meta, tensor group_count,
          int num_experts, int n_w13_blks, int n_w2_blks, int num_cores)
{
    const int topK = get_dim_size(topk_ids, 0);
    const int B = get_dim_size(topk_ids, 1);
    const int meta_width = get_dim_size(group_meta, 0);
    const int group_limit = (meta_width < MAX_GROUPS) ? meta_width : MAX_GROUPS;
    const int eff_experts = (num_experts <= 0) ? 0 : ((num_experts < MAX_EXPERTS) ? num_experts : MAX_EXPERTS);
    const int eff_cores = (num_cores < 1) ? 1 : ((num_cores > MAX_CORES) ? MAX_CORES : num_cores);

    // Bit-packed 32-bit int arrays keep static SLM at ~9.2 KiB (< 16 KiB Gaudi2 SLM limit):
    //   raw_e_cnt[g] = (e << 4) | cnt, raw_rs[g][0..1] = rs0|(rs1<<16), rs2|(rs3<<16),
    //   order_cnt[g] = (src << 4) | cnt.
    int e_to_grp[MAX_EXPERTS];
    int raw_e_cnt[MAX_GROUPS];
    int raw_rs[MAX_GROUPS][2];
    int order_cnt[MAX_GROUPS];
    int row_buf[4];

    #pragma clang loop unroll(disable)
    for (int b = 0; b < B; b += 4)
    {
        int5 pf = {0, b, 0, 0, 0};
        prefetch(gen_addr(pf, topk_ids));
    }

    // 4-stripe clear prevents LLVM LoopIdiomRecognize from collapsing into a slow 1-store/12-cycle memset.
    const int q_e = eff_experts >> 2;
    const int q2_e = q_e << 1;
    const int q3_e = q2_e + q_e;
    const int q4_e = q_e << 2;
    #pragma clang loop unroll(disable)
    for (int e = 0; e < q_e; e++)
    {
        e_to_grp[e] = 0;
        e_to_grp[e + q_e] = 0;
        e_to_grp[e + q2_e] = 0;
        e_to_grp[e + q3_e] = 0;
    }
    #pragma clang loop unroll(disable)
    for (int e = q4_e; e < eff_experts; e++)
        e_to_grp[e] = 0;

    // Pipeline global scalar loads in chunks of 4 into SLM row_buf, then run a single compact
    // INSERT_DRAW body (keeps I-cache footprint small while hiding HBM/L2 load latency).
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
            row_buf[0] = s_i32_ld_g((__global__ int*)gen_addr(c0, topk_ids));
            row_buf[1] = s_i32_ld_g((__global__ int*)gen_addr(c1, topk_ids));
            row_buf[2] = s_i32_ld_g((__global__ int*)gen_addr(c2, topk_ids));
            row_buf[3] = s_i32_ld_g((__global__ int*)gen_addr(c3, topk_ids));
            c0[0] += 4; c1[0] += 4; c2[0] += 4; c3[0] += 4;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 4; k++)
            {
                INSERT_DRAW(row_buf[k], rs);
                rs++;
            }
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

    // O(G) 4-bucket counting sort by ascending cnt (1, 2, 3, 4), 2x interleaved (compact + hides SLM latency).
    int bc[4] = {0, 0, 0, 0};
    const int G2 = num_groups & ~1;
    #pragma clang loop unroll(disable)
    for (int g = 0; g < G2; g += 2)
    {
        const int c0 = (raw_e_cnt[g + 0] & 0xF) - 1;
        const int c1 = (raw_e_cnt[g + 1] & 0xF) - 1;
        bc[c0]++;
        bc[c1]++;
    }
    if (G2 < num_groups)
        bc[(raw_e_cnt[G2] & 0xF) - 1]++;

    int off[4];
    off[0] = 0;
    off[1] = bc[0];
    off[2] = off[1] + bc[1];
    off[3] = off[2] + bc[2];

    const int w_lut[5] = {0, 10, 14, 19, 25};
    const int total_w = bc[0] * 10 + bc[1] * 14 + bc[2] * 19 + bc[3] * 25;
    #pragma clang loop unroll(disable)
    for (int g = 0; g < G2; g += 2)
    {
        const int c0 = raw_e_cnt[g + 0] & 0xF;
        const int c1 = raw_e_cnt[g + 1] & 0xF;
        const int d0 = off[c0 - 1]++;
        const int d1 = off[c1 - 1]++;
        order_cnt[d0] = ((g + 0) << 4) | c0;
        order_cnt[d1] = ((g + 1) << 4) | c1;
    }
    if (G2 < num_groups)
    {
        const int c = raw_e_cnt[G2] & 0xF;
        order_cnt[off[c - 1]++] = (G2 << 4) | c;
    }

    // Single-pass scalar group walk + 64-lane VPU parallel tile-boundary math for all cores at once.
    const int64 lane = (int64)read_lane_id_4b_b();
    const int same_blks = (n_w2_blks == n_w13_blks) ? 1 : 0;
    const int total_tiles0 = num_groups * n_w13_blks;
    const int total_tiles1 = num_groups * n_w2_blks;

    int64 v_g = 0, v_cw = 0, v_w = 1;
    int g = 0, cw = 0;
    int w = (num_groups > 0) ? w_lut[order_cnt[0] & 0xF] : 1;
    int target_w = 0;
    #pragma clang loop unroll(disable)
    for (int c = 1; c < eff_cores; c++)
    {
        target_w += total_w;
        #pragma clang loop unroll(disable)
        while (g < num_groups && (cw + w) * eff_cores <= target_w)
        {
            cw += w;
            g++;
            if (g < num_groups)
                w = w_lut[order_cnt[g] & 0xF];
        }
        const bool64 mc = v_i32_cmp_eq_b(lane, c);
        v_g = v_i32_mov_vb(g, 0, v_g, mc, 0);
        v_cw = v_i32_mov_vb(cw, 0, v_cw, mc, 0);
        v_w = v_i32_mov_vb(w, 0, v_w, mc, 0);
    }

    // Compute exact round-to-nearest tile boundaries across all cores simultaneously on the 64-lane VPU.
    // Zero out inactive lanes (>= eff_cores) before multiplying so v_rem_nc stays bounded in [0, w*eff_cores).
    const int64 v_active_lane = v_i32_mov_vb((int64)0, 0, lane, v_i32_cmp_geq_b(lane, eff_cores), 0);
    const int64 v_target_w = v_active_lane * total_w;
    const int64 v_rem_nc = v_target_w - v_cw * eff_cores;
    const int64 v_w_nc = v_w * eff_cores;
    const int64 v_half_w_nc = v_w_nc >> 1;
    const float64 v_inv_w_nc = rcp_pos_nolut(v_convert_i32_to_f32_b(v_w_nc, 0, 0, 1, 0));

    const int64 v_rem0 = v_rem_nc * n_w13_blks + v_half_w_nc;
    int64 v_blk0 = v_convert_f32_to_i32_b(v_convert_i32_to_f32_b(v_rem0, 0, 0, 1, 0) * v_inv_w_nc, SW_RZ, 0, 1, 0);
    v_blk0 = v_i32_mov_vb(v_blk0 - 1, 0, v_blk0, v_i32_cmp_grt_b(v_blk0 * v_w_nc, v_rem0), 0);
    v_blk0 = v_i32_mov_vb(v_blk0 + 1, 0, v_blk0, v_i32_cmp_leq_b((v_blk0 + 1) * v_w_nc, v_rem0), 0);
    v_blk0 = v_i32_min_b(v_i32_max_b(v_blk0, 0), n_w13_blks);
    int64 v_b13 = v_g * n_w13_blks + v_blk0;
    const bool64 m_past = v_i32_cmp_geq_b(v_g, num_groups);
    v_b13 = v_i32_mov_vb((int64)total_tiles0, 0, v_b13, m_past, 0);
    v_b13 = v_i32_min_b(v_i32_max_b(v_b13, 0), total_tiles0);
    v_b13 = v_i32_mov_vb((int64)0, 0, v_b13, v_i32_cmp_eq_b(lane, 0), 0);
    v_b13 = v_i32_mov_vb((int64)total_tiles0, 0, v_b13, v_i32_cmp_eq_b(lane, eff_cores), 0);
    v_b13 = v_i32_mov_vb((int64)0, 0, v_b13, v_i32_cmp_grt_b(lane, eff_cores), 0);

    int64 v_b2 = v_b13;
    if (!same_blks)
    {
        const int64 v_rem1 = v_rem_nc * n_w2_blks + v_half_w_nc;
        int64 v_blk1 = v_convert_f32_to_i32_b(v_convert_i32_to_f32_b(v_rem1, 0, 0, 1, 0) * v_inv_w_nc, SW_RZ, 0, 1, 0);
        v_blk1 = v_i32_mov_vb(v_blk1 - 1, 0, v_blk1, v_i32_cmp_grt_b(v_blk1 * v_w_nc, v_rem1), 0);
        v_blk1 = v_i32_mov_vb(v_blk1 + 1, 0, v_blk1, v_i32_cmp_leq_b((v_blk1 + 1) * v_w_nc, v_rem1), 0);
        v_blk1 = v_i32_min_b(v_i32_max_b(v_blk1, 0), n_w2_blks);
        v_b2 = v_g * n_w2_blks + v_blk1;
        v_b2 = v_i32_mov_vb((int64)total_tiles1, 0, v_b2, m_past, 0);
        v_b2 = v_i32_min_b(v_i32_max_b(v_b2, 0), total_tiles1);
        v_b2 = v_i32_mov_vb((int64)0, 0, v_b2, v_i32_cmp_eq_b(lane, 0), 0);
        v_b2 = v_i32_mov_vb((int64)total_tiles1, 0, v_b2, v_i32_cmp_eq_b(lane, eff_cores), 0);
        v_b2 = v_i32_mov_vb((int64)0, 0, v_b2, v_i32_cmp_grt_b(lane, eff_cores), 0);
    }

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
        const int g_end2 = g_base + ((g_end - g_base) & ~1);
        int64 v_ec = 0, v_rs01 = 0, v_rs23 = 0;

        // Gather only 3 packed words per group into VRF (halves scalar->vector inserts),
        // then unpack all 6 output rows in parallel across 64 lanes on the VPU.
        #pragma clang loop unroll(disable)
        for (int gg = g_base; gg < g_end2; gg += 2)
        {
            const int s0 = order_cnt[gg + 0] >> 4;
            const int s1 = order_cnt[gg + 1] >> 4;
            const int ec0 = raw_e_cnt[s0];
            const int ec1 = raw_e_cnt[s1];
            const int a0 = raw_rs[s0][0], b0 = raw_rs[s0][1];
            const int a1 = raw_rs[s1][0], b1 = raw_rs[s1][1];
            const int l0 = gg - g_base;
            const bool64 m0 = v_i32_cmp_eq_b(lane, l0);
            const bool64 m1 = v_i32_cmp_eq_b(lane, l0 + 1);
            v_ec = v_i32_mov_vb(ec0, 0, v_ec, m0, 0);
            v_rs01 = v_i32_mov_vb(a0, 0, v_rs01, m0, 0);
            v_rs23 = v_i32_mov_vb(b0, 0, v_rs23, m0, 0);
            v_ec = v_i32_mov_vb(ec1, 0, v_ec, m1, 0);
            v_rs01 = v_i32_mov_vb(a1, 0, v_rs01, m1, 0);
            v_rs23 = v_i32_mov_vb(b1, 0, v_rs23, m1, 0);
        }
        if (g_end2 < g_end)
        {
            const int src = order_cnt[g_end2] >> 4;
            const bool64 m = v_i32_cmp_eq_b(lane, g_end2 - g_base);
            v_ec = v_i32_mov_vb(raw_e_cnt[src], 0, v_ec, m, 0);
            v_rs01 = v_i32_mov_vb(raw_rs[src][0], 0, v_rs01, m, 0);
            v_rs23 = v_i32_mov_vb(raw_rs[src][1], 0, v_rs23, m, 0);
        }

        const int64 v_e = (int64)v_u32_shr_b((uint64)v_ec, 4);
        const int64 v_cnt = v_ec & 0xF;
        const int64 v_r0 = v_rs01 & 0xFFFF;
        const int64 v_r1 = v_i32_mov_vb((int64)(v_u32_shr_b((uint64)v_rs01, 16) & 0xFFFFu), 0, v_r0, v_i32_cmp_grt_b(v_cnt, 1), 0);
        const int64 v_r2 = v_i32_mov_vb(v_rs23 & 0xFFFF, 0, v_r0, v_i32_cmp_grt_b(v_cnt, 2), 0);
        const int64 v_r3 = v_i32_mov_vb((int64)(v_u32_shr_b((uint64)v_rs23, 16) & 0xFFFFu), 0, v_r0, v_i32_cmp_grt_b(v_cnt, 3), 0);

        int5 oc = {g_base, 0, 0, 0, 0};
        v_i32_st_tnsr(oc, group_meta, v_e);
        oc[1] = 1; v_i32_st_tnsr(oc, group_meta, v_cnt);
        oc[1] = 2; v_i32_st_tnsr(oc, group_meta, v_r0);
        oc[1] = 3; v_i32_st_tnsr(oc, group_meta, v_r1);
        oc[1] = 4; v_i32_st_tnsr(oc, group_meta, v_r2);
        oc[1] = 5; v_i32_st_tnsr(oc, group_meta, v_r3);
    }

    {
        int5 oc = {0, 6, 0, 0, 0};
        v_i32_st_tnsr(oc, group_meta, v_b13);
        oc[1] = 7;
        v_i32_st_tnsr(oc, group_meta, v_b2);
    }
    if (eff_cores == 64)
    {
        int5 oc = {64, 6, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, group_meta, (int64)total_tiles0, 0, 0, 0, 1, 0);
        oc[1] = 7;
        v_i32_st_tnsr_partial(oc, group_meta, (int64)total_tiles1, 0, 0, 0, 1, 0);
    }

    int64 v_gc = v_i32_mov_vb(num_groups, 0, (int64)0, v_i32_cmp_eq_b(lane, 0), 0);
    v_gc = v_i32_mov_vb(total_w, 0, v_gc, v_i32_cmp_eq_b(lane, 1), 0);
    int5 cc = {0, 0, 0, 0, 0};
    v_i32_st_tnsr_partial(cc, group_count, v_gc, 1, 0, 0, 1, 0);
}
