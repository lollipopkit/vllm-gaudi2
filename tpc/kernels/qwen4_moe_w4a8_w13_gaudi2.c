// SPDX-License-Identifier: Apache-2.0
// Expert-Grouped Zero-Copy Indirect W4A8 MoE w13 GEMV + Zero-LUT SwiGLU + Compact FP8 Quant
// for Qwen4 (256E / H=2048 / I=512 / K=8, B=1, 4, 8) on Gaudi2 TPC.
//
// Cuts w13 HBM weight traffic in HALF vs FP8 (2x4-bit nibbles per uint8 -> 1-cycle v_u8_shuffle_b
// register LUT -> FP8 E4M3 -> 256-wide v_f8_mac_acc32_b) with ZERO SFU LUTs, <= 4 KiB VLM, and
// ZERO VRF spills across all four specialized inner K-loops (cnt = 1, 2, 3, 4).
//
// Supports BOTH per-channel (nWGroups == 1) and group-128 (nWGroups == K/128) weight scales, and
// BOTH symmetric INT4 [-8..+7] and OCP FP4 E2M1 via the 16-byte FP8 E4M3 codebook (lut0..lut3).
//
// Tensors (TPC dim order, dim0 fastest):
//   x_i32        [K/4, B] i32
//   x_scale      [B] f32
//   w13_w4_tiled [256, K/2, nBlks, E] u8          (2x4-bit packed: lo nibble = k_even, hi nibble = k_odd)
//   s13_packed   [2*I, nWGroups, E] f32           (nWGroups = 1 for per-channel, or K/128 for group-128)
//   topk_weights [K_top, B] f32
//   group_meta   [128, 8] i32                     (from inkling2_moe_group_experts_gaudi2)
//                or [K_top, 1] i32                (direct B == 1 mode: local expert ids)
//   group_count  [2] i32
//   act_f8       [128, nBlks * K_top * B] f8_143
//   act_scale    [nBlks * K_top * B] f32
//
// Index space: [num_cores] (1D; cost-weighted dynamic split of [0, G * nBlks) across cores).

#include "qwen4_moe_w4a8_common.h"

#define MAX_W4_K4 640

static __local__ float64 g_tot[4][4];

static inline void epilogue_swiglu_store_one(float64 g_even, float64 g_odd, float64 u_even, float64 u_odd,
                                             float gamma, float fp8_max, float inv_fp8_max,
                                             tpc_xor_masks_t xmasks, int out_id,
                                             tensor act_f8, tensor act_scale)
{
    // Zero-LUT 2-vector interleaved BF16-precision SiLU: silu(g) * u * gamma.
    const float64_pair_t sg = silu_fast_bf16_x2(g_even, g_odd);
    const float64 act_even = sg.v1 * (u_even * gamma);
    const float64 act_odd = sg.v2 * (u_odd * gamma);

    const float64 abs_max_v = v_f32_max_b(v_f32_abs_b(act_even), v_f32_abs_b(act_odd));
    const float64 red_max = reduce_max_fast_nolut(abs_max_v, xmasks);
    const float64 a_sc_v = v_f32_max_b(red_max * inv_fp8_max, 1e-12f);
    const float64 inv_a_sc_v = rcp_pos_nolut(a_sc_v);

    const float64 q_even = v_f32_min_b(v_f32_max_b(act_even * inv_a_sc_v, -fp8_max), fp8_max);
    const float64 q_odd = v_f32_min_b(v_f32_max_b(act_odd * inv_a_sc_v, -fp8_max), fp8_max);

    int5 oc = {0, out_id, 0, 0, 0};
    st_f32_as_f8(oc, act_f8, q_even);
    oc[0] = 64;
    st_f32_as_f8(oc, act_f8, q_odd);

    int5 asc = {out_id, 0, 0, 0, 0};
    v_f32_st_tnsr_partial(asc, act_scale, a_sc_v, 0, 0);
}

void main(tensor x_i32, tensor x_scale, tensor w13_w4_tiled, tensor s13_packed,
          tensor topk_weights, tensor group_meta, tensor group_count,
          tensor act_f8, tensor act_scale,
          float fp8_max, int lut0, int lut1, int lut2, int lut3, int num_cores)
{
    (void)group_count;
    const int K4 = get_dim_size(x_i32, 0);
    const int nBlks = get_dim_size(w13_w4_tiled, 2);
    const int nWGroups = get_dim_size(s13_packed, 1);
    const int topK = get_dim_size(topk_weights, 0);
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    const int direct_b1 = (get_dim_size(group_meta, 1) == 1);
    int w0_idx, w1_idx;
    if (direct_b1)
    {
        const int total_tiles = topK * nBlks;
        w0_idx = (is_start[0] * total_tiles) / num_cores;
        w1_idx = (is_end[0] * total_tiles) / num_cores;
    }
    else
    {
        // O(1) startup: read precomputed cost-weighted tile interval [w0_idx, w1_idx) from row 6.
        int5 b0c = {is_start[0], 6, 0, 0, 0};
        int5 b1c = {is_end[0], 6, 0, 0, 0};
        w0_idx = s_i32_ld_g((__global__ int*)gen_addr(b0c, group_meta));
        w1_idx = s_i32_ld_g((__global__ int*)gen_addr(b1c, group_meta));
    }
    if (w0_idx >= w1_idx)
        return;

    const float inv_fp8_max = 1.0f / fp8_max;
    const uint64 lid = read_lane_id_4b_b();
    const tpc_xor_masks_t xmasks = make_xor_masks_nolut(lid);
    const uchar256 lut_f8 = build_lut16_u8(lut0, lut1, lut2, lut3, lid);
    const uchar256 mask_0f = (uchar256)0x0Fu;
    const uchar256 mask_80 = (uchar256)0x80u;
    const char256 shift_4 = (char256)4;

    const int k4_per_grp = (nWGroups > 1) ? 32 : K4;

    unsigned int x_slm[MAX_W4_K4][4];
    int cached_g = -1;
    int cached_b[4] = {-1, -1, -1, -1};
    int g_e = 0, g_cnt = 0;
    int g_rs[4];
    float g_xsc[4], g_gamma[4];

    int blk = w0_idx % nBlks;
    int g = w0_idx / nBlks;

    for (int wid = w0_idx; wid < w1_idx; wid++)
    {
        if (g != cached_g)
        {
            int5 mc = {g, 0, 0, 0, 0};
            g_e = s_i32_ld_g((__global__ int*)gen_addr(mc, group_meta));
            if (direct_b1)
            {
                g_cnt = 1;
            }
            else
            {
                mc[1] = 1;
                g_cnt = s_i32_ld_g((__global__ int*)gen_addr(mc, group_meta));
            }
            for (int j = 0; j < g_cnt; j++)
            {
                int rs, b, slot;
                if (direct_b1)
                {
                    rs = g;
                    b = 0;
                    slot = g;
                }
                else
                {
                    mc[1] = 2 + j;
                    rs = s_i32_ld_g((__global__ int*)gen_addr(mc, group_meta));
                    b = rs / topK;
                    slot = rs % topK;
                }
                g_rs[j] = rs;
                int5 wc = {slot, b, 0, 0, 0};
                g_gamma[j] = s_f32_ld_g((__global__ float*)gen_addr(wc, topk_weights));

                if (b != cached_b[j])
                {
                    int5 sc = {b, 0, 0, 0, 0};
                    g_xsc[j] = s_f32_ld_g((__global__ float*)gen_addr(sc, x_scale));

                    int5 pf = {0, b, 0, 0, 0};
                    for (int k4 = 0; k4 < K4; k4 += 16)
                    {
                        pf[0] = k4;
                        prefetch(gen_addr(pf, x_i32));
                    }
                    const int K4_8 = K4 & ~7;
                    int5 xc0 = {0, b, 0, 0, 0}, xc1 = {1, b, 0, 0, 0};
                    int5 xc2 = {2, b, 0, 0, 0}, xc3 = {3, b, 0, 0, 0};
                    int5 xc4 = {4, b, 0, 0, 0}, xc5 = {5, b, 0, 0, 0};
                    int5 xc6 = {6, b, 0, 0, 0}, xc7 = {7, b, 0, 0, 0};
                    for (int k4 = 0; k4 < K4_8; k4 += 8)
                    {
                        const unsigned int v0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(xc0, x_i32));
                        const unsigned int v1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(xc1, x_i32));
                        const unsigned int v2 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(xc2, x_i32));
                        const unsigned int v3 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(xc3, x_i32));
                        const unsigned int v4 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(xc4, x_i32));
                        const unsigned int v5 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(xc5, x_i32));
                        const unsigned int v6 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(xc6, x_i32));
                        const unsigned int v7 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(xc7, x_i32));
                        xc0[0] += 8; xc1[0] += 8; xc2[0] += 8; xc3[0] += 8;
                        xc4[0] += 8; xc5[0] += 8; xc6[0] += 8; xc7[0] += 8;
                        x_slm[k4 + 0][j] = v0; x_slm[k4 + 1][j] = v1;
                        x_slm[k4 + 2][j] = v2; x_slm[k4 + 3][j] = v3;
                        x_slm[k4 + 4][j] = v4; x_slm[k4 + 5][j] = v5;
                        x_slm[k4 + 6][j] = v6; x_slm[k4 + 7][j] = v7;
                    }
                    for (int k4 = K4_8; k4 < K4; k4++)
                    {
                        xc0[0] = k4;
                        x_slm[k4][j] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(xc0, x_i32));
                    }
                    cached_b[j] = b;
                }
            }
            cached_g = g;
        }

        const int e = g_e;
        const int n_off = blk << 8;
        int5 wc0 = {0, 0, blk, e, 0};
        int5 wc1 = {0, 1, blk, e, 0};

        const int pc_single = (nWGroups == 1) && (g_cnt == 1);
        if (!pc_single)
        {
            for (int j = 0; j < g_cnt; j++)
            {
                g_tot[j][0] = 0.0f; g_tot[j][1] = 0.0f;
                g_tot[j][2] = 0.0f; g_tot[j][3] = 0.0f;
            }
        }

        for (int kg = 0; kg < nWGroups; kg++)
        {
            const int k4_start = kg * k4_per_grp;
            const int k4_end = k4_start + k4_per_grp;

            int5 s13c = {n_off, kg, e, 0, 0};
            const float64 sge = v_f32_ld_tnsr_b(s13c, s13_packed);
            s13c[0] = n_off + 64;
            const float64 sgo = v_f32_ld_tnsr_b(s13c, s13_packed);
            s13c[0] = n_off + 128;
            const float64 sue = v_f32_ld_tnsr_b(s13c, s13_packed);
            s13c[0] = n_off + 192;
            const float64 suo = v_f32_ld_tnsr_b(s13c, s13_packed);

            if (g_cnt == 1)
            {
                float256 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 acc3 = {0.0f, 0.0f, 0.0f, 0.0f};

                const int k4_even_end = k4_start + ((k4_end - k4_start) & ~1);
                if (k4_even_end >= k4_start + 2)
                {
                    unsigned int xwa = x_slm[k4_start][0];
                    uchar256 pa0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                    uchar256 pa1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);

                    unsigned int xwb = x_slm[k4_start + 1][0];
                    wc0[1] += 2; wc1[1] += 2;
                    uchar256 pb0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                    uchar256 pb1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);

                    for (int k4 = k4_start + 2; k4 < k4_even_end; k4 += 2)
                    {
                        wc0[1] += 2; wc1[1] += 2;
                        const w4_f8_quad_t wa = w4_unpack_2x256(pa0, pa1, lut_f8, mask_0f, mask_80, shift_4);
                        pa0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                        pa1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                        acc0 = v_f8_mac_acc32_b(wa.w0, bits_to_f8(xwa), acc0);
                        acc1 = v_f8_mac_acc32_b(wa.w1, bits_to_f8(xwa >> 8), acc1);
                        acc2 = v_f8_mac_acc32_b(wa.w2, bits_to_f8(xwa >> 16), acc2);
                        acc3 = v_f8_mac_acc32_b(wa.w3, bits_to_f8(xwa >> 24), acc3);
                        xwa = x_slm[k4][0];

                        wc0[1] += 2; wc1[1] += 2;
                        const w4_f8_quad_t wb = w4_unpack_2x256(pb0, pb1, lut_f8, mask_0f, mask_80, shift_4);
                        pb0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                        pb1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                        acc0 = v_f8_mac_acc32_b(wb.w0, bits_to_f8(xwb), acc0);
                        acc1 = v_f8_mac_acc32_b(wb.w1, bits_to_f8(xwb >> 8), acc1);
                        acc2 = v_f8_mac_acc32_b(wb.w2, bits_to_f8(xwb >> 16), acc2);
                        acc3 = v_f8_mac_acc32_b(wb.w3, bits_to_f8(xwb >> 24), acc3);
                        xwb = x_slm[k4 + 1][0];
                    }
                    {
                        const w4_f8_quad_t wa = w4_unpack_2x256(pa0, pa1, lut_f8, mask_0f, mask_80, shift_4);
                        acc0 = v_f8_mac_acc32_b(wa.w0, bits_to_f8(xwa), acc0);
                        acc1 = v_f8_mac_acc32_b(wa.w1, bits_to_f8(xwa >> 8), acc1);
                        acc2 = v_f8_mac_acc32_b(wa.w2, bits_to_f8(xwa >> 16), acc2);
                        acc3 = v_f8_mac_acc32_b(wa.w3, bits_to_f8(xwa >> 24), acc3);

                        const w4_f8_quad_t wb = w4_unpack_2x256(pb0, pb1, lut_f8, mask_0f, mask_80, shift_4);
                        acc0 = v_f8_mac_acc32_b(wb.w0, bits_to_f8(xwb), acc0);
                        acc1 = v_f8_mac_acc32_b(wb.w1, bits_to_f8(xwb >> 8), acc1);
                        acc2 = v_f8_mac_acc32_b(wb.w2, bits_to_f8(xwb >> 16), acc2);
                        acc3 = v_f8_mac_acc32_b(wb.w3, bits_to_f8(xwb >> 24), acc3);
                        wc0[1] += 2; wc1[1] += 2;
                    }
                }
                if (k4_even_end < k4_end)
                {
                    const unsigned int xw = x_slm[k4_even_end][0];
                    const uchar256 p0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                    const uchar256 p1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                    const w4_f8_quad_t w = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    acc0 = v_f8_mac_acc32_b(w.w0, bits_to_f8(xw), acc0);
                    acc1 = v_f8_mac_acc32_b(w.w1, bits_to_f8(xw >> 8), acc1);
                    acc2 = v_f8_mac_acc32_b(w.w2, bits_to_f8(xw >> 16), acc2);
                    acc3 = v_f8_mac_acc32_b(w.w3, bits_to_f8(xw >> 24), acc3);
                    wc0[1] += 2; wc1[1] += 2;
                }
                if (pc_single)
                {
                    const float xsc = g_xsc[0];
                    epilogue_swiglu_store_one(((acc0.v1 + acc1.v1) + (acc2.v1 + acc3.v1)) * (sge * xsc),
                                              ((acc0.v2 + acc1.v2) + (acc2.v2 + acc3.v2)) * (sgo * xsc),
                                              ((acc0.v3 + acc1.v3) + (acc2.v3 + acc3.v3)) * (sue * xsc),
                                              ((acc0.v4 + acc1.v4) + (acc2.v4 + acc3.v4)) * (suo * xsc),
                                              g_gamma[0], fp8_max, inv_fp8_max,
                                              xmasks, g_rs[0] * nBlks + blk, act_f8, act_scale);
                }
                else
                {
                    g_tot[0][0] = v_f32_mac_b((acc0.v1 + acc1.v1) + (acc2.v1 + acc3.v1), sge, g_tot[0][0]);
                    g_tot[0][1] = v_f32_mac_b((acc0.v2 + acc1.v2) + (acc2.v2 + acc3.v2), sgo, g_tot[0][1]);
                    g_tot[0][2] = v_f32_mac_b((acc0.v3 + acc1.v3) + (acc2.v3 + acc3.v3), sue, g_tot[0][2]);
                    g_tot[0][3] = v_f32_mac_b((acc0.v4 + acc1.v4) + (acc2.v4 + acc3.v4), suo, g_tot[0][3]);
                }
            }
            else if (g_cnt == 2)
            {
                float256 a0a = {0.0f, 0.0f, 0.0f, 0.0f}, a0b = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 a1a = {0.0f, 0.0f, 0.0f, 0.0f}, a1b = {0.0f, 0.0f, 0.0f, 0.0f};

                unsigned int x0 = x_slm[k4_start][0], x1 = x_slm[k4_start][1];
                uchar256 p0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                uchar256 p1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);

                for (int k4 = k4_start; k4 < k4_end - 1; k4++)
                {
                    const minifloat b00 = bits_to_f8(x0), b01 = bits_to_f8(x1);
                    const minifloat b10 = bits_to_f8(x0 >> 8), b11 = bits_to_f8(x1 >> 8);
                    const minifloat b20 = bits_to_f8(x0 >> 16), b21 = bits_to_f8(x1 >> 16);
                    const minifloat b30 = bits_to_f8(x0 >> 24), b31 = bits_to_f8(x1 >> 24);
                    x0 = x_slm[k4 + 1][0];
                    x1 = x_slm[k4 + 1][1];
                    wc0[1] += 2; wc1[1] += 2;

                    const w4_f8_quad_t w = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    p0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                    p1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);

                    a0a = v_f8_mac_acc32_b(w.w0, b00, a0a); a1a = v_f8_mac_acc32_b(w.w0, b01, a1a);
                    a0b = v_f8_mac_acc32_b(w.w1, b10, a0b); a1b = v_f8_mac_acc32_b(w.w1, b11, a1b);
                    a0a = v_f8_mac_acc32_b(w.w2, b20, a0a); a1a = v_f8_mac_acc32_b(w.w2, b21, a1a);
                    a0b = v_f8_mac_acc32_b(w.w3, b30, a0b); a1b = v_f8_mac_acc32_b(w.w3, b31, a1b);
                }
                {
                    const w4_f8_quad_t w = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    a0a = v_f8_mac_acc32_b(w.w0, bits_to_f8(x0), a0a); a1a = v_f8_mac_acc32_b(w.w0, bits_to_f8(x1), a1a);
                    a0b = v_f8_mac_acc32_b(w.w1, bits_to_f8(x0 >> 8), a0b); a1b = v_f8_mac_acc32_b(w.w1, bits_to_f8(x1 >> 8), a1b);
                    a0a = v_f8_mac_acc32_b(w.w2, bits_to_f8(x0 >> 16), a0a); a1a = v_f8_mac_acc32_b(w.w2, bits_to_f8(x1 >> 16), a1a);
                    a0b = v_f8_mac_acc32_b(w.w3, bits_to_f8(x0 >> 24), a0b); a1b = v_f8_mac_acc32_b(w.w3, bits_to_f8(x1 >> 24), a1b);
                    wc0[1] += 2; wc1[1] += 2;
                }
                g_tot[0][0] = v_f32_mac_b(a0a.v1 + a0b.v1, sge, g_tot[0][0]);
                g_tot[0][1] = v_f32_mac_b(a0a.v2 + a0b.v2, sgo, g_tot[0][1]);
                g_tot[0][2] = v_f32_mac_b(a0a.v3 + a0b.v3, sue, g_tot[0][2]);
                g_tot[0][3] = v_f32_mac_b(a0a.v4 + a0b.v4, suo, g_tot[0][3]);
                g_tot[1][0] = v_f32_mac_b(a1a.v1 + a1b.v1, sge, g_tot[1][0]);
                g_tot[1][1] = v_f32_mac_b(a1a.v2 + a1b.v2, sgo, g_tot[1][1]);
                g_tot[1][2] = v_f32_mac_b(a1a.v3 + a1b.v3, sue, g_tot[1][2]);
                g_tot[1][3] = v_f32_mac_b(a1a.v4 + a1b.v4, suo, g_tot[1][3]);
            }
            else if (g_cnt == 3)
            {
                float256 a0 = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 a1 = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 a2 = {0.0f, 0.0f, 0.0f, 0.0f};

                unsigned int x0 = x_slm[k4_start][0], x1 = x_slm[k4_start][1], x2 = x_slm[k4_start][2];
                uchar256 p0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                uchar256 p1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);

                for (int k4 = k4_start; k4 < k4_end - 1; k4++)
                {
                    const minifloat b00 = bits_to_f8(x0), b01 = bits_to_f8(x1), b02 = bits_to_f8(x2);
                    const minifloat b10 = bits_to_f8(x0 >> 8), b11 = bits_to_f8(x1 >> 8), b12 = bits_to_f8(x2 >> 8);
                    const minifloat b20 = bits_to_f8(x0 >> 16), b21 = bits_to_f8(x1 >> 16), b22 = bits_to_f8(x2 >> 16);
                    const minifloat b30 = bits_to_f8(x0 >> 24), b31 = bits_to_f8(x1 >> 24), b32 = bits_to_f8(x2 >> 24);
                    x0 = x_slm[k4 + 1][0]; x1 = x_slm[k4 + 1][1]; x2 = x_slm[k4 + 1][2];
                    wc0[1] += 2; wc1[1] += 2;

                    const w4_f8_quad_t w = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    p0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                    p1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);

                    a0 = v_f8_mac_acc32_b(w.w0, b00, a0); a1 = v_f8_mac_acc32_b(w.w0, b01, a1); a2 = v_f8_mac_acc32_b(w.w0, b02, a2);
                    a0 = v_f8_mac_acc32_b(w.w1, b10, a0); a1 = v_f8_mac_acc32_b(w.w1, b11, a1); a2 = v_f8_mac_acc32_b(w.w1, b12, a2);
                    a0 = v_f8_mac_acc32_b(w.w2, b20, a0); a1 = v_f8_mac_acc32_b(w.w2, b21, a1); a2 = v_f8_mac_acc32_b(w.w2, b22, a2);
                    a0 = v_f8_mac_acc32_b(w.w3, b30, a0); a1 = v_f8_mac_acc32_b(w.w3, b31, a1); a2 = v_f8_mac_acc32_b(w.w3, b32, a2);
                }
                {
                    const w4_f8_quad_t w = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    a0 = v_f8_mac_acc32_b(w.w0, bits_to_f8(x0), a0); a1 = v_f8_mac_acc32_b(w.w0, bits_to_f8(x1), a1); a2 = v_f8_mac_acc32_b(w.w0, bits_to_f8(x2), a2);
                    a0 = v_f8_mac_acc32_b(w.w1, bits_to_f8(x0 >> 8), a0); a1 = v_f8_mac_acc32_b(w.w1, bits_to_f8(x1 >> 8), a1); a2 = v_f8_mac_acc32_b(w.w1, bits_to_f8(x2 >> 8), a2);
                    a0 = v_f8_mac_acc32_b(w.w2, bits_to_f8(x0 >> 16), a0); a1 = v_f8_mac_acc32_b(w.w2, bits_to_f8(x1 >> 16), a1); a2 = v_f8_mac_acc32_b(w.w2, bits_to_f8(x2 >> 16), a2);
                    a0 = v_f8_mac_acc32_b(w.w3, bits_to_f8(x0 >> 24), a0); a1 = v_f8_mac_acc32_b(w.w3, bits_to_f8(x1 >> 24), a1); a2 = v_f8_mac_acc32_b(w.w3, bits_to_f8(x2 >> 24), a2);
                    wc0[1] += 2; wc1[1] += 2;
                }
                g_tot[0][0] = v_f32_mac_b(a0.v1, sge, g_tot[0][0]); g_tot[0][1] = v_f32_mac_b(a0.v2, sgo, g_tot[0][1]);
                g_tot[0][2] = v_f32_mac_b(a0.v3, sue, g_tot[0][2]); g_tot[0][3] = v_f32_mac_b(a0.v4, suo, g_tot[0][3]);
                g_tot[1][0] = v_f32_mac_b(a1.v1, sge, g_tot[1][0]); g_tot[1][1] = v_f32_mac_b(a1.v2, sgo, g_tot[1][1]);
                g_tot[1][2] = v_f32_mac_b(a1.v3, sue, g_tot[1][2]); g_tot[1][3] = v_f32_mac_b(a1.v4, suo, g_tot[1][3]);
                g_tot[2][0] = v_f32_mac_b(a2.v1, sge, g_tot[2][0]); g_tot[2][1] = v_f32_mac_b(a2.v2, sgo, g_tot[2][1]);
                g_tot[2][2] = v_f32_mac_b(a2.v3, sue, g_tot[2][2]); g_tot[2][3] = v_f32_mac_b(a2.v4, suo, g_tot[2][3]);
            }
            else
            {
                float256 a0 = {0.0f, 0.0f, 0.0f, 0.0f}, a1 = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 a2 = {0.0f, 0.0f, 0.0f, 0.0f}, a3 = {0.0f, 0.0f, 0.0f, 0.0f};

                unsigned int x0 = x_slm[k4_start][0], x1 = x_slm[k4_start][1];
                unsigned int x2 = x_slm[k4_start][2], x3 = x_slm[k4_start][3];
                uchar256 p0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                uchar256 p1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);

                for (int k4 = k4_start; k4 < k4_end - 1; k4++)
                {
                    const minifloat b00 = bits_to_f8(x0), b01 = bits_to_f8(x1), b02 = bits_to_f8(x2), b03 = bits_to_f8(x3);
                    const minifloat b10 = bits_to_f8(x0 >> 8), b11 = bits_to_f8(x1 >> 8), b12 = bits_to_f8(x2 >> 8), b13 = bits_to_f8(x3 >> 8);
                    const minifloat b20 = bits_to_f8(x0 >> 16), b21 = bits_to_f8(x1 >> 16), b22 = bits_to_f8(x2 >> 16), b23 = bits_to_f8(x3 >> 16);
                    const minifloat b30 = bits_to_f8(x0 >> 24), b31 = bits_to_f8(x1 >> 24), b32 = bits_to_f8(x2 >> 24), b33 = bits_to_f8(x3 >> 24);
                    x0 = x_slm[k4 + 1][0]; x1 = x_slm[k4 + 1][1]; x2 = x_slm[k4 + 1][2]; x3 = x_slm[k4 + 1][3];
                    wc0[1] += 2; wc1[1] += 2;

                    const w4_f8_quad_t w = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    p0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                    p1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);

                    a0 = v_f8_mac_acc32_b(w.w0, b00, a0); a1 = v_f8_mac_acc32_b(w.w0, b01, a1);
                    a2 = v_f8_mac_acc32_b(w.w0, b02, a2); a3 = v_f8_mac_acc32_b(w.w0, b03, a3);

                    a0 = v_f8_mac_acc32_b(w.w1, b10, a0); a1 = v_f8_mac_acc32_b(w.w1, b11, a1);
                    a2 = v_f8_mac_acc32_b(w.w1, b12, a2); a3 = v_f8_mac_acc32_b(w.w1, b13, a3);

                    a0 = v_f8_mac_acc32_b(w.w2, b20, a0); a1 = v_f8_mac_acc32_b(w.w2, b21, a1);
                    a2 = v_f8_mac_acc32_b(w.w2, b22, a2); a3 = v_f8_mac_acc32_b(w.w2, b23, a3);

                    a0 = v_f8_mac_acc32_b(w.w3, b30, a0); a1 = v_f8_mac_acc32_b(w.w3, b31, a1);
                    a2 = v_f8_mac_acc32_b(w.w3, b32, a2); a3 = v_f8_mac_acc32_b(w.w3, b33, a3);
                }
                {
                    const w4_f8_quad_t w = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    a0 = v_f8_mac_acc32_b(w.w0, bits_to_f8(x0), a0); a1 = v_f8_mac_acc32_b(w.w0, bits_to_f8(x1), a1);
                    a2 = v_f8_mac_acc32_b(w.w0, bits_to_f8(x2), a2); a3 = v_f8_mac_acc32_b(w.w0, bits_to_f8(x3), a3);
                    a0 = v_f8_mac_acc32_b(w.w1, bits_to_f8(x0 >> 8), a0); a1 = v_f8_mac_acc32_b(w.w1, bits_to_f8(x1 >> 8), a1);
                    a2 = v_f8_mac_acc32_b(w.w1, bits_to_f8(x2 >> 8), a2); a3 = v_f8_mac_acc32_b(w.w1, bits_to_f8(x3 >> 8), a3);
                    a0 = v_f8_mac_acc32_b(w.w2, bits_to_f8(x0 >> 16), a0); a1 = v_f8_mac_acc32_b(w.w2, bits_to_f8(x1 >> 16), a1);
                    a2 = v_f8_mac_acc32_b(w.w2, bits_to_f8(x2 >> 16), a2); a3 = v_f8_mac_acc32_b(w.w2, bits_to_f8(x3 >> 16), a3);
                    a0 = v_f8_mac_acc32_b(w.w3, bits_to_f8(x0 >> 24), a0); a1 = v_f8_mac_acc32_b(w.w3, bits_to_f8(x1 >> 24), a1);
                    a2 = v_f8_mac_acc32_b(w.w3, bits_to_f8(x2 >> 24), a2); a3 = v_f8_mac_acc32_b(w.w3, bits_to_f8(x3 >> 24), a3);
                    wc0[1] += 2; wc1[1] += 2;
                }
                g_tot[0][0] = v_f32_mac_b(a0.v1, sge, g_tot[0][0]); g_tot[0][1] = v_f32_mac_b(a0.v2, sgo, g_tot[0][1]);
                g_tot[0][2] = v_f32_mac_b(a0.v3, sue, g_tot[0][2]); g_tot[0][3] = v_f32_mac_b(a0.v4, suo, g_tot[0][3]);
                g_tot[1][0] = v_f32_mac_b(a1.v1, sge, g_tot[1][0]); g_tot[1][1] = v_f32_mac_b(a1.v2, sgo, g_tot[1][1]);
                g_tot[1][2] = v_f32_mac_b(a1.v3, sue, g_tot[1][2]); g_tot[1][3] = v_f32_mac_b(a1.v4, suo, g_tot[1][3]);
                g_tot[2][0] = v_f32_mac_b(a2.v1, sge, g_tot[2][0]); g_tot[2][1] = v_f32_mac_b(a2.v2, sgo, g_tot[2][1]);
                g_tot[2][2] = v_f32_mac_b(a2.v3, sue, g_tot[2][2]); g_tot[2][3] = v_f32_mac_b(a2.v4, suo, g_tot[2][3]);
                g_tot[3][0] = v_f32_mac_b(a3.v1, sge, g_tot[3][0]); g_tot[3][1] = v_f32_mac_b(a3.v2, sgo, g_tot[3][1]);
                g_tot[3][2] = v_f32_mac_b(a3.v3, sue, g_tot[3][2]); g_tot[3][3] = v_f32_mac_b(a3.v4, suo, g_tot[3][3]);
            }
        }

        if (!pc_single)
        {
            #pragma clang loop unroll(disable)
            for (int j = 0; j < g_cnt; j++)
            {
                const float xsc = g_xsc[j];
                epilogue_swiglu_store_one(g_tot[j][0] * xsc, g_tot[j][1] * xsc,
                                          g_tot[j][2] * xsc, g_tot[j][3] * xsc,
                                          g_gamma[j], fp8_max, inv_fp8_max,
                                          xmasks, g_rs[j] * nBlks + blk, act_f8, act_scale);
            }
        }

        blk++;
        if (blk == nBlks)
        {
            blk = 0;
            g++;
        }
    }
}
