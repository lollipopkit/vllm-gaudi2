// SPDX-License-Identifier: Apache-2.0
// Expert-Grouped Zero-Copy Indirect W4A8 MoE w2 GEMV for Qwen4 (256E / H=2048 / I=512 / K=8, B=1, 4, 8)
// on Gaudi2 TPC.
//
// Cuts w2 HBM weight traffic in HALF vs FP8 (2x4-bit nibbles per uint8 -> 1-cycle v_u8_shuffle_b
// register LUT -> FP8 E4M3 -> 256-wide v_f8_mac_acc32_b) with ZERO SFU LUTs, <= 4 KiB VLM, and
// ZERO VRF spills across all four specialized inner K-loops (cnt = 1, 2, 3, 4).
//
// Supports BOTH per-channel (nWGroups == 1) and group-128 (nWGroups == I/128) weight scales, and
// BOTH symmetric INT4 [-8..+7] and OCP FP4 E2M1 via the 16-byte FP8 E4M3 codebook (lut0..lut3).
//
// Tensors (TPC dim order, dim0 fastest):
//   act_i32     [I/4, K_top, B] i32
//   act_scale   [I/128, K_top, B] f32
//   w2_w4_tiled [256, I/2, nBlks, E] u8           (2x4-bit packed: lo nibble = pack_k_even, hi = pack_k_odd)
//   s2_packed   [H, nWGroups, E] f32              (nWGroups = 1 for per-channel, or I/128 for group-128)
//   group_meta  [128, 8] i32                      (from inkling2_moe_group_experts_gaudi2)
//               or [K_top, 1] i32                 (direct B == 1 mode: local expert ids)
//   group_count [2] i32
//   out_bf16    [256, nBlks * K_top * B] bf16
//
// Index space: [num_cores] (1D; cost-weighted dynamic split of [0, G * nBlks) across cores).

#include "qwen4_moe_w4a8_common.h"

#define MAX_W4_I4 384
#define MAX_W4_GROUPS 32

static __local__ float64 g_tot[4][4];

void main(tensor act_i32, tensor act_scale, tensor w2_w4_tiled, tensor s2_packed,
          tensor group_meta, tensor group_count, tensor out_bf16,
          int lut0, int lut1, int lut2, int lut3, int num_cores)
{
    (void)group_count;
    const int I4 = get_dim_size(act_i32, 0);
    const int num_groups = get_dim_size(act_scale, 0);
    const int topK = get_dim_size(act_i32, 1);
    const int nBlks = get_dim_size(w2_w4_tiled, 2);
    const int nWGroups = get_dim_size(s2_packed, 1);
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
        // O(1) startup: read precomputed cost-weighted tile interval [w0_idx, w1_idx) from row 7.
        int5 b0c = {is_start[0], 7, 0, 0, 0};
        int5 b1c = {is_end[0], 7, 0, 0, 0};
        w0_idx = s_i32_ld_g((__global__ int*)gen_addr(b0c, group_meta));
        w1_idx = s_i32_ld_g((__global__ int*)gen_addr(b1c, group_meta));
    }
    if (w0_idx >= w1_idx)
        return;

    const uint64 lid = read_lane_id_4b_b();
    const uchar256 lut_f8 = build_lut16_u8(lut0, lut1, lut2, lut3, lid);
    const uchar256 mask_0f = (uchar256)0x0Fu;
    const uchar256 mask_80 = (uchar256)0x80u;
    const char256 shift_4 = (char256)4;

    const int per_group_wscale = (nWGroups > 1) ? 1 : 0;

    unsigned int act_slm[MAX_W4_I4][4];
    float sc_slm[MAX_W4_GROUPS][4];
    int cached_g = -1;
    int g_e = 0, g_cnt = 0;
    int g_rs[4];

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

                int5 pf = {0, slot, b, 0, 0};
                for (int i = 0; i < I4; i += 16)
                {
                    pf[0] = i;
                    prefetch(gen_addr(pf, act_i32));
                }
                int5 asc = {0, slot, b, 0, 0};
                prefetch(gen_addr(asc, act_scale));
                const int I4_8 = I4 & ~7;
                int5 ac0 = {0, slot, b, 0, 0}, ac1 = {1, slot, b, 0, 0};
                int5 ac2 = {2, slot, b, 0, 0}, ac3 = {3, slot, b, 0, 0};
                int5 ac4 = {4, slot, b, 0, 0}, ac5 = {5, slot, b, 0, 0};
                int5 ac6 = {6, slot, b, 0, 0}, ac7 = {7, slot, b, 0, 0};
                for (int i = 0; i < I4_8; i += 8)
                {
                    const unsigned int v0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(ac0, act_i32));
                    const unsigned int v1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(ac1, act_i32));
                    const unsigned int v2 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(ac2, act_i32));
                    const unsigned int v3 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(ac3, act_i32));
                    const unsigned int v4 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(ac4, act_i32));
                    const unsigned int v5 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(ac5, act_i32));
                    const unsigned int v6 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(ac6, act_i32));
                    const unsigned int v7 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(ac7, act_i32));
                    ac0[0] += 8; ac1[0] += 8; ac2[0] += 8; ac3[0] += 8;
                    ac4[0] += 8; ac5[0] += 8; ac6[0] += 8; ac7[0] += 8;
                    act_slm[i + 0][j] = v0; act_slm[i + 1][j] = v1;
                    act_slm[i + 2][j] = v2; act_slm[i + 3][j] = v3;
                    act_slm[i + 4][j] = v4; act_slm[i + 5][j] = v5;
                    act_slm[i + 6][j] = v6; act_slm[i + 7][j] = v7;
                }
                for (int i = I4_8; i < I4; i++)
                {
                    ac0[0] = i;
                    act_slm[i][j] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(ac0, act_i32));
                }
                for (int sg = 0; sg < num_groups; sg++)
                {
                    asc[0] = sg;
                    sc_slm[sg][j] = s_f32_ld_g((__global__ float*)gen_addr(asc, act_scale));
                }
            }
            cached_g = g;
        }

        const int e = g_e;
        const int n_off = blk << 8;
        int5 wc0 = {0, 0, blk, e, 0};
        int5 wc1 = {0, 1, blk, e, 0};

        float64 s2_0 = 1.0f, s2_1 = 1.0f, s2_2 = 1.0f, s2_3 = 1.0f;
        if (!per_group_wscale)
        {
            int5 s2c = {n_off, 0, e, 0, 0};
            s2_0 = v_f32_ld_tnsr_b(s2c, s2_packed);
            s2c[0] = n_off + 64;
            s2_1 = v_f32_ld_tnsr_b(s2c, s2_packed);
            s2c[0] = n_off + 128;
            s2_2 = v_f32_ld_tnsr_b(s2c, s2_packed);
            s2c[0] = n_off + 192;
            s2_3 = v_f32_ld_tnsr_b(s2c, s2_packed);
        }

        for (int j = 0; j < g_cnt; j++)
        {
            g_tot[j][0] = 0.0f; g_tot[j][1] = 0.0f;
            g_tot[j][2] = 0.0f; g_tot[j][3] = 0.0f;
        }

        for (int sg = 0; sg < num_groups; sg++)
        {
            const int w_base = sg << 5;
            float64 wsc0 = 1.0f, wsc1 = 1.0f, wsc2 = 1.0f, wsc3 = 1.0f;
            if (per_group_wscale)
            {
                int5 s2c = {n_off, sg, e, 0, 0};
                wsc0 = v_f32_ld_tnsr_b(s2c, s2_packed);
                s2c[0] = n_off + 64;
                wsc1 = v_f32_ld_tnsr_b(s2c, s2_packed);
                s2c[0] = n_off + 128;
                wsc2 = v_f32_ld_tnsr_b(s2c, s2_packed);
                s2c[0] = n_off + 192;
                wsc3 = v_f32_ld_tnsr_b(s2c, s2_packed);
            }

            if (g_cnt == 1)
            {
                float256 acc0 = {0.0f, 0.0f, 0.0f, 0.0f}, acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 acc2 = {0.0f, 0.0f, 0.0f, 0.0f}, acc3 = {0.0f, 0.0f, 0.0f, 0.0f};

                unsigned int awa = act_slm[w_base][0];
                uchar256 pa0 = v_u8_ld_tnsr_b(wc0, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                uchar256 pa1 = v_u8_ld_tnsr_b(wc1, w2_w4_tiled, W_LD_SW, 0, 1, 0);

                unsigned int awb = act_slm[w_base + 1][0];
                wc0[1] += 2; wc1[1] += 2;
                uchar256 pb0 = v_u8_ld_tnsr_b(wc0, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                uchar256 pb1 = v_u8_ld_tnsr_b(wc1, w2_w4_tiled, W_LD_SW, 0, 1, 0);

                for (int w = w_base + 2; w < w_base + 32; w += 2)
                {
                    wc0[1] += 2; wc1[1] += 2;
                    const w4_f8_quad_t wa = w4_unpack_2x256(pa0, pa1, lut_f8, mask_0f, mask_80, shift_4);
                    pa0 = v_u8_ld_tnsr_b(wc0, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                    pa1 = v_u8_ld_tnsr_b(wc1, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                    acc0 = v_f8_mac_acc32_b(wa.w0, bits_to_f8(awa), acc0);
                    acc1 = v_f8_mac_acc32_b(wa.w1, bits_to_f8(awa >> 8), acc1);
                    acc2 = v_f8_mac_acc32_b(wa.w2, bits_to_f8(awa >> 16), acc2);
                    acc3 = v_f8_mac_acc32_b(wa.w3, bits_to_f8(awa >> 24), acc3);
                    awa = act_slm[w][0];

                    wc0[1] += 2; wc1[1] += 2;
                    const w4_f8_quad_t wb = w4_unpack_2x256(pb0, pb1, lut_f8, mask_0f, mask_80, shift_4);
                    pb0 = v_u8_ld_tnsr_b(wc0, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                    pb1 = v_u8_ld_tnsr_b(wc1, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                    acc0 = v_f8_mac_acc32_b(wb.w0, bits_to_f8(awb), acc0);
                    acc1 = v_f8_mac_acc32_b(wb.w1, bits_to_f8(awb >> 8), acc1);
                    acc2 = v_f8_mac_acc32_b(wb.w2, bits_to_f8(awb >> 16), acc2);
                    acc3 = v_f8_mac_acc32_b(wb.w3, bits_to_f8(awb >> 24), acc3);
                    awb = act_slm[w + 1][0];
                }
                {
                    const w4_f8_quad_t wa = w4_unpack_2x256(pa0, pa1, lut_f8, mask_0f, mask_80, shift_4);
                    acc0 = v_f8_mac_acc32_b(wa.w0, bits_to_f8(awa), acc0);
                    acc1 = v_f8_mac_acc32_b(wa.w1, bits_to_f8(awa >> 8), acc1);
                    acc2 = v_f8_mac_acc32_b(wa.w2, bits_to_f8(awa >> 16), acc2);
                    acc3 = v_f8_mac_acc32_b(wa.w3, bits_to_f8(awa >> 24), acc3);

                    const w4_f8_quad_t wb = w4_unpack_2x256(pb0, pb1, lut_f8, mask_0f, mask_80, shift_4);
                    acc0 = v_f8_mac_acc32_b(wb.w0, bits_to_f8(awb), acc0);
                    acc1 = v_f8_mac_acc32_b(wb.w1, bits_to_f8(awb >> 8), acc1);
                    acc2 = v_f8_mac_acc32_b(wb.w2, bits_to_f8(awb >> 16), acc2);
                    acc3 = v_f8_mac_acc32_b(wb.w3, bits_to_f8(awb >> 24), acc3);
                    wc0[1] += 2; wc1[1] += 2;
                }
                const float g_sc = sc_slm[sg][0];
                const float64 s0 = per_group_wscale ? (wsc0 * g_sc) : (float64)g_sc;
                const float64 s1 = per_group_wscale ? (wsc1 * g_sc) : (float64)g_sc;
                const float64 s2 = per_group_wscale ? (wsc2 * g_sc) : (float64)g_sc;
                const float64 s3 = per_group_wscale ? (wsc3 * g_sc) : (float64)g_sc;
                g_tot[0][0] = v_f32_mac_b((acc0.v1 + acc1.v1) + (acc2.v1 + acc3.v1), s0, g_tot[0][0]);
                g_tot[0][1] = v_f32_mac_b((acc0.v2 + acc1.v2) + (acc2.v2 + acc3.v2), s1, g_tot[0][1]);
                g_tot[0][2] = v_f32_mac_b((acc0.v3 + acc1.v3) + (acc2.v3 + acc3.v3), s2, g_tot[0][2]);
                g_tot[0][3] = v_f32_mac_b((acc0.v4 + acc1.v4) + (acc2.v4 + acc3.v4), s3, g_tot[0][3]);
            }
            else if (g_cnt == 2)
            {
                float256 a0a = {0.0f, 0.0f, 0.0f, 0.0f}, a0b = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 a1a = {0.0f, 0.0f, 0.0f, 0.0f}, a1b = {0.0f, 0.0f, 0.0f, 0.0f};

                unsigned int x0 = act_slm[w_base][0], x1 = act_slm[w_base][1];
                uchar256 p0 = v_u8_ld_tnsr_b(wc0, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                uchar256 p1 = v_u8_ld_tnsr_b(wc1, w2_w4_tiled, W_LD_SW, 0, 1, 0);

                for (int w = w_base; w < w_base + 31; w++)
                {
                    const minifloat b00 = bits_to_f8(x0), b01 = bits_to_f8(x1);
                    const minifloat b10 = bits_to_f8(x0 >> 8), b11 = bits_to_f8(x1 >> 8);
                    const minifloat b20 = bits_to_f8(x0 >> 16), b21 = bits_to_f8(x1 >> 16);
                    const minifloat b30 = bits_to_f8(x0 >> 24), b31 = bits_to_f8(x1 >> 24);
                    x0 = act_slm[w + 1][0];
                    x1 = act_slm[w + 1][1];
                    wc0[1] += 2; wc1[1] += 2;

                    const w4_f8_quad_t q = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    p0 = v_u8_ld_tnsr_b(wc0, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                    p1 = v_u8_ld_tnsr_b(wc1, w2_w4_tiled, W_LD_SW, 0, 1, 0);

                    a0a = v_f8_mac_acc32_b(q.w0, b00, a0a); a1a = v_f8_mac_acc32_b(q.w0, b01, a1a);
                    a0b = v_f8_mac_acc32_b(q.w1, b10, a0b); a1b = v_f8_mac_acc32_b(q.w1, b11, a1b);
                    a0a = v_f8_mac_acc32_b(q.w2, b20, a0a); a1a = v_f8_mac_acc32_b(q.w2, b21, a1a);
                    a0b = v_f8_mac_acc32_b(q.w3, b30, a0b); a1b = v_f8_mac_acc32_b(q.w3, b31, a1b);
                }
                {
                    const w4_f8_quad_t q = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    a0a = v_f8_mac_acc32_b(q.w0, bits_to_f8(x0), a0a); a1a = v_f8_mac_acc32_b(q.w0, bits_to_f8(x1), a1a);
                    a0b = v_f8_mac_acc32_b(q.w1, bits_to_f8(x0 >> 8), a0b); a1b = v_f8_mac_acc32_b(q.w1, bits_to_f8(x1 >> 8), a1b);
                    a0a = v_f8_mac_acc32_b(q.w2, bits_to_f8(x0 >> 16), a0a); a1a = v_f8_mac_acc32_b(q.w2, bits_to_f8(x1 >> 16), a1a);
                    a0b = v_f8_mac_acc32_b(q.w3, bits_to_f8(x0 >> 24), a0b); a1b = v_f8_mac_acc32_b(q.w3, bits_to_f8(x1 >> 24), a1b);
                    wc0[1] += 2; wc1[1] += 2;
                }
                const float sc0 = sc_slm[sg][0], sc1 = sc_slm[sg][1];
                if (per_group_wscale)
                {
                    g_tot[0][0] = v_f32_mac_b(a0a.v1 + a0b.v1, wsc0 * sc0, g_tot[0][0]);
                    g_tot[0][1] = v_f32_mac_b(a0a.v2 + a0b.v2, wsc1 * sc0, g_tot[0][1]);
                    g_tot[0][2] = v_f32_mac_b(a0a.v3 + a0b.v3, wsc2 * sc0, g_tot[0][2]);
                    g_tot[0][3] = v_f32_mac_b(a0a.v4 + a0b.v4, wsc3 * sc0, g_tot[0][3]);
                    g_tot[1][0] = v_f32_mac_b(a1a.v1 + a1b.v1, wsc0 * sc1, g_tot[1][0]);
                    g_tot[1][1] = v_f32_mac_b(a1a.v2 + a1b.v2, wsc1 * sc1, g_tot[1][1]);
                    g_tot[1][2] = v_f32_mac_b(a1a.v3 + a1b.v3, wsc2 * sc1, g_tot[1][2]);
                    g_tot[1][3] = v_f32_mac_b(a1a.v4 + a1b.v4, wsc3 * sc1, g_tot[1][3]);
                }
                else
                {
                    g_tot[0][0] = v_f32_mac_b(a0a.v1 + a0b.v1, sc0, g_tot[0][0]);
                    g_tot[0][1] = v_f32_mac_b(a0a.v2 + a0b.v2, sc0, g_tot[0][1]);
                    g_tot[0][2] = v_f32_mac_b(a0a.v3 + a0b.v3, sc0, g_tot[0][2]);
                    g_tot[0][3] = v_f32_mac_b(a0a.v4 + a0b.v4, sc0, g_tot[0][3]);
                    g_tot[1][0] = v_f32_mac_b(a1a.v1 + a1b.v1, sc1, g_tot[1][0]);
                    g_tot[1][1] = v_f32_mac_b(a1a.v2 + a1b.v2, sc1, g_tot[1][1]);
                    g_tot[1][2] = v_f32_mac_b(a1a.v3 + a1b.v3, sc1, g_tot[1][2]);
                    g_tot[1][3] = v_f32_mac_b(a1a.v4 + a1b.v4, sc1, g_tot[1][3]);
                }
            }
            else if (g_cnt == 3)
            {
                float256 a0 = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 a1 = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 a2 = {0.0f, 0.0f, 0.0f, 0.0f};

                unsigned int x0 = act_slm[w_base][0], x1 = act_slm[w_base][1], x2 = act_slm[w_base][2];
                uchar256 p0 = v_u8_ld_tnsr_b(wc0, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                uchar256 p1 = v_u8_ld_tnsr_b(wc1, w2_w4_tiled, W_LD_SW, 0, 1, 0);

                for (int w = w_base; w < w_base + 31; w++)
                {
                    const minifloat b00 = bits_to_f8(x0), b01 = bits_to_f8(x1), b02 = bits_to_f8(x2);
                    const minifloat b10 = bits_to_f8(x0 >> 8), b11 = bits_to_f8(x1 >> 8), b12 = bits_to_f8(x2 >> 8);
                    const minifloat b20 = bits_to_f8(x0 >> 16), b21 = bits_to_f8(x1 >> 16), b22 = bits_to_f8(x2 >> 16);
                    const minifloat b30 = bits_to_f8(x0 >> 24), b31 = bits_to_f8(x1 >> 24), b32 = bits_to_f8(x2 >> 24);
                    x0 = act_slm[w + 1][0]; x1 = act_slm[w + 1][1]; x2 = act_slm[w + 1][2];
                    wc0[1] += 2; wc1[1] += 2;

                    const w4_f8_quad_t q = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    p0 = v_u8_ld_tnsr_b(wc0, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                    p1 = v_u8_ld_tnsr_b(wc1, w2_w4_tiled, W_LD_SW, 0, 1, 0);

                    a0 = v_f8_mac_acc32_b(q.w0, b00, a0); a1 = v_f8_mac_acc32_b(q.w0, b01, a1); a2 = v_f8_mac_acc32_b(q.w0, b02, a2);
                    a0 = v_f8_mac_acc32_b(q.w1, b10, a0); a1 = v_f8_mac_acc32_b(q.w1, b11, a1); a2 = v_f8_mac_acc32_b(q.w1, b12, a2);
                    a0 = v_f8_mac_acc32_b(q.w2, b20, a0); a1 = v_f8_mac_acc32_b(q.w2, b21, a1); a2 = v_f8_mac_acc32_b(q.w2, b22, a2);
                    a0 = v_f8_mac_acc32_b(q.w3, b30, a0); a1 = v_f8_mac_acc32_b(q.w3, b31, a1); a2 = v_f8_mac_acc32_b(q.w3, b32, a2);
                }
                {
                    const w4_f8_quad_t q = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    a0 = v_f8_mac_acc32_b(q.w0, bits_to_f8(x0), a0); a1 = v_f8_mac_acc32_b(q.w0, bits_to_f8(x1), a1); a2 = v_f8_mac_acc32_b(q.w0, bits_to_f8(x2), a2);
                    a0 = v_f8_mac_acc32_b(q.w1, bits_to_f8(x0 >> 8), a0); a1 = v_f8_mac_acc32_b(q.w1, bits_to_f8(x1 >> 8), a1); a2 = v_f8_mac_acc32_b(q.w1, bits_to_f8(x2 >> 8), a2);
                    a0 = v_f8_mac_acc32_b(q.w2, bits_to_f8(x0 >> 16), a0); a1 = v_f8_mac_acc32_b(q.w2, bits_to_f8(x1 >> 16), a1); a2 = v_f8_mac_acc32_b(q.w2, bits_to_f8(x2 >> 16), a2);
                    a0 = v_f8_mac_acc32_b(q.w3, bits_to_f8(x0 >> 24), a0); a1 = v_f8_mac_acc32_b(q.w3, bits_to_f8(x1 >> 24), a1); a2 = v_f8_mac_acc32_b(q.w3, bits_to_f8(x2 >> 24), a2);
                    wc0[1] += 2; wc1[1] += 2;
                }
                const float sc0 = sc_slm[sg][0], sc1 = sc_slm[sg][1], sc2 = sc_slm[sg][2];
                if (per_group_wscale)
                {
                    g_tot[0][0] = v_f32_mac_b(a0.v1, wsc0 * sc0, g_tot[0][0]); g_tot[0][1] = v_f32_mac_b(a0.v2, wsc1 * sc0, g_tot[0][1]);
                    g_tot[0][2] = v_f32_mac_b(a0.v3, wsc2 * sc0, g_tot[0][2]); g_tot[0][3] = v_f32_mac_b(a0.v4, wsc3 * sc0, g_tot[0][3]);
                    g_tot[1][0] = v_f32_mac_b(a1.v1, wsc0 * sc1, g_tot[1][0]); g_tot[1][1] = v_f32_mac_b(a1.v2, wsc1 * sc1, g_tot[1][1]);
                    g_tot[1][2] = v_f32_mac_b(a1.v3, wsc2 * sc1, g_tot[1][2]); g_tot[1][3] = v_f32_mac_b(a1.v4, wsc3 * sc1, g_tot[1][3]);
                    g_tot[2][0] = v_f32_mac_b(a2.v1, wsc0 * sc2, g_tot[2][0]); g_tot[2][1] = v_f32_mac_b(a2.v2, wsc1 * sc2, g_tot[2][1]);
                    g_tot[2][2] = v_f32_mac_b(a2.v3, wsc2 * sc2, g_tot[2][2]); g_tot[2][3] = v_f32_mac_b(a2.v4, wsc3 * sc2, g_tot[2][3]);
                }
                else
                {
                    g_tot[0][0] = v_f32_mac_b(a0.v1, sc0, g_tot[0][0]); g_tot[0][1] = v_f32_mac_b(a0.v2, sc0, g_tot[0][1]);
                    g_tot[0][2] = v_f32_mac_b(a0.v3, sc0, g_tot[0][2]); g_tot[0][3] = v_f32_mac_b(a0.v4, sc0, g_tot[0][3]);
                    g_tot[1][0] = v_f32_mac_b(a1.v1, sc1, g_tot[1][0]); g_tot[1][1] = v_f32_mac_b(a1.v2, sc1, g_tot[1][1]);
                    g_tot[1][2] = v_f32_mac_b(a1.v3, sc1, g_tot[1][2]); g_tot[1][3] = v_f32_mac_b(a1.v4, sc1, g_tot[1][3]);
                    g_tot[2][0] = v_f32_mac_b(a2.v1, sc2, g_tot[2][0]); g_tot[2][1] = v_f32_mac_b(a2.v2, sc2, g_tot[2][1]);
                    g_tot[2][2] = v_f32_mac_b(a2.v3, sc2, g_tot[2][2]); g_tot[2][3] = v_f32_mac_b(a2.v4, sc2, g_tot[2][3]);
                }
            }
            else
            {
                float256 a0 = {0.0f, 0.0f, 0.0f, 0.0f}, a1 = {0.0f, 0.0f, 0.0f, 0.0f};
                float256 a2 = {0.0f, 0.0f, 0.0f, 0.0f}, a3 = {0.0f, 0.0f, 0.0f, 0.0f};

                unsigned int x0 = act_slm[w_base][0], x1 = act_slm[w_base][1];
                unsigned int x2 = act_slm[w_base][2], x3 = act_slm[w_base][3];
                uchar256 p0 = v_u8_ld_tnsr_b(wc0, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                uchar256 p1 = v_u8_ld_tnsr_b(wc1, w2_w4_tiled, W_LD_SW, 0, 1, 0);

                for (int w = w_base; w < w_base + 31; w++)
                {
                    const minifloat b00 = bits_to_f8(x0), b01 = bits_to_f8(x1), b02 = bits_to_f8(x2), b03 = bits_to_f8(x3);
                    const minifloat b10 = bits_to_f8(x0 >> 8), b11 = bits_to_f8(x1 >> 8), b12 = bits_to_f8(x2 >> 8), b13 = bits_to_f8(x3 >> 8);
                    const minifloat b20 = bits_to_f8(x0 >> 16), b21 = bits_to_f8(x1 >> 16), b22 = bits_to_f8(x2 >> 16), b23 = bits_to_f8(x3 >> 16);
                    const minifloat b30 = bits_to_f8(x0 >> 24), b31 = bits_to_f8(x1 >> 24), b32 = bits_to_f8(x2 >> 24), b33 = bits_to_f8(x3 >> 24);
                    x0 = act_slm[w + 1][0]; x1 = act_slm[w + 1][1]; x2 = act_slm[w + 1][2]; x3 = act_slm[w + 1][3];
                    wc0[1] += 2; wc1[1] += 2;

                    const w4_f8_quad_t q = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    p0 = v_u8_ld_tnsr_b(wc0, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                    p1 = v_u8_ld_tnsr_b(wc1, w2_w4_tiled, W_LD_SW, 0, 1, 0);

                    a0 = v_f8_mac_acc32_b(q.w0, b00, a0); a1 = v_f8_mac_acc32_b(q.w0, b01, a1);
                    a2 = v_f8_mac_acc32_b(q.w0, b02, a2); a3 = v_f8_mac_acc32_b(q.w0, b03, a3);

                    a0 = v_f8_mac_acc32_b(q.w1, b10, a0); a1 = v_f8_mac_acc32_b(q.w1, b11, a1);
                    a2 = v_f8_mac_acc32_b(q.w1, b12, a2); a3 = v_f8_mac_acc32_b(q.w1, b13, a3);

                    a0 = v_f8_mac_acc32_b(q.w2, b20, a0); a1 = v_f8_mac_acc32_b(q.w2, b21, a1);
                    a2 = v_f8_mac_acc32_b(q.w2, b22, a2); a3 = v_f8_mac_acc32_b(q.w2, b23, a3);

                    a0 = v_f8_mac_acc32_b(q.w3, b30, a0); a1 = v_f8_mac_acc32_b(q.w3, b31, a1);
                    a2 = v_f8_mac_acc32_b(q.w3, b32, a2); a3 = v_f8_mac_acc32_b(q.w3, b33, a3);
                }
                {
                    const w4_f8_quad_t q = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                    a0 = v_f8_mac_acc32_b(q.w0, bits_to_f8(x0), a0); a1 = v_f8_mac_acc32_b(q.w0, bits_to_f8(x1), a1);
                    a2 = v_f8_mac_acc32_b(q.w0, bits_to_f8(x2), a2); a3 = v_f8_mac_acc32_b(q.w0, bits_to_f8(x3), a3);
                    a0 = v_f8_mac_acc32_b(q.w1, bits_to_f8(x0 >> 8), a0); a1 = v_f8_mac_acc32_b(q.w1, bits_to_f8(x1 >> 8), a1);
                    a2 = v_f8_mac_acc32_b(q.w1, bits_to_f8(x2 >> 8), a2); a3 = v_f8_mac_acc32_b(q.w1, bits_to_f8(x3 >> 8), a3);
                    a0 = v_f8_mac_acc32_b(q.w2, bits_to_f8(x0 >> 16), a0); a1 = v_f8_mac_acc32_b(q.w2, bits_to_f8(x1 >> 16), a1);
                    a2 = v_f8_mac_acc32_b(q.w2, bits_to_f8(x2 >> 16), a2); a3 = v_f8_mac_acc32_b(q.w2, bits_to_f8(x3 >> 16), a3);
                    a0 = v_f8_mac_acc32_b(q.w3, bits_to_f8(x0 >> 24), a0); a1 = v_f8_mac_acc32_b(q.w3, bits_to_f8(x1 >> 24), a1);
                    a2 = v_f8_mac_acc32_b(q.w3, bits_to_f8(x2 >> 24), a2); a3 = v_f8_mac_acc32_b(q.w3, bits_to_f8(x3 >> 24), a3);
                    wc0[1] += 2; wc1[1] += 2;
                }
                const float sc0 = sc_slm[sg][0], sc1 = sc_slm[sg][1], sc2 = sc_slm[sg][2], sc3 = sc_slm[sg][3];
                if (per_group_wscale)
                {
                    g_tot[0][0] = v_f32_mac_b(a0.v1, wsc0 * sc0, g_tot[0][0]); g_tot[0][1] = v_f32_mac_b(a0.v2, wsc1 * sc0, g_tot[0][1]);
                    g_tot[0][2] = v_f32_mac_b(a0.v3, wsc2 * sc0, g_tot[0][2]); g_tot[0][3] = v_f32_mac_b(a0.v4, wsc3 * sc0, g_tot[0][3]);
                    g_tot[1][0] = v_f32_mac_b(a1.v1, wsc0 * sc1, g_tot[1][0]); g_tot[1][1] = v_f32_mac_b(a1.v2, wsc1 * sc1, g_tot[1][1]);
                    g_tot[1][2] = v_f32_mac_b(a1.v3, wsc2 * sc1, g_tot[1][2]); g_tot[1][3] = v_f32_mac_b(a1.v4, wsc3 * sc1, g_tot[1][3]);
                    g_tot[2][0] = v_f32_mac_b(a2.v1, wsc0 * sc2, g_tot[2][0]); g_tot[2][1] = v_f32_mac_b(a2.v2, wsc1 * sc2, g_tot[2][1]);
                    g_tot[2][2] = v_f32_mac_b(a2.v3, wsc2 * sc2, g_tot[2][2]); g_tot[2][3] = v_f32_mac_b(a2.v4, wsc3 * sc2, g_tot[2][3]);
                    g_tot[3][0] = v_f32_mac_b(a3.v1, wsc0 * sc3, g_tot[3][0]); g_tot[3][1] = v_f32_mac_b(a3.v2, wsc1 * sc3, g_tot[3][1]);
                    g_tot[3][2] = v_f32_mac_b(a3.v3, wsc2 * sc3, g_tot[3][2]); g_tot[3][3] = v_f32_mac_b(a3.v4, wsc3 * sc3, g_tot[3][3]);
                }
                else
                {
                    g_tot[0][0] = v_f32_mac_b(a0.v1, sc0, g_tot[0][0]); g_tot[0][1] = v_f32_mac_b(a0.v2, sc0, g_tot[0][1]);
                    g_tot[0][2] = v_f32_mac_b(a0.v3, sc0, g_tot[0][2]); g_tot[0][3] = v_f32_mac_b(a0.v4, sc0, g_tot[0][3]);
                    g_tot[1][0] = v_f32_mac_b(a1.v1, sc1, g_tot[1][0]); g_tot[1][1] = v_f32_mac_b(a1.v2, sc1, g_tot[1][1]);
                    g_tot[1][2] = v_f32_mac_b(a1.v3, sc1, g_tot[1][2]); g_tot[1][3] = v_f32_mac_b(a1.v4, sc1, g_tot[1][3]);
                    g_tot[2][0] = v_f32_mac_b(a2.v1, sc2, g_tot[2][0]); g_tot[2][1] = v_f32_mac_b(a2.v2, sc2, g_tot[2][1]);
                    g_tot[2][2] = v_f32_mac_b(a2.v3, sc2, g_tot[2][2]); g_tot[2][3] = v_f32_mac_b(a2.v4, sc2, g_tot[2][3]);
                    g_tot[3][0] = v_f32_mac_b(a3.v1, sc3, g_tot[3][0]); g_tot[3][1] = v_f32_mac_b(a3.v2, sc3, g_tot[3][1]);
                    g_tot[3][2] = v_f32_mac_b(a3.v3, sc3, g_tot[3][2]); g_tot[3][3] = v_f32_mac_b(a3.v4, sc3, g_tot[3][3]);
                }
            }
        }

        #pragma clang loop unroll(disable)
        for (int j = 0; j < g_cnt; j++)
        {
            const float64_pair_t p_lo = {per_group_wscale ? g_tot[j][0] : (g_tot[j][0] * s2_0),
                                         per_group_wscale ? g_tot[j][1] : (g_tot[j][1] * s2_1)};
            const float64_pair_t p_hi = {per_group_wscale ? g_tot[j][2] : (g_tot[j][2] * s2_2),
                                         per_group_wscale ? g_tot[j][3] : (g_tot[j][3] * s2_3)};
            int5 oc = {0, g_rs[j] * nBlks + blk, 0, 0, 0};
            v_bf16_st_tnsr(oc, out_bf16, v_convert_f32_to_bf16_all_b(p_lo));
            oc[0] = 128;
            v_bf16_st_tnsr(oc, out_bf16, v_convert_f32_to_bf16_all_b(p_hi));
        }

        blk++;
        if (blk == nBlks)
        {
            blk = 0;
            g++;
        }
    }
}
