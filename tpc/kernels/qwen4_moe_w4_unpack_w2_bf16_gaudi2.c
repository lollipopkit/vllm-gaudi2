// SPDX-License-Identifier: Apache-2.0
// 24-Core W4 -> BF16 Unpack for Qwen4 MoE w2 Weights on Gaudi2 TPC.
//
// Unpacks packed W4A8 w2 weights (with compact [even0..63, odd0..63] per 128-group column order)
// directly into native non-transposed MME BF16 layout with standard ascending 0..I-1 row order:
//   w2_bf16[e, i, h] = bf16(lut[nib_w2(e, h, i)] * s2(e, sg, h))
// so MME computes torch.bmm(act_s, w2_t) directly with zero transpose and 100% contiguous
// 256-byte vector loads & stores (zero VLM, zero SFU LUTs, zero VRF spills).
//
// Supports both per-channel (nWGroups == 1) and group-128 (nWGroups == I/128) weight scales,
// and both symmetric INT4 and OCP FP4 E2M1 via the 16-entry FP8 E4M3 codebook (lut0..lut3).
//
// Tensors (TPC dim order, dim0 fastest):
//   w2_w4_tiled [256, I/2, nBlks, E] u8    (PyTorch [E, nBlks, I/2, 256])
//   s2_packed   [H, nWGroups, E]     f32   (PyTorch [E, nWGroups, H])
//   w2_bf16     [H, I, E]            bf16  (PyTorch [E, I, H])
//
// Index space: [nBlks, E] (2D; fully disjoint output access patterns across all 24 cores).

#include "qwen4_moe_w4a8_common.h"

static inline void unpack_scale_store_w2_row(minifloat256 w_f8, minifloat f8_one,
                                             float64 s0, float64 s1, float64 s2, float64 s3,
                                             int h_lo_off, int i_row, int e, tensor w2_bf16)
{
    const float256 zero256 = {0.0f, 0.0f, 0.0f, 0.0f};
    const float256 d = v_f8_mac_acc32_b(w_f8, f8_one, zero256);
    const float64_pair_t p_lo = {d.v1 * s0, d.v2 * s1};
    const float64_pair_t p_hi = {d.v3 * s2, d.v4 * s3};
    int5 oc_lo = {h_lo_off, i_row, e, 0, 0};
    int5 oc_hi = {h_lo_off + 128, i_row, e, 0, 0};
    v_bf16_st_tnsr(oc_lo, w2_bf16, v_convert_f32_to_bf16_all_b(p_lo));
    v_bf16_st_tnsr(oc_hi, w2_bf16, v_convert_f32_to_bf16_all_b(p_hi));
}

void main(tensor w2_w4_tiled, tensor s2_packed, tensor w2_bf16,
          int lut0, int lut1, int lut2, int lut3)
{
    const int I_half = get_dim_size(w2_w4_tiled, 1);
    const int nGroups = I_half >> 6;  // I / 128 (I % 128 == 0 guaranteed by glue)
    const int nWGroups = get_dim_size(s2_packed, 1);
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    const uint64 lid = read_lane_id_4b_b();
    const uchar256 lut_f8 = build_lut16_u8(lut0, lut1, lut2, lut3, lid);
    const uchar256 mask_0f = (uchar256)0x0Fu;
    const uchar256 mask_80 = (uchar256)0x80u;
    const char256 shift_4 = (char256)4;
    const minifloat f8_one = bits_to_f8(0x38u);  // exact +1.0 in f8_143

    for (int e = is_start[1]; e < is_end[1]; e++)
    {
        for (int blk = is_start[0]; blk < is_end[0]; blk++)
        {
            const int h_lo_off = blk << 8;

            float64 s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
            if (nWGroups == 1)
            {
                int5 s2c = {h_lo_off, 0, e, 0, 0};
                s0 = v_f32_ld_tnsr_b(s2c, s2_packed);
                s2c[0] = h_lo_off + 64;
                s1 = v_f32_ld_tnsr_b(s2c, s2_packed);
                s2c[0] = h_lo_off + 128;
                s2 = v_f32_ld_tnsr_b(s2c, s2_packed);
                s2c[0] = h_lo_off + 192;
                s3 = v_f32_ld_tnsr_b(s2c, s2_packed);
            }

            int5 wc_e = {0, 0, blk, e, 0};
            int5 wc_o = {0, 0, blk, e, 0};

            for (int g = 0; g < nGroups; g++)
            {
                if (nWGroups > 1)
                {
                    int5 s2c = {h_lo_off, g, e, 0, 0};
                    s0 = v_f32_ld_tnsr_b(s2c, s2_packed);
                    s2c[0] = h_lo_off + 64;
                    s1 = v_f32_ld_tnsr_b(s2c, s2_packed);
                    s2c[0] = h_lo_off + 128;
                    s2 = v_f32_ld_tnsr_b(s2c, s2_packed);
                    s2c[0] = h_lo_off + 192;
                    s3 = v_f32_ld_tnsr_b(s2c, s2_packed);
                }

                // Within each 128-element group g:
                //   pack_kp_e = g * 64 + qp      -> lo nibble = g*128 + 4*qp + 0, hi nibble = g*128 + 4*qp + 2
                //   pack_kp_o = g * 64 + 32 + qp -> lo nibble = g*128 + 4*qp + 1, hi nibble = g*128 + 4*qp + 3
                // Pairing pack_kp_e & pack_kp_o emits 4 consecutive ascending rows (4*qp + 0..3) per step.
                const int kp_base = g << 6;
                const int i_grp_base = g << 7;
                wc_e[1] = kp_base;
                wc_o[1] = kp_base + 32;
                uchar256 pe = v_u8_ld_tnsr_b(wc_e, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                uchar256 po = v_u8_ld_tnsr_b(wc_o, w2_w4_tiled, W_LD_SW, 0, 1, 0);

                for (int qp = 0; qp < 31; qp++)
                {
                    wc_e[1] = kp_base + qp + 1;
                    wc_o[1] = kp_base + 32 + qp + 1;
                    const w4_f8_quad_t q = w4_unpack_2x256(pe, po, lut_f8, mask_0f, mask_80, shift_4);
                    pe = v_u8_ld_tnsr_b(wc_e, w2_w4_tiled, W_LD_SW, 0, 1, 0);
                    po = v_u8_ld_tnsr_b(wc_o, w2_w4_tiled, W_LD_SW, 0, 1, 0);

                    const int i_base = i_grp_base + (qp << 2);
                    unpack_scale_store_w2_row(q.w0, f8_one, s0, s1, s2, s3, h_lo_off, i_base + 0, e, w2_bf16);
                    unpack_scale_store_w2_row(q.w2, f8_one, s0, s1, s2, s3, h_lo_off, i_base + 1, e, w2_bf16);
                    unpack_scale_store_w2_row(q.w1, f8_one, s0, s1, s2, s3, h_lo_off, i_base + 2, e, w2_bf16);
                    unpack_scale_store_w2_row(q.w3, f8_one, s0, s1, s2, s3, h_lo_off, i_base + 3, e, w2_bf16);
                }
                {
                    const w4_f8_quad_t q = w4_unpack_2x256(pe, po, lut_f8, mask_0f, mask_80, shift_4);
                    const int i_base = i_grp_base + 124;
                    unpack_scale_store_w2_row(q.w0, f8_one, s0, s1, s2, s3, h_lo_off, i_base + 0, e, w2_bf16);
                    unpack_scale_store_w2_row(q.w2, f8_one, s0, s1, s2, s3, h_lo_off, i_base + 1, e, w2_bf16);
                    unpack_scale_store_w2_row(q.w1, f8_one, s0, s1, s2, s3, h_lo_off, i_base + 2, e, w2_bf16);
                    unpack_scale_store_w2_row(q.w3, f8_one, s0, s1, s2, s3, h_lo_off, i_base + 3, e, w2_bf16);
                }
            }
        }
    }
}
