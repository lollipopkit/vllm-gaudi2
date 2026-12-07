// SPDX-License-Identifier: Apache-2.0
// 24-Core W4 -> BF16 Unpack for Qwen4 MoE w13 Weights on Gaudi2 TPC.
//
// Unpacks packed W4A8 w13 weights directly into native non-transposed MME BF16 layout:
//   w13_bf16[e, k, 0, i] = bf16(lut[nib_gate(e, i, k)] * s_gate(e, kg, i))
//   w13_bf16[e, k, 1, i] = bf16(lut[nib_up(e, i, k)]   * s_up(e, kg, i))
// PyTorch [E, H, 2, I] is bit-identical to [E, H, 2*I] (gate in [..., :I], up in [..., I:]),
// so MME computes torch.bmm(x_t, w13_t) directly with zero transpose and 100% contiguous
// 256-byte vector loads & stores (zero VLM, zero SFU LUTs, zero VRF spills).
//
// Supports both per-channel (nWGroups == 1) and group-128 (nWGroups == H/128) weight scales,
// and both symmetric INT4 and OCP FP4 E2M1 via the 16-entry FP8 E4M3 codebook (lut0..lut3).
//
// Tensors (TPC dim order, dim0 fastest):
//   w13_w4_tiled [256, H/2, nBlks, E] u8    (PyTorch [E, nBlks, H/2, 256]; lo=k_even, hi=k_odd)
//   s13_packed   [2*I, nWGroups, E]   f32   (PyTorch [E, nWGroups, 2*I])
//   w13_bf16     [I, 2, H, E]         bf16  (PyTorch [E, H, 2, I], viewed as [E, H, 2*I])
//
// Index space: [nBlks, E] (2D; fully disjoint output access patterns across all 24 cores).

#include "qwen4_moe_w4a8_common.h"

static inline void unpack_scale_store_w13_row(minifloat256 w_f8, minifloat f8_one,
                                              float64 sge, float64 sgo, float64 sue, float64 suo,
                                              int i_off, int k_row, int e, tensor w13_bf16)
{
    const float256 zero256 = {0.0f, 0.0f, 0.0f, 0.0f};
    const float256 d = v_f8_mac_acc32_b(w_f8, f8_one, zero256);
    const float64_pair_t g = {d.v1 * sge, d.v2 * sgo};
    const float64_pair_t u = {d.v3 * sue, d.v4 * suo};
    int5 oc_g = {i_off, 0, k_row, e, 0};
    int5 oc_u = {i_off, 1, k_row, e, 0};
    v_bf16_st_tnsr(oc_g, w13_bf16, v_convert_f32_to_bf16_all_b(g));
    v_bf16_st_tnsr(oc_u, w13_bf16, v_convert_f32_to_bf16_all_b(u));
}

void main(tensor w13_w4_tiled, tensor s13_packed, tensor w13_bf16,
          int lut0, int lut1, int lut2, int lut3)
{
    const int H_half = get_dim_size(w13_w4_tiled, 1);
    const int nWGroups = get_dim_size(s13_packed, 1);
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    const uint64 lid = read_lane_id_4b_b();
    const uchar256 lut_f8 = build_lut16_u8(lut0, lut1, lut2, lut3, lid);
    const uchar256 mask_0f = (uchar256)0x0Fu;
    const uchar256 mask_80 = (uchar256)0x80u;
    const char256 shift_4 = (char256)4;
    const minifloat f8_one = bits_to_f8(0x38u);  // exact +1.0 in f8_143

    const int kp_per_grp = (nWGroups > 1) ? 64 : H_half;

    for (int e = is_start[1]; e < is_end[1]; e++)
    {
        for (int blk = is_start[0]; blk < is_end[0]; blk++)
        {
            const int s_off = blk << 8;
            const int i_off = blk << 7;
            int5 wc0 = {0, 0, blk, e, 0};
            int5 wc1 = {0, 1, blk, e, 0};

            for (int kg = 0; kg < nWGroups; kg++)
            {
                const int kp_start = kg * kp_per_grp;
                const int kp_end = kp_start + kp_per_grp;

                int5 s13c = {s_off, kg, e, 0, 0};
                const float64 sge = v_f32_ld_tnsr_b(s13c, s13_packed);
                s13c[0] = s_off + 64;
                const float64 sgo = v_f32_ld_tnsr_b(s13c, s13_packed);
                s13c[0] = s_off + 128;
                const float64 sue = v_f32_ld_tnsr_b(s13c, s13_packed);
                s13c[0] = s_off + 192;
                const float64 suo = v_f32_ld_tnsr_b(s13c, s13_packed);

                const int kp_even_end = kp_start + ((kp_end - kp_start) & ~1);
                if (kp_start < kp_even_end)
                {
                    wc0[1] = kp_start;
                    wc1[1] = kp_start + 1;
                    uchar256 p0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                    uchar256 p1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);

                    for (int kp = kp_start; kp < kp_even_end - 2; kp += 2)
                    {
                        wc0[1] = kp + 2;
                        wc1[1] = kp + 3;
                        const w4_f8_quad_t q = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                        p0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                        p1 = v_u8_ld_tnsr_b(wc1, w13_w4_tiled, W_LD_SW, 0, 1, 0);

                        const int k0 = kp << 1;
                        unpack_scale_store_w13_row(q.w0, f8_one, sge, sgo, sue, suo, i_off, k0 + 0, e, w13_bf16);
                        unpack_scale_store_w13_row(q.w1, f8_one, sge, sgo, sue, suo, i_off, k0 + 1, e, w13_bf16);
                        unpack_scale_store_w13_row(q.w2, f8_one, sge, sgo, sue, suo, i_off, k0 + 2, e, w13_bf16);
                        unpack_scale_store_w13_row(q.w3, f8_one, sge, sgo, sue, suo, i_off, k0 + 3, e, w13_bf16);
                    }
                    {
                        const w4_f8_quad_t q = w4_unpack_2x256(p0, p1, lut_f8, mask_0f, mask_80, shift_4);
                        const int k0 = (kp_even_end - 2) << 1;
                        unpack_scale_store_w13_row(q.w0, f8_one, sge, sgo, sue, suo, i_off, k0 + 0, e, w13_bf16);
                        unpack_scale_store_w13_row(q.w1, f8_one, sge, sgo, sue, suo, i_off, k0 + 1, e, w13_bf16);
                        unpack_scale_store_w13_row(q.w2, f8_one, sge, sgo, sue, suo, i_off, k0 + 2, e, w13_bf16);
                        unpack_scale_store_w13_row(q.w3, f8_one, sge, sgo, sue, suo, i_off, k0 + 3, e, w13_bf16);
                    }
                }
                if (kp_even_end < kp_end)
                {
                    wc0[1] = kp_even_end;
                    const uchar256 p0 = v_u8_ld_tnsr_b(wc0, w13_w4_tiled, W_LD_SW, 0, 1, 0);
                    const uchar256 i0 = v_u8_or_b(v_u8_and_b(p0, mask_0f), mask_80);
                    const uchar256 i1 = v_u8_or_b(v_u8_shr_b(p0, shift_4), mask_80);
                    const minifloat256 w0 = u8_to_f8_vec(v_u8_shuffle_b(lut_f8, i0, 0, lut_f8, 1, 0));
                    const minifloat256 w1 = u8_to_f8_vec(v_u8_shuffle_b(lut_f8, i1, 0, lut_f8, 1, 0));
                    const int k0 = kp_even_end << 1;
                    unpack_scale_store_w13_row(w0, f8_one, sge, sgo, sue, suo, i_off, k0 + 0, e, w13_bf16);
                    unpack_scale_store_w13_row(w1, f8_one, sge, sgo, sue, suo, i_off, k0 + 1, e, w13_bf16);
                }
            }
        }
    }
}
