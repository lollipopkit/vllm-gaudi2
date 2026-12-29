// SPDX-License-Identifier: Apache-2.0
// Fused LFM3 QKV split + Q/K RMSNorm(128) + Full/Partial NeoX RoPE on Gaudi2 TPC.
//
// Replaces ~15 split/view/RMSNorm/cos-sin gather/NeoX RoPE ops in Lfm3Attention.forward
// with a single 24-core zero-VLM, zero-LUT, zero-VRF-spill pass.
//
// Layout of qkv (PyTorch [N, (H + 2*H_kv) * 128], TPC [W, N]):
//   - Q heads: [0 .. H*128 - 1]
//   - K heads: [H*128 .. (H + H_kv)*128 - 1]
//   - V heads: [(H + H_kv)*128 .. (H + 2*H_kv)*128 - 1]
//
// Tensors (TPC dim order, dim0 fastest):
//   qkv           [(H + 2*H_kv)*128, N] bf16
//   q_norm_w      [128]                 bf16
//   k_norm_w      [128]                 bf16
//   positions     [N]                   i32
//   cos_sin_cache [128, max_pos]        bf16  ([0..63]=cos, [64..127]=sin; partial RoPE sets tail cos=1, sin=0)
//   q_out         [H*128, N]            bf16
//   k_out         [H_kv*128, N]         bf16
//   v_out         [H_kv*128, N]         bf16
//
// Index space: [H + H_kv, N] (2D).

#include "inkling2_bf16_common.h"

void main(tensor qkv, tensor q_norm_w, tensor k_norm_w, tensor positions, tensor cos_sin_cache,
          tensor q_out, tensor k_out, tensor v_out, float eps)
{
    const int num_heads = get_dim_size(q_out, 0) >> 7;
    const int num_kv_heads = get_dim_size(k_out, 0) >> 7;
    const int k_base = num_heads << 7;
    const int v_base = (num_heads + num_kv_heads) << 7;
    const int max_pos = get_dim_size(cos_sin_cache, 1);

    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    const uint64 lid = read_lane_id_4b_b();
    const tpc_xor_masks_t xmasks = make_xor_masks_nolut(lid);

    // Preload standard RMSNorm weights (head_dim = 128 = 2 x 64-lane vectors).
    int5 wc0 = {0, 0, 0, 0, 0};
    int5 wc1 = {64, 0, 0, 0, 0};
    const float64 qw0 = ld_bf16_as_f32(wc0, q_norm_w);
    const float64 qw1 = ld_bf16_as_f32(wc1, q_norm_w);
    const float64 kw0 = ld_bf16_as_f32(wc0, k_norm_w);
    const float64 kw1 = ld_bf16_as_f32(wc1, k_norm_w);

    for (int t = is_start[1]; t < is_end[1]; t++)
    {
        int5 pc = {t, 0, 0, 0, 0};
        int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, positions));
        if (pos < 0)
            pos = 0;
        if (pos >= max_pos)
            pos = max_pos - 1;

        int5 cc0 = {0, pos, 0, 0, 0};
        int5 cc1 = {64, pos, 0, 0, 0};
        const float64 cos_v = ld_bf16_as_f32(cc0, cos_sin_cache);
        const float64 sin_v = ld_bf16_as_f32(cc1, cos_sin_cache);

        for (int item = is_start[0]; item < is_end[0]; item++)
        {
            const int is_q = (item < num_heads);
            const int h = is_q ? item : (item - num_heads);
            const int src_col = is_q ? (h << 7) : (k_base + (h << 7));
            const int dst_col = h << 7;

            if (!is_q)
            {
                // Direct 128-BF16 V pass-through (1 vector load + 1 vector store).
                int5 v_in = {v_base + (h << 7), t, 0, 0, 0};
                int5 v_dst = {dst_col, t, 0, 0, 0};
                v_bf16_st_tnsr(v_dst, v_out, v_bf16_ld_tnsr_b(v_in, qkv));
            }

            // 1. Load 128 elements of Q or K in natural order: [0..63] and [64..127].
            int5 in0 = {src_col, t, 0, 0, 0};
            int5 in1 = {src_col + 64, t, 0, 0, 0};
            const float64 x0 = ld_bf16_as_f32(in0, qkv);
            const float64 x1 = ld_bf16_as_f32(in1, qkv);

            // 2. RMSNorm(128) in FP32 with BF16 rounding before RoPE to match q_norm/k_norm -> rotary_emb.
            const float64 sq = v_f32_mac_b(x1, x1, x0 * x0);
            const float64 sum_sq = reduce_add_fast_nolut(sq, xmasks);
            const float64 inv_rms = rsqrt_nolut(sum_sq * (1.0f / 128.0f) + eps);

            const float64 w0 = is_q ? qw0 : kw0;
            const float64 w1 = is_q ? qw1 : kw1;
            const float64 y0 = round_f32_via_bf16((x0 * inv_rms) * w0);
            const float64 y1 = round_f32_via_bf16((x1 * inv_rms) * w1);

            // 3. NeoX RoPE pairing (i, i + 64):
            //      r0 = y0 * cos - y1 * sin
            //      r1 = y1 * cos + y0 * sin
            const float64 r0 = v_f32_mac_b(y1, -sin_v, y0 * cos_v);
            const float64 r1 = v_f32_mac_b(y0, sin_v, y1 * cos_v);

            int5 o0 = {dst_col, t, 0, 0, 0};
            int5 o1 = {dst_col + 64, t, 0, 0, 0};
            if (is_q)
            {
                st_f32_as_bf16(o0, q_out, r0);
                st_f32_as_bf16(o1, q_out, r1);
            }
            else
            {
                st_f32_as_bf16(o0, k_out, r0);
                st_f32_as_bf16(o1, k_out, r1);
            }
        }
    }
}
