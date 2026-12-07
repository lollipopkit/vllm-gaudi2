// SPDX-License-Identifier: Apache-2.0
// Fused Qwen4 QSA QKV/Gate split + GemmaRMSNorm(256) + 3D Interleaved NeoX Partial M-RoPE (rotary_dim=64)
// on Gaudi2 TPC.
//
// Replaces ~26 split/chunk/reshape/GemmaRMSNorm/3D-M-RoPE/slice/cat ops in HpuQwen4ExpQSAAttention.forward
// with a single 24-core pass (zero VLM, zero SFU LUTs, zero VRF spills).
//
// Layout of qkv (PyTorch [N, (2*num_heads + 2*num_kv_heads) * 256], TPC [W, N]):
//   - For h in [0, num_heads):
//       Q head h    at [h * 512 .. h * 512 + 255]
//       Gate head h at [h * 512 + 256 .. h * 512 + 511]
//   - Let kv_base = num_heads * 512, v_base = kv_base + num_kv_heads * 256:
//   - For kv_h in [0, num_kv_heads):
//       K head kv_h at [kv_base + kv_h * 256 .. +255]
//       V head kv_h at [v_base  + kv_h * 256 .. +255]
//
// Tensors (TPC dim order, dim0 fastest):
//   qkv           [W, N]                bf16  (PyTorch [N, W])
//   q_norm_w      [256]                 bf16  (PyTorch [256])
//   k_norm_w      [256]                 bf16  (PyTorch [256])
//   positions_3d  [N, 3]                i32   (PyTorch [3, N])
//   cos_sin_cache [64, max_pos]         bf16  (PyTorch [max_pos, 64]: [0..31]=cos, [32..63]=sin)
//   q_out         [num_heads * 256, N]  bf16  (PyTorch [N, num_heads * 256])
//   k_out         [num_kv_heads * 256, N] bf16 (PyTorch [N, num_kv_heads * 256])
//   v_out         [num_kv_heads * 256, N] bf16 (PyTorch [N, num_kv_heads * 256])
//   gate_out      [num_heads * 256, N]  bf16  (PyTorch [N, num_heads * 256])
//
// Index space: [num_heads + num_kv_heads, N] (2D).

#include "inkling2_bf16_common.h"

void main(tensor qkv, tensor q_norm_w, tensor k_norm_w, tensor positions_3d, tensor cos_sin_cache,
          tensor q_out, tensor k_out, tensor v_out, tensor gate_out,
          float eps, int mrope_s1, int mrope_s2)
{
    const int num_heads = get_dim_size(q_out, 0) >> 8;
    const int num_kv_heads = get_dim_size(k_out, 0) >> 8;
    const int kv_base = num_heads << 9;
    const int v_base = kv_base + (num_kv_heads << 8);
    const int max_pos = get_dim_size(cos_sin_cache, 1);

    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    const uint64 lid = read_lane_id_4b_b();
    const tpc_xor_masks_t xmasks = make_xor_masks_nolut(lid);
    const bool64 is_lo32 = v_i32_cmp_less_b((int64)lid, 32);

    // Interleaved 3D M-RoPE channel masks on c = lid & 31 (valid for both cos [0..31] and sin [32..63]):
    //   use_h = (c % 3 == 1) && (c < 3 * mrope_s1)
    //   use_w = (c % 3 == 2) && (c < 3 * mrope_s2)
    // For c in [0, 31], floor(c / 3) == (c * 11) >> 5 exactly.
    const uint64 ch = lid & (uint64)31u;
    const uint64 q3 = v_u32_shr_b(v_u32_shl_b(ch, 3) + v_u32_shl_b(ch, 1) + ch, 5);
    const uint64 rem3 = ch - (v_u32_shl_b(q3, 1) + q3);
    const bool64 use_h = v_u32_cmp_eq_b(rem3, 1u) & v_u32_cmp_less_b(ch, (unsigned int)(mrope_s1 * 3));
    const bool64 use_w = v_u32_cmp_eq_b(rem3, 2u) & v_u32_cmp_less_b(ch, (unsigned int)(mrope_s2 * 3));

    // Preload GemmaRMSNorm weights (1.0f + w in FP32):
    //   [0..63] and [64..127] in natural order; [128..255] in packed-pair order (pure pass-through, no RoPE).
    int5 wc0 = {0, 0, 0, 0, 0};
    int5 wc1 = {64, 0, 0, 0, 0};
    int5 wc2 = {128, 0, 0, 0, 0};
    const float64 qw0 = ld_bf16_as_f32(wc0, q_norm_w) + 1.0f;
    const float64 qw1 = ld_bf16_as_f32(wc1, q_norm_w) + 1.0f;
    const float64_pair_t qw23_raw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc2, q_norm_w));
    const float64 qw2 = qw23_raw.v1 + 1.0f;
    const float64 qw3 = qw23_raw.v2 + 1.0f;

    const float64 kw0 = ld_bf16_as_f32(wc0, k_norm_w) + 1.0f;
    const float64 kw1 = ld_bf16_as_f32(wc1, k_norm_w) + 1.0f;
    const float64_pair_t kw23_raw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc2, k_norm_w));
    const float64 kw2 = kw23_raw.v1 + 1.0f;
    const float64 kw3 = kw23_raw.v2 + 1.0f;

    for (int t = is_start[1]; t < is_end[1]; t++)
    {
        int5 pc0 = {t, 0, 0, 0, 0};
        int5 pc1 = {t, 1, 0, 0, 0};
        int5 pc2 = {t, 2, 0, 0, 0};
        int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc0, positions_3d));
        int pos1 = s_i32_ld_g((__global__ int*)gen_addr(pc1, positions_3d));
        int pos2 = s_i32_ld_g((__global__ int*)gen_addr(pc2, positions_3d));
        if (pos0 < 0)
            pos0 = 0;
        if (pos0 >= max_pos)
            pos0 = max_pos - 1;
        if (pos1 < 0)
            pos1 = 0;
        if (pos1 >= max_pos)
            pos1 = max_pos - 1;
        if (pos2 < 0)
            pos2 = 0;
        if (pos2 >= max_pos)
            pos2 = max_pos - 1;

        int5 csc0 = {0, pos0, 0, 0, 0};
        float64 cs = ld_bf16_as_f32(csc0, cos_sin_cache);
        if (pos1 != pos0 || pos2 != pos0)
        {
            int5 csc1 = {0, pos1, 0, 0, 0};
            int5 csc2 = {0, pos2, 0, 0, 0};
            const float64 cs1 = ld_bf16_as_f32(csc1, cos_sin_cache);
            const float64 cs2 = ld_bf16_as_f32(csc2, cos_sin_cache);
            cs = v_f32_mov_vb(cs1, 0, cs, use_h, 0);
            cs = v_f32_mov_vb(cs2, 0, cs, use_w, 0);
        }

        // Precompute NeoX RoPE rotation coefficients for token t (reused across all heads in item loop):
        //   cos_dup    = [cos[0..31],  cos[0..31]]
        //   sin_signed = [-sin[0..31], +sin[0..31]]
        const float64 cos_dup = v_f32_mov_dual_group_all_b(cs, 0xFFFFFFFFu, 0, 1, 0, 1, TPC_SW_MOV_DG_ALL, cs, 1, 0);
        const float64 sin_dup = v_f32_mov_dual_group_all_b(cs, 0xFFFFFFFFu, 2, 3, 2, 3, TPC_SW_MOV_DG_ALL, cs, 1, 0);
        const float64 sin_signed = v_f32_mov_vb(-sin_dup, 0, sin_dup, is_lo32, 0);

        for (int item = is_start[0]; item < is_end[0]; item++)
        {
            const int is_q = (item < num_heads);
            const int h = is_q ? item : (item - num_heads);
            const int src_col = is_q ? (h << 9) : (kv_base + (h << 8));
            const int pass_src_col = is_q ? ((h << 9) + 256) : (v_base + (h << 8));
            const int dst_col = h << 8;

            // 1. Copy Gate (if Q) or V (if K) directly in BF16 (2 x 128-lane vector loads & stores).
            int5 p_in0 = {pass_src_col, t, 0, 0, 0};
            int5 p_in1 = {pass_src_col + 128, t, 0, 0, 0};
            const bfloat128 pv0 = v_bf16_ld_tnsr_b(p_in0, qkv);
            const bfloat128 pv1 = v_bf16_ld_tnsr_b(p_in1, qkv);
            int5 p_out0 = {dst_col, t, 0, 0, 0};
            int5 p_out1 = {dst_col + 128, t, 0, 0, 0};
            if (is_q)
            {
                v_bf16_st_tnsr(p_out0, gate_out, pv0);
                v_bf16_st_tnsr(p_out1, gate_out, pv1);
            }
            else
            {
                v_bf16_st_tnsr(p_out0, v_out, pv0);
                v_bf16_st_tnsr(p_out1, v_out, pv1);
            }

            // 2. Load 256 elements of Q or K: [0..63] and [64..127] in natural order, [128..255] as packed pair.
            int5 in0 = {src_col, t, 0, 0, 0};
            int5 in1 = {src_col + 64, t, 0, 0, 0};
            int5 in2 = {src_col + 128, t, 0, 0, 0};
            const float64 x0 = ld_bf16_as_f32(in0, qkv);
            const float64 x1 = ld_bf16_as_f32(in1, qkv);
            const float64_pair_t x23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(in2, qkv));
            const float64 x2 = x23.v1;
            const float64 x3 = x23.v2;

            // 3. GemmaRMSNorm(256) in FP32 with zero-LUT reduction and rsqrt:
            //    inv_rms = rsqrt(sum(x^2) / 256.0f + eps), y = (x * inv_rms) * (1.0f + w).
            float64 sq = v_f32_mac_b(x1, x1, x0 * x0);
            sq = v_f32_mac_b(x2, x2, sq);
            sq = v_f32_mac_b(x3, x3, sq);
            const float64 sum_sq = reduce_add_fast_nolut(sq, xmasks);
            const float64 inv_rms = rsqrt_nolut(sum_sq * (1.0f / 256.0f) + eps);

            const float64 w0 = is_q ? qw0 : kw0;
            const float64 w1 = is_q ? qw1 : kw1;
            const float64 w2 = is_q ? qw2 : kw2;
            const float64 w3 = is_q ? qw3 : kw3;

            // Round rotary slice [0..63] through BF16 before RoPE to match q_norm/k_norm -> rotary_emb boundary.
            const float64 y0 = round_f32_via_bf16((x0 * inv_rms) * w0);
            const float64 y1 = (x1 * inv_rms) * w1;
            const float64_pair_t y23 = {(x2 * inv_rms) * w2, (x3 * inv_rms) * w3};

            // 4. Partial NeoX 3D M-RoPE on lanes 0..63; lanes 64..255 pass through untouched.
            const float64 y0_swap = v_f32_mov_dual_group_all_b(y0, 0xFFFFFFFFu, 2, 3, 0, 1, TPC_SW_MOV_DG_ALL, y0, 1, 0);
            const float64 y0_rot = v_f32_mac_b(y0_swap, sin_signed, y0 * cos_dup);

            // 5. Store Q or K output.
            int5 o0 = {dst_col, t, 0, 0, 0};
            int5 o1 = {dst_col + 64, t, 0, 0, 0};
            int5 o2 = {dst_col + 128, t, 0, 0, 0};
            const bfloat128 y23_bf16 = v_convert_f32_to_bf16_all_b(y23);
            if (is_q)
            {
                st_f32_as_bf16(o0, q_out, y0_rot);
                st_f32_as_bf16(o1, q_out, y1);
                v_bf16_st_tnsr(o2, q_out, y23_bf16);
            }
            else
            {
                st_f32_as_bf16(o0, k_out, y0_rot);
                st_f32_as_bf16(o1, k_out, y1);
                v_bf16_st_tnsr(o2, k_out, y23_bf16);
            }
        }
    }
}
