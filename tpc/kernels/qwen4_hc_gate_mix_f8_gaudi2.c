// SPDX-License-Identifier: Apache-2.0
// Fused Qwen4 HyperConnection gated stream mix + per-token FP8 E4M3 dynamic quantization on Gaudi2 TPC:
//   block_input[b, d] = bf16((1.0 / HC) * sum_{s=0}^{HC-1} sigmoid(gate[b, s*H + d]) * xn[b, s*H + d])
//   out_sc[b, 0]      = (max_d(|block_input[b, d]|) + 1e-8) / fp8_max
//   out_f8[b, d]      = f8_143(clamp(block_input[b, d] / out_sc[b, 0], -fp8_max, fp8_max))
//
// Zero SFU LUTs, 8 KiB VLM (32 packed bfloat128 slots = H up to 4096, strictly < 16 KiB budget).
// Emits both BF16 block_input (for BF16 consumers like router / indexer) and (out_f8, out_sc) in a single pass.
//
// Tensors (TPC dim order, dim0 fastest):
//   xn          [HC * H, B] bf16
//   gate        [HC * H, B] bf16
//   out_f8      [H, B]      f8_143
//   out_sc      [1, B]      f32
//   block_input [H, B]      bf16
// Index space: [1, B] (dim0 = full row reduction across H, dim1 = batch).
#include "gaudi2_fp8_common.h"

#define MAX_HC_MIX_PACKED_SLOTS 32  // 32 * 128 = 4096 BF16 activations (8 KiB VLM)
__local__ bfloat128 g_hc_mix_bf16[MAX_HC_MIX_PACKED_SLOTS];

void main(tensor xn, tensor gate, tensor out_f8, tensor out_sc, tensor block_input, int hc_count, float fp8_max)
{
    const int H = get_dim_size(block_input, 0);
    const int H256 = H & ~255;
    const int H128 = H & ~127;
    const float inv_hc = 1.0f / (float)hc_count;
    const float inv_fp8_max = 1.0f / fp8_max;
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;
    const tpc_xor_masks_t xmasks = make_xor_masks_nolut(read_lane_id_4b_b());

    for (int b = is_start[1]; b < is_end[1]; b++)
    {
        bfloat128 am = 0;
        int slot = 0;

        // Pass 1: 4x VPU-pipelined gated stream mix, store BF16 block_input, pack BF16 into VLM, track per-row amax.
        for (int d = 0; d < H128; d += 128, slot++)
        {
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;
            int s = 0;
            for (; s + 1 < hc_count; s += 2)
            {
                const int col0 = s * H + d;
                const int col1 = (s + 1) * H + d;
                int5 ic00 = {col0, b, 0, 0, 0};
                int5 ic01 = {col0 + 64, b, 0, 0, 0};
                int5 ic10 = {col1, b, 0, 0, 0};
                int5 ic11 = {col1 + 64, b, 0, 0, 0};
                const float64 g00 = ld_bf16_as_f32(ic00, gate);
                const float64 g01 = ld_bf16_as_f32(ic01, gate);
                const float64 g10 = ld_bf16_as_f32(ic10, gate);
                const float64 g11 = ld_bf16_as_f32(ic11, gate);
                const float64_quad_t sg = sigmoid_or_silu_fast_bf16_x4(g00, g01, g10, g11, 1);
                const float64 x00 = ld_bf16_as_f32(ic00, xn);
                const float64 x01 = ld_bf16_as_f32(ic01, xn);
                const float64 x10 = ld_bf16_as_f32(ic10, xn);
                const float64 x11 = ld_bf16_as_f32(ic11, xn);
                acc0 = v_f32_mac_b(sg.v0, x00, acc0);
                acc1 = v_f32_mac_b(sg.v1, x01, acc1);
                acc0 = v_f32_mac_b(sg.v2, x10, acc0);
                acc1 = v_f32_mac_b(sg.v3, x11, acc1);
            }
            for (; s < hc_count; s++)
            {
                const int col = s * H + d;
                int5 ic0 = {col, b, 0, 0, 0};
                int5 ic1 = {col + 64, b, 0, 0, 0};
                const float64 g0 = ld_bf16_as_f32(ic0, gate);
                const float64 g1 = ld_bf16_as_f32(ic1, gate);
                const float64_pair_t sg = sigmoid_or_silu_fast_bf16_x2(g0, g1, 1);
                const float64 x0 = ld_bf16_as_f32(ic0, xn);
                const float64 x1 = ld_bf16_as_f32(ic1, xn);
                acc0 = v_f32_mac_b(sg.v1, x0, acc0);
                acc1 = v_f32_mac_b(sg.v2, x1, acc1);
            }
            const bfloat128 b0 = v_convert_f32_to_bf16_b(acc0 * inv_hc, 0, 0, 0, 1, 0);
            const bfloat128 b1 = v_convert_f32_to_bf16_b(acc1 * inv_hc, 0, 0, 0, 1, 0);
            int5 oc0 = {d, b, 0, 0, 0};
            int5 oc1 = {d + 64, b, 0, 0, 0};
            st_bf16_lo_vec(oc0, block_input, b0);
            st_bf16_lo_vec(oc1, block_input, b1);
            const bfloat128 pk = merge_two_bf16_lo_vecs(b0, b1);
            g_hc_mix_bf16[slot] = pk;
            am = v_bf16_max_b(am, v_bf16_abs_b(pk));
        }

        if (H & 64)
        {
            float64 acc0 = 0.0f;
            int s = 0;
            for (; s + 3 < hc_count; s += 4)
            {
                int5 ic0 = {(s + 0) * H + H128, b, 0, 0, 0};
                int5 ic1 = {(s + 1) * H + H128, b, 0, 0, 0};
                int5 ic2 = {(s + 2) * H + H128, b, 0, 0, 0};
                int5 ic3 = {(s + 3) * H + H128, b, 0, 0, 0};
                const float64_quad_t sg = sigmoid_or_silu_fast_bf16_x4(
                    ld_bf16_as_f32(ic0, gate), ld_bf16_as_f32(ic1, gate),
                    ld_bf16_as_f32(ic2, gate), ld_bf16_as_f32(ic3, gate), 1);
                acc0 = v_f32_mac_b(sg.v0, ld_bf16_as_f32(ic0, xn), acc0);
                acc0 = v_f32_mac_b(sg.v1, ld_bf16_as_f32(ic1, xn), acc0);
                acc0 = v_f32_mac_b(sg.v2, ld_bf16_as_f32(ic2, xn), acc0);
                acc0 = v_f32_mac_b(sg.v3, ld_bf16_as_f32(ic3, xn), acc0);
            }
            for (; s < hc_count; s++)
            {
                int5 ic0 = {s * H + H128, b, 0, 0, 0};
                const float64 x0 = ld_bf16_as_f32(ic0, xn);
                const float64 g0 = ld_bf16_as_f32(ic0, gate);
                acc0 = v_f32_mac_b(sigmoid_zero_lut(g0), x0, acc0);
            }
            const bfloat128 b0 = v_convert_f32_to_bf16_b(acc0 * inv_hc, 0, 0, 0, 1, 0);
            int5 oc0 = {H128, b, 0, 0, 0};
            st_bf16_lo_vec(oc0, block_input, b0);
            const bfloat128 z0 = 0;
            const bfloat128 pk = merge_two_bf16_lo_vecs(b0, z0);
            g_hc_mix_bf16[slot] = pk;
            am = v_bf16_max_b(am, v_bf16_abs_b(pk));
        }

        const float64 amax = reduce_max_fast_nolut(bf16_vec_max_to_f32(am), xmasks);
        const float64 sc_v = (amax + 1e-8f) * inv_fp8_max;
        const float64 inv_sc = rcp_pos_nolut(sc_v);
        int5 scc = {0, b, 0, 0, 0};
        v_f32_st_tnsr_partial(scc, out_sc, sc_v, 0, 0);

        // Pass 2: 4-vector (256-elem) unrolled FP8 quantize & store from VLM.
        int5 fc0 = {0, b, 0, 0, 0}, fc1 = {64, b, 0, 0, 0}, fc2 = {128, b, 0, 0, 0}, fc3 = {192, b, 0, 0, 0};
        slot = 0;
        for (int d = 0; d < H256; d += 256, slot += 2)
        {
            const bfloat128 pk0 = g_hc_mix_bf16[slot + 0];
            const bfloat128 pk1 = g_hc_mix_bf16[slot + 1];
            const float64 q0 = v_f32_min_b(v_f32_max_b(unpack_bf16_lo(pk0) * inv_sc, -fp8_max), fp8_max);
            const float64 q1 = v_f32_min_b(v_f32_max_b(unpack_bf16_hi(pk0) * inv_sc, -fp8_max), fp8_max);
            const float64 q2 = v_f32_min_b(v_f32_max_b(unpack_bf16_lo(pk1) * inv_sc, -fp8_max), fp8_max);
            const float64 q3 = v_f32_min_b(v_f32_max_b(unpack_bf16_hi(pk1) * inv_sc, -fp8_max), fp8_max);
            st_f32_as_f8(fc0, out_f8, q0);
            st_f32_as_f8(fc1, out_f8, q1);
            st_f32_as_f8(fc2, out_f8, q2);
            st_f32_as_f8(fc3, out_f8, q3);
            fc0[0] += 256; fc1[0] += 256; fc2[0] += 256; fc3[0] += 256;
        }
        for (int d = H256; d < H128; d += 128, slot++)
        {
            const bfloat128 pk = g_hc_mix_bf16[slot];
            fc0[0] = d; fc1[0] = d + 64;
            st_f32_as_f8(fc0, out_f8, v_f32_min_b(v_f32_max_b(unpack_bf16_lo(pk) * inv_sc, -fp8_max), fp8_max));
            st_f32_as_f8(fc1, out_f8, v_f32_min_b(v_f32_max_b(unpack_bf16_hi(pk) * inv_sc, -fp8_max), fp8_max));
        }
        if (H & 64)
        {
            fc0[0] = H128;
            const float64 q0 = v_f32_min_b(
                v_f32_max_b(unpack_bf16_lo(g_hc_mix_bf16[slot]) * inv_sc, -fp8_max), fp8_max);
            st_f32_as_f8(fc0, out_f8, q0);
        }
    }
}
