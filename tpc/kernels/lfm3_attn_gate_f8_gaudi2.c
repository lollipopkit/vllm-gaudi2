// SPDX-License-Identifier: Apache-2.0
// Fused LFM3 Per-Head Sigmoid Output Gate + Per-Row FP8 E4M3 Dynamic Quantization on Gaudi2 TPC:
//   y[m, h, d] = bf16(attn_out[m, h, d] * bf16(sigmoid(gate[m, h])))
//   scale[m]   = (max(|y[m, :, :]|) + 1e-8) / fp8_max
//   out_f8[m]  = f8_143(clamp(y[m] / scale[m], -fp8_max, fp8_max))
//
// Zero SFU LUTs, compact packed-BF16 VLM (H * 256 B = 4 KiB for H=16), replaces ~10 ops
// before Lfm3Attention.o_proj FP8 GEMM.
//
// Tensors (TPC dim order, dim0 fastest):
//   attn_out [H * 128, M] bf16  (PyTorch [M, H * 128])
//   gate     [H, M]       bf16  (PyTorch [M, H])
//   out_f8   [H * 128, M] f8_143
//   out_sc   [1, M]       f32
//
// Index space: [1, M] (dim0 = full row reduction, dim1 = row slice).

#include "gaudi2_fp8_common.h"

#define MAX_GATE_HEADS 64  // 64 heads * 128 = 8192 hidden -> 16 KiB packed BF16 VLM
__local__ bfloat128 g_gated_bf16[MAX_GATE_HEADS];

void main(tensor attn_out, tensor gate, tensor out_f8, tensor out_sc, float fp8_max)
{
    const int H = get_dim_size(gate, 0);
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;
    const tpc_xor_masks_t xmasks = make_xor_masks_nolut(read_lane_id_4b_b());
    const float inv_fp8_max = 1.0f / fp8_max;

    for (int m = is_start[1]; m < is_end[1]; m++)
    {
        // Compute sigmoid(gate[m, 0..H-1]) in one 64-lane vector and broadcast per head in VPU.
        int5 gc = {0, m, 0, 0, 0};
        const float64 sg_vec = round_f32_via_bf16(sigmoid_zero_lut(ld_bf16_as_f32(gc, gate)));

        // Pass 1: Multiply each 128-element head by sigmoid(gate[m, h]), pack to BF16 VLM, track amax.
        bfloat128 am0 = 0, am1 = 0;
        const int H2 = H & ~1;
        int5 c0 = {0, m, 0, 0, 0}, c1 = {64, m, 0, 0, 0}, c2 = {128, m, 0, 0, 0}, c3 = {192, m, 0, 0, 0};
        for (int h = 0; h < H2; h += 2)
        {
            const float64 sg0 = v_broadcast_element_f32(sg_vec, h);
            const float64 sg1 = v_broadcast_element_f32(sg_vec, h + 1);
            const float64 y0 = ld_bf16_as_f32(c0, attn_out) * sg0;
            const float64 y1 = ld_bf16_as_f32(c1, attn_out) * sg0;
            const float64 y2 = ld_bf16_as_f32(c2, attn_out) * sg1;
            const float64 y3 = ld_bf16_as_f32(c3, attn_out) * sg1;
            c0[0] += 256; c1[0] += 256; c2[0] += 256; c3[0] += 256;

            const bfloat128 pk0 = pack_two_f32_to_bf16_vec(y0, y1);
            const bfloat128 pk1 = pack_two_f32_to_bf16_vec(y2, y3);
            g_gated_bf16[h + 0] = pk0;
            g_gated_bf16[h + 1] = pk1;
            am0 = v_bf16_max_b(am0, v_bf16_abs_b(pk0));
            am1 = v_bf16_max_b(am1, v_bf16_abs_b(pk1));
        }
        if (H & 1)
        {
            const int h = H2;
            const float64 sg0 = v_broadcast_element_f32(sg_vec, h);
            c0[0] = h << 7;
            c1[0] = (h << 7) + 64;
            const bfloat128 pk0 = pack_two_f32_to_bf16_vec(
                ld_bf16_as_f32(c0, attn_out) * sg0, ld_bf16_as_f32(c1, attn_out) * sg0);
            g_gated_bf16[h] = pk0;
            am0 = v_bf16_max_b(am0, v_bf16_abs_b(pk0));
        }

        const float64 amax = reduce_max_fast_nolut(bf16_vec_max_to_f32(v_bf16_max_b(am0, am1)), xmasks);
        const float64 sc_v = (amax + 1e-8f) * inv_fp8_max;
        const float64 inv_sc = rcp_pos_nolut(sc_v);
        int5 scc = {0, m, 0, 0, 0};
        v_f32_st_tnsr_partial(scc, out_sc, sc_v, 0, 0);

        // Pass 2: 2-head (256-elem) unrolled quantize and store FP8 E4M3.
        int5 fc0 = {0, m, 0, 0, 0}, fc1 = {64, m, 0, 0, 0}, fc2 = {128, m, 0, 0, 0}, fc3 = {192, m, 0, 0, 0};
        for (int h = 0; h < H2; h += 2)
        {
            const bfloat128 pk0 = g_gated_bf16[h + 0];
            const bfloat128 pk1 = g_gated_bf16[h + 1];
            st_f32_as_f8(fc0, out_f8, v_f32_min_b(v_f32_max_b(unpack_bf16_lo(pk0) * inv_sc, -fp8_max), fp8_max));
            st_f32_as_f8(fc1, out_f8, v_f32_min_b(v_f32_max_b(unpack_bf16_hi(pk0) * inv_sc, -fp8_max), fp8_max));
            st_f32_as_f8(fc2, out_f8, v_f32_min_b(v_f32_max_b(unpack_bf16_lo(pk1) * inv_sc, -fp8_max), fp8_max));
            st_f32_as_f8(fc3, out_f8, v_f32_min_b(v_f32_max_b(unpack_bf16_hi(pk1) * inv_sc, -fp8_max), fp8_max));
            fc0[0] += 256; fc1[0] += 256; fc2[0] += 256; fc3[0] += 256;
        }
        if (H & 1)
        {
            const bfloat128 pk0 = g_gated_bf16[H2];
            fc0[0] = H2 << 7;
            fc1[0] = (H2 << 7) + 64;
            st_f32_as_f8(fc0, out_f8, v_f32_min_b(v_f32_max_b(unpack_bf16_lo(pk0) * inv_sc, -fp8_max), fp8_max));
            st_f32_as_f8(fc1, out_f8, v_f32_min_b(v_f32_max_b(unpack_bf16_hi(pk0) * inv_sc, -fp8_max), fp8_max));
        }
    }
}
