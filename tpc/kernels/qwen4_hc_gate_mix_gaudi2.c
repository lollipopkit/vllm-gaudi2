// SPDX-License-Identifier: Apache-2.0
// Fused Qwen4 HyperConnection gated stream mix on Gaudi2 TPC:
//   block_input[b, d] = bf16((1.0 / HC) * sum_{s=0}^{HC-1} sigmoid(gate[b, s*H + d]) * xn[b, s*H + d])
//
// Zero VLM, zero SFU LUTs, H/64-way parallel per batch item (32-way at H=2048 -> saturates all 24 TPC cores at B=1).
//
// Tensors (TPC dim order, dim0 fastest):
//   xn          [HC * H, B] bf16
//   gate        [HC * H, B] bf16
//   block_input [H, B]      bf16
// Index space: [H / 64, B].
#include "gaudi2_fp8_common.h"

void main(tensor xn, tensor gate, tensor block_input, int hc_count)
{
    const int H = get_dim_size(block_input, 0);
    const float inv_hc = 1.0f / (float)hc_count;
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    for (int b = is_start[1]; b < is_end[1]; b++)
    {
        for (int v = is_start[0]; v < is_end[0]; v++)
        {
            const int d = v << 6;
            float64 acc = 0.0f;
            for (int s = 0; s < hc_count; s++)
            {
                int5 ic = {s * H + d, b, 0, 0, 0};
                const float64 xv = ld_bf16_as_f32(ic, xn);
                const float64 gv = ld_bf16_as_f32(ic, gate);
                const float64 sg = sigmoid_zero_lut(gv);
                acc = v_f32_mac_b(sg, xv, acc);
            }
            int5 oc = {d, b, 0, 0, 0};
            st_f32_as_bf16(oc, block_input, acc * inv_hc);
        }
    }
}
