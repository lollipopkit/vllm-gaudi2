// SPDX-License-Identifier: Apache-2.0
// Fused Qwen4 HyperConnection combine + grouped GemmaRMSNorm on Gaudi2 TPC:
//   inj_w[b, s] = has_injection ? 2.0 * sigmoid(injection[b, s] / HC) : 1.0
//   combined[b, s, d] = bf16(residual[b, s, d] + block_output[b, d] * inj_w[b, s])
//   xn[b, s, d]       = bf16(combined[b, s, d] * rsqrt(mean_d(combined^2) + eps) * (1.0 + norm_w[s, d]))
//
// Tensors (TPC dim order, dim0 fastest):
//   residual     [HC * H, B] bf16
//   block_output [H, B]      bf16
//   injection    [HC, B]     bf16 (ignored when has_injection == 0; may be dummy [HC, B])
//   norm_w       [HC * H]    bf16
//   combined_out [HC * H, B] bf16
//   xn_out       [HC * H, B] bf16
// Index space: [1, HC, B] (one member per (batch, stream), H <= 4096 and H % 64 == 0).
#include "gaudi2_fp8_common.h"

#define MAX_VECS 64  // supports H up to 4096 (64 * 64 lanes = 16 KiB VLM)

__local__ float64 c_vlm[MAX_VECS];

void main(tensor residual, tensor block_output, tensor injection, tensor norm_w,
          tensor combined_out, tensor xn_out,
          float eps, int hc_count, int has_injection)
{
    const int H = get_dim_size(block_output, 0);
    const int n_vecs = H >> 6;
    const float inv_h = 1.0f / (float)H;
    const float inv_hc = 1.0f / (float)hc_count;
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;
    const tpc_xor_masks_t xmasks = make_xor_masks_nolut(read_lane_id_4b_b());

    for (int b = is_start[2]; b < is_end[2]; b++)
    {
        for (int s = is_start[1]; s < is_end[1]; s++)
        {
            float64 inj_w = 1.0f;
            if (has_injection)
            {
                int5 ic = {s, b, 0, 0, 0};
                const float inj_s = (float)(*(__global__ bf16*)gen_addr(ic, injection));
                inj_w = sigmoid_zero_lut((float64)inj_s * inv_hc) * 2.0f;
            }

            const int base_col = s * H;
            float64 sq0 = 0.0f;
            float64 sq1 = 0.0f;

            // Pass 1: combine, store combined_out, cache bf16-rounded values in VLM, accumulate sum_sq.
            int v = 0;
            for (; v + 1 < n_vecs; v += 2)
            {
                const int d0 = v << 6;
                const int d1 = (v + 1) << 6;
                int5 rc0 = {base_col + d0, b, 0, 0, 0};
                int5 rc1 = {base_col + d1, b, 0, 0, 0};
                int5 bc0 = {d0, b, 0, 0, 0};
                int5 bc1 = {d1, b, 0, 0, 0};

                const float64 r0 = ld_bf16_as_f32(rc0, residual);
                const float64 r1 = ld_bf16_as_f32(rc1, residual);
                const float64 o0 = ld_bf16_as_f32(bc0, block_output);
                const float64 o1 = ld_bf16_as_f32(bc1, block_output);

                const float64 c0 = round_f32_via_bf16(v_f32_mac_b(o0, inj_w, r0));
                const float64 c1 = round_f32_via_bf16(v_f32_mac_b(o1, inj_w, r1));

                st_f32_as_bf16(rc0, combined_out, c0);
                st_f32_as_bf16(rc1, combined_out, c1);
                c_vlm[v] = c0;
                c_vlm[v + 1] = c1;

                sq0 = v_f32_mac_b(c0, c0, sq0);
                sq1 = v_f32_mac_b(c1, c1, sq1);
            }
            if (v < n_vecs)
            {
                const int d0 = v << 6;
                int5 rc0 = {base_col + d0, b, 0, 0, 0};
                int5 bc0 = {d0, b, 0, 0, 0};
                const float64 r0 = ld_bf16_as_f32(rc0, residual);
                const float64 o0 = ld_bf16_as_f32(bc0, block_output);
                const float64 c0 = round_f32_via_bf16(v_f32_mac_b(o0, inj_w, r0));
                st_f32_as_bf16(rc0, combined_out, c0);
                c_vlm[v] = c0;
                sq0 = v_f32_mac_b(c0, c0, sq0);
            }

            const float64 sum_sq = reduce_add_fast_nolut(sq0 + sq1, xmasks);
            const float64 inv_rms = rsqrt_nolut(sum_sq * inv_h + eps);

            // Pass 2: 4x-unrolled GemmaRMSNorm from VLM (hides norm_w load and VPU latency).
            int k = 0;
            for (; k + 3 < n_vecs; k += 4)
            {
                const int col0 = base_col + ((k + 0) << 6);
                const int col1 = base_col + ((k + 1) << 6);
                const int col2 = base_col + ((k + 2) << 6);
                const int col3 = base_col + ((k + 3) << 6);
                int5 wc0 = {col0, 0, 0, 0, 0}, wc1 = {col1, 0, 0, 0, 0};
                int5 wc2 = {col2, 0, 0, 0, 0}, wc3 = {col3, 0, 0, 0, 0};
                const float64 w0 = ld_bf16_as_f32(wc0, norm_w);
                const float64 w1 = ld_bf16_as_f32(wc1, norm_w);
                const float64 w2 = ld_bf16_as_f32(wc2, norm_w);
                const float64 w3 = ld_bf16_as_f32(wc3, norm_w);
                const float64 s0 = c_vlm[k + 0] * inv_rms;
                const float64 s1 = c_vlm[k + 1] * inv_rms;
                const float64 s2 = c_vlm[k + 2] * inv_rms;
                const float64 s3 = c_vlm[k + 3] * inv_rms;
                const float64 y0 = s0 * (1.0f + w0);
                const float64 y1 = s1 * (1.0f + w1);
                const float64 y2 = s2 * (1.0f + w2);
                const float64 y3 = s3 * (1.0f + w3);
                int5 oc0 = {col0, b, 0, 0, 0}, oc1 = {col1, b, 0, 0, 0};
                int5 oc2 = {col2, b, 0, 0, 0}, oc3 = {col3, b, 0, 0, 0};
                st_f32_as_bf16(oc0, xn_out, y0);
                st_f32_as_bf16(oc1, xn_out, y1);
                st_f32_as_bf16(oc2, xn_out, y2);
                st_f32_as_bf16(oc3, xn_out, y3);
            }
            for (; k < n_vecs; k++)
            {
                const int col = base_col + (k << 6);
                int5 wc = {col, 0, 0, 0, 0};
                int5 oc = {col, b, 0, 0, 0};
                const float64 w = ld_bf16_as_f32(wc, norm_w);
                const float64 y = (c_vlm[k] * inv_rms) * (1.0f + w);
                st_f32_as_bf16(oc, xn_out, y);
            }
        }
    }
}
