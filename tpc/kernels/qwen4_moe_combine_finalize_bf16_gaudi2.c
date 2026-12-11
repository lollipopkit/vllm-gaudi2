// SPDX-License-Identifier: Apache-2.0
// Fused BF16 MoE Combine + Finalize on Gaudi2 TPC:
//   routed[m, h] = (has_mask == 0 || token_mask_u8[m] != 0)
//                  ? sum_{k=0}^{topK-1} f32(partial_bf16[m, k, h])
//                  : 0.0f
//   sw[m]        = has_gate ? sigmoid(f32(shared_gate_bf16[m, 0])) : 1.0f
//   out_bf16[m, h] = bf16(routed[m, h] + (has_shared ? sw[m] * f32(shared_bf16[m, h]) : 0.0f))
//
// Fuses up to 4 post-w2 ops (topk_sum + mask zeroing + sigmoid(gate)*shared + routed+shared add)
// into a single 256-wide, zero-VLM, zero-SFU-LUT FP32-accumulation kernel across 24 TPC cores,
// and skips loading all 8*H partial rows for masked-out tokens.
//
// Tensors (TPC dim order, dim0 fastest):
//   partial_bf16     [H, topK, M] bf16  (PyTorch [M, topK, H], H > 0, H % 256 == 0, 1 <= topK <= 16)
//   shared_bf16      [H, M_s]     bf16  (PyTorch [M, H] when has_shared != 0, else [1, H] dummy)
//   shared_gate_bf16 [1, M_g]     bf16  (PyTorch [M, 1] when has_gate != 0, else [1, 1] dummy)
//   token_mask_u8    [M_m]        u8    (PyTorch [M] uint8 when has_mask != 0, else [1] dummy)
//   out_bf16         [H, M]       bf16  (PyTorch [M, H])
//
// Index space: [H / 256, M] (2D).

#include "gaudi2_fp8_common.h"

void main(tensor partial_bf16, tensor shared_bf16, tensor shared_gate_bf16,
          tensor token_mask_u8, tensor out_bf16,
          int has_shared, int has_gate, int has_mask)
{
    const int topK = get_dim_size(partial_bf16, 1);
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    for (int m = is_start[1]; m < is_end[1]; m++)
    {
        int valid = 1;
        if (has_mask)
        {
            int5 mc = {m, 0, 0, 0, 0};
            valid = (int)s_u8_ld_g((__global__ unsigned char*)gen_addr(mc, token_mask_u8));
        }

        float64 sw = 1.0f;
        if (has_shared && has_gate)
        {
            int5 gc = {0, m, 0, 0, 0};
            const float g = (float)(*(__global__ bf16*)gen_addr(gc, shared_gate_bf16));
            sw = sigmoid_zero_lut((float64)g);
        }

        for (int h_blk = is_start[0]; h_blk < is_end[0]; h_blk++)
        {
            const int h0 = h_blk << 8;
            const int h1 = h0 + 128;
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;
            float64 acc2 = 0.0f;
            float64 acc3 = 0.0f;

            if (valid)
            {
                if (topK == 8)
                {
                    int5 c0a = {h0, 0, m, 0, 0};
                    int5 c1a = {h1, 0, m, 0, 0};
                    int5 c0b = {h0, 1, m, 0, 0};
                    int5 c1b = {h1, 1, m, 0, 0};
                    bfloat128 raw0a = v_bf16_ld_tnsr_b(c0a, partial_bf16);
                    bfloat128 raw1a = v_bf16_ld_tnsr_b(c1a, partial_bf16);
                    bfloat128 raw0b = v_bf16_ld_tnsr_b(c0b, partial_bf16);
                    bfloat128 raw1b = v_bf16_ld_tnsr_b(c1b, partial_bf16);

                    #pragma clang loop unroll(full)
                    for (int k = 2; k < 8; k += 2)
                    {
                        c0a[1] = k;
                        c1a[1] = k;
                        const float64_pair_t pa0 = v_convert_bf16_to_f32_all_b(raw0a);
                        const float64_pair_t pa1 = v_convert_bf16_to_f32_all_b(raw1a);
                        raw0a = v_bf16_ld_tnsr_b(c0a, partial_bf16);
                        raw1a = v_bf16_ld_tnsr_b(c1a, partial_bf16);
                        acc0 += pa0.v1;
                        acc1 += pa0.v2;
                        acc2 += pa1.v1;
                        acc3 += pa1.v2;

                        c0b[1] = k + 1;
                        c1b[1] = k + 1;
                        const float64_pair_t pb0 = v_convert_bf16_to_f32_all_b(raw0b);
                        const float64_pair_t pb1 = v_convert_bf16_to_f32_all_b(raw1b);
                        raw0b = v_bf16_ld_tnsr_b(c0b, partial_bf16);
                        raw1b = v_bf16_ld_tnsr_b(c1b, partial_bf16);
                        acc0 += pb0.v1;
                        acc1 += pb0.v2;
                        acc2 += pb1.v1;
                        acc3 += pb1.v2;
                    }
                    {
                        const float64_pair_t pa0 = v_convert_bf16_to_f32_all_b(raw0a);
                        const float64_pair_t pa1 = v_convert_bf16_to_f32_all_b(raw1a);
                        const float64_pair_t pb0 = v_convert_bf16_to_f32_all_b(raw0b);
                        const float64_pair_t pb1 = v_convert_bf16_to_f32_all_b(raw1b);
                        acc0 += pa0.v1;
                        acc1 += pa0.v2;
                        acc2 += pa1.v1;
                        acc3 += pa1.v2;
                        acc0 += pb0.v1;
                        acc1 += pb0.v2;
                        acc2 += pb1.v1;
                        acc3 += pb1.v2;
                    }
                }
                else
                {
                    int5 c0 = {h0, 0, m, 0, 0};
                    int5 c1 = {h1, 0, m, 0, 0};
                    for (int k = 0; k < topK; k++)
                    {
                        c0[1] = k;
                        c1[1] = k;
                        const bfloat128 raw0 = v_bf16_ld_tnsr_b(c0, partial_bf16);
                        const bfloat128 raw1 = v_bf16_ld_tnsr_b(c1, partial_bf16);
                        const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(raw0);
                        const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(raw1);
                        acc0 += p0.v1;
                        acc1 += p0.v2;
                        acc2 += p1.v1;
                        acc3 += p1.v2;
                    }
                }
            }

            if (has_shared)
            {
                int5 sc0 = {h0, m, 0, 0, 0};
                int5 sc1 = {h1, m, 0, 0, 0};
                const bfloat128 sraw0 = v_bf16_ld_tnsr_b(sc0, shared_bf16);
                const bfloat128 sraw1 = v_bf16_ld_tnsr_b(sc1, shared_bf16);
                const float64_pair_t ps0 = v_convert_bf16_to_f32_all_b(sraw0);
                const float64_pair_t ps1 = v_convert_bf16_to_f32_all_b(sraw1);
                acc0 = v_f32_mac_b(ps0.v1, sw, acc0);
                acc1 = v_f32_mac_b(ps0.v2, sw, acc1);
                acc2 = v_f32_mac_b(ps1.v1, sw, acc2);
                acc3 = v_f32_mac_b(ps1.v2, sw, acc3);
            }

            const float64_pair_t out_lo = {acc0, acc1};
            const float64_pair_t out_hi = {acc2, acc3};
            int5 oc = {h0, m, 0, 0, 0};
            v_bf16_st_tnsr(oc, out_bf16, v_convert_f32_to_bf16_all_b(out_lo));
            oc[0] = h1;
            v_bf16_st_tnsr(oc, out_bf16, v_convert_f32_to_bf16_all_b(out_hi));
        }
    }
}
