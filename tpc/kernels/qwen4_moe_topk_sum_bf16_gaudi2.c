// SPDX-License-Identifier: Apache-2.0
// Fused BF16 MoE TopK reduction on Gaudi2 TPC:
//   out_bf16[m, h] = bf16(sum_{k=0}^{topK-1} f32(partial_bf16[m, k, h]))
//
// Replaces 3 separate post-w2 ops (.float() + .sum(dim=1) + .to(bf16)) across all MoE layers
// with a single zero-VLM, zero-LUT, 256-wide BF16 reduction kernel.
//
// Tensors (TPC dim order, dim0 fastest):
//   partial_bf16 [H, topK, M] bf16   (PyTorch [M, topK, H], H > 0, H % 256 == 0, 1 <= topK <= 16)
//   out_bf16     [H, M]       bf16   (PyTorch [M, H])
//
// Index space: [H / 256, M] (2D).

void main(tensor partial_bf16, tensor out_bf16)
{
    const int topK = get_dim_size(partial_bf16, 1);
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    for (int m = is_start[1]; m < is_end[1]; m++)
    {
        for (int h_blk = is_start[0]; h_blk < is_end[0]; h_blk++)
        {
            const int h0 = h_blk << 8;
            const int h1 = h0 + 128;
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;
            float64 acc2 = 0.0f;
            float64 acc3 = 0.0f;

            if (topK == 8)
            {
                // 2-way pipelined prefetch/interleave over k = 0..7 hides load and convert latency.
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

            const float64_pair_t out_lo = {acc0, acc1};
            const float64_pair_t out_hi = {acc2, acc3};
            int5 oc = {h0, m, 0, 0, 0};
            v_bf16_st_tnsr(oc, out_bf16, v_convert_f32_to_bf16_all_b(out_lo));
            oc[0] = h1;
            v_bf16_st_tnsr(oc, out_bf16, v_convert_f32_to_bf16_all_b(out_hi));
        }
    }
}
