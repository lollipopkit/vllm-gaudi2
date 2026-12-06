// SPDX-License-Identifier: Apache-2.0
// Fused Qwen4 QSA paged indexer decode prep on Gaudi2 TPC.
//
// Computes per request b in [0, B):
//   1. ring_idx[b * T + t] for t in [0, T) (valid slots map to phys_block * 8 + (sm & 7);
//      invalid/pad slots map to pad_block * 8 + ((b * T + t) & 7)).
//   2. cc_idx[b]: committed compressed_cache flat group index when any valid token in [0, T)
//      finishes a 4-token compress group (grp_rem == 3), or pad_group + (b % groups_per_block)
//      when no token commits.
//   3. pooled_out[b, 0..127]: for committing requests, 4-token mean over the completed group
//      (splicing in-step raw_k tokens with prior raw_key_ring entries) -> GemmaRMSNorm ->
//      partial NeoX RoPE (rotary_dim = 64) at pos - 3; zeros when no token commits.
//
// Tensors (TPC dim order, dim0 fastest):
//   raw_k           [128, T, B]            bf16  (PyTorch [B, T, 128], 1 <= T <= 4)
//   raw_key_ring    [128, 8, total_blocks] bf16  (PyTorch [total_blocks, 8, 128], total_blocks >= 2)
//   slot_mapping_bt [T, B]                 i32   (PyTorch [B, T])
//   pos_bt          [T, B]                 i32   (PyTorch [B, T])
//   norm_weight     [128]                  bf16  (PyTorch [128])
//   cos_sin_cache   [64, max_pos]          bf16  (PyTorch [max_pos, 64]: [0..31]=cos, [32..63]=sin)
//   ring_idx        [B * T]                i32   (PyTorch [B * T])
//   cc_idx          [B]                    i32   (PyTorch [B])
//   pooled_out      [128, B]               bf16  (PyTorch [B, 128])
//
// Index space: [B] (1D; one work item per request). Zero VLM, zero SFU LUTs.

#include "inkling2_bf16_common.h"

void main(tensor raw_k, tensor raw_key_ring, tensor slot_mapping_bt, tensor pos_bt,
          tensor norm_weight, tensor cos_sin_cache,
          tensor ring_idx, tensor cc_idx, tensor pooled_out,
          float eps, int attn_block_size, int pad_slot_start)
{
    const int T = get_dim_size(raw_k, 1);
    const int total_blocks = get_dim_size(raw_key_ring, 2);
    const int max_pos = get_dim_size(cos_sin_cache, 1);
    const int groups_per_block = attn_block_size >> 2;
    const int total_groups = total_blocks * groups_per_block;
    const int pad_block = total_blocks - 1;
    const int pad_group = pad_block * groups_per_block;

    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    const uint64 lid = read_lane_id_4b_b();
    const tpc_xor_masks_t xmasks = make_xor_masks_nolut(lid);
    const bool64 is_lo32 = v_i32_cmp_less_b((int64)lid, 32);

    int5 wc0 = {0, 0, 0, 0, 0};
    int5 wc1 = {64, 0, 0, 0, 0};
    const float64 w0_p1 = ld_bf16_as_f32(wc0, norm_weight) + 1.0f;
    const float64 w1_p1 = ld_bf16_as_f32(wc1, norm_weight) + 1.0f;

    int sm_arr[4];

    for (int b = is_start[0]; b < is_end[0]; b++)
    {
        sm_arr[0] = -1;
        sm_arr[1] = -1;
        sm_arr[2] = -1;
        sm_arr[3] = -1;

        int commit_found = 0;
        int commit_grp = pad_group + (b % groups_per_block);
        if (commit_grp >= total_groups)
            commit_grp = total_groups - 1;
        int commit_blk = pad_block;
        int commit_half = 0;
        int commit_fpos = 0;
        int commit_t = -1;

        for (int t = 0; t < T; t++)
        {
            int5 smc = {t, b, 0, 0, 0};
            const int sm = s_i32_ld_g((__global__ int*)gen_addr(smc, slot_mapping_bt));
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(smc, pos_bt));
            sm_arr[t] = sm;

            const int valid = (sm >= 0) && (sm < pad_slot_start);
            int phys_block, phys_group, grp_rem, r_idx;
            if (valid)
            {
                phys_block = sm / attn_block_size;
                if (phys_block >= total_blocks)
                    phys_block = total_blocks - 1;
                phys_group = sm >> 2;
                if (phys_group >= total_groups)
                    phys_group = total_groups - 1;
                const int ring_rem = sm & 7;
                grp_rem = sm & 3;
                r_idx = phys_block * 8 + ring_rem;
            }
            else
            {
                phys_block = pad_block;
                phys_group = pad_group;
                const int ring_rem = (b * T + t) & 7;
                grp_rem = 0;
                r_idx = pad_block * 8 + ring_rem;
            }

            int5 rc = {b * T + t, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(rc, ring_idx, (int64)r_idx, 0, 0, 0, 1, 0);

            if (valid && (grp_rem == 3))
            {
                commit_found = 1;
                commit_blk = phys_block;
                commit_grp = phys_group;
                commit_half = (phys_group & 1) << 2;
                commit_t = t;
                int fp = pos - 3;
                if (fp < 0)
                    fp = 0;
                if (fp >= max_pos)
                    fp = max_pos - 1;
                commit_fpos = fp;
            }
        }

        int5 ccc = {b, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(ccc, cc_idx, (int64)commit_grp, 0, 0, 0, 1, 0);

        int5 oc0 = {0, b, 0, 0, 0};
        int5 oc1 = {64, b, 0, 0, 0};

        if (!commit_found)
        {
            st_f32_as_bf16(oc0, pooled_out, (float64)0.0f);
            st_f32_as_bf16(oc1, pooled_out, (float64)0.0f);
            continue;
        }

        float64 sum0 = 0.0f;
        float64 sum1 = 0.0f;
        const int commit_sm = sm_arr[commit_t];
        for (int m = 0; m < 4; m++)
        {
            const int delta = 3 - m;
            const int in_step_t = commit_t - delta;
            const int target_slot = commit_sm - delta;
            float64 k0, k1;
            if (in_step_t >= 0 && sm_arr[in_step_t] == target_slot)
            {
                int5 kc0 = {0, in_step_t, b, 0, 0};
                int5 kc1 = {64, in_step_t, b, 0, 0};
                k0 = ld_bf16_as_f32(kc0, raw_k);
                k1 = ld_bf16_as_f32(kc1, raw_k);
            }
            else
            {
                int5 rk0 = {0, commit_half + m, commit_blk, 0, 0};
                int5 rk1 = {64, commit_half + m, commit_blk, 0, 0};
                k0 = ld_bf16_as_f32(rk0, raw_key_ring);
                k1 = ld_bf16_as_f32(rk1, raw_key_ring);
            }
            sum0 += k0;
            sum1 += k1;
        }

        const float64 mean0 = round_f32_via_bf16(sum0 * 0.25f);
        const float64 mean1 = round_f32_via_bf16(sum1 * 0.25f);

        // GemmaRMSNorm over 128 elements: (x * rsqrt(mean(x^2) + eps)) * (1 + weight).
        const float64 sq = v_f32_mac_b(mean0, mean0, mean1 * mean1);
        const float64 sum_sq = reduce_add_fast_nolut(sq, xmasks);
        const float64 inv_rms = rsqrt_nolut(sum_sq * (1.0f / 128.0f) + eps);
        const float64 y0 = round_f32_via_bf16((mean0 * inv_rms) * w0_p1);
        const float64 y1 = (mean1 * inv_rms) * w1_p1;

        // Partial NeoX RoPE on lanes 0..63 (lanes 64..127 pass through untouched):
        //   out[0..31]  = y0[0..31]  * cos[0..31] - y0[32..63] * sin[0..31]
        //   out[32..63] = y0[32..63] * cos[0..31] + y0[0..31]  * sin[0..31]
        int5 csc = {0, commit_fpos, 0, 0, 0};
        const float64 cs = ld_bf16_as_f32(csc, cos_sin_cache);
        const float64 cos_dup = v_f32_mov_dual_group_all_b(cs, 0xFFFFFFFFu, 0, 1, 0, 1, TPC_SW_MOV_DG_ALL, cs, 1, 0);
        const float64 sin_dup = v_f32_mov_dual_group_all_b(cs, 0xFFFFFFFFu, 2, 3, 2, 3, TPC_SW_MOV_DG_ALL, cs, 1, 0);
        const float64 y0_swap = v_f32_mov_dual_group_all_b(y0, 0xFFFFFFFFu, 2, 3, 0, 1, TPC_SW_MOV_DG_ALL, y0, 1, 0);
        const float64 sin_signed = v_f32_mov_vb(-sin_dup, 0, sin_dup, is_lo32, 0);
        const float64 y0_rot = v_f32_mac_b(y0_swap, sin_signed, y0 * cos_dup);

        st_f32_as_bf16(oc0, pooled_out, y0_rot);
        st_f32_as_bf16(oc1, pooled_out, y1);
    }
}
