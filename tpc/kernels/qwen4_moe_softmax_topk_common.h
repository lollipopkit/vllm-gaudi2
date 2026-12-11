// SPDX-License-Identifier: Apache-2.0
// Fused zero-LUT Qwen4 MoE router softmax + top-K + renorm on Gaudi2 TPC.
//
// Computes:
//   topk_ids     = topk(logits, topK, largest=True, sorted=True)  (lowest-id tie-break)
//   topk_weights = softmax(logits[topk_ids])
//                = exp(logits[topk_ids] - logits[topk_ids[0]]) / sum_k exp(...)
//
// Mathematical equivalence to softmax(logits, f32) -> topk -> renorm:
//   exp() is strictly monotonic, so argmax(softmax(x)) == argmax(x), and the global
//   softmax partition function cancels identically in top-K renormalization. Computing
//   exp_f32_nolut ONCE on the single top-K vector avoids 4x exp evaluations, keeps
//   0 bytes of static VLM, and uses ZERO SFU LUTs.
//
// Tensors (TPC dim order, dim0 fastest):
//   logits       [E, B] bf16 or f32   (PyTorch [B, E], E in {64, 128, 192, 256})
//   topk_ids     [topK, B] i32        (PyTorch [B, topK], 1 <= topK <= 16)
//   topk_weights [topK, B] f32        (PyTorch [B, topK])
//
// Index space: [1, B] (rank-2, FCD-reduction pattern for clean SRAM slicing).
#pragma once

#include "gaudi2_fp8_common.h"

typedef struct
{
    float64 val;
    int64 idx;
} tpc_argmax_pair_t;

static inline tpc_argmax_pair_t argmax_pair_merge_step(tpc_argmax_pair_t a, float64 v2, int64 i2)
{
    // Exact lowest-id tie-break: take candidate 2 iff (v2 > a.val) || (v2 == a.val && i2 < a.idx).
    const bool64 gt = v_f32_cmp_grt_b(v2, a.val);
    const bool64 eq = v_f32_cmp_eq_b(v2, a.val);
    const bool64 lt = v_i32_cmp_less_b(i2, a.idx);
    const bool64 take = gt | (eq & lt);
    a.val = v_f32_mov_vb(v2, 0, a.val, take, 0);
    a.idx = v_i32_mov_vb(i2, 0, a.idx, take, 0);
    return a;
}

static inline tpc_argmax_pair_t reduce_argmax_pair_nolut(tpc_argmax_pair_t a, tpc_xor_masks_t m)
{
    // Single 6-step zero-LUT butterfly carrying (val, idx) in parallel.
    {
        const float64 v2 = v_f32_mov_dual_group_all_b(a.val, 0xFFFFFFFFu, 1, 0, 3, 2, TPC_SW_MOV_DG_ALL, a.val, 1, 0);
        const int64 i2 = v_i32_mov_dual_group_all_b(a.idx, 0xFFFFFFFFu, 1, 0, 3, 2, TPC_SW_MOV_DG_ALL, a.idx, 1, 0);
        a = argmax_pair_merge_step(a, v2, i2);
    }
    {
        const float64 v2 = v_f32_mov_dual_group_all_b(a.val, 0xFFFFFFFFu, 2, 3, 0, 1, TPC_SW_MOV_DG_ALL, a.val, 1, 0);
        const int64 i2 = v_i32_mov_dual_group_all_b(a.idx, 0xFFFFFFFFu, 2, 3, 0, 1, TPC_SW_MOV_DG_ALL, a.idx, 1, 0);
        a = argmax_pair_merge_step(a, v2, i2);
    }
    {
        const float64 v2 = v_f32_mov_group_b(a.val, 0xFFFFFFFFu, TPC_SW_MOV_G_ALL, a.val, 1, 0);
        const int64 i2 = v_i32_mov_group_b(a.idx, 0xFFFFFFFFu, TPC_SW_MOV_G_ALL, a.idx, 1, 0);
        a = argmax_pair_merge_step(a, v2, i2);
    }
    {
        const float64 v2 = v_f32_shuffle_b(a.val, m.m4, 0, a.val, 1, 0);
        const int64 i2 = v_i32_shuffle_b(a.idx, m.m4, 0, a.idx, 1, 0);
        a = argmax_pair_merge_step(a, v2, i2);
    }
    {
        const float64 v2 = v_f32_shuffle_b(a.val, m.m2, 0, a.val, 1, 0);
        const int64 i2 = v_i32_shuffle_b(a.idx, m.m2, 0, a.idx, 1, 0);
        a = argmax_pair_merge_step(a, v2, i2);
    }
    {
        const float64 v2 = v_f32_shuffle_b(a.val, m.m1, 0, a.val, 1, 0);
        const int64 i2 = v_i32_shuffle_b(a.idx, m.m1, 0, a.idx, 1, 0);
        a = argmax_pair_merge_step(a, v2, i2);
    }
    return a;
}

#ifdef HAS_TOKEN_MASK
void main(tensor logits, tensor token_mask_u8, tensor topk_ids, tensor topk_weights, int topK)
#else
void main(tensor logits, tensor topk_ids, tensor topk_weights, int topK)
#endif
{
    const int E = get_dim_size(logits, 0);
    const int nVec = E >> 6;  // 1..4 (E in {64, 128, 192, 256})
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    const uint64 lid_u = read_lane_id_4b_b();
    const int64 lane_i32 = (int64)lid_u;
    const bool64 valid_k = v_i32_cmp_less_b(lane_i32, topK);
    const tpc_xor_masks_t xmasks = make_xor_masks_nolut(lid_u);

    for (int b = is_start[1]; b < is_end[1]; b++)
    {
#ifdef HAS_TOKEN_MASK
        int5 mc = {b, 0, 0, 0, 0};
        if (s_u8_ld_g((__global__ unsigned char*)gen_addr(mc, token_mask_u8)) == 0)
        {
            int5 oc = {0, b, 0, 0, 0};
            v_i32_st_tnsr_partial(oc, topk_ids, (int64)(-1), topK - 1, 0, 0, 1, 0);
            v_f32_st_tnsr_partial(oc, topk_weights, (float64)0.0f, topK - 1, 0, 0, 1, 0);
            continue;
        }
#endif
        float64 lg[4];
        for (int v = 0; v < nVec; v++)
        {
            int5 lc = {v << 6, b, 0, 0, 0};
#if LOGITS_IS_BF16
            lg[v] = ld_bf16_as_f32(lc, logits);
#else
            lg[v] = v_f32_ld_tnsr_b(lc, logits);
#endif
        }

        int64 out_ids_v = 0;
        float64 sel_lg_v = 0.0f;
        float64 top0_val = 0.0f;
        union {
            uint64 u;
            float64 f;
        } neg_inf_v;
        neg_inf_v.u = (uint64)0xFF800000u;

        #pragma clang loop unroll(disable)
        for (int k = 0; k < topK; k++)
        {
            // Ascending v guarantees strictly increasing expert indices, so > gives exact lowest-id tie-break.
            tpc_argmax_pair_t best = {lg[0], lane_i32};
            for (int v = 1; v < nVec; v++)
            {
                const bool64 take = v_f32_cmp_grt_b(lg[v], best.val);
                best.val = v_f32_mov_vb(lg[v], 0, best.val, take, 0);
                best.idx = v_i32_mov_vb(lane_i32 + (v << 6), 0, best.idx, take, 0);
            }
            best = reduce_argmax_pair_nolut(best, xmasks);

            for (int v = 0; v < nVec; v++)
                lg[v] = v_f32_mov_vb(neg_inf_v.f, 0, lg[v], v_i32_cmp_eq_b(lane_i32 + (v << 6), best.idx), 0);

            if (k == 0)
                top0_val = best.val;

            const bool64 is_k = v_i32_cmp_eq_b(lane_i32, k);
            out_ids_v = v_i32_mov_vb(best.idx, 0, out_ids_v, is_k, 0);
            sel_lg_v = v_f32_mov_vb(best.val, 0, sel_lg_v, is_k, 0);
        }

        // Single zero-LUT exp + renorm over the topK selected logits.
        const float64 diff = sel_lg_v - top0_val;
        const float64 exp_raw = exp_f32_nolut(diff);
        const bool64 keep = valid_k & v_f32_cmp_geq_b(diff, -87.0f);
        const float64 exp_v = v_f32_mov_vb(0.0f, 0, exp_raw, keep, 1);
        const float64 sum_exp = v_f32_max_b(reduce_add_fast_nolut(exp_v, xmasks), 1e-30f);
        const float64 weights_v = exp_v * rcp_pos_nolut(sum_exp);

        int5 oc = {0, b, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, topk_ids, out_ids_v, topK - 1, 0, 0, 1, 0);
        v_f32_st_tnsr_partial(oc, topk_weights, weights_v, topK - 1, 0, 0, 1, 0);
    }
}
