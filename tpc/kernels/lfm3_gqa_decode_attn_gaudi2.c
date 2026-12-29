// SPDX-License-Identifier: Apache-2.0
// Fused Shared-KV GQA Decode Attention (head_dim=128) + Optional Sliding Window + Optional Sigmoid Gate
// on Gaudi2 TPC (for Thin Synapse native decode engine & contiguous KV-cache decode).
//
// Each work item (kv_h, b) processes ALL G = H / H_kv query heads sharing kv_h simultaneously,
// reading each cached (K, V) token ONCE from HBM (G x lower KV bandwidth; 4x for LFM3 H=16/H_kv=4).
// Uses chunked 64-token online FlashDecoding softmax in FP32 with zero SFU LUTs and compact VLM (~12 KiB).
//
// Attends over causal positions p in [start_pos .. q_pos] where:
//   - p < q_pos are read from k_cache/v_cache at slot (p % cache_len)
//   - p == q_pos is read directly from (k_new, v_new) so k_cache/v_cache stays strictly read-only
//     (zero Synapse read-write alias hazards; caller updates cache slot cleanly).
//
// Tensors (TPC dim order, dim0 fastest):
//   q         [H * 128, B]              bf16  (PyTorch [B, H * 128])
//   k_cache   [128, cache_len, H_kv, B] bf16  (PyTorch [B, H_kv, cache_len, 128])
//   v_cache   [128, cache_len, H_kv, B] bf16  (PyTorch [B, H_kv, cache_len, 128])
//   k_new     [H_kv * 128, B]           bf16  (PyTorch [B, H_kv * 128])
//   v_new     [H_kv * 128, B]           bf16  (PyTorch [B, H_kv * 128])
//   positions [B]                       i32   (0-based current token position q_pos)
//   gate      [H, B]                    bf16  (optional per-head gate, ignored when has_gate == 0)
//   out       [H * 128, B]              bf16  (PyTorch [B, H * 128])
//
// Index space: [H_kv, B] (2D). Supports G = H / H_kv in [1, 8].

#include "gaudi2_fp8_common.h"

#define MAX_GQA_GROUP 8

// 64 * 256 B = 16 KiB VLM (zero SFU LUTs -> full 64 KiB VLM available).
static __local__ float64 g_q0[MAX_GQA_GROUP];
static __local__ float64 g_q1[MAX_GQA_GROUP];
static __local__ float64 g_m[MAX_GQA_GROUP];
static __local__ float64 g_l[MAX_GQA_GROUP];
static __local__ float64 g_o0[MAX_GQA_GROUP];
static __local__ float64 g_o1[MAX_GQA_GROUP];
static __local__ float64 g_scores[MAX_GQA_GROUP];
static __local__ float64 g_probs[MAX_GQA_GROUP];

void main(tensor q, tensor k_cache, tensor v_cache, tensor k_new, tensor v_new,
          tensor positions, tensor gate, tensor out,
          float scale, int sliding_window, int has_gate)
{
    const int H = get_dim_size(q, 0) >> 7;
    const int H_kv = get_dim_size(k_new, 0) >> 7;
    const int G = H / H_kv;
    const int cache_len = get_dim_size(k_cache, 1);

    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;

    const uint64 lid = read_lane_id_4b_b();
    const tpc_xor_masks_t xmasks = make_xor_masks_nolut(lid);

    #pragma clang loop unroll(disable)
    for (int b = is_start[1]; b < is_end[1]; b++)
    {
        int5 pc = {b, 0, 0, 0, 0};
        int q_pos = s_i32_ld_g((__global__ int*)gen_addr(pc, positions));
        if (q_pos < 0)
            q_pos = 0;

        int start_pos = 0;
        if (sliding_window > 0 && q_pos >= sliding_window)
            start_pos = q_pos - sliding_window + 1;
        // Clamp history window to cache_len - 1 so cached slots never alias q_pos.
        if (q_pos - start_pos >= cache_len)
            start_pos = q_pos - cache_len + 1;

        float64 sg_row = 1.0f;
        if (has_gate)
        {
            int5 gc = {0, b, 0, 0, 0};
            sg_row = round_f32_via_bf16(sigmoid_zero_lut(ld_bf16_as_f32(gc, gate)));
        }

        #pragma clang loop unroll(disable)
        for (int kv_h = is_start[0]; kv_h < is_end[0]; kv_h++)
        {
            const int h_base = kv_h * G;

            // Load current token (k_new, v_new) once and seed online softmax at p = q_pos.
            int5 kn0 = {kv_h << 7, b, 0, 0, 0};
            int5 kn1 = {(kv_h << 7) + 64, b, 0, 0, 0};
            const float64 kne = ld_bf16_as_f32(kn0, k_new);
            const float64 kno = ld_bf16_as_f32(kn1, k_new);
            const float64 vne = ld_bf16_as_f32(kn0, v_new);
            const float64 vno = ld_bf16_as_f32(kn1, v_new);

            #pragma clang loop unroll(disable)
            for (int g = 0; g < G; g++)
            {
                const int h = h_base + g;
                int5 qc0 = {h << 7, b, 0, 0, 0};
                int5 qc1 = {(h << 7) + 64, b, 0, 0, 0};
                const float64 q0 = ld_bf16_as_f32(qc0, q) * scale;
                const float64 q1 = ld_bf16_as_f32(qc1, q) * scale;
                g_q0[g] = q0;
                g_q1[g] = q1;

                const float64 dot = v_f32_mac_b(q1, kno, q0 * kne);
                g_m[g] = reduce_add_fast_nolut(dot, xmasks);
                g_l[g] = 1.0f;
                g_o0[g] = vne;
                g_o1[g] = vno;
            }

            // Stream historical tokens p in [start_pos, q_pos) in 64-token chunks.
            #pragma clang loop unroll(disable)
            for (int cs = start_pos; cs < q_pos; cs += 64)
            {
                const int rem = q_pos - cs;
                const int cnt = (rem < 64) ? rem : 64;
                const int chunk_slot0 = cs % cache_len;

                #pragma clang loop unroll(disable)
                for (int g = 0; g < G; g++)
                    g_scores[g] = -1e30f;

                // Phase 1: Shared K load feeds all G query heads in the group.
                int slot = chunk_slot0;
                #pragma clang loop unroll(disable)
                for (int j = 0; j < cnt; j++)
                {
                    int5 kc0 = {0, slot, kv_h, b, 0};
                    int5 kc1 = {64, slot, kv_h, b, 0};
                    const float64 k0 = ld_bf16_as_f32(kc0, k_cache);
                    const float64 k1 = ld_bf16_as_f32(kc1, k_cache);
                    const bool64 mj = v_u32_cmp_eq_b(lid, (unsigned int)j);

                    #pragma clang loop unroll(disable)
                    for (int g = 0; g < G; g++)
                    {
                        const float64 dot = v_f32_mac_b(g_q1[g], k1, g_q0[g] * k0);
                        const float64 sc = reduce_add_fast_nolut(dot, xmasks);
                        g_scores[g] = v_f32_mov_vb(sc, 0, g_scores[g], mj, 0);
                    }
                    if (++slot == cache_len)
                        slot = 0;
                }

                // Phase 2: Per-head online softmax rescale (all 64 chunk scores in 1 vector!).
                const bool64 valid_j = v_i32_cmp_less_b((int64)lid, cnt);
                #pragma clang loop unroll(disable)
                for (int g = 0; g < G; g++)
                {
                    const float64 sc = g_scores[g];
                    const float64 chunk_max = reduce_max_fast_nolut(sc, xmasks);
                    const float64 m_old = g_m[g];
                    const float64 m_new = v_f32_max_b(m_old, chunk_max);
                    const float64 alpha = exp_f32_nolut(m_old - m_new);
                    const float64 p_raw = exp_f32_nolut(sc - m_new);
                    const float64 p = v_f32_mov_vb(p_raw, 0, (float64)0.0f, valid_j, 0);
                    const float64 l_chunk = reduce_add_fast_nolut(p, xmasks);
                    g_m[g] = m_new;
                    g_l[g] = v_f32_mac_b(g_l[g], alpha, l_chunk);
                    g_o0[g] = g_o0[g] * alpha;
                    g_o1[g] = g_o1[g] * alpha;
                    g_probs[g] = p;
                }

                // Phase 3: Shared V load accumulates weighted values across all G heads.
                slot = chunk_slot0;
                #pragma clang loop unroll(disable)
                for (int j = 0; j < cnt; j++)
                {
                    int5 vc0 = {0, slot, kv_h, b, 0};
                    int5 vc1 = {64, slot, kv_h, b, 0};
                    const float64 v0 = ld_bf16_as_f32(vc0, v_cache);
                    const float64 v1 = ld_bf16_as_f32(vc1, v_cache);

                    #pragma clang loop unroll(disable)
                    for (int g = 0; g < G; g++)
                    {
                        const float64 pw = v_broadcast_element_f32(g_probs[g], j);
                        g_o0[g] = v_f32_mac_b(v0, pw, g_o0[g]);
                        g_o1[g] = v_f32_mac_b(v1, pw, g_o1[g]);
                    }
                    if (++slot == cache_len)
                        slot = 0;
                }
            }

            // Finalize: normalize by 1/l, apply optional per-head sigmoid gate, store BF16.
            #pragma clang loop unroll(disable)
            for (int g = 0; g < G; g++)
            {
                const int h = h_base + g;
                float64 inv_l = rcp_pos_nolut(g_l[g]);
                if (has_gate)
                    inv_l = inv_l * v_broadcast_element_f32(sg_row, h);
                int5 oc0 = {h << 7, b, 0, 0, 0};
                int5 oc1 = {(h << 7) + 64, b, 0, 0, 0};
                st_f32_as_bf16(oc0, out, g_o0[g] * inv_l);
                st_f32_as_bf16(oc1, out, g_o1[g] * inv_l);
            }
        }
    }
}
