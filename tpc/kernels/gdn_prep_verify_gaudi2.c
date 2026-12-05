// SPDX-License-Identifier: Apache-2.0
// Fused GDN pre-recurrence spec-decode verify kernel on Gaudi2 TPC:
// Replaces ~25 serial PyTorch ops per GDN layer before gdn_verify_f32_gaudi2:
//   1. Gating: decay = exp(neg_exp_A * softplus(a + dt_bias)), beta = sigmoid(b)
//   2. 4-tap FP32 causal conv1d over T = 1 + k tokens with register-resident sliding window
//      and in-place conv_state update (reading from col0 = num_accepted - 1, writing seq[1:])
//   3. SiLU activation (VPU-pipelined zero-LUT, rounded through BF16 to match stock F.silu)
//   4. L2-normalization of Q & K + Q*scale + k.(q*scale) dot product
//   5. Packed kq_out [128, 2 (k, q*scale), H, T, B] & v_out [128, HV, T, B] ready for gdn_verify
//
// Zero VLM, zero SFU LUTs, (H + HV)-way parallel per batch item.
//
// Tensors (TPC dim order, dim0 fastest):
//   packed_qkv   [W, T, B]          bf16  (Q[0..H*128-1], K[H*128..2H*128-1], V[2H*128..W-1])
//   a_in         [HV, T, B]         bf16
//   b_in         [HV, T, B]         bf16
//   neg_exp_A    [HV]               f32
//   dt_bias      [HV]               f32
//   conv_state   [W, L, slots]      bf16  (L = 2 + T; updated in place at conv_rows[b])
//   conv_taps    [W, 4]             f32   (PyTorch [4, W])
//   conv_bias    [W]                f32   (ignored when has_bias == 0)
//   conv_rows    [B]                i32   (row index in conv_state for each request)
//   num_accepted [B]                i32   (1..T; initial conv window starts at num_accepted - 1)
//   kq_out       [128, 2, H, T, B]  f32   (0: k, 1: q * scale)
//   v_out        [128, HV, T, B]    f32
//   decay_out    [HV, T, B]         f32
//   beta_out     [HV, T, B]         f32
//   kqdot_out    [H, T, B]          f32   (k . (q * scale))
//
// Index space: [1, H + HV, B].
#include "gaudi2_fp8_common.h"

#define HEAD_DIM 128

static inline float64 conv4_step_reg(float64 s0, float64 s1, float64 s2, float64 xv,
                                     float64 w0, float64 w1, float64 w2, float64 w3,
                                     float64 bias_v, int has_bias)
{
    float64 acc = s0 * w0;
    acc = v_f32_mac_b(s1, w1, acc);
    acc = v_f32_mac_b(s2, w2, acc);
    acc = v_f32_mac_b(xv, w3, acc);
    if (has_bias)
        acc = acc + bias_v;
    return round_f32_via_bf16(acc);
}

void main(tensor packed_qkv, tensor a_in, tensor b_in, tensor neg_exp_A, tensor dt_bias,
          tensor conv_state, tensor conv_taps, tensor conv_bias, tensor conv_rows, tensor num_accepted,
          tensor kq_out, tensor v_out, tensor decay_out, tensor beta_out, tensor kqdot_out,
          float scale, int has_bias)
{
    const int H = get_dim_size(kqdot_out, 0);
    const int T = get_dim_size(kqdot_out, 1);
    const int HV = get_dim_size(decay_out, 0);
    const int cache_len = get_dim_size(conv_state, 1);
    const int slots = get_dim_size(conv_state, 2);
    const int qk_width = 2 * H * HEAD_DIM;
    const int5 is_start = get_index_space_offset();
    const int5 is_end = get_index_space_size() + is_start;
    const tpc_xor_masks_t xmasks = make_xor_masks_nolut(read_lane_id_4b_b());
    const float64 vscale = scale;

    for (int b = is_start[2]; b < is_end[2]; b++)
    {
        int5 bc = {b, 0, 0, 0, 0};
        int row = s_i32_ld_g((__global int*)gen_addr(bc, conv_rows));
        if (row < 0 || row >= slots)
            row = slots - 1;
        int c0 = s_i32_ld_g((__global int*)gen_addr(bc, num_accepted)) - 1;
        if (c0 < 0)
            c0 = 0;
        else if (c0 > cache_len - 3)
            c0 = cache_len - 3;

        for (int w = is_start[1]; w < is_end[1]; w++)
        {
            if (w == 0)
            {
                int5 pc = {0, 0, 0, 0, 0};
                const float64 dt = v_f32_ld_tnsr_b(pc, dt_bias);
                const float64 nea = v_f32_ld_tnsr_b(pc, neg_exp_A);
                for (int t = 0; t < T; t++)
                {
                    int5 hc = {0, t, b, 0, 0};
                    const float64 av = ld_bf16_as_f32(hc, a_in);
                    const float64 bv = ld_bf16_as_f32(hc, b_in);
                    const float64 sp = softplus_zero_lut(av + dt);
                    const float64 decay = exp_f32_nolut(nea * sp);
                    const float64 beta = round_f32_via_bf16(sigmoid_zero_lut(bv));
                    v_f32_st_tnsr_partial(hc, decay_out, decay, (unsigned short)(HV - 1), 0);
                    v_f32_st_tnsr_partial(hc, beta_out, beta, (unsigned short)(HV - 1), 0);
                }
            }

            if (w < H)
            {
                const int kh = w;
                const int q_col0 = kh * HEAD_DIM;
                const int q_col1 = q_col0 + 64;
                const int k_col0 = (H + kh) * HEAD_DIM;
                const int k_col1 = k_col0 + 64;

                // Load initial 3-tap windows into registers before any in-place writeback.
                int5 sc = {0, 0, row, 0, 0};
                sc[0] = q_col0; sc[1] = c0 + 0; float64 q0_s0 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 1; float64 q0_s1 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 2; float64 q0_s2 = ld_bf16_as_f32(sc, conv_state);

                sc[0] = q_col1; sc[1] = c0 + 0; float64 q1_s0 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 1; float64 q1_s1 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 2; float64 q1_s2 = ld_bf16_as_f32(sc, conv_state);

                sc[0] = k_col0; sc[1] = c0 + 0; float64 k0_s0 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 1; float64 k0_s1 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 2; float64 k0_s2 = ld_bf16_as_f32(sc, conv_state);

                sc[0] = k_col1; sc[1] = c0 + 0; float64 k1_s0 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 1; float64 k1_s1 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 2; float64 k1_s2 = ld_bf16_as_f32(sc, conv_state);

                // Write shifted history cols 0..1 (s1, s2).
                sc[0] = q_col0; sc[1] = 0; st_f32_as_bf16(sc, conv_state, q0_s1); sc[1] = 1; st_f32_as_bf16(sc, conv_state, q0_s2);
                sc[0] = q_col1; sc[1] = 0; st_f32_as_bf16(sc, conv_state, q1_s1); sc[1] = 1; st_f32_as_bf16(sc, conv_state, q1_s2);
                sc[0] = k_col0; sc[1] = 0; st_f32_as_bf16(sc, conv_state, k0_s1); sc[1] = 1; st_f32_as_bf16(sc, conv_state, k0_s2);
                sc[0] = k_col1; sc[1] = 0; st_f32_as_bf16(sc, conv_state, k1_s1); sc[1] = 1; st_f32_as_bf16(sc, conv_state, k1_s2);

                // Load conv taps (constant across t).
                int5 tc = {0, 0, 0, 0, 0};
                tc[0] = q_col0;
                tc[1] = 0; const float64 wq0_0 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 1; const float64 wq0_1 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 2; const float64 wq0_2 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 3; const float64 wq0_3 = v_f32_ld_tnsr_b(tc, conv_taps);
                const float64 bq0 = has_bias ? v_f32_ld_tnsr_b((int5){q_col0, 0, 0, 0, 0}, conv_bias) : 0.0f;

                tc[0] = q_col1;
                tc[1] = 0; const float64 wq1_0 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 1; const float64 wq1_1 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 2; const float64 wq1_2 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 3; const float64 wq1_3 = v_f32_ld_tnsr_b(tc, conv_taps);
                const float64 bq1 = has_bias ? v_f32_ld_tnsr_b((int5){q_col1, 0, 0, 0, 0}, conv_bias) : 0.0f;

                tc[0] = k_col0;
                tc[1] = 0; const float64 wk0_0 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 1; const float64 wk0_1 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 2; const float64 wk0_2 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 3; const float64 wk0_3 = v_f32_ld_tnsr_b(tc, conv_taps);
                const float64 bk0 = has_bias ? v_f32_ld_tnsr_b((int5){k_col0, 0, 0, 0, 0}, conv_bias) : 0.0f;

                tc[0] = k_col1;
                tc[1] = 0; const float64 wk1_0 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 1; const float64 wk1_1 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 2; const float64 wk1_2 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 3; const float64 wk1_3 = v_f32_ld_tnsr_b(tc, conv_taps);
                const float64 bk1 = has_bias ? v_f32_ld_tnsr_b((int5){k_col1, 0, 0, 0, 0}, conv_bias) : 0.0f;

                for (int t = 0; t < T; t++)
                {
                    int5 xc = {0, t, b, 0, 0};
                    xc[0] = q_col0; const float64 xq0 = ld_bf16_as_f32(xc, packed_qkv);
                    xc[0] = q_col1; const float64 xq1 = ld_bf16_as_f32(xc, packed_qkv);
                    xc[0] = k_col0; const float64 xk0 = ld_bf16_as_f32(xc, packed_qkv);
                    xc[0] = k_col1; const float64 xk1 = ld_bf16_as_f32(xc, packed_qkv);

                    sc[1] = 2 + t;
                    sc[0] = q_col0; st_f32_as_bf16(sc, conv_state, xq0);
                    sc[0] = q_col1; st_f32_as_bf16(sc, conv_state, xq1);
                    sc[0] = k_col0; st_f32_as_bf16(sc, conv_state, xk0);
                    sc[0] = k_col1; st_f32_as_bf16(sc, conv_state, xk1);

                    const float64 cq0 = conv4_step_reg(q0_s0, q0_s1, q0_s2, xq0, wq0_0, wq0_1, wq0_2, wq0_3, bq0, has_bias);
                    const float64 cq1 = conv4_step_reg(q1_s0, q1_s1, q1_s2, xq1, wq1_0, wq1_1, wq1_2, wq1_3, bq1, has_bias);
                    const float64 ck0 = conv4_step_reg(k0_s0, k0_s1, k0_s2, xk0, wk0_0, wk0_1, wk0_2, wk0_3, bk0, has_bias);
                    const float64 ck1 = conv4_step_reg(k1_s0, k1_s1, k1_s2, xk1, wk1_0, wk1_1, wk1_2, wk1_3, bk1, has_bias);

                    q0_s0 = q0_s1; q0_s1 = q0_s2; q0_s2 = xq0;
                    q1_s0 = q1_s1; q1_s1 = q1_s2; q1_s2 = xq1;
                    k0_s0 = k0_s1; k0_s1 = k0_s2; k0_s2 = xk0;
                    k1_s0 = k1_s1; k1_s1 = k1_s2; k1_s2 = xk1;

                    const float64_quad_t sv = silu_fast_bf16_x4(cq0, cq1, ck0, ck1);
                    const float64 q0 = round_f32_via_bf16(sv.v0);
                    const float64 q1 = round_f32_via_bf16(sv.v1);
                    const float64 k0 = round_f32_via_bf16(sv.v2);
                    const float64 k1 = round_f32_via_bf16(sv.v3);

                    const float64 q_sq = v_f32_mac_b(q1, q1, q0 * q0);
                    const float64 k_sq = v_f32_mac_b(k1, k1, k0 * k0);
                    const float64_pair_t norms = reduce_add_pair_nolut(q_sq, k_sq, xmasks);
                    const float64 q_inv = rsqrt_nolut(norms.v1 + 1e-6f) * vscale;
                    const float64 k_inv = rsqrt_nolut(norms.v2 + 1e-6f);

                    const float64 qn0 = q0 * q_inv;
                    const float64 qn1 = q1 * q_inv;
                    const float64 kn0 = k0 * k_inv;
                    const float64 kn1 = k1 * k_inv;

                    // kq_out [128, 2 (0:k, 1:q*scale), H, T, B]
                    int5 kc0 = {0, 0, kh, t, b}, kc1 = {64, 0, kh, t, b};
                    int5 qc0 = {0, 1, kh, t, b}, qc1 = {64, 1, kh, t, b};
                    v_f32_st_tnsr(kc0, kq_out, kn0);
                    v_f32_st_tnsr(kc1, kq_out, kn1);
                    v_f32_st_tnsr(qc0, kq_out, qn0);
                    v_f32_st_tnsr(qc1, kq_out, qn1);

                    const float64 dot_v = reduce_add_fast_nolut(v_f32_mac_b(kn1, qn1, kn0 * qn0), xmasks);
                    int5 dc = {kh, t, b, 0, 0};
                    v_f32_st_tnsr_partial(dc, kqdot_out, dot_v, 0, 0);
                }
            }
            else
            {
                const int vh = w - H;
                const int v_col0 = qk_width + vh * HEAD_DIM;
                const int v_col1 = v_col0 + 64;

                int5 sc = {0, 0, row, 0, 0};
                sc[0] = v_col0; sc[1] = c0 + 0; float64 v0_s0 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 1; float64 v0_s1 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 2; float64 v0_s2 = ld_bf16_as_f32(sc, conv_state);

                sc[0] = v_col1; sc[1] = c0 + 0; float64 v1_s0 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 1; float64 v1_s1 = ld_bf16_as_f32(sc, conv_state);
                sc[1] = c0 + 2; float64 v1_s2 = ld_bf16_as_f32(sc, conv_state);

                sc[0] = v_col0; sc[1] = 0; st_f32_as_bf16(sc, conv_state, v0_s1); sc[1] = 1; st_f32_as_bf16(sc, conv_state, v0_s2);
                sc[0] = v_col1; sc[1] = 0; st_f32_as_bf16(sc, conv_state, v1_s1); sc[1] = 1; st_f32_as_bf16(sc, conv_state, v1_s2);

                int5 tc = {0, 0, 0, 0, 0};
                tc[0] = v_col0;
                tc[1] = 0; const float64 wv0_0 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 1; const float64 wv0_1 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 2; const float64 wv0_2 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 3; const float64 wv0_3 = v_f32_ld_tnsr_b(tc, conv_taps);
                const float64 bv0 = has_bias ? v_f32_ld_tnsr_b((int5){v_col0, 0, 0, 0, 0}, conv_bias) : 0.0f;

                tc[0] = v_col1;
                tc[1] = 0; const float64 wv1_0 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 1; const float64 wv1_1 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 2; const float64 wv1_2 = v_f32_ld_tnsr_b(tc, conv_taps);
                tc[1] = 3; const float64 wv1_3 = v_f32_ld_tnsr_b(tc, conv_taps);
                const float64 bv1 = has_bias ? v_f32_ld_tnsr_b((int5){v_col1, 0, 0, 0, 0}, conv_bias) : 0.0f;

                for (int t = 0; t < T; t++)
                {
                    int5 xc = {0, t, b, 0, 0};
                    xc[0] = v_col0; const float64 xv0 = ld_bf16_as_f32(xc, packed_qkv);
                    xc[0] = v_col1; const float64 xv1 = ld_bf16_as_f32(xc, packed_qkv);

                    sc[1] = 2 + t;
                    sc[0] = v_col0; st_f32_as_bf16(sc, conv_state, xv0);
                    sc[0] = v_col1; st_f32_as_bf16(sc, conv_state, xv1);

                    const float64 cv0 = conv4_step_reg(v0_s0, v0_s1, v0_s2, xv0, wv0_0, wv0_1, wv0_2, wv0_3, bv0, has_bias);
                    const float64 cv1 = conv4_step_reg(v1_s0, v1_s1, v1_s2, xv1, wv1_0, wv1_1, wv1_2, wv1_3, bv1, has_bias);

                    v0_s0 = v0_s1; v0_s1 = v0_s2; v0_s2 = xv0;
                    v1_s0 = v1_s1; v1_s1 = v1_s2; v1_s2 = xv1;

                    const float64_pair_t sv = silu_fast_bf16_x2(cv0, cv1);
                    int5 vc0 = {0, vh, t, b, 0}, vc1 = {64, vh, t, b, 0};
                    v_f32_st_tnsr(vc0, v_out, round_f32_via_bf16(sv.v1));
                    v_f32_st_tnsr(vc1, v_out, round_f32_via_bf16(sv.v2));
                }
            }
        }
    }
}
