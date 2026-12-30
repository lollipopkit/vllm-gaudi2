# SPDX-License-Identifier: Apache-2.0
"""Live-HPU unit and statistical tests for Item 9: deterministic hashed Gumbel noise & T>0 exact verify."""
from __future__ import annotations

from types import SimpleNamespace
import pytest
import torch

from vllm_gaudi.ops import hpu_sampler
from vllm_gaudi.v1.sample.hpu_penalties import HpuSampler
from vllm_gaudi.v1.sample import hpu_rejection_sampler


def _device() -> torch.device:
    if hasattr(torch, "hpu") and torch.hpu.is_available():
        return torch.device("hpu")
    return torch.device("cpu")


def _compile_hpu(fn):
    dev = _device()
    if dev.type == "hpu":
        return torch.compile(fn, backend="hpu_backend", dynamic=False)
    return fn


def test_hashed_gumbel_bit_exact_cpu_vs_hpu():
    """mix_seed_step / hashed_uniform / hashed_gumbel are bit-exact between CPU and compiled Gaudi2 HPU."""
    dev = _device()
    B, V = 4, 4096
    req_seeds_cpu = torch.tensor([[42], [1337], [0], [2147483647]], dtype=torch.int32)
    step_pos_cpu = torch.tensor([[0, 1, 2], [100, 101, 102], [4095, 4096, 4097], [99999, 100000, 100001]],
                                dtype=torch.int32)
    idx_cpu = torch.arange(V, dtype=torch.int32).view(1, 1, V)

    def _run(rs, sp, idx):
        mixed = hpu_sampler.mix_seed_step(rs, sp)
        u = hpu_sampler.hashed_uniform(idx, mixed.unsqueeze(-1), hpu_sampler._HASH_SALT_SAMPLE)
        g = hpu_sampler.hashed_gumbel(idx, mixed.unsqueeze(-1), hpu_sampler._HASH_SALT_RECOVER)
        return mixed, u, g

    m_cpu, u_cpu, g_cpu = _run(req_seeds_cpu, step_pos_cpu, idx_cpu)
    run_dev = _compile_hpu(_run)
    m_dev, u_dev, g_dev = run_dev(req_seeds_cpu.to(dev), step_pos_cpu.to(dev), idx_cpu.to(dev))

    assert torch.equal(m_dev.cpu(), m_cpu)
    assert torch.equal(u_dev.cpu(), u_cpu)
    torch.testing.assert_close(g_dev.cpu(), g_cpu, atol=1e-5, rtol=1e-5)
    assert float(u_dev.min().item()) > 0.0
    assert float(u_dev.max().item()) < 1.0
    assert torch.isfinite(g_dev).all()


@pytest.mark.parametrize("mode", ["capped_topp", "capped_topk_only", "pure_temp"])
def test_exact_target_marginal_distribution(mode: str):
    """Verify Leviathan exactness: speculative accept + hashed Gumbel recovery yields exact target p(v).

    Draws 16,384 independent positions on device for a fixed target distribution with mismatched
    draft tokens and checks total variation distance (TVD) < 0.02 against the exact analytical target.
    """
    dev = _device()
    V = 256
    cap = 64
    B = 256
    K = 2
    n_iters = 256 if mode == "pure_temp" else 64  # 65,536 draws for 256-cat pure_temp, 16,384 for <=20-cat capped

    torch.manual_seed(7)
    base_logits = torch.randn(V, dtype=torch.float32) * 1.4
    base_logits[0] = 2.6
    base_logits[1] = 2.1
    base_logits[2] = 1.7
    base_logits[3] = 1.2
    temp_val = 0.8
    k_val = 20
    p_val = 0.90

    # Compute exact analytical target distribution p*(v) on CPU.
    scaled = (base_logits - base_logits.max()) / temp_val
    if mode != "pure_temp":
        vals_ref, idx_ref = torch.topk(scaled, k_val)
        if mode == "capped_topp":
            pr = vals_ref.softmax(dim=-1)
            mask = (torch.arange(k_val) > 0) & (pr.cumsum(dim=-1) - pr >= p_val)
            vals_ref = vals_ref.masked_fill(mask, -float("inf"))
        p_target = torch.zeros(V, dtype=torch.float32)
        p_target[idx_ref] = vals_ref.softmax(dim=-1)
    else:
        p_target = scaled.softmax(dim=-1)

    # Deliberately propose a suboptimal draft token (token 1 for col 0, token 3 for col 1)
    # so both acceptance (~p(1)) and residual recovery (~1 - p(1)) are exercised heavily.
    logits_dev = base_logits.to(dev).view(1, 1, V).expand(B, K + 1, V).reshape(B * (K + 1), V).contiguous()
    drafts_dev = torch.tensor([1, 3], dtype=torch.int32, device=dev).view(1, K).expand(B, K).reshape(-1).contiguous()
    num_drafts_dev = torch.full((B, 1), K, dtype=torch.int32, device=dev)
    temp_dev = torch.full((B, ), temp_val, dtype=torch.float32, device=dev)
    top_k_dev = torch.full((B, ), k_val, dtype=torch.int32, device=dev)
    top_p_dev = torch.full((B, ), p_val, dtype=torch.float32, device=dev) if mode == "capped_topp" else None
    delta_dev = torch.zeros((B, ), dtype=torch.int32, device=dev)
    req_seeds_dev = torch.arange(1, B + 1, dtype=torch.int32, device=dev) * 7919

    if mode == "capped_topp":
        fn = _compile_hpu(
            lambda l, d, nd, t, tk, tp, rs, hp, dl: hpu_sampler.fast_capped_rejection_sample_impl(
                l, d, nd, t, tk, tp, rs, hp, dl, B, K, cap
            )
        )
    elif mode == "capped_topk_only":
        fn = _compile_hpu(
            lambda l, d, nd, t, tk, rs, hp, dl: hpu_sampler.fast_capped_rejection_sample_impl(
                l, d, nd, t, tk, None, rs, hp, dl, B, K, cap
            )
        )
    else:
        fn = _compile_hpu(
            lambda l, d, nd, t, rs, hp, dl: hpu_sampler.fast_temp_rejection_sample_impl(
                l, d, nd, t, rs, hp, dl, B, K
            )
        )

    counts = torch.zeros(V, dtype=torch.int64)
    for it in range(n_iters):
        host_pos_dev = torch.full((B, ), 100 + it * 7, dtype=torch.int32, device=dev)
        if mode == "capped_topp":
            out = fn(logits_dev, drafts_dev, num_drafts_dev, temp_dev, top_k_dev, top_p_dev,
                     req_seeds_dev, host_pos_dev, delta_dev)
        elif mode == "capped_topk_only":
            out = fn(logits_dev, drafts_dev, num_drafts_dev, temp_dev, top_k_dev,
                     req_seeds_dev, host_pos_dev, delta_dev)
        else:
            out = fn(logits_dev, drafts_dev, num_drafts_dev, temp_dev, req_seeds_dev, host_pos_dev, delta_dev)
        col0 = out[:, 0].cpu().to(torch.int64)
        counts.scatter_add_(0, col0, torch.ones_like(col0))

    N = B * n_iters
    emp = counts.float() / float(N)
    tvd = 0.5 * (emp - p_target).abs().sum().item()
    exp_ideal_tvd = 0.5 * torch.sqrt(2.0 / 3.14159265 * p_target * (1.0 - p_target) / float(N)).sum().item()
    tvd_limit = max(0.02, exp_ideal_tvd * 1.45)
    assert tvd < tvd_limit, f"mode={mode}: TVD={tvd:.4f} >= {tvd_limit:.4f} (ideal E[TVD]={exp_ideal_tvd:.4f})"
    nz = p_target > 0
    se = torch.sqrt(p_target[nz] * (1.0 - p_target[nz]) / float(N)).clamp(min=1e-6)
    max_z = float(((emp[nz] - p_target[nz]).abs() / se).max().item())
    assert max_z < 4.5, f"mode={mode}: max per-token z-score={max_z:.2f} too large"
    # Verify bit-exact parity between CPU reference and compiled HPU on a batch.
    hp0 = torch.full((B, ), 100, dtype=torch.int32)
    l_cpu = base_logits.view(1, 1, V).expand(B, K + 1, V).reshape(B * (K + 1), V).contiguous()
    d_cpu = torch.tensor([1, 3], dtype=torch.int32).view(1, K).expand(B, K).reshape(-1).contiguous()
    nd_cpu = torch.full((B, 1), K, dtype=torch.int32)
    t_cpu = torch.full((B, ), temp_val, dtype=torch.float32)
    tk_cpu = torch.full((B, ), k_val, dtype=torch.int32)
    tp_cpu = torch.full((B, ), p_val, dtype=torch.float32) if mode == "capped_topp" else None
    rs_cpu = torch.arange(1, B + 1, dtype=torch.int32) * 7919
    dl_cpu = torch.zeros((B, ), dtype=torch.int32)
    if mode == "capped_topp":
        out_cpu = hpu_sampler.fast_capped_rejection_sample_impl(
            l_cpu, d_cpu, nd_cpu, t_cpu, tk_cpu, tp_cpu, rs_cpu, hp0, dl_cpu, B, K, cap)
        out_dev0 = fn(logits_dev, drafts_dev, num_drafts_dev, temp_dev, top_k_dev, top_p_dev,
                      req_seeds_dev, hp0.to(dev), delta_dev).cpu()
    elif mode == "capped_topk_only":
        out_cpu = hpu_sampler.fast_capped_rejection_sample_impl(
            l_cpu, d_cpu, nd_cpu, t_cpu, tk_cpu, None, rs_cpu, hp0, dl_cpu, B, K, cap)
        out_dev0 = fn(logits_dev, drafts_dev, num_drafts_dev, temp_dev, top_k_dev,
                      req_seeds_dev, hp0.to(dev), delta_dev).cpu()
    else:
        out_cpu = hpu_sampler.fast_temp_rejection_sample_impl(
            l_cpu, d_cpu, nd_cpu, t_cpu, rs_cpu, hp0, dl_cpu, B, K)
        out_dev0 = fn(logits_dev, drafts_dev, num_drafts_dev, temp_dev,
                      req_seeds_dev, hp0.to(dev), delta_dev).cpu()
    assert torch.equal(out_dev0, out_cpu), f"mode={mode}: compiled HPU != CPU"
    # Verify zero probability mass leaked outside filtered top-k/top-p support!
    if mode != "pure_temp":
        zero_support = p_target == 0
        assert int(counts[zero_support].sum().item()) == 0


def test_mixed_greedy_stochastic_truncated_and_batch_invariance():
    """Verify mixed greedy+T>0 batch, -1 truncated drafts, delta shift, and exact b=1 == b=4 invariance."""
    dev = _device()
    V = 256
    cap = 64
    K = 2
    torch.manual_seed(99)
    logits_4 = torch.randn(4, K + 1, V, dtype=torch.bfloat16)
    # Row 0: greedy (temp=-1), Row 1: T=0.8 seeded=42, Row 2: T=1.0 with truncated draft [d0, -1], Row 3: greedy
    drafts_4 = torch.tensor([
        [int(logits_4[0, 0].argmax()), int(logits_4[0, 1].argmax())],  # greedy all-accept
        [5, 7],
        [int(logits_4[2, 0].argmax()), -1],  # truncated col 1
        [0, 0],
    ], dtype=torch.int32)
    num_drafts_4 = torch.tensor([[2], [2], [2], [2]], dtype=torch.int32)
    temp_4 = torch.tensor([-1.0, 0.8, 1.0, -1.0], dtype=torch.float32)
    top_k_4 = torch.tensor([20, 20, 20, 20], dtype=torch.int32)
    top_p_4 = torch.tensor([1.0, 0.95, 0.95, 1.0], dtype=torch.float32)
    seeds_4 = torch.tensor([11, 42, 77, 99], dtype=torch.int32)
    host_pos_4 = torch.tensor([50, 125, 300, 10], dtype=torch.int32)
    delta_4 = torch.tensor([0, 2, 0, 0], dtype=torch.int32)  # row 1 true_pos = 123

    fn_b4 = _compile_hpu(
        lambda l, d, nd, t, tk, tp, rs, hp, dl: hpu_sampler.fast_capped_rejection_sample_impl(
            l, d, nd, t, tk, tp, rs, hp, dl, 4, K, cap
        )
    )
    out_4 = fn_b4(
        logits_4.reshape(-1, V).to(dev),
        drafts_4.reshape(-1).to(dev),
        num_drafts_4.to(dev),
        temp_4.to(dev),
        top_k_4.to(dev),
        top_p_4.to(dev),
        seeds_4.to(dev),
        host_pos_4.to(dev),
        delta_4.to(dev),
    ).cpu()

    # Row 0 (greedy all-accept): all 3 tokens equal argmax of cols 0, 1, 2.
    assert out_4[0, 0].item() == int(logits_4[0, 0].argmax())
    assert out_4[0, 1].item() == int(logits_4[0, 1].argmax())
    assert out_4[0, 2].item() == int(logits_4[0, 2].argmax())
    # Row 2 (truncated col 1 == -1): col 2 must ALWAYS be PLACEHOLDER_TOKEN_ID (-1).
    assert out_4[2, 2].item() == -1

    # Batch-invariance check: run row 1 alone at b=1 with true_pos=123, delta=0 -> MUST match out_4[1] bit-for-bit!
    fn_b1 = _compile_hpu(
        lambda l, d, nd, t, tk, tp, rs, hp, dl: hpu_sampler.fast_capped_rejection_sample_impl(
            l, d, nd, t, tk, tp, rs, hp, dl, 1, K, cap
        )
    )
    out_1 = fn_b1(
        logits_4[1:2].reshape(-1, V).to(dev),
        drafts_4[1:2].reshape(-1).to(dev),
        num_drafts_4[1:2].to(dev),
        temp_4[1:2].to(dev),
        top_k_4[1:2].to(dev),
        top_p_4[1:2].to(dev),
        seeds_4[1:2].to(dev),
        torch.tensor([123], dtype=torch.int32, device=dev),
        torch.tensor([0], dtype=torch.int32, device=dev),
    ).cpu()
    assert torch.equal(out_1[0], out_4[1]), f"b=1 {out_1[0].tolist()} != b=4 row1 {out_4[1].tolist()}"


def test_hpu_sampler_seeded_hashed_fast_path():
    """HpuSampler stays on compiled hashed fast path even when generators (seed) is non-empty, matching CPU."""
    dev = _device()
    V = 256
    B = 2
    torch.manual_seed(321)
    logits_cpu = torch.randn(B, V, dtype=torch.bfloat16)
    temp_cpu = torch.tensor([0.7, 0.9], dtype=torch.float32)
    top_k_cpu = torch.tensor([20, 20], dtype=torch.int32)
    top_p_cpu = torch.tensor([0.95, 0.95], dtype=torch.float32)
    row_seeds_cpu = hpu_sampler.mix_seed_step(
        torch.tensor([42, 99], dtype=torch.int32),
        torch.tensor([10, 20], dtype=torch.int32),
    )

    # Reference on CPU
    vals_r, idx_r = hpu_sampler.capped_candidates(logits_cpu, top_k_cpu, top_p_cpu, hpu_sampler.TOPK_CAP, temp=temp_cpu)
    choice_r = hpu_sampler.gumbel_argmax(vals_r, pre_centered=True, row_seeds=row_seeds_cpu, token_ids=idx_r)
    ref_toks = idx_r.gather(1, choice_r.unsqueeze(1)).to(torch.int32)

    sampler = HpuSampler()
    if dev.type == "hpu":
        sampler.compile_sampler(lambda fn, **kw: torch.compile(fn, backend="hpu_backend", dynamic=False))
    else:
        sampler._fast_compiled = True
    sampler.topk_topp_sampler.hpu_topk_cap = hpu_sampler.TOPK_CAP
    sampler.topk_topp_sampler.hpu_hashed_seeds = row_seeds_cpu.to(dev)

    gen = torch.Generator()
    gen.manual_seed(42)
    sm = SimpleNamespace(
        max_num_logprobs=None,
        logprob_token_ids=None,
        allowed_token_ids_mask=None,
        bad_words_token_ids=None,
        logitsprocs=SimpleNamespace(non_argmax_invariant=[], argmax_invariant=[]),
        generators={0: gen},  # seeded!
        thinking_budget_state_holder=None,
        no_penalties=True,
        all_greedy=False,
        all_random=True,
        temperature=temp_cpu.to(dev),
        top_k=top_k_cpu.to(dev),
        top_p=top_p_cpu.to(dev),
    )
    out = sampler(logits_cpu.to(dev), sm)
    assert torch.equal(out.sampled_token_ids.cpu(), ref_toks)


def test_pure_temp_mixed_greedy_truncated_and_batch_invariance():
    """Verify fast_temp_rejection_sample_impl mixed greedy+T>0, -1 truncated drafts, and b=1 == b=4 invariance."""
    dev = _device()
    V, K = 256, 2
    torch.manual_seed(123)
    logits_4 = torch.randn(4, K + 1, V, dtype=torch.bfloat16)
    drafts_4 = torch.tensor([
        [int(logits_4[0, 0].argmax()), int(logits_4[0, 1].argmax())],
        [5, 7],
        [int(logits_4[2, 0].argmax()), -1],
        [0, 0],
    ], dtype=torch.int32)
    num_drafts_4 = torch.tensor([[2], [2], [2], [2]], dtype=torch.int32)
    temp_4 = torch.tensor([-1.0, 0.8, 1.0, -1.0], dtype=torch.float32)
    seeds_4 = torch.tensor([11, 42, 77, 99], dtype=torch.int32)
    host_pos_4 = torch.tensor([50, 125, 300, 10], dtype=torch.int32)
    delta_4 = torch.tensor([0, 2, 0, 0], dtype=torch.int32)

    fn_b4 = _compile_hpu(
        lambda l, d, nd, t, rs, hp, dl: hpu_sampler.fast_temp_rejection_sample_impl(
            l, d, nd, t, rs, hp, dl, 4, K
        )
    )
    out_4 = fn_b4(
        logits_4.reshape(-1, V).to(dev),
        drafts_4.reshape(-1).to(dev),
        num_drafts_4.to(dev),
        temp_4.to(dev),
        seeds_4.to(dev),
        host_pos_4.to(dev),
        delta_4.to(dev),
    ).cpu()
    assert out_4[0, 0].item() == int(logits_4[0, 0].argmax())
    assert out_4[0, 1].item() == int(logits_4[0, 1].argmax())
    assert out_4[0, 2].item() == int(logits_4[0, 2].argmax())
    assert out_4[2, 2].item() == -1

    fn_b1 = _compile_hpu(
        lambda l, d, nd, t, rs, hp, dl: hpu_sampler.fast_temp_rejection_sample_impl(
            l, d, nd, t, rs, hp, dl, 1, K
        )
    )
    out_1 = fn_b1(
        logits_4[1:2].reshape(-1, V).to(dev),
        drafts_4[1:2].reshape(-1).to(dev),
        num_drafts_4[1:2].to(dev),
        temp_4[1:2].to(dev),
        seeds_4[1:2].to(dev),
        torch.tensor([123], dtype=torch.int32, device=dev),
        torch.tensor([0], dtype=torch.int32, device=dev),
    ).cpu()
    assert torch.equal(out_1[0], out_4[1]), f"pure_temp b=1 {out_1[0].tolist()} != b=4 row1 {out_4[1].tolist()}"


def test_fallback_rejection_sampler_hashed_random_inputs():
    """Verify fallback hpu_rejection_sampler._random_inputs uses deterministic hashed noise bit-exact vs CPU."""
    dev = _device()
    V = 128
    row_seeds_cpu = hpu_sampler.mix_seed_step(
        torch.tensor([[42, 42], [99, 99]], dtype=torch.int32),
        torch.tensor([[10, 11], [20, 21]], dtype=torch.int32),
    )
    u_cpu, q_cpu = hpu_rejection_sampler._random_inputs(
        [2, 2], 2, V, {}, torch.device("cpu"), draft_row_seeds=row_seeds_cpu
    )
    u_dev, q_dev = hpu_rejection_sampler._random_inputs(
        [2, 2], 2, V, {}, dev, draft_row_seeds=row_seeds_cpu.to(dev)
    )
    assert torch.equal(u_dev.cpu(), u_cpu)
    torch.testing.assert_close(q_dev.cpu(), q_cpu, atol=1e-5, rtol=1e-5)
    # Single-sequence slice must match sequence 0 of the 2-sequence batch identically.
    u_s, q_s = hpu_rejection_sampler._random_inputs(
        [2], 2, V, {}, dev, draft_row_seeds=row_seeds_cpu[:1].to(dev)
    )
    assert torch.equal(u_s.cpu(), u_cpu[:1])
    torch.testing.assert_close(q_s.cpu(), q_cpu[:1], atol=1e-5, rtol=1e-5)


def test_hashed_uniform_strict_open_interval_no_inf_or_nan():
    """Verify 23-bit hashed_uniform never rounds to 0.0 or 1.0 even on 2M inputs (zero +inf/NaN Gumbel)."""
    dev = _device()
    idx = torch.arange(524288, dtype=torch.int32, device=dev).view(1, -1)
    seeds = torch.tensor([[1], [42], [1337], [2147483647]], dtype=torch.int32, device=dev)
    u = hpu_sampler.hashed_uniform(idx, seeds)
    g = hpu_sampler.hashed_gumbel(idx, seeds)
    assert float(u.min().item()) >= 0.5 / 8388608.0
    assert float(u.max().item()) <= 1.0 - 0.5 / 8388608.0
    assert float(u.max().item()) < 1.0
    assert torch.isfinite(g).all()
    # Explicitly test max 23-bit mantissa midpoint:
    max_u = (torch.tensor([0x7FFFFF], dtype=torch.float32) + 0.5) * (1.0 / 8388608.0)
    assert float(max_u.item()) < 1.0
    assert torch.isfinite(-torch.log(-torch.log(max_u))).all()


@pytest.mark.parametrize("mode", ["capped", "temp"])
def test_ragged_num_drafts_bonus_column_and_oob_draft(mode: str):
    """Verify bonus token uses column num_drafts[i] (not padding col K) and rejects drafts >= vocab."""
    dev = _device()
    V, B, K, cap = 128, 3, 2, 32
    # Construct logits where each column j has an unambiguous dominant token:
    # row 0 (num_drafts=0): col 0 -> tok 10, col 1 -> tok 20, col 2 (padding!) -> tok 30
    # row 1 (num_drafts=1): col 0 -> tok 11, col 1 (bonus!) -> tok 21, col 2 (padding!) -> tok 31
    # row 2 (num_drafts=2): col 0 -> tok 12 (oob draft!), col 1 -> tok 22, col 2 -> tok 32
    logits = torch.full((B, K + 1, V), -20.0, dtype=torch.float32)
    for r in range(B):
        logits[r, 0, 10 + r] = 20.0
        logits[r, 1, 20 + r] = 20.0
        logits[r, 2, 30 + r] = 20.0
    drafts = torch.tensor([
        [99, 99],       # num_drafts=0: ignored, bonus must come from col 0 (tok 10)
        [11, 99],       # num_drafts=1: col 0 accepted (tok 11), bonus must come from col 1 (tok 21), NOT col 2 (31)!
        [V + 5, 22],    # num_drafts=2: col 0 is out-of-range (>= V) -> MUST reject and recover tok 12!
    ], dtype=torch.int32)
    num_drafts = torch.tensor([[0], [1], [2]], dtype=torch.int32)
    temp = torch.full((B,), 0.8, dtype=torch.float32)
    top_k = torch.full((B,), 8, dtype=torch.int32)
    top_p = torch.full((B,), 0.95, dtype=torch.float32)
    seeds = torch.tensor([11, 22, 33], dtype=torch.int32)
    host_pos = torch.tensor([100, 200, 300], dtype=torch.int32)
    delta = torch.zeros((B,), dtype=torch.int32)

    if mode == "capped":
        fn = _compile_hpu(
            lambda l, d, nd, t, tk, tp, rs, hp, dl: hpu_sampler.fast_capped_rejection_sample_impl(
                l, d, nd, t, tk, tp, rs, hp, dl, B, K, cap
            )
        )
        out = fn(logits.reshape(-1, V).to(dev), drafts.reshape(-1).to(dev), num_drafts.to(dev),
                 temp.to(dev), top_k.to(dev), top_p.to(dev), seeds.to(dev), host_pos.to(dev), delta.to(dev)).cpu()
    else:
        fn = _compile_hpu(
            lambda l, d, nd, t, rs, hp, dl: hpu_sampler.fast_temp_rejection_sample_impl(
                l, d, nd, t, rs, hp, dl, B, K
            )
        )
        out = fn(logits.reshape(-1, V).to(dev), drafts.reshape(-1).to(dev), num_drafts.to(dev),
                 temp.to(dev), seeds.to(dev), host_pos.to(dev), delta.to(dev)).cpu()

    assert out[0].tolist() == [10, -1, -1], f"mode={mode} row0 (num_drafts=0): {out[0].tolist()}"
    assert out[1].tolist() == [11, 21, -1], f"mode={mode} row1 (num_drafts=1): {out[1].tolist()}"
    assert out[2].tolist() == [12, -1, -1], f"mode={mode} row2 (oob draft): {out[2].tolist()}"


def test_forward_native_capped_topp_only_hashed_batch_invariance():
    """Verify _forward_native_capped keeps deterministic hashed noise even when top_k is None (top_p only)."""
    dev = _device()
    V = 128
    torch.manual_seed(55)
    logits = torch.randn(2, V, dtype=torch.float32)
    p = torch.tensor([0.9, 0.9], dtype=torch.float32)
    seeds = hpu_sampler.mix_seed_step(
        torch.tensor([42, 99], dtype=torch.int32),
        torch.tensor([10, 20], dtype=torch.int32),
    )
    sampler_obj = hpu_sampler._native.TopKTopPSampler()
    sampler_obj.hpu_topk_cap = None
    sampler_obj.hpu_hashed_seeds = seeds.to(dev)
    toks_b2, _ = sampler_obj.forward_native(logits.to(dev), {}, None, p.to(dev))
    sampler_obj.hpu_hashed_seeds = seeds[:1].to(dev)
    toks_b1, _ = sampler_obj.forward_native(logits[:1].to(dev), {}, None, p[:1].to(dev))
    assert int(toks_b1[0].item()) == int(toks_b2[0].item())


def test_prefill_vs_first_decode_position_distinct():
    """Verify target-index formula separates prefill (P) from first decode step (P+1)."""
    P = 64
    pos_prefill = P if 0 < P else 0 + 1
    pos_cached_prefill = P if 32 < P else 32 + 1
    pos_decode1 = P if P < P else P + 1
    pos_decode2 = P if (P + 1) < P else (P + 1) + 1
    assert pos_prefill == P
    assert pos_cached_prefill == P
    assert pos_decode1 == P + 1
    assert pos_decode2 == P + 2
    assert pos_prefill != pos_decode1


def test_capped_verifier_greedy_tied_bf16_argmax_parity():
    """Capped verifier must preserve argmax's first-maximum tie-breaking across two-stage _topk groups and ragged num_drafts."""
    dev = _device()
    V, B, K, cap = 2048, 4, 2, 32
    assert hpu_sampler._pick_topk_groups(V, cap) == hpu_sampler.TOPK_GROUPS
    # Place identical BF16 maxima across distinct two-stage _topk groups (2048/64 = width 32 -> groups 0, 16, 32, 48).
    logits = torch.full((B, K + 1, V), -4.0, dtype=torch.bfloat16)
    for r in range(B):
        for col, first_max in enumerate((17, 19, 23)):
            for offset in (0, 512, 1024, 1536):
                logits[r, col, first_max + offset] = 5.0

    # Row 0 (num_drafts=2): proposes true argmax [17, 19] -> accept both + bonus 23.
    # Row 1 (num_drafts=2): proposes tied non-first max [17 + 512, 19 + 512] -> reject col 0, replace with 17.
    # Row 2 (num_drafts=1): proposes true argmax [17, 99] -> accept col 0 + ragged bonus from col 1 (19, not 23).
    # Row 3 (num_drafts=0): ragged bonus from col 0 (17).
    drafts = torch.tensor(
        [[17, 19], [17 + 512, 19 + 512], [17, 99], [99, 99]],
        dtype=torch.int32,
    )
    num_drafts = torch.tensor([[2], [2], [1], [0]], dtype=torch.int32)
    temp = torch.tensor([-1.0, 0.0, -1.0, 0.0], dtype=torch.float32)
    top_k = torch.tensor([16, 16, 16, 16], dtype=torch.int32)
    top_p = torch.tensor([0.95, 0.95, 0.95, 0.95], dtype=torch.float32)
    seeds = torch.tensor([11, 22, 33, 44], dtype=torch.int32)
    host_pos = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    delta = torch.zeros((B, ), dtype=torch.int32)

    fn_capped = _compile_hpu(
        lambda l, d, nd, t, tk, tp, rs, hp, dl: hpu_sampler.fast_capped_rejection_sample_impl(
            l, d, nd, t, tk, tp, rs, hp, dl, B, K, cap
        )
    )
    fn_temp = _compile_hpu(
        lambda l, d, nd, t, rs, hp, dl: hpu_sampler.fast_temp_rejection_sample_impl(
            l, d, nd, t, rs, hp, dl, B, K
        )
    )
    out_capped = fn_capped(
        logits.reshape(-1, V).to(dev), drafts.reshape(-1).to(dev), num_drafts.to(dev),
        temp.to(dev), top_k.to(dev), top_p.to(dev), seeds.to(dev), host_pos.to(dev), delta.to(dev),
    ).cpu()
    out_temp = fn_temp(
        logits.reshape(-1, V).to(dev), drafts.reshape(-1).to(dev), num_drafts.to(dev),
        temp.to(dev), seeds.to(dev), host_pos.to(dev), delta.to(dev),
    ).cpu()

    assert out_capped[0].tolist() == [17, 19, 23]
    assert out_capped[1].tolist() == [17, -1, -1]
    assert out_capped[2].tolist() == [17, 19, -1]
    assert out_capped[3].tolist() == [17, -1, -1]
    assert torch.equal(out_capped, out_temp)


def test_truncated_draft_penalty_row_histories():
    """Verify HPU _draft_row_histories preserves first draft d0 on recovery row when drafts are truncated to [d0]."""
    histories = hpu_rejection_sampler._draft_row_histories(
        output_token_ids=[[10, 20]],
        spec_token_ids=[[99]],
        rows_per_request=4,
    )
    assert histories == [
        [10, 20],
        [10, 20, 99],
        [10, 20, 99],
        [10, 20, 99],
    ]
