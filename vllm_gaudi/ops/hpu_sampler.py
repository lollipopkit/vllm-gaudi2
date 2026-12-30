# SPDX-License-Identifier: Apache-2.0
"""Top-k/top-p sampling without sorting the vocabulary.

The native vLLM path (TopKTopPSampler.forward_native -> apply_top_k_top_p_pytorch) sorts the full
vocabulary for every row whenever top-p is set. Qwen-style generation configs default every request to
top_k=20, top_p=0.95, so each decode step bitonic-sorts [batch, 248k] logits on the TPCs: ~5.6 ms of the
step at batch 32. When every row's k is at most TOPK_CAP (known on the host from the input batch, so no
device sync), top-k is a fixed-size torch.topk and top-p only needs the k candidates, which are already
sorted. The candidate distribution is identical to the native path's (top-k mask, then top-p over the
renormalized survivors); only the random noise layout differs.
"""

from __future__ import annotations

import torch

from vllm_gaudi.v1._vendored.sample.ops import topk_topp_sampler as _native

from vllm_gaudi import envs

TOPK_CAP = envs.VLLM_HPU_SAMPLER_TOPK_CAP  # static topk width: one compiled sampler graph for every k <= cap
HASHED_GUMBEL_ENABLED = envs.VLLM_HPU_HASHED_GUMBEL
# Two-stage top-k avoids full-vocab bitonic sort on TPC: 64 groups keeps stage-2 sort at [rows, 4096]
# (4x smaller than 256 groups) while dividing 64k/128k (LFM3), 201024 (Inkling2), and 248320 (Qwen3.5).
TOPK_GROUPS = 64
TOPK_FALLBACK_GROUPS = 256

# Murmur3-32 / SplitMix32 pure-int32 avalanche mixer constants (exact two's-complement wrap on CPU and HPU).
_HASH_PHI = -1640531527  # 0x9e3779b9
_HASH_C1 = -2048144789   # 0x85ebca6b
_HASH_C2 = -1028477387   # 0xc2b2ae35
_HASH_SALT_SAMPLE = 0x27D4EB2D
_HASH_SALT_ACCEPT = 0x165667B1
_HASH_SALT_RECOVER = 0x7FEB352D
_SAMPLING_EPS = 1e-5
_PLACEHOLDER_TOKEN_ID = -1


def mix_seed_step(req_seed: torch.Tensor, step_pos: torch.Tensor) -> torch.Tensor:
    """Mix per-request int32 seed and sequence position into a per-position int32 hash seed."""
    h = req_seed.to(torch.int32) ^ (step_pos.to(torch.int32) * _HASH_PHI)
    h = h ^ ((h >> 16) & 0x0000FFFF)
    h = h * _HASH_C1
    h = h ^ ((h >> 13) & 0x0007FFFF)
    h = h * _HASH_C2
    return h ^ ((h >> 16) & 0x0000FFFF)


def hashed_uniform(idx_i32: torch.Tensor, row_seed_i32: torch.Tensor, salt: int = _HASH_SALT_SAMPLE) -> torch.Tensor:
    """Stateless deterministic Uniform(0, 1) strictly in [2^-24, 1 - 2^-24] (bit-exact CPU == HPU).

    Uses 23-bit mantissa midpoints (k + 0.5) / 2^23, all of which are 100% exact in IEEE-754 float32
    so the result is never 0.0 or 1.0 (avoiding +inf / NaN in -log(-log(u))).
    """
    h = idx_i32 ^ row_seed_i32 ^ salt
    h = h ^ ((h >> 16) & 0x0000FFFF)
    h = h * _HASH_C1
    h = h ^ ((h >> 13) & 0x0007FFFF)
    h = h * _HASH_C2
    h = h ^ ((h >> 16) & 0x0000FFFF)
    u_bits = (h >> 9) & 0x007FFFFF
    return (u_bits.to(torch.float32) + 0.5) * (1.0 / 8388608.0)


def hashed_gumbel(idx_i32: torch.Tensor, row_seed_i32: torch.Tensor, salt: int = _HASH_SALT_SAMPLE) -> torch.Tensor:
    """Stateless deterministic Gumbel(0, 1) = -log(-log(U)) noise."""
    u = hashed_uniform(idx_i32, row_seed_i32, salt)
    return -torch.log(-torch.log(u))


def topk_cap(input_batch) -> int | None:
    """TOPK_CAP when every request in the batch has 0 < top_k <= TOPK_CAP and vocab_size >= TOPK_CAP."""
    n = input_batch.num_reqs
    if TOPK_CAP <= 0 or n == 0 or input_batch.vocab_size < TOPK_CAP or len(input_batch.top_k_reqs) != n:
        return None
    return TOPK_CAP if int(input_batch.top_k_cpu[:n].max()) <= TOPK_CAP else None


def _pick_topk_groups(vocab: int, cap: int) -> int:
    for groups in (TOPK_GROUPS, TOPK_FALLBACK_GROUPS):
        if vocab % groups == 0 and (vocab // groups) >= cap:
            return groups
    return 0


def _topk(logits: torch.Tensor, cap: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact descending top-cap values and int32 vocab indices."""
    rows, vocab = logits.shape
    groups = _pick_topk_groups(vocab, cap)
    if groups == 0:
        vals, idx = logits.topk(cap, dim=-1)
        return vals, idx.int()
    width = vocab // groups
    vals, idx = logits.reshape(rows, groups, width).topk(cap, dim=-1)
    # Multiply static [groups] arange by width so symbolic vocab shapes never skew arange's length.
    offsets = (torch.arange(groups, dtype=torch.int32, device=logits.device) * width).view(1, groups, 1)
    idx = idx.int() + offsets
    vals, pick = vals.view(rows, -1).topk(cap, dim=-1)
    # int64 gather fails to compile on HPU (synStatus 26): gather int32 data.
    return vals, idx.view(rows, -1).gather(1, pick)


def gumbel_argmax(
    logits: torch.Tensor,
    *,
    pre_centered: bool = False,
    row_seeds: torch.Tensor | None = None,
    token_ids: torch.Tensor | None = None,
    salt: int = _HASH_SALT_SAMPLE,
) -> torch.Tensor:
    """Exact categorical sample from unnormalized FP32 logits via Gumbel-max (skips full-vocab softmax).

    When ``row_seeds`` ([rows] int32) is supplied, uses stateless deterministic hashed Gumbel noise
    keyed by ``token_ids`` (or vocab indices ``0..V-1``) for batch-invariant reproducibility.
    """
    if not pre_centered:
        peak = logits.amax(dim=-1, keepdim=True)
        logits = logits - torch.where(peak.isfinite(), peak, 0.0)
    if row_seeds is not None:
        if token_ids is None:
            idx_i32 = torch.arange(logits.shape[-1], dtype=torch.int32, device=logits.device).view(1, -1)
        else:
            idx_i32 = token_ids.to(torch.int32)
        noise = hashed_gumbel(idx_i32, row_seeds.to(torch.int32).reshape(-1, 1), salt=salt)
        return (logits + noise).argmax(dim=-1)
    u = torch.empty(logits.shape, dtype=torch.float32, device=logits.device).uniform_(1e-7, 1.0 - 1e-7)
    return (logits - (-u.log()).log()).argmax(dim=-1)


def capped_candidates(
    logits: torch.Tensor,
    k: torch.Tensor,
    p: torch.Tensor | None,
    cap: int,
    temp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-cap logits (descending) with the top-k / top-p rejects set to -inf, and their int32 vocab indices."""
    vals, idx = _topk(logits, cap)
    vals = vals.float()
    if temp is not None:
        peak = vals[:, :1]
        vals = (vals - torch.where(peak.isfinite(), peak, 0.0)) / temp.clamp(min=1e-7).unsqueeze(1)
    pos = torch.arange(cap, device=logits.device)
    vals = vals.masked_fill(pos >= k.clamp(min=1).unsqueeze(1), -float("inf"))
    if p is not None:
        probs = vals.softmax(dim=-1, dtype=torch.float32)
        # Native rule in descending order: drop a token once the mass before it reaches p (column 0 always
        # survives, and p >= 1.0 rows keep all top-k survivors without FP32 cumsum rounding loss).
        vals = vals.masked_fill(
            (pos > 0) & (p.unsqueeze(1) < 1.0) & (probs.cumsum(dim=-1) - probs >= p.unsqueeze(1)),
            -float("inf"),
        )
    return vals, idx


def sample_capped(
    logits: torch.Tensor,
    k: torch.Tensor,
    p: torch.Tensor | None,
    cap: int,
    generators: dict[int, torch.Generator],
    use_fp64_gumbel: bool = False,
    row_seeds: torch.Tensor | None = None,
) -> torch.Tensor:
    vals, idx = capped_candidates(logits, k, p, cap)
    if row_seeds is not None and not use_fp64_gumbel:
        choice = gumbel_argmax(vals, row_seeds=row_seeds, token_ids=idx)
    elif not generators and not use_fp64_gumbel:
        choice = gumbel_argmax(vals)
    else:
        choice = _native.random_sample(vals.softmax(dim=-1, dtype=torch.float32), generators, use_fp64_gumbel)
    return idx.gather(1, choice.unsqueeze(1)).squeeze(1).long()


def _assemble_spec_output_int32(
    drafts: torch.Tensor,
    kept: torch.Tensor,
    repl_tok: torch.Tensor,
    bonus_tok: torch.Tensor,
    num_drafts: torch.Tensor,
) -> torch.Tensor:
    """Assemble [B, K+1] int32 spec-decode tokens with pure int32 arithmetic (HPU-safe, caps -1 drafts)."""
    _, max_spec_len = drafts.shape
    device = drafts.device
    num_drafts = num_drafts.view(-1, 1).to(torch.int32).clamp(min=0, max=max_spec_len)
    pos_k = torch.arange(max_spec_len, dtype=torch.int32, device=device).view(1, max_spec_len)
    positions = torch.arange(max_spec_len + 1, dtype=torch.int32, device=device).view(1, max_spec_len + 1)
    kept_valid = kept & (pos_k < num_drafts) & (drafts >= 0)
    num_accepted = torch.cumprod(kept_valid.to(torch.int32), dim=1).sum(dim=1, keepdim=True, dtype=torch.int32)
    kept_i32 = kept_valid.to(torch.int32)
    draft_or_repl = kept_i32 * drafts + (1 - kept_i32) * repl_tok
    bonus_col = bonus_tok.view(-1, 1).to(torch.int32)
    all_toks = torch.cat([draft_or_repl, bonus_col], dim=1)
    is_bonus = (positions == num_drafts).to(torch.int32)
    all_toks = is_bonus * bonus_col + (1 - is_bonus) * all_toks
    valid_prefix = torch.cumprod((drafts >= 0).to(torch.int32), dim=1, dtype=torch.int32)
    max_emitted = valid_prefix.sum(dim=1, keepdim=True, dtype=torch.int32)
    emit_lim = torch.minimum(num_accepted, max_emitted)
    keep_out = (positions <= emit_lim).to(torch.int32)
    return keep_out * all_toks + (1 - keep_out) * _PLACEHOLDER_TOKEN_ID


def fast_capped_rejection_sample_impl(
    logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_drafts: torch.Tensor,
    temp: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor | None,
    req_seeds: torch.Tensor,
    host_pos: torch.Tensor,
    delta: torch.Tensor,
    num_seqs: int,
    max_spec_len: int,
    cap: int,
) -> torch.Tensor:
    """Single-graph fused T>0 exact rejection sampling over top-cap candidates (no full-vocab sort/clone).

    Operates directly on BF16/FP32 [B*(K+1), V] logits via two-stage top-cap, applies exact
    temperature/top-k/top-p filtering on [B, K+1, cap], and uses stateless deterministic hashed
    Gumbel-max noise keyed by (req_seed, true_seq_pos, vocab_id) for bonus + exact residual recovery.
    Supports mixed greedy (temp < 1e-5) and stochastic rows and -1 truncated draft sentinels.
    """
    device = logits.device
    width = max_spec_len + 1
    # Derive greedy argmax directly from original logits so tied maxima preserve
    # argmax's first-maximum tie-breaking (torch.topk does not guarantee tie order).
    greedy_all = logits.argmax(dim=-1).view(num_seqs, width).to(torch.int32)
    vals, idx = _topk(logits, cap)  # [B*(K+1), cap]
    vals = vals.float().view(num_seqs, width, cap)
    idx = idx.view(num_seqs, width, cap)  # int32

    is_greedy = temp < _SAMPLING_EPS  # [B]
    is_g_i32 = is_greedy.to(torch.int32)
    eff_temp = torch.where(is_greedy, torch.ones_like(temp), temp.clamp(min=_SAMPLING_EPS))
    peak = vals[:, :, :1]
    vals = (vals - torch.where(peak.isfinite(), peak, 0.0)) / eff_temp.view(num_seqs, 1, 1)

    pos_c = torch.arange(cap, dtype=torch.int32, device=device).view(1, 1, cap)
    # Pure int32 arithmetic avoids int32 torch.where inside compiled hpu_backend graphs.
    k_eff = is_g_i32 + (1 - is_g_i32) * top_k.to(torch.int32).clamp(min=1, max=cap)
    vals = vals.masked_fill(pos_c >= k_eff.view(num_seqs, 1, 1), -float("inf"))
    if top_p is not None:
        probs_pre = vals.softmax(dim=-1, dtype=torch.float32)
        p_eff = torch.where(is_greedy, torch.ones_like(top_p), top_p).view(num_seqs, 1, 1)
        vals = vals.masked_fill(
            (pos_c > 0) & (p_eff < 1.0) & (probs_pre.cumsum(dim=-1) - probs_pre >= p_eff),
            -float("inf"),
        )
    probs = vals.softmax(dim=-1, dtype=torch.float32)

    true_pos = (host_pos.to(torch.int32) - delta.to(torch.int32)).clamp(min=0).view(num_seqs, 1)
    col_off = torch.arange(width, dtype=torch.int32, device=device).view(1, width)
    row_seeds = mix_seed_step(req_seeds.to(torch.int32).view(num_seqs, 1), true_pos + col_off)  # [B, K+1]

    # Bonus token (at column num_drafts[i], supporting ragged num_drafts < max_spec_len).
    bonus_col_idx = (torch.arange(num_seqs, dtype=torch.int32, device=device) * width
                     + num_drafts.view(num_seqs).to(torch.int32).clamp(min=0, max=max_spec_len))
    bonus_vals = vals.reshape(num_seqs * width, cap).index_select(0, bonus_col_idx)
    bonus_idx = idx.reshape(num_seqs * width, cap).index_select(0, bonus_col_idx)
    bonus_greedy = greedy_all.reshape(num_seqs * width).index_select(0, bonus_col_idx)
    bonus_seeds = row_seeds.reshape(num_seqs * width).index_select(0, bonus_col_idx).view(num_seqs, 1)
    g_bonus = hashed_gumbel(bonus_idx, bonus_seeds, salt=_HASH_SALT_SAMPLE)
    bonus_choice = (bonus_vals + g_bonus).argmax(dim=-1, keepdim=True)
    bonus_rand = bonus_idx.gather(1, bonus_choice).squeeze(1)
    bonus_tok = is_g_i32 * bonus_greedy + (1 - is_g_i32) * bonus_rand

    # Draft verification & exact residual recovery (cols 0..K-1).
    drafts = draft_token_ids.view(num_seqs, max_spec_len).to(torch.int32)
    match = idx[:, :max_spec_len, :] == drafts.unsqueeze(-1)
    draft_prob = (probs[:, :max_spec_len, :] * match.to(torch.float32)).sum(dim=-1)
    zero_idx = torch.zeros((1, 1), dtype=torch.int32, device=device)
    u_accept = hashed_uniform(zero_idx, row_seeds[:, :max_spec_len], salt=_HASH_SALT_ACCEPT)
    acc_rand = (draft_prob >= u_accept) & (drafts >= 0)
    greedy_draft = greedy_all[:, :max_spec_len]
    acc_greedy = (drafts == greedy_draft) & (drafts >= 0)
    is_g_bool = is_greedy.view(num_seqs, 1)
    kept = (is_g_bool & acc_greedy) | (~is_g_bool & acc_rand)

    vals_rec = vals[:, :max_spec_len, :].masked_fill(match, -float("inf"))
    g_rec = hashed_gumbel(idx[:, :max_spec_len, :], row_seeds[:, :max_spec_len].unsqueeze(-1), salt=_HASH_SALT_RECOVER)
    rec_choice = (vals_rec + g_rec).argmax(dim=-1, keepdim=True)
    rec_tok = idx[:, :max_spec_len, :].gather(2, rec_choice).squeeze(-1)
    is_g_2d = is_g_i32.view(num_seqs, 1)
    repl_tok = is_g_2d * greedy_draft + (1 - is_g_2d) * rec_tok

    return _assemble_spec_output_int32(drafts, kept, repl_tok, bonus_tok, num_drafts)


def fast_temp_rejection_sample_impl(
    logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_drafts: torch.Tensor,
    temp: torch.Tensor,
    req_seeds: torch.Tensor,
    host_pos: torch.Tensor,
    delta: torch.Tensor,
    num_seqs: int,
    max_spec_len: int,
) -> torch.Tensor:
    """Single-graph fused pure-temperature T>0 exact rejection sampling (no sort, no full-vocab RNG HBM copy)."""
    device = logits.device
    width = max_spec_len + 1
    vocab = logits.shape[-1]
    logits_f = logits.float().view(num_seqs, width, vocab)

    is_greedy = temp < _SAMPLING_EPS
    is_g_i32 = is_greedy.to(torch.int32)
    eff_temp = torch.where(is_greedy, torch.ones_like(temp), temp.clamp(min=_SAMPLING_EPS))
    peak = logits_f.amax(dim=-1, keepdim=True)
    scaled = (logits_f - torch.where(peak.isfinite(), peak, 0.0)) / eff_temp.view(num_seqs, 1, 1)

    greedy_all = scaled.argmax(dim=-1).to(torch.int32)  # [B, K+1]
    lse = torch.logsumexp(scaled[:, :max_spec_len, :], dim=-1)  # [B, K]

    true_pos = (host_pos.to(torch.int32) - delta.to(torch.int32)).clamp(min=0).view(num_seqs, 1)
    col_off = torch.arange(width, dtype=torch.int32, device=device).view(1, width)
    row_seeds = mix_seed_step(req_seeds.to(torch.int32).view(num_seqs, 1), true_pos + col_off)
    vocab_ids = torch.arange(vocab, dtype=torch.int32, device=device)

    # Bonus token (at column num_drafts[i], supporting ragged num_drafts < max_spec_len).
    bonus_col_idx = (torch.arange(num_seqs, dtype=torch.int32, device=device) * width
                     + num_drafts.view(num_seqs).to(torch.int32).clamp(min=0, max=max_spec_len))
    bonus_scaled = scaled.reshape(num_seqs * width, vocab).index_select(0, bonus_col_idx)
    bonus_greedy = greedy_all.reshape(num_seqs * width).index_select(0, bonus_col_idx)
    bonus_seeds = row_seeds.reshape(num_seqs * width).index_select(0, bonus_col_idx).view(num_seqs, 1)
    g_bonus = hashed_gumbel(vocab_ids.view(1, vocab), bonus_seeds, salt=_HASH_SALT_SAMPLE)
    bonus_rand = (bonus_scaled + g_bonus).argmax(dim=-1).to(torch.int32)
    bonus_tok = is_g_i32 * bonus_greedy + (1 - is_g_i32) * bonus_rand

    # Draft verify (cols 0..K-1): exact exp(scaled[draft] - logsumexp), guarding [0, vocab).
    drafts = draft_token_ids.view(num_seqs, max_spec_len).to(torch.int32)
    valid_draft = (drafts >= 0) & (drafts < vocab)
    safe_draft = drafts.clamp(min=0, max=vocab - 1).to(torch.long).unsqueeze(-1)
    draft_logit = scaled[:, :max_spec_len, :].gather(2, safe_draft).squeeze(-1)
    draft_prob = torch.exp(draft_logit - lse)
    zero_idx = torch.zeros((1, 1), dtype=torch.int32, device=device)
    u_accept = hashed_uniform(zero_idx, row_seeds[:, :max_spec_len], salt=_HASH_SALT_ACCEPT)
    acc_rand = (draft_prob >= u_accept) & valid_draft
    acc_greedy = (drafts == greedy_all[:, :max_spec_len]) & valid_draft
    is_g_bool = is_greedy.view(num_seqs, 1)
    kept = (is_g_bool & acc_greedy) | (~is_g_bool & acc_rand)

    # Exact residual recovery (cols 0..K-1): mask out draft and take inline hashed Gumbel-max.
    is_draft = vocab_ids.view(1, 1, vocab) == drafts.unsqueeze(-1)
    vals_rec = scaled[:, :max_spec_len, :].masked_fill(is_draft, -float("inf"))
    g_rec = hashed_gumbel(vocab_ids.view(1, 1, vocab), row_seeds[:, :max_spec_len].unsqueeze(-1), salt=_HASH_SALT_RECOVER)
    rec_tok = (vals_rec + g_rec).argmax(dim=-1).to(torch.int32)
    is_g_2d = is_g_i32.view(num_seqs, 1)
    repl_tok = is_g_2d * greedy_all[:, :max_spec_len] + (1 - is_g_2d) * rec_tok

    return _assemble_spec_output_int32(drafts, kept, repl_tok, bonus_tok, num_drafts)


_forward_native = _native.TopKTopPSampler.forward_native


def _forward_native_capped(self, logits, generators, k, p):
    row_seeds = getattr(self, "hpu_hashed_seeds", None)
    if (row_seeds is not None
            and (not HASHED_GUMBEL_ENABLED or row_seeds.shape[0] != logits.shape[0])):
        row_seeds = None
    if (k is None and p is None and (row_seeds is not None or not generators) and not self.use_fp64_gumbel
            and self.logprobs_mode not in _native.PROCESSED_LOGPROBS_MODES):
        return gumbel_argmax(logits.float(), row_seeds=row_seeds), None
    cap = getattr(self, "hpu_topk_cap", None)
    if (cap is not None and k is not None and logits.shape[-1] >= cap
            and self.logprobs_mode not in _native.PROCESSED_LOGPROBS_MODES):
        return sample_capped(logits, k, p, cap, generators, self.use_fp64_gumbel, row_seeds=row_seeds), None
    if row_seeds is not None and not self.use_fp64_gumbel:
        filtered = _native.apply_top_k_top_p(logits, k, p)
        logits_to_return = None
        if self.logprobs_mode == "processed_logits":
            logits_to_return = filtered
        elif self.logprobs_mode == "processed_logprobs":
            logits_to_return = filtered.log_softmax(dim=-1, dtype=torch.float32)
        return gumbel_argmax(filtered.float(), row_seeds=row_seeds), logits_to_return
    return _forward_native(self, logits, generators, k, p)


# TopKTopPSampler.__init__ binds self.forward = self.forward_native: import this module before any Sampler
# is constructed (hpu_model_runner does at import).
_native.TopKTopPSampler.forward_native = _forward_native_capped
