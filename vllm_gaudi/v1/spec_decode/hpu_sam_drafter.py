# SPDX-License-Identifier: Apache-2.0
"""Shadow-View Suffix Automaton (SAM) drafter paired with MTP on Gaudi2 HPU.

Maintains three per-request token-ID suffix automata:
  1. ``raw``: prompt tokens + incrementally confirmed generated tokens.
  2. ``json_escape``: prompt text escaped as a JSON string (``\\n``, ``\\"``, ``\\\\``, ``\\t``)
     and re-tokenized once at prefill so JSON tool calls / structured outputs match
     verbatim across BPE escape boundaries.
  3. ``diff_shadow``: prompt lines prefixed with unified-diff markers (`` ``, ``+``, ``-``)
     and re-tokenized once at prefill so code-editing diffs match across line boundaries.

Under async speculative decoding (``VLLM_HPU_ASYNC_SPEC_DECODE=1``), confirmed tokens from
step t-1 arrive via the existing output-thread callback with zero main-thread sync. The host
queries a single ``2*K + 1`` continuation from the confirmed tail and uploads it (tiny int32
H2D copy, skipped entirely when no request matches). A static-shape compiled HPU kernel
verifies that step t's emitted tokens match the continuation prefix for ANY acceptance count
``v in 1..K+1`` and slices the exact next ``K`` drafts on device with zero D2H synchronization.
"""
from __future__ import annotations

from collections import deque
import json
from typing import Any, Callable, Optional, Sequence
import torch

from vllm_gaudi.utils import async_h2d_copy

_PLACEHOLDER_TOKEN_ID = -1
_MAX_RAW_TOKENS = 16384
_MAX_SHADOW_CHARS = 32768
_MAX_QUERY_LEN = 32
_MAX_LINK_PROPAGATE = 8


class TokenSAM:
    """Online O(n) Suffix Automaton over integer token IDs with recency-aware endpos."""

    __slots__ = ("tokens", "next", "link", "length", "first_pos", "last_pos", "prev_pos", "prev2_pos", "last_state")

    def __init__(self, initial_tokens: Optional[Sequence[int]] = None) -> None:
        self.tokens: list[int] = []
        self.next: list[dict[int, int]] = [{}]
        self.link: list[int] = [-1]
        self.length: list[int] = [0]
        self.first_pos: list[int] = [-1]
        self.last_pos: list[int] = [-1]
        self.prev_pos: list[int] = [-1]
        self.prev2_pos: list[int] = [-1]
        self.last_state: int = 0
        if initial_tokens:
            self.extend(initial_tokens)

    def _record_pos(self, state: int, pos: int) -> None:
        lp = self.last_pos[state]
        if lp != pos:
            if lp >= 0:
                self.prev2_pos[state] = self.prev_pos[state]
                self.prev_pos[state] = lp
            self.last_pos[state] = pos

    def append(self, tok: int) -> None:
        pos = len(self.tokens)
        self.tokens.append(tok)

        cur = len(self.length)
        self.length.append(self.length[self.last_state] + 1)
        self.next.append({})
        self.link.append(0)
        self.first_pos.append(pos)
        self.last_pos.append(pos)
        self.prev_pos.append(-1)
        self.prev2_pos.append(-1)

        p = self.last_state
        nxt = self.next
        lnk = self.link
        while p != -1 and tok not in nxt[p]:
            nxt[p][tok] = cur
            p = lnk[p]

        if p == -1:
            lnk[cur] = 0
        else:
            q = nxt[p][tok]
            if self.length[p] + 1 == self.length[q]:
                lnk[cur] = q
            else:
                clone = len(self.length)
                self.length.append(self.length[p] + 1)
                nxt.append(nxt[q].copy())
                lnk.append(lnk[q])
                self.first_pos.append(self.first_pos[q])
                self.last_pos.append(self.last_pos[q])
                self.prev_pos.append(self.prev_pos[q])
                self.prev2_pos.append(self.prev2_pos[q])
                while p != -1 and nxt[p].get(tok) == q:
                    nxt[p][tok] = clone
                    p = lnk[p]
                lnk[q] = clone
                lnk[cur] = clone

        self.last_state = cur
        # Propagate latest occurrence up a bounded suffix-link chain so recent edits win.
        u = lnk[cur]
        steps = 0
        while u > 0 and steps < _MAX_LINK_PROPAGATE:
            if self.last_pos[u] == pos:
                break
            self._record_pos(u, pos)
            u = lnk[u]
            steps += 1

    def extend(self, toks: Sequence[int]) -> None:
        append = self.append
        for t in toks:
            if t >= 0:
                append(int(t))

    def query_suffix(
        self,
        context: Sequence[int],
        n_want: int,
        min_match: int = 3,
        min_cont: int = 1,
        max_query: int = _MAX_QUERY_LEN,
    ) -> tuple[int, list[int]]:
        """Find longest suffix match of ``context`` with at least ``min_cont`` continuation tokens."""
        n_toks = len(self.tokens)
        if n_toks < min_match + min_cont or not context or n_want <= 0:
            return 0, []

        tail = context[-max_query:] if len(context) > max_query else context
        nxt = self.next
        lnk = self.link
        lengths = self.length
        state = 0
        mlen = 0
        for tok in tail:
            if tok < 0:
                state = 0
                mlen = 0
                continue
            while state != -1 and tok not in nxt[state]:
                state = lnk[state]
                mlen = lengths[state] if state != -1 else 0
            if state == -1:
                state = 0
                mlen = 0
            else:
                state = nxt[state][tok]
                mlen += 1

        if mlen < min_match or state <= 0:
            return 0, []

        # Walk down suffix links if the longest state has fewer than min_cont tokens after it
        # (including self-matches at the live tail index n_toks - 1). Within each state, check
        # recent occurrences first (last -> prev -> prev2) and fall back to first_pos (invariant:
        # minimum endpos in endpos(cur), so it is guaranteed eligible iff any occurrence is).
        cur = state
        cur_mlen = mlen
        max_valid_pos = n_toks - 1 - min_cont
        while cur > 0 and cur_mlen >= min_match:
            pos = self.last_pos[cur]
            if pos < 0 or pos > max_valid_pos:
                pos = self.prev_pos[cur]
            if pos < 0 or pos > max_valid_pos:
                pos = self.prev2_pos[cur]
            if pos < 0 or pos > max_valid_pos:
                pos = self.first_pos[cur]
            if 0 <= pos <= max_valid_pos:
                end = min(n_toks, pos + 1 + n_want)
                return cur_mlen, self.tokens[pos + 1:end]
            cur = lnk[cur]
            cur_mlen = lengths[cur] if cur > 0 else 0
        return 0, []


def _build_json_shadow_text(text: str) -> Optional[str]:
    if not any(ch in text for ch in ("\n", '"', "\\", "\t")):
        return None
    # json.dumps escapes \n -> \\n, " -> \", \ -> \\, \t -> \\t identically to JSON tool calls.
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _build_diff_shadow_text(text: str) -> Optional[str]:
    if text.count("\n") < 3:
        return None
    lines = text.splitlines()
    if len(lines) < 3:
        return None
    # Unified diff context (" "), addition ("+"), and deletion ("-") views.
    ctx_view = "\n " + "\n ".join(lines)
    add_view = "\n+" + "\n+".join(lines)
    del_view = "\n-" + "\n-".join(lines)
    return ctx_view + add_view + del_view


class ShadowViewSAM:
    """Per-request multi-view suffix automaton (raw + JSON-escape + unified-diff)."""

    __slots__ = ("raw_sam", "json_sam", "diff_sam", "tail", "max_raw_tokens", "min_step_seq")

    def __init__(
        self,
        prompt_token_ids: Sequence[int],
        tokenizer: Any = None,
        max_shadow_chars: int = _MAX_SHADOW_CHARS,
        max_raw_tokens: int = _MAX_RAW_TOKENS,
        min_step_seq: int = 0,
    ) -> None:
        clean_prompt = [int(t) for t in prompt_token_ids if int(t) >= 0]
        self.max_raw_tokens = max(256, int(max_raw_tokens))
        self.min_step_seq = int(min_step_seq)
        raw_init = clean_prompt[-self.max_raw_tokens:] if len(clean_prompt) > self.max_raw_tokens else clean_prompt
        self.raw_sam = TokenSAM(raw_init)
        self.tail: list[int] = clean_prompt[-64:]
        self.json_sam: Optional[TokenSAM] = None
        self.diff_sam: Optional[TokenSAM] = None

        if tokenizer is not None and len(clean_prompt) >= 24:
            self._build_shadow_views(clean_prompt, tokenizer, max_shadow_chars)

    def _build_shadow_views(
        self,
        prompt_token_ids: list[int],
        tokenizer: Any,
        max_shadow_chars: int,
    ) -> None:
        try:
            # Decode at most the tail tokens (~8K tokens covers >32K chars of code/text).
            src_toks = prompt_token_ids[-8192:]
            text = tokenizer.decode(src_toks, skip_special_tokens=False)
        except Exception:
            return
        if not text:
            return
        if len(text) > max_shadow_chars:
            text = text[-max_shadow_chars:]

        json_text = _build_json_shadow_text(text)
        if json_text:
            try:
                j_ids = tokenizer.encode(json_text, add_special_tokens=False)
                if len(j_ids) >= 8:
                    self.json_sam = TokenSAM(j_ids)
            except Exception:
                self.json_sam = None

        diff_text = _build_diff_shadow_text(text)
        if diff_text:
            try:
                d_ids = tokenizer.encode(diff_text, add_special_tokens=False)
                if len(d_ids) >= 8:
                    self.diff_sam = TokenSAM(d_ids)
            except Exception:
                self.diff_sam = None

    def extend(self, new_tokens: Sequence[int]) -> None:
        valid = [int(t) for t in new_tokens if int(t) >= 0]
        if not valid:
            return
        self.raw_sam.extend(valid)
        if len(self.raw_sam.tokens) >= 2 * self.max_raw_tokens:
            # Keep memory strictly bounded on 32K-128K generations by rolling to the latest window.
            self.raw_sam = TokenSAM(self.raw_sam.tokens[-self.max_raw_tokens:])
        self.tail.extend(valid)
        if len(self.tail) > 64:
            self.tail = self.tail[-64:]

    def query_best(self, n_want: int, min_match: int = 3, min_cont: int = 1) -> tuple[int, list[int]]:
        """Query raw, JSON-escape, and diff shadow views; return the longest match with >= min_cont tokens."""
        best_len, best_cont = self.raw_sam.query_suffix(
            self.tail, n_want, min_match=min_match, min_cont=min_cont)
        if self.json_sam is not None:
            jl, jc = self.json_sam.query_suffix(
                self.tail, n_want, min_match=min_match, min_cont=min_cont)
            if jl > best_len:
                best_len, best_cont = jl, jc
        if self.diff_sam is not None:
            dl, dc = self.diff_sam.query_suffix(
                self.tail, n_want, min_match=min_match, min_cont=min_cont)
            if dl > best_len:
                best_len, best_cont = dl, dc
        return best_len, best_cont


def blend_async_sam_drafts_impl(
    mtp_drafts: torch.Tensor,
    sampled_toks: torch.Tensor,
    prev_toks: torch.Tensor,
    sam_ext: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Zero-sync 2-step pipelined device-side SAM + MTP draft fusion (pure int32, HPU-compile safe).

    Under ``VLLM_HPU_ASYNC_SPEC_DECODE=1`` with ``batch_queue_size=2``, step t-1's output callback
    may still be pending when step t's drafter runs, so the host confirmed history can lag by 1 or 2
    steps. Passing ``prev_toks`` (step t-1's verified tokens on device when pending, or all ``-1``
    when already ingested) lets a single ``3*K + 2`` continuation ``E`` handle BOTH queue depths
    with zero D2H synchronization:
      1. Verify all ``v1 in 0..K+1`` valid tokens of ``prev_toks`` match ``E[0..v1-1]``.
      2. Verify all ``v2 in 1..K+1`` valid tokens of ``sampled_toks`` match ``E[v1..v1+v2-1]``.
      3. When both hold and ``E[v1+v2] >= 0``, override row drafts with ``E[v1+v2..v1+v2+K-1]``.
    """
    mtp_i32 = mtp_drafts.to(torch.int32)
    cur_i32 = sampled_toks.to(torch.int32)
    prv_i32 = prev_toks.to(torch.int32)
    width = k + 1
    max_ext = 3 * k + 1

    prv_valid = prv_i32 >= 0  # [B, K+1]
    v1 = prv_valid.to(torch.int32).sum(dim=1, keepdim=True)  # [B, 1] in [0, K+1]
    prv_exp = sam_ext[:, :width]
    prv_ok = ((~prv_valid) | ((prv_i32 == prv_exp) & (prv_exp >= 0))).all(dim=1, keepdim=True)

    col_w = torch.arange(width, dtype=torch.int32, device=mtp_i32.device).view(1, width)
    cur_idx = (v1 + col_w).clamp(min=0, max=max_ext).to(torch.long)
    cur_exp = sam_ext.gather(1, cur_idx)  # [B, K+1]
    cur_valid = cur_i32 >= 0
    v2 = cur_valid.to(torch.int32).sum(dim=1, keepdim=True)  # [B, 1] in [1, K+1]
    cur_ok = ((~cur_valid) | ((cur_i32 == cur_exp) & (cur_exp >= 0))).all(dim=1, keepdim=True)

    v_tot = v1 + v2
    col_k = torch.arange(k, dtype=torch.int32, device=mtp_i32.device).view(1, k)
    next_idx = (v_tot + col_k).clamp(min=0, max=max_ext).to(torch.long)
    sam_next = sam_ext.gather(1, next_idx)  # [B, K] int32

    use_sam = (prv_ok & cur_ok & (v2 > 0) & (sam_next[:, :1] >= 0)).to(torch.int32)  # [B, 1]
    return use_sam * sam_next + (1 - use_sam) * mtp_i32


def blend_sync_sam_drafts_impl(
    mtp_drafts: torch.Tensor,
    sam_drafts: torch.Tensor,
    sam_hit: torch.Tensor,
) -> torch.Tensor:
    """Sync-mode pure-int32 blend of host-matched SAM drafts into MTP drafts."""
    use_sam = sam_hit.to(torch.int32)
    return use_sam * sam_drafts.to(torch.int32) + (1 - use_sam) * mtp_drafts.to(torch.int32)


class HpuSamDrafter:
    """Manages per-request ShadowViewSAM indices and zero-sync HPU draft blending."""

    def __init__(
        self,
        *,
        device: torch.device,
        tokenizer: Any = None,
        min_match: int = 3,
        max_shadow_chars: int = _MAX_SHADOW_CHARS,
        compile_fn: Optional[Callable[[Callable], Callable]] = None,
    ) -> None:
        self.device = device
        self.tokenizer = tokenizer
        self.min_match = max(1, int(min_match))
        self.max_shadow_chars = int(max_shadow_chars)
        self._compile_fn = compile_fn
        self._views: dict[str, ShadowViewSAM] = {}
        # Lock-free queue of atomic (step_seq, [(req_id, tokens), ...]) entries from the output thread.
        self._pending_confirmed: deque[tuple[int, list[tuple[str, list[int]]]]] = deque()
        self._next_step_seq: int = 1
        self._last_ingested_seq: int = 0
        self._last_submitted_step: Optional[tuple[int, dict[str, int]]] = None
        self._async_blend_graphs: dict[tuple, Callable] = {}
        self._sync_blend_graphs: dict[tuple, Callable] = {}

    def reset_async_state(self) -> None:
        """Clear pending async step bookkeeping (e.g. after warmup)."""
        self._pending_confirmed.clear()
        self._last_submitted_step = None
        self._last_ingested_seq = self._next_step_seq - 1

    def register_request(
        self,
        req_id: str,
        prompt_token_ids: Sequence[int],
        output_token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        self.drain_pending()
        if self._last_submitted_step is not None:
            self._last_submitted_step[1].pop(req_id, None)
        view = ShadowViewSAM(
            prompt_token_ids,
            tokenizer=self.tokenizer,
            max_shadow_chars=self.max_shadow_chars,
            min_step_seq=self._next_step_seq,
        )
        if output_token_ids:
            view.extend(output_token_ids)
        self._views[req_id] = view

    def remove_request(self, req_id: str) -> None:
        self.drain_pending()
        self._views.pop(req_id, None)
        if self._last_submitted_step is not None:
            self._last_submitted_step[1].pop(req_id, None)

    def mark_async_step_submitted(self, req_id_to_row: dict[str, int]) -> int:
        """Reserve a monotonic step sequence ID for an in-flight AsyncHPUModelRunnerOutput."""
        seq = self._next_step_seq
        self._next_step_seq += 1
        self._last_submitted_step = (seq, dict(req_id_to_row))
        return seq

    def enqueue_confirmed_step(self, step_seq: int, entries: list[tuple[str, list[int]]]) -> None:
        """Atomically enqueue an entire step's confirmed tokens from AsyncHPUModelRunnerOutput."""
        self._pending_confirmed.append((step_seq, entries))

    def enqueue_confirmed(self, req_id: str, tokens: list[int], step_seq: int = 0) -> None:
        """Single-request helper (wraps atomic step enqueue)."""
        self._pending_confirmed.append((step_seq, [(req_id, tokens)] if tokens else []))

    def drain_pending(self) -> None:
        """Apply all confirmed async steps atomically to per-request raw SAMs on the main thread."""
        while self._pending_confirmed:
            step_seq, entries = self._pending_confirmed.popleft()
            if step_seq > self._last_ingested_seq:
                self._last_ingested_seq = step_seq
            for req_id, toks in entries:
                if not toks:
                    continue
                view = self._views.get(req_id)
                if view is not None and (step_seq == 0 or step_seq >= view.min_step_seq):
                    view.extend(toks)

    def extend_sync(self, req_id: str, tokens: Sequence[int]) -> None:
        view = self._views.get(req_id)
        if view is not None:
            view.extend(tokens)

    @staticmethod
    def _normalize_sampled_rows(toks: torch.Tensor, num_rows: int, width: int) -> torch.Tensor:
        if toks.dim() == 2 and toks.shape[1] == width:
            out = toks[:num_rows]
        elif toks.dim() == 2 and toks.shape[1] < width:
            base = toks[:num_rows]
            pad = torch.full((base.shape[0], width - base.shape[1]),
                             _PLACEHOLDER_TOKEN_ID,
                             dtype=base.dtype,
                             device=base.device)
            out = torch.cat([base, pad], dim=1)
        elif toks.dim() == 2 and toks.shape[1] > width:
            out = toks[:num_rows, :width]
        else:
            flat = toks.reshape(-1, 1)[:num_rows]
            pad = torch.full((flat.shape[0], width - 1),
                             _PLACEHOLDER_TOKEN_ID,
                             dtype=flat.dtype,
                             device=flat.device)
            out = torch.cat([flat, pad], dim=1)
        if out.shape[0] < num_rows:
            row_pad = torch.full((num_rows - out.shape[0], width),
                                 _PLACEHOLDER_TOKEN_ID,
                                 dtype=out.dtype,
                                 device=out.device)
            out = torch.cat([out, row_pad], dim=0)
        return out.clone() if (out.storage_offset() != 0 or not out.is_contiguous()) else out

    def _get_async_blend_fn(
        self,
        mtp_drafts: torch.Tensor,
        sampled_toks: torch.Tensor,
        prev_toks: torch.Tensor,
        k: int,
    ) -> Callable:
        key = (
            tuple(mtp_drafts.shape),
            mtp_drafts.dtype,
            tuple(sampled_toks.shape),
            sampled_toks.dtype,
            tuple(prev_toks.shape),
            prev_toks.dtype,
            k,
        )
        fn = self._async_blend_graphs.get(key)
        if fn is None:
            raw_fn = lambda m, s, p, e, _k=k: blend_async_sam_drafts_impl(m, s, p, e, _k)
            if self._compile_fn is not None and mtp_drafts.device.type == "hpu":
                import types
                raw_fn = types.FunctionType(
                    raw_fn.__code__.replace(co_name=f"sam_async_blend_{len(self._async_blend_graphs)}"),
                    raw_fn.__globals__,
                    raw_fn.__name__,
                    raw_fn.__defaults__,
                    raw_fn.__closure__,
                )
                fn = self._compile_fn(raw_fn)
            else:
                fn = raw_fn
            self._async_blend_graphs[key] = fn
        return fn

    def _get_sync_blend_fn(self, mtp_drafts: torch.Tensor) -> Callable:
        key = (tuple(mtp_drafts.shape), mtp_drafts.dtype)
        fn = self._sync_blend_graphs.get(key)
        if fn is None:
            raw_fn = blend_sync_sam_drafts_impl
            if self._compile_fn is not None and mtp_drafts.device.type == "hpu":
                import types
                raw_fn = types.FunctionType(
                    raw_fn.__code__.replace(co_name=f"sam_sync_blend_{len(self._sync_blend_graphs)}"),
                    raw_fn.__globals__,
                    raw_fn.__name__,
                    raw_fn.__defaults__,
                    raw_fn.__closure__,
                )
                fn = self._compile_fn(raw_fn)
            else:
                fn = raw_fn
            self._sync_blend_graphs[key] = fn
        return fn

    def maybe_blend_async(
        self,
        req_ids: Sequence[str],
        mtp_drafts: torch.Tensor,
        sampled_toks: torch.Tensor,
        prev_sampled_toks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Zero-sync 2-step pipelined blend for async spec decode (no-op with zero H2D copy on miss)."""
        self.drain_pending()
        num_seqs = mtp_drafts.shape[0]
        if num_seqs == 0 or not req_ids:
            return mtp_drafts
        lag = (self._last_submitted_step[0] - self._last_ingested_seq
               if self._last_submitted_step is not None else 0)
        if lag > 1:
            # More than one prior async step is still un-ingested: cannot align history safely.
            return mtp_drafts
        k = mtp_drafts.shape[1]
        width = k + 1
        ext_width = 3 * k + 2
        rows: list[list[int]] = []
        any_hit = False
        limit = min(num_seqs, len(req_ids))
        for i in range(limit):
            view = self._views.get(req_ids[i])
            if view is None:
                rows.append([_PLACEHOLDER_TOKEN_ID] * ext_width)
                continue
            mlen, cont = view.query_best(ext_width, min_match=self.min_match, min_cont=2)
            if mlen >= self.min_match and len(cont) >= 2:
                any_hit = True
                if len(cont) < ext_width:
                    cont = cont + [_PLACEHOLDER_TOKEN_ID] * (ext_width - len(cont))
                rows.append(cont[:ext_width])
            else:
                rows.append([_PLACEHOLDER_TOKEN_ID] * ext_width)
        if not any_hit:
            return mtp_drafts
        while len(rows) < num_seqs:
            rows.append([_PLACEHOLDER_TOKEN_ID] * ext_width)

        samp = self._normalize_sampled_rows(sampled_toks, num_seqs, width)
        # Build [num_seqs, width] int32 prev_toks: real step t-1 tokens iff lag == 1,
        # else all -1 so v1=0.
        prev_pending = (lag == 1 and self._last_submitted_step is not None
                        and prev_sampled_toks is not None and prev_sampled_toks.numel() > 0)
        if lag == 1 and not prev_pending:
            return mtp_drafts
        if prev_pending:
            assert self._last_submitted_step is not None and prev_sampled_toks is not None
            prev_seq, prev_map = self._last_submitted_step
            n_prev = prev_sampled_toks.shape[0]
            prev_norm = self._normalize_sampled_rows(prev_sampled_toks, n_prev, width).to(torch.int32)
            neg_row = torch.full((1, width), _PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=prev_norm.device)
            prev_table = torch.cat([prev_norm, neg_row], dim=0)
            prev_indices = []
            for i in range(num_seqs):
                if i < limit:
                    rid = req_ids[i]
                    view = self._views.get(rid)
                    if (view is not None and prev_seq >= view.min_step_seq
                            and rid in prev_map and 0 <= prev_map[rid] < n_prev):
                        prev_indices.append(prev_map[rid])
                        continue
                prev_indices.append(n_prev)
            prev_idx_dev = async_h2d_copy(torch.tensor(prev_indices, dtype=torch.int32), device=prev_table.device)
            prev_toks = prev_table.index_select(0, prev_idx_dev)
        else:
            prev_toks = torch.full((num_seqs, width), _PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=samp.device)

        mtp_in = (mtp_drafts.clone()
                  if (mtp_drafts.storage_offset() != 0 or not mtp_drafts.is_contiguous()) else mtp_drafts)
        sam_ext_dev = async_h2d_copy(torch.tensor(rows, dtype=torch.int32), device=mtp_drafts.device)
        fn = self._get_async_blend_fn(mtp_in, samp, prev_toks, k)
        return fn(mtp_in, samp, prev_toks, sam_ext_dev)

    def maybe_blend_sync(
        self,
        req_ids: Sequence[str],
        mtp_drafts: torch.Tensor,
    ) -> torch.Tensor:
        """Blend host-matched SAM drafts directly in sync spec decode (no-op if no row hits)."""
        num_seqs = mtp_drafts.shape[0]
        if num_seqs == 0 or not req_ids:
            return mtp_drafts
        k = mtp_drafts.shape[1]
        draft_rows: list[list[int]] = []
        hit_rows: list[int] = []
        any_hit = False
        limit = min(num_seqs, len(req_ids))
        for i in range(limit):
            view = self._views.get(req_ids[i])
            if view is None:
                draft_rows.append([_PLACEHOLDER_TOKEN_ID] * k)
                hit_rows.append(0)
                continue
            mlen, cont = view.query_best(k, min_match=self.min_match)
            if mlen >= self.min_match and cont:
                any_hit = True
                if len(cont) < k:
                    cont = cont + [_PLACEHOLDER_TOKEN_ID] * (k - len(cont))
                draft_rows.append(cont[:k])
                hit_rows.append(1)
            else:
                draft_rows.append([_PLACEHOLDER_TOKEN_ID] * k)
                hit_rows.append(0)
        if not any_hit:
            return mtp_drafts
        while len(draft_rows) < num_seqs:
            draft_rows.append([_PLACEHOLDER_TOKEN_ID] * k)
            hit_rows.append(0)

        mtp_in = mtp_drafts.clone() if (mtp_drafts.storage_offset() != 0 or not mtp_drafts.is_contiguous()) else mtp_drafts
        sam_drafts_dev = async_h2d_copy(torch.tensor(draft_rows, dtype=torch.int32), device=mtp_drafts.device)
        sam_hit_dev = async_h2d_copy(torch.tensor(hit_rows, dtype=torch.int32).view(num_seqs, 1), device=mtp_drafts.device)
        fn = self._get_sync_blend_fn(mtp_in)
        return fn(mtp_in, sam_drafts_dev, sam_hit_dev)
