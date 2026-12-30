# SPDX-License-Identifier: Apache-2.0
"""Live-HPU unit tests for Item 11: Shadow-View Suffix Automaton (SAM) drafter paired with MTP."""
from __future__ import annotations

import json
import os
import pytest
import torch

from vllm_gaudi.v1.spec_decode.hpu_sam_drafter import (
    HpuSamDrafter,
    ShadowViewSAM,
    TokenSAM,
    blend_async_sam_drafts_impl,
    blend_sync_sam_drafts_impl,
)


def _device() -> torch.device:
    if hasattr(torch, "hpu") and torch.hpu.is_available():
        return torch.device("hpu")
    return torch.device("cpu")


def _compile_hpu(fn):
    dev = _device()
    if dev.type == "hpu":
        return torch.compile(fn, backend="hpu_backend", dynamic=False)
    return fn


class _CharTokenizer:
    """Simple byte-level tokenizer to test JSON-escape and diff shadow views without external weights."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return bytes(int(i) for i in ids if 0 <= int(i) < 256).decode("utf-8", errors="ignore")


def test_token_sam_recency_and_avoid_self_tail():
    """TokenSAM prefers the most recent prior occurrence and avoids self-matching its own tail."""
    # Pattern [10, 20, 30] appears twice: first followed by [40, 41], later followed by [90, 91].
    seq = [1, 2, 10, 20, 30, 40, 41, 5, 6, 10, 20, 30, 90, 91, 7, 8, 10, 20, 30]
    sam = TokenSAM(seq)
    # Querying seq[-5:] must NOT pick the terminal index (len-1),
    # and MUST pick the most recent earlier occurrence -> [90, 91, 7, 8].
    mlen, cont = sam.query_suffix(seq, n_want=4, min_match=3, min_cont=1)
    assert mlen >= 3
    assert cont[:2] == [90, 91], f"expected recent continuation [90, 91], got {cont}"

    # Incremental extend works online and updates recency.
    sam.extend([99, 100, 10, 20, 30])
    mlen2, cont2 = sam.query_suffix(sam.tokens, n_want=2, min_match=3, min_cont=1)
    assert mlen2 >= 3
    assert cont2 == [99, 100]


def test_shadow_view_json_escape_and_diff_matching():
    """Verify JSON-escape and unified-diff shadow views match across BPE/escape boundaries."""
    tok = _CharTokenizer()
    code_prompt = (
        "Edit the following function:\n"
        "def compute_metric(values, scale):\n"
        '    label = "total\\nresult"\n'
        "    acc = 0.0\n"
        "    for item in values:\n"
        "        acc += item * scale\n"
        "    return label, acc\n"
    )
    prompt_ids = tok.encode(code_prompt)
    view = ShadowViewSAM(prompt_ids, tokenizer=tok)
    assert view.json_sam is not None
    assert view.diff_sam is not None

    # 1. JSON-escaped tool-call output: raw prompt has literal newlines and quotes, NOT \\n or \".
    json_prefix = '{"content": "def compute_metric(values, scale):\\n    label = \\"'
    view.extend(tok.encode(json_prefix))
    mlen, cont = view.query_best(n_want=20, min_match=6)
    expected_json_cont = tok.encode('total\\\\nresult\\"\\n')
    assert mlen >= 6
    assert cont[:len(expected_json_cont)] == expected_json_cont, (
        f"JSON shadow mismatch: got {tok.decode(cont)!r}, expected prefix {tok.decode(expected_json_cont)!r}"
    )

    # 2. Unified-diff output: raw prompt has no leading '+' or '-' markers on each line.
    view_diff = ShadowViewSAM(prompt_ids, tokenizer=tok)
    diff_prefix = "```diff\n@@ -1,6 +1,6 @@\n+def compute_metric(values, scale):\n+    "
    view_diff.extend(tok.encode(diff_prefix))
    mlen_d, cont_d = view_diff.query_best(n_want=20, min_match=6)
    expected_diff_cont = tok.encode('label = "total\\n')
    assert mlen_d >= 6
    assert cont_d[:len(expected_diff_cont)] == expected_diff_cont, (
        f"Diff shadow mismatch: got {tok.decode(cont_d)!r}"
    )


def test_shadow_view_real_qwen4_tokenizer_if_present():
    """Test JSON-escape and diff shadow matching with the real Qwen4 BPE tokenizer when on VM 107."""
    model_dir = "/models/Qwen4-35B-A3B-Gaudi2-W4A8"
    if not os.path.isdir(model_dir):
        pytest.skip("Qwen4 model directory not present on this host")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    code_prompt = (
        "Refactor this file and return JSON {\"code\": \"...\"}:\n"
        "class RingBuffer:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.buf = [None] * capacity\n"
        "        self.head = 0\n"
        "        self.tail = 0\n"
        "    def push(self, item):\n"
        "        self.buf[self.tail] = item\n"
        "        self.tail = (self.tail + 1) % len(self.buf)\n"
    )
    prompt_ids = tok.encode(code_prompt, add_special_tokens=False)
    view = ShadowViewSAM(prompt_ids, tokenizer=tok)
    assert view.json_sam is not None and view.diff_sam is not None

    # JSON-escaped generation crosses newline + indentation boundary where raw BPE tokens diverge completely.
    escaped_full = json.dumps(code_prompt, ensure_ascii=False)[1:-1]
    escaped_ids = tok.encode(escaped_full, add_special_tokens=False)
    split = len(escaped_ids) // 2
    view.extend(escaped_ids[:split])
    mlen, cont = view.query_best(n_want=4, min_match=3)
    assert mlen >= 3
    assert cont == escaped_ids[split:split + 4]


@pytest.mark.parametrize("k", [2, 4])
def test_blend_async_sam_drafts_compiled_hpu_parity(k: int):
    """Verify compiled HPU 2-step pipelined blend_async_sam_drafts_impl across all acceptance counts & queue depths."""
    dev = _device()
    B = 4
    ext_w = 3 * k + 2
    mtp = torch.arange(1000, 1000 + B * k, dtype=torch.int32).view(B, k)
    sam_ext = torch.full((B, ext_w), -1, dtype=torch.int32)
    for r in range(B):
        sam_ext[r] = torch.arange(100 * (r + 1), 100 * (r + 1) + ext_w, dtype=torch.int32)
    # Row 0: queue-depth-1 (prev all -1 -> v1=0), cur v2=1 match -> expects E[1:1+k]
    # Row 1: queue-depth-2 (prev v1=k+1, cur v2=k+1) full-accept streaming -> expects E[2k+2 : 3k+2]
    # Row 2: queue-depth-2 (prev v1=2 matches, cur col 1 diverges!) -> MUST keep mtp[2]
    # Row 3: queue-depth-2 (prev v1=1, cur v2=2, partial tail: only E[3] left) -> expects [E[3], -1, ...]
    sam_ext[3, 4:] = -1

    prev = torch.full((B, k + 1), -1, dtype=torch.int32)
    prev[1, :] = sam_ext[1, :k + 1]  # v1 = k+1
    prev[2, :2] = sam_ext[2, :2]     # v1 = 2
    prev[3, 0] = sam_ext[3, 0]       # v1 = 1

    sampled = torch.full((B, k + 1), -1, dtype=torch.int32)
    sampled[0, 0] = sam_ext[0, 0]                   # v1=0, v2=1
    sampled[1, :] = sam_ext[1, k + 1:2 * k + 2]     # v1=k+1, v2=k+1
    sampled[2, 0] = sam_ext[2, 2]
    sampled[2, 1] = 99999                           # mismatch at cur col 1!
    sampled[3, :2] = sam_ext[3, 1:3]                # v1=1, v2=2 -> v_tot=3 -> [E[3], -1, ...]

    ref = blend_async_sam_drafts_impl(mtp, sampled, prev, sam_ext, k)
    fn = _compile_hpu(lambda m, s, p, e: blend_async_sam_drafts_impl(m, s, p, e, k))
    out = fn(mtp.to(dev), sampled.to(dev), prev.to(dev), sam_ext.to(dev)).cpu()

    assert torch.equal(out, ref)
    assert out[0].tolist() == sam_ext[0, 1:1 + k].tolist()
    assert out[1].tolist() == sam_ext[1, 2 * k + 2:3 * k + 2].tolist()
    assert out[2].tolist() == mtp[2].tolist()
    expected_r3 = [int(sam_ext[3, 3].item())] + [-1] * (k - 1)
    assert out[3].tolist() == expected_r3


def test_hpu_sam_drafter_lifecycle_and_zero_overhead_miss():
    """Verify HpuSamDrafter 2-step async queue tracking, no-op fast path on miss, and compiled blend on hit."""
    dev = _device()
    tok = _CharTokenizer()
    compile_fn = (lambda fn: torch.compile(fn, backend="hpu_backend", dynamic=False)) if dev.type == "hpu" else None
    drafter = HpuSamDrafter(device=dev, tokenizer=tok, min_match=3, compile_fn=compile_fn)

    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
    drafter.register_request("r1", prompt)
    drafter.register_request("r2", [1, 2, 3, 4, 5, 6])

    mtp = torch.tensor([[501, 502], [601, 602]], dtype=torch.int32, device=dev)
    sampled = torch.tensor([[40, 50, 60], [99, -1, -1]], dtype=torch.int32, device=dev)

    # Initially r1's tail [10..120] has no prior occurrence -> zero-hit fast no-op returns exact mtp object!
    out_miss = drafter.maybe_blend_async(["r1", "r2"], mtp, sampled)
    assert out_miss is mtp

    # Case 1 (1-step depth): step seq 1 delivered [10, 20, 30] -> now r1 matches with E=[40,50,60,70,80,...]
    seq1 = drafter.mark_async_step_submitted({"r1": 0, "r2": 1})
    drafter.enqueue_confirmed("r1", [10, 20, 30], step_seq=seq1)
    out_hit1 = drafter.maybe_blend_async(["r1", "r2"], mtp, sampled).cpu()
    assert out_hit1[0].tolist() == [70, 80]
    assert out_hit1[1].tolist() == [601, 602]

    # Case 2 (2-step batch_queue_size=2 depth): step seq 2 is IN FLIGHT (NOT yet enqueued!) with prev=[40,50,60]
    # and step seq 3 cur=[70,80,90] -> SAM MUST verify prev + cur on device and return [100, 110]!
    _seq2 = drafter.mark_async_step_submitted({"r1": 0, "r2": 1})
    prev_t = torch.tensor([[40, 50, 60], [1, -1, -1]], dtype=torch.int32, device=dev)
    cur_t = torch.tensor([[70, 80, 90], [2, -1, -1]], dtype=torch.int32, device=dev)
    out_hit2 = drafter.maybe_blend_async(["r1", "r2"], mtp, cur_t, prev_sampled_toks=prev_t).cpu()
    assert out_hit2[0].tolist() == [100, 110]
    assert out_hit2[1].tolist() == [601, 602]

    # Sync blend test
    drafter.extend_sync("r1", [40, 50, 60])
    out_sync = drafter.maybe_blend_sync(["r1", "r2"], mtp).cpu()
    assert out_sync[0].tolist() == [70, 80]
    assert out_sync[1].tolist() == [601, 602]

    drafter.remove_request("r1")
    drafter.remove_request("r2")
    assert len(drafter._views) == 0


def test_hpu_sam_drafter_lag_guard_atomic_step_resubmit_and_bucket_padding():
    """Verify lag > 1 skip, atomic step enqueue (including empty), resubmit min_step_seq, and padded bucket rows."""
    dev = _device()
    compile_fn = (lambda fn: torch.compile(fn, backend="hpu_backend", dynamic=False)) if dev.type == "hpu" else None
    drafter = HpuSamDrafter(device=dev, tokenizer=None, min_match=3, compile_fn=compile_fn)

    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    drafter.register_request("r1", prompt)
    # Padded decode bucket size 4 with only 1 active request ("r1") and sampled_toks having 1 row.
    mtp_pad = torch.full((4, 2), 999, dtype=torch.int32, device=dev)
    sampled_1 = torch.tensor([[40, 50, 60]], dtype=torch.int32, device=dev)

    # Atomic step enqueue advances _last_ingested_seq even on empty step.
    seq1 = drafter.mark_async_step_submitted({"r1": 0})
    drafter.enqueue_confirmed_step(seq1, [("r1", [10, 20, 30])])
    out_pad = drafter.maybe_blend_async(["r1"], mtp_pad, sampled_1).cpu()
    assert out_pad[0].tolist() == [70, 80]
    assert out_pad[1].tolist() == [999, 999]

    # Empty step seq2 advances _last_ingested_seq cleanly so lag stays 0.
    seq2 = drafter.mark_async_step_submitted({})
    drafter.enqueue_confirmed_step(seq2, [])
    drafter.drain_pending()
    assert drafter._last_ingested_seq == seq2

    # Two un-ingested steps -> lag == 2 > 1 -> MUST skip blend safely (returns exact mtp_pad).
    seq3 = drafter.mark_async_step_submitted({"r1": 0})
    seq4 = drafter.mark_async_step_submitted({"r1": 0})
    assert seq4 - drafter._last_ingested_seq == 2
    assert drafter.maybe_blend_async(["r1"], mtp_pad, sampled_1, prev_sampled_toks=sampled_1) is mtp_pad

    # Resubmit same req_id before stale seq3/seq4 callbacks arrive: stale tokens must NOT pollute new view!
    drafter.remove_request("r1")
    drafter.register_request("r1", [1, 2, 3, 4, 5])
    drafter.enqueue_confirmed_step(seq3, [("r1", [999, 998])])
    drafter.enqueue_confirmed_step(seq4, [("r1", [997, 996])])
    drafter.drain_pending()
    assert drafter._views["r1"].tail == [1, 2, 3, 4, 5]

    # Bounded raw_sam window rolls cleanly on long generations.
    long_view = ShadowViewSAM(list(range(600)), tokenizer=None, max_raw_tokens=256)
    assert len(long_view.raw_sam.tokens) == 256
    long_view.extend(list(range(600, 900)))
    assert len(long_view.raw_sam.tokens) <= 512


def test_token_sam_repeated_tokens_older_occurrence():
    """TokenSAM locates eligible older occurrences (including clone states and recency priority)."""
    sam = TokenSAM([7] * 6)
    mlen2, cont2 = sam.query_suffix([7] * 3, 3, min_match=3, min_cont=2)
    assert mlen2 == 3
    assert len(cont2) >= 2 and cont2[:2] == [7, 7]

    mlen3, cont3 = sam.query_suffix([7] * 3, 3, min_match=3, min_cont=3)
    assert mlen3 == 3
    assert cont3 == [7, 7, 7]

    # Prefix before repeated run triggers SAM state cloning; verify cloned state preserves first_pos / prev2_pos.
    clone_sam = TokenSAM([1, 7, 7, 7, 7, 7, 9])
    mlen_c, cont_c = clone_sam.query_suffix([7, 7, 7], 3, min_match=3, min_cont=2)
    assert mlen_c == 3
    assert cont_c == [7, 9]

    # Verify strict recency priority (last -> prev -> prev2 -> first) across 4+ occurrences with distinct tails.
    # Occurrences of [10, 20, 30]:
    #   occ 0 (first_pos): followed by [100, 101, 102, 103, ...]
    #   occ 1 (prev2_pos): followed by [200, 201, ...]
    #   occ 2 (prev_pos):  followed by [300, ...]
    #   occ 3 (last_pos):  terminal (0 continuation tokens)
    rec_seq = [
        10, 20, 30, 100, 101, 102, 103,
        10, 20, 30, 200, 201,
        10, 20, 30, 300,
        10, 20, 30,
    ]
    rec_sam = TokenSAM(rec_seq)
    # min_cont=1 picks prev_pos -> [300, 10, 20]
    m1, c1 = rec_sam.query_suffix([10, 20, 30], 3, min_match=3, min_cont=1)
    assert m1 == 3 and c1[0] == 300
    # min_cont=5 skips last_pos (0) and prev_pos (4), picks prev2_pos -> [200, 201, 10]
    m2, c2 = rec_sam.query_suffix([10, 20, 30], 3, min_match=3, min_cont=5)
    assert m2 == 3 and c2[:2] == [200, 201]
    # min_cont=10 skips last/prev/prev2, falls back to first_pos -> [100, 101, 102]
    m3, c3 = rec_sam.query_suffix([10, 20, 30], 3, min_match=3, min_cont=10)
    assert m3 == 3 and c3 == [100, 101, 102]

    # Even across long repeated runs past _MAX_LINK_PROPAGATE, first_pos retains an eligible occurrence.
    long_sam = TokenSAM([7] * 50)
    mlen_long, cont_long = long_sam.query_suffix([7] * 3, 5, min_match=3, min_cont=10)
    assert mlen_long == 3
    assert cont_long == [7, 7, 7, 7, 7]


def test_hpu_sam_drafter_preemption_resume_and_reentry_isolation():
    """Preempted request restores confirmed tail without polluting shadow views, and re-entry isolates prev_map."""
    dev = _device()
    tok = _CharTokenizer()
    drafter = HpuSamDrafter(device=dev, tokenizer=tok, min_match=3, compile_fn=None)
    prompt_text = (
        "def f(x):\n"
        '    msg = "alpha\\nbeta"\n'
        "    return msg\n"
    )
    prompt_ids = tok.encode(prompt_text)
    restored_text = 'UNIQUE_OUT_MARKER_XYZ\n    msg = "'
    restored_ids = tok.encode(restored_text)
    drafter.register_request("r-preempt", prompt_ids, output_token_ids=restored_ids)

    view = drafter._views["r-preempt"]
    assert view.tail[-len(restored_ids):] == restored_ids
    # Shadow views must be built strictly from prompt_ids (must not contain restored_outputs marker).
    assert view.json_sam is not None
    marker_ids = tok.encode("UNIQUE_OUT_MARKER_XYZ")
    assert view.json_sam.query_suffix(marker_ids, 4, min_match=6, min_cont=1) == (0, [])

    # Sync blend queries from restored tail and matches prompt continuation.
    mtp = torch.tensor([[501, 502, 503, 504]], dtype=torch.int32, device=dev)
    out = drafter.maybe_blend_sync(["r-preempt"], mtp).cpu()
    assert out[0].tolist() == tok.encode("alph")

    # Re-registering same req_id without prior remove_request overwrites old view and clears stale lag==1 prev_map.
    _seq_old = drafter.mark_async_step_submitted({"r-preempt": 0})
    drafter.register_request("r-preempt", [10, 20, 30, 40, 50, 60, 10, 20, 30])
    assert drafter._views["r-preempt"].tail == [10, 20, 30, 40, 50, 60, 10, 20, 30]
    assert drafter._last_submitted_step is not None and "r-preempt" not in drafter._last_submitted_step[1]
    # Even with lag == 1 and stale prev_toks on row 0, new view must ignore stale prev_toks (v1=0) and match cur=[40, 50]!
    prev_stale = torch.tensor([[999, 998, 997]], dtype=torch.int32, device=dev)
    cur_new = torch.tensor([[40, 50, -1]], dtype=torch.int32, device=dev)
    mtp2 = torch.tensor([[701, 702]], dtype=torch.int32, device=dev)
    out_reentry = drafter.maybe_blend_async(["r-preempt"], mtp2, cur_new, prev_sampled_toks=prev_stale).cpu()
    assert out_reentry[0].tolist() == [60, 10]
