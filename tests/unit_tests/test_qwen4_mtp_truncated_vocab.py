# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Qwen4 MTP truncated draft vocabulary head."""

from __future__ import annotations

import json
import types

import pytest
import torch
import torch.nn as nn

from vllm_gaudi.models.qwen4_exp import (
    HpuQwen4ExpForCausalLM,
    HpuQwen4ExpMTP,
    _HPUTruncatedDraftLMHead,
    build_qwen4_draft_vocab_ids,
)


def test_build_qwen4_draft_vocab_ids_bilingual_and_specials():
    ids = build_qwen4_draft_vocab_ids(vocab_size=248320, target_size=65536)
    assert len(ids) == 65536
    assert ids == sorted(set(ids))
    assert ids[:256] == list(range(256))
    for sid in range(248044, 248077):
        assert sid in ids
    assert any(95500 <= tid < 147456 for tid in ids)

    # Even when target_size=256 < len(must_have)=289, specials must NOT be truncated.
    ids_small = build_qwen4_draft_vocab_ids(vocab_size=248320, target_size=256)
    assert len(ids_small) == 384  # rounded up to 128-multiple >= 289
    for sid in range(248044, 248077):
        assert sid in ids_small

    # Empty generator special_ids still falls back to Qwen4 default specials.
    ids_gen = build_qwen4_draft_vocab_ids(vocab_size=248320, target_size=65536, special_ids=(x for x in ()))
    assert 248044 in ids_gen

    # 128-alignment enforced and >= vocab_size returns full vocab.
    ids_align = build_qwen4_draft_vocab_ids(vocab_size=2048, target_size=600)
    assert len(ids_align) == 512
    assert build_qwen4_draft_vocab_ids(vocab_size=1024, target_size=0) == list(range(1024))
    assert build_qwen4_draft_vocab_ids(vocab_size=1024, target_size=2048) == list(range(1024))


def test_build_qwen4_draft_vocab_ids_from_file_and_errors(tmp_path):
    p = tmp_path / "vocab.json"
    custom = [500, 777, 1020, 42, 500]
    p.write_text(json.dumps({"token_ids": custom}), encoding="utf-8")
    # Explicit target_size
    ids = build_qwen4_draft_vocab_ids(
        vocab_size=2048,
        target_size=512,
        special_ids=[2000, 2001],
        vocab_file=str(p),
    )
    assert len(ids) == 512
    assert ids == sorted(set(ids))
    for req in (0, 255, 500, 777, 1020, 2000, 2001):
        assert req in ids

    # Inferred target_size when target_size=0 (256 bytes + 3 custom + 2 specials = 261 -> 384)
    ids_inf = build_qwen4_draft_vocab_ids(
        vocab_size=2048,
        target_size=0,
        special_ids=[2000, 2001],
        vocab_file=str(p),
    )
    assert len(ids_inf) == 384
    for req in (500, 777, 1020, 2000, 2001):
        assert req in ids_inf

    # Invalid files raise informative ValueError rather than silent fallback.
    bad_empty = tmp_path / "empty.json"
    bad_empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_FILE"):
        build_qwen4_draft_vocab_ids(2048, 512, vocab_file=str(bad_empty))

    bad_bool = tmp_path / "bool.json"
    bad_bool.write_text(json.dumps([True, 10]), encoding="utf-8")
    with pytest.raises(ValueError, match="Boolean token id"):
        build_qwen4_draft_vocab_ids(2048, 512, vocab_file=str(bad_bool))

    with pytest.raises(ValueError, match="Failed to read"):
        build_qwen4_draft_vocab_ids(2048, 512, vocab_file=str(tmp_path / "missing.json"))


def test_truncated_draft_lm_head_bf16_padded_zero_row_and_guards():
    torch.manual_seed(0)
    V, V_pad, H = 1000, 1024, 32  # simulates 64-aligned ParallelLMHead padding
    full_w = torch.randn(V_pad, H, dtype=torch.bfloat16)
    head = types.SimpleNamespace(weight=nn.Parameter(full_w, requires_grad=False), tp_size=1)

    mtp = HpuQwen4ExpMTP.__new__(HpuQwen4ExpMTP)
    nn.Module.__init__(mtp)
    mtp.config = types.SimpleNamespace(vocab_size=V, hidden_size=H, eos_token_id=900)
    mtp._draft_vocab_size = 512
    mtp._draft_vocab_file = None
    mtp._draft_lm_head = None
    mtp.lm_head = head

    assert mtp.setup_truncated_draft_lm_head(head)
    assert isinstance(mtp._draft_lm_head, _HPUTruncatedDraftLMHead)
    assert mtp._draft_lm_head.weight.shape == (512, H)
    assert mtp._draft_lm_head.token_id_map.dtype == torch.int32
    assert 900 in mtp._draft_lm_head.token_id_map.tolist()

    # Exact match on covered tokens (including eos=900)
    target_ids = [10, 255, 900]
    x = torch.stack([full_w[tid] * 10.0 for tid in target_ids], dim=0)
    full_argmax = torch.nn.functional.linear(x, full_w[:V]).argmax(dim=-1).to(torch.int32)
    draft_argmax = mtp._draft_argmax(x)
    assert draft_argmax.dtype == torch.int32
    assert draft_argmax.tolist() == target_ids
    assert draft_argmax.tolist() == full_argmax.tolist()

    # 0-row warmup safety
    empty_out = mtp._draft_argmax(torch.empty((0, H), dtype=torch.bfloat16))
    assert empty_out.shape == (0, ) and empty_out.dtype == torch.int32

    # TP > 1 skipped cleanly
    head_tp2 = types.SimpleNamespace(weight=nn.Parameter(full_w, requires_grad=False), tp_size=2)
    assert not mtp.setup_truncated_draft_lm_head(head_tp2)
    assert mtp._draft_lm_head is None

    # FP8 without valid 1-D per-row scale skipped cleanly (never falls into F.linear(bf16, fp8))
    fp8_w = torch.zeros((V_pad, H), dtype=torch.float8_e4m3fn)
    head_fp8_bad = types.SimpleNamespace(weight=nn.Parameter(fp8_w, requires_grad=False), tp_size=1)
    assert not mtp.setup_truncated_draft_lm_head(head_fp8_bad)
    assert mtp._draft_lm_head is None

    # Unsupported quant_method skipped cleanly
    class _FakeAWQMethod:
        pass

    head_awq = types.SimpleNamespace(
        weight=nn.Parameter(full_w, requires_grad=False),
        quant_method=_FakeAWQMethod(),
        tp_size=1,
    )
    assert not mtp.setup_truncated_draft_lm_head(head_awq)


def test_causal_lm_process_weights_after_loading_no_mtp_attr_error():
    called = []
    clm = HpuQwen4ExpForCausalLM.__new__(HpuQwen4ExpForCausalLM)
    nn.Module.__init__(clm)
    clm.model = types.SimpleNamespace(process_weights_after_loading=lambda: called.append(True))
    clm.process_weights_after_loading()
    assert called == [True]
