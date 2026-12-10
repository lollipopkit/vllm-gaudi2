# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Qwen4 MTP sparse QSA indexer reuse across draft steps."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from vllm_gaudi.models.qwen4_exp import HpuQwen4ExpForwardMetadata, HpuQwen4ExpQSAAttention
from vllm_gaudi.v1.spec_decode.hpu_eagle import HpuEagleProposer


class _IdentityNorm(nn.Module):

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _IdentityRotary(nn.Module):

    def __init__(self, rotary_dim: int = 4, max_pos: int = 128) -> None:
        super().__init__()
        self.rotary_dim = rotary_dim
        half = rotary_dim // 2
        cos_sin = torch.cat(
            (torch.ones(max_pos, half, dtype=torch.bfloat16), torch.zeros(max_pos, half, dtype=torch.bfloat16)),
            dim=-1,
        )
        self.register_buffer("cos_sin_cache", cos_sin)

    def _match_cos_sin_cache_dtype(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.cos_sin_cache.to(dtype=tensor.dtype, device=tensor.device)

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
        return q, k


class _LinearTuple(nn.Module):

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False, dtype=torch.bfloat16)
        self.call_count = 0

    def forward(self, x: torch.Tensor):
        self.call_count += 1
        return self.linear(x), None


def _build_tiny_qsa_attn(
    *,
    block_topk: int = 4,
    compress_ratio: int = 4,
    attn_block_size: int = 16,
    total_blocks: int = 32,
    hidden_size: int = 32,
    head_dim: int = 16,
    num_heads: int = 2,
    num_kv_heads: int = 1,
    index_n_heads: int = 2,
    index_head_dim: int = 8,
) -> HpuQwen4ExpQSAAttention:
    attn = HpuQwen4ExpQSAAttention.__new__(HpuQwen4ExpQSAAttention)
    nn.Module.__init__(attn)
    attn.hidden_size = hidden_size
    attn.num_heads = num_heads
    attn.num_kv_heads = num_kv_heads
    attn.head_dim = head_dim
    attn.q_size = num_heads * head_dim
    attn.kv_size = num_kv_heads * head_dim
    attn.scale = head_dim ** -0.5
    attn._compile_sparse_qsa = True
    attn._use_tpc_qsa_indexer_prep = False
    attn._FAST_INDEXER_RING = True

    idx = nn.Module()
    idx.index_n_heads = index_n_heads
    idx.index_kv_heads = 1
    idx.index_head_dim = index_head_dim
    idx.compress_ratio = compress_ratio
    idx.block_topk = block_topk
    idx.token_topk = block_topk * compress_ratio
    idx.output_width = block_topk * compress_ratio + (compress_ratio - 1)
    idx.attn_block_size = attn_block_size
    idx.groups_per_block = attn_block_size // compress_ratio
    idx.ring_cap = compress_ratio * 2
    idx.total_blocks = total_blocks
    idx.pad_block_id = total_blocks - 1
    idx.pad_slot_start = (total_blocks - 1) * attn_block_size
    idx.index_qk_proj = _LinearTuple(hidden_size, (index_n_heads + 1) * index_head_dim)
    idx._index_k_weight = idx.index_qk_proj.linear.weight[index_n_heads * index_head_dim:].detach().clone()
    idx.q_layernorm = _IdentityNorm(index_head_dim)
    idx.k_layernorm = _IdentityNorm(index_head_dim)
    idx.register_buffer(
        "compressed_cache",
        torch.randn(total_blocks, idx.groups_per_block, index_head_dim, dtype=torch.bfloat16) * 0.1,
    )
    idx.register_buffer(
        "raw_key_ring",
        torch.zeros(total_blocks, idx.ring_cap, index_head_dim, dtype=torch.bfloat16),
    )
    attn.indexer = idx
    attn.rotary_emb = _IdentityRotary()
    attn.o_proj = _LinearTuple(attn.q_size, hidden_size)

    total_slots = total_blocks * attn_block_size
    kc = torch.randn(total_slots, num_kv_heads, head_dim, dtype=torch.bfloat16) * 0.1
    vc = torch.randn(total_slots, num_kv_heads, head_dim, dtype=torch.bfloat16) * 0.1
    attn.kv_cache = [kc, vc]
    return attn


def _make_sparse_md(
    bt: torch.Tensor,
    slot_mapping: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int = 16,
    qsa_max_blocks: int = 8,
) -> HpuQwen4ExpForwardMetadata:
    raw_md = types.SimpleNamespace(
        is_prompt=False,
        block_size=block_size,
        context_lens_tensor=None,
        slot_mapping=slot_mapping,
        block_list=None,
        block_mapping=None,
        block_groups=None,
        attn_bias=None,
        qsa_dense_decode_ok=False,
        qsa_block_table_dev=bt,
        qsa_max_blocks=qsa_max_blocks,
        decode_total_seq_lens_tensor=seq_lens,
        seq_lens_tensor=seq_lens,
        query_start_loc=None,
    )
    return HpuQwen4ExpForwardMetadata(raw_md, num_tokens=int(slot_mapping.numel()))


def test_sparse_decode_emit_and_reuse_skips_qk_proj_and_patches_group_boundary():
    torch.manual_seed(42)
    attn = _build_tiny_qsa_attn(block_topk=4, compress_ratio=4, attn_block_size=16, total_blocks=32)

    # Mixed batch B=3:
    #   req 0: pos=38 (seq_len=39 -> vis=9 > k=4, tail=3) -> next pos=39 (vis=10, crosses 4-tok boundary!)
    #   req 1: pos=11 (seq_len=12 -> vis=3 <= k=4, tail=0) -> next pos=12 (vis=3) & pos=15 (vis=4 <= k=4)
    #   req 2: padded slot (pad_slot_start=31*16=496) -> token_mask=False
    bt = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [8, 9, 10, 11, 12, 13, 14, 15],
            [31, 31, 31, 31, 31, 31, 31, 31],
        ],
        dtype=torch.int32,
    )
    pad_slot = attn.indexer.pad_slot_start

    # Step 0: emit (best_idx, visible)
    h0 = torch.randn(3, 32, dtype=torch.bfloat16)
    pos0 = torch.tensor([38, 11, 0], dtype=torch.int32)
    slots0 = torch.tensor([2 * 16 + 6, 8 * 16 + 11, pad_slot], dtype=torch.int32)
    sl0 = torch.tensor([39, 12, 1], dtype=torch.int32)
    md0 = _make_sparse_md(bt, slots0, sl0)
    q0 = torch.randn(3, attn.q_size, dtype=torch.bfloat16)
    k0 = torch.randn(3, attn.kv_size, dtype=torch.bfloat16)
    v0 = torch.randn(3, attn.kv_size, dtype=torch.bfloat16)
    g0 = torch.randn(3, attn.q_size, dtype=torch.bfloat16)

    out0, best_idx0, vis0 = attn._forward_sparse_decode(
        h0, pos0, q0, k0, v0, g0, md0, return_indexer_state=True
    )
    assert out0.shape == (3, 32)
    assert best_idx0.shape == (3, 4)
    assert best_idx0.dtype == torch.int32
    assert vis0.tolist() == [9, 3, 0]
    assert attn.indexer.index_qk_proj.call_count == 1

    # Step 1: advance by +1 token (req 0 crosses group 9 completion: pos 39 -> vis=10;
    # req 1 goes pos 12 -> vis=3 <= 4; req 2 stays padded).
    h1 = torch.randn(3, 32, dtype=torch.bfloat16)
    pos1 = torch.tensor([39, 12, 0], dtype=torch.int32)
    slots1 = torch.tensor([2 * 16 + 7, 8 * 16 + 12, pad_slot], dtype=torch.int32)
    sl1 = torch.tensor([40, 13, 1], dtype=torch.int32)
    md1 = _make_sparse_md(bt, slots1, sl1)
    q1 = torch.randn(3, attn.q_size, dtype=torch.bfloat16)
    k1 = torch.randn(3, attn.kv_size, dtype=torch.bfloat16)
    v1 = torch.randn(3, attn.kv_size, dtype=torch.bfloat16)
    g1 = torch.randn(3, attn.q_size, dtype=torch.bfloat16)

    ring_before = attn.indexer.raw_key_ring[2, 7].clone()
    out1, best_idx1, vis1 = attn._forward_sparse_decode(
        h1,
        pos1,
        q1,
        k1,
        v1,
        g1,
        md1,
        reuse_indexer_state=(best_idx0, vis0),
        return_indexer_state=True,
    )
    # Must use key-only linear instead of full index_qk_proj.
    assert attn.indexer.index_qk_proj.call_count == 1
    # Must still update raw_key_ring on step 1.
    assert not torch.equal(attn.indexer.raw_key_ring[2, 7], ring_before)
    assert vis1.tolist() == [10, 3, 0]
    # Req 0 crossed boundary: newly completed group 9 prepended to slot 0, dropping lowest-scoring tail slot.
    assert int(best_idx1[0, 0].item()) == 9
    assert best_idx1[0, 1:].tolist() == best_idx0[0, :-1].tolist()
    # Req 1 has visible=3 <= k=4: exact [0, 1, 2, 3] clamped by visible-1=2.
    assert best_idx1[1, :3].tolist() == [0, 1, 2]
    assert out1.shape == (3, 32)
    assert torch.isfinite(out1).all()

    # Step 2 (k>=5 boundary test): advance req 0 by +5 so two groups (9 and 10) complete.
    pos2 = torch.tensor([43, 15, 0], dtype=torch.int32)
    slots2 = torch.tensor([2 * 16 + 11, 8 * 16 + 15, pad_slot], dtype=torch.int32)
    sl2 = torch.tensor([44, 16, 1], dtype=torch.int32)
    md2 = _make_sparse_md(bt, slots2, sl2)
    _, best_idx2, vis2 = attn._forward_sparse_decode(
        h1,
        pos2,
        q1,
        k1,
        v1,
        g1,
        md2,
        reuse_indexer_state=(best_idx0, vis0),
        return_indexer_state=True,
    )
    assert vis2.tolist() == [11, 4, 0]
    assert best_idx2[0, :2].tolist() == [10, 9]
    assert best_idx2[0, 2:].tolist() == best_idx0[0, :-2].tolist()
    assert best_idx2[1].tolist() == [0, 1, 2, 3]


def test_sparse_decode_reuse_k2_mrope_clamp_and_short_to_sparse_crossing():
    torch.manual_seed(7)
    # block_topk=2 verifies zero 0-width torch.cat slices and boundary clamping.
    attn = _build_tiny_qsa_attn(block_topk=2, compress_ratio=4, attn_block_size=16, total_blocks=32)
    bt = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [8, 9, 10, 11, 12, 13, 14, 15],
        ],
        dtype=torch.int32,
    )
    h = torch.randn(2, 32, dtype=torch.bfloat16)
    q = torch.randn(2, attn.q_size, dtype=torch.bfloat16)
    k = torch.randn(2, attn.kv_size, dtype=torch.bfloat16)
    v = torch.randn(2, attn.kv_size, dtype=torch.bfloat16)
    g = torch.randn(2, attn.q_size, dtype=torch.bfloat16)

    # Req 0: short-to-sparse crossing (prev_vis=2 <= k=2 -> vis=3 > k=2).
    # Req 1: defense-in-depth clamp if prev_vis=10 > vis=5 (e.g. negative M-RoPE delta fallback).
    reused_idx = torch.tensor([[0, 1], [9, 8]], dtype=torch.int32)
    prev_vis = torch.tensor([2, 10], dtype=torch.int32)
    # 3D M-RoPE positions [3, B]
    pos_3d = torch.tensor([[11, 19], [11, 19], [11, 19]], dtype=torch.int32)
    slots = torch.tensor([11, 8 * 16 + 3], dtype=torch.int32)
    sl = torch.tensor([12, 20], dtype=torch.int32)
    md = _make_sparse_md(bt, slots, sl)
    out, best_idx, vis = attn._forward_sparse_decode(
        h,
        pos_3d,
        q,
        k,
        v,
        g,
        md,
        reuse_indexer_state=(reused_idx, prev_vis),
        return_indexer_state=True,
    )
    assert vis.tolist() == [3, 5]
    assert best_idx[0].tolist() == [2, 0]
    assert int(best_idx[1].max().item()) <= 4
    assert torch.isfinite(out).all()


def test_eagle_proposer_rolls_qsa_state_across_k5():
    seen_vis: list[list[int]] = []

    class _FakeInnerMTP:
        supports_fused_k1_argmax = True
        supports_fused_step_with_next = True
        supports_qsa_indexer_reuse = True

    class _FakeWrapper:

        def __init__(self) -> None:
            self.model = _FakeInnerMTP()
            self.step = 0

        def __call__(self, **kwargs):
            self.step += 1
            lti = kwargs["last_token_indices"]
            B = int(lti.shape[0])
            draft = torch.full((B, ), self.step, dtype=torch.int32)
            if "reuse_qsa_indexer_state" in kwargs:
                seen_vis.append(kwargs["reuse_qsa_indexer_state"][1].tolist())
                prev_v = kwargs["reuse_qsa_indexer_state"][1]
                nxt_v = prev_v + 1
            else:
                nxt_v = torch.full((B, ), 100, dtype=torch.int32)
            if kwargs.get("return_next_step_state", False):
                nxt_h = torch.zeros((B, 16), dtype=torch.bfloat16)
                nxt_p = torch.full((B, ), 400 + self.step, dtype=torch.int32)
                bidx = torch.arange(4, dtype=torch.int32).unsqueeze(0).expand(B, 4).clone()
                return draft, nxt_h, nxt_p, bidx, nxt_v
            return draft

    proposer = HpuEagleProposer.__new__(HpuEagleProposer)
    proposer.method = "mtp"
    proposer.num_speculative_tokens = 5
    proposer.max_model_len = 8192
    proposer.device = torch.device("cpu")
    proposer.model = _FakeWrapper()
    bt_dev = torch.zeros((2, 8), dtype=torch.int32)
    pad_slots = torch.zeros((2, ), dtype=torch.int32)
    proposer._prepare_step_block_table_dev = lambda *a, **kw: (bt_dev, pad_slots)
    proposer._advance_step_attn_metadata_device = lambda md, btd, ps, g, pos, ns, r: (pos + 1, pos + 1, md)

    common_md = types.SimpleNamespace(
        is_prompt=False,
        qsa_dense_decode_ok=False,
        qsa_max_blocks=8,
        qsa_block_table_dev=bt_dev,
        block_list=torch.zeros((2, ), dtype=torch.int32),
        block_groups=torch.zeros((2, ), dtype=torch.int32),
        block_usage=torch.ones((2, ), dtype=torch.float32),
    )
    runner = types.SimpleNamespace(is_qwen4_exp=True, use_contiguous_pa=False, uses_mrope=False)
    out = proposer.propose(
        target_token_ids=torch.zeros((12, ), dtype=torch.int32),
        target_positions=torch.arange(12, dtype=torch.int32),
        target_hidden_states=torch.zeros((12, 16), dtype=torch.bfloat16),
        last_token_indices=torch.tensor([5, 11], dtype=torch.int32),
        common_attn_metadata=common_md,
        block_table_cpu_tensor=torch.zeros((2, 8), dtype=torch.int32),
        model_runner=runner,
    )
    assert out.shape == (2, 5)
    # Rolling state: each draft step receives the updated visible count from the previous step.
    assert seen_vis == [[100, 100], [101, 101], [102, 102], [103, 103]]


@pytest.mark.parametrize("dense_ok", [False, True])
def test_eagle_proposer_wires_qsa_indexer_reuse_for_k3(dense_ok: bool):
    calls: list[dict] = []

    class _FakeInnerMTP:
        supports_fused_k1_argmax = True
        supports_fused_step_with_next = True
        supports_qsa_indexer_reuse = True

    class _FakeWrapper:

        def __init__(self) -> None:
            self.model = _FakeInnerMTP()

        def __call__(self, **kwargs):
            calls.append(dict(kwargs))
            lti = kwargs["last_token_indices"]
            B = int(lti.shape[0])
            draft = torch.full((B, ), 7 + len(calls), dtype=torch.int32)
            if kwargs.get("return_next_step_state", False):
                nxt_h = torch.zeros((B, 16), dtype=torch.bfloat16)
                nxt_p = torch.full((B, ), 3000 + len(calls), dtype=torch.int32)
                if kwargs.get("emit_qsa_indexer_state", False):
                    bidx = torch.arange(4, dtype=torch.int32).unsqueeze(0).expand(B, 4).clone()
                    vis = torch.full((B, ), 750, dtype=torch.int32)
                    return draft, nxt_h, nxt_p, bidx, vis
                return draft, nxt_h, nxt_p
            return draft

    proposer = HpuEagleProposer.__new__(HpuEagleProposer)
    proposer.method = "mtp"
    proposer.num_speculative_tokens = 3
    proposer.max_model_len = 8192
    proposer.device = torch.device("cpu")
    proposer.model = _FakeWrapper()

    bt_dev = torch.zeros((2, 8), dtype=torch.int32)
    pad_slots = torch.zeros((2, ), dtype=torch.int32)

    def _fake_prep_bt(bt_cpu, bs, runner, min_cols=0, existing_bt=None):
        return bt_dev, pad_slots

    def _fake_adv(md, btd, ps, grp_idx, positions, num_seq, runner):
        nxt = positions + 1
        return nxt, nxt, md

    proposer._prepare_step_block_table_dev = _fake_prep_bt
    proposer._advance_step_attn_metadata_device = _fake_adv

    common_md = types.SimpleNamespace(
        is_prompt=False,
        qsa_dense_decode_ok=dense_ok,
        qsa_max_blocks=0 if dense_ok else 8,
        qsa_block_table_dev=None if dense_ok else bt_dev,
        block_list=torch.zeros((2, ), dtype=torch.int32),
        block_groups=torch.zeros((2, ), dtype=torch.int32),
        block_usage=torch.ones((2, ), dtype=torch.float32),
    )
    runner = types.SimpleNamespace(is_qwen4_exp=True, use_contiguous_pa=False, uses_mrope=False)

    out = proposer.propose(
        target_token_ids=torch.zeros((6, ), dtype=torch.int32),
        target_positions=torch.arange(6, dtype=torch.int32),
        target_hidden_states=torch.zeros((6, 16), dtype=torch.bfloat16),
        last_token_indices=torch.tensor([2, 5], dtype=torch.int32),
        common_attn_metadata=common_md,
        block_table_cpu_tensor=torch.zeros((2, 8), dtype=torch.int32),
        model_runner=runner,
    )
    assert out.shape == (2, 3)
    assert len(calls) == 3
    if not dense_ok:
        assert calls[0].get("emit_qsa_indexer_state") is True
        assert "reuse_qsa_indexer_state" not in calls[0]
        assert "reuse_qsa_indexer_state" in calls[1]
        assert "reuse_qsa_indexer_state" in calls[2]
        assert calls[1]["reuse_qsa_indexer_state"][0].shape == (2, 4)
        assert calls[2]["reuse_qsa_indexer_state"][1].tolist() == [750, 750]
    else:
        for c in calls:
            assert not c.get("emit_qsa_indexer_state", False)
            assert "reuse_qsa_indexer_state" not in c
