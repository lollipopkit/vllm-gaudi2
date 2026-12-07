# SPDX-License-Identifier: Apache-2.0
"""Unit tests for offline Qwen4 Gaudi2 W4A8 + FP8 pre-quantization converter and loader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_qwen4_gaudi2 as conv  # noqa: E402


def test_pack_w4a8_matches_runtime_bit_exact(monkeypatch: pytest.MonkeyPatch):
    """Verify offline W4A8 packing matches runtime pack_tpc_w4a8_moe_weights bit-for-bit."""
    from vllm_gaudi.models.inkling2.hpu import tpc_ops
    from vllm_gaudi.ops import hpu_moe_combine as hm

    monkeypatch.setattr(tpc_ops, "has_tpc_w4a8_moe", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_moe_grouped", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_moe_topk_sum", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_w4_mme_prefill", lambda: True)

    torch.manual_seed(42)
    e, inter, h = 4, 128, 256
    w13 = (torch.randn(e, 2 * inter, h) * 10.0).clamp(-240, 240).to(torch.float8_e4m3fn)
    s13 = torch.rand(e, (2 * inter) // 128, h // 128) * 0.05 + 0.01
    w2 = (torch.randn(e, h, inter) * 10.0).clamp(-240, 240).to(torch.float8_e4m3fn)
    s2 = torch.rand(e, h // 128, inter // 128) * 0.05 + 0.01

    for mode in ("int4_pc", "int4_g128", "fp4_g128"):
        w13_off, s13_off = conv.pack_w4a8_w13(w13, s13, mode=mode, chunk_size=2)
        w2_off, s2_off = conv.pack_w4a8_w2(w2, s2, mode=mode, chunk_size=2)

        layer = nn.Module()
        layer.w13_weight = nn.Parameter(w13.clone(), requires_grad=False)
        layer.w13_weight_scale_inv = nn.Parameter(s13.clone(), requires_grad=False)
        layer.w2_weight = nn.Parameter(w2.clone(), requires_grad=False)
        layer.w2_weight_scale_inv = nn.Parameter(s2.clone(), requires_grad=False)
        monkeypatch.setattr(hm, "_resolve_w4a8_moe_mode", lambda _e, _i, _h, _m=mode: _m)
        monkeypatch.setattr(hm, "_hpu_mark_step", lambda: None)
        assert hm.pack_tpc_w4a8_moe_weights(layer) is True

        assert torch.equal(w13_off, layer._tpc_w13_packed)
        assert torch.equal(s13_off, layer._tpc_s13_packed)
        assert torch.equal(w2_off, layer._tpc_w2_packed)
        assert torch.equal(s2_off, layer._tpc_s2_packed)


def test_halve_ieee_fp8_for_gaudi2_exact():
    """Verify 256-byte LUT matches _halve_fp8_bytes bit-for-bit and removes all Gaudi2 exp==15 bytes."""
    from vllm_gaudi.extension.ops import _halve_fp8_bytes

    all_bytes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    got = conv.halve_ieee_fp8_for_gaudi2(all_bytes, chunk=37).view(torch.uint8)
    ref = _halve_fp8_bytes(all_bytes).view(torch.uint8)
    assert torch.equal(got, ref)

    # Every finite IEEE E4M3 byte (all except 0x7f and 0xff NaN) must have exp <= 14 after halving.
    finite_mask = (torch.arange(256) & 0x7F) != 0x7F
    halved_exp = (got[finite_mask] >> 3) & 0xF
    assert int((halved_exp == 15).sum()) == 0
    assert int(got[0x78]) == 0x70
    assert int(got[0x7E]) == 0x76
    assert int(got[0xF8]) == 0xF0


def test_quantize_linear_per_channel_fp8():
    """Verify Gaudi2 FP8 linear quantization bounds, zero-row safety, chunking, and transpose."""
    torch.manual_seed(7)
    w = torch.randn(40, 32, dtype=torch.bfloat16) * 500.0
    w[0].zero_()  # All-zero row exercises 1e-8 floor.

    qw_t, sw_t = conv.quantize_linear_per_channel_fp8(w, transpose=True, row_chunk=13)
    qw_nt, sw_nt = conv.quantize_linear_per_channel_fp8(w, transpose=False, row_chunk=13)
    assert qw_t.shape == (32, 40) and qw_t.dtype == torch.float8_e4m3fn
    assert qw_nt.shape == (40, 32) and qw_nt.dtype == torch.float8_e4m3fn
    assert torch.equal(qw_t, qw_nt.t())
    assert torch.equal(sw_t, sw_nt)
    assert sw_t.shape == (40,) and sw_t.dtype == torch.float32
    assert float(sw_t[0]) > 0.0
    # Zero exp==15 bytes (max abs <= 240.0 on Gaudi2).
    u = qw_t.view(torch.uint8)
    assert int((((u >> 3) & 0xF) == 15).sum()) == 0
    assert float(qw_t.float().abs().max()) <= 240.0


def test_convert_mini_checkpoint_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test full GDN + QSA + MTP + PLE conversion, multi-shard writer, and re-conversion guard."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "tokenizer-compat").mkdir()
    (src / "tokenizer-compat" / "chat_template.jinja").write_text("dummy", encoding="utf-8")
    (src / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

    e, inter, h = 2, 128, 256
    tensors: dict[str, torch.Tensor] = {
        "lm_head.weight": torch.randn(32, h, dtype=torch.bfloat16),
        "model.language_model.embed_tokens.weight": torch.randn(32, h, dtype=torch.bfloat16),
        # GDN layer 0
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn(256, h, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.randn(128, h, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.randn(h, 128, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn(inter, h, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": torch.randn(inter, h, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": torch.randn(h, inter, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.gate.weight": torch.randn(e, h, dtype=torch.bfloat16),
        # QSA layer 3
        "model.language_model.layers.3.self_attn.q_proj.weight": torch.randn(256, h, dtype=torch.bfloat16),
        "model.language_model.layers.3.self_attn.k_proj.weight": torch.randn(128, h, dtype=torch.bfloat16),
        "model.language_model.layers.3.self_attn.v_proj.weight": torch.randn(128, h, dtype=torch.bfloat16),
        "model.language_model.layers.3.self_attn.o_proj.weight": torch.randn(h, 256, dtype=torch.bfloat16),
        # MTP layer 0 + fc
        "mtp.fc_embedding.weight": torch.randn(h, h, dtype=torch.bfloat16),
        "mtp.fc_hidden.weight": torch.randn(h, h, dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.q_proj.weight": torch.randn(256, h, dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.k_proj.weight": torch.randn(128, h, dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.v_proj.weight": torch.randn(128, h, dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.o_proj.weight": torch.randn(h, 256, dtype=torch.bfloat16),
        # PLE layer 1
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (
            torch.tensor([[0x78, 0x7A, 0xF8, 0x38]], dtype=torch.uint8).view(torch.float8_e4m3fn)
        ),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": (
            torch.tensor([0.005], dtype=torch.bfloat16)
        ),
    }
    for prefix in ("model.language_model.layers.0", "model.language_model.layers.3", "mtp.layers.0"):
        for eid in range(e):
            tensors[f"{prefix}.mlp.experts.{eid}.gate_proj.weight"] = (
                torch.randn(inter, h).clamp(-100, 100).to(torch.float8_e4m3fn)
            )
            tensors[f"{prefix}.mlp.experts.{eid}.gate_proj.weight_scale_inv"] = torch.ones(1, 2)
            tensors[f"{prefix}.mlp.experts.{eid}.up_proj.weight"] = (
                torch.randn(inter, h).clamp(-100, 100).to(torch.float8_e4m3fn)
            )
            tensors[f"{prefix}.mlp.experts.{eid}.up_proj.weight_scale_inv"] = torch.ones(1, 2)
            tensors[f"{prefix}.mlp.experts.{eid}.down_proj.weight"] = (
                torch.randn(h, inter).clamp(-100, 100).to(torch.float8_e4m3fn)
            )
            tensors[f"{prefix}.mlp.experts.{eid}.down_proj.weight_scale_inv"] = torch.ones(2, 1)

    save_file(tensors, str(src / "model.safetensors"))
    # Force multi-shard output to exercise _ShardWriter splitting.
    monkeypatch.setattr(conv, "_MAX_SHARD_BYTES", 200_000)
    summary = conv.convert_qwen4_checkpoint(src, dst, moe_mode="int4_pc", chunk_experts=2)

    assert summary["moe_layers"] == 3
    assert summary["num_shards"] >= 2
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert cfg["gaudi2_prequant"]["format"] == "qwen4_gaudi2_w4a8_v1"
    assert cfg["gaudi2_prequant"]["moe_w4a8_mode"] == "int4_pc"
    assert cfg["gaudi2_prequant"]["ple_gaudi2_halved"] is True
    assert (dst / "tokenizer-compat" / "chat_template.jinja").exists()

    idx = json.loads((dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    for req_key in (
        "model.language_model.layers.0.mlp.experts.tpc_w13_packed",
        "model.language_model.layers.3.self_attn.qkv_proj.gaudi2_fp8_weight",
        "model.language_model.layers.3.self_attn.o_proj.gaudi2_fp8_weight",
        "mtp.layers.0.mlp.experts.tpc_w13_packed",
        "mtp.layers.0.self_attn.qkv_proj.gaudi2_fp8_weight",
        "mtp.fc_embedding.gaudi2_fp8_weight",
        "mtp.fc_hidden.gaudi2_fp8_weight",
        "lm_head.gaudi2_fp8_weight",
    ):
        assert req_key in wmap
    assert not any(".experts.0." in k for k in wmap)

    def _read(k: str) -> torch.Tensor:
        with safe_open(str(dst / wmap[k]), framework="pt") as f:
            return f.get_tensor(k)

    assert _read("lm_head.gaudi2_fp8_weight").shape == (32, h)
    assert _read("model.language_model.layers.3.self_attn.qkv_proj.gaudi2_fp8_weight").shape == (h, 512)
    assert _read("model.language_model.layers.0.mlp.experts.tpc_w13_packed").shape == (e, 1, h // 2, 256)
    ple_w = _read("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight").view(torch.uint8)
    assert ple_w.tolist() == [[0x70, 0x72, 0xF0, 0x30]]
    ple_s = _read("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale")
    assert torch.allclose(ple_s.float(), torch.tensor([0.01]), atol=1e-4)

    # Re-converting an already-converted checkpoint must fail fast (prevents double PLE halving).
    with pytest.raises(ValueError, match="already Gaudi2 pre-quantized"):
        conv.convert_qwen4_checkpoint(dst, tmp_path / "dst2")


def test_finalize_prepacked_w4a8_validation(monkeypatch: pytest.MonkeyPatch):
    """Verify finalize_prepacked_tpc_w4a8_moe catches corrupt/partial buffers, bad modes, and non-dummy empties."""
    from vllm_gaudi.models.inkling2.hpu import tpc_ops
    from vllm_gaudi.ops import hpu_moe_combine as hm

    monkeypatch.setattr(tpc_ops, "has_tpc_w4a8_moe", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_moe_grouped", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_moe_topk_sum", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_w4_mme_prefill", lambda: True)
    monkeypatch.setattr(hm, "_hpu_mark_step", lambda: None)

    def _make_layer(mode: str = "int4_pc"):
        layer = nn.Module()
        layer.w13_weight = nn.Parameter(torch.empty((0,), dtype=torch.float8_e4m3fn), requires_grad=False)
        layer._prepacked_w4a8_mode = mode
        layer._prepacked_w4a8_shape = (2, 128, 256)
        return layer

    # Empty buffers fail when allow_dummy=False, succeed when allow_dummy=True.
    with pytest.raises(RuntimeError, match="were not loaded"):
        hm.finalize_prepacked_tpc_w4a8_moe(_make_layer(), allow_dummy=False)
    dummy_layer = _make_layer()
    assert hm.finalize_prepacked_tpc_w4a8_moe(dummy_layer, allow_dummy=True) is True
    assert dummy_layer._use_tpc_w4a8_moe is True

    # Partial buffers (missing _tpc_s2_packed) fail even with allow_dummy=True.
    partial = _make_layer()
    partial.register_buffer("_tpc_w13_packed", torch.zeros((2, 1, 128, 256), dtype=torch.uint8), persistent=False)
    with pytest.raises(RuntimeError, match="missing buffers"):
        hm.finalize_prepacked_tpc_w4a8_moe(partial, allow_dummy=True)

    # Invalid mode fails fast.
    with pytest.raises(ValueError, match="Unsupported pre-packed W4A8 MoE mode"):
        hm.finalize_prepacked_tpc_w4a8_moe(_make_layer(mode="bad_mode"), allow_dummy=True)

    # Shape mismatch fails fast.
    bad_shape = _make_layer()
    bad_shape.register_buffer("_tpc_w13_packed", torch.zeros((2, 1, 128, 256), dtype=torch.uint8), persistent=False)
    bad_shape.register_buffer("_tpc_s13_packed", torch.ones((2, 1, 256), dtype=torch.float32), persistent=False)
    bad_shape.register_buffer("_tpc_w2_packed", torch.zeros((2, 1, 64, 256), dtype=torch.uint8), persistent=False)
    bad_shape.register_buffer("_tpc_s2_packed", torch.ones((2, 2, 256), dtype=torch.float32), persistent=False)
    with pytest.raises(ValueError, match="Invalid _tpc_s2_packed"):
        hm.finalize_prepacked_tpc_w4a8_moe(bad_shape)


def test_load_qwen4_prequant_weights_and_vocab_padding(monkeypatch: pytest.MonkeyPatch):
    """Verify _load_qwen4_prequant_weights handles vocab-padded LM head, LinearBase, MoE, and fail-fast checks."""
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm_gaudi.models import qwen4_exp
    from vllm_gaudi.models.inkling2.hpu import tpc_ops

    monkeypatch.setattr(tpc_ops, "has_tpc_w4a8_moe", lambda: True)
    monkeypatch.setattr(qwen4_exp, "get_tensor_model_parallel_world_size", lambda: 1)

    class _DummyLinear(LinearBase):
        def __init__(self, in_f: int, out_f: int):
            nn.Module.__init__(self)
            self.weight = nn.Parameter(torch.empty((out_f, in_f), dtype=torch.bfloat16), requires_grad=False)

    class _DummyLMHead(ParallelLMHead):
        def __init__(self, padded_v: int, h: int):
            nn.Module.__init__(self)
            self.weight = nn.Parameter(torch.empty((padded_v, h), dtype=torch.bfloat16), requires_grad=False)

    class _DummyMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = nn.Parameter(torch.empty((0,), dtype=torch.float8_e4m3fn), requires_grad=False)

    root = nn.Module()
    root.proj = _DummyLinear(256, 128)
    root.lm_head = _DummyLMHead(64, 256)  # Padded vocab 64 vs unpadded checkpoint 32.
    root.experts = _DummyMoE()

    items = [
        ("proj.gaudi2_fp8_weight", torch.zeros((256, 128), dtype=torch.float8_e4m3fn)),
        ("proj.gaudi2_fp8_scale", torch.ones((128,), dtype=torch.float32)),
        ("lm_head.gaudi2_fp8_weight", torch.ones((32, 256), dtype=torch.float8_e4m3fn)),
        ("lm_head.gaudi2_fp8_scale", torch.full((32,), 0.5, dtype=torch.float32)),
        ("experts.tpc_w13_packed", torch.zeros((2, 1, 128, 256), dtype=torch.uint8)),
        ("experts.tpc_s13_packed", torch.ones((2, 2, 256), dtype=torch.float32)),
        ("experts.tpc_w2_packed", torch.zeros((2, 1, 64, 256), dtype=torch.uint8)),
        ("experts.tpc_s2_packed", torch.ones((2, 1, 256), dtype=torch.float32)),
        ("untouched.weight", torch.zeros((4,))),
    ]
    loaded: set[str] = set()
    rem = qwen4_exp._load_qwen4_prequant_weights(
        root, items, loaded, prequant_meta={"format": "qwen4_gaudi2_w4a8_v1", "moe_w4a8_mode": "int4_g128"}
    )
    assert [k for k, _ in rem] == ["untouched.weight"]
    assert root.lm_head.weight.shape == (64, 256)
    assert root.lm_head.weight_scale_inv.shape == (64,)
    assert float(root.lm_head.weight_scale_inv[0]) == 0.5
    assert float(root.lm_head.weight_scale_inv[32]) == 1.0
    assert root.experts._prepacked_w4a8_mode == "int4_g128"
    assert {"proj.weight", "proj.weight_scale", "lm_head.weight", "lm_head.weight_scale_inv",
            "experts.w13_weight", "experts.w2_weight"}.issubset(loaded)

    # Partial MoE checkpoint must raise.
    with pytest.raises(RuntimeError, match="Incomplete pre-packed W4A8 MoE"):
        qwen4_exp._load_qwen4_prequant_weights(
            root, [("experts.tpc_w13_packed", torch.zeros((2, 1, 128, 256), dtype=torch.uint8))], set()
        )

    # Partial FP8 pair must raise.
    with pytest.raises(RuntimeError, match="Incomplete pre-quantized FP8 pair"):
        qwen4_exp._load_qwen4_prequant_weights(
            root, [("proj.gaudi2_fp8_weight", torch.zeros((256, 128), dtype=torch.float8_e4m3fn))], set()
        )

    # TP > 1 must fail fast.
    monkeypatch.setattr(qwen4_exp, "get_tensor_model_parallel_world_size", lambda: 2)
    with pytest.raises(ValueError, match="only supports TP=1"):
        qwen4_exp._load_qwen4_prequant_weights(root, items, set())


def test_ple_copy_shard_runtime_halve():
    """Verify HpuQwen4ExpNGramEmbedding.copy_shard_ halves IEEE FP8 bytes on Gaudi2 when not pre-halved."""
    from vllm_gaudi.models.qwen4_exp import HpuQwen4ExpNGramEmbedding

    emb = nn.Module()
    emb.org_vocab_size = 4
    emb.num_shards = 1
    emb.rank_row_start = 0
    emb.rank_row_end = 4
    emb.weight = nn.Parameter(torch.zeros((4, 4), dtype=torch.uint8), requires_grad=False)

    shard = torch.tensor(
        [[0x78, 0x7A, 0xF8, 0x38]] * 4, dtype=torch.uint8
    ).view(torch.float8_e4m3fn)

    HpuQwen4ExpNGramEmbedding.copy_shard_(emb, 0, shard, halve_fp8=True)
    assert emb.weight.data[0].tolist() == [0x70, 0x72, 0xF0, 0x30]

    HpuQwen4ExpNGramEmbedding.copy_shard_(emb, 0, shard, halve_fp8=False)
    assert emb.weight.data[0].tolist() == [0x78, 0x7A, 0xF8, 0x38]
