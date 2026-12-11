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


def _dequant_w4_nib(nib: torch.Tensor, scale: torch.Tensor, mode: str) -> torch.Tensor:
    ec, out_dim, in_dim = nib.shape
    group_size = 128 if mode != "int4_pc" else in_dim
    n_groups = in_dim // group_size
    n_g = nib.view(ec, out_dim, n_groups, group_size)
    if mode == "fp4_g128":
        code = (n_g & 7).to(torch.int64)
        neg = (n_g >= 8)
        mag = conv._FP4_MAG_LUT[code]
        val = torch.where(neg, -mag, mag)
    else:
        val = torch.where(n_g >= 8, n_g - 16, n_g).float()
    return (val * scale.unsqueeze(-1)).view(ec, out_dim, in_dim)


def test_quantize_w4_scale_refit_reduces_mse():
    """Verify offline MSE-optimal clip + L2 scale refit strictly reduces error across all W4 modes."""
    torch.manual_seed(123)
    w = torch.randn(2, 64, 256, dtype=torch.float32) * 0.02
    # Inject sparse heavy-tailed outliers (matching Qwen4 back-half/MTP weight distributions).
    outliers = torch.rand_like(w) < 0.01
    w = torch.where(outliers, w * 8.0, w)
    # Zero row boundary condition.
    w[0, 0].zero_()

    for mode in ("int4_pc", "int4_g128", "fp4_g128"):
        nib_raw, sc_raw = conv.quantize_w4_chunk(w, mode, scale_refit=False)
        nib_ref, sc_ref = conv.quantize_w4_chunk(w, mode, scale_refit=True)
        assert torch.isfinite(sc_ref).all() and (sc_ref > 0).all()

        rec_raw = _dequant_w4_nib(nib_raw, sc_raw, mode)
        rec_ref = _dequant_w4_nib(nib_ref, sc_ref, mode)
        assert float(rec_ref[0, 0].abs().max()) == 0.0

        group_size = 128 if mode != "int4_pc" else w.shape[-1]
        g_raw = ((w - rec_raw) ** 2).view(2, 64, -1, group_size).mean(dim=-1)
        g_ref = ((w - rec_ref) ** 2).view(2, 64, -1, group_size).mean(dim=-1)
        # Strictly non-degrading per quantization group.
        assert bool((g_ref <= g_raw + 1e-12).all()), f"{mode}: per-group refit degraded"

        mse_raw = float(((w - rec_raw) ** 2).mean())
        mse_ref = float(((w - rec_ref) ** 2).mean())
        min_gain = {"int4_pc": 0.20, "int4_g128": 0.12, "fp4_g128": 0.08}[mode]
        assert mse_ref < mse_raw * (1.0 - min_gain), f"{mode}: mse_ref={mse_ref} vs mse_raw={mse_raw}"


def test_pack_and_unpack_fp8_w2_exact(monkeypatch: pytest.MonkeyPatch):
    """Verify pack_fp8_w2 matches pack_tpc_swiglu_fp8_moe_weights and _unpack_tpc_fp8_w2_bf16 round-trips."""
    from vllm_gaudi.models.inkling2.hpu import tpc_ops
    from vllm_gaudi.ops import hpu_moe_combine as hm

    monkeypatch.setattr(tpc_ops, "has_tpc_moe", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_moe_grouped", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_moe_topk_sum", lambda: True)

    torch.manual_seed(99)
    # Use non-unit block counts (n_w13_blks=3, n_w2_blks=2) so any dimension swap fails loudly.
    e, inter, h = 2, 384, 512
    # Include IEEE exp==15 magnitudes (>240) and a zero row to exercise bounds and safety guards.
    w2_src = (torch.randn(e, h, inter) * 180.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    w2_src[0, 0].zero_()
    s2_src = torch.rand(e, h // 128, inter // 128) * 0.05 + 0.01

    w2_p, s2_p = conv.pack_fp8_w2(w2_src, s2_src, chunk_size=1)
    assert w2_p.shape == (e, h // 256, inter, 256) and w2_p.dtype == torch.float8_e4m3fn
    assert s2_p.shape == (e, h) and s2_p.dtype == torch.float32
    # Zero Gaudi2 exp==15 bytes.
    u = w2_p.view(torch.uint8)
    assert int((((u >> 3) & 0xF) == 15).sum()) == 0

    # Compare bit-exact against runtime pack_tpc_swiglu_fp8_moe_weights on the same per-channel FP8 tensor.
    w_f32 = conv.dequant_block_fp8(w2_src, s2_src)
    s_ch = (w_f32.abs().amax(dim=-1) + 1e-8) / conv.GAUDI2_FP8_MAX
    q_f8 = (w_f32 / s_ch.unsqueeze(-1)).clamp(-conv.GAUDI2_FP8_MAX, conv.GAUDI2_FP8_MAX).to(torch.float8_e4m3fn)

    layer = nn.Module()
    layer.w13_weight = nn.Parameter(torch.zeros((e, 2 * inter, h), dtype=torch.float8_e4m3fn), requires_grad=False)
    layer.w13_weight_scale_inv = nn.Parameter(torch.ones((e, 2 * inter), dtype=torch.float32), requires_grad=False)
    layer.w2_weight = nn.Parameter(q_f8.clone(), requires_grad=False)
    layer.w2_weight_scale_inv = nn.Parameter(s_ch.clone(), requires_grad=False)
    assert hm.pack_tpc_swiglu_fp8_moe_weights(layer) is True
    assert torch.equal(w2_p.view(torch.uint8), layer._tpc_w2_packed.view(torch.uint8))
    assert torch.equal(s2_p, layer._tpc_s2_packed)

    # Verify MME prefill unpacker restores [E, I, H] bf16 with FP32 scale multiplication (chunked).
    unpacked = hm._unpack_tpc_fp8_w2_bf16(w2_p, s2_p, e, inter, h, expert_chunk=1)
    expected = (q_f8.float() * s_ch.unsqueeze(-1)).to(torch.bfloat16).transpose(1, 2)
    assert unpacked.shape == (e, inter, h) and unpacked.dtype == torch.bfloat16
    assert torch.equal(unpacked, expected)
    assert float(unpacked[0, :, 0].abs().max()) == 0.0


def test_mixed_precision_convert_load_and_finalize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test per-layer & per-projection mixed precision (including w2=fp8) convert -> load -> finalize."""
    from vllm_gaudi.models import qwen4_exp
    from vllm_gaudi.models.inkling2.hpu import tpc_ops
    from vllm_gaudi.ops import hpu_moe_combine as hm

    monkeypatch.setattr(tpc_ops, "has_tpc_w4a8_moe", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_moe", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_moe_grouped", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_moe_topk_sum", lambda: True)
    monkeypatch.setattr(tpc_ops, "has_tpc_w4_mme_prefill", lambda: True)
    monkeypatch.setattr(hm, "_hpu_mark_step", lambda: None)
    monkeypatch.setattr(qwen4_exp, "get_tensor_model_parallel_world_size", lambda: 1)

    src = tmp_path / "src_mixed"
    dst = tmp_path / "dst_mixed"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

    e, inter, h = 2, 128, 256
    prefixes = (
        "model.language_model.layers.0",
        "model.language_model.layers.1",
        "model.language_model.layers.24",
        "mtp.layers.0",
    )
    tensors: dict[str, torch.Tensor] = {}
    for prefix in prefixes:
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

    summary = conv.convert_qwen4_checkpoint(
        src,
        dst,
        moe_mode="int4_pc",
        w2_mode="int4_g128",
        first_layer_mode="fp4_g128",
        back_half_start=24,
        back_half_mode="fp4_g128",
        back_half_w2_mode="fp8",
        mtp_mode="fp4_g128",
        mtp_w2_mode="fp8",
        scale_refit=True,
        chunk_experts=2,
    )
    assert summary["moe_mixed_layers"] == 3  # layers.0, layers.24, mtp.layers.0 (layers.1 uses default)

    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    meta = cfg["gaudi2_prequant"]
    assert meta["moe_w4a8_mode"] == "int4_pc"
    assert meta["moe_w2_mode"] == "int4_g128"
    assert meta["moe_scale_refit"] is True
    assert meta["moe_layer_modes"] == {
        "model.language_model.layers.0": {"w13": "fp4_g128", "w2": "fp4_g128"},
        "model.language_model.layers.24": {"w13": "fp4_g128", "w2": "fp8"},
        "mtp.layers.0": {"w13": "fp4_g128", "w2": "fp8"},
    }
    assert hm.validate_prequant_moe_meta(meta) == ("int4_pc", "int4_g128", True)

    # Load into separate main & MTP roots where BOTH remap their layer 0 to `model.layers.0`.
    idx = json.loads((dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]

    def _make_moe():
        m = nn.Module()
        m.w13_weight = nn.Parameter(torch.empty((0,), dtype=torch.float8_e4m3fn), requires_grad=False)
        m._prepacked_w4a8_mode = "int4_pc"
        m._prepacked_w2_mode = "int4_g128"
        m._prepacked_w4a8_shape = (e, inter, h)
        return m

    main_root = nn.Module()
    main_layers = nn.ModuleDict({"0": nn.Module(), "1": nn.Module(), "24": nn.Module()})
    for k in ("0", "1", "24"):
        main_layers[k].mlp = nn.Module()
        main_layers[k].mlp.experts = _make_moe()
    main_root.model = nn.Module()
    main_root.model.layers = main_layers

    mtp_root = nn.Module()
    mtp_layers = nn.ModuleDict({"0": nn.Module()})
    mtp_layers["0"].mlp = nn.Module()
    mtp_layers["0"].mlp.experts = _make_moe()
    mtp_root.model = nn.Module()
    mtp_root.model.layers = mtp_layers

    main_items = []
    mtp_items = []
    for k, shard in wmap.items():
        with safe_open(str(dst / shard), framework="pt") as f:
            t = f.get_tensor(k)
        if k.startswith("model.language_model."):
            main_items.append(("model." + k[len("model.language_model."):], t))
        elif k.startswith("mtp."):
            mtp_items.append(("model." + k[len("mtp."):], t))

    qwen4_exp._load_qwen4_prequant_weights(main_root, main_items, set(), prequant_meta=meta, is_mtp=False)
    qwen4_exp._load_qwen4_prequant_weights(mtp_root, mtp_items, set(), prequant_meta=meta, is_mtp=True)

    # Finalize every layer and verify distinct modes, LUTs, and FP8 w2 flag!
    l0 = main_layers["0"].mlp.experts
    l1 = main_layers["1"].mlp.experts
    l24 = main_layers["24"].mlp.experts
    m0 = mtp_layers["0"].mlp.experts
    for mod in (l0, l1, l24, m0):
        assert hm.finalize_prepacked_tpc_w4a8_moe(mod, allow_dummy=False) is True

    assert (l0._tpc_w4a8_mode, l0._tpc_w2_mode, l0._tpc_w2_is_fp8) == ("fp4_g128", "fp4_g128", False)
    assert l0._tpc_w13_lut == hm._W4A8_FP4_E2M1_LUT and l0._tpc_w2_lut == hm._W4A8_FP4_E2M1_LUT
    assert (l1._tpc_w4a8_mode, l1._tpc_w2_mode, l1._tpc_w2_is_fp8) == ("int4_pc", "int4_g128", False)
    assert l1._tpc_w13_lut == hm._W4A8_INT4_LUT and l1._tpc_w2_lut == hm._W4A8_INT4_LUT
    assert (l24._tpc_w4a8_mode, l24._tpc_w2_mode, l24._tpc_w2_is_fp8) == ("fp4_g128", "fp8", True)
    assert l24._tpc_w2_packed.dtype == torch.float8_e4m3fn and l24._tpc_s2_packed.shape == (e, h)
    # MTP layer 0 must resolve to mtp.layers.0 (fp4_g128 / fp8), NOT model.language_model.layers.0 (fp4_g128 / fp4_g128)!
    assert (m0._tpc_w4a8_mode, m0._tpc_w2_mode, m0._tpc_w2_is_fp8) == ("fp4_g128", "fp8", True)

    # Dummy load for w2_mode='fp8' allocates float8_e4m3fn w2 and (e, h) s2.
    dummy_fp8 = _make_moe()
    dummy_fp8._prepacked_w4a8_mode = "fp4_g128"
    dummy_fp8._prepacked_w2_mode = "fp8"
    assert hm.finalize_prepacked_tpc_w4a8_moe(dummy_fp8, allow_dummy=True) is True
    assert dummy_fp8._tpc_w2_packed.dtype == torch.float8_e4m3fn
    assert dummy_fp8._tpc_w2_packed.shape == (e, h // 256, inter, 256)
    assert dummy_fp8._tpc_s2_packed.shape == (e, h)


def test_canonical_prefixes_validation_and_cli_guards(tmp_path: Path):
    """Verify prefix normalization, strict metadata validation, v1 backward compat, and CLI guards."""
    from vllm_gaudi.ops import hpu_moe_combine as hm

    meta = {
        "format": "qwen4_gaudi2_w4a8_v1",
        "moe_w4a8_mode": "int4_pc",
        "moe_w2_mode": "int4_g128",
        "moe_layer_modes": {
            "model.language_model.layers.24": {"w13": "fp4_g128", "w2": "fp8"},
            "mtp.layers.0": {"w13": "fp4_g128", "w2": "fp8"},
        },
    }
    for path in (
        "model.language_model.model.layers.24.mlp.experts",
        "language_model.model.layers.24.mlp.experts.routed_experts",
        "language_model.layers.24.mlp.experts",
        "model.layers.24.mlp.experts",
        "layers.24.mlp.experts",
    ):
        assert hm.resolve_prequant_moe_modes(meta, path, is_mtp=False) == ("fp4_g128", "fp8")
    for path in (
        "model.mtp.layers.0.mlp.experts",
        "mtp.mtp.layers.0.mlp.experts",
        "mtp.layers.0.mlp.experts",
    ):
        assert hm.resolve_prequant_moe_modes(meta, path, is_mtp=False) == ("fp4_g128", "fp8")
    assert hm.resolve_prequant_moe_modes(meta, "model.layers.0.mlp.experts", is_mtp=True) == ("fp4_g128", "fp8")

    # Legacy v1 metadata (no moe_w2_mode / moe_layer_modes) stays backward-compatible.
    v1_meta = {"format": "qwen4_gaudi2_w4a8_v1", "moe_w4a8_mode": "int4_g128"}
    assert hm.validate_prequant_moe_meta(v1_meta) == ("int4_g128", "int4_g128", False)
    assert hm.resolve_prequant_moe_modes(v1_meta, "model.layers.0.mlp.experts") == ("int4_g128", "int4_g128")

    # Non-dict/non-str entry and shadowed non-canonical key with invalid value must raise.
    with pytest.raises(ValueError, match="expected dict or str"):
        hm.validate_prequant_moe_meta({"moe_w4a8_mode": "int4_pc", "moe_layer_modes": {"mtp.layers.0": 123}})
    with pytest.raises(ValueError, match="Unsupported pre-packed MoE w2 mode"):
        hm.validate_prequant_moe_meta({
            "moe_w4a8_mode": "int4_pc",
            "moe_layer_modes": {
                "model.language_model.layers.0": {"w13": "fp4_g128", "w2": "fp8"},
                "model.layers.0": {"w13": "fp4_g128", "w2": "bad_w2"},
            },
        })

    # Converter CLI / API validation guards.
    with pytest.raises(ValueError, match="Unsupported W4 quantization mode"):
        conv.quantize_w4_chunk(torch.zeros(1, 2, 128), "fp8")
    with pytest.raises(ValueError, match="chunk_experts must be positive"):
        conv.convert_qwen4_checkpoint(tmp_path / "s", tmp_path / "d", chunk_experts=0)
    with pytest.raises(ValueError, match="--back-half-start >= 0"):
        conv.convert_qwen4_checkpoint(tmp_path / "s", tmp_path / "d", back_half_mode="fp4_g128")
    with pytest.raises(ValueError, match="--back-half-mode"):
        conv.convert_qwen4_checkpoint(tmp_path / "s", tmp_path / "d", back_half_start=24)


def test_runtime_mixed_precision_dispatch(monkeypatch: pytest.MonkeyPatch):
    """Verify _tpc_swiglu_fp8_moe_chunk and _tpc_w4_mme_prefill_moe dispatch FP8 w2 and distinct W4 LUTs."""
    import types
    from vllm_gaudi.ops import hpu_moe_combine as hm

    calls: list[tuple[str, tuple]] = []

    class _FakeCustomOp:
        @staticmethod
        def inkling2_moe_group_experts(local_ids, num_experts, n_groups, n_h):
            calls.append(("group_experts", (tuple(local_ids.shape),)))
            return torch.zeros((8, 128), dtype=torch.int32), torch.ones((2,), dtype=torch.int32)

        @staticmethod
        def qwen4_moe_w4a8_w13(x, x_sc, w13, s13, local_w, gm, gc, fp8_max, l0, l1, l2, l3):
            calls.append(("w4a8_w13", (l0, l1, l2, l3)))
            m, k = local_w.shape
            inter = w13.shape[1] * 128
            return (
                torch.zeros((m, k, inter), dtype=torch.float8_e4m3fn),
                torch.ones((m, k, inter // 128), dtype=torch.float32),
            )

        @staticmethod
        def qwen4_moe_w4a8_w2(act_i32, act_sc, w2, s2, gm, gc, l0, l1, l2, l3):
            calls.append(("w4a8_w2", (l0, l1, l2, l3)))
            m, k, _ = act_sc.shape
            h = w2.shape[1] * 256
            return torch.ones((m, k, h), dtype=torch.bfloat16)

        @staticmethod
        def inkling2_moe_w2_f8(act_i32, act_sc, w2, s2, local_ids):
            calls.append(("w2_f8", (tuple(w2.shape),)))
            m, k, _ = act_sc.shape
            return torch.ones((m, k, w2.shape[1] * 256), dtype=torch.bfloat16)

        @staticmethod
        def inkling2_moe_w2_grouped_f8(act_i32, act_sc, w2, s2, gm, gc):
            calls.append(("w2_grouped_f8", (tuple(w2.shape),)))
            m, k, _ = act_sc.shape
            return torch.ones((m, k, w2.shape[1] * 256), dtype=torch.bfloat16)

        @staticmethod
        def qwen4_moe_bin_tiles(local_ids, local_w, num_experts, tile_m, max_tiles):
            m, k = local_ids.shape
            return (
                torch.zeros((max_tiles,), dtype=torch.int64),
                torch.zeros((max_tiles * tile_m,), dtype=torch.int64),
                torch.zeros((m, k), dtype=torch.int64),
                torch.ones((max_tiles * tile_m,), dtype=torch.float32),
            )

        @staticmethod
        def qwen4_moe_w4_unpack_w13_bf16(w13, s13, l0, l1, l2, l3):
            calls.append(("unpack_w13", (l0, l1, l2, l3)))
            e, n_blks, half_h, _ = w13.shape
            return torch.zeros((e, half_h * 2, n_blks * 256), dtype=torch.bfloat16)

        @staticmethod
        def qwen4_moe_w4_unpack_w2_bf16(w2, s2, l0, l1, l2, l3):
            calls.append(("unpack_w2", (l0, l1, l2, l3)))
            e, n_h, half_i, _ = w2.shape
            return torch.zeros((e, half_i * 2, n_h * 256), dtype=torch.bfloat16)

    monkeypatch.setattr(torch.ops, "custom_op", _FakeCustomOp, raising=False)
    monkeypatch.setattr(hm, "_dynamic_quant", lambda x: (torch.zeros_like(x, dtype=torch.float8_e4m3fn), torch.ones((x.shape[0], 1))))

    e, inter, h, k = 2, 128, 256, 2
    layer = nn.Module()
    layer.moe_config = types.SimpleNamespace(ep_rank=0, ep_size=1)
    layer.local_num_experts = e
    layer._tpc_moe_meta = (e, inter, h)
    layer._use_tpc_w4a8_moe = True
    layer._use_tpc_w4a8_direct_b1 = True
    layer._use_tpc_moe_w2_f8 = True
    layer._use_tpc_moe_topk_sum = False
    layer._tpc_w13_lut = hm._W4A8_FP4_E2M1_LUT
    layer._tpc_w2_lut = hm._W4A8_INT4_LUT
    layer._tpc_w4a8_lut = hm._W4A8_FP4_E2M1_LUT
    layer._tpc_w2_is_fp8 = True
    layer.register_buffer("_tpc_w13_packed", torch.zeros((e, 1, h // 2, 256), dtype=torch.uint8), persistent=False)
    layer.register_buffer("_tpc_s13_packed", torch.ones((e, 2, 2 * inter), dtype=torch.float32), persistent=False)
    layer.register_buffer("_tpc_w2_packed", torch.zeros((e, 1, inter, 256), dtype=torch.float8_e4m3fn), persistent=False)
    layer.register_buffer("_tpc_s2_packed", torch.ones((e, h), dtype=torch.float32), persistent=False)
    layer.register_buffer("_tpc_dummy_group_count", torch.zeros((2,), dtype=torch.int32), persistent=False)

    # 1. m=1 direct_b1 with FP8 w2 -> inkling2_moe_w2_f8
    calls.clear()
    out1 = hm._tpc_swiglu_fp8_moe_chunk(layer, torch.zeros((1, h), dtype=torch.bfloat16), torch.zeros((1, k), dtype=torch.int32), torch.ones((1, k)))
    assert out1.shape == (1, h)
    assert [c[0] for c in calls] == ["w4a8_w13", "w2_f8"]
    assert calls[0][1] == hm._W4A8_FP4_E2M1_LUT

    # 2. m=2 grouped + token_mask with FP8 w2 -> inkling2_moe_w2_grouped_f8 + masked row zeroed
    calls.clear()
    mask = torch.tensor([True, False])
    out2 = hm._tpc_swiglu_fp8_moe_chunk(layer, torch.zeros((2, h), dtype=torch.bfloat16), torch.zeros((2, k), dtype=torch.int32), torch.ones((2, k)), token_mask=mask)
    assert [c[0] for c in calls] == ["group_experts", "w4a8_w13", "w2_grouped_f8"]
    assert float(out2[0].abs().sum()) > 0.0 and float(out2[1].abs().max()) == 0.0

    # 3. MME prefill with FP8 w2 -> unpack_w13 (FP4 LUT) + pure-PyTorch FP8 unpack (no unpack_w2 op)
    calls.clear()
    out_pf = hm._tpc_w4_mme_prefill_moe(layer, torch.zeros((4, h), dtype=torch.bfloat16), torch.zeros((4, k), dtype=torch.int32), torch.ones((4, k)))
    assert out_pf.shape == (4, h)
    assert [c[0] for c in calls] == ["unpack_w13"] and calls[0][1] == hm._W4A8_FP4_E2M1_LUT

    # 4. Mixed W4 LUTs (w13=fp4, w2=int4) -> separate LUTs passed to w4a8_w13 / w4a8_w2 & prefill unpackers
    layer._tpc_w2_is_fp8 = False
    layer.register_buffer("_tpc_w2_packed", torch.zeros((e, 1, inter // 2, 256), dtype=torch.uint8), persistent=False)
    layer.register_buffer("_tpc_s2_packed", torch.ones((e, 1, h), dtype=torch.float32), persistent=False)
    calls.clear()
    hm._tpc_swiglu_fp8_moe_chunk(layer, torch.zeros((1, h), dtype=torch.bfloat16), torch.zeros((1, k), dtype=torch.int32), torch.ones((1, k)))
    assert calls == [("w4a8_w13", hm._W4A8_FP4_E2M1_LUT), ("w4a8_w2", hm._W4A8_INT4_LUT)]
    calls.clear()
    hm._tpc_w4_mme_prefill_moe(layer, torch.zeros((4, h), dtype=torch.bfloat16), torch.zeros((4, k), dtype=torch.int32), torch.ones((4, k)))
    assert calls == [("unpack_w13", hm._W4A8_FP4_E2M1_LUT), ("unpack_w2", hm._W4A8_INT4_LUT)]
