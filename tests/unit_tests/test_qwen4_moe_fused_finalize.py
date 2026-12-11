# SPDX-License-Identifier: Apache-2.0
"""Unit and live-HPU tests for Qwen4 fused MoE router topk-mask and combine-finalize ops."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_gaudi.ops import hpu_moe_combine as mc


class _DummyLayer(torch.nn.Module):
    def __init__(self, *, use_combine_finalize=True, use_topk_sum=True):
        super().__init__()
        self._use_tpc_moe_combine_finalize = use_combine_finalize
        self._use_tpc_moe_topk_sum = use_topk_sum
        self._tpc_moe_meta = (256, 512, 256)
        self.local_num_experts = 256
        self.moe_config = SimpleNamespace(ep_rank=0, ep_size=1, dp_size=1, is_sequence_parallel=False)


def test_finalize_dispatches_fused_op_and_flags(monkeypatch):
    calls = []

    def fake_combine_finalize(partial, shared, sgate, mask, has_shared, has_gate, has_mask):
        calls.append((tuple(partial.shape), tuple(shared.shape), tuple(sgate.shape), tuple(mask.shape),
                      has_shared, has_gate, has_mask))
        return torch.zeros(partial.shape[0], partial.shape[2], dtype=torch.bfloat16)

    def fake_topk_sum(partial):
        calls.append(("topk_sum", tuple(partial.shape)))
        return partial.float().sum(dim=1).to(torch.bfloat16)

    fake_ops = SimpleNamespace(
        qwen4_moe_combine_finalize_bf16=fake_combine_finalize,
        qwen4_moe_topk_sum_bf16=fake_topk_sum,
    )
    monkeypatch.setattr(torch.ops, "custom_op", fake_ops, raising=False)

    layer = _DummyLayer(use_combine_finalize=True, use_topk_sum=True)
    partial = torch.randn(4, 8, 256, dtype=torch.bfloat16)
    shared = torch.randn(4, 256, dtype=torch.bfloat16)
    sgate = torch.randn(4, 1, dtype=torch.bfloat16)
    mask = torch.tensor([True, False, True, False])

    # 1. No shared and no mask -> uses lighter topk_sum
    mc._finalize_tpc_moe_output(layer, partial, 4, 8, 256, torch.bfloat16)
    assert calls[-1] == ("topk_sum", (4, 8, 256))

    # 2. shared + gate + mask -> fused combine_finalize(1, 1, 1)
    mc._finalize_tpc_moe_output(
        layer, partial, 4, 8, 256, torch.bfloat16, shared_raw=shared, shared_gate=sgate, mask_1d=mask
    )
    assert calls[-1] == ((4, 8, 256), (4, 256), (4, 1), (4,), 1, 1, 1)

    # 3. shared + gate only -> fused combine_finalize(1, 1, 0) with dummy mask
    mc._finalize_tpc_moe_output(
        layer, partial, 4, 8, 256, torch.bfloat16, shared_raw=shared, shared_gate=sgate
    )
    assert calls[-1] == ((4, 8, 256), (4, 256), (4, 1), (1,), 1, 1, 0)

    # 4. mask only -> fused combine_finalize(0, 0, 1) with dummy shared/sgate
    mc._finalize_tpc_moe_output(layer, partial, 4, 8, 256, torch.bfloat16, mask_1d=mask)
    assert calls[-1] == ((4, 8, 256), (1, 256), (1, 1), (4,), 0, 0, 1)

    # 5. shared without gate -> fused combine_finalize(1, 0, 0)
    mc._finalize_tpc_moe_output(layer, partial, 4, 8, 256, torch.bfloat16, shared_raw=shared)
    assert calls[-1] == ((4, 8, 256), (4, 256), (1, 1), (1,), 1, 0, 0)


def test_finalize_fallback_handles_nan_masked_rows_and_uint8_mask():
    layer = _DummyLayer(use_combine_finalize=False, use_topk_sum=False)
    partial = torch.randn(4, 8, 256, dtype=torch.bfloat16)
    partial[1] = float("nan")
    partial[3] = float("inf")
    shared = torch.randn(4, 256, dtype=torch.bfloat16)
    sgate = torch.randn(4, 1, dtype=torch.bfloat16)
    mask_u8 = torch.tensor([1, 0, 1, 0], dtype=torch.uint8)

    out = mc._finalize_tpc_moe_output(
        layer, partial, 4, 8, 256, torch.bfloat16, shared_raw=shared, shared_gate=sgate, mask_1d=mask_u8
    )
    assert torch.isfinite(out).all()
    expected_shared = torch.sigmoid(sgate) * shared
    # Masked rows must equal gated shared expert alone.
    torch.testing.assert_close(out[1], expected_shared[1])
    torch.testing.assert_close(out[3], expected_shared[3])
    # Active rows must equal routed sum + gated shared expert.
    ref0 = partial[0].float().sum(dim=0).to(torch.bfloat16) + expected_shared[0]
    torch.testing.assert_close(out[0], ref0)


def test_tpc_swiglu_chunking_slices_shared_and_mask(monkeypatch):
    captured = []

    def fake_chunk(layer, x_chunk, topk_ids, topk_weights, **kw):
        captured.append((
            x_chunk.shape[0],
            tuple(kw["token_mask"].shape) if kw["token_mask"] is not None else None,
            tuple(kw["shared_raw"].shape) if kw["shared_raw"] is not None else None,
            tuple(kw["shared_gate"].shape) if kw["shared_gate"] is not None else None,
            kw["mask_applied_to_ids"],
        ))
        return torch.zeros_like(x_chunk)

    monkeypatch.setattr(mc, "_tpc_swiglu_fp8_moe_chunk", fake_chunk)
    monkeypatch.setattr(mc, "_TPC_MOE_MAX_DRAWS", 32)  # max_chunk = 32 // 8 = 4

    layer = _DummyLayer()
    x = torch.zeros(10, 256, dtype=torch.bfloat16)
    ids = torch.zeros(10, 8, dtype=torch.int32)
    wts = torch.ones(10, 8, dtype=torch.float32)
    mask = torch.ones(10, dtype=torch.bool)
    sh = torch.zeros(10, 256, dtype=torch.bfloat16)
    sg = torch.zeros(10, 1, dtype=torch.bfloat16)

    out = mc.tpc_swiglu_fp8_moe(
        layer, x, ids, wts, token_mask=mask, shared_raw=sh, shared_gate=sg, mask_applied_to_ids=True
    )
    assert out.shape == (10, 256)
    assert captured == [
        (4, (4,), (4, 256), (4, 1), True),
        (4, (4,), (4, 256), (4, 1), True),
        (2, (2,), (2, 256), (2, 1), True),
    ]


def test_tpc_swiglu_prefill_forwards_shared_and_mask(monkeypatch):
    captured = {}

    def fake_prefill(layer, x, topk_ids, topk_weights, *, token_mask=None, shared_raw=None, shared_gate=None):
        captured["tokens"] = x.shape[0]
        captured["mask"] = token_mask
        captured["shared_raw"] = shared_raw
        captured["shared_gate"] = shared_gate
        return torch.zeros_like(x)

    monkeypatch.setattr(mc, "_tpc_w4_mme_prefill_moe", fake_prefill)
    layer = _DummyLayer()
    layer._use_tpc_w4a8_moe = True
    layer._use_tpc_w4_mme_prefill = True

    x = torch.zeros(256, 256, dtype=torch.bfloat16)
    ids = torch.zeros(256, 8, dtype=torch.int32)
    wts = torch.ones(256, 8, dtype=torch.float32)
    mask = torch.ones(256, dtype=torch.bool)
    sh = torch.zeros(256, 256, dtype=torch.bfloat16)
    sg = torch.zeros(256, 1, dtype=torch.bfloat16)

    out = mc.tpc_swiglu_fp8_moe(layer, x, ids, wts, token_mask=mask, shared_raw=sh, shared_gate=sg)
    assert out.shape == (256, 256)
    assert captured["tokens"] == 256
    assert captured["mask"] is mask
    assert captured["shared_raw"] is sh
    assert captured["shared_gate"] is sg


def test_hpu_fp8_fallback_adds_deferred_shared(monkeypatch):
    from vllm_gaudi.ops import hpu_fp8

    method = object.__new__(hpu_fp8.HPUFp8MoEMethod)
    method.quant_config = SimpleNamespace(activation_scheme="dynamic")
    method._moe_gather_ok = False
    method.has_moe_quant_config = False
    method.use_dispatch_fn = False

    routed_val = torch.full((4, 256), 2.0, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(dp_size=1, ep_size=1, ep_rank=0, is_sequence_parallel=False),
        activation="silu",
        top_k=8,
        local_num_experts=256,
        _use_tpc_swiglu_moe=False,
        _use_tpc_softmax_topk=False,
        _use_tpc_softmax_topk_masked=False,
        moe_op=mock.Mock(return_value=routed_val),
    )
    monkeypatch.setattr(hpu_fp8, "is_plain_softmax_topk", lambda _layer: True)

    x = torch.randn(4, 256, dtype=torch.bfloat16)
    logits = torch.randn(4, 16, dtype=torch.bfloat16)
    shared_raw = torch.full((4, 256), 4.0, dtype=torch.bfloat16)
    shared_gate = torch.zeros(4, 1, dtype=torch.bfloat16)  # sigmoid(0) = 0.5 -> +2.0

    out = method.apply_monolithic(layer, x, logits, shared_raw=shared_raw, shared_gate=shared_gate)
    torch.testing.assert_close(out, torch.full((4, 256), 4.0, dtype=torch.bfloat16))


def test_hpu_apply_moe_dp1_fused_and_fallbacks(monkeypatch):
    from vllm_gaudi.ops import hpu_fused_moe

    monkeypatch.setattr(hpu_fused_moe, "_launch_shared_experts_overlap", lambda _self, _inp: False)

    def _make_runner(*, fuse=True, fse_fuse_gate=False, ep_size=1, is_sp=False):
        calls = {}

        class _Shared:
            def forward_raw_and_gate(self, inp):
                calls["raw_and_gate"] = tuple(inp.shape)
                return torch.full_like(inp, 3.0), torch.zeros(inp.shape[0], 1, dtype=inp.dtype)

        class _QuantMethod:
            def apply_monolithic(self, layer, x, router_logits, **kw):
                calls["monolithic_kw"] = set(kw.keys())
                return x + kw["shared_raw"]

        runner = SimpleNamespace(
            _hpu_fuse_shared_combine=fuse,
            _fse_fuse_gate=fse_fuse_gate,
            moe_config=SimpleNamespace(dp_size=1, ep_size=ep_size, pcp_size=1, is_sequence_parallel=is_sp),
            gate=lambda h: (torch.zeros(h.shape[0], 256, dtype=h.dtype), None),
            _shared_experts=_Shared(),
            routed_experts=SimpleNamespace(
                quant_method=_QuantMethod(),
                _ensure_moe_quant_config_init=lambda: None,
            ),
            _apply_quant_method=mock.Mock(return_value=("sh", "routed")),
            _maybe_combine=lambda sh, out: (sh, out),
            _maybe_fuse_gate_weights=lambda: None,
            _combined_gate_weight=torch.zeros(256, 256, dtype=torch.bfloat16),
        )
        return runner, calls

    h = torch.ones(4, 256, dtype=torch.bfloat16)
    # 1. Eligible -> fused combine path, _maybe_combine receives shared_output=None
    runner, calls = _make_runner()
    sh_out, out = hpu_fused_moe._hpu_apply_moe_dp1(runner, h, None, h, None)
    assert sh_out is None
    assert calls["raw_and_gate"] == (4, 256)
    assert calls["monolithic_kw"] == {"shared_raw", "shared_gate"}
    torch.testing.assert_close(out, torch.full((4, 256), 4.0, dtype=torch.bfloat16))
    runner._apply_quant_method.assert_not_called()

    # 2. Non-bf16 falls back to _apply_quant_method
    runner, _ = _make_runner()
    res = hpu_fused_moe._hpu_apply_moe_dp1(runner, h.float(), None, h.float(), None)
    assert res == ("sh", "routed")
    runner._apply_quant_method.assert_called_once()

    # 3. Shape mismatch or EP>1 or overlapping falls back cleanly
    runner, _ = _make_runner(ep_size=2)
    assert hpu_fused_moe._hpu_apply_moe_dp1(runner, h, None, h, None) == ("sh", "routed")
    runner, _ = _make_runner()
    assert hpu_fused_moe._hpu_apply_moe_dp1(runner, h, None, torch.ones(4, 128, dtype=torch.bfloat16), None) == ("sh", "routed")
    monkeypatch.setattr(hpu_fused_moe, "_launch_shared_experts_overlap", lambda _self, _inp: True)
    runner, _ = _make_runner()
    assert hpu_fused_moe._hpu_apply_moe_dp1(runner, h, None, h, None) == ("sh", "routed")


def test_shared_expert_forward_raw_and_gate_matches_forward():
    from vllm_gaudi.models.qwen4_exp import _HPUFp8SharedExpertMixin

    class _Shared(_HPUFp8SharedExpertMixin):
        def __init__(self, with_gate: bool):
            self.gate_up_proj = lambda x: (torch.cat([x, x * 0.5], dim=-1), None)
            self.act_fn = lambda gu: torch.nn.functional.silu(gu[..., : gu.shape[-1] // 2]) * gu[..., gu.shape[-1] // 2 :]
            self.down_proj = lambda h: (h * 2.0, None)
            self.expert_gate = (lambda x: (x[:, :1] * 0.5, None)) if with_gate else None

    x = torch.randn(4, 64, dtype=torch.bfloat16)
    for with_gate in (True, False):
        mod = _Shared(with_gate)
        raw, gate = mod.forward_raw_and_gate(x)
        expected = torch.sigmoid(gate) * raw if gate is not None else raw
        torch.testing.assert_close(mod.forward(x), expected)


def test_mask_applied_to_ids_never_hits_direct_b1_or_unclamped_ungrouped(monkeypatch):
    calls = []

    def fake_group_experts(ids, num_experts, n_groups, n_hblks):
        calls.append(("group_experts", tuple(ids.shape), int(ids.min().item())))
        return torch.zeros(1, dtype=torch.int32), torch.zeros(2, dtype=torch.int32)

    def fake_w4_w13(*args):
        calls.append(("w4_w13",))
        return torch.zeros(1, 8, 512, dtype=torch.float8_e4m3fn), torch.ones(1, 8, 4, dtype=torch.float32)

    def fake_w4_w2(*args):
        calls.append(("w4_w2",))
        return torch.zeros(1, 8, 256, dtype=torch.bfloat16)

    def fake_grouped_w13(*args):
        calls.append(("grouped_w13",))
        return torch.zeros(1, 8, 512, dtype=torch.float8_e4m3fn), torch.ones(1, 8, 4, dtype=torch.float32)

    def fake_grouped_w2(*args):
        calls.append(("grouped_w2",))
        return torch.zeros(1, 8, 256, dtype=torch.bfloat16)

    def fake_situ_w13(x_q, x_sc, w13, s13, ids, *rest):
        calls.append(("situ_w13", int(ids.min().item())))
        return torch.zeros(1, 8, 512, dtype=torch.float8_e4m3fn), torch.ones(1, 8, 4, dtype=torch.float32)

    def fake_situ_w2(a_q, a_sc, w2, s2, ids):
        calls.append(("situ_w2", int(ids.min().item())))
        return torch.zeros(1, 8, 256, dtype=torch.bfloat16)

    fake_ops = SimpleNamespace(
        inkling2_moe_group_experts=fake_group_experts,
        qwen4_moe_w4a8_w13=fake_w4_w13,
        qwen4_moe_w4a8_w2=fake_w4_w2,
        inkling2_moe_w13_grouped_f8=fake_grouped_w13,
        inkling2_moe_w2_grouped_f8=fake_grouped_w2,
        inkling2_moe_w13_situ_f8=fake_situ_w13,
        inkling2_moe_w2_f8=fake_situ_w2,
    )
    monkeypatch.setattr(torch.ops, "custom_op", fake_ops, raising=False)
    monkeypatch.setattr(mc, "_dynamic_quant", lambda x: (torch.zeros(x.shape, dtype=torch.float8_e4m3fn), torch.ones(x.shape[0], dtype=torch.float32)))

    x = torch.zeros(1, 256, dtype=torch.bfloat16)
    neg_ids = torch.full((1, 8), -1, dtype=torch.int32)
    wts = torch.zeros(1, 8, dtype=torch.float32)

    # 1. Trailing m==1 chunk under W4A8 with mask_applied_to_ids=True must NOT use direct_b1.
    layer = _DummyLayer(use_combine_finalize=False, use_topk_sum=False)
    layer._use_tpc_w4a8_moe = True
    layer._use_tpc_w4a8_direct_b1 = True
    layer._tpc_w4a8_lut = (0, 0, 0, 0)
    layer._tpc_w13_packed = layer._tpc_s13_packed = layer._tpc_w2_packed = layer._tpc_s2_packed = torch.empty(0)
    mc._tpc_swiglu_fp8_moe_chunk(layer, x, neg_ids, wts, mask_applied_to_ids=True)
    assert calls[0][0] == "group_experts"

    # 2. Trailing m==1 chunk under grouped FP8 with mask_applied_to_ids=True stays on grouped path.
    calls.clear()
    layer._use_tpc_w4a8_moe = False
    layer._use_tpc_moe_grouped = True
    mc._tpc_swiglu_fp8_moe_chunk(layer, x, neg_ids, wts, mask_applied_to_ids=True)
    assert calls[0][0] == "group_experts"
    assert calls[1][0] == "grouped_w13"

    # 3. Ungrouped FP8 fallback clamps -1 to 0 when mask_applied_to_ids=True.
    calls.clear()
    layer._use_tpc_moe_grouped = False
    mc._tpc_swiglu_fp8_moe_chunk(layer, x, neg_ids, wts, mask_applied_to_ids=True)
    assert calls == [("situ_w13", 0), ("situ_w2", 0)]


def test_fused_finalize_env_parsing_consistency(monkeypatch):
    from vllm_gaudi.models.inkling2.hpu import tpc_ops
    from vllm_gaudi.ops import hpu_gaudi2_fp8_tpc as fp8_tpc

    for val in ("0", "false", "False", "no", " NO "):
        monkeypatch.setenv("VLLM_HPU_QWEN4_MOE_FUSED_FINALIZE", val)
        monkeypatch.setattr(tpc_ops, "_HAS_MOE_COMBINE_FINALIZE", None)
        monkeypatch.setattr(fp8_tpc, "_HAS_QWEN4_MOE_SOFTMAX_TOPK_MASKED", None)
        assert not tpc_ops.has_tpc_moe_combine_finalize()
        assert not fp8_tpc.has_qwen4_moe_softmax_topk_masked()


@pytest.mark.skipif(not hasattr(torch, "hpu") or not torch.hpu.is_available(), reason="requires Gaudi2 HPU")
def test_live_hpu_combine_finalize_and_softmax_topk_masked_parity():
    from vllm_gaudi.models.inkling2.hpu.tpc_ops import has_tpc_moe_combine_finalize
    from vllm_gaudi.ops.hpu_gaudi2_fp8_tpc import has_qwen4_moe_softmax_topk_masked

    if not has_tpc_moe_combine_finalize() or not has_qwen4_moe_softmax_topk_masked():
        pytest.skip("Item 7 custom TPC ops not loaded")

    torch.manual_seed(42)
    device = torch.device("hpu")

    # 1. Combine finalize parity across M and flag combinations, including NaN-poisoned masked rows.
    for m in (1, 4, 12, 24):
        partial = torch.randn(m, 8, 2048, dtype=torch.bfloat16)
        shared = torch.randn(m, 2048, dtype=torch.bfloat16)
        sgate = torch.randn(m, 1, dtype=torch.bfloat16) * 3.0
        mask = torch.tensor([(i % 3) != 1 for i in range(m)], dtype=torch.bool)
        partial_poison = partial.clone()
        partial_poison[~mask] = float("nan")

        for has_sh, has_gt, has_mk in ((1, 1, 1), (1, 1, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)):
            p_in = partial_poison if has_mk else partial
            out_hpu = torch.ops.custom_op.qwen4_moe_combine_finalize_bf16(
                p_in.to(device),
                shared.to(device) if has_sh else torch.zeros(1, 2048, dtype=torch.bfloat16, device=device),
                sgate.to(device) if has_gt else torch.zeros(1, 1, dtype=torch.bfloat16, device=device),
                mask.to(torch.uint8).to(device) if has_mk else torch.ones(1, dtype=torch.uint8, device=device),
                has_sh,
                has_gt,
                has_mk,
            ).cpu()
            assert torch.isfinite(out_hpu).all(), f"Non-finite output for M={m}, flags={(has_sh, has_gt, has_mk)}"

            ref_routed = partial.float().sum(dim=1)
            if has_mk:
                ref_routed = torch.where(mask.unsqueeze(-1), ref_routed, torch.zeros_like(ref_routed))
            ref = ref_routed
            if has_sh:
                sh_f32 = shared.float()
                if has_gt:
                    sh_f32 = torch.sigmoid(sgate.float()) * sh_f32
                ref = ref + sh_f32
            ref_bf16 = ref.to(torch.bfloat16)
            diff = (out_hpu.float() - ref_bf16.float()).abs().max().item()
            assert diff <= 0.0625, f"M={m} flags={(has_sh, has_gt, has_mk)} max_diff={diff}"

    # All-masked rows case (NaN-poisoned partial -> exact zeros when has_shared=0).
    all_nan = torch.full((4, 8, 2048), float("nan"), dtype=torch.bfloat16, device=device)
    zero_mask = torch.zeros(4, dtype=torch.uint8, device=device)
    out_zero = torch.ops.custom_op.qwen4_moe_combine_finalize_bf16(
        all_nan,
        torch.zeros(1, 2048, dtype=torch.bfloat16, device=device),
        torch.zeros(1, 1, dtype=torch.bfloat16, device=device),
        zero_mask,
        0,
        0,
        1,
    ).cpu()
    assert torch.equal(out_zero, torch.zeros_like(out_zero))

    # 2. Masked softmax topk parity on BF16 and FP32 logits with NaN-poisoned masked rows.
    for dtype in (torch.bfloat16, torch.float32):
        for m in (2, 6, 12):
            logits = torch.randn(m, 256, dtype=dtype) * 2.0
            mask = torch.tensor([(i % 2) == 0 for i in range(m)], dtype=torch.bool)
            logits_poison = logits.clone()
            logits_poison[~mask] = float("nan")

            ids_hpu, wts_hpu = torch.ops.custom_op.qwen4_moe_softmax_topk_masked(
                logits_poison.to(device), mask.to(torch.uint8).to(device), 8
            )
            ids_cpu = ids_hpu.cpu()
            wts_cpu = wts_hpu.cpu()
            assert torch.isfinite(wts_cpu).all()

            probs = torch.softmax(logits.float(), dim=-1)
            # Stable descending sort matches the kernel's deterministic lowest-id tie-break
            # (BF16 random logits frequently produce exact ties among 256 experts).
            ref_i = torch.argsort(probs, dim=-1, descending=True, stable=True)[:, :8]
            ref_w = probs.gather(-1, ref_i)
            ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)

            for r in range(m):
                if mask[r]:
                    assert torch.equal(ids_cpu[r].long(), ref_i[r]), f"Row {r} id mismatch ({dtype})"
                    assert (wts_cpu[r] - ref_w[r]).abs().max().item() < 1e-4
                else:
                    assert (ids_cpu[r] == -1).all()
                    assert (wts_cpu[r] == 0.0).all()
