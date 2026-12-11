# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch gathered-expert MoE combine for silu + FP8-per-channel weights.

Replaces the Habana ``mixture_of_experts`` combine (a fixed per-layer launch
pipeline) with a leaner active-expert gather + GEMM + weighted-reduce path,
mirroring ``vllm_gaudi.ops.hpu_fused_moe._gather_swigluoai_moe`` but for a silu
gated activation and the FP8 per-channel weight layout
(``extension/ops.py:fp8_channel_moe_prepare_weights``).

Only ``g = min(E_local, tokens * K)`` distinct routed experts are read from HBM
and computed (<= 8 at BS=1 for K=8), instead of the Habana op's fixed stage
pipeline. The gathered count is static (no ``torch.nonzero``/host branch), so the
path captures cleanly into a compiled HPU graph.

The UP/GATE projection runs in native FP8 via ``torch.ops.hpu.fp8_gemm_v2``
(fp32 internal accumulation): ``x`` is shared across all routed experts, so the G
per-expert GEMMs collapse into ONE wide fp8 GEMM over concatenated expert weights
``[T,H] x [H, G*2I] -> [T, G*2I]`` (expert ``g`` at columns
``[g*2I:(g+1)*2I]`` via ``permute(2,0,1)``), and the gathered ``w13`` weights are
NEVER dequantized to fp32.

The DOWN projection keeps ``act`` high-precision (fp32): ``act`` is the silu
output with a wide dynamic range, so fp8-quantizing it would lose ~2-6% precision
(3 mantissa bits) and blow the 2-ULP bar. HPU's fp8 GEMM ops accept only fp8
activations, so ``w2`` is dequantized to fp32 for a plain fp32 bmm (as the
baseline did). Only the up/gate GEMM benefits from native fp8.

Numeric fidelity: ``x``/``w13`` are FP8 with per-channel scales folded into
``fp8_gemm_v2`` (fp32 internal accumulation); the silu and weighted sum run in
fp32, rounding to the output dtype only at the end. Exact bit-equality with the
black-box op is NOT expected; correctness is assessed via an FP8-ULP bar.
"""
from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_TPC_MOE_MAX_DRAWS = max(128, min(1024, int(os.environ.get("VLLM_HPU_TPC_MOE_MAX_DRAWS", "1024"))))
_W4A8_DIRECT_B1 = os.environ.get("VLLM_HPU_QWEN4_W4A8_DIRECT_B1", "1") != "0"
_W4A8_DUMMY_GROUP_COUNT_CACHE: dict[torch.device, torch.Tensor] = {}
_COMBINE_FINALIZE_DUMMY_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_W4A8_LOGGED = False


def _get_combine_finalize_dummies(
    layer,
    device: torch.device,
    hidden: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d_sh = getattr(layer, "_tpc_dummy_shared", None)
    d_sg = getattr(layer, "_tpc_dummy_sgate", None)
    d_mk = getattr(layer, "_tpc_dummy_mask", None)
    if (d_sh is not None and d_sg is not None and d_mk is not None
            and d_sh.device == device and d_sg.device == device and d_mk.device == device
            and d_sh.shape == (1, hidden)):
        return d_sh, d_sg, d_mk
    key = (device, hidden)
    cached = _COMBINE_FINALIZE_DUMMY_CACHE.get(key)
    if cached is None:
        cached = (
            torch.zeros((1, hidden), dtype=torch.bfloat16, device=device),
            torch.zeros((1, 1), dtype=torch.bfloat16, device=device),
            torch.ones((1,), dtype=torch.uint8, device=device),
        )
        _COMBINE_FINALIZE_DUMMY_CACHE[key] = cached
    return cached


def _register_combine_finalize_attrs(layer, device: torch.device, hidden: int, has_combine_finalize: bool) -> None:
    layer._use_tpc_moe_combine_finalize = has_combine_finalize
    if has_combine_finalize:
        layer.register_buffer("_tpc_dummy_shared", torch.zeros((1, hidden), dtype=torch.bfloat16, device=device), persistent=False)
        layer.register_buffer("_tpc_dummy_sgate", torch.zeros((1, 1), dtype=torch.bfloat16, device=device), persistent=False)
        layer.register_buffer("_tpc_dummy_mask", torch.ones((1,), dtype=torch.uint8, device=device), persistent=False)


def _finalize_tpc_moe_output(
    layer,
    partial: torch.Tensor,
    m: int,
    topk: int,
    hidden: int,
    out_dtype: torch.dtype,
    *,
    shared_raw: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    mask_1d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce `[m, topk, hidden]` MoE partial and optionally fuse mask zeroing + gated shared expert add."""
    has_shared = shared_raw is not None
    has_gate = has_shared and shared_gate is not None
    has_mask = mask_1d is not None
    partial_3d = partial.view(m, topk, hidden)

    if (
        out_dtype == torch.bfloat16
        and partial.dtype == torch.bfloat16
        and 1 <= topk <= 16
        and hidden % 256 == 0
        and (has_shared or has_mask)
        and getattr(layer, "_use_tpc_moe_combine_finalize", False)
    ):
        d_sh, d_sg, d_mk = _get_combine_finalize_dummies(layer, partial.device, hidden)
        sh_t = (
            shared_raw.view(m, hidden).to(torch.bfloat16).contiguous()
            if has_shared
            else d_sh
        )
        sg_t = (
            shared_gate.view(m, 1).to(torch.bfloat16).contiguous()
            if has_gate
            else d_sg
        )
        if has_mask:
            assert mask_1d is not None
            mk_flat = mask_1d.reshape(m)
            mk_t = mk_flat if (mk_flat.dtype == torch.uint8 and mk_flat.is_contiguous()) else mk_flat.to(torch.uint8).contiguous()
        else:
            mk_t = d_mk
        return torch.ops.custom_op.qwen4_moe_combine_finalize_bf16(
            partial_3d.contiguous(),
            sh_t,
            sg_t,
            mk_t,
            1 if has_shared else 0,
            1 if has_gate else 0,
            1 if has_mask else 0,
        )

    if (
        out_dtype == torch.bfloat16
        and partial.dtype == torch.bfloat16
        and 1 <= topk <= 16
        and hidden % 256 == 0
        and getattr(layer, "_use_tpc_moe_topk_sum", False)
    ):
        out = torch.ops.custom_op.qwen4_moe_topk_sum_bf16(partial_3d)
    else:
        out = partial_3d.float().sum(dim=1).to(out_dtype)

    if has_mask:
        # Zero skipped token rows via torch.where (not mul) so uninitialized partial HBM cannot leak NaN/Inf.
        out = torch.where(mask_1d.bool().unsqueeze(-1), out, out.new_zeros(()))
    if has_shared:
        assert shared_raw is not None
        sh = shared_raw.view(m, hidden)
        if has_gate:
            assert shared_gate is not None
            sh = torch.nn.functional.sigmoid(shared_gate.view(m, 1)) * sh
        out = out + sh
    return out


def _u32_to_i32(v: int) -> int:
    return v - 0x100000000 if v >= 0x80000000 else v


# Exact 16-entry FP8 E4M3 codebooks matching tpc/src/qwen4_moe_w4a8_gaudi2.hpp.
_W4A8_INT4_LUT: tuple[int, int, int, int] = (
    _u32_to_i32(0x44403800),  # [ 0, +1, +2, +3]
    _u32_to_i32(0x4E4C4A48),  # [+4, +5, +6, +7]
    _u32_to_i32(0xCACCCED0),  # [-8, -7, -6, -5]
    _u32_to_i32(0xB8C0C4C8),  # [-4, -3, -2, -1]
)
_W4A8_FP4_E2M1_LUT: tuple[int, int, int, int] = (
    _u32_to_i32(0x3C383000),  # [+0.0, +0.5, +1.0, +1.5]
    _u32_to_i32(0x4C484440),  # [+2.0, +3.0, +4.0, +6.0]
    _u32_to_i32(0xBCB8B080),  # [-0.0, -0.5, -1.0, -1.5]
    _u32_to_i32(0xCCC8C4C0),  # [-2.0, -3.0, -4.0, -6.0]
)


def _hpu_mark_step() -> None:
    try:
        import habana_frameworks.torch.core as htcore
        htcore.mark_step()
    except ImportError:
        pass


def _resolve_w4a8_moe_mode(e: int, inter: int, h: int) -> str | None:
    raw = os.environ.get("VLLM_HPU_QWEN4_MOE_W4A8", "auto").strip().lower()
    if raw in ("0", "false", "no"):
        return None
    if raw in ("", "auto"):
        return "int4_g128" if (e == 256 and h == 2048 and inter == 512) else None
    if raw in ("1", "true", "yes", "g128", "int4_g128"):
        return "int4_g128"
    if raw in ("pc", "int4_pc"):
        return "int4_pc"
    if raw in ("fp4", "fp4_g128"):
        return "fp4_g128"
    return None


def _valid_w4a8_scale(scale: torch.Tensor, e: int, out_dim: int, in_dim: int) -> bool:
    if scale.ndim == 2:
        return scale.shape == (e, out_dim)
    if scale.ndim == 3:
        return (
            scale.shape[0] == e
            and scale.shape[1] > 0
            and scale.shape[2] > 0
            and out_dim % scale.shape[1] == 0
            and in_dim % scale.shape[2] == 0
        )
    return False


def _dequant_fp8_chunk(w_chunk: torch.Tensor, s_chunk: torch.Tensor) -> torch.Tensor:
    ec, out_dim, in_dim = w_chunk.shape
    s_f32 = s_chunk.to(device=w_chunk.device, dtype=torch.float32)
    if s_f32.ndim == 2:
        return w_chunk.float() * s_f32.unsqueeze(-1)
    sm, sk = s_f32.shape[1], s_f32.shape[2]
    bm, bk = out_dim // sm, in_dim // sk
    return (w_chunk.float().view(ec, sm, bm, sk, bk) * s_f32.view(ec, sm, 1, sk, 1)).view(ec, out_dim, in_dim)


def _quantize_w4_chunk(w_f32: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [Ec, out_dim, in_dim] f32 weights to 4-bit nibbles (int32 in 0..15) and f32 scales."""
    ec, out_dim, in_dim = w_f32.shape
    group_size = 128 if mode != "int4_pc" else in_dim
    n_w_groups = in_dim // group_size
    w_g = w_f32.view(ec, out_dim, n_w_groups, group_size)
    if mode == "fp4_g128":
        scale = (w_g.abs().amax(dim=-1) / 6.0).clamp_min(1e-12)
        mag = (w_g / scale.unsqueeze(-1)).abs()
        code = (
            (mag >= 0.25).to(torch.int32)
            + (mag >= 0.75).to(torch.int32)
            + (mag >= 1.25).to(torch.int32)
            + (mag >= 1.75).to(torch.int32)
            + (mag >= 2.5).to(torch.int32)
            + (mag >= 3.5).to(torch.int32)
            + (mag >= 5.0).to(torch.int32)
        )
        nib = (code + (w_g < 0).to(torch.int32) * 8).view(ec, out_dim, in_dim)
        return nib, scale
    w_min = w_g.amin(dim=-1)
    w_max = w_g.amax(dim=-1)
    scale = torch.maximum((-w_min) / 8.0, w_max / 7.0).clamp_min(1e-12)
    q_i32 = torch.round(w_g / scale.unsqueeze(-1)).clamp(-8.0, 7.0).to(torch.int32)
    nib = torch.where(q_i32 < 0, q_i32 + 16, q_i32).view(ec, out_dim, in_dim)
    return nib, scale


def _dynamic_quant(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # import lazily to avoid pulling heavy deps at module import
    from vllm_gaudi.extension.ops import dynamic_quant
    return dynamic_quant(data)


def gather_silu_fp8_moe(
    layer,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    prequant_f8: torch.Tensor | None = None,
    prequant_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the rank-local FP8 silu MoE partial for routed experts only.

    topk_ids [T,K] int64 (global expert ids), topk_weights [T,K] bf16.
    Mirrors the Habana op's data flow: fp8-quantize x, per-token weighted sum
    over the routed experts, each expert computed as silu(w13 x) w2.
    """
    tokens, hidden_size = x.shape
    num_topk = topk_ids.shape[-1]
    w13 = layer.w13_weight  # [E, 2I, H] fp8
    w2 = layer.w2_weight  # [E, H, I] fp8
    scale13 = layer.w13_weight_scale_inv  # [E, 2I]
    scale2 = layer.w2_weight_scale_inv  # [E, H]
    local_experts = w13.shape[0]
    intermediate_size = w13.shape[1] // 2

    # ---- FP8-quantize x per token (match the op's input quantization) ----
    # x_scale is kept as [T,1] (NOT squeezed): fp8_gemm_v2 requires the row
    # scale in 2-D form; squeezing only works at T=1 and silently mis-scales at
    # larger T.
    if prequant_f8 is not None and prequant_scale is not None:
        x_fp8 = prequant_f8
        x_scale = prequant_scale.view(tokens, 1)
    else:
        x_fp8, x_scale = _dynamic_quant(x)  # x_fp8 [T,H], x_scale [T,1] f32

    # ---- per-token expert combine weights (scatter over E) ----
    # topk_ids are GLOBAL expert ids; remap to this rank's local ids and mask
    # experts owned by other EP ranks (they contribute +0.0 to this rank's
    # partial, which is then reduce-scattered by the runner). At TP=1
    # ep_rank=0 -> experts_min=0, identical to the unremapped path.
    experts_min = int(layer.moe_config.ep_rank * layer.local_num_experts)
    local_ids = topk_ids - experts_min  # [T,K]
    in_range = (local_ids >= 0) & (local_ids < local_experts)
    safe_ids = torch.where(in_range, local_ids, torch.zeros_like(local_ids))
    safe_weights = torch.where(in_range, topk_weights, torch.zeros_like(topk_weights)).float()
    gate_weights = x.new_zeros(tokens, local_experts, dtype=torch.float32)
    gate_weights.scatter_add_(1, safe_ids, safe_weights)  # [T,E] f32

    # ---- static gathered-expert count (>= # distinct hit experts) ----
    # The number of distinct routed experts is provably <= tokens * K, so with
    # g = min(E, tokens*K) every real hit is included and the extra (zero-weight)
    # padding experts contribute exactly +0.0 to the weighted sum. Keeping `g`
    # static (no torch.nonzero, no `if G == 0`) lets this capture cleanly into a
    # compiled HPU graph (mirrors _gather_swigluoai_moe).
    gathered_experts = min(local_experts, tokens * num_topk)
    hit_counts = (gate_weights != 0).float().sum(0)  # [E]
    gather_ids = torch.topk(hit_counts, gathered_experts, sorted=False).indices  # [G]
    gather_ids, _ = torch.sort(gather_ids)  # ascending ids

    # ---- gather only the active experts' weights + per-channel scales ----
    w13_gathered = w13.index_select(0, gather_ids)  # [G, 2I, H] fp8
    w2_gathered = w2.index_select(0, gather_ids)  # [G, H, I] fp8
    scale13_gathered = scale13.index_select(0, gather_ids)  # [G, 2I]
    scale2_gathered = scale2.index_select(0, gather_ids)  # [G, H]

    # ---- per-expert MLP, all in FP8 (no dequant to fp32) ----
    #
    # UP/GATE projection: x is shared across all routed experts, so the G
    # per-expert GEMMs `x @ w13[g]` collapse into ONE wide fp8 GEMM over the
    # concatenated expert weights [T,H] x [H, G*2I] -> [T, G*2I]. Expert g's
    # block lands on columns [g*2I:(g+1)*2I] via the permute(2,0,1) ordering
    # (NOT permute(1,0,2), which interleaves experts and is wrong). The
    # per-channel B_scale_inv is concatenated to match, with B_scale_shape
    # declaring per-channel (not per-block) scaling. fp8_gemm_v2 accumulates in
    # fp32 internally and returns out_dtype; A_scale_inv MUST be passed as [T,1].
    w13_columns = w13_gathered.permute(2, 0, 1).reshape(hidden_size, -1)  # [H, G*2I] fp8
    scale13_columns = scale13_gathered.reshape(-1)  # [G*2I]
    projected = torch.ops.hpu.fp8_gemm_v2(
        A=x_fp8,
        trans_A=False,
        B=w13_columns,
        trans_B=False,
        D=None,
        out_dtype=torch.float32,
        A_scale_inv=x_scale,
        B_scale_inv=scale13_columns,
        B_scale_shape=[gathered_experts * 2 * intermediate_size],
        bias=None,
        accumulate=False,
    )  # [T, G*2I] f32
    projected = projected.reshape(tokens, gathered_experts, 2 * intermediate_size).permute(1, 0, 2)  # [G, T, 2I] f32
    gate, up = projected[..., :intermediate_size], projected[..., intermediate_size:]
    activations = gate * torch.sigmoid(gate) * up  # silu(gate)*up, [G,T,I] f32

    # DOWN projection: act has a wide dynamic range (silu output), so it CANNOT
    # be fp8-quantized without losing ~2-6% precision (fp8 has only 3 mantissa
    # bits), which would blow the 2-ULP bar. The stock op keeps act high-precision
    # here, and HPU's fp8 GEMM ops (fp8_gemm_v2 / fp8_gemm) only accept fp8
    # activations. So the down projection dequantizes w2 to fp32 and runs a plain
    # fp32 bmm (same as the baseline); only the UP/GATE projection runs in native
    # fp8.
    w2_float = w2_gathered.float() * scale2_gathered.unsqueeze(-1)  # [G, H, I] f32
    expert_outputs = torch.bmm(activations, w2_float.transpose(1, 2))  # [G, T, H] f32

    # ---- weighted sum over experts -> [T, H] ----
    gathered_weights = gate_weights.index_select(1, gather_ids).t()  # [G, T]
    out = (expert_outputs * gathered_weights.unsqueeze(-1)).sum(0)  # [T, H] f32
    return out.to(x.dtype)


def can_pack_tpc_swiglu_fp8_moe(layer) -> bool:
    """Return True if layer's per-channel FP8 silu MoE weights fit the Gaudi2 TPC GEMV kernels."""
    from vllm_gaudi.models.inkling2.hpu.tpc_ops import has_tpc_moe

    if not has_tpc_moe():
        return False
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    s13 = getattr(layer, "w13_weight_scale_inv", None)
    s2 = getattr(layer, "w2_weight_scale_inv", None)
    if w13 is None or w2 is None or s13 is None or s2 is None:
        return False
    if w13.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        return False
    e, two_i, h = w13.shape
    if two_i % 2 != 0:
        return False
    inter = two_i // 2
    return (
        e <= 256
        and h % 256 == 0
        and inter % 128 == 0
        and (h // 4) <= 640
        and (inter // 4) <= 384
        and (inter // 128) <= 32
        and s13.shape == (e, two_i)
        and s2.shape == (e, h)
    )


def pack_tpc_swiglu_fp8_moe_weights(layer) -> bool:
    """Repack per-channel FP8 MoE weights in-place for zero-copy Gaudi2 TPC SwiGLU GEMV."""
    from vllm_gaudi.models.inkling2.hpu.tpc_ops import (
        has_tpc_moe_combine_finalize,
        has_tpc_moe_grouped,
        has_tpc_moe_topk_sum,
    )

    if not can_pack_tpc_swiglu_fp8_moe(layer):
        return False
    e, two_i, h = layer.w13_weight.shape
    inter = two_i // 2
    n_w13_blks = inter // 128
    n_w2_blks = h // 256

    # vLLM FusedMoE stores w13 as concatenated [E, 2 (gate, up), I, H].
    # Pack to [E, n_w13_blks, H, 256] (64 quads of [g_e, g_o, u_e, u_o])
    # and s13 to [E, n_w13_blks, 2 (g/u), 2 (e/o), 64] flattened to [E, 2*I].
    w13_p = (
        layer.w13_weight.data.view(e, 2, n_w13_blks, 64, 2, h)
        .permute(0, 2, 5, 3, 1, 4)
        .contiguous()
        .view(e, n_w13_blks, h, 256)
    )
    s13_p = (
        layer.w13_weight_scale_inv.data.float()
        .view(e, 2, n_w13_blks, 64, 2)
        .permute(0, 2, 1, 4, 3)
        .contiguous()
        .view(e, two_i)
    )
    layer.register_buffer("_tpc_w13_packed", w13_p, persistent=False)
    layer.register_buffer("_tpc_s13_packed", s13_p, persistent=False)
    # Free w13 storage before allocating w2_p to keep peak HBM low during load.
    layer.w13_weight.data = layer.w13_weight.data.new_empty((0,))
    layer.w13_weight_scale_inv.data = layer.w13_weight_scale_inv.data.new_empty((0,))
    # Pack w2 [E, H, I] -> [E, n_w2_blks, I_compact, 256] matching compact [even0..63, odd0..63] act_f8.
    # Split into <=5D permutes for Gaudi2 Synapse compatibility.
    w2_p = (
        layer.w2_weight.data.view(e * n_w2_blks, 256, n_w13_blks, 64, 2)
        .permute(0, 2, 4, 3, 1)
        .contiguous()
        .view(e * n_w2_blks * inter, 2, 64, 2)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(e, n_w2_blks, inter, 256)
    )
    s2_p = (
        layer.w2_weight_scale_inv.data.float()
        .view(e * n_w2_blks * 2, 64, 2)
        .permute(0, 2, 1)
        .contiguous()
        .view(e, h)
    )
    layer.register_buffer("_tpc_w2_packed", w2_p, persistent=False)
    layer.register_buffer("_tpc_s2_packed", s2_p, persistent=False)
    layer._tpc_moe_meta = (e, inter, h)
    layer._use_tpc_moe_grouped = has_tpc_moe_grouped()
    layer._use_tpc_moe_topk_sum = has_tpc_moe_topk_sum()
    _register_combine_finalize_attrs(layer, w2_p.device, h, has_tpc_moe_combine_finalize())
    layer.w2_weight.data = layer.w2_weight.data.new_empty((0,))
    layer.w2_weight_scale_inv.data = layer.w2_weight_scale_inv.data.new_empty((0,))
    if hasattr(layer, "moe_op"):
        layer.moe_op = None
    return True


def can_pack_tpc_w4a8_moe(layer) -> bool:
    """Return True if layer's FP8 silu MoE weights can be online-quantized for Gaudi2 W4A8 TPC kernels."""
    from vllm_gaudi.models.inkling2.hpu.tpc_ops import has_tpc_w4a8_moe

    if not has_tpc_w4a8_moe():
        return False
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    s13 = getattr(layer, "w13_weight_scale_inv", None)
    s2 = getattr(layer, "w2_weight_scale_inv", None)
    if w13 is None or w2 is None or s13 is None or s2 is None:
        return False
    if w13.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        return False
    if w13.ndim != 3 or w2.ndim != 3:
        return False
    e, two_i, h = w13.shape
    if two_i % 2 != 0:
        return False
    inter = two_i // 2
    if w2.shape != (e, h, inter):
        return False
    if _resolve_w4a8_moe_mode(e, inter, h) is None:
        return False
    return (
        1 <= e <= 256
        and h > 0
        and h % 256 == 0
        and (h // 4) <= 640
        and inter > 0
        and inter % 128 == 0
        and (inter // 4) <= 384
        and (inter // 128) <= 32
        and _valid_w4a8_scale(s13, e, two_i, h)
        and _valid_w4a8_scale(s2, e, h, inter)
    )


def pack_tpc_w4a8_moe_weights(layer) -> bool:
    """Online-quantize FP8 (block-128 or per-channel) MoE weights in 32-expert chunks into W4A8 TPC layout."""
    from vllm_gaudi.models.inkling2.hpu.tpc_ops import (
        has_tpc_moe_combine_finalize,
        has_tpc_moe_grouped,
        has_tpc_moe_topk_sum,
        has_tpc_w4_mme_prefill,
    )

    global _W4A8_LOGGED
    if not can_pack_tpc_w4a8_moe(layer):
        return False

    e, two_i, h = layer.w13_weight.shape
    inter = two_i // 2
    mode = _resolve_w4a8_moe_mode(e, inter, h)
    assert mode is not None
    n_w13_blks = inter // 128
    n_w2_blks = h // 256
    n_w13_groups = 1 if mode == "int4_pc" else (h // 128)
    n_w2_groups = 1 if mode == "int4_pc" else (inter // 128)
    device = layer.w13_weight.device
    chunk_size = 32

    w13_packed = torch.empty((e, n_w13_blks, h // 2, 256), dtype=torch.uint8, device=device)
    s13_packed = torch.empty((e, n_w13_groups, two_i), dtype=torch.float32, device=device)
    for start in range(0, e, chunk_size):
        end = min(start + chunk_size, e)
        ec = end - start
        w_f32 = _dequant_fp8_chunk(layer.w13_weight.data[start:end], layer.w13_weight_scale_inv.data[start:end])
        nib, sc = _quantize_w4_chunk(w_f32, mode)
        p = nib.view(ec, 2, n_w13_blks, 128, h).permute(0, 2, 4, 1, 3).contiguous()
        p = p.view(ec * n_w13_blks * (h // 2), 2, 2, 64, 2).permute(0, 3, 2, 4, 1).contiguous().view(-1, 2)
        w13_packed[start:end].copy_(
            (p[:, 0] + p[:, 1] * 16).to(torch.uint8).view(ec, n_w13_blks, h // 2, 256)
        )
        s13_t = sc.view(ec, 2, n_w13_blks, 128, n_w13_groups).permute(0, 4, 2, 1, 3).contiguous()
        s13_packed[start:end].copy_(
            s13_t.view(ec * n_w13_groups * n_w13_blks, 2, 64, 2)
            .permute(0, 1, 3, 2)
            .contiguous()
            .view(ec, n_w13_groups, two_i)
        )
        del w_f32, nib, sc, p, s13_t
        _hpu_mark_step()

    layer.register_buffer("_tpc_w13_packed", w13_packed, persistent=False)
    layer.register_buffer("_tpc_s13_packed", s13_packed, persistent=False)
    # Free w13 storage immediately before allocating w2_packed to keep peak HBM low during load.
    layer.w13_weight.data = layer.w13_weight.data.new_empty((0,))
    layer.w13_weight_scale_inv.data = layer.w13_weight_scale_inv.data.new_empty((0,))
    _hpu_mark_step()

    w2_packed = torch.empty((e, n_w2_blks, inter // 2, 256), dtype=torch.uint8, device=device)
    s2_packed = torch.empty((e, n_w2_groups, h), dtype=torch.float32, device=device)
    for start in range(0, e, chunk_size):
        end = min(start + chunk_size, e)
        ec = end - start
        w_f32 = _dequant_fp8_chunk(layer.w2_weight.data[start:end], layer.w2_weight_scale_inv.data[start:end])
        nib, sc = _quantize_w4_chunk(w_f32, mode)
        p = nib.view(ec * n_w2_blks, 256, n_w13_blks, 64, 2).permute(0, 2, 4, 3, 1).contiguous()
        p = p.view(ec * n_w2_blks * n_w13_blks * 2, 32, 2, 2, 128).permute(0, 1, 3, 4, 2).contiguous()
        p = p.view(ec * n_w2_blks * n_w13_blks * 2 * 32, 2, 64, 2, 2).permute(0, 2, 1, 3, 4).contiguous().view(-1, 2)
        w2_packed[start:end].copy_(
            (p[:, 0] + p[:, 1] * 16).to(torch.uint8).view(ec, n_w2_blks, inter // 2, 256)
        )
        s2_t = sc.view(ec, n_w2_blks, 2, 128, n_w2_groups).permute(0, 4, 1, 2, 3).contiguous()
        s2_packed[start:end].copy_(
            s2_t.view(ec * n_w2_groups * n_w2_blks * 2, 64, 2)
            .permute(0, 2, 1)
            .contiguous()
            .view(ec, n_w2_groups, h)
        )
        del w_f32, nib, sc, p, s2_t
        _hpu_mark_step()

    layer.register_buffer("_tpc_w2_packed", w2_packed, persistent=False)
    layer.register_buffer("_tpc_s2_packed", s2_packed, persistent=False)
    layer.register_buffer(
        "_tpc_dummy_group_count",
        torch.zeros(2, dtype=torch.int32, device=device),
        persistent=False,
    )
    has_topk_sum = has_tpc_moe_topk_sum()
    layer._tpc_moe_meta = (e, inter, h)
    w_lut = _W4A8_FP4_E2M1_LUT if mode == "fp4_g128" else _W4A8_INT4_LUT
    layer._tpc_w4a8_lut = w_lut
    layer._tpc_w13_lut = w_lut
    layer._tpc_w2_lut = w_lut
    layer._tpc_w2_is_fp8 = False
    layer._use_tpc_moe_w2_f8 = False
    layer._tpc_w4a8_mode = mode
    layer._tpc_w2_mode = mode
    layer._use_tpc_swiglu_moe = True
    layer._use_tpc_w4a8_moe = True
    layer._use_tpc_moe_grouped = has_tpc_moe_grouped()
    layer._use_tpc_moe_topk_sum = has_topk_sum
    _register_combine_finalize_attrs(layer, device, h, has_tpc_moe_combine_finalize())
    layer._use_tpc_w4a8_direct_b1 = _W4A8_DIRECT_B1 and has_topk_sum
    layer._use_tpc_w4_mme_prefill = has_tpc_w4_mme_prefill()
    layer.w2_weight.data = layer.w2_weight.data.new_empty((0,))
    layer.w2_weight_scale_inv.data = layer.w2_weight_scale_inv.data.new_empty((0,))
    layer.moe_op = None
    _hpu_mark_step()

    if not _W4A8_LOGGED:
        _W4A8_LOGGED = True
        logger.info(
            "Enabled Gaudi2 TPC W4A8 MoE (%s, E=%d, H=%d, I=%d, mme_prefill=%s)",
            mode,
            e,
            h,
            inter,
            layer._use_tpc_w4_mme_prefill,
        )
    return True


_VALID_PREPACKED_W4A8_MODES = ("int4_pc", "int4_g128", "fp4_g128")
_VALID_PREPACKED_W2_MODES = ("int4_pc", "int4_g128", "fp4_g128", "fp8")


def _canonical_prequant_layer_key(module_path: str, *, is_mtp: bool = False) -> str:
    """Normalize a runtime MoE module path to its checkpoint layer prefix."""
    p = module_path.strip(".")
    for suffix in (".mlp.experts.routed_experts", ".mlp.experts", ".routed_experts", ".experts"):
        if p.endswith(suffix):
            p = p[:-len(suffix)]
            break
    for lm_pref in (
        "model.language_model.model.layers.",
        "language_model.model.layers.",
        "language_model.layers.",
    ):
        if p.startswith(lm_pref):
            return "model.language_model.layers." + p[len(lm_pref):]
    for mtp_pref in ("model.mtp.layers.", "mtp.mtp.layers."):
        if p.startswith(mtp_pref):
            return "mtp.layers." + p[len(mtp_pref):]
    if p.startswith("model.language_model.layers.") or p.startswith("mtp.layers."):
        return p
    if p.startswith("model.layers."):
        rest = p[len("model.layers."):]
        return f"mtp.layers.{rest}" if is_mtp else f"model.language_model.layers.{rest}"
    if p.startswith("layers."):
        rest = p[len("layers."):]
        return f"mtp.layers.{rest}" if is_mtp else f"model.language_model.layers.{rest}"
    return p


def _parse_layer_moe_entry(
    entry: object,
    default_w13: str,
    default_w2: str,
    ctx: str,
) -> tuple[str, str]:
    if isinstance(entry, dict):
        w13_mode = str(entry.get("w13", default_w13))
        w2_mode = str(entry.get("w2", entry.get("w13", default_w2)))
    elif isinstance(entry, str):
        w13_mode = entry
        w2_mode = entry
    else:
        raise ValueError(
            f"Invalid gaudi2_prequant.moe_layer_modes entry for {ctx!r}: "
            f"expected dict or str, got {type(entry).__name__}"
        )
    if w13_mode not in _VALID_PREPACKED_W4A8_MODES:
        raise ValueError(
            f"Unsupported pre-packed W4A8 w13 mode {w13_mode!r} for {ctx}; "
            f"expected one of {_VALID_PREPACKED_W4A8_MODES}"
        )
    if w2_mode not in _VALID_PREPACKED_W2_MODES:
        raise ValueError(
            f"Unsupported pre-packed MoE w2 mode {w2_mode!r} for {ctx}; "
            f"expected one of {_VALID_PREPACKED_W2_MODES}"
        )
    return w13_mode, w2_mode


def resolve_prequant_moe_modes(
    prequant_meta: dict | None,
    module_path: str = "",
    *,
    is_mtp: bool = False,
) -> tuple[str, str]:
    """Resolve validated `(w13_mode, w2_mode)` for a pre-packed Qwen4 MoE layer."""
    if not isinstance(prequant_meta, dict):
        return ("int4_pc", "int4_pc")
    default_w13 = str(prequant_meta.get("moe_w4a8_mode", "int4_pc"))
    default_w2 = str(prequant_meta.get("moe_w2_mode", default_w13))
    w13_mode, w2_mode = _parse_layer_moe_entry(
        {"w13": default_w13, "w2": default_w2}, default_w13, default_w2, "<default>"
    )
    layer_modes = prequant_meta.get("moe_layer_modes")
    if isinstance(layer_modes, dict) and module_path:
        canon = _canonical_prequant_layer_key(module_path, is_mtp=is_mtp)
        if canon in layer_modes:
            return _parse_layer_moe_entry(layer_modes[canon], default_w13, default_w2, canon)
        if module_path in layer_modes:
            return _parse_layer_moe_entry(layer_modes[module_path], default_w13, default_w2, module_path)
    return w13_mode, w2_mode


def validate_prequant_moe_meta(prequant_meta: dict) -> tuple[str, str, bool]:
    """Validate all default and per-layer MoE modes in `gaudi2_prequant` metadata.

    Returns `(default_w13_mode, default_w2_mode, uses_fp8_w2)`.
    """
    default_w13, default_w2 = resolve_prequant_moe_modes(prequant_meta)
    uses_fp8_w2 = (default_w2 == "fp8")
    layer_modes = prequant_meta.get("moe_layer_modes")
    if layer_modes is not None:
        if not isinstance(layer_modes, dict):
            raise ValueError(f"Invalid gaudi2_prequant.moe_layer_modes: expected dict, got {type(layer_modes).__name__}")
        for lkey, entry in layer_modes.items():
            _, lw2 = _parse_layer_moe_entry(entry, default_w13, default_w2, str(lkey))
            if lw2 == "fp8":
                uses_fp8_w2 = True
    return default_w13, default_w2, uses_fp8_w2


def _unpack_tpc_fp8_w2_bf16(
    w2_packed: torch.Tensor,
    s2_packed: torch.Tensor,
    num_experts: int,
    inter: int,
    hidden: int,
    expert_chunk: int = 64,
) -> torch.Tensor:
    """Unpack Gaudi2 TPC FP8 w2 `[E, H/256, I, 256]` + `[E, H]` to MME layout `[E, I, H]` bf16.

    Uses strictly <=4D permutes (Gaudi2 Synapse compatible) and chunked FP32 scaling to match
    decode/W4 unpacker precision without exceeding transient HBM bounds.
    """
    n_w2_blks = hidden // 256
    n_w13_blks = inter // 128
    out_chunks: list[torch.Tensor] = []
    for e0 in range(0, num_experts, expert_chunk):
        e1 = min(e0 + expert_chunk, num_experts)
        ec = e1 - e0
        # Undo i_eo/i64 interleave: [ec*n_w2_blks*n_w13_blks, 2(i_eo), 64(i64), 256] -> (..., 64, 2, 256)
        w = w2_packed[e0:e1].view(ec * n_w2_blks * n_w13_blks, 2, 64, 256).permute(0, 2, 1, 3)
        # Undo h64/h_half/h_eo interleave: [ec*n_w2_blks*inter, 64(h64), 2(h_half), 2(h_eo)] -> (..., h_half, h64, h_eo)
        w = w.reshape(ec * n_w2_blks * inter, 64, 2, 2).permute(0, 2, 1, 3)
        # Transpose [ec, n_w2_blks, inter, 256] -> [ec, inter, hidden]
        w_eih = w.reshape(ec, n_w2_blks, inter, 256).permute(0, 2, 1, 3).reshape(ec, inter, hidden)
        # Undo s2_packed: [ec*n_w2_blks*2(h_half), 2(h_eo), 64(h64)] -> (..., h64, h_eo) -> [ec, 1, hidden]
        s_eh = s2_packed[e0:e1].view(ec * n_w2_blks * 2, 2, 64).permute(0, 2, 1).reshape(ec, 1, hidden)
        out_chunks.append((w_eih.float() * s_eh).to(torch.bfloat16))
    return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=0)


def _validate_tpc_w4a8_dims(e: int, inter: int, h: int, context: str = "pre-packed W4A8 MoE") -> None:
    if not (1 <= e <= 256 and h > 0 and h % 256 == 0 and h // 4 <= 640 and inter > 0 and inter % 128 == 0
            and inter // 4 <= 384 and inter // 128 <= 32):
        raise ValueError(
            f"{context}: unsupported Gaudi2 TPC W4A8 MoE dimensions (E={e}, inter={inter}, hidden={h})"
        )


def finalize_prepacked_tpc_w4a8_moe(layer, *, allow_dummy: bool = False) -> bool:
    """Activate Gaudi2 TPC W4A8 MoE directly from pre-packed checkpoint buffers (zero online quant)."""
    from vllm_gaudi.models.inkling2.hpu.tpc_ops import (
        has_tpc_moe,
        has_tpc_moe_combine_finalize,
        has_tpc_moe_grouped,
        has_tpc_moe_topk_sum,
        has_tpc_w4_mme_prefill,
        has_tpc_w4a8_moe,
    )

    global _W4A8_LOGGED
    mode = getattr(layer, "_prepacked_w4a8_mode", None)
    if not mode:
        return False
    w2_mode = getattr(layer, "_prepacked_w2_mode", None) or mode
    if mode not in _VALID_PREPACKED_W4A8_MODES:
        raise ValueError(
            f"Unsupported pre-packed W4A8 MoE mode {mode!r}; expected one of {_VALID_PREPACKED_W4A8_MODES}"
        )
    if w2_mode not in _VALID_PREPACKED_W2_MODES:
        raise ValueError(
            f"Unsupported pre-packed MoE w2 mode {w2_mode!r}; expected one of {_VALID_PREPACKED_W2_MODES}"
        )
    if not has_tpc_w4a8_moe():
        raise RuntimeError(
            "Pre-packed qwen4_gaudi2_w4a8_v1 checkpoint requires Gaudi2 TPC W4A8 MoE kernels "
            "(GC_KERNEL_PATH pointing to libgaudi2_tpc_proxy.so on Gaudi2)"
        )
    w2_is_fp8 = (w2_mode == "fp8")
    if w2_is_fp8 and not has_tpc_moe_grouped():
        raise RuntimeError(
            "Pre-packed FP8 down_proj (w2_mode='fp8') requires Gaudi2 TPC grouped FP8 MoE kernels "
            "(inkling2_moe_w2_grouped_f8)"
        )

    w13_packed = getattr(layer, "_tpc_w13_packed", None)
    s13_packed = getattr(layer, "_tpc_s13_packed", None)
    w2_packed = getattr(layer, "_tpc_w2_packed", None)
    s2_packed = getattr(layer, "_tpc_s2_packed", None)
    meta = getattr(layer, "_prepacked_w4a8_shape", None)

    bufs = (w13_packed, s13_packed, w2_packed, s2_packed)
    present_count = sum(b is not None for b in bufs)
    if present_count == 0:
        if not allow_dummy or meta is None:
            raise RuntimeError(
                "Pre-packed W4A8 MoE buffers (_tpc_w13_packed/_tpc_s13_packed/_tpc_w2_packed/_tpc_s2_packed) "
                "were not loaded from checkpoint"
            )
        # Dummy-load fallback (e.g. --load-format dummy): allocate zero-filled packed buffers.
        e, inter, h = (int(meta[0]), int(meta[1]), int(meta[2]))
        _validate_tpc_w4a8_dims(e, inter, h)
        n_w13_blks = inter // 128
        n_w2_blks = h // 256
        n_w13_groups = 1 if mode == "int4_pc" else (h // 128)
        dev = layer.w13_weight.device if hasattr(layer, "w13_weight") else torch.device("hpu")
        w13_packed = torch.zeros((e, n_w13_blks, h // 2, 256), dtype=torch.uint8, device=dev)
        s13_packed = torch.ones((e, n_w13_groups, 2 * inter), dtype=torch.float32, device=dev)
        if w2_is_fp8:
            w2_packed = torch.zeros((e, n_w2_blks, inter, 256), dtype=torch.float8_e4m3fn, device=dev)
            s2_packed = torch.ones((e, h), dtype=torch.float32, device=dev)
        else:
            n_w2_groups = 1 if w2_mode == "int4_pc" else (inter // 128)
            w2_packed = torch.zeros((e, n_w2_blks, inter // 2, 256), dtype=torch.uint8, device=dev)
            s2_packed = torch.ones((e, n_w2_groups, h), dtype=torch.float32, device=dev)
        layer.register_buffer("_tpc_w13_packed", w13_packed, persistent=False)
        layer.register_buffer("_tpc_s13_packed", s13_packed, persistent=False)
        layer.register_buffer("_tpc_w2_packed", w2_packed, persistent=False)
        layer.register_buffer("_tpc_s2_packed", s2_packed, persistent=False)
    elif present_count != 4:
        missing = [
            name for name, val in zip(
                ("_tpc_w13_packed", "_tpc_s13_packed", "_tpc_w2_packed", "_tpc_s2_packed"), bufs
            ) if val is None
        ]
        raise RuntimeError(f"Corrupt or incomplete pre-packed W4A8 MoE layer; missing buffers: {missing}")

    if w13_packed.ndim != 4 or w13_packed.dtype != torch.uint8 or w13_packed.shape[3] != 256:
        raise ValueError(
            f"Invalid _tpc_w13_packed shape/dtype: {tuple(w13_packed.shape)} / {w13_packed.dtype}"
        )
    e, n_w13_blks, half_h, _ = (int(x) for x in w13_packed.shape)
    h = half_h * 2
    inter = n_w13_blks * 128
    _validate_tpc_w4a8_dims(e, inter, h)
    if meta is not None and (e, inter, h) != (int(meta[0]), int(meta[1]), int(meta[2])):
        raise ValueError(
            f"Pre-packed W4A8 MoE shape mismatch: checkpoint has (E={e}, inter={inter}, hidden={h}) "
            f"but model expects {tuple(int(x) for x in meta)}"
        )

    n_w13_groups = 1 if mode == "int4_pc" else (h // 128)
    if w2_is_fp8:
        expected_specs = (
            ("_tpc_s13_packed", s13_packed, (e, n_w13_groups, 2 * inter), torch.float32),
            ("_tpc_w2_packed", w2_packed, (e, h // 256, inter, 256), torch.float8_e4m3fn),
            ("_tpc_s2_packed", s2_packed, (e, h), torch.float32),
        )
    else:
        n_w2_groups = 1 if w2_mode == "int4_pc" else (inter // 128)
        expected_specs = (
            ("_tpc_s13_packed", s13_packed, (e, n_w13_groups, 2 * inter), torch.float32),
            ("_tpc_w2_packed", w2_packed, (e, h // 256, inter // 2, 256), torch.uint8),
            ("_tpc_s2_packed", s2_packed, (e, n_w2_groups, h), torch.float32),
        )
    for bname, buf, exp_shape, exp_dtype in expected_specs:
        if tuple(buf.shape) != exp_shape or buf.dtype != exp_dtype:
            raise ValueError(
                f"Invalid {bname}: got shape={tuple(buf.shape)} dtype={buf.dtype}, "
                f"expected shape={exp_shape} dtype={exp_dtype} for w13={mode!r}/w2={w2_mode!r}"
            )

    device = w13_packed.device
    layer.register_buffer(
        "_tpc_dummy_group_count",
        torch.zeros(2, dtype=torch.int32, device=device),
        persistent=False,
    )
    has_topk_sum = has_tpc_moe_topk_sum()
    w13_lut = _W4A8_FP4_E2M1_LUT if mode == "fp4_g128" else _W4A8_INT4_LUT
    w2_lut = _W4A8_FP4_E2M1_LUT if w2_mode == "fp4_g128" else _W4A8_INT4_LUT
    layer._tpc_moe_meta = (e, inter, h)
    layer._tpc_w4a8_lut = w13_lut
    layer._tpc_w13_lut = w13_lut
    layer._tpc_w2_lut = w2_lut
    layer._tpc_w2_is_fp8 = w2_is_fp8
    layer._use_tpc_moe_w2_f8 = w2_is_fp8 and has_tpc_moe()
    layer._tpc_w4a8_mode = mode
    layer._tpc_w2_mode = w2_mode
    layer._use_tpc_swiglu_moe = True
    layer._use_tpc_w4a8_moe = True
    layer._use_tpc_moe_grouped = has_tpc_moe_grouped()
    layer._use_tpc_moe_topk_sum = has_topk_sum
    _register_combine_finalize_attrs(layer, device, h, has_tpc_moe_combine_finalize())
    layer._use_tpc_w4a8_direct_b1 = _W4A8_DIRECT_B1 and has_topk_sum
    layer._use_tpc_w4_mme_prefill = has_tpc_w4_mme_prefill()
    for attr in ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"):
        p = getattr(layer, attr, None)
        if p is not None and p.numel() > 0:
            p.data = p.data.new_empty((0,))
    layer.moe_op = None
    _hpu_mark_step()

    if not _W4A8_LOGGED:
        _W4A8_LOGGED = True
        logger.info(
            "Enabled Gaudi2 TPC W4A8 MoE from pre-packed checkpoint (w13=%s, w2=%s, E=%d, H=%d, I=%d, mme_prefill=%s)",
            mode,
            w2_mode,
            e,
            h,
            inter,
            layer._use_tpc_w4_mme_prefill,
        )
    return True


def _prepare_local_routing(
    layer,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    experts_min = int(layer.moe_config.ep_rank * layer.local_num_experts)
    if experts_min > 0 or layer.moe_config.ep_size > 1:
        local_mask = (topk_ids >= experts_min) & (topk_ids < experts_min + num_experts)
        local_ids = (topk_ids - experts_min).clamp(0, num_experts - 1).to(torch.int32).contiguous()
        local_w = (topk_weights.float() * local_mask.float()).contiguous()
    else:
        local_ids = (
            topk_ids
            if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
            else topk_ids.to(torch.int32).contiguous()
        )
        local_w = (
            topk_weights
            if topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
            else topk_weights.float().contiguous()
        )
    return local_ids, local_w


def _tpc_w4_mme_prefill_moe(
    layer,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    token_mask: torch.Tensor | None = None,
    shared_raw: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Static-shape MME-accelerated W4 MoE for prefill (tokens >= 256) with zero extra persistent HBM."""
    num_experts, inter, hidden = layer._tpc_moe_meta
    if shared_raw is not None and shared_raw.ndim != 2:
        shared_raw = shared_raw.view(-1, shared_raw.shape[-1])
    if shared_gate is not None and shared_gate.ndim != 2:
        shared_gate = shared_gate.view(-1, shared_gate.shape[-1])
    tokens = x.shape[0]
    topk = topk_ids.shape[-1]
    w13_lut0, w13_lut1, w13_lut2, w13_lut3 = getattr(layer, "_tpc_w13_lut", layer._tpc_w4a8_lut)
    w2_lut0, w2_lut1, w2_lut2, w2_lut3 = getattr(layer, "_tpc_w2_lut", layer._tpc_w4a8_lut)
    w2_is_fp8 = getattr(layer, "_tpc_w2_is_fp8", False)

    tile_m = 128 if tokens <= 1024 else 256
    max_tiles = (tokens * topk + tile_m - 1) // tile_m + num_experts
    tile_chunk = 192

    local_ids, local_w = _prepare_local_routing(layer, topk_ids, topk_weights, num_experts)
    tile_expert, gather_tok, unbin_pos, tile_weight = torch.ops.custom_op.qwen4_moe_bin_tiles(
        local_ids, local_w, num_experts, tile_m, max_tiles
    )
    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)

    # Unpack W4 w13 directly to native non-transposed MME layout [E, H, 2*I] (1.0 GiB transient).
    w13_bf16 = torch.ops.custom_op.qwen4_moe_w4_unpack_w13_bf16(
        layer._tpc_w13_packed, layer._tpc_s13_packed, w13_lut0, w13_lut1, w13_lut2, w13_lut3
    ).view(num_experts, hidden, 2 * inter)

    act_slices: list[torch.Tensor] = []
    for t0 in range(0, max_tiles, tile_chunk):
        t1 = min(t0 + tile_chunk, max_tiles)
        tc = t1 - t0
        s0 = t0 * tile_m
        s1 = t1 * tile_m
        exp_s = tile_expert[t0:t1]
        gather_s = gather_tok[s0:s1]
        w_s = tile_weight[s0:s1].view(tc, tile_m, 1)

        x_t = x_bf16.index_select(0, gather_s).view(tc, tile_m, hidden)
        w13_t = w13_bf16.index_select(0, exp_s)
        proj = torch.bmm(x_t, w13_t)
        gate, up = proj[..., :inter], proj[..., inter:]
        act_s = (torch.nn.functional.silu(gate.float()) * up.float() * w_s).to(torch.bfloat16)
        act_slices.append(act_s)
    # Release w13_bf16 before unpacking w2_bf16 so the two unpacked weight tensors never overlap in HBM.
    del w13_bf16

    # Unpack w2 (FP8 or W4) directly to native non-transposed MME layout [E, I, H] (0.5 GiB transient).
    if w2_is_fp8:
        w2_bf16 = _unpack_tpc_fp8_w2_bf16(
            layer._tpc_w2_packed, layer._tpc_s2_packed, num_experts, inter, hidden
        )
    else:
        w2_bf16 = torch.ops.custom_op.qwen4_moe_w4_unpack_w2_bf16(
            layer._tpc_w2_packed, layer._tpc_s2_packed, w2_lut0, w2_lut1, w2_lut2, w2_lut3
        )

    y_slices: list[torch.Tensor] = []
    for slice_idx, t0 in enumerate(range(0, max_tiles, tile_chunk)):
        t1 = min(t0 + tile_chunk, max_tiles)
        exp_s = tile_expert[t0:t1]

        w2_t = w2_bf16.index_select(0, exp_s)
        y_t = torch.bmm(act_slices[slice_idx], w2_t)
        y_slices.append(y_t.reshape(-1, hidden))
    del w2_bf16, act_slices
    y_all = y_slices[0] if len(y_slices) == 1 else torch.cat(y_slices, dim=0)
    del y_slices
    # Zero-collision gather via inverse permutation unbin_pos [M, topK] + 24-core TPC topk_sum
    # (avoids serialized 170 ms/layer compiled index_add_ collisions on padded sink rows).
    gathered = y_all.index_select(0, unbin_pos.view(-1)).view(tokens, topk, hidden)
    del y_all
    mask_1d = token_mask.reshape(-1)[:tokens] if (token_mask is not None and token_mask.numel() >= tokens) else None
    return _finalize_tpc_moe_output(
        layer,
        gathered,
        tokens,
        topk,
        hidden,
        x.dtype,
        shared_raw=shared_raw,
        shared_gate=shared_gate,
        mask_1d=mask_1d,
    )


def _tpc_swiglu_fp8_moe_chunk(
    layer,
    x_chunk: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    prequant_f8: torch.Tensor | None = None,
    prequant_scale: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
    shared_raw: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    mask_applied_to_ids: bool = False,
) -> torch.Tensor:
    """Zero-copy indirect FP8 SwiGLU MoE via Gaudi2 TPC kernels for M * topk <= _TPC_MOE_MAX_DRAWS."""
    num_experts, inter, hidden = layer._tpc_moe_meta
    m = x_chunk.shape[0]
    topk = topk_ids.shape[-1]
    n_groups = inter // 128
    fp8_max = 240.0

    local_ids, local_w = _prepare_local_routing(layer, topk_ids, topk_weights, num_experts)
    mask_1d = token_mask.reshape(-1)[:m] if (token_mask is not None and token_mask.numel() >= m) else None
    use_w4a8 = getattr(layer, "_use_tpc_w4a8_moe", False)
    use_grouped_f8 = (not use_w4a8 and (m >= 2 or mask_applied_to_ids) and m * topk <= _TPC_MOE_MAX_DRAWS
                      and getattr(layer, "_use_tpc_moe_grouped", False))
    if mask_1d is not None and m >= 2 and (use_w4a8 or use_grouped_f8) and not mask_applied_to_ids:
        # Pure int32 arithmetic (no int32 torch.where on HPU): keeps local_ids when mask=1, sets -1 when mask=0
        # so inkling2_moe_group_experts skips all draws of padded/truncated tokens completely.
        m_i32 = mask_1d.to(torch.int32).unsqueeze(-1)
        local_ids = (local_ids * m_i32 + (m_i32 - 1)).contiguous()

    if prequant_f8 is not None and prequant_scale is not None:
        x_fp8, x_sc = prequant_f8, prequant_scale
    else:
        x_fp8, x_sc = _dynamic_quant(x_chunk)
    x_q_i32 = x_fp8.contiguous().view(torch.int32)
    x_sc_1d = x_sc.reshape(-1).float().contiguous()

    if use_w4a8:
        w13_lut0, w13_lut1, w13_lut2, w13_lut3 = getattr(layer, "_tpc_w13_lut", layer._tpc_w4a8_lut)
        w2_is_fp8 = getattr(layer, "_tpc_w2_is_fp8", False)
        use_direct_b1 = (
            m == 1
            and not mask_applied_to_ids
            and getattr(layer, "_use_tpc_w4a8_direct_b1", False)
            and (not w2_is_fp8 or getattr(layer, "_use_tpc_moe_w2_f8", False))
        )
        if use_direct_b1:
            group_meta = local_ids
            group_count = getattr(layer, "_tpc_dummy_group_count", None)
            if group_count is None or group_count.device != local_ids.device:
                group_count = _W4A8_DUMMY_GROUP_COUNT_CACHE.get(local_ids.device)
                if group_count is None:
                    group_count = torch.zeros(2, dtype=torch.int32, device=local_ids.device)
                    _W4A8_DUMMY_GROUP_COUNT_CACHE[local_ids.device] = group_count
        else:
            group_meta, group_count = torch.ops.custom_op.inkling2_moe_group_experts(
                local_ids, num_experts, n_groups, hidden // 256
            )
        act_f8, act_sc = torch.ops.custom_op.qwen4_moe_w4a8_w13(
            x_q_i32,
            x_sc_1d,
            layer._tpc_w13_packed,
            layer._tpc_s13_packed,
            local_w,
            group_meta,
            group_count,
            fp8_max,
            w13_lut0,
            w13_lut1,
            w13_lut2,
            w13_lut3,
        )
        act_i32 = act_f8.view(m, topk, inter).view(torch.int32)
        act_sc_3d = act_sc.view(m, topk, n_groups)
        if w2_is_fp8:
            if use_direct_b1:
                partial = torch.ops.custom_op.inkling2_moe_w2_f8(
                    act_i32,
                    act_sc_3d,
                    layer._tpc_w2_packed,
                    layer._tpc_s2_packed,
                    local_ids,
                )
            else:
                partial = torch.ops.custom_op.inkling2_moe_w2_grouped_f8(
                    act_i32,
                    act_sc_3d,
                    layer._tpc_w2_packed,
                    layer._tpc_s2_packed,
                    group_meta,
                    group_count,
                )
        else:
            w2_lut0, w2_lut1, w2_lut2, w2_lut3 = getattr(layer, "_tpc_w2_lut", layer._tpc_w4a8_lut)
            partial = torch.ops.custom_op.qwen4_moe_w4a8_w2(
                act_i32,
                act_sc_3d,
                layer._tpc_w2_packed,
                layer._tpc_s2_packed,
                group_meta,
                group_count,
                w2_lut0,
                w2_lut1,
                w2_lut2,
                w2_lut3,
            )
    elif use_grouped_f8:
        group_meta, group_count = torch.ops.custom_op.inkling2_moe_group_experts(
            local_ids, num_experts, n_groups, hidden // 256
        )
        act_f8, act_sc = torch.ops.custom_op.inkling2_moe_w13_grouped_f8(
            x_q_i32,
            x_sc_1d,
            layer._tpc_w13_packed,
            layer._tpc_s13_packed,
            local_w,
            group_meta,
            group_count,
            -1.0,
            -1.0,
            fp8_max,
        )
        partial = torch.ops.custom_op.inkling2_moe_w2_grouped_f8(
            act_f8.view(m, topk, inter).view(torch.int32),
            act_sc.view(m, topk, n_groups),
            layer._tpc_w2_packed,
            layer._tpc_s2_packed,
            group_meta,
            group_count,
        )
    else:
        safe_ids = local_ids.clamp(min=0).contiguous() if mask_applied_to_ids else local_ids
        act_f8, act_sc = torch.ops.custom_op.inkling2_moe_w13_situ_f8(
            x_q_i32,
            x_sc_1d,
            layer._tpc_w13_packed,
            layer._tpc_s13_packed,
            safe_ids,
            local_w,
            -1.0,
            -1.0,
            fp8_max,
        )
        partial = torch.ops.custom_op.inkling2_moe_w2_f8(
            act_f8.view(m, topk, inter).view(torch.int32),
            act_sc.view(m, topk, n_groups),
            layer._tpc_w2_packed,
            layer._tpc_s2_packed,
            safe_ids,
        )
    return _finalize_tpc_moe_output(
        layer,
        partial,
        m,
        topk,
        hidden,
        x_chunk.dtype,
        shared_raw=shared_raw,
        shared_gate=shared_gate,
        mask_1d=mask_1d,
    )


def tpc_swiglu_fp8_moe(
    layer,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    prequant_f8: torch.Tensor | None = None,
    prequant_scale: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
    shared_raw: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    mask_applied_to_ids: bool = False,
) -> torch.Tensor:
    """Zero-copy indirect FP8 SwiGLU MoE for arbitrary token count (chunks M * topk > _TPC_MOE_MAX_DRAWS)."""
    if shared_raw is not None and shared_raw.ndim != 2:
        shared_raw = shared_raw.view(-1, shared_raw.shape[-1])
    if shared_gate is not None and shared_gate.ndim != 2:
        shared_gate = shared_gate.view(-1, shared_gate.shape[-1])
    tokens = x.shape[0]
    if (
        tokens >= 256
        and getattr(layer, "_use_tpc_w4a8_moe", False)
        and getattr(layer, "_use_tpc_w4_mme_prefill", False)
    ):
        return _tpc_w4_mme_prefill_moe(
            layer,
            x,
            topk_ids,
            topk_weights,
            token_mask=token_mask,
            shared_raw=shared_raw,
            shared_gate=shared_gate,
        )
    topk = topk_ids.shape[-1]
    max_chunk = max(1, _TPC_MOE_MAX_DRAWS // topk)
    if tokens <= max_chunk:
        return _tpc_swiglu_fp8_moe_chunk(
            layer,
            x,
            topk_ids,
            topk_weights,
            prequant_f8=prequant_f8,
            prequant_scale=prequant_scale,
            token_mask=token_mask,
            shared_raw=shared_raw,
            shared_gate=shared_gate,
            mask_applied_to_ids=mask_applied_to_ids,
        )
    token_mask_1d = token_mask.reshape(-1) if token_mask is not None else None
    chunks = []
    for start in range(0, tokens, max_chunk):
        end = min(start + max_chunk, tokens)
        chunks.append(
            _tpc_swiglu_fp8_moe_chunk(
                layer,
                x[start:end],
                topk_ids[start:end],
                topk_weights[start:end],
                prequant_f8=prequant_f8[start:end] if prequant_f8 is not None else None,
                prequant_scale=prequant_scale[start:end] if prequant_scale is not None else None,
                token_mask=token_mask_1d[start:end] if token_mask_1d is not None else None,
                shared_raw=shared_raw[start:end] if shared_raw is not None else None,
                shared_gate=shared_gate[start:end] if shared_gate is not None else None,
                mask_applied_to_ids=mask_applied_to_ids,
            )
        )
    return torch.cat(chunks, dim=0)
