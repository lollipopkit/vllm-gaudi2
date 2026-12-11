# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy loader and feature flags for custom Gaudi2 TPC C++ kernels used by Inkling2 HPU."""

from __future__ import annotations

import glob
import os
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_LOADED: bool | None = None
_HAS_MOE_TOPK_SUM: bool | None = None
_HAS_MOE_COMBINE_FINALIZE: bool | None = None
_HAS_W4_MME_PREFILL: bool | None = None

_REQUIRED_OPS = (
    "inkling2_moe_w13_situ_f8",
    "inkling2_moe_w2_f8",
    "inkling2_moe_group_experts",
    "inkling2_moe_w13_grouped_f8",
    "inkling2_moe_w2_grouped_f8",
    "inkling2_moe_gate_topk",
    "inkling2_moe_gate_gemv_splitk",
    "inkling2_moe_sum_sconv_res_decode",
    "inkling2_attn_res_norm_bf16",
    "inkling2_attn_res_norm_f8",
    "inkling2_attn_res_f32",
    "inkling2_sconv_static_decode",
    "inkling2_qkvr_prep_decode",
    "inkling2_pair_rms_norm",
    "inkling2_blend_rms_norm",
    "inkling2_blend_rms_norm_f8",
    "inkling2_rel_paged_attn_gate_sink",
)


def _env_enabled(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no")


def _find_op_library() -> str | None:
    explicit = os.environ.get("INKLING2_TPC_OP_LIB", "").strip()
    if explicit:
        return explicit if os.path.isfile(explicit) else None

    resolved = Path(__file__).resolve()
    candidates: list[str] = []
    for depth in (4, 5):
        if len(resolved.parents) > depth:
            candidates.append(
                str(resolved.parents[depth] / "tpc" / "torch" / "inkling2_tpc*.so")
            )
    for pattern in candidates:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return None


def _gc_kernel_path_ready() -> bool:
    gc_path = os.environ.get("GC_KERNEL_PATH", "").strip()
    if not gc_path:
        return False
    return any(
        os.path.isfile(p) and ("gaudi2_tpc_proxy" in p or "gaudi2_tpc_kernels" in p)
        for p in gc_path.split(":")
    )


def ensure_tpc_ops_loaded() -> bool:
    """Load `inkling2_tpc*.so` once if `GC_KERNEL_PATH` exposes our custom TPC kernels."""
    global _LOADED
    if _LOADED is not None:
        return _LOADED

    if not _env_enabled("INKLING2_TPC_OPS"):
        _LOADED = False
        return False

    if not _gc_kernel_path_ready():
        _LOADED = False
        return False

    so_path = _find_op_library()
    if so_path is None:
        logger.warning(
            "GC_KERNEL_PATH includes custom Gaudi2 TPC kernels, but inkling2_tpc*.so "
            "was not found; falling back to PyTorch HPU ops."
        )
        _LOADED = False
        return False

    try:
        torch.ops.load_library(so_path)
        for op_name in _REQUIRED_OPS:
            getattr(torch.ops.custom_op, op_name)
    except Exception as exc:
        logger.warning("Failed to load Inkling2 TPC custom ops (%s): %s", so_path, exc)
        _LOADED = False
        return False

    logger.info("Loaded Inkling2 Gaudi2 TPC custom ops (%d ops) from %s", len(_REQUIRED_OPS), so_path)
    _LOADED = True
    return True


def has_tpc_moe() -> bool:
    return _env_enabled("INKLING2_TPC_MOE") and ensure_tpc_ops_loaded()


def has_tpc_moe_grouped() -> bool:
    return _env_enabled("INKLING2_TPC_MOE_GROUPED") and has_tpc_moe()


def _gc_kernel_has_guid(guid: bytes) -> bool:
    gc_path = os.environ.get("GC_KERNEL_PATH", "").strip()
    if not gc_path:
        return False
    for entry in gc_path.split(":"):
        if not entry or not os.path.isfile(entry):
            continue
        if "gaudi2_tpc_proxy" not in entry and "gaudi2_tpc_kernels" not in entry:
            continue
        try:
            if guid in Path(entry).read_bytes():
                return True
        except OSError:
            continue
    return False


def has_tpc_w4a8_moe() -> bool:
    return (
        _env_enabled("INKLING2_TPC_W4A8_MOE", "1")
        and has_tpc_moe_grouped()
        and hasattr(torch.ops.custom_op, "qwen4_moe_w4a8_w13")
        and hasattr(torch.ops.custom_op, "qwen4_moe_w4a8_w2")
    )


def has_tpc_moe_topk_sum() -> bool:
    global _HAS_MOE_TOPK_SUM
    if _HAS_MOE_TOPK_SUM is not None:
        return _HAS_MOE_TOPK_SUM
    _HAS_MOE_TOPK_SUM = (
        _env_enabled("INKLING2_TPC_MOE_TOPK_SUM", "1")
        and has_tpc_moe()
        and hasattr(torch.ops.custom_op, "qwen4_moe_topk_sum_bf16")
        and _gc_kernel_has_guid(b"qwen4_moe_topk_sum_bf16_gaudi2\x00")
    )
    return _HAS_MOE_TOPK_SUM


def has_tpc_moe_combine_finalize() -> bool:
    global _HAS_MOE_COMBINE_FINALIZE
    if _HAS_MOE_COMBINE_FINALIZE is not None:
        return _HAS_MOE_COMBINE_FINALIZE
    _HAS_MOE_COMBINE_FINALIZE = (
        _env_enabled("VLLM_HPU_QWEN4_MOE_FUSED_FINALIZE", "1")
        and has_tpc_moe()
        and hasattr(torch.ops.custom_op, "qwen4_moe_combine_finalize_bf16")
        and _gc_kernel_has_guid(b"qwen4_moe_combine_finalize_bf16_gaudi2\x00")
    )
    return _HAS_MOE_COMBINE_FINALIZE


def has_tpc_w4_mme_prefill() -> bool:
    global _HAS_W4_MME_PREFILL
    if _HAS_W4_MME_PREFILL is not None:
        return _HAS_W4_MME_PREFILL
    _HAS_W4_MME_PREFILL = (
        _env_enabled("VLLM_HPU_QWEN4_W4_MME_PREFILL", "1")
        and has_tpc_w4a8_moe()
        and hasattr(torch.ops.custom_op, "qwen4_moe_bin_tiles")
        and hasattr(torch.ops.custom_op, "qwen4_moe_w4_unpack_w13_bf16")
        and hasattr(torch.ops.custom_op, "qwen4_moe_w4_unpack_w2_bf16")
        and _gc_kernel_has_guid(b"qwen4_moe_bin_tiles_gaudi2\x00")
        and _gc_kernel_has_guid(b"qwen4_moe_w4_unpack_w13_bf16_gaudi2\x00")
        and _gc_kernel_has_guid(b"qwen4_moe_w4_unpack_w2_bf16_gaudi2\x00")
    )
    return _HAS_W4_MME_PREFILL


def has_tpc_attn_res() -> bool:
    return _env_enabled("INKLING2_TPC_ATTN_RES") and ensure_tpc_ops_loaded()


def has_tpc_sconv() -> bool:
    return _env_enabled("INKLING2_TPC_SCONV") and ensure_tpc_ops_loaded()


def has_tpc_qkvr_prep() -> bool:
    return _env_enabled("INKLING2_TPC_QKVR_PREP") and ensure_tpc_ops_loaded()


def has_tpc_blend() -> bool:
    return _env_enabled("INKLING2_TPC_BLEND") and ensure_tpc_ops_loaded()


def has_tpc_paged_attn() -> bool:
    return _env_enabled("INKLING2_TPC_PAGED_ATTN") and ensure_tpc_ops_loaded()


def has_tpc_gate() -> bool:
    return _env_enabled("INKLING2_TPC_GATE") and ensure_tpc_ops_loaded()


def has_tpc_gate_splitk() -> bool:
    return _env_enabled("INKLING2_TPC_GATE_SPLITK") and ensure_tpc_ops_loaded()


def has_tpc_attn_res_f8() -> bool:
    return _env_enabled("INKLING2_TPC_ATTN_RES_F8") and has_tpc_attn_res()


def has_tpc_blend_f8() -> bool:
    return _env_enabled("INKLING2_TPC_BLEND_F8") and has_tpc_blend()


def has_tpc_moe_post() -> bool:
    return _env_enabled("INKLING2_TPC_MOE_POST") and ensure_tpc_ops_loaded()


def has_tpc_moe_pack() -> bool:
    return (
        _env_enabled("INKLING2_TPC_MOE_PACK")
        and has_tpc_moe_post()
        and hasattr(torch.ops.custom_op, "inkling2_moe_sum_sconv_pack_decode")
    )
