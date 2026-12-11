# SPDX-License-Identifier: Apache-2.0
"""Single-pass GDN decode recurrence on the custom Gaudi2 TPC kernel (``tpc/`` in the repo root).

With ``VLLM_HPU_GDN_TPC_DECODE=1`` the SSM state pool (f32, f16, or bf16) is KV-major (``[slots, HV, K, V]``): the kernel's
projections are lane-parallel over the value index. Every other reader/writer of the pool (prefill
initial/final state, the indexed decode fallback) transposes at its boundary. The kernel library must be on
``GC_KERNEL_PATH`` before the process opens the device (``host/vm/serve.sh`` sets it).
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import torch

from vllm_gaudi import envs

STATE_KV = envs.VLLM_HPU_GDN_TPC_DECODE
_HAS_GDN_VERIFY_REPLAY: bool | None = None


def _load_torch_op() -> None:
    path = os.environ.get("VLLM_HPU_GDN_TPC_TORCH_LIB")
    if not path:
        resolved = Path(__file__).resolve()
        built: list[str] = []
        for depth in (2, 3):
            if len(resolved.parents) > depth:
                built = sorted(glob.glob(str(resolved.parents[depth] / "tpc" / "torch" / "gdn_tpc*.so")))
                if built:
                    break
        if not built:
            raise RuntimeError("VLLM_HPU_GDN_TPC_DECODE=1 but tpc/torch/gdn_tpc*.so is not built "
                               "(cd tpc/torch && python setup.py build_ext --inplace)")
        path = built[0]
    torch.ops.load_library(path)


if STATE_KV:
    _load_torch_op()


def to_vk(state: torch.Tensor) -> torch.Tensor:
    """Pool layout -> the VK layout of the torch GDN recurrences."""
    return state.transpose(-1, -2) if STATE_KV else state


def from_vk(state: torch.Tensor) -> torch.Tensor:
    """VK state -> pool layout."""
    return state.transpose(-1, -2).contiguous() if STATE_KV else state


def gdn_tpc_decode_direct(qk: torch.Tensor, value: torch.Tensor, log_decay: torch.Tensor, beta: torch.Tensor,
                          pool: torch.Tensor, row_offset: int | torch.Tensor, scale: float) -> torch.Tensor:
    """One decode step for B requests on the KV-major pool (updated in place by the kernel; no copy back).

    ``row_offset`` may be either a ``[B]`` int32/int64 slot tensor (out-of-range values clamp to the
    ``max_slots - 1`` sentinel in the kernel) or an integer offset for contiguous rows
    ``row_offset .. row_offset + B - 1``.

    qk [B, 2H, K] f32 L2-normalized (q heads, then k heads; q unscaled); value [B, HV, V]; log_decay/beta
    [B, HV]. Returns out [B, HV, V] f32. The kernel reads these directly: a stack / broadcast here would add a
    dependent node per layer.
    """
    q, k = qk.chunk(2, dim=1)
    kq_dot = (k * q).sum(-1)  # [B, H]
    if isinstance(row_offset, torch.Tensor):
        slots = row_offset.reshape(-1).to(torch.int32).contiguous()
    else:
        slots = torch.arange(row_offset, row_offset + value.shape[0], dtype=torch.int32, device=pool.device)
    return torch.ops.custom_op.gdn_decode(pool, qk.contiguous(), value.float().contiguous(),
                                          torch.exp(log_decay.float()).contiguous(), beta.float().contiguous(),
                                          kq_dot.contiguous(), slots, scale)


def gdn_tpc_verify(q: torch.Tensor, k: torch.Tensor, value: torch.Tensor, log_decay: torch.Tensor,
                   beta: torch.Tensor, pool: torch.Tensor, load_rows: torch.Tensor, store_rows: torch.Tensor,
                   scale: float, heads_per_key: int) -> torch.Tensor:
    """Spec-decode verification of T = 1 + k tokens per request on the KV-major pool (updated in place):
    the initial state from row load_rows[b], the state after token t into row store_rows[b, t]
    (out-of-range rows clamp to max_slots - 1 sentinel in the kernel).

    q/k [B, T, H, K] f32 L2-normalized; value [B, T, HV, V]; log_decay/beta [B, T, HV]; load_rows [B] and
    store_rows [B, T]. Returns out [B, T, HV, V] f32.
    """
    del heads_per_key
    q = q * scale
    kq = torch.stack((k, q), dim=3)  # [B, T, H, 2, K]
    kq_dot = (k * q).sum(-1)  # [B, T, H]
    rows = torch.cat((load_rows.reshape(-1, 1), store_rows), dim=1).to(torch.int32).contiguous()
    return torch.ops.custom_op.gdn_verify(pool, kq.contiguous(), value.float().contiguous(),
                                          torch.exp(log_decay.float()).contiguous(), beta.float().contiguous(),
                                          kq_dot.contiguous(), rows)


def has_gdn_verify_replay() -> bool:
    """Whether ReplaySSM deferred-commit GDN verify/commit TPC kernels are loaded."""
    global _HAS_GDN_VERIFY_REPLAY
    if _HAS_GDN_VERIFY_REPLAY is not None:
        return _HAS_GDN_VERIFY_REPLAY
    if not (STATE_KV and envs.VLLM_HPU_GDN_REPLAY_SSM):
        _HAS_GDN_VERIFY_REPLAY = False
        return False
    from vllm_gaudi.ops.hpu_gaudi2_fp8_tpc import _gc_kernel_has_guid
    _HAS_GDN_VERIFY_REPLAY = (
        hasattr(torch.ops.custom_op, "gdn_verify_replay")
        and hasattr(torch.ops.custom_op, "gdn_replay_commit")
        and _gc_kernel_has_guid(b"gdn_verify_replay_gaudi2\x00")
        and _gc_kernel_has_guid(b"gdn_replay_commit_gaudi2\x00")
    )
    return _HAS_GDN_VERIFY_REPLAY


def gdn_tpc_verify_replay(q: torch.Tensor, k: torch.Tensor, value: torch.Tensor, log_decay: torch.Tensor,
                          beta: torch.Tensor, pool: torch.Tensor, slots: torch.Tensor, replay_n: torch.Tensor,
                          replay_buf: torch.Tensor, scale: float,
                          replay_slots: torch.Tensor | None = None) -> torch.Tensor:
    """Spec-decode verification with deferred rank-n closed-form replay on a 1-row-per-request pool."""
    q = q * scale
    kq = torch.stack((k, q), dim=3)  # [B, T, H, 2, K]
    kq_dot = (k * q).sum(-1)  # [B, T, H]
    pool_slots = slots.reshape(-1).to(torch.int32)
    if replay_slots is not None:
        rslots = replay_slots.reshape(-1)[:pool_slots.numel()].to(torch.int32)
        slots_arg = torch.stack((pool_slots, rslots), dim=0).contiguous()
    else:
        slots_arg = pool_slots.contiguous()
    return torch.ops.custom_op.gdn_verify_replay(
        pool,
        kq.contiguous(),
        value.float().contiguous(),
        torch.exp(log_decay.float()).contiguous(),
        beta.float().contiguous(),
        kq_dot.contiguous(),
        slots_arg,
        replay_n.reshape(-1).to(torch.int32).contiguous(),
        replay_buf,
    )


def packed_decode_kv(packed_qkv: torch.Tensor, log_decay: torch.Tensor, beta: torch.Tensor, pool: torch.Tensor,
                     scale: float, row_offset: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The fused recipe's recurrence on the KV-major pool (Qwen3.8 TP1 shapes)."""
    from flashinfer_gaudi._reference import (QWEN38_DIM, QWEN38_KEY_HEADS, QWEN38_QK_WIDTH, QWEN38_VALUE_HEADS,
                                             l2_normalize_rsqrt)
    batch = packed_qkv.shape[0]
    qk = l2_normalize_rsqrt(packed_qkv[:, :QWEN38_QK_WIDTH].reshape(batch, 2 * QWEN38_KEY_HEADS,
                                                                    QWEN38_DIM).to(torch.float32))
    value = packed_qkv[:, QWEN38_QK_WIDTH:].reshape(batch, QWEN38_VALUE_HEADS, QWEN38_DIM)
    out = gdn_tpc_decode_direct(qk, value, log_decay.reshape(batch, QWEN38_VALUE_HEADS),
                                beta.reshape(batch, QWEN38_VALUE_HEADS), pool, row_offset, scale)
    return out.to(packed_qkv.dtype), pool
