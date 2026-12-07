#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Gaudi2 pre-quantization converter for Qwen4-35B-A3B-FP8.

Eliminates startup weight fragmentation (64,361 -> ~1,500 keys), cuts checkpoint
size on disk from ~56 GiB to ~39 GiB, removes the 54 GiB load-time HBM peak,
and skips all runtime W4A8/FP8 weight conversion on Gaudi2:

  1. Packs all 41 MoE layers (40 language layers + 1 MTP layer, 256 experts each)
     from [128, 128] block-FP8 into Gaudi2 TPC W4A8 layout:
       - <prefix>.mlp.experts.tpc_w13_packed  [E, I/128, H/2, 256] uint8
       - <prefix>.mlp.experts.tpc_s13_packed  [E, G13, 2I]         float32
       - <prefix>.mlp.experts.tpc_w2_packed   [E, H/256, I/2, 256] uint8
       - <prefix>.mlp.experts.tpc_s2_packed   [E, G2, H]           float32
  2. Merges and quantizes large BF16 linears + shared_expert + MTP fc projections
     to contiguous [K, N] per-channel Gaudi2 FP8 (max=240.0):
       - GDN in_proj_qkv + in_proj_z -> in_proj_qkvz.gaudi2_fp8_{weight,scale}
       - GDN out_proj                -> out_proj.gaudi2_fp8_{weight,scale}
       - QSA q/k/v_proj              -> qkv_proj.gaudi2_fp8_{weight,scale}
       - QSA o_proj                  -> o_proj.gaudi2_fp8_{weight,scale}
       - shared_expert gate/up_proj  -> gate_up_proj.gaudi2_fp8_{weight,scale}
       - shared_expert down_proj     -> down_proj.gaudi2_fp8_{weight,scale}
       - mtp.fc_embedding, fc_hidden -> mtp.fc_*.gaudi2_fp8_{weight,scale}
  3. Quantizes lm_head [V, H] (non-transposed) to per-channel Gaudi2 FP8:
       - lm_head.gaudi2_fp8_{weight,scale}
  4. Pre-halves PLE n-gram FP8 embedding shards (IEEE E4M3 -> Gaudi2 fp8_143 safe
     [-224, +224] with zero exp==15 Inf/NaN bytes) and doubles their weight_scale.
  5. Copies all remaining tensors (embed_tokens, ViT, HC, norms, router gates,
     indexer, etc.) and non-weight metadata files (including tokenizer-compat/)
     unchanged, and records `gaudi2_prequant` metadata in config.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GAUDI2_FP8_MAX = 240.0
_MAX_SHARD_BYTES = 4_800_000_000  # ~4.8 GB per output shard

_EXPERT_RE = re.compile(
    r"^(?P<prefix>(?:model\.language_model|mtp)\.layers\.\d+)\.mlp\.experts\."
    r"(?P<eid>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<kind>weight|weight_scale_inv)$"
)


def _fadvise_dontneed(path: Path) -> None:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def dequant_block_fp8(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize [Ec, out_dim, in_dim] block-FP8 (or per-channel) tensor to float32."""
    ec, out_dim, in_dim = w.shape
    s_f32 = scale.to(device=w.device, dtype=torch.float32)
    if s_f32.ndim == 2:
        return w.float() * s_f32.unsqueeze(-1)
    sm, sk = s_f32.shape[1], s_f32.shape[2]
    if out_dim % sm != 0 or in_dim % sk != 0:
        raise ValueError(
            f"Block scale shape {(sm, sk)} does not divide weight shape {(out_dim, in_dim)}"
        )
    bm, bk = out_dim // sm, in_dim // sk
    return (w.float().view(ec, sm, bm, sk, bk) * s_f32.view(ec, sm, 1, sk, 1)).view(ec, out_dim, in_dim)


def quantize_w4_chunk(w_f32: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [Ec, out_dim, in_dim] f32 weights to 4-bit nibbles (int32 0..15) and f32 scales.

    Matches `vllm_gaudi.ops.hpu_moe_combine._quantize_w4_chunk` exactly.
    """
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


def pack_w4a8_w13(
    w13_fp8: torch.Tensor,
    s13_fp8: torch.Tensor,
    mode: str = "int4_pc",
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [E, 2I, H] FP8 w13 + scale into Gaudi2 TPC W4A8 layout."""
    e, two_i, h = w13_fp8.shape
    inter = two_i // 2
    n_w13_blks = inter // 128
    n_w13_groups = 1 if mode == "int4_pc" else (h // 128)
    w13_packed = torch.empty((e, n_w13_blks, h // 2, 256), dtype=torch.uint8)
    s13_packed = torch.empty((e, n_w13_groups, two_i), dtype=torch.float32)

    for start in range(0, e, chunk_size):
        end = min(start + chunk_size, e)
        ec = end - start
        w_f32 = dequant_block_fp8(w13_fp8[start:end], s13_fp8[start:end])
        nib, sc = quantize_w4_chunk(w_f32, mode)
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
    return w13_packed, s13_packed


def pack_w4a8_w2(
    w2_fp8: torch.Tensor,
    s2_fp8: torch.Tensor,
    mode: str = "int4_pc",
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [E, H, I] FP8 w2 + scale into Gaudi2 TPC W4A8 layout."""
    e, h, inter = w2_fp8.shape
    n_w13_blks = inter // 128
    n_w2_blks = h // 256
    n_w2_groups = 1 if mode == "int4_pc" else (inter // 128)
    w2_packed = torch.empty((e, n_w2_blks, inter // 2, 256), dtype=torch.uint8)
    s2_packed = torch.empty((e, n_w2_groups, h), dtype=torch.float32)

    for start in range(0, e, chunk_size):
        end = min(start + chunk_size, e)
        ec = end - start
        w_f32 = dequant_block_fp8(w2_fp8[start:end], s2_fp8[start:end])
        nib, sc = quantize_w4_chunk(w_f32, mode)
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
    return w2_packed, s2_packed


def _build_halve_fp8_lut() -> torch.Tensor:
    """256-byte LUT matching `vllm_gaudi.extension.ops._halve_fp8_bytes` bit-for-bit."""
    v = torch.arange(256, dtype=torch.float32)
    mag = torch.where(v >= 128, v - 128, v)
    halved = torch.where(mag >= 16, v - 8, v - mag + torch.round(mag * 0.5))
    return torch.where(mag == 127, v, halved).to(torch.uint8)


_HALVE_FP8_LUT = _build_halve_fp8_lut()


def halve_ieee_fp8_for_gaudi2(weight: torch.Tensor, chunk: int = 1 << 24) -> torch.Tensor:
    """Halve IEEE float8_e4m3fn bytes so all finite values fit Gaudi2 fp8_143 (<= 224).

    Eliminates IEEE E4M3 exponent-15 bytes (`0x78..0x7e`, `0xf8..0xfe`, values
    ±256..±448) which Gaudi2 hardware decodes as ±Inf/NaN in fp8_143. Callers
    must multiply the accompanying dequantization scale by 2.0.
    Processed in chunks to bound temporary int64 index RAM (~128 MiB per chunk).
    """
    src = weight.reshape(-1).view(torch.uint8)
    out = torch.empty_like(src)
    for s, d in zip(src.split(chunk), out.split(chunk)):
        d.copy_(_HALVE_FP8_LUT[s.to(torch.int64)])
    return out.view(torch.float8_e4m3fn).view(weight.shape)


def quantize_linear_per_channel_fp8(
    weight: torch.Tensor,
    *,
    transpose: bool,
    fp8_max: float = GAUDI2_FP8_MAX,
    row_chunk: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 linear weight to Gaudi2 per-channel FP8 E4M3.

    Computes `scale = (amax + 1e-8) / fp8_max` in FP32 (matching the online
    `hpu_ops.dynamic_quant` formula at higher offline FP32 precision) and clamps
    quantized values to `[-fp8_max, fp8_max]` (<= 240.0 on Gaudi2, zero exp==15).
    Returns `([K, N] if transpose else [N, K] float8_e4m3fn, [N] float32)`.
    """
    n, k = weight.shape
    q_nk = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    s_n = torch.empty((n,), dtype=torch.float32)
    for start in range(0, n, row_chunk):
        end = min(start + row_chunk, n)
        w_f32 = weight[start:end].float()
        scale = (w_f32.abs().amax(dim=-1) + 1e-8) / fp8_max
        q = (w_f32 / scale.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        q_nk[start:end] = q
        s_n[start:end] = scale
    if transpose:
        return q_nk.t().contiguous(), s_n.contiguous()
    return q_nk.contiguous(), s_n.contiguous()


class _ShardWriter:
    def __init__(self, out_dir: Path, max_shard_bytes: int | None = None) -> None:
        self.out_dir = out_dir
        self.max_shard_bytes = _MAX_SHARD_BYTES if max_shard_bytes is None else max_shard_bytes
        self._buf: dict[str, torch.Tensor] = {}
        self._buf_bytes = 0
        self._shards: list[tuple[str, list[str]]] = []
        self.total_bytes = 0
        self.total_keys = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        t = tensor.contiguous()
        nbytes = t.numel() * t.element_size()
        if self._buf and self._buf_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._buf[name] = t
        self._buf_bytes += nbytes
        self.total_bytes += nbytes
        self.total_keys += 1

    def _flush(self) -> None:
        if not self._buf:
            return
        idx = len(self._shards) + 1
        tmp_name = f"model-tmp-{idx:05d}.safetensors"
        tmp_path = self.out_dir / tmp_name
        save_file(self._buf, str(tmp_path))
        _fadvise_dontneed(tmp_path)
        self._shards.append((tmp_name, list(self._buf.keys())))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> dict[str, object]:
        self._flush()
        total_shards = len(self._shards)
        weight_map: dict[str, str] = {}
        for i, (tmp_name, keys) in enumerate(self._shards, start=1):
            final_name = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
            (self.out_dir / tmp_name).rename(self.out_dir / final_name)
            for k in keys:
                weight_map[k] = final_name
        index = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": weight_map,
        }
        with open(self.out_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, sort_keys=True)
        return index


class _CheckpointReader:
    """Lazy safetensors reader with small LRU of open handles + fadvise cleanup."""

    def __init__(self, src_dir: Path, weight_map: dict[str, str], max_open: int = 4) -> None:
        self.src_dir = src_dir
        self.weight_map = weight_map
        self.max_open = max_open
        self._handles: dict[str, object] = {}
        self._order: list[str] = []

    def get(self, key: str) -> torch.Tensor:
        fname = self.weight_map[key]
        h = self._handles.get(fname)
        if h is None:
            if len(self._order) >= self.max_open:
                old = self._order.pop(0)
                self._handles.pop(old, None)
                _fadvise_dontneed(self.src_dir / old)
            h = safe_open(str(self.src_dir / fname), framework="pt", device="cpu")
            self._handles[fname] = h
            self._order.append(fname)
        elif self._order[-1] != fname:
            self._order.remove(fname)
            self._order.append(fname)
        return h.get_tensor(key)

    def close(self) -> None:
        for fname in list(self._order):
            self._handles.pop(fname, None)
            _fadvise_dontneed(self.src_dir / fname)
        self._order.clear()


def convert_qwen4_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    moe_mode: str = "int4_pc",
    fp8_max: float = GAUDI2_FP8_MAX,
    quantize_linears: bool = True,
    quantize_shared_expert: bool = True,
    quantize_lm_head: bool = True,
    chunk_experts: int = 32,
) -> dict[str, object]:
    t0 = time.perf_counter()
    if moe_mode not in ("int4_pc", "int4_g128", "fp4_g128"):
        raise ValueError(f"Unsupported moe_mode: {moe_mode!r}")
    if dst_dir.exists() and any(dst_dir.iterdir()):
        raise FileExistsError(f"Destination directory is not empty: {dst_dir}")

    cfg_src_path = src_dir / "config.json"
    if not cfg_src_path.is_file():
        raise FileNotFoundError(f"Source config.json not found: {cfg_src_path}")
    cfg = json.loads(cfg_src_path.read_text(encoding="utf-8"))
    if cfg.get("gaudi2_prequant"):
        raise ValueError(
            f"Source checkpoint {src_dir} is already Gaudi2 pre-quantized "
            f"(format={cfg['gaudi2_prequant'].get('format')!r}); refusing to re-convert"
        )

    index_path = src_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = src_dir / "model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    all_keys = set(weight_map.keys())
    consumed: set[str] = set()

    # Discover all MoE layers (40 language layers + mtp.layers.0) and validate upfront.
    moe_layers: dict[str, set[int]] = defaultdict(set)
    for k in all_keys:
        m = _EXPERT_RE.match(k)
        if m:
            moe_layers[m.group("prefix")].add(int(m.group("eid")))

    layer_prefixes = sorted(
        moe_layers.keys(),
        key=lambda s: (0 if s.startswith("model.") else 1, int(s.rsplit(".", 1)[1])),
    )
    for prefix in layer_prefixes:
        eids = sorted(moe_layers[prefix])
        num_e = len(eids)
        if eids != list(range(num_e)) or not (1 <= num_e <= 256):
            raise ValueError(f"Invalid or non-contiguous expert ids in {prefix}: count={num_e}")
        for e in range(num_e):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                for kind in ("weight", "weight_scale_inv"):
                    req_k = f"{prefix}.mlp.experts.{e}.{proj}.{kind}"
                    if req_k not in all_keys:
                        raise ValueError(f"Missing required MoE key: {req_k}")

    # Stage everything in a sibling temp dir and atomically move into place on success.
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = dst_dir.parent / f".{dst_dir.name}.tmp.{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=False)

    reader = _CheckpointReader(src_dir, weight_map, max_open=4)
    writer = _ShardWriter(stage_dir)

    try:
        # 1. Pack all MoE layers into W4A8 TPC tensors (62,976 -> 164 keys).
        for li, prefix in enumerate(layer_prefixes):
            num_e = len(moe_layers[prefix])
            t_l = time.perf_counter()

            # Read expert 0 first to determine shapes and validate Gaudi2 TPC constraints.
            g0 = reader.get(f"{prefix}.mlp.experts.0.gate_proj.weight")
            gs0 = reader.get(f"{prefix}.mlp.experts.0.gate_proj.weight_scale_inv")
            u0 = reader.get(f"{prefix}.mlp.experts.0.up_proj.weight")
            us0 = reader.get(f"{prefix}.mlp.experts.0.up_proj.weight_scale_inv")
            d0 = reader.get(f"{prefix}.mlp.experts.0.down_proj.weight")
            ds0 = reader.get(f"{prefix}.mlp.experts.0.down_proj.weight_scale_inv")
            inter, h = int(g0.shape[0]), int(g0.shape[1])
            if not (h % 256 == 0 and h // 4 <= 640 and inter % 128 == 0 and inter // 4 <= 384 and inter // 128 <= 32):
                raise ValueError(
                    f"Unsupported Gaudi2 TPC W4A8 dims in {prefix}: E={num_e}, inter={inter}, hidden={h}"
                )
            w13_fp8 = torch.empty((num_e, 2 * inter, h), dtype=g0.dtype)
            s13_shape = (num_e, 2 * gs0.shape[0]) + tuple(gs0.shape[1:])
            s13_fp8 = torch.empty(s13_shape, dtype=gs0.dtype)
            w2_fp8 = torch.empty((num_e, h, inter), dtype=d0.dtype)
            s2_fp8 = torch.empty((num_e, *ds0.shape), dtype=ds0.dtype)

            w13_fp8[0, :inter].copy_(g0)
            w13_fp8[0, inter:].copy_(u0)
            s13_fp8[0, :gs0.shape[0]].copy_(gs0)
            s13_fp8[0, gs0.shape[0]:].copy_(us0)
            w2_fp8[0].copy_(d0)
            s2_fp8[0].copy_(ds0)
            consumed.update((
                f"{prefix}.mlp.experts.0.gate_proj.weight",
                f"{prefix}.mlp.experts.0.gate_proj.weight_scale_inv",
                f"{prefix}.mlp.experts.0.up_proj.weight",
                f"{prefix}.mlp.experts.0.up_proj.weight_scale_inv",
                f"{prefix}.mlp.experts.0.down_proj.weight",
                f"{prefix}.mlp.experts.0.down_proj.weight_scale_inv",
            ))

            for e in range(1, num_e):
                kg = f"{prefix}.mlp.experts.{e}.gate_proj.weight"
                kgs = f"{prefix}.mlp.experts.{e}.gate_proj.weight_scale_inv"
                ku = f"{prefix}.mlp.experts.{e}.up_proj.weight"
                kus = f"{prefix}.mlp.experts.{e}.up_proj.weight_scale_inv"
                kd = f"{prefix}.mlp.experts.{e}.down_proj.weight"
                kds = f"{prefix}.mlp.experts.{e}.down_proj.weight_scale_inv"
                w13_fp8[e, :inter].copy_(reader.get(kg))
                w13_fp8[e, inter:].copy_(reader.get(ku))
                s13_fp8[e, :gs0.shape[0]].copy_(reader.get(kgs))
                s13_fp8[e, gs0.shape[0]:].copy_(reader.get(kus))
                w2_fp8[e].copy_(reader.get(kd))
                s2_fp8[e].copy_(reader.get(kds))
                consumed.update((kg, kgs, ku, kus, kd, kds))

            w13_p, s13_p = pack_w4a8_w13(w13_fp8, s13_fp8, mode=moe_mode, chunk_size=chunk_experts)
            del w13_fp8, s13_fp8
            w2_p, s2_p = pack_w4a8_w2(w2_fp8, s2_fp8, mode=moe_mode, chunk_size=chunk_experts)
            del w2_fp8, s2_fp8

            writer.add(f"{prefix}.mlp.experts.tpc_w13_packed", w13_p)
            writer.add(f"{prefix}.mlp.experts.tpc_s13_packed", s13_p)
            writer.add(f"{prefix}.mlp.experts.tpc_w2_packed", w2_p)
            writer.add(f"{prefix}.mlp.experts.tpc_s2_packed", s2_p)
            del w13_p, s13_p, w2_p, s2_p
            print(
                f"[moe {li + 1:2d}/{len(layer_prefixes)}] {prefix} -> W4A8 ({moe_mode}) in {time.perf_counter() - t_l:.2f}s",
                flush=True,
            )

        # 2. Pre-quantize fused/large BF16 linears and shared_expert to contiguous [K, N] FP8.
        #    Note: all Qwen4 language/MTP layers are MoE layers so layer_prefixes covers every layer.
        fp8_linear_count = 0
        for prefix in layer_prefixes:
            if quantize_linears:
                # GDN in_proj_qkv + in_proj_z -> in_proj_qkvz, out_proj -> out_proj
                kqkv = f"{prefix}.linear_attn.in_proj_qkv.weight"
                kz = f"{prefix}.linear_attn.in_proj_z.weight"
                if kqkv in all_keys and kz in all_keys:
                    w = torch.cat([reader.get(kqkv), reader.get(kz)], dim=0)
                    qw, sw = quantize_linear_per_channel_fp8(w, transpose=True, fp8_max=fp8_max)
                    writer.add(f"{prefix}.linear_attn.in_proj_qkvz.gaudi2_fp8_weight", qw)
                    writer.add(f"{prefix}.linear_attn.in_proj_qkvz.gaudi2_fp8_scale", sw)
                    consumed.update((kqkv, kz))
                    fp8_linear_count += 1

                kout = f"{prefix}.linear_attn.out_proj.weight"
                if kout in all_keys:
                    qw, sw = quantize_linear_per_channel_fp8(reader.get(kout), transpose=True, fp8_max=fp8_max)
                    writer.add(f"{prefix}.linear_attn.out_proj.gaudi2_fp8_weight", qw)
                    writer.add(f"{prefix}.linear_attn.out_proj.gaudi2_fp8_scale", sw)
                    consumed.add(kout)
                    fp8_linear_count += 1

                # QSA q/k/v_proj -> qkv_proj, o_proj -> o_proj
                kq = f"{prefix}.self_attn.q_proj.weight"
                kk = f"{prefix}.self_attn.k_proj.weight"
                kv = f"{prefix}.self_attn.v_proj.weight"
                if kq in all_keys and kk in all_keys and kv in all_keys:
                    w = torch.cat([reader.get(kq), reader.get(kk), reader.get(kv)], dim=0)
                    qw, sw = quantize_linear_per_channel_fp8(w, transpose=True, fp8_max=fp8_max)
                    writer.add(f"{prefix}.self_attn.qkv_proj.gaudi2_fp8_weight", qw)
                    writer.add(f"{prefix}.self_attn.qkv_proj.gaudi2_fp8_scale", sw)
                    consumed.update((kq, kk, kv))
                    fp8_linear_count += 1

                ko = f"{prefix}.self_attn.o_proj.weight"
                if ko in all_keys:
                    qw, sw = quantize_linear_per_channel_fp8(reader.get(ko), transpose=True, fp8_max=fp8_max)
                    writer.add(f"{prefix}.self_attn.o_proj.gaudi2_fp8_weight", qw)
                    writer.add(f"{prefix}.self_attn.o_proj.gaudi2_fp8_scale", sw)
                    consumed.add(ko)
                    fp8_linear_count += 1

            if quantize_shared_expert:
                ksg = f"{prefix}.mlp.shared_expert.gate_proj.weight"
                ksu = f"{prefix}.mlp.shared_expert.up_proj.weight"
                ksd = f"{prefix}.mlp.shared_expert.down_proj.weight"
                if ksg in all_keys and ksu in all_keys and ksd in all_keys:
                    w_gu = torch.cat([reader.get(ksg), reader.get(ksu)], dim=0)
                    qw, sw = quantize_linear_per_channel_fp8(w_gu, transpose=True, fp8_max=fp8_max)
                    writer.add(f"{prefix}.mlp.shared_expert.gate_up_proj.gaudi2_fp8_weight", qw)
                    writer.add(f"{prefix}.mlp.shared_expert.gate_up_proj.gaudi2_fp8_scale", sw)
                    qw2, sw2 = quantize_linear_per_channel_fp8(reader.get(ksd), transpose=True, fp8_max=fp8_max)
                    writer.add(f"{prefix}.mlp.shared_expert.down_proj.gaudi2_fp8_weight", qw2)
                    writer.add(f"{prefix}.mlp.shared_expert.down_proj.gaudi2_fp8_scale", sw2)
                    consumed.update((ksg, ksu, ksd))
                    fp8_linear_count += 2

        if quantize_linears:
            for mtp_fc in ("mtp.fc_embedding", "mtp.fc_hidden"):
                kfc = f"{mtp_fc}.weight"
                if kfc in all_keys:
                    qw, sw = quantize_linear_per_channel_fp8(reader.get(kfc), transpose=True, fp8_max=fp8_max)
                    writer.add(f"{mtp_fc}.gaudi2_fp8_weight", qw)
                    writer.add(f"{mtp_fc}.gaudi2_fp8_scale", sw)
                    consumed.add(kfc)
                    fp8_linear_count += 1

        # 3. Pre-quantize lm_head [V, H] (non-transposed, matching HPUFp8LMHeadMethod).
        if quantize_lm_head and "lm_head.weight" in all_keys:
            qw, sw = quantize_linear_per_channel_fp8(reader.get("lm_head.weight"), transpose=False, fp8_max=fp8_max)
            writer.add("lm_head.gaudi2_fp8_weight", qw)
            writer.add("lm_head.gaudi2_fp8_scale", sw)
            consumed.add("lm_head.weight")
            fp8_linear_count += 1

        print(f"[fp8] quantized {fp8_linear_count} linear/shared_expert/lm_head modules", flush=True)

        # 4. Copy all remaining tensors (grouped by source shard for sequential I/O),
        #    pre-halving PLE n-gram FP8 shards for Gaudi2 fp8_143 safety.
        #    Defer PLE weight_scale until after shards so scale is doubled iff that layer's
        #    FP8 shards were actually halved.
        halve_ple = fp8_max <= GAUDI2_FP8_MAX
        remaining_by_shard: dict[str, list[str]] = defaultdict(list)
        ple_scale_keys: list[str] = []
        for k in sorted(all_keys - consumed):
            if ".ple_embedding.ngram_embedding.weight_scale" in k:
                ple_scale_keys.append(k)
            else:
                remaining_by_shard[weight_map[k]].append(k)
        copied = 0
        ple_halved_shards = 0
        ple_halved_layers: set[str] = set()
        for shard_name in sorted(remaining_by_shard.keys()):
            for k in remaining_by_shard[shard_name]:
                t = reader.get(k)
                if (halve_ple
                        and ".ple_embedding.ngram_embedding.shard_" in k
                        and k.endswith(".weight")
                        and t.dtype == torch.float8_e4m3fn):
                    t = halve_ieee_fp8_for_gaudi2(t)
                    ple_halved_shards += 1
                    ple_halved_layers.add(k.split(".ple_embedding.")[0])
                writer.add(k, t)
                copied += 1
        for k in ple_scale_keys:
            t = reader.get(k)
            layer_key = k.split(".ple_embedding.")[0]
            if halve_ple and layer_key in ple_halved_layers:
                t = (t.float() * 2.0).to(t.dtype)
            writer.add(k, t)
            copied += 1
        print(
            f"[copy] copied {copied} remaining tensors (ple_halved_shards={ple_halved_shards})",
            flush=True,
        )

        index = writer.finalize()

        # 5. Copy non-weight files & directories (tokenizer, processor, tokenizer-compat/, etc.)
        for item in src_dir.iterdir():
            name = item.name
            if name.endswith(".safetensors") or name == "model.safetensors.index.json" or name == ".cache":
                continue
            dst_item = stage_dir / name
            if item.is_dir():
                shutil.copytree(item, dst_item, dirs_exist_ok=True)
            elif name != "config.json":
                shutil.copy2(item, dst_item)

        cfg["gaudi2_prequant"] = {
            "format": "qwen4_gaudi2_w4a8_v1",
            "moe_w4a8_mode": moe_mode,
            "fp8_max": fp8_max,
            "quantize_linears": quantize_linears,
            "quantize_shared_expert": quantize_shared_expert,
            "quantize_lm_head": quantize_lm_head,
            "ple_gaudi2_halved": halve_ple and ple_halved_shards > 0,
        }
        (stage_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        if dst_dir.exists():
            dst_dir.rmdir()  # Remove pre-existing empty target dir before atomic rename
        stage_dir.rename(dst_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    finally:
        reader.close()

    elapsed = time.perf_counter() - t0
    summary = {
        "src_keys": len(all_keys),
        "dst_keys": writer.total_keys,
        "dst_bytes_gib": round(writer.total_bytes / (1024**3), 2),
        "num_shards": len(set(index["weight_map"].values())),
        "moe_layers": len(layer_prefixes),
        "moe_mode": moe_mode,
        "elapsed_s": round(elapsed, 2),
    }
    print(f"[done] {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Gaudi2 W4A8+FP8 converter for Qwen4-35B-A3B-FP8")
    parser.add_argument("src", type=Path, help="Source Qwen4-35B-A3B-FP8 checkpoint directory")
    parser.add_argument("dst", type=Path, help="Output pre-quantized checkpoint directory")
    parser.add_argument("--moe-mode", choices=["int4_pc", "int4_g128", "fp4_g128"], default="int4_pc")
    parser.add_argument("--chunk-experts", type=int, default=32)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = default)")
    args = parser.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    convert_qwen4_checkpoint(args.src, args.dst, moe_mode=args.moe_mode, chunk_experts=args.chunk_experts)


if __name__ == "__main__":
    main()
