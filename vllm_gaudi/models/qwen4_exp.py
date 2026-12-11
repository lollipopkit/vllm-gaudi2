# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp model, adapted for Intel Gaudi (HPU).

Why this file exists
--------------------
Upstream ``vllm.models.qwen4_exp`` is hardware-isolated into ``nvidia/`` and
``amd/`` branches.  The package ``__init__`` loads the NVIDIA branch on any
non-ROCm platform, and that branch imports CUDA-only custom ops at module
scope (``torch.ops._C.persistent_topk``, flashinfer, Triton kernels), so
importing any submodule of that package crashes in the HPU ``+empty`` build.

This module is a self-contained HPU port.  It imports nothing from
``vllm.models.qwen4_exp`` and builds the network out of platform-generic vLLM
layers plus torch-eager ports of the Qwen4Exp-specific ops, mirroring the
upstream reference semantics (nvidia/ subpackage at the pinned commit):

* GDN (linear_attention) layers reuse the plugin's existing
  ``HPUGatedDeltaNetAttention`` patch (``vllm_gaudi.models.qwen3_5``), which
  already drives the HPU conv1d/GDN kernels from ``HPUAttentionMetadataV1``.
* QSA sparse full-attention layers (indexer + compressed side cache + sparse
  gather-attend over the main BF16 paged KV cache) follow
  ``nvidia/indexer_qsa.py`` / ``nvidia/qsa.py`` / ``nvidia/ops/*``.
* HyperConnection (GatedResidual) runs as eager torch ops with the same
  dtype boundaries as ``nvidia/ops/hc.py``.
* PLE (n-gram position learning) runs the upstream pure-torch n-gram id
  fallback with a device-resident FP8 n-gram table and an eager dilated
  short-conv following ``nvidia/ops/ple.py`` kernel semantics.

Known HPU bring-up limitations (intentional):

* The QSA raw-key ring / compressed-key cache and the PLE conv state and
  n-gram trailing-token history are module-allocated buffers keyed by the
  GDN compact-allocator state-slot id (stable per live request).  They are
  not scheduler-managed blocks, so prefix-cache resume does not restore
  them: run with prefix caching disabled (the default for hybrid models on
  HPU) until the side caches move to scheduler-owned blocks.
* Speculative decoding (MTP) is not wired: the checkpoint's MTP head is
  dropped at load.

Upstream references are to the vLLM pin baked into this image.
"""

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

import vllm_gaudi.envs as gaudi_envs

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import IsHybrid
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    make_layers,
    maybe_prefix,
)
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheSpec, MambaSpec

import vllm_gaudi.models.qwen3_5  # noqa: F401  (GDN class patch side-effect)
from vllm_gaudi.attention.ops.hpu_paged_attn import HPUPagedAttention
from vllm_gaudi.extension.utils import B2BMatmul, Matmul, VLLMFP8KVCache, VLLMKVCache
from vllm_gaudi.models.qwen3_5 import HPUGatedDeltaNetAttention

logger = init_logger(__name__)

# transformers parses the checkpoint's indexer-backed "full_attention" layers
# as "qwen_sparse_attention" below 5.18 and renames the same sparse type to
# "indexed_attention" from 5.18 on (remap_legacy_layer_types; empirically
# fenced 5.17.0 old-name / 5.18.0 new-name). Accept both spellings so the
# port stays bootable across both transformers generations.
ATTENTION_LAYER_TYPES = (
    "full_attention",
    "qwen_sparse_attention",
    "indexed_attention",
)

# Class-level checkpoint-name -> vLLM-name mapping for the registered
# Qwen4ExpForConditionalGeneration wrapper.  ``configure_quant_config``
# (vllm/model_executor/model_loader/utils.py) applies this to the quant
# config's ignored layers (``modules_to_not_convert``) before the model is
# constructed, so ``is_layer_skipped`` sees in-tree prefixes.  It mirrors the
# prefix rewrite upstream applies for the same composition
# (Qwen3VLForConditionalGeneration.hf_to_vllm_mapper) and the rewrite this
# port's loader performs on weight names.  Quant-config consumers use
# ``get_rename_mapper()`` so the stacked (shard) entries of the inner
# mapper are irrelevant here; weight loading stays on the port's own loader.
_QWEN4EXP_HF_TO_VLLM_MAPPER = WeightsMapper(orig_to_new_prefix={
    "model.language_model.": "language_model.model.",
    "model.visual.": "visual.",
    "lm_head.": "language_model.lm_head.",
}, )


# ---------------------------------------------------------------------------
# Forward metadata: translates HPUAttentionMetadataV1 into the per-request /
# per-token tensors needed by the QSA indexer, sparse attention and PLE.
#
# Batch layout contracts (verified against hpu_model_runner.py):
#
# * Prefill (is_prompt=True): hybrid (mamba) models run SINGLE-request
#   prefill batches on HPU ("Mamba/hybrid models require single-request
#   prefill batches").  Token rows form a padded [target_bs, target_seq]
#   grid; the active request's real rows are a prefix [0, qlen) of the grid
#   and its logical positions run [ctx0, ctx0 + qlen).  query_start_loc_p =
#   cumsum of UNPADDED query lengths (qsl_p[1] == qlen); context_lens /
#   has_initial_states_p / load_indices_tensor are per padded slot (the
#   active request in slot 0; padding slots carry 0 / False / -1);
#   padding_mask_flat masks real rows; slot_mapping is -1 on padding rows;
#   block_list is the flattened [target_bs, target_blocks] context-block
#   table (-1 padded).  token_ids / positions are -1 on padding rows.
# * Decode (is_prompt=False): compact request-major rows, one query token
#   per real request in rows [0, num_decodes).  query_start_loc = cumsum of
#   the uniform padded length, so the real row of request r is row r.
#   load_indices_tensor is [num_groups, R_padded]; its GDN-group row carries
#   the compact state slot per real request (-1 padding).  block_list /
#   block_groups / block_usage come from get_habana_paged_attn_buffers:
#   block_list lists physical block ids in request order (bucket padded),
#   block_groups names each entry's owning request (-1 padding).  A block
#   id duplicated within one request's run of entries denotes the
#   tail-partial block followed by the full re-write (occurrence scan
#   recovers order).  slot_mapping holds num_slots (the _PAD_SLOT_ID) or
#   -1 on padding rows.  seq_lens_tensor holds total sequence lengths.
# ---------------------------------------------------------------------------


class HpuQwen4ExpForwardMetadata:
    # Configured by HPUModelRunner.initialize_kv_cache so PLE reads the exact
    # Mamba/GDN KV-cache group row and distinguishes the prefix-cache pad block.
    mamba_group_idx: int = 0
    mamba_pad_block_id: int | None = None

    def __init__(self, attn_metadata: Any, num_tokens: int) -> None:
        md = attn_metadata
        self.raw_attn_metadata = md
        self.is_prompt = bool(md.is_prompt)
        self.num_tokens = num_tokens
        self.block_size = int(md.block_size)
        self.qsl = getattr(md, "query_start_loc", None)
        self.qsl_p = getattr(md, "query_start_loc_p", None)
        self.context_lens = md.context_lens_tensor
        self.has_init_p = getattr(md, "has_initial_states_p", None)
        self.seq_lens_tensor = md.seq_lens_tensor
        self.decode_total_seq_lens = getattr(md, "decode_total_seq_lens_tensor", None)
        self.qsa_dense_decode_ok = bool(getattr(md, "qsa_dense_decode_ok", False))
        self.qsa_block_table_dev = getattr(md, "qsa_block_table_dev", None)
        self.qsa_max_blocks = int(getattr(md, "qsa_max_blocks", 0) or 0)
        self.padding_mask_flat = getattr(md, "padding_mask_flat", None)
        self.slot_mapping = md.slot_mapping
        self.block_list = md.block_list
        self.block_groups = md.block_groups
        gidx = int(self.mamba_group_idx)
        load_indices = getattr(md, "load_indices_tensor", None)
        if load_indices is not None and load_indices.dim() == 2:
            load_indices = load_indices[gidx if gidx < load_indices.shape[0] else 0]
        self.state_indices = load_indices
        store_indices = getattr(md, "store_indices_tensor", None)
        if store_indices is not None and store_indices.dim() == 2:
            store_indices = store_indices[gidx if gidx < store_indices.shape[0] else 0]
        self.store_indices = store_indices if store_indices is not None else load_indices
        bcr = getattr(md, "blocks_caching_range", None)
        if bcr is not None and bcr.dim() == 2:
            bcr = bcr[gidx if gidx < bcr.shape[0] else 0]
        self.blocks_caching_range = bcr
        self.seqlens_offsets_for_blocks = getattr(md, "seqlens_offsets_for_blocks", None)
        if not self.is_prompt:
            if load_indices is not None and load_indices.numel() > 0:
                self.num_decodes = int(load_indices.numel())
            elif (self.qsa_block_table_dev is not None
                  and self.qsa_block_table_dev.dim() == 2
                  and self.qsa_block_table_dev.shape[0] > 0
                  and num_tokens >= int(self.qsa_block_table_dev.shape[0])
                  and num_tokens % int(self.qsa_block_table_dev.shape[0]) == 0):
                self.num_decodes = int(self.qsa_block_table_dev.shape[0])
            else:
                self.num_decodes = num_tokens
            self.spec_tokens = (num_tokens // self.num_decodes
                                if self.num_decodes > 0 and num_tokens >= self.num_decodes
                                and num_tokens % self.num_decodes == 0
                                else 1)
        else:
            self.num_decodes = 0
            self.spec_tokens = 1

        device = self.slot_mapping.device if self.slot_mapping is not None \
            else torch.device("hpu")
        self.device = device
        self._num_real_reqs_cached: int | None = None
        self._request_slots_cached: torch.Tensor | None = None
        self._token_mask_cached: torch.Tensor | None = None

        if self.is_prompt:
            self.num_reqs = 1
            self._num_real_reqs_cached = 1
            if self.padding_mask_flat is not None and \
                    self.padding_mask_flat.numel() == num_tokens:
                self._token_mask_cached = self.padding_mask_flat.reshape(-1).to(torch.bool)
            else:
                self._token_mask_cached = torch.ones(num_tokens, dtype=torch.bool, device=device)
            self._qlen_cached: int | None = None
            self._ctx0_cached: int | None = None
            self._has_init0_cached: bool | None = None
            self._bcr_list_cached: list[int] | None = None
            self._off_list_cached: list[int] | None = None
        else:
            # Decode path: avoid any host .item() sync during construction so
            # compiled decode graphs capture cleanly. Sparse fallback (>2k ctx)
            # resolves num_real_reqs / request_slots lazily via properties.
            self._qlen_cached = 1
            self._ctx0_cached = 0
            self._has_init0_cached = False
            self._bcr_list_cached = None
            self._off_list_cached = None

    @property
    def qlen(self) -> int:
        if self._qlen_cached is None:
            if self.qsl_p is not None and self.qsl_p.numel() >= 2:
                self._qlen_cached = int(self.qsl_p.reshape(-1)[1].item())
            else:
                self._qlen_cached = self.num_tokens
        return self._qlen_cached

    @property
    def ctx0(self) -> int:
        if self._ctx0_cached is None:
            ctx = self.context_lens.reshape(-1) if self.context_lens is not None else None
            self._ctx0_cached = int(ctx[0].item()) if ctx is not None and ctx.numel() else 0
        return self._ctx0_cached

    @property
    def has_init0(self) -> bool:
        if self._has_init0_cached is None:
            hip = self.has_init_p.reshape(-1) if self.has_init_p is not None else None
            self._has_init0_cached = bool(hip[0].item()) if hip is not None and hip.numel() else False
        return self._has_init0_cached

    @property
    def anchor_blocks_and_offsets(self) -> tuple[list[int], list[int]]:
        """Host-cached (blocks_caching_range, seqlens_offsets_for_blocks) read once per prefill step."""
        if self._bcr_list_cached is None:
            if (self.blocks_caching_range is not None and self.seqlens_offsets_for_blocks is not None
                    and self.blocks_caching_range.numel() > 0):
                self._bcr_list_cached = self.blocks_caching_range.reshape(-1).tolist()
                self._off_list_cached = self.seqlens_offsets_for_blocks.reshape(-1).tolist()
            else:
                self._bcr_list_cached = []
                self._off_list_cached = []
        assert self._off_list_cached is not None
        return self._bcr_list_cached, self._off_list_cached

    def _valid_state_mask(self, si: torch.Tensor) -> torch.Tensor:
        valid = si >= 0
        pad_id = self.mamba_pad_block_id
        if pad_id is not None:
            valid = valid & (si != pad_id)
        return valid

    @property
    def num_real_reqs(self) -> int:
        if self._num_real_reqs_cached is None:
            if self.state_indices is not None:
                si = self.state_indices.reshape(-1)
                self._num_real_reqs_cached = int(self._valid_state_mask(si).sum().item())
            else:
                self._num_real_reqs_cached = self.num_tokens
        return self._num_real_reqs_cached

    @property
    def token_mask(self) -> torch.Tensor:
        if self._token_mask_cached is None:
            if self.state_indices is not None and self.num_decodes > 0:
                si = self.state_indices.reshape(-1)
                valid_req = self._valid_state_mask(si[:self.num_decodes])
                if self.spec_tokens > 1:
                    m = valid_req.unsqueeze(1).expand(self.num_decodes, self.spec_tokens).reshape(-1)
                else:
                    m = valid_req
                if m.numel() >= self.num_tokens:
                    self._token_mask_cached = m[:self.num_tokens]
                else:
                    full = torch.zeros(self.num_tokens, dtype=torch.bool, device=self.device)
                    full[:m.numel()] = m
                    self._token_mask_cached = full
            elif self.slot_mapping is not None and self.slot_mapping.numel() >= self.num_tokens:
                self._token_mask_cached = self.slot_mapping.reshape(-1)[:self.num_tokens] >= 0
            else:
                self._token_mask_cached = torch.ones(self.num_tokens, dtype=torch.bool, device=self.device)
        return self._token_mask_cached

    def get_token_mask(self, pad_slot_start: int | None = None) -> torch.Tensor:
        """Pure-device [num_tokens] bool mask (no host sync), excluding pad slots in decode."""
        mask = self.token_mask
        if (not self.is_prompt
                and pad_slot_start is not None
                and pad_slot_start > 0
                and self.slot_mapping is not None
                and self.slot_mapping.numel() >= self.num_tokens):
            sm = self.slot_mapping.reshape(-1)[:self.num_tokens]
            mask = mask & (sm >= 0) & (sm < pad_slot_start)
        return mask

    @property
    def request_slots(self) -> torch.Tensor:
        if self._request_slots_cached is None:
            if self.is_prompt:
                if self.state_indices is not None and self.state_indices.numel():
                    si = self.state_indices.reshape(-1)
                    valid = si[self._valid_state_mask(si)]
                    self._request_slots_cached = valid.to(torch.int64) \
                        if valid.numel() else torch.zeros(1, dtype=torch.int64, device=self.device)
                else:
                    self._request_slots_cached = torch.zeros(1, dtype=torch.int64, device=self.device)
            else:
                n = self.num_real_reqs
                if self.state_indices is not None:
                    si = self.state_indices.reshape(-1)
                    self._request_slots_cached = si[self._valid_state_mask(si)].to(torch.int64)[:n]
                else:
                    self._request_slots_cached = torch.arange(n, dtype=torch.int64, device=self.device)
        return self._request_slots_cached

    def decode_safe_slots(self, num_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-shape [num_tokens] (safe_slots int32, valid_mask bool) with zero host sync.

        Padding rows (state_indices < 0) route to scratch slot ``num_slots - 1``.
        """
        pad_slot = num_slots - 1
        if self.state_indices is not None:
            si = self.state_indices.reshape(-1)[:self.num_tokens].to(torch.int32)
            valid = self._valid_state_mask(si)
            valid_i32 = valid.to(torch.int32)
            # Pure int32 arithmetic: HPU miscompiles int32 torch.where inside torch.compile.
            safe = (si * valid_i32 + pad_slot * (1 - valid_i32)).clamp(0, pad_slot)
            return safe, valid
        safe = torch.arange(self.num_tokens, dtype=torch.int32, device=self.device).clamp(0, pad_slot)
        valid = torch.ones(self.num_tokens, dtype=torch.bool, device=self.device)
        return safe, valid

    def decode_spec_slots(
        self,
        num_slots: int,
        replay_stride: int = 1,
        use_conv_rewind: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static-shape (load_safe [B], store_safe [B, T], valid [B]) for decode / spec-verify.

        Mirrors ``HPUGatedDeltaNetAttention._spec_verify``: each request owns compact
        pool rows ``base + t`` (t = 0..T-1) where ``base = store_indices[b]``, and
        reads its initial state from ``load_indices[b]``. When ReplaySSM is enabled
        (``replay_stride > 1``), GDN owns 1 compact slot ``s`` per request while PLE
        keeps ``replay_stride`` rows at ``s * replay_stride + t``. Padding requests (< 0)
        route to scratch slot ``num_slots - 1``.
        """
        pad_slot = num_slots - 1
        batch = self.num_decodes
        tokens = self.spec_tokens
        if replay_stride > 1:
            src = self.store_indices if self.store_indices is not None else self.state_indices
            if src is not None:
                base_raw = src.reshape(-1)[:batch].to(torch.int32)
                valid = base_raw >= 0
                bv_i32 = valid.to(torch.int32)
            else:
                base_raw = torch.arange(batch, dtype=torch.int32, device=self.device)
                valid = torch.ones(batch, dtype=torch.bool, device=self.device)
                bv_i32 = torch.ones(batch, dtype=torch.int32, device=self.device)
            ple_base = base_raw * replay_stride
            gdn_acc = getattr(self.raw_attn_metadata, "gdn_num_accepted", None)
            if gdn_acc is not None:
                acc_off = (gdn_acc.reshape(-1)[:batch].to(torch.int32) - 1).clamp(0, replay_stride - 1)
            else:
                acc_off = replay_stride - 1
            load_safe = ((ple_base + acc_off) * bv_i32 + pad_slot * (1 - bv_i32)).clamp(0, pad_slot)
            if tokens == 1:
                store_safe = ((ple_base + (replay_stride - 1)) * bv_i32 + pad_slot * (1 - bv_i32)).clamp(
                    0, pad_slot
                ).unsqueeze(1)
            else:
                offsets = torch.arange(tokens, device=self.device, dtype=torch.int32).unsqueeze(0)
                raw_store = ple_base.unsqueeze(1) + offsets
                bv_2d = bv_i32.unsqueeze(1)
                store_safe = (raw_store * bv_2d + pad_slot * (1 - bv_2d)).clamp(0, pad_slot)
            return load_safe, store_safe, valid
        if self.state_indices is not None:
            load_raw = self.state_indices.reshape(-1)[:batch].to(torch.int32)
            valid = self._valid_state_mask(load_raw)
            valid_i32 = valid.to(torch.int32)
            load_safe = (load_raw * valid_i32 + pad_slot * (1 - valid_i32)).clamp(0, pad_slot)
        else:
            load_safe = torch.arange(batch, dtype=torch.int32, device=self.device).clamp(0, pad_slot)
            valid = torch.ones(batch, dtype=torch.bool, device=self.device)
        if self.store_indices is not None:
            base_raw = self.store_indices.reshape(-1)[:batch].to(torch.int32)
            base_valid = self._valid_state_mask(base_raw)
            bv_i32 = base_valid.to(torch.int32).unsqueeze(1)
            if use_conv_rewind:
                store_safe = (base_raw.unsqueeze(1) * bv_i32 + pad_slot * (1 - bv_i32)).clamp(0, pad_slot).expand(
                    batch, tokens
                )
            else:
                offsets = torch.arange(tokens, device=self.device, dtype=torch.int32).unsqueeze(0)
                raw_store = base_raw.unsqueeze(1) + offsets
                store_safe = (raw_store * bv_i32 + pad_slot * (1 - bv_i32)).clamp(0, pad_slot)
            valid = valid & base_valid
        else:
            store_safe = load_safe.unsqueeze(1).expand(batch, tokens)
        return load_safe, store_safe, valid

    # -- helpers ---------------------------------------------------------------

    def logical_positions(self, positions_1d: torch.Tensor | None = None) -> torch.Tensor:
        """[num_tokens] int64 logical positions (absolute, pre-chunk-inclusive), zero host sync in decode."""
        device = self.device
        num_tokens = self.num_tokens
        if self.is_prompt:
            return torch.arange(num_tokens, device=device, dtype=torch.int64) + self.ctx0
        src = self.decode_total_seq_lens if self.decode_total_seq_lens is not None else self.seq_lens_tensor
        sl = src.reshape(-1) if src is not None and src.numel() else None
        if sl is None:
            if positions_1d is not None and positions_1d.numel() >= num_tokens:
                return positions_1d.reshape(-1)[:num_tokens].to(torch.int64).clamp_min(0)
            return torch.zeros(num_tokens, dtype=torch.int64, device=device)
        if self.spec_tokens > 1:
            if sl.numel() >= num_tokens:
                return (sl[:num_tokens].to(torch.int64) - 1).clamp_min(0)
            if sl.numel() >= self.num_decodes and self.num_decodes > 0:
                sl_b = sl[:self.num_decodes].to(torch.int64)
                t_off = torch.arange(self.spec_tokens, device=device, dtype=torch.int64).unsqueeze(0)
                return (sl_b.unsqueeze(1) - self.spec_tokens + t_off).clamp_min(0).reshape(-1)[:num_tokens]
        if sl.numel() >= num_tokens:
            return (sl[:num_tokens].to(torch.int64) - 1).clamp_min(0)
        pos = torch.zeros(num_tokens, dtype=torch.int64, device=device)
        n = min(int(sl.numel()), num_tokens)
        pos[:n] = (sl[:n].to(torch.int64) - 1).clamp_min(0)
        return pos

    def seq_lens_per_request(self, positions_1d: torch.Tensor | None = None) -> torch.Tensor:
        """[num_reqs] int64 total (context + query) sequence lengths, zero host sync in decode."""
        device = self.device
        if self.is_prompt:
            return torch.tensor([self.ctx0 + self.qlen], dtype=torch.int64, device=device)
        src = self.decode_total_seq_lens if self.decode_total_seq_lens is not None else self.seq_lens_tensor
        if src is not None and src.numel() > 0:
            sl = src.reshape(-1)
            if self.spec_tokens > 1 and sl.numel() >= self.num_tokens and self.num_decodes > 0:
                return sl[:self.num_tokens].view(self.num_decodes, self.spec_tokens)[:, -1].to(torch.int64).clamp_min(0)
            if sl.numel() >= self.num_decodes and self.num_decodes > 0:
                return sl[:self.num_decodes].to(torch.int64).clamp_min(0)
            out = torch.ones((max(self.num_decodes, 1), ), dtype=torch.int64, device=device)
            n = min(int(sl.numel()), out.numel())
            out[:n] = sl[:n].to(torch.int64).clamp_min(0)
            return out
        if positions_1d is not None and positions_1d.numel() >= self.num_tokens and self.num_decodes > 0:
            lp = positions_1d.reshape(-1)[:self.num_tokens].to(torch.int64).clamp_min(0)
            if self.spec_tokens > 1 and self.num_decodes * self.spec_tokens == self.num_tokens:
                return lp.view(self.num_decodes, self.spec_tokens)[:, -1] + 1
            return lp[:self.num_decodes] + 1
        return torch.ones((max(self.num_decodes, 1), ), dtype=torch.int64, device=device)


def _get_hpu_metadata(num_tokens: int) -> HpuQwen4ExpForwardMetadata | None:
    forward_context = get_forward_context()
    attn_metadata = getattr(forward_context, "attn_metadata", None)
    if attn_metadata is None:
        return None
    if isinstance(attn_metadata, list):
        attn_metadata = attn_metadata[0] if attn_metadata else None
    if attn_metadata is None or not hasattr(attn_metadata, "is_prompt"):
        return None
    return HpuQwen4ExpForwardMetadata(attn_metadata, num_tokens)


# ---------------------------------------------------------------------------
# HyperConnection (GatedResidual) — eager torch port of upstream ops/hc.py
# ---------------------------------------------------------------------------


class HpuGroupedGemmaRMSNorm(nn.Module):
    """Grouped Gemma-style RMSNorm over HC streams (upstream
    ``common/hyperconnection.py`` GroupedGemmaRMSNorm, hc_per_branch_norm).
    Kept as a MODULE so the checkpoint's ``hc_norm.weight`` nests naturally
    under ``hc_norm`` (a bare Parameter fails AutoWeightsLoader with
    "Attempted to load nested weight ... into a single parameter").
    """

    def __init__(self, hidden_size: int, eps: float, hc_count: int) -> None:
        super().__init__()
        self.variance_epsilon = eps
        self.hc_count = hc_count
        self.group_size = hidden_size
        self.weight = nn.Parameter(torch.zeros(hc_count * hidden_size, dtype=torch.bfloat16))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        grouped = hidden_states.float().unflatten(-1, (self.hc_count, self.group_size))
        variance = grouped.square().mean(-1, keepdim=True)
        normalized = grouped * torch.rsqrt(variance + self.variance_epsilon)
        normalized = normalized * (1.0 + self.weight.float().view(self.hc_count, -1))
        return normalized.flatten(-2).to(input_dtype)


class HpuGatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    Mirrors upstream ``nvidia/hyperconnection.py`` (hc_per_branch_norm=True:
    each H-sized stream normalized independently, one affine element per
    HC*H position).  Checkpoint shapes:

    * use_combine=True:  input_mix_weight_down [lora, hyper_hidden] and
      block_inject_weight [hc_count, hyper_hidden] remapped into the merged
      ``input_mix_weight_down_block_inject`` column-parallel linear
      (TP-replicated) with shards [down, inject].
    * use_combine=False: input_mix_weight_down [lora, hyper_hidden]
      (replicated) for the final mixer.
    * input_mix_weight_up [hyper_hidden, lora] (replicated).
    * hc_norm [hyper_hidden] (grouped GemmaRMSNorm affine).
    """

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        hc_lowrank: int,
        rms_norm_eps: float,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.hyper_hidden_size = hc_count * hidden_size
        self.lora_rank = hc_lowrank
        self.use_combine = use_combine
        self.eps = rms_norm_eps
        self.hc_norm = HpuGroupedGemmaRMSNorm(hidden_size, rms_norm_eps, hc_count)
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [hc_lowrank, hc_count],
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                hc_lowrank,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
            )
        self.input_mix_weight_up = ReplicatedLinear(
            hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
        )
        from vllm_gaudi.ops.hpu_gaudi2_fp8_tpc import has_qwen4_hc_gate_mix_f8, has_qwen4_hc_tpc
        tpc_hc_ok = (
            os.environ.get("VLLM_HPU_QWEN4_TPC_HC", "1") != "0"
            and self.hidden_size % 64 == 0
            and self.hidden_size <= 4096
            and self.hc_count <= 64
        )
        self._use_tpc_hc = tpc_hc_ok and has_qwen4_hc_tpc()
        self._use_tpc_hc_f8 = tpc_hc_ok and has_qwen4_hc_gate_mix_f8()
        if self._use_tpc_hc_f8:
            import vllm_gaudi.extension.ops as hpu_ops
            self._fp8_max: float = float(hpu_ops.FP8_MAX)
        else:
            self._fp8_max = 240.0

    # -- HC ops (same rounding boundaries as the Triton kernels) -------------

    def _grouped_norm(self, x: torch.Tensor) -> torch.Tensor:
        return self.hc_norm(x)

    @staticmethod
    def _hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
        return torch.nn.functional.silu(x.float() / hc_count).to(x.dtype)

    @staticmethod
    def _hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
        hc_dim = x.shape[-1] // hc_count
        xs = x.float().unflatten(-1, (hc_count, hc_dim))
        gs = torch.sigmoid(gate.float().unflatten(-1, (hc_count, hc_dim)))
        mixed = (gs * xs).sum(1) / hc_count
        return mixed.to(x.dtype)

    @staticmethod
    def _injection_weight(injection: torch.Tensor, hc_count: int) -> torch.Tensor:
        # hc_combine: 2*sigmoid(injection / hc_count), broadcast over rows.
        return 2.0 * torch.sigmoid(injection.float() / hc_count)

    def _mix_gate(self, xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_combine:
            merged, _ = self.input_mix_weight_down_block_inject(xn)
            lora, injection = merged.split([self.lora_rank, self.hc_count], dim=-1)
        else:
            lora, _ = self.input_mix_weight_down(xn)
            injection = None
        lora = self._hc_silu(lora, self.hc_count)
        gate, _ = self.input_mix_weight_up(lora)
        return gate, injection

    def _mix(self, xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        gate, injection = self._mix_gate(xn)
        if (self._use_tpc_hc and xn.ndim == 2 and xn.shape[0] > 0
                and xn.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16
                and xn.device.type == "hpu"):
            block_input = torch.ops.custom_op.qwen4_hc_gate_mix(
                xn.contiguous(), gate.contiguous(), self.hc_count
            )
        else:
            block_input = self._hc_gate_mix(xn, gate, self.hc_count)
        return block_input, injection

    def _mix_f8(
        self,
        xn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        gate, injection = self._mix_gate(xn)
        if (self._use_tpc_hc_f8 and xn.ndim == 2 and xn.shape[0] > 0
                and xn.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16
                and xn.device.type == "hpu"):
            out_f8, out_sc, block_input = torch.ops.custom_op.qwen4_hc_gate_mix_f8(
                xn.contiguous(), gate.contiguous(), self.hc_count, self._fp8_max
            )
            return block_input, injection, out_f8, out_sc
        if (self._use_tpc_hc and xn.ndim == 2 and xn.shape[0] > 0
                and xn.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16
                and xn.device.type == "hpu"):
            block_input = torch.ops.custom_op.qwen4_hc_gate_mix(
                xn.contiguous(), gate.contiguous(), self.hc_count
            )
        else:
            block_input = self._hc_gate_mix(xn, gate, self.hc_count)
        return block_input, injection, None, None

    def mix(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = self._grouped_norm(hidden_states)
        block_input, injection = self._mix(xn)
        return hidden_states, block_input, injection

    def mix_f8(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        xn = self._grouped_norm(hidden_states)
        block_input, injection, out_f8, out_sc = self._mix_f8(xn)
        return hidden_states, block_input, injection, out_f8, out_sc

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        # Upstream hc_combine (common/hyperconnection.py GatedResidual):
        # residual [T, HC, H] + block_output [T, 1, H] * inj [T, HC, 1].
        residual = hidden_states.float().unflatten(-1, (self.hc_count, self.hidden_size))
        if injection is not None:
            inj = self._injection_weight(injection, self.hc_count)
            combined = residual + block_output.float().unsqueeze(-2) * inj.unsqueeze(-1)
        else:
            combined = residual + block_output.float().unsqueeze(-2)
        return combined.flatten(-2).to(hidden_states.dtype)

    def _combine_norm(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (self._use_tpc_hc and hidden_states.ndim == 2 and hidden_states.shape[0] > 0
                and hidden_states.dtype == torch.bfloat16
                and prev_block_output.dtype == torch.bfloat16
                and self.hc_norm.weight.dtype == torch.bfloat16
                and (prev_injection is None or prev_injection.dtype == torch.bfloat16)
                and hidden_states.device.type == "hpu"):
            has_inj = 1 if prev_injection is not None else 0
            inj_t = (
                prev_injection.contiguous()
                if prev_injection is not None
                else hidden_states.new_empty((hidden_states.shape[0], self.hc_count))
            )
            return torch.ops.custom_op.qwen4_hc_combine_norm(
                hidden_states.contiguous(),
                prev_block_output.contiguous(),
                inj_t,
                self.hc_norm.weight.contiguous(),
                float(self.hc_norm.variance_epsilon),
                self.hc_count,
                has_inj,
            )
        combined = self.combine(hidden_states, prev_block_output, prev_injection)
        xn = self._grouped_norm(combined)
        return combined, xn

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        combined, xn = self._combine_norm(hidden_states, prev_block_output, prev_injection)
        block_input, injection = self._mix(xn)
        return combined, block_input, injection

    def combine_and_mix_f8(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        combined, xn = self._combine_norm(hidden_states, prev_block_output, prev_injection)
        block_input, injection, out_f8, out_sc = self._mix_f8(xn)
        return combined, block_input, injection, out_f8, out_sc


# ---------------------------------------------------------------------------
# QSA rope helper (partial NeoX-style rotary on [tokens, heads, head_dim])
# ---------------------------------------------------------------------------


def hpu_qsa_positions_1d(positions: torch.Tensor, num_tokens: int | None = None) -> torch.Tensor:
    """Reduce the runner's positions tensor to exact 1-D per-token ids.

    Accepts the layouts the pinned HPU runner delivers: plain ``[tokens]``
    ids, or M-RoPE rows ``[1|3, tokens]`` (prefill fills a ``(3, total_len)``
    tensor via ``_align_and_pad_mrope_positions``; decode stacks three row
    lists).  Language-only serving always produces M-RoPE with position
    delta 0, so the three axes are identical and axis 0 is the exact 1-D
    position — the same text-only equivalence upstream's fused pre-indexer
    path relies on.  Mirrors ``canonical_qsa_rope_positions`` from
    ``qwen4_exp/common/qsa_cache.py`` for the accepted shapes.
    """
    idx_dtype = torch.int32 if positions.device.type == "hpu" else torch.int64
    positions = positions.to(idx_dtype)
    if positions.ndim == 1:
        return positions
    if positions.ndim == 3 and positions.shape[0] in (1, 3) and (
        num_tokens is None or positions.shape[1] * positions.shape[2] == num_tokens
    ):
        return positions[0].reshape(-1)
    if positions.ndim == 2:
        if num_tokens is not None:
            if positions.shape[0] in (1, 3) and positions.shape[1] == num_tokens:
                return positions[0]
            if positions.shape[0] == num_tokens and positions.shape[1] == 1:
                return positions.squeeze(1)
            if positions.numel() == num_tokens:
                return positions.reshape(num_tokens)
        else:
            if positions.shape[0] in (1, 3):
                return positions[0]
            if positions.shape[1] == 1:
                return positions.squeeze(1)
    raise ValueError(f"QSA RoPE positions must be [tokens], [1|3, tokens], or [tokens, 1], got {tuple(positions.shape)}")


def hpu_apply_qsa_rope(
    rotary_emb: nn.Module,
    positions_1d: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply partial rotary (rotary_dim = head_dim * partial_rotary_factor).

    ``tensor`` is [tokens, heads, head_dim]; the cos/sin cache is indexed
    per token and broadcast across heads (upstream applies rope per head
    batch the same way).
    """
    num_tokens, num_heads, head_dim = tensor.shape
    rotary_dim = int(rotary_emb.rotary_dim)
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    cos_sin = cache[positions_1d.to(torch.long)]  # [tokens, rotary_dim]
    cos, sin = cos_sin.chunk(2, dim=-1)
    cos = cos.unsqueeze(1)  # [tokens, 1, rotary_dim // 2]
    sin = sin.unsqueeze(1)
    rot = tensor[..., :rotary_dim]
    cos2, sin2 = torch.chunk(rot, 2, dim=-1)  # [tokens, heads, rotary_dim // 2]
    rotated = torch.cat((cos2 * cos - sin2 * sin, cos2 * sin + sin2 * cos), dim=-1)
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


# ---------------------------------------------------------------------------
# QSA indexer (torch-eager port of nvidia/indexer_qsa.py + ops/qsa_indexer.py)
# ---------------------------------------------------------------------------

_QSA_PROMPT_PAD_COL_I32 = 0x3FFFFFFF
_COMPILED_QSA_PROMPT_TOPK_FIRST: dict[tuple[int, int, int, int], Any] = {}
_COMPILED_QSA_PROMPT_TOPK_MERGE: dict[tuple[int, int, int, int], Any] = {}
_COMPILED_QSA_SPARSE_ATTEND_CHUNKS: dict[tuple[int, int, int, int, int, bool], Any] = {}


def _qsa_prompt_score_topk_first_impl(
    table: torch.Tensor,
    phys_grp_tile: torch.Tensor,
    q_tile_bf16: torch.Tensor,
    vis_tile_i32: torch.Tensor,
    col_tile_i32: torch.Tensor,
    q_tile: int,
    v_tile: int,
    nh: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys = table.index_select(0, phys_grp_tile)  # [v_tile, hd] BF16
    scores = torch.matmul(q_tile_bf16, keys.transpose(0, 1)).float().view(q_tile, nh, v_tile)
    scores = torch.relu(scores).sum(dim=1)  # [q_tile, v_tile] FP32
    scores = scores.masked_fill(col_tile_i32.unsqueeze(0) >= vis_tile_i32.unsqueeze(1), float("-inf"))
    top = torch.topk(scores, k=k, dim=1)
    return top.values, top.indices.to(torch.int32)


def _qsa_prompt_score_topk_merge_impl(
    table: torch.Tensor,
    phys_grp_tile: torch.Tensor,
    q_tile_bf16: torch.Tensor,
    vis_tile_i32: torch.Tensor,
    col_tile_i32: torch.Tensor,
    best_val: torch.Tensor,
    best_idx_i32: torch.Tensor,
    q_tile: int,
    v_tile: int,
    nh: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys = table.index_select(0, phys_grp_tile)  # [v_tile, hd] BF16
    scores = torch.matmul(q_tile_bf16, keys.transpose(0, 1)).float().view(q_tile, nh, v_tile)
    scores = torch.relu(scores).sum(dim=1)  # [q_tile, v_tile] FP32
    scores = scores.masked_fill(col_tile_i32.unsqueeze(0) >= vis_tile_i32.unsqueeze(1), float("-inf"))
    merged_val = torch.cat((best_val, scores), dim=1)
    merged_idx = torch.cat((best_idx_i32, col_tile_i32.unsqueeze(0).expand(q_tile, v_tile)), dim=1)
    top = torch.topk(merged_val, k=k, dim=1)
    merged_w = k + v_tile
    row_base = torch.arange(q_tile, device=scores.device, dtype=torch.int32).unsqueeze(1) * merged_w
    flat_top = (row_base + top.indices.to(torch.int32)).reshape(-1).to(torch.int64)
    new_idx = merged_idx.reshape(-1).index_select(0, flat_top).view(q_tile, k)
    return top.values, new_idx


def _get_compiled_qsa_prompt_topk_first(q_tile: int, v_tile: int, nh: int, k: int) -> Any:
    key = (q_tile, v_tile, nh, k)
    fn = _COMPILED_QSA_PROMPT_TOPK_FIRST.get(key)
    if fn is None:
        def _tile_first(
            table: torch.Tensor,
            phys_grp_tile: torch.Tensor,
            q_tile_bf16: torch.Tensor,
            vis_tile_i32: torch.Tensor,
            col_tile_i32: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _qsa_prompt_score_topk_first_impl(
                table, phys_grp_tile, q_tile_bf16, vis_tile_i32, col_tile_i32, q_tile, v_tile, nh, k
            )

        fn = torch.compile(_tile_first, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_PROMPT_TOPK_FIRST[key] = fn
    return fn


def _get_compiled_qsa_prompt_topk_merge(q_tile: int, v_tile: int, nh: int, k: int) -> Any:
    key = (q_tile, v_tile, nh, k)
    fn = _COMPILED_QSA_PROMPT_TOPK_MERGE.get(key)
    if fn is None:
        def _tile_merge(
            table: torch.Tensor,
            phys_grp_tile: torch.Tensor,
            q_tile_bf16: torch.Tensor,
            vis_tile_i32: torch.Tensor,
            col_tile_i32: torch.Tensor,
            best_val: torch.Tensor,
            best_idx_i32: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _qsa_prompt_score_topk_merge_impl(
                table, phys_grp_tile, q_tile_bf16, vis_tile_i32, col_tile_i32,
                best_val, best_idx_i32, q_tile, v_tile, nh, k,
            )

        fn = torch.compile(_tile_merge, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_PROMPT_TOPK_MERGE[key] = fn
    return fn


def _qsa_sparse_attend_chunk_impl(
    q_s: torch.Tensor,
    gate_s: torch.Tensor,
    slab_k: torch.Tensor,
    slab_v: torch.Tensor,
    gather_s: torch.Tensor,
    is_token_s: torch.Tensor,
    num_kv_heads: int,
    sel_width: int,
    scale: float,
    use_hpu_fp8_cast: bool,
) -> torch.Tensor:
    ct, num_heads, head_dim = q_s.shape
    num_queries_per_kv = num_heads // num_kv_heads
    g_flat = gather_s.reshape(-1).to(torch.int64)
    keys_raw = slab_k.index_select(0, g_flat).view(ct, sel_width, num_kv_heads, head_dim)
    vals_raw = slab_v.index_select(0, g_flat).view(ct, sel_width, num_kv_heads, head_dim)
    if use_hpu_fp8_cast:
        keys_bf16 = torch.ops.hpu.cast_from_fp8(keys_raw, 1.0, torch.bfloat16)
        vals_bf16 = torch.ops.hpu.cast_from_fp8(vals_raw, 1.0, torch.bfloat16)
    else:
        keys_bf16 = keys_raw.to(q_s.dtype)
        vals_bf16 = vals_raw.to(q_s.dtype)
    bg = ct * num_kv_heads
    q_b = q_s.to(keys_bf16.dtype).view(
        ct, num_kv_heads, num_queries_per_kv, head_dim
    ).reshape(bg, num_queries_per_kv, head_dim)
    k_b = keys_bf16.transpose(1, 2).reshape(bg, sel_width, head_dim)
    v_b = vals_bf16.transpose(1, 2).reshape(bg, sel_width, head_dim)
    att = torch.bmm(q_b, k_b.transpose(1, 2)).float().view(
        ct, num_kv_heads, num_queries_per_kv, sel_width
    ) * scale
    att = att.masked_fill(~is_token_s[:, None, None, :], float("-inf"))
    probs = torch.softmax(att, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    probs_b = probs.to(vals_bf16.dtype).reshape(bg, num_queries_per_kv, sel_width)
    acc_b = torch.bmm(probs_b, v_b)
    # Epilogue: BF16-round the normalized output before the FP32 gate.
    # Keep multiply in [bg, num_queries_per_kv, head_dim] before reshaping to
    # [ct, num_heads, head_dim] to avoid hpu_backend MulMeta view-folding mismatch.
    gate_b = torch.sigmoid(gate_s.reshape(bg, num_queries_per_kv, head_dim).float())
    return (acc_b.float() * gate_b).to(q_s.dtype).reshape(ct, num_heads, head_dim)


def _get_compiled_qsa_sparse_attend_chunk(
    ct: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    sel_width: int,
    scale: float,
    use_hpu_fp8_cast: bool,
) -> Any:
    key = (ct, num_heads, num_kv_heads, head_dim, sel_width, use_hpu_fp8_cast)
    fn = _COMPILED_QSA_SPARSE_ATTEND_CHUNKS.get(key)
    if fn is None:
        def _attend_fixed(
            q_s: torch.Tensor,
            gate_s: torch.Tensor,
            slab_k: torch.Tensor,
            slab_v: torch.Tensor,
            gather_s: torch.Tensor,
            is_token_s: torch.Tensor,
        ) -> torch.Tensor:
            return _qsa_sparse_attend_chunk_impl(
                q_s, gate_s, slab_k, slab_v, gather_s, is_token_s,
                num_kv_heads, sel_width, scale, use_hpu_fp8_cast,
            )

        fn = torch.compile(_attend_fixed, backend="hpu_backend", dynamic=False)
        _COMPILED_QSA_SPARSE_ATTEND_CHUNKS[key] = fn
    return fn


class HpuQSAIndexer(nn.Module):
    """Projection + norm + rope + paged side-cache maintenance + top-k selection.

    Side caches are paged 1:1 with the physical 128-token KV blocks and
    allocated lazily inside ``bind_kv_cache``:

    * ``compressed_cache`` [total_blocks, groups_per_block, head_dim]  (BF16)
    * ``raw_key_ring``     [total_blocks, 2 * compress_ratio, head_dim] (BF16)

    Because ``attn_block_size`` (128) is divisible by both ``compress_ratio`` (4)
    and ``ring_cap`` (8), every 4-token compress group lives inside a single
    physical KV block at ``phys_group = phys_slot // 4``, and modulo-8 ring
    indexing guarantees speculative verify batches (T <= 5) never overwrite the
    3 history tokens of an earlier rejected token.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Any,
        rotary_emb: nn.Module,
        num_slots: int = 0,
        max_rows_per_req: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        assert self.index_kv_heads >= 1
        assert self.token_topk % self.compress_ratio == 0
        self.block_topk = self.token_topk // self.compress_ratio
        self.output_width = self.token_topk + self.compress_ratio - 1
        self.packed_output_width = self.output_width + 1
        self.rotary_emb = rotary_emb

        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=None,  # checkpoint keeps the indexer in BF16
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(self.index_head_dim, eps=float(config.rms_norm_eps))
        self.k_layernorm = GemmaRMSNorm(self.index_head_dim, eps=float(config.rms_norm_eps))

        self.num_slots = num_slots
        self.max_rows_per_req = max_rows_per_req
        self.attn_block_size = 128
        self.groups_per_block = self.attn_block_size // self.compress_ratio
        self.ring_cap = 2 * self.compress_ratio
        self.total_blocks = 0
        self.pad_block_id = 0
        self.pad_slot_start = 0
        self.register_buffer(
            "raw_key_ring",
            torch.empty(0, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "compressed_cache",
            torch.empty(0, dtype=torch.bfloat16),
            persistent=False,
        )
        # Visible groups per merged-top-k iteration: bounds the gather working set.
        self._topk_chunk = 4096
        self._compile_sparse_qsa: bool = (
            os.environ.get("VLLM_HPU_QWEN4_COMPILE_SPARSE_QSA", "1") != "0"
        )
        logger.info(
            "HpuQSAIndexer %s: paged side-cache (deferred to bind_kv_cache) "
            "head_dim=%d compress_ratio=%d block_topk=%d",
            prefix,
            self.index_head_dim,
            self.compress_ratio,
            self.block_topk,
        )

    def allocate_paged_cache(
        self,
        total_blocks: int,
        attn_block_size: int,
        device: torch.device,
    ) -> None:
        groups_per_block = attn_block_size // self.compress_ratio
        ring_cap = 2 * self.compress_ratio
        cc_shape = (total_blocks, groups_per_block, self.index_head_dim)
        ring_shape = (total_blocks, ring_cap, self.index_head_dim)
        self.attn_block_size = attn_block_size
        self.groups_per_block = groups_per_block
        self.ring_cap = ring_cap
        self.total_blocks = total_blocks
        self.pad_block_id = total_blocks - 1
        self.pad_slot_start = self.pad_block_id * attn_block_size
        if (self.compressed_cache.shape == cc_shape
                and self.raw_key_ring.shape == ring_shape
                and self.compressed_cache.device == device):
            return
        # Release any prior buffers (e.g. 1-block profiling dummy) before allocating.
        self.compressed_cache = torch.empty(0, dtype=torch.bfloat16)
        self.raw_key_ring = torch.empty(0, dtype=torch.bfloat16)
        self.compressed_cache = torch.zeros(cc_shape, dtype=torch.bfloat16, device=device)
        self.raw_key_ring = torch.zeros(ring_shape, dtype=torch.bfloat16, device=device)

    # -- helpers ---------------------------------------------------------------

    def _pool_and_store(
        self,
        raw_keys: torch.Tensor,
        positions_1d: torch.Tensor,
        md: HpuQwen4ExpForwardMetadata,
        logical_positions: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> None:
        """Compress raw keys into paged ring + paged compressed cache (masked rows only)."""
        if self.total_blocks <= 0 or md.slot_mapping is None or md.slot_mapping.numel() == 0:
            return
        device = raw_keys.device
        num_tokens = raw_keys.shape[0]
        cr = self.compress_ratio
        attn_block_size = self.attn_block_size
        ring_cap = self.ring_cap
        total_blocks = self.total_blocks
        groups_per_block = self.groups_per_block
        total_groups = total_blocks * groups_per_block
        total_kv_slots = total_blocks * attn_block_size
        pad_block = self.pad_block_id
        pad_slot_start = self.pad_slot_start

        slots_raw = md.slot_mapping.reshape(-1)[:num_tokens].to(torch.int32)
        if total_blocks > 1:
            valid_slot = (slots_raw >= 0) & (slots_raw < pad_slot_start)
        else:
            valid_slot = (slots_raw >= 0) & (slots_raw < total_kv_slots)
        valid_tok = token_mask & valid_slot
        valid_i32 = valid_tok.to(torch.int32)
        safe_slot = valid_i32 * slots_raw.clamp(0, total_kv_slots - 1) + (1 - valid_i32) * pad_slot_start
        phys_block = torch.div(safe_slot, attn_block_size, rounding_mode="floor").clamp(0, total_blocks - 1)
        phys_group = torch.div(safe_slot, cr, rounding_mode="floor").clamp(0, total_groups - 1)

        ring_flat = self.raw_key_ring.view(-1, self.index_head_dim)
        cc_flat = self.compressed_cache.view(-1, self.index_head_dim)

        # In-chunk members are those with logical position >= the chunk's
        # first position (prefill: ctx0; decode T==1: the token's own position;
        # spec decode T>1: the request's first verify token lp - (row % T)).
        # Prior members of a completed group live in the SAME physical KV block
        # at ring index (member_lp % ring_cap).
        row = torch.arange(num_tokens, device=device, dtype=torch.int64)
        if md.is_prompt:
            chunk_start = torch.full_like(logical_positions, md.ctx0)
        elif md.spec_tokens > 1:
            chunk_start = logical_positions - (row % md.spec_tokens)
        else:
            chunk_start = logical_positions

        member_offsets = torch.arange(cr - 1, -1, -1, device=device, dtype=torch.int64)
        member_lp = logical_positions.unsqueeze(1) - member_offsets.unsqueeze(0)
        in_chunk = member_lp >= chunk_start.unsqueeze(1)
        member_row = (row.unsqueeze(1) - member_offsets.unsqueeze(0)).clamp(0, num_tokens - 1)
        ring_index = member_lp.clamp_min(0) % ring_cap
        ring_gather_idx = (
            phys_block.to(torch.int64).unsqueeze(1) * ring_cap + ring_index
        ).clamp(0, total_blocks * ring_cap - 1)
        ring_gather = ring_flat.index_select(0, ring_gather_idx.reshape(-1)).view(
            num_tokens, cr, self.index_head_dim
        )
        member_k = torch.where(
            in_chunk.unsqueeze(-1),
            raw_keys[member_row, 0],
            ring_gather.to(raw_keys.dtype),
        )  # [T, cr, hd]
        pooled = member_k.mean(dim=1)  # [T, hd]
        pooled = self.k_layernorm(pooled)
        if self.index_kv_heads > 1:
            pooled = pooled.unsqueeze(1).expand(-1, self.index_kv_heads, -1)
        else:
            pooled = pooled.unsqueeze(1)
        first_positions = (
            positions_1d[:num_tokens].to(torch.int64) - torch.remainder(logical_positions, cr)
        ).clamp_min(0)
        pooled = hpu_apply_qsa_rope(self.rotary_emb, first_positions, pooled)

        # Ring store: raw key of each real token at (phys_block, phys_slot % ring_cap).
        # For prefill chunks longer than ring_cap, keep only the chunk's last
        # ring_cap real rows so every ring entry is written at most once.
        ring_rem = safe_slot % ring_cap
        ring_flat_idx = (phys_block * ring_cap + ring_rem).clamp(0, total_blocks * ring_cap - 1)
        pad_ring_idx = pad_block * ring_cap
        if md.is_prompt:
            q_end = min(md.qlen, num_tokens)
            q_start = max(0, q_end - ring_cap)
            if q_end > q_start:
                tail_valid = valid_tok[q_start:q_end]
                if total_blocks > 1:
                    tv_i32 = tail_valid.to(torch.int32)
                    tail_idx = tv_i32 * ring_flat_idx[q_start:q_end] + (1 - tv_i32) * pad_ring_idx
                    ring_flat.index_copy_(0, tail_idx.to(torch.int64), raw_keys[q_start:q_end, 0].to(ring_flat.dtype))
                else:
                    rows = tail_valid.nonzero(as_tuple=False).reshape(-1)
                    if rows.numel():
                        ring_flat.index_copy_(
                            0,
                            ring_flat_idx[q_start:q_end][rows].to(torch.int64),
                            raw_keys[q_start:q_end, 0][rows].to(ring_flat.dtype),
                        )
        elif total_blocks > 1:
            if md.spec_tokens > ring_cap:
                ring_ok = valid_tok & ((row % md.spec_tokens) >= (md.spec_tokens - ring_cap))
                ro_i32 = ring_ok.to(torch.int32)
                safe_ring_idx = ro_i32 * ring_flat_idx + (1 - ro_i32) * pad_ring_idx
            else:
                safe_ring_idx = ring_flat_idx
            ring_flat.index_copy_(0, safe_ring_idx.to(torch.int64), raw_keys[:, 0].to(ring_flat.dtype))
        else:
            ring_ok = valid_tok
            if md.spec_tokens > ring_cap:
                ring_ok = ring_ok & ((row % md.spec_tokens) >= (md.spec_tokens - ring_cap))
            rows = ring_ok.nonzero(as_tuple=False).reshape(-1)
            if rows.numel():
                ring_flat.index_copy_(0, ring_flat_idx[rows].to(torch.int64), raw_keys[rows, 0].to(ring_flat.dtype))

        # Compressed store: only the unique last token ((lp + 1) % cr == 0) of
        # each group commits to phys_group; all other rows route to the scratch
        # pad block's group 0 (zero .nonzero() / D2H sync and zero index races).
        store_ok = valid_tok & ((logical_positions + 1) % cr == 0)
        pooled_2d = pooled.reshape(-1, self.index_head_dim).to(cc_flat.dtype)
        if total_blocks > 1:
            store_ok_i32 = store_ok.to(torch.int32)
            pad_group = pad_block * groups_per_block
            safe_cc_idx = (store_ok_i32 * phys_group + (1 - store_ok_i32) * pad_group).clamp(0, total_groups - 1)
            cc_flat.index_copy_(0, safe_cc_idx.to(torch.int64), pooled_2d)
        else:
            rows = store_ok.nonzero(as_tuple=False).reshape(-1)
            if rows.numel():
                cc_flat.index_copy_(0, phys_group[rows].to(torch.int64), pooled_2d[rows])

    def _select_blocks(
        self,
        q: torch.Tensor,
        md: HpuQwen4ExpForwardMetadata,
        logical_positions: torch.Tensor,
        token_mask: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score visible groups from paged compressed_cache, exact top-k.

        Returns (block_indices [T, block_topk] int64 with -1 fill,
        visible [T] int64 group counts).
        """
        device = q.device
        num_tokens = q.shape[0]
        if md.is_prompt:
            req_of_token = torch.zeros(num_tokens, device=device, dtype=torch.int64)
        else:
            req_of_token = torch.div(
                torch.arange(num_tokens, device=device, dtype=torch.int64),
                md.spec_tokens,
                rounding_mode="floor",
            ).clamp(max=max(seq_lens.shape[0] - 1, 0))
        row_seq_lens = seq_lens[req_of_token]
        visible = torch.minimum(
            torch.div(logical_positions + 1, self.compress_ratio, rounding_mode="floor"),
            torch.div(row_seq_lens, self.compress_ratio, rounding_mode="floor"),
        ).clamp_min(0)
        visible = torch.where(token_mask, visible, torch.zeros_like(visible))
        block_indices = torch.full((num_tokens, self.block_topk), -1, dtype=torch.int64, device=device)
        if self.total_blocks <= 0:
            return block_indices, visible

        k = self.block_topk
        gpb = self.groups_per_block
        hd = self.index_head_dim
        nh = self.index_n_heads
        total_blocks = self.total_blocks
        total_groups = total_blocks * gpb

        # Fast decode path: per-request BF16 MME BMM over qsa_block_table_dev
        # with host-bucketed qsa_max_blocks (zero .item() D2H syncs!).
        bt = md.qsa_block_table_dev
        if (not md.is_prompt
                and bt is not None
                and bt.dim() == 2
                and bt.shape[0] > 0
                and bt.shape[1] > 0
                and num_tokens % int(bt.shape[0]) == 0):
            B = int(bt.shape[0])
            max_cols = int(bt.shape[1])
            toks_per_req = num_tokens // B
            if md.qsa_max_blocks > 0:
                max_vis_blocks = min(md.qsa_max_blocks, max_cols)
            else:
                max_vis = int(visible.max().item()) if visible.numel() else 0
                max_vis = max(0, min(max_vis, total_groups))
                if max_vis <= 0:
                    return block_indices, visible
                max_vis_blocks = min(max_cols, (max_vis + gpb - 1) // gpb)
            if max_vis_blocks <= 0:
                return block_indices, visible

            blk_chunk = max(1, self._topk_chunk // gpb)  # 128 blocks = 4096 groups
            q_bf16 = q.to(self.compressed_cache.dtype).view(B, toks_per_req * nh, hd)
            best_val = torch.full((num_tokens, k), float("-inf"), dtype=torch.float32, device=device)
            best_idx = torch.full((num_tokens, k), -1, dtype=torch.int64, device=device)
            row_idx = torch.arange(num_tokens, device=device, dtype=torch.int64).unsqueeze(1)
            for b0 in range(0, max_vis_blocks, blk_chunk):
                b1 = min(b0 + blk_chunk, max_vis_blocks)
                cb = b1 - b0
                cg = cb * gpb
                blk_ids = bt[:, b0:b1].clamp(0, total_blocks - 1).to(torch.int64)  # [B, cb]
                # Gather compressed keys ONCE per request B (not B * toks_per_req).
                keys_b = self.compressed_cache.index_select(0, blk_ids.reshape(-1)).view(B, cg, hd)
                scores_b = torch.bmm(q_bf16, keys_b.transpose(1, 2)).float()  # [B, T*nh, cg]
                scores = torch.relu(scores_b.view(num_tokens, nh, cg)).sum(dim=1)  # [num_tokens, cg]
                col = torch.arange(b0 * gpb, b1 * gpb, device=device, dtype=torch.int64)
                scores = scores.masked_fill(col.unsqueeze(0) >= visible.unsqueeze(1), float("-inf"))
                if b0 == 0 and cg >= k:
                    top = torch.topk(scores, k=k, dim=1)
                    best_val = top.values
                    best_idx = top.indices
                else:
                    merged_val = torch.cat((best_val, scores), dim=1)
                    merged_idx = torch.cat((best_idx, col.unsqueeze(0).expand(num_tokens, -1)), dim=1)
                    top = torch.topk(merged_val, k=k, dim=1)
                    best_val = top.values
                    # Recover ids by advanced indexing, not torch.gather: 2-D gather
                    # with an int64 source does not lower on this synapse bridge.
                    best_idx = merged_idx[row_idx, top.indices]
            filled = visible.clamp(max=k).unsqueeze(1) > torch.arange(k, device=device, dtype=torch.int64).unsqueeze(0)
            block_indices = torch.where(filled, best_idx, block_indices)
            return block_indices, visible

        # Prefill path (single-request) & legacy decode fallback (when qsa_block_table_dev is None).
        table = self.compressed_cache.view(-1, hd)
        slots = md.slot_mapping.reshape(-1).to(torch.int64) if md.slot_mapping is not None else None
        cr = self.compress_ratio
        attn_block_size = self.attn_block_size
        chunk = self._topk_chunk

        if md.is_prompt:
            # Compute prompt visible bounds on host from (ctx0, qlen) instead of reading back
            # device-computed `visible`: avoids 30+ D2H syncs per layer and stays exact under
            # HPU warmup PT_COMPILE_ONLY_MODE=True (where device reductions are unexecuted).
            ctx0_i = max(0, int(md.ctx0))
            real_qlen = min(max(0, int(md.qlen)), num_tokens)
            max_visible = min((ctx0_i + real_qlen) // cr, total_groups)
            if max_visible <= 0:
                return block_indices, visible
            # Single active request: resolve logical group -> physical group once as 1-D.
            col_all = torch.arange(max_visible, device=device, dtype=torch.int64)
            tok_lp_all = col_all * cr
            if slots is not None and slots.numel() > 0:
                in_row = (tok_lp_all - ctx0_i).clamp(0, slots.numel() - 1)
                in_grp = torch.div(slots[in_row].clamp_min(0), cr, rounding_mode="floor")
            else:
                in_grp = torch.zeros_like(col_all)
            if ctx0_i > 0 and md.block_list is not None and md.block_list.numel() > 0:
                pages = md.block_list.reshape(-1).to(torch.int64)
                ctx_blk = pages[
                    torch.div(tok_lp_all, attn_block_size, rounding_mode="floor").clamp(0, pages.numel() - 1)
                ].clamp_min(0)
                ctx_grp = ctx_blk * gpb + torch.div(tok_lp_all % attn_block_size, cr, rounding_mode="floor")
                phys_group_all = torch.where(tok_lp_all < ctx0_i, ctx_grp, in_grp)
            else:
                phys_group_all = in_grp
            phys_group_all = phys_group_all.clamp(0, total_groups - 1)

            prompt_q_chunk = 1024
            prompt_v_chunk = max(k, 16384)
            use_compiled_tile = self._compile_sparse_qsa and q.device.type == "hpu"
            col_all_i32 = col_all.to(torch.int32) if use_compiled_tile else None
            rank_arange = torch.arange(k, device=device, dtype=torch.int64).unsqueeze(0)

            for t0 in range(0, real_qlen, prompt_q_chunk):
                t1 = min(t0 + prompt_q_chunk, real_qlen)
                ct = t1 - t0
                vis_slice = visible[t0:t1]
                max_vis_slice = min((ctx0_i + t1) // cr, max_visible)
                if max_vis_slice <= 0:
                    continue
                q_slice_bf16 = q[t0:t1].to(table.dtype).reshape(ct * nh, hd)
                if use_compiled_tile:
                    q_tile = prompt_q_chunk
                    v_tile = max(k, 4096 if max_vis_slice <= 4096 else prompt_v_chunk)
                    if ct < q_tile:
                        q_tile_bf16 = torch.zeros((q_tile * nh, hd), dtype=table.dtype, device=device)
                        q_tile_bf16[:ct * nh] = q_slice_bf16
                        vis_tile_i32 = torch.zeros((q_tile, ), dtype=torch.int32, device=device)
                        vis_tile_i32[:ct] = vis_slice.to(torch.int32)
                    else:
                        q_tile_bf16 = q_slice_bf16
                        vis_tile_i32 = vis_slice.to(torch.int32)
                    fn_first = _get_compiled_qsa_prompt_topk_first(q_tile, v_tile, nh, k)
                    fn_merge = (
                        _get_compiled_qsa_prompt_topk_merge(q_tile, v_tile, nh, k)
                        if max_vis_slice > v_tile
                        else None
                    )
                    best_val_t: torch.Tensor | None = None
                    best_idx_t: torch.Tensor | None = None
                    assert col_all_i32 is not None
                    for start in range(0, max_vis_slice, v_tile):
                        end = min(start + v_tile, max_vis_slice)
                        cv = end - start
                        if cv < v_tile:
                            phys_s = torch.zeros((v_tile, ), dtype=torch.int64, device=device)
                            phys_s[:cv] = phys_group_all[start:end]
                            col_s = torch.full((v_tile, ), _QSA_PROMPT_PAD_COL_I32, dtype=torch.int32, device=device)
                            col_s[:cv] = col_all_i32[start:end]
                        else:
                            phys_s = phys_group_all[start:end]
                            col_s = col_all_i32[start:end]
                        if best_val_t is None:
                            best_val_t, best_idx_t = fn_first(table, phys_s, q_tile_bf16, vis_tile_i32, col_s)
                        else:
                            assert fn_merge is not None and best_idx_t is not None
                            best_val_t, best_idx_t = fn_merge(
                                table, phys_s, q_tile_bf16, vis_tile_i32, col_s, best_val_t, best_idx_t
                            )
                    assert best_idx_t is not None
                    best_idx = best_idx_t[:ct].to(torch.int64)
                else:
                    best_val = torch.full((ct, k), float("-inf"), dtype=torch.float32, device=device)
                    best_idx = torch.full((ct, k), -1, dtype=torch.int64, device=device)
                    row_idx = torch.arange(ct, device=device, dtype=torch.int64).unsqueeze(1)
                    for start in range(0, max_vis_slice, prompt_v_chunk):
                        end = min(start + prompt_v_chunk, max_vis_slice)
                        cv = end - start
                        col = col_all[start:end]
                        keys = table.index_select(0, phys_group_all[start:end])  # [cv, hd] BF16
                        scores = torch.matmul(q_slice_bf16, keys.transpose(0, 1)).float().view(ct, nh, cv)
                        scores = torch.relu(scores).sum(dim=1)
                        scores = scores.masked_fill(col.unsqueeze(0) >= vis_slice.unsqueeze(1), float("-inf"))
                        if start == 0 and cv >= k:
                            top = torch.topk(scores, k=k, dim=1)
                            best_val = top.values
                            best_idx = top.indices
                        else:
                            merged_val = torch.cat((best_val, scores), dim=1)
                            merged_idx = torch.cat((best_idx, col.unsqueeze(0).expand(ct, -1)), dim=1)
                            top = torch.topk(merged_val, k=k, dim=1)
                            best_val = top.values
                            best_idx = merged_idx[row_idx, top.indices]
                filled = vis_slice.clamp(max=k).unsqueeze(1) > rank_arange
                block_indices[t0:t1] = torch.where(filled, best_idx, block_indices[t0:t1])
            return block_indices, visible

        # Legacy decode fallback when qsa_block_table_dev is not provided.
        max_visible = int(visible.max().item()) if visible.numel() else 0
        max_visible = max(0, min(max_visible, total_groups))
        if max_visible <= 0:
            return block_indices, visible
        max_blocks = (max_visible + gpb - 1) // gpb
        blk_table = torch.full((num_tokens, max_blocks), self.pad_block_id, dtype=torch.int64, device=device)
        groups = md.block_groups.reshape(-1).to(torch.int64) if md.block_groups is not None else None
        blist = md.block_list.reshape(-1).to(torch.int64) if md.block_list is not None else None
        if groups is not None and blist is not None and groups.numel():
            valid_entry = (groups >= 0) & (groups < num_tokens) & (blist >= 0)
            r_of_entry = groups.clamp(0, num_tokens - 1)
            base = torch.arange(groups.numel(), device=device)
            same_req = valid_entry.unsqueeze(0) & (r_of_entry.unsqueeze(1) == r_of_entry.unsqueeze(0))
            occ = (same_req & (base.unsqueeze(1) > base.unsqueeze(0))).sum(1)
            in_range = valid_entry & (occ < max_blocks)
            blk_table[r_of_entry[in_range], occ[in_range]] = blist[in_range].clamp(0, total_blocks - 1)
        if slots is not None and slots.numel() >= num_tokens:
            cur_blk = torch.div(logical_positions, attn_block_size, rounding_mode="floor")
            cur_phys = torch.div(slots[:num_tokens].clamp_min(0), attn_block_size, rounding_mode="floor").clamp(
                0, total_blocks - 1
            )
            in_range = token_mask & (cur_blk >= 0) & (cur_blk < max_blocks)
            tok_rows = torch.arange(num_tokens, device=device, dtype=torch.int64)
            blk_table[tok_rows[in_range], cur_blk[in_range]] = cur_phys[in_range]

        blk_chunk = max(1, chunk // gpb)
        q_bf16 = q.to(self.compressed_cache.dtype)  # [num_tokens, nh, hd]
        best_val = torch.full((num_tokens, k), float("-inf"), dtype=torch.float32, device=device)
        best_idx = torch.full((num_tokens, k), -1, dtype=torch.int64, device=device)
        row_idx = torch.arange(num_tokens, device=device, dtype=torch.int64).unsqueeze(1)
        for b0 in range(0, max_blocks, blk_chunk):
            b1 = min(b0 + blk_chunk, max_blocks)
            cb = b1 - b0
            cg = cb * gpb
            blk_ids = blk_table[:, b0:b1].clamp(0, total_blocks - 1)
            keys = self.compressed_cache.index_select(0, blk_ids.reshape(-1)).view(num_tokens, cg, hd)
            scores = torch.bmm(q_bf16, keys.transpose(1, 2)).float()
            scores = torch.relu(scores).sum(dim=1)
            col = torch.arange(b0 * gpb, b1 * gpb, device=device, dtype=torch.int64)
            scores = scores.masked_fill(col.unsqueeze(0) >= visible.unsqueeze(1), float("-inf"))
            merged_val = torch.cat((best_val, scores), dim=1)
            merged_idx = torch.cat((best_idx, col.unsqueeze(0).expand(num_tokens, -1)), dim=1)
            top = torch.topk(merged_val, k=k, dim=1)
            best_val = top.values
            best_idx = merged_idx[row_idx, top.indices]
        filled = visible.clamp(max=k).unsqueeze(1) > torch.arange(k, device=device, dtype=torch.int64).unsqueeze(0)
        block_indices = torch.where(filled, best_idx, block_indices)
        return block_indices, visible

    def _expand_plan(
        self,
        block_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        visible: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Expand blocks + causal tail into the packed plan (kernel epilogue)."""
        device = block_indices.device
        num_tokens = block_indices.shape[0]
        cr = self.compress_ratio
        out = torch.full((num_tokens, self.packed_output_width), -1, dtype=torch.int32, device=device)
        columns = torch.arange(self.output_width, device=device, dtype=torch.int64)
        complete_blocks = visible.clamp(max=self.block_topk)
        expanded_count = complete_blocks * cr
        tail_start = torch.div(logical_positions + 1, cr, rounding_mode="floor") * cr
        tail_count = (logical_positions + 1) - tail_start
        is_expanded = columns.unsqueeze(0) < expanded_count.unsqueeze(1)
        block_rank = torch.div(columns, cr, rounding_mode="floor").clamp(max=self.block_topk - 1)
        offset = columns % cr
        block = block_indices[torch.arange(num_tokens, device=device, dtype=torch.int64).unsqueeze(1), block_rank]
        expanded = block * cr + offset
        tail_offset = columns.unsqueeze(0) - expanded_count.unsqueeze(1)
        is_tail = ((~is_expanded) & (tail_offset < tail_count.unsqueeze(1)) & (tail_offset < (cr - 1)))
        token = torch.where(is_expanded, expanded, tail_start.unsqueeze(1) + tail_offset)
        valid_col = (is_expanded | is_tail) & token_mask.unsqueeze(1)
        out[:, :self.output_width] = token.masked_fill(~valid_col, -1).to(torch.int32)
        # Trailing count: expanded + tail (zeroed for masked rows without dynamic bool indexing).
        out[:, self.output_width] = ((expanded_count + tail_count) * token_mask.to(torch.int64)).to(torch.int32)
        return out

    def forward(
        self,
        projected_qk: torch.Tensor,
        positions_1d: torch.Tensor,
        md: HpuQwen4ExpForwardMetadata,
        logical_positions: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Update paged side caches and select token indices.

        Returns the packed selection buffer [num_tokens, packed_output_width].
        """
        num_tokens = projected_qk.shape[0]
        if num_tokens == 0:
            return torch.zeros((0, self.packed_output_width), dtype=torch.int32, device=projected_qk.device)
        pad_slot_start = self.pad_slot_start if self.total_blocks > 1 else None
        token_mask = md.get_token_mask(pad_slot_start)
        q, raw_keys = projected_qk.split(
            [
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ],
            dim=-1,
        )
        q = q.reshape(-1, self.index_n_heads, self.index_head_dim)
        raw_keys = raw_keys.reshape(-1, self.index_kv_heads, self.index_head_dim)
        q = self.q_layernorm(q.reshape(-1, self.index_head_dim)).reshape(-1, self.index_n_heads, self.index_head_dim)
        q = hpu_apply_qsa_rope(self.rotary_emb, positions_1d, q)

        self._pool_and_store(raw_keys, positions_1d, md, logical_positions, token_mask)
        block_indices, visible = self._select_blocks(q, md, logical_positions, token_mask, seq_lens)
        return self._expand_plan(block_indices, logical_positions, visible, token_mask)


# ---------------------------------------------------------------------------
# QSA sparse paged attention (torch-eager port of nvidia/ops/qsa.py gather)
# ---------------------------------------------------------------------------


def hpu_qsa_sparse_paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_plan: torch.Tensor,
    md: HpuQwen4ExpForwardMetadata,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output_gate: torch.Tensor,
    num_kv_heads: int,
    block_size: int,
) -> torch.Tensor:
    """Gather-attend over the tokens selected by the packed plan.

    Physical page resolution:

    * prefill: context-side tokens resolve through the flattened block table
      (active request's context blocks, row 0); in-chunk tokens resolve
      through this step's slot_mapping rows;
    * decode: O(1) lookup via ``qsa_block_table_dev`` (zero host syncs, zero
      O(M^2) occurrence scan), with current-step tokens resolved via
      ``slot_mapping``; falls back to occurrence scan if ``qsa_block_table_dev``
      is absent.
    """
    num_tokens, num_heads, head_dim = query.shape
    device = query.device
    out = torch.zeros_like(query)
    if num_tokens == 0:
        return out
    sel_width = packed_plan.shape[1] - 1
    plan = packed_plan[:, :-1].to(torch.int64)
    counts = packed_plan[:, -1].to(torch.int64).clamp_min(0)
    is_token = (plan >= 0) & (torch.arange(sel_width, device=device, dtype=torch.int64).unsqueeze(0) < counts.unsqueeze(1))
    token_pos = plan.clamp_min(0)  # request-relative logical positions
    slab_k = key_cache.reshape(key_cache.shape[0], -1)
    slab_v = value_cache.reshape(value_cache.shape[0], -1)
    max_slot = slab_k.shape[0] - 1

    slots = md.slot_mapping.reshape(-1).to(torch.int64) \
        if md.slot_mapping is not None else None

    if md.is_prompt:
        # Context pages from the flattened [target_bs, target_blocks] table.
        if md.block_list is not None and md.block_list.numel():
            pages = md.block_list.reshape(-1).to(torch.int64)
            logical_block = torch.div(token_pos, block_size, rounding_mode="floor")
            ctx_page = pages[logical_block.clamp(max=pages.numel() - 1)] \
                if pages.numel() else torch.full_like(token_pos, -1)
        else:
            ctx_page = torch.full_like(token_pos, -1)
        # In-chunk rows: row index = lp - ctx0 (real rows are a prefix).
        in_chunk = token_pos >= md.ctx0
        chunk_row = (token_pos - md.ctx0).clamp(0, num_tokens - 1)
        if slots is not None and slots.numel():
            page_in = torch.div(slots[chunk_row.clamp(max=slots.numel() - 1)], block_size, rounding_mode="floor")
            page_in = torch.where((chunk_row < md.qlen) & in_chunk, page_in, torch.full_like(page_in, -1))
        else:
            page_in = torch.full_like(token_pos, -1)
        page = torch.where(in_chunk & is_token, page_in, ctx_page)
    else:
        tok_idx = torch.arange(num_tokens, device=device, dtype=torch.int64)
        bt = md.qsa_block_table_dev
        if bt is not None and bt.dim() == 2 and bt.shape[0] > 0 and bt.shape[1] > 0:
            B_bt = int(bt.shape[0])
            max_cols = int(bt.shape[1])
            toks_per_req = max(1, num_tokens // B_bt)
            req_of_token = torch.div(tok_idx, toks_per_req, rounding_mode="floor").clamp(max=B_bt - 1)
            logical_block = torch.div(token_pos, block_size, rounding_mode="floor").clamp(0, max_cols - 1)
            # Flat 1-D index_select avoids materializing [num_tokens, max_cols] and 2-D gather.
            bt_idx = (req_of_token.unsqueeze(1) * max_cols + logical_block).reshape(-1)
            page = bt.reshape(-1).index_select(0, bt_idx).view(num_tokens, sel_width).to(torch.int64)
        else:
            toks_per_req = md.spec_tokens
            req_of_token = torch.div(
                tok_idx,
                toks_per_req,
                rounding_mode="floor",
            ).clamp(max=max(seq_lens.shape[0] - 1, 0))
            groups = md.block_groups.reshape(-1).to(torch.int64) \
                if md.block_groups is not None else None
            blist = md.block_list.reshape(-1).to(torch.int64) \
                if md.block_list is not None else None
            page = torch.full_like(token_pos, -1)
            if os.environ.get("VLLM_CONTIGUOUS_PA", "").lower() in ("1", "true", "yes"):
                raise RuntimeError("VLLM_CONTIGUOUS_PA=true is not supported for Qwen4Exp (occurrence scan assumes non-contiguous layout)")
            if groups is not None and blist is not None and groups.numel() and \
                    md.num_real_reqs > 0:
                valid_entry = (groups >= 0) & (groups < num_tokens) & (blist >= 0)
                r_of_entry = groups.clamp(0, num_tokens - 1)
                base = torch.arange(groups.numel(), device=device)
                same_req = valid_entry.unsqueeze(0) & (r_of_entry.unsqueeze(1) == r_of_entry.unsqueeze(0))
                occ = (same_req & (base.unsqueeze(1) > base.unsqueeze(0))).sum(1)
                max_blocks = int(seq_lens.max().item()) // block_size + 1 \
                    if seq_lens.numel() else 1
                if valid_entry.any():
                    max_blocks = max(max_blocks, int(occ[valid_entry].max().item()) + 1)
                table = torch.full((num_tokens, max_blocks), -1, dtype=torch.int64, device=device)
                table[r_of_entry[valid_entry], occ[valid_entry]] = \
                    blist[valid_entry]
                logical_block = torch.div(token_pos, block_size, rounding_mode="floor")
                page = table[tok_idx.unsqueeze(1).expand_as(token_pos),
                             logical_block.clamp(max=max_blocks - 1)]
        # In-step tokens (lp in [seq_len - toks_per_req, logical_position]): slot_mapping.
        sl_per_tok = seq_lens[req_of_token.clamp(max=max(seq_lens.shape[0] - 1, 0))]
        step_start = (sl_per_tok - toks_per_req).clamp_min(0)
        in_chunk = (token_pos >= step_start.unsqueeze(1)) & (token_pos <= logical_positions.unsqueeze(1))
        if slots is not None and slots.numel():
            step_row = (
                (req_of_token * toks_per_req).unsqueeze(1) + (token_pos - step_start.unsqueeze(1))
            ).clamp(0, slots.numel() - 1)
            page_in = torch.div(slots[step_row], block_size, rounding_mode="floor")
            page = torch.where(
                in_chunk & is_token,
                page_in,
                page,
            )

    page_off = token_pos % block_size
    phys_slot = page * block_size + page_off
    phys_slot = torch.where((page >= 0) & is_token, phys_slot, torch.zeros_like(phys_slot))
    gather = phys_slot.clamp(0, max_slot)

    # Chunk along num_tokens so gather working set stays bounded even for >2K/262K prefills.
    # For FP8 KV cache, gather 1-byte float8_e4m3fn first (2x less HBM bandwidth), then
    # dequantize to BF16 and run BF16 MME BMM for Q@K^T and P@V with FP32 softmax.
    scale = head_dim**-0.5
    q_chunk = 256 if md.is_prompt else 128
    is_fp8_kv = slab_k.dtype == torch.float8_e4m3fn
    use_hpu_fp8_cast = is_fp8_kv and slab_k.device.type == "hpu"
    use_compiled_chunk = (
        md.is_prompt
        and query.device.type == "hpu"
        and os.environ.get("VLLM_HPU_QWEN4_COMPILE_SPARSE_QSA", "1") != "0"
    )
    compiled_chunk_fn = (
        _get_compiled_qsa_sparse_attend_chunk(
            q_chunk, num_heads, num_kv_heads, head_dim, sel_width, scale, use_hpu_fp8_cast
        )
        if use_compiled_chunk
        else None
    )
    loop_limit = (
        min(max(0, int(md.qlen)), num_tokens)
        if (md.is_prompt and md.padding_mask_flat is not None)
        else num_tokens
    )
    for t0 in range(0, loop_limit, q_chunk):
        t1 = min(t0 + q_chunk, loop_limit)
        ct = t1 - t0
        if compiled_chunk_fn is not None and ct == q_chunk:
            out[t0:t1] = compiled_chunk_fn(
                query[t0:t1],
                output_gate[t0:t1],
                slab_k,
                slab_v,
                gather[t0:t1],
                is_token[t0:t1],
            )
        else:
            out[t0:t1] = _qsa_sparse_attend_chunk_impl(
                query[t0:t1],
                output_gate[t0:t1],
                slab_k,
                slab_v,
                gather[t0:t1],
                is_token[t0:t1],
                num_kv_heads,
                sel_width,
                scale,
                use_hpu_fp8_cast,
            )
    return out


# ---------------------------------------------------------------------------
# QSA attention owner
# ---------------------------------------------------------------------------


class HpuQwen4ExpQSAAttention(nn.Module, AttentionLayerBase):
    """Full-attention layer whose KV is selected by the QSA indexer.

    The main BF16 paged KV cache follows the standard AttentionSpec path
    (allocated and bound by the HPU runner); this module writes its K/V rows
    itself and runs the sparse gather-attend over the packed plan.
    """

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Any,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        num_slots: int = 0,
        max_rows_per_req: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        cache_config = vllm_config.cache_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal attention")
        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        # Qwen4Exp packs a sigmoid output gate next to Q inside q_proj.
        self.attn_output_gate = True
        self.layer_id = layer_id

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * 2,  # q + packed output gate
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            # Same call shape as upstream QSA (nvidia/qsa.py): the
            # rope_parameters dict carries rope_theta / partial_rotary_factor
            # / mrope_section / mrope_interleaved, and get_rope at the
            # pinned commit takes no rotary_dim/base kwargs.  With this
            # checkpoint's dict get_rope returns an interleaved
            # MRotaryEmbedding (rotary_dim 64 = head_dim 256 * 0.25,
            # mrope_section [11, 11, 10]).
            rope_parameters=config.rope_parameters,
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.kv_cache_dtype = kv_cache_dtype_str_to_dtype(
            cache_config.cache_dtype, vllm_config.model_config
        )
        if self.kv_cache_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise NotImplementedError(
                f"Qwen4Exp QSA supports bfloat16 and float8_e4m3fn KV cache, got {self.kv_cache_dtype}"
            )
        self._attn_block_size = 128
        _cr = int(config.indexer_compress_ratio)
        _ihd = int(config.indexer_head_dim)
        # Companion paged indexer memory per token in BF16:
        # compressed_cache (32 * 128 * 2 = 8 KiB) + raw_key_ring (8 * 128 * 2 = 2 KiB)
        # per 128-token kernel block => 80 bytes/token.
        self.qsa_companion_bytes_per_token: int = (
            (self._attn_block_size // _cr + 2 * _cr) * _ihd * 2
        ) // self._attn_block_size

        self.layer_name = f"{prefix}.attn"
        self.attn_type = "DECODER"
        self.num_slots = num_slots
        self.max_rows_per_req = max_rows_per_req
        self.kv_cache: tuple[torch.Tensor, ...] | torch.Tensor = torch.tensor([])
        self.kv_sharing_target_layer_name = None
        self.scale = float(self.head_dim**-0.5)
        self.max_model_len = int(vllm_config.model_config.max_model_len)
        # Native HPU PagedAttention ops for the exact dense-decode fast path
        # (when active context <= indexer_budget, QSA selects 100% of tokens).
        if self.kv_cache_dtype == torch.float8_e4m3fn:
            self.k_cache: VLLMKVCache = VLLMFP8KVCache()
            self.v_cache: VLLMKVCache = VLLMFP8KVCache()
        else:
            self.k_cache = VLLMKVCache()
            self.v_cache = VLLMKVCache(is_v_cache=True)
        self.matmul_qk = Matmul()
        self.matmul_av = Matmul()
        self.batch2block_matmul = B2BMatmul()
        self.block2batch_matmul = B2BMatmul()

        self.indexer = HpuQSAIndexer(
            vllm_config=vllm_config,
            config=config,
            rotary_emb=self.rotary_emb,
            num_slots=num_slots,
            max_rows_per_req=max_rows_per_req,
            prefix=f"{prefix}.indexer",
        )
        self._compile_sparse_qsa: bool = (
            os.environ.get("VLLM_HPU_QWEN4_COMPILE_SPARSE_QSA", "1") != "0"
        )
        from vllm_gaudi.ops import hpu_gaudi2_fp8_tpc as _fp8_tpc
        _has_qsa_prep = getattr(_fp8_tpc, "has_qwen4_qsa_indexer_prep", None)
        self._use_tpc_qsa_indexer_prep: bool = (
            bool(_has_qsa_prep()) if callable(_has_qsa_prep) else False
        )
        self._k_norm_eps: float = float(
            getattr(
                self.indexer.k_layernorm,
                "variance_epsilon",
                getattr(self.indexer.k_layernorm, "eps", 1e-6),
            )
        )
        _has_qkv_rope = getattr(_fp8_tpc, "has_qwen4_qsa_qkv_norm_rope", None)
        _q_eps = float(getattr(self.q_norm, "variance_epsilon", getattr(self.q_norm, "eps", 1e-6)))
        _k_eps = float(getattr(self.k_norm, "variance_epsilon", getattr(self.k_norm, "eps", 1e-6)))
        _mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        _mrope_ok = (
            isinstance(_mrope_section, (list, tuple))
            and len(_mrope_section) == 3
            and all(int(s) >= 0 for s in _mrope_section)
            and sum(int(s) for s in _mrope_section) == 32
            and bool(getattr(self.rotary_emb, "mrope_interleaved", False))
        )
        self._qkv_norm_eps: float = _q_eps
        self._mrope_s1: int = int(_mrope_section[1]) if _mrope_ok else 0
        self._mrope_s2: int = int(_mrope_section[2]) if _mrope_ok else 0
        self._use_tpc_qkv_norm_rope: bool = (
            bool(_has_qkv_rope()) if callable(_has_qkv_rope) else False
        ) and (
            self.head_dim == 256
            and self.num_heads > 0
            and self.num_kv_heads > 0
            and int(getattr(self.rotary_emb, "rotary_dim", 0)) == 64
            and bool(getattr(self.rotary_emb, "is_neox_style", True))
            and isinstance(self.q_norm, GemmaRMSNorm)
            and isinstance(self.k_norm, GemmaRMSNorm)
            and _q_eps == _k_eps
            and _q_eps > 0.0
            and _mrope_ok
        )

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    # -- AttentionLayerBase interface ---------------------------------------

    def get_attn_backend(self) -> type:
        # QSA attention runs eagerly in this port (indexer + paged gather in
        # torch ops; no backend impl is dispatched), but the layer still
        # exposes a standard AttentionSpec, so the platform/runner side
        # (block-size selection, attention grouping) expects the backend the
        # HPU platform selects for full attention — the same class the DSA
        # indexer-cache precedent returns for its eager side-caches.
        from vllm_gaudi.v1.attention.backends.hpu_attn import HPUAttentionBackendV1
        return HPUAttentionBackendV1

    def bind_kv_cache(self, kv_cache: Any) -> None:
        # AttentionSpec allocation hands us (kc, vc, k_scales, v_scales).
        if isinstance(kv_cache, (tuple, list)):
            self.kv_cache = (kv_cache[0], kv_cache[1])
            kc = kv_cache[0]
        else:
            self.kv_cache = kv_cache
            kc = kv_cache
        if isinstance(kc, torch.Tensor) and kc.ndim >= 1 and kc.shape[0] > 0:
            total_kv_slots = int(kc.shape[0])
            attn_block_size = self._attn_block_size
            if total_kv_slots < attn_block_size:
                attn_block_size = total_kv_slots
            assert total_kv_slots % self.indexer.compress_ratio == 0, (
                f"QSA KV cache slots ({total_kv_slots}) must be divisible by "
                f"compress_ratio ({self.indexer.compress_ratio})"
            )
            assert attn_block_size % self.indexer.compress_ratio == 0, (
                f"QSA attn_block_size ({attn_block_size}) must be divisible by "
                f"compress_ratio ({self.indexer.compress_ratio})"
            )
            total_blocks = max(1, total_kv_slots // attn_block_size)
            self.indexer.allocate_paged_cache(
                total_blocks=total_blocks,
                attn_block_size=attn_block_size,
                device=kc.device,
            )

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        kv_dtype = kv_cache_dtype_str_to_dtype(
            vllm_config.cache_config.cache_dtype, vllm_config.model_config
        )
        return FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=kv_dtype,
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        kv_dtype = kv_cache_dtype_str_to_dtype(
            vllm_config.cache_config.cache_dtype, vllm_config.model_config
        )
        spec = FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=kv_dtype,
        )
        return FullAttentionManager.layer_config(spec)

    # -- forward -------------------------------------------------------------

    def _split_qkv_gate(self, qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_gate, k, v = torch.split(qkv, [self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        orig = q_gate.shape[:-1]
        q_gate = q_gate.view(*orig, self.num_heads, -1)
        q, gate = torch.chunk(q_gate, 2, dim=-1)
        q = q.reshape(*orig, -1)
        gate = gate.reshape(*orig, -1)
        return q, k, v, gate

    _FAST_INDEXER_RING: bool = os.environ.get("VLLM_HPU_QWEN4_FAST_INDEXER_RING", "1") != "0"

    def _store_kv_rows(
        self,
        kc: torch.Tensor,
        vc: torch.Tensor,
        key: torch.Tensor,
        v: torch.Tensor,
        slots: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> None:
        total_slots = int(kc.shape[0])
        if total_slots <= 0:
            return
        k_3d = key.view(-1, self.num_kv_heads, self.head_dim)
        v_3d = v.view(-1, self.num_kv_heads, self.head_dim)
        pad_slot_start = self.indexer.pad_slot_start
        if self.indexer.total_blocks > 1 and pad_slot_start > 0 and slots.numel() >= k_3d.shape[0]:
            # Sync-free KV store (both prompt and decode): route invalid/padding rows to the
            # trailing scratch slot, avoiding dynamic boolean indexing and PT_COMPILE_ONLY_MODE
            # uninitialized-mask issues during warmup.
            slots_i32 = slots[:k_3d.shape[0]].to(torch.int32)
            keep = (slots_i32 >= 0) & (slots_i32 < pad_slot_start) & token_mask
            keep_i32 = keep.to(torch.int32)
            scratch_slot = total_slots - 1
            safe_slots = (
                keep_i32 * slots_i32.clamp(0, total_slots - 1) + (1 - keep_i32) * scratch_slot
            ).to(torch.int64)
            # Zero out padding rows before FP8 cast / scatter so non-finite padding
            # activations can never poison _PAD_BLOCK_ID (shared with dense flat_pa).
            keep_3d = keep.view(-1, 1, 1)
            zero_k = k_3d.new_zeros(())
            k_3d = torch.where(keep_3d, k_3d, zero_k)
            v_3d = torch.where(keep_3d, v_3d, zero_k)
            if kc.dtype == torch.float8_e4m3fn:
                if kc.device.type == "hpu":
                    k_3d = torch.ops.hpu.cast_to_fp8_v2(k_3d, 1.0, False, False, torch.float8_e4m3fn)[0]
                    v_3d = torch.ops.hpu.cast_to_fp8_v2(v_3d, 1.0, False, False, torch.float8_e4m3fn)[0]
                else:
                    k_3d = k_3d.to(kc.dtype)
                    v_3d = v_3d.to(vc.dtype)
            elif kc.dtype != k_3d.dtype:
                k_3d = k_3d.to(kc.dtype)
                v_3d = v_3d.to(vc.dtype)
            kc.index_copy_(0, safe_slots, k_3d)
            vc.index_copy_(0, safe_slots, v_3d)
            return

        keep = (slots >= 0) & (slots < total_slots) & token_mask
        if keep.any():
            k_sel = k_3d[keep]
            v_sel = v_3d[keep]
            if kc.dtype == torch.float8_e4m3fn:
                if kc.device.type == "hpu":
                    k_sel = torch.ops.hpu.cast_to_fp8_v2(k_sel, 1.0, False, False, torch.float8_e4m3fn)[0]
                    v_sel = torch.ops.hpu.cast_to_fp8_v2(v_sel, 1.0, False, False, torch.float8_e4m3fn)[0]
                else:
                    k_sel = k_sel.to(kc.dtype)
                    v_sel = v_sel.to(vc.dtype)
            elif kc.dtype != k_sel.dtype:
                k_sel = k_sel.to(kc.dtype)
                v_sel = v_sel.to(vc.dtype)
            keep_slots = slots[keep].to(torch.int64)
            kc.index_copy_(0, keep_slots, k_sel)
            vc.index_copy_(0, keep_slots, v_sel)

    def _update_paged_indexer_decode(
        self,
        raw_k: torch.Tensor,
        positions_1d: torch.Tensor,
        md: HpuQwen4ExpForwardMetadata,
        raw_md: Any,
        num_tokens: int,
    ) -> None:
        """Sync-free pure-int32 paged indexer ring + compressed cache update for decode.

        Shared by both the dense-PA decode path (<=2048 ctx) and the inline
        compiled sparse QSA decode path (>2048..262K ctx). Uses the fused
        ``qwen4_qsa_indexer_prep`` Gaudi2 TPC op when available.
        """
        ratio = self.indexer.compress_ratio
        attn_block_size = self.indexer.attn_block_size
        ring_cap = self.indexer.ring_cap
        groups_per_block = self.indexer.groups_per_block
        total_blocks = self.indexer.total_blocks
        total_groups = total_blocks * groups_per_block
        total_kv_slots = total_blocks * attn_block_size
        pad_block = self.indexer.pad_block_id
        pad_slot_start = self.indexer.pad_slot_start
        pad_group = pad_block * groups_per_block

        ring = self.indexer.raw_key_ring
        ring_flat = ring.view(-1, self.indexer.index_head_dim)
        cc = self.indexer.compressed_cache
        cc_flat = cc.view(-1, self.indexer.index_head_dim)

        use_tpc_prep = getattr(self, "_use_tpc_qsa_indexer_prep", False)
        if (use_tpc_prep
                and total_blocks > 1
                and self.indexer.index_head_dim == 128
                and ratio == 4
                and ring_cap == 8
                and (attn_block_size % 8) == 0
                and int(self.rotary_emb.rotary_dim) == 64
                and 1 <= md.spec_tokens <= 4
                and md.num_decodes > 0
                and num_tokens == md.num_decodes * md.spec_tokens
                and raw_k.device.type == "hpu"
                and ring.device.type == "hpu"
                and ring.dtype == torch.bfloat16
                and ring.is_contiguous()
                and self.indexer.k_layernorm.weight.dtype == torch.bfloat16):
            B, T = md.num_decodes, md.spec_tokens
            raw_k_bf16 = raw_k.to(torch.bfloat16).contiguous()
            cos_sin_bf16 = self.rotary_emb._match_cos_sin_cache_dtype(raw_k_bf16).contiguous()  # noqa: SLF001
            sm_bt = raw_md.slot_mapping.reshape(-1)[:num_tokens].to(torch.int32).contiguous().view(B, T)
            pos_bt = positions_1d[:num_tokens].to(torch.int32).contiguous().view(B, T)
            k_norm_eps = getattr(
                self,
                "_k_norm_eps",
                float(
                    getattr(
                        self.indexer.k_layernorm,
                        "variance_epsilon",
                        getattr(self.indexer.k_layernorm, "eps", 1e-6),
                    )
                ),
            )
            ring_idx, cc_idx, pooled_out = torch.ops.custom_op.qwen4_qsa_indexer_prep(
                raw_k_bf16.view(B, T, 128),
                ring,
                sm_bt,
                pos_bt,
                self.indexer.k_layernorm.weight.contiguous(),
                cos_sin_bf16,
                float(k_norm_eps),
                int(attn_block_size),
                int(pad_slot_start),
            )
            ring_flat.index_copy_(0, ring_idx.to(torch.int64), raw_k_bf16.view(B * T, 128).to(ring.dtype))
            cc_flat.index_copy_(0, cc_idx.to(torch.int64), pooled_out.to(cc.dtype))
            return

        sm = raw_md.slot_mapping.reshape(-1)[:num_tokens].to(torch.int32)
        if total_blocks > 1:
            valid_tok = (sm >= 0) & (sm < pad_slot_start)
        else:
            valid_tok = (sm >= 0) & (sm < total_kv_slots)
        valid_tok_i32 = valid_tok.to(torch.int32)
        # Pure int32 arithmetic: HPU miscompiles int32 torch.where inside torch.compile.
        safe_slot = valid_tok_i32 * sm.clamp(0, total_kv_slots - 1) + (1 - valid_tok_i32) * pad_slot_start
        phys_block = torch.div(safe_slot, attn_block_size, rounding_mode="floor").clamp(0, total_blocks - 1)
        phys_group = torch.div(safe_slot, ratio, rounding_mode="floor").clamp(0, total_groups - 1)
        ring_rem = safe_slot % ring_cap
        grp_rem = safe_slot % ratio
        grp_half = (phys_group % 2) * ratio
        ring_flat_idx = (phys_block * ring_cap + ring_rem).clamp(0, total_blocks * ring_cap - 1)
        offsets = torch.arange(ratio, device=ring.device, dtype=torch.int32).unsqueeze(0)
        pos_1d_i32 = positions_1d[:num_tokens].to(torch.int32)

        if (md.spec_tokens > 1
                and self._FAST_INDEXER_RING
                and md.spec_tokens <= ratio
                and md.num_decodes > 0
                and num_tokens == md.num_decodes * md.spec_tokens):
            # T <= 4: all B*T ring indices are pairwise distinct, and at most ONE
            # token per request has grp_rem == ratio - 1 (even across 127->128 boundaries).
            B, T = md.num_decodes, md.spec_tokens
            ring_flat.index_copy_(0, ring_flat_idx.to(torch.int64), raw_k.to(ring.dtype))
            phys_block_bt = phys_block.view(B, T)
            phys_group_bt = phys_group.view(B, T)
            grp_rem_bt = grp_rem.view(B, T)
            grp_half_bt = grp_half.view(B, T)
            valid_bt = valid_tok.view(B, T)
            pos_bt = pos_1d_i32.view(B, T)

            commit_blk = torch.full((B, ), pad_block, dtype=torch.int32, device=ring.device)
            commit_grp = torch.full((B, ), pad_group, dtype=torch.int32, device=ring.device)
            commit_half = torch.zeros((B, ), dtype=torch.int32, device=ring.device)
            commit_fpos = torch.zeros((B, ), dtype=torch.int32, device=ring.device)
            any_commit_i32 = torch.zeros((B, ), dtype=torch.int32, device=ring.device)
            for t in range(T):
                is_c_i32 = (valid_bt[:, t] & (grp_rem_bt[:, t] == (ratio - 1))).to(torch.int32)
                not_c_i32 = 1 - is_c_i32
                commit_blk = is_c_i32 * phys_block_bt[:, t] + not_c_i32 * commit_blk
                commit_grp = is_c_i32 * phys_group_bt[:, t] + not_c_i32 * commit_grp
                commit_half = is_c_i32 * grp_half_bt[:, t] + not_c_i32 * commit_half
                first_pos_t = (pos_bt[:, t] - (ratio - 1)).clamp_min(0)
                commit_fpos = is_c_i32 * first_pos_t + not_c_i32 * commit_fpos
                any_commit_i32 = (any_commit_i32 + is_c_i32).clamp(0, 1)

            gather_idx = (
                (commit_blk * ring_cap + commit_half).unsqueeze(1) + offsets
            ).clamp(0, total_blocks * ring_cap - 1)
            group_keys = ring_flat.index_select(0, gather_idx.reshape(-1).to(torch.int64)).view(
                B, ratio, self.indexer.index_head_dim
            )
            pooled = self.indexer.k_layernorm(group_keys.mean(dim=1)).unsqueeze(1)
            pooled = hpu_apply_qsa_rope(self.rotary_emb, commit_fpos, pooled).squeeze(1)
            if total_blocks > 1:
                safe_cc_idx = (any_commit_i32 * commit_grp + (1 - any_commit_i32) * pad_group).clamp(
                    0, total_groups - 1
                )
                cc_flat.index_copy_(0, safe_cc_idx.to(torch.int64), pooled.to(cc.dtype))
            else:
                cc_idx = commit_grp.to(torch.int64)
                prev_cc = cc_flat.index_select(0, cc_idx)
                cc_new = torch.where((any_commit_i32 > 0).unsqueeze(-1), pooled.to(cc.dtype), prev_cc)
                cc_flat.index_copy_(0, cc_idx, cc_new)
        elif md.spec_tokens <= (ring_cap - ratio + 1):
            # T == 1 (including MTP draft steps) or T == 5 (k == 4):
            # With ring_cap == 8, all B*T ring writes are disjoint from earlier
            # committed halves, and unique commit tokens route non-commits to pad_group.
            ring_flat.index_copy_(0, ring_flat_idx.to(torch.int64), raw_k.to(ring.dtype))
            gather_idx = (
                (phys_block * ring_cap + grp_half).unsqueeze(1) + offsets
            ).clamp(0, total_blocks * ring_cap - 1)
            group_keys = ring_flat.index_select(0, gather_idx.reshape(-1).to(torch.int64)).view(
                num_tokens, ratio, self.indexer.index_head_dim
            )
            pooled = self.indexer.k_layernorm(group_keys.mean(dim=1)).unsqueeze(1)
            first_pos = (pos_1d_i32 - grp_rem).clamp_min(0)
            pooled = hpu_apply_qsa_rope(self.rotary_emb, first_pos, pooled).squeeze(1)
            commit = valid_tok & (grp_rem == (ratio - 1))
            if total_blocks > 1:
                commit_i32 = commit.to(torch.int32)
                safe_cc_idx = (commit_i32 * phys_group + (1 - commit_i32) * pad_group).clamp(
                    0, total_groups - 1
                )
                cc_flat.index_copy_(0, safe_cc_idx.to(torch.int64), pooled.to(cc.dtype))
            else:
                cc_idx = phys_group.to(torch.int64)
                prev_cc = cc_flat.index_select(0, cc_idx)
                cc_new = torch.where(commit.unsqueeze(-1), pooled.to(cc.dtype), prev_cc)
                cc_flat.index_copy_(0, cc_idx, cc_new)
        else:
            # General fallback for T > 5: step sequentially over T.
            B, T = md.num_decodes, md.spec_tokens
            raw_k_bt = raw_k.view(B, T, -1)
            ring_flat_idx_bt = ring_flat_idx.view(B, T)
            phys_block_bt = phys_block.view(B, T)
            phys_group_bt = phys_group.view(B, T)
            grp_rem_bt = grp_rem.view(B, T)
            grp_half_bt = grp_half.view(B, T)
            valid_bt = valid_tok.view(B, T)
            pos_bt = pos_1d_i32.view(B, T)
            for t in range(T):
                ring_flat.index_copy_(0, ring_flat_idx_bt[:, t].to(torch.int64), raw_k_bt[:, t].to(ring.dtype))
                gather_idx = (
                    (phys_block_bt[:, t] * ring_cap + grp_half_bt[:, t]).unsqueeze(1) + offsets
                ).clamp(0, total_blocks * ring_cap - 1)
                group_keys = ring_flat.index_select(0, gather_idx.reshape(-1).to(torch.int64)).view(
                    B, ratio, self.indexer.index_head_dim
                )
                pooled_t = self.indexer.k_layernorm(group_keys.mean(dim=1)).unsqueeze(1)
                first_pos_t = (pos_bt[:, t] - grp_rem_bt[:, t]).clamp_min(0)
                pooled_t = hpu_apply_qsa_rope(self.rotary_emb, first_pos_t, pooled_t).squeeze(1)
                commit_t = valid_bt[:, t] & (grp_rem_bt[:, t] == (ratio - 1))
                if total_blocks > 1:
                    c_i32 = commit_t.to(torch.int32)
                    safe_cc_idx = (c_i32 * phys_group_bt[:, t] + (1 - c_i32) * pad_group).clamp(
                        0, total_groups - 1
                    )
                    cc_flat.index_copy_(0, safe_cc_idx.to(torch.int64), pooled_t.to(cc.dtype))
                else:
                    cc_idx = phys_group_bt[:, t].to(torch.int64)
                    prev_cc = cc_flat.index_select(0, cc_idx)
                    cc_new = torch.where(commit_t.unsqueeze(-1), pooled_t.to(cc.dtype), prev_cc)
                    cc_flat.index_copy_(0, cc_idx, cc_new)

    def _forward_sparse_decode(
        self,
        hidden_states: torch.Tensor,
        rope_positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        md: HpuQwen4ExpForwardMetadata,
        reuse_indexer_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_indexer_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-graph-break inline compiled sparse QSA decode (>2048..1M ctx).

        Uses pure int32 index arithmetic (zero int32/int64 torch.where or
        masked_fill, zero 2-D int64 gather, zero host syncs, all ranks <= 4D)
        so the entire decode step compiles cleanly inside 6-layer decode groups
        and single-graph MTP drafter graphs on HPU.

        When ``reuse_indexer_state`` is provided (MTP draft steps 1..k-1), skips
        indexer query projection, Q norm/RoPE, full-context BMM scoring, and
        top-k selection; maintains key-only paged indexer cache updates and
        patches any newly completed 4-token group boundary in pure int32.
        """
        num_tokens = hidden_states.shape[0]
        device = hidden_states.device
        raw_md = md.raw_attn_metadata
        bt = md.qsa_block_table_dev
        assert bt is not None
        B = int(bt.shape[0])
        max_cols = int(bt.shape[1])
        toks_per_req = num_tokens // B

        # 1. 1-D positions (int32).
        positions_1d = hpu_qsa_positions_1d(rope_positions, num_tokens=num_tokens)
        pos_i32 = positions_1d[:num_tokens].to(torch.int32)

        # 2. Indexer Q/K projection (key-only when reusing indexer selection).
        nh = self.indexer.index_n_heads
        hd = self.indexer.index_head_dim
        if reuse_indexer_state is not None:
            k_w = getattr(self.indexer, "_index_k_weight", None)
            if k_w is not None and hidden_states.dtype == k_w.dtype:
                raw_k = torch.nn.functional.linear(hidden_states, k_w)
            else:
                projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
                raw_k = projected_qk[:, nh * hd:].reshape(
                    num_tokens, self.indexer.index_kv_heads, hd
                )[:, 0, :]
            q_idx = None
        else:
            projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
            q_idx, raw_keys = projected_qk.split(
                [nh * hd, self.indexer.index_kv_heads * hd],
                dim=-1,
            )
            q_idx = q_idx.reshape(num_tokens, nh, hd)
            raw_k = raw_keys.reshape(num_tokens, self.indexer.index_kv_heads, hd)[:, 0, :]
            q_idx = self.indexer.q_layernorm(q_idx.reshape(-1, hd)).reshape(num_tokens, nh, hd)
            q_idx = hpu_apply_qsa_rope(self.rotary_emb, positions_1d[:num_tokens], q_idx)

        # 3. Sync-free paged indexer ring + compressed cache update.
        self._update_paged_indexer_decode(raw_k, positions_1d, md, raw_md, num_tokens)

        # 4. Pure-int32 logical positions, per-row sequence lengths, and visible group counts.
        src = md.decode_total_seq_lens if md.decode_total_seq_lens is not None else md.seq_lens_tensor
        sl_i32 = src.reshape(-1).to(torch.int32) if (src is not None and src.numel() > 0) else None
        if sl_i32 is None:
            lp_i32 = pos_i32.clamp_min(0)
            if toks_per_req > 1:
                seq_lens_b = lp_i32.view(B, toks_per_req)[:, -1] + 1
            else:
                seq_lens_b = lp_i32[:B] + 1
        else:
            if toks_per_req > 1:
                if sl_i32.numel() >= num_tokens:
                    lp_i32 = (sl_i32[:num_tokens] - 1).clamp_min(0)
                    seq_lens_b = sl_i32[:num_tokens].view(B, toks_per_req)[:, -1].clamp_min(0)
                elif sl_i32.numel() >= B:
                    t_off = torch.arange(toks_per_req, device=device, dtype=torch.int32).unsqueeze(0)
                    lp_i32 = (sl_i32[:B].unsqueeze(1) - toks_per_req + t_off).clamp_min(0).reshape(num_tokens)
                    seq_lens_b = sl_i32[:B].clamp_min(0)
                else:
                    lp_i32 = pos_i32.clamp_min(0)
                    seq_lens_b = torch.ones((B, ), dtype=torch.int32, device=device)
                    n = int(sl_i32.numel())
                    seq_lens_b[:n] = sl_i32[:n].clamp_min(0)
            elif sl_i32.numel() >= num_tokens:
                lp_i32 = (sl_i32[:num_tokens] - 1).clamp_min(0)
                seq_lens_b = sl_i32[:B].clamp_min(0)
            else:
                lp_i32 = torch.zeros(num_tokens, dtype=torch.int32, device=device)
                n = int(sl_i32.numel())
                lp_i32[:n] = (sl_i32[:n] - 1).clamp_min(0)
                seq_lens_b = torch.ones((B, ), dtype=torch.int32, device=device)
                seq_lens_b[:min(n, B)] = sl_i32[:min(n, B)].clamp_min(0)

        if toks_per_req == 1:
            row_seq_lens_i32 = seq_lens_b
            req_of_tok = torch.arange(B, device=device, dtype=torch.int32)
        else:
            row_seq_lens_i32 = seq_lens_b.unsqueeze(1).expand(B, toks_per_req).reshape(num_tokens)
            req_of_tok = (
                torch.arange(B, device=device, dtype=torch.int32).unsqueeze(1).expand(B, toks_per_req).reshape(num_tokens)
            )

        cr = self.indexer.compress_ratio
        token_mask = md.get_token_mask(self.indexer.pad_slot_start)
        vis_raw = torch.minimum(
            torch.div(lp_i32 + 1, cr, rounding_mode="floor"),
            torch.div(row_seq_lens_i32, cr, rounding_mode="floor"),
        ).clamp_min(0)
        visible_i32 = token_mask.to(torch.int32) * vis_raw

        # 5. Single-shot whole-context MME BMM scoring, or reuse step-0 top-k selection.
        k = self.indexer.block_topk
        if reuse_indexer_state is not None:
            reused_best_idx, prev_visible_i32 = reuse_indexer_state
            reused_best_idx = reused_best_idx.to(torch.int32)
            prev_visible_i32 = prev_visible_i32.to(torch.int32)
            # Prepend newly completed 4-token group(s) (dropping lowest-scoring tail
            # slot(s)) in pure int32 so recent draft tokens are never dropped when
            # tail_count wraps back to 0, while avoiding 0-width slices for any k >= 1.
            # For short sequences in a mixed-length batch (visible_i32 <= k), select
            # [0..k-1] exactly; clamp against visible_i32 - 1 as defense-in-depth.
            patched_idx_i32 = reused_best_idx
            if k >= 2:
                d2 = ((visible_i32 > (prev_visible_i32 + 1)) & (visible_i32 > 1)).to(torch.int32).unsqueeze(1)
                g2 = (visible_i32 - 2).clamp_min(0).unsqueeze(1)
                shifted_2 = torch.cat((g2, patched_idx_i32[:, :-1]), dim=1)
                patched_idx_i32 = d2 * shifted_2 + (1 - d2) * patched_idx_i32
            d1 = ((visible_i32 > prev_visible_i32) & (visible_i32 > 0)).to(torch.int32).unsqueeze(1)
            g1 = (visible_i32 - 1).clamp_min(0).unsqueeze(1)
            shifted_1 = torch.cat((g1, patched_idx_i32[:, :-1]), dim=1) if k >= 2 else g1
            patched_idx_i32 = d1 * shifted_1 + (1 - d1) * patched_idx_i32

            use_all_i32 = (visible_i32 <= k).to(torch.int32).unsqueeze(1)
            all_idx_i32 = torch.arange(k, device=device, dtype=torch.int32).unsqueeze(0)
            best_idx_i32 = use_all_i32 * all_idx_i32 + (1 - use_all_i32) * patched_idx_i32
            max_valid_grp = (visible_i32 - 1).clamp_min(0).unsqueeze(1)
            best_idx_i32 = torch.minimum(best_idx_i32, max_valid_grp)
        else:
            assert q_idx is not None
            gpb = self.indexer.groups_per_block
            total_blocks = self.indexer.total_blocks
            max_vis_blocks = min(int(md.qsa_max_blocks), max_cols)
            max_vis_groups = max_vis_blocks * gpb
            cc = self.indexer.compressed_cache  # [total_blocks, gpb, hd] BF16
            q_bf16 = q_idx.to(cc.dtype).view(B, toks_per_req * nh, hd)

            if B * max_vis_blocks <= 16384:
                blk_ids = bt[:, :max_vis_blocks].to(torch.int32).clamp(0, total_blocks - 1).reshape(-1).to(torch.int64)
                keys_b = cc.index_select(0, blk_ids).view(B, max_vis_groups, hd)
                scores_b = torch.bmm(q_bf16, keys_b.transpose(1, 2)).float().view(num_tokens, nh, max_vis_groups)
                scores = torch.relu(scores_b).sum(dim=1)  # [num_tokens, max_vis_groups]
                col_i32 = torch.arange(max_vis_groups, device=device, dtype=torch.int32)
                scores = scores.masked_fill(col_i32.unsqueeze(0) >= visible_i32.unsqueeze(1), float("-inf"))
                best_idx_i32 = torch.topk(scores, k=k, dim=1).indices.to(torch.int32)
            else:
                min_sparse_blocks = (k + gpb - 1) // gpb
                blk_chunk = max(min_sparse_blocks, 16384 // B)
                row_base_i32 = torch.arange(num_tokens, device=device, dtype=torch.int32).unsqueeze(1)
                best_val_t: torch.Tensor | None = None
                best_idx_t: torch.Tensor | None = None
                for b0 in range(0, max_vis_blocks, blk_chunk):
                    b1 = min(b0 + blk_chunk, max_vis_blocks)
                    cb = b1 - b0
                    cg = cb * gpb
                    blk_ids = bt[:, b0:b1].to(torch.int32).clamp(0, total_blocks - 1).reshape(-1).to(torch.int64)
                    keys_b = cc.index_select(0, blk_ids).view(B, cg, hd)
                    scores_b = torch.bmm(q_bf16, keys_b.transpose(1, 2)).float().view(num_tokens, nh, cg)
                    scores = torch.relu(scores_b).sum(dim=1)
                    col_i32 = torch.arange(b0 * gpb, b1 * gpb, device=device, dtype=torch.int32)
                    scores = scores.masked_fill(col_i32.unsqueeze(0) >= visible_i32.unsqueeze(1), float("-inf"))
                    if best_val_t is None:
                        top = torch.topk(scores, k=k, dim=1)
                        best_val_t = top.values
                        best_idx_t = top.indices.to(torch.int32)
                    else:
                        assert best_idx_t is not None
                        merged_val = torch.cat((best_val_t, scores), dim=1)
                        merged_idx = torch.cat((best_idx_t, col_i32.unsqueeze(0).expand(num_tokens, cg)), dim=1)
                        top = torch.topk(merged_val, k=k, dim=1)
                        best_val_t = top.values
                        merged_w = k + cg
                        flat_top = (row_base_i32 * merged_w + top.indices.to(torch.int32)).reshape(-1).to(torch.int64)
                        best_idx_t = merged_idx.reshape(-1).index_select(0, flat_top).view(num_tokens, k)
                assert best_idx_t is not None
                best_idx_i32 = best_idx_t

        # 6. Pure-int32 plan expansion.
        sel_width = self.indexer.output_width
        complete_blocks = visible_i32.clamp(max=k)
        expanded_count = complete_blocks * cr
        tail_start = torch.div(lp_i32 + 1, cr, rounding_mode="floor") * cr
        tail_count = (lp_i32 + 1) - tail_start
        cols_i32 = torch.arange(sel_width, device=device, dtype=torch.int32)
        is_exp = cols_i32.unsqueeze(0) < expanded_count.unsqueeze(1)
        block_rank = torch.div(cols_i32, cr, rounding_mode="floor").clamp(max=k - 1)
        flat_pick = (
            torch.arange(num_tokens, device=device, dtype=torch.int32).unsqueeze(1) * k
            + block_rank.unsqueeze(0)
        ).reshape(-1).to(torch.int64)
        picked_blk = best_idx_i32.reshape(-1).index_select(0, flat_pick).view(num_tokens, sel_width)
        expanded_tok = picked_blk * cr + (cols_i32 % cr).unsqueeze(0)
        tail_offset = cols_i32.unsqueeze(0) - expanded_count.unsqueeze(1)
        is_tail = (
            (~is_exp)
            & (tail_offset >= 0)
            & (tail_offset < tail_count.unsqueeze(1))
            & (tail_offset < (cr - 1))
        )
        is_exp_i32 = is_exp.to(torch.int32)
        token_pos_i32 = (
            is_exp_i32 * expanded_tok + (1 - is_exp_i32) * (tail_start.unsqueeze(1) + tail_offset)
        ).clamp_min(0)
        is_token = (is_exp | is_tail) & token_mask.unsqueeze(1)

        # 7. Store main K/V rows (sync-free pure-int32 scratch-slot path).
        kc, vc = self.kv_cache
        slots_raw = raw_md.slot_mapping.reshape(-1)
        self._store_kv_rows(kc, vc, key, v, slots_raw, token_mask)

        # 8. Pure-int32 physical slot resolution + sparse paged attention.
        block_size = md.block_size
        logical_blk = torch.div(token_pos_i32, block_size, rounding_mode="floor").clamp(0, max_cols - 1)
        bt_flat_idx = (req_of_tok.unsqueeze(1) * max_cols + logical_blk).reshape(-1).to(torch.int64)
        page_bt = bt.reshape(-1).to(torch.int32).index_select(0, bt_flat_idx).view(num_tokens, sel_width)

        step_start = (row_seq_lens_i32 - toks_per_req).clamp_min(0)
        in_chunk = (token_pos_i32 >= step_start.unsqueeze(1)) & (token_pos_i32 <= lp_i32.unsqueeze(1))
        slots_i32 = slots_raw[:num_tokens].to(torch.int32)
        step_row = (
            (req_of_tok * toks_per_req).unsqueeze(1) + (token_pos_i32 - step_start.unsqueeze(1))
        ).clamp(0, num_tokens - 1)
        page_in = torch.div(
            slots_i32.index_select(0, step_row.reshape(-1).to(torch.int64)).view(num_tokens, sel_width),
            block_size,
            rounding_mode="floor",
        )
        use_in_i32 = (in_chunk & is_token).to(torch.int32)
        page_i32 = use_in_i32 * page_in + (1 - use_in_i32) * page_bt
        valid_slot_i32 = ((page_i32 >= 0) & is_token).to(torch.int32)
        slab_k = kc.reshape(kc.shape[0], -1)
        slab_v = vc.reshape(vc.shape[0], -1)
        max_slot = int(slab_k.shape[0]) - 1
        phys_slot_i32 = (
            valid_slot_i32 * (page_i32 * block_size + (token_pos_i32 % block_size))
        ).clamp(0, max_slot)

        is_fp8_kv = slab_k.dtype == torch.float8_e4m3fn
        use_hpu_fp8_cast = is_fp8_kv and slab_k.device.type == "hpu"
        query_3d = query.view(num_tokens, self.num_heads, self.head_dim)
        gate_3d = gate.reshape(num_tokens, self.num_heads, self.head_dim)
        if num_tokens <= 128:
            attn_out = _qsa_sparse_attend_chunk_impl(
                query_3d,
                gate_3d,
                slab_k,
                slab_v,
                phys_slot_i32,
                is_token,
                self.num_kv_heads,
                sel_width,
                self.scale,
                use_hpu_fp8_cast,
            )
        else:
            chunks = []
            for t0 in range(0, num_tokens, 128):
                t1 = min(t0 + 128, num_tokens)
                chunks.append(
                    _qsa_sparse_attend_chunk_impl(
                        query_3d[t0:t1],
                        gate_3d[t0:t1],
                        slab_k,
                        slab_v,
                        phys_slot_i32[t0:t1],
                        is_token[t0:t1],
                        self.num_kv_heads,
                        sel_width,
                        self.scale,
                        use_hpu_fp8_cast,
                    )
                )
            attn_out = torch.cat(chunks, dim=0)
        output, _ = self.o_proj(attn_out.reshape(num_tokens, -1))
        if return_indexer_state:
            return output, best_idx_i32, visible_i32
        return output

    @torch.compiler.disable
    def _forward_sparse_or_prefill(
        self,
        hidden_states: torch.Tensor,
        positions_1d: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        md: HpuQwen4ExpForwardMetadata,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        # Fast causal SDPA prefill path: when ctx0 == 0 and qlen <= indexer_budget
        # (2048), QSA selects 100% of causal prefix tokens. Avoids 128x2051 top-k
        # scan and FP32 einsum (~60x faster QSA prefill).
        if md.is_prompt and md.ctx0 == 0 and md.qlen <= self.indexer.token_topk:
            qlen = md.qlen
            kc, vc = self.kv_cache
            slots = md.slot_mapping.reshape(-1).to(torch.long)
            self._store_kv_rows(kc, vc, key, v, slots, md.token_mask)

            # Maintain paged indexer side-cache if >2048 context is reachable.
            if self.max_model_len > self.indexer.token_topk and qlen > 0 and self.indexer.total_blocks > 0:
                k_w = getattr(self.indexer, "_index_k_weight", None)
                if k_w is not None and hidden_states.dtype == k_w.dtype:
                    raw_k = torch.nn.functional.linear(hidden_states[:qlen], k_w)
                else:
                    projected_qk, _ = self.indexer.index_qk_proj(hidden_states[:qlen])
                    raw_k = projected_qk[:, self.indexer.index_n_heads * self.indexer.index_head_dim:]
                    raw_k = raw_k.view(qlen, self.indexer.index_kv_heads, self.indexer.index_head_dim)[:, 0, :]
                ratio = self.indexer.compress_ratio
                attn_block_size = self.indexer.attn_block_size
                ring_cap = self.indexer.ring_cap
                total_blocks = self.indexer.total_blocks
                total_groups = total_blocks * self.indexer.groups_per_block
                total_kv_slots = total_blocks * attn_block_size
                cc_flat = self.indexer.compressed_cache.view(-1, self.indexer.index_head_dim)
                ring_flat = self.indexer.raw_key_ring.view(-1, self.indexer.index_head_dim)
                q_slots = slots[:qlen].clamp(0, total_kv_slots - 1)
                n_full = qlen // ratio
                if n_full > 0:
                    pooled = raw_k[:n_full * ratio].view(n_full, ratio, self.indexer.index_head_dim).mean(dim=1)
                    pooled = self.indexer.k_layernorm(pooled).unsqueeze(1)
                    first_idx = torch.arange(n_full, device=hidden_states.device, dtype=torch.int64) * ratio
                    first_pos = positions_1d[first_idx].to(torch.int64)
                    pooled = hpu_apply_qsa_rope(self.rotary_emb, first_pos, pooled).squeeze(1)
                    phys_groups = torch.div(q_slots[first_idx], ratio, rounding_mode="floor").clamp(0, total_groups - 1)
                    cc_flat.index_copy_(0, phys_groups, pooled.to(cc_flat.dtype))
                rem = qlen % ratio
                if rem > 0:
                    tail_idx = n_full * ratio + torch.arange(rem, device=hidden_states.device, dtype=torch.int64)
                    tail_slots = q_slots[tail_idx]
                    tail_blk = torch.div(tail_slots, attn_block_size, rounding_mode="floor").clamp(0, total_blocks - 1)
                    tail_ring = tail_slots % ring_cap
                    ring_flat.index_copy_(
                        0,
                        tail_blk * ring_cap + tail_ring,
                        raw_k[n_full * ratio:].to(ring_flat.dtype),
                    )

            q_4d = query[:qlen].view(1, qlen, self.num_heads, self.head_dim).transpose(1, 2)
            k_4d = key[:qlen].view(1, qlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_4d = v[:qlen].view(1, qlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if self.num_heads != self.num_kv_heads:
                rep = self.num_heads // self.num_kv_heads
                k_4d = k_4d.repeat_interleave(rep, dim=1)
                v_4d = v_4d.repeat_interleave(rep, dim=1)
            sdpa_out = torch.nn.functional.scaled_dot_product_attention(
                q_4d, k_4d, v_4d, is_causal=True
            ).transpose(1, 2).reshape(qlen, self.q_size)
            gated = (sdpa_out.float() * torch.sigmoid(gate[:qlen].reshape(qlen, self.q_size).float())).to(query.dtype)
            out_full = torch.zeros(num_tokens, self.q_size, dtype=query.dtype, device=query.device)
            out_full[:qlen] = gated
            output, _ = self.o_proj(out_full)
            return output

        logical_positions = md.logical_positions(positions_1d)
        seq_lens = md.seq_lens_per_request(positions_1d)
        projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        plan = self.indexer(
            projected_qk,
            positions_1d,
            md,
            logical_positions,
            seq_lens,
        )

        # Store the main K/V rows via slot_mapping (real rows only; sync-free in decode).
        kc, vc = self.kv_cache
        slots = md.slot_mapping.reshape(-1).to(torch.long)
        pad_slot_start = self.indexer.pad_slot_start if self.indexer.total_blocks > 1 else None
        token_mask = md.get_token_mask(pad_slot_start)
        self._store_kv_rows(kc, vc, key, v, slots, token_mask)

        query_3d = query.view(-1, self.num_heads, self.head_dim)
        attn_out = hpu_qsa_sparse_paged_attention(
            query_3d,
            kc,
            vc,
            plan,
            md,
            logical_positions,
            seq_lens,
            gate,
            self.num_kv_heads,
            md.block_size,
        )
        output, _ = self.o_proj(attn_out.reshape(num_tokens, -1))
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        prequant_f8: torch.Tensor | None = None,
        prequant_scale: torch.Tensor | None = None,
        reuse_indexer_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_indexer_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        num_tokens = hidden_states.shape[0]
        if prequant_f8 is not None and prequant_scale is not None:
            qkv_in: torch.Tensor | QuantizedActivation = QuantizedActivation(
                data=prequant_f8,
                scale=prequant_scale,
                orig_dtype=hidden_states.dtype,
                orig_shape=hidden_states.shape,
                quant_key=kFp8DynamicTokenSym,
            )
        else:
            qkv_in = hidden_states
        qkv, _ = self.qkv_proj(qkv_in)
        # Preserve 3D M-RoPE positions for multimodal inputs; keep native int32
        # on HPU to avoid pass_CastInt64ToInt32 miscompilation on -1-padded inputs.
        rope_positions = positions.clamp_min(0)
        if (
            self._use_tpc_qkv_norm_rope
            and qkv.device.type == "hpu"
            and qkv.dtype == torch.bfloat16
            and self.q_norm.weight.dtype == torch.bfloat16
            and self.k_norm.weight.dtype == torch.bfloat16
        ):
            qkv_2d = qkv.reshape(num_tokens, -1).contiguous()
            pos_i32 = rope_positions.to(torch.int32)
            if pos_i32.ndim == 3 and pos_i32.shape[0] == 3 and pos_i32.shape[1] * pos_i32.shape[2] == num_tokens:
                pos_3d = pos_i32.reshape(3, num_tokens).contiguous()
            elif pos_i32.ndim == 2 and pos_i32.shape[0] == 3 and pos_i32.shape[1] == num_tokens:
                pos_3d = pos_i32.contiguous()
            else:
                pos_3d = pos_i32.reshape(1, num_tokens).expand(3, num_tokens).contiguous()
            cos_sin_bf16 = self.rotary_emb._match_cos_sin_cache_dtype(qkv_2d).contiguous()  # noqa: SLF001
            query, key, v, gate = torch.ops.custom_op.qwen4_qsa_qkv_norm_rope(
                qkv_2d,
                self.q_norm.weight.contiguous(),
                self.k_norm.weight.contiguous(),
                pos_3d,
                cos_sin_bf16,
                self._qkv_norm_eps,
                self.num_heads,
                self.num_kv_heads,
                self._mrope_s1,
                self._mrope_s2,
            )
        else:
            q, k, v, gate = self._split_qkv_gate(qkv)
            query = self.q_norm(q.view(-1, self.num_heads, self.head_dim))
            key = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim))
            query, key = self.rotary_emb(
                rope_positions,
                query.reshape(-1, self.q_size),
                key.reshape(-1, self.kv_size),
            )

        md = _get_hpu_metadata(num_tokens)
        if md is None:
            # Profiling / dummy runs: zero output, no cache writes.
            zero_out = torch.zeros(
                num_tokens,
                self.hidden_size,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            if return_indexer_state:
                return zero_out, None, None
            return zero_out

        # Fast static-shape decode path: when every active request has <=
        # indexer_budget (2048) tokens, QSA selects 100% of tokens, so HPU
        # native flat_pa is mathematically exact with zero host syncs.
        raw_md = md.raw_attn_metadata
        has_qsa_bt = getattr(raw_md, "qsa_block_table_dev", None) is not None
        dense_budget_ok = (
            self.max_model_len <= self.indexer.token_topk
            or md.qsa_dense_decode_ok
            or (
                not has_qsa_bt
                and raw_md.block_list is not None
                and int(raw_md.block_list.shape[0]) * md.block_size <= self.indexer.token_topk
            )
        )
        can_dense_pa = (
            not md.is_prompt
            and raw_md.block_list is not None
            and raw_md.block_mapping is not None
            and raw_md.attn_bias is not None
            and raw_md.block_groups is not None
            and dense_budget_ok
        )
        if can_dense_pa:
            kc, vc = self.kv_cache
            # Maintain paged indexer side-cache for BOTH main model (10 QSA layers)
            # AND MTP drafter (1 QSA layer, state_indices=None) using slot_mapping.
            if self.max_model_len > self.indexer.token_topk and self.indexer.total_blocks > 0:
                positions_1d = hpu_qsa_positions_1d(rope_positions, num_tokens=num_tokens)
                k_w = getattr(self.indexer, "_index_k_weight", None)
                if k_w is not None and hidden_states.dtype == k_w.dtype:
                    raw_k = torch.nn.functional.linear(hidden_states, k_w)
                else:
                    projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
                    raw_k = projected_qk[:, self.indexer.index_n_heads * self.indexer.index_head_dim:]
                    raw_k = raw_k.view(num_tokens, self.indexer.index_kv_heads, self.indexer.index_head_dim)[:, 0, :]
                self._update_paged_indexer_decode(raw_k, positions_1d, md, raw_md, num_tokens)

            slot_mapping = raw_md.slot_mapping.reshape(-1)
            key_3d = key.view(-1, self.num_kv_heads, self.head_dim)
            val_3d = v.view(-1, self.num_kv_heads, self.head_dim)
            kc = self.k_cache(key_3d, kc, slot_mapping, scales=None, block_size=md.block_size, is_prompt=False)
            vc = self.v_cache(val_3d, vc, slot_mapping, scales=None, block_size=md.block_size, is_prompt=False)
            attn_out = HPUPagedAttention.forward_decode(
                query=query.view(num_tokens, 1, self.q_size),
                key_cache=kc,
                value_cache=vc,
                block_list=raw_md.block_list,
                block_mapping=raw_md.block_mapping,
                block_bias=raw_md.attn_bias,
                block_groups=raw_md.block_groups,
                block_size=md.block_size,
                scale=self.scale,
                matmul_qk_op=self.matmul_qk,
                position_bias=None,
                matmul_av_op=self.matmul_av,
                batch2block_matmul_op=self.batch2block_matmul,
                block2batch_matmul_op=self.block2batch_matmul,
                keys_fetch_func=self.k_cache.fetch_from_cache,
                values_fetch_func=self.v_cache.fetch_from_cache,
                sinks=None,
                k_scales=None,
                v_scales=None,
            )
            attn_out = (attn_out.reshape(num_tokens, -1).float() *
                        torch.sigmoid(gate.reshape(num_tokens, -1).float())).to(query.dtype)
            output, _ = self.o_proj(attn_out)
            if return_indexer_state:
                return output, None, None
            return output

        bt = md.qsa_block_table_dev
        gpb = self.indexer.groups_per_block
        min_sparse_blocks = (self.indexer.block_topk + gpb - 1) // gpb
        can_sparse_decode = (
            self._compile_sparse_qsa
            and not md.is_prompt
            and bt is not None
            and bt.dim() == 2
            and bt.shape[0] > 0
            and bt.shape[1] >= min_sparse_blocks
            and md.qsa_max_blocks >= min_sparse_blocks
            and num_tokens % int(bt.shape[0]) == 0
            and self.indexer.total_blocks > 1
            and raw_md.slot_mapping is not None
            and raw_md.slot_mapping.numel() >= num_tokens
        )
        if can_sparse_decode:
            return self._forward_sparse_decode(
                hidden_states,
                rope_positions,
                query,
                key,
                v,
                gate,
                md,
                reuse_indexer_state=reuse_indexer_state,
                return_indexer_state=return_indexer_state,
            )

        positions_1d = hpu_qsa_positions_1d(rope_positions, num_tokens=num_tokens)
        output = self._forward_sparse_or_prefill(hidden_states, positions_1d, query, key, v, gate, md)
        if return_indexer_state:
            return output, None, None
        return output


# ---------------------------------------------------------------------------
# PLE (n-gram position-learning enhancement) layer
# ---------------------------------------------------------------------------


class HpuQwen4ExpPLENorm(nn.Module):
    """Grouped Gemma-style RMSNorm over H-sized streams (per-branch affine)."""

    def __init__(self, hc_hidden_size: int, eps: float, hidden_size: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        assert hc_hidden_size % hidden_size == 0
        self.eps = eps
        self.group_size = hidden_size
        self.weight = nn.Parameter(torch.zeros(hc_hidden_size, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        grouped = x.float().unflatten(-1, (x.shape[-1] // self.group_size, self.group_size))
        variance = grouped.square().mean(-1, keepdim=True)
        normalized = grouped * torch.rsqrt(variance + self.eps)
        # Flatten back to the [*, HC*H] layout BEFORE the affine so the
        # [HC*H] weight indexes the same positions as the upstream kernel
        # (offs = s * H + lanes).
        normalized = normalized.flatten(-2)
        return (normalized * (1.0 + self.weight.float().unsqueeze(0))).to(input_dtype)


class HpuQwen4ExpNGramEmbedding(nn.Module):
    """Device-resident n-gram table with the upstream hashing layout.

    The checkpoint stores the [org_vocab, head_dim] FP8 table split into
    ``split_ngram_parts`` (128) sequential row shards plus one global BF16
    weight_scale.  At load the shards are copied into ``self.weight``
    (vocab-row-parallel across TP ranks; this rank owns rows
    [rank_row_start, rank_row_end)).  Ids are computed exactly as the
    upstream pure-torch fallback (nvidia/ngram_embedding.py) and adjusted
    by the rank offset before the local embedding lookup.
    """

    def __init__(
        self,
        config: Any,
        embedding_dim: int,
        ple_dense_layer_id: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.ple_dense_layer_id = int(ple_dense_layer_id)
        self.embedding_dim = embedding_dim
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        assert embedding_dim % self.ngram_heads == 0
        self.head_dim = embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.unigram_vocab_size = int(config.vocab_size)
        # Default matches the shipped checkpoints (docstring above); the
        # tiling in copy_shard_ derives its step from this value, so a
        # mismatched default would silently mis-place shard rows.
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 128))
        vocab_base = int(config.ngram_vocab_size_base)
        divisor = int(config.make_ngram_vocab_size_divisible_by)
        self.num_shards = self.split_ngram_parts

        sizes, offsets, total = self._vocab_layout(vocab_base)
        self.org_vocab_size = total
        padded = ((total + divisor - 1) // divisor) * divisor
        self.padded_vocab_size = padded
        self.register_buffer("layer_multipliers", torch.zeros(self.ngram_size, dtype=torch.int64), persistent=True)
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(sizes, dtype=torch.int64), persistent=True)
        self.register_buffer("ngram_heads_offsets", torch.tensor(offsets, dtype=torch.int64), persistent=True)
        self.tp_rank = 0
        self.tp_size = 1
        try:
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )
            self.tp_rank = get_tensor_model_parallel_rank()
            self.tp_size = get_tensor_model_parallel_world_size()
        except Exception:  # pragma: no cover - pre-init fallback
            pass
        rows_per_rank = (padded + self.tp_size - 1) // self.tp_size
        self.rank_row_start = self.tp_rank * rows_per_rank
        self.rank_row_end = min(self.rank_row_start + rows_per_rank, padded)
        # Rank-local device-resident storage: the FP8 table is large, so
        # it is split across ranks and each rank keeps only its row slice
        # device-resident.  The parameter holds ONLY this rank's row
        # range, in rank-local coordinates —
        # the same VocabParallelEmbedding-style split as upstream's
        # ETP-sharded PLEVocabParallelEmbedding.  The lookup
        # (``forward``) already works in rank-local coordinates.
        #
        # The rows are stored as uint8, not float8_e4m3fn: raw FP8 storage
        # cannot ride the standard device-movement paths on this stack
        # (both construction-under-target-device and the whole-model
        # ``.to('hpu')`` leave it host-resident; the plugin carries the
        # same reinterpreting-view workaround for KV swaps in
        # platform.py ``insert_blocks_to_device``).  uint8 storage makes
        # the table an ordinary device-resident parameter so KV-pool
        # profiling accounts for it; ``forward`` views it back to
        # float8_e4m3fn at gather time and ``copy_shard_`` reinterprets
        # (never value-casts) the FP8 checkpoint bytes on the way in.
        local_rows = self.rank_row_end - self.rank_row_start
        weight = ModelWeightParameter(
            data=torch.empty(local_rows, self.head_dim, dtype=torch.uint8),
            input_dim=0,
            output_dim=1,
            # The n-gram table never loads through the generic weight
            # loader: the checkpoint shards it row-wise and this port's
            # loader routes the shards through ``copy_shard_`` (see
            # ``load_weights``).  ``weight_loader`` is a required argument
            # of ``BasevLLMParameter.__init__`` at the pinned commit, so
            # provide a stub that fails loudly if anything ever calls it
            # instead of silently dropping a shard.
            weight_loader=self._reject_shard_load,
        )
        self.weight = weight
        self.weight_scale = nn.Parameter(torch.ones(1, dtype=torch.bfloat16), requires_grad=False)
        logger.info(
            "HpuQwen4ExpNGramEmbedding %s: heads=%d head_dim=%d "
            "padded_vocab=%d tp=[%d:%d)/%d",
            prefix,
            self.ngram_heads,
            self.head_dim,
            padded,
            self.rank_row_start,
            self.rank_row_end,
            self.tp_size,
        )

    def _vocab_layout(self, vocab_base: int) -> tuple[list[int], list[int], int]:
        sizes: list[int] = []
        offsets: list[int] = []
        offset = 0
        for local_head in range(self.ngram_heads):
            global_head = self.ple_dense_layer_id * self.ngram_heads + local_head
            size = self._nth_prime_after(vocab_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(offset)
            offset += size
        return sizes, offsets, offset

    @staticmethod
    def _nth_prime_after(start: int, count: int) -> int:

        def is_prime(value: int) -> bool:
            if value < 2:
                return False
            for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
                if value % prime == 0:
                    return value == prime
            exponent = value - 1
            shifts = 0
            while exponent % 2 == 0:
                exponent //= 2
                shifts += 1
            for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
                if base % value == 0:
                    continue
                witness = pow(base, exponent, value)
                if witness in (1, value - 1):
                    continue
                for _ in range(shifts - 1):
                    witness = pow(witness, 2, value)
                    if witness == value - 1:
                        break
                else:
                    return False
            return True

        prime = int(start)
        for _ in range(count):
            candidate = prime + 1
            if candidate <= 2:
                prime = 2
                continue
            if candidate % 2 == 0:
                candidate += 1
            while not is_prime(candidate):
                candidate += 2
            prime = candidate
        return prime

    @staticmethod
    def _reject_shard_load(*args: Any, **kwargs: Any) -> None:
        """Weight-loader stub for the n-gram table (see ``__init__``)."""
        raise RuntimeError("HpuQwen4ExpNGramEmbedding weight must be loaded via "
                           "copy_shard_ (checkpoint row-shards), not the generic "
                           "weight loader.")

    def copy_shard_(self, shard_index: int, weight: torch.Tensor, *, halve_fp8: bool = False) -> None:
        """Copy one sequential checkpoint row-shard into this rank's rows.

        The checkpoint shards tile the ORIGINAL row space with shard i
        covering rows ``[i * ceil(org_vocab / num_shards),
        i * ceil(...) + rows_in_shard)`` (upstream
        nvidia/ngram_embedding.py shard_size + common/ple.py
        compute_ple_shard_overlap at the shipped pin).  The shards are
        DISJOINT (verified on-device: no tail bleed exists — the old
        "2 * head_dim bleed" assumption was wrong) and the per-shard
        step is CEIL, not floor: with org_vocab=320,001,446 and 128
        shards each shard ships 2,500,012 rows but the floor step is
        2,500,011, so the floor mapping displaced every shard i>=1 by
        i rows and left the final 37 org rows unwritten — a silent
        deterministic-garbage defect.

        When ``halve_fp8=True`` (Gaudi2 fp8_143 where IEEE E4M3 bytes
        ``0x78..0x7e``/``0xf8..0xfe`` decode as +/-Inf/NaN), each IEEE FP8
        shard is halved bit-exact via ``hpu_ops._halve_fp8`` so all values
        lie in ``[-224, +224]`` while ``weight_scale`` is doubled by 2x.
        """
        shard_full = (self.org_vocab_size + self.num_shards - 1) // self.num_shards
        start = shard_index * shard_full
        end = min(start + weight.shape[0], self.org_vocab_size)
        table = self.weight.data
        lo = max(start, self.rank_row_start)
        hi = min(end, self.rank_row_end)
        if hi > lo:
            src = weight[lo - start:hi - start]
            dst = table[lo - self.rank_row_start:hi - self.rank_row_start]
            # Reinterpret FP8 bytes, don't value-cast: the table stores
            # uint8 bytes that are float8_e4m3fn rows viewed at gather
            # time.  ``src.view(torch.uint8)`` is exact for any fp8
            # source; a value cast would zero-clip every negative-
            #-exponent byte.  Forward paths that hand us raw uint8
            # shards copy straight through.
            if halve_fp8 and src.dtype == torch.float8_e4m3fn:
                import vllm_gaudi.extension.ops as hpu_ops
                src = hpu_ops._halve_fp8(src, dst.device).view(torch.uint8)
            elif src.dtype != dst.dtype and src.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                src = src.view(torch.uint8)
            dst.copy_(src)

    @torch.compiler.disable
    def compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        """Torch port of the upstream pure-torch n-gram id fallback."""
        input_ids = input_ids.reshape(-1).to(torch.int64)
        num_reqs = query_start_loc.numel() - 1
        num_tokens = input_ids.shape[0]
        device = input_ids.device
        positions = torch.arange(num_tokens, device=device, dtype=torch.int64)
        packed = torch.full((num_reqs, num_tokens), self.eos_token_id, device=device, dtype=torch.int64)
        request_indices = torch.searchsorted(query_start_loc.to(torch.int64), positions, right=True) - 1
        request_indices = request_indices.clamp(max=num_reqs - 1)
        columns = (positions - query_start_loc.to(torch.int64)[request_indices]).clamp(0, packed.shape[1] - 1)
        packed[request_indices, columns] = input_ids
        ngram_context = ngram_context[:num_reqs].to(device=device, dtype=torch.int64)

        context = torch.cat([ngram_context, packed], dim=-1)
        seq_len = context.shape[1]
        pos_2d = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(0)
        eos_positions = torch.where(context == self.eos_token_id, pos_2d.expand_as(context), -1)
        prev_eos = torch.cat([eos_positions.new_full(
            (num_reqs, 1), -1), eos_positions.cummax(dim=1).values[:, :-1]],
                             dim=1)
        position_in_segment = pos_2d - prev_eos - 1

        shifted = [context]
        for shift in range(1, self.ngram_size):
            source = pos_2d - shift
            gather = source.clamp_min(0).expand(num_reqs, -1)
            # Advanced indexing, not context.gather(1, ...): 2-D gather with
            # an int64 source does not lower on this synapse bridge.
            shifted_tok = context[torch.arange(num_reqs, device=device).unsqueeze(1), gather]
            valid = (source.expand(num_reqs, -1) >= 0) & (position_in_segment >= shift)
            shifted.append(torch.where(valid, shifted_tok, torch.full_like(shifted_tok, self.eos_token_id)))
        adjusted_columns = columns + self.ngram_size - 1
        id_blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for index in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[index] * self.layer_multipliers[index])
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            ids = torch.remainder(mixed.unsqueeze(-1), sizes) + offsets
            id_blocks.append(ids[request_indices, adjusted_columns])
        return torch.cat(id_blocks, dim=-1)

    def compute_ngram_ids_decode(
        self,
        flat_ids: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        """Static-shape, zero-sync decode n-gram id hash for 1 token per request."""
        tok = flat_ids.reshape(-1).to(torch.int64)  # [B]
        ctx = ngram_context.to(device=tok.device, dtype=torch.int64)  # [B, W] where W = ngram_size - 1
        eos = self.eos_token_id
        # shifted[0] = current token; shifted[s] = token s steps back within segment (else eos).
        shifted = [tok]
        alive = tok != eos
        for s in range(1, self.ngram_size):
            prev_tok = ctx[:, self.ngram_size - 1 - s]
            valid = alive & (prev_tok != eos)
            shifted.append(torch.where(valid, prev_tok, torch.full_like(prev_tok, eos)))
            alive = valid
        id_blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for index in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[index] * self.layer_multipliers[index])
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            id_blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes) + offsets)
        return torch.cat(id_blocks, dim=-1)

    def _lookup_ids(self, ids: torch.Tensor) -> torch.Tensor:
        rows_per_rank = self.rank_row_end - self.rank_row_start
        table = self.weight
        if table.dtype == torch.uint8:
            table = table.view(torch.float8_e4m3fn)
        if self.tp_size == 1:
            local_ids = ids.clamp(0, max(rows_per_rank - 1, 0))
            raw = table.index_select(0, local_ids.reshape(-1)).reshape(*local_ids.shape, self.head_dim)
            rows = raw.to(torch.float32) * self.weight_scale.float()
            return rows.flatten(-2).to(torch.bfloat16)
        local_ids = ids - self.rank_row_start
        within = (local_ids >= 0) & (local_ids < rows_per_rank)
        local_ids = local_ids.clamp(0, max(rows_per_rank - 1, 0))
        raw = table.index_select(0, local_ids.reshape(-1)).reshape(*local_ids.shape, self.head_dim)
        local_rows = raw.to(torch.float32) * self.weight_scale.float()
        local_rows = torch.where(within.unsqueeze(-1), local_rows, torch.zeros_like(local_rows))
        rows = tensor_model_parallel_all_reduce(local_rows)
        return rows.flatten(-2).to(torch.bfloat16)

    @torch.compiler.disable
    def forward(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        if query_start_loc is None:
            ids = self.compute_ngram_ids_decode(input_ids, ngram_context)
        else:
            ids = self.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
        return self._lookup_ids(ids)


class HpuQwen4ExpPLELayer(nn.Module):
    """Position-learning enhancement: n-gram MLP + gated dilated short conv.

    Per-request state (conv history and n-gram trailing tokens) is keyed by
    the GDN state slot, exactly like the QSA side caches.  Conv semantics
    follow ops/ple.py: taps at h = within + dilation*k, state read iff
    h <= STATE_LEN-1 (and has_init), output = gated + silu(conv) then the
    outer residual; decode rolls the state ring by one; prefill writeback
    takes the last STATE_LEN of (old state tail + chunk) with fresh-request
    zero-fill.
    """

    def __init__(
        self,
        config: Any,
        vllm_config: VllmConfig,
        layer_idx: int,
        ple_dense_layer_id: int,
        num_slots: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ple_dense_layer_id = ple_dense_layer_id
        self.hidden_size = int(config.hidden_size)
        self.hc_count = int(config.hc_count)
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.short_conv_dilation = int(config.ngram_size)
        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation
        self.ngram_context_len = max(int(config.ngram_size) - 1, 0)
        self.eps = float(config.rms_norm_eps)
        self.eos_token_id = int(config.eos_token_id)

        self.ple_embedding = HpuQwen4ExpNGramEmbedding(
            config,
            int(config.ple_embed_dim),
            ple_dense_layer_id,
            prefix=f"{prefix}.ple_embedding",
        )
        # The PLE cache is TP-replicated, so this merged projection is too.
        self.kv_proj = MergedColumnParallelLinear(
            int(config.ple_embed_dim),
            [self.hc_hidden_size, self.hidden_size],
            bias=False,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=None,  # PLE projections stay BF16 in the checkpoint
            prefix=f"{prefix}.kv_proj",
            disable_tp=True,
        )
        norm_args = (self.hc_hidden_size, self.eps, self.hidden_size, vllm_config.model_config.dtype)
        self.norm_key = HpuQwen4ExpPLENorm(*norm_args)
        self.norm_query = HpuQwen4ExpPLENorm(*norm_args)
        self.norm_conv = HpuQwen4ExpPLENorm(*norm_args)
        self.conv1d = nn.Conv1d(
            self.hc_hidden_size,
            self.hc_hidden_size,
            self.conv_kernel_size,
            groups=self.hc_hidden_size,
            padding=0,
            dilation=self.short_conv_dilation,
            bias=False,
            dtype=torch.bfloat16,
        )
        nn.init.zeros_(self.conv1d.weight)
        self.conv1d.weight._no_reinit = True  # type: ignore[attr-defined]

        self.num_slots = num_slots
        self._replay_stride: int = 1
        self._conv_rewind_k: int = 0
        self._prefix_caching: bool = False
        self.register_buffer(
            "conv_state",
            torch.zeros(num_slots, self.hc_hidden_size, self.conv_state_len, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "ngram_history",
            torch.full((num_slots, self.ngram_context_len), self.eos_token_id, dtype=torch.int64),
            persistent=False,
        )
        self.prefix = prefix
        logger.info(
            "HpuQwen4ExpPLELayer %s: slots=%d conv_state_len=%d hc_hidden=%d",
            prefix,
            num_slots,
            self.conv_state_len,
            self.hc_hidden_size,
        )

    def resize_state_cache(
        self,
        num_slots: int,
        *,
        max_spec_k: int = 0,
        use_conv_rewind: bool = False,
        prefix_caching: bool = False,
    ) -> None:
        """Resize PLE conv_state and ngram_history to match the Mamba/GDN block pool."""
        device = self.conv_state.device
        rewind_k = int(max_spec_k) if (use_conv_rewind and max_spec_k > 0) else 0
        conv_width = self.conv_state_len + rewind_k
        ngram_width = self.ngram_context_len + rewind_k
        self.num_slots = int(num_slots)
        self._conv_rewind_k = rewind_k
        self._prefix_caching = bool(prefix_caching)
        if use_conv_rewind or prefix_caching:
            self._replay_stride = 1
        if (
            self.conv_state.shape != (self.num_slots, self.hc_hidden_size, conv_width)
            or self.ngram_history.shape != (self.num_slots, ngram_width)
        ):
            self.conv_state = torch.zeros(
                self.num_slots,
                self.hc_hidden_size,
                conv_width,
                dtype=torch.bfloat16,
                device=device,
            )
            self.ngram_history = torch.full(
                (self.num_slots, ngram_width),
                self.eos_token_id,
                dtype=torch.int64,
                device=device,
            )
        logger.info(
            "HpuQwen4ExpPLELayer %s resized: slots=%d conv_width=%d (rewind_k=%d) prefix_caching=%s",
            self.prefix,
            self.num_slots,
            conv_width,
            rewind_k,
            self._prefix_caching,
        )

    def copy_state_blocks(self, src_blocks: torch.Tensor, dst_blocks: torch.Tensor) -> None:
        """Copy full PLE conv_state and ngram_history rows for CoW or block handoff."""
        if src_blocks.numel() == 0:
            return
        pad_slot = self.num_slots - 1
        src = src_blocks.to(device=self.conv_state.device, dtype=torch.int64).clamp(0, pad_slot)
        dst = dst_blocks.to(device=self.conv_state.device, dtype=torch.int64).clamp(0, pad_slot)
        self.conv_state.index_copy_(0, dst, self.conv_state.index_select(0, src))
        if self.ngram_history.shape[1] > 0:
            self.ngram_history.index_copy_(0, dst, self.ngram_history.index_select(0, src))

    def copy_boundary_state(
        self,
        src_blocks: torch.Tensor,
        dst_blocks: torch.Tensor,
        bias_t: torch.Tensor,
    ) -> None:
        """Rewind PLE conv_state and ngram_history to spec offset ``bias_t`` and commit into ``dst_blocks``."""
        if src_blocks.numel() == 0:
            return
        dev = self.conv_state.device
        pad_slot = self.num_slots - 1
        src = src_blocks.to(device=dev, dtype=torch.int64).clamp(0, pad_slot)
        dst = dst_blocks.to(device=dev, dtype=torch.int64).clamp(0, pad_slot)
        k = self._conv_rewind_k
        win = self.conv_state_len
        w = self.ngram_context_len
        if k <= 0:
            self.copy_state_blocks(src, dst)
            return
        off = bias_t.reshape(-1).to(device=dev, dtype=torch.int32).clamp(0, k)
        conv_src = self.conv_state.index_select(0, src)  # [N, C, win + k]
        conv_rewound = conv_src[:, :, :win]
        for offset in range(1, k + 1):
            conv_rewound = torch.where(
                (off == offset).view(-1, 1, 1),
                conv_src[:, :, offset:offset + win],
                conv_rewound,
            )
        dst_conv = self.conv_state.index_select(0, dst)
        self.conv_state.index_copy_(0, dst, torch.cat([dst_conv[:, :, :k], conv_rewound], dim=-1))
        if w > 0:
            ng_src = self.ngram_history.index_select(0, src)  # [N, W + k]
            ng_rewound = ng_src[:, :w]
            for offset in range(1, k + 1):
                sel = (off == offset).to(torch.int64).view(-1, 1)
                ng_rewound = ng_src[:, offset:offset + w] * sel + ng_rewound * (1 - sel)
            dst_ng = self.ngram_history.index_select(0, dst)
            self.ngram_history.index_copy_(0, dst, torch.cat([dst_ng[:, :k], ng_rewound], dim=1))

    # -- PLE gate (torch port of ops/ple.py _ple_gate_kernel) -----------------

    def _grouped_dot_gate(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = hidden.shape[0]
        k_n = self.norm_key(key)  # [T, HC*H]
        q_n = self.norm_query(hidden)  # [T, HC*H]
        products = (k_n.float() * q_n.float()).to(hidden.dtype)
        dot = products.float().view(num_tokens, self.hc_count, -1).sum(-1)
        dot = dot.to(hidden.dtype).float()
        d = (dot / math.sqrt(float(self.hidden_size))).to(hidden.dtype).float()
        sign = torch.where(d < 0, torch.full_like(d, -1.0), torch.zeros_like(d))
        sign = torch.where(d > 0, torch.full_like(d, 1.0), sign)
        magnitude = torch.sqrt(torch.clamp(d.abs(), min=1e-6)).to(hidden.dtype)
        g = torch.sigmoid(sign * magnitude).to(hidden.dtype).float()  # [T, HC]
        v = value.float()  # [T, H]
        gated = (g.unsqueeze(-1) * v.unsqueeze(1)).to(hidden.dtype)  # [T,HC,H]
        gated = gated.reshape(num_tokens, -1)
        normed = self.norm_conv(gated)
        return gated, normed

    # -- short conv (torch port of ops/ple.py conv kernels) -------------------

    def _prefill_slot(self, md: HpuQwen4ExpForwardMetadata) -> torch.Tensor:
        """Device-side [1] int64 slot index for single-request prefill (zero host sync)."""
        device = self.conv_state.device
        si = md.state_indices
        if si is not None and si.numel():
            s0 = si.reshape(-1)[:1].to(device=device, dtype=torch.int32)
            valid_i32 = (s0 >= 0).to(torch.int32)
            stride = self._replay_stride
            mapped = s0 * stride + (stride - 1) if stride > 1 else s0
            safe_s0 = valid_i32 * mapped
            return torch.remainder(safe_s0, max(self.num_slots, 1)).to(torch.int64)
        return torch.zeros(1, dtype=torch.int64, device=device)

    def _prefill_has_init(self, md: HpuQwen4ExpForwardMetadata, slot_t: torch.Tensor) -> bool:
        if not md.has_init0:
            return False
        if self._prefix_caching:
            # Block 0 is the reserved null block in prefix caching; never read state from it.
            return int(slot_t.reshape(-1)[0].item()) != 0
        return True

    def _write_prefill_state_at_offset(
        self,
        conv_input: torch.Tensor,
        flat_ids: torch.Tensor,
        old_conv_tail: torch.Tensor,
        old_ngram_tail: torch.Tensor | None,
        has_init: bool,
        end_offset: int,
        write_slot_t: torch.Tensor,
    ) -> None:
        """Write committed PLE conv_state and ngram_history at relative prefill end_offset into write_slot_t."""
        state = self.conv_state
        device = state.device
        win = self.conv_state_len
        i_idx = torch.arange(win, device=device, dtype=torch.int64)
        m_idx = i_idx + end_offset
        from_state = (m_idx <= win - 1) & has_init
        state_selected = old_conv_tail.index_select(1, m_idx.clamp(max=win - 1))  # [C, win]
        state_vals = state_selected.to(conv_input.dtype).T  # [win, C]
        chunk_rows = (m_idx - win).clamp(0, conv_input.shape[0] - 1)
        chunk_vals = conv_input[chunk_rows].to(conv_input.dtype)  # [win, C]
        values = torch.where(from_state.unsqueeze(-1), state_vals, chunk_vals)
        valid = ((m_idx >= win) & ((m_idx - win) < end_offset)) | from_state
        values = torch.where(valid.unsqueeze(-1), values, torch.zeros_like(values))
        new_tail = values.to(state.dtype).T.unsqueeze(0).contiguous()  # [1, C, win]
        k = self._conv_rewind_k
        if k > 0:
            pad_left = torch.zeros((1, self.hc_hidden_size, k), dtype=state.dtype, device=device)
            state.index_copy_(0, write_slot_t, torch.cat([pad_left, new_tail], dim=-1))
        else:
            state.index_copy_(0, write_slot_t, new_tail)

        if self.ngram_context_len > 0 and end_offset > 0:
            w = self.ngram_context_len
            toks = flat_ids.reshape(-1)[max(end_offset - w, 0):end_offset].to(torch.int64)
            if toks.numel() < w:
                if has_init and old_ngram_tail is not None:
                    toks = torch.cat([old_ngram_tail, toks])[-w:]
                else:
                    pad = torch.full((w - toks.numel(), ), self.eos_token_id, dtype=torch.int64, device=device)
                    toks = torch.cat([pad, toks])
            if k > 0:
                pad_ng = torch.full((1, k), self.eos_token_id, dtype=torch.int64, device=device)
                self.ngram_history.index_copy_(0, write_slot_t, torch.cat([pad_ng, toks.unsqueeze(0)], dim=1))
            else:
                self.ngram_history.index_copy_(0, write_slot_t, toks.unsqueeze(0))

    def _prefill_writeback(
        self,
        conv_input: torch.Tensor,
        md: HpuQwen4ExpForwardMetadata,
        slot_t: torch.Tensor,
        flat_ids: torch.Tensor,
    ) -> None:
        """Prefill state writeback: last STATE_LEN of (old tail + chunk), plus periodic prefix-cache anchors."""
        state = self.conv_state
        device = state.device
        qlen = md.qlen
        has_init = self._prefill_has_init(md, slot_t)
        win = self.conv_state_len
        w = self.ngram_context_len
        old_conv_tail = state.index_select(0, slot_t).squeeze(0)[:, -win:]  # [C, win]
        old_ngram_tail = (
            self.ngram_history.index_select(0, slot_t).squeeze(0)[-w:]
            if w > 0
            else None
        )

        # Persist intermediate periodic prefix-cache anchor blocks when spanning multiple mamba blocks.
        if (self._prefix_caching and md.blocks_caching_range is not None
                and md.seqlens_offsets_for_blocks is not None and md.blocks_caching_range.numel() > 0):
            anc_pair = getattr(md, "anchor_blocks_and_offsets", None)
            if anc_pair is not None:
                bcr_list, off_list = anc_pair
            else:
                bcr_list = md.blocks_caching_range.reshape(-1).tolist()
                off_list = md.seqlens_offsets_for_blocks.reshape(-1).tolist()
            pad_slot = self.num_slots - 1
            for b_id, off in zip(bcr_list, off_list):
                if 0 < b_id < pad_slot and 0 < off < qlen:
                    anc_slot_t = torch.tensor([b_id], dtype=torch.int64, device=device)
                    self._write_prefill_state_at_offset(
                        conv_input, flat_ids, old_conv_tail, old_ngram_tail, has_init, int(off), anc_slot_t
                    )

        write_slot_t = slot_t
        if md.store_indices is not None and md.store_indices.numel():
            s0 = md.store_indices.reshape(-1)[:1].to(device=device, dtype=torch.int32)
            valid_i32 = (s0 >= 0).to(torch.int32)
            mod = max(self.num_slots, 1)
            stride = self._replay_stride
            mapped = s0 * stride + (stride - 1) if stride > 1 else s0
            safe_store = torch.remainder(valid_i32 * mapped, mod)
            slot_i32 = slot_t.to(torch.int32)
            write_slot_t = (valid_i32 * safe_store + (1 - valid_i32) * slot_i32).to(torch.int64)
        self._write_prefill_state_at_offset(
            conv_input, flat_ids, old_conv_tail, old_ngram_tail, has_init, qlen, write_slot_t
        )

    def _short_conv(
        self,
        conv_input: torch.Tensor,
        gated_output: torch.Tensor,
        outer_residual: torch.Tensor,
        md: HpuQwen4ExpForwardMetadata,
        flat_ids: torch.Tensor,
        slot_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dilated causal short conv + state update (prefill eager)."""
        num_tokens = conv_input.shape[0]
        device = conv_input.device
        state = self.conv_state
        weights = self.conv1d.weight.view(self.hc_hidden_size, -1).to(conv_input.dtype).float()  # [C, K]
        k_offsets = torch.arange(self.conv_kernel_size, device=device)

        qlen = md.qlen
        if slot_t is None:
            slot_t = self._prefill_slot(md)
        has_init = self._prefill_has_init(md, slot_t)
        j = torch.arange(qlen, device=device, dtype=torch.int64)
        h = j.unsqueeze(1) + self.short_conv_dilation * k_offsets
        from_state = (h <= self.conv_state_len - 1) & has_init
        state_idx = h.clamp(max=self.conv_state_len - 1)
        state_slot = state.index_select(0, slot_t).squeeze(0)[:, -self.conv_state_len:]  # [C, win]
        state_taps_c = state_slot.index_select(1, state_idx.reshape(-1))  # [C, K*qlen]
        state_taps = state_taps_c.view(self.hc_hidden_size, qlen, self.conv_kernel_size).permute(1, 2, 0)
        input_rows = (h - self.conv_state_len).clamp(0, num_tokens - 1)
        input_taps = conv_input[input_rows.reshape(-1)].reshape(qlen, self.conv_kernel_size, self.hc_hidden_size)
        taps = torch.where(
            from_state.unsqueeze(-1),
            state_taps.to(conv_input.dtype),
            input_taps,
        ).float()
        conv_out = torch.einsum("tkc,ck->tc", taps, weights)
        conv_out = conv_out.to(gated_output.dtype).float()
        conv_out = torch.nn.functional.silu(conv_out).to(gated_output.dtype)
        ple_output = (gated_output[:qlen] + conv_out).to(gated_output.dtype)
        ple_output = (outer_residual[:qlen].float() + ple_output.float()).to(gated_output.dtype)
        out = torch.zeros_like(gated_output)
        out[:qlen] = ple_output
        self._prefill_writeback(conv_input, md, slot_t, flat_ids)
        return out

    @torch.compiler.disable
    def _forward_prefill(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        md: HpuQwen4ExpForwardMetadata,
    ) -> torch.Tensor:
        device = hidden_states.device
        flat_ids = input_ids.reshape(-1).to(torch.int64)
        slot_t = self._prefill_slot(md)
        has_init = self._prefill_has_init(md, slot_t)
        fresh = not has_init
        w = self.ngram_context_len
        history = self.ngram_history.index_select(0, slot_t)[:, -w:] if w > 0 else self.ngram_history.index_select(0, slot_t)
        if fresh:
            history = torch.full_like(history, self.eos_token_id)
        qsl = torch.tensor([0, md.qlen], dtype=torch.int64, device=device)
        embeddings = self.ple_embedding(flat_ids, qsl, history).to(hidden_states.dtype)
        kv, _ = self.kv_proj(embeddings)
        key, value = kv.split([self.hc_hidden_size, self.hidden_size], dim=-1)
        gated_output, conv_input = self._grouped_dot_gate(key, value, hidden_states)
        return self._short_conv(conv_input, gated_output, hidden_states, md, flat_ids, slot_t=slot_t)

    def _ple_decode_step(
        self,
        hidden_states: torch.Tensor,
        flat_ids: torch.Tensor,
        load_safe: torch.Tensor,
        store_safe: torch.Tensor,
        num_accepted: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full static-shape PLE decode/spec-verify step (safe for hpu_backend compile)."""
        B, T = store_safe.shape[0], store_safe.shape[1]
        W = self.ngram_context_len
        win = self.conv_state_len
        rewind_k = self._conv_rewind_k
        ids_bt = flat_ids.view(B, T)

        if rewind_k > 0:
            conv_full = self.conv_state.index_select(0, load_safe)  # [B, C, win + k]
            if num_accepted is not None:
                off = (num_accepted.reshape(-1)[:B].to(torch.int32) - 1).clamp(0, rewind_k)
            else:
                off = torch.full((B, ), rewind_k, device=load_safe.device, dtype=torch.int32)
            state_rows = conv_full[:, :, :win]
            for offset in range(1, rewind_k + 1):
                state_rows = torch.where(
                    (off == offset).view(B, 1, 1),
                    conv_full[:, :, offset:offset + win],
                    state_rows,
                )
            init_state_rows = state_rows
            if W > 0:
                ng_full = self.ngram_history.index_select(0, load_safe)  # [B, W + k]
                ngram_ctx = ng_full[:, :W]
                for offset in range(1, rewind_k + 1):
                    sel = (off == offset).to(torch.int64).view(B, 1)
                    ngram_ctx = ng_full[:, offset:offset + W] * sel + ngram_ctx * (1 - sel)
                seq = torch.cat([ngram_ctx, ids_bt], dim=1)  # [B, W + T]
                ctx_all = (
                    ngram_ctx
                    if T == 1
                    else torch.stack([seq[:, t:t + W] for t in range(T)], dim=1).reshape(B * T, W)
                )
            else:
                ng_full = None
                seq = ids_bt
                ctx_all = self.ngram_history.new_empty((B * T, 0))
        else:
            conv_full = None
            ng_full = None
            init_state_rows = None
            state_rows = self.conv_state.index_select(0, load_safe)  # [B, C, win]
            if W > 0:
                ngram_ctx = self.ngram_history.index_select(0, load_safe)  # [B, W]
                seq = torch.cat([ngram_ctx, ids_bt], dim=1)  # [B, W + T]
                ctx_all = (
                    ngram_ctx
                    if T == 1
                    else torch.stack([seq[:, t:t + W] for t in range(T)], dim=1).reshape(B * T, W)
                )
            else:
                seq = ids_bt
                ctx_all = self.ngram_history.new_empty((B * T, 0))

        ngram_ids = self.ple_embedding.compute_ngram_ids_decode(flat_ids, ctx_all)
        embeddings = self.ple_embedding._lookup_ids(ngram_ids).to(hidden_states.dtype)

        kv, _ = self.kv_proj(embeddings)
        key, value = kv.split([self.hc_hidden_size, self.hidden_size], dim=-1)
        gated_all, conv_in_all = self._grouped_dot_gate(key, value, hidden_states)

        w_f32 = self.conv1d.weight.view(self.hc_hidden_size, self.conv_kernel_size).float()
        gated_bt = gated_all.view(B, T, self.hc_hidden_size)
        conv_bt = conv_in_all.view(B, T, self.hc_hidden_size)
        h_bt = hidden_states.view(B, T, self.hc_hidden_size)
        outs: list[torch.Tensor] = []
        for t in range(T):
            ci_t = conv_bt[:, t]
            acc = ci_t.float() * w_f32[:, self.conv_kernel_size - 1].unsqueeze(0)
            for k in range(self.conv_kernel_size - 1):
                acc = acc + state_rows[:, :, k * self.short_conv_dilation].float() * w_f32[:, k].unsqueeze(0)
            conv_out = torch.nn.functional.silu(acc.to(gated_all.dtype).float()).to(gated_all.dtype)
            ple_out_t = (h_bt[:, t].float() + (gated_bt[:, t] + conv_out).to(gated_all.dtype).float()).to(
                gated_all.dtype
            )
            outs.append(ple_out_t)
            state_rows = torch.cat([state_rows[:, :, 1:], ci_t.to(state_rows.dtype).unsqueeze(-1)], dim=-1)
            if rewind_k == 0:
                dst_t = store_safe[:, t].to(torch.int64)
                self.conv_state.index_copy_(0, dst_t, state_rows)
                if W > 0:
                    self.ngram_history.index_copy_(0, dst_t, seq[:, t + 1:t + 1 + W])

        if rewind_k > 0:
            assert init_state_rows is not None and conv_full is not None
            dst_slot = store_safe[:, 0].to(torch.int64)
            ci_seq = conv_bt.transpose(1, 2).to(state_rows.dtype)  # [B, C, T]
            full_conv = torch.cat([init_state_rows, ci_seq], dim=-1)  # [B, C, win + T]
            if T == rewind_k + 1:
                new_conv = full_conv[:, :, 1:]  # [B, C, win + k]
                self.conv_state.index_copy_(0, dst_slot, new_conv)
                if W > 0:
                    self.ngram_history.index_copy_(0, dst_slot, seq[:, 1:1 + W + rewind_k])
            else:
                # Non-spec decode (T < k + 1): commit final win cols into the trailing [k:] slice.
                self.conv_state.index_copy_(0, dst_slot, torch.cat([conv_full[:, :, :rewind_k], state_rows], dim=-1))
                if W > 0:
                    assert ng_full is not None
                    self.ngram_history.index_copy_(0, dst_slot, torch.cat([ng_full[:, :rewind_k], seq[:, T:T + W]], dim=1))

        ple_output = outs[0] if T == 1 else torch.stack(outs, dim=1).reshape(B * T, self.hc_hidden_size)
        # Return gated_all as a graph output to materialize it before both
        # norm_conv (reduction) and gated + conv_out (elementwise); works
        # around a Synapse 1.24 TPC fuser miscompilation on multi-consumer broadcast mul.
        return ple_output, gated_all

    @torch.compiler.disable
    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        md: HpuQwen4ExpForwardMetadata,
    ) -> torch.Tensor:
        if md.is_prompt:
            return self._forward_prefill(hidden_states, input_ids, md)

        flat_ids = input_ids.reshape(-1).to(torch.int64)
        use_rewind = self._conv_rewind_k > 0
        load_safe, store_safe, _ = md.decode_spec_slots(
            self.num_slots,
            replay_stride=self._replay_stride,
            use_conv_rewind=use_rewind,
        )
        gdn_acc = getattr(md.raw_attn_metadata, "gdn_num_accepted", None) if use_rewind else None
        step_fn = getattr(self, "_compiled_ple_decode_step", None)
        if step_fn is None:
            step_fn = self._ple_decode_step
        ple_output, _ = step_fn(hidden_states, flat_ids, load_safe, store_safe, gdn_acc)
        return ple_output


# ---------------------------------------------------------------------------
# Decoder layer
# ---------------------------------------------------------------------------


class HpuQwen4ExpDecoderLayer(nn.Module):

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        layer_idx: int,
        ple_dense_layer_id: int | None,
        num_slots: int = 0,
        max_rows_per_req: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.layer_type = layer_type
        self.layer_idx = layer_idx

        self.ple: HpuQwen4ExpPLELayer | None = None
        if ple_dense_layer_id is not None:
            self.ple = HpuQwen4ExpPLELayer(
                config,
                vllm_config,
                layer_idx,
                ple_dense_layer_id,
                num_slots=num_slots,
                prefix=f"{prefix}.ple",
            )

        if layer_type == "linear_attention":
            self.linear_attn = HPUGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
            )
        elif layer_type in ATTENTION_LAYER_TYPES:
            self.self_attn = HpuQwen4ExpQSAAttention(
                vllm_config=vllm_config,
                config=config,
                layer_id=layer_idx,
                quant_config=vllm_config.quant_config,
                num_slots=num_slots,
                max_rows_per_req=max_rows_per_req,
                prefix=f"{prefix}.self_attn",
            )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        self.mlp = Qwen3NextSparseMoeBlock(vllm_config=vllm_config, prefix=f"{prefix}.mlp")
        self.attn_hyper_connection = HpuGatedResidual(
            config.hc_count,
            int(config.hidden_size),
            int(config.hc_lowrank),
            float(config.rms_norm_eps),
            use_combine=True,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = HpuGatedResidual(
            config.hc_count,
            int(config.hidden_size),
            int(config.hc_lowrank),
            float(config.rms_norm_eps),
            use_combine=True,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )
        self._attn_hc_emit_f8: bool = False
        self._mlp_hc_emit_f8: bool = False
        self._mlp_prequant_slot: list[torch.Tensor | None] | None = None
        self._mlp_token_mask_slot: list[torch.Tensor | None] | None = None

    def _run_attn(
        self,
        block_input: torch.Tensor,
        positions: torch.Tensor,
        prequant_f8: torch.Tensor | None = None,
        prequant_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.layer_type == "linear_attention":
            if prequant_f8 is not None:
                return self.linear_attn(
                    hidden_states=block_input,
                    prequant_f8=prequant_f8,
                    prequant_scale=prequant_scale,
                )
            return self.linear_attn(hidden_states=block_input)
        if prequant_f8 is not None:
            return self.self_attn(
                positions=positions,
                hidden_states=block_input,
                prequant_f8=prequant_f8,
                prequant_scale=prequant_scale,
            )
        return self.self_attn(positions=positions, hidden_states=block_input)

    def _run_mlp(
        self,
        block_input: torch.Tensor,
        prequant_f8: torch.Tensor | None = None,
        prequant_scale: torch.Tensor | None = None,
        moe_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        slot = self._mlp_prequant_slot
        mask_slot = self._mlp_token_mask_slot
        set_pq = (slot is not None and prequant_f8 is not None and prequant_scale is not None)
        set_mask = (mask_slot is not None and moe_token_mask is not None)
        if set_pq or set_mask:
            if set_pq:
                assert slot is not None
                slot[0] = prequant_f8
                slot[1] = prequant_scale
            if set_mask:
                assert mask_slot is not None
                mask_slot[0] = moe_token_mask
            try:
                return self.mlp(block_input)
            finally:
                if set_pq:
                    assert slot is not None
                    slot[0] = None
                    slot[1] = None
                if set_mask:
                    assert mask_slot is not None
                    mask_slot[0] = None
        return self.mlp(block_input)

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        ple_md: HpuQwen4ExpForwardMetadata | None,
        input_ids: torch.Tensor | None,
        is_decode: bool = False,
        moe_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None:
                hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
                prev_block_output = None
                prev_injection = None
            if input_ids is None or ple_md is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = self.ple(hidden_states, input_ids, ple_md)

        # Fuse a pending combine with this HC module's mix when possible.
        attn_f8: torch.Tensor | None = None
        attn_sc: torch.Tensor | None = None
        if is_decode and self._attn_hc_emit_f8:
            if prev_block_output is not None:
                hidden_states, block_input, injection, attn_f8, attn_sc = attn_hc.combine_and_mix_f8(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                hidden_states, block_input, injection, attn_f8, attn_sc = attn_hc.mix_f8(hidden_states)
        elif prev_block_output is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        attn_out = self._run_attn(block_input, positions, attn_f8, attn_sc)

        mlp_hc = self.mlp_hyper_connection
        mlp_f8: torch.Tensor | None = None
        mlp_sc: torch.Tensor | None = None
        if is_decode and self._mlp_hc_emit_f8:
            hidden_states, block_input, injection, mlp_f8, mlp_sc = mlp_hc.combine_and_mix_f8(
                hidden_states, attn_out, injection
            )
        else:
            hidden_states, block_input, injection = mlp_hc.combine_and_mix(hidden_states, attn_out, injection)
        mlp_out = self._run_mlp(block_input, mlp_f8, mlp_sc, moe_token_mask=moe_token_mask)
        return hidden_states, mlp_out, injection

    def forward_with_qsa_indexer(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        reuse_indexer_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_indexer_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Dedicated decode forward for single-layer MTP QSA with optional indexer reuse."""
        attn_hc = self.attn_hyper_connection
        attn_f8: torch.Tensor | None = None
        attn_sc: torch.Tensor | None = None
        if self._attn_hc_emit_f8:
            hidden_states, block_input, injection, attn_f8, attn_sc = attn_hc.mix_f8(hidden_states)
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        qsa_state: tuple[torch.Tensor, torch.Tensor] | None = None
        if return_indexer_state:
            attn_out, best_idx, vis_i32 = self.self_attn(
                positions=positions,
                hidden_states=block_input,
                prequant_f8=attn_f8,
                prequant_scale=attn_sc,
                reuse_indexer_state=reuse_indexer_state,
                return_indexer_state=True,
            )
            if best_idx is not None and vis_i32 is not None:
                qsa_state = (best_idx, vis_i32)
        else:
            attn_out = self.self_attn(
                positions=positions,
                hidden_states=block_input,
                prequant_f8=attn_f8,
                prequant_scale=attn_sc,
                reuse_indexer_state=reuse_indexer_state,
            )

        mlp_hc = self.mlp_hyper_connection
        mlp_f8: torch.Tensor | None = None
        mlp_sc: torch.Tensor | None = None
        if self._mlp_hc_emit_f8:
            hidden_states, block_input, injection, mlp_f8, mlp_sc = mlp_hc.combine_and_mix_f8(
                hidden_states, attn_out, injection
            )
        else:
            hidden_states, block_input, injection = mlp_hc.combine_and_mix(hidden_states, attn_out, injection)
        mlp_out = self._run_mlp(block_input, mlp_f8, mlp_sc)
        return hidden_states, mlp_out, injection, qsa_state

    def forward_post_ple(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        is_decode: bool = False,
        moe_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the attention + MoE portion of a PLE layer after PLE has been applied."""
        attn_f8: torch.Tensor | None = None
        attn_sc: torch.Tensor | None = None
        if is_decode and self._attn_hc_emit_f8:
            hidden_states, block_input, injection, attn_f8, attn_sc = self.attn_hyper_connection.mix_f8(hidden_states)
        else:
            hidden_states, block_input, injection = self.attn_hyper_connection.mix(hidden_states)
        attn_out = self._run_attn(block_input, positions, attn_f8, attn_sc)

        mlp_f8: torch.Tensor | None = None
        mlp_sc: torch.Tensor | None = None
        if is_decode and self._mlp_hc_emit_f8:
            hidden_states, block_input, injection, mlp_f8, mlp_sc = self.mlp_hyper_connection.combine_and_mix_f8(
                hidden_states, attn_out, injection
            )
        else:
            hidden_states, block_input, injection = self.mlp_hyper_connection.combine_and_mix(
                hidden_states, attn_out, injection
            )
        mlp_out = self._run_mlp(block_input, mlp_f8, mlp_sc, moe_token_mask=moe_token_mask)
        return hidden_states, mlp_out, injection


class HpuQwen4ExpGDNDecoderLayer(HpuQwen4ExpDecoderLayer):
    """Distinct forward code object for GDN layers so Dynamo static_modules
    guards on QSA ``self_attn`` never collide with GDN layers."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        ple_md: HpuQwen4ExpForwardMetadata | None,
        input_ids: torch.Tensor | None,
        is_decode: bool = False,
        moe_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return super().forward(
            hidden_states,
            prev_block_output,
            prev_injection,
            positions,
            ple_md,
            input_ids,
            is_decode=is_decode,
            moe_token_mask=moe_token_mask,
        )


class HpuQwen4ExpQSADecoderLayer(HpuQwen4ExpDecoderLayer):
    """Distinct forward code object for QSA layers so Dynamo static_modules
    guards on GDN ``linear_attn`` never collide with QSA layers."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        ple_md: HpuQwen4ExpForwardMetadata | None,
        input_ids: torch.Tensor | None,
        is_decode: bool = False,
        moe_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return super().forward(
            hidden_states,
            prev_block_output,
            prev_injection,
            positions,
            ple_md,
            input_ids,
            is_decode=is_decode,
            moe_token_mask=moe_token_mask,
        )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class HpuQwen4ExpDecodeEntryGroup(nn.Module):
    """Compiled decode entry group folding embed_tokens + pre-PLE + PLE + post-PLE layers.

    Executes ``embed_tokens`` + HC stream repeat + layers before PLE +
    ``ple_layer.attn_hyper_connection.combine`` + pure-int32 spec slot mapping +
    ``ple._ple_decode_step`` + ``ple_layer.forward_post_ple`` + trailing layers in
    the first group inside a single compiled HPU graph.

    ``ple_gated`` is returned as an explicit graph output to preserve the
    Synapse 1.24 multi-consumer TPC fuser workaround from ``_ple_decode_step``.
    """

    def __init__(
        self,
        embed_tokens: nn.Module,
        hc_count: int,
        pre_layers: tuple[HpuQwen4ExpDecoderLayer, ...],
        ple_layer: HpuQwen4ExpDecoderLayer,
        post_layers: tuple[HpuQwen4ExpDecoderLayer, ...],
        final_mixer: HpuGatedResidual | None = None,
        return_multi_hidden: bool = False,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_embed_tokens", embed_tokens)
        object.__setattr__(self, "_hc_count", int(hc_count))
        object.__setattr__(self, "_pre_layers", pre_layers)
        object.__setattr__(self, "_ple_layer", ple_layer)
        object.__setattr__(self, "_post_layers", post_layers)
        object.__setattr__(self, "_final_mixer", final_mixer)
        object.__setattr__(self, "_return_multi_hidden", return_multi_hidden)

    def forward(
        self,
        flat_input_ids: torch.Tensor,
        positions: torch.Tensor,
        load_indices: torch.Tensor,
        store_indices: torch.Tensor,
        gdn_num_accepted: torch.Tensor | None = None,
        moe_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        hidden_states = self._embed_tokens(flat_input_ids).repeat(1, self._hc_count)
        block_output: torch.Tensor | None = None
        injection: torch.Tensor | None = None
        for layer in self._pre_layers:
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                ple_md=None,
                input_ids=None,
                is_decode=True,
                moe_token_mask=moe_token_mask,
            )

        ple_layer = self._ple_layer
        if block_output is not None:
            hidden_states = ple_layer.attn_hyper_connection.combine(
                hidden_states, block_output, injection
            )

        ple = ple_layer.ple
        assert ple is not None
        pad_slot = ple.num_slots - 1
        batch = load_indices.shape[0]
        num_tokens = flat_input_ids.shape[0]
        tokens = num_tokens // batch if (batch > 0 and num_tokens >= batch and num_tokens % batch == 0) else 1

        # Pure int32 arithmetic: HPU miscompiles int32 torch.where inside torch.compile.
        replay_stride = ple._replay_stride
        use_conv_rewind = ple._conv_rewind_k > 0
        if replay_stride > 1:
            base_raw = store_indices.reshape(-1)[:batch].to(torch.int32)
            bv_1d = (base_raw >= 0).to(torch.int32)
            ple_base = base_raw * replay_stride
            if gdn_num_accepted is not None:
                acc_off = (gdn_num_accepted.reshape(-1)[:batch].to(torch.int32) - 1).clamp(0, replay_stride - 1)
            else:
                acc_off = replay_stride - 1
            load_safe = ((ple_base + acc_off) * bv_1d + pad_slot * (1 - bv_1d)).clamp(0, pad_slot)
            if tokens == 1:
                store_safe = ((ple_base + (replay_stride - 1)) * bv_1d + pad_slot * (1 - bv_1d)).clamp(
                    0, pad_slot
                ).unsqueeze(1)
            else:
                offsets = torch.arange(tokens, device=base_raw.device, dtype=torch.int32).unsqueeze(0)
                raw_store = ple_base.unsqueeze(1) + offsets
                bv_i32 = bv_1d.unsqueeze(1)
                store_safe = (raw_store * bv_i32 + pad_slot * (1 - bv_i32)).clamp(0, pad_slot)
        else:
            load_raw = load_indices.reshape(-1)[:batch].to(torch.int32)
            load_valid = (load_raw >= 0).to(torch.int32)
            load_safe = (load_raw * load_valid + pad_slot * (1 - load_valid)).clamp(0, pad_slot)

            base_raw = store_indices.reshape(-1)[:batch].to(torch.int32)
            bv_i32 = (base_raw >= 0).to(torch.int32).unsqueeze(1)
            if tokens == 1 or use_conv_rewind:
                store_safe = (base_raw.unsqueeze(1) * bv_i32 + pad_slot * (1 - bv_i32)).clamp(0, pad_slot)
                if tokens > 1:
                    store_safe = store_safe.expand(batch, tokens)
            else:
                offsets = torch.arange(tokens, device=base_raw.device, dtype=torch.int32).unsqueeze(0)
                raw_store = base_raw.unsqueeze(1) + offsets
                store_safe = (raw_store * bv_i32 + pad_slot * (1 - bv_i32)).clamp(0, pad_slot)

        flat_ids_i64 = flat_input_ids.to(torch.int64)
        ple_acc = gdn_num_accepted if use_conv_rewind else None
        hidden_states, ple_gated = ple._ple_decode_step(hidden_states, flat_ids_i64, load_safe, store_safe, ple_acc)

        hidden_states, block_output, injection = ple_layer.forward_post_ple(
            hidden_states=hidden_states,
            positions=positions,
            is_decode=True,
            moe_token_mask=moe_token_mask,
        )
        for layer in self._post_layers:
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                ple_md=None,
                input_ids=None,
                is_decode=True,
                moe_token_mask=moe_token_mask,
            )
        if self._final_mixer is not None:
            multi_hidden, sample_hidden, _ = self._final_mixer.combine_and_mix(
                hidden_states, block_output, injection
            )
            if self._return_multi_hidden:
                return sample_hidden, multi_hidden, None, ple_gated
            return sample_hidden, None, None, ple_gated
        if injection is not None:
            injection = injection.contiguous()
        return hidden_states, block_output, injection, ple_gated


class HpuQwen4ExpDecodeLayerGroup(nn.Module):
    """Multi-layer decode group for Qwen4 non-PLE layers (+ optional final HC mixer)."""

    def __init__(
        self,
        layers: tuple[HpuQwen4ExpDecoderLayer, ...],
        final_mixer: HpuGatedResidual | None = None,
        return_multi_hidden: bool = False,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_layers", layers)
        object.__setattr__(self, "_final_mixer", final_mixer)
        object.__setattr__(self, "_return_multi_hidden", return_multi_hidden)

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor | None,
        injection: torch.Tensor | None,
        positions: torch.Tensor,
        moe_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        for layer in self._layers:
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                ple_md=None,
                input_ids=None,
                is_decode=True,
                moe_token_mask=moe_token_mask,
            )
        if self._final_mixer is not None:
            multi_hidden, sample_hidden, _ = self._final_mixer.combine_and_mix(
                hidden_states, block_output, injection)
            if self._return_multi_hidden:
                return sample_hidden, multi_hidden, None
            return sample_hidden, None, None
        if injection is not None:
            injection = injection.contiguous()
        return hidden_states, block_output, injection


class _HPUOnlineFp8LinearMethod(QuantizeMethodBase):
    """Per-channel FP8 linear installed post-load on BF16 LinearBase layers.

    Accepts either regular BF16 activations (dynamically quantized per-token)
    or pre-quantized ``QuantizedActivation`` (e.g., from ``gdn_gated_rms_norm_f8``).
    """

    def create_weights(self, layer: torch.nn.Module, *weight_args, **extra_weight_attrs) -> None:
        raise NotImplementedError("_HPUOnlineFp8LinearMethod is installed post-load.")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import vllm_gaudi.extension.ops as hpu_ops

        qa = as_quantized_activation(x, kFp8DynamicTokenSym)
        if qa is not None:
            out = hpu_ops.apply_prequant_fp8_linear_hpu(
                qa.data.reshape(-1, qa.data.shape[-1]),
                qa.scale.reshape(-1, 1),
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                bias=bias,
                trans_B=False,
                out_dtype=qa.orig_dtype,
            )
            return out.view(*qa.orig_shape[:-1], -1)
        out = hpu_ops.apply_fp8_linear_hpu(
            input=x.reshape(-1, x.shape[-1]),
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            bias=bias,
            trans_B=False,
        )
        return out.view(*x.shape[:-1], -1)


class _HPUFp8SharedExpertMixin:
    """Routes SwiGLU activation through fused ``gaudi2_silu_mul_f8`` into FP8 ``down_proj``."""

    def forward_raw_and_gate(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        slot = getattr(self, "_hpu_prequant_slot", None)
        if slot is not None and slot[0] is not None and slot[1] is not None and slot[0].shape == x.shape:
            gu_in: torch.Tensor | QuantizedActivation = QuantizedActivation(
                data=slot[0],
                scale=slot[1],
                orig_dtype=x.dtype,
                orig_shape=x.shape,
                quant_key=kFp8DynamicTokenSym,
            )
        else:
            gu_in = x
        gate_up, _ = self.gate_up_proj(gu_in)
        act = maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)
        out, _ = self.down_proj(act)
        expert_gate = getattr(self, "expert_gate", None)
        gate_out: torch.Tensor | None = None
        if expert_gate is not None:
            gate_out = expert_gate(x)
            if isinstance(gate_out, tuple):
                gate_out = gate_out[0]
        return out, gate_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, gate_out = self.forward_raw_and_gate(x)
        if gate_out is not None:
            out = torch.nn.functional.sigmoid(gate_out) * out
        return out


_FP8_SHARED_EXPERT_CLASSES: dict[type, type] = {}


def _get_qwen4_prequant_meta(hf_config: Any) -> dict[str, Any] | None:
    """Return validated `gaudi2_prequant` metadata dict if this is a v1 pre-quantized checkpoint."""
    prequant = getattr(hf_config, "gaudi2_prequant", None)
    if isinstance(prequant, dict) and prequant.get("format") == "qwen4_gaudi2_w4a8_v1":
        return prequant
    return None


def _load_qwen4_prequant_weights(
    root: nn.Module,
    items: list[tuple[str, torch.Tensor]],
    loaded: set[str],
    prequant_meta: dict[str, Any] | None = None,
    *,
    is_mtp: bool = False,
) -> list[tuple[str, torch.Tensor]]:
    """Intercept pre-packed Gaudi2 W4A8 MoE and per-channel FP8 linear/lm_head tensors.

    Returns the remaining standard `(name, weight)` entries for ``AutoWeightsLoader``.
    """
    from vllm_gaudi.ops.hpu_moe_combine import resolve_prequant_moe_modes
    from vllm_gaudi.ops.hpu_weights import HPUFp8LMHeadMethod

    try:
        import habana_frameworks.torch.core as htcore
    except Exception:
        htcore = None

    modules_dict = dict(root.named_modules())
    remaining: list[tuple[str, torch.Tensor]] = []
    fp8_pairs: dict[str, dict[str, torch.Tensor]] = {}
    moe_bufs_seen: dict[str, set[str]] = {}
    tpc_buf_map = {
        ".tpc_w13_packed": "_tpc_w13_packed",
        ".tpc_s13_packed": "_tpc_s13_packed",
        ".tpc_w2_packed": "_tpc_w2_packed",
        ".tpc_s2_packed": "_tpc_s2_packed",
    }

    has_prequant_items = any(
        name.endswith((".tpc_w13_packed", ".tpc_s13_packed", ".tpc_w2_packed", ".tpc_s2_packed",
                       ".gaudi2_fp8_weight", ".gaudi2_fp8_scale"))
        for name, _ in items
    )
    if has_prequant_items:
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size != 1:
            raise ValueError(
                f"Pre-packed qwen4_gaudi2_w4a8_v1 checkpoint only supports TP=1 (got tp={tp_size})"
            )

    try:
        default_device = next(root.parameters()).device
    except StopIteration:
        default_device = torch.device("cpu")

    def _resolve_moe_module(mod_path: str) -> tuple[str, nn.Module | None]:
        mod = modules_dict.get(mod_path)
        if mod is not None and hasattr(mod, "w13_weight"):
            return mod_path, mod
        routed_path = f"{mod_path}.routed_experts"
        routed = modules_dict.get(routed_path)
        if routed is not None and hasattr(routed, "w13_weight"):
            return routed_path, routed
        return mod_path, None

    tpc_env_checked = False
    transferred = 0
    for name, weight in items:
        matched_tpc = False
        for suffix, buf_name in tpc_buf_map.items():
            if name.endswith(suffix):
                if not tpc_env_checked:
                    from vllm_gaudi.models.inkling2.hpu.tpc_ops import has_tpc_w4a8_moe
                    if os.environ.get("VLLM_HPU_TPC_MOE", "1") == "0" or not has_tpc_w4a8_moe():
                        raise RuntimeError(
                            "Pre-packed .tpc_*_packed MoE weights require VLLM_HPU_TPC_MOE=1 and Gaudi2 TPC W4A8 kernels"
                        )
                    tpc_env_checked = True
                raw_path = name[:-len(suffix)]
                resolved_path, mod = _resolve_moe_module(raw_path)
                if mod is None:
                    raise RuntimeError(
                        f"Pre-packed MoE tensor {name!r} did not resolve to any MoE module under {raw_path!r}"
                    )
                if getattr(mod, "expert_map", None) is not None or int(getattr(getattr(mod, "moe_config", None), "dp_size", 1) or 1) != 1:
                    raise ValueError(
                        f"Pre-packed MoE tensor {name!r} does not support DP>1 or expert parallelism"
                    )
                dev = getattr(getattr(mod, "w13_weight", None), "device", default_device)
                mod.register_buffer(buf_name, weight.to(device=dev).contiguous(), persistent=False)
                if resolved_path not in moe_bufs_seen:
                    if prequant_meta is not None or not getattr(mod, "_prepacked_w4a8_mode", None):
                        l_w13_mode, l_w2_mode = resolve_prequant_moe_modes(
                            prequant_meta, raw_path, is_mtp=is_mtp
                        )
                        mod._prepacked_w4a8_mode = l_w13_mode
                        mod._prepacked_w2_mode = l_w2_mode
                moe_bufs_seen.setdefault(resolved_path, set()).add(buf_name)
                transferred += 1
                if htcore is not None and dev.type == "hpu" and transferred % 16 == 0:
                    htcore.mark_step()
                matched_tpc = True
                break
        if matched_tpc:
            continue

        if name.endswith(".gaudi2_fp8_weight"):
            mod_path = name[:-len(".gaudi2_fp8_weight")]
            fp8_pairs.setdefault(mod_path, {})["w"] = weight
            continue
        if name.endswith(".gaudi2_fp8_scale"):
            mod_path = name[:-len(".gaudi2_fp8_scale")]
            fp8_pairs.setdefault(mod_path, {})["s"] = weight
            continue

        remaining.append((name, weight))

    expected_tpc_bufs = set(tpc_buf_map.values())
    for mod_path, seen in moe_bufs_seen.items():
        if seen != expected_tpc_bufs:
            missing = sorted(expected_tpc_bufs - seen)
            raise RuntimeError(
                f"Incomplete pre-packed W4A8 MoE weights for {mod_path!r}; missing {missing}"
            )
        for pname in ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"):
            loaded.add(f"{mod_path}.{pname}")

    if fp8_pairs:
        fp8_method = _HPUOnlineFp8LinearMethod()
        lm_head_method = HPUFp8LMHeadMethod()
        fp8_replaced = 0
        for mod_path, pair in fp8_pairs.items():
            w = pair.get("w")
            s = pair.get("s")
            if w is None or s is None:
                raise RuntimeError(
                    f"Incomplete pre-quantized FP8 pair for {mod_path!r}: "
                    f"weight={'present' if w is not None else 'missing'}, "
                    f"scale={'present' if s is not None else 'missing'}"
                )
            mod = modules_dict.get(mod_path)
            if mod is None:
                raise RuntimeError(f"Pre-quantized FP8 module {mod_path!r} not found in model")
            if w.dtype != torch.float8_e4m3fn or w.ndim != 2:
                raise ValueError(
                    f"Invalid pre-quantized FP8 weight for {mod_path!r}: shape={tuple(w.shape)} dtype={w.dtype}"
                )
            old_w = getattr(mod, "weight", None)
            if old_w is None or old_w.ndim != 2:
                raise RuntimeError(f"Module {mod_path!r} has no 2-D weight parameter to replace")
            dev = old_w.device
            w_dev = w.to(device=dev).contiguous()
            s_dev = s.to(device=dev, dtype=torch.float32).reshape(-1).contiguous()
            if isinstance(mod, ParallelLMHead):
                if w_dev.shape[1] != old_w.shape[1] or w_dev.shape[0] > old_w.shape[0]:
                    raise ValueError(
                        f"LM head shape mismatch for {mod_path!r}: checkpoint {tuple(w_dev.shape)} vs model {tuple(old_w.shape)}"
                    )
                if s_dev.numel() != w_dev.shape[0]:
                    raise ValueError(
                        f"LM head scale length mismatch for {mod_path!r}: {s_dev.numel()} vs {w_dev.shape[0]}"
                    )
                if w_dev.shape[0] < old_w.shape[0]:
                    # Preserve ParallelLMHead vocab padding (e.g. padded to multiple of 64).
                    padded_w = torch.zeros(old_w.shape, dtype=torch.float8_e4m3fn, device=dev)
                    padded_w[:w_dev.shape[0]].copy_(w_dev)
                    padded_s = torch.ones((old_w.shape[0],), dtype=torch.float32, device=dev)
                    padded_s[:s_dev.numel()].copy_(s_dev)
                    w_dev, s_dev = padded_w, padded_s
                mod.weight = nn.Parameter(w_dev, requires_grad=False)
                mod.weight_scale_inv = nn.Parameter(s_dev, requires_grad=False)
                mod.quant_method = lm_head_method
                loaded.add(f"{mod_path}.weight")
                loaded.add(f"{mod_path}.weight_scale_inv")
            elif isinstance(mod, LinearBase):
                expected_shape = (old_w.shape[1], old_w.shape[0])
                if tuple(w_dev.shape) != expected_shape:
                    raise ValueError(
                        f"Linear weight shape mismatch for {mod_path!r}: got {tuple(w_dev.shape)}, expected {expected_shape}"
                    )
                if s_dev.numel() != old_w.shape[0]:
                    raise ValueError(
                        f"Linear scale length mismatch for {mod_path!r}: got {s_dev.numel()}, expected {old_w.shape[0]}"
                    )
                mod.weight = nn.Parameter(w_dev, requires_grad=False)
                mod.weight_scale = nn.Parameter(s_dev, requires_grad=False)
                mod.quant_method = fp8_method
                mod._input_quant_key = kFp8DynamicTokenSym
                loaded.add(f"{mod_path}.weight")
                loaded.add(f"{mod_path}.weight_scale")
            else:
                raise TypeError(
                    f"Unsupported module type {type(mod).__name__} for pre-quantized FP8 weights at {mod_path!r}"
                )
            del old_w
            fp8_replaced += 1
            if htcore is not None and dev.type == "hpu" and fp8_replaced % 8 == 0:
                htcore.mark_step()
        if htcore is not None and default_device.type == "hpu" and fp8_replaced > 0:
            htcore.mark_step()

    return remaining


def _quantize_bf16_linear_to_fp8(
    mod: nn.Module,
    method: _HPUOnlineFp8LinearMethod,
    hpu_ops: Any,
    min_elems: int = 0,
) -> int:
    """Quantize a BF16 ``UnquantizedLinearMethod`` linear to contiguous [K, N] per-channel FP8."""
    if not isinstance(mod, LinearBase):
        return 0
    if type(getattr(mod, "quant_method", None)) is not UnquantizedLinearMethod:
        return 0
    w = getattr(mod, "weight", None)
    if w is None or w.ndim != 2 or w.dtype != torch.bfloat16:
        return 0
    if min_elems > 0 and w.numel() < min_elems:
        return 0
    w_data = w.data
    q_w, scale = hpu_ops.dynamic_quant(w_data, use_cguid=False)
    q_w_t = q_w.t().contiguous()
    scale_1d = scale.reshape(-1).float().contiguous()
    saved = w_data.numel()  # bf16 (2B) -> fp8 (1B) saves 1B/elem
    mod.weight = nn.Parameter(q_w_t, requires_grad=False)
    mod.weight_scale = nn.Parameter(scale_1d, requires_grad=False)
    mod.quant_method = method
    mod._input_quant_key = kFp8DynamicTokenSym
    del w_data, q_w
    return saved


class HpuQwen4ExpModel(nn.Module):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.hc_count = int(config.hc_count)
        self.hidden_size = int(config.hidden_size)

        # Slot budget: GDN compact allocator slot ids are
        # base_slot * num_gdn_groups + g_offset + 1 with num_gdn_groups == 1
        # (all 36 GDN layers share one group) and base_slot in [0, max_reqs),
        # so max id == max_reqs.  Add headroom for profile runs.
        max_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        profile_bs = max_reqs
        for env_key in ("VLLM_PROFILE_PROMPT", "VLLM_PROFILE_DECODE"):
            env_value = os.environ.get(env_key)
            if env_value:
                profile_bs = max(profile_bs, int(env_value.split(",")[0]))
        # Slot ids are base_slot * num_gdn_groups + g + 1; with >=2 GDN groups
        # the max id is max_reqs * num_gdn_groups. Size against the runner
        # bound (max_num_seqs * num_gdn_groups + 2) with headroom; see
        # hpu_model_runner.py compact GDN allocation.
        _gdn_groups = 2  # conservative; matches runner's _num_gdn_groups when compact
        _spec_cfg = vllm_config.speculative_config
        _num_spec = int(_spec_cfg.num_speculative_tokens) if (_spec_cfg and _spec_cfg.num_speculative_tokens) else 0
        self.num_slots = profile_bs * _gdn_groups * (_num_spec + 1) + (_num_spec + 1) + 8
        self._return_mtp_multi_hidden = (
            _spec_cfg is not None and getattr(_spec_cfg, "method", None) == "mtp"
        )
        # Compressed QSA rows per request: one per completed compress group.
        max_len = int(vllm_config.model_config.max_model_len)
        compress_ratio = int(getattr(config, "indexer_compress_ratio", 4) or 4)
        self.max_rows_per_req = (max_len + compress_ratio - 1) // compress_ratio

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            self.hidden_size,
            prefix=f"{prefix}.embed_tokens" if prefix else "embed_tokens",
        )

        layer_types = list(config.layer_types)
        ple_map = {abs_id - 1: idx for idx, abs_id in enumerate(sorted(set(config.ple_layer_ids or [])))}

        def get_layer(prefix: str) -> HpuQwen4ExpDecoderLayer:
            layer_idx = int(prefix.split(".")[-1])
            lt = layer_types[layer_idx]
            cls = HpuQwen4ExpGDNDecoderLayer if lt == "linear_attention" else HpuQwen4ExpQSADecoderLayer
            return cls(
                vllm_config,
                lt,
                layer_idx,
                ple_map.get(layer_idx),
                num_slots=self.num_slots,
                max_rows_per_req=self.max_rows_per_req,
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(int(config.num_hidden_layers),
                                                                    get_layer,
                                                                    prefix=f"{prefix}.layers")
        self._qsa_token_topk = int(getattr(config, "indexer_budget", getattr(config, "index_topk", 2048)))
        self.hyper_connection_mixer = HpuGatedResidual(
            config.hc_count,
            self.hidden_size,
            int(config.hc_lowrank),
            float(config.rms_norm_eps),
            use_combine=False,
            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
        )
        self._hpu_decode_group_start: int = 0
        self._warmed_decode_keys: set[tuple[Any, ...]] = set()
        self._skip_decode_guards: bool = (
            os.environ.get("VLLM_HPU_QWEN4_SKIP_DECODE_GUARDS", "1") != "0"
        )
        self._mask_invalid_moe_tokens: bool = bool(gaudi_envs.VLLM_HPU_MOE_MASK_INVALID_TOKENS)
        self._compile_sparse_qsa: bool = (
            os.environ.get("VLLM_HPU_QWEN4_COMPILE_SPARSE_QSA", "1") != "0"
        )
        self._first_qsa_attn: HpuQwen4ExpQSAAttention | None = next(
            (
                layer.self_attn
                for layer in self.layers
                if isinstance(getattr(layer, "self_attn", None), HpuQwen4ExpQSAAttention)
            ),
            None,
        )
        if self._first_qsa_attn is not None:
            _gpb = self._first_qsa_attn.indexer.groups_per_block
            _k = self._first_qsa_attn.indexer.block_topk
            self._qsa_min_sparse_blocks: int = (_k + _gpb - 1) // _gpb
        else:
            self._qsa_min_sparse_blocks = 16
        logger.info(
            "HpuQwen4ExpModel: slots=%d max_rows/req=%d layers=%d",
            self.num_slots,
            self.max_rows_per_req,
            len(self.layers),
        )

    def process_weights_after_loading(self) -> None:
        """Post-load weight preparation for Qwen4 on HPU.

        1. Pre-slices the key-only rows of ``indexer.index_qk_proj`` (128 of 640
           output rows) so dense decode / causal SDPA prefill skip 5x wasted
           indexer query projection work.
        2. When ``VLLM_HPU_QWEN4_FP8_SHARED_EXPERT=1`` (default on) and
           ``gaudi2_silu_mul_f8`` is available, quantizes ``shared_expert``
           (``gate_up_proj`` + ``down_proj``) to contiguous [K, N] per-channel
           FP8 and fuses ``SiluAndMul`` + dynamic FP8 quant via
           ``gaudi2_silu_mul_f8``.
        3. When ``VLLM_HPU_QWEN4_FP8_HC=1`` (default ``0`` opt-in; ``up`` for
           up-projection only), quantizes HyperConnection (``HpuGatedResidual``)
           low-rank linears (``input_mix_weight_down_block_inject`` /
           ``input_mix_weight_down`` and ``input_mix_weight_up``) to contiguous
           [K, N] per-channel FP8, halving ~0.68 GB/step of HC weight traffic.
        4. When ``VLLM_HPU_QWEN4_FP8_LINEAR=1``, quantizes large BF16 linears
           (>= ``VLLM_HPU_QWEN4_FP8_LINEAR_MIN_ELEMS``, default 8M elements: GDN
           ``in_proj_qkvz``/``out_proj`` and QSA ``qkv_proj``/``o_proj``) to
           contiguous [K, N] per-channel FP8, releasing BF16 weights and exposing
           ``kFp8DynamicTokenSym`` so GDN ``out_proj`` activates ``gdn_gated_rms_norm_f8``.
        """
        for layer in self.layers:
            attn = getattr(layer, "self_attn", None)
            indexer = getattr(attn, "indexer", None)
            if indexer is not None and not hasattr(indexer, "_index_k_weight"):
                w_qk = getattr(indexer.index_qk_proj, "weight", None)
                if w_qk is not None and w_qk.dtype == torch.bfloat16:
                    q_dim = indexer.index_n_heads * indexer.index_head_dim
                    k_w = w_qk.data[q_dim:q_dim + indexer.index_head_dim, :].contiguous()
                    indexer.register_buffer("_index_k_weight", k_w, persistent=False)

        want_shared_fp8 = (
            os.environ.get("VLLM_HPU_QWEN4_FP8_SHARED_EXPERT", "1") != "0"
            and not getattr(self, "_qwen4_fp8_shared_expert_done", False)
        )
        hc_fp8_mode = os.environ.get("VLLM_HPU_QWEN4_FP8_HC", "0").strip().lower()
        want_hc_fp8 = (
            hc_fp8_mode in ("1", "true", "yes", "up")
            and not getattr(self, "_qwen4_fp8_hc_done", False)
        )
        want_linear_fp8 = (
            os.environ.get("VLLM_HPU_QWEN4_FP8_LINEAR", "0") == "1"
            and not getattr(self, "_qwen4_fp8_linears_done", False)
        )
        if want_shared_fp8 or want_hc_fp8 or want_linear_fp8:
            import vllm_gaudi.extension.ops as hpu_ops
            try:
                import habana_frameworks.torch.core as htcore
            except ImportError:
                htcore = None

            method = _HPUOnlineFp8LinearMethod()

            if want_shared_fp8:
                try:
                    import vllm_gaudi.ops.hpu_gaudi2_fp8_tpc as fp8_tpc
                    silu_f8_ready = fp8_tpc.has_silu_mul_f8() and fp8_tpc.register_fused_silu_mul_f8()
                    max_silu_dim = fp8_tpc.MAX_SILU_MUL_F8_DIM
                except Exception:
                    silu_f8_ready = False
                    max_silu_dim = 0

                if silu_f8_ready:
                    se_converted = 0
                    se_prequant = 0
                    se_saved_bytes = 0
                    for layer in self.layers:
                        mlp = getattr(layer, "mlp", None)
                        shared = getattr(mlp, "shared_expert", None)
                        if shared is None:
                            continue
                        gate_up = getattr(shared, "gate_up_proj", None)
                        down = getattr(shared, "down_proj", None)
                        act_fn = getattr(shared, "act_fn", None)
                        if (not isinstance(act_fn, SiluAndMul)
                                or not isinstance(gate_up, LinearBase)
                                or not isinstance(down, LinearBase)):
                            continue
                        w_gu = getattr(gate_up, "weight", None)
                        w_dn = getattr(down, "weight", None)
                        if (w_gu is not None and w_gu.ndim == 2 and w_gu.dtype == torch.float8_e4m3fn
                                and w_dn is not None and w_dn.ndim == 2 and w_dn.dtype == torch.float8_e4m3fn
                                and isinstance(getattr(gate_up, "quant_method", None), _HPUOnlineFp8LinearMethod)
                                and isinstance(getattr(down, "quant_method", None), _HPUOnlineFp8LinearMethod)
                                and getattr(gate_up, "weight_scale", None) is not None
                                and getattr(down, "weight_scale", None) is not None):
                            # Already pre-quantized on disk: just attach the fused SwiGLU FP8 mixin.
                            orig_cls = type(shared)
                            if not issubclass(orig_cls, _HPUFp8SharedExpertMixin):
                                fp8_cls = _FP8_SHARED_EXPERT_CLASSES.get(orig_cls)
                                if fp8_cls is None:
                                    fp8_cls = type(
                                        f"HPUFp8{orig_cls.__name__}",
                                        (_HPUFp8SharedExpertMixin, orig_cls),
                                        {},
                                    )
                                    _FP8_SHARED_EXPERT_CLASSES[orig_cls] = fp8_cls
                                shared.__class__ = fp8_cls
                            se_prequant += 1
                            continue
                        if (type(getattr(gate_up, "quant_method", None)) is not UnquantizedLinearMethod
                                or type(getattr(down, "quant_method", None)) is not UnquantizedLinearMethod):
                            continue
                        if (w_gu is None or w_gu.ndim != 2 or w_gu.dtype != torch.bfloat16
                                or w_dn is None or w_dn.ndim != 2 or w_dn.dtype != torch.bfloat16):
                            continue
                        gu_out = int(w_gu.shape[0])
                        if gu_out <= 0 or (gu_out % 128) != 0 or (gu_out // 2) > max_silu_dim:
                            continue

                        se_saved_bytes += _quantize_bf16_linear_to_fp8(gate_up, method, hpu_ops)
                        se_saved_bytes += _quantize_bf16_linear_to_fp8(down, method, hpu_ops)
                        orig_cls = type(shared)
                        if not issubclass(orig_cls, _HPUFp8SharedExpertMixin):
                            fp8_cls = _FP8_SHARED_EXPERT_CLASSES.get(orig_cls)
                            if fp8_cls is None:
                                fp8_cls = type(
                                    f"HPUFp8{orig_cls.__name__}",
                                    (_HPUFp8SharedExpertMixin, orig_cls),
                                    {},
                                )
                                _FP8_SHARED_EXPERT_CLASSES[orig_cls] = fp8_cls
                            shared.__class__ = fp8_cls
                        se_converted += 1
                        if htcore is not None and se_converted % 8 == 0:
                            htcore.mark_step()
                    if htcore is not None and se_converted > 0:
                        htcore.mark_step()
                    self._qwen4_fp8_shared_expert_done = True
                    if se_converted > 0:
                        logger.info(
                            "HpuQwen4ExpModel: quantized %d shared_expert modules to per-channel FP8 "
                            "+ gaudi2_silu_mul_f8 (saved %.1f MiB HBM)",
                            se_converted,
                            se_saved_bytes / (1024 * 1024),
                        )
                    elif se_prequant > 0:
                        logger.info(
                            "HpuQwen4ExpModel: enabled gaudi2_silu_mul_f8 on %d pre-quantized FP8 shared_expert modules",
                            se_prequant,
                        )
                else:
                    self._qwen4_fp8_shared_expert_done = True

            if want_hc_fp8:
                hc_converted = 0
                hc_saved_bytes = 0
                quant_down = hc_fp8_mode != "up"
                for mod in self.modules():
                    if not isinstance(mod, HpuGatedResidual):
                        continue
                    targets: list[nn.Module] = []
                    if quant_down:
                        down_mod = (
                            getattr(mod, "input_mix_weight_down_block_inject", None)
                            if mod.use_combine
                            else getattr(mod, "input_mix_weight_down", None)
                        )
                        if down_mod is not None:
                            targets.append(down_mod)
                    up_mod = getattr(mod, "input_mix_weight_up", None)
                    if up_mod is not None:
                        targets.append(up_mod)
                    for lin in targets:
                        saved = _quantize_bf16_linear_to_fp8(lin, method, hpu_ops)
                        if saved == 0:
                            continue
                        hc_saved_bytes += saved
                        hc_converted += 1
                        if htcore is not None and hc_converted % 16 == 0:
                            htcore.mark_step()
                if htcore is not None and hc_converted > 0:
                    htcore.mark_step()
                self._qwen4_fp8_hc_done = True
                if hc_converted > 0:
                    logger.info(
                        "HpuQwen4ExpModel: quantized %d HyperConnection linears to per-channel FP8 "
                        "(mode=%s, saved %.1f MiB HBM)",
                        hc_converted,
                        hc_fp8_mode,
                        hc_saved_bytes / (1024 * 1024),
                    )

            if want_linear_fp8:
                converted = 0
                saved_bytes = 0
                # Quantize only large linear weights (>= 8M elements / 16 MiB in BF16:
                # GDN in_proj_qkvz & out_proj, QSA qkv_proj & o_proj). Smaller linears
                # (HyperConnection 8192x256, QSA indexer) stay BF16 because per-token
                # dynamic FP8 quant overhead outweighs their bandwidth savings at low batch.
                min_elems = int(os.environ.get("VLLM_HPU_QWEN4_FP8_LINEAR_MIN_ELEMS", "8000000"))
                for name, mod in self.named_modules():
                    if ".ple." in name or name.startswith("ple."):
                        continue
                    saved = _quantize_bf16_linear_to_fp8(mod, method, hpu_ops, min_elems=min_elems)
                    if saved == 0:
                        continue
                    saved_bytes += saved
                    converted += 1
                    if htcore is not None and converted % 16 == 0:
                        htcore.mark_step()
                if htcore is not None and converted > 0:
                    htcore.mark_step()
                self._qwen4_fp8_linears_done = True
                logger.info(
                    "HpuQwen4ExpModel: quantized %d BF16 linears to per-channel FP8 (saved %.1f MiB HBM)",
                    converted,
                    saved_bytes / (1024 * 1024),
                )

        # Wire qwen4_hc_gate_mix_f8 prequant emission to FP8 consumers in decode.
        from vllm_gaudi.ops import hpu_fp8 as _hpu_fp8
        hc_f8_attn = 0
        hc_f8_mlp = 0
        for layer in self.layers:
            attn_hc = getattr(layer, "attn_hyper_connection", None)
            attn_emit = False
            if attn_hc is not None and getattr(attn_hc, "_use_tpc_hc_f8", False):
                if layer.layer_type == "linear_attention":
                    lin = getattr(layer, "linear_attn", None)
                    if (lin is not None and not hasattr(lin, "in_proj_qkv")
                            and hasattr(lin, "in_proj_qkvz")
                            and get_input_quant_key(lin.in_proj_qkvz) == kFp8DynamicTokenSym):
                        attn_emit = True
                elif layer.layer_type in ATTENTION_LAYER_TYPES:
                    sa = getattr(layer, "self_attn", None)
                    qkv_proj = getattr(sa, "qkv_proj", None)
                    if qkv_proj is not None and get_input_quant_key(qkv_proj) == kFp8DynamicTokenSym:
                        attn_emit = True
            layer._attn_hc_emit_f8 = attn_emit
            if attn_emit:
                hc_f8_attn += 1

            mlp_hc = getattr(layer, "mlp_hyper_connection", None)
            mlp_emit = False
            slot: list[torch.Tensor | None] | None = None
            if mlp_hc is not None and getattr(mlp_hc, "_use_tpc_hc_f8", False):
                mlp = getattr(layer, "mlp", None)
                shared = getattr(mlp, "shared_expert", None)
                shared_consumes = (
                    shared is not None
                    and isinstance(shared, _HPUFp8SharedExpertMixin)
                    and hasattr(shared, "gate_up_proj")
                    and get_input_quant_key(shared.gate_up_proj) == kFp8DynamicTokenSym
                )
                experts = getattr(mlp, "experts", None)
                routed = getattr(experts, "routed_experts", experts)
                routed_qm = getattr(routed, "quant_method", None)
                routed_consumes = (
                    routed is not None
                    and (
                        getattr(routed, "_use_tpc_swiglu_moe", False)
                        or (
                            getattr(_hpu_fp8, "_HPU_MOE_GATHER", False)
                            and getattr(routed_qm, "_moe_gather_ok", False)
                        )
                    )
                )
                if shared_consumes or routed_consumes:
                    slot = [None, None]
                    if shared_consumes:
                        shared._hpu_prequant_slot = slot
                    if routed_consumes:
                        routed._hpu_prequant_slot = slot
                    mlp_emit = True
            layer._mlp_hc_emit_f8 = mlp_emit
            layer._mlp_prequant_slot = slot
            mlp_obj = getattr(layer, "mlp", None)
            experts_obj = getattr(mlp_obj, "experts", None)
            routed_obj = getattr(experts_obj, "routed_experts", experts_obj)
            if routed_obj is not None and getattr(routed_obj, "_use_tpc_swiglu_moe", False):
                mask_slot: list[torch.Tensor | None] = [None]
                routed_obj._hpu_token_mask_slot = mask_slot
                layer._mlp_token_mask_slot = mask_slot
                shared_obj = getattr(mlp_obj, "shared_expert", None)
                moe_cfg = getattr(routed_obj, "moe_config", None)
                if (
                    experts_obj is not None
                    and experts_obj is not routed_obj
                    and getattr(routed_obj, "_use_tpc_moe_combine_finalize", False)
                    and shared_obj is not None
                    and isinstance(shared_obj, _HPUFp8SharedExpertMixin)
                    and get_tensor_model_parallel_world_size() == 1
                    and getattr(moe_cfg, "dp_size", 1) == 1
                    and getattr(moe_cfg, "ep_size", 1) == 1
                    and not getattr(moe_cfg, "is_sequence_parallel", False)
                    and getattr(routed_obj, "expert_map", None) is None
                ):
                    experts_obj._hpu_fuse_shared_combine = True
            if mlp_emit:
                hc_f8_mlp += 1

        if hc_f8_attn > 0 or hc_f8_mlp > 0:
            logger.info(
                "HpuQwen4ExpModel: wired qwen4_hc_gate_mix_f8 prequant on %d attn + %d mlp layers",
                hc_f8_attn,
                hc_f8_mlp,
            )

    def compile_hpu_decode_groups(self, compile_fn) -> int:
        """Build compiled multi-layer decode groups (folding embed_tokens + PLE for single-PLE models)."""
        existing = getattr(self, "_hpu_decode_groups", None)
        if existing is not None:
            return len(existing)
        g = int(os.environ.get("VLLM_HPU_QWEN4_COMPILE_LAYER_GROUP_SIZE", "6"))
        if g <= 1 or get_tensor_model_parallel_world_size() != 1:
            return 0

        import types

        ple_indices = [idx for idx, layer in enumerate(self.layers) if getattr(layer, "ple", None) is not None]
        if len(ple_indices) == 1:
            ple_idx = ple_indices[0]
            pre_layers = tuple(self.layers[:ple_idx])
            ple_layer = self.layers[ple_idx]
            first_post_count = max(0, g - ple_idx - 1)
            post_end = min(len(self.layers), ple_idx + 1 + first_post_count)
            post_layers = tuple(self.layers[ple_idx + 1:post_end])
            remaining_layers = tuple(self.layers[post_end:])
            entry_is_last = len(remaining_layers) == 0

            entry_grp = HpuQwen4ExpDecodeEntryGroup(
                embed_tokens=self.embed_tokens,
                hc_count=self.hc_count,
                pre_layers=pre_layers,
                ple_layer=ple_layer,
                post_layers=post_layers,
                final_mixer=self.hyper_connection_mixer if entry_is_last else None,
                return_multi_hidden=self._return_mtp_multi_hidden if entry_is_last else False,
            )
            groups: list[nn.Module] = [
                torch.compile(
                    entry_grp,
                    backend="hpu_backend",
                    dynamic=False,
                    options={
                        "keep_input_mutations": True,
                        "guard_filter_fn": torch.compiler.skip_guard_on_all_nn_modules_unsafe,
                    },
                )
            ]
            fwd = HpuQwen4ExpDecodeLayerGroup.forward
            for gi, off in enumerate(range(0, len(remaining_layers), g), start=1):
                chunk = remaining_layers[off:off + g]
                is_last = (off + g) >= len(remaining_layers)
                grp = HpuQwen4ExpDecodeLayerGroup(
                    chunk,
                    final_mixer=self.hyper_connection_mixer if is_last else None,
                    return_multi_hidden=self._return_mtp_multi_hidden if is_last else False,
                )
                code = fwd.__code__.replace(co_name=f"forward_q4g{gi}")
                grp_cls = type(
                    f"HpuQwen4ExpDecodeLayerGroupG{gi}",
                    (HpuQwen4ExpDecodeLayerGroup, ),
                    {"forward": types.FunctionType(code, fwd.__globals__, code.co_name, fwd.__defaults__, fwd.__closure__)},
                )
                grp.__class__ = grp_cls
                groups.append(compile_fn(grp))
            object.__setattr__(self, "_hpu_decode_groups", tuple(groups))
            object.__setattr__(self, "_hpu_decode_folded_entry", True)
            object.__setattr__(self, "_hpu_decode_group_start", 0)

            # Also build a zero-graph-break sparse decode plan for >2048 ctx
            # (qsa_dense_decode_ok=False): split at every QSA layer so all GDN
            # + PLE runs stay fused under skip_guard_on_all_nn_modules_unsafe
            # with zero graph breaks, while each QSA layer dispatches through
            # its per-layer _compile_region wrapper (static_modules=False).
            qsa_indices = [
                idx for idx, layer in enumerate(self.layers)
                if getattr(layer, "layer_type", None) != "linear_attention"
            ]
            if qsa_indices and qsa_indices[0] > ple_idx:
                first_qsa = qsa_indices[0]
                sparse_entry_grp = HpuQwen4ExpDecodeEntryGroup(
                    embed_tokens=self.embed_tokens,
                    hc_count=self.hc_count,
                    pre_layers=tuple(self.layers[:ple_idx]),
                    ple_layer=ple_layer,
                    post_layers=tuple(self.layers[ple_idx + 1:first_qsa]),
                    final_mixer=None,
                    return_multi_hidden=False,
                )
                entry_fwd = HpuQwen4ExpDecodeEntryGroup.forward
                entry_code = entry_fwd.__code__.replace(co_name="forward_q4_sparse_entry")
                entry_cls = type(
                    "HpuQwen4ExpSparseDecodeEntryGroup",
                    (HpuQwen4ExpDecodeEntryGroup, ),
                    {"forward": types.FunctionType(entry_code, entry_fwd.__globals__, entry_code.co_name, entry_fwd.__defaults__, entry_fwd.__closure__)},
                )
                sparse_entry_grp.__class__ = entry_cls
                sparse_entry_compiled = torch.compile(
                    sparse_entry_grp,
                    backend="hpu_backend",
                    dynamic=False,
                    options={
                        "keep_input_mutations": True,
                        "guard_filter_fn": torch.compiler.skip_guard_on_all_nn_modules_unsafe,
                    },
                )
                sparse_steps: list[tuple[str, Any]] = []
                qsa_set = set(qsa_indices)
                idx = first_qsa
                si = 0
                while idx < len(self.layers):
                    if idx in qsa_set:
                        sparse_steps.append(("qsa", idx))
                        idx += 1
                    else:
                        run_start = idx
                        while idx < len(self.layers) and idx not in qsa_set:
                            idx += 1
                        run_layers = tuple(self.layers[run_start:idx])
                        sgrp = HpuQwen4ExpDecodeLayerGroup(
                            run_layers,
                            final_mixer=None,
                            return_multi_hidden=False,
                        )
                        scode = fwd.__code__.replace(co_name=f"forward_q4sg{si}")
                        sgrp_cls = type(
                            f"HpuQwen4ExpSparseDecodeLayerGroupG{si}",
                            (HpuQwen4ExpDecodeLayerGroup, ),
                            {"forward": types.FunctionType(scode, fwd.__globals__, scode.co_name, fwd.__defaults__, fwd.__closure__)},
                        )
                        sgrp.__class__ = sgrp_cls
                        sparse_steps.append(("gdn_group", compile_fn(sgrp)))
                        si += 1
                object.__setattr__(
                    self,
                    "_hpu_sparse_decode_plan",
                    (sparse_entry_compiled, tuple(sparse_steps)),
                )
            return len(groups)

        start_idx = 0
        for idx in ple_indices:
            start_idx = idx + 1
            object.__setattr__(
                self.layers[idx].ple,
                "_compiled_ple_decode_step",
                torch.compile(
                    self.layers[idx].ple._ple_decode_step,
                    backend="hpu_backend",
                    options={"keep_input_mutations": True},
                    dynamic=False,
                ),
            )
        tail_layers = tuple(self.layers[start_idx:])
        if len(tail_layers) < 2:
            return 0

        groups = []
        fwd = HpuQwen4ExpDecodeLayerGroup.forward
        for gi, off in enumerate(range(0, len(tail_layers), g)):
            chunk = tail_layers[off:off + g]
            is_last = (off + g) >= len(tail_layers)
            grp = HpuQwen4ExpDecodeLayerGroup(
                chunk,
                final_mixer=self.hyper_connection_mixer if is_last else None,
                return_multi_hidden=self._return_mtp_multi_hidden if is_last else False,
            )
            # Distinct forward code object per group so Dynamo cache entries
            # never collide under VLLM_FULL_WARMUP=1 (skip_guard_eval_unsafe).
            code = fwd.__code__.replace(co_name=f"forward_q4g{gi}")
            grp_cls = type(
                f"HpuQwen4ExpDecodeLayerGroupG{gi}",
                (HpuQwen4ExpDecodeLayerGroup, ),
                {"forward": types.FunctionType(code, fwd.__globals__, code.co_name, fwd.__defaults__, fwd.__closure__)},
            )
            grp.__class__ = grp_cls
            groups.append(compile_fn(grp))
        object.__setattr__(self, "_hpu_decode_groups", tuple(groups))
        object.__setattr__(self, "_hpu_decode_folded_entry", False)
        object.__setattr__(self, "_hpu_decode_group_start", start_idx)
        return len(groups)

    def _can_compile_sparse_decode(
        self,
        ple_md: HpuQwen4ExpForwardMetadata | None,
        num_tokens: int,
    ) -> bool:
        if (not self._compile_sparse_qsa
                or ple_md is None
                or ple_md.is_prompt
                or ple_md.qsa_dense_decode_ok):
            return False
        if self._first_qsa_attn is not None and self._first_qsa_attn.indexer.total_blocks <= 1:
            return False
        raw_md = ple_md.raw_attn_metadata
        bt = getattr(raw_md, "qsa_block_table_dev", None)
        return (
            bt is not None
            and bt.dim() == 2
            and bt.shape[0] > 0
            and bt.shape[1] >= self._qsa_min_sparse_blocks
            and ple_md.qsa_max_blocks >= self._qsa_min_sparse_blocks
            and num_tokens % int(bt.shape[0]) == 0
            and raw_md.slot_mapping is not None
            and raw_md.slot_mapping.numel() >= num_tokens
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _resolve_decode_moe_mask(
        self,
        ple_md: HpuQwen4ExpForwardMetadata,
        num_tokens: int,
    ) -> torch.Tensor | None:
        if not self._mask_invalid_moe_tokens or num_tokens < 2:
            return None
        raw_md = ple_md.raw_attn_metadata
        mask = getattr(raw_md, "moe_token_mask", None)
        if mask is not None and mask.numel() >= num_tokens:
            return mask.reshape(-1)[:num_tokens]
        if ple_md.state_indices is not None and ple_md.num_decodes > 1:
            return ple_md.token_mask
        return None

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        decode_groups = getattr(self, "_hpu_decode_groups", None)
        folded_entry = getattr(self, "_hpu_decode_folded_entry", False)
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds are required on HPU")
            flat_input_ids = input_ids.reshape(-1)
            num_tokens = int(flat_input_ids.shape[0])
            ple_md = _get_hpu_metadata(num_tokens)
            sparse_compiled_ok = self._can_compile_sparse_decode(ple_md, num_tokens)
            if (decode_groups is not None
                    and folded_entry
                    and ple_md is not None
                    and not ple_md.is_prompt
                    and (ple_md.qsa_dense_decode_ok or sparse_compiled_ok)
                    and ple_md.state_indices is not None
                    and ple_md.state_indices.numel() > 0):
                raw_md = ple_md.raw_attn_metadata
                load_idx = ple_md.state_indices
                store_idx = ple_md.store_indices
                assert store_idx is not None
                gdn_acc = getattr(raw_md, "gdn_num_accepted", None)
                gdn_rep = getattr(raw_md, "gdn_replay_n", None)
                gdn_rslots = getattr(raw_md, "gdn_replay_slots", None)
                moe_mask = self._resolve_decode_moe_mask(ple_md, num_tokens)
                qsa_bt = getattr(raw_md, "qsa_block_table_dev", None)
                dtsl = getattr(raw_md, "decode_total_seq_lens_tensor", None)
                sl_t = getattr(raw_md, "seq_lens_tensor", None)
                dec_key = (
                    num_tokens,
                    ple_md.num_decodes,
                    ple_md.spec_tokens,
                    bool(ple_md.qsa_dense_decode_ok),
                    ple_md.qsa_max_blocks,
                    int(raw_md.block_list.shape[0]) if raw_md.block_list is not None else 0,
                    raw_md.block_list.dtype if raw_md.block_list is not None else None,
                    tuple(raw_md.attn_bias.shape) if raw_md.attn_bias is not None else (),
                    tuple(raw_md.block_mapping.shape) if raw_md.block_mapping is not None else None,
                    tuple(raw_md.block_groups.shape) if raw_md.block_groups is not None else None,
                    raw_md.block_groups.dtype if raw_md.block_groups is not None else None,
                    tuple(raw_md.slot_mapping.shape) if raw_md.slot_mapping is not None else None,
                    raw_md.slot_mapping.dtype if raw_md.slot_mapping is not None else None,
                    tuple(qsa_bt.shape) if qsa_bt is not None else None,
                    qsa_bt.dtype if qsa_bt is not None else None,
                    (tuple(dtsl.shape), dtsl.dtype) if isinstance(dtsl, torch.Tensor) else None,
                    (tuple(sl_t.shape), sl_t.dtype) if isinstance(sl_t, torch.Tensor) else None,
                    bool(getattr(raw_md, "direct_gdn_state", False)),
                    tuple(load_idx.shape),
                    load_idx.dtype,
                    tuple(store_idx.shape),
                    store_idx.dtype,
                    tuple(gdn_acc.shape) if gdn_acc is not None else None,
                    tuple(gdn_rep.shape) if gdn_rep is not None else None,
                    tuple(gdn_rslots.shape) if gdn_rslots is not None else None,
                    tuple(moe_mask.shape) if moe_mask is not None else None,
                    tuple(positions.shape),
                    tuple(positions.stride()),
                    positions.dtype,
                    flat_input_ids.dtype,
                )
                skip_now = self._skip_decode_guards and dec_key in self._warmed_decode_keys
                guard_ctx = (
                    torch.compiler.set_stance(skip_guard_eval_unsafe=True)
                    if skip_now
                    else contextlib.nullcontext()
                )
                with guard_ctx:
                    hidden_states, block_output, injection, _ = decode_groups[0](
                        flat_input_ids, positions, load_idx, store_idx, gdn_acc, moe_mask
                    )
                    for grp in decode_groups[1:]:
                        hidden_states, block_output, injection = grp(
                            hidden_states, block_output, injection, positions, moe_mask
                        )
                if not skip_now:
                    self._warmed_decode_keys.add(dec_key)
                if self._return_mtp_multi_hidden:
                    return hidden_states, [block_output]
                return hidden_states

            sparse_plan = getattr(self, "_hpu_sparse_decode_plan", None)
            if (sparse_plan is not None
                    and ple_md is not None
                    and not ple_md.is_prompt
                    and not ple_md.qsa_dense_decode_ok
                    and ple_md.state_indices is not None
                    and ple_md.state_indices.numel() > 0):
                sparse_entry, sparse_steps = sparse_plan
                raw_md = ple_md.raw_attn_metadata
                load_idx = ple_md.state_indices
                store_idx = ple_md.store_indices
                assert store_idx is not None
                gdn_acc = getattr(raw_md, "gdn_num_accepted", None)
                gdn_rep = getattr(raw_md, "gdn_replay_n", None)
                gdn_rslots = getattr(raw_md, "gdn_replay_slots", None)
                moe_mask = self._resolve_decode_moe_mask(ple_md, num_tokens)
                sparse_dec_key = (
                    "sparse",
                    num_tokens,
                    bool(getattr(raw_md, "direct_gdn_state", False)),
                    tuple(load_idx.shape),
                    load_idx.dtype,
                    tuple(store_idx.shape),
                    store_idx.dtype,
                    tuple(gdn_acc.shape) if gdn_acc is not None else None,
                    tuple(gdn_rep.shape) if gdn_rep is not None else None,
                    tuple(gdn_rslots.shape) if gdn_rslots is not None else None,
                    tuple(moe_mask.shape) if moe_mask is not None else None,
                    tuple(positions.shape),
                    tuple(positions.stride()),
                    positions.dtype,
                    flat_input_ids.dtype,
                )
                skip_now = self._skip_decode_guards and sparse_dec_key in self._warmed_decode_keys
                if skip_now:
                    with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
                        hidden_states, block_output, injection, _ = sparse_entry(
                            flat_input_ids, positions, load_idx, store_idx, gdn_acc, moe_mask
                        )
                else:
                    hidden_states, block_output, injection, _ = sparse_entry(
                        flat_input_ids, positions, load_idx, store_idx, gdn_acc, moe_mask
                    )
                for kind, target in sparse_steps:
                    if kind == "gdn_group":
                        if skip_now:
                            with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
                                hidden_states, block_output, injection = target(
                                    hidden_states, block_output, injection, positions, moe_mask
                                )
                        else:
                            hidden_states, block_output, injection = target(
                                hidden_states, block_output, injection, positions, moe_mask
                            )
                    else:
                        hidden_states, block_output, injection = self.layers[target](
                            hidden_states=hidden_states,
                            prev_block_output=block_output,
                            prev_injection=injection,
                            positions=positions,
                            ple_md=ple_md,
                            input_ids=None,
                            is_decode=True,
                            moe_token_mask=moe_mask,
                        )
                if not skip_now:
                    self._warmed_decode_keys.add(sparse_dec_key)
                multi_hidden, sample_hidden, _ = self.hyper_connection_mixer.combine_and_mix(
                    hidden_states, block_output, injection
                )
                if self._return_mtp_multi_hidden:
                    return sample_hidden, [multi_hidden]
                del multi_hidden
                return sample_hidden

            hidden_states = self.embed_input_ids(flat_input_ids)
        else:
            hidden_states = inputs_embeds.reshape(-1, self.hidden_size)
            num_tokens = int(hidden_states.shape[0])
            if input_ids is None:
                # Multimodal dummy/profile runs may omit input_ids; synthesize zeros for PLE.
                input_ids = torch.zeros(num_tokens, dtype=torch.int64, device=hidden_states.device)
            ple_md = _get_hpu_metadata(num_tokens)

        # The runner may deliver input_ids batched ([bs, seq] prefill /
        # [bs, 1] decode); the HC stream expansion below tiles the hidden
        # dim of a flat [tokens, hidden] layout (upstream model.py gets a
        # flat ids tensor and repeats its 2-D embedding the same way).
        hidden_states = hidden_states.repeat(1, self.hc_count)

        block_output = None
        injection = None
        non_folded_sparse_ok = self._can_compile_sparse_decode(ple_md, num_tokens)
        if (decode_groups is not None
                and not folded_entry
                and ple_md is not None
                and not ple_md.is_prompt
                and (ple_md.qsa_dense_decode_ok or non_folded_sparse_ok)):
            raw_md = ple_md.raw_attn_metadata
            load_idx = getattr(raw_md, "load_indices_tensor", None)
            store_idx = getattr(raw_md, "store_indices_tensor", None)
            gdn_acc = getattr(raw_md, "gdn_num_accepted", None)
            gdn_rep = getattr(raw_md, "gdn_replay_n", None)
            gdn_rslots = getattr(raw_md, "gdn_replay_slots", None)
            moe_mask = self._resolve_decode_moe_mask(ple_md, num_tokens)
            qsa_bt = getattr(raw_md, "qsa_block_table_dev", None)
            dtsl = getattr(raw_md, "decode_total_seq_lens_tensor", None)
            sl_t = getattr(raw_md, "seq_lens_tensor", None)
            dec_key = (
                num_tokens,
                ple_md.num_decodes,
                ple_md.spec_tokens,
                bool(ple_md.qsa_dense_decode_ok),
                ple_md.qsa_max_blocks,
                int(raw_md.block_list.shape[0]) if raw_md.block_list is not None else 0,
                tuple(raw_md.attn_bias.shape) if raw_md.attn_bias is not None else (),
                raw_md.block_mapping is not None,
                raw_md.block_groups is not None,
                tuple(raw_md.slot_mapping.shape) if raw_md.slot_mapping is not None else None,
                raw_md.slot_mapping.dtype if raw_md.slot_mapping is not None else None,
                tuple(qsa_bt.shape) if qsa_bt is not None else None,
                qsa_bt.dtype if qsa_bt is not None else None,
                (tuple(dtsl.shape), dtsl.dtype) if isinstance(dtsl, torch.Tensor) else None,
                (tuple(sl_t.shape), sl_t.dtype) if isinstance(sl_t, torch.Tensor) else None,
                bool(getattr(raw_md, "direct_gdn_state", False)),
                tuple(load_idx.shape) if load_idx is not None else None,
                tuple(store_idx.shape) if store_idx is not None else None,
                tuple(gdn_acc.shape) if gdn_acc is not None else None,
                tuple(gdn_rep.shape) if gdn_rep is not None else None,
                tuple(gdn_rslots.shape) if gdn_rslots is not None else None,
                tuple(moe_mask.shape) if moe_mask is not None else None,
                tuple(positions.shape),
                tuple(positions.stride()),
                positions.dtype,
            )
            skip_now = self._skip_decode_guards and dec_key in self._warmed_decode_keys
            guard_ctx = (
                torch.compiler.set_stance(skip_guard_eval_unsafe=True)
                if skip_now
                else contextlib.nullcontext()
            )
            for layer in self.layers[:self._hpu_decode_group_start]:
                hidden_states, block_output, injection = layer(
                    hidden_states=hidden_states,
                    prev_block_output=block_output,
                    prev_injection=injection,
                    positions=positions,
                    ple_md=ple_md,
                    input_ids=input_ids,
                    is_decode=True,
                    moe_token_mask=moe_mask,
                )
            with guard_ctx:
                for grp in decode_groups:
                    hidden_states, block_output, injection = grp(
                        hidden_states, block_output, injection, positions, moe_mask
                    )
            if not skip_now:
                self._warmed_decode_keys.add(dec_key)
            if self._return_mtp_multi_hidden:
                return hidden_states, [block_output]
            return hidden_states

        is_decode_eager = ple_md is not None and not ple_md.is_prompt
        moe_mask_eager = (
            self._resolve_decode_moe_mask(ple_md, num_tokens)
            if (is_decode_eager and ple_md is not None)
            else None
        )
        for layer in self.layers:
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                ple_md=ple_md,
                input_ids=input_ids,
                is_decode=is_decode_eager,
                moe_token_mask=moe_mask_eager,
            )
        multi_hidden, sample_hidden, _ = \
            self.hyper_connection_mixer.combine_and_mix(
                hidden_states, block_output, injection)
        if self._return_mtp_multi_hidden:
            return sample_hidden, [multi_hidden]
        del multi_hidden
        return sample_hidden


# ---------------------------------------------------------------------------
# ForCausalLM / ForConditionalGeneration (language-model-only)
# ---------------------------------------------------------------------------

_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

# Checkpoint stores these projections separately; runtime packs each group
# into adjacent logical shards of a MergedColumnParallelLinear.  Keys anchor
# on the parent module name (upstream _EXTRA_WEIGHTS_MAPPER): the merge only
# applies to per-layer combine HCs (attn_hyper_connection./
# mlp_hyper_connection.) — the final hyper_connection_mixer keeps separate
# down/up projections (use_combine=False) and must NOT match.  The GDN
# split-projection stacks mirror upstream Qwen3_5Model.hf_to_vllm_mapper
# (this checkpoint ships the Qwen3.5-style split in_proj layout).
_HF_TO_VLLM_MAPPER = WeightsMapper(
    orig_to_new_prefix={},
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight":
        ("hyper_connection.input_mix_weight_down_block_inject.weight", 0),
        "hyper_connection.block_inject_weight.weight":
        ("hyper_connection.input_mix_weight_down_block_inject.weight", 1),
        "ple.key_proj.weight": ("ple.kv_proj.weight", 0),
        "ple.value_proj.weight": ("ple.kv_proj.weight", 1),
        ".in_proj_qkv": (".in_proj_qkvz", (0, 1, 2)),
        ".in_proj_z": (".in_proj_qkvz", 3),
        ".in_proj_b": (".in_proj_ba", 0),
        ".in_proj_a": (".in_proj_ba", 1),
        # QSA attention layers ship q/k/v split; the port (like upstream)
        # builds a fused QKVParallelLinear.  Same stacked rewrite as
        # upstream Qwen3NextModel.hf_to_vllm_mapper (string shard ids, which
        # AutoWeightsLoader routes to the q/k/v spans of qkv_proj).  The
        # leading-dot anchor keeps indexer.index_qk_proj / ple.key_proj /
        # GDN in_proj_* keys out of the match.
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
        # Shared expert ships gate/up split; Qwen3NextSparseMoeBlock builds
        # the fused MergedColumnParallelLinear (same rewrite as upstream
        # Qwen3NextModel.hf_to_vllm_mapper).  Routed experts keep separate
        # gate_proj/up_proj names (loaded by FusedMoE's own loader) and must
        # not match — the ".shared_expert." anchor ensures they don't; mtp.*
        # keys are dropped by _remap before this mapper ever sees them.
        ".shared_expert.gate_proj": (".shared_expert.gate_up_proj", 0),
        ".shared_expert.up_proj": (".shared_expert.gate_up_proj", 1),
    },
)


class HpuQwen4ExpForCausalLM(nn.Module, IsHybrid):
    supports_mtp_aux_hidden_states = True
    # Checkpoint-name -> in-tree-name renames, consumed by
    # ``configure_quant_config`` for the quant config's ignored layers
    # (same rewrite this class's ``load_weights`` applies to weight names);
    # mirrors upstream Qwen4ExpForCausalLM.hf_to_vllm_mapper.
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"model.language_model.": "model."})
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if vllm_config.cache_config is not None and \
                getattr(vllm_config.cache_config, "mamba_cache_mode",
                        "align") == "all":
            raise NotImplementedError("Qwen4Exp currently does not support 'all' prefix caching, "
                                      "please use '--mamba-cache-mode=align' instead")
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self._prequant_meta = _get_qwen4_prequant_meta(vllm_config.model_config.hf_config)
        self._ple_prehalved: bool = bool(self._prequant_meta and self._prequant_meta.get("ple_gaudi2_halved"))
        self.model = HpuQwen4ExpModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(
            self.model.vocab_size,
            self.model.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(self.model.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def process_weights_after_loading(self) -> None:
        self.model.process_weights_after_loading()

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        # Language-only serving: M-RoPE ids collapse to plain positions
        # (delta 0), matching upstream Qwen4ExpForCausalLM exactly.
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def _remap(self, weights: Iterable[tuple[str, torch.Tensor]]):
        for name, weight in weights:
            if name.startswith("mtp.") or ".mtp." in name:
                continue
            if ".visual." in name or name.startswith("visual."):
                continue
            if name.endswith("rotary_emb.inv_freq"):
                continue
            yield name, weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        params_dict = dict(self.named_parameters())
        buffers_dict = dict(self.named_buffers())

        from vllm_gaudi.extension.runtime import get_config
        need_ple_halve = bool(get_config().scale_adjustment) and not self._ple_prehalved

        ngram_shards: dict[str, list[tuple[int, torch.Tensor]]] = {}
        regular: list[tuple[str, torch.Tensor]] = []

        def _inner(n: str) -> str:
            # ``params_dict``/``buffers_dict`` are inner-module-relative,
            # while checkpoint names carry the ``model.language_model.``
            # wrapper prefix.  The regular path applies this same rename
            # before AutoWeightsLoader (below); the PLE branches must apply
            # it BEFORE their direct dict lookups too.  Without the rename
            # the lookups silently missed every PLE hash buffer
            # (layer_multipliers stayed at its zeros init -> every hashed id
            # collapsed to offsets[h]; weight_scale stayed at 1.0 -> the
            # gathered FP8 rows dequantized ~5000x too large), producing
            # deterministic near-uniform logits with zero loader errors
            # (buffers are never missing-checked; weight_scale is swallowed
            # by _IGNORED_MISSING_SUFFIXES).
            if n.startswith("model.language_model."):
                return "model." + n[len("model.language_model."):]
            return n

        for name, weight in self._remap(weights):
            if ".ple_embedding.ngram_embedding.shard_" in name and \
                    name.endswith(".weight"):
                shard_text = name.split(".shard_")[-1][:-len(".weight")]
                if shard_text.isdigit():
                    layer_key = name.split(".ple_embedding.")[0]
                    ngram_shards.setdefault(layer_key, []).append((int(shard_text), weight))
                    continue
            if ".ple_embedding.ngram_embedding.weight_scale" in name:
                target = _inner(
                    name.replace(".ple_embedding.ngram_embedding.weight_scale", ".ple_embedding.weight_scale"))
                buf = params_dict.get(target)
                if buf is not None:
                    scale_t = weight.to(buf.dtype).reshape_as(buf.data)
                    if need_ple_halve:
                        scale_t = scale_t * 2.0
                    buf.data.copy_(scale_t)
                    loaded.add(target)
                    logger.info(
                        "%s loaded: %s (gaudi2_halve=%s, prehalved=%s)",
                        target,
                        buf.data.float().tolist(),
                        need_ple_halve,
                        self._ple_prehalved,
                    )
                else:
                    logger.warning(
                        "PLE weight_scale %r did not resolve to any "
                        "parameter (target %r) — FP8 table would "
                        "dequantize at scale 1.0", name, target)
                continue
            matched_buffer = False
            for ckpt_name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                if name.endswith(f".{ckpt_name}"):
                    target = _inner(name)
                    buf = buffers_dict.get(target)
                    if buf is not None and \
                            tuple(buf.shape) == tuple(weight.shape):
                        buf.copy_(weight.to(buf.device))
                        loaded.add(target)
                        if ckpt_name == "layer_multipliers":
                            logger.info("%s loaded: %s", target, buf.tolist())
                    else:
                        logger.warning(
                            "PLE hash buffer %r did not resolve "
                            "(target %r, buf %s, shape %s vs %s) — "
                            "n-gram lookup would run on init state", name, target, buf is not None,
                            None if buf is None else tuple(buf.shape), tuple(weight.shape))
                    matched_buffer = True
                    break
            if not matched_buffer:
                regular.append((name, weight))

        # Stack PLE n-gram embedding shards into the per-layer tables.
        try:
            import habana_frameworks.torch.core as htcore
        except Exception:
            htcore = None
        for layer_key, shards in ngram_shards.items():
            embedding = self._find_ngram_embedding(layer_key)
            if embedding is None:
                continue
            for idx_s, (shard_index, weight) in enumerate(shards, start=1):
                embedding.copy_shard_(shard_index, weight, halve_fp8=need_ple_halve)
                if need_ple_halve and htcore is not None and embedding.weight.data.device.type == "hpu" and idx_s % 8 == 0:
                    htcore.mark_step()
            if need_ple_halve and htcore is not None and embedding.weight.data.device.type == "hpu":
                htcore.mark_step()
            loaded.add(f"{layer_key}.ple_embedding.weight")
            logger.info(
                "%s.ple_embedding.weight: %d shards copied (gaudi2_halve=%s); table on %s "
                "(%s bytes, views as %s at gather)",
                layer_key,
                len(shards),
                need_ple_halve,
                embedding.weight.data.device,
                embedding.weight.data.dtype,
                torch.float8_e4m3fn,
            )

        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_IGNORED_MISSING_SUFFIXES.copy(),
        )
        remapped = []
        for name, weight in regular:
            new_name = name
            if new_name.startswith("model.language_model."):
                new_name = "model." + new_name[len("model.language_model."):]
            remapped.append((new_name, weight))
        regular.clear()
        remapped = _load_qwen4_prequant_weights(self, remapped, loaded, prequant_meta=self._prequant_meta)
        loaded.update(loader.load_weights(remapped, mapper=_HF_TO_VLLM_MAPPER))
        return loaded

    def _find_ngram_embedding(self, layer_key: str) -> Any | None:
        """Locate the HpuQwen4ExpNGramEmbedding for a checkpoint layer key.

        ``layer_key`` is the checkpoint path up to ``.ngram_embedding.``
        minus that suffix, e.g. ``model.language_model.layers.1.ple``.
        ``load_weights`` runs on the inner ForCausalLM (the wrapper
        delegates), whose ``named_modules`` names are relative to it, so
        strip the checkpoint's ``model.language_model.`` wrapper prefix
        and re-root at this module's ``model.`` child, keeping the
        ``.ple_embedding`` leaf (e.g. ``model.layers.1.ple.ple_embedding``).
        """
        prefix, _, rest = layer_key.partition("model.language_model.")
        probe = f"{prefix}model.{rest}.ple_embedding"
        for name, module in self.named_modules():
            if isinstance(module, HpuQwen4ExpNGramEmbedding) and name == probe:
                return module
        return None

    # -- IsHybrid contract (GDN state-cache sizing; mirrors upstream
    #    Qwen4ExpForCausalLM) ------------------------------------------------

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0)
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, ...]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types}

    @classmethod
    def get_mamba_specs_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[MambaSpec, ...]:
        """MambaSpecs whose sizing the engine must account for.

        Unlike upstream (which also returns a PLE short-conv spec), the PLE
        layer on HPU keeps its ring buffers inside the module (eager scratch,
        not engine-managed state), so only the GDN spec is declared.
        """
        return (MambaSpec(
            shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
            dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
            block_size=-1,
        ), )


class HpuQwen4ExpProcessingInfo(Qwen3VLProcessingInfo):

    def get_hf_config(self):
        return self.ctx.get_hf_config()


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=HpuQwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class HpuQwen4ExpForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Qwen4 / Qwen4Exp conditional generation wrapper with full ViT + M-RoPE on HPU."""

    requires_raw_input_tokens = True
    supports_mtp_aux_hidden_states = True
    hf_to_vllm_mapper = _QWEN4EXP_HF_TO_VLLM_MAPPER
    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | (
        HpuQwen4ExpForCausalLM.packed_modules_mapping
    )

    is_hybrid = True
    get_gdn_mamba_state_dtype_from_config = \
        HpuQwen4ExpForCausalLM.get_gdn_mamba_state_dtype_from_config
    get_gdn_mamba_state_shape_from_config = \
        HpuQwen4ExpForCausalLM.get_gdn_mamba_state_shape_from_config
    get_mamba_state_dtype_from_config = \
        HpuQwen4ExpForCausalLM.get_mamba_state_dtype_from_config
    get_mamba_state_shape_from_config = \
        HpuQwen4ExpForCausalLM.get_mamba_state_shape_from_config
    get_mamba_state_copy_func = \
        HpuQwen4ExpForCausalLM.get_mamba_state_copy_func
    get_mamba_state_copy_funcs = \
        HpuQwen4ExpForCausalLM.get_mamba_state_copy_funcs
    get_mamba_specs_from_config = \
        HpuQwen4ExpForCausalLM.get_mamba_specs_from_config

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = (
            True if multimodal_config is None else bool(getattr(multimodal_config, "language_model_only", False))
        )

        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = []
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = False
        self.deepstack_num_level = 0
        self.visual_dim = getattr(config.vision_config, "out_hidden_size", config.text_config.hidden_size)
        self.multiscale_dim = 0

        with self._mark_language_model(vllm_config):
            self.language_model = HpuQwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.language_model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def process_weights_after_loading(self) -> None:
        self.language_model.model.process_weights_after_loading()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        visual_weights: list[tuple[str, torch.Tensor]] = []
        lm_weights: list[tuple[str, torch.Tensor]] = []
        for name, weight in weights:
            if name.startswith("model.visual.") or name.startswith("visual."):
                if not self.language_model_only:
                    vname = name[len("model."):] if name.startswith("model.visual.") else name
                    visual_weights.append((vname, weight))
            else:
                lm_weights.append((name, weight))

        loaded = {f"language_model.{k}" for k in self.language_model.load_weights(lm_weights)}
        if visual_weights and not self.language_model_only:
            vis_loader = AutoWeightsLoader(self, ignore_unexpected_suffixes=_IGNORED_MISSING_SUFFIXES.copy())
            vis_loaded = vis_loader.load_weights(visual_weights)
            loaded.update(vis_loaded)
        return loaded


class HpuQwen4ExpMultiTokenPredictor(nn.Module):
    """Qwen4Exp native 1-layer MTP predictor (scheme A: multi-stream HC hidden).

    Reuses ``HpuQwen4ExpQSADecoderLayer`` (full QSA + 256E FP8 MoE + TPC HC)
    and ``HpuGatedResidual``. Emits ``(sample_hidden [N, H], multi_hidden [N, HC*H])``
    so the LM head scores the collapsed stream while subsequent draft steps feed
    the pre-final-mixer multi-stream hidden state.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "mtp",
        create_embed_tokens: bool = True,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.hidden_size = int(config.hidden_size)
        self.hc_count = int(config.hc_count)
        self.num_mtp_layers = int(getattr(config, "mtp_num_hidden_layers", 1) or 1)

        self.embed_tokens: Any = (
            VocabParallelEmbedding(
                self.vocab_size,
                self.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
            if create_embed_tokens
            else None
        )
        quant_config = vllm_config.quant_config
        self.fc_embedding = ColumnParallelLinear(
            self.hidden_size,
            self.hidden_size,
            gather_output=True,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "fc_embedding"),
        )
        self.fc_hidden = ColumnParallelLinear(
            self.hidden_size,
            self.hidden_size,
            gather_output=True,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "fc_hidden"),
        )
        self.pre_fc_norm_embedding = GemmaRMSNorm(
            self.hidden_size,
            eps=float(config.rms_norm_eps),
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            self.hidden_size * self.hc_count,
            eps=float(config.rms_norm_eps),
        )
        # Paged indexer buffers are allocated lazily inside bind_kv_cache (0 bytes here).
        num_slots = 0
        max_len = int(vllm_config.model_config.max_model_len)
        compress_ratio = int(getattr(config, "indexer_compress_ratio", 4) or 4)
        max_rows_per_req = (max_len + compress_ratio - 1) // compress_ratio
        self._max_model_len = max_len
        self.layers = nn.ModuleList([
            HpuQwen4ExpQSADecoderLayer(
                vllm_config,
                "full_attention",
                layer_idx=idx,
                ple_dense_layer_id=None,
                num_slots=num_slots,
                max_rows_per_req=max_rows_per_req,
                prefix=f"{prefix}.layers.{idx}",
            )
            for idx in range(self.num_mtp_layers)
        ])
        self.hyper_connection_mixer = HpuGatedResidual(
            self.hc_count,
            self.hidden_size,
            int(config.hc_lowrank),
            float(config.rms_norm_eps),
            use_combine=False,
            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
        )
        self._qsa_token_topk = int(getattr(config, "indexer_budget", getattr(config, "index_topk", 2048)))
        self._warmed_decode_keys: set[tuple[Any, ...]] = set()
        self._skip_decode_guards: bool = (
            os.environ.get("VLLM_HPU_QWEN4_SKIP_DECODE_GUARDS", "1") != "0"
        )
        self._compile_sparse_qsa: bool = (
            os.environ.get("VLLM_HPU_QWEN4_COMPILE_SPARSE_QSA", "1") != "0"
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def process_weights_after_loading(self) -> None:
        HpuQwen4ExpModel.process_weights_after_loading(self)  # type: ignore[arg-type]
        want_fc_fp8 = os.environ.get(
            "VLLM_HPU_QWEN4_FP8_MTP_FC",
            os.environ.get("VLLM_HPU_QWEN4_FP8_LINEAR", "0"),
        ) == "1"
        if want_fc_fp8 and not getattr(self, "_mtp_fp8_fc_done", False):
            import vllm_gaudi.extension.ops as hpu_ops
            try:
                import habana_frameworks.torch.core as htcore
            except ImportError:
                htcore = None
            method = _HPUOnlineFp8LinearMethod()
            saved_bytes = 0
            converted = 0
            for fc_mod in (self.fc_embedding, self.fc_hidden):
                saved = _quantize_bf16_linear_to_fp8(fc_mod, method, hpu_ops, min_elems=0)
                if saved > 0:
                    saved_bytes += saved
                    converted += 1
            if htcore is not None and converted > 0:
                htcore.mark_step()
            self._mtp_fp8_fc_done = True
            if converted > 0:
                logger.info(
                    "HpuQwen4ExpMultiTokenPredictor: quantized %d MTP fc linears to per-channel FP8 "
                    "(saved %.1f MiB HBM)",
                    converted,
                    saved_bytes / (1024 * 1024),
                )

    def _forward_decode_compiled(
        self,
        flat_input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_flat: torch.Tensor,
        reuse_qsa_indexer_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_qsa_indexer_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inputs_embeds = self.embed_input_ids(flat_input_ids)
        inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
        inputs_embeds = self.fc_embedding(inputs_embeds)

        num_tokens = hidden_flat.shape[0]
        hidden_norm = self.pre_fc_norm_hidden(hidden_flat)
        hidden_branches = self.fc_hidden(hidden_norm.view(num_tokens * self.hc_count, self.hidden_size)).view(
            num_tokens, self.hc_count, self.hidden_size
        )
        hidden_states = (inputs_embeds.unsqueeze(-2) + hidden_branches).flatten(-2)

        layer = self.layers[0]
        if reuse_qsa_indexer_state is not None or return_qsa_indexer_state:
            hidden_states, block_output, injection, qsa_state = layer.forward_with_qsa_indexer(
                hidden_states=hidden_states,
                positions=positions,
                reuse_indexer_state=reuse_qsa_indexer_state,
                return_indexer_state=return_qsa_indexer_state,
            )
        else:
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=None,
                prev_injection=None,
                positions=positions,
                ple_md=None,
                input_ids=None,
                is_decode=True,
            )
            qsa_state = None
        multi_hidden, sample_hidden, _ = self.hyper_connection_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if return_qsa_indexer_state:
            assert qsa_state is not None
            return sample_hidden, multi_hidden, qsa_state[0], qsa_state[1]
        return sample_hidden, multi_hidden

    def _forward_prefill_compiled(
        self,
        flat_input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs_embeds = self.embed_input_ids(flat_input_ids)
        inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
        inputs_embeds = self.fc_embedding(inputs_embeds)

        num_tokens = hidden_flat.shape[0]
        hidden_norm = self.pre_fc_norm_hidden(hidden_flat)
        hidden_branches = self.fc_hidden(hidden_norm.view(num_tokens * self.hc_count, self.hidden_size)).view(
            num_tokens, self.hc_count, self.hidden_size
        )
        hidden_states = (inputs_embeds.unsqueeze(-2) + hidden_branches).flatten(-2)

        layer = self.layers[0]
        hidden_states, block_output, injection = layer(
            hidden_states=hidden_states,
            prev_block_output=None,
            prev_injection=None,
            positions=positions,
            ple_md=None,
            input_ids=None,
            is_decode=False,
        )
        multi_hidden, sample_hidden, _ = self.hyper_connection_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        return sample_hidden, multi_hidden

    def compile_hpu_decode_graph(self, compile_fn) -> bool:
        if getattr(self, "_compiled_decode_step", None) is not None:
            return True
        # Compile per-layer fallback for multimodal / multi-layer prefill without
        # replacing self.layers[i], so _forward_decode_compiled traces raw modules.
        if getattr(self, "_compiled_prefill_layers", None) is None:
            object.__setattr__(
                self,
                "_compiled_prefill_layers",
                tuple(compile_fn(layer) for layer in self.layers),
            )
        if self.num_mtp_layers != 1:
            return False
        object.__setattr__(
            self,
            "_compiled_decode_step",
            compile_fn(self._forward_decode_compiled),
        )
        object.__setattr__(
            self,
            "_compiled_prefill_step",
            compile_fn(self._forward_prefill_compiled),
        )
        return True

    def _get_decode_compiled_key(
        self,
        num_tokens: int,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_flat: torch.Tensor,
    ) -> tuple[Any, ...] | None:
        md = _get_hpu_metadata(num_tokens)
        if md is None or md.is_prompt:
            return None
        raw_md = md.raw_attn_metadata
        has_qsa_bt = getattr(raw_md, "qsa_block_table_dev", None) is not None
        dense_ok = (
            self._max_model_len <= self._qsa_token_topk
            or md.qsa_dense_decode_ok
            or (
                not has_qsa_bt
                and raw_md.block_list is not None
                and int(raw_md.block_list.shape[0]) * md.block_size <= self._qsa_token_topk
            )
        )
        if dense_ok:
            if not (raw_md.block_list is not None and raw_md.block_mapping is not None
                    and raw_md.attn_bias is not None and raw_md.block_groups is not None):
                return None
        else:
            bt = getattr(raw_md, "qsa_block_table_dev", None)
            qsa_attn = self.layers[0].self_attn if self.num_mtp_layers > 0 else None
            if isinstance(qsa_attn, HpuQwen4ExpQSAAttention):
                gpb = qsa_attn.indexer.groups_per_block
                min_sparse_blocks = (qsa_attn.indexer.block_topk + gpb - 1) // gpb
                total_blocks_ok = qsa_attn.indexer.total_blocks > 1 and bool(qsa_attn._compile_sparse_qsa)
            else:
                min_sparse_blocks = 16
                total_blocks_ok = False
            sparse_ok = (
                self._compile_sparse_qsa
                and total_blocks_ok
                and bt is not None
                and bt.dim() == 2
                and bt.shape[0] > 0
                and bt.shape[1] >= min_sparse_blocks
                and md.qsa_max_blocks >= min_sparse_blocks
                and num_tokens % int(bt.shape[0]) == 0
                and raw_md.slot_mapping is not None
                and raw_md.slot_mapping.numel() >= num_tokens
            )
            if not sparse_ok:
                return None

        def _tdesc(t: Any) -> tuple[tuple[int, ...], Any] | None:
            return (tuple(t.shape), t.dtype) if isinstance(t, torch.Tensor) else None

        return (
            num_tokens,
            md.num_decodes,
            md.spec_tokens,
            bool(dense_ok),
            bool(md.qsa_dense_decode_ok),
            md.qsa_max_blocks,
            _tdesc(raw_md.block_list),
            _tdesc(raw_md.block_mapping),
            _tdesc(raw_md.block_groups),
            _tdesc(raw_md.attn_bias),
            _tdesc(raw_md.slot_mapping),
            _tdesc(getattr(raw_md, "qsa_block_table_dev", None)),
            _tdesc(getattr(raw_md, "load_indices_tensor", None)),
            _tdesc(getattr(raw_md, "store_indices_tensor", None)),
            _tdesc(getattr(raw_md, "decode_total_seq_lens_tensor", None)),
            _tdesc(getattr(raw_md, "seq_lens_tensor", None)),
            _tdesc(getattr(raw_md, "query_start_loc", None)),
            tuple(positions.shape),
            tuple(positions.stride()),
            positions.dtype,
            input_ids.dtype,
            hidden_flat.dtype,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert hidden_states is not None
        hc_dim = self.hc_count * self.hidden_size
        hidden_flat = hidden_states.reshape(-1, hc_dim)
        num_tokens = int(hidden_flat.shape[0])
        if not (positions.dim() == 2 and positions.shape[0] == 3 and positions.shape[1] == num_tokens):
            positions = positions.reshape(-1)

        compiled_step = getattr(self, "_compiled_decode_step", None)
        if compiled_step is not None and inputs_embeds is None and input_ids is not None:
            dec_key = self._get_decode_compiled_key(num_tokens, input_ids, positions, hidden_flat)
            if dec_key is not None:
                skip_now = self._skip_decode_guards and dec_key in self._warmed_decode_keys
                guard_ctx = (
                    torch.compiler.set_stance(skip_guard_eval_unsafe=True)
                    if skip_now
                    else contextlib.nullcontext()
                )
                with guard_ctx:
                    out = compiled_step(input_ids.reshape(-1), positions, hidden_flat)
                if not skip_now:
                    self._warmed_decode_keys.add(dec_key)
                return out
            md = _get_hpu_metadata(num_tokens)
            if md is not None and not md.is_prompt and self.num_mtp_layers == 1:
                return self._forward_decode_compiled(input_ids.reshape(-1), positions, hidden_flat)

        compiled_prefill = getattr(self, "_compiled_prefill_step", None)
        if compiled_prefill is not None and inputs_embeds is None and input_ids is not None:
            return compiled_prefill(input_ids.reshape(-1), positions, hidden_flat)

        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids.reshape(-1))
        else:
            inputs_embeds = inputs_embeds.reshape(-1, self.hidden_size)

        inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
        inputs_embeds = self.fc_embedding(inputs_embeds)

        hidden_flat = self.pre_fc_norm_hidden(hidden_flat)
        hidden_branches = self.fc_hidden(hidden_flat.view(num_tokens * self.hc_count, self.hidden_size)).view(
            num_tokens, self.hc_count, self.hidden_size
        )
        hidden_states = (inputs_embeds.unsqueeze(-2) + hidden_branches).flatten(-2)

        compiled_layers = getattr(self, "_compiled_prefill_layers", None)
        layer_idx = spec_step_idx % self.num_mtp_layers
        layer = compiled_layers[layer_idx] if compiled_layers is not None else self.layers[layer_idx]
        hidden_states, block_output, injection = layer(
            hidden_states=hidden_states,
            prev_block_output=None,
            prev_injection=None,
            positions=positions,
            ple_md=None,
            input_ids=None,
            is_decode=False,
        )
        multi_hidden, sample_hidden, _ = self.hyper_connection_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        return sample_hidden, multi_hidden


def build_qwen4_draft_vocab_ids(
    vocab_size: int,
    target_size: int,
    special_ids: Iterable[int] = (),
    vocab_file: str | None = None,
) -> list[int]:
    """Build a sorted, 128-aligned shortlist of token IDs for truncated MTP drafting.

    Always preserves single-byte tokens (0..255) and special/added tokens so chat
    boundaries, thinking tags, and byte fallbacks remain draftable. For Qwen4's
    248,320-token vocabulary (where [0..95500) is BPE-ranked ASCII/code and
    [95500..147456) is BPE-ranked CJK), allocates a bilingual EN/code + CJK split
    unless an explicit calibrated ``vocab_file`` is supplied.
    """
    special_list = [
        int(sid) for sid in special_ids
        if not isinstance(sid, bool) and 0 <= int(sid) < vocab_size
    ]
    must_have: set[int] = set(range(min(256, vocab_size)))
    must_have.update(special_list)
    if vocab_size == 248320 and not special_list:
        must_have.update(range(248044, 248077))

    file_ids: list[int] | None = None
    if vocab_file:
        import json
        try:
            with open(vocab_file, encoding="utf-8") as f:
                raw_text = f.read().strip()
        except OSError as exc:
            raise ValueError(
                f"Failed to read VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_FILE={vocab_file!r}: {exc}"
            ) from exc
        if not raw_text:
            raise ValueError(
                f"VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_FILE={vocab_file!r} is empty"
            )
        if raw_text.startswith("{") or raw_text.startswith("["):
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_FILE={vocab_file!r}: {exc}"
                ) from exc
            if isinstance(parsed, dict):
                if "token_ids" not in parsed or not isinstance(parsed["token_ids"], list):
                    raise ValueError(
                        f"VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_FILE={vocab_file!r} dict must contain a 'token_ids' list"
                    )
                raw_ids = parsed["token_ids"]
            elif isinstance(parsed, list):
                raw_ids = parsed
            else:
                raise ValueError(
                    f"VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_FILE={vocab_file!r} must be a JSON list or dict"
                )
        else:
            raw_ids = raw_text.split()
        file_ids = []
        for entry in raw_ids:
            if isinstance(entry, bool):
                raise ValueError(
                    f"Boolean token id {entry!r} in VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_FILE={vocab_file!r}"
                )
            try:
                itid = int(entry)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid token id {entry!r} in VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_FILE={vocab_file!r}"
                ) from exc
            if 0 <= itid < vocab_size:
                file_ids.append(itid)
        if not file_ids:
            raise ValueError(
                f"VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_FILE={vocab_file!r} contained no valid token IDs in [0, {vocab_size})"
            )
        if target_size <= 0:
            inferred = len(must_have | set(file_ids))
            target_size = ((inferred + 127) // 128) * 128

    if target_size <= 0 or target_size >= vocab_size:
        return list(range(vocab_size))
    min_aligned = ((len(must_have) + 127) // 128) * 128
    aligned = max(256, min_aligned, (target_size // 128) * 128)
    if aligned >= vocab_size:
        return list(range(vocab_size))

    chosen: set[int] = set(must_have)
    if file_ids is not None:
        for itid in file_ids:
            if len(chosen) >= aligned:
                break
            chosen.add(itid)
    elif vocab_size == 248320:
        # Bilingual BPE allocation: cover ASCII/EN/code ([0..95500)) + top CJK ([95500..147456)).
        # At >=128K this keeps 100% of [0..95500) plus >35K CJK tokens.
        cjk_start = 95500
        cjk_end = 147456
        en_target = min(cjk_start, max(256, int(aligned * 0.75)))
        for tid in range(256, en_target):
            if len(chosen) >= aligned:
                break
            chosen.add(tid)
        cjk_budget = max(0, aligned - len(chosen))
        for tid in range(cjk_start, min(cjk_end, cjk_start + cjk_budget)):
            if len(chosen) >= aligned:
                break
            chosen.add(tid)
        for tid in range(en_target, cjk_start):
            if len(chosen) >= aligned:
                break
            chosen.add(tid)
    # Deterministic BPE prefix fallback for remaining slots / other vocab sizes.
    for tid in range(vocab_size):
        if len(chosen) >= aligned:
            break
        chosen.add(tid)
    return sorted(chosen)


class _HPUTruncatedDraftLMHead(nn.Module):
    """Compact row-subset LM head for MTP drafting with direct token-ID remapping."""

    def __init__(
        self,
        weight: torch.Tensor,
        token_id_map: torch.Tensor,
        weight_scale_inv: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.register_buffer("token_id_map", token_id_map.to(torch.int32).contiguous())
        if weight_scale_inv is not None:
            self.weight_scale_inv: nn.Parameter | None = nn.Parameter(
                weight_scale_inv.contiguous(), requires_grad=False
            )
        else:
            self.weight_scale_inv = None
        if bias is not None:
            self.bias: nn.Parameter | None = nn.Parameter(bias.contiguous(), requires_grad=False)
        else:
            self.bias = None
        self.is_fp8 = self.weight.dtype == torch.float8_e4m3fn and self.weight_scale_inv is not None
        if self.is_fp8:
            import vllm_gaudi.extension.ops as hpu_ops
            self._hpu_ops: Any = hpu_ops
        else:
            self._hpu_ops = None

    def forward_argmax(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        if x2d.shape[0] == 0:
            return x2d.new_empty((0, ), dtype=torch.int32)
        if self.is_fp8:
            logits = self._hpu_ops.apply_fp8_linear_hpu(
                x2d,
                self.weight,
                self.weight_scale_inv,
                bias=self.bias,
            )
        else:
            logits = torch.nn.functional.linear(x2d, self.weight, self.bias)
        local_ids = logits.argmax(dim=-1).to(torch.int32)
        return self.token_id_map.index_select(0, local_ids)

    def forward_argmax_and_conf(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        if x2d.shape[0] == 0:
            return x2d.new_empty((0, ), dtype=torch.int32), x2d.new_empty((0, ), dtype=torch.float32)
        if self.is_fp8:
            logits = self._hpu_ops.apply_fp8_linear_hpu(
                x2d,
                self.weight,
                self.weight_scale_inv,
                bias=self.bias,
            )
        else:
            logits = torch.nn.functional.linear(x2d, self.weight, self.bias)
        logits_f32 = logits.float()
        top1_val, local_ids = logits_f32.max(dim=-1)
        lse = torch.logsumexp(logits_f32, dim=-1)
        max_prob = torch.exp((top1_val - lse).clamp(max=0.0))
        return self.token_id_map.index_select(0, local_ids.to(torch.int32)), max_prob


class HpuQwen4ExpMTP(nn.Module):
    """HPU Qwen4Exp MTP draft model for native 1-layer speculative decoding."""

    supports_fused_k1_argmax = True
    supports_fused_step_with_next = True

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = vllm_config.quant_config
        self._prequant_meta = _get_qwen4_prequant_meta(vllm_config.model_config.hf_config)

        use_dedicated = bool(getattr(config, "mtp_use_dedicated_embeddings", False))
        try:
            from vllm.distributed import get_pp_group
            pp_world_size = get_pp_group().world_size
        except Exception:
            pp_world_size = 1
        share_with_target = (not use_dedicated) and (pp_world_size == 1)
        self.has_own_embed_tokens = not share_with_target
        self.has_own_lm_head = not share_with_target
        self.shares_target_embed_and_lm_head = share_with_target

        self.model = HpuQwen4ExpMultiTokenPredictor(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "mtp"),
            create_embed_tokens=not share_with_target,
        )
        if share_with_target:
            self.lm_head: Any = None
        elif getattr(config, "tie_word_embeddings", False):
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                int(config.vocab_size),
                int(config.hidden_size),
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        self.logits_processor = LogitsProcessor(int(config.vocab_size))
        self._warmed_argmax_keys: set[tuple[Any, ...]] = set()
        self._warmed_decode_argmax_keys: set[tuple[Any, ...]] = set()
        self._warmed_decode_next_keys: set[tuple[Any, ...]] = set()
        self._warmed_decode_next_emit_qsa_keys: set[tuple[Any, ...]] = set()
        self._warmed_decode_next_reuse_qsa_keys: set[tuple[Any, ...]] = set()
        self._warmed_decode_argmax_reuse_qsa_keys: set[tuple[Any, ...]] = set()
        self._skip_decode_guards: bool = (
            os.environ.get("VLLM_HPU_QWEN4_SKIP_DECODE_GUARDS", "1") != "0"
        )
        self._reuse_qsa_indexer: bool = (
            os.environ.get("VLLM_HPU_QWEN4_MTP_REUSE_INDEXER", "1") != "0"
        )
        self.supports_qsa_indexer_reuse: bool = (
            self._reuse_qsa_indexer
            and self.model.num_mtp_layers == 1
            and isinstance(self.model.layers[0].self_attn, HpuQwen4ExpQSAAttention)
        )
        raw_draft_vocab = os.environ.get("VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_SIZE", "0").strip()
        try:
            self._draft_vocab_size: int = max(0, int(raw_draft_vocab))
        except ValueError:
            self._draft_vocab_size = 0
        self._draft_vocab_file: str | None = (
            os.environ.get("VLLM_HPU_QWEN4_MTP_DRAFT_VOCAB_FILE", "").strip() or None
        )
        self._draft_lm_head: _HPUTruncatedDraftLMHead | None = None
        try:
            self._conf_threshold: float = max(
                0.0, float(os.environ.get("VLLM_HPU_QWEN4_MTP_CONF_THRESHOLD", "0.0") or "0.0")
            )
        except ValueError:
            self._conf_threshold = 0.0
        self.supports_draft_confidence: bool = (self._conf_threshold > 0.0)
        self.draft_conf_threshold: float = self._conf_threshold

    def _collect_special_token_ids(self) -> list[int]:
        ids: set[int] = set()
        for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
            val = getattr(self.config, attr, None)
            if isinstance(val, int) and not isinstance(val, bool):
                ids.add(val)
            elif isinstance(val, (list, tuple, set)):
                for item in val:
                    if isinstance(item, int) and not isinstance(item, bool):
                        ids.add(item)
        vllm_cfg = getattr(self, "vllm_config", None)
        model_cfg = getattr(vllm_cfg, "model_config", None) if vllm_cfg is not None else None
        if model_cfg is not None:
            try:
                from vllm.tokenizers import cached_tokenizer_from_config
                tok = cached_tokenizer_from_config(model_cfg)
                added = getattr(tok, "added_tokens_decoder", None)
                if isinstance(added, dict):
                    ids.update(int(k) for k in added.keys())
                all_spec = getattr(tok, "all_special_ids", None)
                if isinstance(all_spec, (list, tuple, set)):
                    ids.update(int(x) for x in all_spec if isinstance(x, int) and not isinstance(x, bool))
            except Exception:
                pass
        return sorted(ids)

    def setup_truncated_draft_lm_head(
        self,
        source_lm_head: nn.Module | None = None,
        special_ids: Iterable[int] = (),
    ) -> bool:
        """Slice a compact row-subset LM head from ``source_lm_head`` for MTP drafting."""
        self._draft_lm_head = None
        if self._draft_vocab_size <= 0 and self._draft_vocab_file is None:
            return False
        head = source_lm_head if source_lm_head is not None else self.lm_head
        if head is None or not hasattr(head, "weight"):
            return False

        # Only slice when the full unsharded vocabulary lives on this rank (TP=1).
        tp_size = int(getattr(head, "tp_size", 1) or 1)
        if tp_size == 1:
            try:
                from vllm.distributed import get_tensor_model_parallel_world_size
                tp_size = int(get_tensor_model_parallel_world_size())
            except Exception:
                tp_size = 1
        if tp_size != 1:
            logger.warning(
                "HpuQwen4ExpMTP: skipping truncated draft vocab under TP=%d",
                tp_size,
            )
            return False

        weight = head.weight.data
        vocab_size = int(self.config.vocab_size)
        if weight.ndim != 2 or int(weight.shape[0]) < vocab_size:
            logger.warning(
                "HpuQwen4ExpMTP: skipping truncated draft vocab (weight rows=%s < vocab_size=%d)",
                tuple(weight.shape),
                vocab_size,
            )
            return False
        num_rows = int(weight.shape[0])

        qmethod = getattr(head, "quant_method", None)
        qmethod_name = type(qmethod).__name__ if qmethod is not None else None
        if qmethod_name not in (None, "UnquantizedEmbeddingMethod", "HPUFp8LMHeadMethod"):
            logger.warning(
                "HpuQwen4ExpMTP: skipping truncated draft vocab for unsupported quant_method=%s",
                qmethod_name,
            )
            return False

        scale_param = getattr(head, "weight_scale_inv", None)
        has_valid_fp8_scale = (
            scale_param is not None
            and scale_param.ndim == 1
            and int(scale_param.shape[0]) == num_rows
        )
        if weight.dtype == torch.float8_e4m3fn:
            if not has_valid_fp8_scale:
                logger.warning(
                    "HpuQwen4ExpMTP: skipping truncated draft vocab (FP8 weight without 1-D per-row weight_scale_inv)"
                )
                return False
        elif weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            logger.warning(
                "HpuQwen4ExpMTP: skipping truncated draft vocab for unsupported weight dtype=%s",
                weight.dtype,
            )
            return False

        spec_list = list(special_ids)
        if not spec_list:
            spec_list = self._collect_special_token_ids()
        ids = build_qwen4_draft_vocab_ids(
            vocab_size=vocab_size,
            target_size=self._draft_vocab_size,
            special_ids=spec_list,
            vocab_file=self._draft_vocab_file,
        )
        if len(ids) >= vocab_size:
            return False
        device = weight.device
        ids_i32 = torch.tensor(ids, dtype=torch.int32, device=device)
        sel_idx = ids_i32 if device.type == "hpu" else ids_i32.to(torch.int64)
        sub_w = weight.index_select(0, sel_idx).contiguous()
        sub_scale = (
            scale_param.data.index_select(0, sel_idx).contiguous()
            if weight.dtype == torch.float8_e4m3fn and has_valid_fp8_scale
            else None
        )
        bias_param = getattr(head, "bias", None)
        sub_bias = (
            bias_param.data.index_select(0, sel_idx).contiguous()
            if bias_param is not None and bias_param.ndim == 1 and int(bias_param.shape[0]) == num_rows
            else None
        )
        self._draft_lm_head = _HPUTruncatedDraftLMHead(
            weight=sub_w,
            token_id_map=ids_i32,
            weight_scale_inv=sub_scale,
            bias=sub_bias,
        )
        if device.type == "hpu":
            try:
                import habana_frameworks.torch.core as htcore
                htcore.mark_step()
            except ImportError:
                pass
        logger.info(
            "HpuQwen4ExpMTP: enabled truncated draft lm_head (%d -> %d rows, %.1f MiB, fp8=%s)",
            vocab_size,
            len(ids),
            sub_w.numel() * sub_w.element_size() / (1024 * 1024),
            self._draft_lm_head.is_fp8,
        )
        return True

    def _draft_argmax(self, selected: torch.Tensor) -> torch.Tensor:
        if self._draft_lm_head is not None:
            return self._draft_lm_head.forward_argmax(selected)
        return self.logits_processor(self.lm_head, selected).argmax(dim=-1).to(torch.int32)

    def _draft_argmax_and_conf(self, selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._draft_lm_head is not None:
            return self._draft_lm_head.forward_argmax_and_conf(selected)
        logits_f32 = self.logits_processor(self.lm_head, selected).float()
        top1_val, local_ids = logits_f32.max(dim=-1)
        lse = torch.logsumexp(logits_f32, dim=-1)
        max_prob = torch.exp((top1_val - lse).clamp(max=0.0))
        return local_ids.to(torch.int32), max_prob

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def _forward_decode_and_argmax_impl(
        self,
        flat_input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_flat: torch.Tensor,
        last_token_indices: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        sample_hidden, _ = self.model._forward_decode_compiled(
            flat_input_ids, positions, hidden_flat
        )
        selected = sample_hidden.index_select(0, last_token_indices)
        if self._conf_threshold > 0.0:
            return self._draft_argmax_and_conf(selected)
        return self._draft_argmax(selected)

    def _forward_decode_and_next_impl(
        self,
        flat_input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_flat: torch.Tensor,
        last_token_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        sample_hidden, multi_hidden = self.model._forward_decode_compiled(
            flat_input_ids, positions, hidden_flat
        )
        selected_sample = sample_hidden.index_select(0, last_token_indices)
        next_hidden = multi_hidden.index_select(0, last_token_indices)
        pos_1d = (
            positions[0]
            if (positions.dim() == 2 and positions.shape[0] == 3 and positions.shape[1] == flat_input_ids.shape[0])
            else positions.reshape(-1)
        )
        next_positions = pos_1d.index_select(0, last_token_indices)
        if self._conf_threshold > 0.0:
            draft_token_ids, step_conf = self._draft_argmax_and_conf(selected_sample)
            return draft_token_ids, next_hidden, next_positions, step_conf
        draft_token_ids = self._draft_argmax(selected_sample)
        return draft_token_ids, next_hidden, next_positions

    def _forward_decode_and_next_emit_qsa_impl(
        self,
        flat_input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_flat: torch.Tensor,
        last_token_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        sample_hidden, multi_hidden, best_idx, visible_i32 = self.model._forward_decode_compiled(
            flat_input_ids, positions, hidden_flat, return_qsa_indexer_state=True
        )
        selected_sample = sample_hidden.index_select(0, last_token_indices)
        next_hidden = multi_hidden.index_select(0, last_token_indices)
        pos_1d = (
            positions[0]
            if (positions.dim() == 2 and positions.shape[0] == 3 and positions.shape[1] == flat_input_ids.shape[0])
            else positions.reshape(-1)
        )
        next_positions = pos_1d.index_select(0, last_token_indices)
        reused_best_idx = best_idx.index_select(0, last_token_indices)
        reused_visible = visible_i32.index_select(0, last_token_indices)
        if self._conf_threshold > 0.0:
            draft_token_ids, step_conf = self._draft_argmax_and_conf(selected_sample)
            return draft_token_ids, next_hidden, next_positions, reused_best_idx, reused_visible, step_conf
        draft_token_ids = self._draft_argmax(selected_sample)
        return draft_token_ids, next_hidden, next_positions, reused_best_idx, reused_visible

    def _forward_decode_and_next_reuse_qsa_impl(
        self,
        flat_input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_flat: torch.Tensor,
        last_token_indices: torch.Tensor,
        reused_best_idx: torch.Tensor,
        reused_visible: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        sample_hidden, multi_hidden, best_idx, visible_i32 = self.model._forward_decode_compiled(
            flat_input_ids,
            positions,
            hidden_flat,
            reuse_qsa_indexer_state=(reused_best_idx, reused_visible),
            return_qsa_indexer_state=True,
        )
        selected_sample = sample_hidden.index_select(0, last_token_indices)
        next_hidden = multi_hidden.index_select(0, last_token_indices)
        pos_1d = (
            positions[0]
            if (positions.dim() == 2 and positions.shape[0] == 3 and positions.shape[1] == flat_input_ids.shape[0])
            else positions.reshape(-1)
        )
        next_positions = pos_1d.index_select(0, last_token_indices)
        next_best_idx = best_idx.index_select(0, last_token_indices)
        next_visible = visible_i32.index_select(0, last_token_indices)
        if self._conf_threshold > 0.0:
            draft_token_ids, step_conf = self._draft_argmax_and_conf(selected_sample)
            return draft_token_ids, next_hidden, next_positions, next_best_idx, next_visible, step_conf
        draft_token_ids = self._draft_argmax(selected_sample)
        return draft_token_ids, next_hidden, next_positions, next_best_idx, next_visible

    def _forward_decode_and_argmax_reuse_qsa_impl(
        self,
        flat_input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_flat: torch.Tensor,
        last_token_indices: torch.Tensor,
        reused_best_idx: torch.Tensor,
        reused_visible: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        sample_hidden, _ = self.model._forward_decode_compiled(
            flat_input_ids,
            positions,
            hidden_flat,
            reuse_qsa_indexer_state=(reused_best_idx, reused_visible),
        )
        selected = sample_hidden.index_select(0, last_token_indices)
        if self._conf_threshold > 0.0:
            return self._draft_argmax_and_conf(selected)
        return self._draft_argmax(selected)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        last_token_indices: torch.Tensor | None = None,
        return_next_step_state: bool = False,
        emit_qsa_indexer_state: bool = False,
        reuse_qsa_indexer_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, ...] | torch.Tensor:
        if (last_token_indices is not None and last_token_indices.numel() > 0
                and hidden_states is not None and inputs_embeds is None and input_ids is not None):
            hc_dim = self.model.hc_count * self.model.hidden_size
            hidden_flat = hidden_states.reshape(-1, hc_dim)
            num_tokens = int(hidden_flat.shape[0])
            pos = positions
            if not (pos.dim() == 2 and pos.shape[0] == 3 and pos.shape[1] == num_tokens):
                pos = pos.reshape(-1)
            dec_key = self.model._get_decode_compiled_key(num_tokens, input_ids, pos, hidden_flat)
            is_sparse_decode = dec_key is not None and not bool(dec_key[3])
            want_emit = bool(emit_qsa_indexer_state and return_next_step_state and self.supports_qsa_indexer_reuse and is_sparse_decode)
            want_reuse = bool(
                reuse_qsa_indexer_state is not None
                and self.supports_qsa_indexer_reuse
                and is_sparse_decode
                and int(reuse_qsa_indexer_state[0].shape[0]) == num_tokens
                and int(reuse_qsa_indexer_state[1].shape[0]) == num_tokens
            )
            if want_reuse:
                compiled_attr = (
                    "_compiled_decode_and_next_reuse_qsa"
                    if return_next_step_state
                    else "_compiled_decode_and_argmax_reuse_qsa"
                )
            elif want_emit:
                compiled_attr = "_compiled_decode_and_next_emit_qsa"
            else:
                compiled_attr = (
                    "_compiled_decode_and_next" if return_next_step_state else "_compiled_decode_and_argmax"
                )
            compiled_fused = getattr(self, compiled_attr, None)
            if compiled_fused is not None and dec_key is not None:
                if last_token_indices.dtype not in (torch.int32, torch.int64):
                    last_token_indices = last_token_indices.to(torch.int32)
                if want_reuse:
                    assert reuse_qsa_indexer_state is not None
                    r_idx, r_vis = reuse_qsa_indexer_state
                    if r_idx.dtype != torch.int32:
                        r_idx = r_idx.to(torch.int32)
                    if r_vis.dtype != torch.int32:
                        r_vis = r_vis.to(torch.int32)
                    fused_key = (
                        dec_key,
                        tuple(last_token_indices.shape),
                        last_token_indices.dtype,
                        tuple(r_idx.shape),
                        tuple(r_idx.stride()),
                        r_idx.dtype,
                        tuple(r_vis.shape),
                        tuple(r_vis.stride()),
                        r_vis.dtype,
                    )
                    warmed_set = (
                        self._warmed_decode_next_reuse_qsa_keys
                        if return_next_step_state
                        else self._warmed_decode_argmax_reuse_qsa_keys
                    )
                    args = (input_ids.reshape(-1), pos, hidden_flat, last_token_indices, r_idx, r_vis)
                elif want_emit:
                    fused_key = (dec_key, tuple(last_token_indices.shape), last_token_indices.dtype)
                    warmed_set = self._warmed_decode_next_emit_qsa_keys
                    args = (input_ids.reshape(-1), pos, hidden_flat, last_token_indices)
                else:
                    fused_key = (dec_key, tuple(last_token_indices.shape), last_token_indices.dtype)
                    warmed_set = (
                        self._warmed_decode_next_keys
                        if return_next_step_state
                        else self._warmed_decode_argmax_keys
                    )
                    args = (input_ids.reshape(-1), pos, hidden_flat, last_token_indices)
                skip_now = self._skip_decode_guards and fused_key in warmed_set
                guard_ctx = (
                    torch.compiler.set_stance(skip_guard_eval_unsafe=True)
                    if skip_now
                    else contextlib.nullcontext()
                )
                with guard_ctx:
                    out = compiled_fused(*args)
                if not skip_now:
                    warmed_set.add(fused_key)
                return out
            md = _get_hpu_metadata(num_tokens)
            if md is not None and not md.is_prompt and self.model.num_mtp_layers == 1:
                if last_token_indices.dtype not in (torch.int32, torch.int64):
                    last_token_indices = last_token_indices.to(torch.int32)
                if want_reuse:
                    assert reuse_qsa_indexer_state is not None
                    r_idx, r_vis = reuse_qsa_indexer_state
                    if return_next_step_state:
                        return self._forward_decode_and_next_reuse_qsa_impl(
                            input_ids.reshape(-1), pos, hidden_flat, last_token_indices, r_idx, r_vis
                        )
                    return self._forward_decode_and_argmax_reuse_qsa_impl(
                        input_ids.reshape(-1), pos, hidden_flat, last_token_indices, r_idx, r_vis
                    )
                if want_emit:
                    return self._forward_decode_and_next_emit_qsa_impl(
                        input_ids.reshape(-1), pos, hidden_flat, last_token_indices
                    )
                if return_next_step_state:
                    return self._forward_decode_and_next_impl(
                        input_ids.reshape(-1), pos, hidden_flat, last_token_indices
                    )
                return self._forward_decode_and_argmax_impl(
                    input_ids.reshape(-1), pos, hidden_flat, last_token_indices
                )
        return self.model(
            input_ids=input_ids,
            positions=positions,
            hidden_states=hidden_states,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            spec_step_idx=spec_step_idx,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def _select_and_argmax_impl(
        self,
        hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        sample_hidden = hidden_states.index_select(0, last_token_indices)
        if self._conf_threshold > 0.0:
            return self._draft_argmax_and_conf(sample_hidden)
        return self._draft_argmax(sample_hidden)

    def select_and_argmax(
        self,
        hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
    ) -> torch.Tensor:
        if last_token_indices.dtype not in (torch.int32, torch.int64):
            last_token_indices = last_token_indices.to(torch.int32)
        compiled_fn = getattr(self, "_compiled_select_and_argmax", None)
        if compiled_fn is not None and last_token_indices.numel() > 0:
            key = (
                tuple(hidden_states.shape),
                hidden_states.dtype,
                tuple(last_token_indices.shape),
                last_token_indices.dtype,
            )
            skip_now = self._skip_decode_guards and key in self._warmed_argmax_keys
            guard_ctx = (
                torch.compiler.set_stance(skip_guard_eval_unsafe=True)
                if skip_now
                else contextlib.nullcontext()
            )
            with guard_ctx:
                out = compiled_fn(hidden_states, last_token_indices)
            if not skip_now:
                self._warmed_argmax_keys.add(key)
            return out
        return self._select_and_argmax_impl(hidden_states, last_token_indices)

    def process_weights_after_loading(self) -> None:
        self.model.process_weights_after_loading()

    def compile_hpu_decode_graph(self, compile_fn) -> bool:
        compiled = self.model.compile_hpu_decode_graph(compile_fn)
        if getattr(self, "_compiled_select_and_argmax", None) is None:
            object.__setattr__(
                self,
                "_compiled_select_and_argmax",
                compile_fn(self._select_and_argmax_impl),
            )
        if compiled and getattr(self, "_compiled_decode_and_argmax", None) is None:
            object.__setattr__(
                self,
                "_compiled_decode_and_argmax",
                compile_fn(self._forward_decode_and_argmax_impl),
            )
        if compiled and getattr(self, "_compiled_decode_and_next", None) is None:
            object.__setattr__(
                self,
                "_compiled_decode_and_next",
                compile_fn(self._forward_decode_and_next_impl),
            )
        if compiled and self.supports_qsa_indexer_reuse:
            if getattr(self, "_compiled_decode_and_next_emit_qsa", None) is None:
                object.__setattr__(
                    self,
                    "_compiled_decode_and_next_emit_qsa",
                    compile_fn(self._forward_decode_and_next_emit_qsa_impl),
                )
            if getattr(self, "_compiled_decode_and_next_reuse_qsa", None) is None:
                object.__setattr__(
                    self,
                    "_compiled_decode_and_next_reuse_qsa",
                    compile_fn(self._forward_decode_and_next_reuse_qsa_impl),
                )
            if getattr(self, "_compiled_decode_and_argmax_reuse_qsa", None) is None:
                object.__setattr__(
                    self,
                    "_compiled_decode_and_argmax_reuse_qsa",
                    compile_fn(self._forward_decode_and_argmax_reuse_qsa_impl),
                )
        return compiled

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        remapped: list[tuple[str, torch.Tensor]] = []
        load_embed = self.model.embed_tokens is not None
        load_lm_head = self.lm_head is not None
        for name, weight in weights:
            if name.endswith("rotary_emb.inv_freq"):
                continue
            for ckpt_prefix in ("model.language_model.", "language_model."):
                if name.startswith(ckpt_prefix):
                    name = name[len(ckpt_prefix):]
                    break
            if name.startswith("model.mtp."):
                name = name[len("model."):]
            if name.startswith("embed_tokens."):
                if load_embed:
                    remapped.append((f"model.{name}", weight))
            elif name.startswith("model.embed_tokens."):
                if load_embed:
                    remapped.append((name, weight))
            elif name.startswith("lm_head."):
                if load_lm_head:
                    remapped.append((name, weight))
            elif name.startswith("model.lm_head."):
                if load_lm_head:
                    remapped.append((name[len("model."):], weight))
            elif name.startswith("mtp."):
                remapped.append(("model." + name[len("mtp."):], weight))

        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded: set[str] = set()
        remapped = _load_qwen4_prequant_weights(
            self, remapped, loaded, prequant_meta=self._prequant_meta, is_mtp=True
        )
        loaded.update(loader.load_weights(remapped, mapper=_HF_TO_VLLM_MAPPER))
        return loaded


__all__ = [
    "HpuQwen4ExpForCausalLM",
    "HpuQwen4ExpForConditionalGeneration",
    "HpuQwen4ExpMTP",
    "HpuQwen4ExpModel",
    "HpuQwen4ExpMultiTokenPredictor",
]
