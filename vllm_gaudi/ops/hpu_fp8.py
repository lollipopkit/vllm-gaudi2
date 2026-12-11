import os
from functools import partial
from typing import Optional

import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group
from vllm.logger import init_logger
from vllm_gaudi import envs
from torch.nn.parameter import Parameter
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory as FusedMoE

from vllm.model_executor.layers.quantization import fp8
from vllm.model_executor.layers.quantization.fp8 import (Fp8LinearMethod as OrigFp8LinearMethod, Fp8MoEMethod,
                                                         Fp8Config)
import vllm_gaudi.extension.ops as hpu_ops
from vllm_gaudi.extension.ops import (VllmMixtureOfExpertsOpFP8PerChannel, VllmMixtureOfExpertsOpFP8)
from vllm_gaudi.extension.runtime import get_config
from vllm_gaudi.ops.hpu_fused_moe import (_normalize_moe_activation, is_plain_softmax_topk, model_has_quant_config,
                                          select_experts_from_routed)
from vllm_gaudi.v1.worker.hpu_dp_utils import dispatch_hidden_states, dispatch_tensor, get_hpu_dp_metadata

from vllm.model_executor.kernels.linear import _POSSIBLE_FP8_BLOCK_KERNELS, _POSSIBLE_FP8_KERNELS
from vllm.platforms import PlatformEnum
from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import Fp8BlockScaledMMLinearKernel
from vllm.model_executor.layers.fusion.quant_activation import as_quantized_activation
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym
from vllm.model_executor.kernels.linear.scaled_mm.pytorch import (
    PerTensorTorchFP8ScaledMMLinearKernel,
    ChannelWiseTorchFP8ScaledMMLinearKernel,
)

logger = init_logger(__name__)

# EXPERIMENTAL custom MoE combine: replace the Habana mixture_of_experts op (a
# fixed per-layer stage pipeline) with a pure-PyTorch gathered-expert path.
# Default stock. `VLLM_HPU_MOE_GATHER_VERIFY=1` (with VLLM_HPU_MOE_GATHER=1) runs
# BOTH the custom path and the Habana op on the same inputs and reduces their
# maximum FP8-ULP over the expert-parallel group in-memory (no files).
_HPU_MOE_GATHER = envs.VLLM_HPU_MOE_GATHER
_HPU_TPC_MOE = os.environ.get("VLLM_HPU_TPC_MOE", "0").strip().lower() in ("1", "true", "yes")
# Only meaningful together with the gather path.
_HPU_MOE_GATHER_VERIFY = envs.VLLM_HPU_MOE_GATHER_VERIFY and _HPU_MOE_GATHER
# Correctness bar for the verify path: any element exceeding this many FP8-ULP
# is an error (matches the archived offline analysis' "no element > 2 ULP" bar).
_HPU_MOE_GATHER_VERIFY_MAX_ULP = 2
# Relative-error bar for out-of-range elements (|a-b| / (|a|+|b|)). Out-of-range
# positions saturate during the fp8 cast, so they cannot be compared in ULP; their
# denominator is at least the E4M3 max (448), so this cannot false-positive on
# small in-range values.
_HPU_MOE_GATHER_VERIFY_REL_ERR = 0.05
# Fraction of this rank's local_experts up to which the custom gather path is
# used. The gathered pure-PyTorch path reads only the routed experts, so it wins
# while the gathered count g stays well below local_experts (stock must touch all
# of them); it loses once g approaches local_experts (the dense gather + fp32 bmm
# path is slower than the Habana op). See envs.py for the default rationale.
_HPU_MOE_GATHER_RATIO = envs.VLLM_HPU_MOE_GATHER_RATIO
from vllm_gaudi.ops.hpu_moe_combine import (
    can_pack_tpc_w4a8_moe,
    finalize_prepacked_tpc_w4a8_moe,
    gather_silu_fp8_moe,
    pack_tpc_swiglu_fp8_moe_weights,
    pack_tpc_w4a8_moe_weights,
    resolve_prequant_moe_modes,
    tpc_swiglu_fp8_moe,
    validate_prequant_moe_meta,
)

if _HPU_MOE_GATHER_VERIFY:
    logger.info("MoE gather combine VERIFY mode enabled: comparing custom vs stock "
                "per layer (FP8-ULP bar = %d)", _HPU_MOE_GATHER_VERIFY_MAX_ULP)


def _fp8_ulp(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sign-aware FP8-ULP distance + out-of-range mask.

    Same-sign pairs use real E4M3 ulps: |uint8(quantize(a)) - uint8(quantize(b))|.
    In E4M3FN adjacent same-sign representable values differ by exactly +/-1 in
    uint8, so this IS the representable-step count. Cross-sign pairs use
    universal subnormal units |a - b| / 2^-9. Returns elementwise Float32 ulps
    (set to 0.0 wherever either input is out of range) plus an ``out_of_range``
    bool mask flagging those positions.

    Elements above the E4M3 maximum representable value (448) saturate to
    ``0x7F`` / ``0xFF`` (NaN/inf codes) during the uint8 cast and would falsely
    compare as 0 ULP, so the caller must not fold them into the finite-ULP bar;
    they are handled separately via ``out_of_range``.
    """
    a_fp32 = a.float()
    b_fp32 = b.float()
    e4m3_max = 448.0
    out_of_range = (a_fp32.abs() > e4m3_max) | (b_fp32.abs() > e4m3_max)
    a_bits = a_fp32.to(torch.float8_e4m3fn).view(torch.uint8).int()
    b_bits = b_fp32.to(torch.float8_e4m3fn).view(torch.uint8).int()
    same_sign = (a_bits >= 128) == (b_bits >= 128)
    same_sign_ulp = (a_bits - b_bits).abs().float()
    cross_ulp = (a_fp32 - b_fp32).abs() / (2.0**-9)
    ulp = torch.where(same_sign, same_sign_ulp, cross_ulp)
    ulp = torch.where(out_of_range, torch.zeros_like(ulp), ulp)
    return ulp, out_of_range


def _verify_moe_combine(stock: torch.Tensor, custom: torch.Tensor) -> None:
    ulp, out_of_range = _fp8_ulp(stock, custom)
    max_in_range_ulp = ulp.amax()
    # Out-of-range positions cannot be compared in ULP (the fp8 cast saturates
    # them), so measure their divergence as a relative error instead. Both paths
    # agreeing out of range (rel_err 0) stays quiet.
    a_fp32 = stock.float()
    b_fp32 = custom.float()
    a_finite, b_finite = torch.isfinite(a_fp32), torch.isfinite(b_fp32)
    denom = a_fp32.abs() + b_fp32.abs()
    rel_err = ((a_fp32 - b_fp32).abs() / denom.clamp(min=1e-9)).where(out_of_range & a_finite & b_finite,
                                                                      torch.zeros_like(a_fp32))
    # one side finite and the other inf/NaN is a divergence whatever the magnitude
    rel_err = torch.where(a_finite != b_finite, torch.ones_like(rel_err), rel_err)
    max_out_of_range_rel = rel_err.amax()
    reduced = torch.stack([max_in_range_ulp, max_out_of_range_rel])
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        ep_group = get_ep_group()
        if ep_group.world_size > 1:
            torch.distributed.all_reduce(
                reduced,
                op=torch.distributed.ReduceOp.MAX,
                group=ep_group.device_group,
            )
    max_in_range_ulp, max_out_of_range_rel = reduced[0], reduced[1]
    if max_out_of_range_rel.item() > _HPU_MOE_GATHER_VERIFY_REL_ERR:
        logger.warning(
            "MoE gather combine: out-of-range element(s) (value > 448, "
            "outside E4M3 finite range) diverge by relative error %s", max_out_of_range_rel.item())
    if max_in_range_ulp.item() > _HPU_MOE_GATHER_VERIFY_MAX_ULP:
        logger.warning("MoE gather combine mismatch: max FP8-ULP = %s exceeds %d", max_in_range_ulp.item(),
                       _HPU_MOE_GATHER_VERIFY_MAX_ULP)


class HPUPerTensorTorchFP8ScaledMMLinearKernel(PerTensorTorchFP8ScaledMMLinearKernel):

    @classmethod
    def is_supported(cls, compute_capability: int | None = None) -> tuple[bool, str | None]:
        return True, None


class HPUChannelWiseTorchFP8ScaledMMLinearKernel(ChannelWiseTorchFP8ScaledMMLinearKernel):

    @classmethod
    def is_supported(cls, compute_capability: int | None = None) -> tuple[bool, str | None]:
        return True, None


class HPUFp8BlockScaledMMLinearKernel(Fp8BlockScaledMMLinearKernel):
    """HPU stub for block-scaled FP8 linear.

    The actual computation is handled by HPU-specific ops in
    Fp8LinearMethod.apply(), so this kernel only needs to satisfy
    the kernel selection interface.
    """

    @classmethod
    def is_supported(cls, compute_capability: int | None = None) -> tuple[bool, str | None]:
        return True, None

    def apply_weights(self, layer, x, bias=None):
        raise NotImplementedError("HPU uses Fp8LinearMethod.apply() directly")

    def apply_block_scaled_mm(self, A, B, As, Bs):
        raise NotImplementedError("HPU uses Fp8LinearMethod.apply() directly")


if PlatformEnum.OOT not in _POSSIBLE_FP8_KERNELS:
    _POSSIBLE_FP8_KERNELS[PlatformEnum.OOT] = [
        HPUPerTensorTorchFP8ScaledMMLinearKernel,
        HPUChannelWiseTorchFP8ScaledMMLinearKernel,
    ]

if PlatformEnum.OOT not in _POSSIBLE_FP8_BLOCK_KERNELS:
    _POSSIBLE_FP8_BLOCK_KERNELS[PlatformEnum.OOT] = [
        HPUFp8BlockScaledMMLinearKernel,
    ]


class Fp8LinearMethod(OrigFp8LinearMethod):

    def create_weights(self, *args, **kwargs) -> None:
        if hpu_ops.is_hpu_gaudi2:
            kwargs['weight_loader'] = hpu_ops.gaudi_weight_wrapper(kwargs.get('weight_loader'))
        super().create_weights(*args, **kwargs)

    def _maybe_expose_dynamic_fp8_key(self, layer: torch.nn.Module) -> None:
        if (hpu_ops.is_hpu_gaudi2 and getattr(layer, "weight", None) is not None
                and layer.weight.dtype == torch.float8_e4m3fn and getattr(layer, "input_scale", None) is None
                and (not self.block_quant or envs.VLLM_HPU_FORCE_CHANNEL_FP8)
                and getattr(layer, "input_is_parallel", True)):
            layer._input_quant_key = kFp8DynamicTokenSym

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.quant_config = self.quant_config
        if self.block_quant:
            layer = hpu_ops.fp8_block_linear_postprocess_weights(layer, envs.VLLM_HPU_FORCE_CHANNEL_FP8)
            self._maybe_expose_dynamic_fp8_key(layer)
            return
        # If checkpoint not serialized fp8, quantize the weights.
        elif not self.quant_config.is_checkpoint_fp8_serialized:
            qweight, weight_scale = hpu_ops.scaled_fp8_quant(layer.weight, scale=None)
            weight = qweight.t()

        # If checkpoint is fp8 per-tensor, handle that there are N scales for N
        # shards in a fused module
        else:
            weight = layer.weight
            weight_scale = layer.weight_scale

            # If using w8a8, torch._scaled_mm needs per tensor, so
            # requantize the logical shards as a single weight.

            weight, weight_scale, input_scale = hpu_ops.process_fp8_weight_tensor_strategy(
                weight,
                weight_scale,
                layer.logical_widths,
                getattr(layer, "input_scale", None),
            )
            if self.act_q_static:
                assert input_scale is not None
                input_scale = input_scale.max()
            weight = weight.t()

        # Update layer with new values.
        layer.weight = Parameter(weight.data, requires_grad=False)
        layer.weight_scale = Parameter(weight_scale.data, requires_grad=False)
        layer.input_scale = (Parameter(input_scale, requires_grad=False) if input_scale is not None else None)
        self._maybe_expose_dynamic_fp8_key(layer)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.block_quant:
            assert self.quant_config.weight_block_size is not None
            return hpu_ops.apply_block_fp8_linear_hpu(
                input=x,
                layer=layer,
                block_size=self.quant_config.weight_block_size,
                bias=bias,
                do_unpad=True,
                force_channel_fp8=envs.VLLM_HPU_FORCE_CHANNEL_FP8,
            )

        weight_scale = layer.weight_scale.transpose(0, 1) if layer.weight_scale.dim() > 1 else layer.weight_scale
        qa = as_quantized_activation(x, kFp8DynamicTokenSym)
        if qa is not None:
            output = hpu_ops.apply_prequant_fp8_linear_hpu(qa.data.view(-1, qa.data.shape[-1]),
                                                           qa.scale.view(-1, 1),
                                                           weight=layer.weight,
                                                           weight_scale=weight_scale,
                                                           bias=bias,
                                                           trans_B=False,
                                                           out_dtype=qa.orig_dtype)
            return output.view(*qa.orig_shape[:-1], -1)
        input_scale = getattr(layer, 'input_scale', None)
        input_2d = x.view(-1, x.shape[-1])
        output = hpu_ops.apply_fp8_linear_hpu(input=input_2d,
                                              weight=layer.weight,
                                              weight_scale=weight_scale,
                                              input_scale=input_scale,
                                              bias=bias,
                                              trans_B=False,
                                              use_cguid=not getattr(layer, "_hpu_avoid_cguid_dynamic_quant", False))
        return output.view(*x.shape[:-1], -1)

    def dequant_fp8_weight(self, layer) -> torch.Tensor:
        if hasattr(layer, "updated_fp8_weight") and layer.updated_fp8_weight:
            return layer.weight
        dequant_weight = hpu_ops.dequant_block_fp8_weight_naive(
            layer.weight,
            layer.weight_scale_inv.data,
            self.quant_config.weight_block_size,
            original_M=layer.orig_M,
            original_N=layer.orig_N,
            do_unpad=True,
        )
        return dequant_weight


class HPUFp8MoEMethod(Fp8MoEMethod):

    def __init__(self, quant_config: Fp8Config, layer: torch.nn.Module):
        super().__init__(quant_config, layer)

        # Disable marlin
        self.use_marlin = False
        self.fp8_backend = False

        # disable DeepGemm support.
        self.allow_deep_gemm = False

        self.use_dispatch_fn = get_config().use_dispatch_fn
        # Snapshot the (static) quant-config flag while the vLLM config context
        # is set; the forward hot path reads this cached value instead.
        self.has_moe_quant_config = model_has_quant_config()
        # The custom gathered-expert path reads per-channel scales
        # (w13_weight_scale_inv / w2_weight_scale_inv, shape [E, 2I] / [E, H]),
        # which exist only when block_quant + force_channel_fp8 are true
        # (fp8_block_moe_prepare_weights branch in process_weights_after_loading).
        # Non-block FP8 checkpoints use a per-tensor scale (w13_weight_scale,
        # shape [E, 2]) and block FP8 without force_channel_fp8 uses block-shaped
        # scales; both would crash or silently mis-scale in gather_silu_fp8_moe.
        self._moe_gather_ok = self.block_quant and envs.VLLM_HPU_FORCE_CHANNEL_FP8
        self._prepacked_w4a8_mode: Optional[str] = None
        self._prepacked_w2_mode: Optional[str] = None
        self._prequant_meta: Optional[dict] = None
        self._is_dummy_load: bool = False
        try:
            vcfg = get_current_vllm_config()
        except Exception:
            vcfg = None
        if vcfg is not None:
            self._is_dummy_load = (getattr(getattr(vcfg, "load_config", None), "load_format", None) == "dummy")
            hf_cfg = getattr(getattr(vcfg, "model_config", None), "hf_config", None)
            prequant = getattr(hf_cfg, "gaudi2_prequant", None)
            if isinstance(prequant, dict) and prequant.get("format") == "qwen4_gaudi2_w4a8_v1":
                from vllm_gaudi.models.inkling2.hpu.tpc_ops import (
                    has_tpc_moe_grouped,
                    has_tpc_w4a8_moe,
                )
                pcfg = getattr(vcfg, "parallel_config", None)
                tp_size = int(getattr(pcfg, "tensor_parallel_size", 1) or 1)
                dp_size = int(getattr(pcfg, "data_parallel_size", 1) or 1)
                ep_enabled = bool(getattr(pcfg, "enable_expert_parallel", False))
                if tp_size != 1 or dp_size != 1 or ep_enabled:
                    raise ValueError(
                        f"Pre-packed qwen4_gaudi2_w4a8_v1 checkpoint only supports TP=1/DP=1/EP=off "
                        f"(got tp={tp_size}, dp={dp_size}, ep={ep_enabled})"
                    )
                if not _HPU_TPC_MOE or not has_tpc_w4a8_moe():
                    raise RuntimeError(
                        "Pre-packed qwen4_gaudi2_w4a8_v1 checkpoint requires VLLM_HPU_TPC_MOE=1 "
                        "and Gaudi2 TPC W4A8 kernels (GC_KERNEL_PATH=libgaudi2_tpc_proxy.so)"
                    )
                mode, w2_mode, uses_fp8_w2 = validate_prequant_moe_meta(prequant)
                if uses_fp8_w2 and not has_tpc_moe_grouped():
                    raise RuntimeError(
                        "Pre-packed qwen4_gaudi2_w4a8_v1 checkpoint with FP8 down_proj requires "
                        "Gaudi2 TPC grouped FP8 MoE kernels (inkling2_moe_w2_grouped_f8)"
                    )
                self._prepacked_w4a8_mode = mode
                self._prepacked_w2_mode = w2_mode
                self._prequant_meta = prequant

    @property
    def is_monolithic(self) -> bool:
        return True

    def create_weights(self, *args, **kwargs) -> None:
        if self._prepacked_w4a8_mode is not None:
            layer = args[0] if args else kwargs["layer"]
            num_experts = kwargs.get("num_experts", args[1] if len(args) > 1 else 0)
            hidden_size = kwargs.get("hidden_size", args[2] if len(args) > 2 else 0)
            inter_size = kwargs.get("intermediate_size_per_partition", args[3] if len(args) > 3 else 0)
            for pname, pdtype in (
                ("w13_weight", torch.float8_e4m3fn),
                ("w2_weight", torch.float8_e4m3fn),
                ("w13_weight_scale_inv", torch.float32),
                ("w2_weight_scale_inv", torch.float32),
            ):
                p = Parameter(torch.empty((0,), dtype=pdtype), requires_grad=False)
                layer.register_parameter(pname, p)
            for opt_attr in ("w13_input_scale", "w2_input_scale", "w13_weight_scale", "w2_weight_scale"):
                layer.register_parameter(opt_attr, None)
            layer_prefix = str(getattr(layer, "prefix", "") or getattr(layer, "layer_name", "") or "")
            if self._prequant_meta is not None and layer_prefix:
                l_w13_mode, l_w2_mode = resolve_prequant_moe_modes(self._prequant_meta, layer_prefix)
            else:
                l_w13_mode = self._prepacked_w4a8_mode
                l_w2_mode = self._prepacked_w2_mode or self._prepacked_w4a8_mode
            layer._prepacked_w4a8_mode = l_w13_mode
            layer._prepacked_w2_mode = l_w2_mode
            layer._prepacked_w4a8_shape = (int(num_experts), int(inter_size), int(hidden_size))
            return
        if hpu_ops.is_hpu_gaudi2:
            kwargs['weight_loader'] = hpu_ops.gaudi_weight_wrapper(kwargs.get('weight_loader'))
        kwargs['weight_loader'] = hpu_ops.synced_weight_loader(kwargs.get('weight_loader'))
        super().create_weights(*args, **kwargs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        num_experts = layer.local_num_experts

        # apply_monolithic routes by local id (see layer.expert_map there), so
        # the window is the local range.
        experts_min, experts_max = 0, num_experts - 1
        if layer.moe_config.dp_size > 1 and self.use_dispatch_fn:
            dispatch_fn = partial(dispatch_hidden_states, is_sequence_parallel=layer.moe_config.is_sequence_parallel)
        else:
            dispatch_fn = None

        layer._use_tpc_swiglu_moe = False
        layer._use_tpc_w4a8_moe = False
        w4a8_packed = False
        if getattr(layer, "_prepacked_w4a8_mode", None) is not None:
            tp_size = int(getattr(layer.moe_config, "tp_size", 1) or 1)
            if (not _HPU_TPC_MOE
                    or tp_size != 1
                    or layer.moe_config.dp_size != 1
                    or getattr(layer, "expert_map", None) is not None
                    or _normalize_moe_activation(layer.activation) != "silu"):
                raise RuntimeError(
                    "Pre-packed qwen4_gaudi2_w4a8_v1 MoE requires VLLM_HPU_TPC_MOE=1, "
                    f"TP=1/DP=1/EP=off, and SiLU activation (got tp={tp_size}, "
                    f"dp={layer.moe_config.dp_size}, expert_map={getattr(layer, 'expert_map', None) is not None}, "
                    f"activation={layer.activation!r})"
                )
            w4a8_packed = finalize_prepacked_tpc_w4a8_moe(layer, allow_dummy=self._is_dummy_load)
        elif (_HPU_TPC_MOE and self.block_quant and self.quant_config.activation_scheme != "static"
                and _normalize_moe_activation(layer.activation) == "silu"
                and layer.moe_config.dp_size == 1
                and getattr(layer, "expert_map", None) is None
                and can_pack_tpc_w4a8_moe(layer)):
            w4a8_packed = pack_tpc_w4a8_moe_weights(layer)

        if not w4a8_packed:
            if self.block_quant and not envs.VLLM_HPU_FORCE_CHANNEL_FP8:
                layer.moe_op = VllmMixtureOfExpertsOpFP8(
                    layer.global_num_experts,
                    num_experts,
                    experts_min,
                    experts_max,
                    dispatch_fn,
                )
            else:
                layer.moe_op = VllmMixtureOfExpertsOpFP8PerChannel(
                    layer.global_num_experts,
                    num_experts,
                    experts_min,
                    experts_max,
                    dispatch_fn,
                )
            if self.block_quant:
                layer = hpu_ops.fp8_block_moe_prepare_weights(layer, envs.VLLM_HPU_FORCE_CHANNEL_FP8)
            else:
                if self.quant_config.activation_scheme == "static":
                    if (layer.w13_input_scale is None or layer.w2_input_scale is None):
                        raise ValueError("QuantConfig has static quantization, but found "
                                         "activation scales are None.")
                    layer.w13_input_scale = torch.nn.Parameter(layer.w13_input_scale.max(), requires_grad=False)
                layer = hpu_ops.fp8_channel_moe_prepare_weights(layer)

            if (_HPU_TPC_MOE and self._moe_gather_ok and self.quant_config.activation_scheme != "static"
                    and _normalize_moe_activation(layer.activation) == "silu"
                    and layer.moe_config.dp_size == 1
                    and getattr(layer, "expert_map", None) is None):
                layer._use_tpc_swiglu_moe = pack_tpc_swiglu_fp8_moe_weights(layer)

        from vllm_gaudi.ops.hpu_gaudi2_fp8_tpc import (
            has_qwen4_moe_softmax_topk,
            has_qwen4_moe_softmax_topk_masked,
        )
        layer._use_tpc_softmax_topk = (
            os.environ.get("VLLM_HPU_QWEN4_TPC_SOFTMAX_TOPK", "1").strip().lower() not in ("0", "false", "no")
            and has_qwen4_moe_softmax_topk()
        )
        layer._use_tpc_softmax_topk_masked = (
            layer._use_tpc_softmax_topk and has_qwen4_moe_softmax_topk_masked()
        )

    def apply_monolithic(
        self,
        layer: FusedMoE,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        is_sequence_parallel = layer.moe_config.is_sequence_parallel
        input_shape = x.shape
        x = x.view(-1, x.shape[-1])
        use_tpc_swiglu = getattr(layer, "_use_tpc_swiglu_moe", False) and tpc_swiglu_fp8_moe is not None
        shared_raw = kwargs.get("shared_raw")
        shared_gate = kwargs.get("shared_gate")
        if shared_raw is not None and shared_raw.ndim != 2:
            shared_raw = shared_raw.view(-1, shared_raw.shape[-1])
        if shared_gate is not None and shared_gate.ndim != 2:
            shared_gate = shared_gate.view(-1, shared_gate.shape[-1])
        token_mask = kwargs.get("token_mask")
        if (token_mask is None and use_tpc_swiglu and layer.moe_config.dp_size == 1 and not is_sequence_parallel):
            mask_slot = getattr(layer, "_hpu_token_mask_slot", None)
            if mask_slot is not None and mask_slot[0] is not None and mask_slot[0].numel() == x.shape[0]:
                token_mask = mask_slot[0]
        tpc_routed = False
        mask_applied_to_ids = False
        if not is_plain_softmax_topk(layer):
            topk_weights, topk_ids = select_experts_from_routed(layer, x, router_logits)
        elif (getattr(layer, "_use_tpc_softmax_topk", False)
              and router_logits.ndim == 2
              and router_logits.shape[0] > 0
              and router_logits.shape[1] == 256
              and layer.top_k == 8
              and router_logits.dtype in (torch.bfloat16, torch.float32)
              and router_logits.device.type == "hpu"):
            if (use_tpc_swiglu
                    and getattr(layer, "_use_tpc_softmax_topk_masked", False)
                    and (getattr(layer, "_use_tpc_w4a8_moe", False) or getattr(layer, "_use_tpc_moe_grouped", False))
                    and token_mask is not None
                    and router_logits.shape[0] >= 2
                    and router_logits.shape[0] == x.shape[0]
                    and token_mask.numel() >= router_logits.shape[0]
                    and layer.moe_config.dp_size == 1
                    and layer.moe_config.ep_size == 1
                    and not is_sequence_parallel
                    and getattr(layer, "expert_map", None) is None):
                mask_u8 = token_mask.reshape(-1)[:router_logits.shape[0]].to(torch.uint8).contiguous()
                topk_ids, topk_weights = torch.ops.custom_op.qwen4_moe_softmax_topk_masked(
                    router_logits.contiguous(), mask_u8, layer.top_k
                )
                token_mask = mask_u8
                mask_applied_to_ids = True
            else:
                topk_ids, topk_weights = torch.ops.custom_op.qwen4_moe_softmax_topk(
                    router_logits.contiguous(), layer.top_k
                )
            tpc_routed = True
        else:
            import torch.nn.functional as F
            topk_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
            topk_weights, topk_ids = torch.topk(topk_weights, layer.top_k, dim=-1)
            topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
            topk_weights = topk_weights.to(x.dtype)

        # Keep native (int32, float32) from qwen4_moe_softmax_topk when feeding
        # directly into tpc_swiglu_fp8_moe (avoids i32->i64->i32 and f32->bf16->f32
        # round-trips). All other paths (Habana mixture_of_experts, gather combine,
        # DP/SP/EP) normalize to int64 ids and x.dtype weights.
        skip_routing_cast = (tpc_routed and use_tpc_swiglu and layer.moe_config.dp_size == 1
                             and not is_sequence_parallel and getattr(layer, "expert_map", None) is None)
        if not skip_routing_cast:
            topk_ids = topk_ids.to(torch.int64)
            topk_weights = topk_weights.to(x.dtype)

        if layer.moe_config.dp_size > 1:
            dp_metadata = get_hpu_dp_metadata()
            if not (self.has_moe_quant_config and self.use_dispatch_fn):
                hidden_states_across_dp = dp_metadata.hidden_states_across_dp if dp_metadata is not None else None
                x = dispatch_tensor(x, hidden_states_across_dp, is_sequence_parallel)

            topk_ids_across_dp = dp_metadata.topk_ids_across_dp if dp_metadata is not None else None
            topk_ids = dispatch_tensor(topk_ids, topk_ids_across_dp, is_sequence_parallel)

            topk_weights_across_dp = dp_metadata.topk_weights_across_dp if dp_metadata is not None else None
            topk_weights = dispatch_tensor(topk_weights, topk_weights_across_dp, is_sequence_parallel)
        elif is_sequence_parallel:
            # See HPUCompressedTensorsW8A8Fp8MoEMethod.apply_monolithic: at
            # dp_size == 1 with sequence-parallel MoE (TP>1 + EP),
            # MoERunner._maybe_combine reduce-scatters the expert output over the
            # EP group but no paired dispatch all-gather runs (dispatch_fn is
            # wired only for dp_size > 1). Restore symmetry by all-gathering the
            # inputs over the EP group so the combine leaves the token count
            # unchanged for the block's post-experts reshape.
            x = dispatch_tensor(x, None, is_sequence_parallel=True)
            topk_ids = dispatch_tensor(topk_ids, None, is_sequence_parallel=True)
            topk_weights = dispatch_tensor(topk_weights, None, is_sequence_parallel=True)

        topk_ids = topk_ids.view(-1, topk_ids.shape[-1])
        topk_weights = topk_weights.view(-1, topk_weights.shape[-1])

        # layer.expert_map (None without EP) maps a global id to this rank's
        # slot, or -1 for an expert another rank owns. Unlike
        # ep_rank * local_num_experts it also holds for uneven splits and
        # round-robin placement. It is int32; the op wants int64. The gather
        # helper keeps taking global ids.
        global_topk_ids = topk_ids
        expert_map = getattr(layer, "expert_map", None)
        if expert_map is not None:
            topk_ids = expert_map[topk_ids].to(torch.int64)

        prequant_f8 = kwargs.get("prequant_f8")
        prequant_scale = kwargs.get("prequant_scale")
        if ((prequant_f8 is None or prequant_scale is None)
                and layer.moe_config.dp_size == 1 and not is_sequence_parallel):
            slot = getattr(layer, "_hpu_prequant_slot", None)
            if slot is not None and slot[0] is not None and slot[1] is not None and slot[0].shape == x.shape:
                prequant_f8, prequant_scale = slot[0], slot[1]
        elif prequant_f8 is not None and (layer.moe_config.dp_size > 1 or is_sequence_parallel
                                          or prequant_f8.shape != x.shape):
            prequant_f8, prequant_scale = None, None

        activation = _normalize_moe_activation(layer.activation)
        if use_tpc_swiglu:
            output = tpc_swiglu_fp8_moe(
                layer,
                x,
                global_topk_ids,
                topk_weights,
                prequant_f8=prequant_f8,
                prequant_scale=prequant_scale,
                token_mask=token_mask,
                shared_raw=shared_raw,
                shared_gate=shared_gate,
                mask_applied_to_ids=mask_applied_to_ids,
            )
            return output.view(*(output.size(0), *input_shape[1:]))
        # Safety fallback: if shared_raw was deferred for fused combine but the TPC path was not taken.
        def _maybe_add_deferred_shared(out_t: torch.Tensor) -> torch.Tensor:
            if shared_raw is None:
                return out_t
            sh = torch.sigmoid(shared_gate) * shared_raw if shared_gate is not None else shared_raw
            return out_t + sh.view_as(out_t)
        # Use the custom gathered-expert combine only when it wins: the number of
        # distinct routed experts g = min(local_experts, tokens*K) must stay below
        # a fraction of this rank's local_experts. Beyond that (large batch / long
        # prefill, or few local experts) fall back to the stock fused op, which is
        # faster and keeps the graph shapes fixed. `tokens`/`K` are static (T, K
        # from x/topk_ids); local_num_experts is fixed per layer.
        use_gather = (_HPU_MOE_GATHER and activation == "silu" and self.quant_config.activation_scheme != "static"
                      and self._moe_gather_ok
                      and x.shape[0] * topk_ids.shape[-1] <= layer.local_num_experts * _HPU_MOE_GATHER_RATIO)
        if use_gather:
            # EXPERIMENTAL custom combine: gather only the routed experts
            # (bypasses the Habana op's fixed per-layer stage pipeline).
            if _HPU_MOE_GATHER_VERIFY:
                stock = layer.moe_op(x, topk_ids, topk_weights, permuted_weights=True, activation=activation)
                custom = gather_silu_fp8_moe(
                    layer,
                    x,
                    global_topk_ids,
                    topk_weights,
                    prequant_f8=prequant_f8,
                    prequant_scale=prequant_scale,
                )
                _verify_moe_combine(stock, custom)
                del stock
                output = custom
            else:
                output = gather_silu_fp8_moe(
                    layer,
                    x,
                    global_topk_ids,
                    topk_weights,
                    prequant_f8=prequant_f8,
                    prequant_scale=prequant_scale,
                )
        else:
            output = layer.moe_op(
                x,
                topk_ids,
                topk_weights,
                permuted_weights=True,
                activation=activation,
            )
        output = _maybe_add_deferred_shared(output)
        return output.view(*(output.size(0), *input_shape[1:]))


fp8.Fp8LinearMethod = Fp8LinearMethod
fp8.Fp8MoEMethod = HPUFp8MoEMethod
