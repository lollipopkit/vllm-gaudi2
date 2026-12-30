# SPDX-License-Identifier: Apache-2.0
import contextlib
import dataclasses
import gc
import math
import habana_frameworks.torch as htorch
import torch
import vllm_gaudi.envs as gaudi_envs
from vllm.logger import init_logger
from vllm_gaudi.utils import async_h2d_copy, is_fake_hpu, slot_mapping_dtype
from vllm_gaudi.v1.attention.backends.hpu_attn import HPUAttentionMetadataV1
from vllm_gaudi.v1.worker.kv_block_layout import pad_slot_cycle
from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
from vllm_gaudi.v1._vendored.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID
from vllm_gaudi.v1._vendored.spec_decode.eagle import EagleProposer
from vllm_gaudi.v1._vendored.spec_decode.metadata import SpecDecodeMetadata

logger = init_logger(__name__)


def _prepare_eagle_indices_impl(sampled_token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute valid verify-row indices and last-valid indices using pure int32 arithmetic."""
    num_seqs, num_rows = sampled_token_ids.shape
    device = sampled_token_ids.device
    num_valid = (sampled_token_ids != PLACEHOLDER_TOKEN_ID).sum(dim=1, dtype=torch.int32).clamp(min=1, max=num_rows)
    rows = torch.arange(num_rows, dtype=torch.int32, device=device).view(1, -1)
    starts = torch.arange(num_seqs, dtype=torch.int32, device=device).view(-1, 1) * num_rows
    valid_mask = (rows < num_valid.view(-1, 1)).to(torch.int32)
    hidden_states_indices = (valid_mask * (starts + rows + 1) - 1).flatten().to(torch.long)
    last_token_indices = (starts.view(-1) + num_valid - 1).to(torch.long)
    return hidden_states_indices, last_token_indices


def _prepare_eagle_decode_inputs_impl(
    sampled_token_ids: torch.Tensor,
    position_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    mrope_2d: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused index derivation + gather for EAGLE/MTP decode proposal (pure int32, static shapes)."""
    num_seqs, num_rows = sampled_token_ids.shape
    total = num_seqs * num_rows
    device = sampled_token_ids.device
    num_valid = (sampled_token_ids != PLACEHOLDER_TOKEN_ID).sum(dim=1, dtype=torch.int32).clamp(min=1, max=num_rows)
    rows = torch.arange(num_rows, dtype=torch.int32, device=device).view(1, -1)
    starts = torch.arange(num_seqs, dtype=torch.int32, device=device).view(-1, 1) * num_rows
    valid_mask = (rows < num_valid.view(-1, 1)).to(torch.int32)
    # Invalid rows wrap to total - 1, matching negative index -1 in tensor indexing.
    gather_idx = (valid_mask * (starts + rows) + (1 - valid_mask) * (total - 1)).flatten()
    last_token_indices = starts.view(-1) + num_valid - 1
    target_token_ids = sampled_token_ids.reshape(-1, 1).index_select(0, gather_idx)
    target_positions = (position_ids.index_select(1, gather_idx)
                        if mrope_2d else position_ids.index_select(0, gather_idx))
    target_hidden_states = hidden_states.index_select(0, gather_idx)
    if target_hidden_states.dim() == 2:
        target_hidden_states = target_hidden_states.unsqueeze(1)
    return target_token_ids, target_positions, target_hidden_states, last_token_indices


def _advance_eagle_step_attn_impl(
    block_list: torch.Tensor,
    block_groups: torch.Tensor,
    block_usage: torch.Tensor,
    block_table_dev: torch.Tensor,
    last_token_indices: torch.Tensor,
    positions: torch.Tensor,
    pad_slots: torch.Tensor,
    num_seq: int,
    block_size: int,
    max_model_len: int,
    pad_block_id: int,
    slot_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor]:
    """Advance paged-attention metadata by 1 decode token on device (pure int32, zero host sync)."""
    batch_size = positions.shape[0]
    device = block_list.device
    usage_dtype = block_usage.dtype
    seq_ids = torch.arange(batch_size, dtype=torch.int32, device=device)
    valid_seq_i32 = (seq_ids < num_seq).to(torch.int32)

    next_pos = positions.to(torch.int32) + 1
    in_range_i32 = ((next_pos >= 0) & (next_pos < max_model_len)).to(torch.int32)
    clamped_pos = in_range_i32 * next_pos
    # Keep out-of-range positions pinned at max_model_len (not 0) across multi-step drafts (k >= 3)
    # so subsequent draft steps do not wrap 0 -> 1 and clobber slot 1 of block 0.
    next_pos_track = next_pos.clamp(max=max_model_len)

    max_cols = block_table_dev.shape[1]
    blk_idx = (clamped_pos // block_size).clamp(min=0, max=max_cols - 1).to(torch.long).view(batch_size, 1)
    new_blk_id = block_table_dev.gather(1, blk_idx).view(batch_size).to(torch.int32)
    new_offset = clamped_pos - (clamped_pos // block_size) * block_size
    real_slot = new_blk_id * block_size + new_offset
    write_real_i32 = valid_seq_i32 * in_range_i32
    step_slot = (write_real_i32 * real_slot + (1 - write_real_i32) * pad_slots).view(batch_size, 1).to(slot_dtype)

    lti = last_token_indices.to(torch.int32).view(1, batch_size)
    match = (block_groups.to(torch.int32).view(-1, 1) == lti) & (seq_ids.view(1, batch_size) < num_seq)
    match_i32 = match.to(torch.int32)
    matched_i32 = match.any(dim=1).to(torch.int32)
    mapped_grp = (match_i32 * seq_ids.view(1, batch_size)).sum(dim=1, dtype=torch.int32)
    kept_groups = matched_i32 * mapped_grp + (1 - matched_i32) * (-1)
    kept_in_range = (match_i32 * in_range_i32.view(1, batch_size)).sum(dim=1, dtype=torch.int32) > 0

    need_inc = (kept_in_range & (kept_groups >= 0) & (block_usage > 0) & (block_usage < block_size)).to(usage_dtype)
    kept_usage = block_usage + need_inc

    is_new_blk_i32 = ((new_offset == 0) & (seq_ids < num_seq) & (in_range_i32 > 0)).to(torch.int32)
    extra_blk_id = is_new_blk_i32 * new_blk_id + (1 - is_new_blk_i32) * pad_block_id
    extra_group = is_new_blk_i32 * seq_ids + (1 - is_new_blk_i32) * (-1)
    # Pad blocks (-1) must keep usage >= 1 so PA softmax never sees an all -inf row (0 * NaN = NaN).
    extra_usage = torch.ones((batch_size,), dtype=usage_dtype, device=device)

    out_block_list = torch.cat([block_list.to(torch.int32), extra_blk_id], dim=0)
    out_block_groups = torch.cat([kept_groups, extra_group], dim=0)
    out_block_usage = torch.cat([kept_usage, extra_usage], dim=0)

    # Build attn_bias [M+B, block_size] and block_mapping [M+B, B] inside the same compiled graph
    # (matching HPUAttentionMetadataProcessor._set_block_mapping) so HpuModelAdapter.forward skips
    # a redundant process_metadata launch and HpuQwen4ExpMTP hits _compiled_decode_and_argmax directly.
    usage_mask = torch.arange(0, block_size, device=device, dtype=torch.int32).unsqueeze(0) >= out_block_usage.unsqueeze(-1)
    out_attn_bias = torch.zeros_like(usage_mask, dtype=usage_dtype).masked_fill_(usage_mask, -math.inf)
    out_block_mapping = (out_block_groups.unsqueeze(-1) == seq_ids.unsqueeze(0)).to(usage_dtype)
    return next_pos_track, clamped_pos, out_block_list, out_block_groups, out_block_usage, step_slot, out_block_mapping, out_attn_bias


def _model_positions(positions: torch.Tensor, num_tokens: int, model_runner) -> torch.Tensor:
    """mrope models (e.g. Qwen3.5) take [3, num_tokens] positions. Prefill already passes them in that
    form; flat positions of text-only requests share the position across the three sections."""
    if not getattr(model_runner, "uses_mrope", False):
        return positions
    if positions.numel() == 3 * num_tokens:
        if positions.dim() == 2 and positions.shape[0] == 3 and positions.shape[1] == num_tokens:
            return positions
        return positions.reshape(3, num_tokens)
    return positions.reshape(1, -1).expand(3, -1)


class HpuEagleProposer(EagleProposer):

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        hf_text_config = getattr(getattr(self.vllm_config, "model_config", None), "hf_text_config", None)
        wants_mtp_share = (
            not getattr(hf_text_config, "mtp_use_dedicated_embeddings", False)
            and (getattr(self.model, "shares_target_embed_and_lm_head", False)
                 or type(self.model).__name__ == "HpuQwen4ExpMTP")
        )
        if wants_mtp_share:
            target_lm = (target_model.get_language_model()
                         if hasattr(target_model, "get_language_model")
                         else getattr(target_model, "language_model", target_model))
            target_inner = getattr(target_lm, "model", None)
            draft_inner = getattr(self.model, "model", None)
            freed_duplicate = False

            if target_inner is not None and draft_inner is not None:
                target_embed = getattr(target_inner, "embed_tokens", None)
                draft_embed = getattr(draft_inner, "embed_tokens", None)
                if target_embed is not None and draft_embed is not target_embed:
                    can_share_embed = draft_embed is None
                    if not can_share_embed:
                        tw = getattr(target_embed, "weight", None)
                        dw = getattr(draft_embed, "weight", None)
                        can_share_embed = (
                            isinstance(tw, torch.Tensor) and isinstance(dw, torch.Tensor)
                            and tw.shape == dw.shape
                            and type(getattr(target_embed, "quant_method", None))
                            is type(getattr(draft_embed, "quant_method", None))
                        )
                    if can_share_embed:
                        if hasattr(draft_inner, "embed_tokens"):
                            del draft_inner.embed_tokens
                        draft_inner.embed_tokens = target_embed
                        if draft_embed is not None:
                            del draft_embed
                            freed_duplicate = True
                        logger.info("Shared target model embed_tokens with %s.", type(self.model).__name__)

            target_lm_head = getattr(target_lm, "lm_head", None)
            draft_lm_head = getattr(self.model, "lm_head", None)
            if target_lm_head is not None and draft_lm_head is not target_lm_head:
                can_share_head = draft_lm_head is None
                if not can_share_head:
                    tw = getattr(target_lm_head, "weight", None)
                    dw = getattr(draft_lm_head, "weight", None)
                    can_share_head = (
                        isinstance(tw, torch.Tensor) and isinstance(dw, torch.Tensor)
                        and tw.shape == dw.shape
                        and type(getattr(target_lm_head, "quant_method", None))
                        is type(getattr(draft_lm_head, "quant_method", None))
                    )
                if can_share_head:
                    if hasattr(self.model, "lm_head"):
                        del self.model.lm_head
                    self.model.lm_head = target_lm_head
                    if draft_lm_head is not None:
                        del draft_lm_head
                        freed_duplicate = True
                    logger.info("Shared target model lm_head with %s.", type(self.model).__name__)

            if getattr(self.model, "shares_target_embed_and_lm_head", False):
                if getattr(draft_inner, "embed_tokens", None) is None or getattr(self.model, "lm_head", None) is None:
                    raise RuntimeError(
                        f"{type(self.model).__name__} expected shared embed_tokens/lm_head from target model "
                        f"{type(target_model).__name__}, but one or both remained None."
                    )

            if freed_duplicate:
                gc.collect()
                if hasattr(torch, "hpu") and hasattr(torch.hpu, "empty_cache"):
                    torch.hpu.empty_cache()

        # Build truncated draft lm_head AFTER _quantize_lm_heads and duplicate
        # HBM reclaim so both shared and dedicated FP8/BF16 heads slice cleanly.
        setup_trunc = getattr(self.model, "setup_truncated_draft_lm_head", None)
        if callable(setup_trunc):
            setup_trunc(getattr(self.model, "lm_head", None))

    def propose(
        self,
        # [virtual_batch_size, seq_len]
        target_token_ids,
        # [virtual_batch_size, seq_len]
        target_positions,
        # [virtual_batch_size, seq_len, hidden_size]
        target_hidden_states,
        # [batch_size]
        last_token_indices,
        common_attn_metadata,
        # [num_seq, total_blocks]
        block_table_cpu_tensor,
        model_runner,
    ):
        # For decode, the virtual batch_size is batch size * num_tokens
        # and the seq_len is always 1
        batch_size = last_token_indices.shape[0]

        if self.method == "eagle3":
            assert isinstance(self.model.model, Eagle3LlamaForCausalLM)
            target_hidden_states = \
                self.model.model.combine_hidden_states(
                    target_hidden_states)
            assert target_hidden_states.shape[-1] == self.hidden_size

        inner_model = getattr(self.model, "model", self.model)
        prepared_step_bt: tuple[torch.Tensor, torch.Tensor] | None = None
        is_qwen4_exp = bool(getattr(model_runner, "is_qwen4_exp", False))
        req_qsa_cols = (int(getattr(common_attn_metadata, "qsa_max_blocks", 0) or 0)
                        if (is_qwen4_exp and common_attn_metadata is not None) else 0)
        if (common_attn_metadata is not None and not common_attn_metadata.is_prompt
                and is_qwen4_exp
                and block_table_cpu_tensor.numel() > 0):
            cur_qsa_bt = getattr(common_attn_metadata, "qsa_block_table_dev", None)
            if cur_qsa_bt is None or cur_qsa_bt.shape[0] != batch_size or cur_qsa_bt.shape[1] < req_qsa_cols:
                prepared_step_bt = self._prepare_step_block_table_dev(
                    block_table_cpu_tensor, batch_size, model_runner, min_cols=req_qsa_cols)
                if hasattr(common_attn_metadata, "_replace"):
                    common_attn_metadata = common_attn_metadata._replace(
                        qsa_block_table_dev=prepared_step_bt[0])
                elif dataclasses.is_dataclass(common_attn_metadata):
                    common_attn_metadata = dataclasses.replace(
                        common_attn_metadata,
                        qsa_block_table_dev=prepared_step_bt[0])
                else:
                    common_attn_metadata.qsa_block_table_dev = prepared_step_bt[0]
        mtp_max_steps = int(gaudi_envs.VLLM_HPU_MTP_MAX_STEPS)
        eff_mtp_steps = (min(self.num_speculative_tokens, mtp_max_steps)
                         if mtp_max_steps > 0 else self.num_speculative_tokens)
        num_extra_steps = max(0, eff_mtp_steps - 1)
        pad_tail_steps = self.num_speculative_tokens - eff_mtp_steps

        use_fused_k1 = (eff_mtp_steps == 1 and last_token_indices.numel() > 0
                        and getattr(inner_model, "supports_fused_k1_argmax", False))
        use_fused_step_next = (eff_mtp_steps >= 2 and last_token_indices.numel() > 0
                               and getattr(inner_model, "supports_fused_step_with_next", False))
        want_qsa_reuse = (
            use_fused_step_next
            and getattr(inner_model, "supports_qsa_indexer_reuse", False)
            and common_attn_metadata is not None
            and not common_attn_metadata.is_prompt
            and not bool(getattr(common_attn_metadata, "qsa_dense_decode_ok", True))
        )
        model_kwargs = {
            "input_ids": target_token_ids,
            "positions": _model_positions(target_positions, target_token_ids.numel(), model_runner),
            "hidden_states": target_hidden_states,
            "inputs_embeds": None,
            "attn_metadata": common_attn_metadata,
        }
        if use_fused_k1:
            model_kwargs["last_token_indices"] = last_token_indices
        elif use_fused_step_next:
            model_kwargs["last_token_indices"] = last_token_indices
            model_kwargs["return_next_step_state"] = True
            if want_qsa_reuse:
                model_kwargs["emit_qsa_indexer_state"] = True
        use_conf_stop = (
            getattr(inner_model, "supports_draft_confidence", False)
            and float(getattr(inner_model, "draft_conf_threshold", 0.0) or 0.0) > 0.0
        )
        conf_threshold = float(getattr(inner_model, "draft_conf_threshold", 0.0) or 0.0) if use_conf_stop else 0.0
        conf_early_exit = (use_conf_stop and gaudi_envs.VLLM_HPU_QWEN4_MTP_CONF_EARLY_EXIT
                           and not getattr(model_runner, "warmup_mode", False))
        ret_hidden_states = self.model(**model_kwargs)
        if use_fused_k1:
            k1_out: torch.Tensor | None = None
            if (use_conf_stop and isinstance(ret_hidden_states, tuple) and len(ret_hidden_states) == 2
                    and ret_hidden_states[0].dim() == 1):
                d0, c0 = ret_hidden_states
                keep0 = (c0 >= conf_threshold).to(torch.int32)
                k1_out = (d0.to(torch.int32) * keep0 + (keep0 - 1)).view(-1, 1)
            elif (isinstance(ret_hidden_states, torch.Tensor) and ret_hidden_states.dim() == 1
                    and ret_hidden_states.dtype in (torch.int32, torch.int64)):
                k1_out = ret_hidden_states.view(-1, 1)
            if k1_out is not None:
                if pad_tail_steps > 0:
                    neg_pad = torch.full((k1_out.shape[0], pad_tail_steps), -1,
                                         dtype=k1_out.dtype, device=k1_out.device)
                    return torch.cat([k1_out, neg_pad], dim=1)
                return k1_out

        reused_qsa_state: tuple[torch.Tensor, torch.Tensor] | None = None
        expected_next_lens = (4, 6) if use_conf_stop else (3, 5)
        used_fused_step_next = (
            use_fused_step_next and isinstance(ret_hidden_states, tuple)
            and len(ret_hidden_states) in expected_next_lens
        )
        select_and_argmax = getattr(self.model, "select_and_argmax", None)
        if select_and_argmax is None:
            inner = getattr(self.model, "model", None)
            if inner is not None:
                select_and_argmax = getattr(inner, "select_and_argmax", None)

        step_conf: torch.Tensor | None = None
        if used_fused_step_next:
            if use_conf_stop:
                if len(ret_hidden_states) == 6:
                    draft_token_ids, hidden_states, positions, qsa_best_idx, qsa_vis, step_conf = ret_hidden_states
                    reused_qsa_state = (qsa_best_idx, qsa_vis)
                else:
                    draft_token_ids, hidden_states, positions, step_conf = ret_hidden_states
            else:
                if len(ret_hidden_states) == 5:
                    draft_token_ids, hidden_states, positions, qsa_best_idx, qsa_vis = ret_hidden_states
                    reused_qsa_state = (qsa_best_idx, qsa_vis)
                else:
                    draft_token_ids, hidden_states, positions = ret_hidden_states
            lti_i32 = (last_token_indices.to(torch.int32)
                       if last_token_indices.dtype != torch.int32 else last_token_indices)
        else:
            # All MTP related method names are now unified to "mtp".
            # Multi-stream HC MTP models (e.g. Qwen4ExpMTP) return a
            # (sample_hidden_states, multi_hidden) tuple where the second stream
            # feeds subsequent draft steps.
            mtp_returns_tuple = isinstance(ret_hidden_states, tuple)
            if self.method == "mtp" and not mtp_returns_tuple:
                last_hidden_states = ret_hidden_states
                hidden_states = last_hidden_states
            else:
                last_hidden_states, hidden_states = ret_hidden_states
            if last_hidden_states.dim() != 2:
                last_hidden_states = last_hidden_states.view(-1, last_hidden_states.shape[-1])
            if select_and_argmax is not None and last_token_indices.numel() > 0:
                sel_out = select_and_argmax(last_hidden_states, last_token_indices)
                if use_conf_stop and isinstance(sel_out, tuple) and len(sel_out) == 2:
                    draft_token_ids, step_conf = sel_out
                else:
                    draft_token_ids = sel_out
                if self.num_speculative_tokens == 1:
                    if step_conf is not None:
                        keep0 = (step_conf >= conf_threshold).to(torch.int32)
                        draft_token_ids = draft_token_ids.to(torch.int32) * keep0 + (keep0 - 1)
                    return draft_token_ids.view(-1, 1)
            else:
                # prepare_inputs can return an empty (float) index tensor, e.g. for warmup batches without drafts.
                if last_token_indices.dtype != torch.long:
                    last_token_indices = last_token_indices.long()
                sample_hidden_states = last_hidden_states[last_token_indices]
                logits = self.model.compute_logits(sample_hidden_states)

                # Early exit if there is only one draft token to be generated.
                if self.num_speculative_tokens == 1:
                    draft_token_ids = logits.argmax(dim=-1)
                    return draft_token_ids.view(-1, 1)

                # The first draft tokens
                draft_token_ids = logits.argmax(dim=-1)

            # [num_tokens]; mrope positions [3, num_tokens] share the text position across sections.
            if getattr(model_runner, "uses_mrope", False) and target_positions.numel() == 3 * target_token_ids.numel():
                target_positions = target_positions.reshape(3, -1)[0]
            else:
                target_positions = target_positions.view(-1)
            # [batch_size]
            lti_i32 = (last_token_indices.to(torch.int32)
                       if last_token_indices.dtype != torch.int32 else last_token_indices)
            positions = target_positions.index_select(0, lti_i32)
            if self.method == "mtp" and not mtp_returns_tuple:
                hidden_states = target_hidden_states.view(-1, target_hidden_states.shape[-1])
            else:
                hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

            # [batch_size, hidden_size]
            hidden_states = hidden_states.index_select(0, lti_i32)

        if draft_token_ids.numel() == 0:
            # Nothing to extend (e.g. warmup batches without drafts); rotary prep cannot take 0 tokens.
            return draft_token_ids.view(0, self.num_speculative_tokens)
        # Generate the remaining draft tokens.
        # Keep raw (valid >= 0) token IDs in `next_input_draft` to feed subsequent MTP steps while
        # writing -1 sentinel into `draft_token_ids_list` for confidence-truncated positions.
        cum_conf: torch.Tensor | None = None
        next_input_draft = draft_token_ids
        if step_conf is not None:
            cum_conf = step_conf
            keep_i32 = (cum_conf >= conf_threshold).to(torch.int32)
            masked_d0 = draft_token_ids.to(torch.int32) * keep_i32 + (keep_i32 - 1)
            draft_token_ids_list = [masked_d0]
        else:
            draft_token_ids_list = [draft_token_ids]

        active_conf_rows = (min(batch_size, int(block_table_cpu_tensor.shape[0]))
                            if block_table_cpu_tensor.numel() > 0 else batch_size)
        if (conf_early_exit and cum_conf is not None and batch_size <= 2 and num_extra_steps > 0
                and not bool((cum_conf[:active_conf_rows] >= conf_threshold).any().item())):
            neg_col = torch.full((batch_size, ), -1, dtype=draft_token_ids_list[0].dtype, device=draft_token_ids.device)
            draft_token_ids_list.extend([neg_col] * (num_extra_steps + pad_tail_steps))
            return torch.stack(draft_token_ids_list, dim=1)

        if num_extra_steps == 0:
            if pad_tail_steps > 0:
                neg_col = torch.full((batch_size, ), -1, dtype=draft_token_ids_list[0].dtype,
                                     device=draft_token_ids.device)
                draft_token_ids_list.extend([neg_col] * pad_tail_steps)
            return torch.stack(draft_token_ids_list, dim=1)

        arange_cache = getattr(self, "_step_arange_cache", None)
        if arange_cache is None:
            arange_cache = {}
            self._step_arange_cache = arange_cache
        arange_key = (batch_size, positions.device)
        step_arange_i32 = arange_cache.get(arange_key)
        if step_arange_i32 is None:
            step_arange_i32 = torch.arange(batch_size, dtype=torch.int32, device=positions.device)
            arange_cache[arange_key] = step_arange_i32

        can_device_attn = (common_attn_metadata is not None and not common_attn_metadata.is_prompt
                           and not getattr(model_runner, "use_contiguous_pa", False)
                           and common_attn_metadata.block_list is not None
                           and common_attn_metadata.block_groups is not None
                           and common_attn_metadata.block_usage is not None
                           and block_table_cpu_tensor.numel() > 0)
        if can_device_attn:
            step_attn_md = common_attn_metadata
            step_group_indices = lti_i32
            if prepared_step_bt is not None:
                block_table_dev, pad_slots_dev = prepared_step_bt
            else:
                block_table_dev, pad_slots_dev = self._prepare_step_block_table_dev(
                    block_table_cpu_tensor,
                    batch_size,
                    model_runner,
                    min_cols=req_qsa_cols,
                    existing_bt=getattr(common_attn_metadata, "qsa_block_table_dev", None),
                )
        else:
            # Prefill fallback: positions used by prepare_attn_metadata on CPU.
            if used_fused_step_next:
                positions_cpu = positions.cpu()
            else:
                target_positions_cpu = target_positions.cpu()
                positions_cpu = target_positions_cpu[torch.remainder(last_token_indices.cpu().long(),
                                                                     target_positions_cpu.numel())]

        # Decode 1 token each time
        for token_index in range(num_extra_steps):
            # Update the inputs.
            # cast to int32 is crucial when eagle model is compiled.
            # tensor.argmax() returns int64 by default; fused MTP paths already emit int32.
            # [batch_size]
            last_draft = next_input_draft
            input_ids = last_draft if last_draft.dtype == torch.int32 else last_draft.int()

            if can_device_attn:
                next_positions, clamped_positions, attn_metadata = self._advance_step_attn_metadata_device(
                    step_attn_md, block_table_dev, pad_slots_dev, step_group_indices, positions,
                    block_table_cpu_tensor.shape[0], model_runner)
                positions = next_positions
                step_attn_md = attn_metadata
                step_group_indices = step_arange_i32
            else:
                positions = positions + 1
                exceeds_max_model_len = positions >= self.max_model_len
                clamped_positions = torch.where(exceeds_max_model_len, 0, positions)
                positions_cpu += 1
                attn_metadata = self.prepare_attn_metadata(block_table_cpu_tensor, positions_cpu, model_runner)

            # [batch_size, 1]
            input_ids = input_ids.view(-1, 1)
            # [batch_size, 1]
            input_positions = clamped_positions.view(-1, 1)
            # [batch_size, 1, hidden_size]
            input_hidden_states = hidden_states.view(-1, 1, hidden_states.shape[-1])
            inputs_embeds = None

            is_last_step = (token_index == num_extra_steps - 1)
            use_fused_step_argmax = (is_last_step and getattr(inner_model, "supports_fused_k1_argmax", False))
            use_fused_extra_next = (not is_last_step and getattr(inner_model, "supports_fused_step_with_next", False))
            step_kwargs = {
                "input_ids": input_ids,
                "positions": _model_positions(input_positions, input_ids.numel(), model_runner),
                "hidden_states": input_hidden_states,
                "inputs_embeds": inputs_embeds,
                "attn_metadata": attn_metadata,
            }
            if use_fused_step_argmax:
                step_kwargs["last_token_indices"] = step_arange_i32
                if reused_qsa_state is not None:
                    step_kwargs["reuse_qsa_indexer_state"] = reused_qsa_state
            elif use_fused_extra_next:
                step_kwargs["last_token_indices"] = step_arange_i32
                step_kwargs["return_next_step_state"] = True
                if reused_qsa_state is not None:
                    step_kwargs["reuse_qsa_indexer_state"] = reused_qsa_state
            ret_hidden_states = self.model(**step_kwargs)
            step_conf = None
            if use_fused_step_argmax:
                if (use_conf_stop and isinstance(ret_hidden_states, tuple) and len(ret_hidden_states) == 2
                        and ret_hidden_states[0].dim() == 1):
                    raw_d, step_conf = ret_hidden_states
                    next_input_draft = raw_d
                    if cum_conf is not None:
                        cum_conf = cum_conf * step_conf
                        keep_i32 = (cum_conf >= conf_threshold).to(torch.int32)
                        draft_token_ids_list.append(raw_d.to(torch.int32) * keep_i32 + (keep_i32 - 1))
                    else:
                        draft_token_ids_list.append(raw_d)
                    continue
                if (isinstance(ret_hidden_states, torch.Tensor) and ret_hidden_states.dim() == 1
                        and ret_hidden_states.dtype in (torch.int32, torch.int64)):
                    next_input_draft = ret_hidden_states
                    draft_token_ids_list.append(ret_hidden_states)
                    continue
            if (use_fused_extra_next and isinstance(ret_hidden_states, tuple)
                    and len(ret_hidden_states) in expected_next_lens):
                if use_conf_stop:
                    if len(ret_hidden_states) == 6:
                        raw_d, hidden_states, _, qsa_best_idx, qsa_vis, step_conf = ret_hidden_states
                        reused_qsa_state = (qsa_best_idx, qsa_vis)
                    else:
                        raw_d, hidden_states, _, step_conf = ret_hidden_states
                else:
                    if len(ret_hidden_states) == 5:
                        raw_d, hidden_states, _, qsa_best_idx, qsa_vis = ret_hidden_states
                        reused_qsa_state = (qsa_best_idx, qsa_vis)
                    else:
                        raw_d, hidden_states, _ = ret_hidden_states
                next_input_draft = raw_d
                if step_conf is not None and cum_conf is not None:
                    cum_conf = cum_conf * step_conf
                    keep_i32 = (cum_conf >= conf_threshold).to(torch.int32)
                    draft_token_ids_list.append(raw_d.to(torch.int32) * keep_i32 + (keep_i32 - 1))
                    if (conf_early_exit and batch_size <= 2 and token_index < num_extra_steps - 1
                            and not bool((cum_conf[:active_conf_rows] >= conf_threshold).any().item())):
                        neg_col = torch.full((batch_size, ), -1, dtype=torch.int32, device=raw_d.device)
                        draft_token_ids_list.extend([neg_col] * (num_extra_steps - 1 - token_index))
                        break
                else:
                    draft_token_ids_list.append(raw_d)
                continue

            if self.method == "mtp" and not isinstance(ret_hidden_states, tuple):
                last_hidden_states = ret_hidden_states
                hidden_states = ret_hidden_states
            else:
                last_hidden_states, hidden_states = ret_hidden_states

            # The shape of the returned hidden_states and last_hidden_states:
            # [batch_size, 1, hidden_size]
            # viewed to: [batch_size, hidden_size]
            last_hidden_states = last_hidden_states.view(-1, last_hidden_states.shape[-1])
            hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

            hidden_states = hidden_states[:batch_size]
            if select_and_argmax is not None:
                sel_out = select_and_argmax(last_hidden_states, step_arange_i32)
                if use_conf_stop and isinstance(sel_out, tuple) and len(sel_out) == 2:
                    draft_token_ids, step_conf = sel_out
                else:
                    draft_token_ids = sel_out
            else:
                logits = self.model.compute_logits(last_hidden_states[:batch_size])
                draft_token_ids = logits.argmax(dim=-1)
            next_input_draft = draft_token_ids
            if step_conf is not None and cum_conf is not None:
                cum_conf = cum_conf * step_conf
                keep_i32 = (cum_conf >= conf_threshold).to(torch.int32)
                draft_token_ids_list.append(draft_token_ids.to(torch.int32) * keep_i32 + (keep_i32 - 1))
                if (conf_early_exit and batch_size <= 2 and token_index < num_extra_steps - 1
                        and not bool((cum_conf[:active_conf_rows] >= conf_threshold).any().item())):
                    neg_col = torch.full((batch_size, ), -1, dtype=torch.int32, device=draft_token_ids.device)
                    draft_token_ids_list.extend([neg_col] * (num_extra_steps - 1 - token_index))
                    break
            else:
                draft_token_ids_list.append(draft_token_ids)

        if pad_tail_steps > 0:
            neg_col = torch.full((batch_size, ), -1, dtype=draft_token_ids_list[0].dtype, device=draft_token_ids.device)
            draft_token_ids_list.extend([neg_col] * pad_tail_steps)

        # [batch_size, num_speculative_tokens]
        draft_token_ids = torch.stack(draft_token_ids_list, dim=1)
        return draft_token_ids

    def _prepare_step_block_table_dev(
        self,
        block_table_cpu_tensor: torch.Tensor,
        batch_size: int,
        model_runner,
        min_cols: int = 0,
        existing_bt: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_seq, src_cols = block_table_cpu_tensor.shape
        max_cols = max(src_cols, min_cols)
        defrag = getattr(model_runner, "defragmenter", None)
        defrag_active = bool(defrag is not None and defrag.enabled and getattr(defrag, "fwd_mapping_table", None))
        pa_cache_key = getattr(model_runner, "_decode_pa_cache_key", None)
        pa_cache = getattr(model_runner, "_decode_pa_cache", None)

        bt_dev = None
        if (existing_bt is not None and existing_bt.shape == (batch_size, max_cols)
                and existing_bt.device == self.device):
            bt_dev = existing_bt

        cur_bt_nb = None
        if bt_dev is None and not defrag_active and pa_cache_key is not None:
            input_batch = getattr(model_runner, "input_batch", None)
            if input_batch is not None and hasattr(model_runner, "_get_attention_group_id_for_hybrid"):
                attn_grp = model_runner._get_attention_group_id_for_hybrid()
                bt_obj = input_batch.block_table[attn_grp]
                cur_bt_nb = tuple(int(x) for x in bt_obj.num_blocks_per_row[:num_seq])

            if pa_cache is not None:
                cached_bt = pa_cache.get("block_table_dev")
                cached_bt_nb = pa_cache.get("bt_num_blocks")
                if (cached_bt is not None and cached_bt.shape == (batch_size, max_cols)
                        and cached_bt.device == self.device
                        and (cached_bt_nb is None or cur_bt_nb == cached_bt_nb)):
                    bt_dev = cached_bt

            if bt_dev is None:
                step_bt_cache = getattr(self, "_step_bt_cache", None)
                cache_key = (pa_cache_key, batch_size, max_cols, cur_bt_nb)
                if step_bt_cache is not None and step_bt_cache[0] == cache_key:
                    bt_dev = step_bt_cache[1]

        if bt_dev is None:
            bt_cpu = torch.full((batch_size, max_cols), model_runner._PAD_BLOCK_ID, dtype=torch.int32)
            if num_seq > 0:
                bt_slice = block_table_cpu_tensor[:num_seq].to(torch.int32, copy=True)
                if defrag_active:
                    bt_slice.apply_(defrag.resolve)
                bt_cpu[:num_seq, :src_cols] = bt_slice
            bt_dev = async_h2d_copy(bt_cpu, device=self.device)
            if not defrag_active and pa_cache_key is not None:
                self._step_bt_cache = ((pa_cache_key, batch_size, max_cols, cur_bt_nb), bt_dev)
                if (pa_cache is not None and pa_cache.get("block_table_dev") is not None
                        and pa_cache["block_table_dev"].shape == (batch_size, max_cols)
                        and cur_bt_nb is not None):
                    pa_cache["block_table_dev"] = bt_dev
                    pa_cache["bt_num_blocks"] = cur_bt_nb

        pad_cache = getattr(self, "_step_pad_slots_cache", None)
        if pad_cache is None:
            pad_cache = {}
            self._step_pad_slots_cache = pad_cache
        block_size = getattr(model_runner, "attn_block_size", model_runner.block_size)
        pad_key = (batch_size, model_runner._PAD_SLOT_ID, block_size)
        pad_slots_dev = pad_cache.get(pad_key)
        if pad_slots_dev is None:
            dummy_slots = pad_slot_cycle(model_runner._PAD_SLOT_ID, block_size)
            pad_slots_cpu = torch.tensor([next(dummy_slots) for _ in range(batch_size)], dtype=torch.int32)
            pad_slots_dev = async_h2d_copy(pad_slots_cpu, device=self.device)
            pad_cache[pad_key] = pad_slots_dev
        return bt_dev, pad_slots_dev

    def _advance_step_attn_metadata_device(
        self,
        prev_attn_metadata,
        block_table_dev: torch.Tensor,
        pad_slots_dev: torch.Tensor,
        last_token_indices: torch.Tensor,
        positions: torch.Tensor,
        num_seq: int,
        model_runner,
    ):
        block_size = getattr(model_runner, "attn_block_size", model_runner.block_size)
        s_dtype = slot_mapping_dtype()
        pad_block_id = int(model_runner._PAD_BLOCK_ID)
        max_model_len = int(self.max_model_len)
        bl = prev_attn_metadata.block_list
        bg = prev_attn_metadata.block_groups
        bu = prev_attn_metadata.block_usage

        if not self._can_compile_prep(bl.device):
            next_pos_track, clamped_pos, out_bl, out_bg, out_bu, step_slot, out_bm, out_ab = (
                _advance_eagle_step_attn_impl(
                    bl, bg, bu, block_table_dev, last_token_indices, positions, pad_slots_dev,
                    num_seq, block_size, max_model_len, pad_block_id, s_dtype))
        else:
            cache = getattr(self, "_advance_step_attn_graphs", None)
            if cache is None:
                cache = {}
                self._advance_step_attn_graphs = cache
            warmed = getattr(self, "_warmed_advance_step_attn_keys", None)
            if warmed is None:
                warmed = set()
                self._warmed_advance_step_attn_keys = warmed
            key = (
                tuple(bl.shape),
                bl.dtype,
                bg.dtype,
                bu.dtype,
                tuple(block_table_dev.shape),
                tuple(last_token_indices.shape),
                last_token_indices.dtype,
                tuple(positions.shape),
                positions.dtype,
                num_seq,
                block_size,
                max_model_len,
                pad_block_id,
                s_dtype,
            )
            fn = cache.get(key)
            if fn is None:
                fn = torch.compile(
                    lambda _bl, _bg, _bu, _bt, _lti, _pos, _ps, _ns=num_seq, _bs=block_size,
                    _mml=max_model_len, _pbi=pad_block_id, _sd=s_dtype: _advance_eagle_step_attn_impl(
                        _bl, _bg, _bu, _bt, _lti, _pos, _ps, _ns, _bs, _mml, _pbi, _sd),
                    backend="hpu_backend",
                    dynamic=False,
                )
                cache[key] = fn
            skip_now = key in warmed
            guard_ctx = (torch.compiler.set_stance(skip_guard_eval_unsafe=True)
                         if skip_now else contextlib.nullcontext())
            with guard_ctx:
                next_pos_track, clamped_pos, out_bl, out_bg, out_bu, step_slot, out_bm, out_ab = fn(
                    bl, bg, bu, block_table_dev, last_token_indices, positions, pad_slots_dev)
            if not skip_now:
                warmed.add(key)

        attn_metadata = HPUAttentionMetadataV1.make_decode_metadata(
            block_list=out_bl,
            block_usage=out_bu,
            block_groups=out_bg,
            input_positions=None,
            slot_mapping=step_slot,
            block_size=block_size,
            window_block_list=None,
            window_block_usage=None,
            window_block_groups=None,
            chunked_block_list=None,
            chunked_block_usage=None,
            chunked_block_groups=None,
            qsa_dense_decode_ok=bool(getattr(prev_attn_metadata, "qsa_dense_decode_ok", False)),
            qsa_block_table_dev=(block_table_dev
                                 if getattr(model_runner, "is_qwen4_exp", False)
                                 else getattr(prev_attn_metadata, "qsa_block_table_dev", None)),
            qsa_max_blocks=int(getattr(prev_attn_metadata, "qsa_max_blocks", 0)),
        )
        if not is_fake_hpu():
            attn_metadata.block_mapping = out_bm
            attn_metadata.attn_bias = out_ab
        # Propagate and advance logical decode_total_seq_lens_tensor so multimodal
        # requests with mrope_position_delta != 0 preserve exact KV lengths across
        # MTP draft steps.
        prev_dtsl = getattr(prev_attn_metadata, "decode_total_seq_lens_tensor", None)
        if prev_dtsl is not None and prev_dtsl.numel() > 0:
            batch_size = int(last_token_indices.shape[0])
            flat_dtsl = prev_dtsl.reshape(-1)
            if flat_dtsl.numel() > batch_size:
                lti_sel = (last_token_indices.to(torch.int32)
                           if last_token_indices.dtype != torch.int32 else last_token_indices)
                sel_dtsl = flat_dtsl.index_select(0, lti_sel)
            else:
                sel_dtsl = flat_dtsl[:batch_size]
            attn_metadata.decode_total_seq_lens_tensor = (sel_dtsl.to(torch.int32) + 1).clamp(max=max_model_len)
        return next_pos_track, clamped_pos, attn_metadata

    def _can_compile_prep(self, device: torch.device) -> bool:
        if device.type != "hpu" or is_fake_hpu() or htorch.utils.internal.is_lazy():
            return False
        vllm_config = getattr(self, "vllm_config", None)
        if vllm_config is not None and vllm_config.model_config.enforce_eager:
            return False
        return True

    def prepare_inputs(
        self,
        common_attn_metadata,
        spec_decode_metadata: SpecDecodeMetadata,
        # [batch_size, max_num_draft_tokens + 1] rejection sampler output
        sampled_token_ids: torch.Tensor,
    ):
        """Rows of the verified tokens that the drafter continues from.

        Request i owns rows [i * (K + 1), (i + 1) * (K + 1)) of the decode
        batch. Its valid rows hold the accepted drafts and the token after
        them, at least one; the others are -1. The drafter samples at the last
        valid row. Computed on the device from the rejection output, so it
        needs no host sync.
        """
        assert spec_decode_metadata is not None
        num_seqs, num_rows = sampled_token_ids.shape
        if num_seqs == 0 or num_rows == 0 or not HpuEagleProposer._can_compile_prep(self, sampled_token_ids.device):
            hidden_states_indices, last_token_indices = _prepare_eagle_indices_impl(sampled_token_ids)
            return common_attn_metadata, hidden_states_indices, last_token_indices
        cache = getattr(self, "_prepare_inputs_graphs", None)
        if cache is None:
            cache = {}
            self._prepare_inputs_graphs = cache
        key = (num_seqs, num_rows, sampled_token_ids.dtype)
        fn = cache.get(key)
        warmed = getattr(self, "_warmed_prepare_inputs_keys", None)
        if warmed is None:
            warmed = set()
            self._warmed_prepare_inputs_keys = warmed
        if fn is None:
            fn = torch.compile(_prepare_eagle_indices_impl, backend="hpu_backend", dynamic=False)
            cache[key] = fn
        skip_now = key in warmed
        guard_ctx = (torch.compiler.set_stance(skip_guard_eval_unsafe=True)
                     if skip_now else contextlib.nullcontext())
        with guard_ctx:
            hidden_states_indices, last_token_indices = fn(sampled_token_ids)
        if not skip_now:
            warmed.add(key)
        return common_attn_metadata, hidden_states_indices, last_token_indices

    def prepare_decode_inputs(
        self,
        common_attn_metadata,
        spec_decode_metadata: SpecDecodeMetadata,
        sampled_token_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        uses_mrope: bool = False,
    ):
        """Fused compiled prepare_inputs + target token/position/hidden-state gather."""
        assert spec_decode_metadata is not None
        num_seqs, num_rows = sampled_token_ids.shape
        total = num_seqs * num_rows
        mrope_2d = bool(uses_mrope and position_ids.dim() == 2)
        pos_len = position_ids.shape[1] if mrope_2d else position_ids.shape[0]
        if num_seqs == 0 or num_rows == 0 or pos_len != total or hidden_states.shape[0] != total:
            common_attn_metadata, hidden_states_indices, last_token_indices = self.prepare_inputs(
                common_attn_metadata, spec_decode_metadata, sampled_token_ids)
            target_token_ids = sampled_token_ids.reshape(-1, 1)[hidden_states_indices]
            target_positions = (position_ids[:, hidden_states_indices]
                                if mrope_2d else position_ids[hidden_states_indices])
            target_hidden_states = hidden_states[hidden_states_indices]
            if target_hidden_states.dim() == 2:
                target_hidden_states = target_hidden_states.unsqueeze(1)
            return (common_attn_metadata, target_token_ids, target_positions, target_hidden_states,
                    last_token_indices)
        if not self._can_compile_prep(sampled_token_ids.device):
            target_token_ids, target_positions, target_hidden_states, last_token_indices = (
                _prepare_eagle_decode_inputs_impl(sampled_token_ids, position_ids, hidden_states, mrope_2d))
            return (common_attn_metadata, target_token_ids, target_positions, target_hidden_states,
                    last_token_indices)
        cache = getattr(self, "_prepare_decode_inputs_graphs", None)
        if cache is None:
            cache = {}
            self._prepare_decode_inputs_graphs = cache
        key = (
            num_seqs,
            num_rows,
            sampled_token_ids.dtype,
            tuple(position_ids.shape),
            position_ids.dtype,
            tuple(hidden_states.shape),
            hidden_states.dtype,
            mrope_2d,
        )
        fn = cache.get(key)
        warmed = getattr(self, "_warmed_prepare_decode_inputs_keys", None)
        if warmed is None:
            warmed = set()
            self._warmed_prepare_decode_inputs_keys = warmed
        if fn is None:
            fn = torch.compile(
                lambda s, p, h, _m=mrope_2d: _prepare_eagle_decode_inputs_impl(s, p, h, _m),
                backend="hpu_backend",
                dynamic=False,
            )
            cache[key] = fn
        skip_now = key in warmed
        guard_ctx = (torch.compiler.set_stance(skip_guard_eval_unsafe=True)
                     if skip_now else contextlib.nullcontext())
        with guard_ctx:
            target_token_ids, target_positions, target_hidden_states, last_token_indices = fn(
                sampled_token_ids, position_ids, hidden_states)
        if not skip_now:
            warmed.add(key)
        return (common_attn_metadata, target_token_ids, target_positions, target_hidden_states,
                last_token_indices)

    def prepare_attn_metadata(
            self,
            # [num_seq, total_blocks]
            block_table_cpu_tensor,
            # CPU tensor: [batch_size]
            positions,
            model_runner):
        # Prepare attn metadata on CPU. (Improve for pure HPU based attn metadata preparation)
        # Hybrid models align block_size to the mamba page; attention blocks use attn_block_size.
        block_size = getattr(model_runner, "attn_block_size", model_runner.block_size)
        batch_size = positions.shape[0]
        # Warmup runs in compile-only mode: positions can be garbage, keep them in range.
        exceeds_max_model_len = (positions >= self.max_model_len) | (positions < 0)
        clamped_positions = torch.where(exceeds_max_model_len, 0, positions)

        # Note: block_table_cpu_tensor doesn't include the padding
        # which might smaller than the (padded) batch_size
        num_seq = block_table_cpu_tensor.shape[0]
        is_qwen4 = bool(getattr(model_runner, "is_qwen4_exp", False))
        qsa_budget = int(getattr(model_runner, "_qwen4_indexer_budget", 2048))
        spec_k = int(self.num_speculative_tokens or 0)
        max_seq_len = int(clamped_positions[:num_seq].max().item()) + 1 if num_seq > 0 else 0
        qsa_dense_decode_ok = (
            self.max_model_len <= qsa_budget
            or (max_seq_len + spec_k) <= qsa_budget
        )
        if is_qwen4 and max_seq_len > 0:
            qsa_eff_len = min(max_seq_len + spec_k, self.max_model_len)
            raw_blks = max(1, (qsa_eff_len + block_size - 1) // block_size)
            qsa_max_blocks = max(16, 1 << (raw_blks - 1).bit_length())
        else:
            qsa_max_blocks = 0
        qsa_sparse_skip_flat_pa = is_qwen4 and not qsa_dense_decode_ok

        # Prepare block tables list
        # block_tables_list is a nested list of shape [num_seq, num_blocks]
        # num_blocks should include the slots needed for the current token
        # positions are the context lengths, and we need +1 for num_blocks
        num_blocks = torch.ceil((clamped_positions + 1) / block_size).int()
        num_blocks = num_blocks[:num_seq].clamp(max=block_table_cpu_tensor.shape[1]).tolist()
        block_tables_list = []
        block_table_np = block_table_cpu_tensor.numpy()  # numpy rows: a torch getitem per request is slow
        if qsa_sparse_skip_flat_pa:
            for i, n in enumerate(num_blocks):
                first_blk = ([int(block_table_np[i, 0])]
                             if (n > 0 and block_table_np.shape[1] > 0) else [model_runner._PAD_BLOCK_ID])
                block_tables_list.append(first_blk)
        else:
            for i, n in enumerate(num_blocks):
                seq_block_table = block_table_np[i, :n].tolist()
                assert len(seq_block_table) == n
                block_tables_list.append(seq_block_table)
        # Needs to be resolved by defragmenter
        block_tables_list = model_runner.defragmenter.resolve_all(block_tables_list)

        qsa_block_table_dev = None
        if is_qwen4 and block_table_cpu_tensor.numel() > 0:
            src_cols = block_table_cpu_tensor.shape[1]
            max_cols = max(src_cols, qsa_max_blocks)
            bt_cpu = torch.full((batch_size, max_cols), model_runner._PAD_BLOCK_ID, dtype=torch.int32)
            if num_seq > 0:
                bt_slice = block_table_cpu_tensor[:num_seq].to(torch.int32, copy=True)
                defrag = getattr(model_runner, "defragmenter", None)
                if defrag is not None and defrag.enabled and getattr(defrag, "fwd_mapping_table", None):
                    bt_slice.apply_(defrag.resolve)
                bt_cpu[:num_seq, :src_cols] = bt_slice
            qsa_block_table_dev = async_h2d_copy(bt_cpu, device=self.device)

        # Compute slot mapping in [batch_size, 1] shape
        clamped_positions = clamped_positions.view(-1, 1)
        block_numbers = clamped_positions // block_size

        # Limit with num_seq because block_table_cpu_tensor is in the shape [num_seq, x]
        max_bt_col = max(0, block_table_cpu_tensor.shape[1] - 1)
        block_numbers = block_numbers.to(torch.int64)[:num_seq].clamp(min=0, max=max_bt_col)
        block_ids = torch.ones((batch_size, 1), dtype=torch.int32) * model_runner._PAD_BLOCK_ID
        block_ids[:num_seq] = block_table_cpu_tensor.gather(dim=1, index=block_numbers)
        # Needs to be resolved by defragmenter
        block_ids.apply_(model_runner.defragmenter.resolve)

        # Calculate the slot mapping and fill with padding
        slot_mapping = block_ids * block_size + clamped_positions % block_size
        # The pad row holds attn_block_size slots, which under virtual block
        # splitting is less than block_size: cycle within it.
        dummy_slots = pad_slot_cycle(model_runner._PAD_SLOT_ID, model_runner.attn_block_size)
        slot_mapping[num_seq:].apply_(lambda _, ds=dummy_slots: next(ds))
        slot_mapping = slot_mapping.to(slot_mapping_dtype())

        block_list, block_groups, block_usage = \
            model_runner.get_habana_paged_attn_buffers(
                block_tables_list,
                slot_mapping.tolist(),
                batch_size
            )

        block_list_device = async_h2d_copy(block_list, device=self.device)
        block_usage_device = async_h2d_copy(block_usage, device=self.device)
        block_groups_device = async_h2d_copy(block_groups, device=self.device)
        slot_mapping_device = async_h2d_copy(slot_mapping, device=self.device)

        common_attn_metadata = HPUAttentionMetadataV1.make_decode_metadata(
            block_list=block_list_device,
            block_usage=block_usage_device,
            block_groups=block_groups_device,
            input_positions=None,
            slot_mapping=slot_mapping_device,
            block_size=block_size,
            window_block_list=None,
            window_block_usage=None,
            window_block_groups=None,
            chunked_block_list=None,
            chunked_block_usage=None,
            chunked_block_groups=None,
            qsa_dense_decode_ok=qsa_dense_decode_ok,
            qsa_block_table_dev=qsa_block_table_dev,
            qsa_max_blocks=qsa_max_blocks,
        )

        return common_attn_metadata
