# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for async scheduling with speculative decoding in HPUModelRunner.

The host prepares a step before the previous one is verified and counts all
its drafts as accepted. A request that ran in that step is delta positions
ahead (delta = drafts + 1 - valid output tokens), and the device moves its
tokens back: positions, slots and block usage. Its first input token is the
last valid output of the previous step, the next ones are that step's drafts.
"""

import types

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm_gaudi.extension.ops import flat_pa
from vllm_gaudi.extension.runtime import clear_config, get_config
from vllm_gaudi.v1.attention.backends.hpu_attn import HPUAttentionMetadataV1
from vllm_gaudi.v1.worker.hpu_input_batch import splice_placeholders
from vllm_gaudi.v1.worker.hpu_model_runner import (HPUAttentionMetadataProcessor, HPUModelRunner, trim_attn_metadata)

DEVICE = current_platform.device_type
BLOCK_SIZE = 4


def _paged_attn_stub():
    runner = types.SimpleNamespace(attn_block_size=BLOCK_SIZE,
                                   use_contiguous_pa=False,
                                   _PAD_BLOCK_ID=99,
                                   model_config=types.SimpleNamespace(dtype=torch.float32))
    # Two padding blocks after the real ones.
    runner.bucketing_manager = types.SimpleNamespace(find_decode_bucket=lambda bs, n: (bs, 1, n + 2))
    runner.get_dp_padding = lambda n: 0
    return runner


def _host_buffers(tables, last_positions, with_block_ends=True):
    slots = [[table[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE] for table, p in zip(tables, last_positions)]
    return HPUModelRunner.get_habana_paged_attn_buffers(_paged_attn_stub(),
                                                        tables,
                                                        slots,
                                                        len(tables),
                                                        block_size=BLOCK_SIZE,
                                                        with_block_ends=with_block_ends)


def test_shifted_buffers_count_the_positions_left_in_each_block():
    # Last positions 5, 8 and 3; rows 0 and 1 move back by one, row 2 does not.
    tables = [[10, 11], [20, 21, 22], [30]]
    last_positions = [5, 8, 3]
    shifts = [1, 1, 0]
    _, groups, usage, ends = _host_buffers(tables, last_positions)

    unshifted = HPUModelRunner._shift_paged_attn_buffers(usage, groups, ends, torch.zeros(3, dtype=torch.int32),
                                                         BLOCK_SIZE)
    assert [t.tolist() for t in unshifted] == [usage.tolist(), groups.tolist()]

    shifted_usage, shifted_groups = HPUModelRunner._shift_paged_attn_buffers(usage, groups, ends,
                                                                             torch.tensor(shifts, dtype=torch.int32),
                                                                             BLOCK_SIZE)
    expected_usage, expected_groups = [], []
    seen = [0] * len(tables)
    for group, old_usage in zip(groups.tolist(), usage.tolist()):
        if group < 0:
            expected_usage.append(old_usage)
            expected_groups.append(group)
            continue
        block, seen[group] = seen[group], seen[group] + 1
        left = min(BLOCK_SIZE, last_positions[group] - shifts[group] + 1 - block * BLOCK_SIZE)
        # A block with no positions left is padding.
        expected_usage.append(left if left > 0 else 1)
        expected_groups.append(group if left > 0 else -1)
    assert shifted_usage.tolist() == expected_usage
    assert shifted_groups.tolist() == expected_groups
    # Row 1 moved back across a block boundary: its last block left the row.
    assert expected_groups[:6] == [0, 0, 1, 1, -1, 2]


@pytest.fixture
def runtime_config():
    clear_config()
    get_config()
    yield
    clear_config()


def _decode_attention(query, key_cache, value_cache, block_list, block_groups, block_usage):
    """flat_pa over decode buffers, with the bias and block mapping the metadata processor builds."""
    metadata = HPUAttentionMetadataV1.make_decode_metadata(block_list=block_list.to(DEVICE),
                                                           block_usage=block_usage.to(DEVICE),
                                                           block_groups=block_groups.to(DEVICE),
                                                           input_positions=None,
                                                           slot_mapping=None,
                                                           block_size=BLOCK_SIZE,
                                                           window_block_list=None,
                                                           window_block_usage=None,
                                                           window_block_groups=None,
                                                           chunked_block_list=None,
                                                           chunked_block_usage=None,
                                                           chunked_block_groups=None)
    metadata = HPUAttentionMetadataProcessor._set_block_mapping(types.SimpleNamespace(block_size=BLOCK_SIZE),
                                                                trim_attn_metadata(metadata), query.shape[0], DEVICE,
                                                                query.dtype)

    def fetch(cache, blocks, **kwargs):
        return cache.index_select(0, blocks)

    return flat_pa(query,
                   key_cache,
                   value_cache,
                   metadata.block_list,
                   metadata.block_mapping,
                   metadata.attn_bias,
                   metadata.block_groups,
                   BLOCK_SIZE,
                   1.0,
                   matmul_qk_op=torch.matmul,
                   position_bias=None,
                   matmul_av_op=torch.matmul,
                   batch2block_matmul_op=torch.matmul,
                   block2batch_matmul_op=torch.matmul,
                   keys_fetch_func=fetch,
                   values_fetch_func=fetch,
                   sinks=None,
                   k_scales=None,
                   v_scales=None).cpu()


def test_attention_over_shifted_buffers_matches_the_real_positions(runtime_config):
    # Three requests with two rows each; the host counted a's and b's drafts
    # as accepted, but both were rejected. a's second row and b's first row
    # moved past a block boundary on the host, so moving back empties a block.
    host_positions = [7, 8, 8, 9, 5, 6]
    shifts = [1, 1, 1, 1, 0, 0]
    request_blocks = [[10, 11, 12], [10, 11, 12], [20, 21, 22], [20, 21, 22], [30, 31], [30, 31]]
    real_positions = [p - s for p, s in zip(host_positions, shifts)]

    def tables(positions):
        return [blocks[:p // BLOCK_SIZE + 1] for blocks, p in zip(request_blocks, positions)]

    host_list, host_groups, host_usage, host_ends = _host_buffers(tables(host_positions), host_positions)
    usage, groups = HPUModelRunner._shift_paged_attn_buffers(host_usage.to(DEVICE), host_groups.to(DEVICE),
                                                             host_ends.to(DEVICE),
                                                             torch.tensor(shifts, dtype=torch.int32, device=DEVICE),
                                                             BLOCK_SIZE)
    real_list, real_groups, real_usage = _host_buffers(tables(real_positions), real_positions, with_block_ends=False)

    generator = torch.Generator().manual_seed(0)
    q_heads, kv_heads, head_size = 4, 2, 8
    num_slots = (_paged_attn_stub()._PAD_BLOCK_ID + 1) * BLOCK_SIZE
    key_cache, value_cache = (torch.randn(num_slots, kv_heads, head_size, generator=generator).to(DEVICE)
                              for _ in range(2))
    query = torch.randn(len(host_positions), 1, q_heads * head_size, generator=generator).to(DEVICE)

    shifted = _decode_attention(query, key_cache, value_cache, host_list, groups, usage)
    expected = _decode_attention(query, key_cache, value_cache, real_list, real_groups, real_usage)
    assert not shifted.isnan().any()
    torch.testing.assert_close(shifted, expected, atol=1e-4, rtol=1e-4)


def test_shifted_slots_use_the_block_of_the_earlier_position():
    runner = types.SimpleNamespace(_PAD_BLOCK_ID=99, _resolve_block=lambda b: b)
    block_table = torch.tensor([[10, 11, 12], [20, 21, 22], [0, 0, 0]], dtype=torch.int32)
    positions = torch.tensor([[5, 6], [8, 9], [0, 0]])
    real_tokens = torch.tensor([[True, True], [True, False], [False, False]])
    slot_mapping = torch.tensor([[45, 46], [88, 396], [397, 398]])
    shifted = HPUModelRunner._shifted_slot_mapping(runner, slot_mapping, positions, real_tokens, block_table, 2, 1,
                                                   BLOCK_SIZE)
    # 4 -> block 11, 5 -> block 11, 7 -> block 21; padding keeps its dummy slots.
    assert shifted.tolist() == [[44, 45], [87, 396], [397, 398]]


def test_shift_counts_rejected_drafts_of_the_previous_step_only():
    runner = types.SimpleNamespace(device=DEVICE,
                                   input_batch=types.SimpleNamespace(prev_req_id_to_index={
                                       "a": 0,
                                       "b": 1,
                                       "p": 2
                                   }),
                                   _async_spec_prev_num_drafts=np.array([1, 1, 0], dtype=np.int32),
                                   _async_spec_prev_num_valid=torch.tensor([2, 1, 1], dtype=torch.int32, device=DEVICE),
                                   _async_spec_prev_resume_valid=None,
                                   _mamba_num_accepted={"c": 2})
    # a accepted its draft, b rejected it, p finished its prefill, c skipped
    # the previous step (exact counts, accepted tokens from the host).
    delta, num_valid, resume_valid = HPUModelRunner._async_spec_shift(runner, ["a", "b", "p", "c"], 5)
    assert delta.cpu().tolist() == [0, 1, 0, 0, 0]
    assert num_valid.cpu().tolist() == [2, 1, 1, 2, 1]
    assert resume_valid.cpu().tolist() == [2, 1, 1, 2, 1]


def test_shift_resumes_where_the_previous_step_moved_its_boundary_state():
    # Prefix caching: a accepted its draft, but its boundary state went to its
    # first slot, so it resumes from there (1), while its positions still move
    # by its valid tokens.
    runner = types.SimpleNamespace(device=DEVICE,
                                   input_batch=types.SimpleNamespace(prev_req_id_to_index={
                                       "a": 0,
                                       "b": 1
                                   }),
                                   _async_spec_prev_num_drafts=np.array([1, 1], dtype=np.int32),
                                   _async_spec_prev_num_valid=torch.tensor([2, 2], dtype=torch.int32, device=DEVICE),
                                   _async_spec_prev_resume_valid=torch.tensor([1, 2], dtype=torch.int32, device=DEVICE),
                                   _mamba_num_accepted={"c": 1})
    delta, num_valid, resume_valid = HPUModelRunner._async_spec_shift(runner, ["a", "b", "c"], 3)
    assert delta.cpu().tolist() == [0, 0, 0]
    assert num_valid.cpu().tolist() == [2, 2, 1]
    assert resume_valid.cpu().tolist() == [1, 2, 1]


def test_input_ids_take_the_last_valid_token_and_the_drafts():
    runner = types.SimpleNamespace(
        device=DEVICE,
        speculative_config=types.SimpleNamespace(num_speculative_tokens=1),
        # Previous step: b in row 0 rejected its draft, a in row 1 accepted it.
        input_batch=types.SimpleNamespace(prev_req_id_to_index={
            "b": 0,
            "a": 1
        },
                                          prev_sampled_token_ids=torch.tensor([[7, -1], [5, 6]],
                                                                              dtype=torch.int32,
                                                                              device=DEVICE)),
        _async_spec_prev_num_valid=torch.tensor([1, 2], dtype=torch.int32, device=DEVICE),
        _async_spec_draft_token_ids=torch.tensor([[70], [60]], device=DEVICE))
    # The host only has placeholders for a and b; "new" did not run before.
    token_ids = torch.tensor([[-1], [-1], [-1], [-1], [5], [-1]], dtype=torch.int32, device=DEVICE)
    HPUModelRunner._scatter_async_spec_input_ids(runner, token_ids, ["a", "b", "new"], 2, [2, 2, 1])
    assert token_ids.view(-1).cpu().tolist() == [6, 60, 7, 70, 5, -1]


def test_input_ids_keep_the_drafts_the_engine_took():
    """Async structured output: the engine takes the drafts for the grammar bitmask after the next step's
    execute_model, and this runner builds that step's inputs only afterwards, in sample_tokens."""
    runner = types.SimpleNamespace(device=DEVICE,
                                   use_async_spec_decode=True,
                                   speculative_config=types.SimpleNamespace(num_speculative_tokens=1),
                                   input_batch=types.SimpleNamespace(req_ids=["b", "a"],
                                                                     prev_req_id_to_index={
                                                                         "b": 0,
                                                                         "a": 1
                                                                     },
                                                                     prev_sampled_token_ids=torch.tensor(
                                                                         [[7, -1], [5, 6]],
                                                                         dtype=torch.int32,
                                                                         device=DEVICE)),
                                   _async_spec_prev_num_valid=torch.tensor([1, 2], dtype=torch.int32, device=DEVICE))
    # The previous step's sample_tokens proposed the drafts.
    HPUModelRunner._record_draft_token_ids(runner, torch.tensor([[70], [60]], device=DEVICE))
    # execute_model, then the engine takes them.
    taken = HPUModelRunner.take_draft_token_ids(runner)
    assert taken is not None and taken.req_ids == ["b", "a"] and taken.draft_token_ids == [[70], [60]]
    # sample_tokens builds the inputs.
    token_ids = torch.tensor([[-1], [-1], [-1], [-1]], dtype=torch.int32, device=DEVICE)
    HPUModelRunner._scatter_async_spec_input_ids(runner, token_ids, ["a", "b"], 2, [2, 2])
    assert token_ids.view(-1).cpu().tolist() == [6, 60, 7, 70]


def test_output_ids_drop_the_slots_of_rejected_drafts():
    """The scheduler counted the step's draft as accepted, so the list ends with two placeholders for that step,
    after an older one the runner never filled in (a token already in the KV cache, which stays)."""
    output_token_ids = [5, -1, -1, -1]
    splice_placeholders(output_token_ids, [7, -1], num_slots=2)  # the draft was rejected
    assert output_token_ids == [5, -1, 7]
    output_token_ids = [5, -1, -1, -1]
    splice_placeholders(output_token_ids, [7, 8], num_slots=2)  # the draft was accepted
    assert output_token_ids == [5, -1, 7, 8]
    # One placeholder per step (no drafts): the newest ones only, as before.
    output_token_ids = [5, -1, -1]
    splice_placeholders(output_token_ids, [7])
    assert output_token_ids == [5, -1, 7]


def test_skipped_request_resumes_with_its_last_steps_tokens():
    """A request that sampled 7, 8 in its last step (its draft accepted) was left out of the next one. Its list
    mirrors the scheduler's count from before that last step: two slots for the step before it, whose draft was
    rejected. The scheduler now counts 5 real tokens, so the list is rebuilt to 5 with 7, 8 at its end."""
    copy_ready = types.SimpleNamespace(synchronize=lambda: None)
    runner = types.SimpleNamespace(
        _pending_placeholder_repair={"r": (torch.tensor([[9, -1], [7, 8]], dtype=torch.int32), copy_ready, 1)},
        num_skipped_placeholder_repairs=0)
    output_token_ids = [1, 2, -1, -1]
    HPUModelRunner._repair_skipped_spec_request(runner, "r", output_token_ids, 5)
    assert output_token_ids == [1, 2, -1, 7, 8]
    assert runner.num_skipped_placeholder_repairs == 1 and "r" not in runner._pending_placeholder_repair
    # The re-added row: 3 prompt tokens, all but the last output token computed; the input token is real.
    state = types.SimpleNamespace(num_prompt_tokens=3, output_token_ids=output_token_ids)
    HPUModelRunner._check_readded_request_inputs("r", state, 3 + 5 - 1)


def test_resumed_request_counts_its_earlier_outputs_once():
    """A request resumed after preemption with 3 prompt tokens and 2 outputs: add_request counts the outputs as
    prompt in its row (num_prompt_tokens 5), so that the recompute samples only at the end. The scheduler now counts
    4 outputs, 2 of them placeholders for a step whose draft it counts as accepted: the row holds 3 + 4 tokens."""
    input_batch = types.SimpleNamespace(num_prompt_tokens=np.array([5], dtype=np.int32),
                                        num_tokens=np.zeros(1, dtype=np.int32),
                                        num_tokens_no_spec=np.zeros(1, dtype=np.int32))
    runner = types.SimpleNamespace(input_batch=input_batch)
    state = types.SimpleNamespace(num_prompt_tokens=3, output_token_ids=[7, 8])
    HPUModelRunner._mirror_scheduled_output_count(runner, state, 0, 4)
    assert state.output_token_ids == [7, 8, -1, -1]
    assert input_batch.num_tokens.tolist() == [7] and input_batch.num_tokens_no_spec.tolist() == [7]
    # The draft was rejected: the scheduler's count drops by one, and so do the list and the row.
    HPUModelRunner._mirror_scheduled_output_count(runner, state, 0, 3)
    assert state.output_token_ids == [7, 8, -1]
    assert input_batch.num_tokens.tolist() == [6] and input_batch.num_tokens_no_spec.tolist() == [6]


def test_spec_rows_pad_single_tokens():
    spec = torch.tensor([[1, 2], [3, -1], [9, 9]], dtype=torch.int32)
    assert HPUModelRunner._as_spec_rows(spec, 2, 2).tolist() == [[1, 2], [3, -1]]
    single = torch.tensor([4, 5, 6])
    assert HPUModelRunner._as_spec_rows(single, 2, 2).tolist() == [[4, -1], [5, -1]]


def test_output_recorder_counts_the_valid_tokens_of_live_requests():
    runner = types.SimpleNamespace(_mamba_num_accepted={"a": 1}, requests={"a": object(), "b": object()})
    record = HPUModelRunner._async_spec_accepted_recorder(runner, {"a": 0, "b": 1, "done": 2})
    # a accepted its draft, b rejected it, "done" finished meanwhile; the last row is padding.
    record([[5, 6], [7], [8, 9], []])
    assert runner._mamba_num_accepted == {"a": 2, "b": 1}
    # A row the output dropped (e.g. a partial prefill) still resumes from slot 0.
    record([[], [7]])
    assert runner._mamba_num_accepted == {"a": 1, "b": 1}


def test_gdn_replay_ssm_shift_and_recorder():
    runner = types.SimpleNamespace(
        device=DEVICE,
        input_batch=types.SimpleNamespace(prev_req_id_to_index={"a": 0, "b": 1, "p": 2}),
        _async_spec_prev_num_drafts=np.array([3, 3, 0], dtype=np.int32),
        _async_spec_prev_num_valid=torch.tensor([4, 2, 1], dtype=torch.int32, device=DEVICE),
        _async_spec_prev_resume_valid=None,
        _compact_gdn_group_ids={0},
        _gdn_spec_tokens=4,
        _gdn_rows_per_req=1,
        _gdn_replay_enabled=True,
        _gdn_num_accepted={"c": 3, "d": 0},
        _mamba_num_accepted={},
        _mamba_spec_decode=False,
        requests={"a": object(), "b": object(), "p": object()},
    )
    runner._use_compact_gdn_spec = lambda: HPUModelRunner._use_compact_gdn_spec(runner)
    delta, num_valid, resume_valid = HPUModelRunner._async_spec_shift(runner, ["a", "b", "p", "c", "d"], 6)
    # a: spec accepted 4 -> delta=0, replay_n=4, resume_valid=4
    # b: spec accepted 2 -> delta=2, replay_n=2, resume_valid=2
    # p: prefill (drafts=0) -> delta=0, replay_n=0, resume_valid=4
    # c: skipped prev step, had 3 accepted -> delta=0, replay_n=3, resume_valid=3
    # d: skipped prev step, committed (0) -> delta=0, replay_n=0, resume_valid=4
    # pad slot 5 -> delta=0, replay_n=0, resume_valid=4
    assert delta.cpu().tolist() == [0, 2, 0, 0, 0, 0]
    assert resume_valid.cpu().tolist() == [4, 2, 4, 3, 4, 4]
    assert runner._async_spec_gdn_replay_n.cpu().tolist() == [4, 2, 0, 3, 0, 0]

    # Recorder stores 0 for prefill (drafts == 0) and accepted count for spec steps.
    record = HPUModelRunner._async_spec_accepted_recorder(
        runner, {"a": 0, "b": 1, "p": 2}, np.array([3, 3, 0], dtype=np.int32)
    )
    record([[10, 11, 12, 13], [20, 21], [30]])
    assert runner._gdn_num_accepted["a"] == 4
    assert runner._gdn_num_accepted["b"] == 2
    assert runner._gdn_num_accepted["p"] == 0


def test_gdn_replay_fused_prep_keeps_single_slot_and_derives_replay_n():
    from vllm_gaudi.v1.worker.hpu_model_runner import (
        _fused_async_spec_gdn_prep_impl,
        _fused_async_spec_steady_prep_impl,
    )
    # Batch of 4 (3 real + 1 pad), T=4:
    # row 0: in_prev=0, drafts=3, prev_nv=2 -> replay_n=2, resume_valid=2
    # row 1: in_prev=1, drafts=0 (prefill), prev_nv=1 -> replay_n=0, resume_valid=4
    # row 2: not in prev, paused after spec accepting 3 -> replay_n=3, resume_valid=3
    # row 3: pad (not in prev, host=0) -> replay_n=0, resume_valid=4
    meta = torch.tensor([
        [0, 1, -1, -1],   # prev_rows
        [3, 0, 0, 0],     # prev_num_drafts
        [0, 0, 3, 0],     # host_replay_n
        [4, 4, 4, 4],     # num_tokens_per_req
        [20, 15, 30, 0],  # total_seq_lens
        [16, 11, 26, 0],  # context_lens (used by steady)
    ], dtype=torch.int32, device=DEVICE)
    prev_nv = torch.tensor([2, 1], dtype=torch.int32, device=DEVICE)
    prev_toks = torch.tensor([[10, 11, -1, -1], [20, -1, -1, -1]], dtype=torch.int32, device=DEVICE)
    drafts = torch.tensor([[101, 102, 103], [201, 202, 203]], dtype=torch.int32, device=DEVICE)
    host_toks = torch.zeros((4, 4), dtype=torch.int32, device=DEVICE)
    pos_in = torch.zeros((16, 1), dtype=torch.int32, device=DEVICE)
    slot_vars = torch.zeros((4, 16), dtype=torch.int32, device=DEVICE)
    store_idx = torch.tensor([[1, 2, 3, -1]], dtype=torch.int32, device=DEVICE)
    tli = torch.arange(12, dtype=torch.long, device=DEVICE)

    out = _fused_async_spec_gdn_prep_impl(
        meta[:5], prev_nv, prev_toks, drafts, host_toks, pos_in, slot_vars, store_idx, tli,
        gdn_spec_tokens=4, uses_mrope=False, slot_dtype=torch.int32, gdn_replay=True,
    )
    delta, _, resume_valid, replay_n, _, _, _, _, load_idx, _, moe_mask = out
    assert delta.cpu().tolist() == [2, 0, 0, 0]
    assert resume_valid.cpu().tolist() == [2, 4, 3, 4]
    assert replay_n.cpu().tolist() == [2, 0, 3, 0]
    assert load_idx.cpu().tolist() == store_idx.cpu().tolist()
    assert moe_mask.dtype == torch.bool and moe_mask.shape == (16,)

    bt = torch.zeros((4, 4), dtype=torch.int32, device=DEVICE)
    pad_slots = torch.zeros((16,), dtype=torch.int32, device=DEVICE)
    beb = torch.zeros((4,), dtype=torch.int32, device=DEVICE)
    bgb = torch.full((4,), -1, dtype=torch.int32, device=DEVICE)
    out_s = _fused_async_spec_steady_prep_impl(
        meta, prev_nv, prev_toks, drafts, store_idx, tli, bt, pad_slots, beb, bgb,
        num_decodes=3, num_tokens=4, block_size=128, gdn_spec_tokens=4, uses_mrope=False,
        slot_dtype=torch.int32, usage_dtype=torch.bfloat16, gdn_replay=True,
    )
    delta_s, resume_s, replay_s, _, _, _, _, load_s, _, _, _, moe_mask_s = out_s
    assert delta_s.cpu().tolist() == [2, 0, 0, 0]
    assert resume_s.cpu().tolist() == [2, 4, 3, 4]
    assert replay_s.cpu().tolist() == [2, 0, 3, 0]
    assert load_s.cpu().tolist() == store_idx.cpu().tolist()
    assert moe_mask_s.cpu().tolist() == [True] * 12 + [False] * 4


def test_truncated_drafts_mask_clamping_and_rejection_sampling():
    from vllm_gaudi.v1.worker.hpu_model_runner import (
        _cap_sampled_tokens_for_truncated_drafts,
        _fast_greedy_rejection_sample_impl,
        _fused_async_spec_gdn_prep_impl,
        _fused_async_spec_steady_prep_impl,
    )
    # 3 real requests + 1 padded request, T=4 (K=3):
    # req 0: drafts [101, -1, -1] (1 valid draft)
    # req 1: drafts [-1, -1, -1] (governor paused / 0 drafts)
    # req 2: drafts [301, -1, 303] (non-monotonic -1 at j=1 -> j=2 also masked)
    # req 3: padding (num_tokens_per_req=0)
    meta = torch.tensor([
        [0, 1, 2, -1],    # prev_rows
        [3, 3, 3, 0],     # prev_num_drafts
        [0, 0, 0, 0],     # host_replay_n
        [4, 4, 4, 0],     # num_tokens_per_req
        [20, 15, 30, 0],  # total_seq_lens
        [16, 11, 26, 0],  # context_lens
    ], dtype=torch.int32, device=DEVICE)
    prev_nv = torch.tensor([2, 1, 3], dtype=torch.int32, device=DEVICE)
    prev_toks = torch.tensor(
        [[10, 11, -1, -1], [20, -1, -1, -1], [30, 31, 32, -1]], dtype=torch.int32, device=DEVICE
    )
    drafts = torch.tensor(
        [[101, -1, -1], [-1, -1, -1], [301, -1, 303]], dtype=torch.int32, device=DEVICE
    )
    host_toks = torch.zeros((4, 4), dtype=torch.int32, device=DEVICE)
    pos_in = torch.zeros((16, 1), dtype=torch.int32, device=DEVICE)
    slot_vars = torch.zeros((4, 16), dtype=torch.int32, device=DEVICE)
    store_idx = torch.tensor([[1, 2, 3, -1]], dtype=torch.int32, device=DEVICE)
    # target_logits_indices_plus1 selects draft columns 1,2,3 of each 4-token row
    tli = torch.tensor([1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15], dtype=torch.long, device=DEVICE)

    _, _, _, _, _, _, tok_g, draft_g, _, _, mask_g = _fused_async_spec_gdn_prep_impl(
        meta[:5], prev_nv, prev_toks, drafts, host_toks, pos_in, slot_vars, store_idx, tli,
        gdn_spec_tokens=4, uses_mrope=False, slot_dtype=torch.int32, gdn_replay=True,
    )
    expected_tokens = [11, 101, 0, 0, 20, 0, 0, 0, 32, 301, 0, 0, 0, 0, 0, 0]
    expected_drafts = [101, -1, -1, -1, -1, -1, 301, -1, -1, 0, 0, 0]
    expected_mask = [
        True, True, False, False,
        True, False, False, False,
        True, True, False, False,
        False, False, False, False,
    ]
    assert tok_g.dtype == torch.int32 and draft_g.dtype == torch.int32
    assert tok_g.view(-1).cpu().tolist() == expected_tokens
    assert draft_g.view(-1).cpu().tolist() == expected_drafts
    assert mask_g.cpu().tolist() == expected_mask

    bt = torch.zeros((4, 4), dtype=torch.int32, device=DEVICE)
    pad_slots = torch.zeros((16,), dtype=torch.int32, device=DEVICE)
    beb = torch.zeros((4,), dtype=torch.int32, device=DEVICE)
    bgb = torch.full((4,), -1, dtype=torch.int32, device=DEVICE)
    _, _, _, _, _, tok_s, draft_s, _, _, _, _, mask_s = _fused_async_spec_steady_prep_impl(
        meta, prev_nv, prev_toks, drafts, store_idx, tli, bt, pad_slots, beb, bgb,
        num_decodes=3, num_tokens=4, block_size=128, gdn_spec_tokens=4, uses_mrope=False,
        slot_dtype=torch.int32, usage_dtype=torch.bfloat16, gdn_replay=True,
    )
    assert tok_s.dtype == torch.int32 and draft_s.dtype == torch.int32
    assert tok_s.view(-1).cpu().tolist() == expected_tokens
    assert draft_s.view(-1).cpu().tolist() == expected_drafts
    assert mask_s.cpu().tolist() == expected_mask

    # Greedy rejection sampling with -1 sentinels must accept valid prefix and emit bonus from valid row only.
    # Vocab size 400; target argmax per row:
    # row 0: [101, 200, 99, 88] against drafts [101, -1, -1] -> emits [101, 200, -1, -1]
    # row 1: [55, 66, 77, 88] against drafts [-1, -1, -1] -> emits [55, -1, -1, -1]
    # row 2: [301, 302, 303, 304] against drafts [301, -1, -1] -> emits [301, 302, -1, -1]
    # row 3: [0, 0, 0, 0] with num_drafts=0 -> emits [0, -1, -1, -1]
    logits = torch.full((16, 400), -10.0, dtype=torch.float32, device=DEVICE)
    argmax_targets = [101, 200, 99, 88, 55, 66, 77, 88, 301, 302, 303, 304, 0, 0, 0, 0]
    for idx, tok in enumerate(argmax_targets):
        logits[idx, tok] = 10.0
    num_drafts = torch.tensor([[3], [3], [3], [0]], dtype=torch.int32, device=DEVICE)
    sampled = _fast_greedy_rejection_sample_impl(logits, draft_s.view(-1), num_drafts, num_seqs=4, max_spec_len=3)
    assert sampled.cpu().tolist() == [
        [101, 200, -1, -1],
        [55, -1, -1, -1],
        [301, 302, -1, -1],
        [0, -1, -1, -1],
    ]

    # Stochastic/general cap helper masks columns strictly past the first -1 draft sentinel.
    fake_stoch = torch.tensor([
        [101, 200, 99, 88],
        [55, 66, 77, 88],
        [301, 302, 303, 304],
        [0, 1, 2, 3],
    ], dtype=torch.int32, device=DEVICE)
    capped = _cap_sampled_tokens_for_truncated_drafts(fake_stoch, draft_s.view(-1))
    assert capped.cpu().tolist() == [
        [101, 200, -1, -1],
        [55, -1, -1, -1],
        [301, 302, -1, -1],
        [0, 1, 2, 3],
    ]


def test_spec_governor_and_take_draft_token_ids():
    from vllm_gaudi.v1.worker.hpu_model_runner import _SpecGovernor

    gov = _SpecGovernor(enabled=True, min_acc=0.35, cooldown=3, max_batch=4, alpha=0.5, min_obs=3)
    # 3 low-acceptance observations (0 drafts accepted -> 1 valid token) trigger pause.
    for _ in range(3):
        gov.observe("r_low", num_valid_tokens=1, num_drafts_offered=3)
    for _ in range(3):
        gov.observe("r_high", num_valid_tokens=3, num_drafts_offered=3)

    dirty: set[str] = set()
    # Mixed batch: r_low paused for 3 cooldown steps, r_high active.
    assert gov.decide_batch(["r_low", "r_high"], dirty) == [True, False]
    assert gov.decide_batch(["r_low", "r_high"], dirty) == [True, False]
    assert gov.decide_batch(["r_low", "r_high"], dirty) == [True, False]
    # Cooldown expired for non-dirty r_low -> resumes probing.
    assert gov.decide_batch(["r_low", "r_high"], dirty) == [False, False]
    # Dirty request stays permanently paused until dropped.
    dirty.add("r_low")
    assert gov.decide_batch(["r_low", "r_high"], dirty) == [True, False]
    # Batch size >= max_batch pauses all requests.
    assert gov.decide_batch(["a", "b", "c", "d"], set()) == [True, True, True, True]

    # Async & sync take_draft_token_ids both preserve -1 sentinels for normal requests and clamp structured outputs.
    raw = torch.tensor([[12, -1, -1], [-1, -1, -1]], dtype=torch.int32, device=DEVICE)
    reqs = {
        "r0": types.SimpleNamespace(sampling_params=types.SimpleNamespace(structured_outputs=None)),
        "r1": types.SimpleNamespace(sampling_params=types.SimpleNamespace(structured_outputs=object())),
    }
    runner_async = types.SimpleNamespace(
        use_async_spec_decode=True,
        input_batch=types.SimpleNamespace(req_ids=["r0", "r1"]),
        requests=reqs,
    )
    HPUModelRunner._record_draft_token_ids(runner_async, raw)
    taken_async = HPUModelRunner.take_draft_token_ids(runner_async)
    assert taken_async is not None and taken_async.draft_token_ids == [[12, -1, -1], [0, 0, 0]]
    assert runner_async._async_spec_draft_token_ids.cpu().tolist() == [[12, -1, -1], [-1, -1, -1]]

    runner_sync = types.SimpleNamespace(
        use_async_spec_decode=False,
        input_batch=types.SimpleNamespace(req_ids=["r0", "r1"]),
        requests=reqs,
    )
    HPUModelRunner._record_draft_token_ids(runner_sync, raw)
    taken_sync = HPUModelRunner.take_draft_token_ids(runner_sync)
    assert taken_sync is not None and taken_sync.draft_token_ids == [[12, -1, -1], [0, 0, 0]]

    # Recorder skips paused requests so paused steps do not pollute governor EMA.
    gov2 = _SpecGovernor(enabled=True, min_acc=0.35, cooldown=2, max_batch=0, alpha=0.5, min_obs=2)
    runner_rec = types.SimpleNamespace(
        _mamba_spec_decode=False,
        _use_compact_gdn_spec=lambda: False,
        _spec_governor=gov2,
        requests={"r_p": object(), "r_a": object()},
    )
    rec = HPUModelRunner._async_spec_accepted_recorder(
        runner_rec,
        {"r_p": 0, "r_a": 1},
        np.array([3, 3], dtype=np.int32),
        paused_req_ids=frozenset({"r_p"}),
    )
    rec([[10], [20]])
    rec([[11], [21]])
    assert gov2.decide_batch(["r_p", "r_a"], set()) == [False, True]

    # Native hpu_rejection_sampler handles -1 drafts directly (rejects -1 and preserves token 0 target probability).
    from vllm_gaudi.v1.sample.hpu_rejection_sampler import rejection_sample_greedy, rejection_sample_random

    target_probs = torch.full((6, 8), 0.0, dtype=torch.float32, device=DEVICE)
    target_probs[0, 3] = 1.0  # accepts draft 3
    target_probs[1, 0] = 1.0  # draft is -1 -> must reject and sample token 0 from target_probs!
    target_probs[2, 5] = 1.0
    target_probs[3, 0] = 1.0  # draft is -1 -> must emit token 0, never token 7 from col 1
    target_probs[4, 7] = 1.0
    target_probs[5, 6] = 1.0
    draft_ids_neg = torch.tensor([3, -1, -1, -1, -1, -1], dtype=torch.int32, device=DEVICE)
    bonus_ids = torch.tensor([[4], [4]], dtype=torch.int32, device=DEVICE)
    target_tok_ids = target_probs.argmax(dim=-1).to(torch.int32)
    out_g = rejection_sample_greedy(draft_ids_neg, target_tok_ids, bonus_ids, [3, 3])
    assert out_g.cpu().tolist() == [[3, 0, -1, -1], [0, -1, -1, -1]]
    out_r = rejection_sample_random(
        draft_ids_neg,
        target_probs,
        bonus_ids,
        [3, 3],
        torch.tensor([False, False], dtype=torch.bool, device=DEVICE),
        torch.full((2, 3), 0.5, dtype=torch.float32, device=DEVICE),
        torch.ones((2, 8), dtype=torch.float32, device=DEVICE),
    )
    assert out_r.cpu().tolist() == [[3, 0, -1, -1], [0, -1, -1, -1]]
