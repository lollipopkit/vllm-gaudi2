# SPDX-License-Identifier: Apache-2.0
"""Unit and live-HPU tests for Qwen4-35B-A3B hybrid prefix caching & PLE conv rewind."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch

from vllm_gaudi.ops.causal_conv1d_pytorch import hpu_causal_conv1d_fn
from vllm_gaudi.ops.hpu_gdn_pytorch import hpu_chunk_gated_delta_rule
from vllm_gaudi.ops import hpu_gdn_tpc
from vllm_gaudi.models.qwen3_5 import _save_ssm_anchor_states, _save_ssm_state


def _has_hpu() -> bool:
    try:
        import habana_frameworks.torch.hpu as hpu  # noqa: F401
        return torch.hpu.is_available()
    except Exception:
        return False


@pytest.fixture(scope="module", autouse=True)
def _init_tp1():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps
    with set_current_vllm_config(VllmConfig()):
        if ps._TP is None:
            ps.init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method="tcp://127.0.0.1:29587",
                local_rank=0,
                backend="gloo",
            )
            ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        yield


def _make_ple_layer(device: torch.device, num_slots: int = 8):
    from vllm_gaudi.models.qwen4_exp import HpuQwen4ExpPLELayer

    cfg = SimpleNamespace(
        hidden_size=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ple_embed_dim=32,
        hc_count=4,
        rms_norm_eps=1e-6,
        vocab_size=256,
        eos_token_id=0,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
    )
    vllm_cfg = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    ple = HpuQwen4ExpPLELayer(
        config=cfg,
        vllm_config=vllm_cfg,
        layer_idx=2,
        ple_dense_layer_id=0,
        num_slots=num_slots,
        prefix="test.ple",
    )
    with torch.no_grad():
        ple.ple_embedding.layer_multipliers.copy_(torch.tensor([131, 257, 521], dtype=torch.int64))
        rand_f8 = (torch.randn(ple.ple_embedding.weight.shape, dtype=torch.bfloat16) * 0.5).to(
            torch.float8_e4m3fn
        )
        ple.ple_embedding.weight.data.copy_(rand_f8.view(torch.uint8))
        ple.conv1d.weight.data.normal_(0.0, 0.25)
    ple = ple.to(device=device)
    ple.eval()
    return ple


def test_gdn_periodic_anchor_prefill_parity():
    """Periodic GDN conv + SSM anchor writeback matches exact split chunk-by-chunk prefill."""
    torch.manual_seed(42)
    device = torch.device("hpu") if _has_hpu() else torch.device("cpu")

    # Sequence of length 320, mamba_block_size = 128, chunk_size = 64 -> anchors at 128, 256; final at 320.
    L = 320
    block_size = 128
    chunk_size = 64
    H_k, H_v, K, V = 2, 4, 32, 32
    conv_dim = H_k * K + H_k * K + H_v * V
    conv_k = 4
    state_len = conv_k - 1
    num_slots = 16

    x_tok = torch.randn(L, conv_dim, dtype=torch.bfloat16, device=device) * 0.25
    conv_w = torch.randn(conv_dim, conv_k, dtype=torch.bfloat16, device=device) * 0.2
    conv_b = torch.randn(conv_dim, dtype=torch.bfloat16, device=device) * 0.1
    qsl = torch.tensor([0, L], dtype=torch.int32, device=device)

    # Full single-shot prefill with periodic anchor writeback to blocks [3, 7, 11].
    # Block 3 = anchor at 128, Block 7 = anchor at 256, Block 11 = final at 320.
    conv_pool = torch.zeros(num_slots, state_len + 2, conv_dim, dtype=torch.bfloat16, device=device)
    bcr = torch.tensor([3, 7, 11, num_slots - 1], dtype=torch.int32, device=device)
    offsets = torch.tensor([128, 256, 320, 0], dtype=torch.int32, device=device)
    conv_out = hpu_causal_conv1d_fn(
        x=x_tok.transpose(0, 1),
        weight=conv_w,
        bias=conv_b,
        conv_states=conv_pool,
        query_start_loc=qsl,
        cache_indices=torch.tensor([11], dtype=torch.int32, device=device),
        has_initial_state=torch.tensor([False], dtype=torch.bool, device=device),
        activation="silu",
        blocks_caching_range=bcr,
        seqlens_offsets_for_blocks=offsets,
    ).transpose(0, 1)

    # Split reference for 128 and 256 tokens.
    for prefix_len, anchor_blk in [(128, 3), (256, 7), (320, 11)]:
        ref_pool = torch.zeros_like(conv_pool)
        hpu_causal_conv1d_fn(
            x=x_tok[:prefix_len].transpose(0, 1),
            weight=conv_w,
            bias=conv_b,
            conv_states=ref_pool,
            query_start_loc=torch.tensor([0, prefix_len], dtype=torch.int32, device=device),
            cache_indices=torch.tensor([anchor_blk], dtype=torch.int32, device=device),
            has_initial_state=torch.tensor([False], dtype=torch.bool, device=device),
            activation="silu",
        )
        torch.testing.assert_close(
            conv_pool[anchor_blk, -state_len:, :].float(),
            ref_pool[anchor_blk, -state_len:, :].float(),
            atol=1e-3,
            rtol=1e-3,
        )

    # Also verify SSM anchor writeback via hpu_chunk_gated_delta_rule(return_chunk_states=True).
    q_all = torch.randn(1, L, H_k, K, dtype=torch.bfloat16, device=device) * 0.2
    k_all = torch.randn(1, L, H_k, K, dtype=torch.bfloat16, device=device) * 0.2
    v_all = torch.randn(1, L, H_v, V, dtype=torch.bfloat16, device=device) * 0.2
    g_all = -torch.rand(1, L, H_v, dtype=torch.float32, device=device) * 0.5
    beta_all = torch.sigmoid(torch.randn(1, L, H_v, dtype=torch.bfloat16, device=device))

    out_full, final_full, chunk_states = hpu_chunk_gated_delta_rule(
        q=q_all,
        k=k_all,
        v=v_all,
        g=g_all,
        beta=beta_all,
        initial_state=None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        chunk_size=chunk_size,
        prefill_num_seqs=1,
        prefill_seq_len=L,
        return_chunk_states=True,
    )
    ssm_pool = torch.zeros(num_slots, H_v, V, K, dtype=torch.float32, device=device)
    _save_ssm_anchor_states(out_full, chunk_states, ssm_pool, bcr, offsets, chunk_size)
    _save_ssm_state(out_full, final_full, ssm_pool, torch.tensor([11], dtype=torch.int32, device=device))

    for prefix_len, anchor_blk in [(128, 3), (256, 7), (320, 11)]:
        _, ref_state = hpu_chunk_gated_delta_rule(
            q=q_all[:, :prefix_len],
            k=k_all[:, :prefix_len],
            v=v_all[:, :prefix_len],
            g=g_all[:, :prefix_len],
            beta=beta_all[:, :prefix_len],
            initial_state=None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            chunk_size=chunk_size,
            prefill_num_seqs=1,
            prefill_seq_len=prefix_len,
        )
        expected = hpu_gdn_tpc.from_vk(ref_state[0]) if hpu_gdn_tpc.STATE_KV else ref_state[0]
        torch.testing.assert_close(ssm_pool[anchor_blk].float(), expected.float(), atol=5e-3, rtol=5e-3)


def test_ple_conv_rewind_and_anchor_parity():
    """PLE conv/ngram history rewind matches multi-row replay_stride across all acceptance counts."""
    torch.manual_seed(123)
    device = torch.device("hpu") if _has_hpu() else torch.device("cpu")
    k = 2
    T = 1 + k
    B = 2

    # Reference PLE with multi-row _replay_stride=T vs rewind PLE with single slot per request.
    ple_ref = _make_ple_layer(device, num_slots=16)
    ple_ref._replay_stride = T
    ple_rw = _make_ple_layer(device, num_slots=16)
    ple_rw.load_state_dict(ple_ref.state_dict(), strict=False)
    ple_rw.resize_state_cache(16, max_spec_k=k, use_conv_rewind=True, prefix_caching=True)

    # Seed identical initial committed state in block 2 (ref rows: 2*T + (T-1) = 8; rw slot 2).
    init_conv = torch.randn(B, ple_ref.conv_state.shape[1], ple_ref.conv_state_len, dtype=torch.bfloat16, device=device)
    init_ng = torch.randint(1, 200, (B, ple_ref.ngram_context_len), dtype=torch.int64, device=device)
    ref_bases = [2, 3]
    rw_slots = [5, 11]
    for i in range(B):
        ple_ref.conv_state[ref_bases[i] * T + (T - 1)].copy_(init_conv[i])
        ple_ref.ngram_history[ref_bases[i] * T + (T - 1)].copy_(init_ng[i])
        ple_rw.conv_state[rw_slots[i], :, -ple_rw.conv_state_len:].copy_(init_conv[i])
        ple_rw.ngram_history[rw_slots[i], -ple_rw.ngram_context_len:].copy_(init_ng[i])

    # Run 4 consecutive spec verify steps with varying accepted counts (including 1, 2, 3).
    prev_acc = [T, T]
    for step_acc in ([1, 3], [2, 1], [3, 2], [2, 3]):
        h_in = torch.randn(B * T, ple_ref.hc_hidden_size, dtype=torch.bfloat16, device=device) * 0.2
        toks = torch.randint(1, 200, (B * T,), dtype=torch.int64, device=device)
        acc_t = torch.tensor(prev_acc, dtype=torch.int32, device=device)

        ref_load = torch.tensor([ref_bases[i] * T + (prev_acc[i] - 1) for i in range(B)],
                                dtype=torch.int32, device=device)
        ref_store = torch.tensor([[ref_bases[i] * T + t for t in range(T)] for i in range(B)],
                                 dtype=torch.int32, device=device)
        rw_load = torch.tensor(rw_slots, dtype=torch.int32, device=device)
        rw_store = rw_load.unsqueeze(1).expand(B, T)

        out_ref = ple_ref._ple_decode_step(h_in, toks, ref_load, ref_store)
        out_rw = ple_rw._ple_decode_step(h_in, toks, rw_load, rw_store, num_accepted=acc_t)
        if isinstance(out_ref, tuple):
            for r_t, w_t in zip(out_ref, out_rw):
                torch.testing.assert_close(w_t.float(), r_t.float(), atol=1e-2, rtol=1e-2)
        else:
            torch.testing.assert_close(out_rw.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
        prev_acc = list(step_acc)

    # Verify PLE periodic prefill anchor writeback matches exact split prefill at offsets 128, 256.
    L = 320
    ple_pf = _make_ple_layer(device, num_slots=16)
    ple_pf.resize_state_cache(16, max_spec_k=k, use_conv_rewind=True, prefix_caching=True)
    x_pf = torch.randn(L, ple_pf.hc_hidden_size, dtype=torch.bfloat16, device=device) * 0.25
    tok_pf = torch.randint(1, 200, (L,), dtype=torch.int64, device=device)
    md_pf = SimpleNamespace(
        is_prompt=True,
        qlen=L,
        has_init0=False,
        state_indices=torch.tensor([11], dtype=torch.int32, device=device),
        store_indices=torch.tensor([11], dtype=torch.int32, device=device),
        blocks_caching_range=torch.tensor([3, 7, 11, 15], dtype=torch.int32, device=device),
        seqlens_offsets_for_blocks=torch.tensor([128, 256, 320, 0], dtype=torch.int32, device=device),
    )
    ple_pf._prefill_writeback(x_pf, md_pf, torch.tensor([11], dtype=torch.int64, device=device), tok_pf)
    for prefix_len, anchor_blk in [(128, 3), (256, 7), (320, 11)]:
        ple_sub = _make_ple_layer(device, num_slots=16)
        ple_sub.load_state_dict(ple_pf.state_dict(), strict=False)
        ple_sub.resize_state_cache(16, max_spec_k=k, use_conv_rewind=True, prefix_caching=True)
        md_sub = SimpleNamespace(
            is_prompt=True,
            qlen=prefix_len,
            has_init0=False,
            state_indices=torch.tensor([anchor_blk], dtype=torch.int32, device=device),
            store_indices=torch.tensor([anchor_blk], dtype=torch.int32, device=device),
            blocks_caching_range=None,
            seqlens_offsets_for_blocks=None,
        )
        ple_sub._prefill_writeback(
            x_pf[:prefix_len],
            md_sub,
            torch.tensor([anchor_blk], dtype=torch.int64, device=device),
            tok_pf[:prefix_len],
        )
        torch.testing.assert_close(
            ple_pf.conv_state[anchor_blk, :, -ple_pf.conv_state_len:].float(),
            ple_sub.conv_state[anchor_blk, :, -ple_sub.conv_state_len:].float(),
            atol=1e-4,
            rtol=1e-4,
        )
        assert torch.equal(
            ple_pf.ngram_history[anchor_blk, -ple_pf.ngram_context_len:],
            ple_sub.ngram_history[anchor_blk, -ple_sub.ngram_context_len:],
        )

    # Verify copy_boundary_state (both cross-block and in-place src == dst) matches exact ref row at bias.
    biases = torch.tensor([0, 1], dtype=torch.int32, device=device)
    dst_slots = torch.tensor([7, 11], dtype=torch.int64, device=device)  # req 0 cross-block, req 1 in-place!
    src_slots = torch.tensor(rw_slots, dtype=torch.int64, device=device)
    ple_rw.copy_boundary_state(src_slots, dst_slots, biases)
    for i in range(B):
        b = int(biases[i].item())
        d = int(dst_slots[i].item())
        ref_row = ref_bases[i] * T + b
        torch.testing.assert_close(
            ple_rw.conv_state[d, :, -ple_rw.conv_state_len:].float(),
            ple_ref.conv_state[ref_row].float(),
            atol=1e-4,
            rtol=1e-4,
        )
        assert torch.equal(
            ple_rw.ngram_history[d, -ple_rw.ngram_context_len:],
            ple_ref.ngram_history[ref_row],
        )


@pytest.mark.skipif(not _has_hpu(), reason="Requires live Gaudi2 HPU")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdn_verify_replay_decoupled_slots_hpu(state_dtype):
    """Live HPU: decoupled [2, B] (pool_slot, replay_slot) matches compact 1D [B] ReplaySSM."""
    if not hpu_gdn_tpc.has_gdn_verify_replay():
        pytest.skip("gdn_verify_replay TPC op unavailable")

    torch.manual_seed(7)
    device = torch.device("hpu")
    B, T, HK, HV, K, V = 3, 3, 16, 32, 128, 128
    scale = float(K**-0.5)

    # Compact reference: 1D slots [1, 2, -1] (last row is pad).
    pool_ref = torch.zeros(6, HV, K, V, dtype=state_dtype, device=device)
    rbuf_ref = torch.zeros(6, HV, T, 320, dtype=torch.float32, device=device)
    # Decoupled prefix-cache mode: large pool (32 blocks) vs tiny replay_buf (6 rows)!
    pool_dec = torch.zeros(32, HV, K, V, dtype=state_dtype, device=device)
    rbuf_dec = torch.zeros(6, HV, T, 320, dtype=torch.float32, device=device)

    init_s = torch.randn(2, HV, K, V, dtype=state_dtype, device=device) * 0.1
    pool_ref[1] = init_s[0]
    pool_ref[2] = init_s[1]
    pool_dec[17] = init_s[0]
    pool_dec[29] = init_s[1]

    slots_ref = torch.tensor([1, 2, -1], dtype=torch.int32, device=device)
    pool_slots = torch.tensor([17, 29, 31], dtype=torch.int32, device=device)
    rslots = torch.tensor([1, 2, -1], dtype=torch.int32, device=device)

    for step_idx, rep_n_list in enumerate([[0, 0, 0], [2, 3, 0], [1, 2, 0]]):
        q = torch.nn.functional.normalize(torch.randn(B, T, HK, K, device=device), dim=-1)
        k = torch.nn.functional.normalize(torch.randn(B, T, HK, K, device=device), dim=-1)
        v = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=device) * 0.3
        g = -torch.rand(B, T, HV, dtype=torch.float32, device=device) * 0.4
        beta = torch.sigmoid(torch.randn(B, T, HV, dtype=torch.bfloat16, device=device))
        rep_n = torch.tensor(rep_n_list, dtype=torch.int32, device=device)

        out_ref = hpu_gdn_tpc.gdn_tpc_verify_replay(
            q, k, v, g, beta, pool_ref, slots_ref, rep_n, rbuf_ref, scale
        )
        out_dec = hpu_gdn_tpc.gdn_tpc_verify_replay(
            q, k, v, g, beta, pool_dec, pool_slots, rep_n, rbuf_dec, scale, replay_slots=rslots
        )
        torch.testing.assert_close(out_dec[:2].float(), out_ref[:2].float(), atol=1e-4, rtol=1e-4)

    # Now test gdn_replay_commit with decoupled [2, 2] slots (copying to anchor blocks 5 and 9).
    # Use base-tensor index_copy_ (matching runner _copy_tensor_rows_inplace) for eager pipeline ordering.
    pool_dec.index_copy_(
        0,
        torch.tensor([5, 9], dtype=torch.long, device=device),
        pool_dec.index_select(0, torch.tensor([17, 29], dtype=torch.long, device=device)),
    )
    commit_slots_2d = torch.tensor([[5, 9], [1, 2]], dtype=torch.int32, device=device).contiguous()
    commit_n = torch.tensor([2, 1], dtype=torch.int32, device=device).contiguous()
    torch.ops.custom_op.gdn_replay_commit(pool_dec, commit_slots_2d, commit_n, rbuf_dec)

    torch.ops.custom_op.gdn_replay_commit(
        pool_ref, torch.tensor([1, 2], dtype=torch.int32, device=device), commit_n, rbuf_ref
    )
    torch.testing.assert_close(pool_dec[5].float(), pool_ref[1].float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(pool_dec[9].float(), pool_ref[2].float(), atol=1e-4, rtol=1e-4)


def test_runner_cow_copies_and_boundary_commit():
    """_execute_kv_cache_block_copies copies FullAttn(virtual split) + QSA indexer + GDN + PLE."""
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    device = torch.device("hpu") if _has_hpu() else torch.device("cpu")
    bpk = 4  # 512 / 128
    num_sched_blocks = 8

    # Build lightweight dummy runner with FullAttn (bpk=4) + QSA indexer + GDN + PLE.
    kc = torch.zeros(num_sched_blocks * bpk + 1, 128, 2, 16, dtype=torch.bfloat16, device=device)
    vc = torch.zeros_like(kc)
    comp = torch.zeros(num_sched_blocks * bpk + 1, 32, 8, dtype=torch.bfloat16, device=device)
    ring = torch.zeros(num_sched_blocks * bpk + 1, 8, 8, dtype=torch.bfloat16, device=device)
    gdn_conv = torch.zeros(num_sched_blocks + 1, 5, 16, dtype=torch.bfloat16, device=device)
    gdn_ssm = torch.zeros(num_sched_blocks + 1, 4, 8, 8, dtype=torch.float32, device=device)
    ple = _make_ple_layer(device, num_slots=num_sched_blocks + 1)
    ple.resize_state_cache(num_sched_blocks + 1, max_spec_k=2, use_conv_rewind=True, prefix_caching=True)

    # Populate source scheduler block 2 (kernel blocks 8..11).
    kc[8:12].fill_(3.5)
    vc[8:12].fill_(-2.0)
    comp[8:12].fill_(1.25)
    ring[8:12].fill_(4.0)
    gdn_conv[2].fill_(2.5)
    gdn_ssm[2].fill_(7.25)
    ple.conv_state[2].fill_(1.75)
    ple.ngram_history[2].fill_(42)

    qsa_layer = SimpleNamespace(kv_cache=(kc, vc, None, None), indexer=SimpleNamespace(compressed_cache=comp, raw_key_ring=ring))
    gdn_layer = SimpleNamespace(kv_cache=(gdn_conv, gdn_ssm))
    attn_spec = FullAttentionSpec(block_size=512, num_kv_heads=2, head_size=16, dtype=torch.bfloat16)
    mamba_spec = MambaSpec(shapes=((5, 16), (4, 8, 8)), dtypes=(torch.bfloat16, torch.float32), block_size=512)

    runner = object.__new__(HPUModelRunner)
    runner.device = device
    runner._kernel_block_size_by_gid = {0: 128, 1: 512}
    runner._qwen4_ple_layers = [ple]
    runner._qwen4_ple_mamba_group_idx = 1
    runner.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=attn_spec, layer_names=["qsa_0"]),
            SimpleNamespace(kv_cache_spec=mamba_spec, layer_names=["gdn_0"]),
        ]
    )
    runner.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"qsa_0": qsa_layer, "gdn_0": gdn_layer})
    )

    sched_out = SimpleNamespace(kv_cache_block_copies=[(2, 5)])
    runner._execute_kv_cache_block_copies(sched_out)

    # Verify scheduler block 5 (kernel blocks 20..23) received exact CoW copies across all 4 caches!
    torch.testing.assert_close(kc[20:24], kc[8:12])
    torch.testing.assert_close(vc[20:24], vc[8:12])
    torch.testing.assert_close(comp[20:24], comp[8:12])
    torch.testing.assert_close(ring[20:24], ring[8:12])
    torch.testing.assert_close(gdn_conv[5], gdn_conv[2])
    torch.testing.assert_close(gdn_ssm[5], gdn_ssm[2])
    torch.testing.assert_close(ple.conv_state[5], ple.conv_state[2])
    assert torch.equal(ple.ngram_history[5], ple.ngram_history[2])


@pytest.mark.skipif(not _has_hpu(), reason="Requires live Gaudi2 HPU")
def test_runner_prefix_gdn_boundary_commit_hpu():
    """Live HPU: _commit_prefix_gdn_boundary_states commits exact GDN+PLE anchor for both straddle & exact boundary."""
    if not hpu_gdn_tpc.has_gdn_verify_replay():
        pytest.skip("gdn_verify_replay TPC op unavailable")
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    torch.manual_seed(99)
    device = torch.device("hpu")
    B, T, HK, HV, K, V = 2, 3, 16, 32, 128, 128
    mamba_bs = 128
    scale = float(K**-0.5)
    num_blocks = 12

    # Req 0: ctx=126, work_col=1 (block 5), dest_col=0 (block 3), n_valid=3 -> straddle (n_boundary=2, bias=1, dest!=work).
    # Req 1: ctx=125, work_col=0 (block 7), dest_col=0 (block 7), n_valid=3 -> exact boundary (n_boundary=3, bias=2, dest==work).
    ssm = torch.zeros(num_blocks + 1, HV, K, V, dtype=torch.float32, device=device)
    conv = torch.zeros(num_blocks + 1, 5, 16, dtype=torch.bfloat16, device=device)
    rbuf = torch.zeros(6, HV, T, 320, dtype=torch.float32, device=device)
    init0 = torch.randn(HV, K, V, dtype=torch.float32, device=device) * 0.1
    init1 = torch.randn(HV, K, V, dtype=torch.float32, device=device) * 0.1
    ssm[5].copy_(init0)
    ssm[7].copy_(init1)
    for off in range(5):
        conv[5, off].fill_(float(10 + off))
        conv[7, off].fill_(float(20 + off))

    # Populate replay_buf via gdn_tpc_verify_replay on work blocks [5, 7], rslots [1, 2].
    q = torch.nn.functional.normalize(torch.randn(B, T, HK, K, device=device), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, T, HK, K, device=device), dim=-1)
    v = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=device) * 0.25
    g = -torch.rand(B, T, HV, dtype=torch.float32, device=device) * 0.3
    beta = torch.sigmoid(torch.randn(B, T, HV, dtype=torch.bfloat16, device=device))

    pool_slots = torch.tensor([5, 7], dtype=torch.int32, device=device)
    rslots = torch.tensor([1, 2], dtype=torch.int32, device=device)
    hpu_gdn_tpc.gdn_tpc_verify_replay(
        q, k, v, g, beta, ssm, pool_slots, torch.zeros(2, dtype=torch.int32, device=device),
        rbuf, scale, replay_slots=rslots,
    )

    # Reference states after committing n_boundary=[2, 3] tokens.
    ref_ssm = ssm.clone()
    torch.ops.custom_op.gdn_replay_commit(
        ref_ssm, torch.tensor([[5, 7], [1, 2]], dtype=torch.int32, device=device).contiguous(),
        torch.tensor([2, 3], dtype=torch.int32, device=device).contiguous(), rbuf,
    )

    ple = _make_ple_layer(device, num_slots=num_blocks + 1)
    ple.resize_state_cache(num_blocks + 1, max_spec_k=2, use_conv_rewind=True, prefix_caching=True)
    for off in range(ple.conv_state.shape[-1]):
        ple.conv_state[5, :, off].fill_(float(30 + off))
        ple.conv_state[7, :, off].fill_(float(40 + off))
    ple.ngram_history[5] = torch.tensor([101, 102, 103, 104], dtype=torch.int64, device=device)
    ple.ngram_history[7] = torch.tensor([201, 202, 203, 204], dtype=torch.int64, device=device)

    gdn_layer = SimpleNamespace(kv_cache=(conv, ssm), _gdn_replay_buf=rbuf, head_k_dim=K, conv_kernel_size=4)
    mamba_spec = MambaSpec(
        shapes=((5, 16), (HV, K, V)), dtypes=(torch.bfloat16, torch.float32), block_size=mamba_bs,
        mamba_type="linear_attention",
    )
    tbl = np.array([[3, 5], [7, 0]], dtype=np.int32)

    runner = object.__new__(HPUModelRunner)
    runner.device = device
    runner._prefix_gdn_replay_enabled = True
    runner._MAMBA_PAD_BLOCK_ID = num_blocks
    runner.block_size = mamba_bs
    runner.cache_config = SimpleNamespace(mamba_block_size=mamba_bs)
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=2)
    runner._prefix_gdn_state_col = {"r0": 1, "r1": 0}
    runner._gdn_req_to_replay_slot = {"r0": 1, "r1": 2}
    runner._gdn_num_accepted = {"r0": 3, "r1": 3}
    runner._qwen4_ple_layers = [ple]
    runner._qwen4_ple_mamba_group_idx = 0
    runner.input_batch = SimpleNamespace(
        req_ids=["r0", "r1"],
        num_computed_tokens_cpu=np.array([126, 125], dtype=np.int32),
        block_table=[SimpleNamespace(get_numpy_array=lambda: tbl)],
    )
    runner.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=mamba_spec, layer_names=["gdn_0"])]
    )
    runner.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"gdn_0": gdn_layer})
    )

    in_place = runner._commit_prefix_gdn_boundary_states(None, 2, [3, 3], is_async=False)
    assert in_place == {"r1"}
    assert runner._gdn_num_accepted["r0"] == 3  # r0 work_block untouched; next step replays 3!
    assert runner._gdn_num_accepted["r1"] == 0  # r1 committed in-place; next step replays 0!
    # r0: anchor block 3 has exact committed state at 128, while work block 5 stays untouched at 126!
    torch.testing.assert_close(ssm[3], ref_ssm[5], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ssm[5], init0, atol=1e-4, rtol=1e-4)
    # r0 conv_state[3, -3:] = conv[5, 1:4] (values 11, 12, 13)
    torch.testing.assert_close(conv[3, -3:, 0].float(), torch.tensor([11.0, 12.0, 13.0], device=device))
    # r0 PLE ngram_history[3, -2:] = [102, 103] (bias=1)
    assert torch.equal(ple.ngram_history[3, -2:], torch.tensor([102, 103], dtype=torch.int64, device=device))
    # r1: block 7 committed in-place to 128!
    torch.testing.assert_close(ssm[7], ref_ssm[7], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(conv[7, -3:, 0].float(), torch.tensor([22.0, 23.0, 24.0], device=device))
    assert torch.equal(ple.ngram_history[7, -2:], torch.tensor([203, 204], dtype=torch.int64, device=device))


def test_get_kv_cache_spec_gdn_prefill_checkpoint():
    """get_kv_cache_spec sets prefill checkpoint fields and zeroes speculative blocks for GDN ReplaySSM."""
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    class _DummyGDN(MambaBase):
        @property
        def mamba_type(self) -> str:
            return "gdn_attention"

        def get_state_shape(self):
            return ((5, 16), (4, 8, 8))

        def get_state_dtype(self):
            return (torch.bfloat16, torch.float32)

        def get_kv_cache_spec(self, vllm_config):
            return MambaSpec(
                shapes=((5, 16), (4, 8, 8)),
                dtypes=(torch.bfloat16, torch.float32),
                block_size=2176,
                mamba_type="gdn_attention",
                mamba_cache_mode="align",
                num_speculative_blocks=2,
            )

    runner = object.__new__(HPUModelRunner)
    runner._gdn_replay_enabled = True
    runner.use_prefix_caching = True
    runner.mamba_chunk_size = 128
    runner.kv_cache_dtype = torch.bfloat16
    runner.shared_kv_cache_layers = {}
    runner._draft_kv_cache_views = {}
    runner.drafter = None
    runner.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"gdn_0": _DummyGDN()}),
        cache_config=SimpleNamespace(block_size=128, cache_dtype="auto"),
    )

    specs = runner.get_kv_cache_spec()
    gdn_spec = specs["gdn_0"]
    assert isinstance(gdn_spec, MambaSpec)
    assert gdn_spec.num_speculative_blocks == 0
    assert gdn_spec.num_prefill_checkpoint_blocks == 1
    assert gdn_spec.prefill_checkpoint_alignment == 128


def test_resolve_prefix_gdn_steady_state_and_rollover():
    """_resolve_prefix_gdn_steady_state stays on fast path intra-block and falls back on rollover/commit."""
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    runner = object.__new__(HPUModelRunner)
    runner.warmup_mode = False
    runner.block_size = 128
    runner.cache_config = SimpleNamespace(mamba_block_size=2176)
    runner._prefix_gdn_committed_reqs = set()
    runner._prefix_gdn_group_ids = [0, 1]
    runner._prefix_gdn_state_col = {"r0": 1, "r1": 0}
    runner._gdn_req_to_replay_slot = {"r0": 2, "r1": 1}
    runner._gdn_max_reqs = 4
    tbl0 = np.array([[10, 20, 30], [11, 21, 31]], dtype=np.int32)
    tbl1 = np.array([[40, 50, 60], [41, 51, 61]], dtype=np.int32)
    runner.input_batch = SimpleNamespace(
        block_table=[
            SimpleNamespace(get_numpy_array=lambda: tbl0),
            SimpleNamespace(get_numpy_array=lambda: tbl1),
        ]
    )

    # Steady intra-block decode: r0 at ctx=2500 (+3 -> col 1), r1 at ctx=500 (+3 -> col 0).
    res = runner._resolve_prefix_gdn_steady_state(
        2, ["r0", "r1"], np.array([2500, 500], dtype=np.int32), [3, 3]
    )
    assert res == ([1, 0], [2, 1], (20, 50, 11, 41))

    # Block rollover: r1 crosses 2176 boundary (ctx=2175, +3 -> col 1 != prev_col 0) -> None!
    assert runner._resolve_prefix_gdn_steady_state(
        2, ["r0", "r1"], np.array([2500, 2175], dtype=np.int32), [3, 3]
    ) is None

    # Pending in-place commit -> None!
    runner._prefix_gdn_committed_reqs.add("r0")
    assert runner._resolve_prefix_gdn_steady_state(
        2, ["r0", "r1"], np.array([2500, 500], dtype=np.int32), [3, 3]
    ) is None


def test_hpu_scheduler_qwen4_mamba_block_aligned_split():
    """HPUScheduler aligns Qwen4 multi-chunk prefills to mamba_block_size while keeping single-pass checkpoints."""
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm_gaudi.v1.core.sched.hpu_scheduler import HPUScheduler

    sched = object.__new__(HPUScheduler)
    sched.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        model_config=SimpleNamespace(
            is_hybrid=True,
            hf_config=SimpleNamespace(model_type="qwen4_moe", architectures=["Qwen4MoeForConditionalGeneration"]),
            hf_text_config=SimpleNamespace(model_type="qwen4_moe"),
            get_num_layers_by_block_type=lambda _pc, bt: 30 if bt == "linear_attention" else 0,
        ),
        parallel_config=SimpleNamespace(),
        kv_transfer_config=None,
    )
    sched.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=MambaSpec(
                    shapes=((5, 16), (4, 8, 8)),
                    dtypes=(torch.bfloat16, torch.float32),
                    block_size=2176,
                    mamba_type="linear_attention",
                    mamba_cache_mode="align",
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=128,
                )
            )
        ]
    )
    sched.mamba_has_prefill_checkpoint_blocks = True
    sched.mamba_prefill_checkpoint_alignment = 128
    sched.hash_block_size = 2176
    sched.use_eagle_block_drop = False
    sched.num_hash_lookahead_tokens = 0

    assert sched._align_to_mamba_block is True

    def run_chunks(prompt_len: int, start: int = 0, max_bt: int = 8192) -> list[tuple[int, int]]:
        chunks = []
        pos = start
        while pos < prompt_len:
            req = SimpleNamespace(num_computed_tokens=pos, num_prompt_tokens=prompt_len, num_tokens=prompt_len)
            step = sched._mamba_block_aligned_split(req, min(max_bt, prompt_len - pos))
            assert step > 0
            chunks.append((pos, pos + step))
            pos += step
        return chunks

    # Single-chunk 6.9K stays single-pass (exports internal checkpoint at 6528).
    assert run_chunks(6946) == [(0, 6946)]
    # Multi-chunk 10K aligns chunk 1 to 6528, then exports 8704 in final chunk.
    assert run_chunks(9885) == [(0, 6528), (6528, 9885)]
    # Multi-chunk 15K aligns chunks to 6528, 13056, then tail 14841.
    assert run_chunks(14841) == [(0, 6528), (6528, 13056), (13056, 14841)]
    # Multi-chunk 28K resuming from 6528 aligns chunks to 13056, 19584, 26112, then tail 27844.
    assert run_chunks(27844, start=6528) == [(6528, 13056), (13056, 19584), (19584, 26112), (26112, 27844)]


def test_platform_compact_gdn_disabled_under_prefix_caching(monkeypatch):
    """HpuPlatform._compact_gdn_active must stay False when enable_prefix_caching=True even if VLLM_COMPACT_GDN=1."""
    from vllm_gaudi.platform import HpuPlatform

    monkeypatch.setenv("VLLM_COMPACT_GDN", "1")
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_moe"),
            get_num_layers_by_block_type=lambda _pc, bt: 30 if bt == "linear_attention" else 0,
        ),
        parallel_config=SimpleNamespace(),
        kv_transfer_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=True),
    )
    assert HpuPlatform._has_gdn_layers(cfg) is True
    assert HpuPlatform._compact_gdn_active(cfg) is False


def test_ple_short_prefill_writeback_and_null_block_fresh():
    """Short prefill (< conv_state_len) zero-pads leading conv slots and null block 0 resets ngram history."""
    device = torch.device("hpu") if _has_hpu() else torch.device("cpu")
    ple = _make_ple_layer(device, num_slots=8)
    ple.resize_state_cache(8, max_spec_k=2, use_conv_rewind=True, prefix_caching=True)

    # Seed garbage in block 0 (null block) and verify fresh prefill with end_offset=1 < win zero-pads leading slots.
    ple.conv_state[0].fill_(9.0)
    ple.ngram_history[0].fill_(777)
    conv_in = torch.full((4, ple.hc_hidden_size), 3.0, dtype=torch.bfloat16, device=device)
    flat_ids = torch.tensor([11, 22, 33, 44], dtype=torch.int64, device=device)
    old_conv = ple.conv_state[0, :, -ple.conv_state_len:]
    old_ng = ple.ngram_history[0, -ple.ngram_context_len:]
    write_slot = torch.tensor([2], dtype=torch.int64, device=device)

    ple._write_prefill_state_at_offset(conv_in, flat_ids, old_conv, old_ng, False, 1, write_slot)
    tail = ple.conv_state[2, :, -ple.conv_state_len:]
    assert torch.all(tail[:, :-1] == 0), "Leading unfilled conv state columns must be zero"
    assert torch.allclose(tail[:, -1].float(), torch.full((ple.hc_hidden_size,), 3.0, device=device))
    assert int(ple.ngram_history[2, -1].item()) == 11
    assert int(ple.ngram_history[2, -2].item()) == ple.eos_token_id




