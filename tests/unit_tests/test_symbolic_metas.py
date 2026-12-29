# SPDX-License-Identifier: Apache-2.0
"""Verify native habana_frameworks fp8_gemm_v2 symbolic meta keeps batch dims symbolic."""
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv


@pytest.mark.parametrize("sa, ta, sb, tb", [
    ((12, 256), False, (256, 64), False),
    ((12, 256), False, (64, 256), True),
    ((256, 12), True, (256, 64), False),
    ((4, 12, 128), False, (4, 128, 64), False),
    ((4, 12, 128), False, (128, 64), False),
    ((2, 4, 12, 128), False, (4, 64, 128), True),
])
def test_fp8_gemm_v2_meta_matches_matmul(sa, ta, sb, tb):
    if not hasattr(torch.ops.hpu, "fp8_gemm_v2"):
        pytest.skip("habana_frameworks without fp8_gemm_v2")
    a_ref, b_ref = torch.empty(sa, device="meta"), torch.empty(sb, device="meta")
    ref = torch.matmul(a_ref.transpose(-1, -2) if ta else a_ref, b_ref.transpose(-1, -2) if tb else b_ref).shape
    with FakeTensorMode():
        out = torch.ops.hpu.fp8_gemm_v2(
            A=torch.empty(sa, dtype=torch.float8_e4m3fn),
            trans_A=ta,
            B=torch.empty(sb, dtype=torch.float8_e4m3fn),
            trans_B=tb,
            D=None,
            out_dtype=torch.bfloat16,
        )
    assert list(out.shape) == list(ref)


def test_fp8_gemm_v2_meta_keeps_batch_symbolic():
    if not hasattr(torch.ops.hpu, "fp8_gemm_v2"):
        pytest.skip("habana_frameworks without fp8_gemm_v2")
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        bs = shape_env.create_unbacked_symint()
        out = torch.ops.hpu.fp8_gemm_v2(A=torch.empty(bs, 256, dtype=torch.float8_e4m3fn), trans_A=False,
                                        B=torch.empty(64, 256, dtype=torch.float8_e4m3fn), trans_B=True, D=None,
                                        out_dtype=torch.bfloat16)
    assert isinstance(out.shape[0], torch.SymInt) and out.shape[1] == 64 and out.dtype == torch.bfloat16
    assert not shape_env.guards

