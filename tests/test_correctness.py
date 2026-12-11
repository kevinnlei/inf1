"""Comprehensive numerical parity, edge-case, Meta-op, and CUDA Graph test suite.

Run on GPU host:
    pytest -v tests/test_correctness.py
"""

from __future__ import annotations

import os
import pytest
import torch

from custom_infer.models.qwen35_35b_a3b.custom_a.ops import (
    fused_gdn_decode,
    fused_moe_combine,
    fused_moe_combine_rmsnorm,
    fused_rmsnorm_gated,
    is_cuda_ext_available,
    pack_gptq_int4,
    reference_gdn_decode,
    reference_moe_combine,
    reference_moe_combine_rmsnorm,
    reference_rmsnorm_gated,
    reference_w4a16_gemv,
    sm80_w4a16_gemv,
)

requires_cuda_ext = pytest.mark.skipif(
    not is_cuda_ext_available(),
    reason="Compiled CUDA extension custom_infer._C and CUDA GPU required",
)


def _tol(dtype: torch.dtype, *, relaxed: bool = False) -> tuple[float, float]:
    """Return (atol, rtol) appropriate for BF16/FP16 vs FP32 reference."""
    if dtype == torch.bfloat16:
        return (2.5e-2, 2e-2) if relaxed else (1.5e-2, 1.5e-2)
    return (1e-2, 1e-2) if relaxed else (5e-3, 5e-3)


# ===========================================================================
# 1. Fused Gated DeltaNet (GDN) Decode
# ===========================================================================


def _make_gdn_inputs(
    *,
    B: int = 4,
    T: int = 1,
    H: int = 16,
    HV: int = 32,
    K: int = 128,
    V: int = 128,
    num_slots: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    state_dtype: torch.dtype = torch.float32,
    device: str = "cuda",
    seed: int = 42,
):
    g = torch.Generator(device=device).manual_seed(seed)
    A_log = torch.randn(HV, device=device, dtype=torch.float32, generator=g) * 0.5 - 1.0
    dt_bias = torch.randn(HV, device=device, dtype=dtype, generator=g) * 0.5
    a = torch.randn((B, T, HV), device=device, dtype=dtype, generator=g) * 0.5
    b = torch.randn((B, T, HV), device=device, dtype=dtype, generator=g) * 0.5
    q = torch.randn((B, T, H, K), device=device, dtype=dtype, generator=g) * 0.5
    k = torch.randn((B, T, H, K), device=device, dtype=dtype, generator=g) * 0.5
    v = torch.randn((B, T, HV, V), device=device, dtype=dtype, generator=g) * 0.5
    h0 = torch.randn((num_slots, HV, V, K), device=device, dtype=state_dtype, generator=g) * 0.25
    return A_log, a, b, dt_bias, q, k, v, h0


@requires_cuda_ext
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("use_qk_l2norm", [True, False])
@pytest.mark.parametrize("inplace_final_state", [True, False])
def test_gdn_decode_qwen35_shapes(dtype, state_dtype, use_qk_l2norm, inplace_final_state):
    B, T = 4, 2
    A_log, a, b, dt_bias, q, k, v, h0 = _make_gdn_inputs(
        B=B, T=T, H=16, HV=32, K=128, V=128, num_slots=8, dtype=dtype, state_dtype=state_dtype
    )
    h0_ref = h0.clone()
    h0_cuda = h0.clone()

    ht_ref = None if inplace_final_state else torch.zeros((B * T, 32, 128, 128), dtype=state_dtype, device="cuda")
    ht_cuda = None if inplace_final_state else torch.zeros_like(ht_ref)

    out_ref = reference_gdn_decode(
        A_log, a, b, dt_bias, q, k, v, h0_ref, ht=ht_ref,
        inplace_final_state=inplace_final_state, use_qk_l2norm=use_qk_l2norm,
    )
    out_cuda = fused_gdn_decode(
        A_log, a, b, dt_bias, q, k, v, h0_cuda, ht=ht_cuda,
        inplace_final_state=inplace_final_state, use_qk_l2norm=use_qk_l2norm,
    )

    atol, rtol = _tol(dtype, relaxed=(state_dtype == torch.float16))
    torch.testing.assert_close(out_cuda, out_ref, atol=atol, rtol=rtol)

    state_atol, state_rtol = (5e-3, 5e-3) if state_dtype == torch.float16 else (1e-4, 1e-4)
    if inplace_final_state:
        torch.testing.assert_close(h0_cuda, h0_ref, atol=state_atol, rtol=state_rtol)
    else:
        torch.testing.assert_close(ht_cuda, ht_ref, atol=state_atol, rtol=state_rtol)
        torch.testing.assert_close(h0_cuda, h0, atol=0.0, rtol=0.0)


@requires_cuda_ext
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.float16])
def test_gdn_decode_varlen_null_block_and_mtp(idx_dtype, state_dtype):
    """Tests cu_seqlens (including zero-len seq), NULL_BLOCK_ID=0 padding, and MTP num_accepted_tokens."""
    # 5 sequences packed into B=1, T=8: lengths [1, 2, 0, 3, 2]
    # seq 1 has NULL_BLOCK_ID = 0 -> slot 0 MUST NOT be modified!
    cu_seqlens = torch.tensor([0, 1, 3, 3, 6, 8], dtype=idx_dtype, device="cuda")
    # 2D ssm_state_indices [N=5, S=3]
    ssm_state_indices = torch.tensor(
        [
            [2, 3, 4],     # seq 0 (len 1)
            [0, 0, 0],     # seq 1 (NULL_BLOCK_ID=0 padding!)
            [5, 6, 7],     # seq 2 (len 0 -> skipped)
            [8, 9, 10],    # seq 3 (len 3, MTP accepted=2 -> init from col 1 = slot 9)
            [11, 12, 0],   # seq 4 (len 2, MTP accepted=1 -> init from col 0 = slot 11)
        ],
        dtype=idx_dtype,
        device="cuda",
    )
    num_accepted_tokens = torch.tensor([1, 1, 1, 2, 1], dtype=idx_dtype, device="cuda")

    A_log, a, b, dt_bias, q, k, v, h0 = _make_gdn_inputs(
        B=1, T=8, H=16, HV=32, K=128, V=128, num_slots=16,
        dtype=torch.bfloat16, state_dtype=state_dtype, seed=101,
    )
    # Put a distinctive sentinel in slot 0 (NULL_BLOCK_ID) to verify it is never touched.
    h0[0].fill_(7.5)

    h0_ref = h0.clone()
    h0_cuda = h0.clone()

    out_ref = reference_gdn_decode(
        A_log, a, b, dt_bias, q, k, v, h0_ref,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        inplace_final_state=True,
        use_qk_l2norm=True,
    )
    out_cuda = fused_gdn_decode(
        A_log, a, b, dt_bias, q, k, v, h0_cuda,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        inplace_final_state=True,
        use_qk_l2norm=True,
    )

    # Sentinel slot 0 must be completely untouched.
    torch.testing.assert_close(h0_cuda[0], h0[0], atol=0.0, rtol=0.0)
    # Padding tokens (seq 1: tokens 1..2) must be cleanly zero (no NaNs/garbage).
    assert torch.all(out_cuda[0, 1:3] == 0)

    atol, rtol = _tol(torch.bfloat16, relaxed=(state_dtype == torch.float16))
    torch.testing.assert_close(out_cuda, out_ref, atol=atol, rtol=rtol)
    state_atol, state_rtol = (5e-3, 5e-3) if state_dtype == torch.float16 else (1e-4, 1e-4)
    torch.testing.assert_close(h0_cuda, h0_ref, atol=state_atol, rtol=state_rtol)


@requires_cuda_ext
def test_gdn_decode_non_contiguous_and_generic_k():
    """Tests non-contiguous inputs, softplus threshold linear branch, and generic K=64."""
    A_log, a, b, dt_bias, q, k, v, h0 = _make_gdn_inputs(
        B=2, T=3, H=8, HV=16, K=64, V=64, num_slots=4, dtype=torch.bfloat16, seed=7
    )
    # Trigger linear branch of softplus (x > threshold) on some heads.
    a[:, :, :4] = 25.0
    # Create non-contiguous views by transposing then slicing/re-transposing.
    q_nc = q.transpose(1, 2).contiguous().transpose(1, 2)
    k_nc = k.transpose(1, 2).contiguous().transpose(1, 2)
    v_nc = v.transpose(1, 2).contiguous().transpose(1, 2)
    a_nc = a.transpose(0, 1).contiguous().transpose(0, 1)
    b_nc = b.transpose(0, 1).contiguous().transpose(0, 1)
    assert not q_nc.is_contiguous() and not a_nc.is_contiguous()

    h0_ref = h0.clone()
    h0_cuda = h0.clone()

    out_ref = reference_gdn_decode(
        A_log, a_nc, b_nc, dt_bias, q_nc, k_nc, v_nc, h0_ref,
        beta_softplus=1.5, threshold=20.0, beta_scale=0.5,
    )
    out_cuda = fused_gdn_decode(
        A_log, a_nc, b_nc, dt_bias, q_nc, k_nc, v_nc, h0_cuda,
        beta_softplus=1.5, threshold=20.0, beta_scale=0.5,
    )
    torch.testing.assert_close(out_cuda, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(h0_cuda, h0_ref, atol=1e-4, rtol=1e-4)


@requires_cuda_ext
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.float16])
def test_gdn_decode_cuda_graph(state_dtype):
    """Verify zero host-device syncs via CUDA Graph capture + replay."""
    N = 4
    A_log, a, b, dt_bias, q, k, v, h0 = _make_gdn_inputs(
        B=1, T=N, H=16, HV=32, K=128, V=128, num_slots=16,
        dtype=torch.bfloat16, state_dtype=state_dtype, seed=55,
    )
    cu_seqlens = torch.arange(0, N + 1, dtype=torch.int32, device="cuda")
    indices = torch.tensor([1, 2, 0, 4], dtype=torch.int32, device="cuda")

    # Warmup on default stream
    h0_warm = h0.clone()
    _ = fused_gdn_decode(
        A_log, a, b, dt_bias, q, k, v, h0_warm,
        cu_seqlens=cu_seqlens, ssm_state_indices=indices,
    )
    torch.cuda.synchronize()

    # Capture graph
    h0_graph = h0.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = fused_gdn_decode(
            A_log, a, b, dt_bias, q, k, v, h0_graph,
            cu_seqlens=cu_seqlens, ssm_state_indices=indices,
        )

    # Reset state, mutate inputs in-place, replay graph
    h0_graph.copy_(h0)
    q.mul_(0.7)
    k.add_(0.1)
    v.mul_(1.2)
    h0_ref = h0.clone()
    out_ref = reference_gdn_decode(
        A_log, a, b, dt_bias, q, k, v, h0_ref,
        cu_seqlens=cu_seqlens, ssm_state_indices=indices,
    )

    g.replay()
    torch.cuda.synchronize()

    atol, rtol = _tol(torch.bfloat16, relaxed=(state_dtype == torch.float16))
    torch.testing.assert_close(out_graph, out_ref, atol=atol, rtol=rtol)
    state_atol = 5e-3 if state_dtype == torch.float16 else 1e-4
    torch.testing.assert_close(h0_graph, h0_ref, atol=state_atol, rtol=state_atol)


# ===========================================================================
# 2. Fused RMSNormGated (Half-Warp uint4 fast path for group_size=128)
# ===========================================================================


@requires_cuda_ext
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("weight_fp32", [False, True])
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("has_z", [True, False])
def test_rmsnorm_gated_qwen35_g128(dtype, weight_fp32, norm_before_gate, activation, has_z):
    # Both [tokens, HV, 128] with weight [128] AND [tokens, 4096] with weight [4096], group_size=128
    for shape, w_shape, gs in [
        ((5, 32, 128), (128,), 128),
        ((7, 4096), (4096,), 128),
        ((1, 1, 128), (128,), 128),  # odd total_groups = 1 (tests half-warp boundary!)
        ((3, 3, 128), (128,), 128),  # odd total_groups = 9
    ]:
        x = torch.randn(shape, device="cuda", dtype=dtype)
        z = torch.randn(shape, device="cuda", dtype=dtype) if has_z else None
        w = torch.randn(w_shape, device="cuda", dtype=(torch.float32 if weight_fp32 else dtype))

        ref = reference_rmsnorm_gated(
            x, z, w, eps=1e-6, group_size=gs, norm_before_gate=norm_before_gate, activation=activation
        )
        out = fused_rmsnorm_gated(
            x, z, w, eps=1e-6, group_size=gs, norm_before_gate=norm_before_gate, activation=activation
        )
        atol, rtol = _tol(dtype)
        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@requires_cuda_ext
@pytest.mark.parametrize("group_size", [64, 96, 256, 2048])
def test_rmsnorm_gated_generic_group_sizes(group_size):
    D = group_size * 2 if group_size < 1024 else group_size
    x = torch.randn((4, D), device="cuda", dtype=torch.bfloat16)
    z = torch.randn((4, D), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((D,), device="cuda", dtype=torch.bfloat16)

    ref = reference_rmsnorm_gated(x, z, w, eps=1e-6, group_size=group_size, norm_before_gate=True)
    out = fused_rmsnorm_gated(x, z, w, eps=1e-6, group_size=group_size, norm_before_gate=True)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@requires_cuda_ext
def test_rmsnorm_gated_cuda_graph():
    x = torch.randn((8, 32, 128), device="cuda", dtype=torch.bfloat16)
    z = torch.randn((8, 32, 128), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((128,), device="cuda", dtype=torch.bfloat16)

    _ = fused_rmsnorm_gated(x, z, w, eps=1e-6, group_size=128)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = fused_rmsnorm_gated(x, z, w, eps=1e-6, group_size=128)

    x.mul_(0.5)
    z.add_(0.25)
    g.replay()
    torch.cuda.synchronize()

    ref = reference_rmsnorm_gated(x, z, w, eps=1e-6, group_size=128)
    torch.testing.assert_close(out_graph, ref, atol=2e-2, rtol=2e-2)


# ===========================================================================
# 3. Fused MoE Combine (+ Residual + Gemma/Standard RMSNorm)
# ===========================================================================


@requires_cuda_ext
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("per_elem_gate", [False, True])
@pytest.mark.parametrize("M,H", [(1, 2048), (16, 2048), (5, 1536), (3, 2050)])
def test_moe_combine(dtype, has_residual, per_elem_gate, M, H):
    routed = torch.randn((M, H), device="cuda", dtype=dtype)
    shared = torch.randn((M, H), device="cuda", dtype=dtype)
    gate = torch.randn((M, H) if per_elem_gate else (M, 1), device="cuda", dtype=dtype)
    residual = torch.randn((M, H), device="cuda", dtype=dtype) if has_residual else None

    ref = reference_moe_combine(routed, shared, gate, residual)
    out = fused_moe_combine(routed, shared, gate, residual)
    atol, rtol = _tol(dtype)
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@requires_cuda_ext
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("gemma_style", [True, False])
@pytest.mark.parametrize("has_residual", [True, False])
@pytest.mark.parametrize("M,H", [(1, 2048), (16, 2048), (4, 1024)])
def test_moe_combine_rmsnorm(dtype, gemma_style, has_residual, M, H):
    routed = torch.randn((M, H), device="cuda", dtype=dtype)
    shared = torch.randn((M, H), device="cuda", dtype=dtype)
    gate = torch.randn((M, 1), device="cuda", dtype=torch.float32)
    residual = torch.randn((M, H), device="cuda", dtype=dtype) if has_residual else None
    norm_w = torch.randn((H,), device="cuda", dtype=dtype) * 0.2

    ref_normed, ref_res = reference_moe_combine_rmsnorm(
        routed, shared, gate, residual, norm_w, eps=1e-6, gemma_style=gemma_style
    )
    out_normed, out_res = fused_moe_combine_rmsnorm(
        routed, shared, gate, residual, norm_w, eps=1e-6, gemma_style=gemma_style
    )
    atol, rtol = _tol(dtype)
    torch.testing.assert_close(out_res, ref_res, atol=atol, rtol=rtol)
    torch.testing.assert_close(out_normed, ref_normed, atol=atol, rtol=rtol)


@requires_cuda_ext
def test_moe_combine_rmsnorm_cuda_graph():
    routed = torch.randn((8, 2048), device="cuda", dtype=torch.bfloat16)
    shared = torch.randn((8, 2048), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((8, 1), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn((8, 2048), device="cuda", dtype=torch.bfloat16)
    norm_w = torch.randn((2048,), device="cuda", dtype=torch.bfloat16) * 0.1

    _ = fused_moe_combine_rmsnorm(routed, shared, gate, residual, norm_w, eps=1e-6, gemma_style=True)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_normed, out_res = fused_moe_combine_rmsnorm(
            routed, shared, gate, residual, norm_w, eps=1e-6, gemma_style=True
        )

    routed.mul_(0.8)
    shared.add_(0.2)
    g.replay()
    torch.cuda.synchronize()

    ref_normed, ref_res = reference_moe_combine_rmsnorm(
        routed, shared, gate, residual, norm_w, eps=1e-6, gemma_style=True
    )
    torch.testing.assert_close(out_res, ref_res, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_normed, ref_normed, atol=2e-2, rtol=2e-2)


# ===========================================================================
# 4. SM80 Split-K W4A16 GPTQ-Int4 GEMV
# ===========================================================================


@requires_cuda_ext
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M", [1, 2, 4, 8, 12])
@pytest.mark.parametrize("K,N", [(2048, 2048), (2048, 512), (512, 2048)])
@pytest.mark.parametrize("zero_mode", ["autogptq_plus1", "direct_zero", "symmetric"])
def test_sm80_w4a16_gemv(dtype, M, K, N, zero_mode):
    torch.manual_seed(123)
    x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.2
    w_fp = torch.randn((K, N), device="cuda", dtype=torch.float32) * 0.5

    if zero_mode == "autogptq_plus1":
        symmetric, zero_offset = False, 1
    elif zero_mode == "direct_zero":
        symmetric, zero_offset = False, 0
    else:
        symmetric, zero_offset = True, 0

    qweight, scales, qzeros = pack_gptq_int4(
        w_fp, group_size=128, symmetric=symmetric, zero_offset=zero_offset, scale_dtype=dtype
    )
    ref = reference_w4a16_gemv(
        x, qweight, scales, qzeros=qzeros, group_size=128, zero_offset=zero_offset
    )
    out = sm80_w4a16_gemv(
        x, qweight, scales, qzeros=qzeros, group_size=128, zero_offset=zero_offset
    )
    atol, rtol = _tol(dtype, relaxed=True)
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@requires_cuda_ext
def test_sm80_w4a16_gemv_group64_and_cuda_graph():
    torch.manual_seed(77)
    x = torch.randn((4, 2048), device="cuda", dtype=torch.bfloat16) * 0.2
    w_fp = torch.randn((2048, 1024), device="cuda", dtype=torch.float32) * 0.5
    qweight, scales, qzeros = pack_gptq_int4(
        w_fp, group_size=64, symmetric=False, zero_offset=1, scale_dtype=torch.bfloat16
    )

    _ = sm80_w4a16_gemv(x, qweight, scales, qzeros=qzeros, group_size=64, zero_offset=1)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = sm80_w4a16_gemv(x, qweight, scales, qzeros=qzeros, group_size=64, zero_offset=1)

    x.mul_(1.3)
    g.replay()
    torch.cuda.synchronize()

    ref = reference_w4a16_gemv(x, qweight, scales, qzeros=qzeros, group_size=64, zero_offset=1)
    torch.testing.assert_close(out_graph, ref, atol=3e-2, rtol=2e-2)


# ===========================================================================
# 5. Meta / FakeTensor Registration & Plugin Guard Checks
# ===========================================================================


@requires_cuda_ext
def test_meta_fake_tensor_registrations():
    """Ensure torch.ops.custom_infer.* traces cleanly on Meta tensors (for torch.compile)."""
    B, T, H, HV, K, V = 1, 4, 16, 32, 128, 128
    A_log = torch.empty((HV,), device="meta", dtype=torch.float32)
    a = torch.empty((B, T, HV), device="meta", dtype=torch.bfloat16)
    b = torch.empty((B, T, HV), device="meta", dtype=torch.bfloat16)
    dt_bias = torch.empty((HV,), device="meta", dtype=torch.bfloat16)
    q = torch.empty((B, T, H, K), device="meta", dtype=torch.bfloat16)
    k = torch.empty((B, T, H, K), device="meta", dtype=torch.bfloat16)
    v = torch.empty((B, T, HV, V), device="meta", dtype=torch.bfloat16)
    h0 = torch.empty((8, HV, V, K), device="meta", dtype=torch.float16)
    o = torch.ops.custom_infer.fused_gdn_decode(A_log, a, b, dt_bias, q, k, v, h0)
    assert o.shape == (B, T, HV, V) and o.dtype == torch.bfloat16 and o.device.type == "meta"

    x = torch.empty((4, 32, 128), device="meta", dtype=torch.bfloat16)
    w = torch.empty((128,), device="meta", dtype=torch.bfloat16)
    rn = torch.ops.custom_infer.fused_rmsnorm_gated(x, x, w, 1e-6, 128, True, 0)
    assert rn.shape == x.shape and rn.device.type == "meta"

    r = torch.empty((4, 2048), device="meta", dtype=torch.bfloat16)
    gate = torch.empty((4, 1), device="meta", dtype=torch.bfloat16)
    nw = torch.empty((2048,), device="meta", dtype=torch.bfloat16)
    mc = torch.ops.custom_infer.fused_moe_combine(r, r, gate, r)
    assert mc.shape == r.shape
    mn, mr = torch.ops.custom_infer.fused_moe_combine_rmsnorm(r, r, gate, r, nw, 1e-6, True)
    assert mn.shape == r.shape and mr.shape == r.shape

    gx = torch.empty((2, 2048), device="meta", dtype=torch.bfloat16)
    qw = torch.empty((256, 512), device="meta", dtype=torch.int32)
    sc = torch.empty((16, 512), device="meta", dtype=torch.bfloat16)
    gy = torch.ops.custom_infer.sm80_w4a16_gemv(gx, qw, sc, None, 128, 1)
    assert gy.shape == (2, 512) and gy.dtype == torch.bfloat16


def test_plugin_disabled_noop(monkeypatch):
    """Verify register_plugin is a safe no-op when CUSTOM_INFER_ENABLE=0 (works on CPU too)."""
    import custom_infer.plugin.register as reg

    monkeypatch.setenv("CUSTOM_INFER_ENABLE", "0")
    monkeypatch.setattr(reg, "_REGISTERED", False)
    reg.register_plugin()
    assert reg._REGISTERED is True
    # Idempotent second call
    reg.register_plugin()
