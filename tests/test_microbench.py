"""Standalone CUDA microbenchmark suite for custom_infer SM80/SM90 kernels.

Measures CUDA-event latency (us), speedup vs PyTorch & vLLM Triton baselines,
and achieved HBM2 bandwidth (GB/s and % of GPU roofline via detect_gpu()).

Usage:
    python3 tests/test_microbench.py
    python3 tests/test_microbench.py --batches 1,4,8,16,32 --iters 200 --json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from typing import Any, Callable

import torch

from custom_infer.hardware import detect_gpu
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


def _bench_cuda_us(fn: Callable[[], Any], *, warmup: int = 25, iters: int = 100) -> float:
    """Measure median kernel latency in microseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms) * 1000.0


def _try_import_vllm_gdn():
    for mod_name in (
        "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating",
        "vllm.third_party.flash_linear_attention.ops",
        "vllm.model_executor.layers.mamba.ops.fla.fused_sigmoid_gating",
    ):
        try:
            mod = __import__(mod_name, fromlist=["fused_sigmoid_gating_delta_rule_update"])
            fn = getattr(mod, "fused_sigmoid_gating_delta_rule_update", None)
            if fn is not None:
                return fn
        except Exception:
            continue
    return None


def _try_import_vllm_rmsnorm_gated():
    try:
        from vllm.model_executor.layers.layernorm import RMSNormGated  # type: ignore[import-not-found]

        return RMSNormGated
    except Exception:
        return None


def bench_gdn(batches: list[int], state_dtype: torch.dtype, hbm_roofline: float, iters: int) -> list[dict[str, Any]]:
    H, HV, K, V = 16, 32, 128, 128
    dtype = torch.bfloat16
    state_bytes = 4 if state_dtype == torch.float32 else 2
    vllm_gdn = _try_import_vllm_gdn()

    rows: list[dict[str, Any]] = []
    for N in batches:
        num_slots = N + 4
        A_log = torch.randn(HV, device="cuda", dtype=torch.float32) * 0.5 - 1.0
        dt_bias = torch.randn(HV, device="cuda", dtype=dtype) * 0.5
        a = torch.randn((1, N, HV), device="cuda", dtype=dtype) * 0.5
        b = torch.randn((1, N, HV), device="cuda", dtype=dtype) * 0.5
        q = torch.randn((1, N, H, K), device="cuda", dtype=dtype) * 0.5
        k = torch.randn((1, N, H, K), device="cuda", dtype=dtype) * 0.5
        v = torch.randn((1, N, HV, V), device="cuda", dtype=dtype) * 0.5
        h0 = torch.randn((num_slots, HV, V, K), device="cuda", dtype=state_dtype) * 0.25
        cu_seqlens = torch.arange(0, N + 1, dtype=torch.int32, device="cuda")
        indices = torch.arange(1, N + 1, dtype=torch.int32, device="cuda")

        # Theoretical minimum bytes: read + write recurrent state [N, HV, V, K] + q/k/v/o
        bytes_moved = (
            2 * N * HV * V * K * state_bytes
            + N * (2 * H * K + 2 * HV * V) * 2
        )

        cuda_us = _bench_cuda_us(
            lambda: fused_gdn_decode(
                A_log, a, b, dt_bias, q, k, v, h0,
                cu_seqlens=cu_seqlens, ssm_state_indices=indices,
                inplace_final_state=True, use_qk_l2norm=True,
            ),
            iters=iters,
        )

        # Baseline: vLLM Triton kernel if available (for FP32 state), else PyTorch ref
        baseline_label = "pytorch_ref"
        baseline_us: float
        if vllm_gdn is not None:
            try:
                baseline_us = _bench_cuda_us(
                    lambda: vllm_gdn(
                        A_log=A_log,
                        a=a,
                        b=b,
                        dt_bias=dt_bias,
                        softplus_beta=1.0,
                        softplus_threshold=20.0,
                        q=q,
                        k=k,
                        v=v,
                        initial_state_source=h0,
                        initial_state_indices=indices,
                        cu_seqlens=cu_seqlens,
                        use_qk_l2norm_in_kernel=True,
                    ),
                    iters=iters,
                )
                baseline_label = "vllm_triton"
            except Exception:
                baseline_us = _bench_cuda_us(
                    lambda: reference_gdn_decode(
                        A_log, a, b, dt_bias, q, k, v, h0,
                        cu_seqlens=cu_seqlens, ssm_state_indices=indices,
                        inplace_final_state=True, use_qk_l2norm=True,
                    ),
                    warmup=5,
                    iters=min(20, iters),
                )
        else:
            baseline_us = _bench_cuda_us(
                lambda: reference_gdn_decode(
                    A_log, a, b, dt_bias, q, k, v, h0,
                    cu_seqlens=cu_seqlens, ssm_state_indices=indices,
                    inplace_final_state=True, use_qk_l2norm=True,
                ),
                warmup=5,
                iters=min(20, iters),
            )

        bw_gbps = (bytes_moved / 1e9) / (cuda_us / 1e6)
        rows.append(
            {
                "kernel": f"gdn_decode_{'fp32' if state_dtype == torch.float32 else 'fp16'}_state",
                "batch": N,
                "cuda_us": round(cuda_us, 2),
                "baseline_us": round(baseline_us, 2),
                "baseline": baseline_label,
                "speedup": round(baseline_us / cuda_us, 2),
                "bw_gbps": round(bw_gbps, 1),
                "roofline_pct": round(100.0 * bw_gbps / hbm_roofline, 1),
            }
        )
    return rows


def bench_rmsnorm_gated(batches: list[int], hbm_roofline: float, iters: int) -> list[dict[str, Any]]:
    HV, V = 32, 128
    dtype = torch.bfloat16
    vllm_cls = _try_import_vllm_rmsnorm_gated()
    rows: list[dict[str, Any]] = []

    for N in batches:
        x = torch.randn((N, HV, V), device="cuda", dtype=dtype)
        z = torch.randn((N, HV, V), device="cuda", dtype=dtype)
        w = torch.randn((V,), device="cuda", dtype=dtype)

        # Read x, z + write out (+ tiny weight)
        bytes_moved = (3 * N * HV * V + V) * 2
        cuda_us = _bench_cuda_us(
            lambda: fused_rmsnorm_gated(x, z, w, eps=1e-6, group_size=V, norm_before_gate=True),
            iters=iters,
        )

        baseline_label = "pytorch_ref"
        if vllm_cls is not None:
            try:
                layer = vllm_cls(V, eps=1e-6, norm_before_gate=True, activation="silu").to(device="cuda", dtype=dtype)
                layer.weight.data.copy_(w)
                x2d = x.view(-1, V)
                z2d = z.view(-1, V)
                baseline_us = _bench_cuda_us(lambda: layer.forward_native(x2d, z2d), iters=iters)
                baseline_label = "vllm_native"
            except Exception:
                baseline_us = _bench_cuda_us(
                    lambda: reference_rmsnorm_gated(x, z, w, eps=1e-6, group_size=V), iters=iters
                )
        else:
            baseline_us = _bench_cuda_us(
                lambda: reference_rmsnorm_gated(x, z, w, eps=1e-6, group_size=V), iters=iters
            )

        bw_gbps = (bytes_moved / 1e9) / (cuda_us / 1e6)
        rows.append(
            {
                "kernel": "rmsnorm_gated_g128",
                "batch": N,
                "cuda_us": round(cuda_us, 2),
                "baseline_us": round(baseline_us, 2),
                "baseline": baseline_label,
                "speedup": round(baseline_us / cuda_us, 2),
                "bw_gbps": round(bw_gbps, 1),
                "roofline_pct": round(100.0 * bw_gbps / hbm_roofline, 1),
            }
        )
    return rows


def bench_moe_combine(batches: list[int], hbm_roofline: float, iters: int) -> list[dict[str, Any]]:
    H = 2048
    dtype = torch.bfloat16
    rows: list[dict[str, Any]] = []

    for N in batches:
        routed = torch.randn((N, H), device="cuda", dtype=dtype)
        shared = torch.randn((N, H), device="cuda", dtype=dtype)
        gate = torch.randn((N, 1), device="cuda", dtype=dtype)
        residual = torch.randn((N, H), device="cuda", dtype=dtype)
        norm_w = torch.randn((H,), device="cuda", dtype=dtype)

        # Combine + residual + RMSNorm: read routed, shared, residual, weight; write normed, updated_res
        bytes_moved = (5 * N * H + H + N) * 2
        cuda_us = _bench_cuda_us(
            lambda: fused_moe_combine_rmsnorm(
                routed, shared, gate, residual, norm_w, eps=1e-6, gemma_style=True
            ),
            iters=iters,
        )
        ref_us = _bench_cuda_us(
            lambda: reference_moe_combine_rmsnorm(
                routed, shared, gate, residual, norm_w, eps=1e-6, gemma_style=True
            ),
            iters=iters,
        )
        bw_gbps = (bytes_moved / 1e9) / (cuda_us / 1e6)
        rows.append(
            {
                "kernel": "moe_combine_rmsnorm_h2048",
                "batch": N,
                "cuda_us": round(cuda_us, 2),
                "baseline_us": round(ref_us, 2),
                "baseline": "pytorch_ref",
                "speedup": round(ref_us / cuda_us, 2),
                "bw_gbps": round(bw_gbps, 1),
                "roofline_pct": round(100.0 * bw_gbps / hbm_roofline, 1),
            }
        )

        # Pure combine (no RMSNorm)
        bytes_c = (4 * N * H + N) * 2
        c_us = _bench_cuda_us(
            lambda: fused_moe_combine(routed, shared, gate, residual), iters=iters
        )
        c_ref_us = _bench_cuda_us(
            lambda: reference_moe_combine(routed, shared, gate, residual), iters=iters
        )
        c_bw = (bytes_c / 1e9) / (c_us / 1e6)
        rows.append(
            {
                "kernel": "moe_combine_h2048",
                "batch": N,
                "cuda_us": round(c_us, 2),
                "baseline_us": round(c_ref_us, 2),
                "baseline": "pytorch_ref",
                "speedup": round(c_ref_us / c_us, 2),
                "bw_gbps": round(c_bw, 1),
                "roofline_pct": round(100.0 * c_bw / hbm_roofline, 1),
            }
        )
    return rows


def bench_w4a16_gemv(batches: list[int], hbm_roofline: float, iters: int) -> list[dict[str, Any]]:
    dtype = torch.bfloat16
    rows: list[dict[str, Any]] = []
    gemv_batches = [b for b in batches if b <= 8] or [1, 4, 8]

    for K, N_out, tag in [(2048, 2048, "2048x2048"), (2048, 512, "2048x512")]:
        w_fp = torch.randn((K, N_out), device="cuda", dtype=torch.float32) * 0.5
        qweight, scales, qzeros = pack_gptq_int4(
            w_fp, group_size=128, symmetric=False, zero_offset=1, scale_dtype=dtype
        )
        w_bf16 = w_fp.to(dtype)

        for M in gemv_batches:
            x = torch.randn((M, K), device="cuda", dtype=dtype) * 0.2
            bytes_moved = (
                qweight.numel() * 4
                + scales.numel() * 2
                + (qzeros.numel() * 4 if qzeros is not None else 0)
                + (M * K + M * N_out) * 2
            )
            cuda_us = _bench_cuda_us(
                lambda: sm80_w4a16_gemv(x, qweight, scales, qzeros=qzeros, group_size=128, zero_offset=1),
                iters=iters,
            )
            # Compare against cuBLAS BF16 dense GEMM (and PyTorch dequant reference)
            cublas_us = _bench_cuda_us(lambda: x @ w_bf16, iters=iters)
            bw_gbps = (bytes_moved / 1e9) / (cuda_us / 1e6)
            rows.append(
                {
                    "kernel": f"w4a16_gemv_{tag}",
                    "batch": M,
                    "cuda_us": round(cuda_us, 2),
                    "baseline_us": round(cublas_us, 2),
                    "baseline": "cublas_bf16",
                    "speedup": round(cublas_us / cuda_us, 2),
                    "bw_gbps": round(bw_gbps, 1),
                    "roofline_pct": round(100.0 * bw_gbps / hbm_roofline, 1),
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Microbenchmark custom_infer SM80/SM90 CUDA kernels")
    parser.add_argument("--batches", default="1,4,8,16,32", help="Comma-separated batch sizes")
    parser.add_argument("--iters", type=int, default=100, help="Timed iterations per config")
    parser.add_argument("--json", action="store_true", help="Emit JSON results instead of table")
    args = parser.parse_args()

    if not is_cuda_ext_available():
        print("ERROR: custom_infer._C CUDA extension or CUDA GPU not available.", file=sys.stderr)
        return 1

    gpu = detect_gpu()
    hbm_roofline = gpu.hbm_bw_gbps if gpu is not None else 1555.0
    gpu_desc = f"{gpu.name} (sm_{gpu.sm_arch}, {gpu.sm_count} SMs, {hbm_roofline:.0f} GB/s)" if gpu else "CUDA GPU"

    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]

    results: list[dict[str, Any]] = []
    results.extend(bench_gdn(batches, torch.float32, hbm_roofline, args.iters))
    results.extend(bench_gdn(batches, torch.float16, hbm_roofline, args.iters))
    results.extend(bench_rmsnorm_gated(batches, hbm_roofline, args.iters))
    results.extend(bench_moe_combine(batches, hbm_roofline, args.iters))
    results.extend(bench_w4a16_gemv(batches, hbm_roofline, args.iters))

    if args.json:
        print(json.dumps({"gpu": gpu_desc, "roofline_gbps": hbm_roofline, "results": results}, indent=2))
        return 0

    print(f"=== custom_infer Kernel Microbenchmarks | {gpu_desc} ===")
    header = (
        f"{'Kernel':<28} {'Batch':>5} {'CUDA (us)':>10} {'Base (us)':>10} "
        f"{'Baseline':<12} {'Speedup':>8} {'BW (GB/s)':>10} {'Roofline':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['kernel']:<28} {r['batch']:>5d} {r['cuda_us']:>10.2f} {r['baseline_us']:>10.2f} "
            f"{r['baseline']:<12} {r['speedup']:>7.2f}x {r['bw_gbps']:>10.1f} {r['roofline_pct']:>8.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
