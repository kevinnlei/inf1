#!/usr/bin/env python3
"""Head-to-head CUDA Graph microbenchmark: custom SM80 CUDA ops vs stock vLLM ops.

Captures 50 kernel launches inside a CUDA Graph per op so host Python/CUDA launch
overhead (~30 us) is eliminated and true device execution time + HBM2 roofline %
are measured accurately.
"""

from __future__ import annotations

import torch

from custom_infer.hardware import detect_gpu
from custom_infer.models.qwen35_35b_a3b.custom_a.ops.gdn_decode import fused_gdn_decode
from custom_infer.models.qwen35_35b_a3b.custom_a.ops.rmsnorm_gated import fused_rmsnorm_gated


def bench_graph(fn, replays: int = 50, iters: int = 30) -> float:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(replays):
            fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return (s.elapsed_time(e) * 1000.0) / (iters * replays)


def main() -> None:
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.third_party.flash_linear_attention.ops import (
        fused_sigmoid_gating_delta_rule_update as triton_gdn,
    )

    gpu = detect_gpu()
    peak_bw = gpu.hbm_bw_gbps if gpu else 1555.0
    gpu_name = gpu.name if gpu else "CUDA GPU"

    H, HV, K, V = 16, 32, 128, 128
    print(f"=== CUDA Graph Head-to-Head | {gpu_name} (Peak HBM: {peak_bw:.0f} GB/s) ===")
    print(
        f"{'Op':24s} {'B':>3s} {'Our CUDA (us)':>14s} {'vLLM Stock (us)':>16s} "
        f"{'Speedup':>9s} {'BW (GB/s)':>10s} {'% Peak':>8s}"
    )
    print("-" * 90)

    for state_dtype, label in [
        (torch.float32, "gdn_fp32_state"),
        (torch.float16, "gdn_fp16_state"),
    ]:
        for B in [1, 4, 8, 16, 32]:
            q = torch.randn(1, B, H, K, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(1, B, H, K, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(1, B, HV, V, device="cuda", dtype=torch.bfloat16)
            a = torch.randn(1, B, HV, device="cuda", dtype=torch.bfloat16)
            b = torch.randn(1, B, HV, device="cuda", dtype=torch.bfloat16)
            A_log = torch.randn(HV, device="cuda", dtype=torch.float32) * 0.1
            dt_bias = torch.randn(HV, device="cuda", dtype=torch.bfloat16) * 0.1
            h0 = torch.randn(B + 1, HV, V, K, device="cuda", dtype=state_dtype) * 0.01
            cu = torch.arange(0, B + 1, device="cuda", dtype=torch.int32)
            idx = torch.arange(1, B + 1, device="cuda", dtype=torch.int32)

            t_ours = bench_graph(
                lambda: fused_gdn_decode(
                    A_log,
                    a,
                    b,
                    dt_bias,
                    q,
                    k,
                    v,
                    h0=h0,
                    inplace_final_state=True,
                    cu_seqlens=cu,
                    ssm_state_indices=idx,
                    use_qk_l2norm=True,
                )
            )
            t_vllm = bench_graph(
                lambda: triton_gdn(
                    A_log=A_log,
                    a=a,
                    b=b,
                    dt_bias=dt_bias,
                    q=q,
                    k=k,
                    v=v,
                    initial_state=h0,
                    inplace_final_state=True,
                    cu_seqlens=cu,
                    ssm_state_indices=idx,
                    use_qk_l2norm_in_kernel=True,
                )
            )
            bytes_rw = B * (2 * HV * V * K * h0.element_size() + (2 * H * K + 2 * HV * V) * 2)
            bw = bytes_rw / (t_ours * 1e-6) / 1e9
            print(
                f"{label:24s} {B:3d} {t_ours:14.2f} {t_vllm:16.2f} "
                f"{t_vllm / t_ours:8.2f}x {bw:10.1f} {bw / peak_bw * 100:7.1f}%"
            )

    from vllm.config import VllmConfig, set_current_vllm_config
    with set_current_vllm_config(VllmConfig()):
        norm = RMSNormGated(
            HV * V,
            eps=1e-6,
            group_size=128,
            norm_before_gate=True,
            device="cuda",
            dtype=torch.bfloat16,
            activation="swish",
        )
    for B in [1, 4, 8, 16, 32]:
        x = torch.randn(B, HV * V, device="cuda", dtype=torch.bfloat16)
        z = torch.randn(B, HV * V, device="cuda", dtype=torch.bfloat16)
        t_ours = bench_graph(
            lambda: fused_rmsnorm_gated(
                x,
                z,
                norm.weight,
                1e-6,
                group_size=128,
                norm_before_gate=True,
                activation="swish",
            )
        )
        t_vllm = bench_graph(lambda: norm.forward_cuda(x, z))
        bytes_rw = B * HV * V * 2 * 3
        bw = bytes_rw / (t_ours * 1e-6) / 1e9
        print(
            f"{'rmsnorm_gated_g128':24s} {B:3d} {t_ours:14.2f} {t_vllm:16.2f} "
            f"{t_vllm / t_ours:8.2f}x {bw:10.1f} {bw / peak_bw * 100:7.1f}%"
        )


if __name__ == "__main__":
    main()
