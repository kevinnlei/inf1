# Inference Optimization Experiment Log (A100-SXM4-40GB)

Hardware under test: **NVIDIA A100-SXM4-40GB** (`sm_80`, 108 SMs, 1,555 GB/s HBM2, 40 MB L2, Driver `580.82.07`, `nvcc 13.0.88`, `torch 2.14.0+cu130`, `vllm 0.35.0`, `triton 3.8.0`).
Served model: **`Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`** (40 layers: 30 Gated DeltaNet + 10 Full Attention, 256 MoE experts top-8, 1-layer native MTP head).
Controlled benchmark dataset: **`benchmarks/prompts.jsonl`** (130 prompts, `profile=mixed`, `requests=16`, `max_tokens=256`, `thinking=off`, input tokens: min=32, mean=589, max=3,939).

---

## 1. Apples-to-Apples Summary: Stock vLLM vs. Optimized (`custom` v2 + FP16 GDN + MTP)

### Warm Steady-State (`exp00_stock_prompts_warm.json` vs. `exp01_apples_to_apples_v2_fp16_mtp.json`)

| Conc | Out tok/s (Stock -> Opt) | Gain | Total tok/s (Stock -> Opt) | Per-User tok/s | TPOT Decode (Stock -> Opt) | TTFT p50 (Stock -> Opt) | E2E p50 (Stock -> Opt) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 126.3 -> **202.3** | **+60.2% (1.60×)** | 438.1 -> **711.2** (+62.3%) | 125.0 -> **203.5** | 6.94 -> **3.98 ms** (**1.74×**) | 195.6 -> 208.1 ms (+6.4%) | 1.98 -> **1.26 s** (**-36.4%**) |
| **4** | 351.2 -> **520.8** | **+48.3% (1.48×)** | 1,403.0 -> **2,076.5** (+48.0%) | 94.8 -> **138.0** | 9.01 -> **5.62 ms** (**1.60×**) | 284.9 -> 312.8 ms (+9.8%) | 2.57 -> **1.70 s** (**-33.6%**) |
| **8** | 599.5 -> **847.6** | **+41.4% (1.41×)** | 2,104.0 -> **2,936.4** (+39.6%) | 77.8 -> **125.0** | 10.41 -> **6.82 ms** (**1.52×**) | 437.5 -> **347.2 ms** (**-20.6%**) | 3.10 -> **1.90 s** (**-38.8%**) |
| **16** | 1,030.3 -> **1,435.6** | **+39.3% (1.39×)** | 3,294.6 -> **4,590.7** (+39.3%) | 66.7 -> **101.3** | 12.77 -> **8.11 ms** (**1.57×**) | 501.5 -> **423.0 ms** (**-15.7%**) | 3.76 -> **2.52 s** (**-33.0%**) |

### Cold Run (`exp00_stock_prompts_cold.json` vs. `exp01_all_hypotheses_v2_fp16_mtp.json`)

| Conc | Out tok/s (Stock -> Opt) | Gain | Total tok/s (Stock -> Opt) | Per-User tok/s | TPOT Decode (Stock -> Opt) | TTFT p50 (Stock -> Opt) | E2E p50 (Stock -> Opt) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 124.0 -> **190.7** | **+53.8% (1.54×)** | 431.0 -> **661.5** (+53.5%) | 122.2 -> **197.9** | 7.03 -> **3.80 ms** (**1.85×**) | 265.4 -> **212.8 ms** (**-19.8%**) | 2.03 -> **1.27 s** (**-37.5%**) |
| **4** | 341.4 -> **492.3** | **+44.2% (1.44×)** | 1,365.5 -> **1,970.9** (+44.3%) | 91.8 -> **134.4** | 9.45 -> **5.66 ms** (**1.67×**) | 292.9 -> 301.6 ms (+3.0%) | 2.57 -> **1.78 s** (**-30.8%**) |
| **8** | 608.5 -> **829.9** | **+36.4% (1.36×)** | 2,104.0 -> **2,894.8** (+37.6%) | 80.3 -> **116.2** | 10.56 -> **6.82 ms** (**1.55×**) | 457.8 -> 465.5 ms (+1.7%) | 3.07 -> **2.11 s** (**-31.1%**) |
| **16** | 933.0 -> **1,331.4** | **+42.7% (1.43×)** | 2,981.1 -> **4,254.5** (+42.7%) | 60.0 -> **93.8** | 14.14 -> **7.63 ms** (**1.85×**) | 492.4 -> 725.6 ms (+47.3%) | 4.17 -> **2.76 s** (**-33.8%**) |

### System Capacity & Startup

| System Metric | Stock vLLM (`baseline`) | Optimized (`custom`) | Improvement |
| :--- |---:|---:|---:|
| **Engine Init + Warmup** | 274.97 s | **98.48 s** | **2.79× faster** |
| **Available KV Cache VRAM** | 10.15 GiB | **15.05 GiB** | **+48.3%** |
| **Max KV Tokens** | 341,606 | **387,536** *(incl. MTP slots)* | **+13.4%** |

---

## 2. Kernel-Level CUDA-Graph Microbenchmarks (`v1` -> `v2` vs Stock vLLM)

Measured inside 50-replay CUDA Graphs on A100-SXM4-40GB (`tests/bench_vs_vllm_graph.py`, zero host launch overhead). All 4 `csrc/` kernels passed **210/210** correctness + CUDA Graph capture/replay tests (`pytest tests/test_correctness.py`) with **0 register spills** and **0 barriers**.

| Kernel (`K=128, V=128, H=16, HV=32`) | Batch | Our CUDA v1 (µs) | Our CUDA v2 (µs) | v1 -> v2 Speedup | Stock vLLM (µs) | v2 Achieved BW |
| :--- |---:|---:|---:|---:|---:|---:|
| `gdn_fp32_state` | 1 | 6.26 | 6.78 | 0.92× | 6.23 | 622 GB/s (40.0%) |
| `gdn_fp32_state` | 4 | 14.96 | **11.74** | **1.27×** | 11.27 | **1,437 GB/s (92.4%)** |
| `gdn_fp32_state` | 8 | 26.25 | **20.82** | **1.26×** | 17.93 | **1,621 GB/s (104.3% L2)** |
| `gdn_fp32_state` | 16 | 69.89 | **58.40** | **1.20×** | 51.14 | 1,156 GB/s (74.3%) |
| `gdn_fp32_state` | 32 | 139.97 | **111.46** | **1.26×** | 107.64 | 1,211 GB/s (77.9%) |
| `gdn_fp16_state` | 1 | 5.88 | **5.25** | **1.12×** | 4.24 | 404 GB/s (26.0%) |
| `gdn_fp16_state` | 4 | 14.44 | **7.74** | **1.87×** | 6.48 | 1,096 GB/s (70.5%) |
| `gdn_fp16_state` | 8 | 25.60 | **12.38** | **2.07×** | 10.48 | **1,372 GB/s (88.2%)** |
| `gdn_fp16_state` | 16 | 47.82 | **20.97** | **2.28×** | 17.69 | **1,619 GB/s (104.1% L2)** |
| `gdn_fp16_state` | 32 | 105.83 | **60.88** | **1.74×** | 59.57 | **1,115 GB/s (71.7%)** |
| `rmsnorm_gated_g128` (half-warp `uint4`) | 16 | 2.18 | **2.18** | — | 2.31 | **1.06× vs vLLM** |
| `rmsnorm_gated_g128` (half-warp `uint4`) | 32 | 2.36 | **2.37** | — | 2.46 | **1.04× vs vLLM** |

---

## 3. Configuration Breakdown

- **Stock vLLM (`baseline`)**: `CUSTOM_INFER_ENABLE=0`, `--gpu-memory-utilization 0.90`, default FP32 GDN state, vision encoder loaded, no MTP.
  - Raw JSONs: `benchmarks/exp00_stock_prompts_cold.json`, `benchmarks/exp00_stock_prompts_warm.json` (plus earlier inline-prompt baseline `benchmarks/exp00_baseline.json`).
- **Optimized (`custom`)**:
  - **(A) Bare-metal SM80 CUDA v2 plugin**: `CUSTOM_INFER_ENABLE=1` (`fused_gdn_decode` v2 with L2-localized `(NV, HV, N)` grid, `BV=16/32` 2-row software-pipelined streaming, 16-lane 128-bit `uint4` FP16/BF16 half-warps + half-warp `fused_rmsnorm_gated`).
  - **(B) Tuned A100-40GB profile (`configs/profiles/a100_40gb.env`)**: `--language-model-only`, unset `0.90` VRAM cap (reclaimed idle 2.42 GiB -> `15.05 GiB` KV cache), `--mamba-ssm-cache-dtype float16`, `--safetensors-load-strategy prefetch`, `--max-num-batched-tokens 8192`, `--max-num-seqs 128`, `--no-enable-log-requests`.
  - **(C) Native MTP Self-Speculation**: `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`.
  - Raw JSONs: `benchmarks/exp01_all_hypotheses_v2_fp16_mtp.json` (cold), `benchmarks/exp01_apples_to_apples_v2_fp16_mtp.json` (warm).

---

## 4. High-Context Coding Test (`custom` Mode Only, 21K–30K Tokens)
- **Workload**: 4 real-codebase prompts (`min=20,908`, `mean=25,264`, `max=29,618` input tokens; `max_tokens=512`; `thinking=off`), no baseline rerun.
- **Raw JSON**: `benchmarks/exp01_custom_high_ctx_coding.json`

| Conc | Out tok/s | Tot tok/s | Per-req tok/s | TTFT p50 (ms) | TPOT mean (ms) | E2E p50 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 *(cold)* | **81.4** | 4,098.6 | 82.2 | 1,752.8 | **8.92** | 6.18 |
| 4 *(warm prefix)* | **321.6** | **16,189.4** | 87.0 | **509.2** | **10.55** | 5.84 |

---

## 5. Next Candidate Hypotheses (`Exp 02+`)
1. **Fuse `RMSNormGated` directly into `fused_gdn_decode` epilogue** (`lxe/gdn-decode-register-resident-state.md`): eliminates 30 separate kernel launches + intermediate `core_attn_out` HBM round-trips per decode step.
2. **Sweep `MTP_NUM_SPEC_TOKENS` (`2` vs `3` vs `4`)** and benchmark **`C=32`** to find the peak throughput knee on the 15.05 GiB KV pool.
3. **Ablate `CUSTOM_INFER_GDN=0` vs `1`** on this exact `exp01` config to isolate exact kernel-vs-config contribution.
