# Custom Infer — Inference Control Plane, Shadowing Gateway & Bare-Metal CUDA Kernels

Inference is moving beyond one-size-fits-all model serving toward **hardware-mapped custom implementations**—custom CUDA/PTX kernels, specialized recurrent/KV cache layouts, quantized GEMVs, and speculative decoding tailored per model and accelerator.

**Custom Infer** combines:
1. A **namespaced custom-model implementation framework** (`src/custom_infer/models/<model_id>/<impl_id>/`) where each optimization variant owns its isolated CUDA extension, engine hooks, and hardware profiles with zero blast radius.
2. A **local-first Inference Control Plane, React UI, and OpenAI-compatible Data Plane Gateway (`:8080/v1`)** for parallel GPU deployment, **non-blocking async traffic shadowing**, **head-to-head A/B load testing**, and **gradual weighted traffic splitting** before cutover.

![Custom Infer Control Plane — Live Parallel GPU Deployments & Implementation Catalog](docs/assets/control-plane-fleet.jpg)

---

## Core Capabilities

- **Namespaced Custom Implementations (`models/<model>/<impl>/`)**: Every variant (`vllm_stock`, `custom_a`, or an agent-authored experiment `custom_b`) compiles into its own isolated C++/CUDA extension (`TORCH_LIBRARY` namespace) and is auto-discovered into the Control Plane catalog. Broken WIP kernels in `custom_b` never affect `custom_a`.
- **OpenAI-Compatible Gateway with Splitting & Dark-Launch Shadowing (`/v1/*`)**:
  - **Weighted Traffic Splitting**: Hot-reload percentage splits (`100/0`, `90/10`, `50/50`, instant rollback) across live endpoints behind a single logical model ID (`qwen35_35b_a3b`).
  - **Non-Blocking Async Shadowing**: Mirror `0–100%` of live primary requests asynchronously to a candidate implementation with bounded concurrency and timeouts—zero primary latency impact, with paired primary-vs-shadow TTFT, TPOT, E2E latency, and output comparison streamed live over SSE.
- **Head-to-Head A/B Load Testing & Comparisons**: Run deterministic seeded sweeps (`benchmarks/prompts.jsonl`) across **A vs. B**, **Single Endpoint**, or **Live Gateway Route** modes and inspect interactive throughput, TPOT, TTFT, and tail-latency delta charts (pre-loaded with real A100 benchmark runs).
- **Parallel Multi-GPU Deployment + Zero-GPU Sandbox**: Live Google Colab GPU discovery & non-blocking parallel deployment (with per-instance SSH/Cloudflare tunnels and streaming `nvcc`/vLLM logs), plus calibrated local mock simulators (`--sim`) for offline development.

---

## Quick Start

### 1. Install

```bash
python3 -m venv .venv
./.venv/bin/pip install -e ".[client,dev]"
npm --prefix web install && npm --prefix web run build
```

### 2. Launch Control Plane (Real Mode)

```bash
./scripts/dev.sh
```

- **Control Plane UI**: [http://127.0.0.1:8080](http://127.0.0.1:8080)
- **OpenAI Gateway**: `http://127.0.0.1:8080/v1`

To connect real Google Colab GPUs:
1. Authenticate once with `./.venv/bin/colab usage`
2. Connect one or more GPU runtimes (A100 / H100) at [colab.research.google.com](https://colab.research.google.com/), click **Refresh Colab** in the Fleet tab, and click **Deploy** on `custom_a` and `vllm_stock` in parallel (or register any external OpenAI-compatible server URL).

### 3. Optional Zero-GPU Sandbox (`--sim`)

To exercise weighted splitting, async shadowing, playground diffs, and A/B load tests locally on macOS/Linux without allocating GPUs (isolated in `.run/control_plane_sim.db`):

```bash
./scripts/dev.sh --sim
```

### 4. Query the Unified OpenAI Gateway

```bash
# Python CLI (routes through active split + shadow policy on :8080/v1)
PYTHONPATH=src ./.venv/bin/python -m custom_infer.clients.cli --gateway --stream \
  "Explain why W4A16 GEMV + Multi-Token Prediction speed up sparse MoE decode."

# Standard OpenAI curl
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen35_35b_a3b",
    "messages": [{"role": "user", "content": "Give 3 CUDA warp-reduction tips."}],
    "max_tokens": 128
  }'
```

---

## Safe Optimization Workflow (`custom_a` → `custom_b`)

1. **Scaffold an isolated namespace** (clones `custom_a`, rewrites `TORCH_LIBRARY` & Python imports so extensions never collide):
   ```bash
   PYTHONPATH=src ./.venv/bin/python -m custom_infer.models scaffold qwen35_35b_a3b custom_b --from custom_a
   ```
2. **Iterate on kernels / profiles** inside `src/custom_infer/models/qwen35_35b_a3b/custom_b/`.
3. **Deploy in parallel** from the **Fleet & Deploy** UI (or CLI):
   ```bash
   ./scripts/deploy_impl.sh --impl qwen35_35b_a3b/custom_a --hardware a100_40gb --mode colab --port 8001 --instance custom-a
   ./scripts/deploy_impl.sh --impl qwen35_35b_a3b/custom_b --hardware a100_40gb --mode colab --port 8002 --instance custom-b
   ```
4. **Dark-launch shadow**: Keep `100%` primary traffic on `custom_a`, enable `100%` async shadowing to `custom_b` in **Traffic & Shadow**, and verify `0%` shadow errors + faster paired TPOT.
5. **Load test & cut over**: Run an **A vs. B** concurrency sweep in **Load Tests**, then ramp split `90/10` → `50/50` → `0/100` (with 1-click rollback).

---

## Repository Architecture

```text
custom-model-inferencing/
├── pyproject.toml / setup.py               # Package manifest + per-implementation auto-arch nvcc CUDA builder
├── docs/assets/                            # Control Plane UI screenshots
├── src/custom_infer/
│   ├── csrc_common/include/                # Shared bare-metal CUDA/PTX headers (cuda_compat.cuh, ptx_dequant.cuh)
│   ├── models/                             # First-class namespaced model implementations & registry
│   │   ├── base.py / registry.py           # ModelImplSpec protocol, auto-discovery, `scaffold` CLI
│   │   └── qwen35_35b_a3b/
│   │       ├── vllm_stock/                 # Baseline stock vLLM implementation + hardware profiles/
│   │       └── custom_a/                   # Custom SM80/SM90 CUDA kernels (csrc/), ops/, plugin.py, profiles/
│   ├── core/                               # Shared Pydantic v2 contracts & SQLite store (.run/control_plane.db)
│   ├── gateway/                            # OpenAI GatewayRouter (/v1/*), weighted splitter, async ShadowDispatcher, HealthMonitor
│   ├── control_plane/                      # Starlette ASGI server (:8080), REST + SSE (/api/events), SPA static serving
│   ├── deploy/                             # Multi-instance Colab + local subprocess manager & calibrated SSE simulator
│   ├── bench/                              # Async SSE load-test engine, A/B runner, comparison calculator, experiment loop
│   ├── plugin/                             # Thin vllm.general_plugins dispatcher (routes via CUSTOM_INFER_IMPL)
│   ├── clients/                            # OpenAI CLI client & MCP server (qwen35-colab)
│   └── hardware.py                         # GPU SM architecture & repo discovery utilities
├── web/                                    # React 19 + TypeScript + Vite + Tailwind v4 + Recharts Control Plane UI
├── scripts/                                # dev.sh, deploy_impl.sh, colab_ctl.sh, adopt_session.py, run_load_test.sh
├── remote/                                 # bootstrap_remote.sh (remote nvcc build), start_vllm.sh (profile launcher)
├── tests/                                  # Control plane / gateway / shadow E2E pytest suite + 210 GPU CUDA kernel tests
└── benchmarks/                             # 130-prompt JSONL suite, experiment_log.md, raw A100 benchmark snapshots
```

---

## Reference Implementation & Benchmarks: `Qwen3.5-35B-A3B` on NVIDIA A100-40GB

### Bottlenecks & Custom Kernel Stack (`qwen35_35b_a3b/custom_a`)

Profiling stock **vLLM 0.35.0** serving [`Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4) (35B total / 3B active sparse MoE, 30 Gated DeltaNet `GDN_ATTN` + 10 Full Attention layers, 1-layer built-in MTP head) on an **NVIDIA A100-SXM4-40GB** (`sm_80`, 108 SMs, 1,555 GB/s HBM2, 40 MB L2, CUDA 13.0) exposed four bottlenecks:
1. **Unfused FP32 GDN recurrent state**: 30 linear-attention layers stored `60 MB/req` FP32 state (`2.0 GB/step` HBM2 read+write at `B=16`) without a compiled fused CUDA GDN kernel.
2. **Unconditional ViT vision encoder load**: Loaded 27 ViT layers + 16k encoder cache on text-only workloads, blocking vLLM's fused QK-RMSNorm + partial NeoX RoPE fast path.
3. **Idle VRAM cap**: Default `gpu_memory_utilization=0.90` left `2.42 GiB` out of the KV cache.
4. **Unused native MTP head**: Single-stream decode is weight-bandwidth bound (~3.5 GB/token including a 1.02 GB BF16 `lm_head`).

`qwen35_35b_a3b/custom_a` compiles four CUDA-Graph-safe `sm_80`/`sm_90` kernels (`fused_gdn_decode.cu` with zero-smem L2-localized `(NV, HV, N)` grid & `uint4` half-warps; `fused_rmsnorm_gated.cu`; `fused_moe_combine.cu`; `sm80_w4a16_gemv.cu` with PTX `lop3.b32` dequant — **210/210** tests passing, **0 register spills**) paired with `--mamba-ssm-cache-dtype float16` (FP16 storage + FP32 register math), `--language-model-only`, reclaimed KV cache (`10.15 → 15.05 GiB`, **+48.3%**), and native MTP (`num_speculative_tokens=3`).

### Controlled Apples-to-Apples Benchmark (`benchmarks/prompts.jsonl`, Warm Steady-State)

| Concurrency | Stock vLLM Out tok/s | `custom_a` Out tok/s | Throughput Gain | Total tok/s (Stock → Opt) | Decode TPOT (Stock → Opt) | TTFT p50 (Stock → Opt) | E2E p50 (Stock → Opt) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 126.3 | **202.3** | **+60.2% (1.60×)** | 438.1 → **711.2** | 6.94 → **3.98 ms** (**1.74×**) | 195.6 → 208.1 ms | 1.98 → **1.26 s** (-36%) |
| **4** | 351.2 | **520.8** | **+48.3% (1.48×)** | 1,403.0 → **2,076.5** | 9.01 → **5.62 ms** (**1.60×**) | 284.9 → 312.8 ms | 2.57 → **1.70 s** (-34%) |
| **8** | 599.5 | **847.6** | **+41.4% (1.41×)** | 2,104.0 → **2,936.4** | 10.41 → **6.82 ms** (**1.52×**) | 437.5 → **347.2 ms** (-21%) | 3.10 → **1.90 s** (-39%) |
| **16** | 1,030.3 | **1,435.6** | **+39.3% (1.39×)** | 3,294.6 → **4,590.7** | 12.77 → **8.11 ms** (**1.57×**) | 501.5 → **423.0 ms** (-16%) | 3.76 → **2.52 s** (-33%) |

### High-Context Coding Benchmark (`custom_a`, 21K–30K Input Tokens)

| Concurrency | Input Tokens (min / mean / max) | Out tok/s | Total tok/s | Per-User tok/s | Decode TPOT | TTFT p50 | E2E p50 |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1** *(cold prefill)* | 20,908 / 25,264 / 29,618 | **81.4** | **4,098.6** | 82.2 | **8.92 ms** (~112 tok/s decode) | 1,752.8 ms | 6.18 s |
| **4** *(warm prefix)* | 20,908 / 25,264 / 29,618 | **321.6** | **16,189.4** | **87.0** | **10.55 ms** (~95 tok/s decode) | **509.2 ms** | 5.84 s |

### Public Ecosystem Reference (`Qwen3.5-35B-A3B`)

> **Disclaimer**: Public figures below come from heterogeneous hardware, context lengths, quantization formats, and serving engines—treat as rough ecosystem context rather than controlled head-to-head benchmarks.

| Platform / Hardware | Precision / Engine | Single-Stream (`C=1`) | High-Concurrency Aggregate | Notes |
| :--- | :--- |---:|---:| :--- |
| **Alibaba Model Studio / Puter API** | Cloud FP8 / BF16 | ~130 – 154 tok/s | — | Managed hosted API endpoints |
| **DeepInfra / Novita / GMI (H100 / H200)** | Cloud FP8 (vLLM / SGLang) | ~175 – 190 tok/s | — | Fast serverless FP8 APIs |
| **RTX 4090 (24 GB, 1,008 GB/s)** | Q4_K_M (`llama.cpp`) | ~100 – 140 tok/s | N/A (VRAM-bound) | ~21.4 GB weights leaves slim KV headroom |
| **RTX 5090 (32 GB, 1,792 GB/s)** | Q4 / Q5 (`llama.cpp` / custom) | ~140 – 350 tok/s | Low batch | Higher GDDR7 BW than A100-40GB (1,555 GB/s) |
| **Enterprise vLLM (H100 / multi-GPU)** | FP8 (`vllm bench serve`) | ~150 – 190 tok/s | ~1,740+ tok/s (`C=32`) | Standard random-dataset serving |
| **This Repo — `vllm_stock` (A100-40GB)** | GPTQ-Int4 (vLLM 0.35) | **126.3 tok/s** (`6.94 ms` TPOT) | **1,030.3 tok/s** (`C=16`) | Controlled `prompts.jsonl` (mean 589 in / 256 out) |
| **This Repo — `custom_a` (A100-40GB)** | **GPTQ-Int4 + SM80 CUDA v2 + FP16 GDN + MTP** | **202.3 tok/s** (`3.98 ms` TPOT ≈ 251 tok/s decode) | **1,435.6 tok/s** (`C=16`, **4,591 tot tok/s**) | Controlled `prompts.jsonl` (mean 589 in / 256 out) |
| **This Repo — `custom_a` High-Ctx (A100-40GB)** | **Same `custom_a` stack** | **81.4 tok/s** (`8.92 ms` TPOT ≈ 112 tok/s decode) | **321.6 tok/s** (`C=4`, **16,189 tot tok/s**) | 21K–30K input tokens (mean 25,264 in / 512 out) |

Full experiment logs and raw benchmark JSONs live in [`benchmarks/experiment_log.md`](benchmarks/experiment_log.md).

---

## CLI, Testing & MCP Reference

### Automated Tests & Kernel Verification

```bash
# Local Control Plane, Gateway, Shadowing, Registry & Load-Engine E2E suite
./.venv/bin/pytest -v tests/test_models_registry.py tests/test_gateway_shadow.py tests/test_load_engine.py tests/test_control_plane_e2e.py tests/test_qa_real_vs_sim.py

# Remote GPU CUDA numerical correctness (210 tests) & CUDA-Graph microbenchmarks
./scripts/colab_ctl.sh test-kernels
./scripts/colab_ctl.sh bench-graph
```

### Direct Colab & Load-Test Utilities

```bash
./scripts/colab_ctl.sh --instance custom-a status   # Check instance tunnel & vLLM health
./scripts/colab_ctl.sh --instance custom-a logs 80  # Tail remote /tmp/vllm.log
./scripts/colab_ctl.sh usage                        # Check Colab Compute Unit balance & burn rate
./scripts/colab_ctl.sh --instance custom-a stop     # Close tunnel & stop Colab runtime
./scripts/run_load_test.sh sweep --base-url http://127.0.0.1:8080/v1
```

### MCP Server Integration

Merge [`mcp_config.example.json`](mcp_config.example.json) into your MCP client config to expose `qwen_chat`, `qwen_status`, `qwen_server_logs`, `qwen_reconnect_tunnel`, `qwen_colab_usage`, and `qwen_stop_server` to local coding agents.

---

## License

[MIT](LICENSE)
