# Hardware-Tuned Qwen3.5-35B-A3B Inference & Bare-Metal SM80/SM90 CUDA Kernels

Host **`Qwen/Qwen3.5-35B-A3B`** ([`Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4) on 40GB/80GB A100, [`Qwen/Qwen3.5-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8) on 80GB H100) on Google Colab via **vLLM v1**, accelerated with **custom bare-metal SM80/SM90 CUDA C++/PTX kernels** (`csrc/`) injected through a `vllm.general_plugins` extension plus hardware-specific serving profiles (`configs/profiles/`). Exposes an OpenAI-compatible endpoint on `http://127.0.0.1:8000/v1` over SSH port forwarding and an MCP server for local coding agents.

---

## Models & Hardware Assumptions

### Models Used
- **Primary Benchmarked Model (A100 40GB / 80GB)**: [`Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4) — 35B total / 3B active sparse MoE (256 experts, top-8), 40 layers (30 Gated DeltaNet `GDN_ATTN` + 10 Full Self-Attention), 1-layer built-in MTP head (`mtp_num_hidden_layers=1`), ~21 GiB VRAM footprint.
- **FP8 Variant (H100 80GB)**: [`Qwen/Qwen3.5-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8) — auto-selected on GPUs with `>= 48 GB` VRAM and native FP8 Tensor Cores (`sm_90a`).

### Hardware & Stack Assumptions
- **Target GPU Architectures**:
  - **Primary (`sm_80`, tested)**: **NVIDIA A100-SXM4-40GB** (108 SMs, 40 GiB HBM2 @ 1,555 GB/s, 40 MB L2, 164 KB SRAM/SM, 400 W TDP). Because Ampere (`sm_80`) has **no native FP8 Tensor Cores** and 40 GiB VRAM cannot fit FP8 weights + KV cache, the `a100_40gb` profile auto-selects `GPTQ-Int4` (W4A16 Marlin) and targets `-gencode arch=compute_80,code=sm_80`.
  - **Supported profiles**: `a100_40gb` (`sm_80`), `a100_80gb` (`sm_80`, 2,039 GB/s HBM2e), and `h100_80gb` (`sm_90a`, 3,350 GB/s HBM3, native FP8). `setup.py` and `remote/bootstrap_remote.sh` auto-detect the live GPU's compute capability at build time.
- **Single-GPU Serving (`TP=1`)**: All profiles and CUDA kernels assume single-GPU deployment (`--tensor-parallel-size 1`) with no NVLink/all-reduce communication path.
- **Measured Remote Host Stack**: Linux x86_64 (12 vCPU Intel Xeon @ 2.20 GHz, 83 GiB host RAM), NVIDIA Driver `580.82.07`, **CUDA 13.0 (`nvcc 13.0.88`)**, **PyTorch `2.14.0+cu130`** (requires `-std=c++20`), **vLLM `0.35.0`**, **Triton `3.8.0`**.
- **Local Machine**: macOS/Linux CPU-only environment (no local CUDA required; `setup.py` automatically skips `csrc/` compilation when `CUDA_HOME` is absent or `CUSTOM_INFER_BUILD_CUDA=0`).
- **Workload & Numerical Assumptions**:
  - **Text-only default**: `a100_40gb.env` sets `LANGUAGE_MODEL_ONLY=1` (`--language-model-only`), dropping the 27-layer ViT vision encoder to reclaim VRAM and unlock vLLM's fused QK-RMSNorm + partial NeoX RoPE path. Set `LANGUAGE_MODEL_ONLY=0` if multimodal image inputs are needed.
  - **GDN Fast-Path Geometry**: Specialized `csrc/` kernels target `head_k_dim=128`, `head_v_dim=128`, BF16/FP16 activations, and FP32/FP16/BF16 recurrent state (`--mamba-ssm-cache-dtype float16` halves state traffic with FP32 register math); any non-matching shape or dtype automatically falls back to stock vLLM/Triton kernels.

---

## Optimization Results & Findings (NVIDIA A100-SXM4-40GB)

### Summary

Profiling stock **vLLM 0.35.0** serving `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` on an **A100-SXM4-40GB** (`sm_80`, 108 SMs, 1,555 GB/s HBM2, 40 MB L2, CUDA 13.0) revealed four major hardware bottlenecks: (1) 30 of 40 layers are Gated DeltaNet (`GDN_ATTN`) linear-attention layers storing FP32 recurrent state (`60 MB/req`, reading + writing `2.0 GB/step` at `B=16`) without vLLM's fused CUDA GDN kernel built in the wheel; (2) the 27-layer ViT vision encoder and 16k encoder cache loaded unconditionally, blocking vLLM's text-only fused QK-RMSNorm + partial NeoX RoPE path; (3) the default `gpu_memory_utilization=0.90` cap left 2.42 GiB of VRAM idle out of the KV cache; and (4) the checkpoint's built-in 1-layer Multi-Token Prediction (`mtp_num_hidden_layers=1`) head was unused despite single-stream decode being strictly weight-bandwidth bound (~3.5 GB/token, including a 1.02 GB BF16 `lm_head`).

To solve this without sacrificing vLLM's continuous batching, paged KV cache, or breakable CUDA graphs, we refactored the repo into a hybrid **bare-metal CUDA plugin + hardware-profiled vLLM** stack: compiling native `sm_80` CUDA C++/PTX kernels (zero-smem, zero-barrier GDN decode with L2-localized `(NV, HV, N)` grid, 2-row software-pipelined streaming, and 16-lane 128-bit `uint4` FP16/BF16 half-warps; half-warp `uint4` `RMSNormGated`; single-pass `H=2048` MoE combine + RMSNorm; and PTX `lop3.b32` Split-K W4A16 GEMV — all verified **210/210** passing with **0 register spills** and CUDA-Graph capture/replay), paired with `--mamba-ssm-cache-dtype float16` (FP16 storage + FP32 register math, halving GDN state HBM2 traffic so `B=16` fits inside A100's 40 MB L2), `--language-model-only`, reclaimed KV cache VRAM (`10.15 -> 15.05 GiB`, **+48.3%**), and native MTP self-speculation (`num_speculative_tokens=3`). On a controlled apples-to-apples benchmark (`benchmarks/prompts.jsonl`, 130 prompts, mean 589 / max 3,939 input tokens, 256 max output tokens), **output throughput jumped +39% to +60% across every concurrency level (`C=1..16`)**, decode TPOT sped up **1.52×–1.85×**, E2E p50 latency dropped **33%–39%**, and engine warmup time fell **2.79×** (`275s -> 98.5s`).

### Controlled Apples-to-Apples Benchmark (`benchmarks/prompts.jsonl`, Warm Steady-State)

| Concurrency | Stock vLLM Out tok/s | Optimized (`custom`) Out tok/s | Throughput Gain | Total tok/s (Stock → Opt) | Decode TPOT (Stock → Opt) | TTFT p50 (Stock → Opt) | E2E p50 (Stock → Opt) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 126.3 | **202.3** | **+60.2% (1.60×)** | 438.1 → **711.2** | 6.94 → **3.98 ms** (**1.74×**) | 195.6 → 208.1 ms | 1.98 → **1.26 s** (-36%) |
| **4** | 351.2 | **520.8** | **+48.3% (1.48×)** | 1,403.0 → **2,076.5** | 9.01 → **5.62 ms** (**1.60×**) | 284.9 → 312.8 ms | 2.57 → **1.70 s** (-34%) |
| **8** | 599.5 | **847.6** | **+41.4% (1.41×)** | 2,104.0 → **2,936.4** | 10.41 → **6.82 ms** (**1.52×**) | 437.5 → **347.2 ms** (-21%) | 3.10 → **1.90 s** (-39%) |
| **16** | 1,030.3 | **1,435.6** | **+39.3% (1.39×)** | 3,294.6 → **4,590.7** | 12.77 → **8.11 ms** (**1.57×**) | 501.5 → **423.0 ms** (-16%) | 3.76 → **2.52 s** (-33%) |

### High-Context Coding Test (`custom` Mode Only, 21K–30K Token Codebase Prompts)

To verify realistic agentic coding contexts near the 32K server limit (without an apples-to-apples stock rerun), we ran real-codebase prompts from this repo (`min=20,908`, **`mean=25,264`**, `max=29,618` input tokens; `max_tokens=512`; `thinking=off`; 4 requests/level) on the live optimized A100-40GB server (`benchmarks/exp01_custom_high_ctx_coding.json`):

| Concurrency | Input Tokens (min / mean / max) | Out tok/s | Total tok/s | Per-User tok/s | Decode TPOT | TTFT p50 | E2E p50 |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1** *(cold prefill)* | 20,908 / 25,264 / 29,618 | **81.4** | **4,098.6** | 82.2 | **8.92 ms** (~112 tok/s decode) | 1,752.8 ms | 6.18 s |
| **4** *(warm prefix)* | 20,908 / 25,264 / 29,618 | **321.6** | **16,189.4** | **87.0** | **10.55 ms** (~95 tok/s decode) | **509.2 ms** | 5.84 s |

All 4 concurrent 21K–30K token coding streams completed cleanly with zero OOMs (~101K total input tokens/batch) and prefix caching cut 25K-token TTFT from `1.75 s` to `509 ms`.

### Public Benchmarks vs. This Setup (`Qwen3.5-35B-A3B`)

> **Disclaimer**: Publicly reported numbers below are **not** apples-to-apples comparisons — they come from heterogeneous sources with **unmatched context windows, prompt distributions, output lengths, batch sizes, serving engines, quantization formats, and hardware**. Treat this table as a rough ecosystem reference only, not a controlled head-to-head benchmark.

| Platform / Hardware | Precision / Engine | Single-Stream (`C=1`) | High-Concurrency Aggregate | Notes |
| :--- | :--- |---:|---:| :--- |
| **Alibaba Model Studio / Puter API** | Cloud FP8 / BF16 | ~130 – 154 tok/s | — | Managed hosted API endpoints |
| **DeepInfra / Novita / GMI (H100 / H200)** | Cloud FP8 (vLLM / SGLang) | ~175 – 190 tok/s | — | Fast serverless FP8 APIs |
| **RTX 4090 (24 GB, 1,008 GB/s)** | Q4_K_M (`llama.cpp`) | ~100 – 140 tok/s | N/A (VRAM-bound) | ~21.4 GB weights leaves slim KV headroom |
| **RTX 5090 (32 GB, 1,792 GB/s)** | Q4 / Q5 (`llama.cpp` / custom) | ~140 – 350 tok/s | Low batch | Higher GDDR7 BW than A100-40GB (1,555 GB/s) |
| **Enterprise vLLM (H100 / multi-GPU)** | FP8 (`vllm bench serve`) | ~150 – 190 tok/s | ~1,740+ tok/s (`C=32`) | Standard random-dataset serving |
| **This Repo — Stock vLLM (A100-40GB)** | GPTQ-Int4 (vLLM 0.35) | **126.3 tok/s** (`6.94 ms` TPOT) | **1,030.3 tok/s** (`C=16`) | Controlled `prompts.jsonl` (mean 589 in / 256 out) |
| **This Repo — `custom` (A100-40GB)** | **GPTQ-Int4 + SM80 CUDA v2 + FP16 GDN + MTP** | **202.3 tok/s** (`3.98 ms` TPOT ≈ 251 tok/s decode) | **1,435.6 tok/s** (`C=16`, **4,591 tot tok/s**) | Controlled `prompts.jsonl` (mean 589 in / 256 out) |
| **This Repo — `custom` High-Ctx (A100-40GB)** | **Same `custom` stack** | **81.4 tok/s** (`8.92 ms` TPOT ≈ 112 tok/s decode) | **321.6 tok/s** (`C=4`, **16,189 tot tok/s**) | 21K–30K input tokens (mean 25,264 in / 512 out) |

### Key Engineering Findings

- **CUDA-Graph kernel profiling catches real SM80 bottlenecks**: Eager PyTorch timing hides sub-30 µs kernels behind host launch latency. Measuring inside 50-replay CUDA Graphs (`tests/bench_vs_vllm_graph.py`) exposed L2 cache thrashing from sequence-major grid order and 4× CTA over-launching in v1 `fused_gdn_decode.cu`; fixing grid locality, 2-row software pipelining, and 128-bit `uint4` half-warps accelerated our GDN kernel **2.28×** (`47.8 -> 21.0 µs` at `B=16`, **1,619 GB/s** via L2; `rmsnorm_gated_g128` beats stock vLLM by **1.04×–1.06×**).
- **FP16 GDN state (`--mamba-ssm-cache-dtype float16`) with FP32 math is a huge win on hybrid models**: Halving per-request state (`60 -> 30 MB`) cut `B=16` GDN kernel time by **2.9×** (fitting cleanly inside A100's 40 MB L2 cache) while keeping FP32 recurrence math inside registers.
- **Native MTP (`num_speculative_tokens=3`) pays off across C=1–16 on sparse MoE**: Streaming the ~3.5 GB active weights (and 1.02 GB BF16 `lm_head`) once across 4 candidate tokens boosted decode speed by **1.52×–1.85×** across both single-stream and 16-way concurrent traffic.
- **Full experiment log, cold-run tables, and raw JSON snapshots**: See [`benchmarks/experiment_log.md`](benchmarks/experiment_log.md).

---

## Repository Architecture

```text
custom-model-inferencing/
├── pyproject.toml / setup.py       # Python package + auto-arch nvcc CUDA build + vllm.general_plugins hook
├── configs/profiles/               # Hardware profiles: a100_40gb.env, a100_80gb.env, h100_80gb.env
├── csrc/                           # Bare-metal SM80/SM90 CUDA C++ / PTX kernels + TORCH_LIBRARY bindings
│   ├── include/                    # cuda_compat.cuh (vector loads, warp/half-warp shuffles, cp.async), ptx_dequant.cuh
│   ├── kernels/                    # fused_gdn_decode.cu, fused_rmsnorm_gated.cu, fused_moe_combine.cu, sm80_w4a16_gemv.cu
│   └── bindings.cpp                # CUDA-graph-safe TORCH_LIBRARY + Meta/FakeTensor registrations
├── src/custom_infer/               # Hardware detection, ops/ wrappers, plugin/register.py, CLI, MCP, bench/
├── remote/                         # bootstrap_remote.sh (remote nvcc compile), start_vllm.sh (mode/profile launcher)
├── scripts/                        # colab_ctl.sh, adopt_session.py, run_load_test.sh
├── tests/                          # test_correctness.py (210 GPU/CUDA-Graph tests), test_microbench.py, bench_vs_vllm_graph.py
├── benchmarks/                     # prompts.jsonl, experiment_log.md, raw JSON benchmark snapshots
└── client.py / load_test.py / qwen_mcp_server.py  # Backwards-compatible root shims
```

---

## 1. Authenticate Google Colab (one-time)

Sign in with your Google AI Ultra account:

```bash
./.venv/bin/colab usage
```

This opens a browser OAuth flow and caches credentials in your macOS Keychain.

## 2. Deploy, Compile CUDA Kernels & Start vLLM

```bash
./scripts/colab_ctl.sh start            # Adopt/create Colab GPU, start vLLM, open SSH tunnel
./scripts/colab_ctl.sh deploy 1         # Bundle repo, sync to Colab, compile csrc/ for detected SM arch
./scripts/colab_ctl.sh restart custom   # Relaunch in mode: baseline | custom_only | tuned | custom
```

### Lifecycle & Verification Commands

```bash
./scripts/colab_ctl.sh status           # Check Colab session, tunnel, and vLLM health
./scripts/colab_ctl.sh logs 80          # Tail remote /tmp/vllm.log
./scripts/colab_ctl.sh tunnel           # Reopen local SSH port forward if needed
./scripts/colab_ctl.sh test-kernels     # Run 210 CUDA numerical & CUDA-Graph tests on remote GPU
./scripts/colab_ctl.sh bench-graph      # Run CUDA-Graph head-to-head kernel bench vs stock vLLM
./scripts/colab_ctl.sh usage            # Check remaining Colab Compute Units & burn rate
./scripts/colab_ctl.sh stop             # Close tunnel & terminate Colab runtime (stops CCU burn)
```

### Load Testing & Experiment Loop

```bash
./scripts/run_load_test.sh sweep        # Run concurrency=1,4,8,16 sweep against live endpoint
PYTHONPATH=src ./.venv/bin/python -m custom_infer.bench.loop \
  --name exp02_my_change \
  --hypothesis "Describe expected speedup" \
  --changes "Exact flags/kernel changes"
```

## 3. Run Inference from Python / CLI

```bash
./.venv/bin/python client.py "Write a fast Python merge sort."
./.venv/bin/python client.py --no-thinking --stream "Give me 3 tips for GPU profiling."
```

## 4. Register the MCP Server

Merge `mcp_config.example.json` into `~/.gemini/config/mcp_config.json` (for Antigravity) or your MCP client's config file:

```json
{
  "mcpServers": {
    "qwen35-colab": {
      "command": "/path/to/custom-model-inferencing/.venv/bin/python",
      "args": ["/path/to/custom-model-inferencing/qwen_mcp_server.py"],
      "env": {
        "QWEN_API_BASE": "http://127.0.0.1:8000/v1",
        "QWEN_MODEL": "Qwen/Qwen3.5-35B-A3B-FP8"
      }
    }
  }
}
```

### Exposed MCP Tools
- `qwen_chat` — Run single- or multi-turn inference (`prompt`, `system_prompt`, `messages`, `temperature`, `max_tokens`, `enable_thinking`, `include_reasoning`).
- `qwen_status` — Verify vLLM health, loaded model, and tunnel state.
- `qwen_server_logs` — Tail `/tmp/vllm.log` on the Colab runtime.
- `qwen_reconnect_tunnel` — Reopen the `localhost:8000` SSH tunnel.
- `qwen_colab_usage` — Check Colab Compute Unit balance & burn rate.
- `qwen_stop_server` — Tear down the tunnel and stop the Colab runtime.
