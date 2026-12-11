"""Calibrated OpenAI-compatible inference simulator for zero-cost local development.

Simulates real GPU / implementation latency and concurrency scaling profiles
(TTFT, TPOT, concurrency slope) over Starlette + Uvicorn so the control plane UI,
traffic splitting, shadowing, playground, and concurrency load tests can run
end-to-end on macOS without spending Colab Compute Units.

CLI usage:
    python -m custom_infer.deploy.simulator \\
        --port 8001 \\
        --impl-key qwen35_35b_a3b/vllm_stock \\
        --hardware a100_40gb
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import hashlib
import json
import math
import os
import random
import re
import time
from typing import Any, AsyncIterator
from uuid import uuid4

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route


# Calibrated defaults matching real A100 40GB benchmarks (exp00 stock vs exp01 custom_a)
DEFAULT_SIM_PROFILES: dict[str, dict[str, float]] = {
    "vllm_stock": {
        "ttft_ms": 196.0,
        "tpot_ms": 6.94,
        "concurrency_slope": 0.42,
    },
    "custom_a": {
        "ttft_ms": 208.0,
        "tpot_ms": 3.98,
        "concurrency_slope": 0.27,
    },
}


def resolve_default_sim_profile(impl_key: str) -> dict[str, float]:
    """Return calibrated default (ttft_ms, tpot_ms, concurrency_slope) for an impl_key."""
    impl_id = impl_key.split("/")[-1] if "/" in impl_key else impl_key
    if impl_id in DEFAULT_SIM_PROFILES:
        return dict(DEFAULT_SIM_PROFILES[impl_id])
    if "custom" in impl_id.lower():
        return dict(DEFAULT_SIM_PROFILES["custom_a"])
    return dict(DEFAULT_SIM_PROFILES["vllm_stock"])


def resolve_speed_scale(explicit: float | None = None) -> float:
    """Resolve simulator time scaling factor (env CUSTOM_INFER_SIM_SCALE or 0.15)."""
    if explicit is not None:
        return max(0.001, float(explicit))
    raw = os.environ.get("CUSTOM_INFER_SIM_SCALE", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return max(0.001, val)
        except ValueError:
            pass
    return 0.15


@dataclass
class SimulatorState:
    impl_key: str
    impl_id: str
    served_model_id: str
    hardware_target: str
    ttft_ms: float
    tpot_ms: float
    concurrency_slope: float
    speed_scale: float
    jitter: float = 0.05
    in_flight: int = 0
    total_requests: int = 0
    created_ts: int = 0

    def effective_ttft_ms(self, rng: random.Random) -> float:
        c = max(1, self.in_flight)
        # Prefill queuing scales modestly with active concurrency
        factor = 1.0 + self.concurrency_slope * 0.35 * math.log2(c)
        noise = 1.0 + rng.uniform(-self.jitter, self.jitter)
        return max(1.0, self.ttft_ms * factor * noise)

    def effective_tpot_ms(self, rng: random.Random) -> float:
        c = max(1, self.in_flight)
        # Memory-bandwidth bound decode scales with active batch concurrency
        factor = 1.0 + self.concurrency_slope * math.log2(c)
        noise = 1.0 + rng.uniform(-self.jitter, self.jitter)
        return max(0.2, self.tpot_ms * factor * noise)


# ---------------------------------------------------------------------------
# Deterministic, Prompt-Aware Engineering Prose Generation
# ---------------------------------------------------------------------------

_TOPIC_SECTIONS: list[tuple[tuple[str, ...], str]] = [
    (
        ("moe", "mixture", "expert", "router", "routing", "topk", "combine"),
        (
            "Mixture-of-Experts (MoE) architectures decouple total parameter capacity from per-token "
            "FLOPs by activating only a sparse subset of feed-forward experts per token (for Qwen3.5-35B-A3B, "
            "8 of 256 routed experts plus 1 shared expert, totaling ~3B active parameters).\n\n"
            "Key serving considerations on SM80/SM90 GPUs:\n"
            "1. Decode is strictly HBM-bandwidth bound: loading Int4/FP8 weights for active experts dominates "
            "step latency, so fused W4A16 GEMV and single-pass weighted MoE combine kernels eliminate redundant "
            "global memory round-trips.\n"
            "2. Token-to-expert routing introduces load skew at low batch sizes (C=1..8); CUDA Graph capture "
            "removes Python dispatch overhead across all 40 decoder layers.\n"
            "3. Expert parallelism and quantized KV/SSM caches keep working sets well inside 40 GB VRAM."
        ),
    ),
    (
        ("cuda", "kernel", "triton", "hbm", "roofline", "sm80", "sm90", "gdn", "gemv", "rmsnorm"),
        (
            "Custom SM80 CUDA kernels target the HBM2 bandwidth ceiling (~1,555 GB/s on A100 40GB) where "
            "auto-regressive decode spends >85% of wall-clock time.\n\n"
            "Core optimization levers:\n"
            "- Fused Gated DeltaNet (GDN) recurrence: keeps recurrent state tiles in registers/shared memory "
            "and fuses SiLU gating + state update into one pass, eliminating intermediate HBM writes.\n"
            "- Fused RMSNormGated + W4A16 GEMV: amortizes weight dequantization inside warp-level reductions "
            "with vectorized 128-bit loads (`ld.global.v4`).\n"
            "- Zero-copy MoE weighted combine: accumulates routed expert outputs directly into the residual "
            "stream without allocating temporary FP16 staging buffers.\n"
            "Measured together under CUDA Graphs, these reduce decode TPOT from ~6.94 ms to ~3.98 ms at C=1."
        ),
    ),
    (
        ("vllm", "kv", "cache", "mtp", "speculative", "prefill", "decode", "throughput", "latency", "tpot", "ttft"),
        (
            "Serving hybrid linear-attention + sparse-MoE models in vLLM requires aligning memory layout, "
            "batching, and speculative decoding with hardware limits.\n\n"
            "Recommended serving checklist:\n"
            "1. Prefix caching (`--enable-prefix-caching`) cuts repeated system-prompt TTFT significantly.\n"
            "2. FP16 Mamba/GDN SSM cache dtype avoids FP32 bandwidth inflation during long-context decode.\n"
            "3. Multi-Token Prediction (MTP) speculative decoding drafts 2-3 tokens per forward pass, "
            "converting memory-bound decode steps into higher-arithmetic-intensity verification steps.\n"
            "4. Monitor TTFT p95 and TPOT mean across concurrency levels C=1, 4, 8, 16 to verify that "
            "throughput gains do not regress tail latency."
        ),
    ),
    (
        ("shadow", "canary", "split", "traffic", "gateway", "rollout", "ab", "a/b", "deploy"),
        (
            "Progressive delivery for custom inference kernels relies on decoupling logical model names "
            "from physical serving backends via an OpenAI-compatible gateway.\n\n"
            "Rollout workflow:\n"
            "- Dark-launch / Shadowing (0% user impact): mirror a configurable percentage of production "
            "prompts asynchronously to the candidate kernel endpoint and compare TTFT, TPOT, error rates, "
            "and token-count parity per trace ID.\n"
            "- Canary Traffic Splitting (e.g., 80% baseline / 20% candidate): shift live traffic gradually "
            "once shadow telemetry confirms lower TPOT and zero error-rate regression.\n"
            "- Instant Rollback: route weights update atomically in SQLite without restarting upstream vLLM workers."
        ),
    ),
    (
        ("python", "async", "code", "bug", "function", "refactor", "test", "api", "sql", "sse"),
        (
            "For low-overhead async Python inference services, avoid blocking the event loop and minimize "
            "per-chunk allocations along the hot streaming path.\n\n"
            "Engineering best practices:\n"
            "1. Reuse a single pooled `httpx.AsyncClient` with bounded connection limits instead of creating "
            "clients per request.\n"
            "2. Stream SSE frames incrementally and bound in-flight background shadow tasks with an "
            "`asyncio.Semaphore` so slow shadow endpoints never backpressure primary responses.\n"
            "3. Persist telemetry via batched or WAL-mode SQLite writes and keep per-token CPU work O(1) "
            "rather than re-scanning the accumulated response buffer on each chunk."
        ),
    ),
]

_FALLBACK_ENGINEERING_BODY = (
    "From an inference systems perspective, end-to-end serving quality depends on balancing Time-To-First-Token "
    "(TTFT), Time-Per-Output-Token (TPOT), and aggregate throughput under realistic concurrency.\n\n"
    "Key takeaways:\n"
    "1. Separate compute-bound prefill from bandwidth-bound decode when profiling bottlenecks and selecting "
    "quantization formats (GPTQ-Int4 vs FP8).\n"
    "2. Validate custom CUDA kernels against PyTorch reference outputs across edge shapes before enabling "
    "them behind traffic splits or shadow mirrors.\n"
    "3. Use reproducible concurrency sweeps (C=1, 4, 8, 16) with fixed prompt seeds to confirm that "
    "optimizations scale cleanly under load."
)

_EXTENDED_PARAGRAPHS: list[str] = [
    (
        "\n\nAdditional telemetry analysis: when scaling from C=1 to C=16 concurrent streams, HBM2 read "
        "amplification and KV/SSM cache reads determine the slope of TPOT degradation. Implementations "
        "with fused elementwise epilogues and narrower cache dtypes preserve higher per-request token "
        "rates while lifting aggregate cluster tok/s."
    ),
    (
        "\n\nOperational note: always pair latency percentiles (p50/p95/p99) with completion-token parity "
        "checks so faster decode never masks premature EOS stops, NaN logits, or numerical drift in "
        "quantized projections."
    ),
    (
        "\n\nVerification summary: continuous shadow sampling provides real-world prompt coverage beyond "
        "synthetic benchmarks, catching long-context edge cases, structured JSON formatting regressions, "
        "and reasoning-parser discrepancies before full traffic cutover."
    ),
]


def _extract_user_prompt(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = [
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                return " ".join(p for p in parts if p).strip()
    return "Analyze inference performance and serving architecture."


def _estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    total_chars = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total_chars += len(content) + 12
        else:
            total_chars += len(json.dumps(content, ensure_ascii=False)) + 12
    return max(8, int(round(total_chars / 3.8)))


def _tokenize_preserving_ws(text: str) -> list[str]:
    """Split text into realistic token-sized chunks preserving exact whitespace."""
    tokens = re.findall(r"\S+\s*|\n+", text)
    return tokens if tokens else [text]


def _build_deterministic_response(
    prompt: str,
    *,
    impl_id: str,
    hardware_target: str,
    max_tokens: int,
    enable_thinking: bool,
) -> tuple[list[str], list[str], str]:
    """Build deterministic (reasoning_tokens, content_tokens, finish_reason)."""
    prompt_lower = prompt.lower()
    snippet = " ".join(prompt.split())
    if len(snippet) > 90:
        snippet = snippet[:87].rstrip() + "..."

    body = _FALLBACK_ENGINEERING_BODY
    for keywords, section in _TOPIC_SECTIONS:
        if any(kw in prompt_lower for kw in keywords):
            body = section
            break

    # Deterministic variation seed from prompt text (same prompt => consistent token count across impls)
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    seed_int = int(digest[:8], 16)

    header = f"[impl={impl_id} | {hardware_target}] Regarding \"{snippet}\":\n\n"
    full_text = header + body

    # Extend text deterministically if max_tokens calls for a longer benchmark response
    target_tokens = max(1, int(max_tokens))
    # For moderate/large max_tokens, generate realistic length ~80-95% of max_tokens (up to 384)
    desired_min = min(target_tokens, max(24, int(target_tokens * (0.80 + (seed_int % 15) / 100.0))))
    desired_min = min(desired_min, 384)

    tokens = _tokenize_preserving_ws(full_text)
    para_idx = seed_int % len(_EXTENDED_PARAGRAPHS)
    while len(tokens) < desired_min:
        full_text += _EXTENDED_PARAGRAPHS[para_idx % len(_EXTENDED_PARAGRAPHS)]
        para_idx += 1
        tokens = _tokenize_preserving_ws(full_text)

    reasoning_tokens: list[str] = []
    if enable_thinking and target_tokens >= 16:
        reasoning_text = (
            f"Analyzing prompt intent ({snippet[:48]}). "
            f"Evaluating latency/throughput trade-offs on {hardware_target} ({impl_id}) "
            "and structuring a concise technical explanation."
        )
        r_tokens = _tokenize_preserving_ws(reasoning_text)
        max_reasoning = min(len(r_tokens), max(6, target_tokens // 4))
        reasoning_tokens = r_tokens[:max_reasoning]

    remaining_budget = max(1, target_tokens - len(reasoning_tokens))
    if len(tokens) > remaining_budget:
        content_tokens = tokens[:remaining_budget]
        finish_reason = "length"
    else:
        content_tokens = tokens
        finish_reason = "stop"

    return reasoning_tokens, content_tokens, finish_reason


# ---------------------------------------------------------------------------
# ASGI App Factory
# ---------------------------------------------------------------------------


def create_simulator_app(
    *,
    impl_key: str = "qwen35_35b_a3b/vllm_stock",
    served_model_id: str = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
    hardware_target: str = "a100_40gb",
    ttft_ms: float | None = None,
    tpot_ms: float | None = None,
    concurrency_slope: float | None = None,
    speed_scale: float | None = None,
    jitter: float = 0.05,
) -> Starlette:
    """Build a calibrated OpenAI-compatible Starlette ASGI simulator app."""
    defaults = resolve_default_sim_profile(impl_key)
    impl_id = impl_key.split("/")[-1] if "/" in impl_key else impl_key

    state = SimulatorState(
        impl_key=impl_key,
        impl_id=impl_id,
        served_model_id=served_model_id,
        hardware_target=hardware_target,
        ttft_ms=float(ttft_ms if ttft_ms is not None else defaults["ttft_ms"]),
        tpot_ms=float(tpot_ms if tpot_ms is not None else defaults["tpot_ms"]),
        concurrency_slope=float(
            concurrency_slope
            if concurrency_slope is not None
            else defaults["concurrency_slope"]
        ),
        speed_scale=resolve_speed_scale(speed_scale),
        jitter=max(0.0, float(jitter)),
        created_ts=int(time.time()),
    )

    async def health(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "impl_key": state.impl_key,
                "impl_id": state.impl_id,
                "hardware": state.hardware_target,
                "served_model_id": state.served_model_id,
                "in_flight": state.in_flight,
                "total_requests": state.total_requests,
                "sim_profile": {
                    "ttft_ms": state.ttft_ms,
                    "tpot_ms": state.tpot_ms,
                    "concurrency_slope": state.concurrency_slope,
                    "speed_scale": state.speed_scale,
                },
            }
        )

    async def list_models(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": state.served_model_id,
                        "object": "model",
                        "created": state.created_ts,
                        "owned_by": "custom-infer-simulator",
                        "root": state.served_model_id,
                        "meta": {
                            "impl_key": state.impl_key,
                            "impl_id": state.impl_id,
                            "hardware": state.hardware_target,
                        },
                    }
                ],
            }
        )

    async def chat_completions(request: Request) -> JSONResponse | StreamingResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
                status_code=400,
            )

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return JSONResponse(
                {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}},
                status_code=400,
            )

        raw_max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 128
        try:
            max_tokens = max(1, min(int(raw_max_tokens), 4096))
        except (TypeError, ValueError):
            max_tokens = 128

        stream = bool(body.get("stream", False))
        stream_options = body.get("stream_options") or {}
        include_usage = bool(
            isinstance(stream_options, dict) and stream_options.get("include_usage", False)
        )
        chat_template_kwargs = body.get("chat_template_kwargs") or {}
        enable_thinking = bool(
            isinstance(chat_template_kwargs, dict)
            and chat_template_kwargs.get("enable_thinking", False)
        )

        prompt = _extract_user_prompt(messages)
        prompt_tokens = _estimate_prompt_tokens(messages)
        reasoning_tokens, content_tokens, finish_reason = _build_deterministic_response(
            prompt,
            impl_id=state.impl_id,
            hardware_target=state.hardware_target,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
        )
        completion_tokens = len(reasoning_tokens) + len(content_tokens)
        completion_id = f"chatcmpl-sim-{uuid4().hex[:16]}"
        created = int(time.time())
        model_name = state.served_model_id
        rng = random.Random()

        if not stream:
            state.in_flight += 1
            state.total_requests += 1
            try:
                ttft_s = (state.effective_ttft_ms(rng) / 1000.0) * state.speed_scale
                tpot_s = (state.effective_tpot_ms(rng) / 1000.0) * state.speed_scale
                total_sleep_s = ttft_s + max(0, completion_tokens - 1) * tpot_s
                if total_sleep_s > 0:
                    await asyncio.sleep(total_sleep_s)
            finally:
                state.in_flight = max(0, state.in_flight - 1)

            message: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(content_tokens),
            }
            if reasoning_tokens:
                message["reasoning_content"] = "".join(reasoning_tokens)

            return JSONResponse(
                {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
            )

        async def sse_generator() -> AsyncIterator[bytes]:
            state.in_flight += 1
            state.total_requests += 1
            try:
                # 1. Calibrated TTFT delay
                ttft_s = (state.effective_ttft_ms(rng) / 1000.0) * state.speed_scale
                if ttft_s > 0:
                    await asyncio.sleep(ttft_s)

                # Build ordered stream items: (field_name, token_text)
                stream_items: list[tuple[str, str]] = [
                    ("reasoning_content", tok) for tok in reasoning_tokens
                ] + [("content", tok) for tok in content_tokens]

                # Deadline-based pacing preserves exact aggregate TPOT ratios
                # even when per-token scaled interval is sub-millisecond on macOS.
                decode_clock = time.perf_counter()
                cumulative_target_s = 0.0
                total_items = len(stream_items)

                for idx, (field_name, tok) in enumerate(stream_items):
                    if idx > 0:
                        step_s = (state.effective_tpot_ms(rng) / 1000.0) * state.speed_scale
                        cumulative_target_s += step_s
                        remaining = (decode_clock + cumulative_target_s) - time.perf_counter()
                        if remaining >= 0.0012:
                            await asyncio.sleep(remaining)
                        elif idx % 8 == 0:
                            await asyncio.sleep(0)

                    delta: dict[str, Any] = {field_name: tok}
                    if idx == 0:
                        delta["role"] = "assistant"

                    is_last = idx == total_items - 1
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": finish_reason if is_last else None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")

                # Ensure final wall-clock decode duration reflects target even if last tokens caught up
                final_rem = (decode_clock + cumulative_target_s) - time.perf_counter()
                if final_rem > 0.0005:
                    await asyncio.sleep(final_rem)

                if include_usage:
                    usage_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    }
                    yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n".encode("utf-8")

                yield b"data: [DONE]\n\n"
            finally:
                state.in_flight = max(0, state.in_flight - 1)

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", list_models, methods=["GET"]),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        ]
    )
    app.state.simulator = state
    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a calibrated OpenAI-compatible inference simulator server."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8001, help="Bind port (default: 8001)")
    parser.add_argument(
        "--impl-key",
        default="qwen35_35b_a3b/vllm_stock",
        help="Implementation key (<model_id>/<impl_id>)",
    )
    parser.add_argument(
        "--served-model-id",
        default="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
        help="OpenAI model ID advertised on /v1/models",
    )
    parser.add_argument(
        "--hardware",
        default="a100_40gb",
        help="Simulated hardware target (default: a100_40gb)",
    )
    parser.add_argument("--ttft-ms", type=float, default=None, help="Override base TTFT (ms)")
    parser.add_argument("--tpot-ms", type=float, default=None, help="Override base TPOT (ms)")
    parser.add_argument(
        "--concurrency-slope",
        type=float,
        default=None,
        help="Override concurrency scaling slope",
    )
    parser.add_argument(
        "--speed-scale",
        type=float,
        default=None,
        help="Override time scaling factor (default: CUSTOM_INFER_SIM_SCALE or 0.15)",
    )
    parser.add_argument(
        "--log-level",
        default="warning",
        choices=["critical", "error", "warning", "info", "debug"],
    )
    args = parser.parse_args()

    import uvicorn

    app = create_simulator_app(
        impl_key=args.impl_key,
        served_model_id=args.served_model_id,
        hardware_target=args.hardware,
        ttft_ms=args.ttft_ms,
        tpot_ms=args.tpot_ms,
        concurrency_slope=args.concurrency_slope,
        speed_scale=args.speed_scale,
    )
    sim: SimulatorState = app.state.simulator
    print(
        f"[simulator] serving {sim.impl_key} ({sim.hardware_target}) on "
        f"http://{args.host}:{args.port}/v1 "
        f"(ttft={sim.ttft_ms:.1f}ms, tpot={sim.tpot_ms:.2f}ms, "
        f"slope={sim.concurrency_slope:.2f}, scale={sim.speed_scale:.3f})",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
