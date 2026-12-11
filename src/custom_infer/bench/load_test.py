#!/usr/bin/env python3
"""Async SSE throughput load tester for OpenAI-compatible vLLM servers."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import httpx

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    HAS_RICH = True
except ImportError:  # pragma: no cover - tested via explicit fallback toggle
    HAS_RICH = False


DEFAULT_BASE_URL = os.environ.get("QWEN_API_BASE", "http://127.0.0.1:8000/v1")
DEFAULT_API_KEY = os.environ.get("QWEN_API_KEY", "EMPTY")
DEFAULT_MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen3.5-35B-A3B-FP8")
DEFAULT_SWEEP_CONCURRENCY = [1, 4, 8]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_PATH = REPO_ROOT / "benchmarks" / "prompts.jsonl"

ALL_PROFILES: tuple[str, ...] = (
    "short",
    "medium",
    "long",
    "xlarge",
    "multiturn",
    "shared_prefix",
)
MIXED_PROFILES: tuple[str, ...] = (
    "short",
    "medium",
    "long",
    "xlarge",
    "multiturn",
)
# Realistic mixed traffic blend weighted across short, medium, long, multiturn, and xlarge.
MIXED_PROFILE_CYCLE: tuple[str, ...] = (
    "short",
    "medium",
    "long",
    "multiturn",
    "short",
    "medium",
    "xlarge",
    "short",
    "medium",
    "long",
    "multiturn",
    "medium",
)
KNOWN_DOMAINS: tuple[str, ...] = (
    "coding",
    "systems",
    "data_ml",
    "reasoning",
    "extraction",
    "writing",
    "rag",
)


# Diverse prompts with distinct prefixes so vLLM automatic prefix caching does not
# artificially collapse unrelated requests into identical KV prefixes.
SHORT_PROMPTS: list[str] = [
    "Explain why TCP uses a three-way handshake instead of two messages.",
    "Compare B-trees and LSM-trees for write-heavy time-series workloads.",
    "How does FP8 quantization affect Transformer linear layers during inference?",
    "Summarize the difference between cooperative and preemptive multitasking.",
    "What causes false sharing across CPU cache lines, and how do you fix it?",
    "Describe how consistent hashing minimizes key movement when nodes join.",
    "Why do Mixture-of-Experts models improve inference FLOPs per token?",
    "Give three practical pitfalls when tuning PostgreSQL autovacuum.",
    "Outline how HTTP/3 solves head-of-line blocking compared to HTTP/2.",
    "When should you prefer an arena allocator over general-purpose malloc?",
    "Contrast optimistic and pessimistic concurrency control in databases.",
    "How does paged attention reduce KV-cache memory fragmentation in vLLM?",
    "List four ways Linux epoll differs from POSIX select.",
    "Why does tail latency amplify in fan-out microservice architectures?",
    "Explain the role of rotary positional embeddings in long-context LLMs.",
    "What makes Raft leader election safe during asymmetric network partitions?",
]

MEDIUM_PROMPTS: list[str] = [
    (
        "Design a rate-limiting middleware for a multi-tenant inference gateway serving "
        "both token-per-minute and request-per-second quotas. Cover the data structure "
        "choices (sliding window log vs. token bucket), how you synchronize limits across "
        "four stateless API replicas with Redis, what happens when Redis latency spikes "
        "above 30 ms, and how streaming responses reconcile estimated vs. actual output "
        "tokens once a completion finishes."
    ),
    (
        "A Python asyncio service processing 2,000 concurrent WebSocket connections "
        "experiences periodic 400 ms event-loop stalls every two minutes while CPU usage "
        "sits at 35%. Walk through a systematic diagnostic plan covering GC pauses, "
        "blocking DNS or TLS handshakes, synchronous JSON serialization, and executor "
        "starvation. Include the concrete metrics and profiling tools you would inspect first."
    ),
    (
        "Review the trade-offs between continuous batching, chunked prefill, and "
        "disaggregated prefill/decode pools for serving a 35B sparse MoE model on an "
        "H100 GPU. Explain how each technique alters TTFT, TPOT, GPU memory bandwidth "
        "utilization, and scheduler complexity when traffic alternates between 50-token "
        "chat turns and 12k-token document summaries."
    ),
    (
        "Write a concise migration strategy for moving a 4 TB PostgreSQL orders table "
        "from a single unpartitioned heap to monthly range partitions with zero downtime "
        "and under 200 ms p99 write latency. Address dual writes or logical replication, "
        "foreign-key constraints, backfilling historical rows without exhausting WAL "
        "bandwidth, and cutover verification checks."
    ),
    (
        "Analyze how speculative decoding interacts with high-concurrency batching. "
        "Explain why draft-model verification delivers big speedups at batch size 1 but "
        "can regress throughput when compute becomes saturated, and describe an adaptive "
        "controller that dynamically enables or disables speculation based on queue depth."
    ),
    (
        "You are debugging a distributed key-value store that occasionally returns stale "
        "reads immediately after a client receives a successful write acknowledgement. "
        "The cluster uses 3-way quorum replication (W=2, R=2) with asynchronous read "
        "repair. Detail three distinct root causes—covering clock skew, partial quorum "
        "rollbacks, and client retry routing—and propose targeted fixes for each."
    ),
    (
        "Compare three serialization formats—Protobuf, FlatBuffers, and Apache Arrow—"
        "for an internal telemetry pipeline ingesting 150 MB/s of structured spans and "
        "exporting analytical batches to Parquet. Evaluate wire size, zero-copy parsing, "
        "schema evolution rules, and Python/Rust interop overhead."
    ),
    (
        "Propose a benchmark methodology for evaluating LLM coding assistants on real "
        "repository maintenance tasks rather than isolated algorithm puzzles. Specify "
        "task construction, deterministic sandboxed test execution, contamination "
        "controls, cost-per-resolved-issue accounting, and statistical significance tests."
    ),
    (
        "Explain how Linux cgroups v2 memory.high, memory.max, and PSI (Pressure Stall "
        "Information) work together to protect latency-sensitive containers on a shared "
        "host. Contrast kernel OOM-killer behavior with proactive userspace shedding when "
        "an adjacent batch job triggers sudden page-cache growth."
    ),
    (
        "Architect a deterministic replay system for a real-time order-matching engine. "
        "Detail how incoming network frames are sequenced, how non-deterministic inputs "
        "(wall clocks, random seeds, config reloads) are captured in an append-only "
        "journal, and how you verify bit-for-bit identical state transitions after a "
        "compiler upgrade."
    ),
    (
        "Break down the mechanics of GPU warp divergence, shared-memory bank conflicts, "
        "and Tensor Core occupancy when writing a fused FP8 GEMM + SiLU kernel. Give "
        "concrete Nsight Compute counters you would check to tell whether the kernel is "
        "HBM bandwidth bound, L2 bound, or instruction-issue bound."
    ),
    (
        "Outline a security threat model for an MCP server that bridges a local coding "
        "agent to a remote GPU inference endpoint over an SSH tunnel. Address prompt "
        "injection via tool responses, localhost port-binding exposure, credential "
        "handling, unbounded token generation DoS, and audit logging."
    ),
]

LONG_PROMPTS: list[str] = [
    (
        "Incident Postmortem Analysis — Checkout Latency Regression (Region us-west-2)\n"
        "Background: At 14:12 UTC, p99 checkout API latency climbed from 180 ms to 4.8 s "
        "over six minutes while overall request volume rose only 12%. Error rates stayed "
        "below 0.4% until 14:19 UTC, when client retries caused a secondary surge.\n"
        "Observed telemetry:\n"
        "- Envoy ingress pool: upstream_rq_pending_overflow jumped from 0 to 1,420/min.\n"
        "- Payment service (Go 1.23, 24 pods): goroutine count rose from 900 to 18,500 "
        "per pod; CPU remained under 45%, heap grew 3.2x.\n"
        "- Fraud scoring gRPC service (Python + ONNX Runtime, 10 pods): CPU hit 99%, "
        "queue wait time averaged 2.9 s, model forward pass stayed flat at 14 ms.\n"
        "- Primary database: connection pool stayed below 40% utilization; no lock waits.\n"
        "- Recent deploy at 14:05 UTC: Fraud scoring enabled dynamic batching with "
        "max_batch_wait_ms=25 and max_batch_size=64, while payment service tightened "
        "per-attempt gRPC deadline from 1,500 ms to 350 ms with 3 immediate retries.\n"
        "- Secondary observation: Health probes shared the same worker thread pool as "
        "inference requests, causing Kubernetes to mark 3 fraud pods unready at 14:17 UTC.\n"
        "Task: Reconstruct the causal chain of this incident step by step. Identify the "
        "exact feedback loops that amplified a minor deploy change into a multi-minute "
        "brownout. Then provide (1) immediate mitigations to deploy within 30 minutes, "
        "(2) architectural changes to retries, deadlines, circuit breakers, and health "
        "probes, and (3) three load-test scenarios that would have caught this before "
        "production rollout."
    ),
    (
        "RFC Review — Hybrid Vector + Lexical Search Index for 80M Technical Documents\n"
        "Context: Our engineering knowledge base currently indexes 80 million chunks "
        "(average 380 tokens each) across design docs, runbooks, git commits, and issue "
        "threads. Queries must filter by ACL group IDs (users belong to 5-120 groups), "
        "repository, and recency, with a strict SLA of p95 <= 120 ms at 600 QPS.\n"
        "Current prototype:\n"
        "1. Dense embeddings: 1024-dim float16 vectors stored in HNSW (M=32, efConstruction=200, "
        "efSearch=128). Memory footprint is ~210 GB across 6 shards.\n"
        "2. Lexical index: BM25 inverted index in Tantivy, ~65 GB on NVMe SSD.\n"
        "3. Fusion: Reciprocal Rank Fusion over top-200 dense and top-200 lexical hits, "
        "followed by a cross-encoder reranker on top-40 candidates.\n"
        "Problems observed in shadow traffic:\n"
        "- Selective ACL filters (matching <0.5% of documents) cause HNSW post-filtering "
        "to return fewer than 10 results, while pre-filtering degrades recall and pushes "
        "p99 latency to 680 ms.\n"
        "- Incremental updates (40,000 chunk upserts/min during CI bursts) cause HNSW "
        "tombstone buildup and periodic compaction stalls.\n"
        "- Cross-encoder reranking consumes 72 ms on average because long chunks are not "
        "truncated consistently.\n"
        "Task: Critique this architecture in depth. Recommend concrete indexing changes "
        "(e.g., scalar/binary quantization, IVF-PQ vs. DiskANN/filtered HNSW, ACL-aware "
        "routing), an update/compaction design that avoids tail spikes, and a latency "
        "budget allocating milliseconds across every stage from query parsing to reranking."
    ),
    (
        "Systems Design Specification — Distributed Build Cache & Remote Execution Service\n"
        "Requirements: Support 1,800 developers and 4,000 CI runners executing C++, Rust, "
        "and Python builds across two cloud regions (us-east and eu-central). Peak upload "
        "throughput is 4.5 GB/s of content-addressed blobs (median blob 18 KB, p99 blob "
        "140 MB). Cache hit ratio must remain above 92% for incremental PR builds.\n"
        "Constraints:\n"
        "- Action cache lookups must complete in < 8 ms p95 within region.\n"
        "- Blob integrity must be verified via SHA-256 without stalling worker threads.\n"
        "- Cross-region replication should stay under 15% of total egress budget.\n"
        "- Poisoned cache artifacts from untrusted PR branches must never leak into "
        "release builds.\n"
        "- Hot blobs (compiler toolchains, standard headers, wheel packages) receive "
        "50,000 reads/min right after a base image update.\n"
        "Existing pain points: S3 direct access suffers high small-object PUT costs and "
        "429 throttling on hot prefixes; local NVMe caches lose 100% of state on spot "
        "instance preemption; gRPC ByteStream uploads stall when clients have asymmetric "
        "corporate VPN bandwidth.\n"
        "Task: Produce a complete storage and serving design covering tiered caching "
        "(RAM/NVMe/object store), small-blob packing vs. chunked deduplication, trust-domain "
        "isolation between PR and release caches, hotspot mitigation, garbage collection "
        "of unreferenced blobs, and key operational SLOs."
    ),
    (
        "Code & Performance Audit — Async Streaming Proxy in Python\n"
        "Scenario: A team built an internal OpenAI-compatible gateway in Python 3.12 using "
        "FastAPI and httpx to multiplex requests across four backend vLLM clusters.\n"
        "Observed issues under a 64-concurrency load test with 512-token streaming replies:\n"
        "1. Client-side TTFT adds 190 ms over direct vLLM access even though network RTT "
        "between gateway and vLLM is 0.6 ms.\n"
        "2. Throughput plateaus at 2,100 output tokens/sec across all four clusters, even "
        "though each cluster independently sustains 2,400 tokens/sec.\n"
        "3. Memory climbs steadily by 40 MB/min and never returns to baseline after traffic "
        "stops.\n"
        "Excerpts from the gateway implementation:\n"
        "- A new `httpx.AsyncClient()` is instantiated inside each request handler to set "
        "per-tenant timeout headers.\n"
        "- Streaming chunks are accumulated in a module-level `request_audit_buffer` list "
        "keyed by request_id and pruned only when the client reads the final `[DONE]` line "
        "(aborted streams are never removed).\n"
        "- Each SSE token triggers `json.loads`, Pydantic v2 model validation, regex PII "
        "redaction across the entire accumulated response string so far, and `json.dumps`.\n"
        "- Logging middleware calls `logging.info` synchronously to a rotating file handler "
        "on every chunk.\n"
        "Task: Quantify why each of these four patterns causes the observed latency, "
        "throughput ceiling, and memory leak. Provide refactored design patterns for each "
        "component (connection pooling, incremental streaming redaction, bounded cleanup on "
        "client disconnect, non-blocking structured logging) and estimate the expected "
        "improvement."
    ),
    (
        "Capacity Planning Exercise — Serving Qwen3.5-35B-A3B-FP8 on Single vs. Multi-GPU\n"
        "Workload profile for an enterprise developer copilot:\n"
        "- Traffic pattern: 70% interactive IDE completions (input 1,200 tokens, output 180 "
        "tokens, TTFT SLO <= 350 ms, TPOT SLO <= 20 ms/tok); 20% PR review summaries "
        "(input 6,500 tokens, output 600 tokens, TTFT SLO <= 2.0 s); 10% agentic reasoning "
        "turns with thinking enabled (input 3,000 tokens, output 1,800 tokens).\n"
        "- Diurnal curve: daytime peak is 4.5x nighttime baseline, with sudden 2-minute "
        "bursts at 1.8x peak when CI triggers automated review jobs.\n"
        "- Hardware options: Single H100 80GB SXM (FP8 weights ~20-35 GB leaving generous "
        "KV cache headroom) vs. 2x L40S 48GB with tensor parallelism.\n"
        "- Caching opportunity: IDE completions within the same repository share a 700-token "
        "system + repo-map prefix 65% of the time.\n"
        "Task: Build a structured capacity plan analyzing KV-cache memory sizing, prefix "
        "caching hit impact on prefill compute, concurrency sweet spots before TTFT violates "
        "the interactive SLO, priority queuing or traffic isolation between interactive IDE "
        "requests and batch PR reviews, and concrete benchmark experiments to validate the "
        "model before committing GPU reservations."
    ),
    (
        "Database Internals Deep Dive — Diagnosing Write Amplification & Tail Stalls\n"
        "Environment: A high-throughput telemetry ingestion cluster runs RocksDB-backed "
        "stateful stream processors on 16 NVMe nodes. Each node ingests 95,000 events/sec "
        "(average key 48 bytes, value 220 bytes), performs point lookups to enrich sessions, "
        "and expires keys via a custom compaction filter after 24 hours.\n"
        "Symptoms over a 72-hour soak test:\n"
        "- Write amplification climbs from 8x in hour 2 to 29x by hour 36.\n"
        "- Every 15 minutes, p999 ingestion latency spikes from 4 ms to 620 ms for 20 seconds.\n"
        "- NVMe utilization reads 88% while CPU sits at 52%.\n"
        "- Block cache hit rate drops from 91% to 63% after the first 24-hour TTL wave.\n"
        "- L0 file count periodically hits `level0_slowdown_writes_trigger=20`.\n"
        "Configuration highlights: 4 write buffers of 64 MB, `max_background_jobs=4`, "
        "leveled compaction with `target_file_size_base=64MB`, 10-bit bloom filters enabled "
        "on all levels, compression set to LZ4 on L0-L2 and ZSTD on bottommost level.\n"
        "Task: Diagnose why write amplification and L0 stalls worsen specifically after "
        "the 24-hour TTL expiration horizon kicks in. Recommend concrete tuning changes "
        "(compaction strategy, FIFO/TTL partitioning, subcompactions, rate limiting, bloom "
        "and block cache sizing) and explain the trade-offs of each change."
    ),
    (
        "Compiler & Runtime Engineering — Optimizing a Bytecode VM for Config Evaluation\n"
        "Background: A cloud deployment platform evaluates user-authored declarative "
        "configuration graphs (typically 15,000 to 80,000 AST nodes) on every pull request. "
        "The current tree-walking interpreter takes 2.4 seconds per evaluation, blocking "
        "interactive CLI feedback.\n"
        "Profile breakdown of the current interpreter:\n"
        "- 38% hash-table lookups for lexical scopes and record field access.\n"
        "- 27% heap allocations and reference-count traffic for short-lived strings and dicts.\n"
        "- 19% virtual dispatch / AST node enum matching.\n"
        "- 16% cycle detection and memoization overhead for lazy attributes.\n"
        "Constraints: Language semantics require deterministic evaluation order, exact "
        "source-span stack traces on runtime errors, strict memory limits (256 MB per "
        "sandbox), and zero unsafe JIT code generation (must run under W^X security policy).\n"
        "Task: Design a register-based or stack-based bytecode VM with inline caching or "
        "hidden-class field offsets that cuts evaluation time by 5-10x while preserving "
        "exact error spans and W^X compliance. Detail the value representation (NaN-boxing "
        "vs. tagged pointers), string interning, lazy thunk memoization, and a benchmark "
        "plan to verify no memory regressions."
    ),
    (
        "Networking & Reliability Review — Multi-Region Active-Active gRPC Mesh\n"
        "Architecture: Three regions (us-west, us-east, eu-central) serve stateless "
        "inference orchestration APIs backed by regional GPU pools. Global DNS routes users "
        "to the nearest healthy region, while an internal Envoy mesh allows cross-region "
        "spillover when local GPU queue depth exceeds a threshold.\n"
        "Failure mode observed during a us-east GPU driver upgrade:\n"
        "- 40% of us-east capacity went offline for maintenance.\n"
        "- Spillover redirected excess us-east requests to us-west (+65 ms RTT) and "
        "eu-central (+85 ms RTT).\n"
        "- Because spillover traffic lacked load-shedding priority tags, us-west queues "
        "filled and began spilling back to us-east and eu-central—triggering a global "
        "routing oscillation that degraded all three regions simultaneously.\n"
        "- Outlier detection evicted healthy spillover gateways because slow GPU queues "
        "exceeded the 500 ms upstream timeout.\n"
        "Task: Redesign the spillover and overload-control protocol to eliminate routing "
        "loops and cascading failure. Cover hop-count/spillover headers, adaptive concurrency "
        "limits, locality-weighted load balancing, separating overload 429/503 responses "
        "from outlier eviction, and chaos tests to validate regional brownouts."
    ),
]

UNIQUE_FRAMINGS: list[str] = [
    "From a production SRE perspective, ",
    "Focusing on measurable latency and memory bottlenecks, ",
    "With concrete numbers and failure edge cases, ",
    "Structured as an actionable engineering checklist, ",
    "Prioritizing simplicity and operational debuggability, ",
    "Comparing best-case vs. worst-case load behavior, ",
    "Written for a senior systems design review, ",
    "Emphasizing practical trade-offs over textbook theory, ",
]


@dataclass(frozen=True)
class PromptCase:
    id: str
    profile: str
    domain: str
    system: str | None
    messages: tuple[dict[str, str], ...]
    approx_input_tokens: int

    def to_api_messages(self) -> list[dict[str, str]]:
        api_msgs: list[dict[str, str]] = []
        if self.system:
            api_msgs.append({"role": "system", "content": self.system})
        for msg in self.messages:
            api_msgs.append({"role": msg["role"], "content": msg["content"]})
        return api_msgs


@dataclass
class DatasetInfo:
    source: str
    prompts: list[PromptCase]
    total_loaded: int
    used_fallback: bool = False
    domain_filter: str | None = None


@dataclass
class RequestResult:
    request_id: int
    profile: str
    success: bool
    error: str | None = None
    status_code: int | None = None
    latency_s: float = 0.0
    ttft_s: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    stream_chunks: int = 0
    reasoning_chars: int = 0
    content_chars: int = 0
    itls_s: list[float] = field(default_factory=list)
    usage_from_server: bool = False
    prompt_id: str = ""
    domain: str = ""
    approx_input_tokens: int = 0
    routed_endpoint_id: str | None = None
    routed_impl_id: str | None = None
    shadow_triggered: bool = False


@dataclass
class ConcurrencySummary:
    concurrency: int
    total_requests: int
    completed: int
    failed: int
    wall_time_s: float
    req_per_s: float
    output_tok_per_s: float
    total_tok_per_s: float
    per_req_output_tok_per_s_mean: float
    total_input_tokens: int
    total_output_tokens: int
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    ttft_p99_ms: float | None
    ttft_mean_ms: float | None
    tpot_mean_ms: float | None
    itl_mean_ms: float | None
    latency_p50_s: float | None
    latency_p95_s: float | None
    latency_p99_s: float | None
    latency_mean_s: float | None
    error_counts: dict[str, int] = field(default_factory=dict)
    routed_counts: dict[str, int] = field(default_factory=dict)
    shadow_triggered_count: int = 0


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile (0-100), returning None if empty."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, round(len(text) / 4))


def estimate_messages_tokens(messages: Sequence[dict[str, str]]) -> int:
    """Rough ~4 chars/token estimate across system + conversation messages."""
    total_chars = sum(len(m.get("content", "")) for m in messages if isinstance(m, dict))
    return _estimate_tokens("x" * total_chars) if total_chars > 0 else 0


def build_inline_dataset() -> list[PromptCase]:
    """Build fallback PromptCase list from inline SHORT/MEDIUM/LONG prompt banks."""
    cases: list[PromptCase] = []
    for prof, bank in (
        ("short", SHORT_PROMPTS),
        ("medium", MEDIUM_PROMPTS),
        ("long", LONG_PROMPTS),
    ):
        for idx, text in enumerate(bank, start=1):
            cases.append(
                PromptCase(
                    id=f"inline-{prof}-{idx:02d}",
                    profile=prof,
                    domain="systems",
                    system=None,
                    messages=({"role": "user", "content": text},),
                    approx_input_tokens=_estimate_tokens(text),
                )
            )
    return cases


def _format_dataset_source(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def load_prompt_dataset(
    dataset_path: str | Path | None = None,
    *,
    domain: str | None = None,
) -> DatasetInfo:
    """Load benchmark prompts from JSONL (default benchmarks/prompts.jsonl), with inline fallback."""
    explicit = dataset_path is not None
    target = Path(dataset_path).expanduser() if explicit else DEFAULT_DATASET_PATH

    if not target.exists():
        if explicit:
            raise FileNotFoundError(f"Dataset file not found: {target}")
        inline = build_inline_dataset()
        filtered = [p for p in inline if domain is None or p.domain == domain]
        if domain and not filtered:
            avail = sorted({p.domain for p in inline})
            raise ValueError(
                f"No prompts match --domain {domain!r} in inline fallback (available: {', '.join(avail)})."
            )
        return DatasetInfo(
            source="inline fallback",
            prompts=filtered,
            total_loaded=len(inline),
            used_fallback=True,
            domain_filter=domain,
        )

    all_cases: list[PromptCase] = []
    with target.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {target}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} of {target} must be a JSON object.")

            prof = obj.get("profile")
            raw_msgs = obj.get("messages")
            if not isinstance(prof, str) or not prof.strip():
                raise ValueError(f"Line {line_no} of {target} missing valid 'profile' string.")
            if not isinstance(raw_msgs, list) or not raw_msgs:
                raise ValueError(f"Line {line_no} of {target} missing non-empty 'messages' list.")

            norm_msgs: list[dict[str, str]] = []
            for m_idx, msg in enumerate(raw_msgs):
                if (
                    not isinstance(msg, dict)
                    or not isinstance(msg.get("role"), str)
                    or not isinstance(msg.get("content"), str)
                ):
                    raise ValueError(
                        f"Line {line_no} message[{m_idx}] of {target} must have string 'role' and 'content'."
                    )
                norm_msgs.append({"role": msg["role"], "content": msg["content"]})

            sys_val = obj.get("system")
            if sys_val is not None and not isinstance(sys_val, str):
                raise ValueError(f"Line {line_no} of {target} 'system' must be string or null.")

            pid = obj.get("id")
            if not isinstance(pid, str) or not pid.strip():
                pid = f"row-{line_no:04d}"

            dom = obj.get("domain")
            if not isinstance(dom, str) or not dom.strip():
                dom = "general"

            approx_tok = obj.get("approx_input_tokens")
            if not isinstance(approx_tok, int) or approx_tok <= 0:
                sys_chars = len(sys_val) if sys_val else 0
                msg_chars = sum(len(m["content"]) for m in norm_msgs)
                approx_tok = _estimate_tokens("x" * (sys_chars + msg_chars))

            all_cases.append(
                PromptCase(
                    id=pid.strip(),
                    profile=prof.strip(),
                    domain=dom.strip(),
                    system=sys_val,
                    messages=tuple(norm_msgs),
                    approx_input_tokens=approx_tok,
                )
            )

    if not all_cases:
        raise ValueError(f"Dataset file {target} contains no prompts.")

    filtered = [p for p in all_cases if domain is None or p.domain == domain]
    if domain and not filtered:
        avail = sorted({p.domain for p in all_cases})
        raise ValueError(
            f"No prompts match --domain {domain!r} in {target} (available: {', '.join(avail)})."
        )

    return DatasetInfo(
        source=_format_dataset_source(target),
        prompts=filtered,
        total_loaded=len(all_cases),
        used_fallback=False,
        domain_filter=domain,
    )


def _disambiguate_case(base: PromptCase, case_idx: int, cycle_num: int) -> PromptCase:
    """Prepend unique [Case #N] framing to the first user message when a non-shared_prefix bank wraps."""
    framing = UNIQUE_FRAMINGS[(cycle_num + case_idx) % len(UNIQUE_FRAMINGS)]
    prefix = f"[Case #{case_idx + 1}] {framing}"
    new_msgs: list[dict[str, str]] = []
    injected = False
    for msg in base.messages:
        if not injected and msg["role"] == "user":
            new_msgs.append({"role": msg["role"], "content": f"{prefix}{msg['content']}"})
            injected = True
        else:
            new_msgs.append({"role": msg["role"], "content": msg["content"]})
    if not injected and new_msgs:
        new_msgs[0] = {"role": new_msgs[0]["role"], "content": f"{prefix}{new_msgs[0]['content']}"}
    extra_toks = _estimate_tokens(prefix)
    return PromptCase(
        id=f"{base.id}#c{cycle_num + 1}",
        profile=base.profile,
        domain=base.domain,
        system=base.system,
        messages=tuple(new_msgs),
        approx_input_tokens=base.approx_input_tokens + extra_toks,
    )


def build_prompt_cases(
    profile: str,
    count: int,
    *,
    dataset: Sequence[PromptCase] | None = None,
    seed: int = 42,
) -> list[PromptCase]:
    """Select `count` PromptCase items for the requested profile without mutating shared_prefix prefixes."""
    cases = list(dataset) if dataset is not None else load_prompt_dataset().prompts
    rng = random.Random(seed)

    banks: dict[str, list[PromptCase]] = defaultdict(list)
    for case in cases:
        banks[case.profile].append(case)
    for bank in banks.values():
        rng.shuffle(bank)

    if profile == "mixed":
        profile_cycle = [p for p in MIXED_PROFILE_CYCLE if p in banks]
        if not profile_cycle:
            profile_cycle = sorted(banks.keys())
    elif profile == "all":
        ordered = [p for p in ALL_PROFILES if p in banks]
        extras = sorted(p for p in banks if p not in ALL_PROFILES)
        profile_cycle = ordered + extras
    elif profile in banks:
        profile_cycle = [profile]
    else:
        avail = ", ".join(sorted(banks.keys())) or "none"
        raise ValueError(
            f"Unsupported or unavailable prompt profile {profile!r} (available: {avail})."
        )

    usage_counters: dict[str, int] = defaultdict(int)
    selected: list[PromptCase] = []

    for idx in range(count):
        chosen = profile_cycle[idx % len(profile_cycle)]
        bank = banks[chosen]
        used = usage_counters[chosen]
        usage_counters[chosen] += 1

        base = bank[used % len(bank)]
        cycle_num = used // len(bank)

        # Never mutate shared_prefix prompts so vLLM automatic prefix caching hits remain intact.
        if cycle_num == 0 or chosen == "shared_prefix":
            selected.append(base)
        else:
            selected.append(_disambiguate_case(base, idx, cycle_num))

    return selected


def build_prompts(
    profile: str,
    count: int,
    seed: int = 42,
    *,
    dataset: Sequence[PromptCase] | None = None,
) -> list[tuple[str, str]]:
    """Backwards-compatible wrapper returning (profile_label, user_prompt_text) tuples."""
    cases = build_prompt_cases(profile, count, dataset=dataset, seed=seed)
    return [(c.profile, c.messages[-1]["content"]) for c in cases]


def parse_sse_data_line(line: str) -> dict[str, Any] | str | None:
    """Parse a single SSE line. Returns 'DONE', parsed JSON dict, or None."""
    stripped = line.strip()
    if not stripped or stripped.startswith(":"):
        return None
    if not stripped.startswith("data:"):
        return None
    payload = stripped[5:].strip()
    if not payload:
        return None
    if payload == "[DONE]":
        return "DONE"
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_delta_text(payload: dict[str, Any]) -> tuple[str, str]:
    """Extract (content, reasoning) delta strings from an OpenAI SSE chunk."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", ""
    first = choices[0]
    if not isinstance(first, dict):
        return "", ""
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return "", ""

    content = delta.get("content")
    content_str = content if isinstance(content, str) else ""

    # vLLM / OpenAI-compatible reasoning parsers may emit `reasoning` or `reasoning_content`.
    reasoning = delta.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning:
        reasoning = delta.get("reasoning_content")
    reasoning_str = reasoning if isinstance(reasoning, str) else ""

    return content_str, reasoning_str


async def consume_sse_stream(
    lines: AsyncIterator[str],
    *,
    request_id: int,
    profile: str,
    prompt_text: str = "",
    messages: Sequence[dict[str, str]] | None = None,
    prompt_id: str = "",
    domain: str = "",
    approx_input_tokens: int = 0,
    start_time: float,
    status_code: int = 200,
    routed_endpoint_id: str | None = None,
    routed_impl_id: str | None = None,
    shadow_triggered: bool = False,
    clock=time.perf_counter,
) -> RequestResult:
    """Consume an SSE line iterator and compute per-request streaming metrics."""
    first_token_time: float | None = None
    prev_token_time: float | None = None
    itls_s: list[float] = []
    stream_chunks = 0
    content_chars = 0
    reasoning_chars = 0
    usage_data: dict[str, Any] | None = None

    async for line in lines:
        parsed = parse_sse_data_line(line)
        if parsed is None:
            continue
        if parsed == "DONE":
            break

        if isinstance(parsed.get("usage"), dict):
            usage_data = parsed["usage"]

        content_str, reasoning_str = extract_delta_text(parsed)
        if content_str or reasoning_str:
            now = clock()
            if first_token_time is None:
                first_token_time = now
            elif prev_token_time is not None:
                itls_s.append(max(0.0, now - prev_token_time))
            prev_token_time = now
            stream_chunks += 1
            content_chars += len(content_str)
            reasoning_chars += len(reasoning_str)

    end_time = clock()
    latency_s = max(0.0, end_time - start_time)
    ttft_s = max(0.0, first_token_time - start_time) if first_token_time is not None else None

    usage_from_server = False
    prompt_tokens = 0
    completion_tokens = 0

    if usage_data is not None:
        pt = usage_data.get("prompt_tokens")
        ct = usage_data.get("completion_tokens")
        if isinstance(pt, int) and isinstance(ct, int):
            prompt_tokens = pt
            completion_tokens = ct
            usage_from_server = True

    if not usage_from_server:
        if messages is not None:
            prompt_tokens = estimate_messages_tokens(messages)
        elif prompt_text:
            prompt_tokens = _estimate_tokens(prompt_text)
        else:
            prompt_tokens = approx_input_tokens
        if stream_chunks > 0:
            completion_tokens = stream_chunks
        else:
            completion_tokens = _estimate_tokens("x" * (content_chars + reasoning_chars))

    return RequestResult(
        request_id=request_id,
        profile=profile,
        success=True,
        status_code=status_code,
        latency_s=latency_s,
        ttft_s=ttft_s,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        stream_chunks=stream_chunks,
        reasoning_chars=reasoning_chars,
        content_chars=content_chars,
        itls_s=itls_s,
        usage_from_server=usage_from_server,
        prompt_id=prompt_id,
        domain=domain,
        approx_input_tokens=approx_input_tokens or prompt_tokens,
        routed_endpoint_id=routed_endpoint_id,
        routed_impl_id=routed_impl_id,
        shadow_triggered=shadow_triggered,
    )


async def detect_model(
    client: httpx.AsyncClient,
    base_url: str,
    fallback_model: str,
) -> tuple[str, bool, str | None]:
    """Auto-detect the served model ID from GET /models.

    Returns (model_id, server_reachable, note_or_error).
    """
    models_url = f"{base_url.rstrip('/')}/models"
    try:
        resp = await client.get(models_url, timeout=min(10.0, client.timeout.connect or 10.0))
    except httpx.HTTPError as exc:
        return fallback_model, False, f"{type(exc).__name__}: {exc}"

    if resp.status_code != 200:
        return fallback_model, True, f"GET /models returned HTTP {resp.status_code}; using fallback model"

    try:
        payload = resp.json()
    except ValueError:
        return fallback_model, True, "GET /models returned non-JSON; using fallback model"

    data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict) and isinstance(first.get("id"), str) and first["id"].strip():
            return first["id"].strip(), True, None

    return fallback_model, True, "GET /models returned no models; using fallback model"


async def send_chat_request(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    model: str,
    prompt_text: str | None = None,
    messages: Sequence[dict[str, str]] | None = None,
    profile: str,
    request_id: int,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    prompt_id: str = "",
    domain: str = "",
    approx_input_tokens: int = 0,
) -> RequestResult:
    """Send one streaming /chat/completions request and collect latency/token stats."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    if messages is not None:
        api_messages = [{"role": m["role"], "content": m["content"]} for m in messages]
    else:
        api_messages = [{"role": "user", "content": prompt_text or ""}]

    est_tokens = approx_input_tokens or estimate_messages_tokens(api_messages)

    body: dict[str, Any] = {
        "model": model,
        "messages": api_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }

    start_time = time.perf_counter()
    try:
        async with client.stream("POST", url, json=body) as response:
            routed_endpoint_id = response.headers.get("X-Custom-Infer-Endpoint-Id")
            routed_impl_id = response.headers.get("X-Custom-Infer-Impl-Id")
            raw_shadow = response.headers.get("X-Custom-Infer-Shadow-Triggered", "")
            shadow_triggered = raw_shadow.strip().lower() in ("1", "true", "yes")

            if response.status_code != 200:
                raw = await response.aread()
                snippet = raw.decode("utf-8", errors="replace").strip().replace("\n", " ")[:200]
                return RequestResult(
                    request_id=request_id,
                    profile=profile,
                    success=False,
                    status_code=response.status_code,
                    latency_s=max(0.0, time.perf_counter() - start_time),
                    error=f"HTTP {response.status_code}: {snippet}" if snippet else f"HTTP {response.status_code}",
                    prompt_id=prompt_id,
                    domain=domain,
                    approx_input_tokens=est_tokens,
                    routed_endpoint_id=routed_endpoint_id,
                    routed_impl_id=routed_impl_id,
                    shadow_triggered=shadow_triggered,
                )

            return await consume_sse_stream(
                response.aiter_lines(),
                request_id=request_id,
                profile=profile,
                prompt_text=prompt_text or "",
                messages=api_messages,
                prompt_id=prompt_id,
                domain=domain,
                approx_input_tokens=est_tokens,
                start_time=start_time,
                status_code=response.status_code,
                routed_endpoint_id=routed_endpoint_id,
                routed_impl_id=routed_impl_id,
                shadow_triggered=shadow_triggered,
            )
    except httpx.TimeoutException as exc:
        return RequestResult(
            request_id=request_id,
            profile=profile,
            success=False,
            latency_s=max(0.0, time.perf_counter() - start_time),
            error=f"Timeout ({type(exc).__name__})",
            prompt_id=prompt_id,
            domain=domain,
            approx_input_tokens=est_tokens,
        )
    except httpx.HTTPError as exc:
        return RequestResult(
            request_id=request_id,
            profile=profile,
            success=False,
            latency_s=max(0.0, time.perf_counter() - start_time),
            error=f"{type(exc).__name__}: {exc}",
            prompt_id=prompt_id,
            domain=domain,
            approx_input_tokens=est_tokens,
        )
    except Exception as exc:  # pragma: no cover - defensive guard against unexpected errors
        return RequestResult(
            request_id=request_id,
            profile=profile,
            success=False,
            latency_s=max(0.0, time.perf_counter() - start_time),
            error=f"{type(exc).__name__}: {exc}",
            prompt_id=prompt_id,
            domain=domain,
            approx_input_tokens=est_tokens,
        )


def summarize_results(
    concurrency: int,
    wall_time_s: float,
    results: Sequence[RequestResult],
) -> ConcurrencySummary:
    """Aggregate per-request results into throughput and latency percentiles."""
    total_requests = len(results)
    ok = [r for r in results if r.success]
    failed_reqs = [r for r in results if not r.success]
    completed = len(ok)
    failed = len(failed_reqs)

    total_input_tokens = sum(r.prompt_tokens for r in ok)
    total_output_tokens = sum(r.completion_tokens for r in ok)

    safe_wall = wall_time_s if wall_time_s > 0 else 0.0
    req_per_s = (completed / safe_wall) if safe_wall > 0 else 0.0
    output_tok_per_s = (total_output_tokens / safe_wall) if safe_wall > 0 else 0.0
    total_tok_per_s = ((total_input_tokens + total_output_tokens) / safe_wall) if safe_wall > 0 else 0.0

    per_req_speeds = [
        r.completion_tokens / r.latency_s
        for r in ok
        if r.latency_s > 0 and r.completion_tokens > 0
    ]
    per_req_output_tok_per_s_mean = (
        sum(per_req_speeds) / len(per_req_speeds) if per_req_speeds else 0.0
    )

    ttfts_ms = [r.ttft_s * 1000.0 for r in ok if r.ttft_s is not None]
    latencies_s = [r.latency_s for r in ok]

    # TPOT: per-request (end - ttft) / (output_tokens - 1) in ms/token.
    tpot_values_ms: list[float] = []
    for r in ok:
        if r.ttft_s is not None and r.completion_tokens > 1:
            decode_s = max(0.0, r.latency_s - r.ttft_s)
            tpot_values_ms.append((decode_s / (r.completion_tokens - 1)) * 1000.0)

    all_itls_ms = [itl * 1000.0 for r in ok for itl in r.itls_s]

    tpot_mean_ms = (
        sum(tpot_values_ms) / len(tpot_values_ms)
        if tpot_values_ms
        else (sum(all_itls_ms) / len(all_itls_ms) if all_itls_ms else None)
    )
    itl_mean_ms = (sum(all_itls_ms) / len(all_itls_ms)) if all_itls_ms else None

    error_counts = dict(Counter(r.error or "Unknown error" for r in failed_reqs))
    routed_counts = dict(Counter(r.routed_endpoint_id for r in results if r.routed_endpoint_id))
    shadow_triggered_count = sum(1 for r in results if r.shadow_triggered)

    return ConcurrencySummary(
        concurrency=concurrency,
        total_requests=total_requests,
        completed=completed,
        failed=failed,
        wall_time_s=wall_time_s,
        req_per_s=req_per_s,
        output_tok_per_s=output_tok_per_s,
        total_tok_per_s=total_tok_per_s,
        per_req_output_tok_per_s_mean=per_req_output_tok_per_s_mean,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        ttft_p50_ms=percentile(ttfts_ms, 50),
        ttft_p95_ms=percentile(ttfts_ms, 95),
        ttft_p99_ms=percentile(ttfts_ms, 99),
        ttft_mean_ms=(sum(ttfts_ms) / len(ttfts_ms)) if ttfts_ms else None,
        tpot_mean_ms=tpot_mean_ms,
        itl_mean_ms=itl_mean_ms,
        latency_p50_s=percentile(latencies_s, 50),
        latency_p95_s=percentile(latencies_s, 95),
        latency_p99_s=percentile(latencies_s, 99),
        latency_mean_s=(sum(latencies_s) / len(latencies_s)) if latencies_s else None,
        error_counts=error_counts,
        routed_counts=routed_counts,
        shadow_triggered_count=shadow_triggered_count,
    )


def summarize_by_profile(results: Sequence[RequestResult]) -> dict[str, dict[str, Any]]:
    """Compute per-profile latency and token statistics for --json-out breakdowns."""
    grouped: dict[str, list[RequestResult]] = defaultdict(list)
    for r in results:
        grouped[r.profile].append(r)

    ordered_profiles = [p for p in ALL_PROFILES if p in grouped] + sorted(
        p for p in grouped if p not in ALL_PROFILES
    )
    breakdown: dict[str, dict[str, Any]] = {}
    for prof in ordered_profiles:
        group = grouped[prof]
        ok = [r for r in group if r.success]
        failed = len(group) - len(ok)
        in_toks = [r.prompt_tokens for r in ok]
        out_toks = [r.completion_tokens for r in ok]
        ttfts_ms = [r.ttft_s * 1000.0 for r in ok if r.ttft_s is not None]
        latencies_s = [r.latency_s for r in ok]

        tpot_values_ms: list[float] = []
        for r in ok:
            if r.ttft_s is not None and r.completion_tokens > 1:
                decode_s = max(0.0, r.latency_s - r.ttft_s)
                tpot_values_ms.append((decode_s / (r.completion_tokens - 1)) * 1000.0)
        all_itls_ms = [itl * 1000.0 for r in ok for itl in r.itls_s]

        tpot_mean_ms = (
            sum(tpot_values_ms) / len(tpot_values_ms)
            if tpot_values_ms
            else (sum(all_itls_ms) / len(all_itls_ms) if all_itls_ms else None)
        )
        itl_mean_ms = (sum(all_itls_ms) / len(all_itls_ms)) if all_itls_ms else None

        breakdown[prof] = {
            "requests": len(group),
            "completed": len(ok),
            "failed": failed,
            "total_input_tokens": sum(in_toks),
            "mean_input_tokens": round(sum(in_toks) / len(in_toks), 1) if in_toks else None,
            "min_input_tokens": min(in_toks) if in_toks else None,
            "max_input_tokens": max(in_toks) if in_toks else None,
            "total_output_tokens": sum(out_toks),
            "mean_output_tokens": round(sum(out_toks) / len(out_toks), 1) if out_toks else None,
            "ttft_p50_ms": round(percentile(ttfts_ms, 50), 2) if ttfts_ms else None,
            "ttft_p95_ms": round(percentile(ttfts_ms, 95), 2) if ttfts_ms else None,
            "ttft_p99_ms": round(percentile(ttfts_ms, 99), 2) if ttfts_ms else None,
            "ttft_mean_ms": round(sum(ttfts_ms) / len(ttfts_ms), 2) if ttfts_ms else None,
            "tpot_mean_ms": round(tpot_mean_ms, 2) if tpot_mean_ms is not None else None,
            "itl_mean_ms": round(itl_mean_ms, 2) if itl_mean_ms is not None else None,
            "latency_p50_s": round(percentile(latencies_s, 50), 4) if latencies_s else None,
            "latency_p95_s": round(percentile(latencies_s, 95), 4) if latencies_s else None,
            "latency_p99_s": round(percentile(latencies_s, 99), 4) if latencies_s else None,
            "latency_mean_s": round(sum(latencies_s) / len(latencies_s), 4) if latencies_s else None,
        }
    return breakdown


async def run_concurrency_level(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    model: str,
    concurrency: int,
    prompts: Sequence[PromptCase | tuple[str, str]],
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    on_request_done: Callable[[int, int, RequestResult], Awaitable[None] | None] | None = None,
) -> tuple[ConcurrencySummary, list[RequestResult]]:
    """Run a batch of requests at a fixed concurrency using an async worker pool."""
    queue: asyncio.Queue[tuple[int, PromptCase]] = asyncio.Queue()
    total_prompts = len(prompts)
    for idx, item in enumerate(prompts):
        if isinstance(item, PromptCase):
            case = item
        else:
            prof, text = item
            case = PromptCase(
                id=f"legacy-{prof}-{idx + 1}",
                profile=prof,
                domain="general",
                system=None,
                messages=({"role": "user", "content": text},),
                approx_input_tokens=_estimate_tokens(text),
            )
        queue.put_nowait((idx, case))

    results: list[RequestResult] = []
    worker_count = min(concurrency, max(1, total_prompts))

    async def worker() -> None:
        while True:
            try:
                req_id, case = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                res = await send_chat_request(
                    client,
                    base_url=base_url,
                    model=model,
                    messages=case.to_api_messages(),
                    profile=case.profile,
                    request_id=req_id,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    enable_thinking=enable_thinking,
                    prompt_id=case.id,
                    domain=case.domain,
                    approx_input_tokens=case.approx_input_tokens,
                )
                results.append(res)
                done_count = len(results)
                if on_request_done is not None:
                    maybe = on_request_done(done_count, total_prompts, res)
                    if inspect.isawaitable(maybe):
                        await maybe
            finally:
                queue.task_done()

    wall_start = time.perf_counter()
    workers = [asyncio.create_task(worker()) for _ in range(worker_count)]
    try:
        await asyncio.gather(*workers)
    except BaseException:
        for w in workers:
            if not w.done():
                w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        raise
    wall_time_s = max(0.0, time.perf_counter() - wall_start)

    results.sort(key=lambda r: r.request_id)
    summary = summarize_results(concurrency, wall_time_s, results)
    return summary, results


def _serialize_request_result(r: RequestResult) -> dict[str, Any]:
    item: dict[str, Any] = {
        "request_id": r.request_id,
        "prompt_id": r.prompt_id,
        "profile": r.profile,
        "domain": r.domain,
        "success": r.success,
        "status_code": r.status_code,
        "error": r.error,
        "latency_s": round(r.latency_s, 6),
        "ttft_s": round(r.ttft_s, 6) if r.ttft_s is not None else None,
        "prompt_tokens": r.prompt_tokens,
        "completion_tokens": r.completion_tokens,
        "stream_chunks": r.stream_chunks,
        "reasoning_chars": r.reasoning_chars,
        "content_chars": r.content_chars,
        "usage_from_server": r.usage_from_server,
    }
    if r.routed_endpoint_id is not None:
        item["routed_endpoint_id"] = r.routed_endpoint_id
    if r.routed_impl_id is not None:
        item["routed_impl_id"] = r.routed_impl_id
    if r.shadow_triggered:
        item["shadow_triggered"] = True
    return item


def _serialize_level_run(
    summary: ConcurrencySummary,
    results: Sequence[RequestResult],
) -> dict[str, Any]:
    return {
        "summary": asdict(summary),
        "by_profile": summarize_by_profile(results),
        "requests": [_serialize_request_result(r) for r in results],
    }


def _build_report_config(
    *,
    base_url: str,
    model: str,
    concurrency_levels: Sequence[int],
    requests_per_level: int,
    max_tokens: int,
    prompt_profile: str,
    domain: str | None,
    thinking: bool,
    warmup: int,
    temperature: float,
    timeout_s: float,
    seed: int,
    dataset_info: DatasetInfo,
    all_run_results: Sequence[RequestResult],
    all_selected_cases: Sequence[PromptCase],
) -> dict[str, Any]:
    completed_in_toks = [r.prompt_tokens for r in all_run_results if r.success and r.prompt_tokens > 0]
    run_in_toks = completed_in_toks or [c.approx_input_tokens for c in all_selected_cases]
    profile_counts = dict(Counter(p.profile for p in dataset_info.prompts))
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "model": model,
        "concurrency_levels": list(concurrency_levels),
        "requests": requests_per_level,
        "max_tokens": max_tokens,
        "prompt_profile": prompt_profile,
        "domain": domain,
        "thinking": thinking,
        "warmup": warmup,
        "temperature": temperature,
        "timeout": timeout_s,
        "seed": seed,
        "dataset": {
            "source": dataset_info.source,
            "total_prompts_loaded": dataset_info.total_loaded,
            "filtered_prompts": len(dataset_info.prompts),
            "domain_filter": dataset_info.domain_filter,
            "used_fallback": dataset_info.used_fallback,
            "profiles_available": profile_counts,
            "run_prompt_tokens_min": min(run_in_toks) if run_in_toks else None,
            "run_prompt_tokens_mean": round(sum(run_in_toks) / len(run_in_toks), 1)
            if run_in_toks
            else None,
            "run_prompt_tokens_max": max(run_in_toks) if run_in_toks else None,
        },
    }


async def run_benchmark_sweep(
    *,
    base_url: str,
    model: str | None = None,
    api_key: str = DEFAULT_API_KEY,
    concurrency_levels: Sequence[int] = DEFAULT_SWEEP_CONCURRENCY,
    requests_per_level: int = 16,
    max_tokens: int = 256,
    prompt_profile: str = "mixed",
    domain: str | None = None,
    thinking: bool = False,
    warmup: int = 1,
    temperature: float = 0.7,
    timeout_s: float = 180.0,
    seed: int = 42,
    dataset_path: str | Path | None = None,
    on_progress: Callable[[float, str, dict[str, Any] | None], Awaitable[None] | None] | None = None,
    check_models_endpoint: bool = True,
) -> dict[str, Any]:
    """Programmatically run warmup + concurrency sweep and return the JSON report schema."""
    levels = [int(c) for c in concurrency_levels]
    if not levels or any(c <= 0 for c in levels):
        raise ValueError("concurrency_levels must contain one or more positive integers.")
    if requests_per_level <= 0:
        raise ValueError("requests_per_level must be > 0.")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be > 0.")
    if warmup < 0:
        raise ValueError("warmup must be >= 0.")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0.")

    dataset_info = load_prompt_dataset(dataset_path, domain=domain)
    # Validate requested profile upfront.
    build_prompt_cases(
        prompt_profile,
        1,
        dataset=dataset_info.prompts,
        seed=seed,
    )

    async def _emit(pct: float, message: str, partial_run: dict[str, Any] | None = None) -> None:
        if on_progress is not None:
            maybe = on_progress(round(max(0.0, min(100.0, pct)), 1), message, partial_run)
            if inspect.isawaitable(maybe):
                await maybe

    max_conc = max(levels)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    limits = httpx.Limits(
        max_connections=max(100, max_conc * 2),
        max_keepalive_connections=max(20, max_conc),
    )
    timeout = httpx.Timeout(timeout_s, connect=min(15.0, timeout_s))

    total_units = warmup + len(levels) * requests_per_level
    completed_units = 0
    all_run_results: list[RequestResult] = []
    all_selected_cases: list[PromptCase] = []
    raw_runs: list[dict[str, Any]] = []

    async with httpx.AsyncClient(headers=headers, limits=limits, timeout=timeout) as client:
        if model:
            resolved_model = model
            if check_models_endpoint:
                _, reachable, note = await detect_model(client, base_url, resolved_model)
                if not reachable:
                    raise RuntimeError(
                        f"Unable to reach inference server at {base_url} ({note})."
                    )
        else:
            resolved_model, reachable, note = await detect_model(client, base_url, DEFAULT_MODEL)
            if not reachable:
                raise RuntimeError(
                    f"Unable to reach inference server at {base_url} ({note})."
                )

        await _emit(0.0, f"Starting benchmark sweep against {resolved_model}...")

        if warmup > 0:
            await _emit(0.0, f"Warming up ({warmup} request(s)) against {resolved_model}...")
            short_pool = [p for p in dataset_info.prompts if p.profile == "short"]
            warmup_source = short_pool if short_pool else build_inline_dataset()
            warmup_cases = build_prompt_cases(
                "short", warmup, dataset=warmup_source, seed=seed + 999
            )
            warmup_ok = 0
            last_err: str | None = None
            for idx, case in enumerate(warmup_cases):
                res = await send_chat_request(
                    client,
                    base_url=base_url,
                    model=resolved_model,
                    messages=case.to_api_messages(),
                    profile=case.profile,
                    request_id=idx,
                    max_tokens=min(64, max_tokens),
                    temperature=temperature,
                    enable_thinking=thinking,
                    prompt_id=case.id,
                    domain=case.domain,
                    approx_input_tokens=case.approx_input_tokens,
                )
                if res.success:
                    warmup_ok += 1
                else:
                    last_err = res.error
                completed_units += 1
                pct = (completed_units / total_units) * 100.0 if total_units > 0 else 100.0
                await _emit(pct, f"Warmup {idx + 1}/{warmup} finished")
            if warmup_ok == 0:
                raise RuntimeError(
                    f"All warmup requests failed ({last_err}). Aborting load test."
                )

        for level_idx, conc in enumerate(levels):
            cases = build_prompt_cases(
                prompt_profile,
                requests_per_level,
                dataset=dataset_info.prompts,
                seed=seed + level_idx,
            )
            all_selected_cases.extend(cases)
            level_start_units = completed_units

            async def _on_req_done(
                done: int,
                total: int,
                _res: RequestResult,
                *,
                _conc: int = conc,
                _base_units: int = level_start_units,
            ) -> None:
                pct = ((_base_units + done) / total_units) * 100.0 if total_units > 0 else 100.0
                await _emit(pct, f"Concurrency {_conc}: {done}/{total} requests done")

            summary, results = await run_concurrency_level(
                client,
                base_url=base_url,
                model=resolved_model,
                concurrency=conc,
                prompts=cases,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=thinking,
                on_request_done=_on_req_done,
            )
            completed_units += len(cases)
            all_run_results.extend(results)
            level_entry = _serialize_level_run(summary, results)
            raw_runs.append(level_entry)
            pct = (completed_units / total_units) * 100.0 if total_units > 0 else 100.0
            await _emit(
                pct,
                f"Completed concurrency={conc} ({summary.output_tok_per_s:.1f} out tok/s)",
                level_entry,
            )

    config = _build_report_config(
        base_url=base_url,
        model=resolved_model,
        concurrency_levels=levels,
        requests_per_level=requests_per_level,
        max_tokens=max_tokens,
        prompt_profile=prompt_profile,
        domain=domain,
        thinking=thinking,
        warmup=warmup,
        temperature=temperature,
        timeout_s=timeout_s,
        seed=seed,
        dataset_info=dataset_info,
        all_run_results=all_run_results,
        all_selected_cases=all_selected_cases,
    )
    return {"config": config, "runs": raw_runs}


def _fmt(val: float | None, spec: str = ".1f", dash: str = "-") -> str:
    if val is None:
        return dash
    return format(val, spec)


def _fmt_triplet(
    p50: float | None,
    p95: float | None,
    p99: float | None,
    spec: str,
) -> str:
    if p50 is None:
        return "-"
    return f"{_fmt(p50, spec)} / {_fmt(p95, spec)} / {_fmt(p99, spec)}"


def _fmt_pair(a: float | None, b: float | None, spec: str = ".1f") -> str:
    if a is None and b is None:
        return "-"
    if b is None:
        return _fmt(a, spec)
    if a is None:
        return _fmt(b, spec)
    return f"{_fmt(a, spec)} / {_fmt(b, spec)}"


def _build_table_data(
    summaries: Sequence[ConcurrencySummary],
    config: dict[str, Any],
) -> tuple[str, list[str], list[list[str]], list[str]]:
    headers = [
        "Conc",
        "OK/Fail",
        "Wall (s)",
        "Req/s",
        "Out tok/s",
        "Tot tok/s",
        "Per-Req tok/s",
        "TTFT p50/p95/p99 (ms)",
        "TPOT/ITL (ms)",
        "E2E p50/p95/p99 (s)",
    ]

    rows: list[list[str]] = []
    error_lines: list[str] = []
    for s in summaries:
        rows.append(
            [
                str(s.concurrency),
                f"{s.completed}/{s.failed}",
                _fmt(s.wall_time_s, ".2f"),
                _fmt(s.req_per_s, ".2f"),
                _fmt(s.output_tok_per_s, ".1f"),
                _fmt(s.total_tok_per_s, ".1f"),
                _fmt(s.per_req_output_tok_per_s_mean, ".1f"),
                _fmt_triplet(s.ttft_p50_ms, s.ttft_p95_ms, s.ttft_p99_ms, ".0f"),
                _fmt_pair(s.tpot_mean_ms, s.itl_mean_ms, ".1f"),
                _fmt_triplet(s.latency_p50_s, s.latency_p95_s, s.latency_p99_s, ".2f"),
            ]
        )
        if s.error_counts:
            parts = [f"{cnt}x {msg}" for msg, cnt in s.error_counts.items()]
            error_lines.append(f"Concurrency {s.concurrency}: " + "; ".join(parts))

    profile_str = str(config.get("prompt_profile"))
    if config.get("domain"):
        profile_str = f"{profile_str} (domain={config.get('domain')})"

    header_parts = [
        (
            f"Model: {config.get('model')} | Base URL: {config.get('base_url')} | "
            f"Profile: {profile_str} | Max tokens: {config.get('max_tokens')} | "
            f"Thinking: {'on' if config.get('thinking') else 'off'} | "
            f"Requests/level: {config.get('requests')} | Warmup: {config.get('warmup')}"
        )
    ]

    ds = config.get("dataset")
    if isinstance(ds, dict):
        src = ds.get("source", "unknown")
        tot = ds.get("total_prompts_loaded")
        filt = ds.get("filtered_prompts")
        if filt is not None and tot is not None and filt != tot:
            count_desc = f"{filt}/{tot} prompts"
        elif tot is not None:
            count_desc = f"{tot} prompts"
        else:
            count_desc = ""
        ds_line = f"Dataset: {src}" + (f" ({count_desc})" if count_desc else "")
        tok_min = ds.get("run_prompt_tokens_min")
        tok_mean = ds.get("run_prompt_tokens_mean")
        tok_max = ds.get("run_prompt_tokens_max")
        if tok_min is not None and tok_mean is not None and tok_max is not None:
            ds_line += f" | Input tokens (run): min={tok_min}, mean={tok_mean:.0f}, max={tok_max}"
        header_parts.append(ds_line)

    header_line = "\n".join(header_parts)
    return header_line, headers, rows, error_lines


def _print_rich_to_console(
    console: Any,
    header_line: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    error_lines: Sequence[str],
) -> None:
    console.print(Panel(header_line, title="vLLM Throughput Load Test", border_style="cyan"))

    table = Table(box=box.ROUNDED, show_lines=False, header_style="bold cyan")
    for idx, col in enumerate(headers):
        style = "bold green" if idx == 4 else ("green" if idx == 5 else None)
        table.add_column(col, justify="right", style=style)

    for row in rows:
        table.add_row(*row)

    console.print(table)

    if error_lines:
        console.print(Panel("\n".join(error_lines), title="Errors", border_style="red"))


def render_results_table(
    summaries: Sequence[ConcurrencySummary],
    config: dict[str, Any],
    *,
    use_rich: bool | None = None,
) -> str:
    """Render benchmark summary table as a string (rich by default, plain fallback)."""
    rich_enabled = HAS_RICH if use_rich is None else (use_rich and HAS_RICH)
    header_line, headers, rows, error_lines = _build_table_data(summaries, config)

    if rich_enabled:
        console = Console(file=io.StringIO(), record=True, width=160, force_terminal=False)
        _print_rich_to_console(console, header_line, headers, rows, error_lines)
        return console.export_text()

    # Plain ASCII table fallback.
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt_row = lambda cols: "| " + " | ".join(cols[i].rjust(widths[i]) for i in range(len(cols))) + " |"

    out = [
        "=== vLLM Throughput Load Test ===",
        header_line,
        sep,
        fmt_row(headers),
        sep,
    ]
    for row in rows:
        out.append(fmt_row(row))
    out.append(sep)

    for line in error_lines:
        out.append(f"[Errors] {line}")

    return "\n".join(out) + "\n"


def print_results_table(
    summaries: Sequence[ConcurrencySummary],
    config: dict[str, Any],
) -> None:
    """Print benchmark summary table directly to stdout with terminal color support."""
    if HAS_RICH:
        header_line, headers, rows, error_lines = _build_table_data(summaries, config)
        _print_rich_to_console(Console(), header_line, headers, rows, error_lines)
    else:
        print(render_results_table(summaries, config, use_rich=False), end="")


def parse_concurrency(raw: str | None, sweep: bool) -> list[int]:
    """Parse --concurrency value (single int or comma-separated list) with --sweep support."""
    if raw is None:
        return list(DEFAULT_SWEEP_CONCURRENCY) if sweep else [4]

    values: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            val = int(token)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid concurrency value {token!r}: must be a positive integer."
            ) from exc
        if val <= 0:
            raise argparse.ArgumentTypeError(
                f"Invalid concurrency value {val}: must be > 0."
            )
        values.append(val)

    if not values:
        raise argparse.ArgumentTypeError("--concurrency must contain at least one positive integer.")
    return values


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Async SSE throughput load tester for OpenAI-compatible vLLM servers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--concurrency",
        default=None,
        help="Single int or comma-separated sweep list (e.g. '4' or '1,4,8,16'). "
        "Defaults to '4', or '1,4,8' when --sweep is set.",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Use default concurrency sweep (1,4,8) when --concurrency is not specified.",
    )
    parser.add_argument(
        "-n",
        "--requests",
        type=int,
        default=16,
        help="Total requests per concurrency level.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum output tokens per request.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help=(
            "Path to a JSONL prompt dataset. Defaults to benchmarks/prompts.jsonl "
            "(falls back to inline prompts if missing)."
        ),
    )
    parser.add_argument(
        "--prompt-profile",
        choices=[
            "mixed",
            "short",
            "medium",
            "long",
            "xlarge",
            "multiturn",
            "shared_prefix",
            "all",
        ],
        default="mixed",
        help=(
            "Prompt profile: 'mixed' blends short/medium/long/xlarge/multiturn; "
            "'shared_prefix' tests vLLM prefix caching; 'all' cycles every profile."
        ),
    )
    parser.add_argument(
        "--domain",
        default=None,
        help=(
            "Optional domain filter (e.g. coding, systems, data_ml, reasoning, "
            "extraction, writing, rag)."
        ),
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable/disable Qwen chat_template_kwargs.enable_thinking.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of untimed warmup requests before benchmarking.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model ID. Auto-detected from /models if omitted (fallback: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="OpenAI-compatible base URL (including /v1).",
    )
    parser.add_argument(
        "--api-key",
        default=DEFAULT_API_KEY,
        help="Bearer API key.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-request timeout in seconds.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for prompt ordering.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to save full JSON benchmark results.",
    )
    return parser


def _status_print(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


async def async_main(args: argparse.Namespace) -> int:
    if args.requests <= 0:
        _status_print("Error: --requests must be > 0.")
        return 2
    if args.max_tokens <= 0:
        _status_print("Error: --max-tokens must be > 0.")
        return 2
    if args.warmup < 0:
        _status_print("Error: --warmup must be >= 0.")
        return 2
    if args.timeout <= 0:
        _status_print("Error: --timeout must be > 0.")
        return 2

    try:
        concurrency_levels = parse_concurrency(args.concurrency, args.sweep)
    except argparse.ArgumentTypeError as exc:
        _status_print(f"Error: {exc}")
        return 2

    try:
        dataset_info = load_prompt_dataset(args.dataset, domain=args.domain)
        # Validate that the requested profile exists in the loaded/filtered dataset upfront.
        build_prompt_cases(
            args.prompt_profile,
            1,
            dataset=dataset_info.prompts,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        _status_print(f"Error: {exc}")
        return 2

    if dataset_info.used_fallback:
        _status_print(
            f"Note: Default dataset {DEFAULT_DATASET_PATH} not found; using inline fallback "
            f"({len(dataset_info.prompts)} prompts)."
        )

    max_conc = max(concurrency_levels)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    limits = httpx.Limits(
        max_connections=max(100, max_conc * 2),
        max_keepalive_connections=max(20, max_conc),
    )
    timeout = httpx.Timeout(args.timeout, connect=min(15.0, args.timeout))

    all_run_results: list[RequestResult] = []
    all_selected_cases: list[PromptCase] = []

    async with httpx.AsyncClient(headers=headers, limits=limits, timeout=timeout) as client:
        if args.model:
            model = args.model
            # Doing a quick /models probe avoids waiting on N timeouts when the server is down.
            _, reachable, note = await detect_model(client, args.base_url, model)
            if not reachable:
                _status_print(
                    f"Error: Unable to reach vLLM server at {args.base_url} ({note}).\n"
                    "Hint: Start the server and SSH tunnel first (e.g. ./scripts/colab_ctl.sh start)."
                )
                return 1
        else:
            model, reachable, note = await detect_model(client, args.base_url, DEFAULT_MODEL)
            if not reachable:
                _status_print(
                    f"Error: Unable to reach vLLM server at {args.base_url} ({note}).\n"
                    "Hint: Start the server and SSH tunnel first (e.g. ./scripts/colab_ctl.sh start)."
                )
                return 1
            if note:
                _status_print(f"Note: {note}")

        if args.warmup > 0:
            _status_print(f"Warming up ({args.warmup} request(s)) against {model}...")
            short_pool = [p for p in dataset_info.prompts if p.profile == "short"]
            warmup_source = short_pool if short_pool else build_inline_dataset()
            warmup_cases = build_prompt_cases(
                "short", args.warmup, dataset=warmup_source, seed=args.seed + 999
            )
            warmup_ok = 0
            last_err: str | None = None
            for idx, case in enumerate(warmup_cases):
                res = await send_chat_request(
                    client,
                    base_url=args.base_url,
                    model=model,
                    messages=case.to_api_messages(),
                    profile=case.profile,
                    request_id=idx,
                    max_tokens=min(64, args.max_tokens),
                    temperature=args.temperature,
                    enable_thinking=args.thinking,
                    prompt_id=case.id,
                    domain=case.domain,
                    approx_input_tokens=case.approx_input_tokens,
                )
                if res.success:
                    warmup_ok += 1
                else:
                    last_err = res.error
            if warmup_ok == 0:
                _status_print(
                    f"Error: All warmup requests failed ({last_err}). Aborting load test."
                )
                return 1

        summaries: list[ConcurrencySummary] = []
        raw_runs: list[dict[str, Any]] = []

        for level_idx, conc in enumerate(concurrency_levels):
            domain_note = f", domain={args.domain}" if args.domain else ""
            _status_print(
                f"Running concurrency={conc} ({args.requests} requests, "
                f"profile={args.prompt_profile}{domain_note}, max_tokens={args.max_tokens}, "
                f"thinking={'on' if args.thinking else 'off'})..."
            )
            cases = build_prompt_cases(
                args.prompt_profile,
                args.requests,
                dataset=dataset_info.prompts,
                seed=args.seed + level_idx,
            )
            all_selected_cases.extend(cases)
            summary, results = await run_concurrency_level(
                client,
                base_url=args.base_url,
                model=model,
                concurrency=conc,
                prompts=cases,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                enable_thinking=args.thinking,
            )
            all_run_results.extend(results)
            summaries.append(summary)
            raw_runs.append(_serialize_level_run(summary, results))

    config = _build_report_config(
        base_url=args.base_url,
        model=model,
        concurrency_levels=concurrency_levels,
        requests_per_level=args.requests,
        max_tokens=args.max_tokens,
        prompt_profile=args.prompt_profile,
        domain=args.domain,
        thinking=args.thinking,
        warmup=args.warmup,
        temperature=args.temperature,
        timeout_s=args.timeout,
        seed=args.seed,
        dataset_info=dataset_info,
        all_run_results=all_run_results,
        all_selected_cases=all_selected_cases,
    )

    print_results_table(summaries, config)

    if args.json_out:
        out_path = Path(args.json_out)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"config": config, "runs": raw_runs}
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            _status_print(f"Saved JSON metrics to {out_path}")
        except OSError as exc:
            _status_print(f"Error: Failed to write --json-out {out_path}: {exc}")
            return 1

    # Return non-zero only if every single request across all levels failed.
    if all(s.completed == 0 for s in summaries):
        return 1
    return 0


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        exit_code = asyncio.run(async_main(args))
    except KeyboardInterrupt:
        _status_print("\nInterrupted by user.")
        exit_code = 130
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
