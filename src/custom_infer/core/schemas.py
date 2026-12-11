"""Shared Pydantic v2 schemas for the custom-model-inferencing control plane.

Every subsystem (models registry, gateway, bench runner, deployer, REST API, and UI)
communicates using these exact contract models.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:10]}"


# ---------------------------------------------------------------------------
# Namespaced Model Implementation Discovery
# ---------------------------------------------------------------------------


class ModelImplInfo(BaseModel):
    """Metadata describing a code implementation under src/custom_infer/models/<model>/<impl>/."""

    key: str  # "<model_id>/<impl_id>", e.g. "qwen35_35b_a3b/custom_a"
    model_id: str  # Logical model family, e.g. "qwen35_35b_a3b"
    impl_id: str  # Implementation namespace, e.g. "vllm_stock", "custom_a"
    display_name: str
    description: str = ""
    engine: str = "vllm"  # vllm | custom | sglang | llamacpp | simulator
    status: Literal["baseline", "production", "experimental"] = "experimental"
    supported_hardware: list[str] = Field(default_factory=list)
    default_served_model: str = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
    has_custom_kernels: bool = False
    kernel_files: list[str] = Field(default_factory=list)
    profiles: list[str] = Field(default_factory=list)
    package_path: str = ""
    sim_profile: dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Endpoints & Fleet Inventory
# ---------------------------------------------------------------------------

EndpointStatus = Literal["healthy", "degraded", "starting", "stopped", "unreachable"]


class EndpointMetrics(BaseModel):
    """Rolling window telemetry summary for an endpoint."""

    window_seconds: int = 300
    request_count: int = 0
    error_count: int = 0
    error_rate_pct: float = 0.0
    rps: float = 0.0
    avg_output_tok_per_s: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    tpot_mean_ms: float | None = None
    latency_p50_s: float | None = None
    shadow_count: int = 0


class Endpoint(BaseModel):
    id: str = Field(default_factory=lambda: new_id("ep"))
    name: str
    logical_model: str  # e.g. "qwen35_35b_a3b"
    impl_key: str  # e.g. "qwen35_35b_a3b/custom_a" or "external/custom"
    impl_id: str  # e.g. "custom_a", "vllm_stock"
    served_model_id: str  # Actual OpenAI model name expected by upstream server
    backend_type: str = "vllm"  # vllm-stock | vllm-custom | simulator | external
    hardware_target: str = "a100_40gb"
    base_url: str  # e.g. "http://127.0.0.1:8001/v1"
    api_key: str = "EMPTY"
    status: EndpointStatus = "starting"
    managed: bool = False  # True if launched by deploy manager (Colab or local sim)
    deploy_mode: Literal["colab", "simulator", "external"] = "external"
    last_health_check: str | None = None
    last_health_latency_ms: float | None = None
    last_error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    metrics: EndpointMetrics = Field(default_factory=EndpointMetrics)


class EndpointCreate(BaseModel):
    id: str | None = None
    name: str
    logical_model: str = "qwen35_35b_a3b"
    impl_key: str = "qwen35_35b_a3b/vllm_stock"
    impl_id: str | None = None
    served_model_id: str = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
    backend_type: str = "vllm"
    hardware_target: str = "a100_40gb"
    base_url: str
    api_key: str = "EMPTY"
    status: EndpointStatus = "starting"
    managed: bool = False
    deploy_mode: Literal["colab", "simulator", "external"] = "external"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def normalize_base_url(cls, value: str) -> str:
        clean = value.strip().rstrip("/")
        if not clean.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return clean


class EndpointUpdate(BaseModel):
    name: str | None = None
    served_model_id: str | None = None
    hardware_target: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    status: EndpointStatus | None = None
    metadata: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Traffic Splitting & Shadowing Policies
# ---------------------------------------------------------------------------


class RouteSplitTarget(BaseModel):
    endpoint_id: str
    weight_pct: float = Field(ge=0.0, le=100.0)


class ShadowConfig(BaseModel):
    enabled: bool = False
    target_endpoint_id: str | None = None
    sample_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    timeout_s: float = Field(default=30.0, gt=0.5, le=300.0)
    max_in_flight: int = Field(default=16, ge=1, le=256)


class RoutePolicy(BaseModel):
    logical_model: str
    splits: list[RouteSplitTarget] = Field(default_factory=list)
    shadow: ShadowConfig = Field(default_factory=ShadowConfig)
    updated_at: str = Field(default_factory=utc_now_iso)

    @model_validator(mode="after")
    def validate_splits(self) -> "RoutePolicy":
        if self.splits:
            total = sum(s.weight_pct for s in self.splits)
            if abs(total - 100.0) > 0.5:
                raise ValueError(f"Split weights must sum to 100.0 (got {total:.2f})")
        return self


class RoutePolicyUpdate(BaseModel):
    splits: list[RouteSplitTarget] = Field(default_factory=list)
    shadow: ShadowConfig = Field(default_factory=ShadowConfig)

    @model_validator(mode="after")
    def validate_splits(self) -> "RoutePolicyUpdate":
        if self.splits:
            total = sum(s.weight_pct for s in self.splits)
            if abs(total - 100.0) > 0.5:
                raise ValueError(f"Split weights must sum to 100.0 (got {total:.2f})")
        return self


class LogicalModelOverview(BaseModel):
    logical_model: str
    implementations: list[ModelImplInfo] = Field(default_factory=list)
    endpoints: list[Endpoint] = Field(default_factory=list)
    policy: RoutePolicy


# ---------------------------------------------------------------------------
# Gateway Telemetry & Shadow Pair Comparison
# ---------------------------------------------------------------------------


class RequestLog(BaseModel):
    id: str = Field(default_factory=lambda: new_id("req"))
    trace_id: str
    logical_model: str
    endpoint_id: str
    endpoint_name: str = ""
    impl_id: str = ""
    served_model_id: str = ""
    role: Literal["primary", "shadow"] = "primary"
    success: bool = True
    status_code: int | None = 200
    finish_reason: str | None = None
    error: str | None = None
    stream: bool = False
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    output_tok_per_s: float | None = None
    prompt_preview: str = ""
    response_preview: str = ""
    request_payload: dict[str, Any] | None = None
    response_content: str = ""
    reasoning_content: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class ShadowPair(BaseModel):
    trace_id: str
    logical_model: str
    primary_endpoint_id: str
    primary_endpoint_name: str = ""
    primary_impl_id: str = ""
    shadow_endpoint_id: str
    shadow_endpoint_name: str = ""
    shadow_impl_id: str = ""
    primary_success: bool = True
    shadow_success: bool = True
    primary_error: str | None = None
    shadow_error: str | None = None
    primary_ttft_ms: float | None = None
    shadow_ttft_ms: float | None = None
    primary_tpot_ms: float | None = None
    shadow_tpot_ms: float | None = None
    primary_latency_s: float = 0.0
    shadow_latency_s: float = 0.0
    primary_tokens: int = 0
    shadow_tokens: int = 0
    ttft_delta_ms: float | None = None  # shadow - primary (negative = shadow faster)
    tpot_delta_ms: float | None = None  # shadow - primary (negative = shadow faster)
    latency_delta_s: float | None = None
    token_ratio: float | None = None
    prompt_preview: str = ""
    primary_preview: str = ""
    shadow_preview: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class ShadowAggregateStats(BaseModel):
    logical_model: str
    total_pairs: int = 0
    primary_error_rate_pct: float = 0.0
    shadow_error_rate_pct: float = 0.0
    primary_ttft_p50_ms: float | None = None
    shadow_ttft_p50_ms: float | None = None
    primary_tpot_mean_ms: float | None = None
    shadow_tpot_mean_ms: float | None = None
    primary_latency_p50_s: float | None = None
    shadow_latency_p50_s: float | None = None
    tpot_speedup_pct: float | None = None  # positive = shadow faster
    ttft_delta_pct: float | None = None


# ---------------------------------------------------------------------------
# Load Testing & Comparisons
# ---------------------------------------------------------------------------

LoadTestMode = Literal["single", "ab", "gateway"]
LoadTestStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class LoadTestConfig(BaseModel):
    name: str = ""
    mode: LoadTestMode = "ab"
    logical_model: str = "qwen35_35b_a3b"
    endpoint_a_id: str | None = None
    endpoint_b_id: str | None = None
    concurrency_levels: list[int] = Field(default_factory=lambda: [1, 4, 8])
    requests_per_level: int = Field(default=8, ge=1, le=200)
    max_tokens: int = Field(default=128, ge=8, le=4096)
    prompt_profile: str = "mixed"
    domain: str | None = None
    thinking: bool = False
    temperature: float = 0.7
    seed: int = 42
    warmup: int = Field(default=1, ge=0, le=5)
    timeout_s: float = Field(default=120.0, gt=1.0, le=600.0)


class LoadTestRun(BaseModel):
    id: str = Field(default_factory=lambda: new_id("lt"))
    name: str
    mode: LoadTestMode
    status: LoadTestStatus = "queued"
    logical_model: str = "qwen35_35b_a3b"
    config: LoadTestConfig
    endpoint_a_label: str | None = None
    endpoint_b_label: str | None = None
    progress_pct: float = 0.0
    progress_message: str = ""
    # Raw results: {"a": {config, runs}, "b": {config, runs}} or {"single": ...} or {"gateway": ...}
    results: dict[str, Any] = Field(default_factory=dict)
    comparison: dict[str, Any] | None = None
    error: str | None = None
    source: Literal["live", "imported"] = "live"
    created_at: str = Field(default_factory=utc_now_iso)
    started_at: str | None = None
    completed_at: str | None = None


class LoadTestComparison(BaseModel):
    baseline_id: str
    baseline_label: str
    candidate_id: str
    candidate_label: str
    rows: list[dict[str, Any]] = Field(default_factory=list)
    overall: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Deployment Jobs & Playground
# ---------------------------------------------------------------------------


class DeployRequest(BaseModel):
    impl_key: str  # e.g. "qwen35_35b_a3b/custom_a"
    hardware_target: str = "a100_40gb"
    deploy_mode: Literal["colab", "simulator"] = "colab"
    name: str | None = None
    port: int | None = None
    instance_name: str | None = None
    colab_runtime_endpoint: str | None = None
    build_cuda: bool = True


class ColabRuntimeInfo(BaseModel):
    endpoint: str
    accelerator: str
    machine_shape: str = ""
    variant: str = "GPU"
    bound_sessions: list[str] = Field(default_factory=list)
    assigned_endpoint_id: str | None = None
    assigned_endpoint_name: str | None = None
    assigned_endpoint_status: str | None = None


class ColabStatusResponse(BaseModel):
    cli_installed: bool = False
    authenticated: bool = False
    active_runtimes: list[ColabRuntimeInfo] = Field(default_factory=list)
    error: str | None = None


class DeployJob(BaseModel):
    id: str = Field(default_factory=lambda: new_id("dep"))
    impl_key: str
    hardware_target: str
    deploy_mode: Literal["colab", "simulator"]
    status: Literal["queued", "running", "succeeded", "failed"] = "queued"
    endpoint_id: str | None = None
    logs: list[str] = Field(default_factory=list)
    error: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    completed_at: str | None = None


class PlaygroundRequest(BaseModel):
    logical_model: str = "qwen35_35b_a3b"
    prompt: str
    system_prompt: str | None = None
    max_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = 0.7
    enable_thinking: bool = False
    wait_for_shadow_s: float = Field(default=5.0, ge=0.0, le=30.0)


class PlaygroundResponse(BaseModel):
    trace_id: str
    logical_model: str
    primary_endpoint_id: str
    primary_endpoint_name: str
    primary_impl_id: str
    served_model_id: str = ""
    finish_reason: str | None = None
    request_payload: dict[str, Any] | None = None
    content: str
    reasoning: str = ""
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    shadow_triggered: bool = False
    shadow_pair: ShadowPair | None = None


class ControlPlaneEvent(BaseModel):
    event: str
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)
