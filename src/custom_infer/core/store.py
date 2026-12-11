"""SQLite persistence layer for the custom-infer control plane.

Stores endpoints, routing/shadowing policies, gateway request telemetry,
paired primary-vs-shadow records, load test runs, and deploy jobs.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sqlite3
import threading
from typing import Any, Sequence

from custom_infer.core.schemas import (
    DeployJob,
    Endpoint,
    EndpointCreate,
    EndpointMetrics,
    EndpointStatus,
    EndpointUpdate,
    LoadTestConfig,
    LoadTestRun,
    RequestLog,
    RoutePolicy,
    RoutePolicyUpdate,
    RouteSplitTarget,
    ShadowAggregateStats,
    ShadowConfig,
    ShadowPair,
    utc_now_iso,
)
from custom_infer.hardware import find_repo_root


def get_default_db_path() -> Path:
    root = find_repo_root()
    run_dir = root / ".run"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir / "control_plane.db"


def _percentile(values: Sequence[float], pct: float) -> float | None:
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


MAX_STORED_CONTENT_CHARS = 16_000
MAX_STORED_PAYLOAD_CHARS = 16_000


def _serialize_request_payload(payload: dict[str, Any] | None) -> str | None:
    """Serialize a request payload to bounded valid JSON for SQLite storage."""
    if payload is None:
        return None
    try:
        raw = json.dumps(payload, default=str)
    except Exception:
        return None
    if len(raw) <= MAX_STORED_PAYLOAD_CHARS:
        return raw
    # Truncate oversized message contents while keeping valid JSON structure
    slim: dict[str, Any] = {}
    for k, v in payload.items():
        if k == "messages" and isinstance(v, list):
            slim_msgs: list[Any] = []
            for msg in v[:20]:
                if isinstance(msg, dict):
                    msg_copy = dict(msg)
                    content = msg_copy.get("content")
                    if isinstance(content, str) and len(content) > 2000:
                        msg_copy["content"] = content[:2000] + "… [truncated]"
                    slim_msgs.append(msg_copy)
                else:
                    slim_msgs.append(msg)
            slim[k] = slim_msgs
        elif isinstance(v, str) and len(v) > 2000:
            slim[k] = v[:2000] + "… [truncated]"
        else:
            slim[k] = v
    slim["_truncated"] = True
    try:
        out = json.dumps(slim, default=str)
        if len(out) <= MAX_STORED_PAYLOAD_CHARS:
            return out
    except Exception:
        pass
    return json.dumps({"model": payload.get("model"), "_truncated": True})


def _parse_json_dict(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else None
    except Exception:
        return None


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS endpoints (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    logical_model TEXT NOT NULL,
    impl_key TEXT NOT NULL,
    impl_id TEXT NOT NULL,
    served_model_id TEXT NOT NULL,
    backend_type TEXT NOT NULL,
    hardware_target TEXT NOT NULL,
    base_url TEXT NOT NULL,
    api_key TEXT NOT NULL,
    status TEXT NOT NULL,
    managed INTEGER NOT NULL DEFAULT 0,
    deploy_mode TEXT NOT NULL DEFAULT 'external',
    last_health_check TEXT,
    last_health_latency_ms REAL,
    last_error TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_endpoints_logical_model ON endpoints(logical_model);

CREATE TABLE IF NOT EXISTS route_policies (
    logical_model TEXT PRIMARY KEY,
    splits_json TEXT NOT NULL DEFAULT '[]',
    shadow_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS request_logs (
    id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    logical_model TEXT NOT NULL,
    endpoint_id TEXT NOT NULL,
    endpoint_name TEXT NOT NULL,
    impl_id TEXT NOT NULL,
    served_model_id TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL,
    success INTEGER NOT NULL,
    status_code INTEGER,
    finish_reason TEXT,
    error TEXT,
    stream INTEGER NOT NULL DEFAULT 0,
    ttft_ms REAL,
    tpot_ms REAL,
    latency_s REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    output_tok_per_s REAL,
    prompt_preview TEXT NOT NULL DEFAULT '',
    response_preview TEXT NOT NULL DEFAULT '',
    request_payload_json TEXT,
    response_content TEXT NOT NULL DEFAULT '',
    reasoning_content TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_request_logs_created ON request_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_request_logs_endpoint ON request_logs(endpoint_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_request_logs_trace ON request_logs(trace_id);

CREATE TABLE IF NOT EXISTS shadow_pairs (
    trace_id TEXT PRIMARY KEY,
    logical_model TEXT NOT NULL,
    primary_endpoint_id TEXT NOT NULL,
    primary_endpoint_name TEXT NOT NULL,
    primary_impl_id TEXT NOT NULL,
    shadow_endpoint_id TEXT NOT NULL,
    shadow_endpoint_name TEXT NOT NULL,
    shadow_impl_id TEXT NOT NULL,
    primary_success INTEGER NOT NULL,
    shadow_success INTEGER NOT NULL,
    primary_error TEXT,
    shadow_error TEXT,
    primary_ttft_ms REAL,
    shadow_ttft_ms REAL,
    primary_tpot_ms REAL,
    shadow_tpot_ms REAL,
    primary_latency_s REAL NOT NULL,
    shadow_latency_s REAL NOT NULL,
    primary_tokens INTEGER NOT NULL DEFAULT 0,
    shadow_tokens INTEGER NOT NULL DEFAULT 0,
    ttft_delta_ms REAL,
    tpot_delta_ms REAL,
    latency_delta_s REAL,
    token_ratio REAL,
    prompt_preview TEXT NOT NULL DEFAULT '',
    primary_preview TEXT NOT NULL DEFAULT '',
    shadow_preview TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_shadow_pairs_created ON shadow_pairs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_shadow_pairs_model ON shadow_pairs(logical_model, created_at DESC);

CREATE TABLE IF NOT EXISTS load_test_runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    logical_model TEXT NOT NULL,
    config_json TEXT NOT NULL,
    endpoint_a_label TEXT,
    endpoint_b_label TEXT,
    progress_pct REAL NOT NULL DEFAULT 0.0,
    progress_message TEXT NOT NULL DEFAULT '',
    results_json TEXT NOT NULL DEFAULT '{}',
    comparison_json TEXT,
    error TEXT,
    source TEXT NOT NULL DEFAULT 'live',
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_load_test_runs_created ON load_test_runs(created_at DESC);

CREATE TABLE IF NOT EXISTS deploy_jobs (
    id TEXT PRIMARY KEY,
    impl_key TEXT NOT NULL,
    hardware_target TEXT NOT NULL,
    deploy_mode TEXT NOT NULL,
    status TEXT NOT NULL,
    endpoint_id TEXT,
    logs_json TEXT NOT NULL DEFAULT '[]',
    error TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);
"""


class ControlPlaneStore:
    """Thread-safe SQLite store for control-plane state and telemetry."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else get_default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_schema_unlocked()
            self._conn.commit()

    def _migrate_schema_unlocked(self) -> None:
        """Apply idempotent ALTER TABLE migrations for existing SQLite databases."""
        existing_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(request_logs)").fetchall()
        }
        migrations: list[tuple[str, str]] = [
            ("served_model_id", "TEXT NOT NULL DEFAULT ''"),
            ("finish_reason", "TEXT"),
            ("request_payload_json", "TEXT"),
            ("response_content", "TEXT NOT NULL DEFAULT ''"),
            ("reasoning_content", "TEXT NOT NULL DEFAULT ''"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                self._conn.execute(
                    f"ALTER TABLE request_logs ADD COLUMN {col_name} {col_def}"
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------

    def _row_to_endpoint(self, row: sqlite3.Row, include_metrics: bool = True) -> Endpoint:
        ep = Endpoint(
            id=row["id"],
            name=row["name"],
            logical_model=row["logical_model"],
            impl_key=row["impl_key"],
            impl_id=row["impl_id"],
            served_model_id=row["served_model_id"],
            backend_type=row["backend_type"],
            hardware_target=row["hardware_target"],
            base_url=row["base_url"],
            api_key=row["api_key"],
            status=row["status"],
            managed=bool(row["managed"]),
            deploy_mode=row["deploy_mode"],
            last_health_check=row["last_health_check"],
            last_health_latency_ms=row["last_health_latency_ms"],
            last_error=row["last_error"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
        if include_metrics:
            ep.metrics = self.get_endpoint_metrics(ep.id)
        return ep

    def create_endpoint(self, req: EndpointCreate) -> Endpoint:
        impl_id = req.impl_id or (req.impl_key.split("/")[-1] if "/" in req.impl_key else req.impl_key)
        ep = Endpoint(
            id=req.id or Endpoint(name=req.name, logical_model=req.logical_model, impl_key=req.impl_key, impl_id=impl_id, served_model_id=req.served_model_id, base_url=req.base_url).id,
            name=req.name,
            logical_model=req.logical_model,
            impl_key=req.impl_key,
            impl_id=impl_id,
            served_model_id=req.served_model_id,
            backend_type=req.backend_type,
            hardware_target=req.hardware_target,
            base_url=req.base_url,
            api_key=req.api_key,
            status=req.status,
            managed=req.managed,
            deploy_mode=req.deploy_mode,
            metadata=req.metadata,
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO endpoints (
                    id, name, logical_model, impl_key, impl_id, served_model_id,
                    backend_type, hardware_target, base_url, api_key, status,
                    managed, deploy_mode, last_health_check, last_health_latency_ms,
                    last_error, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ep.id,
                    ep.name,
                    ep.logical_model,
                    ep.impl_key,
                    ep.impl_id,
                    ep.served_model_id,
                    ep.backend_type,
                    ep.hardware_target,
                    ep.base_url,
                    ep.api_key,
                    ep.status,
                    int(ep.managed),
                    ep.deploy_mode,
                    ep.last_health_check,
                    ep.last_health_latency_ms,
                    ep.last_error,
                    json.dumps(ep.metadata),
                    ep.created_at,
                    ep.updated_at,
                ),
            )
            self._conn.commit()
            # Ensure a default route policy exists if this is the first endpoint for the logical model
            policy = self.get_route_policy(ep.logical_model)
            if not policy.splits:
                self.upsert_route_policy(
                    ep.logical_model,
                    RoutePolicyUpdate(
                        splits=[RouteSplitTarget(endpoint_id=ep.id, weight_pct=100.0)],
                        shadow=policy.shadow,
                    ),
                )
        return ep

    def list_endpoints(self, logical_model: str | None = None, include_metrics: bool = True) -> list[Endpoint]:
        with self._lock:
            if logical_model:
                rows = self._conn.execute(
                    "SELECT * FROM endpoints WHERE logical_model = ? ORDER BY created_at ASC",
                    (logical_model,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM endpoints ORDER BY created_at ASC"
                ).fetchall()
        return [self._row_to_endpoint(r, include_metrics=include_metrics) for r in rows]

    def get_endpoint(self, endpoint_id: str, include_metrics: bool = True) -> Endpoint | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM endpoints WHERE id = ?", (endpoint_id,)
            ).fetchone()
        return self._row_to_endpoint(row, include_metrics=include_metrics) if row else None

    def update_endpoint(self, endpoint_id: str, patch: EndpointUpdate) -> Endpoint | None:
        existing = self.get_endpoint(endpoint_id, include_metrics=False)
        if existing is None:
            return None
        data = existing.model_dump()
        for k, v in patch.model_dump(exclude_none=True).items():
            data[k] = v
        data["updated_at"] = utc_now_iso()
        updated = Endpoint(**data)
        with self._lock:
            self._conn.execute(
                """
                UPDATE endpoints
                SET name=?, served_model_id=?, hardware_target=?, base_url=?,
                    api_key=?, status=?, metadata_json=?, updated_at=?
                WHERE id=?
                """,
                (
                    updated.name,
                    updated.served_model_id,
                    updated.hardware_target,
                    updated.base_url,
                    updated.api_key,
                    updated.status,
                    json.dumps(updated.metadata),
                    updated.updated_at,
                    endpoint_id,
                ),
            )
            self._conn.commit()
        return self.get_endpoint(endpoint_id)

    def update_endpoint_health(
        self,
        endpoint_id: str,
        *,
        status: EndpointStatus,
        latency_ms: float | None = None,
        error: str | None = None,
        served_model_id: str | None = None,
    ) -> Endpoint | None:
        now = utc_now_iso()
        with self._lock:
            if served_model_id:
                self._conn.execute(
                    """
                    UPDATE endpoints
                    SET status=?, last_health_check=?, last_health_latency_ms=?,
                        last_error=?, served_model_id=?, updated_at=?
                    WHERE id=?
                    """,
                    (status, now, latency_ms, error, served_model_id, now, endpoint_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE endpoints
                    SET status=?, last_health_check=?, last_health_latency_ms=?,
                        last_error=?, updated_at=?
                    WHERE id=?
                    """,
                    (status, now, latency_ms, error, now, endpoint_id),
                )
            self._conn.commit()
        return self.get_endpoint(endpoint_id, include_metrics=False)

    def delete_endpoint(self, endpoint_id: str) -> bool:
        with self._lock:
            ep = self.get_endpoint(endpoint_id, include_metrics=False)
            if ep is None:
                return False
            self._conn.execute("DELETE FROM endpoints WHERE id = ?", (endpoint_id,))
            # Clean up route policy referencing this endpoint
            policy = self.get_route_policy(ep.logical_model)
            remaining = [s for s in policy.splits if s.endpoint_id != endpoint_id]
            shadow = policy.shadow
            if shadow.target_endpoint_id == endpoint_id:
                shadow = ShadowConfig(enabled=False, target_endpoint_id=None, sample_pct=0.0)
            if remaining:
                total = sum(s.weight_pct for s in remaining)
                if total > 0:
                    normalized = [
                        RouteSplitTarget(
                            endpoint_id=s.endpoint_id,
                            weight_pct=round((s.weight_pct / total) * 100.0, 2),
                        )
                        for s in remaining
                    ]
                    diff = round(100.0 - sum(s.weight_pct for s in normalized), 2)
                    normalized[0].weight_pct = round(normalized[0].weight_pct + diff, 2)
                    remaining = normalized
                else:
                    even = round(100.0 / len(remaining), 2)
                    remaining = [
                        RouteSplitTarget(endpoint_id=s.endpoint_id, weight_pct=even)
                        for s in remaining
                    ]
                    diff = round(100.0 - sum(s.weight_pct for s in remaining), 2)
                    remaining[0].weight_pct = round(remaining[0].weight_pct + diff, 2)
            self._save_route_policy_unlocked(
                RoutePolicy(
                    logical_model=ep.logical_model,
                    splits=remaining,
                    shadow=shadow,
                    updated_at=utc_now_iso(),
                )
            )
            self._conn.commit()
            return True

    # ------------------------------------------------------------------
    # Route & Shadowing Policies
    # ------------------------------------------------------------------

    def _save_route_policy_unlocked(self, policy: RoutePolicy) -> None:
        self._conn.execute(
            """
            INSERT INTO route_policies (logical_model, splits_json, shadow_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(logical_model) DO UPDATE SET
                splits_json=excluded.splits_json,
                shadow_json=excluded.shadow_json,
                updated_at=excluded.updated_at
            """,
            (
                policy.logical_model,
                json.dumps([s.model_dump() for s in policy.splits]),
                json.dumps(policy.shadow.model_dump()),
                policy.updated_at,
            ),
        )

    def get_route_policy(self, logical_model: str) -> RoutePolicy:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM route_policies WHERE logical_model = ?",
                (logical_model,),
            ).fetchone()
        if row is None:
            return RoutePolicy(logical_model=logical_model)
        splits = [RouteSplitTarget(**item) for item in json.loads(row["splits_json"] or "[]")]
        shadow = ShadowConfig(**json.loads(row["shadow_json"] or "{}"))
        return RoutePolicy(
            logical_model=logical_model,
            splits=splits,
            shadow=shadow,
            updated_at=row["updated_at"],
        )

    def list_route_policies(self) -> list[RoutePolicy]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM route_policies ORDER BY logical_model ASC").fetchall()
        out: list[RoutePolicy] = []
        for row in rows:
            splits = [RouteSplitTarget(**item) for item in json.loads(row["splits_json"] or "[]")]
            shadow = ShadowConfig(**json.loads(row["shadow_json"] or "{}"))
            out.append(
                RoutePolicy(
                    logical_model=row["logical_model"],
                    splits=splits,
                    shadow=shadow,
                    updated_at=row["updated_at"],
                )
            )
        return out

    def upsert_route_policy(self, logical_model: str, update: RoutePolicyUpdate) -> RoutePolicy:
        policy = RoutePolicy(
            logical_model=logical_model,
            splits=update.splits,
            shadow=update.shadow,
            updated_at=utc_now_iso(),
        )
        with self._lock:
            self._save_route_policy_unlocked(policy)
            self._conn.commit()
        return policy

    # ------------------------------------------------------------------
    # Request Telemetry & Shadow Pairs
    # ------------------------------------------------------------------

    def record_request_log(self, log: RequestLog) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO request_logs (
                    id, trace_id, logical_model, endpoint_id, endpoint_name, impl_id,
                    served_model_id, role, success, status_code, finish_reason, error,
                    stream, ttft_ms, tpot_ms, latency_s, prompt_tokens,
                    completion_tokens, output_tok_per_s, prompt_preview,
                    response_preview, request_payload_json, response_content,
                    reasoning_content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log.id,
                    log.trace_id,
                    log.logical_model,
                    log.endpoint_id,
                    log.endpoint_name,
                    log.impl_id,
                    log.served_model_id,
                    log.role,
                    int(log.success),
                    log.status_code,
                    log.finish_reason,
                    log.error,
                    int(log.stream),
                    log.ttft_ms,
                    log.tpot_ms,
                    log.latency_s,
                    log.prompt_tokens,
                    log.completion_tokens,
                    log.output_tok_per_s,
                    log.prompt_preview[:300],
                    log.response_preview[:500],
                    _serialize_request_payload(log.request_payload),
                    log.response_content[:MAX_STORED_CONTENT_CHARS],
                    log.reasoning_content[:MAX_STORED_CONTENT_CHARS],
                    log.created_at,
                ),
            )
            self._conn.commit()

    def list_request_logs(
        self,
        *,
        logical_model: str | None = None,
        endpoint_id: str | None = None,
        role: str | None = None,
        limit: int = 100,
    ) -> list[RequestLog]:
        clauses: list[str] = []
        params: list[Any] = []
        if logical_model:
            clauses.append("logical_model = ?")
            params.append(logical_model)
        if endpoint_id:
            clauses.append("endpoint_id = ?")
            params.append(endpoint_id)
        if role:
            clauses.append("role = ?")
            params.append(role)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 500)))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM request_logs {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [
            RequestLog(
                id=r["id"],
                trace_id=r["trace_id"],
                logical_model=r["logical_model"],
                endpoint_id=r["endpoint_id"],
                endpoint_name=r["endpoint_name"],
                impl_id=r["impl_id"],
                served_model_id=r["served_model_id"] or "",
                role=r["role"],
                success=bool(r["success"]),
                status_code=r["status_code"],
                finish_reason=r["finish_reason"],
                error=r["error"],
                stream=bool(r["stream"]),
                ttft_ms=r["ttft_ms"],
                tpot_ms=r["tpot_ms"],
                latency_s=r["latency_s"],
                prompt_tokens=r["prompt_tokens"],
                completion_tokens=r["completion_tokens"],
                output_tok_per_s=r["output_tok_per_s"],
                prompt_preview=r["prompt_preview"],
                response_preview=r["response_preview"],
                request_payload=_parse_json_dict(r["request_payload_json"]),
                response_content=r["response_content"] or "",
                reasoning_content=r["reasoning_content"] or "",
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def get_endpoint_metrics(self, endpoint_id: str, window_seconds: int = 300) -> EndpointMetrics:
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=window_seconds)).isoformat()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, success, ttft_ms, tpot_ms, latency_s, output_tok_per_s
                FROM request_logs
                WHERE endpoint_id = ? AND created_at >= ?
                """,
                (endpoint_id, cutoff),
            ).fetchall()
        if not rows:
            return EndpointMetrics(window_seconds=window_seconds)

        total = len(rows)
        errors = sum(1 for r in rows if not r["success"])
        shadow_count = sum(1 for r in rows if r["role"] == "shadow")
        ok_rows = [r for r in rows if r["success"]]
        ttfts = [r["ttft_ms"] for r in ok_rows if r["ttft_ms"] is not None]
        tpots = [r["tpot_ms"] for r in ok_rows if r["tpot_ms"] is not None]
        lats = [r["latency_s"] for r in ok_rows if r["latency_s"] is not None]
        tps_vals = [r["output_tok_per_s"] for r in ok_rows if r["output_tok_per_s"] is not None]

        return EndpointMetrics(
            window_seconds=window_seconds,
            request_count=total,
            error_count=errors,
            error_rate_pct=round((errors / total) * 100.0, 2) if total else 0.0,
            rps=round(total / float(window_seconds), 3),
            avg_output_tok_per_s=round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else None,
            ttft_p50_ms=round(_percentile(ttfts, 50), 1) if ttfts else None,
            ttft_p95_ms=round(_percentile(ttfts, 95), 1) if ttfts else None,
            tpot_mean_ms=round(sum(tpots) / len(tpots), 2) if tpots else None,
            latency_p50_s=round(_percentile(lats, 50), 3) if lats else None,
            shadow_count=shadow_count,
        )

    def record_shadow_pair(self, pair: ShadowPair) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO shadow_pairs (
                    trace_id, logical_model,
                    primary_endpoint_id, primary_endpoint_name, primary_impl_id,
                    shadow_endpoint_id, shadow_endpoint_name, shadow_impl_id,
                    primary_success, shadow_success, primary_error, shadow_error,
                    primary_ttft_ms, shadow_ttft_ms, primary_tpot_ms, shadow_tpot_ms,
                    primary_latency_s, shadow_latency_s, primary_tokens, shadow_tokens,
                    ttft_delta_ms, tpot_delta_ms, latency_delta_s, token_ratio,
                    prompt_preview, primary_preview, shadow_preview, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pair.trace_id,
                    pair.logical_model,
                    pair.primary_endpoint_id,
                    pair.primary_endpoint_name,
                    pair.primary_impl_id,
                    pair.shadow_endpoint_id,
                    pair.shadow_endpoint_name,
                    pair.shadow_impl_id,
                    int(pair.primary_success),
                    int(pair.shadow_success),
                    pair.primary_error,
                    pair.shadow_error,
                    pair.primary_ttft_ms,
                    pair.shadow_ttft_ms,
                    pair.primary_tpot_ms,
                    pair.shadow_tpot_ms,
                    pair.primary_latency_s,
                    pair.shadow_latency_s,
                    pair.primary_tokens,
                    pair.shadow_tokens,
                    pair.ttft_delta_ms,
                    pair.tpot_delta_ms,
                    pair.latency_delta_s,
                    pair.token_ratio,
                    pair.prompt_preview[:300],
                    pair.primary_preview[:500],
                    pair.shadow_preview[:500],
                    pair.created_at,
                ),
            )
            self._conn.commit()

    def _row_to_shadow_pair(self, r: sqlite3.Row) -> ShadowPair:
        return ShadowPair(
            trace_id=r["trace_id"],
            logical_model=r["logical_model"],
            primary_endpoint_id=r["primary_endpoint_id"],
            primary_endpoint_name=r["primary_endpoint_name"],
            primary_impl_id=r["primary_impl_id"],
            shadow_endpoint_id=r["shadow_endpoint_id"],
            shadow_endpoint_name=r["shadow_endpoint_name"],
            shadow_impl_id=r["shadow_impl_id"],
            primary_success=bool(r["primary_success"]),
            shadow_success=bool(r["shadow_success"]),
            primary_error=r["primary_error"],
            shadow_error=r["shadow_error"],
            primary_ttft_ms=r["primary_ttft_ms"],
            shadow_ttft_ms=r["shadow_ttft_ms"],
            primary_tpot_ms=r["primary_tpot_ms"],
            shadow_tpot_ms=r["shadow_tpot_ms"],
            primary_latency_s=r["primary_latency_s"],
            shadow_latency_s=r["shadow_latency_s"],
            primary_tokens=r["primary_tokens"],
            shadow_tokens=r["shadow_tokens"],
            ttft_delta_ms=r["ttft_delta_ms"],
            tpot_delta_ms=r["tpot_delta_ms"],
            latency_delta_s=r["latency_delta_s"],
            token_ratio=r["token_ratio"],
            prompt_preview=r["prompt_preview"],
            primary_preview=r["primary_preview"],
            shadow_preview=r["shadow_preview"],
            created_at=r["created_at"],
        )

    def get_shadow_pair(self, trace_id: str) -> ShadowPair | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shadow_pairs WHERE trace_id = ?", (trace_id,)
            ).fetchone()
        return self._row_to_shadow_pair(row) if row else None

    def list_shadow_pairs(
        self, *, logical_model: str | None = None, limit: int = 50
    ) -> list[ShadowPair]:
        limit = max(1, min(limit, 500))
        with self._lock:
            if logical_model:
                rows = self._conn.execute(
                    "SELECT * FROM shadow_pairs WHERE logical_model = ? ORDER BY created_at DESC LIMIT ?",
                    (logical_model, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM shadow_pairs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_shadow_pair(r) for r in rows]

    def get_shadow_stats(self, logical_model: str, limit: int = 200) -> ShadowAggregateStats:
        pairs = self.list_shadow_pairs(logical_model=logical_model, limit=limit)
        if not pairs:
            return ShadowAggregateStats(logical_model=logical_model)
        total = len(pairs)
        p_err = sum(1 for p in pairs if not p.primary_success)
        s_err = sum(1 for p in pairs if not p.shadow_success)
        p_ttfts = [p.primary_ttft_ms for p in pairs if p.primary_success and p.primary_ttft_ms is not None]
        s_ttfts = [p.shadow_ttft_ms for p in pairs if p.shadow_success and p.shadow_ttft_ms is not None]
        p_tpots = [p.primary_tpot_ms for p in pairs if p.primary_success and p.primary_tpot_ms is not None]
        s_tpots = [p.shadow_tpot_ms for p in pairs if p.shadow_success and p.shadow_tpot_ms is not None]
        p_lats = [p.primary_latency_s for p in pairs if p.primary_success]
        s_lats = [p.shadow_latency_s for p in pairs if p.shadow_success]

        p_ttft_p50 = _percentile(p_ttfts, 50)
        s_ttft_p50 = _percentile(s_ttfts, 50)
        p_tpot_mean = (sum(p_tpots) / len(p_tpots)) if p_tpots else None
        s_tpot_mean = (sum(s_tpots) / len(s_tpots)) if s_tpots else None

        tpot_speedup_pct = None
        if p_tpot_mean and s_tpot_mean and p_tpot_mean > 0:
            tpot_speedup_pct = round(((p_tpot_mean - s_tpot_mean) / p_tpot_mean) * 100.0, 1)

        ttft_delta_pct = None
        if p_ttft_p50 and s_ttft_p50 and p_ttft_p50 > 0:
            ttft_delta_pct = round(((s_ttft_p50 - p_ttft_p50) / p_ttft_p50) * 100.0, 1)

        return ShadowAggregateStats(
            logical_model=logical_model,
            total_pairs=total,
            primary_error_rate_pct=round((p_err / total) * 100.0, 2),
            shadow_error_rate_pct=round((s_err / total) * 100.0, 2),
            primary_ttft_p50_ms=round(p_ttft_p50, 1) if p_ttft_p50 is not None else None,
            shadow_ttft_p50_ms=round(s_ttft_p50, 1) if s_ttft_p50 is not None else None,
            primary_tpot_mean_ms=round(p_tpot_mean, 2) if p_tpot_mean is not None else None,
            shadow_tpot_mean_ms=round(s_tpot_mean, 2) if s_tpot_mean is not None else None,
            primary_latency_p50_s=round(_percentile(p_lats, 50), 3) if p_lats else None,
            shadow_latency_p50_s=round(_percentile(s_lats, 50), 3) if s_lats else None,
            tpot_speedup_pct=tpot_speedup_pct,
            ttft_delta_pct=ttft_delta_pct,
        )

    # ------------------------------------------------------------------
    # Load Test Runs & Benchmark JSON Importer
    # ------------------------------------------------------------------

    def save_load_test_run(self, run: LoadTestRun) -> LoadTestRun:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO load_test_runs (
                    id, name, mode, status, logical_model, config_json,
                    endpoint_a_label, endpoint_b_label, progress_pct, progress_message,
                    results_json, comparison_json, error, source,
                    created_at, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.id,
                    run.name,
                    run.mode,
                    run.status,
                    run.logical_model,
                    json.dumps(run.config.model_dump()),
                    run.endpoint_a_label,
                    run.endpoint_b_label,
                    run.progress_pct,
                    run.progress_message,
                    json.dumps(run.results),
                    json.dumps(run.comparison) if run.comparison is not None else None,
                    run.error,
                    run.source,
                    run.created_at,
                    run.started_at,
                    run.completed_at,
                ),
            )
            self._conn.commit()
        return run

    def _row_to_load_test_run(self, r: sqlite3.Row) -> LoadTestRun:
        return LoadTestRun(
            id=r["id"],
            name=r["name"],
            mode=r["mode"],
            status=r["status"],
            logical_model=r["logical_model"],
            config=LoadTestConfig(**json.loads(r["config_json"])),
            endpoint_a_label=r["endpoint_a_label"],
            endpoint_b_label=r["endpoint_b_label"],
            progress_pct=r["progress_pct"],
            progress_message=r["progress_message"],
            results=json.loads(r["results_json"] or "{}"),
            comparison=json.loads(r["comparison_json"]) if r["comparison_json"] else None,
            error=r["error"],
            source=r["source"],
            created_at=r["created_at"],
            started_at=r["started_at"],
            completed_at=r["completed_at"],
        )

    def get_load_test_run(self, run_id: str) -> LoadTestRun | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM load_test_runs WHERE id = ?", (run_id,)
            ).fetchone()
        return self._row_to_load_test_run(row) if row else None

    def list_load_test_runs(self, limit: int = 50) -> list[LoadTestRun]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM load_test_runs ORDER BY created_at DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
        return [self._row_to_load_test_run(r) for r in rows]

    def delete_load_test_run(self, run_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM load_test_runs WHERE id = ?", (run_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def import_benchmark_jsons(self, benchmarks_dir: Path | None = None) -> int:
        """Idempotently import existing benchmarks/*.json snapshots into load_test_runs."""
        bdir = benchmarks_dir or (find_repo_root() / "benchmarks")
        if not bdir.is_dir():
            return 0
        imported = 0
        for path in sorted(bdir.glob("*.json")):
            run_id = f"hist_{path.stem}"
            if self.get_load_test_run(run_id) is not None:
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict) or ("runs" not in raw and "summaries" not in raw):
                continue
            cfg_raw = raw.get("config", {}) if isinstance(raw.get("config"), dict) else {}
            conc_levels = cfg_raw.get("concurrency_levels") or []
            if not conc_levels and isinstance(raw.get("runs"), list):
                conc_levels = [
                    int(r["summary"]["concurrency"])
                    for r in raw["runs"]
                    if isinstance(r, dict) and isinstance(r.get("summary"), dict)
                ]
            ts = cfg_raw.get("timestamp_utc") or utc_now_iso()
            pretty_name = path.stem.replace("_", " ")
            label = "A100 Stock vLLM" if "stock" in path.stem or "baseline" in path.stem else "A100 Custom SM80 (custom_a)"
            cfg = LoadTestConfig(
                name=pretty_name,
                mode="single",
                logical_model="qwen35_35b_a3b",
                concurrency_levels=conc_levels or [1, 4, 8, 16],
                requests_per_level=int(cfg_raw.get("requests", 16)),
                max_tokens=int(cfg_raw.get("max_tokens", 256)),
                prompt_profile=str(cfg_raw.get("prompt_profile", "mixed")),
                thinking=bool(cfg_raw.get("thinking", False)),
                temperature=float(cfg_raw.get("temperature", 0.7)),
                seed=int(cfg_raw.get("seed", 42)),
            )
            run = LoadTestRun(
                id=run_id,
                name=f"[Historical] {pretty_name}",
                mode="single",
                status="completed",
                logical_model="qwen35_35b_a3b",
                config=cfg,
                endpoint_a_label=label,
                progress_pct=100.0,
                progress_message=f"Imported from benchmarks/{path.name}",
                results={"a": raw},
                source="imported",
                created_at=ts,
                started_at=ts,
                completed_at=ts,
            )
            self.save_load_test_run(run)
            imported += 1
        return imported

    # ------------------------------------------------------------------
    # Deploy Jobs
    # ------------------------------------------------------------------

    def save_deploy_job(self, job: DeployJob) -> DeployJob:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO deploy_jobs (
                    id, impl_key, hardware_target, deploy_mode, status,
                    endpoint_id, logs_json, error, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.impl_key,
                    job.hardware_target,
                    job.deploy_mode,
                    job.status,
                    job.endpoint_id,
                    json.dumps(job.logs),
                    job.error,
                    job.created_at,
                    job.completed_at,
                ),
            )
            self._conn.commit()
        return job

    def get_deploy_job(self, job_id: str) -> DeployJob | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM deploy_jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        return DeployJob(
            id=row["id"],
            impl_key=row["impl_key"],
            hardware_target=row["hardware_target"],
            deploy_mode=row["deploy_mode"],
            status=row["status"],
            endpoint_id=row["endpoint_id"],
            logs=json.loads(row["logs_json"] or "[]"),
            error=row["error"],
            created_at=row["created_at"],
            completed_at=row["completed_at"],
        )

    def list_deploy_jobs(self, limit: int = 30) -> list[DeployJob]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM deploy_jobs ORDER BY created_at DESC LIMIT ?",
                (max(1, min(limit, 100)),),
            ).fetchall()
        return [
            DeployJob(
                id=r["id"],
                impl_key=r["impl_key"],
                hardware_target=r["hardware_target"],
                deploy_mode=r["deploy_mode"],
                status=r["status"],
                endpoint_id=r["endpoint_id"],
                logs=json.loads(r["logs_json"] or "[]"),
                error=r["error"],
                created_at=r["created_at"],
                completed_at=r["completed_at"],
            )
            for r in rows
        ]
