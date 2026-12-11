#!/usr/bin/env python3
"""Mini hypothesize -> apply -> benchmark -> log loop helper for A100/H100 tuning."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from custom_infer.hardware import find_repo_root


def _load_summaries(json_path: Path) -> dict[int, dict]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if "runs" in data:
        return {
            int(r["summary"]["concurrency"]): r["summary"]
            for r in data["runs"]
            if isinstance(r, dict) and isinstance(r.get("summary"), dict)
        }
    return {int(s["concurrency"]): s for s in data.get("summaries", [])}


def _fmt_delta(base: float | None, curr: float | None) -> str:
    if base is None or curr is None or base == 0:
        return "n/a"
    pct = ((curr - base) / base) * 100.0
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def record_experiment(
    *,
    name: str,
    hypothesis: str,
    changes: str,
    json_path: Path,
    baseline_path: Path | None,
    log_path: Path,
) -> str:
    curr = _load_summaries(json_path)
    base = _load_summaries(baseline_path) if (baseline_path and baseline_path.is_file()) else None
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        f"\n## {name} ({ts})",
        f"- **Hypothesis**: {hypothesis}",
        f"- **Changes**: {changes}",
        f"- **Raw JSON**: `{json_path}`",
        "",
        "| Conc | Out tok/s | vs Base | Tot tok/s | Per-req tok/s | TTFT p50 (ms) | TPOT mean (ms) | E2E p50 (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for conc in sorted(curr.keys()):
        s = curr[conc]
        b = base.get(conc) if base else None
        out_tps = s.get("output_tok_per_s", 0.0)
        tot_tps = s.get("total_tok_per_s", 0.0)
        per_req = s.get("per_req_output_tok_per_s_mean", 0.0)
        ttft = s.get("ttft_p50_ms")
        tpot = s.get("tpot_mean_ms")
        e2e = s.get("latency_p50_s")
        delta = _fmt_delta(b.get("output_tok_per_s") if b else None, out_tps)
        lines.append(
            f"| {conc} | **{out_tps:.1f}** | {delta} | {tot_tps:.1f} | {per_req:.1f} | "
            f"{ttft:.1f} | {tpot:.2f} | {e2e:.2f} |"
            if None not in (ttft, tpot, e2e)
            else f"| {conc} | **{out_tps:.1f}** | {delta} | {tot_tps:.1f} | {per_req:.1f} | - | - | - |"
        )
    lines.append("")
    block = "\n".join(lines)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.is_file():
        log_path.write_text(
            "# Inference Optimization Experiment Loop\n\n"
            "Structured hypothesize -> change -> benchmark -> review log.\n",
            encoding="utf-8",
        )
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(block)
    return block


def main(argv: list[str] | None = None) -> int:
    root = find_repo_root()
    parser = argparse.ArgumentParser(description="Run a benchmark iteration and append to benchmarks/experiment_log.md.")
    parser.add_argument("--name", required=True, help="Short experiment ID/name (e.g. exp00_baseline, exp01_tuned_fp16_state).")
    parser.add_argument("--hypothesis", required=True, help="What we expect to improve and why.")
    parser.add_argument("--changes", required=True, help="Exact flags/kernel changes applied.")
    parser.add_argument("--concurrency", default="1,4,8,16", help="Comma-separated concurrency levels.")
    parser.add_argument("--requests", type=int, default=16, help="Requests per concurrency level.")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max output tokens per request.")
    parser.add_argument("--prompt-profile", default="mixed", help="Prompt profile: short|medium|long|mixed.")
    parser.add_argument("--baseline-json", type=Path, default=root / "benchmarks" / "exp00_baseline.json")
    parser.add_argument("--log", type=Path, default=root / "benchmarks" / "experiment_log.md")
    args = parser.parse_args(argv)

    out_dir = root / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.name}.json"

    cmd = [
        str(root / "scripts" / "run_load_test.sh"),
        "--concurrency",
        args.concurrency,
        "--requests",
        str(args.requests),
        "--max-tokens",
        str(args.max_tokens),
        "--prompt-profile",
        args.prompt_profile,
        "--json",
        str(out_json),
    ]
    print(f"Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(root))
    if proc.returncode != 0:
        return proc.returncode

    base = None if out_json.resolve() == args.baseline_json.resolve() else args.baseline_json
    block = record_experiment(
        name=args.name,
        hypothesis=args.hypothesis,
        changes=args.changes,
        json_path=out_json,
        baseline_path=base,
        log_path=args.log,
    )
    print(block)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
