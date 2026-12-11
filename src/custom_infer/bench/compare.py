#!/usr/bin/env python3
"""Compare two or more load_test.py JSON benchmark reports side-by-side."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from custom_infer.core.schemas import LoadTestComparison


def extract_summaries_by_concurrency(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Extract {concurrency: summary_dict} from a load_test JSON report."""
    by_conc: dict[int, dict[str, Any]] = {}
    if not isinstance(report, dict):
        return by_conc
    if "runs" in report and isinstance(report["runs"], list):
        for run in report["runs"]:
            s = run.get("summary") if isinstance(run, dict) else None
            if isinstance(s, dict) and s.get("concurrency") is not None:
                by_conc[int(s["concurrency"])] = s
    else:
        for entry in report.get("summaries", []):
            if isinstance(entry, dict) and entry.get("concurrency") is not None:
                by_conc[int(entry["concurrency"])] = entry
    return dict(sorted(by_conc.items()))


def extract_by_profile(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Extract {concurrency: by_profile_dict} from a load_test JSON report."""
    out: dict[int, dict[str, Any]] = {}
    if not isinstance(report, dict):
        return out
    runs = report.get("runs")
    if isinstance(runs, list):
        for run in runs:
            if not isinstance(run, dict):
                continue
            s = run.get("summary")
            bp = run.get("by_profile")
            if isinstance(s, dict) and s.get("concurrency") is not None and isinstance(bp, dict):
                out[int(s["concurrency"])] = bp
    return dict(sorted(out.items()))


def _to_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _round_opt(val: Any, digits: int) -> float | None:
    num = _to_float(val)
    return round(num, digits) if num is not None else None


def _pct_delta_num(base: float | None, cand: float | None, digits: int = 2) -> float | None:
    if base is None or cand is None or base == 0:
        return None
    return round(((cand - base) / base) * 100.0, digits)


def _speedup_higher_is_better(base: float | None, cand: float | None, digits: int = 2) -> float | None:
    if base is None or cand is None or base <= 0:
        return None
    return round(cand / base, digits)


def _speedup_lower_is_better(base: float | None, cand: float | None, digits: int = 2) -> float | None:
    if base is None or cand is None or cand <= 0:
        return None
    return round(base / cand, digits)


def _error_rate_pct(summary: dict[str, Any]) -> float:
    total = _to_float(summary.get("total_requests")) or 0.0
    failed = _to_float(summary.get("failed")) or 0.0
    if total <= 0:
        return 0.0
    return round((failed / total) * 100.0, 2)


def _mean_opt(values: list[float | None], digits: int = 2) -> float | None:
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return round(sum(nums) / len(nums), digits)


def compute_comparison(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    baseline_id: str,
    baseline_label: str,
    candidate_id: str,
    candidate_label: str,
) -> LoadTestComparison:
    """Compute structured per-concurrency and aggregate comparison between two reports."""
    base_map = extract_summaries_by_concurrency(baseline_report)
    cand_map = extract_summaries_by_concurrency(candidate_report)

    overlapping = sorted(set(base_map.keys()) & set(cand_map.keys()))
    rows: list[dict[str, Any]] = []

    for conc in overlapping:
        b = base_map[conc]
        c = cand_map[conc]

        b_out = _to_float(b.get("output_tok_per_s"))
        c_out = _to_float(c.get("output_tok_per_s"))
        b_tot = _to_float(b.get("total_tok_per_s"))
        c_tot = _to_float(c.get("total_tok_per_s"))
        b_ttft = _to_float(b.get("ttft_p50_ms"))
        c_ttft = _to_float(c.get("ttft_p50_ms"))
        b_tpot = _to_float(b.get("tpot_mean_ms"))
        c_tpot = _to_float(c.get("tpot_mean_ms"))
        b_lat = _to_float(b.get("latency_p50_s"))
        c_lat = _to_float(c.get("latency_p50_s"))

        rows.append(
            {
                "concurrency": conc,
                "base_out_tps": _round_opt(b_out, 2),
                "cand_out_tps": _round_opt(c_out, 2),
                "out_tps_delta_pct": _pct_delta_num(b_out, c_out, 1),
                "out_tps_speedup_x": _speedup_higher_is_better(b_out, c_out, 2),
                "base_tot_tps": _round_opt(b_tot, 2),
                "cand_tot_tps": _round_opt(c_tot, 2),
                "tot_tps_delta_pct": _pct_delta_num(b_tot, c_tot, 1),
                "base_ttft_p50_ms": _round_opt(b_ttft, 2),
                "cand_ttft_p50_ms": _round_opt(c_ttft, 2),
                "ttft_delta_pct": _pct_delta_num(b_ttft, c_ttft, 1),
                "base_tpot_ms": _round_opt(b_tpot, 2),
                "cand_tpot_ms": _round_opt(c_tpot, 2),
                "tpot_delta_pct": _pct_delta_num(b_tpot, c_tpot, 1),
                "tpot_speedup_x": _speedup_lower_is_better(b_tpot, c_tpot, 2),
                "base_latency_p50_s": _round_opt(b_lat, 3),
                "cand_latency_p50_s": _round_opt(c_lat, 3),
                "latency_delta_pct": _pct_delta_num(b_lat, c_lat, 1),
                "base_error_rate_pct": _error_rate_pct(b),
                "cand_error_rate_pct": _error_rate_pct(c),
            }
        )

    mean_out_tps_delta_pct = _mean_opt([r["out_tps_delta_pct"] for r in rows], 1)
    mean_out_tps_speedup_x = _mean_opt([r["out_tps_speedup_x"] for r in rows], 2)
    mean_tpot_speedup_x = _mean_opt([r["tpot_speedup_x"] for r in rows], 2)
    mean_tpot_delta_pct = _mean_opt([r["tpot_delta_pct"] for r in rows], 1)
    mean_ttft_delta_pct = _mean_opt([r["ttft_delta_pct"] for r in rows], 1)
    mean_latency_delta_pct = _mean_opt([r["latency_delta_pct"] for r in rows], 1)

    base_out_vals = [r["base_out_tps"] for r in rows if r["base_out_tps"] is not None]
    cand_out_vals = [r["cand_out_tps"] for r in rows if r["cand_out_tps"] is not None]
    peak_base_out_tps = round(max(base_out_vals), 1) if base_out_vals else None
    peak_cand_out_tps = round(max(cand_out_vals), 1) if cand_out_vals else None
    peak_out_tps_delta_pct = _pct_delta_num(peak_base_out_tps, peak_cand_out_tps, 1)

    if not rows:
        verdict = "No overlapping concurrency levels to compare"
    elif mean_out_tps_delta_pct is None:
        verdict = "Insufficient throughput data to compute verdict"
    elif mean_out_tps_delta_pct > 1.0:
        verdict = f"Candidate +{mean_out_tps_delta_pct:.1f}% faster throughput"
    elif mean_out_tps_delta_pct < -1.0:
        verdict = f"Candidate {mean_out_tps_delta_pct:.1f}% slower throughput"
    else:
        verdict = f"Comparable throughput ({mean_out_tps_delta_pct:+.1f}%)"

    overall: dict[str, Any] = {
        "overlapping_levels": len(rows),
        "mean_out_tps_delta_pct": mean_out_tps_delta_pct,
        "mean_out_tps_speedup_x": mean_out_tps_speedup_x,
        "mean_tpot_speedup_x": mean_tpot_speedup_x,
        "mean_tpot_delta_pct": mean_tpot_delta_pct,
        "mean_ttft_delta_pct": mean_ttft_delta_pct,
        "mean_latency_delta_pct": mean_latency_delta_pct,
        "peak_base_out_tps": peak_base_out_tps,
        "peak_cand_out_tps": peak_cand_out_tps,
        "peak_out_tps_delta_pct": peak_out_tps_delta_pct,
        "verdict": verdict,
    }

    return LoadTestComparison(
        baseline_id=baseline_id,
        baseline_label=baseline_label,
        candidate_id=candidate_id,
        candidate_label=candidate_label,
        rows=rows,
        overall=overall,
    )


def _load_report(path: Path) -> tuple[str, dict[int, dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    label = path.stem
    return label, extract_summaries_by_concurrency(data)


def _pct_delta(base: float | None, curr: float | None) -> str:
    if base is None or curr is None or base == 0:
        return "n/a"
    pct = ((curr - base) / base) * 100.0
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare load_test JSON outputs against a baseline.")
    parser.add_argument("baseline", type=Path, help="Baseline JSON report.")
    parser.add_argument("candidates", type=Path, nargs="+", help="One or more candidate JSON reports.")
    args = parser.parse_args(argv)

    base_label, base_map = _load_report(args.baseline)
    cand_reports = [_load_report(p) for p in args.candidates]

    concurrencies = sorted(
        set(base_map.keys()) | {c for _, m in cand_reports for c in m.keys()}
    )

    print(f"Baseline: {base_label} ({args.baseline})")
    for label, cmap in cand_reports:
        print(f"\n=== {label} vs {base_label} ===")
        header = (
            f"{'Conc':>4} | {'Out tok/s (base -> new)':>26} | {'Delta':>7} | "
            f"{'TTFT p50 ms':>22} | {'TPOT ms':>18} | {'TPOT Delta':>10}"
        )
        print(header)
        print("-" * len(header))
        for conc in concurrencies:
            b = base_map.get(conc)
            c = cmap.get(conc)
            if not b or not c:
                continue
            b_tps = b.get("output_tok_per_s")
            c_tps = c.get("output_tok_per_s")
            b_ttft = b.get("ttft_p50_ms")
            c_ttft = c.get("ttft_p50_ms")
            b_tpot = b.get("tpot_mean_ms")
            c_tpot = c.get("tpot_mean_ms")
            tps_str = f"{b_tps:6.1f} -> {c_tps:6.1f}" if b_tps is not None and c_tps is not None else "n/a"
            ttft_str = f"{b_ttft:6.1f} -> {c_ttft:6.1f}" if b_ttft is not None and c_ttft is not None else "n/a"
            tpot_str = f"{b_tpot:5.2f} -> {c_tpot:5.2f}" if b_tpot is not None and c_tpot is not None else "n/a"
            print(
                f"{conc:>4} | {tps_str:>26} | {_pct_delta(b_tps, c_tps):>7} | "
                f"{ttft_str:>22} | {tpot_str:>18} | {_pct_delta(b_tpot, c_tpot):>10}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
