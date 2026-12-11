#!/usr/bin/env python3
"""Compare two or more load_test.py JSON benchmark reports side-by-side."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def _load_report(path: Path) -> tuple[str, dict[int, dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    label = path.stem
    by_conc: dict[int, dict[str, Any]] = {}
    if "runs" in data:
        for run in data["runs"]:
            s = run.get("summary") if isinstance(run, dict) else None
            if isinstance(s, dict):
                by_conc[int(s["concurrency"])] = s
    else:
        for entry in data.get("summaries", []):
            by_conc[int(entry["concurrency"])] = entry
    return label, by_conc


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
