#!/usr/bin/env python3
"""Adopt an active Google Colab runtime (including one started in the browser Web UI)
into colab-cli's local session store (~/.config/colab-cli/sessions.json).

Multi-instance safe: when adopting without `--endpoint`, prefers active Colab runtimes
not already bound to another active local instance session so two parallel deployments
do not clobber the same GPU runtime.
"""

from __future__ import annotations

import argparse
import json
import sys

from colab_cli.common import state
from colab_cli.state import SessionState

ACCEL_PRIORITY = {
    "H100": 0,
    "A100": 1,
    "L4": 2,
    "G4": 3,
    "T4": 4,
    "V6E1": 5,
    "V5E1": 6,
    "NONE": 99,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Adopt an active Colab runtime into colab-cli.")
    parser.add_argument("-s", "--name", default="qwen-h100", help="Local session name to bind.")
    parser.add_argument("--endpoint", default="", help="Specific runtime endpoint ID to adopt.")
    parser.add_argument(
        "--list-json",
        action="store_true",
        help="Output active Colab runtime assignments as JSON and exit.",
    )
    parser.add_argument(
        "--quiet-if-none",
        action="store_true",
        help="Suppress output when no active sessions exist.",
    )
    args = parser.parse_args()

    sessions, assignments = state.sync_sessions()

    if args.list_json:
        bound_by_ep: dict[str, list[str]] = {}
        for sess_name, sess in sessions.items():
            ep_id = getattr(sess, "endpoint", "") or ""
            if ep_id:
                bound_by_ep.setdefault(ep_id, []).append(sess_name)
        items = [
            {
                "endpoint": a.endpoint,
                "accelerator": a.accelerator.value,
                "machine_shape": a.machine_shape.name,
                "variant": a.variant.name,
                "bound_sessions": sorted(bound_by_ep.get(a.endpoint, [])),
            }
            for a in assignments
        ]
        print(json.dumps({"authenticated": True, "active_runtimes": items}))
        return 0

    if not assignments:
        if not args.quiet_if_none:
            print("[adopt] No active Colab runtimes found on your account.", file=sys.stderr)
        return 1

    chosen = None
    if args.endpoint:
        chosen = next((a for a in assignments if a.endpoint == args.endpoint), None)
        if chosen is None:
            print(
                f"[adopt] Endpoint '{args.endpoint}' not found among active assignments.",
                file=sys.stderr,
            )
            return 1
    else:
        # 1. Keep sticky binding if this session name already points to a live assignment
        existing = sessions.get(args.name)
        if existing:
            chosen = next((a for a in assignments if a.endpoint == existing.endpoint), None)

        if chosen is None:
            active_eps = {a.endpoint for a in assignments}
            claimed_by_others = {
                sess.endpoint
                for s_name, sess in sessions.items()
                if s_name != args.name and sess.endpoint in active_eps
            }
            unbound = [a for a in assignments if a.endpoint not in claimed_by_others]
            if not unbound:
                if not args.quiet_if_none:
                    print(
                        f"[adopt] All {len(assignments)} active Colab runtime(s) are already bound to other instances.",
                        file=sys.stderr,
                    )
                return 1
            ranked = sorted(
                unbound,
                key=lambda a: ACCEL_PRIORITY.get(a.accelerator.value.upper(), 50),
            )
            chosen = ranked[0]

    sess = SessionState(
        name=args.name,
        token=chosen.runtime_proxy_info.token,
        url=chosen.runtime_proxy_info.url,
        endpoint=chosen.endpoint,
        token_expires_at=chosen.runtime_proxy_info.expires_at(),
        variant=chosen.variant.name,
        accelerator=chosen.accelerator.value,
        machine_shape=chosen.machine_shape.name,
    )
    state.store.add(sess)
    print(
        f"[adopt] Bound session '{args.name}' -> {chosen.endpoint} "
        f"(Hardware: {chosen.accelerator.value}, Shape: {chosen.machine_shape.name})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
