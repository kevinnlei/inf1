"""CLI entry point for `python -m custom_infer.models`."""

from __future__ import annotations

from custom_infer.models.registry import main

if __name__ == "__main__":
    raise SystemExit(main())
