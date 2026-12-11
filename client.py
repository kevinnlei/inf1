#!/usr/bin/env python3
"""Backwards-compatible CLI shim -> custom_infer.clients.cli."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from custom_infer.clients.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
