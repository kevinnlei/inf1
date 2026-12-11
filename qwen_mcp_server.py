#!/usr/bin/env python3
"""Backwards-compatible MCP server shim -> custom_infer.clients.mcp_server."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from custom_infer.clients.mcp_server import main, mcp  # noqa: E402, F401

if __name__ == "__main__":
    main()
