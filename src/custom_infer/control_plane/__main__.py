"""Allow running the control plane via `python -m custom_infer.control_plane`."""

from __future__ import annotations

from custom_infer.control_plane.app import main

if __name__ == "__main__":
    raise SystemExit(main())
