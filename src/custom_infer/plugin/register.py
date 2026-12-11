"""vLLM general plugin entry point dispatcher for namespaced custom_infer implementations.

Registered via `[project.entry-points."vllm.general_plugins"]` in `pyproject.toml`.
vLLM invokes `register_plugin()` in the API server, EngineCore, and Worker processes,
so registration is strictly idempotent and gated on `CUSTOM_INFER_ENABLE=1`.
"""

from __future__ import annotations

import logging
import os


def _get_logger() -> logging.Logger:
    try:
        from vllm.logger import init_logger  # type: ignore[import-not-found]

        return init_logger("vllm.custom_infer.plugin")
    except Exception:
        return logging.getLogger("custom_infer.plugin")


logger = _get_logger()

DEFAULT_IMPL_KEY = "qwen35_35b_a3b/custom_a"
_REGISTERED: bool = False


def _env_enabled(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def register_plugin() -> None:
    """vLLM general plugin entry point (idempotent across process startup)."""
    global _REGISTERED
    if _REGISTERED:
        return

    if not _env_enabled("CUSTOM_INFER_ENABLE", "0"):
        logger.debug("custom_infer plugin disabled (CUSTOM_INFER_ENABLE != 1).")
        _REGISTERED = True
        return

    impl_key = os.environ.get("CUSTOM_INFER_IMPL", DEFAULT_IMPL_KEY).strip() or DEFAULT_IMPL_KEY

    from custom_infer.models.registry import get_implementation

    impl = get_implementation(impl_key)
    if impl is None:
        logger.warning(
            "[custom_infer] Unknown CUSTOM_INFER_IMPL=%r; leaving vLLM ops unpatched.",
            impl_key,
        )
        _REGISTERED = True
        return

    installed = impl.register_vllm_hooks()
    _REGISTERED = True
    logger.info(
        "[custom_infer] PID=%d dispatched plugin for %s: hooks=%s",
        os.getpid(),
        impl.spec.key,
        installed if installed else "none",
    )
