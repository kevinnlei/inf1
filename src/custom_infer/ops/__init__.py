"""Bare-metal SM80/SM90 CUDA C++ operator wrappers and PyTorch reference fallbacks."""

from __future__ import annotations

from types import ModuleType

_EXT_MODULE: ModuleType | None = None
_EXT_LOADED: bool = False
_EXT_ERROR: Exception | None = None


def _load_cuda_ext() -> ModuleType | None:
    """Lazily import custom_infer._C (registers torch.ops.custom_infer.*)."""
    global _EXT_MODULE, _EXT_LOADED, _EXT_ERROR
    if _EXT_LOADED:
        return _EXT_MODULE
    _EXT_LOADED = True
    try:
        import custom_infer._C as ext  # type: ignore[import-not-found]

        _EXT_MODULE = ext
    except Exception as exc:
        _EXT_MODULE = None
        _EXT_ERROR = exc
    return _EXT_MODULE


def is_cuda_ext_available() -> bool:
    """Return True if the compiled CUDA extension is loaded and a CUDA device is available."""
    ext = _load_cuda_ext()
    if ext is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def get_cuda_ext_error() -> Exception | None:
    """Return the exception captured when loading custom_infer._C, if any."""
    _load_cuda_ext()
    return _EXT_ERROR


from custom_infer.ops.gdn_decode import fused_gdn_decode, reference_gdn_decode
from custom_infer.ops.moe_combine import (
    fused_moe_combine,
    fused_moe_combine_rmsnorm,
    reference_moe_combine,
    reference_moe_combine_rmsnorm,
)
from custom_infer.ops.rmsnorm_gated import fused_rmsnorm_gated, reference_rmsnorm_gated
from custom_infer.ops.w4a16_gemv import (
    dequantize_gptq_int4,
    pack_gptq_int4,
    reference_w4a16_gemv,
    sm80_w4a16_gemv,
)

__all__ = [
    "is_cuda_ext_available",
    "get_cuda_ext_error",
    "fused_gdn_decode",
    "reference_gdn_decode",
    "fused_rmsnorm_gated",
    "reference_rmsnorm_gated",
    "fused_moe_combine",
    "fused_moe_combine_rmsnorm",
    "reference_moe_combine",
    "reference_moe_combine_rmsnorm",
    "sm80_w4a16_gemv",
    "reference_w4a16_gemv",
    "pack_gptq_int4",
    "dequantize_gptq_int4",
]
