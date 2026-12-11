"""Fused MoE routed + shared expert combine (+ optional residual & RMSNorm) ops."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import torch

try:
    import torch
except ImportError:  # pragma: no cover - CPU control-plane host without PyTorch
    torch = None  # type: ignore[assignment]

from custom_infer.models.qwen35_35b_a3b.custom_a.ops import _load_cuda_ext


def _require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch is required to execute custom_infer ops.")


def fused_moe_combine(
    routed_out: torch.Tensor,
    shared_out: torch.Tensor,
    shared_gate: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute `routed_out + sigmoid(shared_gate) * shared_out (+ residual)` in one pass."""
    _require_torch()
    if (
        routed_out.is_cuda
        and routed_out.dtype in (torch.bfloat16, torch.float16)
        and shared_out.dtype == routed_out.dtype
        and (residual is None or residual.dtype == routed_out.dtype)
        and _load_cuda_ext() is not None
    ):
        return torch.ops.custom_infer.fused_moe_combine(
            routed_out, shared_out, shared_gate, residual
        )
    return reference_moe_combine(routed_out, shared_out, shared_gate, residual)


def fused_moe_combine_rmsnorm(
    routed_out: torch.Tensor,
    shared_out: torch.Tensor,
    shared_gate: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
    gemma_style: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse MoE combine + residual add + Gemma/standard RMSNorm in one HBM2 pass.

    Returns `(normed_out, updated_residual)`.
    """
    _require_torch()
    if (
        routed_out.is_cuda
        and routed_out.dtype in (torch.bfloat16, torch.float16)
        and shared_out.dtype == routed_out.dtype
        and norm_weight.dtype in (routed_out.dtype, torch.float32)
        and (residual is None or residual.dtype == routed_out.dtype)
        and _load_cuda_ext() is not None
    ):
        return torch.ops.custom_infer.fused_moe_combine_rmsnorm(
            routed_out,
            shared_out,
            shared_gate,
            residual,
            norm_weight,
            float(eps),
            bool(gemma_style),
        )
    return reference_moe_combine_rmsnorm(
        routed_out, shared_out, shared_gate, residual, norm_weight, eps=eps, gemma_style=gemma_style
    )


def _broadcast_gate(shared_gate: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    H = target_shape[-1]
    M = int(torch.tensor(target_shape[:-1]).prod().item()) if len(target_shape) > 1 else 1
    g = torch.sigmoid(shared_gate.float())
    if g.numel() == M:
        return g.reshape(*target_shape[:-1], 1)
    if g.numel() == M * H:
        return g.reshape(target_shape)
    raise ValueError(f"shared_gate numel {g.numel()} incompatible with shape {tuple(target_shape)}")


def reference_moe_combine(
    routed_out: torch.Tensor,
    shared_out: torch.Tensor,
    shared_gate: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure-PyTorch FP32 reference for MoE combine."""
    _require_torch()
    gate = _broadcast_gate(shared_gate, routed_out.shape)
    out = routed_out.float() + gate * shared_out.float()
    if residual is not None:
        out = out + residual.float()
    return out.to(routed_out.dtype)


def reference_moe_combine_rmsnorm(
    routed_out: torch.Tensor,
    shared_out: torch.Tensor,
    shared_gate: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
    gemma_style: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference for MoE combine + residual + RMSNorm."""
    _require_torch()
    gate = _broadcast_gate(shared_gate, routed_out.shape)
    h = routed_out.float() + gate * shared_out.float()
    if residual is not None:
        h = h + residual.float()
    updated_residual = h.to(routed_out.dtype)
    inv_rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = norm_weight.float()
    scale_w = (1.0 + w) if gemma_style else w
    normed = (h * inv_rms * scale_w).to(routed_out.dtype)
    return normed, updated_residual
