"""Fused RMSNormGated op (half-warp uint4 fast path for group_size=128) and FP32 reference."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import torch

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - CPU control-plane host without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from custom_infer.models.qwen35_35b_a3b.custom_a.ops import _load_cuda_ext


_ACTIVATION_TO_ID = {
    "silu": 0,
    "swish": 0,
    "sigmoid": 1,
}


def _require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch is required to execute custom_infer ops.")


def fused_rmsnorm_gated(
    x: torch.Tensor,
    z: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float = 1e-6,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    activation: str = "silu",
) -> torch.Tensor:
    """Compute grouped RMSNorm with optional SiLU/Sigmoid gate.

    Supports both `weight` of shape `[D]` (per-channel) and `[group_size]`
    (shared across groups), `z=None`, and `norm_before_gate` True or False.
    """
    _require_torch()
    act_key = activation.lower()
    if act_key not in _ACTIVATION_TO_ID:
        raise ValueError(f"Unsupported activation {activation!r}; expected one of {list(_ACTIVATION_TO_ID)}")
    act_id = _ACTIVATION_TO_ID[act_key]
    gs = 0 if group_size is None else int(group_size)

    if (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype in (x.dtype, torch.float32)
        and (z is None or (z.is_cuda and z.dtype == x.dtype))
        and _load_cuda_ext() is not None
    ):
        return torch.ops.custom_infer.fused_rmsnorm_gated(
            x,
            z,
            weight,
            float(eps),
            gs,
            bool(norm_before_gate),
            act_id,
        )

    return reference_rmsnorm_gated(
        x=x,
        z=z,
        weight=weight,
        eps=eps,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        activation=activation,
    )


def reference_rmsnorm_gated(
    x: torch.Tensor,
    z: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float = 1e-6,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    activation: str = "silu",
) -> torch.Tensor:
    """Pure-PyTorch FP32 reference for RMSNormGated."""
    _require_torch()
    orig_shape = x.shape
    orig_dtype = x.dtype
    D = orig_shape[-1]
    eff_gs = D if (group_size is None or group_size <= 0) else int(group_size)
    assert D % eff_gs == 0, f"D={D} must be divisible by group_size={eff_gs}"
    num_groups = D // eff_gs

    x_f = x.float().reshape(-1, num_groups, eff_gs)
    w_f = weight.float()
    if w_f.numel() == D:
        w_f = w_f.reshape(1, num_groups, eff_gs)
    elif w_f.numel() == eff_gs:
        w_f = w_f.reshape(1, 1, eff_gs)
    else:
        raise ValueError(f"weight numel {w_f.numel()} must equal D={D} or group_size={eff_gs}")

    act_key = activation.lower()
    if z is not None:
        z_f = z.float().reshape(-1, num_groups, eff_gs)
        if act_key in ("silu", "swish"):
            gate = F.silu(z_f)
        elif act_key == "sigmoid":
            gate = torch.sigmoid(z_f)
        else:
            raise ValueError(f"Unsupported activation {activation!r}")

        if norm_before_gate:
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
            out = (x_f * inv_rms * w_f) * gate
        else:
            gx = x_f * gate
            inv_rms = torch.rsqrt(gx.pow(2).mean(dim=-1, keepdim=True) + eps)
            out = gx * inv_rms * w_f
    else:
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = x_f * inv_rms * w_f

    return out.reshape(orig_shape).to(orig_dtype)
