"""SM80 Split-K W4A16 GPTQ-Int4 GEMV op, AutoGPTQ packer/unpacker, and FP32 reference.

Zero-point convention:
- Standard AutoGPTQ / vLLM GPTQ-Int4 checkpoints pack `qzeros` with a `-1` bias so
  the effective zero point is `zp = unpack_4bit(qzeros) + 1` (`zero_offset=1`, default).
- Direct checkpoints storing exact zero points in `qzeros` use `zero_offset=0`.
- When `qzeros=None`, symmetric quantization with `zp = 8.0` is used.
"""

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


def sm80_w4a16_gemv(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: Optional[torch.Tensor] = None,
    group_size: int = 128,
    zero_offset: int = 1,
) -> torch.Tensor:
    """Compute `x @ dequant(qweight, scales, qzeros)` using SM80 Split-K W4A16 GEMV."""
    _require_torch()
    if (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and scales.dtype == x.dtype
        and qweight.dtype == torch.int32
        and _load_cuda_ext() is not None
    ):
        return torch.ops.custom_infer.sm80_w4a16_gemv(
            x,
            qweight,
            scales,
            qzeros,
            int(group_size),
            int(zero_offset),
        )
    return reference_w4a16_gemv(
        x, qweight, scales, qzeros=qzeros, group_size=group_size, zero_offset=zero_offset
    )


def pack_gptq_int4(
    weight: torch.Tensor,
    group_size: int = 128,
    symmetric: bool = False,
    zero_offset: int = 1,
    scale_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Quantize and pack a 2D weight `[K, N]` into GPTQ-Int4 `(qweight, scales, qzeros)`.

    - `qweight`: `[K // 8, N]` int32 (8 x 4-bit unsigned ints packed along K).
    - `scales`:  `[K // group_size, N]` (`scale_dtype` or `weight.dtype`).
    - `qzeros`:  `[K // group_size, N // 8]` int32 if `not symmetric`, else `None`.
    """
    _require_torch()
    assert weight.ndim == 2, "weight must be 2D [K, N]"
    K, N = weight.shape
    assert K % 8 == 0 and K % group_size == 0, "K must be divisible by 8 and group_size"
    if not symmetric:
        assert N % 8 == 0, "N must be divisible by 8 when packing qzeros"

    device = weight.device
    out_scale_dtype = scale_dtype or (
        weight.dtype if weight.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    )

    num_groups = K // group_size
    w_g = weight.float().reshape(num_groups, group_size, N)

    if symmetric:
        max_abs = w_g.abs().amax(dim=1).clamp(min=1e-6)  # [G, N]
        scales_f = max_abs / 7.0
        zp_int = torch.full((num_groups, N), 8, dtype=torch.int32, device=device)
        q_int = torch.round(w_g / scales_f.unsqueeze(1) + 8.0).clamp(0, 15).to(torch.int32)
        qzeros_packed: Optional[torch.Tensor] = None
    else:
        w_min = w_g.amin(dim=1)  # [G, N]
        w_max = w_g.amax(dim=1)  # [G, N]
        scales_f = ((w_max - w_min) / 15.0).clamp(min=1e-6)
        min_zp = zero_offset
        max_zp = 15 + zero_offset
        zp_int = torch.round(-w_min / scales_f).clamp(min_zp, max_zp).to(torch.int32)
        q_int = (
            torch.round(w_g / scales_f.unsqueeze(1) + zp_int.unsqueeze(1).float())
            .clamp(0, 15)
            .to(torch.int32)
        )
        raw_qz = (zp_int - zero_offset).clamp(0, 15).reshape(num_groups, N // 8, 8)
        shifts_n = (torch.arange(8, device=device, dtype=torch.int32) * 4).view(1, 1, 8)
        qzeros_packed = torch.sum(raw_qz << shifts_n, dim=-1, dtype=torch.int32).contiguous()

    # Pack q_int [K, N] -> [K // 8, N] int32
    q_reshaped = q_int.reshape(K // 8, 8, N)
    shifts_k = (torch.arange(8, device=device, dtype=torch.int32) * 4).view(1, 8, 1)
    qweight_packed = torch.sum(q_reshaped << shifts_k, dim=1, dtype=torch.int32).contiguous()

    scales = scales_f.to(out_scale_dtype).contiguous()
    return qweight_packed, scales, qzeros_packed


def dequantize_gptq_int4(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: Optional[torch.Tensor] = None,
    group_size: int = 128,
    zero_offset: int = 1,
) -> torch.Tensor:
    """Unpack GPTQ-Int4 `(qweight, scales, qzeros)` into FP32 `[K, N]`."""
    _require_torch()
    device = qweight.device
    K_pack, N = qweight.shape
    K = K_pack * 8
    num_groups = K // group_size

    shifts_k = (torch.arange(8, device=device, dtype=torch.int32) * 4).view(1, 8, 1)
    unpacked_w = ((qweight.unsqueeze(1) >> shifts_k) & 0xF).reshape(num_groups, group_size, N).float()

    if qzeros is not None:
        shifts_n = (torch.arange(8, device=device, dtype=torch.int32) * 4).view(1, 1, 8)
        raw_qz = ((qzeros.unsqueeze(-1) >> shifts_n) & 0xF).reshape(num_groups, N).float()
        zp = raw_qz + float(zero_offset)
    else:
        zp = torch.full((num_groups, N), 8.0, dtype=torch.float32, device=device)

    scales_f = scales.float()
    w_fp32 = (unpacked_w - zp.unsqueeze(1)) * scales_f.unsqueeze(1)
    return w_fp32.reshape(K, N)


def reference_w4a16_gemv(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: Optional[torch.Tensor] = None,
    group_size: int = 128,
    zero_offset: int = 1,
) -> torch.Tensor:
    """Pure-PyTorch FP32 reference for GPTQ-Int4 W4A16 GEMV."""
    _require_torch()
    w_fp32 = dequantize_gptq_int4(
        qweight, scales, qzeros=qzeros, group_size=group_size, zero_offset=zero_offset
    )
    out = x.float() @ w_fp32
    return out.to(x.dtype)
