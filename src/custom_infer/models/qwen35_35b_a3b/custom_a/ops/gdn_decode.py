"""Fused Gated DeltaNet (GDN) decode recurrence op and FP32 PyTorch reference."""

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


def _require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch is required to execute custom_infer ops.")


def fused_gdn_decode(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h0: torch.Tensor,
    ht: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    beta_softplus: float = 1.0,
    threshold: float = 20.0,
    scale: Optional[float] = None,
    inplace_final_state: bool = True,
    use_qk_l2norm: bool = True,
    beta_scale: float = 1.0,
) -> torch.Tensor:
    """Run SM80/SM90 fused Gated DeltaNet decode recurrence.

    Matches vLLM 0.35.0 `fused_sigmoid_gating_delta_rule_update` semantics exactly,
    supporting both FP32 and FP16/BF16 recurrent state storage (`h0`/`ht`) with
    strictly FP32 register math.
    """
    _require_torch()
    eff_scale = float(q.shape[-1] ** -0.5) if scale is None else float(scale)

    if q.is_cuda and _load_cuda_ext() is not None:
        # Avoid passing two aliasing mutable tensors to torch.ops (required by Dynamo/Functionalization).
        ht_arg = ht
        if inplace_final_state and ht_arg is not None and ht_arg.data_ptr() == h0.data_ptr():
            ht_arg = None
        return torch.ops.custom_infer.fused_gdn_decode(
            A_log,
            a,
            b,
            dt_bias,
            q,
            k,
            v,
            h0,
            ht_arg,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            float(beta_softplus),
            float(threshold),
            eff_scale,
            bool(inplace_final_state),
            bool(use_qk_l2norm),
            float(beta_scale),
        )

    return reference_gdn_decode(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        h0=h0,
        ht=ht,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        beta_softplus=beta_softplus,
        threshold=threshold,
        scale=eff_scale,
        inplace_final_state=inplace_final_state,
        use_qk_l2norm=use_qk_l2norm,
        beta_scale=beta_scale,
    )


def reference_gdn_decode(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h0: torch.Tensor,
    ht: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    beta_softplus: float = 1.0,
    threshold: float = 20.0,
    scale: Optional[float] = None,
    inplace_final_state: bool = True,
    use_qk_l2norm: bool = True,
    beta_scale: float = 1.0,
) -> torch.Tensor:
    """Pure-PyTorch FP32 reference matching vLLM's fused_sigmoid_gating_delta_rule_update."""
    _require_torch()
    B, T, H, K = q.shape
    _, _, HV, V = v.shape
    eff_scale = (K ** -0.5) if scale is None else float(scale)
    head_ratio = HV // H

    a_3d = a.unsqueeze(0) if a.ndim == 2 else a
    b_3d = b.unsqueeze(0) if b.ndim == 2 else b

    if ht is None:
        if not inplace_final_state:
            raise ValueError("ht must be provided when inplace_final_state=False")
        ht = h0

    out = torch.zeros((B, T, HV, V), dtype=v.dtype, device=v.device)
    if B == 0 or T == 0:
        return out

    if cu_seqlens is not None:
        assert B == 1, "cu_seqlens requires B == 1"
        N = cu_seqlens.shape[0] - 1
    else:
        N = B

    A_log_f = A_log.float()
    dt_bias_f = dt_bias.float()
    state_dtype = h0.dtype

    for i_n in range(N):
        if cu_seqlens is not None:
            bos = int(cu_seqlens[i_n].item())
            eos = int(cu_seqlens[i_n + 1].item())
            seq_len = eos - bos
            i_b = 0
        else:
            bos = 0
            seq_len = T
            i_b = i_n

        if seq_len <= 0:
            continue

        if ssm_state_indices is not None:
            i_t_init = (
                max(0, int(num_accepted_tokens[i_n].item()) - 1)
                if num_accepted_tokens is not None
                else 0
            )
            if ssm_state_indices.ndim == 2:
                state_idx = int(ssm_state_indices[i_n, i_t_init].item())
            else:
                state_idx = int(ssm_state_indices[i_n].item())
            if state_idx <= 0:
                continue
            h = h0[state_idx].float().clone()  # [HV, V, K]
        else:
            h = h0[i_n].float().clone()

        for i_t in range(seq_len):
            tok_t = bos + i_t
            x = a_3d[i_b, tok_t].float() + dt_bias_f  # [HV]
            softplus_x = F.softplus(x, beta=beta_softplus, threshold=threshold)
            g = -torch.exp(A_log_f) * softplus_x  # [HV]
            decay = torch.exp(g).view(HV, 1, 1)  # [HV, 1, 1]
            b_beta = (torch.sigmoid(b_3d[i_b, tok_t].float()) * beta_scale).view(HV, 1)  # [HV, 1]

            q_t = q[i_b, tok_t].float()  # [H, K]
            k_t = k[i_b, tok_t].float()  # [H, K]
            if use_qk_l2norm:
                q_t = q_t * torch.rsqrt((q_t * q_t).sum(dim=-1, keepdim=True) + 1e-6)
                k_t = k_t * torch.rsqrt((k_t * k_t).sum(dim=-1, keepdim=True) + 1e-6)
            q_t = q_t * eff_scale

            # Broadcast [H, K] -> [HV, K]
            q_hv = q_t.repeat_interleave(head_ratio, dim=0)  # [HV, K]
            k_hv = k_t.repeat_interleave(head_ratio, dim=0)  # [HV, K]
            v_hv = v[i_b, tok_t].float()  # [HV, V]

            h = h * decay
            kv_dot = torch.einsum("hvk,hk->hv", h, k_hv)  # [HV, V]
            v_delta = (v_hv - kv_dot) * b_beta  # [HV, V]
            h = h + torch.einsum("hv,hk->hvk", v_delta, k_hv)
            o_t = torch.einsum("hvk,hk->hv", h, q_hv)  # [HV, V]
            out[i_b, tok_t] = o_t.to(v.dtype)

            if inplace_final_state:
                if ssm_state_indices is not None:
                    final_idx = (
                        int(ssm_state_indices[i_n, i_t].item())
                        if ssm_state_indices.ndim == 2
                        else int(ssm_state_indices[i_n].item())
                    )
                    if final_idx > 0:
                        ht[final_idx].copy_(h.to(state_dtype))
                elif i_t == seq_len - 1:
                    ht[i_n].copy_(h.to(state_dtype))
            else:
                flat_tok = tok_t if cu_seqlens is not None else (i_n * T + i_t)
                ht[flat_tok].copy_(h.to(state_dtype))

    return out
