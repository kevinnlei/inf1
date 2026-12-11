"""vLLM general plugin entry point for custom_infer SM80/SM90 CUDA kernels.

Registered via `[project.entry-points."vllm.general_plugins"]` in `pyproject.toml`.
vLLM invokes `register_plugin()` in the API server, EngineCore, and Worker processes,
so registration is strictly idempotent and gated on `CUSTOM_INFER_ENABLE=1`.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import os
from typing import Any, Callable

def _get_logger() -> logging.Logger:
    try:
        from vllm.logger import init_logger  # type: ignore[import-not-found]

        return init_logger("vllm.custom_infer.plugin")
    except Exception:
        return logging.getLogger("custom_infer.plugin")


logger = _get_logger()

_REGISTERED: bool = False


def _env_enabled(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _make_gdn_wrapper(orig_fn: Callable[..., Any]) -> Callable[..., Any]:
    """Build a version-resilient wrapper around vLLM's fused_sigmoid_gating_delta_rule_update."""
    import torch
    from custom_infer.ops.gdn_decode import fused_gdn_decode

    sig = inspect.signature(orig_fn)
    param_names = tuple(sig.parameters.keys())
    defaults = {
        name: param.default
        for name, param in sig.parameters.items()
        if param.default is not inspect.Parameter.empty
    }
    has_output_final_state = "output_final_state" in param_names

    @functools.wraps(orig_fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        # Fast positional + keyword binding without inspect.Signature.bind overhead.
        bound: dict[str, Any] = dict(defaults)
        for idx, val in enumerate(args):
            if idx < len(param_names):
                bound[param_names[idx]] = val
        bound.update(kwargs)

        if bound.get("is_kda", False):
            return orig_fn(*args, **kwargs)

        A_log = bound.get("A_log")
        a = bound.get("a")
        b = bound.get("b")
        dt_bias = bound.get("dt_bias")
        q = bound.get("q")
        k = bound.get("k")
        v = bound.get("v")
        h0 = (
            bound.get("initial_state_source")
            if bound.get("initial_state_source") is not None
            else (
                bound.get("initial_state")
                if bound.get("initial_state") is not None
                else (
                    bound.get("h0")
                    if bound.get("h0") is not None
                    else bound.get("state")
                )
            )
        )
        ssm_state_indices = (
            bound.get("initial_state_indices")
            if bound.get("initial_state_indices") is not None
            else (
                bound.get("ssm_state_indices")
                if bound.get("ssm_state_indices") is not None
                else bound.get("state_indices")
            )
        )
        cu_seqlens = bound.get("cu_seqlens")
        num_accepted_tokens = bound.get("num_accepted_tokens")

        # Validate fast-path preconditions; fall back to Triton on any unsupported case.
        if (
            A_log is None
            or a is None
            or b is None
            or dt_bias is None
            or q is None
            or k is None
            or v is None
            or h0 is None
        ):
            return orig_fn(*args, **kwargs)

        if (
            not q.is_cuda
            or q.ndim != 4
            or k.ndim != 4
            or v.ndim != 4
            or h0.ndim != 4
            or q.shape[-1] != 128
            or q.dtype not in (torch.bfloat16, torch.float16)
            or k.dtype != q.dtype
            or v.dtype != q.dtype
            or h0.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        ):
            return orig_fn(*args, **kwargs)

        beta_softplus = bound.get(
            "beta", bound.get("softplus_beta", bound.get("beta_softplus", 1.0))
        )
        threshold = bound.get("softplus_threshold", bound.get("threshold", 20.0))
        scale = bound.get("scale")
        use_qk_l2norm = bool(
            bound.get("use_qk_l2norm_in_kernel", bound.get("use_qk_l2norm", False))
        )
        inplace_final_state = bool(bound.get("inplace_final_state", True))
        output_final_state = bool(bound.get("output_final_state", False))
        beta_scale = float(bound.get("beta_scale", 1.0))

        ht = None
        if not inplace_final_state:
            B, T, _, _ = q.shape
            _, _, HV, V = v.shape
            K = q.shape[-1]
            ht = torch.empty((B * T, HV, V, K), dtype=h0.dtype, device=h0.device)

        out = fused_gdn_decode(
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
            beta_softplus=float(beta_softplus),
            threshold=float(threshold),
            scale=scale,
            inplace_final_state=inplace_final_state,
            use_qk_l2norm=use_qk_l2norm,
            beta_scale=beta_scale,
        )

        final_state = h0 if inplace_final_state else ht
        if has_output_final_state and not output_final_state:
            return out
        return out, final_state

    setattr(_wrapped, "_custom_infer_wrapped", True)
    return _wrapped


def _patch_gdn_decode() -> list[str]:
    """Patch vLLM's fused_sigmoid_gating_delta_rule_update across known module paths."""
    candidate_modules = (
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
        "vllm.third_party.flash_linear_attention.ops",
        "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating",
        "vllm.model_executor.layers.mamba.ops.fla.fused_sigmoid_gating",
        "vllm.model_executor.models.qwen3_next",
        "vllm.model_executor.models.qwen3_5",
    )
    patched: list[str] = []
    wrapped_cache: dict[int, Callable[..., Any]] = {}

    for mod_name in candidate_modules:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        orig_fn = getattr(mod, "fused_sigmoid_gating_delta_rule_update", None)
        if orig_fn is None or getattr(orig_fn, "_custom_infer_wrapped", False):
            continue
        fn_id = id(orig_fn)
        if fn_id not in wrapped_cache:
            wrapped_cache[fn_id] = _make_gdn_wrapper(orig_fn)
        setattr(mod, "fused_sigmoid_gating_delta_rule_update", wrapped_cache[fn_id])
        patched.append(f"{mod_name}.fused_sigmoid_gating_delta_rule_update")

    return patched


def _patch_rmsnorm_gated() -> list[str]:
    """Patch vLLM's RMSNormGated.forward_cuda to dispatch to our half-warp CUDA kernel."""
    import torch
    from custom_infer.ops.rmsnorm_gated import fused_rmsnorm_gated

    candidate_modules = (
        "vllm.model_executor.layers.layernorm",
        "vllm.model_executor.layers.mamba.layernorm",
    )
    patched: list[str] = []
    seen_classes: set[int] = set()

    for mod_name in candidate_modules:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        cls = getattr(mod, "RMSNormGated", None)
        if cls is None or id(cls) in seen_classes:
            continue
        seen_classes.add(id(cls))

        orig_forward = getattr(cls, "forward_cuda", None)
        if orig_forward is None or getattr(orig_forward, "_custom_infer_wrapped", False):
            continue

        @functools.wraps(orig_forward)
        def _wrapped_forward_cuda(
            self: Any,
            x: torch.Tensor,
            z: torch.Tensor | None = None,
            _orig: Callable[..., Any] = orig_forward,
        ) -> torch.Tensor:
            weight = getattr(self, "weight", None)
            activation = str(getattr(self, "activation", "silu")).lower()
            if (
                weight is not None
                and x.is_cuda
                and x.ndim in (2, 3, 4)
                and x.is_contiguous()
                and x.dtype in (torch.bfloat16, torch.float16)
                and weight.is_cuda
                and weight.dtype in (x.dtype, torch.float32)
                and activation in ("silu", "swish", "sigmoid")
                and (
                    z is None
                    or (z.is_cuda and z.dtype == x.dtype and z.shape == x.shape and z.is_contiguous())
                )
            ):
                eps = float(getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6)))
                group_size = getattr(self, "group_size", None)
                norm_before_gate = bool(getattr(self, "norm_before_gate", True))
                return fused_rmsnorm_gated(
                    x=x,
                    z=z,
                    weight=weight,
                    eps=eps,
                    group_size=group_size,
                    norm_before_gate=norm_before_gate,
                    activation=activation,
                )
            return _orig(self, x, z)

        setattr(_wrapped_forward_cuda, "_custom_infer_wrapped", True)
        cls.forward_cuda = _wrapped_forward_cuda
        patched.append(f"{mod_name}.RMSNormGated.forward_cuda")

    return patched


def register_plugin() -> None:
    """vLLM general plugin entry point (idempotent across process startup)."""
    global _REGISTERED
    if _REGISTERED:
        return

    if not _env_enabled("CUSTOM_INFER_ENABLE", "0"):
        logger.debug("custom_infer plugin disabled (CUSTOM_INFER_ENABLE != 1).")
        _REGISTERED = True
        return

    from custom_infer.ops import get_cuda_ext_error, is_cuda_ext_available

    if not is_cuda_ext_available():
        logger.warning(
            "custom_infer plugin enabled but CUDA extension custom_infer._C is unavailable "
            "(error=%r); leaving vLLM ops unpatched.",
            get_cuda_ext_error(),
        )
        _REGISTERED = True
        return

    installed: list[str] = []

    if _env_enabled("CUSTOM_INFER_GDN", "1"):
        installed.extend(_patch_gdn_decode())

    if _env_enabled("CUSTOM_INFER_RMSNORM_GATED", "1"):
        installed.extend(_patch_rmsnorm_gated())

    moe_enabled = _env_enabled("CUSTOM_INFER_MOE_COMBINE", "1")
    gemv_enabled = _env_enabled("CUSTOM_INFER_W4A16_GEMV", "1")

    _REGISTERED = True
    logger.info(
        "[custom_infer] PID=%d activated SM80/SM90 CUDA kernels: hooks=%s "
        "(torch.ops.custom_infer registered: moe_combine=%s, w4a16_gemv=%s)",
        os.getpid(),
        installed if installed else "none-matched",
        moe_enabled,
        gemv_enabled,
    )
