"""Custom SM80/SM90 bare-metal CUDA implementation (custom_a) for Qwen3.5-35B-A3B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from custom_infer.models.base import LaunchSpec, ModelImplSpec, load_env_file

PACKAGE_DIR = Path(__file__).resolve().parent

SPEC = ModelImplSpec(
    model_id="qwen35_35b_a3b",
    impl_id="custom_a",
    display_name="Qwen3.5-35B-A3B (Custom SM80 CUDA)",
    description=(
        "Bare-metal SM80/SM90 CUDA v2 kernels (GDN decode, RMSNormGated, MoE combine, W4A16 GEMV) "
        "+ FP16 GDN state + native MTP (+39-60% tok/s on A100)"
    ),
    engine="vllm",
    status="production",
    supported_hardware=("a100_40gb", "a100_80gb", "h100_80gb"),
    default_served_model="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
    serve_mode="custom",
    package_dir=PACKAGE_DIR,
    sim_profile={"ttft_ms": 208.0, "tpot_ms": 3.98, "concurrency_slope": 0.27},
)


class Qwen35CustomAImpl:
    """Production SM80/SM90 custom CUDA kernel + FP16 GDN state + native MTP implementation."""

    spec: ModelImplSpec = SPEC

    def register_vllm_hooks(self) -> list[str]:
        from custom_infer.models.qwen35_35b_a3b.custom_a.plugin import register_hooks

        return register_hooks()

    def build_launch_spec(
        self,
        *,
        hardware_target: str = "a100_40gb",
        port: int = 8000,
        host: str = "127.0.0.1",
        model_override: str | None = None,
        api_key: str | None = None,
    ) -> LaunchSpec:
        profile_path = self.spec.package_dir / "profiles" / f"{hardware_target}.env"
        cfg = load_env_file(profile_path)
        model_id = model_override or cfg.get("MODEL_ID", self.spec.default_served_model)
        max_model_len = cfg.get("MAX_MODEL_LEN", "32768")

        argv: list[str] = [
            "vllm",
            "serve",
            model_id,
            "--host",
            host,
            "--port",
            str(port),
            "--tensor-parallel-size",
            "1",
            "--max-model-len",
            max_model_len,
            "--reasoning-parser",
            "qwen3",
            "--enable-prefix-caching",
            "--trust-remote-code",
        ]

        gpu_mem = cfg.get("GPU_MEM_UTIL", "").strip()
        if gpu_mem:
            argv += ["--gpu-memory-utilization", gpu_mem]
        if cfg.get("LANGUAGE_MODEL_ONLY", "0") == "1":
            argv.append("--language-model-only")
        if cfg.get("SAFETENSORS_LOAD_STRATEGY", ""):
            argv += ["--safetensors-load-strategy", cfg["SAFETENSORS_LOAD_STRATEGY"]]
        if cfg.get("MAX_NUM_BATCHED_TOKENS", ""):
            argv += ["--max-num-batched-tokens", cfg["MAX_NUM_BATCHED_TOKENS"]]
        if cfg.get("MAX_NUM_SEQS", ""):
            argv += ["--max-num-seqs", cfg["MAX_NUM_SEQS"]]
        if cfg.get("DISABLE_LOG_REQUESTS", "0") == "1":
            argv.append("--no-enable-log-requests")
        if cfg.get("MAMBA_SSM_CACHE_DTYPE", ""):
            argv += ["--mamba-ssm-cache-dtype", cfg["MAMBA_SSM_CACHE_DTYPE"]]
        if cfg.get("ENABLE_MTP", "0") == "1":
            num_spec = int(cfg.get("MTP_NUM_SPEC_TOKENS", "3") or "3")
            spec_cfg: dict[str, Any] = {
                "method": "mtp",
                "num_speculative_tokens": num_spec,
            }
            argv += ["--speculative-config", json.dumps(spec_cfg)]
        if api_key and api_key != "EMPTY":
            argv += ["--api-key", api_key]

        env = {
            "CUSTOM_INFER_ENABLE": "1",
            "CUSTOM_INFER_IMPL": self.spec.key,
            "CUSTOM_INFER_GDN": "1",
            "CUSTOM_INFER_RMSNORM_GATED": "1",
            "CUSTOM_INFER_MOE_COMBINE": "1",
            "CUSTOM_INFER_W4A16_GEMV": "1",
        }
        return LaunchSpec(
            argv=argv,
            env=env,
            served_model_id=model_id,
            hardware_target=hardware_target,
            serve_mode=self.spec.serve_mode,
            profile_path=profile_path if profile_path.is_file() else None,
        )


IMPL = Qwen35CustomAImpl()
