"""Stock vLLM v1 baseline implementation for Qwen3.5-35B-A3B."""

from __future__ import annotations

from pathlib import Path

from custom_infer.models.base import LaunchSpec, ModelImplSpec, load_env_file

PACKAGE_DIR = Path(__file__).resolve().parent

SPEC = ModelImplSpec(
    model_id="qwen35_35b_a3b",
    impl_id="vllm_stock",
    display_name="Qwen3.5-35B-A3B (Stock vLLM)",
    description="Stock vLLM v1 baseline (no custom CUDA kernels, default FP32 GDN state, no MTP)",
    engine="vllm",
    status="baseline",
    supported_hardware=("a100_40gb", "a100_80gb", "h100_80gb"),
    default_served_model="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
    serve_mode="baseline",
    package_dir=PACKAGE_DIR,
    sim_profile={"ttft_ms": 196.0, "tpot_ms": 6.94, "concurrency_slope": 0.42},
)


class Qwen35StockVllmImpl:
    """Stock vLLM v1 baseline (no custom hooks, baseline memory/MTP settings)."""

    spec: ModelImplSpec = SPEC

    def register_vllm_hooks(self) -> list[str]:
        return []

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
        gpu_mem_util = cfg.get("GPU_MEM_UTIL", "0.90") or "0.90"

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
            "--gpu-memory-utilization",
            gpu_mem_util,
        ]
        if api_key and api_key != "EMPTY":
            argv += ["--api-key", api_key]

        env = {
            "CUSTOM_INFER_ENABLE": "0",
            "CUSTOM_INFER_IMPL": self.spec.key,
        }
        return LaunchSpec(
            argv=argv,
            env=env,
            served_model_id=model_id,
            hardware_target=hardware_target,
            serve_mode=self.spec.serve_mode,
            profile_path=profile_path if profile_path.is_file() else None,
        )


IMPL = Qwen35StockVllmImpl()
