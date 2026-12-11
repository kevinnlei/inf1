"""Build vLLM launch arguments and env vars from hardware profiles and serving modes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from custom_infer.hardware import detect_gpu, find_repo_root


def load_env_profile(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.is_file():
        return vals
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def resolve_profile_path(profile_name: str | None = None) -> Path:
    root = find_repo_root()
    if not profile_name or profile_name == "auto":
        gpu = detect_gpu()
        profile_name = gpu.profile_key if gpu is not None else "a100_40gb"
    return root / "configs" / "profiles" / f"{profile_name}.env"


def build_vllm_command(
    *,
    mode: str = "tuned",
    profile: str = "auto",
    port: int = 8000,
    host: str = "127.0.0.1",
    model_override: str | None = None,
    max_model_len_override: int | None = None,
    api_key: str | None = None,
    enable_mtp: bool | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Return (argv, env_overrides) for launching vLLM in baseline/tuned/custom mode."""
    cfg = load_env_profile(resolve_profile_path(profile))
    model_id = model_override or cfg.get("MODEL_ID", "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4")
    max_model_len = str(max_model_len_override or cfg.get("MAX_MODEL_LEN", "32768"))

    args: list[str] = [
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
    env: dict[str, str] = {}

    if mode == "baseline":
        args += ["--gpu-memory-utilization", "0.90"]
        env["CUSTOM_INFER_ENABLE"] = "0"
    else:
        gpu_mem = cfg.get("GPU_MEM_UTIL", "").strip()
        if gpu_mem:
            args += ["--gpu-memory-utilization", gpu_mem]
        if cfg.get("LANGUAGE_MODEL_ONLY", "0") == "1":
            args.append("--language-model-only")
        if cfg.get("SAFETENSORS_LOAD_STRATEGY", ""):
            args += ["--safetensors-load-strategy", cfg["SAFETENSORS_LOAD_STRATEGY"]]
        if cfg.get("MAX_NUM_BATCHED_TOKENS", ""):
            args += ["--max-num-batched-tokens", cfg["MAX_NUM_BATCHED_TOKENS"]]
        if cfg.get("MAX_NUM_SEQS", ""):
            args += ["--max-num-seqs", cfg["MAX_NUM_SEQS"]]
        if cfg.get("DISABLE_LOG_REQUESTS", "0") == "1":
            args.append("--no-enable-log-requests")

        use_mtp = enable_mtp if enable_mtp is not None else (cfg.get("ENABLE_MTP", "0") == "1")
        if use_mtp:
            num_spec = int(cfg.get("MTP_NUM_SPEC_TOKENS", "2"))
            spec_cfg: dict[str, Any] = {
                "method": "mtp",
                "num_speculative_tokens": num_spec,
            }
            args += ["--speculative-config", json.dumps(spec_cfg)]

        env["CUSTOM_INFER_ENABLE"] = "1" if mode == "custom" else "0"

    if api_key and api_key != "EMPTY":
        args += ["--api-key", api_key]

    return args, env
