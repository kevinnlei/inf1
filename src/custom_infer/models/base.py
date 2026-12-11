"""Base contracts for namespaced custom model implementations.

Every custom implementation lives under:
    src/custom_infer/models/<model_id>/<impl_id>/
and exposes an `IMPL` instance implementing `ModelImplementation` in `impl.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from custom_infer.core.schemas import ModelImplInfo


@dataclass(frozen=True)
class LaunchSpec:
    """Resolved runtime launch configuration for an implementation + hardware target."""

    argv: list[str]
    env: dict[str, str]
    served_model_id: str
    hardware_target: str
    serve_mode: str = "custom"
    profile_path: Path | None = None


@dataclass(frozen=True)
class ModelImplSpec:
    """Static manifest describing a namespaced model implementation."""

    model_id: str
    impl_id: str
    display_name: str
    description: str
    engine: str = "vllm"
    status: Literal["baseline", "production", "experimental"] = "experimental"
    supported_hardware: tuple[str, ...] = ("a100_40gb", "a100_80gb", "h100_80gb")
    default_served_model: str = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
    serve_mode: str = "custom"
    package_dir: Path = field(default_factory=Path)
    # Calibrated latency/throughput parameters for zero-cost local simulator mode
    sim_profile: dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.model_id}/{self.impl_id}"

    def discover_kernel_files(self) -> list[str]:
        kernels_dir = self.package_dir / "csrc" / "kernels"
        if not kernels_dir.is_dir():
            return []
        return sorted(p.name for p in kernels_dir.glob("*.cu") if not p.name.startswith("."))

    def discover_profiles(self) -> list[str]:
        profiles_dir = self.package_dir / "profiles"
        if not profiles_dir.is_dir():
            return []
        return sorted(p.stem for p in profiles_dir.glob("*.env") if not p.name.startswith("."))

    def to_info(self) -> ModelImplInfo:
        kernels = self.discover_kernel_files()
        return ModelImplInfo(
            key=self.key,
            model_id=self.model_id,
            impl_id=self.impl_id,
            display_name=self.display_name,
            description=self.description,
            engine=self.engine,
            status=self.status,
            supported_hardware=list(self.supported_hardware),
            default_served_model=self.default_served_model,
            has_custom_kernels=bool(kernels),
            kernel_files=kernels,
            profiles=self.discover_profiles(),
            package_path=str(self.package_dir),
            sim_profile=dict(self.sim_profile),
        )


@runtime_checkable
class ModelImplementation(Protocol):
    """Protocol implemented by every models/<model_id>/<impl_id>/impl.py."""

    spec: ModelImplSpec

    def register_vllm_hooks(self) -> list[str]:
        """Register custom kernels/hooks inside a vLLM worker process."""
        ...

    def build_launch_spec(
        self,
        *,
        hardware_target: str = "a100_40gb",
        port: int = 8000,
        host: str = "127.0.0.1",
        model_override: str | None = None,
        api_key: str | None = None,
    ) -> LaunchSpec:
        """Build the launch argv + env vars for serving this implementation."""
        ...


def load_env_file(path: Path) -> dict[str, str]:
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
