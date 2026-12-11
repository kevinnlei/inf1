"""GPU hardware detection and profile selection for SM80 (A100) and SM90 (H100)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess


@dataclass(frozen=True)
class GPUProfile:
    name: str
    sm_arch: str
    vram_mib: int
    sm_count: int
    hbm_bw_gbps: float
    profile_key: str


KNOWN_BANDWIDTH_GBPS: list[tuple[str, float]] = [
    ("H100", 3350.0),
    ("A100-SXM4-80GB", 2039.0),
    ("A100-PCIE-80GB", 1935.0),
    ("A100-SXM4-40GB", 1555.0),
    ("A100", 1555.0),
    ("L40S", 864.0),
    ("L4", 300.0),
]


def _estimate_hbm_bw(gpu_name: str) -> float:
    upper = gpu_name.upper()
    for needle, bw in KNOWN_BANDWIDTH_GBPS:
        if needle.upper() in upper:
            return bw
    return 1555.0


def select_profile_key(sm_arch: str, vram_mib: int) -> str:
    clean = sm_arch.replace(".", "").replace("sm_", "")
    if clean.startswith("90") or clean.startswith("100"):
        return "h100_80gb"
    if vram_mib >= 60000:
        return "a100_80gb"
    return "a100_40gb"


def detect_gpu() -> GPUProfile | None:
    """Detect the primary NVIDIA GPU via PyTorch CUDA or nvidia-smi."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            sm_arch = f"{props.major}{props.minor}"
            vram_mib = int(props.total_memory // (1024 * 1024))
            return GPUProfile(
                name=props.name,
                sm_arch=sm_arch,
                vram_mib=vram_mib,
                sm_count=int(props.multi_processor_count),
                hbm_bw_gbps=_estimate_hbm_bw(props.name),
                profile_key=select_profile_key(sm_arch, vram_mib),
            )
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0]
        name, cap, vram = [x.strip() for x in first.split(",")]
        sm_arch = cap.replace(".", "")
        vram_mib = int(float(vram))
        return GPUProfile(
            name=name,
            sm_arch=sm_arch,
            vram_mib=vram_mib,
            sm_count=108 if "A100" in name else (132 if "H100" in name else 0),
            hbm_bw_gbps=_estimate_hbm_bw(name),
            profile_key=select_profile_key(sm_arch, vram_mib),
        )
    except Exception:
        return None


def find_repo_root(start: Path | None = None) -> Path:
    """Locate repository root by walking upward for pyproject.toml or scripts/colab_ctl.sh."""
    cur = (start or Path(__file__).resolve()).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / "scripts" / "colab_ctl.sh").is_file() or (
            candidate / "pyproject.toml"
        ).is_file():
            return candidate
    return Path.cwd()
