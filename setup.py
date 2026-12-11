"""Build script for custom_infer with optional bare-metal CUDA C++ extension.

When building on a CUDA host (e.g. Colab A100/H100 with nvcc + PyTorch CUDA)
and `CUSTOM_INFER_BUILD_CUDA` is not explicitly set to "0", compiles `csrc/`
into `custom_infer._C` targeting the detected SM architecture (or
`TORCH_CUDA_ARCH_LIST`). On macOS / CPU-only hosts, builds a pure-Python
package cleanly so local CLI/MCP/load-test tooling installs without CUDA.
"""

from __future__ import annotations

import os
from pathlib import Path
from setuptools import setup


ROOT = Path(__file__).resolve().parent
CSRC_DIR = ROOT / "csrc"


def _cuda_sources() -> list[str]:
    if not CSRC_DIR.is_dir():
        return []
    sources: list[str] = []
    bindings = CSRC_DIR / "bindings.cpp"
    if bindings.is_file():
        sources.append(str(bindings.relative_to(ROOT)))
    kernels_dir = CSRC_DIR / "kernels"
    if kernels_dir.is_dir():
        for cu in sorted(kernels_dir.glob("*.cu")):
            if not cu.name.startswith("."):
                sources.append(str(cu.relative_to(ROOT)))
    return sources


def _detect_arch_flags(torch) -> list[str]:
    arch_env = os.environ.get("CUSTOM_INFER_CUDA_ARCH", "").strip()
    if arch_env:
        arches = [a.strip() for a in arch_env.split(",") if a.strip()]
    elif torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        arches = [f"{major}{minor}"]
    else:
        arches = ["80", "90"]

    flags: list[str] = []
    for arch in arches:
        clean = arch.replace(".", "").replace("sm_", "")
        if clean == "90a":
            flags += ["-gencode", "arch=compute_90a,code=sm_90a"]
        else:
            flags += ["-gencode", f"arch=compute_{clean},code=sm_{clean}"]
    return flags


def _get_ext_modules_and_cmdclass():
    if os.environ.get("CUSTOM_INFER_BUILD_CUDA", "auto").lower() in ("0", "false", "no"):
        return [], {}

    sources = _cuda_sources()
    if not sources:
        return [], {}

    try:
        import torch
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
    except Exception:
        return [], {}

    if CUDA_HOME is None:
        return [], {}

    include_dirs = [str(CSRC_DIR / "include")]
    arch_flags = _detect_arch_flags(torch)

    nvcc_flags = [
        "-O3",
        "--use_fast_math",
        "-std=c++20",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "--ptxas-options=-v",
        *arch_flags,
    ]
    cxx_flags = ["-O3", "-std=c++20"]

    ext = CUDAExtension(
        name="custom_infer._C",
        sources=sources,
        include_dirs=include_dirs,
        extra_compile_args={
            "cxx": cxx_flags,
            "nvcc": nvcc_flags,
        },
    )
    return [ext], {"build_ext": BuildExtension.with_options(use_ninja=True)}


ext_modules, cmdclass = _get_ext_modules_and_cmdclass()
setup(ext_modules=ext_modules, cmdclass=cmdclass)
