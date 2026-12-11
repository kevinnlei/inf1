"""Build script for custom_infer with optional namespaced bare-metal CUDA C++ extensions.

When building on a CUDA host (e.g. Colab A100/H100 with nvcc + PyTorch CUDA)
and `CUSTOM_INFER_BUILD_CUDA` is not explicitly set to "0", scans:
    src/custom_infer/models/<model_id>/<impl_id>/csrc/bindings.cpp
(optionally filtered by `CUSTOM_INFER_BUILD_IMPLS`, comma-separated `<model>/<impl>`)
and compiles each into `custom_infer.models.<model_id>.<impl_id>._C` targeting
the detected SM architecture (or `CUSTOM_INFER_CUDA_ARCH`).

On macOS / CPU-only hosts, builds a pure-Python package cleanly so local
control-plane/CLI/MCP/load-test tooling installs without CUDA.
"""

from __future__ import annotations

import os
from pathlib import Path
from setuptools import setup


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "src" / "custom_infer" / "models"
CSRC_COMMON_INCLUDE = ROOT / "src" / "custom_infer" / "csrc_common" / "include"


def _parse_build_impl_filter() -> set[str] | None:
    raw = os.environ.get("CUSTOM_INFER_BUILD_IMPLS", "").strip()
    if not raw:
        return None
    items = {item.strip() for item in raw.split(",") if item.strip()}
    return items or None


def _discover_cuda_extensions() -> list[tuple[str, str, Path, list[str]]]:
    """Return list of (model_id, impl_id, csrc_dir, relative_sources) to build."""
    if not MODELS_DIR.is_dir():
        return []

    impl_filter = _parse_build_impl_filter()
    discovered: list[tuple[str, str, Path, list[str]]] = []

    for bindings in sorted(MODELS_DIR.glob("*/*/csrc/bindings.cpp")):
        csrc_dir = bindings.parent
        impl_dir = csrc_dir.parent
        model_dir = impl_dir.parent
        model_id = model_dir.name
        impl_id = impl_dir.name

        if model_id.startswith(("_", ".")) or impl_id.startswith(("_", ".")):
            continue

        key = f"{model_id}/{impl_id}"
        if impl_filter is not None and key not in impl_filter and impl_id not in impl_filter:
            continue

        sources: list[str] = [str(bindings.relative_to(ROOT))]
        kernels_dir = csrc_dir / "kernels"
        if kernels_dir.is_dir():
            for cu in sorted(kernels_dir.glob("*.cu")):
                if not cu.name.startswith("."):
                    sources.append(str(cu.relative_to(ROOT)))

        discovered.append((model_id, impl_id, csrc_dir, sources))

    return discovered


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

    targets = _discover_cuda_extensions()
    if not targets:
        return [], {}

    try:
        import torch
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
    except Exception:
        return [], {}

    if CUDA_HOME is None:
        return [], {}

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

    ext_modules = []
    for model_id, impl_id, csrc_dir, sources in targets:
        include_dirs = [str(CSRC_COMMON_INCLUDE)]
        local_include = csrc_dir / "include"
        if local_include.is_dir():
            include_dirs.append(str(local_include))

        ext_modules.append(
            CUDAExtension(
                name=f"custom_infer.models.{model_id}.{impl_id}._C",
                sources=sources,
                include_dirs=include_dirs,
                extra_compile_args={
                    "cxx": cxx_flags,
                    "nvcc": nvcc_flags,
                },
            )
        )

    return ext_modules, {"build_ext": BuildExtension.with_options(use_ninja=True)}


ext_modules, cmdclass = _get_ext_modules_and_cmdclass()
setup(ext_modules=ext_modules, cmdclass=cmdclass)
