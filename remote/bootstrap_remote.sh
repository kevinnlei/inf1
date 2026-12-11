#!/usr/bin/env bash
set -euo pipefail

# Remote bootstrap script: unpacks synced workspace tarball, installs custom-infer,
# and compiles namespaced bare-metal CUDA C++ kernels under
# src/custom_infer/models/<model>/<impl>/csrc/ targeting the detected GPU SM arch.

REMOTE_DIR="${REMOTE_DIR:-/content/custom-model-inferencing}"
TARBALL="${TARBALL:-/tmp/custom_infer_bundle.tar.gz}"
BUILD_CUDA="${CUSTOM_INFER_BUILD_CUDA:-1}"
CUSTOM_INFER_IMPL="${CUSTOM_INFER_IMPL:-qwen35_35b_a3b/custom_a}"
CUSTOM_INFER_BUILD_IMPLS="${CUSTOM_INFER_BUILD_IMPLS:-}"

if [[ -f "$TARBALL" ]]; then
  echo "=== Unpacking workspace bundle to $REMOTE_DIR ==="
  mkdir -p "$REMOTE_DIR"
  rm -rf "$REMOTE_DIR/csrc" "$REMOTE_DIR/build"
  tar -xzf "$TARBALL" -C "$REMOTE_DIR"
  find "$REMOTE_DIR" -name '._*' -delete
fi

cd "$REMOTE_DIR"

if ! command -v vllm >/dev/null 2>&1 || [[ "${UPGRADE_VLLM:-0}" == "1" ]]; then
  echo "=== Installing vLLM & matching PyTorch CUDA runtime first (so custom CUDA kernels match ABI) ==="
  if ! command -v uv >/dev/null 2>&1; then
    pip install -q uv
  fi
  uv pip install --system -U vllm
fi

echo "=== Detecting Remote GPU & CUDA Toolchain ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
nvcc --version | tail -n 2

SM_ARCH="$(python3 -c 'import torch; m, n = torch.cuda.get_device_capability(0); print(f"{m}{n}")')"
echo "Detected CUDA compute capability: sm_${SM_ARCH}"

if ! command -v ninja >/dev/null 2>&1; then
  echo "=== Installing ninja for parallel CUDA build ==="
  pip install -q ninja
fi

echo "=== Building & installing custom-infer (CUSTOM_INFER_BUILD_CUDA=${BUILD_CUDA}, arch=sm_${SM_ARCH}, impls=${CUSTOM_INFER_BUILD_IMPLS:-all}) ==="
export CUSTOM_INFER_BUILD_CUDA="$BUILD_CUDA"
export CUSTOM_INFER_CUDA_ARCH="$SM_ARCH"
export CUSTOM_INFER_IMPL
if [[ -n "$CUSTOM_INFER_BUILD_IMPLS" ]]; then
  export CUSTOM_INFER_BUILD_IMPLS
fi
export MAX_JOBS="${MAX_JOBS:-8}"

pip install -v --no-build-isolation --no-deps -e "$REMOTE_DIR"

echo "=== Verifying custom_infer installation, models registry & plugin entry point ==="
python3 - <<'PY'
import importlib
import os
from importlib.metadata import entry_points
import torch  # noqa: F401
import custom_infer
from custom_infer.models.registry import list_impl_infos

eps = [ep for ep in entry_points(group="vllm.general_plugins") if ep.name == "custom_infer_kernels"]
infos = list_impl_infos()
print("custom_infer version:", custom_infer.__version__)
print("discovered implementations:", [i.key for i in infos])
print("vllm.general_plugins entry points:", [(ep.name, ep.value) for ep in eps])

impl_key = os.environ.get("CUSTOM_INFER_IMPL", "qwen35_35b_a3b/custom_a").strip()
if "/" in impl_key:
    model_id, impl_id = impl_key.split("/", 1)
    ext_mod = f"custom_infer.models.{model_id}.{impl_id}._C"
    try:
        importlib.import_module(ext_mod)
        print(f"CUDA extension {ext_mod}: LOADED")
    except Exception as exc:
        print(f"CUDA extension {ext_mod}: NOT LOADED ({exc})")
PY
