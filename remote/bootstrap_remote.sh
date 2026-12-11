#!/usr/bin/env bash
set -euo pipefail

# Remote bootstrap script: unpacks synced workspace tarball, installs custom-infer
# and compiles bare-metal CUDA C++ kernels (csrc/) targeting the detected GPU SM arch.

REMOTE_DIR="${REMOTE_DIR:-/content/custom-model-inferencing}"
TARBALL="${TARBALL:-/tmp/custom_infer_bundle.tar.gz}"
BUILD_CUDA="${CUSTOM_INFER_BUILD_CUDA:-1}"

if [[ -f "$TARBALL" ]]; then
  echo "=== Unpacking workspace bundle to $REMOTE_DIR ==="
  mkdir -p "$REMOTE_DIR"
  rm -rf "$REMOTE_DIR/csrc" "$REMOTE_DIR/build"
  tar -xzf "$TARBALL" -C "$REMOTE_DIR"
  find "$REMOTE_DIR" -name '._*' -delete
fi

cd "$REMOTE_DIR"

echo "=== Detecting Remote GPU & CUDA Toolchain ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
nvcc --version | tail -n 2

SM_ARCH="$(python3 -c 'import torch; m, n = torch.cuda.get_device_capability(0); print(f"{m}{n}")')"
echo "Detected CUDA compute capability: sm_${SM_ARCH}"

if ! command -v ninja >/dev/null 2>&1; then
  echo "=== Installing ninja for parallel CUDA build ==="
  pip install -q ninja
fi

echo "=== Building & installing custom-infer (CUSTOM_INFER_BUILD_CUDA=${BUILD_CUDA}, arch=sm_${SM_ARCH}) ==="
export CUSTOM_INFER_BUILD_CUDA="$BUILD_CUDA"
export CUSTOM_INFER_CUDA_ARCH="$SM_ARCH"
export MAX_JOBS="${MAX_JOBS:-8}"

pip install -v --no-build-isolation --no-deps -e "$REMOTE_DIR"

echo "=== Verifying custom_infer installation & plugin entry point ==="
python3 - <<'PY'
from importlib.metadata import entry_points
import torch  # noqa: F401
import custom_infer

eps = [ep for ep in entry_points(group="vllm.general_plugins") if ep.name == "custom_infer_kernels"]
print("custom_infer version:", custom_infer.__version__)
print("vllm.general_plugins entry points:", [(ep.name, ep.value) for ep in eps])
try:
    import custom_infer._C as _C  # noqa: F401
    print("CUDA extension custom_infer._C: LOADED")
except Exception as exc:
    print(f"CUDA extension custom_infer._C: NOT LOADED ({exc})")
PY
