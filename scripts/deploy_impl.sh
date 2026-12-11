#!/usr/bin/env bash
set -euo pipefail

# Unified deployment wrapper for namespaced custom model implementations.
# Supports both local zero-cost simulator mode and Google Colab GPU deployment.
#
# Usage:
#   ./scripts/deploy_impl.sh \
#     --impl qwen35_35b_a3b/custom_a \
#     --hardware a100_40gb \
#     --mode colab|simulator \
#     --port 8002 \
#     --instance custom-a-8002

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
COLAB_CTL="$ROOT_DIR/scripts/colab_ctl.sh"

IMPL="qwen35_35b_a3b/vllm_stock"
HARDWARE="a100_40gb"
MODE="simulator"
PORT=""
INSTANCE=""
COLAB_ENDPOINT=""
BUILD_CUDA="1"
SERVED_MODEL=""

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --impl <model>/<impl>    Namespaced implementation key (default: qwen35_35b_a3b/vllm_stock)
  --hardware <profile>     Hardware profile: a100_40gb | a100_80gb | h100_80gb (default: a100_40gb)
  --mode <colab|simulator> Deployment mode (default: simulator)
  --port <port>            Local listening/forwarded port (default: 8001 for simulator, 8000 for colab)
  --instance <name>        Isolated instance name for Colab socket/endpoint state
  --served-model <id>      Override OpenAI served model ID
  --no-build-cuda          Skip CUDA kernel compilation during Colab deploy
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --impl)
      IMPL="${2:?--impl requires a value}"
      shift 2
      ;;
    --impl=*)
      IMPL="${1#*=}"
      shift
      ;;
    --hardware)
      HARDWARE="${2:?--hardware requires a value}"
      shift 2
      ;;
    --hardware=*)
      HARDWARE="${1#*=}"
      shift
      ;;
    --mode)
      MODE="${2:?--mode requires a value}"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --port)
      PORT="${2:?--port requires a value}"
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      shift
      ;;
    --instance)
      INSTANCE="${2:?--instance requires a value}"
      shift 2
      ;;
      --instance=*)
      INSTANCE="${1#*=}"
      shift
      ;;
    --colab-endpoint)
      COLAB_ENDPOINT="${2:?--colab-endpoint requires a value}"
      shift 2
      ;;
    --colab-endpoint=*)
      COLAB_ENDPOINT="${1#*=}"
      shift
      ;;
    --served-model)
      SERVED_MODEL="${2:?--served-model requires a value}"
      shift 2
      ;;
    --served-model=*)
      SERVED_MODEL="${1#*=}"
      shift
      ;;
    --no-build-cuda)
      BUILD_CUDA="0"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "$PORT" ]]; then
  if [[ "$MODE" == "colab" ]]; then
    PORT="8000"
  else
    PORT="8001"
  fi
fi

IMPL_ID="${IMPL##*/}"

case "$IMPL_ID" in
  vllm_stock|baseline|stock)
    SERVE_MODE="baseline"
    ;;
  custom_a|custom*)
    SERVE_MODE="custom"
    ;;
  *)
    SERVE_MODE="tuned"
    ;;
esac

case "$HARDWARE" in
  h100*|H100*)
    COLAB_GPU_TYPE="H100"
    ;;
  a100*|A100*)
    COLAB_GPU_TYPE="A100"
    ;;
  l4*|L4*)
    COLAB_GPU_TYPE="L4"
    ;;
  t4*|T4*)
    COLAB_GPU_TYPE="T4"
    ;;
  *)
    COLAB_GPU_TYPE="A100"
    ;;
esac

if [[ "$MODE" == "simulator" ]]; then
  if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python3)"
  fi
  export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
  SIM_ARGS=(
    -m custom_infer.deploy.simulator
    --host 127.0.0.1
    --port "$PORT"
    --impl-key "$IMPL"
    --hardware "$HARDWARE"
  )
  if [[ -n "$SERVED_MODEL" ]]; then
    SIM_ARGS+=(--served-model-id "$SERVED_MODEL")
  fi
  echo "ENDPOINT_URL=http://127.0.0.1:${PORT}/v1"
  exec "$PYTHON_BIN" "${SIM_ARGS[@]}"
elif [[ "$MODE" == "colab" ]]; then
  if [[ ! -x "$COLAB_CTL" ]]; then
    echo "Error: $COLAB_CTL not found or not executable." >&2
    exit 1
  fi

  if [[ -z "$INSTANCE" ]]; then
    SAFE_IMPL="$(printf '%s' "$IMPL_ID" | tr -c 'a-zA-Z0-9_-' '-')"
    INSTANCE="${SAFE_IMPL}-${PORT}"
  fi

  echo "=== Deploying ${IMPL} to Colab (instance=${INSTANCE}, hardware=${HARDWARE}, mode=${SERVE_MODE}, port=${PORT}) ==="

  export INSTANCE_NAME="$INSTANCE"
  export COLAB_GPU="$COLAB_GPU_TYPE"
  export SERVE_MODE="$SERVE_MODE"
  export PROFILE="$HARDWARE"
  export CUSTOM_INFER_IMPL="$IMPL"
  export QWEN_LOCAL_PORT="$PORT"
  if [[ -n "$COLAB_ENDPOINT" ]]; then
    export COLAB_RUNTIME_ENDPOINT="$COLAB_ENDPOINT"
  fi
  if [[ -n "$SERVED_MODEL" ]]; then
    export QWEN_MODEL="$SERVED_MODEL"
  fi

  if [[ "$SERVE_MODE" == "custom" ]]; then
    bash "$COLAB_CTL" --instance "$INSTANCE" deploy "$BUILD_CUDA"
    bash "$COLAB_CTL" --instance "$INSTANCE" restart custom 1
  else
    bash "$COLAB_CTL" --instance "$INSTANCE" deploy 0
    bash "$COLAB_CTL" --instance "$INSTANCE" restart "$SERVE_MODE" 1
  fi

  ENDPOINT_ENV="$ROOT_DIR/.run/instances/${INSTANCE}/endpoint.env"
  if [[ ! -f "$ENDPOINT_ENV" ]]; then
    ENDPOINT_ENV="$ROOT_DIR/.run/endpoint.env"
  fi

  API_BASE="http://127.0.0.1:${PORT}/v1"
  API_KEY="EMPTY"
  if [[ -f "$ENDPOINT_ENV" ]]; then
    # shellcheck disable=SC1090
    source "$ENDPOINT_ENV"
    API_BASE="${QWEN_API_BASE:-$API_BASE}"
    API_KEY="${QWEN_API_KEY:-$API_KEY}"
  fi

  echo "ENDPOINT_URL=${API_BASE}"
  echo "API_KEY=${API_KEY}"
else
  echo "Error: --mode must be 'colab' or 'simulator' (got '$MODE')." >&2
  exit 1
fi
