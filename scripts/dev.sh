#!/usr/bin/env bash
set -euo pipefail

# One-command launcher for the custom-model-inferencing Control Plane & OpenAI Gateway.
#
# Usage:
#   ./scripts/dev.sh [--sim] [--port 8080] [--host 127.0.0.1] [--dev-ui]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"

HOST="127.0.0.1"
PORT="8080"
SIM_MODE="0"
DEV_UI="0"

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --sim             Boot calibrated local simulator endpoints (zero Colab CCU cost)
  --port <port>     Control plane listen port (default: 8080)
  --host <host>     Control plane bind host (default: 127.0.0.1)
  --dev-ui          Also start the Vite frontend dev server (web/) with HMR
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sim)
      SIM_MODE="1"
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
    --host)
      HOST="${2:?--host requires a value}"
      shift 2
      ;;
    --host=*)
      HOST="${1#*=}"
      shift
      ;;
    --dev-ui)
      DEV_UI="1"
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

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: Python virtualenv not found at $PYTHON_BIN" >&2
  echo "Create it and install dependencies before running dev.sh." >&2
  exit 1
fi

export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

CP_ARGS=(-m custom_infer.control_plane --host "$HOST" --port "$PORT")
if [[ "$SIM_MODE" == "1" ]]; then
  CP_ARGS+=(--sim)
fi

echo "============================================================"
echo "  Custom Model Inferencing — Control Plane & Gateway"
echo "============================================================"
echo "  Control Plane UI: http://${HOST}:${PORT}"
echo "  OpenAI Gateway:   http://${HOST}:${PORT}/v1"
if [[ "$SIM_MODE" == "1" ]]; then
  echo "  Simulator Mode:   ENABLED (Stock + Custom SM80 auto-boot)"
fi
if [[ "$DEV_UI" == "1" ]]; then
  echo "  Vite Dev UI:      http://127.0.0.1:5173"
fi
echo "============================================================"

if [[ "$DEV_UI" == "1" ]]; then
  WEB_DIR="$ROOT_DIR/web"
  if [[ ! -d "$WEB_DIR" ]]; then
    echo "Warning: $WEB_DIR does not exist; running Control Plane only." >&2
    exec "$PYTHON_BIN" "${CP_ARGS[@]}"
  fi
  if ! command -v npm >/dev/null 2>&1; then
    echo "Error: npm not found; cannot start --dev-ui." >&2
    exit 1
  fi

  CP_PID=""
  UI_PID=""
  cleanup() {
    local code=$?
    trap - INT TERM EXIT
    if [[ -n "$UI_PID" ]] && kill -0 "$UI_PID" 2>/dev/null; then
      kill -TERM "$UI_PID" 2>/dev/null || true
    fi
    if [[ -n "$CP_PID" ]] && kill -0 "$CP_PID" 2>/dev/null; then
      kill -TERM "$CP_PID" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
    exit "$code"
  }
  trap cleanup INT TERM EXIT

  "$PYTHON_BIN" "${CP_ARGS[@]}" &
  CP_PID=$!

  (
    cd "$WEB_DIR"
    VITE_API_TARGET="http://${HOST}:${PORT}" npm run dev -- --host 127.0.0.1 --port 5173
  ) &
  UI_PID=$!

  # Wait until either process exits
  while kill -0 "$CP_PID" 2>/dev/null && kill -0 "$UI_PID" 2>/dev/null; do
    sleep 1
  done
  cleanup
else
  exec "$PYTHON_BIN" "${CP_ARGS[@]}"
fi
