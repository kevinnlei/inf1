#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: Python venv not found at $PYTHON_BIN." >&2
  echo "Hint: Create .venv and run pip install -r requirements.txt first." >&2
  exit 1
fi

usage() {
  cat <<'EOF'
Usage: ./scripts/run_load_test.sh [preset] [load_test.py flags...]

Presets:
  quick   (default) --concurrency 4 --requests 12 --max-tokens 256
  sweep             --concurrency 1,4,8,16 --requests 16 --max-tokens 256
  heavy             --concurrency 16 --requests 32 --max-tokens 512
  longctx           --concurrency 1,4,8 --requests 8 --prompt-profile xlarge --max-tokens 256
  prefix            --concurrency 4,8 --requests 16 --prompt-profile shared_prefix --max-tokens 256

Examples:
  ./scripts/run_load_test.sh
  ./scripts/run_load_test.sh sweep
  ./scripts/run_load_test.sh longctx
  ./scripts/run_load_test.sh prefix --json-out benchmarks/prefix_run.json
  ./scripts/run_load_test.sh heavy --thinking --domain coding
  ./scripts/run_load_test.sh --concurrency 8 --requests 20 --prompt-profile multiturn

All load test flags:
EOF
  "$PYTHON_BIN" -m custom_infer.bench.load_test --help
}

# Handle help without requiring the server to be up.
if [[ $# -gt 0 ]]; then
  case "$1" in
    -h|--help|help)
      usage
      exit 0
      ;;
  esac
fi

for arg in "$@"; do
  if [[ "$arg" == "-h" || "$arg" == "--help" ]]; then
    usage
    exit 0
  fi
done

# Build argument list from preset or direct passthrough.
ARGS=()
if [[ $# -eq 0 ]]; then
  ARGS=(--concurrency 4 --requests 12 --max-tokens 256)
else
  case "$1" in
    quick)
      shift
      ARGS=(--concurrency 4 --requests 12 --max-tokens 256 "$@")
      ;;
    sweep)
      shift
      ARGS=(--concurrency 1,4,8,16 --requests 16 --max-tokens 256 "$@")
      ;;
    heavy)
      shift
      ARGS=(--concurrency 16 --requests 32 --max-tokens 512 "$@")
      ;;
    longctx)
      shift
      ARGS=(--concurrency 1,4,8 --requests 8 --prompt-profile xlarge --max-tokens 256 "$@")
      ;;
    prefix)
      shift
      ARGS=(--concurrency 4,8 --requests 16 --prompt-profile shared_prefix --max-tokens 256 "$@")
      ;;
    -*)
      ARGS=("$@")
      ;;
    *)
      echo "Error: Unknown preset '$1'." >&2
      echo "Valid presets: quick, sweep, heavy, longctx, prefix (or pass load_test.py --flags directly)." >&2
      exit 2
      ;;
  esac
fi

# Load dynamic endpoint/key written by colab_ctl.sh if present.
if [[ -f "$ROOT_DIR/.run/endpoint.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.run/endpoint.env"
  export QWEN_API_BASE QWEN_API_KEY
fi

# Determine base URL and API key for pre-flight health check.
BASE_URL="${QWEN_API_BASE:-http://127.0.0.1:8000/v1}"
API_KEY="${QWEN_API_KEY:-EMPTY}"

i=0
while [[ $i -lt ${#ARGS[@]} ]]; do
  arg="${ARGS[$i]}"
  case "$arg" in
    --base-url)
      if [[ $((i + 1)) -lt ${#ARGS[@]} ]]; then
        BASE_URL="${ARGS[$((i + 1))]}"
        i=$((i + 1))
      fi
      ;;
    --base-url=*)
      BASE_URL="${arg#--base-url=}"
      ;;
    --api-key)
      if [[ $((i + 1)) -lt ${#ARGS[@]} ]]; then
        API_KEY="${ARGS[$((i + 1))]}"
        i=$((i + 1))
      fi
      ;;
    --api-key=*)
      API_KEY="${arg#--api-key=}"
      ;;
  esac
  i=$((i + 1))
done

MODELS_URL="${BASE_URL%/}/models"
CURL_ARGS=(-fsS --max-time 5)
if [[ -n "$API_KEY" ]]; then
  CURL_ARGS+=(-H "Authorization: Bearer $API_KEY")
fi

if ! curl "${CURL_ARGS[@]}" "$MODELS_URL" >/dev/null 2>&1; then
  echo "Error: vLLM server is unreachable at $MODELS_URL" >&2
  echo "Hint: Start the Colab vLLM server and SSH tunnel first:" >&2
  echo "  ./scripts/colab_ctl.sh start" >&2
  exit 1
fi

exec "$PYTHON_BIN" -m custom_infer.bench.load_test "${ARGS[@]}"
