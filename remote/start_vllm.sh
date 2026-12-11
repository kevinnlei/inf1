#!/usr/bin/env bash
set -euo pipefail

# Profile- and mode-aware vLLM launcher for Colab A100 / H100.
# Supports:
#   - SERVE_MODE=baseline | tuned | custom | custom_only
#   - CUSTOM_INFER_IMPL=<model_id>/<impl_id> (e.g. qwen35_35b_a3b/custom_a, qwen35_35b_a3b/vllm_stock)
#   - PROFILE=auto | a100_40gb | a100_80gb | h100_80gb

REMOTE_DIR="${REMOTE_DIR:-/content/custom-model-inferencing}"
USER_SERVE_MODE="${SERVE_MODE:-}"
CUSTOM_INFER_IMPL="${CUSTOM_INFER_IMPL:-}"
CUSTOM_INFER_BUILD_IMPLS="${CUSTOM_INFER_BUILD_IMPLS:-}"

if [[ -n "$USER_SERVE_MODE" ]]; then
  SERVE_MODE="$USER_SERVE_MODE"
elif [[ "$CUSTOM_INFER_IMPL" == "vllm_stock" || "$CUSTOM_INFER_IMPL" == */vllm_stock ]]; then
  SERVE_MODE="baseline"
elif [[ -n "$CUSTOM_INFER_IMPL" ]]; then
  SERVE_MODE="custom"
else
  SERVE_MODE="tuned"
fi

PROFILE="${PROFILE:-auto}"
FORCE_RESTART="${FORCE_RESTART:-0}"
EXPLICIT_MODEL="${EXPLICIT_MODEL:-0}"
MODEL_ID="${MODEL_ID:-}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"
API_KEY="${API_KEY:-}"
START_CLOUDFLARED="${START_CLOUDFLARED:-0}"
ENABLE_MTP="${ENABLE_MTP:-}"
MTP_NUM_SPEC_TOKENS="${MTP_NUM_SPEC_TOKENS:-}"
MAMBA_SSM_CACHE_DTYPE="${MAMBA_SSM_CACHE_DTYPE:-}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-}"

LOG_FILE="/tmp/vllm.log"
PID_FILE="/tmp/vllm.pid"
CF_LOG="/tmp/cloudflared.log"
CF_PID_FILE="/tmp/cloudflared.pid"
CF_URL_FILE="/tmp/cloudflared.url"

echo "=== Remote GPU Check ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free --format=csv,noheader
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
COMPUTE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:].')"

if [[ "$PROFILE" == "auto" ]]; then
  if [[ "$COMPUTE_CAP" == 90* || "$COMPUTE_CAP" == 100* ]]; then
    PROFILE="h100_80gb"
  elif [[ -n "$VRAM_MIB" && "$VRAM_MIB" -ge 60000 ]]; then
    PROFILE="a100_80gb"
  else
    PROFILE="a100_40gb"
  fi
fi

# Capture explicit env overrides before sourcing profile defaults.
USER_MODEL_ID="$MODEL_ID"
USER_MAX_MODEL_LEN="$MAX_MODEL_LEN"
USER_GPU_MEM_UTIL="$GPU_MEM_UTIL"
USER_ENABLE_MTP="$ENABLE_MTP"
USER_MTP_NUM_SPEC_TOKENS="$MTP_NUM_SPEC_TOKENS"
USER_MAMBA_SSM_CACHE_DTYPE="$MAMBA_SSM_CACHE_DTYPE"
USER_LM_ONLY="$LANGUAGE_MODEL_ONLY"

# Resolve namespaced implementation profile under src/custom_infer/models/<model>/<impl>/profiles/.
DEFAULT_IMPL_FOR_MODE="qwen35_35b_a3b/custom_a"
if [[ "$SERVE_MODE" == "baseline" ]]; then
  DEFAULT_IMPL_FOR_MODE="qwen35_35b_a3b/vllm_stock"
fi
TARGET_IMPL="${CUSTOM_INFER_IMPL:-$DEFAULT_IMPL_FOR_MODE}"
PROFILE_FILE="${REMOTE_DIR}/src/custom_infer/models/${TARGET_IMPL}/profiles/${PROFILE}.env"
if [[ -f "$PROFILE_FILE" ]]; then
  echo "Loading hardware profile: ${PROFILE_FILE}"
  # shellcheck disable=SC1090
  source "$PROFILE_FILE"
fi

# Restore explicit overrides if set.
[[ -n "$USER_MODEL_ID" ]] && MODEL_ID="$USER_MODEL_ID"
[[ -n "$USER_MAX_MODEL_LEN" ]] && MAX_MODEL_LEN="$USER_MAX_MODEL_LEN"
[[ -n "$USER_GPU_MEM_UTIL" ]] && GPU_MEM_UTIL="$USER_GPU_MEM_UTIL"
[[ -n "$USER_ENABLE_MTP" ]] && ENABLE_MTP="$USER_ENABLE_MTP"
[[ -n "$USER_MTP_NUM_SPEC_TOKENS" ]] && MTP_NUM_SPEC_TOKENS="$USER_MTP_NUM_SPEC_TOKENS"
[[ -n "$USER_MAMBA_SSM_CACHE_DTYPE" ]] && MAMBA_SSM_CACHE_DTYPE="$USER_MAMBA_SSM_CACHE_DTYPE"
[[ -n "$USER_LM_ONLY" ]] && LANGUAGE_MODEL_ONLY="$USER_LM_ONLY"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-35B-A3B-FP8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"

# Auto-switch from FP8 (~38-42GB, Hopper SM90+) to official GPTQ-Int4 (~24GB) on <48GB GPUs or Ampere SM80 GPUs.
if [[ "$EXPLICIT_MODEL" != "1" && "$MODEL_ID" == "Qwen/Qwen3.5-35B-A3B-FP8" ]]; then
  if [[ ( -n "$VRAM_MIB" && "$VRAM_MIB" -lt 48000 ) || ( -n "$COMPUTE_CAP" && "$COMPUTE_CAP" -lt 89 ) ]]; then
    echo "Detected GPU (${VRAM_MIB} MiB, sm_${COMPUTE_CAP}): auto-switching from FP8 to Qwen/Qwen3.5-35B-A3B-GPTQ-Int4."
    MODEL_ID="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
    if [[ -n "$VRAM_MIB" && "$VRAM_MIB" -lt 48000 && "$MAX_MODEL_LEN" -gt 32768 ]]; then
      MAX_MODEL_LEN=32768
    fi
  fi
fi

stop_existing_vllm() {
  if [[ -f "$PID_FILE" ]]; then
    local old_pid
    old_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
      echo "Stopping existing vLLM process (PID $old_pid)..."
      kill -TERM "$old_pid" 2>/dev/null || true
      for _ in {1..30}; do
        if ! kill -0 "$old_pid" 2>/dev/null; then
          break
        fi
        sleep 1
      done
      if kill -0 "$old_pid" 2>/dev/null; then
        kill -KILL "$old_pid" 2>/dev/null || true
      fi
    fi
    rm -f "$PID_FILE"
  fi
  # Clean up any leftover EngineCore child processes holding GPU memory.
  pkill -f "vllm serve" 2>/dev/null || true
  pkill -f "VLLM::EngineCore" 2>/dev/null || true
  sleep 2
}

ensure_cloudflared() {
  if [[ "$START_CLOUDFLARED" != "1" ]]; then
    return 0
  fi
  if [[ -f "$CF_PID_FILE" ]] && kill -0 "$(cat "$CF_PID_FILE" 2>/dev/null || echo 0)" 2>/dev/null && [[ -s "$CF_URL_FILE" ]]; then
    echo "Cloudflare tunnel already running: $(cat "$CF_URL_FILE")"
    return 0
  fi
  if ! command -v cloudflared >/dev/null 2>&1; then
    echo "=== Installing cloudflared ==="
    curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
      -o /usr/local/bin/cloudflared
    chmod +x /usr/local/bin/cloudflared
  fi
  rm -f "$CF_URL_FILE" "$CF_LOG"
  nohup cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" >"$CF_LOG" 2>&1 </dev/null &
  echo $! >"$CF_PID_FILE"
  for _ in {1..30}; do
    CF_URL="$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$CF_LOG" 2>/dev/null | head -n 1 || true)"
    if [[ -n "$CF_URL" ]]; then
      echo "$CF_URL" >"$CF_URL_FILE"
      echo "Cloudflare tunnel URL: $CF_URL"
      return 0
    fi
    sleep 1
  done
  echo "Warning: cloudflared started, waiting for URL in $CF_LOG" >&2
}

ensure_cloudflared

if [[ "$FORCE_RESTART" == "1" ]]; then
  stop_existing_vllm
fi

AUTH_HEADER=()
if [[ -n "$API_KEY" && "$API_KEY" != "EMPTY" ]]; then
  AUTH_HEADER=(-H "Authorization: Bearer $API_KEY")
fi

if curl -sf "${AUTH_HEADER[@]}" "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "vLLM is already serving on 127.0.0.1:${PORT}."
  exit 0
fi

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "vLLM process (PID $OLD_PID) is already starting up. Tail $LOG_FILE for progress."
    exit 0
  fi
  rm -f "$PID_FILE"
fi

if ! command -v vllm >/dev/null 2>&1 || [[ "${UPGRADE_VLLM:-0}" == "1" ]]; then
  echo "=== Installing latest vLLM (using uv for speed) ==="
  if ! command -v uv >/dev/null 2>&1; then
    pip install -q uv
  fi
  uv pip install --system -U vllm
fi

echo "=== Installed vLLM version ==="
python3 -c "import vllm; print('vLLM:', vllm.__version__)"

if [[ -n "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN
fi

VLLM_ARGS=(
  "$MODEL_ID"
  --host 127.0.0.1
  --port "$PORT"
  --tensor-parallel-size 1
  --max-model-len "$MAX_MODEL_LEN"
  --reasoning-parser "$REASONING_PARSER"
  --enable-prefix-caching
  --trust-remote-code
)

if [[ "$SERVE_MODE" == "baseline" || "$SERVE_MODE" == "custom_only" ]]; then
  if [[ "$SERVE_MODE" == "custom_only" ]]; then
    export CUSTOM_INFER_ENABLE=1
    export CUSTOM_INFER_IMPL="${CUSTOM_INFER_IMPL:-qwen35_35b_a3b/custom_a}"
    export CUSTOM_INFER_GDN="${CUSTOM_INFER_GDN:-1}"
    export CUSTOM_INFER_RMSNORM_GATED="${CUSTOM_INFER_RMSNORM_GATED:-1}"
    export CUSTOM_INFER_MOE_COMBINE="${CUSTOM_INFER_MOE_COMBINE:-1}"
    export CUSTOM_INFER_W4A16_GEMV="${CUSTOM_INFER_W4A16_GEMV:-1}"
  else
    export CUSTOM_INFER_ENABLE=0
    export CUSTOM_INFER_IMPL="${CUSTOM_INFER_IMPL:-qwen35_35b_a3b/vllm_stock}"
  fi
  VLLM_ARGS+=(--gpu-memory-utilization "${GPU_MEM_UTIL:-0.90}")
else
  if [[ -n "${GPU_MEM_UTIL:-}" ]]; then
    VLLM_ARGS+=(--gpu-memory-utilization "$GPU_MEM_UTIL")
  fi
  if [[ "${LANGUAGE_MODEL_ONLY:-0}" == "1" ]]; then
    VLLM_ARGS+=(--language-model-only)
  fi
  if [[ -n "${SAFETENSORS_LOAD_STRATEGY:-}" ]]; then
    VLLM_ARGS+=(--safetensors-load-strategy "$SAFETENSORS_LOAD_STRATEGY")
  fi
  if [[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]]; then
    VLLM_ARGS+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
  fi
  if [[ -n "${MAX_NUM_SEQS:-}" ]]; then
    VLLM_ARGS+=(--max-num-seqs "$MAX_NUM_SEQS")
  fi
  if [[ "${DISABLE_LOG_REQUESTS:-0}" == "1" ]]; then
    VLLM_ARGS+=(--no-enable-log-requests)
  fi
  if [[ -n "${MAMBA_SSM_CACHE_DTYPE:-}" ]]; then
    VLLM_ARGS+=(--mamba-ssm-cache-dtype "$MAMBA_SSM_CACHE_DTYPE")
  fi
  if [[ "${ENABLE_MTP:-0}" == "1" ]]; then
    MTP_TOKENS="${MTP_NUM_SPEC_TOKENS:-3}"
    VLLM_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
  fi

  if [[ "$SERVE_MODE" == "custom" ]]; then
    export CUSTOM_INFER_ENABLE=1
    export CUSTOM_INFER_IMPL="${CUSTOM_INFER_IMPL:-qwen35_35b_a3b/custom_a}"
    export CUSTOM_INFER_GDN="${CUSTOM_INFER_GDN:-1}"
    export CUSTOM_INFER_RMSNORM_GATED="${CUSTOM_INFER_RMSNORM_GATED:-1}"
    export CUSTOM_INFER_MOE_COMBINE="${CUSTOM_INFER_MOE_COMBINE:-1}"
    export CUSTOM_INFER_W4A16_GEMV="${CUSTOM_INFER_W4A16_GEMV:-1}"
  else
    export CUSTOM_INFER_ENABLE=0
    if [[ -n "$CUSTOM_INFER_IMPL" ]]; then
      export CUSTOM_INFER_IMPL
    fi
  fi
fi

if [[ -n "$API_KEY" && "$API_KEY" != "EMPTY" ]]; then
  VLLM_ARGS+=(--api-key "$API_KEY")
fi

echo "=== Launching vLLM server in background ==="
echo "Mode:          $SERVE_MODE"
echo "Impl:          ${CUSTOM_INFER_IMPL:-default}"
echo "Profile:       $PROFILE ($PROFILE_FILE)"
echo "Model:         $MODEL_ID"
echo "Port:          127.0.0.1:$PORT"
echo "Max model len: $MAX_MODEL_LEN"
echo "Custom ops:    CUSTOM_INFER_ENABLE=${CUSTOM_INFER_ENABLE:-0}"
echo "Log file:      $LOG_FILE"
echo "Args:          ${VLLM_ARGS[*]}"

nohup vllm serve "${VLLM_ARGS[@]}" >"$LOG_FILE" 2>&1 </dev/null &

VLLM_PID=$!
echo "$VLLM_PID" >"$PID_FILE"
echo "Started vLLM (PID $VLLM_PID)."
