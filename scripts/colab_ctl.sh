#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
COLAB_BIN="${COLAB_BIN:-$ROOT_DIR/.venv/bin/colab}"
RUN_DIR="$ROOT_DIR/.run"

INSTANCE_NAME="${INSTANCE_NAME:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --instance)
      if [[ $# -lt 2 ]]; then
        echo "Error: --instance requires a name" >&2
        exit 1
      fi
      INSTANCE_NAME="$2"
      shift 2
      ;;
    --instance=*)
      INSTANCE_NAME="${1#*=}"
      shift
      ;;
    *)
      break
      ;;
  esac
done

mkdir -p "$RUN_DIR"
if [[ -n "$INSTANCE_NAME" ]]; then
  INSTANCE_DIR="$RUN_DIR/instances/$INSTANCE_NAME"
  mkdir -p "$INSTANCE_DIR"
  CONTROL_SOCKET="$INSTANCE_DIR/colab-ssh.sock"
  ENDPOINT_ENV="$INSTANCE_DIR/endpoint.env"
  SESSION_NAME="${COLAB_SESSION:-$INSTANCE_NAME}"
else
  CONTROL_SOCKET="$RUN_DIR/colab-ssh.sock"
  ENDPOINT_ENV="$RUN_DIR/endpoint.env"
  SESSION_NAME="${COLAB_SESSION:-qwen-h100}"
fi

GPU="${COLAB_GPU:-H100}"
EXPLICIT_MODEL="${QWEN_MODEL:+1}"
MODEL_ID="${QWEN_MODEL:-}"
MAX_MODEL_LEN="${QWEN_MAX_MODEL_LEN:-}"
SERVE_MODE="${SERVE_MODE:-tuned}"
PROFILE="${PROFILE:-auto}"
CUSTOM_INFER_IMPL="${CUSTOM_INFER_IMPL:-}"
COLAB_RUNTIME_ENDPOINT="${COLAB_RUNTIME_ENDPOINT:-}"
LOCAL_PORT="${QWEN_LOCAL_PORT:-8000}"
REMOTE_PORT="${QWEN_REMOTE_PORT:-8000}"
REMOTE_DIR="/content/custom-model-inferencing"

if [[ ! -x "$COLAB_BIN" ]]; then
  echo "Error: colab CLI not found at $COLAB_BIN. Run pip install -r requirements.txt in .venv first." >&2
  exit 1
fi

load_endpoint_env() {
  if [[ -f "$ENDPOINT_ENV" ]]; then
    # shellcheck disable=SC1090
    source "$ENDPOINT_ENV"
  fi
  ACTIVE_API_BASE="${QWEN_API_BASE:-http://127.0.0.1:${LOCAL_PORT}/v1}"
  ACTIVE_API_KEY="${QWEN_API_KEY:-EMPTY}"
  ACTIVE_TRANSPORT="${QWEN_TRANSPORT:-ssh}"
}

write_endpoint_env() {
  local api_base="$1"
  local api_key="$2"
  local transport="$3"
  umask 077
  cat >"$ENDPOINT_ENV" <<EOF
QWEN_API_BASE=${api_base}
QWEN_API_KEY=${api_key}
QWEN_TRANSPORT=${transport}
EOF
}

ensure_ssh_key() {
  if [[ -n "${COLAB_SSH_KEY:-}" && -f "$COLAB_SSH_KEY" ]]; then
    echo "$COLAB_SSH_KEY"
    return
  fi
  local local_key="$RUN_DIR/colab_id_ed25519"
  if [[ ! -f "$local_key" ]]; then
    ssh-keygen -t ed25519 -N "" -f "$local_key" -C "colab-qwen-api" >/dev/null
    chmod 600 "$local_key"
  fi
  echo "$local_key"
}

tunnel_active() {
  [[ -S "$CONTROL_SOCKET" ]] && ssh -S "$CONTROL_SOCKET" -O check root@colab >/dev/null 2>&1
}

close_tunnel() {
  if [[ -S "$CONTROL_SOCKET" ]]; then
    ssh -S "$CONTROL_SOCKET" -O exit root@colab >/dev/null 2>&1 || true
    rm -f "$CONTROL_SOCKET"
  fi
}

open_tunnel_fg() {
  local ssh_key
  ssh_key="$(ensure_ssh_key)"
  close_tunnel
  write_endpoint_env "http://127.0.0.1:${LOCAL_PORT}/v1" "EMPTY" "ssh"
  echo "Opening foreground SSH tunnel (127.0.0.1:${LOCAL_PORT} -> Colab:${REMOTE_PORT})..."
  exec ssh -M -S "$CONTROL_SOCKET" -N \
    -i "$ssh_key" \
    -o BatchMode=yes \
    -o IdentitiesOnly=yes \
    -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes \
    -o "ProxyCommand=$COLAB_BIN ssh --proxy-mode --force -i $ssh_key -s $SESSION_NAME" \
    -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
    root@colab
}

open_tunnel() {
  local ssh_key
  ssh_key="$(ensure_ssh_key)"

  if tunnel_active; then
    echo "SSH tunnel already active on http://127.0.0.1:${LOCAL_PORT}"
    return 0
  fi

  close_tunnel
  echo "Opening SSH tunnel (127.0.0.1:${LOCAL_PORT} -> Colab:${REMOTE_PORT})..."
  ssh -M -S "$CONTROL_SOCKET" -N -f \
    -i "$ssh_key" \
    -o BatchMode=yes \
    -o IdentitiesOnly=yes \
    -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes \
    -o "ProxyCommand=$COLAB_BIN ssh --proxy-mode --force -i $ssh_key -s $SESSION_NAME" \
    -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
    root@colab
  echo "Tunnel open on http://127.0.0.1:${LOCAL_PORT}"
}

kernel_bash() {
  local script_cmd="$1"
  "$PYTHON_BIN" - "$COLAB_BIN" "$SESSION_NAME" "$script_cmd" <<'PY'
import subprocess, sys
colab_bin, session, cmd = sys.argv[1], sys.argv[2], sys.argv[3]
code = (
    "import subprocess\n"
    f"r = subprocess.run(['bash', '-lc', {cmd!r}], text=True, capture_output=True)\n"
    "if r.stdout: print(r.stdout, end='')\n"
    "if r.stderr: print(r.stderr, end='', file=__import__('sys').stderr)\n"
    "if r.returncode != 0: raise SystemExit(r.returncode)\n"
)
p = subprocess.run([colab_bin, "exec", "-s", session, "--timeout", "600"], input=code, text=True)
raise SystemExit(p.returncode)
PY
}

remote_exec() {
  local cmd="$1"
  if tunnel_active; then
    ssh -S "$CONTROL_SOCKET" root@colab "$cmd"
  else
    kernel_bash "$cmd"
  fi
}

adopt_active_session() {
  local extra_args=()
  if [[ -n "$COLAB_RUNTIME_ENDPOINT" ]]; then
    extra_args+=(--endpoint "$COLAB_RUNTIME_ENDPOINT")
  fi
  "$PYTHON_BIN" "$ROOT_DIR/scripts/adopt_session.py" --name "$SESSION_NAME" --quiet-if-none "${extra_args[@]+"${extra_args[@]}"}"
}

ensure_session() {
  if adopt_active_session; then
    echo "Using active Colab session '$SESSION_NAME'."
  else
    if [[ -n "$COLAB_RUNTIME_ENDPOINT" ]]; then
      echo "Error: Requested Colab runtime '$COLAB_RUNTIME_ENDPOINT' is not active on your account." >&2
      exit 1
    fi
    echo "No active Colab runtime found; requesting new '$SESSION_NAME' (GPU=$GPU)..."
    if ! COLAB_CLI_ASSIGN_RETRIES=0 "$COLAB_BIN" new -s "$SESSION_NAME" --gpu "$GPU"; then
      echo "" >&2
      echo "=== No Active Colab GPU Runtime Available ===" >&2
      echo "1. Open https://colab.research.google.com/ in your browser." >&2
      echo "2. Select Runtime -> Change runtime type -> A100 (or H100) and click Connect." >&2
      echo "3. Retry Deploy in the Control Plane UI (or re-run this script)." >&2
      echo "   (It will automatically adopt your browser-allocated GPU in <1s and deploy vLLM!)" >&2
      exit 1
    fi
  fi
}

cmd_adopt() {
  "$PYTHON_BIN" "$ROOT_DIR/scripts/adopt_session.py" --name "$SESSION_NAME" "$@"
}

cmd_start() {
  local wait_ready="${1:-1}"
  ensure_session

  echo "Uploading remote/start_vllm.sh..."
  "$COLAB_BIN" upload -s "$SESSION_NAME" "$ROOT_DIR/remote/start_vllm.sh" content/start_vllm.sh

  local env_prefix="SERVE_MODE='$SERVE_MODE' PROFILE='$PROFILE' MODEL_ID='$MODEL_ID' EXPLICIT_MODEL='${EXPLICIT_MODEL:-0}' PORT='$REMOTE_PORT' MAX_MODEL_LEN='$MAX_MODEL_LEN' REMOTE_DIR='$REMOTE_DIR'"
  for opt in ENABLE_MTP MTP_NUM_SPEC_TOKENS MAMBA_SSM_CACHE_DTYPE LANGUAGE_MODEL_ONLY GPU_MEM_UTIL; do
    if [[ -n "${!opt:-}" ]]; then
      env_prefix="$env_prefix ${opt}='${!opt}'"
    fi
  done
  if [[ -n "${HF_TOKEN:-}" ]]; then
    env_prefix="$env_prefix HF_TOKEN='$HF_TOKEN'"
  fi
  if [[ -n "${CUSTOM_INFER_IMPL:-}" ]]; then
    env_prefix="$env_prefix CUSTOM_INFER_IMPL='$CUSTOM_INFER_IMPL'"
  fi

  if open_tunnel 2>/dev/null; then
    write_endpoint_env "http://127.0.0.1:${LOCAL_PORT}/v1" "EMPTY" "ssh"
    echo "Starting vLLM over SSH tunnel..."
    ssh -S "$CONTROL_SOCKET" root@colab "chmod +x /content/start_vllm.sh && $env_prefix bash /content/start_vllm.sh"
  else
    echo "Runtime does not expose /colab/ssh (Web-UI runtime); falling back to Jupyter kernel + authenticated Cloudflare tunnel..."
    local api_key=""
    if [[ -f "$ENDPOINT_ENV" ]]; then
      api_key="$(grep '^QWEN_API_KEY=' "$ENDPOINT_ENV" | cut -d= -f2- || true)"
    fi
    if [[ -z "$api_key" || "$api_key" == "EMPTY" ]]; then
      api_key="$("$PYTHON_BIN" -c 'import secrets; print("qwen-" + secrets.token_hex(16))')"
    fi
    kernel_bash "chmod +x /content/start_vllm.sh && $env_prefix START_CLOUDFLARED=1 API_KEY='$api_key' bash /content/start_vllm.sh"
    local cf_url
    cf_url="$(kernel_bash "cat /tmp/cloudflared.url 2>/dev/null || true" | grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' | tail -n 1 || true)"
    if [[ -z "$cf_url" ]]; then
      echo "Error: Failed to retrieve cloudflared URL from /tmp/cloudflared.url" >&2
      exit 1
    fi
    write_endpoint_env "${cf_url}/v1" "$api_key" "cloudflared"
    echo "Authenticated endpoint configured in ${ENDPOINT_ENV}: ${cf_url}/v1"
  fi

  if [[ "$wait_ready" == "1" ]]; then
    cmd_wait
  fi
}

api_curl() {
  local path="$1"
  load_endpoint_env
  local args=(-sf --max-time 6)
  if [[ -n "$ACTIVE_API_KEY" && "$ACTIVE_API_KEY" != "EMPTY" ]]; then
    args+=(-H "Authorization: Bearer $ACTIVE_API_KEY")
  fi
  curl "${args[@]}" "${ACTIVE_API_BASE%/}${path}"
}

cmd_wait() {
  local timeout="${QWEN_READY_TIMEOUT:-900}"
  local elapsed=0
  local interval=10
  load_endpoint_env

  echo "Waiting for vLLM API at ${ACTIVE_API_BASE}/models (first cold start downloads model weights)..."
  while (( elapsed < timeout )); do
    if api_curl "/models" >/dev/null 2>&1; then
      echo ""
      echo "vLLM is READY at ${ACTIVE_API_BASE}"
      api_curl "/models"
      echo ""
      return 0
    fi

    if [[ "$ACTIVE_TRANSPORT" == "ssh" ]] && ! tunnel_active; then
      if ! adopt_active_session; then
        echo "Error: Remote Colab GPU runtime disconnected during startup." >&2
        return 1
      fi
      echo "[${elapsed}s] SSH tunnel dropped, reopening..."
      open_tunnel || true
    fi

    local status_line
    status_line="$(remote_exec "if test -f /tmp/vllm.pid && kill -0 \$(cat /tmp/vllm.pid) 2>/dev/null; then tail -n 1 /tmp/vllm.log 2>/dev/null; else echo '__VLLM_DEAD__'; fi" 2>/dev/null | tr -d '\r' | tail -n 1 || true)"
    if [[ "$status_line" == "__VLLM_DEAD__" ]]; then
      echo "Error: Remote vLLM process exited unexpectedly. Recent logs:" >&2
      remote_exec "tail -n 40 /tmp/vllm.log 2>/dev/null || true" >&2
      return 1
    fi
    echo "[${elapsed}s] Loading... ${status_line}"

    sleep "$interval"
    elapsed=$((elapsed + interval))
  done

  echo "Timed out after ${timeout}s waiting for vLLM. Check logs with: $0 logs" >&2
  return 1
}

cmd_status() {
  load_endpoint_env
  echo "=== Colab Sessions ==="
  "$COLAB_BIN" sessions || true
  echo ""
  echo "=== Transport & Endpoint ==="
  echo "Transport: $ACTIVE_TRANSPORT"
  echo "Endpoint:  $ACTIVE_API_BASE"
  if [[ "$ACTIVE_TRANSPORT" == "ssh" ]]; then
    if tunnel_active; then
      echo "SSH Tunnel: ACTIVE ($CONTROL_SOCKET)"
    else
      echo "SSH Tunnel: INACTIVE"
    fi
  fi
  echo ""
  echo "=== vLLM Health ==="
  if api_curl "/models"; then
    echo ""
  else
    echo "UNREACHABLE at ${ACTIVE_API_BASE}/models"
  fi
}

cmd_logs() {
  local lines="${1:-60}"
  remote_exec "tail -n $lines /tmp/vllm.log 2>/dev/null || echo 'No /tmp/vllm.log found yet.'"
}

cmd_stop_local() {
  local kill_vllm="${1:-0}"
  echo "Closing local SSH tunnel for '$SESSION_NAME' (keeping Colab GPU runtime alive)..."
  if [[ "$kill_vllm" == "1" ]] && tunnel_active; then
    ssh -S "$CONTROL_SOCKET" root@colab "pkill -f 'vllm serve' 2>/dev/null || true; pkill -f 'VLLM::EngineCore' 2>/dev/null || true; rm -f /tmp/vllm.pid" 2>/dev/null || true
  fi
  close_tunnel
  rm -f "$ENDPOINT_ENV"
  "$PYTHON_BIN" "$ROOT_DIR/scripts/adopt_session.py" --name "$SESSION_NAME" --unbind 2>/dev/null || true
  echo "Local tunnel closed (Colab GPU runtime left connected)."
}

cmd_stop() {
  echo "Closing local SSH tunnel..."
  close_tunnel
  rm -f "$ENDPOINT_ENV"
  echo "Stopping Colab session '$SESSION_NAME'..."
  if [[ -n "$INSTANCE_NAME" ]]; then
    "$COLAB_BIN" stop -s "$SESSION_NAME" || true
  else
    "$COLAB_BIN" stop --all || true
  fi
  echo "Stopped."
}

cmd_deploy() {
  local build_cuda="${1:-1}"
  ensure_session
  open_tunnel 2>/dev/null || true

  local bundle="${INSTANCE_DIR:-$RUN_DIR}/custom_infer_bundle_$$.tar.gz"
  local remote_bundle="/tmp/custom_infer_bundle_${SESSION_NAME}.tar.gz"
  echo "Packaging workspace into $bundle..."
  COPYFILE_DISABLE=1 tar -czf "$bundle" \
    --exclude='.venv' \
    --exclude='.run' \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='build' \
    --exclude='dist' \
    --exclude='*.egg-info' \
    --exclude='*.so' \
    -C "$ROOT_DIR" \
    pyproject.toml setup.py README.md src remote tests

  if tunnel_active; then
    echo "Streaming bundle over SSH tunnel to Colab:${remote_bundle}..."
    ssh -S "$CONTROL_SOCKET" root@colab "cat > '${remote_bundle}'" < "$bundle"
  else
    echo "Uploading bundle via colab upload..."
    "$COLAB_BIN" upload -s "$SESSION_NAME" "$bundle" "tmp/custom_infer_bundle_${SESSION_NAME}.tar.gz"
  fi
  rm -f "$bundle"

  echo "Running remote bootstrap (CUSTOM_INFER_BUILD_CUDA=${build_cuda})..."
  remote_exec "mkdir -p '$REMOTE_DIR' && tar -xzf '${remote_bundle}' -C '$REMOTE_DIR' && chmod +x '$REMOTE_DIR/remote/bootstrap_remote.sh' '$REMOTE_DIR/remote/start_vllm.sh' && TARBALL='${remote_bundle}' CUSTOM_INFER_BUILD_CUDA='$build_cuda' REMOTE_DIR='$REMOTE_DIR' bash '$REMOTE_DIR/remote/bootstrap_remote.sh'"
}

cmd_restart() {
  local mode="${1:-$SERVE_MODE}"
  local wait_ready="${2:-1}"
  adopt_active_session || true
  open_tunnel 2>/dev/null || true

  local env_prefix="FORCE_RESTART=1 SERVE_MODE='$mode' PROFILE='$PROFILE' MODEL_ID='$MODEL_ID' EXPLICIT_MODEL='${EXPLICIT_MODEL:-0}' PORT='$REMOTE_PORT' MAX_MODEL_LEN='$MAX_MODEL_LEN' REMOTE_DIR='$REMOTE_DIR'"
  for opt in ENABLE_MTP MTP_NUM_SPEC_TOKENS MAMBA_SSM_CACHE_DTYPE LANGUAGE_MODEL_ONLY GPU_MEM_UTIL; do
    if [[ -n "${!opt:-}" ]]; then
      env_prefix="$env_prefix ${opt}='${!opt}'"
    fi
  done
  if [[ -n "${HF_TOKEN:-}" ]]; then
    env_prefix="$env_prefix HF_TOKEN='$HF_TOKEN'"
  fi
  if [[ -n "${CUSTOM_INFER_IMPL:-}" ]]; then
    env_prefix="$env_prefix CUSTOM_INFER_IMPL='$CUSTOM_INFER_IMPL'"
  fi
  for flag in CUSTOM_INFER_GDN CUSTOM_INFER_RMSNORM_GATED CUSTOM_INFER_MOE_COMBINE CUSTOM_INFER_W4A16_GEMV; do
    if [[ -n "${!flag:-}" ]]; then
      env_prefix="$env_prefix ${flag}='${!flag}'"
    fi
  done

  echo "Restarting remote vLLM in SERVE_MODE=${mode} (PROFILE=${PROFILE})..."
  if open_tunnel 2>/dev/null; then
    write_endpoint_env "http://127.0.0.1:${LOCAL_PORT}/v1" "EMPTY" "ssh"
    ssh -S "$CONTROL_SOCKET" root@colab "chmod +x '$REMOTE_DIR/remote/start_vllm.sh' && $env_prefix bash '$REMOTE_DIR/remote/start_vllm.sh'"
  else
    echo "Runtime does not expose /colab/ssh (Web-UI runtime); using Jupyter kernel + authenticated Cloudflare tunnel..."
    local api_key=""
    if [[ -f "$ENDPOINT_ENV" ]]; then
      api_key="$(grep '^QWEN_API_KEY=' "$ENDPOINT_ENV" | cut -d= -f2- || true)"
    fi
    if [[ -z "$api_key" || "$api_key" == "EMPTY" ]]; then
      api_key="$("$PYTHON_BIN" -c 'import secrets; print("qwen-" + secrets.token_hex(16))')"
    fi
    kernel_bash "chmod +x '$REMOTE_DIR/remote/start_vllm.sh' && $env_prefix START_CLOUDFLARED=1 API_KEY='$api_key' bash '$REMOTE_DIR/remote/start_vllm.sh'"
    local cf_url
    cf_url="$(kernel_bash "cat /tmp/cloudflared.url 2>/dev/null || true" | grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' | tail -n 1 || true)"
    if [[ -z "$cf_url" ]]; then
      echo "Error: Failed to retrieve cloudflared URL from /tmp/cloudflared.url" >&2
      exit 1
    fi
    write_endpoint_env "${cf_url}/v1" "$api_key" "cloudflared"
    echo "Authenticated endpoint configured in ${ENDPOINT_ENV}: ${cf_url}/v1"
  fi

  if [[ "$wait_ready" == "1" ]]; then
    cmd_wait
  fi
}

cmd_test_kernels() {
  remote_exec "cd '$REMOTE_DIR' && pytest -q tests/test_correctness.py"
}

cmd_bench_kernels() {
  remote_exec "cd '$REMOTE_DIR' && python3 tests/test_microbench.py"
}

cmd_bench_graph() {
  if tunnel_active; then
    ssh -S "$CONTROL_SOCKET" root@colab "cat > '$REMOTE_DIR/tests/bench_vs_vllm_graph.py'" < "$ROOT_DIR/tests/bench_vs_vllm_graph.py"
  else
    "$COLAB_BIN" upload -s "$SESSION_NAME" "$ROOT_DIR/tests/bench_vs_vllm_graph.py" content/custom-model-inferencing/tests/bench_vs_vllm_graph.py
  fi
  remote_exec "cd '$REMOTE_DIR' && python3 tests/bench_vs_vllm_graph.py"
}

cmd_usage() {
  "$COLAB_BIN" usage
}

case "${1:-}" in
  start)
    shift
    if [[ "${1:-}" == "--no-wait" ]]; then
      cmd_start 0
    else
      cmd_start 1
    fi
    ;;
  adopt)
    shift
    cmd_adopt "$@"
    ;;
  wait)
    cmd_wait
    ;;
  tunnel)
    adopt_active_session || true
    open_tunnel
    write_endpoint_env "http://127.0.0.1:${LOCAL_PORT}/v1" "EMPTY" "ssh"
    ;;
  tunnel-fg)
    adopt_active_session || true
    open_tunnel_fg
    ;;
  status)
    cmd_status
    ;;
  logs)
    shift || true
    cmd_logs "${1:-60}"
    ;;
  deploy)
    shift || true
    cmd_deploy "${1:-1}"
    ;;
  restart)
    shift || true
    cmd_restart "${1:-$SERVE_MODE}" "${2:-1}"
    ;;
  test-kernels)
    cmd_test_kernels
    ;;
  bench-kernels)
    cmd_bench_kernels
    ;;
  bench-graph)
    cmd_bench_graph
    ;;
  usage)
    cmd_usage
    ;;
  stop-local)
    shift || true
    cmd_stop_local "${1:-0}"
    ;;
  stop)
    cmd_stop
    ;;
  *)
    cat <<EOF
Usage: $0 [--instance <name>] <command>

Options:
  --instance <name>   Isolate SSH control socket & endpoint.env under .run/instances/<name>/

Commands:
  start [--no-wait]   Adopt an active Web-UI GPU (or create one), launch vLLM, open tunnel, and wait until ready
  adopt               Adopt any active Colab Web-UI GPU runtime into colab-cli
  wait                Wait until the configured vLLM endpoint responds
  tunnel              (Re)open SSH port forward to the running Colab session
  status              Show Colab sessions, transport/tunnel state, and vLLM health
  deploy [0|1]        Bundle & sync repo to Colab and compile CUDA kernels (default: 1)
  restart [mode]      Restart remote vLLM in mode: baseline | tuned | custom
  test-kernels        Run remote CUDA kernel numerical correctness tests on the GPU
  bench-kernels       Run remote CUDA kernel HBM2 roofline microbenchmarks on the GPU
  logs [N]            Show last N lines (default 60) of remote /tmp/vllm.log
  usage               Show Colab Compute Unit balance & burn rate
  stop                Close tunnel and terminate active Colab runtimes
EOF
    exit 1
    ;;
esac
