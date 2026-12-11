#!/usr/bin/env python3
"""MCP server for calling Qwen/Qwen3.5-35B-A3B hosted on a Google Colab GPU via vLLM."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

from custom_infer.hardware import find_repo_root

ROOT_DIR = find_repo_root()
CTL_SCRIPT = ROOT_DIR / "scripts" / "colab_ctl.sh"
COLAB_BIN = ROOT_DIR / ".venv" / "bin" / "colab"
ENDPOINT_ENV = ROOT_DIR / ".run" / "endpoint.env"

DEFAULT_MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen3.5-35B-A3B-FP8")
DEFAULT_TIMEOUT = float(os.environ.get("QWEN_TIMEOUT", "180"))


def _normalize_gateway_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    if clean and not clean.endswith("/v1"):
        clean = f"{clean}/v1"
    return clean


def _get_endpoint() -> tuple[str, str]:
    """Resolve (api_base, api_key) from env vars or .run/endpoint.env dynamically."""
    env_file_vals: dict[str, str] = {}
    if ENDPOINT_ENV.is_file():
        for raw in ENDPOINT_ENV.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env_file_vals[k.strip()] = v.strip()
    gateway_url = _normalize_gateway_url(os.environ.get("CUSTOM_INFER_GATEWAY_URL", ""))
    api_base = (
        os.environ.get("QWEN_API_BASE")
        or gateway_url
        or env_file_vals.get("QWEN_API_BASE")
        or "http://127.0.0.1:8000/v1"
    ).rstrip("/")
    api_key = (
        os.environ.get("QWEN_API_KEY")
        or env_file_vals.get("QWEN_API_KEY")
        or "EMPTY"
    )
    return api_base, api_key


mcp = MCPServer(
    name="qwen35-colab",
    instructions=(
        "Calls Qwen/Qwen3.5-35B-A3B running on a Google Colab GPU (A100/H100) via vLLM "
        "forwarded to localhost:8000. Use qwen_chat for inference, qwen_status to check "
        "server health, qwen_colab_usage for compute-unit balance, and qwen_stop_server "
        "when done to avoid burning Colab Compute Units."
    ),
)


def _auth_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


async def _run_cmd(args: list[str], timeout: float = 60.0) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        cwd=str(ROOT_DIR),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", f"Command timed out after {timeout:.0f}s: {' '.join(args)}"
    return (
        proc.returncode or 0,
        stdout_b.decode("utf-8", errors="replace").strip(),
        stderr_b.decode("utf-8", errors="replace").strip(),
    )


async def _resolve_model(
    client: httpx.AsyncClient, api_base: str, api_key: str, requested_model: str
) -> str:
    if requested_model.strip():
        return requested_model.strip()
    try:
        resp = await client.get(
            f"{api_base}/models", headers=_auth_headers(api_key), timeout=5.0
        )
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            if data and isinstance(data[0], dict) and data[0].get("id"):
                return str(data[0]["id"])
    except Exception:
        pass
    return DEFAULT_MODEL


@mcp.tool()
async def qwen_chat(
    prompt: str = "",
    system_prompt: str = "",
    messages: list[dict[str, str]] | None = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    enable_thinking: bool = True,
    include_reasoning: bool = False,
    model: str = "",
) -> str:
    """Run chat inference on the Colab-hosted Qwen/Qwen3.5-35B-A3B model."""
    chat_messages: list[dict[str, str]] = []
    if system_prompt.strip():
        chat_messages.append({"role": "system", "content": system_prompt.strip()})
    if messages:
        chat_messages.extend(messages)
    if prompt.strip():
        chat_messages.append({"role": "user", "content": prompt})

    if not chat_messages:
        return "Error: provide either `prompt` or `messages`."

    api_base, api_key = _get_endpoint()
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
            resolved_model = await _resolve_model(client, api_base, api_key, model)
            payload: dict[str, Any] = {
                "model": resolved_model,
                "messages": chat_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
            resp = await client.post(
                f"{api_base}/chat/completions",
                headers=_auth_headers(api_key),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        return (
            f"Could not connect to Qwen vLLM endpoint at {api_base}.\n"
            f"Make sure the Colab server and tunnel are running:\n"
            f"  {CTL_SCRIPT} start\n"
            f"Or call `qwen_reconnect_tunnel` if the Colab session is already up."
        )
    except httpx.HTTPStatusError as exc:
        body = exc.response.text[:1000]
        return f"vLLM returned HTTP {exc.response.status_code}: {body}"
    except Exception as exc:
        return f"Inference request failed: {exc}"

    elapsed = time.perf_counter() - t0
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
    usage = data.get("usage") or {}

    parts: list[str] = []
    if include_reasoning and reasoning:
        parts.append(f"<thinking>\n{reasoning}\n</thinking>")
    parts.append(content if content else "(empty response)")

    meta_items = [
        f"model={data.get('model', resolved_model)}",
        f"latency={elapsed:.2f}s",
    ]
    if usage:
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        if pt is not None and ct is not None:
            meta_items.append(f"tokens={pt}in/{ct}out")
            if elapsed > 0 and ct:
                meta_items.append(f"speed={ct / elapsed:.1f}tok/s")
    parts.append(f"\n---\n_{', '.join(meta_items)}_")
    return "\n\n".join(parts)


@mcp.tool()
async def qwen_status() -> str:
    """Check whether the local forwarded Qwen vLLM server and Colab tunnel are healthy."""
    api_base, api_key = _get_endpoint()
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                f"{api_base}/models", headers=_auth_headers(api_key)
            )
            resp.raise_for_status()
            data = resp.json()
            elapsed_ms = (time.perf_counter() - t0) * 1000
            models = [m.get("id", "unknown") for m in data.get("data", [])]
            return (
                f"ONLINE ({elapsed_ms:.0f} ms)\n"
                f"Endpoint: {api_base}\n"
                f"Loaded models: {', '.join(models) if models else 'none'}"
            )
    except Exception as exc:
        code, out, err = await _run_cmd([str(CTL_SCRIPT), "status"], timeout=20.0)
        details = out or err or str(exc)
        return f"OFFLINE ({api_base}): {exc}\n\n{details}"


@mcp.tool()
async def qwen_server_logs(lines: int = 50) -> str:
    """Fetch the last N lines of /tmp/vllm.log from the Colab runtime."""
    n = max(1, min(lines, 500))
    code, out, err = await _run_cmd([str(CTL_SCRIPT), "logs", str(n)], timeout=30.0)
    if code != 0 and not out:
        return f"Failed to fetch logs (exit {code}): {err}"
    return out or "(log file is empty)"


@mcp.tool()
async def qwen_reconnect_tunnel() -> str:
    """Reopen the local SSH port forward (localhost:8000 -> Colab:8000)."""
    code, out, err = await _run_cmd([str(CTL_SCRIPT), "tunnel"], timeout=45.0)
    combined = "\n".join(x for x in (out, err) if x)
    return (
        f"Exit {code}:\n{combined}" if code != 0 else (combined or "Tunnel reconnected.")
    )


@mcp.tool()
async def qwen_colab_usage() -> str:
    """Check Google Colab Compute Unit balance and current burn rate."""
    code, out, err = await _run_cmd([str(COLAB_BIN), "usage"], timeout=30.0)
    combined = "\n".join(x for x in (out, err) if x)
    return combined or f"Exited with status {code}"


@mcp.tool()
async def qwen_stop_server() -> str:
    """Close the local SSH tunnel and stop the Colab runtime to stop burning Compute Units."""
    code, out, err = await _run_cmd([str(CTL_SCRIPT), "stop"], timeout=45.0)
    combined = "\n".join(x for x in (out, err) if x)
    return combined or f"Exited with status {code}"


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
