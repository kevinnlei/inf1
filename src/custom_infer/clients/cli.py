#!/usr/bin/env python3
"""Simple OpenAI-compatible CLI client for the Colab-hosted Qwen3.5-35B-A3B API."""

from __future__ import annotations

import argparse
import os
import sys
import time

from openai import OpenAI

from custom_infer.hardware import find_repo_root


def _load_endpoint_env() -> dict[str, str]:
    env_path = find_repo_root() / ".run" / "endpoint.env"
    vals: dict[str, str] = {}
    if env_path.is_file():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip()
    return vals


def main() -> None:
    ep_env = _load_endpoint_env()
    default_base = (
        os.environ.get("QWEN_API_BASE")
        or ep_env.get("QWEN_API_BASE")
        or "http://127.0.0.1:8000/v1"
    )
    default_key = (
        os.environ.get("QWEN_API_KEY") or ep_env.get("QWEN_API_KEY") or "EMPTY"
    )

    parser = argparse.ArgumentParser(
        description="Query Colab-hosted Qwen3.5-35B-A3B via vLLM."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default="Explain Mixture-of-Experts in 3 concise bullets.",
    )
    parser.add_argument("--system", default="", help="Optional system prompt.")
    parser.add_argument("--model", default=os.environ.get("QWEN_MODEL", ""))
    parser.add_argument("--base-url", default=default_base)
    parser.add_argument("--api-key", default=default_key)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--no-thinking", action="store_true", help="Disable Qwen3.5 thinking mode."
    )
    parser.add_argument(
        "--show-thinking", action="store_true", help="Print model reasoning trace."
    )
    parser.add_argument("--stream", action="store_true", help="Stream output tokens.")
    args = parser.parse_args()

    client = OpenAI(
        api_key=args.api_key,
        base_url=args.base_url,
    )
    model_id = args.model or client.models.list().data[0].id

    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})

    extra_body = {"chat_template_kwargs": {"enable_thinking": not args.no_thinking}}
    t0 = time.perf_counter()

    if args.stream:
        stream = client.chat.completions.create(
            model=model_id,
            messages=messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            extra_body=extra_body,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning", None) or getattr(
                delta, "reasoning_content", None
            )
            if args.show_thinking and reasoning:
                sys.stdout.write(reasoning)
                sys.stdout.flush()
            if delta.content:
                sys.stdout.write(delta.content)
                sys.stdout.flush()
        print(f"\n\n[elapsed: {time.perf_counter() - t0:.2f}s]")
        return

    resp = client.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        extra_body=extra_body,
    )
    elapsed = time.perf_counter() - t0
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning", None) or getattr(
        msg, "reasoning_content", None
    )

    if args.show_thinking and reasoning:
        print("=== Thinking ===")
        print(reasoning.strip())
        print("\n=== Answer ===")
    print((msg.content or "").strip())

    if resp.usage:
        ct = resp.usage.completion_tokens
        pt = resp.usage.prompt_tokens
        tps = (ct / elapsed) if elapsed > 0 else 0.0
        print(
            f"\n[model={resp.model} | tokens={pt}in/{ct}out | {elapsed:.2f}s | {tps:.1f} tok/s]"
        )


if __name__ == "__main__":
    main()
