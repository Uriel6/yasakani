#!/usr/bin/env python3
"""Measure live Qwen4 prompt reuse after long and short decodes on an idle server."""
import argparse
import json
import os
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="OpenAI API root, including /v1")
    parser.add_argument("--key-env", help="Name of the environment variable holding the API key")
    parser.add_argument("--diverge-chars", type=int, default=1200,
                        help="non-negative number of characters dropped from the end of the re-sent reply, so "
                             "turn 2 diverges behind the rolling checkpoint, as an agent client's re-rendered "
                             "tool call does (default: 1200; 0 = exact re-send)")
    args = parser.parse_args()
    if args.diverge_chars < 0:
        parser.error("--diverge-chars must be non-negative")
    headers = {"Content-Type": "application/json"}
    if args.key_env:
        key = os.environ.get(args.key_env)
        if not key:
            parser.error("the environment variable named by --key-env is empty or unset")
        headers["Authorization"] = f"Bearer {key}"

    def complete(messages, max_tokens, *, force_length=False):
        body = json.dumps({
            "messages": messages,
            "stream": False,
            "temperature": 0,
            "max_tokens": max_tokens,
            "ignore_eos": force_length,
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        }).encode("utf-8")
        req = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions", body, headers)
        try:
            with urllib.request.urlopen(req, timeout=900) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise SystemExit(f"chat completion failed (HTTP {exc.code})") from None
        except (OSError, ValueError):
            raise SystemExit("chat completion failed (connection or invalid response)") from None

    for label, limit in (("long", 7200), ("short", 500)):
        # Distinct prefixes keep the control from inheriting the long run's cache.
        rows = "\n".join(f"Row {n}: audit alpha beta gamma delta epsilon" for n in range(208))
        messages = [{"role": "user", "content": (
            f"{label} audit: reason through this ledger row by row. For every row, examine "
            f"each field, check the ordering and explain how it compares to the previous row.\n{rows}"
        )}]
        start = time.perf_counter()
        first = complete(messages, limit, force_length=True)
        first_seconds = time.perf_counter() - start
        reply = first["choices"][0]["message"]
        messages.extend([
            {"role": "assistant", "reasoning_content": reply.get("reasoning_content") or "",
             "content": (reply.get("content") or "")[:-args.diverge_chars or None]},
            {"role": "user", "content": "Summarize the audit in one sentence."},
        ])
        generated = first["usage"]["completion_tokens"]
        print(f"{label} turn 1: prompt_tokens={first['usage']['prompt_tokens']} "
              f"completion_tokens={generated} reasoning_chars={len(reply.get('reasoning_content') or '')} "
              f"content_chars={len(reply.get('content') or '')} wall_seconds={first_seconds:.3f}", flush=True)
        start = time.perf_counter()
        usage = complete(messages, 64)["usage"]
        second_seconds = time.perf_counter() - start
        cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        print(f"{label} turn 2: prompt_tokens={usage['prompt_tokens']} "
              f"cached_tokens={'unknown' if cached_tokens is None else cached_tokens} "
              f"wall_seconds={second_seconds:.3f}", flush=True)
        if cached_tokens is None:
            print(f"{label.capitalize()} trial inconclusive: the server did not report cached_tokens.", flush=True)
        if label == "long" and generated < 7000:
            print("Long trial inconclusive: turn 1 produced fewer than 7000 tokens.", flush=True)


if __name__ == "__main__":
    main()
