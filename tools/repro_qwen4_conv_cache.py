# SPDX-License-Identifier: Apache-2.0
"""Reproduce Qwen4 conversation-cache misses on a dedicated test server."""
from __future__ import annotations

import argparse
import json
import os
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="test server URL, with or without /v1")
    parser.add_argument("--key-env", help="name of the environment variable holding the API key")
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.query or url.fragment:
        parser.error("--base-url must be an HTTP(S) URL without credentials, query or fragment")
    key = os.environ.get(args.key_env) if args.key_env else None
    if args.key_env and not key:
        parser.error("the API key environment variable is missing or empty")
    base = args.base_url.rstrip("/").removesuffix("/v1")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key

    def request(path, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        with urlopen(Request(base + path, data=data, headers=headers), timeout=300) as response:
            return json.load(response)

    def chat(label, messages, **options):
        response = request("/v1/chat/completions", dict(
            model=model, messages=messages, temperature=0, stream=False, **options,
        ))
        usage = response["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        print(f"{label}: prompt_tokens={usage['prompt_tokens']} cached_tokens={cached}")
        return response["choices"][0]["message"]

    try:
        health = request("/health")
        cache = health.get("conv_cache")
        if cache is None:
            raise SystemExit("Enable --conv-cache-mib on a dedicated Qwen4 server first.")
        model = health["model"]
        before = cache["restores"]
        print(f"conv_cache.restores before: {before}")
        history = [
            {"role": "system", "content": "Reference material (ignore when asked to call a tool):\n" +
             "".join(f"Record {i}: amber birch cobalt delta elm fir.\n" for i in range(256))},
            {"role": "user", "content": "Call get_status once with topic 'cache'. Then wait for its result."},
        ]
        tools = [{"type": "function", "function": {
            "name": "get_status", "description": "Look up the status of a topic.",
            "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
        }}]
        assistant = chat("agent turn 1", history, tools=tools, tool_choice="required", max_tokens=512,
                         enable_thinking=True, thinking_budget=256, parallel_tool_calls=False)
        calls = assistant.get("tool_calls") or []
        reasoning = assistant.get("reasoning_content")
        if len(calls) != 1 or not reasoning:
            raise SystemExit("Agent turn 1 must return reasoning_content and exactly one tool call.")
        chat("interleaved client", [{"role": "user", "content": "Reply with the word pong."}],
             max_tokens=16, enable_thinking=False)
        # Deliberately reformat leading whitespace so the replay is not accidentally token-exact.
        assistant["reasoning_content"] = (" " if reasoning.startswith("\n") else "\n") + reasoning.lstrip()
        history += [assistant, {"role": "tool", "tool_call_id": calls[0]["id"], "content": '{"status":"ready"}'}]
        chat("agent turn 2", history, tools=tools, max_tokens=128, enable_thinking=True,
             thinking_budget=256, parallel_tool_calls=False)
        after = request("/health")["conv_cache"]["restores"]
        print(f"conv_cache.restores after: {after} (delta: {after - before:+d})")
    except HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code} from test server") from None
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        raise SystemExit("Could not complete the reproduction: connection failure or unexpected response.") from None


if __name__ == "__main__":
    main()
