"""Compare Stage A prefill staging (YSKN_Q4_PF_STAGE_HOST) off and on in separate processes.

The variable is read once per process, so the two runs are separate subprocesses of this script
(--child). The child returns its result through a temporary result file -- a channel the engine cannot
write to: the engine prints "[EngineQwen4] ..." load lines to stdout with printf and the prefill
breakdown to stderr, and C stdio is buffered separately from Python's stdout, so the result must not
travel on stdout (mixing the two would break JSON parsing). The parent shows the child's stdout (engine
load lines) and stderr (prefill breakdown, S5) per run. The parent compares the logits SHA-256 after
prefill and the greedy tokens that follow (S4): Stage A output must be bit-identical with the variable
on and off. The parent also fails, not passes, if the "on" run did not stage anything: it requires the
"staging copies" line or the pf.stage_copy category in the "on" run's breakdown, otherwise a run with
no host layers would report PASS without testing anything. Run it with and without
YSKN_Q4_EXPERT_CACHE_SLOTS to cover S4 with and without the expert cache.

GPU required: this script opens a CUDA context. Run it only when the GPU is free (production stopped).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

N_GREEDY = 8  # greedy tokens compared after the prompt: the prefill prediction plus N_GREEDY-1 steps


def child(library, weights, ple, tokens, n, max_ctx, result_path):
    """Run the engine once and write the result JSON to result_path (never to stdout)."""
    from yasakani.qwen4_native import Qwen4Engine

    with Qwen4Engine(weights, ple, dll=str(Path(library).resolve()), ple_mode="mmap",
                     max_ctx=max_ctx, use_graph=False) as engine:
        engine.reset()
        start = time.perf_counter_ns()
        prediction = engine.prefill(tokens[:n])
        elapsed = (time.perf_counter_ns() - start) / 1e6
        logits = engine.get_logits().copy()
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        sha = hashlib.sha256(np.asarray(logits, dtype=np.float32).tobytes()).hexdigest()
        greedy = [prediction]
        tok = prediction
        for _ in range(N_GREEDY - 1):
            tok = engine.step(tok, use_graph=False)
            greedy.append(tok)
        result = {"prefill_ms": round(elapsed, 3), "logits_sha256": sha, "greedy_tokens": greedy}
        with open(result_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result))
    return 0


def _default_spawn(argv, env):
    return subprocess.run(argv, env=env, capture_output=True, text=True)


def run_pair(library, weights, ple, tokens, n, max_ctx, *, spawn=None, script_path=None,
             result_paths=None, out=None):
    """Parent handling: run the off/on pair, collect results, compare, and check staging.

    spawn(argv, env) returns an object with .stdout, .stderr and .returncode (default subprocess.run).
    script_path: the script to spawn as the child (default this file). result_paths: optional list of
    two result-file paths, one per run; created in a temp dir when None. out: optional callable that
    emits a report line (default print to stdout). Returns (ok, lines).
    """
    spawn = spawn or _default_spawn
    script_path = script_path or str(Path(__file__).resolve())
    emit = out if out is not None else (lambda line: print(line, flush=True))
    lines = []
    if result_paths is None:
        result_paths = []
        for _ in (0, 1):
            fd, path = tempfile.mkstemp(prefix="q4pf_stage_", suffix=".json")
            os.close(fd)
            result_paths.append(path)
    results = {}
    for stage_on in (False, True):
        idx = 0 if not stage_on else 1
        result_path = result_paths[idx]
        env = os.environ.copy()
        env["YSKN_Q4_PROF_PREFILL"] = "1"
        if stage_on:
            env["YSKN_Q4_PF_STAGE_HOST"] = "1"
        else:
            env.pop("YSKN_Q4_PF_STAGE_HOST", None)
        argv = [sys.executable, script_path, "--child", "--n", str(n), "--max-ctx", str(max_ctx),
                "--result", result_path, str(Path(library).resolve()), weights, ple]
        proc = spawn(argv, env)
        label = "1" if stage_on else "unset"
        head = f"--- YSKN_Q4_PF_STAGE_HOST={label} (engine stdout + prefill breakdown, S5) ---"
        emit(head)
        lines.append(head)
        # Show the child's stdout (engine load lines) and stderr (prefill breakdown). They are kept
        # apart: stdout carries the engine's printf lines, stderr the breakdown and staging evidence.
        stdout = (proc.stdout or "").rstrip("\n")
        stderr = (proc.stderr or "").rstrip("\n")
        if stdout:
            emit(stdout)
            lines.append(stdout)
        if stderr:
            emit(stderr)
            lines.append(stderr)
        if proc.returncode != 0:
            emit(f"child failed (exit {proc.returncode})")
            lines.append(f"child failed (exit {proc.returncode})")
            return False, lines
        # The result travels through the file channel the engine cannot write to.
        try:
            with open(result_path, "r", encoding="utf-8") as fh:
                results[stage_on] = json.loads(fh.read())
        except (OSError, ValueError) as error:
            emit(f"result file unreadable for the {'on' if stage_on else 'off'} run: {error}")
            lines.append(f"result file unreadable for the {'on' if stage_on else 'off'} run: {error}")
            return False, lines
        # The "on" run must have staged something; a run with no host layers stages nothing and would
        # otherwise report PASS without testing anything (S4 needs the staging path to be exercised).
        if stage_on:
            breakdown = proc.stderr or ""
            if "staging copies" not in breakdown and "pf.stage_copy" not in breakdown:
                emit("on run did not stage anything: no 'staging copies' line and no pf.stage_copy category")
                lines.append("on run did not stage anything: no 'staging copies' line and no pf.stage_copy category")
                return False, lines
    off, on = results[False], results[True]
    identical = off["logits_sha256"] == on["logits_sha256"] and off["greedy_tokens"] == on["greedy_tokens"]
    for line in (
        f"logits_sha256 off: {off['logits_sha256']}",
        f"logits_sha256 on : {on['logits_sha256']}",
        f"greedy tokens off: {off['greedy_tokens']}",
        f"greedy tokens on : {on['greedy_tokens']}",
        f"prefill ms off/on: {off['prefill_ms']} / {on['prefill_ms']}",
        f"S4 bit-identical: {'PASS' if identical else 'FAIL'}",
    ):
        emit(line)
        lines.append(line)
    return identical, lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--n", type=int, default=1600, help="prefill length (default 1600)")
    parser.add_argument("--max-ctx", type=int, default=4096, help="engine max_ctx (default 4096)")
    parser.add_argument("--result", help=argparse.SUPPRESS)
    parser.add_argument("library", type=Path)
    parser.add_argument("weights")
    parser.add_argument("ple")
    args = parser.parse_args(argv)
    data = Path(__file__).with_name("tokens.json").read_bytes()
    tokens = json.loads(data)
    if args.child:
        if not args.result:
            print("child mode requires --result <path>", file=sys.stderr)
            return 2
        return child(args.library, args.weights, args.ple, tokens, args.n, args.max_ctx, args.result)

    # Validate the lengths before spawning so an impossible configuration fails with a clear message.
    if not isinstance(tokens, list) or not tokens:
        print("tokens.json did not parse to a non-empty list of token IDs", file=sys.stderr)
        return 2
    if args.max_ctx < 1:
        print("--max-ctx must be at least 1", file=sys.stderr)
        return 2
    if args.n > len(tokens):
        print(f"--n {args.n} exceeds the {len(tokens)} tokens in tokens.json", file=sys.stderr)
        return 2
    if args.n + N_GREEDY > args.max_ctx:
        print(f"--n {args.n} + {N_GREEDY} greedy tokens exceeds --max-ctx {args.max_ctx}", file=sys.stderr)
        return 2

    print("library", hashlib.sha256(Path(args.library).read_bytes()).hexdigest(),
          "tokens", hashlib.sha256(data).hexdigest(), flush=True)
    ok, _ = run_pair(args.library, args.weights, args.ple, tokens, args.n, args.max_ctx)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())