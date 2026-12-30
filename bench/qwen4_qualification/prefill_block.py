"""Compare large prefill blocks (YSKN_Q4_PF_BLOCK) with today's chunk order, in separate processes.

Each case feeds one or more prompt parts to a reset engine and records the logits SHA-256 after every part
and the greedy tokens after the last one. All of them must be identical. The run also fails when the
number of blocks printed under YSKN_Q4_PROF_PREFILL is not the expected one, so a run whose block path was
never used cannot pass. The child writes its result to a file, because the engine prints to stdout.

GPU required: run it only when the GPU is free. Host expert layers and the expert cache come from the
usual environment variables.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

N_GREEDY = 8
SUB = 512
# The last two append a second prompt part; the final one crosses position 2051, where sparse selection starts,
# inside a block that does not begin at a multiple of 512.
CASES = [[1024], [1100], [2048], [4096], [4097], [4700], [9000], [4700, 3000], [1500, 1100]]


def expected_blocks(n, block):
    """(blocks, sub-chunks) of one prefill of n tokens: the last chunk is never in a block."""
    blocks = subs = 0
    while n > 0:
        k = min(block // SUB, (n - 1) // SUB)
        if k >= 2:
            blocks, subs, n = blocks + 1, subs + k, n - k * SUB
        else:
            n -= min(SUB, n)
    return blocks, subs


def count_blocks(stderr):
    found = re.findall(r"prefill blocks: (\d+) \((\d+) sub-chunks\)", stderr or "")
    return sum(int(b) for b, _ in found), sum(int(s) for _, s in found)


def compare(off, on, off_stderr, on_stderr, block, cases=CASES):
    """Return the list of problems; empty means the block path ran and its output is identical."""
    problems = []
    want = tuple(map(sum, zip(*(expected_blocks(n, block) for case in cases for n in case))))
    if count_blocks(off_stderr) != (0, 0):
        problems.append("the off run used blocks")
    if count_blocks(on_stderr) != want:
        problems.append(f"blocks used {count_blocks(on_stderr)}, expected {want}")
    if len(off) != len(cases) or len(on) != len(cases):
        problems.append("missing cases")
    for case, a, b in zip(cases, off, on):
        for key in ("logits_sha256", "greedy_tokens"):
            if a[key] != b[key]:
                problems.append(f"case {case}: {key} differs")
    return problems


def child(args, tokens):
    import numpy as np
    from yasakani.qwen4_native import Qwen4Engine

    rows = []
    with Qwen4Engine(args.weights, args.ple, dll=str(args.library.resolve()), ple_mode="mmap",
                     max_ctx=args.max_ctx, use_graph=False) as engine:
        for case in CASES:
            engine.reset()
            at, shas, times = 0, [], []
            for n in case:
                part = [tokens[i % len(tokens)] for i in range(at, at + n)]
                at += n
                start = time.perf_counter_ns()
                tok = engine.prefill(part)
                times.append(round((time.perf_counter_ns() - start) / 1e6, 3))
                logits = np.asarray(engine.get_logits(), dtype=np.float32).copy()
                if not np.isfinite(logits).all():
                    raise ValueError(f"nonfinite logits in case {case}")
                shas.append(hashlib.sha256(logits.tobytes()).hexdigest())
            greedy = [int(tok)]
            for _ in range(N_GREEDY - 1):
                greedy.append(int(engine.step(greedy[-1], use_graph=False)))
            rows.append({"case": case, "prefill_ms": times, "logits_sha256": shas, "greedy_tokens": greedy})
    Path(args.result).write_text(json.dumps(rows), encoding="utf-8")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    parser.add_argument("--block", type=int, choices=(1024, 2048, 4096), default=4096)
    parser.add_argument("--max-ctx", type=int, default=16384)
    parser.add_argument("library", type=Path)
    parser.add_argument("weights")
    parser.add_argument("ple")
    args = parser.parse_args(argv)
    if args.child:
        return child(args, json.loads(Path(__file__).with_name("tokens.json").read_bytes()))
    rows, logs = {}, {}
    with tempfile.TemporaryDirectory(prefix="q4pf_block_") as tmp:
        for name in ("off", "block"):
            env = dict(os.environ, YSKN_Q4_PROF_PREFILL="1")
            env.pop("YSKN_Q4_PF_STAGE_HOST", None)
            env.pop("YSKN_Q4_PF_BLOCK", None)
            if name == "block":
                env["YSKN_Q4_PF_BLOCK"] = str(args.block)
            result = Path(tmp) / f"{name}.json"
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", "--result", str(result),
                                   "--max-ctx", str(args.max_ctx), str(args.library), args.weights, args.ple],
                                  env=env, capture_output=True, text=True)
            print(proc.stdout + proc.stderr, file=sys.stderr, flush=True)
            if proc.returncode != 0:
                print(json.dumps({"ok": False, "problems": [f"{name} run failed with exit {proc.returncode}"]}))
                return 1
            rows[name], logs[name] = json.loads(result.read_text(encoding="utf-8")), proc.stderr
    problems = compare(rows["off"], rows["block"], logs["off"], logs["block"], args.block)
    print(json.dumps({"ok": not problems, "problems": problems, "block": args.block, "runs": rows}, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
