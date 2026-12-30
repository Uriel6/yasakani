"""Compare large prefill blocks (YSKN_Q4_PF_BLOCK) with today's chunk order, in separate processes.

Each case runs on a reset engine: text reads, a rewind to a checkpoint, a state save and restore, or a prompt with
synthetic image embeddings (no vision model is loaded) followed by text.  The logits SHA-256 after every read and
the greedy tokens after the last one must be identical.  The run also fails unless every read of 512 text tokens or
more printed, under YSKN_Q4_PROF_PREFILL, exactly its expected blocks, sub-chunks and staging copies, so a run whose
block path was never used cannot pass.  The child writes its result to a file, because the engine prints to stdout.

GPU required: run it only when the GPU is free.  YSKN_Q4_HOST_EXPERT_LAYERS (required, not 0) and
YSKN_Q4_EXPERT_CACHE_SLOTS (optional) are inherited from the caller.
"""
import argparse
import ctypes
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
IMAGE_TOKEN = 248056  # kVisImageTokenId (src/qwen4/q4_vision.hpp)
# Image steps and their grids: 3 tokens with a rope delta of 0, and 4 tokens with a rope delta of -2.
IMAGES = {"image": (1, 6, 2), "image_offset": (1, 4, 4)}
IMAGE_SEED = 20261230
# A step that is a number reads that many new text tokens with one prefill.  "truncate:P" rewinds to P tokens,
# "save_restore" saves the state, resets and restores it, an IMAGES name reads a short prompt with image embeddings.
# [4700, 3000] and [1500, 1100] append; the latter crosses position 2051, where sparse selection starts, inside a
# block that does not begin at a multiple of 512.  Position 1024 of a 1100-token read is a block's end and a
# checkpoint, so the rewind replays nothing.
CASES = [[1024], [1100], [1000, 1100], [2048], [4096], [4097], [4700], [9000], [4700, 3000], [1500, 1100],
         [1100, "truncate:1024", 1100], [1500, "save_restore", 1100], ["image", 1100],
         ["image_offset", 1100]]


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


def prefill_sizes(cases):
    """Token counts of the reads that print a breakdown, in order: text prefills of SUB tokens or more."""
    return [step for case in cases for step in case if isinstance(step, int) and step >= SUB]


def prefill_reports(stderr):
    """(N, blocks, sub-chunks, staging copies) of each prefill breakdown, in print order."""
    parts = re.split(r"=== PREFILL BREAKDOWN \(N=(\d+)", stderr or "")
    reports = []
    for n, body in zip(parts[1::2], parts[2::2]):
        blocks = re.search(r"prefill blocks: (\d+) \((\d+) sub-chunks\)", body)
        copies = re.search(r"staging copies: .*\((\d+) copies\)", body)
        reports.append((int(n), int(blocks[1]) if blocks else 0, int(blocks[2]) if blocks else 0,
                        int(copies[1]) if copies else 0))
    return reports


def compare(off, on, off_stderr, on_stderr, block, host_layers, cases=CASES):
    """Return the list of problems; empty means the block path ran and its output is identical."""
    problems = []
    sizes = prefill_sizes(cases)
    for name, stderr, size in (("off", off_stderr, None), ("block", on_stderr, block)):
        reports = prefill_reports(stderr)
        if [report[0] for report in reports] != sizes:
            problems.append(f"{name} run: prefill breakdowns for N={[r[0] for r in reports]}, expected {sizes}")
            continue
        for i, (n, *got) in enumerate(reports):
            blocks, subs = expected_blocks(n, size) if size else (0, 0)
            # The profile counts marks: one per host layer and block, covering both matrices.
            want = [blocks, subs, blocks * host_layers]
            if got != want:
                problems.append(f"{name} run, prefill {i} (N={n}): (blocks, sub-chunks, staging copies) "
                                f"{tuple(got)}, expected {tuple(want)}")
    if len(off) != len(cases) or len(on) != len(cases):
        problems.append("missing cases")
    for case, a, b in zip(cases, off, on):
        reads = sum(isinstance(step, int) or step in IMAGES for step in case)
        for name, row in (("off", a), ("block", b)):
            if (row["case"], len(row["logits_sha256"]), len(row["greedy_tokens"])) != (case, reads, N_GREEDY):
                problems.append(f"case {case}: the {name} run has a wrong label or missing results")
        for key in ("logits_sha256", "greedy_tokens"):
            if a[key] != b[key]:
                problems.append(f"case {case}: {key} differs")
    return problems


def image_embeddings(count):
    """Seeded synthetic embeddings of the image tokens, as BF16 bit patterns [count, 2048]."""
    import numpy as np

    values = 0.02 * np.random.default_rng(IMAGE_SEED).standard_normal((count, 2048))
    return (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def logits_sha(engine):
    import numpy as np

    logits = np.asarray(engine.get_logits(), dtype=np.float32).copy()
    if not logits.size or not np.isfinite(logits).all():
        raise ValueError("missing or nonfinite logits")
    return hashlib.sha256(logits.tobytes()).hexdigest()


def run_faults(engine, tokens):
    """Two blocks fail half done (YSKN_Q4_PF_BLOCK_FAULT=2). The library must refuse the state each time, then
    recover through reset and through a restore. It calls the C functions, because the Python layer resets by itself.
    Returns the rows of cases [1000, 1100] and [1100], to compare with the off run."""
    def call(name, *args):
        return int(engine._f[name](engine._handle, *args))

    def fail(ids):
        array, out = (ctypes.c_int32 * len(ids))(*ids), ctypes.c_int32(0)
        for what in ("the injected fault was not reported", "a half-done state was accepted"):
            if call("yskn_q4_prefill", array, len(ids), ctypes.byref(out)) == 0:
                raise ValueError(what)
            if call("yskn_q4_position") >= 0:
                raise ValueError("a half-done block still reports a position")

    engine.reset()
    fail(tokens[:1100])
    engine.reset()
    if engine.position() != 0:
        raise ValueError("reset did not recover the engine")
    first, second = ([tokens[i % len(tokens)] for i in part] for part in (range(1000), range(1000, 2100)))
    tok = engine.prefill(first)
    shas = [logits_sha(engine)]
    buf = engine.host_buffer(engine.state_bytes())
    try:
        size = engine.save_state(buf)
        fail(second)
        engine.restore_state(buf, size, list(first), tok)
    finally:
        buf.free()
    if engine.position() != 1000 or logits_sha(engine) != shas[0]:
        raise ValueError("restore did not recover the engine")
    greedy = [int(engine.prefill(second))]
    shas.append(logits_sha(engine))
    for _ in range(N_GREEDY - 1):
        greedy.append(int(engine.step(greedy[-1], use_graph=False)))
    return [{"case": [1000, 1100], "logits_sha256": shas, "greedy_tokens": greedy}, run_case(engine, [1100], tokens)]


def compare_faults(off, rows):
    """After a failure and its recovery, the output must be that of the off run."""
    wanted = {str(row["case"]): row for row in off}
    if [row["case"] for row in rows] != [[1000, 1100], [1100]]:
        return ["fault run: missing cases"]
    return [f"fault run, case {row['case']}: {key} differs" for row in rows
            for key in ("logits_sha256", "greedy_tokens") if row[key] != wanted[str(row["case"])][key]]


def run_case(engine, case, tokens):
    """Run the steps of one case on a reset engine; the output to compare between the two runs."""
    engine.reset()
    history, shas, times, tok, source = [], [], [], None, 0

    def take(n):  # new text every time, also after a rewind
        nonlocal source
        source += n
        return [tokens[i % len(tokens)] for i in range(source - n, source)]

    for step in case:
        if step == "save_restore":
            buf = engine.host_buffer(engine.state_bytes())
            try:
                size = engine.save_state(buf)
                engine.reset()
                engine.restore_state(buf, size, list(history), tok)
            finally:
                buf.free()
            if engine.position() != len(history) or logits_sha(engine) != shas[-1]:
                raise ValueError(f"restore did not bring the state back in case {case}")
            continue
        if isinstance(step, str) and step.startswith("truncate:"):
            pos = int(step.partition(":")[2])
            if not engine.truncate(pos) or engine.position() != pos:
                raise ValueError(f"truncate to {pos} was not applied in case {case}")
            del history[pos:]
            continue
        start = time.perf_counter_ns()
        if step in IMAGES:
            grid = IMAGES[step]
            count = grid[0] * grid[1] * grid[2] // 4
            text = take(32)
            part = text[:16] + [IMAGE_TOKEN] * count + text[16:]
            tok = engine.prefill_multimodal(part, image_embeddings(count), [grid])
        else:
            part = take(step)
            tok = engine.prefill(part)
        times.append(round((time.perf_counter_ns() - start) / 1e6, 3))
        history += part
        shas.append(logits_sha(engine))
    greedy = [int(tok)]
    for _ in range(N_GREEDY - 1):
        greedy.append(int(engine.step(greedy[-1], use_graph=False)))
    return {"case": case, "prefill_ms": times, "logits_sha256": shas, "greedy_tokens": greedy}


def child(args, tokens):
    from yasakani.qwen4_native import Qwen4Engine

    with Qwen4Engine(args.weights, args.ple, dll=str(args.library.resolve()), ple_mode="mmap",
                     max_ctx=args.max_ctx, use_graph=False) as engine:
        rows = run_faults(engine, tokens) if args.fault else [run_case(engine, case, tokens) for case in CASES]
    Path(args.result).write_text(json.dumps(rows), encoding="utf-8")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fault", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    parser.add_argument("--block", type=int, choices=(1024, 2048, 4096), default=4096)
    parser.add_argument("--max-ctx", type=int, default=16384)
    parser.add_argument("library", type=Path)
    parser.add_argument("weights")
    parser.add_argument("ple")
    args = parser.parse_args(argv)
    if args.child:
        return child(args, json.loads(Path(__file__).with_name("tokens.json").read_bytes()))
    value = os.environ.get("YSKN_Q4_HOST_EXPERT_LAYERS", "")
    host_layers = int(value) if value.isdigit() else 0
    if not host_layers:
        print(json.dumps({"ok": False, "problems": [
            "YSKN_Q4_HOST_EXPERT_LAYERS is unset or 0: blocks need host-resident expert layers"]}))
        return 1
    rows, logs = {}, {}
    with tempfile.TemporaryDirectory(prefix="q4pf_block_") as tmp:
        for name in ("off", "block", "fault"):
            env = dict(os.environ, YSKN_Q4_PROF_PREFILL="1")
            env.pop("YSKN_Q4_PF_STAGE_HOST", None)
            env.pop("YSKN_Q4_PF_BLOCK", None)
            env.pop("YSKN_Q4_PF_BLOCK_FAULT", None)
            if name == "fault":
                env["YSKN_Q4_PF_BLOCK_FAULT"] = "2"
            if name != "off":
                env["YSKN_Q4_PF_BLOCK"] = str(args.block)
            result = Path(tmp) / f"{name}.json"
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", *(["--fault"] if name == "fault" else []),
                                   "--result", str(result),
                                   "--max-ctx", str(args.max_ctx), str(args.library), args.weights, args.ple],
                                  env=env, capture_output=True, text=True)
            print(proc.stdout + proc.stderr, file=sys.stderr, flush=True)
            if proc.returncode != 0:
                print(json.dumps({"ok": False, "problems": [f"{name} run failed with exit {proc.returncode}"]}))
                return 1
            rows[name], logs[name] = json.loads(result.read_text(encoding="utf-8")), proc.stderr
    problems = compare(rows["off"], rows["block"], logs["off"], logs["block"], args.block, host_layers)
    problems += compare_faults(rows["off"], rows["fault"])
    print(json.dumps({"ok": not problems, "problems": problems, "block": args.block, "runs": rows}, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
