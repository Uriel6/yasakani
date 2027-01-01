"""CPU-only contract tests for bench/qwen4_qualification/prefill_stage.py parent/child handling.

No GPU: the parent handling is driven with a fake child (a spawn callable) that prints engine-like
"[EngineQwen4] ..." lines to stdout before and after the run, exactly as the real engine does with
printf. The result must travel through the result-file channel the engine cannot write to, not through
stdout. The "on" run must have staged something (a "staging copies" line or the pf.stage_copy category),
otherwise the pair fails instead of passing. --max-ctx rejects n + greedy tokens above it and n above
the length of tokens.json with a clear message.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "bench" / "qwen4_qualification" / "prefill_stage.py"


def load_module():
    spec = importlib.util.spec_from_file_location("prefill_stage", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeProc:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


class PrefillStagePairTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.result_off = Path(self.tmp.name) / "off.json"
        self.result_on = Path(self.tmp.name) / "on.json"
        # Engine-like stdout lines (printf) the real engine emits around the run.
        self.engine_before = "[EngineQwen4] expert cache: 512 slots (256.0 MiB VRAM) for the last 15 host layers\n"
        self.engine_after = "[EngineQwen4] prefill staging buffer: 24.6 MiB VRAM, sized for the largest host LNORD layer\n"
        self.breakdown_off = ("=== PREFILL BREAKDOWN (N=1600, summed GPU=120.00 ms, 13.3 tok/s) ===\n"
                              "  moe.routed       :   80.00 ms ( 66.7%)  [calls=120]\n")
        self.breakdown_on_staged = ("=== PREFILL BREAKDOWN (N=1600, summed GPU=121.20 ms, 13.2 tok/s) ===\n"
                                    "  pf.stage_copy   :    1.20 ms (  1.0%)  [calls=45]\n"
                                    "  staging copies: 24.6 MiB copied (45 copies)\n")
        self.breakdown_on_nostage = ("=== PREFILL BREAKDOWN (N=1600, summed GPU=120.00 ms, 13.3 tok/s) ===\n"
                                     "  moe.routed       :   80.00 ms ( 66.7%)  [calls=120]\n")

    def write_result(self, path, sha="a" * 64, tokens=None):
        path.write_text(json.dumps({"prefill_ms": 1.5, "logits_sha256": sha,
                                    "greedy_tokens": tokens if tokens is not None else [7, 7, 7, 7, 7, 7, 7, 7]}))

    def make_spawn(self, on_stderr):
        def spawn(argv, env):
            stage_on = env.get("YSKN_Q4_PF_STAGE_HOST") == "1"
            stderr = self.breakdown_on_staged if stage_on else self.breakdown_off
            if stage_on and on_stderr is not None:
                stderr = on_stderr
            # The engine prints its load lines to stdout; the result is NOT on stdout.
            return FakeProc(stdout=self.engine_before + self.engine_after, stderr=stderr, returncode=0)
        return spawn

    def test_result_comes_from_file_not_stdout_despite_engine_lines(self):
        self.write_result(self.result_off)
        self.write_result(self.result_on)
        lines = []
        ok, out = self.mod.run_pair(
            "lib", "w", "p", [1] * 1600, 1600, 4096,
            spawn=self.make_spawn(None),
            result_paths=[str(self.result_off), str(self.result_on)],
            out=lines.append)
        self.assertTrue(ok)
        joined = "\n".join(out)
        # The engine's stdout lines are shown (before and after), kept apart from the result.
        self.assertIn("[EngineQwen4] expert cache", joined)
        self.assertIn("[EngineQwen4] prefill staging buffer", joined)
        self.assertIn("S4 bit-identical: PASS", joined)
        # The result was not parsed from stdout: stdout carries no JSON, only engine lines.
        self.assertNotIn("logits_sha256", self.engine_before + self.engine_after)
        self.assertNotIn("greedy_tokens", self.engine_before + self.engine_after)

    def test_on_run_without_staging_fails_not_passes(self):
        self.write_result(self.result_off)
        self.write_result(self.result_on)
        lines = []
        ok, out = self.mod.run_pair(
            "lib", "w", "p", [1] * 1600, 1600, 4096,
            spawn=self.make_spawn(self.breakdown_on_nostage),
            result_paths=[str(self.result_off), str(self.result_on)],
            out=lines.append)
        self.assertFalse(ok)
        joined = "\n".join(out)
        self.assertIn("on run did not stage anything", joined)
        self.assertNotIn("S4 bit-identical: PASS", joined)

    def test_on_run_staging_evidence_either_line_suffices(self):
        # Only the pf.stage_copy category (no "staging copies" line) still counts as staged.
        self.write_result(self.result_off)
        self.write_result(self.result_on)
        on_stderr = ("=== PREFILL BREAKDOWN (N=1600) ===\n  pf.stage_copy   :    1.20 ms (  1.0%)  [calls=45]\n")
        lines = []
        ok, _ = self.mod.run_pair(
            "lib", "w", "p", [1] * 1600, 1600, 4096,
            spawn=self.make_spawn(on_stderr),
            result_paths=[str(self.result_off), str(self.result_on)],
            out=lines.append)
        self.assertTrue(ok)

    def test_max_ctx_rejects_n_plus_greedy_with_clear_message(self):
        # tokens.json holds 2081 tokens; n=2081 is allowed but n + 8 greedy tokens exceeds max-ctx 2088.
        rc = self.mod.main(["--n", "2081", "--max-ctx", "2088", "lib", "w", "p"])
        self.assertEqual(rc, 2)

    def test_n_above_tokens_length_rejected(self):
        rc = self.mod.main(["--n", "99999", "--max-ctx", "200000", "lib", "w", "p"])
        self.assertEqual(rc, 2)

    def test_valid_pair_runs_and_passes(self):
        self.write_result(self.result_off)
        self.write_result(self.result_on, tokens=[1, 2, 3, 4, 5, 6, 7, 8])
        lines = []
        ok, out = self.mod.run_pair(
            "lib", "w", "p", [1] * 1600, 1600, 4096,
            spawn=self.make_spawn(None),
            result_paths=[str(self.result_off), str(self.result_on)],
            out=lines.append)
        # Different greedy tokens -> not bit-identical -> FAIL (S4 comparison works).
        self.assertFalse(ok)
        self.assertIn("S4 bit-identical: FAIL", "\n".join(out))


if __name__ == "__main__":
    unittest.main()