"""GPU-free checks of bench/qwen4_qualification/prefill_block.py: it must not pass without testing blocks."""
import contextlib
import copy
import importlib.util
import io
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "bench/qwen4_qualification/prefill_block.py"
SPEC = importlib.util.spec_from_file_location("prefill_block", PATH)
pb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pb)

HOSTS = 10
CASES = [[4700], [1500, 1100]]
ROWS = [{"case": c, "logits_sha256": ["a"] * len(c), "greedy_tokens": [1] * 8} for c in CASES]


def report(n, blocks=0, subs=0, hosts=HOSTS, copies=None):
    """One engine breakdown, as PrefillProf::finish_and_print writes it."""
    text = f"\n=== PREFILL BREAKDOWN (N={n}, summed GPU=1.00 ms, 1.0 tok/s) ===\n  embed+ple : 1.00 ms\n"
    copies = blocks * hosts if copies is None else copies
    if copies:
        text += f"  staging copies: 1.0 MiB copied ({copies} copies)\n"
    if blocks:
        text += f"  prefill blocks: {blocks} ({subs} sub-chunks)\n"
    return text


OFF = report(4700) + report(1500) + report(1100)
ON = report(4700, 1, 8) + report(1500, 1, 2) + report(1100, 1, 2)


class PrefillBlockScript(unittest.TestCase):
    def check(self, on, off=OFF, cases=CASES, rows=ROWS, block=4096):
        return pb.compare(rows, rows, off, on, block, HOSTS, cases)

    def test_expected_blocks(self):
        for n, want in {1024: (0, 0), 1025: (1, 2), 4096: (1, 7), 4097: (1, 8), 4700: (1, 8), 9000: (2, 16)}.items():
            self.assertEqual(pb.expected_blocks(n, 4096), want, n)

    def test_identical_run_passes(self):
        self.assertEqual(self.check(ON), [])

    def test_block_under_the_wrong_prefill_fails(self):
        cases = [[1024], [1100]]
        rows = [{"case": c, "logits_sha256": ["a"], "greedy_tokens": [1] * 8} for c in cases]
        on = report(1024, 1, 2) + report(1100)
        off = report(1024) + report(1100)
        self.assertTrue(self.check(on, off, cases, rows, 1024))

    def test_each_count_is_checked_per_prefill(self):
        for wrong in (report(1500), report(1500, 1, 3), report(1500, 1, 2, copies=2 * HOSTS),
                      report(1500, 1, 2, copies=HOSTS - 1), report(1501, 1, 2)):
            on = report(4700, 1, 8) + wrong + report(1100, 1, 2)
            self.assertEqual(len(self.check(on)), 1, wrong)

    def test_missing_or_extra_breakdown_fails(self):
        for on in ("", ON + report(1024), report(4700, 1, 8) + report(1500, 1, 2)):
            self.assertTrue(self.check(on), on)

    def test_blocks_or_copies_in_the_off_run_fail(self):
        self.assertTrue(self.check(ON, ON))
        self.assertTrue(self.check(ON, report(4700, copies=HOSTS) + report(1500) + report(1100)))

    def test_empty_or_mislabelled_results_fail(self):
        for key, value in (("logits_sha256", []), ("greedy_tokens", []), ("case", [1])):
            rows = copy.deepcopy(ROWS)
            rows[1][key] = value  # the same in both runs
            self.assertTrue(self.check(ON, rows=rows), key)

    def test_output_after_a_failure_must_match(self):
        off = [{"case": c, "logits_sha256": ["a"] * len(c), "greedy_tokens": [1] * 8} for c in ([1100], [1000, 1100])]
        rows = [copy.deepcopy(off[1]), copy.deepcopy(off[0])]
        self.assertEqual(pb.compare_faults(off, rows), [])
        rows[0]["logits_sha256"][1] = "b"
        self.assertEqual(len(pb.compare_faults(off, rows)), 1)
        self.assertTrue(pb.compare_faults(off, []))

    def test_different_output_fails(self):
        for key, value in (("logits_sha256", ["a", "b"]), ("greedy_tokens", [1] * 7 + [3])):
            other = copy.deepcopy(ROWS)
            other[1][key] = value
            self.assertEqual(len(pb.compare(ROWS, other, OFF, ON, 4096, HOSTS, CASES)), 1)

    def test_new_cases_expect_their_text_prefills_only(self):
        self.assertIn([1100, "truncate:1024", 1100], pb.CASES)
        self.assertIn([1500, "save_restore", 1100], pb.CASES)
        self.assertIn(["image", 1100], pb.CASES)
        self.assertEqual(pb.prefill_sizes([["image", 1100], [1500, "save_restore", 1100], [300]]),
                         [1100, 1500, 1100])

    def test_host_layer_count_is_required(self):
        for env in ({}, {"YSKN_Q4_HOST_EXPERT_LAYERS": "0"}, {"YSKN_Q4_HOST_EXPERT_LAYERS": "x"}):
            out = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(pb.subprocess, "run") as run, \
                    contextlib.redirect_stdout(out):
                self.assertEqual(pb.main(["lib.so", "weights", "ple"]), 1, env)
            run.assert_not_called()
            self.assertIn("YSKN_Q4_HOST_EXPERT_LAYERS is unset or 0", out.getvalue())


class PrefillBlockCases(unittest.TestCase):
    """The cases drive the real Qwen4Engine signatures (autospec): a missing method or a wrong argument fails."""

    def engine(self):
        sys.path.insert(0, str(ROOT / "python"))
        self.addCleanup(sys.path.remove, str(ROOT / "python"))
        import numpy as np
        from yasakani.qwen4_native import Qwen4Engine

        engine = mock.create_autospec(Qwen4Engine, instance=True)
        engine.prefill.return_value = 5
        engine.prefill_multimodal.return_value = 6
        engine.step.return_value = 7
        engine.get_logits.return_value = np.zeros(4, dtype=np.float32)
        engine.truncate.return_value = True
        engine.position.return_value = 1024
        return engine

    def test_truncate_then_a_different_suffix(self):
        engine = self.engine()
        row = pb.run_case(engine, [1100, "truncate:1024", 1100], list(range(5000)))
        engine.truncate.assert_called_once_with(1024)
        first, second = (c.args[0] for c in engine.prefill.call_args_list)
        self.assertNotEqual(first[1024:], second[:76])
        self.assertEqual(len(row["logits_sha256"]), 2)

    def test_truncate_that_is_not_applied_fails(self):
        engine = self.engine()
        engine.truncate.return_value = False
        with self.assertRaises(ValueError):
            pb.run_case(engine, [1100, "truncate:1024", 1100], list(range(5000)))

    def test_save_reset_restore_append(self):
        engine = self.engine()
        engine.position.return_value = 1500
        pb.run_case(engine, [1500, "save_restore", 1100], list(range(5000)))
        names = [c[0] for c in engine.method_calls if c[0] in ("prefill", "save_state", "reset", "restore_state")]
        self.assertEqual(names, ["reset", "prefill", "save_state", "reset", "restore_state", "prefill"])
        restored = engine.restore_state.call_args.args
        self.assertEqual(restored[2], list(range(1500)))
        self.assertEqual(restored[3], 5)

    def test_noop_restore_fails_before_append(self):
        engine = self.engine()
        engine.position.return_value = 0
        with self.assertRaisesRegex(ValueError, "restore"):
            pb.run_case(engine, [1500, "save_restore", 1100], list(range(5000)))
        engine.prefill.assert_called_once()

    def fault_engine(self, codes, position=-1):
        engine = self.engine()
        engine._handle = None
        engine._f = {"yskn_q4_prefill": mock.Mock(side_effect=codes), "yskn_q4_position": mock.Mock(return_value=position)}
        engine.position.side_effect = [0, 1000]
        return engine

    def test_faults_refused_and_recovered(self):
        rows = pb.run_faults(self.fault_engine([-1] * 4), list(range(5000)))
        self.assertEqual([(r["case"], len(r["logits_sha256"]), len(r["greedy_tokens"])) for r in rows],
                         [([1000, 1100], 2, 8), ([1100], 1, 8)])

    def test_fault_run_reads_the_same_tokens_as_the_off_run(self):
        tokens = list(range(2081))  # the length of tokens.json: the cases wrap around it
        off, fault = self.engine(), self.fault_engine([-1] * 4)
        pb.run_case(off, [1000, 1100], tokens)
        pb.run_case(off, [1100], tokens)
        pb.run_faults(fault, tokens)
        self.assertEqual([c.args[0] for c in fault.prefill.call_args_list], [c.args[0] for c in off.prefill.call_args_list])
        self.assertEqual([c.args[2] for c in fault._f["yskn_q4_prefill"].call_args_list], [1100] * 4)

    def test_faults_not_refused_fail(self):
        for codes, position, message in (([0], -1, "not reported"), ([-1, 0], -1, "accepted"), ([-1], 1024, "position")):
            with self.assertRaisesRegex(ValueError, message):
                pb.run_faults(self.fault_engine(codes, position), list(range(5000)))

    def test_image_then_text(self):
        engine = self.engine()
        row = pb.run_case(engine, ["image", 1100], list(range(5000)))
        ids, embeds, grids = engine.prefill_multimodal.call_args.args
        self.assertEqual(grids, [(1, 6, 2)])
        self.assertEqual(ids.count(248056), 3)
        at = ids.index(248056)
        self.assertEqual(ids[at:at + 3], [248056] * 3)
        self.assertEqual((embeds.shape, str(embeds.dtype)), ((3, 2048), "uint16"))
        again = self.engine()
        pb.run_case(again, ["image", 1100], list(range(5000)))
        self.assertTrue((again.prefill_multimodal.call_args.args[1] == embeds).all())
        self.assertEqual(len(engine.prefill.call_args.args[0]), 1100)
        self.assertEqual(len(row["logits_sha256"]), 2)
        offset = self.engine()
        pb.run_case(offset, ["image_offset", 1100], list(range(5000)))
        ids, embeds, grids = offset.prefill_multimodal.call_args.args
        self.assertEqual((ids.count(248056), embeds.shape, grids), (4, (4, 2048), [(1, 4, 4)]))


if __name__ == "__main__":
    unittest.main()
