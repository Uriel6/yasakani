"""GPU-free checks of bench/qwen4_qualification/prefill_block.py: it must not pass without testing blocks."""
import copy
import importlib.util
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "bench/qwen4_qualification/prefill_block.py"
SPEC = importlib.util.spec_from_file_location("prefill_block", PATH)
pb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pb)

CASES = [[4700], [1500, 1100]]
ROWS = [{"case": c, "logits_sha256": ["a"] * len(c), "greedy_tokens": [1, 2]} for c in CASES]
LOG = "".join(f"  prefill blocks: 1 ({k} sub-chunks)\n" for k in (8, 2, 2))


class PrefillBlockScript(unittest.TestCase):
    def test_expected_blocks(self):
        for n, want in {1024: (0, 0), 1025: (1, 2), 4096: (1, 7), 4097: (1, 8), 4700: (1, 8), 9000: (2, 16)}.items():
            self.assertEqual(pb.expected_blocks(n, 4096), want, n)

    def test_identical_run_passes(self):
        self.assertEqual(pb.compare(ROWS, ROWS, "", LOG, 4096, CASES), [])

    def test_unused_blocks_fail(self):
        self.assertTrue(pb.compare(ROWS, ROWS, "", "", 4096, CASES))

    def test_blocks_in_the_off_run_fail(self):
        self.assertTrue(pb.compare(ROWS, ROWS, LOG, LOG, 4096, CASES))

    def test_different_output_fails(self):
        for key, value in (("logits_sha256", ["a", "b"]), ("greedy_tokens", [1, 3])):
            other = copy.deepcopy(ROWS)
            other[1][key] = value
            self.assertEqual(len(pb.compare(ROWS, other, "", LOG, 4096, CASES)), 1)


if __name__ == "__main__":
    unittest.main()
