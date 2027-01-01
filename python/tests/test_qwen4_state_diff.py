# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import json
from pathlib import Path
import tempfile
import struct
import unittest
from unittest import mock

from tests.test_qwen4_qualify import ToyEngine

from yasakani.qwen4_state_diff import compare, differences, main


# One RotG4 layer at four tokens: KV codes, scales, sinks, ring, tags, indexer row and indexer tail.
QSA_BYTES = 2048 + 128 + 32768 + 1048576 + 2048 + 132 + 520


def fixture(ple=3, mtp=False):
    # One GDN and one RotG4 layer, four tokens, vocab of two.  With mtp, the MTP layer and its two trunk rows too.
    size = 152 + 2195456 + 8 + QSA_BYTES + (QSA_BYTES + 65536 if mtp else 0) + 8 + 760
    b = bytearray(size)
    struct.pack_into("<4sII", b, 0, b"YQ4S", 4, 152)
    struct.pack_into("<iii", b, 136, int(mtp), 2 if mtp else 0, 0)
    struct.pack_into("<Q", b, 16, size)
    struct.pack_into("<11i", b, 32, 1, 1, 2048, 2, 64, 1, ple, 0, 0, 0, 4)
    struct.pack_into("<ii", b, 104, 1, 760)
    return b


class StateDiffTest(unittest.TestCase):
    def test_components(self):
        a = fixture()
        b = a.copy()
        self.assertEqual(differences(a, b), {})
        for offset in (12, 84, 92, 152, 152 + 2097152, 152 + 2195456, -1421, -1289, -769, -768, -1):
            b[offset] = 1
        self.assertEqual(differences(a, b), {
            "header_crc": 1, "ple_host": 1, "payload_crc": 1, "gdn_state.0": 1, "gdn_conv.0": 1,
            "ple_device_mmap": 1, "kv_tags.0": 1, "index.0": 1, "index_tail.0": 1, "logits": 1, "host": 1,
        })

    def test_pinned_device_context(self):
        a = fixture(1)
        b = a.copy()
        b[152 + 2195456] = 1
        self.assertEqual(differences(a, b), {"ple_device": 1})

    def test_mtp_state(self):
        a = fixture(mtp=True)
        b = a.copy()
        self.assertEqual(differences(a, b), {})
        layer = 152 + 2195456 + 8 + QSA_BYTES  # the MTP layer follows the trunk's QSA layer
        for offset in (140, 144, layer, layer + QSA_BYTES - 1, layer + QSA_BYTES, layer + QSA_BYTES + 65535):
            b[offset] ^= 1
        self.assertEqual(differences(a, b), {
            "mtp_pending": 1, "mtp_first_next": 1, "mtp_kv_codes": 1, "mtp_index_tail": 1, "mtp_rows": 2,
        })
        for offset in (136, 148):
            b = a.copy()
            b[offset] ^= 1
            with self.assertRaises(ValueError):
                differences(a, b)

    def test_only_the_current_version(self):
        for version, header_bytes in ((3, 136), (3, 152), (4, 136), (5, 152)):
            with self.subTest(version=version, header_bytes=header_bytes):
                a = fixture()
                struct.pack_into("<II", a, 4, version, header_bytes)
                with self.assertRaisesRegex(ValueError, "expected a Qwen4 v4 checkpoint"):
                    differences(a, a.copy())

    def test_incompatible(self):
        a = fixture()
        for offset in (4, 8, 16, 24, 72, 108):
            b = a.copy()
            b[offset] ^= 1
            with self.assertRaises(ValueError):
                differences(a, b)
        with self.assertRaises(ValueError):
            differences(a[:-1], a[:-1])

    def test_restore_and_force_same_token(self):
        engine = ToyEngine()
        buf = mock.Mock()
        engine.host_buffer = mock.Mock(return_value=buf)
        engine.state_bytes = lambda: 1
        engine.save_state = lambda b: (engine.pos, engine.history)

        def restore(b, saved, tokens, prediction):
            self.assertIs(b, buf)
            engine.pos, engine.history = saved

        engine.restore_state = restore
        blob = fixture()
        changed = blob.copy()
        changed[152] = 1
        with mock.patch("yasakani.qwen4_state_diff.snapshot", side_effect=[blob, blob, changed, blob]):
            result = compare(engine, [1, 2, 3, 4, 5], 2, 2)
        self.assertEqual(result["verify"]["bytes_changed"], {"gdn_state.0": 1})
        self.assertTrue(all(x["continuation_exact"] for x in result.values()))
        self.assertIn(("verify", 2, 2, True, False, False), engine.events)
        self.assertIn(("prefill", 2, 4), engine.events)
        buf.free.assert_called_once()

        with mock.patch("yasakani.qwen4_state_diff.snapshot", return_value=blob):
            wide = compare(engine, list(range(13)), 2, 10)
        self.assertIn(("verify", 2, 8, True, False, False), engine.events)
        self.assertIn(("verify", 10, 2, True, False, False), engine.events)
        self.assertIn(("prefill", 2, 12), engine.events)
        self.assertIn(("prefill", 10, 12), engine.events)
        self.assertTrue(wide["prefill_by_8"]["continuation_exact"])

    def test_invalid_span(self):
        for start, width in ((0, 1), (2, 0), (10, 2)):
            with self.assertRaises(ValueError):
                compare(None, list(range(12)), start, width)


class CommandTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tokens = Path(tmp.name) / "tokens.json"
        self.output = Path(tmp.name) / "diff.json"
        self.tokens.write_text("[1, 2, 3, 4]", encoding="utf-8")
        self.args = [part for arg in ("--weights", "--ple", "--library", "--tokens")
                     for part in (arg, str(self.tokens))]
        self.args += ["--prefix", "1", "--width", "2", "--output", str(self.output)]

    def test_bad_input_before_open(self):
        with mock.patch("yasakani.qwen4_state_diff.Qwen4Engine") as engine:
            for data in ("[1, 2, 3]", "[1, true, 3, 4]", "[-1, 2, 3, 4]", "null", "["):
                self.tokens.write_text(data, encoding="utf-8")
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    main(self.args)
            engine.assert_not_called()
            self.assertFalse(self.output.exists())

    def test_output_cannot_overwrite_input(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            main(self.args[:-1] + [str(self.tokens)])
        self.assertEqual(json.loads(self.tokens.read_text(encoding="utf-8")), [1, 2, 3, 4])

    def test_differences_are_reported(self):
        result = {"verify": {"bytes_changed": {"kv_ring.2": 1}, "continuation_exact": False,
                             "top1_match": True, "max_abs": 0.125}}
        text = io.StringIO()
        with mock.patch("yasakani.qwen4_state_diff.Qwen4Engine", return_value=ToyEngine()), \
                mock.patch("yasakani.qwen4_state_diff.compare", return_value=result), contextlib.redirect_stdout(text):
            main(self.args)
        report = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(report["cases"], [{"prefix": 1, "width": 2, "results": result}])
        self.assertIn("state changed kv_ring", text.getvalue())
        self.assertIn("top-1 same", text.getvalue())
