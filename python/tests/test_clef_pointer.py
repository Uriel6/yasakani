# SPDX-License-Identifier: Apache-2.0
import importlib
import importlib.util
import tempfile
import unittest
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from yasakani.clef_pointer import (
    WIDTH,
    ClefPointer,
    answers,
    features,
    intervals,
    joint,
    normalize,
)

STATE = "NT$1,800 for 12 on 2026-06-05"

_REQUIRES_REGEX = unittest.skipUnless(
    importlib.util.find_spec("regex"), "requires the 'regex' package"
)


def _units(text):
    regex = importlib.import_module("regex")
    return [
        m.span()
        for m in regex.compile(
            r"\p{Script=Latin}[\p{Script=Latin}\p{M}]*|\p{Nd}+|(?=\S)\X"
        ).finditer(text)
    ]


class FakeTokenizer:
    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            raise AssertionError("pointer segments must not allow specials")
        return [ord(char) % 997 + 1 for char in text]


class FakeEngine:
    def __init__(self, scores=None):
        self.scores = scores
        self.calls = []

    def clef_pointer_scores(self, ids, spans):
        self.calls.append((list(ids), [list(span) for span in spans]))
        if callable(self.scores):
            return self.scores(ids, spans)
        if self.scores is not None:
            return self.scores
        source_tokens = spans[0][1] - spans[0][0]
        return np.zeros(
            (160, len(spans) - 1, 4, source_tokens), dtype=np.float32
        )


def _head_arrays() -> dict[str, Any]:
    arrays: dict[str, Any] = {
        key: np.zeros(shape, dtype=np.float32)
        for key, shape in ClefPointer._SHAPES.items()
    }
    arrays["version"] = np.array(2)
    arrays["temperature"] = np.array(0.95)
    return arrays


def _write_head(directory, mutate=None, name="head.npz"):
    arrays = _head_arrays()
    if mutate is not None:
        mutate(arrays)
    path = Path(directory) / name
    np.savez(path, **arrays)
    return path


@_REQUIRES_REGEX
class HeadValidationTests(unittest.TestCase):
    def __init__(self, methodName="runTest"):
        super().__init__(methodName)
        self.tmp: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_valid_plain_v2_head_loads(self):
        head = ClefPointer(_write_head(self.tmp.name))
        self.assertEqual(head.name, "pointer-v2")
        self.assertEqual(ClefPointer.name, "pointer-v2")
        self.assertAlmostEqual(head.temperature, 0.95)
        self.assertEqual(tuple(head.params["encode.weight"].shape), (64, 1942))

    def test_missing_file_is_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            ClefPointer(Path(self.tmp.name) / "missing.npz")

    def test_corrupt_file_is_value_error(self):
        path = Path(self.tmp.name) / "head.npz"
        path.write_bytes(b"not a zip archive")
        with self.assertRaises(ValueError):
            ClefPointer(path)

    def test_rejected_head_mutations(self):
        def wrong_version(arrays):
            arrays["version"] = np.array(1)

        def float_version(arrays):
            arrays["version"] = np.array(2.0)

        def missing_key(arrays):
            del arrays["absent.bias"]

        def extra_key(arrays):
            arrays["junk"] = np.zeros(1, dtype=np.float32)

        def hidden_projection(arrays):
            arrays["layer"] = np.array(1)

        def float64_weight(arrays):
            arrays["pair.weight"] = arrays["pair.weight"].astype(np.float64)

        def nan_weight(arrays):
            arrays["encode.weight"] = arrays["encode.weight"].copy()
            arrays["encode.weight"][0, 0] = np.nan

        def wrong_shape(arrays):
            arrays["encode.weight"] = np.zeros((64, 1943), dtype=np.float32)

        def object_version(arrays):
            arrays["version"] = np.array({"version": 2}, dtype=object)

        cases = [
            wrong_version,
            float_version,
            missing_key,
            extra_key,
            hidden_projection,
            float64_weight,
            nan_weight,
            wrong_shape,
            object_version,
        ]
        for index, mutate in enumerate(cases):
            with self.subTest(mutate=mutate.__name__):
                path = _write_head(
                    self.tmp.name, mutate, name=f"head-{index}.npz"
                )
                with self.assertRaises(ValueError):
                    ClefPointer(path)

    def test_rejected_temperatures(self):
        for index, value in enumerate([0.0, -1.0, np.inf, np.nan, 10.5]):
            with self.subTest(value=value):
                def mutate(arrays, value=value):
                    arrays["temperature"] = np.array(value)

                path = _write_head(
                    self.tmp.name, mutate, name=f"temp-{index}.npz"
                )
                with self.assertRaises(ValueError):
                    ClefPointer(path)


@_REQUIRES_REGEX
class ExtractTests(unittest.TestCase):
    tok = FakeTokenizer()

    @cached_property
    def head(self):
        with tempfile.TemporaryDirectory() as tmp:
            return ClefPointer(_write_head(tmp))

    def test_zero_head_wire_order_and_answers(self):
        engine = FakeEngine()
        fields = {
            "zeta": {"type": "text"},
            "alpha": {"type": "number", "instructions": "cost?"},
        }
        answers_out, count = self.head.extract(engine, self.tok, STATE, fields)
        self.assertEqual(list(answers_out), ["zeta", "alpha"])
        self.assertEqual(
            fields,
            {
                "zeta": {"type": "text"},
                "alpha": {"type": "number", "instructions": "cost?"},
            },
        )
        self.assertEqual(len(engine.calls), 1)
        ids, spans = engine.calls[0]
        self.assertEqual(count, len(ids))
        self.assertTrue(all(isinstance(token, int) for token in ids))
        self.assertEqual(len(spans), 3)
        self.assertEqual(spans[0][1] - spans[0][0], len(STATE))
        self.assertEqual(spans[1][1] - spans[1][0], 4)
        self.assertEqual(spans[2][1] - spans[2][0], 4)
        alpha_piece = len("\nQuestion: cost?\nAnswer: \"")
        zeta_piece = len("\nQuestion: zeta\nAnswer: \"")
        self.assertEqual(spans[1], [spans[0][1] + alpha_piece - 4, spans[0][1] + alpha_piece])
        self.assertEqual(spans[2][1], spans[0][1] + alpha_piece + zeta_piece)
        self.assertEqual(count, spans[2][1])

        zeta = answers_out["zeta"]
        self.assertEqual(zeta["type"], "text")
        self.assertEqual(zeta["value"], "NT")
        self.assertEqual(zeta["guess"], "NT")
        self.assertEqual(zeta["span"], [0, 2])
        self.assertAlmostEqual(zeta["p_null"], 1 / 92)
        self.assertAlmostEqual(zeta["confidence"], zeta["p_null"])

        alpha = answers_out["alpha"]
        self.assertEqual(alpha["type"], "number")
        self.assertEqual(alpha["value"], 1800)
        self.assertEqual(alpha["guess"], 1800)
        self.assertEqual(alpha["source_span"], [0, 8])
        self.assertAlmostEqual(alpha["p_null"], 1 / 8)
        self.assertAlmostEqual(alpha["confidence"], alpha["p_null"])

    def test_strict_null_threshold_absents_but_keeps_guess(self):
        engine = FakeEngine()
        fields = {"alpha": {"type": "number", "null_threshold": 0.05}}
        answers_out, _ = self.head.extract(engine, self.tok, STATE, fields)
        alpha = answers_out["alpha"]
        self.assertIsNone(alpha["value"])
        self.assertEqual(alpha["guess"], 1800)
        self.assertNotIn("source_span", alpha)
        self.assertAlmostEqual(alpha["p_null"], 1 / 8)
        self.assertAlmostEqual(alpha["confidence"], alpha["p_null"])

    def test_rejected_fields_states_and_engines(self):
        state = "Ada Roe paid $5."
        good_fields = {"who": {"type": "text"}}

        def nan_scores(ids, spans):
            n = spans[0][1] - spans[0][0]
            return np.full((160, len(spans) - 1, 4, n), np.nan, dtype=np.float32)

        def inf_scores(ids, spans):
            n = spans[0][1] - spans[0][0]
            return np.full((160, len(spans) - 1, 4, n), np.inf, dtype=np.float32)

        cases = [
            (FakeEngine(), state, ["who"]),
            (FakeEngine(), state, {}),
            (
                FakeEngine(),
                state,
                {f"f{i}": {"type": "text"} for i in range(33)},
            ),
            (FakeEngine(), state, {"who": {"type": "choice"}}),
            (FakeEngine(), state, {"who": {}}),
            (FakeEngine(), state, {"who": "text"}),
            (FakeEngine(), state, {"who": {"type": "text", "options": []}}),
            (FakeEngine(), state, {"who": {"type": "text", "instructions": 3}}),
            (FakeEngine(), state, {"who": {"type": "text", "null_threshold": True}}),
            (FakeEngine(), state, {"who": {"type": "text", "null_threshold": 1.5}}),
            (
                FakeEngine(),
                state,
                {"who": {"type": "text", "null_threshold": float("nan")}},
            ),
            (FakeEngine(), state, {1: {"type": "text"}}),
            (FakeEngine(), 123, good_fields),
            (FakeEngine(), "  \n\t ", good_fields),
            (object(), state, good_fields),
            (FakeEngine(scores=[[0.0]]), state, good_fields),
            (
                FakeEngine(
                    scores=lambda ids, spans: np.zeros(
                        (160, 1, 4, spans[0][1] - spans[0][0]), dtype=np.float64
                    )
                ),
                state,
                good_fields,
            ),
            (
                FakeEngine(
                    scores=lambda ids, spans: np.zeros(
                        (159, 1, 4, spans[0][1] - spans[0][0]), dtype=np.float32
                    )
                ),
                state,
                good_fields,
            ),
            (
                FakeEngine(
                    scores=lambda ids, spans: np.zeros(
                        (160, 1, 4, spans[0][1] - spans[0][0] + 1), dtype=np.float32
                    )
                ),
                state,
                good_fields,
            ),
            (FakeEngine(scores=nan_scores), state, good_fields),
            (FakeEngine(scores=inf_scores), state, good_fields),
        ]
        for index, (engine, text, fields) in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                self.head.extract(engine, self.tok, text, fields)

    def test_bad_tokenizer_output_is_refused(self):
        class BadTokenizer:
            def tokenize_segment(self, text, *, allow_special=False):
                return [1.5 for _ in text]

        with self.assertRaises(ValueError):
            self.head.extract(
                FakeEngine(), BadTokenizer(), STATE, {"who": {"type": "text"}}
            )

    def test_context_and_source_field_limits(self):
        engine = FakeEngine()
        with self.assertRaises(ValueError):
            self.head.extract(
                engine,
                self.tok,
                " ".join(["word"] * 5000),
                {"who": {"type": "text"}},
            )
        self.assertEqual(engine.calls, [])

        fields = {f"f{i}": {"type": "text"} for i in range(9)}
        with self.assertRaises(ValueError):
            self.head.extract(
                engine, self.tok, " ".join(["word"] * 800), fields
            )
        self.assertEqual(engine.calls, [])


@_REQUIRES_REGEX
class FunctionTests(unittest.TestCase):
    def test_currency_prefix_and_date_answers(self):
        units = _units(STATE)
        fields = {"cost": {"type": "number"}, "when": {"type": "date"}}
        logits = np.full((2, len(units) * WIDTH + 1), -np.inf)
        for i, (spec, value) in enumerate(
            zip(fields.values(), ("NT$1,800", "2026-06-05"))
        ):
            mask = intervals(STATE, spec, units)
            start, offset = next(
                (a, b)
                for a, b in zip(*np.where(mask))
                if STATE[units[a][0] : units[a + b][1]] == value
            )
            logits[i, start * WIDTH + offset] = 5
            logits[i, -1] = 0
        result = answers(STATE, fields, units, logits, 1)
        self.assertEqual(result["cost"]["value"], 1800)
        self.assertEqual(result["cost"]["source_span"], [0, 8])
        self.assertEqual(result["when"]["value"], "2026-06-05")

    def test_absence_competes_with_whole_spans(self):
        state = "葉春在場，葉春轉交。"
        units = _units(state)
        logits = np.full((2, len(units) * WIDTH + 1), -np.inf)
        logits[:, 5 * WIDTH + 1] = 1
        logits[:, -1] = 0
        fields = {
            "who": {"type": "text"},
            "strict": {"type": "text", "null_threshold": 0.05},
        }
        result = answers(state, fields, units, logits, 1)
        self.assertEqual(result["who"]["span"], [5, 7])
        self.assertEqual(result["strict"]["guess"], "葉春")
        self.assertIsNone(result["strict"]["value"])
        self.assertNotIn("span", result["strict"])

    def test_impossible_typed_values_have_no_guesses(self):
        text = "No time was announced."
        fields = {"when": {"type": "time"}}
        units = _units(text)
        weights: dict[str, Any] = {"length": np.zeros((4, WIDTH))}
        for layer, shape in (
            ("encode", (1, 1)),
            ("local", (1, 5)),
            ("combine", (1, 5)),
            ("pair", (35, 1)),
            ("absent", (1, 1)),
        ):
            weights[layer + ".weight"] = np.zeros(shape)
            weights[layer + ".bias"] = np.zeros(shape[0])
        logits = joint(np.ones((1, len(units), 1)), text, fields, units, weights)
        result = answers(text, fields, units, logits, 1)["when"]
        self.assertEqual(result["p_null"], 1)
        self.assertIsNone(result["guess"])

    def test_features_shape_and_relative_block(self):
        rng = np.random.default_rng(0)
        state = "Ada Roe paid $5."
        units = _units(state)
        fields = {
            "who": {"type": "text", "instructions": "who paid?"},
            "amt": {"type": "number"},
        }
        scores = rng.standard_normal((2, len(units), 640)).astype(np.float32)
        result = features(state, fields, scores, units)
        self.assertEqual(result.shape, (2, len(units), 1302))
        self.assertTrue(np.isfinite(result).all())
        centered = scores - scores.mean(1, keepdims=True)
        expected = centered / np.maximum(centered.std(1, keepdims=True), 0.5)
        np.testing.assert_allclose(result[..., :640], expected, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            result[..., 640:1280],
            np.clip(centered / 4, -4, 4),
            rtol=1e-5,
            atol=1e-6,
        )

    def test_features_rejects_bad_scores(self):
        state = "Ada paid."
        units = _units(state)
        fields = {"who": {"type": "text"}}
        with self.assertRaises(ValueError):
            features(state, fields, np.zeros((1, len(units), 639), np.float32), units)
        bad = np.zeros((1, len(units), 640), np.float32)
        bad[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            features(state, fields, bad, units)

    def test_normalize(self):
        self.assertEqual(normalize("text", "葉春"), "葉春")
        self.assertEqual(normalize("number", "NT$1,800"), 1800)
        self.assertEqual(normalize("number", "1.5"), 1.5)
        self.assertEqual(normalize("number", "-$2,000.25"), -2000.25)
        self.assertEqual(normalize("time", "9:05"), "09:05")
        self.assertEqual(normalize("time", "9:05:07"), "09:05:07")
        self.assertEqual(normalize("date", "2026年6月5日"), "2026-06-05")
        self.assertEqual(normalize("date", "5 June 2026"), "2026-06-05")
        self.assertEqual(normalize("date", "June 5, 2026"), "2026-06-05")
        with self.assertRaises(ValueError):
            normalize("date", "2026-02-30")
        with self.assertRaises(ValueError):
            normalize("number", "9" * 400 + ".0")


if __name__ == "__main__":
    unittest.main()
