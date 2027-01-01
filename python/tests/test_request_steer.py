# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Steering chosen per request (``steer`` field, $YASAKANI_STEER_PROFILES): it never reaches another request."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests import support
from tests import test_qwen4_pkg as q4pkg
from tests.test_anthropic import EOS, _StubFormatter
from tests.test_qwen4_conv_cache import A, B, GRAIN, StateMockDll, _engine
from tests.test_steer import _mock_qwen4_dir
from yasakani import cli as ycli
from yasakani import qwen4_native as qnat
from yasakani import qwen4_tokenizer as qtok
from yasakani import server
from yasakani import steer as ysteer
from yasakani._native import YasakaniError
from yasakani.chat import ChatRunner
from yasakani.conv_cache import ConvCache
from yasakani.server import ApiState, ServerConfig, bind

LIBRE = ("/steer/refusal.f32:scale=1,attn=1,ffn=1",)


def _without_ids_and_times(value):
    """A reply without what differs between any two replies to the same request."""
    if isinstance(value, dict):
        return {k: _without_ids_and_times(v) for k, v in value.items() if k not in ("id", "created", "created_at", "completed_at")}
    return [_without_ids_and_times(v) for v in value] if isinstance(value, list) else value


class ParseProfilesTests(unittest.TestCase):
    def test_names_specs_and_stacks(self):
        env = {"YASAKANI_STEER_PROFILES": "libre=/s/a.f32:scale=1,attn=1; two=/s/a.f32\ntwo=/s/b.f32:scale=0.5;"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(ysteer.steer_profiles_from_env(),
                             {"libre": ("/s/a.f32:scale=1,attn=1",), "two": ("/s/a.f32", "/s/b.f32:scale=0.5")})

    def test_unset_is_empty(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("YASAKANI_STEER_PROFILES", None)
            self.assertEqual(ysteer.steer_profiles_from_env(), {})

    def test_bad_entries_are_refused(self):
        for bad in ("libre", "=/s/a.f32", "libre=", "li bre=/s/a.f32", "/s/a.f32:scale=1"):
            with self.subTest(bad=bad), mock.patch.dict(os.environ, {"YASAKANI_STEER_PROFILES": bad}):
                with self.assertRaises(YasakaniError):
                    ysteer.steer_profiles_from_env()


class SelectSteerTests(unittest.TestCase):
    def setUp(self):
        self.dll = StateMockDll(support_steer=True)
        self.eng = _engine(self.dll)
        self.addCleanup(self.eng.close)
        self.cache = ConvCache(1 << 20, min_tokens=4, grain=GRAIN)
        self.assertTrue(self.eng.attach_conv_cache(self.cache))

    def test_same_prompt_is_never_continued_across_stacks_and_both_are_kept(self):
        eng = self.eng
        eng.read_prompt(A)
        self.assertTrue(eng.select_steer(LIBRE))
        self.assertEqual((eng.steer_count(), eng.fed_ids), (1, ()))
        self.assertEqual(eng.read_prompt(A)[1], 0)              # the plain state of A must not serve it
        self.assertTrue(eng.select_steer(()))
        self.assertEqual(eng.steer_count(), 0)
        self.assertEqual(eng.read_prompt(A + [99])[1], len(A))  # the plain conversation came back from the cache
        eng.select_steer(LIBRE)
        self.assertEqual(eng.read_prompt(A + [98])[1], len(A))  # and so did the steered one

    def test_same_stack_keeps_the_live_conversation(self):
        self.eng.read_prompt(A)
        self.assertFalse(self.eng.select_steer(()))
        self.assertEqual(self.eng.read_prompt(A + [99])[1], len(A))
        self.assertEqual((self.dll.stats["add_steer"], self.dll.stats["clear_steer"]), (0, 0))

    def test_saving_under_one_stack_keeps_the_same_tokens_of_another(self):
        self.eng.read_prompt(A)
        self.eng.select_steer(LIBRE)
        self.eng.read_prompt(A + [1])
        self.eng.read_prompt(B)                                  # saves A + [1] steered: it covers the plain A by its tokens only
        self.eng.select_steer(())
        self.assertEqual(self.eng.read_prompt(A + [2])[1], len(A))

    def test_a_stack_that_does_not_load_leaves_the_engine_plain(self):
        self.eng.read_prompt(A)
        real = self.eng._f["yskn_q4_add_steer"]
        self.eng._f["yskn_q4_add_steer"] = lambda *_: -1
        with self.assertRaises(YasakaniError):
            self.eng.select_steer(LIBRE)
        self.eng._f["yskn_q4_add_steer"] = real
        self.assertEqual(self.eng.steer_count(), 0)
        self.assertEqual(self.eng.read_prompt(A + [99])[1], len(A))
        self.assertTrue(self.eng.select_steer(LIBRE))
        self.assertEqual(self.eng.steer_count(), 1)

    def test_changing_the_stack_by_hand_still_drops_every_saved_conversation(self):
        self.eng.read_prompt(A)
        self.eng.select_steer(LIBRE)
        self.assertEqual(len(self.cache.saved_tokens()), 1)
        self.eng.set_steer(["/steer/other.f32"])
        self.assertEqual(self.cache.saved_tokens(), [])
        self.assertTrue(self.eng.select_steer(LIBRE))

    def test_a_full_cache_keeps_the_conversation_that_comes_back(self):
        c = [31, 32, 33, 34, 35, 36, 37, 38]
        self.eng.select_steer(LIBRE)
        self.eng.read_prompt(A)
        self.eng.select_steer((), B)                             # saves A
        self.eng.read_prompt(B)
        self.eng.read_prompt(c)                                  # saves B
        self.cache.limit = self.cache.used_bytes()               # full: saving c drops one of the two
        self.eng.select_steer(LIBRE, A + [99])
        self.assertEqual(self.eng.read_prompt(A + [99])[1], len(A))
        self.assertLessEqual(self.cache.used_bytes(), self.cache.limit)

    def test_set_steer_still_refuses_an_empty_spec(self):
        with self.assertRaisesRegex(ValueError, "non-empty steering spec"):
            self.eng.set_steer(["/steer/a.f32", ""])
        self.assertEqual(self.eng.steer_count(), 0)

    def test_a_failed_clear_keeps_every_saved_conversation(self):
        self.eng.read_prompt(A)
        self.eng.read_prompt(B)
        before = self.cache.saved_tokens()
        self.assertTrue(before)
        with mock.patch.dict(self.eng._f, {"yskn_q4_clear_steer": lambda *_: -1}):
            with self.assertRaisesRegex(YasakaniError, "yskn_q4_clear_steer failed"):
                self.eng.set_steer(LIBRE)
        self.assertEqual(self.cache.saved_tokens(), before)

    def test_a_failed_reset_does_not_leave_the_cache_on_the_old_steering(self):
        self.eng.read_prompt(A)
        self.eng.read_prompt(B)                                  # saves A, plain
        with mock.patch.object(self.eng, "_reset_locked", side_effect=YasakaniError("boom")):
            with self.assertRaisesRegex(YasakaniError, "boom"):
                self.eng.add_steer(LIBRE[0])
        self.assertIsNone(self.cache.find(A))

    def test_without_a_cache(self):
        with _engine(StateMockDll(support_steer=True)) as eng:
            eng.read_prompt(A)
            self.assertTrue(eng.select_steer(LIBRE))
            self.assertEqual(eng.read_prompt(A)[1], 0)


class ServerSteerTests(unittest.TestCase):
    def setUp(self):
        self.stub, self.fmt = support.Stub(), _StubFormatter()
        self.stub.clear_scripts()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.engine = support.open_engine(Path(tmp.name), self.stub, max_ctx=20000)
        self.addCleanup(self.engine.close)
        self.selected = []
        self.engine.select_steer = lambda specs, prompt=(): self.selected.append(tuple(specs))
        self.cfg = ServerConfig(port=0)
        self.cfg.steer_profiles = {"libre": LIBRE}
        state = ApiState(self.cfg)
        state.runner = ChatRunner(self.engine, self.fmt, seed0=1)
        httpd = bind(state)
        self.port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

    def call(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        self.addCleanup(conn.close)
        conn.request(method, path, body=None if body is None else json.dumps(body),
                     headers={"Host": f"127.0.0.1:{self.port}", "Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())

    def chat(self, path="/v1/chat/completions", **extra):
        self.stub.push(self.fmt.encode("Hello there").tolist() + [EOS])
        body = {"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}
        if path == "/v1/responses":
            body = {"model": "m", "input": "hi"}
        return self.call("POST", path, dict(body, **extra))

    def test_each_request_selects_its_own_stack(self):
        for extra in ({"steer": "libre"}, {}, {"steer": None}):
            self.assertEqual(self.chat(**extra)[0], 200)
        self.assertEqual(self.selected, [LIBRE, (), ()])

    def test_every_chat_api_takes_the_field(self):
        for path in ("/v1/messages", "/v1/responses"):
            with self.subTest(path=path):
                self.assertEqual(self.chat(path, steer="libre")[0], 200)
        self.assertEqual(self.selected, [LIBRE, LIBRE])

    def test_the_decision_endpoints_run_with_the_server_steering(self):
        self.chat(steer="libre")
        with mock.patch("yasakani.systemone.run_systemone", return_value=({}, mock.Mock())) as run:
            run.side_effect = lambda *_a, **_k: self.assertEqual(self.selected, [LIBRE, ()]) or self.fail("stop here")
            try:
                self.call("POST", "/v1/systemone", {})
            except (http.client.HTTPException, OSError):
                pass
        run.assert_called_once()
        self.assertEqual(self.selected, [LIBRE, ()])

    def test_unknown_or_malformed_names_are_refused_before_the_engine(self):
        for bad in ("nope", "", 1, ["libre"], "/steer/refusal.f32"):
            with self.subTest(bad=bad):
                code, body = self.chat(steer=bad)
                self.assertEqual(code, 400)
                self.assertIn("steer", body["error"]["message"])
        self.assertEqual(self.selected, [])

    def test_a_bad_name_wins_over_a_missing_previous_response(self):
        code, body = self.chat("/v1/responses", steer="nope", previous_response_id="resp_missing")
        self.assertEqual((code, "steer" in body["error"]["message"]), (400, True))

    def test_the_engine_learns_the_prompt_that_comes_next(self):
        self.engine.select_steer = mock.Mock()
        self.assertEqual(self.chat(steer="libre")[0], 200)
        (specs, prompt), _ = self.engine.select_steer.call_args
        self.assertEqual((specs, bool(len(prompt))), (LIBRE, True))

    def test_a_stack_that_does_not_load_answers_500(self):
        self.engine.select_steer = mock.Mock(side_effect=YasakaniError("cannot open /steer/refusal.f32"))
        with contextlib.redirect_stderr(io.StringIO()) as log:
            code, body = self.chat(steer="libre")
        self.assertEqual(code, 500)
        self.assertIn("libre", body["error"]["message"])
        self.assertNotIn("/steer", json.dumps(body))             # the path is for the operator only
        self.assertIn("/steer/refusal.f32", log.getvalue())

    def test_a_decision_endpoint_that_cannot_switch_does_not_reset_the_engine(self):
        self.engine.select_steer = mock.Mock(side_effect=YasakaniError("cannot open /steer/default.f32"))
        with mock.patch.object(self.engine, "reset") as reset, contextlib.redirect_stderr(io.StringIO()):
            code, body = self.call("POST", "/v1/systemone", {})
        self.assertEqual(code, 500)
        self.assertNotIn("/steer", json.dumps(body))
        reset.assert_not_called()

    def test_models_lists_the_names_without_paths(self):
        _, body = self.call("GET", "/v1/models")
        self.assertEqual(body["data"][0]["steer_profiles"], ["libre"])
        self.assertNotIn("/steer", json.dumps(body))

    def test_without_profiles_nothing_changes(self):
        self.cfg.steer_profiles = {}
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            self.chat(path)                                          # warm-up: a first prompt reports no cached tokens
            code, plain = self.chat(path)
            self.assertEqual(code, 200)
            for value in ("x", False, ""):                          # the field is ignored, whatever it holds
                with self.subTest(path=path, steer=value):
                    code, body = self.chat(path, steer=value)
                    self.assertEqual((code, _without_ids_and_times(body)), (200, _without_ids_and_times(plain)))
        self.assertEqual(self.selected, [])
        self.assertNotIn("steer_profiles", self.call("GET", "/v1/models")[1]["data"][0])


class ServeCommandTests(unittest.TestCase):
    def serve(self, spec, probe):
        dll = q4pkg.MockQwen4CDll(script=[72, 105, 248046], support_steer=True)
        det = mock.MagicMock(gpu=None, gpus=[])
        det.worst.return_value = types.SimpleNamespace(total_mib=32607, free_mib=30500)
        fmt = mock.MagicMock(spec=qtok.Qwen4ChatFormatter)
        fmt.tok = mock.MagicMock()
        fmt.prompt.return_value = ([1, 2, 3], True)
        real_bind, bound = server.bind, {}

        def spy_bind(state):
            bound["port"] = (srv := real_bind(state)).server_address[1]
            return srv

        def sleep(_seconds):
            probe(bound["port"], dll)
            raise KeyboardInterrupt

        with (
            _mock_qwen4_dir() as (folder, _, _),
            mock.patch.dict(os.environ, {"YASAKANI_STEER_PROFILES": f"libre={spec}"}),
            mock.patch("yasakani.qwen4_native.Qwen4NativeLib", return_value=qnat.Qwen4NativeLib(cdll=dll)),
            mock.patch("yasakani.qwen4_tokenizer.Qwen4ChatFormatter", return_value=fmt),
            mock.patch("yasakani.cli.gpus.detect", return_value=det),
            mock.patch("yasakani.cli._visible_gpu", side_effect=lambda _det, dev: dev),
            mock.patch("yasakani.cli._stop_on_signals"),
            mock.patch("yasakani.server.bind", side_effect=spy_bind),
            mock.patch("yasakani.cli.time.sleep", side_effect=sleep),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            args = ycli.build_parser().parse_args(
                ["serve", "--model-dir", str(folder), "--port", "0", "--max-ctx", "2048", "--no-warmup"])
            return ycli._qwen4_command(args)(args)

    def test_profiles_come_from_the_environment_and_start_unsteered(self):
        seen = {}

        def probe(port, dll):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/v1/models", headers={"Host": f"127.0.0.1:{port}"})
            seen.update(json.loads(conn.getresponse().read())["data"][0], loaded=dll.stats["add_steer"])
            conn.close()

        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "refusal.f32")
            file.write_bytes(np.zeros((40, 2048), np.float32).tobytes())
            self.assertEqual(self.serve(f"{file}:scale=1,attn=1,ffn=1", probe), 0)
        self.assertEqual((seen["steer_profiles"], seen["loaded"], "steer" in seen), (["libre"], 0, False))

    def test_committed_turns_cannot_be_combined(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"YSKN_COMMITTED_TURNS_MODE": "dag"}):
            file = Path(folder, "refusal.f32")
            file.write_bytes(np.zeros((40, 2048), np.float32).tobytes())
            with self.assertRaisesRegex(YasakaniError, "YSKN_COMMITTED_TURNS_MODE"):
                self.serve(str(file), lambda *_: self.fail("it started"))

    def test_a_raw_file_of_another_size_stops_the_start(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "refusal.f32")
            file.write_bytes(np.zeros((2, 16), np.float32).tobytes())
            with self.assertRaises(YasakaniError):
                self.serve(str(file), lambda *_: self.fail("it started"))

    def test_a_missing_file_stops_the_start(self):
        with self.assertRaises(YasakaniError):
            self.serve("/nonexistent/refusal.f32", lambda *_: self.fail("it started"))


if __name__ == "__main__":
    unittest.main()
