# SPDX-License-Identifier: Apache-2.0
"""Resizable expert cache: the binding and POST /v1/expert-cache. No GPU and no model."""

from __future__ import annotations

import ctypes as C
import http.client
import json
import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_qwen4_pkg import MockQwen4CDll
from yasakani.env_config import ENV_CATALOG  # noqa: E402
from yasakani import server
from yasakani.qwen4_native import (
    KvReservationError,
    Qwen4Engine,
    Qwen4Error,
    Qwen4ExpertCacheInfo,
    Qwen4NativeLib,
)

ELASTIC = {"YSKN_Q4_EXPERT_CACHE_MAX_SLOTS": "2048"}


class ElasticDll(MockQwen4CDll):
    """Capacity 2048, 512 slots at load, room for 1024."""

    def __init__(self, status_rc: int = 0) -> None:
        super().__init__()
        self.slots, self.calls, self.status_rc = 512, [], status_rc

        def control(_handle, slots, out):
            self.calls.append(slots)
            if not slots and self.status_rc:
                return self.status_rc
            if slots > 2048:
                return -1
            if slots > 1024:
                return -11
            self.slots = slots or self.slots
            out[0] = Qwen4ExpertCacheInfo(2048, self.slots, self.slots * 10, self.slots * 10 + 7)
            return 0

        proto = C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_int32, C.POINTER(Qwen4ExpertCacheInfo))
        self.yskn_q4_expert_cache_control = proto(control)


def engine(dll) -> Qwen4Engine:
    return Qwen4Engine("model.yq4", "table.ple8", lib=Qwen4NativeLib(cdll=dll))


class BindingTests(unittest.TestCase):
    def test_variable_is_in_the_catalog(self) -> None:
        spec = ENV_CATALOG["YSKN_Q4_EXPERT_CACHE_MAX_SLOTS"]
        self.assertEqual((spec.canonical, spec.legacy, spec.default), ("YSKN_Q4_EXPERT_CACHE_MAX_SLOTS", (), "0"))

    def test_off_by_default(self) -> None:
        dll = ElasticDll()
        with patch.dict(os.environ):
            os.environ.pop("YSKN_Q4_EXPERT_CACHE_MAX_SLOTS", None)
            with engine(dll) as eng:
                self.assertFalse(eng.elastic_expert_cache)
                self.assertRaises(Qwen4Error, eng.expert_cache_control, 512)
        self.assertEqual(dll.calls, [])

    def test_invalid_maximum_is_refused_without_a_cache(self) -> None:
        # The library only reads the variable when the base cache is on, so the binding checks it like the library does.
        for bad in ("15", "65537", "00", "-16", "2048 ", "2_048", "1e3", "0x100", "\u0662\u0660\u0664\u0668", "9" * 5000):
            with patch.dict(os.environ, {"YSKN_Q4_EXPERT_CACHE_MAX_SLOTS": bad}):
                with self.assertRaisesRegex(Qwen4Error, r"^Invalid YSKN_Q4_EXPERT_CACHE_MAX_SLOTS: 0 or 16\.\.65536$"):
                    engine(ElasticDll(status_rc=-4))
        for good in ("", "0", "16", "65536", " 2048", "\t+2048", "0016"):
            with patch.dict(os.environ, {"YSKN_Q4_EXPERT_CACHE_MAX_SLOTS": good}), engine(ElasticDll(status_rc=-4)) as eng:
                self.assertFalse(eng.elastic_expert_cache, good)

    def test_resize_and_refusal(self) -> None:
        with patch.dict(os.environ, ELASTIC), engine(ElasticDll()) as eng:
            self.assertEqual(eng.expert_cache_control(), {"capacity": 2048, "slots": 512, "mapped_bytes": 5120, "vram_bytes": 5127})
            self.assertEqual(eng.expert_cache_control(1024)["slots"], 1024)
            self.assertEqual(eng.vram_bytes, 10247)
            with self.assertRaises(KvReservationError):
                eng.expert_cache_control(2048)
            for bad in (15, -1, 65537, True, "512", 4096):
                with self.assertRaises(ValueError):
                    eng.expert_cache_control(bad)
            self.assertEqual(eng.expert_cache_control()["slots"], 1024)

    def test_engine_without_a_cache_still_loads(self) -> None:
        with patch.dict(os.environ, ELASTIC), engine(ElasticDll(status_rc=-4)) as eng:
            self.assertFalse(eng.elastic_expert_cache)

    def test_old_library_refuses_the_option(self) -> None:
        with patch.dict(os.environ, ELASTIC), self.assertRaisesRegex(Qwen4Error, "YSKN_Q4_EXPERT_CACHE_MAX_SLOTS"):
            engine(MockQwen4CDll())


class RouteTests(unittest.TestCase):
    def serve(self, eng):
        state = server.ApiState(server.ServerConfig(host="127.0.0.1", port=0, model_id="m"))
        state.runner = SimpleNamespace(engine=eng)
        httpd = server.bind(state)
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), th.join(timeout=3.0)))

        def post(body) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
            self.addCleanup(conn.close)
            conn.request("POST", "/v1/expert-cache", body=body if isinstance(body, str) else json.dumps(body),
                         headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, json.loads(r.read())

        return state, post

    def test_resizes_only_between_requests(self) -> None:
        with patch.dict(os.environ, ELASTIC), engine(ElasticDll()) as eng:
            state, post = self.serve(eng)
            self.assertEqual(post({}), (200, {"capacity": 2048, "slots": 512, "mapped_bytes": 5120, "vram_bytes": 5127}))
            with state.gen_lock:
                self.assertEqual(post({"slots": 1024})[0], 409)
            self.assertEqual(post({})[1]["slots"], 512)
            self.assertEqual(post({"slots": 1024})[1]["slots"], 1024)
            self.assertEqual(post({"slots": 2048})[0], 507)
            for bad in ({"slots": 0}, {"slots": 3}, {"slots": None}, {"slots": "512"}, {"slot": 512}, [], "{",
                        '{"slots": %s}' % ("9" * 5000)):
                self.assertEqual(post(bad)[0], 400, bad)
            self.assertEqual(post({})[1]["slots"], 1024)
            self.assertFalse(state.gen_lock.locked())
            state.sched = object()
            self.assertEqual(post({"slots": 512})[0], 409)

    def test_no_route_without_the_option(self) -> None:
        _, post = self.serve(SimpleNamespace(elastic_expert_cache=False))
        self.assertEqual(post({"slots": 512})[0], 404)


if __name__ == "__main__":
    unittest.main()
