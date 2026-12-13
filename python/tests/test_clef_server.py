# SPDX-License-Identifier: Apache-2.0
"""Exercise the real HTTP handler without loading any model weights."""
import http.client
import importlib.util
import json
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from yasakani.clef_pointer import ClefPointer
from yasakani.server import ApiState, ServerConfig, bind

from tests.test_clef_pointer import FakeEngine, FakeTokenizer, _write_head


@unittest.skipUnless(importlib.util.find_spec("regex"), "requires the 'regex' package")
class PointerServerTests(unittest.TestCase):
    def __init__(self, methodName="runTest"):
        super().__init__(methodName)
        cfg = ServerConfig(port=0, model_id="Cloudflare/clef-2")
        cfg.decisions_only = True
        self.engine = FakeEngine()
        self.state = ApiState(cfg)
        self.runner = SimpleNamespace(
            engine=self.engine, tok=FakeTokenizer(), pointer=None, vision=None,
        )
        self.body = {"state": "NT$1,800", "fields": {"price": {"type": "number"}}}

    def setUp(self):
        runner = patch.object(self.state, "runner", self.runner)
        runner.start()
        self.addCleanup(runner.stop)
        httpd = bind(self.state)
        self.runner.port = httpd.server_port
        self.addCleanup(httpd.server_close)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(httpd.shutdown)

    def enable(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.runner.pointer = ClefPointer(_write_head(tmp))

    def request(self, route, status, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.runner.port, timeout=5)
        try:
            conn.request("GET" if body is None else "POST", "/v1/" + route,
                         None if body is None else json.dumps(body),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = json.loads(response.read())
            self.assertEqual(response.status, status, data)
            return data
        finally:
            conn.close()

    def test_disabled_keeps_decisions_only(self):
        self.assertNotIn("extraction", self.request("models", 200)["data"][0])
        self.request("clairic", 404, self.body)
        self.request("extract", 404, self.body)
        self.assertEqual(self.engine.calls, [])

    def test_single_prefill_and_span(self):
        self.enable()
        self.assertEqual(self.request("models", 200)["data"][0]["extraction"]["head"], "pointer-v2")
        data = self.request("clairic", 200, dict(self.body, options={"return_state_text": True}))
        self.assertEqual(data["state_text"], self.body["state"])
        self.assertEqual(data["answers"]["price"]["value"], 1800)
        start, stop = data["answers"]["price"]["source_span"]
        self.assertEqual([start, stop], [0, 8])
        self.assertEqual(data["state_text"][start:stop], "NT$1,800")
        self.assertEqual(data["usage"]["passes"], 1)
        self.assertEqual(data["usage"]["input_tokens"], len(self.engine.calls[0][0]))
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(self.request("extract", 200, self.body)["answers"], data["answers"])

    def test_no_generation_or_nonliteral_options(self):
        self.enable()
        self.request("chat/completions", 404, {})
        self.request("clairic", 400, dict(self.body, reference_date="2026-12-13"))
        self.request("clairic", 400, dict(self.body, fields={"age": {"type": "duration"}}))
        self.request("clairic", 404, dict(self.body, model="wrong"))
        self.request("clairic", 422, dict(self.body, fields={"f": {"type": "text", "null_threshold": 2}}))
        self.assertEqual(self.engine.calls, [])
