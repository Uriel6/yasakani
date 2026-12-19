# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Offline ctypes tests for compact Qwen4 logit readout."""
import ctypes as C
import unittest

import numpy as np

try:
    from tests.test_qwen4_conv_cache import StateMockDll
    from tests.test_qwen4_pkg import MockQwen4CDll
except ImportError:
    from test_qwen4_conv_cache import StateMockDll
    from test_qwen4_pkg import MockQwen4CDll
from yasakani import qwen4_native as qnat


class TestQwen4LogitReadout(unittest.TestCase):
    def setUp(self):
        self.dll = StateMockDll()
        self.calls = []
        i32_ptr = C.POINTER(C.c_int32)
        f32_ptr = C.POINTER(C.c_float)

        @C.CFUNCTYPE(C.c_int32, C.c_void_p, i32_ptr, C.c_int32, f32_ptr)
        def selected(handle, ids, n, values):
            state = self.dll._get(handle)
            if not self.has_frontier(state):
                return qnat.STATUS_ERR_UNSUPPORTED
            selected_ids = [ids[i] for i in range(n)]
            self.calls.append(selected_ids)
            for i, token in enumerate(selected_ids):
                values[i] = state.logits[token]
            return qnat.STATUS_OK

        @C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_int32, i32_ptr, f32_ptr)
        def topk(handle, k, ids, values):
            state = self.dll._get(handle)
            self.calls.append(k)
            if not self.has_frontier(state):
                return qnat.STATUS_ERR_UNSUPPORTED
            for rank, token in enumerate(np.argsort(-state.logits, kind="stable")[:k]):
                ids[rank] = token
                values[rank] = state.logits[token]
            return qnat.STATUS_OK

        self.dll.yskn_q4_get_selected_logits = selected
        self.dll.yskn_q4_get_topk_logits = topk
        self.engine = self.open_engine(self.dll)

    def has_frontier(self, state):
        if state.pos > 0 and state.logits_pos == state.pos:
            return True
        self.dll._set_err(b"Frontier logits are unavailable")
        return False

    def assert_frontier_unavailable(self):
        for read in (self.engine.get_logits, lambda: self.engine.get_selected_logits([0]),
                     lambda: self.engine.get_topk_logits(1)):
            with self.assertRaises(qnat.Qwen4Error) as error:
                read()
            self.assertEqual(error.exception.status, qnat.STATUS_ERR_UNSUPPORTED)

    def assert_frontier_consistent(self):
        row = self.engine.get_logits()
        ids, values = self.engine.get_topk_logits(3)
        np.testing.assert_array_equal(ids, np.argsort(-row, kind="stable")[:3])
        np.testing.assert_array_equal(values, row[ids])
        np.testing.assert_array_equal(self.engine.get_selected_logits([ids[1], ids[0], ids[1]]),
                                      row[[ids[1], ids[0], ids[1]]])
        return row

    def open_engine(self, dll):
        engine = qnat.Qwen4Engine("model.yq4", "ple.ple8", lib=qnat.Qwen4NativeLib(cdll=dll))
        self.addCleanup(engine.close)
        return engine

    def test_selected_preserves_order_duplicates_and_dtype(self):
        self.engine.prefill([1])
        state = self.dll._get(self.engine._handle)
        state.logits[[0, -1]] = [0.25, 3.5]
        last = self.engine.vocab_size - 1
        ids = np.array([last, 7, 0, 7, last, 7], dtype=np.uint64)[::2]
        values = self.engine.get_selected_logits(ids)
        np.testing.assert_array_equal(values, np.array([3.5, 0.25, 3.5], dtype=np.float32))
        self.assertEqual(values.dtype, np.float32)
        self.assertEqual(self.calls, [[last, 0, last]])
        self.assertEqual(self.dll.stats["get_logits"], 0)

    def test_topk_return_order_and_types(self):
        self.engine.prefill([1])
        state = self.dll._get(self.engine._handle)
        state.logits.fill(-10)
        state.logits[[71, 2, 4]] = [7, 7, 1]
        ids, values = self.engine.get_topk_logits(np.int64(3))
        np.testing.assert_array_equal(ids, [2, 71, 4])
        np.testing.assert_array_equal(values, [7, 7, 1])
        self.assertEqual(ids.dtype, np.int32)
        self.assertEqual(values.dtype, np.float32)
        self.assertEqual(self.calls, [3])
        self.assertEqual(self.dll.stats["get_logits"], 0)

    def test_invalid_args_do_not_reach_ctypes(self):
        selected_inputs = ([], [[0]], [1.5], [-1], [self.engine.vocab_size], [2**32], [2**64 - 1],
                           np.zeros(self.engine.vocab_size + 1, dtype=np.int32))
        for ids in selected_inputs:
            with self.assertRaises(qnat.Qwen4Error):
                self.engine.get_selected_logits(ids)
        for k in (-1, 0, 65, 2**32 + 1, 1.5, "1", True, False):
            with self.subTest(k=k), self.assertRaises(qnat.Qwen4Error):
                self.engine.get_topk_logits(k)
        self.assertEqual(self.calls, [])

    def test_native_error_and_closed_engine(self):
        self.assert_frontier_unavailable()
        self.engine.close()
        with self.assertRaisesRegex(qnat.Qwen4Error, "closed"):
            self.engine.get_selected_logits([0])

    def test_missing_logits_do_not_discard_a_valid_conversation(self):
        for read in (self.engine.get_logits, lambda: self.engine.get_selected_logits([0]),
                     lambda: self.engine.get_topk_logits(1)):
            with self.subTest(read=read):
                self.engine.reset()
                self.engine.prefill([8, 21, 34])
                self.assertTrue(self.engine.truncate(2))
                with self.assertRaises(qnat.Qwen4Error) as error:
                    read()
                self.assertEqual(error.exception.status, qnat.STATUS_ERR_UNSUPPORTED)
                self.assertTrue(self.engine.keep_after_disconnect())
                self.assertEqual(self.engine.fed_ids, (8, 21))
                self.engine.step(34)
                self.assert_frontier_consistent()

    def test_rollback_restore_reset_and_recovery(self):
        ids = [8, 21, 34]
        prediction = self.engine.prefill(ids)
        expected = self.assert_frontier_consistent()
        present = self.engine.host_buffer(self.engine.state_bytes())
        self.addCleanup(present.free)
        n_present = self.engine.save_state(present)
        self.assertTrue(self.engine.truncate(2))
        self.assert_frontier_unavailable()
        missing = self.engine.host_buffer(self.engine.state_bytes())
        self.addCleanup(missing.free)
        n_missing = self.engine.save_state(missing)
        self.engine.step(ids[-1])
        np.testing.assert_array_equal(self.assert_frontier_consistent(), expected)
        self.engine.restore_state(missing, n_missing, ids[:-1], None)
        self.assert_frontier_unavailable()
        self.engine.restore_state(present, n_present, ids, prediction)
        np.testing.assert_array_equal(self.assert_frontier_consistent(), expected)
        self.engine.reset()
        self.assert_frontier_unavailable()
        self.engine.prefill(ids)
        np.testing.assert_array_equal(self.assert_frontier_consistent(), expected)

    def test_restore_refusal_preserves_frontier_and_partial_failure_clears_it(self):
        ids = [2, 4, 6]
        prediction = self.engine.prefill(ids)
        expected = self.assert_frontier_consistent()
        saved = self.engine.host_buffer(self.engine.state_bytes())
        self.addCleanup(saved.free)
        size = self.engine.save_state(saved)
        with self.assertRaises(qnat.Qwen4Error) as refused:
            self.engine.restore_state(saved, size - 1, ids, prediction)
        self.assertEqual(refused.exception.status, qnat.STATUS_ERR_FORMAT)
        np.testing.assert_array_equal(self.assert_frontier_consistent(), expected)
        self.dll.fail_restore_code = qnat.STATUS_ERR_CUDA
        with self.assertRaises(qnat.Qwen4Error) as failed:
            self.engine.restore_state(saved, size, ids, prediction)
        self.assertEqual(failed.exception.status, qnat.STATUS_ERR_CUDA)
        self.assertEqual(self.engine.fed_ids, ())
        self.assertEqual(self.engine.position(), 0)
        self.assert_frontier_unavailable()
        self.engine.prefill(ids)
        np.testing.assert_array_equal(self.assert_frontier_consistent(), expected)

    def test_older_library_loads_without_readout_symbols(self):
        legacy = self.open_engine(MockQwen4CDll())
        with self.assertRaisesRegex(qnat.Qwen4Error, "does not export yskn_q4_get_selected_logits"):
            legacy.get_selected_logits([0])
        with self.assertRaisesRegex(qnat.Qwen4Error, "does not export yskn_q4_get_topk_logits"):
            legacy.get_topk_logits(1)
