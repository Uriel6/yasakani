# SPDX-License-Identifier: Apache-2.0
"""Compare the selected Clef taps with a dense attention oracle on CPU."""
import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np


def _has_clef_taps_deps() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    try:
        return importlib.util.find_spec("transformers.models.qwen4_moe.modeling_qwen4_moe") is not None
    except ModuleNotFoundError:
        return False


@unittest.skipUnless(
    _has_clef_taps_deps(),
    "requires clef-full (torch and transformers with qwen4_moe)",
)
class TestClefTaps(unittest.TestCase):
    def test_grouped_scores_and_hook_cleanup(self):
        import torch
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
        )
        from yasakani._clef_capture import capture

        expected = []
        gen = torch.Generator().manual_seed(43)

        class Attention(torch.nn.Module):
            def __init__(self, index):
                super().__init__()
                self.layer_idx = index
                self.num_key_value_groups = 8
                self.scaling = 1 / 16
                self.q_norm = torch.nn.LayerNorm(256)
                self.k_norm = torch.nn.LayerNorm(256)

            def forward(self, hidden_states, position_embeddings):
                query = self.q_norm(hidden_states).transpose(1, 2)
                key = self.k_norm(hidden_states[:, :, :2]).transpose(1, 2)
                q, k = apply_rotary_pos_emb(query, key, *position_embeddings)
                full = q @ k.repeat_interleave(8, dim=1).transpose(-1, -2)
                expected.append(full[0, :, [6, 7, 8, 9, 12, 13, 14, 15], 1:5] / 16)

        class Backbone:
            def __init__(self):
                self.fail = False
                self.attention = [Attention(i) for i in range(3, 40, 4)]
                layers: list[SimpleNamespace | None] = [None] * 40
                for attn in self.attention:
                    layers[attn.layer_idx] = SimpleNamespace(self_attn=attn)
                self.language_model = SimpleNamespace(layers=layers)

            def __call__(self, input_ids, **kwargs):
                for attn in self.attention:
                    size = input_ids.size(1)
                    hidden = torch.randn((1, size, 16, 256), generator=gen)
                    angles = torch.randn((1, size, 64), generator=gen)
                    attn(hidden, position_embeddings=(angles.cos(), angles.sin()))
                    if self.fail:
                        raise RuntimeError("injected interruption")

        model = Backbone()
        spans = [[1, 5], [6, 10], [12, 16]]
        ids = list(range(16))
        got = capture(model, "cpu", ids, spans)
        self.assertEqual(got.shape, (160, 2, 4, 4))
        self.assertEqual(got.dtype, np.float32)
        self.assertTrue(got.flags.c_contiguous)
        oracle = torch.cat(expected).reshape(160, 2, 4, 4)
        torch.testing.assert_close(torch.from_numpy(got), oracle)
        model.fail = True
        with self.assertRaisesRegex(RuntimeError, "injected"):
            capture(model, "cpu", ids, spans)
        for attn in model.attention:
            for module in (attn, attn.q_norm, attn.k_norm):
                self.assertFalse(module._forward_hooks)
        for bad in ([], [[1, 5], [4, 8]], [[1, 5], [9, 11]], [[1, 5], [13, 17]]):
            with self.assertRaises(ValueError):
                capture(model, "cpu", ids, bad)
