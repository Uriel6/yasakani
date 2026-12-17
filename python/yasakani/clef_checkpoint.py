# SPDX-License-Identifier: Apache-2.0
"""Local BF16 inference with the original Clef-2 language and vision weights."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn
from transformers import Qwen2VLImageProcessorPil, Qwen4MoeConfig, Qwen4MoeModel
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig


class _NgramRows(nn.Module):
    """Look up the released row shards in place instead of concatenating 38 GiB."""

    def __init__(self, table: nn.Embedding, parts: int):
        super().__init__()
        rows, remainder = divmod(table.num_embeddings, parts)
        if remainder:
            raise ValueError("Clef-2 n-gram table does not split into equal shards")
        self.rows = rows
        self.width = table.embedding_dim
        for i in range(parts):
            self.add_module(f"shard_{i}", nn.Embedding(rows, self.width, device="meta"))

    @property
    def weight(self):
        # Qwen4 queries .weight.device before issuing the lookup.
        return self.get_parameter("shard_0.weight")

    def forward(self, ids):
        flat = ids.flatten()
        groups = flat // self.rows
        output = self.weight.new_empty((flat.numel(), self.width))
        for group in groups.unique().tolist():
            positions = groups == group
            weight = self.get_parameter(f"shard_{group}.weight")
            output[positions] = nn.functional.embedding(flat[positions] % self.rows, weight)
        return output.view(*ids.shape, self.width)


class ClefCheckpoint:
    max_ctx = 16384

    def __init__(self, path: Path, device: str):
        backbone = Qwen4MoeConfig.from_pretrained(path, local_files_only=True)
        config = backbone.text_config
        if not isinstance(config, Qwen4MoeTextConfig):
            raise TypeError("expected a Qwen4 MoE text configuration")
        if (config.hidden_size, config.num_hidden_layers, config.vocab_size) != (2048, 40, 248320) or not config.ple_layer_ids:
            raise ValueError("expected Clef-2 Qwen4-35B-A3B text configuration")
        backbone._attn_implementation = "sdpa"
        with init_empty_weights():
            model = Qwen4MoeModel(backbone)
        for layer in config.ple_layer_ids:
            ple = model.language_model.layers[layer - 1].ple.ple_embedding
            ple.ngram_embedding = _NgramRows(ple.ngram_embedding, config.split_ngram_parts)

        # Assign both towers directly from the original shards. Skip the
        # generation-only MTP weights; the output matrix stays on CPU.
        index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = {}
        for key, filename in index["weight_map"].items():
            if key.startswith(("model.language_model.", "model.visual.")) or key == "lm_head.weight":
                if Path(filename).name != filename or not filename.endswith(".safetensors"):
                    raise ValueError(f"invalid checkpoint shard: {filename}")
                shards.setdefault(filename, []).append(key)
        weights = {}
        for filename, keys in shards.items():
            with safe_open(path / filename, framework="pt", device="cpu") as shard:
                for key in keys:
                    weights[key.removeprefix("model.")] = shard.get_tensor(key)
        self.output = weights.pop("lm_head.weight")
        if tuple(self.output.shape) != (config.vocab_size, config.hidden_size):
            raise ValueError("invalid Clef-2 output matrix")
        model.load_state_dict(weights, strict=True, assign=True)
        self.model = model.eval().requires_grad_(False)
        self.processor = Qwen2VLImageProcessorPil.from_pretrained(
            path, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 4194304}
        )
        self.device = device
        if device == "cuda":
            # Keep the large sparse lookup tables and the output rows on CPU.
            for name, module in model.named_modules():
                if ".ngram_embedding" not in name:
                    for parameter in module.parameters(recurse=False):
                        parameter.data = parameter.data.to(device)
                    for key, buffer in module.named_buffers(recurse=False):
                        setattr(module, key, buffer.to(device))

    @torch.inference_mode()
    def clef_features(self, ids, option_ids, visual=None):
        tokens = torch.tensor([ids], device=self.device)
        media = {}
        if visual is not None:
            media = {
                "pixel_values": visual.pixel_values.to(self.device),
                "image_grid_thw": visual.image_grid_thw.to(self.device),
                "mm_token_type_ids": (tokens == self.model.config.image_token_id).int(),
            }
        result = self.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                            use_cache=False, return_dict=True, **media)
        return result.last_hidden_state[0].float().cpu().numpy(), self.output[option_ids].float().numpy()

    def clef_pointer_scores(self, ids: list[int], spans: list[list[int]]):
        from ._clef_capture import capture

        return capture(self.model, self.device, ids, spans)
