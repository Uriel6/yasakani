# SPDX-License-Identifier: Apache-2.0
"""Bounded, per-request readout of the actual Qwen4-MoE normalized Q/K tensors."""
from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import numpy as np
import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

from .clef_pointer import (
    FULL_ATTENTION_LAYERS,
    HEADS_PER_LAYER,
    MAX_CONTEXT_TOKENS,
    MAX_FIELDS,
    MAX_SOURCE_TOKEN_FIELDS,
    TAPS,
)


@torch.inference_mode()
def capture(model: Any, device: str, ids: list[int], spans: list[list[int]]) -> np.ndarray:
    """Capture only the source and field taps for one serialized prefill."""
    fields = len(spans) - 1
    if not 1 <= fields <= MAX_FIELDS or not 1 <= len(ids) <= MAX_CONTEXT_TOKENS:
        raise ValueError("invalid Clef pointer dimensions")
    first, stop = spans[0]
    width = stop - first
    if not 0 <= first < stop <= len(ids) or width * fields > MAX_SOURCE_TOKEN_FIELDS:
        raise ValueError("invalid Clef pointer source span")
    positions = []
    last = stop
    for start, end in spans[1:]:
        if start < last or end - start != TAPS or end > len(ids):
            raise ValueError("expected ordered four-token Clef pointer queries")
        positions.extend(range(start, end))
        last = end

    tokens = torch.tensor([ids], device=device)
    taps = torch.tensor(positions, device=device)
    shape = (HEADS_PER_LAYER, fields, TAPS, width)
    output = np.empty((len(FULL_ATTENTION_LAYERS), *shape), dtype=np.float32)
    # One layer at a time, at most 8 MiB. Avoid a pageable GPU-to-host copy on GB10.
    stage = torch.empty(shape, dtype=torch.float32, pin_memory=tokens.is_cuda)
    captured = 0
    query = key = None

    def take_query(module: Any, args: tuple[Any, ...], normalized: torch.Tensor) -> None:
        nonlocal query
        query = normalized.index_select(1, taps).transpose(1, 2)

    def take_key(module: Any, args: tuple[Any, ...], normalized: torch.Tensor) -> None:
        nonlocal key
        key = normalized[:, first:stop].transpose(1, 2)

    def readout(attn: Any, args: tuple[Any, ...], kwargs: dict[str, Any], result: Any) -> None:
        nonlocal query, key, captured
        if query is None or key is None or attn.layer_idx != FULL_ATTENTION_LAYERS[captured]:
            raise RuntimeError("missing or misordered Clef attention taps")
        cos, sin = args[1] if len(args) > 1 else kwargs["position_embeddings"]
        q = apply_rotary_pos_emb(query, None, cos.index_select(1, taps), sin.index_select(1, taps))
        k = apply_rotary_pos_emb(key, None, cos[:, first:stop], sin[:, first:stop])
        if not isinstance(q, torch.Tensor) or not isinstance(k, torch.Tensor):
            raise TypeError("expected separate rotated Clef query and key tensors")
        # Each group of eight query heads shares one key head. Do not expand
        # the keys, construct the full attention matrix or apply a causal mask.
        grouped = q[0].float().unflatten(0, (k.size(1), attn.num_key_value_groups))
        scores = torch.einsum("kgtd,ksd->kgts", grouped, k[0].float()) * attn.scaling
        stage.copy_(scores.reshape(shape))
        output[captured] = stage.numpy()
        captured += 1
        query = key = None

    with ExitStack() as stack:
        for idx in FULL_ATTENTION_LAYERS:
            attn = model.language_model.layers[idx].self_attn
            stack.callback(attn.q_norm.register_forward_hook(take_query).remove)
            stack.callback(attn.k_norm.register_forward_hook(take_key).remove)
            stack.callback(attn.register_forward_hook(readout, with_kwargs=True).remove)
        model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False, return_dict=True)
    if captured != len(FULL_ATTENTION_LAYERS) or not np.isfinite(output).all():
        raise RuntimeError("missing or nonfinite Clef pointer scores")
    return output.reshape(-1, fields, TAPS, width)
