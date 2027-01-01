#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""qwen4_mtp_compare.py - compare the drafts the engine dumped (qwen4_cli --bench-mtp, dump_dir) with the PyTorch reference.

Prints one JSON line per dump: cosine of the LM head input per round, and how often both pick the same draft.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from qwen4_mtp_reference import MtpLayer, Trunk


def compare(prefix, trunk, layer):
    def load(name, dtype):
        return np.fromfile(f"{prefix}.{name}", dtype)
    H = torch.from_numpy(load("H.f32", "<f4").reshape(-1, 8192))
    ids, pos, nxt, draft = (load(f"{n}.i32", "<i4") for n in ("ids", "pos", "next", "draft"))
    hidden = torch.from_numpy(load("hidden.f32", "<f4").reshape(-1, 2048))
    rows = int(pos[-1]) + 1
    tokens = np.append(ids, nxt[-1])
    if len(ids) != len(H) or not (tokens[pos + 1] == nxt).all():
        raise SystemExit(f"{prefix}: the dump does not describe one sequence")
    first = int(pos[0])
    ref = layer.forward(H[:rows], trunk.embed(tokens[1:rows + 1]), first=first)["hidden"][torch.from_numpy(pos - first).long()]
    cos = torch.cosine_similarity(ref, hidden, dim=-1).numpy()
    same = trunk.logits(ref).argmax(-1).numpy() == draft
    return {"dump": Path(prefix).name, "rounds": len(pos), "cos_first": float(cos[0]), "cos_median": float(np.median(cos)),
            "cos_min": float(cos.min()), "same_draft": float(same.mean())}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--trunk", required=True)
    a.add_argument("--mtp", required=True, help="official mtp.safetensors")
    a.add_argument("dumps", nargs="+", help="DIR/PROMPT_NAME, without the .H.f32 suffix")
    a = a.parse_args()
    trunk, layer = Trunk(a.trunk), MtpLayer(a.mtp)
    with torch.inference_mode():
        for d in a.dumps:
            print(json.dumps(compare(d, trunk, layer)), flush=True)


if __name__ == "__main__":
    main()
