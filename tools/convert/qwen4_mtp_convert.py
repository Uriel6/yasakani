#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""qwen4_mtp_convert.py - the multi-token-prediction (MTP) layer of Qwen4-35B-A3B as a small .yskn file (experimental).

    python qwen4_mtp_convert.py --source mtp.safetensors --out qwen4-mtp-k6.yskn --bits 6 --native libyskn_trellis.so

The file holds one full-attention decoder layer under the name "L40." (the engine loads it like a trunk layer), the two
input projections and their norms ("mtp.*") and the layer's own final mixer ("mtp.final_hc.*").  Embedding and LM head are
those of the trunk.  Dense tensors are Q8_32, the indexer projection stays BF16, as in the v2 profiles.  Routed experts are
LNORD codes searched WITHOUT calibration data (no Hessian, so no error feedback): the released trunk files are calibrated.
Runs with the CPU build of PyTorch; the search itself runs on the GPU through yskn_trellis_search_host.
"""
import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import lnord_codec as lc
from lnord_common import rotate_weight, sign_vectors

LAYER = "L40."
E, H, I = 256, 2048, 512


class HostSearch:
    """yskn_trellis_search_host with the call signature of trellis_search.NativeSearch, on CPU tensors."""

    def __init__(self, path):
        self.f = ctypes.CDLL(str(path)).yskn_trellis_search_host
        self.f.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int]
        self.f.restype = ctypes.c_int

    def __call__(self, z, feedback, table, K, taps):
        assert feedback is None and z.is_contiguous() and z.dtype == torch.float32 and z.shape[1] == lc.SEQ_WEIGHTS
        sym = torch.empty((z.shape[0], lc.STEPS), dtype=torch.int16)
        rc = self.f(K, 0, z.data_ptr(), None, table.data_ptr(), sym.data_ptr(), z.shape[0])
        if rc != 0:
            raise RuntimeError("yskn_trellis_search_host returned %d" % rc)
        return sym


def encode_experts(w, K, search, table, batch):
    """[E, R, C] BF16 -> (list of lno bytes, scales [E, R] uint16, relative squared error)"""
    n, R, C = w.shape
    si, so = (torch.from_numpy(a) for a in sign_vectors(C, R, seed=lc.SIGN_SEED))
    chunks, scales, num, den = [], np.empty((n, R), dtype="<u2"), 0.0, 0.0
    for e0 in range(0, n, batch):
        rot = torch.cat([rotate_weight(w[e].float(), si, so) for e in range(e0, min(n, e0 + batch))])
        sym, sc, q = lc.encode_matrix_lnord(rot, None, search, table, K=K)
        num += float(((rot - q).double() ** 2).sum())
        den += float((rot.double() ** 2).sum())
        for k in range(rot.shape[0] // R):
            chunks.append(lc.pack_lno_from_sym(sym[k * R:(k + 1) * R], K).tobytes())
            scales[e0 + k] = sc[k * R:(k + 1) * R]
    return chunks, scales, num / den


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, choices=(4, 6, 8), default=6, help="LNORD symbol bits of the routed experts")
    ap.add_argument("--native", required=True, help="library built from native/CMakeLists.txt")
    ap.add_argument("--batch", type=int, default=2, help="experts per search call (GPU memory)")
    a = ap.parse_args()
    t0 = time.time()
    f = safe_open(a.source, "pt")
    left = set(f.keys())

    def get(name):
        left.discard("mtp." + name)
        return f.get_tensor("mtp." + name)

    tables = lc.load_value_tables()
    table = lc.lut_to_torch_f32(tables[a.bits], device="cpu")
    search = HostSearch(a.native)
    w = lc.Yqk4Writer(Path(a.out), {
        "arch": "qwen4_35b_a3b_mtp", "hidden_size": H, "num_layers": 1, "layer_name": "L40", "hc_count": 4, "num_experts": E,
        "moe_intermediate": I, "rms_norm_eps": 1e-6, "sign_seed": lc.SIGN_SEED, "moe_bits": a.bits, "calibrated": False,
        "source": "Qwen/Qwen4-35B-A3B"})

    def norm(out, name):
        w.add_f32(out, 1.0 + get(name).float())

    def q8(out, *names):
        w.add_hc_linear(out, torch.cat([get(n) for n in names]), "q8_32")

    norm("mtp.norm_hidden", "pre_fc_norm_hidden.weight")
    norm("mtp.norm_embedding", "pre_fc_norm_embedding.weight")
    q8("mtp.fc_hidden", "fc_hidden.weight")
    q8("mtp.fc_embedding", "fc_embedding.weight")
    norm("mtp.final_hc.norm", "hyper_connection_mixer.hc_norm.weight")
    q8("mtp.final_hc.down", "hyper_connection_mixer.input_mix_weight_down.weight")
    q8("mtp.final_hc.up", "hyper_connection_mixer.input_mix_weight_up.weight")
    lp = "layers.0."
    for tag in ("attn", "mlp"):
        hp = lp + tag + "_hyper_connection."
        norm(f"{LAYER}{tag}_hc.norm", hp + "hc_norm.weight")
        q8(f"{LAYER}{tag}_hc.down", hp + "input_mix_weight_down.weight")
        w.add_bf16(f"{LAYER}{tag}_hc.inj", get(hp + "block_inject_weight.weight"))
        q8(f"{LAYER}{tag}_hc.up", hp + "input_mix_weight_up.weight")
    at = lp + "self_attn."
    q8(LAYER + "qsa.qkv", at + "q_proj.weight", at + "k_proj.weight", at + "v_proj.weight")
    w.add_bf16(LAYER + "qsa.idx_qk", get(at + "indexer.index_qk_proj.weight"))
    q8(LAYER + "qsa.o", at + "o_proj.weight")
    norm(LAYER + "qsa.q_norm", at + "q_norm.weight")
    norm(LAYER + "qsa.k_norm", at + "k_norm.weight")
    norm(LAYER + "qsa.iq_norm", at + "indexer.q_layernorm.weight")
    norm(LAYER + "qsa.ik_norm", at + "indexer.k_layernorm.weight")
    ml = lp + "mlp."
    w.add_bf16(LAYER + "moe.router", get(ml + "gate.weight"))
    q8(LAYER + "sh.gu", ml + "shared_expert.gate_proj.weight", ml + "shared_expert.up_proj.weight")
    q8(LAYER + "sh.down", ml + "shared_expert.down_proj.weight")
    w.add_f32(LAYER + "sh.gate", get(ml + "shared_expert_gate.weight").reshape(-1).float())
    err = {}
    for out, name, shape in (("moe.w13", "experts.gate_up_proj", (E, 2 * I, H)), ("moe.w2", "experts.down_proj", (E, H, I))):
        t = get(ml + name)
        assert tuple(t.shape) == shape, (name, t.shape)
        ch, sc, err[out] = encode_experts(t, a.bits, search, table, a.batch)
        w.add_lnord_experts(LAYER + out, ch, sc, *shape, a.bits)
        print("%s: relative error %.5f, %.0f s" % (out, err[out], time.time() - t0), flush=True)
    if left:
        raise SystemExit("source tensors not converted: %s" % sorted(left))
    r = w.finalize()
    r.update(relative_error=err, seconds=round(time.time() - t0, 1))
    print(json.dumps(r))


if __name__ == "__main__":
    main()
