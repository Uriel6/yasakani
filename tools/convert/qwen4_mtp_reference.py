#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""qwen4_mtp_reference.py - the MTP layer of Qwen4-35B-A3B in plain PyTorch on the CPU, to check the engine (experimental).

Row t takes the trunk state H_t (raw 4 x 2048, after the last layer) and the embedding of token t + 1, and predicts token
t + 2.  Weights are the official BF16 tensors; embedding and LM head are read from the trunk's .yskn file, so differences
against the engine come from the arithmetic of the layer and its quantisation only.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

import lnord_codec as lc

EPS = 1e-6


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1 + w)


class Trunk:
    """Embedding rows and the Q8 LM head of a trunk file."""

    def __init__(self, path):
        self.r = lc.Yqk4Reader(path)
        self.V, self.H = self.r.entries["embed.row"]["shape"]
        self.head = None

    def embed(self, ids):
        k = int(self.r.array("embed.meta_k", np.uint8)[0])
        ids = np.asarray(ids)
        row = self.r.array("embed.row", "<u4").reshape(self.V, -1)[ids]
        sc = self.r.array("embed.sc", "<u2")[ids]
        seed = int(self.r.meta.get("lnord", {}).get("sign_seed", lc.SIGN_SEED))
        return lc.decode_row_exact(np.ascontiguousarray(row), np.ascontiguousarray(sc), self.r.get_lut_u16(k),
                                   len(ids), self.H, k, False, seed, False, "cpu").float()

    def logits(self, x):
        if self.head is None:
            self.head = lc.dequant_q8_32(bytes(self.r.raw("lm_head.q")), bytes(self.r.raw("lm_head.s")), self.V, self.H)
        return x @ self.head.t()


class MtpLayer:
    def __init__(self, path):
        f = safe_open(path, "pt")
        self.w = {n[4:]: f.get_tensor(n).float() for n in f.keys() if ".experts." not in n}
        self.f = f
        self.gate_up = f.get_tensor("mtp.layers.0.mlp.experts.gate_up_proj")
        self.down = f.get_tensor("mtp.layers.0.mlp.experts.down_proj")

    def mix(self, prefix, h):
        w = self.w
        n = rms(h.view(-1, 4, 2048), w[prefix + "hc_norm.weight"].view(4, 2048)).reshape(-1, 8192)
        g = torch.sigmoid(F.silu(n @ w[prefix + "input_mix_weight_down.weight"].t() / 4) @
                          w[prefix + "input_mix_weight_up.weight"].t())
        x = (g * n).view(-1, 4, 2048).mean(1)
        inj = w.get(prefix + "block_inject_weight.weight")
        return x, None if inj is None else 2 * torch.sigmoid(n @ inj.t() / 4)

    @staticmethod
    def rope(x, pos):
        """x [N, heads, D]: the first 64 values are rotated."""
        inv = 1.0 / (1e7 ** (torch.arange(0, 64, 2).float() / 64))
        a = pos.float()[:, None] * inv
        c, s = torch.cat((a, a), -1).cos()[:, None], torch.cat((a, a), -1).sin()[:, None]
        r = x[..., :64]
        return torch.cat((r * c + torch.cat((-r[..., 32:], r[..., :32]), -1) * s, x[..., 64:]), -1)

    def attention(self, x, first):
        """Output rows first..N-1.  Above 2,048 tokens a row sees the best 512 complete groups of 4 plus the open group."""
        w, p, N = self.w, "layers.0.self_attn.", x.shape[0]
        pos = torch.arange(N)
        xq = x[first:]
        qg = (xq @ w[p + "q_proj.weight"].t()).view(-1, 16, 2, 256)
        q = self.rope(rms(qg[:, :, 0], w[p + "q_norm.weight"]), pos[first:])
        k = self.rope(rms((x @ w[p + "k_proj.weight"].t()).view(N, 2, 256), w[p + "k_norm.weight"]), pos)
        v = (x @ w[p + "v_proj.weight"].t()).view(N, 2, 256)
        iw = w[p + "indexer.index_qk_proj.weight"]
        iq = self.rope(rms((xq @ iw[:512].t()).view(-1, 4, 128), w[p + "indexer.q_layernorm.weight"]), pos[first:])
        G = N // 4
        ik = rms((x[:4 * G] @ iw[512:].t()).view(G, 4, 128).mean(1), w[p + "indexer.k_layernorm.weight"])
        ik = self.rope(ik[:, None], 4 * torch.arange(G))[:, 0]
        out = torch.empty(N - first, 4096)
        for i in range(N - first):
            t = first + i
            full = (t + 1) // 4
            if full > 512:
                score = torch.einsum("hd,gd->hg", iq[i], ik[:full]).relu().sum(0)
                g = score.topk(512).indices
                rows = torch.cat(((g[:, None] * 4 + torch.arange(4)).flatten(), torch.arange(4 * full, t + 1)))
            else:
                rows = torch.arange(t + 1)
            kk = k[rows].transpose(0, 1).repeat_interleave(8, 0)
            vv = v[rows].transpose(0, 1).repeat_interleave(8, 0)
            a = torch.softmax((q[i][:, None] @ kk.transpose(1, 2)) / math.sqrt(256), -1)
            out[i] = (a @ vv)[:, 0].reshape(-1)
        return (out * torch.sigmoid(qg[:, :, 1].reshape(-1, 4096))) @ w[p + "o_proj.weight"].t()

    def moe(self, x):
        w, p = self.w, "layers.0.mlp."
        prob = torch.softmax(x @ w[p + "gate.weight"].t(), -1)
        top, idx = prob.topk(8, -1)
        top = top / top.sum(-1, keepdim=True)
        y = torch.zeros_like(x)
        for e in idx.unique().tolist():
            r, c = torch.where(idx == e)
            g, u = (x[r] @ self.gate_up[e].float().t()).chunk(2, -1)
            y.index_add_(0, r, (F.silu(g) * u) @ self.down[e].float().t() * top[r, c, None])
        s = p + "shared_expert."
        sh = (F.silu(x @ w[s + "gate_proj.weight"].t()) * (x @ w[s + "up_proj.weight"].t())) @ w[s + "down_proj.weight"].t()
        return y + torch.sigmoid(x @ w[p + "shared_expert_gate.weight"].t()) * sh, idx

    def forward(self, H, emb_next, first=0):
        """H [N, 8192], emb_next [N, 2048] -> dict of the output rows first..N-1"""
        w = self.w
        hid = rms(H, w["pre_fc_norm_hidden.weight"]).view(-1, 4, 2048) @ w["fc_hidden.weight"].t()
        h = (hid + (rms(emb_next, w["pre_fc_norm_embedding.weight"]) @ w["fc_embedding.weight"].t())[:, None]).reshape(-1, 8192)
        x, inj = self.mix("layers.0.attn_hyper_connection.", h)
        y = self.attention(x, first)
        h2 = h[first:] + (y[:, None] * inj[first:, :, None]).reshape(-1, 8192)
        x2, inj2 = self.mix("layers.0.mlp_hyper_connection.", h2)
        y2, experts = self.moe(x2)
        h3 = h2 + (y2[:, None] * inj2[:, :, None]).reshape(-1, 8192)
        return {"input": h[first:], "attention": y, "state": h3, "experts": experts, "hidden": self.mix("hyper_connection_mixer.", h3)[0]}
