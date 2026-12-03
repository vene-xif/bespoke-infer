#!/usr/bin/env python3
"""CPU-only oracle for the DFly2-KV drafter (spec_dfly2_kv_integration.md §6.1).

NumPy forward implementation of `reference_model.py::I2MDFly2DraftModel.draft_one_block`
and `reference_kernels.py`, driven by the same 71 tensors the engine sees: the BF16
safetensors checkpoint, the converted GGUF (F32 / Q8_0 / IQ4_NL), or deterministic
synthetic tensors of the exact source shapes. It never imports engine code and never
touches a GPU.

`--check-upstream` imports the pinned upstream sources, loads the *identical* f32
weights into the upstream torch modules, and compares every stage (3 layer outputs,
final norm, 8 correction slots, softcapped logits) plus greedy ids and the scalar
kernel fixtures (RMSNorm, L2 clip, tau pos+1, gate/sink, intra-bias index).
`--check-upstream` needs a CPU-only torch importable by this interpreter (e.g. via
PYTHONPATH); the NumPy-only forward path needs no torch.

Examples:
  dfly2kv_ref.py --check-upstream                     # default GGUF vs upstream
  dfly2kv_ref.py --st /mnt/dura/models/inkling2/dfly2-src --ctx 0,7,8191,8192
  dfly2kv_ref.py --synthetic --check-upstream --quick
"""
import argparse
import importlib.util
import json
import os
import struct
import sys

import numpy as np

# Exact upstream hyperparameters (reference_model.py I2MDFly2Config).
D, FF, LAYERS, QH, KVH, DH = 2304, 8192, 3, 24, 8, 128
DR, RE, WIN, BS = 16, 1024, 1024, 8
EPS = 1e-6
QL2 = 16.0 * np.sqrt(2.0)
REL_CLIP, FLOOR, ALPHA, CAP = 8.0, 8192, 0.1, 30.0
SCALE = 1.0 / np.sqrt(DH)
V_VALID, V_PAD = 200058, 201024

VF32, VF16, VQ8_0, VIQ4_NL = 0, 1, 8, 20
GGUF_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                    1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)

HERE = os.path.dirname(os.path.abspath(__file__))


def import_torch():
    try:
        import torch
        return torch
    except ModuleNotFoundError as e:
        raise SystemExit('--check-upstream needs a CPU-only torch install; '
                         'run with PYTHONPATH=<torch-site-packages> python3 engine/tools/dfly2kv_ref.py --check-upstream') from e


# ---------------------------------------------------------------------------
# Weight containers. Conventions are the converter's (todfly2kv_gguf.py):
# GGUF dims fastest-first (reversed source shape), F32 arrays keep source C order,
# Q8_0 / IQ4_NL rows are output rows with 32-wide contiguous input blocks.
# ---------------------------------------------------------------------------
def bf16_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def dequant_q8(raw, rows, cols):
    nb = cols // 32
    a = np.frombuffer(raw, dtype=np.uint8, count=rows * nb * 34).reshape(rows, nb, 34)
    sc = np.ascontiguousarray(a[:, :, :2]).view(np.float16).astype(np.float32).reshape(rows, nb)
    q = np.ascontiguousarray(a[:, :, 2:]).view(np.int8).reshape(rows, nb, 32)
    return (q * sc[:, :, None]).astype(np.float32).reshape(rows, cols)


def dequant_iq4(raw, rows, cols):
    nb = cols // 32
    a = np.frombuffer(raw, dtype=np.uint8, count=rows * nb * 18).reshape(rows, nb, 18)
    d = np.ascontiguousarray(a[:, :, :2]).view(np.float16).astype(np.float32).reshape(rows, nb)
    q = a[:, :, 2:]
    v = np.empty((rows, nb, 32), dtype=np.float32)
    v[:, :, :16] = KVALUES[q & 15]
    v[:, :, 16:] = KVALUES[q >> 4]
    return (d[:, :, None] * v).astype(np.float32).reshape(rows, cols)


class SafeTensors:
    def __init__(self, directory):
        self.f = open(os.path.join(directory, 'model.safetensors'), 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def get(self, name):
        v = self.hdr[name]
        a, b = v['data_offsets']
        self.f.seek(self.base + a)
        return bf16_to_f32(np.frombuffer(self.f.read(b - a), dtype=np.uint16)).reshape(v['shape'])


def read_gguf(path):
    with open(path, 'rb') as f:
        blob = f.read()
    if blob[:4] != b'GGUF' or struct.unpack_from('<I', blob, 4)[0] != 3:
        raise ValueError(f'{path}: not GGUF v3')
    nt, nkv = struct.unpack_from('<QQ', blob, 8)
    o = 24

    def rd(ty):
        nonlocal o
        if ty == 8:
            n = struct.unpack_from('<Q', blob, o)[0]
            o += 8
            v = blob[o:o + n].decode('utf-8')
            o += n
            return v
        if ty == 9:
            at, n = struct.unpack_from('<IQ', blob, o)
            o += 12
            return [rd(at) for _ in range(n)]
        sz = GGUF_SZ[ty]
        b = blob[o:o + sz]
        o += sz
        if ty in (4, 5, 10, 11, 0, 1, 2, 3):
            return int.from_bytes(b, 'little')
        if ty == 6:
            return struct.unpack('<f', b)[0]
        if ty == 7:
            return bool(b[0])
        raise ValueError(f'unknown metadata type {ty}')

    meta = {}
    for _ in range(nkv):
        n = struct.unpack_from('<Q', blob, o)[0]
        o += 8
        k = blob[o:o + n].decode('utf-8')
        o += n
        ty = struct.unpack_from('<I', blob, o)[0]
        o += 4
        meta[k] = rd(ty)
    infos = {}
    for _ in range(nt):
        n = struct.unpack_from('<Q', blob, o)[0]
        o += 8
        name = blob[o:o + n].decode('utf-8')
        o += n
        nd = struct.unpack_from('<I', blob, o)[0]
        o += 4
        dims = struct.unpack_from('<' + 'Q' * nd, blob, o)
        o += 8 * nd
        dt, off = struct.unpack_from('<IQ', blob, o)
        o += 12
        infos[name] = (tuple(dims), dt, off)
    align = meta.get('general.alignment', 64)
    data = (o + align - 1) // align * align
    return meta, {k: (d, t, data + off) for k, (d, t, off) in infos.items()}, blob


def load_gain(path):
    """token_embd_norm.weight from a target GGUF; embed_normalized applies this gain."""
    _, infos, blob = read_gguf(path)
    if 'token_embd_norm.weight' not in infos:
        raise ValueError(f'{path}: token_embd_norm.weight missing')
    dims, dt, off = infos['token_embd_norm.weight']
    if dt != VF32 or int(np.prod(dims)) != D:
        raise ValueError(f'{path}: token_embd_norm.weight must be F32 [{D}]')
    return np.frombuffer(blob, dtype='<f4', count=D, offset=off).astype(np.float32)


def load_spec():
    """Reuse the converter's tensor map as the single source of truth for names/shapes."""
    path = os.path.join(HERE, 'todfly2kv_gguf.py')
    spec = importlib.util.spec_from_file_location('todfly2kv_gguf', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, mod.tensor_spec('iq4_nl', 'high')


class Weights:
    def __init__(self, path, tensor_spec, synthetic=False):
        self.spec = tensor_spec
        self.src = {gg: src for gg, src, _, _, _ in tensor_spec}
        self.shape = {gg: shape for gg, _, _, _, shape in tensor_spec}
        self.cache = {}
        self.synthetic = synthetic
        if synthetic:
            self.rng = np.random.default_rng(0xDF12A2)
        elif os.path.isdir(path):
            self.kind = 'st'
            self.st = SafeTensors(path)
        else:
            self.kind = 'gguf'
            self.meta, self.infos, self.blob = read_gguf(path)
            if self.meta.get('dflash.variant') != 'dfly2kv':
                raise ValueError(f'{path}: dflash.variant is not dfly2kv')
            missing = [gg for gg in self.src if gg not in self.infos]
            if missing:
                raise ValueError(f'{path}: missing tensors: {missing}')

    def __getitem__(self, gg):
        if gg in self.cache:
            return self.cache[gg]
        if self.synthetic:
            scale = 0.02 if len(self.shape[gg]) == 2 else 0.05
            a = (self.rng.standard_normal(self.shape[gg]) * scale).astype(np.float32)
        elif self.kind == 'st':
            a = self.st.get(self.src[gg]).astype(np.float32)
        else:
            dims, dt, off = self.infos[gg]
            if dt == VF32:
                # GGUF dims are fastest-first; the converter writes F32 in SOURCE C order, so
                # restore the source shape directly. reshape(dims).T scrambles 2-D tables.
                a = np.frombuffer(self.blob, dtype='<f4', count=int(np.prod(dims)),
                                  offset=off).reshape(tuple(reversed(dims))).astype(np.float32)
            elif dt == VF16:
                a = np.frombuffer(self.blob, dtype='<f2', count=int(np.prod(dims)),
                                  offset=off).astype(np.float32).reshape(tuple(reversed(dims)))
            elif dt == VQ8_0:
                rows = int(np.prod(dims[1:]))
                cols = dims[0]
                a = dequant_q8(self.blob[off:off + rows * (cols // 32) * 34], rows, cols)
            elif dt == VIQ4_NL:
                rows = int(np.prod(dims[1:]))
                cols = dims[0]
                a = dequant_iq4(self.blob[off:off + rows * (cols // 32) * 18], rows, cols)
            else:
                raise ValueError(f'{gg}: unsupported GGUF dtype {dt}')
        self.cache[gg] = a
        return a

    def layer(self, i, name):
        return self[f'blk.{i}.{name}.weight']

    def matrix(self, i, name):
        return self[f'blk.{i}.{name}.weight']


# ---------------------------------------------------------------------------
# Exact kernel definitions (reference_kernels.py:260-393), f32 NumPy.
# ---------------------------------------------------------------------------
def rms(x, gain=None, eps=EPS):
    xf = np.asarray(x, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps))
    y = (xf * inv).astype(np.float32)
    if gain is not None:
        y = (y * np.asarray(gain, dtype=np.float32)).astype(np.float32)
    return y


def l2_clip(x, scale=None, thresh=QL2, tau=None):
    xf = np.asarray(x, dtype=np.float32)
    if scale is not None:
        xf = (xf * np.asarray(scale, dtype=np.float32)).astype(np.float32)
    n = np.linalg.norm(xf, axis=-1, keepdims=True).astype(np.float32)
    y = (xf * np.minimum(thresh / (n + np.float32(EPS)), 1.0)).astype(np.float32)
    if tau is not None:
        y = (y * np.asarray(tau, dtype=np.float32)[:, None, None]).astype(np.float32)
    return y


def tau_at(pos, floor=FLOOR, alpha=ALPHA):
    """reference_kernels._compute_log_scaling_tau: uses pos+1, not pos."""
    p = np.asarray(pos, dtype=np.float32)
    return (np.float32(1.0) + np.float32(alpha) * np.log(np.maximum((p + np.float32(1.0)) / np.float32(floor), np.float32(1.0)))).astype(np.float32)


def gate_sink(ao, gate, lse, sink):
    y = (np.asarray(ao, dtype=np.float32) / (1.0 + np.exp(-np.asarray(gate, dtype=np.float32)))).astype(np.float32)
    z = 1.0 / (1.0 + np.exp(-(np.asarray(lse, dtype=np.float32) - np.asarray(sink, dtype=np.float32))))
    return (y * z[..., None]).astype(np.float32)


def logaddexp(a, b):
    return np.logaddexp(a, b).astype(np.float32)


def softmax_last(x):
    """Returns (probabilities, natural-log lse)."""
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    s = np.sum(e, axis=-1, keepdims=True)
    return (e / s).astype(np.float32), (m[..., 0] + np.log(s[..., 0])).astype(np.float32)


def rel_l2(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


# ---------------------------------------------------------------------------
# Forward oracle. kvs[i] = {'k': [n,8,128], 'v': [n,8,128], 'start': absolute pos of row 0}
# ---------------------------------------------------------------------------
def make_fixtures(seed=0xDF12A2, ctx_len=7, nvocab=128):
    rng = np.random.default_rng(seed)
    head = (rng.standard_normal((nvocab, D)) * 0.02).astype(np.float32)
    table = (rng.standard_normal((nvocab, D)) * 0.05).astype(np.float32)
    kvs = []
    for _ in range(LAYERS):
        kvs.append({'k': (rng.standard_normal((ctx_len, KVH, DH)) * 0.04).astype(np.float32),
                    'v': (rng.standard_normal((ctx_len, KVH, DH)) * 0.04).astype(np.float32),
                    'start': 0})
    return head, table, kvs


def embed_norm(ids, table, gain=None):
    """Target `embed_normalized`: unit RMSNorm, times token_embd_norm.weight when supplied."""
    e = table[np.asarray(ids, dtype=np.int64)]
    return rms(e, gain)


def kv_rows(kv, lo, hi):
    """Absolute positions [lo, hi) -> (k, v) arrays; out-of-cache positions return empty."""
    a, b = max(lo, kv['start']), min(hi, kv['start'] + len(kv['k']))
    if b <= a:
        return kv['k'][:0], kv['v'][:0], np.empty((0,), dtype=np.int64)
    js = np.arange(a, b, dtype=np.int64)
    return kv['k'][a - kv['start']:b - kv['start']], kv['v'][a - kv['start']:b - kv['start']], js


def context_attn(q, rel, kv, p0, s, local, sink=None, gate=None):
    """Sheared-relative-bias context read over target KV; returns (ao[24,128], lse[24], stage)."""
    n = len(q)
    ao = np.zeros((n, DH), dtype=np.float32)
    lse = np.full((n,), -np.inf, dtype=np.float32)
    for h in range(n):
        lo = max(0, p0 + s - ((WIN - 1) if local else 1 << 30))
        k, v, js = kv_rows(kv, lo, p0 + s)
        if len(js):
            kh = k[:, h // 3, :]
            sc = (kh @ q[h]) * np.float32(SCALE)
            d = p0 + s - js
            in_rel = (d >= 0) & (d < RE)
            add = np.zeros_like(sc)
            add[in_rel] = rel[h, d[in_rel]]
            sc = (sc + add).astype(np.float32)
            probs, lse[h] = softmax_last(sc)
            ao[h] = (probs @ v[:, h // 3, :]).astype(np.float32)
    return ao, lse


def stage_b_layer(w, i, h, tau, p0, kvs, stages):
    kvh = 8
    xn = rms(h, w.layer(i, 'attn_norm'))
    q_raw = (xn @ w.layer(i, 'attn_q').T).reshape(BS, QH, DH)
    r_raw = (xn @ w.layer(i, 'attn_r').T).reshape(BS, QH, DR)
    gate = (xn @ w.layer(i, 'attn_gate').T).reshape(BS, QH, DH)
    sink = (xn @ w.layer(i, 'attn_sink').T).reshape(BS, QH)
    kd = l2_clip((xn @ w.layer(i, 'attn_k').T).reshape(BS, kvh, DH), thresh=QL2)
    vd = rms((xn @ w.layer(i, 'attn_v').T).reshape(BS, kvh, DH))
    use_tau = tau if i == 1 else None
    q = l2_clip(q_raw, w.matrix(i, 'attn_q_scale'), QL2, use_tau)
    r = l2_clip(r_raw, w.matrix(i, 'attn_r_scale'), REL_CLIP, use_tau)
    rel = np.matmul(r, w.matrix(i, 'attn_rel_proj')).astype(np.float32)  # [8,24,1024]
    ibias = w.matrix(i, 'intra_rel_bias')  # [24,31]

    ao = np.zeros((BS, QH, DH), dtype=np.float32)
    lse = np.zeros((BS, QH), dtype=np.float32)
    # CPU fallback of I2MKVSharedAttention (is_serving=True): joint softmax over [ctx | block].
    for s in range(BS):
        lo = max(0, p0 + s - (WIN - 1)) if i in (0, 2) else 0
        k, v, js = kv_rows(kvs[i], lo, p0 + s)
        nctx = len(js)
        for hh in range(QH):
            g = hh // 3
            parts = []
            if nctx:
                sc_ctx = (k[:, g, :] @ q[s, hh]) * np.float32(SCALE)
                d = p0 + s - js
                in_rel = (d >= 0) & (d < RE)
                add = np.zeros_like(sc_ctx)
                add[in_rel] = rel[s, hh, d[in_rel]]
                parts.append(sc_ctx + add)
            sc_blk = np.zeros((BS,), dtype=np.float32)
            for t in range(BS):
                sc_blk[t] = float(np.dot(q[s, hh], kd[t, g]) * SCALE)
                if s >= t:
                    sc_blk[t] += float(rel[s, hh, s - t])
                sc_blk[t] += float(ibias[hh, int(np.clip(s - t + 15, 0, 30))])
            parts.append(sc_blk)
            probs, lse[s, hh] = softmax_last(np.concatenate(parts))
            if nctx:
                ao[s, hh] = (probs[:nctx] @ v[:, g, :] + probs[nctx:] @ vd[:, g, :]).astype(np.float32)
            else:
                ao[s, hh] = (probs @ vd[:, g, :]).astype(np.float32)
        ao[s] = gate_sink(ao[s:s + 1], gate[s:s + 1], lse[s:s + 1], sink[s:s + 1])[0]
    stages.setdefault('ao', []).append(ao.copy())
    stages.setdefault('lse', []).append(lse.copy())
    stages.setdefault('rel', []).append(rel.copy())
    proj = (ao.reshape(BS, QH * DH) @ w.layer(i, 'attn_output').T).astype(np.float32)
    h = (h + proj).astype(np.float32)
    xn2 = rms(h, w.layer(i, 'ffn_norm'))
    gg = xn2 @ w.layer(i, 'ffn_gate').T
    ff = ((gg / (1.0 + np.exp(-gg))) * (xn2 @ w.layer(i, 'ffn_up').T)).astype(np.float32)
    h = (h + ff @ w.layer(i, 'ffn_down').T).astype(np.float32)
    stages.setdefault('layers', []).append(h.copy())
    return h


def correction_slot(w, h_k, e_prev, tau, s, p0, k_last, blk_k, blk_v, stages=None):
    h_n = rms(h_k, w['corr.hidden_norm.weight'])
    e_n = rms(e_prev, w['corr.embed_norm.weight'])
    inp = np.concatenate([h_n, e_n]).astype(np.float32)
    gg = inp @ w['corr.gate_proj.weight'].T
    act = (gg / (1.0 + np.exp(-gg))) * (inp @ w['corr.up_proj.weight'].T)
    delta = (act.astype(np.float32) @ w['corr.down_proj.weight'].T).astype(np.float32)

    q = l2_clip((inp @ w['corr.attn_q_in.weight'].T).reshape(QH, DH),
                w['corr.attn_q_scale.weight'], QL2, None)
    r = l2_clip((inp @ w['corr.attn_r_in.weight'].T).reshape(QH, DR),
                w['corr.attn_r_scale.weight'], REL_CLIP, None)
    rel_row = np.matmul(r, w['corr.attn_rel_proj.weight']).astype(np.float32)  # [24,1024]
    kb = l2_clip((inp @ w['corr.attn_k_blk.weight'].T).reshape(KVH, DH), thresh=QL2)
    vb = rms((inp @ w['corr.attn_v_blk.weight'].T).reshape(KVH, DH))
    blk_k = np.concatenate([blk_k, kb[None, :, :]], axis=0)
    blk_v = np.concatenate([blk_v, vb[None, :, :]], axis=0)

    ctx = np.zeros((QH, DH), dtype=np.float32)
    c_start = max(0, p0 + s - (WIN - 1))
    k, v, js = kv_rows(k_last, c_start, p0)
    for h in range(QH):
        if len(js):
            sc = (k[:, h // 3, :] @ q[h]) * np.float32(SCALE)
            d = p0 + s - js
            in_rel = (d >= 0) & (d < RE)
            add = np.zeros_like(sc)
            add[in_rel] = rel_row[h, d[in_rel]]
            pr, _ = softmax_last(sc + add)
            ctx[h] = (pr @ v[:, h // 3, :]).astype(np.float32)

    read = np.zeros((QH, DH), dtype=np.float32)
    gv = np.tanh((inp @ w['corr.block_gate.weight'].T).astype(np.float32) +
                 w['corr.block_gate_bias.weight'][:, s].astype(np.float32))
    for h in range(QH):
        t = np.arange(s + 1, dtype=np.int64)
        sc = np.array([float(np.dot(q[h], blk_k[u, h // 3]) * SCALE) for u in t], dtype=np.float32)
        sc += w['corr.block_rel_bias.weight'][h, s - t].astype(np.float32)
        # Upstream reference_model.py:595 uses logaddexp(logsumexp(sc), sink) -- the log-sum-exp,
        # NOT max(sc). Derive lse_blk from softmax_last so the two normalizations cannot drift.
        _, lse_blk = softmax_last(sc)
        total = logaddexp(lse_blk, w['corr.block_sink.weight'][h].astype(np.float32))
        pr = np.exp(sc - total).astype(np.float32)
        read[h] = ((pr @ blk_v[t, h // 3, :]) * gv[h]).astype(np.float32)

    out = (ctx + read).reshape(QH * DH)
    attn_delta = (out @ w['corr.attn_o.weight'].T).astype(np.float32)
    h_corr = (h_k + delta + attn_delta).astype(np.float32)
    if stages is not None:
        stages.setdefault('corr', []).append(h_corr.copy())
    return h_corr, blk_k, blk_v


def draft_one_block(w, anchor_id, prev_h, kvs, p0, table, head, greedy=True, draws=None, stages=None,
                    gain=None):
    """Reference serving walk: gamma=7, greedy or fixed uniform draws (0..1)."""
    if stages is None:
        stages = {}
    anchor_emb = embed_norm(anchor_id, table, gain)
    h = np.tile(w['mask_embedding'][None, :], (BS, 1)).astype(np.float32)
    h[0] = anchor_emb
    en = rms(anchor_emb[None, :], w['mtp.enorm.weight'])[0]
    hn = rms(np.asarray(prev_h, dtype=np.float32)[None, :], w['mtp.hnorm.weight'])[0]
    fused = (np.concatenate([en, hn]) @ w['mtp.eh_proj.weight'].T).astype(np.float32)
    h[0] = (h[0] + fused * w['mtp.gate.weight']).astype(np.float32)

    tau = tau_at(np.arange(p0, p0 + BS, dtype=np.int32))
    for i in range(LAYERS):
        h = stage_b_layer(w, i, h, tau, p0, kvs, stages)
    hn_all = rms(h, w['output_norm.weight'])
    stages['norm'] = hn_all.copy()

    blk_k = blk_v = np.empty((0, KVH, DH), dtype=np.float32)
    _, blk_k, blk_v = correction_slot(w, hn_all[0], anchor_emb, tau, 0, p0, kvs[-1], blk_k, blk_v, stages)
    ids = np.empty((BS - 1,), dtype=np.int64)
    logits = np.empty((BS - 1, len(head)), dtype=np.float32)
    prev_tok = int(anchor_id)
    for s in range(1, BS):
        e_prev = embed_norm(prev_tok, table, gain)
        h_corr, blk_k, blk_v = correction_slot(w, hn_all[s], e_prev, tau, s, p0, kvs[-1], blk_k, blk_v, stages)
        lg = (h_corr @ head.T).astype(np.float32)
        lg = (CAP * np.tanh(lg / CAP)).astype(np.float32)
        logits[s - 1] = lg
        if greedy:
            tok = int(np.argmax(lg))
        else:
            u = 1.0 if draws is None else float(draws[s - 1])
            p = np.exp(lg - np.max(lg))
            p /= p.sum()
            tok = int(np.searchsorted(np.cumsum(p), u))
        ids[s - 1] = tok
        prev_tok = tok
    stages['logits'] = logits.copy()
    return ids, logits, stages


# ---------------------------------------------------------------------------
# Upstream equivalence harness (torch sources, CPU f32; no GPU, no engine code).
# ---------------------------------------------------------------------------
def import_upstream(src_dir):
    kp = os.path.join(src_dir, 'reference_kernels.py')
    sp = importlib.util.spec_from_file_location('kernels', kp)
    kernels = importlib.util.module_from_spec(sp)
    sys.modules['kernels'] = kernels
    sp.loader.exec_module(kernels)
    mp = os.path.join(src_dir, 'reference_model.py')
    sp = importlib.util.spec_from_file_location('reference_model', mp)
    model_mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(model_mod)
    return kernels, model_mod


def torch_forward(w, spec, src_dir, anchor_id, prev_h, kvs, p0, table, head, stages, gain=None):
    torch = import_torch()
    kernels, mm = import_upstream(src_dir)
    src_names = {gg: src for gg, src, _, _, _ in spec}
    model = mm.I2MDFly2DraftModel(mm.I2MDFly2Config()).float().eval()
    state = model.state_dict()
    missing = []
    for gg, src in src_names.items():
        if src not in state:
            missing.append(src)
            continue
        a = np.ascontiguousarray(w[gg])
        if tuple(state[src].shape) != a.shape:
            raise AssertionError(f'{src}: state {tuple(state[src].shape)} vs oracle {a.shape}')
        state[src].copy_(torch.from_numpy(a))
    if missing:
        raise AssertionError(f'unmapped torch state keys: {missing}')
    model.load_state_dict(state)

    # stage taps, identical shapes/order to draft_one_block's `stages`
    for i, layer in enumerate(model.layers):
        old = layer.forward

        def tap(h, *a, _i=i, _old=old, **k):
            out = _old(h, *a, **k)
            stages.setdefault('layers', []).append(out.detach().numpy())
            return out
        layer.forward = tap
    old_norm = model.norm.forward

    def norm_tap(x, _old=old_norm):
        out = _old(x)
        stages['norm'] = out.detach().numpy()
        return out
    model.norm.forward = norm_tap
    old_corr = model.hidden_correction.forward_single_slot

    def corr_tap(*a, _old=old_corr, **kw):
        out = _old(*a, **kw)
        stages.setdefault('corr', []).append(out[0].detach().numpy())
        return out
    model.hidden_correction.forward_single_slot = corr_tap

    ef_np = lambda ids: torch.from_numpy(embed_norm(np.asarray(ids), table, gain))
    prev = torch.from_numpy(np.asarray(prev_h, dtype=np.float32)[None, :])
    head_t = torch.from_numpy(head)
    ctx = [(torch.from_numpy(np.ascontiguousarray(kv['k'].transpose(1, 0, 2)))[None],
            torch.from_numpy(np.ascontiguousarray(kv['v'].transpose(1, 0, 2)))[None]) for kv in kvs]
    with torch.no_grad():
        ids, logits = model.draft_one_block(torch.tensor([int(anchor_id)], dtype=torch.long), prev,
                                            ctx, int(p0), ef_np, head_t, temperature=0.0)
    return ids.numpy()[0], logits.numpy()[0]


def scalar_fixtures(kernels, verbose=True):
    """Byte/tolerance checks of the exact kernel definitions, incl. the tau pos+1 boundary."""
    rng = np.random.default_rng(7)
    x = (rng.standard_normal((7, 2304)) * 0.3).astype(np.float32)
    gain = (rng.standard_normal(2304) * 0.1 + 1.0).astype(np.float32)
    torch = import_torch()
    xn = rms(x, gain)
    xt = kernels.i2m_rms_norm(torch.from_numpy(x), torch.from_numpy(gain), 1e-6).numpy()
    e_rms = rel_l2(xn, xt)
    xs = (rng.standard_normal((8, 24, 128))).astype(np.float32)
    sc = (rng.standard_normal((24, 128)) * 0.1).astype(np.float32)
    yc = l2_clip(xs, sc, QL2)
    yt = kernels.i2m_l2_clip(torch.from_numpy(xs), torch.from_numpy(sc), QL2, 1e-6).numpy()
    e_clip = rel_l2(yc, yt)
    tau_pts = np.array([0, 1, 8190, 8191, 8192, 8193, 32768], dtype=np.int64)
    tn = tau_at(tau_pts)
    tt = kernels.compute_log_scaling_tau(torch.from_numpy(tau_pts)).numpy()
    e_tau = rel_l2(tn, tt)
    assert np.float32(tn[3]) == np.float32(1.0), 'tau(8191) must be exactly 1'
    assert tn[4] > np.float32(1.0), 'tau(8192) must be armed (pos+1)'
    a = (rng.standard_normal((8, 24, 128))).astype(np.float32)
    g = (rng.standard_normal((8, 24, 128))).astype(np.float32)
    lse = (rng.standard_normal((8, 24))).astype(np.float32)
    sink = (rng.standard_normal((8, 24))).astype(np.float32)
    eg = rel_l2(gate_sink(a, g, lse, sink),
                kernels.i2m_gate_sink(torch.from_numpy(a), torch.from_numpy(g),
                                      torch.from_numpy(lse), torch.from_numpy(sink)).numpy())
    # intra-bias index h*31 + s-t+15, exercised for the full 8x8 block
    idx = np.array([[int(np.clip(s - t + 15, 0, 30)) for t in range(BS)] for s in range(BS)])
    assert idx[0, 0] == 15 and idx[0, 7] == 8 and idx[7, 0] == 22 and idx[7, 7] == 15
    worst = max(e_rms, e_clip, e_tau, eg)
    if verbose:
        print(f'scalar fixtures: rms {e_rms:.2e} clip {e_clip:.2e} tau {e_tau:.2e} '
              f'gate/sink {eg:.2e}; tau(8191)={tn[3]:.9f} tau(8192)={tn[4]:.9f}')
    assert worst <= 1e-5, f'scalar kernel rel-L2 {worst:.2e} > 1e-5'
    return worst


def compare_stages(mine, theirs, label, tol):
    worst = 0.0
    for key in ('layers', 'norm', 'corr', 'logits'):
        if key not in mine or key not in theirs:
            continue
        a = mine[key] if isinstance(mine[key], list) else [mine[key]]
        b = theirs[key] if isinstance(theirs[key], list) else [theirs[key]]
        assert len(a) == len(b), f'{label}: stage {key} count {len(a)} != {len(b)}'
        err = max(rel_l2(x, y) for x, y in zip(a, b))
        worst = max(worst, err)
        assert err <= tol, f'{label}: stage {key} rel-L2 {err:.3e} > {tol:.1e}'
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument('--gguf', default='/mnt/dura/models/inkling2/dfly2kv-Inkling-2-Mini-IQ4_NL.gguf')
    src.add_argument('--st', help='BF16 safetensors directory')
    src.add_argument('--synthetic', action='store_true', help='deterministic synthetic tensors, exact shapes')
    ap.add_argument('--upstream', default='/mnt/dura/models/inkling2/dfly2-src',
                    help='directory with reference_model.py / reference_kernels.py')
    ap.add_argument('--target-gguf',
                    help='target GGUF; supplies token_embd_norm.weight for embed_normalized')
    ap.add_argument('--check-upstream', action='store_true')
    ap.add_argument('--ctx', default='0,7,255,1023,1024,8191,8192',
                    help='comma-separated anchor positions (full frozen target KV per position)')
    ap.add_argument('--quick', action='store_true', help='only 0,7,8191,8192')
    ap.add_argument('--seed', type=int, default=0xDF12A2)
    ap.add_argument('--dump', help='optional directory for golden .npy stages')
    a = ap.parse_args()

    conv, spec = load_spec()
    path = '/synthetic' if a.synthetic else a.st if a.st else a.gguf
    w = Weights(path, spec, synthetic=a.synthetic)
    gain = load_gain(a.target_gguf) if a.target_gguf else None
    positions = [0, 7, 8191, 8192] if a.quick else [int(x) for x in a.ctx.split(',')]
    if a.check_upstream:
        kernels, _ = import_upstream(a.upstream)
        scalar_fixtures(kernels)
    else:
        print('scalar fixtures skipped (pass --check-upstream)')

    for p0 in positions:
        head, table, kvs = make_fixtures(a.seed + p0, ctx_len=max(p0, 1))
        for kv in kvs:
            if p0 == 0:
                kv['k'] = kv['k'][:0]
                kv['v'] = kv['v'][:0]
        anchor = int(np.array([3, 11, 77], dtype=np.int64)[p0 % 3])
        prev_h = (np.random.default_rng(a.seed + p0 + 1).standard_normal(D) * 0.05).astype(np.float32)
        mine = {}
        ids, lg, mine = draft_one_block(w, anchor, prev_h, kvs, p0, table, head, stages=mine,
                                        gain=gain)
        finite = all(np.all(np.isfinite(v)) for v in mine['layers'] + mine['corr'] + [mine['norm'], mine['logits']])
        assert finite and np.all(np.isfinite(ids)), f'p0={p0}: NaN/Inf'
        msg = f'ctx={p0}: ids={ids.tolist()}'
        if a.check_upstream:
            theirs = {}
            ti, tl = torch_forward(w, spec, a.upstream, anchor, prev_h, kvs, p0, table, head,
                                   theirs, gain=gain)
            assert ti.tolist() == ids.tolist(), f'ctx={p0}: ids {ids.tolist()} != upstream {ti.tolist()}'
            err = compare_stages(mine, theirs, f'ctx={p0}', tol=4e-3)
            lge = rel_l2(lg, tl)
            assert lge <= 4e-3, f'ctx={p0}: logits rel-L2 {lge:.3e}'
            msg += f' upstream ids match, worst stage rel-L2 {max(err, lge):.2e}'
        print(msg)
        if a.dump:
            os.makedirs(a.dump, exist_ok=True)
            for key, val in mine.items():
                if isinstance(val, list):
                    for i, x in enumerate(val):
                        np.save(os.path.join(a.dump, f'p{p0}_{key}{i}.npy'), x)
                else:
                    np.save(os.path.join(a.dump, f'p{p0}_{key}.npy'), val)
    print(f'OK: {len(positions)} positions, weights={os.path.basename(path)}, 71 tensors verified')


if __name__ == '__main__':
    main()
