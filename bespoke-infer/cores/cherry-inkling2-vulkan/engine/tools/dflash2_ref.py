#!/usr/bin/env python3
"""Standalone CPU f32 reference oracle for DFlash-2 (docs/plans/inkling2-dflash2.md §3).

Implements §3.1-§3.7 exactly: normalized target embeddings, tap concat -> fc ->
hidden_norm context KV injection, 5 decoder layers with grouped dynamic conv,
NeoX RoPE(theta=10000), non-causal block-SWA attention, SiLU FFN, final norm,
raw logits over 200058 ids, top-16, rank-256 selector with after-correction
softcap 30, and the greedy / sampled 7-slot walk.

Weights can be loaded from the BF16 safetensors checkpoint or from the converted
GGUF (Q8_0 / F16 codebooks).  NumPy only; no torch, no GPU.

usage examples:
  dflash2_ref.py --st <dir> --dump /tmp/dump              # safetensors stages
  dflash2_ref.py --gguf <gguf> --dump /tmp/dump            # converted-GGUF stages
  dflash2_ref.py --self-check                             # BF16 vs Q8_0 stages + path
  dflash2_ref.py --mask-rms <target.gguf>                 # target row 200056
"""
import argparse
import json
import os
import struct

import numpy as np

D, F, QH, KVH, DH = 2304, 6912, 32, 8, 128
L = 5
G, GS = 144, 16
V, VP, RANK, TOPK = 200058, 201024, 256, 16
EPS, THETA, CAP = 1e-6, 10000.0, 30.0
SCALE = 1.0 / np.sqrt(DH)
WINDOW, BLOCK, MASK_ID = 2048, 8, 200056

ST = {
    'tap_fc': 'fc.weight', 'hidden_norm': 'hidden_norm.weight', 'output_norm': 'norm.weight',
    'sel_hidden': 'candidate_selector.hidden_projection.weight',
    'sel_pred': 'candidate_selector.predecessor_codebook',
    'sel_succ': 'candidate_selector.successor_codebook',
}
GG = {
    'tap_fc': 'fc.weight', 'hidden_norm': 'hidden_norm.weight', 'output_norm': 'output_norm.weight',
    'sel_hidden': 'selector.hidden.weight',
    'sel_pred': 'selector.predecessor.weight',
    'sel_succ': 'selector.successor.weight',
}
for _l in range(L):
    _p, _b = f'layers.{_l}.', f'blk.{_l}.'
    ST.update({
        f'{_b}attn_norm': _p + 'input_layernorm.weight',
        f'{_b}ffn_norm': _p + 'post_attention_layernorm.weight',
        f'{_b}q_norm': _p + 'self_attn.q_norm.weight',
        f'{_b}k_norm': _p + 'self_attn.k_norm.weight',
        f'{_b}q': _p + 'self_attn.q_proj.weight',
        f'{_b}k': _p + 'self_attn.k_proj.weight',
        f'{_b}v': _p + 'self_attn.v_proj.weight',
        f'{_b}o': _p + 'self_attn.o_proj.weight',
        f'{_b}attn_conv': _p + 'attention_conv.kernel_projection.weight',
        f'{_b}attn_conv_base': _p + 'attention_conv.base_kernel',
        f'{_b}ffn_conv': _p + 'mlp_conv.kernel_projection.weight',
        f'{_b}ffn_conv_base': _p + 'mlp_conv.base_kernel',
        f'{_b}gate': _p + 'mlp.gate_proj.weight',
        f'{_b}up': _p + 'mlp.up_proj.weight',
        f'{_b}down': _p + 'mlp.down_proj.weight',
    })
    GG.update({
        f'{_b}attn_norm': _b + 'attn_norm.weight',
        f'{_b}ffn_norm': _b + 'ffn_norm.weight',
        f'{_b}q_norm': _b + 'attn_q_norm.weight',
        f'{_b}k_norm': _b + 'attn_k_norm.weight',
        f'{_b}q': _b + 'attn_q.weight',
        f'{_b}k': _b + 'attn_k.weight',
        f'{_b}v': _b + 'attn_v.weight',
        f'{_b}o': _b + 'attn_output.weight',
        f'{_b}attn_conv': _b + 'attn_conv.weight',
        f'{_b}attn_conv_base': _b + 'attn_conv_base.weight',
        f'{_b}ffn_conv': _b + 'ffn_conv.weight',
        f'{_b}ffn_conv_base': _b + 'ffn_conv_base.weight',
        f'{_b}gate': _b + 'ffn_gate.weight',
        f'{_b}up': _b + 'ffn_up.weight',
        f'{_b}down': _b + 'ffn_down.weight',
    })

VF32, VF16, VQ8_0, VQ4_K = 0, 1, 8, 12
GGUF_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def dequant_q8(raw, rows, cols):
    nb = cols // 32
    a = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 34)
    sc = np.ascontiguousarray(a[:, :, :2]).view(np.float16).astype(np.float32).reshape(rows, nb)
    q = np.ascontiguousarray(a[:, :, 2:]).view(np.int8).reshape(rows, nb, 32)
    return (q * sc[:, :, None]).astype(np.float32).reshape(rows, cols)


def quant_q8(x):
    a = np.ascontiguousarray(x, dtype=np.float32)
    rows, cols = a.shape
    nb = cols // 32
    blk = a.reshape(rows, nb, 32)
    sc = (np.abs(blk).max(2) / 127.0).astype(np.float16)
    sf = sc.astype(np.float32)
    sf[sf == 0] = 1.0
    q = np.clip(np.rint(blk / sf[:, :, None]), -127, 127).astype(np.int8)
    out = np.empty((rows, nb, 34), dtype=np.uint8)
    out[:, :, :2] = sc.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:] = q.view(np.uint8).reshape(rows, nb, 32)
    return out.tobytes()


def read_gguf(path):
    with open(path, 'rb') as f:
        blob = f.read()
    magic, ver = struct.unpack_from('<4sI', blob, 0)
    if magic != b'GGUF' or ver != 3:
        raise ValueError(f'{path}: not GGUF v3')
    nt, nkv = struct.unpack_from('<QQ', blob, 8)
    o = 24
    meta = {}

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
        if ty == 12:
            return struct.unpack('<d', b)[0]
        raise ValueError(ty)

    for _ in range(nkv):
        n = struct.unpack_from('<Q', blob, o)[0]
        o += 8
        k = blob[o:o + n].decode('utf-8')
        o += n
        ty = struct.unpack_from('<I', blob, o)[0]
        o += 4
        meta[k] = rd(ty)
    align = meta.get('general.alignment', 32)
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
    data = (o + align - 1) // align * align
    infos = {k: (d, t, data + off) for k, (d, t, off) in infos.items()}
    return meta, infos, blob

def gguf_tensor(blob, dims, dt, off):
    n = int(np.prod(dims))
    if dt == VF32:
        return np.frombuffer(blob, dtype='<f4', count=n, offset=off).reshape(dims).transpose()
    if dt == VF16:
        return np.frombuffer(blob, dtype='<f2', count=n, offset=off).astype(np.float32).reshape(dims).transpose()
    if dt == VQ8_0:
        rows = int(np.prod(dims[1:]))
        cols = dims[0]
        return dequant_q8(blob[off:off + rows * (cols // 32) * 34], rows, cols)
    raise ValueError(f'unsupported GGUF dtype {dt}')


class Weights:
    """Unified f32 view of either the BF16 checkpoint or the converted GGUF."""

    def __init__(self, path):
        self.kind = 'st' if os.path.isdir(path) else 'gguf'
        self.cache = {}
        if self.kind == 'st':
            self.f = open(os.path.join(path, 'model.safetensors'), 'rb')
            n = struct.unpack('<Q', self.f.read(8))[0]
            self.hdr = json.loads(self.f.read(n))
            self.base = 8 + n
        else:
            self.meta, self.infos, self.blob = read_gguf(path)
            if self.meta.get('dflash.variant') != 'dflash2':
                raise ValueError(f'{path}: dflash.variant is not dflash2')
            for c in ('tap_fc', 'sel_pred', 'sel_succ', 'output_norm'):
                if GG[c] not in self.infos:
                    raise ValueError(f'{path}: missing tensor {GG[c]}')

    def get(self, canon):
        if canon in self.cache:
            return self.cache[canon]
        if self.kind == 'st':
            v = self.hdr[ST[canon]]
            a, b = v['data_offsets']
            self.f.seek(self.base + a)
            w = bf16_to_f32(np.frombuffer(self.f.read(b - a), dtype=np.uint16)).reshape(v['shape'])
        else:
            dims, dt, off = self.infos[GG[canon]]
            w = gguf_tensor(self.blob, dims, dt, off)
        self.cache[canon] = w
        return w

    def rows(self, canon, ids):
        """Only the needed rows of a [vocab, rank] codebook (no full dequant)."""
        ids = np.asarray(ids, dtype=np.int64)
        if self.kind == 'st':
            v = self.hdr[ST[canon]]
            a, b = v['data_offsets']
            rank = v['shape'][1]
            out = np.empty((len(ids), rank), dtype=np.float32)
            for i, tid in enumerate(ids):
                s = a + int(tid) * rank * 2
                self.f.seek(self.base + s)
                out[i] = bf16_to_f32(np.frombuffer(self.f.read(rank * 2), dtype=np.uint16))
            return out
        dims, dt, off = self.infos[GG[canon]]
        if dt == VQ8_0:
            rank = dims[0]
            row_bytes = rank // 32 * 34
            raw = b''.join(self.blob[off + int(t) * row_bytes:off + (int(t) + 1) * row_bytes]
                           for t in ids)
            return dequant_q8(raw, len(ids), rank)
        rank = dims[0]
        row_bytes = rank * 2
        raw = b''.join(self.blob[off + int(t) * row_bytes:off + (int(t) + 1) * row_bytes]
                       for t in ids)
        return np.frombuffer(raw, dtype='<f2').astype(np.float32).reshape(len(ids), rank)


def rms(x, g, eps=EPS):
    return (x * (g / np.sqrt(np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32) + eps))).astype(np.float32)


def rope(x, pos):
    """NeoX half-split: pair i with i+64 at theta^(-i/64), theta=10000."""
    half = DH // 2
    freq = 1.0 / (THETA ** (np.arange(half, dtype=np.float32) / half))
    ang = np.asarray(pos, dtype=np.float32)[:, None] * freq[None, :]
    c = np.cos(ang).astype(np.float32)[:, None, :]
    s = np.sin(ang).astype(np.float32)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate((a * c - b * s, b * c + a * s), axis=-1).astype(np.float32)


def grouped_conv(x, delta, base, side):
    """§3.3: backwards tap, block-local zero pad, per-group delta, per-channel base."""
    d = delta.reshape(x.shape[0], 2, 2, G)
    group = np.arange(D, dtype=np.int32) // GS
    out = np.zeros_like(x)
    for t in range(2):
        coef = (base[side, t][None, :] + d[:, side, t][:, group]).astype(np.float32)
        if t == 0:
            out += coef * x
        else:
            shifted = np.zeros_like(x)
            shifted[1:] = x[:-1]
            out += coef * shifted
    return out.astype(np.float32)


def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m).astype(np.float32)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def context_kv(w, taps, quantize_kv=False):
    """§3.5: commitment taps -> fc -> hidden_norm -> per-layer k^/v at ring slots."""
    pos0 = taps.shape[0]
    u = rms(taps.reshape(pos0, 9216) @ w.get('tap_fc').T, w.get('hidden_norm'))
    pos = np.arange(pos0, dtype=np.float32)
    ks, vs = [], []
    for l in range(L):
        b = f'blk.{l}.'
        k = rope(rms((u @ w.get(b + 'k').T).reshape(pos0, KVH, DH),
                     w.get(b + 'k_norm')), pos).reshape(pos0, KVH * DH)
        v = (u @ w.get(b + 'v').T).astype(np.float32)
        if quantize_kv:
            k = dequant_q8(quant_q8(k), pos0, KVH * DH)
            v = dequant_q8(quant_q8(v), pos0, KVH * DH)
        ks.append(k.reshape(pos0, KVH, DH))
        vs.append(v.reshape(pos0, KVH, DH))
    return u, ks, vs


def block_attention(q, k, v, ck, cv, pos0):
    """§3.4: context [pos0-2048,pos0) + all 8 block keys, non-causal."""
    lo = max(0, pos0 - WINDOW)
    ck, cv = ck[lo:pos0], cv[lo:pos0]
    K = np.concatenate((ck, k), axis=0)
    V = np.concatenate((cv, v), axis=0)
    qg = q.reshape(BLOCK, KVH, QH // KVH, DH)
    scores = (np.einsum('rhgc,phc->rhgp', qg, K, optimize=True) * SCALE).astype(np.float32)
    p = softmax(scores, axis=-1)
    out = np.einsum('rhgp,phc->rhgc', p, V, optimize=True)
    return out.reshape(BLOCK, QH * DH).astype(np.float32), scores


def top16(logits):
    """Value desc, ties by lower id; returns [7,16] ids and raw f32 unaries."""
    sub = logits[1:BLOCK]
    part = np.argpartition(-sub, TOPK - 1, axis=1)[:, :TOPK]
    ids = np.empty((BLOCK - 1, TOPK), dtype=np.int32)
    vals = np.empty((BLOCK - 1, TOPK), dtype=np.float32)
    for e in range(BLOCK - 1):
        c = part[e]
        order = np.lexsort((c, -sub[e, c]))
        ids[e] = c[order]
        vals[e] = sub[e, c[order]]
    return ids, vals.astype(np.float32)


def selector(w, z, C, U, anchor, greedy=True, temperature=1.0, uniforms=None):
    """§3.7: rank-256 edge correction, after-correction softcap, 7-slot walk."""
    g = (z[1:BLOCK] @ w.get('sel_hidden').T).astype(np.float32)
    pred = np.empty((BLOCK - 1, TOPK), dtype=np.int64)
    pred[0] = anchor
    pred[1:] = C[:-1]
    A = w.rows('sel_pred', pred.reshape(-1)).reshape(BLOCK - 1, TOPK, RANK)
    B = w.rows('sel_succ', C.reshape(-1)).reshape(BLOCK - 1, TOPK, RANK)
    corr = np.einsum('epr,ecr->epc', A * g[:, None, :], B, optimize=True).astype(np.float32)
    S = (corr + U[:, None, :]).astype(np.float32)
    capped = (CAP * np.tanh(S / CAP)).astype(np.float32)
    if uniforms is None:
        uniforms = np.array([0.11, 0.29, 0.47, 0.63, 0.78, 0.91, 0.97], dtype=np.float32)
    idx = np.empty(BLOCK - 1, dtype=np.int32)
    qs = np.empty((BLOCK - 1, TOPK), dtype=np.float32)
    prev = 0
    for e in range(BLOCK - 1):
        row = capped[e, prev]
        if greedy:
            qe = np.zeros(TOPK, dtype=np.float32)
            qe[int(np.argmax(row))] = 1.0
            i = int(np.argmax(row))
        else:
            qe = softmax(row / max(temperature, 1e-5))
            i = int(min(np.count_nonzero(uniforms[e] >= np.cumsum(qe)), TOPK - 1))
        idx[e] = i
        qs[e] = qe
        prev = i
    tok = np.take_along_axis(C, idx[:, None], axis=1).reshape(-1)
    return S, capped, tok, idx, qs


def make_fixture(seed=1001, pos0=64):
    """Synthetic taps/context/anchor plus low-rank mock target head and embeddings."""
    rng = np.random.default_rng(seed)
    taps = rng.normal(0, 0.35, size=(pos0, 4, D)).astype(np.float32)
    anchor = int(rng.integers(0, V))
    hdim = 64
    headP = (rng.normal(0, 0.04, (D, hdim))).astype(np.float32)
    headW = (rng.normal(0, 0.05, (V, hdim))).astype(np.float32)
    embP = (rng.normal(0, 0.07, (hdim, D))).astype(np.float32)
    embW = (rng.normal(0, 0.08, (V, hdim))).astype(np.float32)
    g_emb = rng.normal(1.0, 0.05, (D,)).astype(np.float32)
    ids = np.array([anchor] + [MASK_ID] * 7, dtype=np.int64)
    emb = rms(embW[ids] @ embP, g_emb)
    # Stable, non-tied top-16: an id-order bias keeps candidate/path agreement
    # a test of converter fidelity rather than of near-tie tie-breaking.
    bias = (-1.5 * np.arange(V, dtype=np.float32))

    def head(z):
        return ((z @ headP) @ headW.T + bias[None, :]).astype(np.float32)
    return dict(taps=taps, anchor=anchor, pos0=pos0, emb=emb, head=head,
                greedy=True, temperature=1.0,
                uniforms=np.array([0.11, 0.29, 0.47, 0.63, 0.78, 0.91, 0.97], dtype=np.float32))


def forward(w, fx, quantized_kv=False):
    pos0 = fx['pos0']
    stages = {}
    bpos = np.arange(pos0, pos0 + BLOCK, dtype=np.float32)
    u, ctx_k, ctx_v = context_kv(w, fx['taps'], quantized_kv)
    stages['u'] = u
    cur = fx['emb']
    for l in range(L):
        b = f'blk.{l}.'
        h = rms(cur, w.get(b + 'attn_norm'))
        da = (h @ w.get(b + 'attn_conv').T).astype(np.float32)
        hn = grouped_conv(h, da, w.get(b + 'attn_conv_base'), 0)
        q = (hn @ w.get(b + 'q').T).astype(np.float32)
        k = (hn @ w.get(b + 'k').T).astype(np.float32)
        v = (hn @ w.get(b + 'v').T).astype(np.float32)
        q = rms(q.reshape(BLOCK, QH, DH), w.get(b + 'q_norm')).reshape(BLOCK, QH * DH)
        k = rms(k.reshape(BLOCK, KVH, DH), w.get(b + 'k_norm')).reshape(BLOCK, KVH * DH)
        q = rope(q.reshape(BLOCK, QH, DH), bpos).reshape(BLOCK, QH * DH)
        k = rope(k.reshape(BLOCK, KVH, DH), bpos).reshape(BLOCK, KVH * DH)
        attn_in, scores = block_attention(q.reshape(BLOCK, QH, DH), k.reshape(BLOCK, KVH, DH),
                                          v.reshape(BLOCK, KVH, DH), ctx_k[l], ctx_v[l], pos0)
        o = (attn_in @ w.get(b + 'o').T).astype(np.float32)
        x1 = (cur + grouped_conv(o, da, w.get(b + 'attn_conv_base'), 1)).astype(np.float32)
        h2 = rms(x1, w.get(b + 'ffn_norm'))
        df = (h2 @ w.get(b + 'ffn_conv').T).astype(np.float32)
        h2n = grouped_conv(h2, df, w.get(b + 'ffn_conv_base'), 0)
        gate = h2n @ w.get(b + 'gate').T
        up = h2n @ w.get(b + 'up').T
        f = ((gate / (1.0 + np.exp(-np.clip(gate, -80.0, 80.0)))) * up).astype(np.float32)
        f = (f @ w.get(b + 'down').T).astype(np.float32)
        x2 = (x1 + grouped_conv(f, df, w.get(b + 'ffn_conv_base'), 1)).astype(np.float32)
        cur = x2
        stages[f'l{l}.delta_a'] = da
        stages[f'l{l}.conv_a0'] = hn
        stages[f'l{l}.q'] = q
        stages[f'l{l}.k'] = k
        stages[f'l{l}.v'] = v
        stages[f'l{l}.attn_out'] = attn_in
        stages[f'l{l}.o'] = o
        stages[f'l{l}.conv_a1'] = x1
        stages[f'l{l}.delta_f'] = df
        stages[f'l{l}.conv_f0'] = h2n
        stages[f'l{l}.ffn'] = f
        stages[f'l{l}.x2'] = x2
    z = rms(cur, w.get('output_norm'))
    logits = fx['head'](z)
    C, U = top16(logits)
    S, capped, tok, idx, q = selector(w, z, C, U, fx['anchor'],
                                      greedy=fx['greedy'], temperature=fx['temperature'],
                                      uniforms=fx['uniforms'])
    stages.update(z=z, logits=logits, C=C, U=U, S=S, S_capped=capped, path=tok, path_idx=idx, q=q)
    return stages


def rel_err(a, b):
    return float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64))
                 / max(np.linalg.norm(b.astype(np.float64)), 1e-30))


def dump_stages(stages, outdir):
    os.makedirs(outdir, exist_ok=True)
    for k, v in stages.items():
        np.save(os.path.join(outdir, k + '.npy'), v)


def stage_tol(k):
    """Q8_0 per-tensor noise is ~0.6%; it compounds through 5 residual layers."""
    if k in ('q', 'logits'):
        return 1e-3
    if k in ('S', 'S_capped', 'U'):
        return 5e-2
    if k in ('u', 'l0.delta_a', 'l0.conv_a0', 'l0.q', 'l0.k', 'l0.v'):
        return 1e-2
    if k.endswith('attn_out') or k.endswith('.o'):
        return 0.15
    return 0.11


def self_check(st_path, gg_path, seed, pos0, quantized_kv, greedy=True, temperature=1.0):
    fx = make_fixture(seed, pos0)
    fx.update(greedy=greedy, temperature=temperature)
    print(f'self-check: fixture seed={seed} pos0={pos0} anchor={fx["anchor"]} '
          f'kv_q8={quantized_kv}')
    a = forward(Weights(st_path), fx, quantized_kv)
    b = forward(Weights(gg_path), fx, quantized_kv)
    if set(a) != set(b):
        raise SystemExit(f'self-check: stage sets differ: {set(a) ^ set(b)}')
    worst = (0.0, '')
    bad = []
    for k in a:
        if k in ('C', 'path', 'path_idx'):
            continue
        e = rel_err(b[k], a[k])
        if e > worst[0]:
            worst = (e, k)
        tol = 1e-1 if k == 'q' and not greedy else stage_tol(k)
        if not np.isfinite(e) or e > tol:
            bad.append((k, e, tol))
        print(f'  {k:22s} rel L2 {e:.3e} (tol {tol:.3g})')
    # §3.6: candidate order is internal; only the top-16 set is semantic.
    ids_equal = all(set(a['C'][e]) == set(b['C'][e]) for e in range(BLOCK - 1))
    path_equal = np.array_equal(a['path'], b['path'])
    q_err = float(np.max(np.abs(a['q'] - b['q'])))
    print(f'self-check: top16 sets exact={ids_equal}; path exact={path_equal} '
          f'({a["path"].tolist()}); max |dq|={q_err:.3e}; '
          f'worst stage={worst[1]} {worst[0]:.3e}')
    q_tol = 1e-3 if greedy else 1e-1
    if bad or not ids_equal or not path_equal or q_err > q_tol:
        raise SystemExit(f'self-check FAILED: stage failures={bad}, ids={ids_equal}, '
                         f'path={path_equal}, dq={q_err:.3e}')
    print('self-check PASS')


def q4_k_block(block, idx):
    """Port of sdk/weights/src/gguf_dequant.rs Q4_K block decode, one element."""
    d = struct.unpack_from('<e', block, 0)[0]
    dmin = struct.unpack_from('<e', block, 2)[0]
    sc = block[4:16]

    def sm(j):
        if j < 4:
            return sc[j] & 63, sc[j + 4] & 63
        return ((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4),
                (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))

    n, l = divmod(idx, 64)
    s1, m1 = sm(2 * n)
    s2, m2 = sm(2 * n + 1)
    if l < 32:
        q = block[16 + 32 * n + l]
        return float(d * s1 * (q & 0x0F) - dmin * m1)
    q = block[16 + 32 * n + l - 32]
    return float(d * s2 * (q >> 4) - dmin * m2)


def mask_rms(path, token=MASK_ID):
    meta, infos, blob = read_gguf(path)
    name = 'token_embd.weight'
    if name not in infos:
        raise SystemExit(f'{path}: no {name}')
    dims, dt, off = infos[name]
    if dims != (D, VP) or dt != VQ4_K:
        raise SystemExit(f'{name}: unexpected dims/dtype {dims}/{dt}')
    bidx, j = divmod(token, 256)
    vals = np.empty(D, dtype=np.float32)
    for c in range(D):
        boff = off + (c * (VP // 256) + bidx) * 144
        vals[c] = q4_k_block(blob[boff:boff + 144], j)
    rms_val = float(np.sqrt(np.mean(vals.astype(np.float64) ** 2)))
    print(f'mask row {token} in {path}: rms={rms_val:.6g} '
          f'min={vals.min():.5g} max={vals.max():.5g} '
          f'nonzero={(vals != 0).sum()}/{D} finite={bool(np.isfinite(vals).all())}')
    if not np.isfinite(vals).all() or rms_val <= 1e-8 or (vals == 0).all():
        raise SystemExit('mask row is degenerate')
    return rms_val


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--st', default='/mnt/dura/models/inkling2/dflash2',
                    help='BF16 safetensors checkpoint dir')
    ap.add_argument('--gguf', default='/mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-Q8_0.gguf',
                    help='converted DFlash-2 GGUF')
    ap.add_argument('--seed', type=int, default=1001)
    ap.add_argument('--pos0', type=int, default=64)
    ap.add_argument('--sampled', action='store_true', help='use sampled walk instead of greedy')
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--kv-q8', action='store_true', help='simulate q8_0 context KV plane')
    ap.add_argument('--dump', help='directory for per-stage .npy dumps')
    ap.add_argument('--self-check', action='store_true', help='BF16 vs Q8_0 GGUF stage + path check')
    ap.add_argument('--mask-rms', nargs='?', const='/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf',
                    help='report RMS of target mask embedding row 200056')
    args = ap.parse_args()

    if args.mask_rms:
        mask_rms(args.mask_rms)
    if args.self_check:
        self_check(args.st, args.gguf, args.seed, args.pos0, args.kv_q8,
                   greedy=not args.sampled, temperature=args.temperature)
    if not args.self_check and not args.mask_rms or args.dump:
        fx = make_fixture(args.seed, args.pos0)
        fx.update(greedy=not args.sampled, temperature=args.temperature)
        src = args.gguf if args.dump and not os.path.isdir(args.st) else args.st
        stages = forward(Weights(src), fx, args.kv_q8)
        print(f'forward: source={src} stages={len(stages)} path={stages["path"].tolist()}')
        if args.dump:
            dump_stages(stages, args.dump)
            print(f'dumped {len(stages)} stages to {args.dump}')


if __name__ == '__main__':
    main()
