#!/usr/bin/env python3
"""DFlash-2 activation-importance (imatrix) collector.

Replays the exact 5-layer DFlash-2 block-diffusion forward pass
(`dflash2_ref.py` §3.1-§3.7) in real inference order over a dumped tap stream and
records, for every linear weight consumed by the drafter, the per-input-channel
mean of x^2 over all tokens that enter it.  The result is the standard llama.cpp
imatrix layout (one f32 vector of length in_features per tensor) and is consumed
by `todflash2_gguf.py --imatrix`.

Input file (`--taps`), little-endian:

    offset  size            field
    0       4               magic  b'DF2T'
    4       4               u32    version = 1
    8       4               u32    n_tokens
    12      4               u32    tap_dim = 9216
    16      4*n_tokens      u32    token_ids[token]
    16+4n   4*n_tokens*9216 f32    taps[token, 9216]

`taps[t]` is the concatenation, in target_layer_ids order
[5, 23, 41, 48] (chronological visits; visit 48 is the post-final-norm state),
of the target hidden state at position t, each 2304 wide.

The block pass follows the ring-based GPU path: positions are committed once as
context (`fc -> hidden_norm -> per-layer k/v`, RoPE at the absolute position,
attention window 2048), then each 8-row query block
[anchor_emb, mask_emb x7] runs the 5 decoder layers non-causally over the
context ring plus the 8 block keys, and finally `selector.hidden` over z[1:8].

The anchor/mask embeddings are the target's normalized input embeddings:
    e = rms(token_embd[id]; token_embd_norm.weight)
with rms(x;g) = g * x / sqrt(mean(x^2) + 1e-6).  The mask row (200056) is a
constant computed once; the anchor row changes every block.

Backends: PyTorch when importable, otherwise the fast NumPy path that reuses
dflash2_ref's rms/rope/grouped_conv/softmax verbatim.

usage:
  dflash2_imatrix.py --model-dir /mnt/dura/models/inkling2/dflash2 \
      --taps taps.bin --out dflash2.imatrix.npz
  dflash2_imatrix.py --self-test
"""
import argparse
import mmap
import os
import struct
import sys
import tempfile

import numpy as np

import dflash2_ref as ref
import todflash2_gguf as gg

D, F, QH, KVH, DH = ref.D, ref.F, ref.QH, ref.KVH, ref.DH
L, G, GS = ref.L, ref.G, ref.GS
V, EPS, THETA, SCALE = ref.V, ref.EPS, ref.THETA, ref.SCALE
WINDOW, BLOCK, MASK_ID = ref.WINDOW, ref.BLOCK, ref.MASK_ID
TAP_DIM = 4 * D
MAGIC = b'DF2T'
VERSION = 1

SEL_RANK = 256
SEL_NAME = 'selector.hidden.weight'


# ---------------------------------------------------------------------------
# tensor set: the 37 linears the drafter actually multiplies

def _in_features():
    d = {'fc.weight': TAP_DIM}
    for l in range(L):
        b = f'blk.{l}.'
        for n in ('attn_q', 'attn_k', 'attn_v', 'ffn_gate', 'ffn_up'):
            d[b + n + '.weight'] = D
        d[b + 'attn_output.weight'] = QH * DH
        d[b + 'ffn_down.weight'] = F
    d[SEL_NAME] = D
    return d


IN_FEATURES = _in_features()
assert len(IN_FEATURES) == 37, len(IN_FEATURES)


def _needed_canons():
    need = {'tap_fc', 'hidden_norm', 'output_norm', 'sel_hidden'}
    for l in range(L):
        b = f'blk.{l}.'
        need.update({b + n for n in (
            'attn_norm', 'ffn_norm', 'q_norm', 'k_norm', 'q', 'k', 'v', 'o',
            'attn_conv', 'attn_conv_base', 'ffn_conv', 'ffn_conv_base',
            'gate', 'up', 'down')})
    return need


# ---------------------------------------------------------------------------
# tap stream

def load_taps(path):
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        hdr = f.read(16)
        if len(hdr) != 16:
            raise SystemExit(f'{path}: short header')
        magic, ver, n, dim = struct.unpack('<4sIII', hdr)
        if magic != MAGIC or ver != VERSION:
            raise SystemExit(f'{path}: bad magic/version {magic!r}/{ver}')
        if dim != TAP_DIM:
            raise SystemExit(f'{path}: tap_dim {dim}, want {TAP_DIM}')
        if n == 0:
            raise SystemExit(f'{path}: zero tokens')
        want = 16 + 4 * n + 4 * dim * n
        if size != want:
            raise SystemExit(f'{path}: size {size}, want {want} for n={n} dim={dim}')
        ids = np.fromfile(f, dtype='<u4', count=n)
        taps = np.fromfile(f, dtype='<f4', count=n * dim)
    taps = taps.reshape(n, dim)
    if not np.isfinite(taps).all():
        raise SystemExit(f'{path}: non-finite taps')
    if (ids >= V).any():
        raise SystemExit(f'{path}: token id >= {V}')
    return ids.astype(np.int64), taps.astype(np.float32), dict(version=ver, n=n, dim=dim)


def write_taps(path, ids, taps):
    ids = np.ascontiguousarray(ids, dtype='<u4')
    taps = np.ascontiguousarray(taps, dtype='<f4')
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sIII', MAGIC, VERSION, len(ids), TAP_DIM))
        f.write(ids.tobytes())
        f.write(taps.tobytes())


# ---------------------------------------------------------------------------
# target embedding table (token_embd + token_embd_norm), mmap + row decode

_GGUF_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _row_bytes(dt, cols):
    if dt == gg.VF32:
        return 4 * cols
    if dt == gg.VF16:
        return 2 * cols
    if dt in gg.BLOCK:
        be, bb = gg.BLOCK[dt]
        if cols % be:
            raise SystemExit(f'dtype {dt}: cols {cols} not a multiple of {be}')
        return bb * (cols // be)
    raise SystemExit(f'unsupported GGUF dtype {dt}')


def _decode_rows(dt, raw, rows, cols):
    if dt == gg.VF32:
        return np.frombuffer(raw, dtype='<f4', count=rows * cols).reshape(rows, cols).copy()
    if dt == gg.VF16:
        return np.frombuffer(raw, dtype='<f2', count=rows * cols).astype(np.float32).reshape(rows, cols)
    if dt in gg.DEC:
        return gg.DEC[dt](raw, rows, cols)
    raise SystemExit(f'unsupported GGUF dtype {dt}')


class GgufFile:
    """Header-only GGUF reader; tensor bytes are read through mmap on demand."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, 'rb')
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        blob = self.mm
        magic, ver = struct.unpack_from('<4sI', blob, 0)
        if magic != b'GGUF' or ver != 3:
            raise SystemExit(f'{path}: not GGUF v3')
        nt, nkv = struct.unpack_from('<QQ', blob, 8)
        o = 24
        meta = {}

        def rd():
            nonlocal o
            ty = struct.unpack_from('<I', blob, o)[0]
            o += 4
            if ty == 8:
                n = struct.unpack_from('<Q', blob, o)[0]
                o += 8
                v = blob[o:o + n].decode('utf-8')
                o += n
                return v
            if ty == 9:
                at, n = struct.unpack_from('<IQ', blob, o)
                o += 12
                return [rd_one(at) for _ in range(n)]
            return rd_one(ty)

        def rd_one(ty):
            nonlocal o
            if ty == 8:
                n = struct.unpack_from('<Q', blob, o)[0]
                o += 8
                v = blob[o:o + n].decode('utf-8')
                o += n
                return v
            sz = _GGUF_SZ[ty]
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
            meta[k] = rd()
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
        self.meta = meta
        self.infos = {k: (d, t, ((o + align - 1) // align * align) + off)
                      for k, (d, t, off) in infos.items()}

    def close(self):
        self.mm.close()
        self.f.close()

    def tensor_rows(self, name, ids):
        dims, dt, off = self.infos[name]
        cols = dims[0]
        rows = int(np.prod(dims[1:]))
        rb = _row_bytes(dt, cols)
        ids = np.asarray(ids, dtype=np.int64)
        if (ids >= rows).any() or (ids < 0).any():
            raise SystemExit(f'{self.path}: {name}: token id out of range')
        raw = b''.join(self.mm[off + int(i) * rb:off + (int(i) + 1) * rb] for i in ids)
        return _decode_rows(dt, raw, len(ids), cols)

    def vector(self, name):
        dims, dt, off = self.infos[name]
        cols = dims[0]
        rb = _row_bytes(dt, cols)
        return _decode_rows(dt, self.mm[off:off + rb], 1, cols)[0]


class EmbdTable:
    """Normalized target input embeddings: rms(token_embd[id]; token_embd_norm)."""

    def __init__(self, path, eps=EPS):
        self.g = GgufFile(path)
        self.name = 'token_embd.weight'
        if self.name not in self.g.infos:
            raise SystemExit(f'{path}: no {self.name}')
        dims, dt, _ = self.g.infos[self.name]
        if dims[0] != D:
            raise SystemExit(f'{path}: token_embd width {dims[0]}, want {D}')
        self.rows = dims[1]
        self.dt = dt
        self.eps = eps
        gain_name = 'token_embd_norm.weight'
        if gain_name in self.g.infos:
            gain = self.g.vector(gain_name)
            if gain.shape != (D,):
                raise SystemExit(f'{path}: unexpected {gain_name} shape {gain.shape}')
        else:
            print(f'warning: {path}: no {gain_name}; embedding gain = 1', file=sys.stderr)
            gain = np.ones(D, dtype=np.float32)
        self.gain = gain.astype(np.float32)
        self.cache = {}

    @property
    def info(self):
        return f'{os.path.basename(self.g.path)} token_embd {self.rows}x{D} dtype {self.dt}'

    def embed(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        missing = [int(i) for i in ids if int(i) not in self.cache]
        if missing:
            rows = self.g.tensor_rows(self.name, missing)
            norm = ref.rms(rows, self.gain, self.eps)
            for i, row in zip(missing, norm):
                self.cache[i] = row
        return np.stack([self.cache[int(i)] for i in ids], axis=0)


class SynthEmbd:
    """Deterministic synthetic embedding table for --self-test (no 11 GiB GGUF)."""

    def __init__(self, rng, eps=EPS):
        self.rng = rng
        self.eps = eps
        self.gain = (1.0 + rng.normal(0.0, 0.02, D)).astype(np.float32)
        self.cache = {}

    @property
    def info(self):
        return 'synthetic token_embd'

    def embed(self, ids):
        out = []
        for i in np.asarray(ids, dtype=np.int64):
            i = int(i)
            if i not in self.cache:
                r = np.random.default_rng(0x5EED + i)
                row = (r.standard_normal(D) * 0.05).astype(np.float32)
                self.cache[i] = ref.rms(row[None, :], self.gain, self.eps)[0]
            out.append(self.cache[i])
        return np.stack(out, axis=0)


# ---------------------------------------------------------------------------
# backends

class NumpyOps:
    name = 'numpy'

    def array(self, x, dtype='float32'):
        return np.asarray(x, dtype=dtype)

    def zeros(self, shape):
        return np.zeros(shape, np.float32)

    def zeros_like(self, x):
        return np.zeros_like(x)

    def arp_int(self, a, b=None):
        if b is None:
            return np.arange(a, dtype=np.int64)
        return np.arange(a, b, dtype=np.int64)

    def arp_f32(self, a, b=None):
        if b is None:
            return np.arange(a, dtype=np.float32)
        return np.arange(a, b, dtype=np.float32)

    def stack(self, xs):
        return np.stack(xs, axis=0)

    def cat(self, xs, axis=0):
        return np.concatenate(xs, axis=axis)

    def einsum(self, *a):
        return np.einsum(*a)

    def exp(self, x):
        return np.exp(x)

    def cos(self, x):
        return np.cos(x)

    def sin(self, x):
        return np.sin(x)

    def power(self, b, e):
        return np.power(b, e)

    def clip(self, x, lo, hi):
        return np.clip(x, lo, hi)

    def rms(self, x, g, eps=EPS):
        return ref.rms(np.asarray(x, np.float32), np.asarray(g, np.float32), eps)

    def rope(self, x, pos):
        return ref.rope(np.asarray(x, np.float32), pos)

    def grouped_conv(self, x, delta, base, side):
        return ref.grouped_conv(x, delta, base, side)

    def softmax(self, x, axis=-1):
        return ref.softmax(np.asarray(x, np.float32), axis)

    def to_numpy(self, x):
        return np.asarray(x, dtype=np.float64)


class TorchOps:
    name = 'torch'

    def __init__(self, device='cpu'):
        import torch
        self.torch = torch
        self.device = torch.device(device)

    def array(self, x, dtype='float32'):
        t = self.torch
        return t.as_tensor(np.asarray(x), dtype=t.float32, device=self.device)

    def zeros(self, shape):
        t = self.torch
        return t.zeros(shape, dtype=t.float32, device=self.device)

    def zeros_like(self, x):
        return self.torch.zeros_like(x)

    def arp_int(self, a, b=None):
        t = self.torch
        if b is None:
            return t.arange(a, dtype=t.int64, device=self.device)
        return t.arange(a, b, dtype=t.int64, device=self.device)

    def arp_f32(self, a, b=None):
        t = self.torch
        if b is None:
            return t.arange(a, dtype=t.float32, device=self.device)
        return t.arange(a, b, dtype=t.float32, device=self.device)

    def stack(self, xs):
        return self.torch.stack(xs, dim=0)

    def cat(self, xs, axis=0):
        return self.torch.cat(xs, dim=axis)

    def einsum(self, *a):
        return self.torch.einsum(*a)

    def exp(self, x):
        return self.torch.exp(x)

    def cos(self, x):
        return self.torch.cos(x)

    def sin(self, x):
        return self.torch.sin(x)

    def power(self, b, e):
        return self.torch.pow(b, e)

    def clip(self, x, lo, hi):
        return self.torch.clamp(x, lo, hi)

    def rms(self, x, g, eps=EPS):
        t = self.torch
        return x * (g / t.sqrt(t.mean(x * x, dim=-1, keepdim=True) + eps))

    def rope(self, x, pos):
        t = self.torch
        half = DH // 2
        freq = 1.0 / self.power(float(THETA),
                                self.arp_f32(0, half) / float(half))
        ang = pos.reshape(-1, 1) * freq.reshape(1, -1)
        c = self.cos(ang).reshape(-1, 1, half)
        s = self.sin(ang).reshape(-1, 1, half)
        a, b = x[..., :half], x[..., half:]
        return t.cat((a * c - b * s, b * c + a * s), dim=-1)

    def grouped_conv(self, x, delta, base, side):
        n = x.shape[0]
        d = delta.reshape(n, 2, 2, G)
        group = self.arp_int(0, D) // GS
        out = self.zeros_like(x)
        for tap in range(2):
            coef = base[side, tap].reshape(1, D) + d[:, side, tap][:, group]
            if tap == 0:
                out = out + coef * x
            else:
                shifted = self.zeros_like(x)
                shifted[1:] = x[:-1]
                out = out + coef * shifted
        return out

    def softmax(self, x, axis=-1):
        t = self.torch
        m = x.amax(dim=axis, keepdim=True)
        e = self.exp(x - m)
        return e / e.sum(dim=axis, keepdim=True)

    def to_numpy(self, x):
        return x.detach().to('cpu', self.torch.float64).numpy()


def make_ops(backend, device):
    if backend == 'torch':
        try:
            return TorchOps(device)
        except ImportError:
            raise SystemExit('--backend torch: PyTorch is not installed')
    try:
        import torch  # noqa: F401
        have = True
    except Exception:
        have = False
    if backend == 'auto' and have:
        return TorchOps(device)
    return NumpyOps()


# ---------------------------------------------------------------------------
# accumulation

class Collector:
    def __init__(self, in_features):
        self.sums = {k: np.zeros(v, np.float64) for k, v in in_features.items()}
        self.counts = {k: 0 for k in in_features}

    def add_np(self, name, x):
        a = np.asarray(x, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != self.sums[name].shape[0]:
            raise RuntimeError(f'{name}: input {a.shape} != in_features {self.sums[name].shape[0]}')
        self.sums[name] += (a * a).sum(axis=0)
        self.counts[name] += a.shape[0]

    def add(self, name, x, ops):
        self.add_np(name, ops.to_numpy(x))

    def finish(self):
        out = {}
        for k, v in self.sums.items():
            c = self.counts[k]
            if c <= 0:
                raise RuntimeError(f'{k}: no tokens accumulated')
            out[k] = (v / c).astype(np.float32)
        return out


# ---------------------------------------------------------------------------
# exact forward pieces (ring-based, same math as dflash2_ref §3.3-§3.5)

def commit_context(ops, w, taps, a, b, rings, coll):
    n = b - a
    tap = ops.array(taps[a:b])
    coll.add('fc.weight', tap, ops)
    u = ops.rms(tap @ w['tap_fc'].T, w['hidden_norm'])
    pos = ops.arp_f32(a, b)
    slots = ops.arp_int(a, b) % WINDOW
    for li in range(L):
        bt = f'blk.{li}.'
        k = ops.rms((u @ w[bt + 'k'].T).reshape(n, KVH, DH), w[bt + 'k_norm'])
        k = ops.rope(k, pos)
        v = (u @ w[bt + 'v'].T).reshape(n, KVH, DH)
        rings['k'][li][slots] = k
        rings['v'][li][slots] = v


def block_attention(ops, q, k, v, ck, cv):
    K = ops.cat([ck, k], 0)
    V = ops.cat([cv, v], 0)
    qg = q.reshape(BLOCK, KVH, QH // KVH, DH)
    scores = ops.einsum('rhgc,phc->rhgp', qg, K) * SCALE
    p = ops.softmax(scores, -1)
    return ops.einsum('rhgp,phc->rhgc', p, V).reshape(BLOCK, QH * DH)


def layer_forward(ops, w, rings, cur, pos0, coll, li):
    bt = f'blk.{li}.'
    h = ops.rms(cur, w[bt + 'attn_norm'])
    da = h @ w[bt + 'attn_conv'].T
    hn = ops.grouped_conv(h, da, w[bt + 'attn_conv_base'], 0)
    hnp = ops.to_numpy(hn)
    for n in ('attn_q', 'attn_k', 'attn_v'):
        coll.add_np(f'blk.{li}.{n}.weight', hnp)
    q = hn @ w[bt + 'q'].T
    k = hn @ w[bt + 'k'].T
    v = hn @ w[bt + 'v'].T
    q = ops.rms(q.reshape(BLOCK, QH, DH), w[bt + 'q_norm']).reshape(BLOCK, QH * DH)
    k = ops.rms(k.reshape(BLOCK, KVH, DH), w[bt + 'k_norm']).reshape(BLOCK, KVH * DH)
    bpos = ops.arp_f32(pos0, pos0 + BLOCK)
    q = ops.rope(q.reshape(BLOCK, QH, DH), bpos).reshape(BLOCK, QH * DH)
    k = ops.rope(k.reshape(BLOCK, KVH, DH), bpos).reshape(BLOCK, KVH * DH)
    lo = max(0, pos0 - WINDOW)
    idx = ops.arp_int(lo, pos0) % WINDOW
    attn_in = block_attention(ops, q.reshape(BLOCK, QH, DH), k.reshape(BLOCK, KVH, DH),
                              v.reshape(BLOCK, KVH, DH), rings['k'][li][idx], rings['v'][li][idx])
    coll.add_np(f'blk.{li}.attn_output.weight', ops.to_numpy(attn_in))
    o = attn_in @ w[bt + 'o'].T
    x1 = cur + ops.grouped_conv(o, da, w[bt + 'attn_conv_base'], 1)
    h2 = ops.rms(x1, w[bt + 'ffn_norm'])
    df = h2 @ w[bt + 'ffn_conv'].T
    h2n = ops.grouped_conv(h2, df, w[bt + 'ffn_conv_base'], 0)
    h2np = ops.to_numpy(h2n)
    for n in ('ffn_gate', 'ffn_up'):
        coll.add_np(f'blk.{li}.{n}.weight', h2np)
    gate = h2n @ w[bt + 'gate'].T
    up = h2n @ w[bt + 'up'].T
    act = (gate / (1.0 + ops.exp(-ops.clip(gate, -80.0, 80.0)))) * up
    coll.add_np(f'blk.{li}.ffn_down.weight', ops.to_numpy(act))
    f = act @ w[bt + 'down'].T
    return x1 + ops.grouped_conv(f, df, w[bt + 'ffn_conv_base'], 1)


def collect(ops, w, taps, ids, embd, stride=8, max_blocks=1024):
    n = taps.shape[0]
    coll = Collector(IN_FEATURES)
    rings = {'k': [ops.zeros((WINDOW, KVH, DH)) for _ in range(L)],
             'v': [ops.zeros((WINDOW, KVH, DH)) for _ in range(L)]}
    mask = ops.array(embd.embed([MASK_ID])[0])
    committed = 0
    pos0 = 0
    blocks = 0
    while pos0 + BLOCK <= n and blocks < max_blocks:
        if committed < pos0:
            commit_context(ops, w, taps, committed, pos0, rings, coll)
            committed = pos0
        anchor = ops.array(embd.embed([int(ids[pos0])])[0])
        cur = ops.stack([anchor] + [mask] * (BLOCK - 1))
        for li in range(L):
            cur = layer_forward(ops, w, rings, cur, pos0, coll, li)
        z = ops.rms(cur, w['output_norm'])
        coll.add_np(SEL_NAME, ops.to_numpy(z[1:BLOCK]))
        _ = z[1:BLOCK] @ w['sel_hidden'].T  # run selector_proj, as in inference
        pos0 += stride
        blocks += 1
    return coll, blocks, committed


# ---------------------------------------------------------------------------
# synthetic weights for --self-test (real checkpoint shapes)

_SYNTH_LINEAR = {
    'tap_fc': (D, TAP_DIM), 'sel_hidden': (SEL_RANK, D),
}
for _l in range(L):
    _b = f'blk.{_l}.'
    _SYNTH_LINEAR.update({
        _b + 'q': (QH * DH, D), _b + 'k': (KVH * DH, D), _b + 'v': (KVH * DH, D),
        _b + 'o': (D, QH * DH), _b + 'gate': (F, D), _b + 'up': (F, D),
        _b + 'down': (D, F), _b + 'attn_conv': (576, D), _b + 'ffn_conv': (576, D),
        _b + 'attn_conv_base': (2, 2, D), _b + 'ffn_conv_base': (2, 2, D),
    })


def synth_weights(ops, seed=7):
    rng = np.random.default_rng(seed)
    w = {}
    for k, shape in _SYNTH_LINEAR.items():
        scale = 0.05 if k.endswith('conv_base') else 0.02
        w[k] = ops.array((rng.standard_normal(shape) * scale).astype(np.float32))
    for l in range(L):
        b = f'blk.{l}.'
        for n, width in (('attn_norm', D), ('ffn_norm', D), ('q_norm', DH), ('k_norm', DH)):
            w[b + n] = ops.array((1.0 + rng.normal(0.0, 0.02, width)).astype(np.float32))
    w['hidden_norm'] = ops.array((1.0 + rng.normal(0.0, 0.02, D)).astype(np.float32))
    w['output_norm'] = ops.array((1.0 + rng.normal(0.0, 0.02, D)).astype(np.float32))
    return w


def _check_imatrix(imat, where, positive=False):
    if set(imat) != set(IN_FEATURES):
        missing = sorted(set(IN_FEATURES) - set(imat))
        extra = sorted(set(imat) - set(IN_FEATURES))
        raise SystemExit(f'{where}: tensor set mismatch missing={missing} extra={extra}')
    for name, n_in in IN_FEATURES.items():
        v = imat[name]
        if v.shape != (n_in,):
            raise SystemExit(f'{where}: {name} shape {v.shape}, want ({n_in},)')
        if not np.isfinite(v).all():
            raise SystemExit(f'{where}: {name} has non-finite entries')
        if not ((v > 0).all() if positive else (v >= 0).all()):
            raise SystemExit(f'{where}: {name} has negative entries')
    kind = 'finite positive' if positive else 'finite non-negative'
    print(f'{where}: 37/37 tensors, {kind}, shapes match in_features')


def self_test(backend, device):
    print(f'self-test: backend={backend} device={device}')
    ops = make_ops(backend, device)
    rng = np.random.default_rng(0xDF2)
    n = 64
    ids = rng.integers(0, V, n, dtype=np.int64)
    taps = (rng.normal(0.0, 0.35, (n, 4, D)).astype(np.float32)).reshape(n, TAP_DIM)
    embd = SynthEmbd(np.random.default_rng(0xEA6))

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'taps.bin')
        write_taps(path, ids, taps)
        ids2, taps2, hdr = load_taps(path)
        assert hdr == dict(version=VERSION, n=n, dim=TAP_DIM), hdr
        assert np.array_equal(ids, ids2), 'token ids round-trip'
        assert np.array_equal(taps, taps2), 'taps round-trip'
        size = os.path.getsize(path)
        print(f'self-test: taps round-trip OK  {size} bytes  header DF2T v1 n={n} dim={TAP_DIM}')

    w = synth_weights(ops)
    coll, blocks, committed = collect(ops, w, taps, ids, embd, stride=8, max_blocks=1024)
    imat = coll.finish()
    print(f'self-test: blocks={blocks} committed_context={committed} '
          f'tensors={len(imat)} backend={ops.name}')
    _check_imatrix(imat, 'self-test', positive=True)
    for name in IN_FEATURES:
        v = imat[name]
        print(f'  {name:34s} in={v.shape[0]:5d} n={coll.counts[name]:4d} '
              f'mean(x^2) min={v.min():.3e} max={v.max():.3e}')
    print('self-test PASS')
    return imat


# ---------------------------------------------------------------------------

def run(args):
    ids, taps, hdr = load_taps(args.taps)
    print(f'taps: {args.taps}  DF2T v{hdr["version"]} n_tokens={hdr["n"]} tap_dim={hdr["dim"]}')

    ops = make_ops(args.backend, args.device)
    print(f'backend: {ops.name}' + (f' ({args.device})' if ops.name == 'torch' else ''))

    embd = EmbdTable(args.embd_gguf)
    print(f'embeddings: {embd.info}; mask token {MASK_ID}')

    wref = ref.Weights(args.model_dir)
    w = {canon: ops.array(wref.get(canon)) for canon in _needed_canons()}
    print(f'model: {args.model_dir} ({wref.kind}); loaded {len(w)} weight tensors')

    coll, blocks, committed = collect(ops, w, taps, ids, embd,
                                      stride=args.stride, max_blocks=args.max_blocks)
    imat = coll.finish()
    _check_imatrix(imat, 'imatrix')
    np.savez(args.out, **imat)
    print(f'wrote {args.out}: {len(imat)} tensors, blocks={blocks}, '
          f'context_tokens={committed}, stride={args.stride}')
    for name in IN_FEATURES:
        v = imat[name]
        print(f'  {name:34s} in={v.shape[0]:5d} n={coll.counts[name]:4d} '
              f'mean(x^2) min={v.min():.3e} max={v.max():.3e}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model-dir', default='/mnt/dura/models/inkling2/dflash2',
                    help='DFlash-2 BF16 safetensors directory (or converted GGUF)')
    ap.add_argument('--taps', help='DF2T tap stream (.bin)')
    ap.add_argument('--out', help='output imatrix (.npz)')
    ap.add_argument('--embd-gguf',
                    default='/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf',
                    help='target GGUF holding token_embd.weight + token_embd_norm.weight')
    ap.add_argument('--max-blocks', type=int, default=1024,
                    help='maximum number of 8-token query blocks (default 1024)')
    ap.add_argument('--stride', type=int, default=8, choices=(4, 8,),
                    help='blocks advance by this many positions (default 8)')
    ap.add_argument('--device', default='cpu', help='torch device (default cpu)')
    ap.add_argument('--backend', choices=('auto', 'torch', 'numpy'), default='auto')
    ap.add_argument('--self-test', action='store_true',
                    help='run the synthetic-taps shape/finiteness self-test')
    args = ap.parse_args()

    if args.self_test:
        self_test(args.backend, args.device)
        return
    if not args.taps or not args.out:
        ap.error('--taps and --out are required (or use --self-test)')
    run(args)


if __name__ == '__main__':
    main()
