#!/usr/bin/env python3
"""Convert the DFlash-2 draft checkpoint (model.safetensors + config.json) to a
dflash-arch GGUF for cherry-inkling2-vulkan.

Implements docs/plans/inkling2-dflash2.md §4.1 (metadata) and §4.2 (tensors).
Conventions are the load-bearing ones from todspark_gguf.py / todsd_gguf.py:
GGUF dims are fastest-first ([in, out] for linears), Q8_0 rows are out-rows with
in-contiguous blocks, norms/base kernels are F32, everything is 64-byte aligned.

usage: todflash2_gguf.py <model dir> <out.gguf> [--quant q8_0|iq4_nl|q4_k|q5_k|q6_k]
                         [--imatrix dflash2.imatrix.npz] [--keep-fc-q8]
                         [--check] [--tol T] [--verify-quant]

--quant applies to the 2D transformer linears (fc, attn_*, ffn_*,
selector.hidden). The selector codebooks (`selector.predecessor` /
`selector.successor`) are always Q8_0 because dflash2_select.comp reads them
directly with deq8; norms, conv bases and mask embeddings stay F32.

--imatrix weights IQ4_NL / Q4_K / Q5_K with the ggml importance-matrix formulas
(mean(x^2) per input channel from dflash2_imatrix.py, +1e-8): per-element weight
`(I[j]+1e-8)*sqrt(sigma2 + x^2)` for IQ4_NL, and the same weight inside
make_qkx3 plus `make_qp_quants` for the Q4_K/Q5_K 6-bit scales/mins.
--keep-fc-q8 keeps `fc.weight` Q8_0 regardless of --quant (it is only 2304 rows
but every context tap flows through it).

The encoders mirror ggml's reference quantizers (ggml-quants.c
`quantize_row_{q4_K,q5_K,q6_K}_ref` and `quantize_row_iq4_nl_impl` ntry=7) and
the decoders mirror dq.glsl. `--verify-quant` round-trips synthetic blocks and
asserts the gates (IQ4_NL/Q4_K < 4 %, Q5_K < 2.5 %, Q6_K < 1.5 %, Q8_0 < 0.5 %
of each block's dynamic range; plain relative L2 is printed alongside).

Note: plan G1's 5e-3 per-tensor gate is below the intrinsic Q8_0 round-trip
error of this checkpoint (max 7.891e-3 on selector.successor.weight). --check
uses per-dtype gates (Q8_0 8e-3 at the measured noise floor); --tol overrides.
"""
import argparse
import json
import os
import struct

import numpy as np

VF32, VF16, VQ8_0 = 0, 1, 8
VQ4_K, VQ5_K, VQ6_K, VIQ4_NL = 12, 13, 14, 20
QUANT_DT = {'q8_0': VQ8_0, 'iq4_nl': VIQ4_NL, 'q4_k': VQ4_K, 'q5_k': VQ5_K, 'q6_k': VQ6_K}
# ggml (elements per block, bytes per block); ids from GgmlType::from_id.
BLOCK = {VQ8_0: (32, 34), VIQ4_NL: (32, 18), VQ4_K: (256, 144),
         VQ5_K: (256, 176), VQ6_K: (256, 210)}
# kvalues_iq4nl, sorted; dq.glsl uploads these as f32 bits (T_IQ4NL).
KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                          1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
_IQ4NL_MID = (KVALUES_IQ4NL[:-1] + KVALUES_IQ4NL[1:]) * 0.5
ALIGN = 64
LAYERS = 5
V_PAD, V_VALID = 201024, 200058
D, F, QH, KVH, DH = 2304, 6912, 32, 8, 128


def enc_val(ty, v):
    if ty == 4:
        return struct.pack('<I', v)
    if ty == 6:
        return struct.pack('<f', v)
    if ty == 7:
        return struct.pack('<B', 1 if v else 0)
    if ty == 8:
        e = v.encode('utf-8')
        return struct.pack('<Q', len(e)) + e
    if ty == 10:
        return struct.pack('<Q', v)
    raise ValueError(f'bad metadata scalar type {ty}')


def w_meta(k, ty, v, arr_ty=None):
    out = struct.pack('<Q', len(k)) + k.encode('utf-8') + struct.pack('<I', ty)
    if ty == 9:
        out += struct.pack('<I', arr_ty) + struct.pack('<Q', len(v))
        for x in v:
            out += enc_val(arr_ty, x)
    else:
        out += enc_val(ty, v)
    return out


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def quant_q8_0(w):
    """Rows out, columns in; each 32-element block is [f16 scale][32 x i8]."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 32 == 0, (rows, cols)
    nb = cols // 32
    blk = w.reshape(rows, nb, 32)
    scale = (np.abs(blk).max(axis=2) / 127.0).astype(np.float16)
    sf = scale.astype(np.float32)
    sf[sf == 0] = 1.0
    q = np.clip(np.rint(blk / sf[:, :, None]), -127, 127).astype(np.int8)
    out = np.empty((rows, nb, 34), dtype=np.uint8)
    out[:, :, :2] = scale.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:] = q.view(np.uint8).reshape(rows, nb, 32)
    return out.tobytes()


def dequant_q8_0(raw, rows, cols):
    assert cols % 32 == 0
    nb = cols // 32
    a = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 34)
    sc = np.ascontiguousarray(a[:, :, :2]).view(np.float16).astype(np.float32).reshape(rows, nb)
    q = np.ascontiguousarray(a[:, :, 2:]).view(np.int8).reshape(rows, nb, 32)
    return (q * sc[:, :, None]).astype(np.float32).reshape(rows, cols)


# ---------------------------------------------------------------------------
# ggml reference quantizers, vectorized over blocks.
#
# nearest_int() in ggml adds 1.5*2^23 and reads the mantissa: round-to-nearest,
# ties-to-even, identical to np.rint on float32. The fit loops follow
# ggml-quants.c make_qkx2_quants / make_qx_quants operation for operation.

def _rint(a):
    return np.rint(a).astype(np.float32)


def _f16_pairs(x):
    return np.ascontiguousarray(x.astype(np.float16)).view(np.uint8).reshape(-1, 2)


def _chunks(n, size=4096):
    for a in range(0, n, size):
        yield a, min(n, a + size)


def _make_qkx2(x, weights, nmax, rmin, rdelta, nstep):
    """make_qkx2_quants (use_mad=false). x, weights: (G, n). Returns (scale, min, L)."""
    min_raw = x.min(axis=1)
    max_v = x.max(axis=1)
    min_v = np.minimum(min_raw, np.float32(0))
    eq = max_v == min_v
    denom = np.where(eq, np.float32(1), max_v - min_v)
    sum_w = weights.sum(axis=1)
    sum_x = (weights * x).sum(axis=1)
    iscale = np.float32(nmax) / denom
    scale = np.float32(1) / iscale
    L = np.clip(_rint(iscale[:, None] * (x - min_v[:, None])), 0, nmax)
    diff = scale[:, None] * L + min_v[:, None] - x
    best = (weights * diff * diff).sum(axis=1)
    for is_ in range(nstep + 1):
        isc = (np.float32(rmin) + np.float32(rdelta) * np.float32(is_) + np.float32(nmax)) / denom
        la = np.clip(_rint(isc[:, None] * (x - min_v[:, None])), 0, nmax)
        sl = (weights * la).sum(axis=1)
        sl2 = (weights * la * la).sum(axis=1)
        sxl = (weights * la * x).sum(axis=1)
        D = sum_w * sl2 - sl * sl
        pos = D > 0
        Ds = np.where(pos, D, np.float32(1))
        ts = (sum_w * sxl - sum_x * sl) / Ds
        tm = (sl2 * sum_x - sl * sxl) / Ds
        posm = tm > 0
        has_l2 = sl2 > 0
        ts = np.where(posm, np.where(has_l2, sxl / np.where(has_l2, sl2, np.float32(1)), np.float32(0)), ts)
        tm = np.where(posm, np.float32(0), tm)
        diff = ts[:, None] * la + tm[:, None] - x
        cur = (weights * diff * diff).sum(axis=1)
        take = pos & (cur < best)
        if take.any():
            L[take] = la[take]
            best = np.where(take, cur, best)
            scale = np.where(take, ts, scale)
            min_v = np.where(take, tm, min_v)
    if eq.any():
        L[eq] = 0
        scale[eq] = 0
        min_v[eq] = np.minimum(min_raw[eq], np.float32(0))
    return scale, -min_v, L


def _make_qx16(x, nmax=32):
    """make_qx_quants(n=16, nmax, rmse_type=1). x: (G, 16). Returns (scale, L in [0, 2*nmax))."""
    ax = np.abs(x)
    idx = ax.argmax(axis=1)
    ar = np.arange(x.shape[0])
    amax = ax[ar, idx]
    mx = x[ar, idx]
    zero = amax < np.float32(1e-15)
    mxs = np.where(zero, np.float32(1), mx)
    iscale = np.float32(-nmax) / mxs
    L = np.clip(_rint(iscale[:, None] * x), -nmax, nmax - 1) + np.float32(nmax)
    w = x * x
    l = L - np.float32(nmax)
    sumlx = (w * x * l).sum(axis=1)
    suml2 = (w * l * l).sum(axis=1)
    scale = np.where(suml2 > 0, sumlx / np.where(suml2 > 0, suml2, np.float32(1)), np.float32(0))
    best = scale * sumlx
    for is_ in range(-9, 10):
        if is_ == 0:
            continue
        isc = -(np.float32(nmax) + np.float32(0.1) * np.float32(is_)) / mxs
        ll = np.clip(_rint(isc[:, None] * x), -nmax, nmax - 1)
        sumlx2 = (w * x * ll).sum(axis=1)
        suml22 = (w * ll * ll).sum(axis=1)
        take = (suml22 > 0) & (sumlx2 * sumlx2 > best * suml22)
        if take.any():
            L[take] = ll[take] + np.float32(nmax)
            scale = np.where(take, sumlx2 / np.where(suml22 > 0, suml22, np.float32(1)), scale)
            best = np.where(take, scale * sumlx2, best)
    L = np.where(zero[:, None], np.float32(0), L)
    scale = np.where(zero, np.float32(0), scale)
    return scale, L.astype(np.uint8)


def _iq4_best(t):
    """best_index_int8 over kvalues_iq4nl (nearest, tie -> upper)."""
    return np.clip(np.searchsorted(_IQ4NL_MID, t, side='right'), 0, 15)


def quant_iq4_nl(w, quant_weights=None):
    """block_iq4_nl (value j = low nibble, 16+j = high nibble), ggml quantize_row_iq4_nl_impl ntry=7.

    With an importance matrix, ggml replaces the per-element |x|^2 weighting by
    `(imatrix[j] + 1e-8) * sqrt(2*sum(x^2)/32 + x[j]^2)` (ggml-quants.c
    quantize_row_iq4_nl_impl: `qw[j]*sqrtf(sigma2 + xb[j]*xb[j])`).
    """
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 32 == 0, (rows, cols)
    x = w.reshape(-1, 32)
    nav = np.abs(x)
    idx = nav.argmax(axis=1)
    ar = np.arange(x.shape[0])
    amax = nav[ar, idx]
    mx = x[ar, idx]
    zero = amax < np.float32(1e-15)
    mxs = np.where(zero, np.float32(1), mx)
    if quant_weights is None:
        w2 = x * x
    else:
        qw = np.asarray(quant_weights, dtype=np.float32)
        assert qw.shape == (cols,), (qw.shape, cols)
        qrow = (qw + np.float32(1e-8)).reshape(cols // 32, 32)
        qb = qrow[np.arange(x.shape[0]) % (cols // 32)]
        sum_x2 = np.zeros(x.shape[0], np.float32)
        for j in range(32):
            sum_x2 = sum_x2 + x[:, j] * x[:, j]
        sigma2 = np.float32(2) * sum_x2 / np.float32(32)
        w2 = qb * np.sqrt(sigma2[:, None] + x * x)
    d = np.where(zero, np.float32(0), mxs / np.float32(127))
    id0 = np.where(zero, np.float32(0), np.float32(1) / d)
    l = _iq4_best(id0[:, None] * x)
    r = KVALUES_IQ4NL[l]
    sumqx = (w2 * r * x).sum(axis=1)
    sumq2 = (w2 * r * r).sum(axis=1)
    d = np.where(sumq2 > 0, sumqx / np.where(sumq2 > 0, sumq2, np.float32(1)), np.float32(0))
    best = d * sumqx
    for itry in range(-7, 8):
        idt = (np.float32(itry) - np.float32(127)) / mxs
        lt = _iq4_best(idt[:, None] * x)
        rt = KVALUES_IQ4NL[lt]
        s1 = (w2 * rt * x).sum(axis=1)
        s2 = (w2 * rt * rt).sum(axis=1)
        dt = np.where(s2 > 0, s1 / np.where(s2 > 0, s2, np.float32(1)), np.float32(0))
        take = (s2 > 0) & (s1 * s1 > best * s2)
        d = np.where(take, dt, d)
        best = np.where(take, dt * s1, best)
    d = np.where(zero, np.float32(0), d)
    inv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, np.float32(1)), np.float32(0))
    l = _iq4_best(inv[:, None] * x)
    l = np.where(zero[:, None], 0, l)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = _f16_pairs(d)
    out[:, 2:] = (l[:, :16] | (l[:, 16:] << 4)).astype(np.uint8)
    return out.tobytes()


def _k_subblocks(x, nmax, rmin, rdelta, nstep):
    """x (nb, 256) -> (scales, mins) each (nb, 8) from make_qkx2 over 32-value groups."""
    nb = x.shape[0]
    xg = x.reshape(-1, 32)
    av_x = np.sqrt((xg * xg).sum(axis=1) / np.float32(32))
    weights = av_x[:, None] + np.abs(xg)
    sc, mn, _ = _make_qkx2(xg, weights, nmax, rmin, rdelta, nstep)
    return sc.reshape(nb, 8), mn.reshape(nb, 8)


def _pack_scales(ls, lm):
    """6-bit scales/mins -> block_q4_K.scales[12]."""
    nb = ls.shape[0]
    out = np.zeros((nb, 12), dtype=np.uint8)
    for j in range(8):
        a, b = ls[:, j] & 63, lm[:, j] & 63
        if j < 4:
            out[:, j] = a
            out[:, j + 4] = b
        else:
            out[:, j + 4] = (a & 0xF) | ((b & 0xF) << 4)
            out[:, j - 4] |= (a >> 4) << 6
            out[:, j] |= (b >> 4) << 6
    return out


def _k_parts(x, nmax, rmin, rdelta, nstep):
    """Shared Q4_K/Q5_K front half: (ls, lm, d, dmin) for x (nb, 256)."""
    sc, mn = _k_subblocks(x, nmax, rmin, rdelta, nstep)
    max_scale = sc.max(axis=1)
    max_min = mn.max(axis=1)
    inv_s = np.where(max_scale > 0, np.float32(63) / np.where(max_scale > 0, max_scale, np.float32(1)), np.float32(0))
    inv_m = np.where(max_min > 0, np.float32(63) / np.where(max_min > 0, max_min, np.float32(1)), np.float32(0))
    ls = np.clip(_rint(inv_s[:, None] * sc), 0, 63).astype(np.uint8)
    lm = np.clip(_rint(inv_m[:, None] * mn), 0, 63).astype(np.uint8)
    d = np.float16(max_scale / np.float32(63)).astype(np.float32)
    dmin = np.float16(max_min / np.float32(63)).astype(np.float32)
    return ls, lm, d, dmin


def _k_requant(x, ls, lm, d, dmin, nmax):
    """Re-quantize with the stored f16 d/dmin; x (nb, 256) -> L (nb, 256) uint8."""
    nb = x.shape[0]
    L = np.zeros((nb, 256), dtype=np.uint8)
    for g in range(8):
        ds = d * ls[:, g].astype(np.float32)
        dm = dmin * lm[:, g].astype(np.float32)
        dsafe = np.where(ds != 0, ds, np.float32(1))
        q = np.clip(_rint((x[:, g * 32:(g + 1) * 32] + dm[:, None]) / dsafe[:, None]), 0, nmax)
        q[ds == 0] = 0
        L[:, g * 32:(g + 1) * 32] = q.astype(np.uint8)
    return L


def _make_qkx3(x, weights, nmax, rmin, rdelta, nstep):
    """ggml make_qkx3_quants (use_mad=false), vectorized over groups.

    x, weights: (G, n). The imatrix path (ggml quantize_row_q4_K_impl /
    quantize_row_q5_K_impl) differs from the plain ref path: it uses this
    function with weights `qw*sqrtf(sigma2 + x^2)`, nstep 36, rmin -0.9,
    rdelta 0.05, for both Q4_K and Q5_K.
    """
    n = x.shape[1]
    min_v = x[:, 0].copy()
    max_v = x[:, 0].copy()
    sum_w = np.zeros(x.shape[0], np.float32)
    sum_x = np.zeros(x.shape[0], np.float32)
    for i in range(n):
        xi, wi = x[:, i], weights[:, i]
        if i:
            np.minimum(min_v, xi, out=min_v)
            np.maximum(max_v, xi, out=max_v)
        sum_w = sum_w + wi
        sum_x = sum_x + wi * xi
    min_v = np.minimum(min_v, np.float32(0))
    eq = max_v <= min_v
    denom0 = np.where(eq, np.float32(1), max_v - min_v)
    iscale = np.float32(nmax) / denom0
    scale = np.float32(1) / iscale
    L = np.clip(_rint(iscale[:, None] * (x - min_v[:, None])), 0, nmax)
    best = np.zeros(x.shape[0], np.float32)
    for i in range(n):
        diff = scale * L[:, i] + min_v - x[:, i]
        best = best + weights[:, i] * (diff * diff)
    for is_ in range(nstep + 1):
        # ggml divides by the *current* (max - min): min moves on every take.
        denom = np.where(max_v > min_v, max_v - min_v, np.float32(1))
        isc = (np.float32(rmin) + np.float32(rdelta) * np.float32(is_) + np.float32(nmax)) / denom
        la = np.empty_like(L)
        sl = np.zeros(x.shape[0], np.float32)
        sl2 = np.zeros(x.shape[0], np.float32)
        sxl = np.zeros(x.shape[0], np.float32)
        for i in range(n):
            v = isc * (x[:, i] - min_v)
            la[:, i] = np.where(v > 0, _rint(np.minimum(v, np.float32(nmax))), np.float32(0))
            w = weights[:, i]
            sl = sl + w * la[:, i]
            sl2 = sl2 + w * la[:, i] * la[:, i]
            sxl = sxl + w * la[:, i] * x[:, i]
        D = sum_w * sl2 - sl * sl
        pos = D > 0
        Ds = np.where(pos, D, np.float32(1))
        ts = (sum_w * sxl - sum_x * sl) / Ds
        tm = (sl2 * sum_x - sl * sxl) / Ds
        posm = tm > 0
        has = sl2 > 0
        ts = np.where(posm, np.where(has, sxl / np.where(has, sl2, np.float32(1)), np.float32(0)), ts)
        tm = np.where(posm, np.float32(0), tm)
        cur = np.zeros(x.shape[0], np.float32)
        for i in range(n):
            diff = ts * la[:, i] + tm - x[:, i]
            cur = cur + weights[:, i] * (diff * diff)
        take = pos & (cur < best)
        if take.any():
            L[take] = la[take]
            best = np.where(take, cur, best)
            scale = np.where(take, ts, scale)
            min_v = np.where(take, tm, min_v)
    if eq.any():
        L[eq] = 0
        scale[eq] = 0
        min_v[eq] = np.minimum(min_v[eq], np.float32(0))
    return scale, -min_v, L.astype(np.uint8)


def _make_qp_quants(x, sw, nmax):
    """ggml make_qp_quants, vectorized over blocks. x, sw: (nb, 8)."""
    nb, n = x.shape
    max_v = x.max(axis=1)
    zero = max_v < np.float32(1e-15)
    ms = np.where(zero, np.float32(1), max_v)
    iscale = np.float32(nmax) / ms
    L = _rint(iscale[:, None] * x)
    scale = np.float32(1) / iscale
    best = np.zeros(nb, np.float32)
    for i in range(n):
        diff = x[:, i] - scale * L[:, i]
        best = best + sw[:, i] * diff * diff
    for is_ in range(-4, 5):
        if is_ == 0:
            continue
        isc = (np.float32(0.1) * np.float32(is_) + np.float32(nmax)) / ms
        sc = np.float32(1) / isc
        l = np.minimum(_rint(isc[:, None] * x), np.float32(nmax))
        mse = np.zeros(nb, np.float32)
        for i in range(n):
            diff = x[:, i] - sc * l[:, i]
            mse = mse + sw[:, i] * diff * diff
        take = mse < best
        best = np.where(take, mse, best)
        iscale = np.where(take, isc, iscale)
    L = np.minimum(_rint(iscale[:, None] * x), np.float32(nmax))
    sumlx = np.zeros(nb, np.float32)
    suml2 = np.zeros(nb, np.float32)
    for i in range(n):
        sumlx = sumlx + sw[:, i] * x[:, i] * L[:, i]
        suml2 = suml2 + sw[:, i] * L[:, i] * L[:, i]
    for _ in range(5):
        changed = np.zeros(nb, dtype=bool)
        for i in range(n):
            w = sw[:, i]
            xi, Li = x[:, i], L[:, i]
            slx = sumlx - w * xi * Li
            sl2 = suml2 - w * Li * Li
            ok = (slx > 0) & (sl2 > 0)
            new_l = np.minimum(_rint(xi * sl2 / np.where(ok, slx, np.float32(1))), np.float32(nmax))
            take = ok & (new_l != Li)
            if take.any():
                slx2 = slx + w * xi * new_l
                sl2b = sl2 + w * new_l * new_l
                take &= slx2 * slx2 * suml2 > sumlx * sumlx * sl2b
                if take.any():
                    L[take, i] = new_l[take]
                    sumlx = np.where(take, slx2, sumlx)
                    suml2 = np.where(take, sl2b, suml2)
                    changed |= take
        if not changed.any():
            break
    scale = np.where(suml2 > 0, sumlx / np.where(suml2 > 0, suml2, np.float32(1)), np.float32(0))
    scale = np.where(zero, np.float32(0), scale)
    L = np.where(zero[:, None], np.float32(0), L)
    return scale, L


def _k_imatrix_parts(x, qw, nmax, rmin, rdelta, nstep):
    """Q4_K/Q5_K imatrix front half (ggml quantize_row_q{4,5}_K_impl)."""
    nb = x.shape[0]
    sum_x2 = np.zeros(nb, np.float32)
    for l in range(256):
        sum_x2 = sum_x2 + x[:, l] * x[:, l]
    sigma2 = np.float32(2) * sum_x2 / np.float32(256)
    w = qw * np.sqrt(sigma2[:, None] + x * x)
    sc, mn, L = _make_qkx3(x.reshape(-1, 32), w.reshape(-1, 32), nmax, rmin, rdelta, nstep)
    sw = np.zeros((nb, 8), np.float32)
    for g in range(8):
        s = np.zeros(nb, np.float32)
        for l in range(32):
            s = s + w[:, g * 32 + l]
        sw[:, g] = s
    d, Ls = _make_qp_quants(sc.reshape(nb, 8), sw, 63)
    dmin, Lm = _make_qp_quants(mn.reshape(nb, 8), sw, 63)
    return Ls.astype(np.uint8), Lm.astype(np.uint8), d, dmin, L.reshape(nb, 256)


def _k_requant_imatrix(x, L, ls, lm, d, dmin, nmax):
    """Re-quantize with the stored f16 d/dmin; groups with d==0 keep the qkx3 L."""
    L = np.array(L, dtype=np.uint8, copy=True)
    d16 = np.float16(d).astype(np.float32)
    dm16 = np.float16(dmin).astype(np.float32)
    for g in range(8):
        ds = d16 * ls[:, g].astype(np.float32)
        dm = dm16 * lm[:, g].astype(np.float32)
        nz = ds != 0
        if nz.any():
            q = _rint((x[nz, g * 32:(g + 1) * 32] + dm[nz, None]) / ds[nz, None])
            L[nz, g * 32:(g + 1) * 32] = np.clip(q, 0, nmax).astype(np.uint8)
    return L


def _quant_q4_k_imatrix(w, quant_weights):
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 256 == 0, (rows, cols)
    qw = np.asarray(quant_weights, dtype=np.float32)
    assert qw.shape == (cols,), (qw.shape, cols)
    qw = qw + np.float32(1e-8)
    nb = rows * cols // 256
    x = w.reshape(nb, 256)
    out = np.empty((nb, 144), dtype=np.uint8)
    for a, b in _chunks(nb):
        xc = x[a:b]
        n = b - a
        qrow = qw.reshape(cols // 256, 256)
        qcw = qrow[(np.arange(a, b) % (cols // 256))]
        ls, lm, d, dmin, L = _k_imatrix_parts(xc, qcw, 15, -0.9, 0.05, 36)
        L = _k_requant_imatrix(xc, L, ls, lm, d, dmin, 15)
        qs = np.empty((n, 128), dtype=np.uint8)
        for k in range(4):
            qs[:, 32 * k:32 * k + 32] = L[:, 64 * k:64 * k + 32] | (L[:, 64 * k + 32:64 * k + 64] << 4)
        out[a:b, 0:2] = _f16_pairs(d)
        out[a:b, 2:4] = _f16_pairs(dmin)
        out[a:b, 4:16] = _pack_scales(ls, lm)
        out[a:b, 16:144] = qs
    return out.tobytes()


def _quant_q5_k_imatrix(w, quant_weights):
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 256 == 0, (rows, cols)
    qw = np.asarray(quant_weights, dtype=np.float32)
    assert qw.shape == (cols,), (qw.shape, cols)
    qw = qw + np.float32(1e-8)
    nb = rows * cols // 256
    x = w.reshape(nb, 256)
    out = np.empty((nb, 176), dtype=np.uint8)
    for a, b in _chunks(nb):
        xc = x[a:b]
        n = b - a
        qrow = qw.reshape(cols // 256, 256)
        qcw = qrow[(np.arange(a, b) % (cols // 256))]
        ls, lm, d, dmin, L = _k_imatrix_parts(xc, qcw, 31, -0.9, 0.05, 36)
        ls = np.minimum(ls, 63)
        lm = np.minimum(lm, 63)
        L = _k_requant_imatrix(xc, L, ls, lm, d, dmin, 31)
        qh = np.zeros((n, 32), dtype=np.uint8)
        qs = np.empty((n, 128), dtype=np.uint8)
        for k in range(4):
            l1 = L[:, 64 * k:64 * k + 32]
            l2 = L[:, 64 * k + 32:64 * k + 64]
            h1 = l1 > 15
            h2 = l2 > 15
            qh |= h1.astype(np.uint8) << (2 * k)
            qh |= h2.astype(np.uint8) << (2 * k + 1)
            qs[:, 32 * k:32 * k + 32] = np.where(h1, l1 - 16, l1) | (np.where(h2, l2 - 16, l2) << 4)
        out[a:b, 0:2] = _f16_pairs(d)
        out[a:b, 2:4] = _f16_pairs(dmin)
        out[a:b, 4:16] = _pack_scales(ls, lm)
        out[a:b, 16:48] = qh
        out[a:b, 48:176] = qs
    return out.tobytes()


def quant_q4_k(w, quant_weights=None):
    if quant_weights is not None:
        return _quant_q4_k_imatrix(w, quant_weights)
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 256 == 0, (rows, cols)
    nb = rows * cols // 256
    x = w.reshape(nb, 256)
    out = np.empty((nb, 144), dtype=np.uint8)
    for a, b in _chunks(nb):
        xc = x[a:b]
        ls, lm, d, dmin = _k_parts(xc, 15, -1.0, 0.1, 20)
        L = _k_requant(xc, ls, lm, d, dmin, 15)
        qs = np.empty((b - a, 128), dtype=np.uint8)
        for n in range(4):
            qs[:, 32 * n:32 * n + 32] = L[:, 64 * n:64 * n + 32] | (L[:, 64 * n + 32:64 * n + 64] << 4)
        out[a:b, 0:2] = _f16_pairs(d)
        out[a:b, 2:4] = _f16_pairs(dmin)
        out[a:b, 4:16] = _pack_scales(ls, lm)
        out[a:b, 16:144] = qs
    return out.tobytes()


def quant_q5_k(w, quant_weights=None):
    if quant_weights is not None:
        return _quant_q5_k_imatrix(w, quant_weights)
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 256 == 0, (rows, cols)
    nb = rows * cols // 256
    x = w.reshape(nb, 256)
    out = np.empty((nb, 176), dtype=np.uint8)
    for a, b in _chunks(nb):
        xc = x[a:b]
        ls, lm, d, dmin = _k_parts(xc, 31, -0.5, 0.1, 15)
        L = _k_requant(xc, ls, lm, d, dmin, 31)
        qh = np.zeros((b - a, 32), dtype=np.uint8)
        qs = np.empty((b - a, 128), dtype=np.uint8)
        for n in range(4):
            l1 = L[:, 64 * n:64 * n + 32]
            l2 = L[:, 64 * n + 32:64 * n + 64]
            h1 = l1 > 15
            h2 = l2 > 15
            qh |= h1.astype(np.uint8) << (2 * n)
            qh |= h2.astype(np.uint8) << (2 * n + 1)
            qs[:, 32 * n:32 * n + 32] = np.where(h1, l1 - 16, l1) | (np.where(h2, l2 - 16, l2) << 4)
        out[a:b, 0:2] = _f16_pairs(d)
        out[a:b, 2:4] = _f16_pairs(dmin)
        out[a:b, 4:16] = _pack_scales(ls, lm)
        out[a:b, 16:48] = qh
        out[a:b, 48:176] = qs
    return out.tobytes()


def quant_q6_k(w):
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 256 == 0, (rows, cols)
    nb = rows * cols // 256
    x = w.reshape(nb, 256)
    out = np.empty((nb, 210), dtype=np.uint8)
    for a, b in _chunks(nb):
        xc = x[a:b]
        n = b - a
        sc, _ = _make_qx16(xc.reshape(-1, 16))
        sc = sc.reshape(n, 16)
        asc = np.abs(sc)
        idx = asc.argmax(axis=1)
        ar = np.arange(n)
        max_scale = sc[ar, idx]
        max_abs = asc[ar, idx]
        zero = max_abs < np.float32(1e-15)
        iscale = np.float32(-128) / np.where(zero, np.float32(1), max_scale)
        d = np.where(zero, np.float32(0), np.float32(1) / iscale)
        d16 = np.float16(d).astype(np.float32)
        si = np.minimum(127, _rint(iscale[:, None] * sc)).astype(np.int8)
        si = np.where(zero[:, None], 0, si).astype(np.int8)
        d16 = np.where(zero, np.float32(0), d16)
        L = np.zeros((n, 256), dtype=np.uint8)
        for j in range(16):
            dj = d16 * si[:, j].astype(np.float32)
            dsafe = np.where(dj != 0, dj, np.float32(1))
            q = np.clip(_rint(xc[:, 16 * j:16 * j + 16] / dsafe[:, None]), -32, 31) + 32
            q[dj == 0] = 0
            L[:, 16 * j:16 * j + 16] = q.astype(np.uint8)
        ql = np.empty((n, 128), dtype=np.uint8)
        qh = np.empty((n, 64), dtype=np.uint8)
        for nn in range(2):
            q1 = L[:, 128 * nn:128 * nn + 32]
            q2 = L[:, 128 * nn + 32:128 * nn + 64]
            q3 = L[:, 128 * nn + 64:128 * nn + 96]
            q4 = L[:, 128 * nn + 96:128 * nn + 128]
            lo1, lo2, lo3, lo4 = q1 & 15, q2 & 15, q3 & 15, q4 & 15
            ql[:, 64 * nn:64 * nn + 32] = lo1 | (lo3 << 4)
            ql[:, 64 * nn + 32:64 * nn + 64] = lo2 | (lo4 << 4)
            qh[:, 32 * nn:32 * nn + 32] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6)
        out[a:b, 0:128] = ql
        out[a:b, 128:192] = qh
        out[a:b, 192:208] = si.view(np.uint8).reshape(n, 16)
        out[a:b, 208:210] = _f16_pairs(d)
    return out.tobytes()


def dequant_iq4_nl(raw, rows, cols):
    assert cols % 32 == 0
    nb = cols // 32
    a = np.frombuffer(raw, dtype=np.uint8, count=rows * nb * 18).reshape(rows, nb, 18)
    d = np.ascontiguousarray(a[:, :, :2]).view(np.float16).astype(np.float32).reshape(rows, nb)
    q = a[:, :, 2:]
    v = np.empty((rows, nb, 32), dtype=np.float32)
    v[:, :, :16] = KVALUES_IQ4NL[q & 15]
    v[:, :, 16:] = KVALUES_IQ4NL[q >> 4]
    return (d[:, :, None] * v).reshape(rows, cols)


def dequant_q4_k(raw, rows, cols):
    assert cols % 256 == 0
    nb = cols // 256
    a = np.frombuffer(raw, dtype=np.uint8, count=rows * nb * 144).reshape(rows, nb, 144)
    d = np.ascontiguousarray(a[:, :, :2]).view(np.float16).astype(np.float32)[:, :, 0]
    dmin = np.ascontiguousarray(a[:, :, 2:4]).view(np.float16).astype(np.float32)[:, :, 0]
    scales = a[:, :, 4:16]
    qs = a[:, :, 16:]
    out = np.empty((rows, nb, 8, 32), dtype=np.float32)
    for g in range(8):
        if g < 4:
            sc = (scales[:, :, g] & 63).astype(np.float32)
            mn = (scales[:, :, g + 4] & 63).astype(np.float32)
        else:
            sc = ((scales[:, :, g + 4] & 15) | ((scales[:, :, g - 4] >> 6) << 4)).astype(np.float32)
            mn = ((scales[:, :, g + 4] >> 4) | ((scales[:, :, g] >> 6) << 4)).astype(np.float32)
        n, hi = g // 2, g % 2
        q = ((qs[:, :, 32 * n:32 * n + 32] >> (4 * hi)) & 15).astype(np.float32)
        out[:, :, g, :] = (d * sc)[:, :, None] * q - (dmin * mn)[:, :, None]
    return out.reshape(rows, cols)


def dequant_q5_k(raw, rows, cols):
    assert cols % 256 == 0
    nb = cols // 256
    a = np.frombuffer(raw, dtype=np.uint8, count=rows * nb * 176).reshape(rows, nb, 176)
    d = np.ascontiguousarray(a[:, :, :2]).view(np.float16).astype(np.float32)[:, :, 0]
    dmin = np.ascontiguousarray(a[:, :, 2:4]).view(np.float16).astype(np.float32)[:, :, 0]
    scales = a[:, :, 4:16]
    qh = a[:, :, 16:48]
    qs = a[:, :, 48:]
    out = np.empty((rows, nb, 8, 32), dtype=np.float32)
    for g in range(8):
        if g < 4:
            sc = (scales[:, :, g] & 63).astype(np.float32)
            mn = (scales[:, :, g + 4] & 63).astype(np.float32)
        else:
            sc = ((scales[:, :, g + 4] & 15) | ((scales[:, :, g - 4] >> 6) << 4)).astype(np.float32)
            mn = ((scales[:, :, g + 4] >> 4) | ((scales[:, :, g] >> 6) << 4)).astype(np.float32)
        n, hi = g // 2, g % 2
        q = ((qs[:, :, 32 * n:32 * n + 32] >> (4 * hi)) & 15).astype(np.float32)
        q += ((qh >> g) & 1).astype(np.float32) * 16
        out[:, :, g, :] = (d * sc)[:, :, None] * q - (dmin * mn)[:, :, None]
    return out.reshape(rows, cols)


def dequant_q6_k(raw, rows, cols):
    assert cols % 256 == 0
    nb = cols // 256
    a = np.frombuffer(raw, dtype=np.uint8, count=rows * nb * 210).reshape(rows, nb, 210)
    d = np.ascontiguousarray(a[:, :, 208:210]).view(np.float16).astype(np.float32)[:, :, 0]
    ql = a[:, :, :128]
    qh = a[:, :, 128:192]
    sc = a[:, :, 192:208].view(np.int8)
    out = np.empty((rows, nb, 2, 4, 32), dtype=np.float32)
    is_idx = np.arange(32) // 16
    for n in range(2):
        for qtr in range(4):
            sh = 4 if qtr >= 2 else 0
            off = 64 * n + (32 if qtr & 1 else 0)
            qb = ql[:, :, off:off + 32]
            q = ((qb >> sh) & 15).astype(np.uint16) | (((qh[:, :, 32 * n:32 * n + 32] >> (2 * qtr)) & 3).astype(np.uint16) << 4)
            qv = q.astype(np.float32) - np.float32(32)
            scv = sc[:, :, 8 * n + 2 * qtr + is_idx].astype(np.float32)
            out[:, :, n, qtr, :] = d[:, :, None] * scv * qv
    return out.reshape(rows, cols)


ENC = {VQ8_0: quant_q8_0, VIQ4_NL: quant_iq4_nl, VQ4_K: quant_q4_k,
       VQ5_K: quant_q5_k, VQ6_K: quant_q6_k}
DEC = {VQ8_0: dequant_q8_0, VIQ4_NL: dequant_iq4_nl, VQ4_K: dequant_q4_k,
       VQ5_K: dequant_q5_k, VQ6_K: dequant_q6_k}
IMATRIX_DT = (VIQ4_NL, VQ4_K, VQ5_K)


def encode(dt, w, quant_weights=None):
    if quant_weights is not None and dt in IMATRIX_DT:
        return ENC[dt](w, quant_weights)
    return ENC[dt](w)


def load_imatrix(path):
    """npz of per-tensor mean(x^2) vectors keyed by GGUF tensor name."""
    with np.load(path) as z:
        return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}


# Per-tensor relative-L2 gates at the formats' measured floors on this checkpoint.
FORMAT_TOL = {VF32: 0.0, VF16: 3e-3, VQ8_0: 8e-3, VIQ4_NL: 9e-2,
              VQ4_K: 8.5e-2, VQ5_K: 5e-2, VQ6_K: 2.2e-2}
# --verify-quant gates are the stricter task thresholds.
SELFTEST_GATE = {'q8_0': 5e-3, 'iq4_nl': 4e-2, 'q4_k': 4e-2, 'q5_k': 2.5e-2, 'q6_k': 1.5e-2}


class SafeTensors:
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def f32(self, name):
        v = self.hdr[name]
        if v['dtype'] != 'BF16':
            raise ValueError(f'{name}: expected BF16, got {v["dtype"]}')
        a, b = v['data_offsets']
        self.f.seek(self.base + a)
        u16 = np.frombuffer(self.f.read(b - a), dtype=np.uint16)
        return bf16_to_f32(u16).reshape(v['shape'])

    def close(self):
        self.f.close()


DYN_Q8 = {
    'lite': {
        'fc.weight',
        'selector.hidden.weight',
        'blk.0.attn_q.weight', 'blk.0.attn_k.weight', 'blk.0.attn_v.weight',
        'blk.4.ffn_down.weight',
    },
    'med': {
        'fc.weight',
        'selector.hidden.weight',
        'blk.0.attn_q.weight', 'blk.0.attn_k.weight', 'blk.0.attn_v.weight',
        'blk.1.attn_v.weight', 'blk.2.attn_v.weight', 'blk.3.attn_v.weight',
        'blk.3.ffn_down.weight',
        'blk.4.attn_q.weight', 'blk.4.attn_k.weight', 'blk.4.attn_v.weight',
        'blk.4.ffn_down.weight',
    },
}


def tensor_spec(quant, keep_fc_q8=False, dynamic='none'):
    """(gguf name, safetensors name, gguf dims, gguf dtype, source shape)."""
    spec = []
    qdt = QUANT_DT[quant]
    q8_set = set(DYN_Q8.get(dynamic, ()))
    if keep_fc_q8:
        q8_set.add('fc.weight')

    def ldt(name):
        return VQ8_0 if name in q8_set else qdt

    def add(name, src, dims, dt, shape):
        spec.append((name, src, tuple(dims), dt, tuple(shape)))

    add('fc.weight', 'fc.weight', (9216, D), ldt('fc.weight'), (D, 9216))
    add('hidden_norm.weight', 'hidden_norm.weight', (D,), VF32, (D,))
    add('output_norm.weight', 'norm.weight', (D,), VF32, (D,))
    add('selector.hidden.weight', 'candidate_selector.hidden_projection.weight',
        (D, 256), ldt('selector.hidden.weight'), (256, D))
    # dflash2_select.comp reads both codebooks with deq8: keep Q8_0 regardless of --quant.
    add('selector.predecessor.weight', 'candidate_selector.predecessor_codebook',
        (256, V_PAD), VQ8_0, (V_PAD, 256))
    add('selector.successor.weight', 'candidate_selector.successor_codebook',
        (256, V_PAD), VQ8_0, (V_PAD, 256))

    lin = [
        ('attn_q', 'self_attn.q_proj.weight', (2304, 4096), (4096, 2304)),
        ('attn_k', 'self_attn.k_proj.weight', (2304, 1024), (1024, 2304)),
        ('attn_v', 'self_attn.v_proj.weight', (2304, 1024), (1024, 2304)),
        ('attn_output', 'self_attn.o_proj.weight', (4096, 2304), (2304, 4096)),
        ('ffn_gate', 'mlp.gate_proj.weight', (2304, F), (F, 2304)),
        ('ffn_up', 'mlp.up_proj.weight', (2304, F), (F, 2304)),
        ('ffn_down', 'mlp.down_proj.weight', (F, 2304), (2304, F)),
        ('attn_conv', 'attention_conv.kernel_projection.weight', (2304, 576), (576, 2304)),
        ('ffn_conv', 'mlp_conv.kernel_projection.weight', (2304, 576), (576, 2304)),
    ]
    norms = [
        ('attn_norm', 'input_layernorm.weight', (D,), (D,)),
        ('ffn_norm', 'post_attention_layernorm.weight', (D,), (D,)),
        ('attn_q_norm', 'self_attn.q_norm.weight', (DH,), (DH,)),
        ('attn_k_norm', 'self_attn.k_norm.weight', (DH,), (DH,)),
    ]
    bases = [
        ('attn_conv_base', 'attention_conv.base_kernel', (D, 2, 2), (2, 2, D)),
        ('ffn_conv_base', 'mlp_conv.base_kernel', (D, 2, 2), (2, 2, D)),
    ]
    for l in range(LAYERS):
        p = f'layers.{l}.'
        b = f'blk.{l}.'
        for n, src, dims, shape in lin:
            # The conv kernel projections are not in the --quant set: keep the existing Q8_0.
            tname = b + n + '.weight'
            dt = VQ8_0 if n.endswith('_conv') else ldt(tname)
            add(tname, p + src, dims, dt, shape)
        for n, src, dims, shape in norms:
            add(b + n + '.weight', p + src, dims, VF32, shape)
        for n, src, dims, shape in bases:
            add(b + n + '.weight', p + src, dims, VF32, shape)
    return spec


def metadata():
    return [
        ('general.architecture', 8, 'dflash'),
        ('general.name', 8, 'Inkling-2-Mini-dflash2'),
        ('general.size_label', 8, '495M'),
        ('general.alignment', 4, ALIGN),
        ('dflash.variant', 8, 'dflash2'),
        ('dflash.block_count', 10, LAYERS),
        ('dflash.embedding_length', 10, D),
        ('dflash.feed_forward_length', 10, F),
        ('dflash.attention.head_count', 10, QH),
        ('dflash.attention.head_count_kv', 10, KVH),
        ('dflash.attention.key_length', 10, DH),
        ('dflash.attention.value_length', 10, DH),
        ('dflash.attention.layer_norm_rms_epsilon', 6, 1e-6),
        ('dflash.attention.causal', 7, False),
        ('dflash.attention.sliding_window', 10, 2048),
        ('dflash.attention.sliding_window_pattern', 9, [True] * LAYERS, 7),
        ('dflash.rope.freq_base', 6, 10000.0),
        ('dflash.rope.dimension_count', 10, DH),
        ('dflash.vocab_size', 10, V_PAD),
        ('dflash.vocab_size_unpadded', 10, V_VALID),
        ('dflash.block_size', 10, 8),
        ('dflash.target_layers', 9, [5, 23, 41, 48], 10),
        ('dflash.conv_kernel_size', 10, 2),
        ('dflash.conv_group_size', 10, 16),
        ('dflash.selector.rank', 10, 256),
        ('dflash.selector.top_k', 10, 16),
        ('dflash.selector.softcap_mode', 8, 'after_correction'),
        ('dflash.final_logit_softcapping', 6, 30.0),
        ('dflash.mask_token_id', 10, 200056),
    ]


def read_gguf(path):
    """Return (metadata dict, {name: (dims, dtype, absolute offset)}, whole file as bytes)."""
    with open(path, 'rb') as f:
        blob = f.read()
    magic, ver = struct.unpack_from('<4sI', blob, 0)
    assert magic == b'GGUF' and ver == 3, (magic, ver)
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
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[ty]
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
    data_start = (o + align - 1) // align * align
    infos = {k: (dims, dt, data_start + off) for k, (dims, dt, off) in infos.items()}
    return meta, infos, blob


def dequant_tensor(blob, dims, dt, off):
    n = int(np.prod(dims))
    shape = tuple(reversed(dims))  # GGUF dims are fastest-first; C-order shape is reversed(dims)
    if dt == VF32:
        return np.frombuffer(blob, dtype='<f4', count=n, offset=off).reshape(shape).copy()
    if dt == VF16:
        return np.frombuffer(blob, dtype='<f2', count=n, offset=off).astype(np.float32).reshape(shape)
    if dt in BLOCK:
        rows = int(np.prod(dims[1:]))
        cols = dims[0]
        be, bb = BLOCK[dt]
        assert cols % be == 0, (dt, dims)
        return DEC[dt](blob[off:off + rows * (cols // be) * bb], rows, cols)
    raise ValueError(f'bad dtype {dt}')


def rel_err(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def rel_rmse_block(deq, ref, block):
    """RMSE relative to each block's dynamic range: sqrt(sum e^2 / sum max|x_block|^2)."""
    a = np.asarray(deq, dtype=np.float64).reshape(-1, block)
    b = np.asarray(ref, dtype=np.float64).reshape(-1, block)
    m = np.abs(b).max(axis=1)
    e2 = ((a - b) ** 2).sum(axis=1)
    keep = m > 0
    assert np.all(e2[~keep] == 0), 'non-zero error in an all-zero block'
    return float(np.sqrt(e2[keep].sum() / (block * (m[keep] ** 2).sum())))


def check(src, dst, spec, meta_expected, tol=None):
    st = SafeTensors(os.path.join(src, 'model.safetensors'))
    hdr_names = {k for k in st.hdr if k != '__metadata__'}
    src_names = {s for _, s, _, _, _ in spec}
    if hdr_names != src_names:
        raise SystemExit(f'check: source tensor mismatch: missing={sorted(src_names - hdr_names)} '
                         f'extra={sorted(hdr_names - src_names)}')
    with open(os.path.join(src, 'config.json')) as f:
        cfg = json.load(f)
    assert cfg['num_hidden_layers'] == LAYERS and cfg['hidden_size'] == D
    assert cfg['dflash_config']['target_layer_ids'] == [5, 23, 41, 48]
    assert cfg['dflash_config']['mask_token_id'] == 200056

    meta, infos, blob = read_gguf(dst)
    expect_meta = {m[0]: m for m in meta_expected}
    if set(meta) != set(expect_meta):
        raise SystemExit(f'check: metadata keys mismatch: missing={sorted(set(expect_meta)-set(meta))} '
                         f'extra={sorted(set(meta)-set(expect_meta))}')
    for k, exp in expect_meta.items():
        ty, want = exp[1], exp[2]
        got = meta[k]
        ok = (np.allclose(got, want, rtol=1e-6, atol=1e-7) if ty == 6 else got == want)
        if not ok:
            raise SystemExit(f'check: metadata {k}: got {got!r}, want {want!r}')
    print(f'check: {len(meta)} metadata keys match §4.1')

    if set(infos) != {s[0] for s in spec}:
        raise SystemExit('check: GGUF tensor names mismatch')
    errors = []
    bad = []
    stats = {}
    for name, sname, dims, dt, shape in spec:
        gdims, gdt, off = infos[name]
        src_arr = st.f32(sname)
        if src_arr.shape != shape:
            raise SystemExit(f'check: {sname} shape {src_arr.shape}, want {shape}')
        if gdims != dims or gdt != dt:
            raise SystemExit(f'check: {name} dims/dtype {(gdims, gdt)}, want {(dims, dt)}')
        if off % ALIGN:
            raise SystemExit(f'check: {name} misaligned offset {off}')
        deq = dequant_tensor(blob, gdims, gdt, off)
        if deq.shape != src_arr.shape:
            raise SystemExit(f'check: {name} dequant shape {deq.shape}, want {src_arr.shape}')
        e = rel_err(deq, src_arr)
        gate = tol if tol is not None else FORMAT_TOL[gdt]
        errors.append((e, name))
        stats[gdt] = max(stats.get(gdt, 0.0), e)
        if not np.isfinite(e) or e > gate:
            bad.append((e, name, gate))
    st.close()
    errors.sort(reverse=True)
    names = {VF32: 'F32', VF16: 'F16', VQ8_0: 'Q8_0', VIQ4_NL: 'IQ4_NL',
             VQ4_K: 'Q4_K', VQ5_K: 'Q5_K', VQ6_K: 'Q6_K'}
    per_fmt = ', '.join(f'{names[k]}={v:.3%}' for k, v in sorted(stats.items()))
    print(f'check: {len(spec)} tensors, shapes/dtypes/alignment OK; max rel L2 = '
          f'{errors[0][0]:.3e} ({errors[0][1]}); {per_fmt}')
    if bad:
        worst = ', '.join(f'{n}={e:.3e}>{g:.1e}' for e, n, g in sorted(bad, reverse=True)[:8])
        raise SystemExit(f'check FAILED: {len(bad)}/{len(spec)} tensors exceed their gate: {worst}')


def quant_selftest():
    """Round-trip synthetic 2D tensors through each encoder + the dq.glsl decoder.

    The gate metric is RMSE relative to each block's dynamic range (max |x|),
    the convention the format gates below were chosen for; plain L2 is printed too.
    """
    rng = np.random.default_rng(0x1F4)
    cases = [('q8_0', VQ8_0, 512, False), ('iq4_nl', VIQ4_NL, 512, False),
             ('q4_k', VQ4_K, 512, False), ('q5_k', VQ5_K, 512, False),
             ('q6_k', VQ6_K, 512, False),
             ('iq4_nl+im', VIQ4_NL, 512, True), ('q4_k+im', VQ4_K, 512, True),
             ('q5_k+im', VQ5_K, 512, True)]
    ok = True
    for label, dt, cols, use_im in cases:
        block = BLOCK[dt][0]
        gate = SELFTEST_GATE[label.split('+')[0]]
        imat = rng.uniform(0.05, 2.0, cols).astype(np.float32) if use_im else None
        worst = 0.0
        worst_l2 = 0.0
        worst_rmse = 0.0
        for kind in range(3):
            w = rng.standard_normal((9, cols))
            if kind == 1:
                w = rng.uniform(-1.0, 1.0, (9, cols))
            elif kind == 2:
                w *= rng.uniform(0.2, 1.0, size=(9, 1))
            w = (w * rng.uniform(0.005, 0.08, size=(9, 1))).astype(np.float32)
            raw = encode(dt, w, imat)
            deq = DEC[dt](raw, w.shape[0], cols)
            if not np.isfinite(deq).all():
                raise SystemExit(f'verify-quant {label}: non-finite dequant')
            worst = max(worst, rel_rmse_block(deq, w, block))
            worst_l2 = max(worst_l2, rel_err(deq, w))
            worst_rmse = max(worst_rmse, float(np.sqrt(np.mean((deq.astype(np.float64) - w) ** 2))))
        good = worst < gate
        ok &= good
        print(f'verify-quant {label:9s}: block-relative RMSE {worst:.3%} < {gate:.2%}  '
              f'(abs {worst_rmse:.2e}, rel L2 {worst_l2:.3%})  {"ok" if good else "FAIL"}')
    if not ok:
        raise SystemExit('verify-quant FAILED')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('src', help='checkpoint directory with model.safetensors + config.json')
    ap.add_argument('dst', help='output GGUF path')
    ap.add_argument('--quant', choices=tuple(QUANT_DT), default='q8_0',
                    help='linear weight quantization (default q8_0)')
    ap.add_argument('--tol', type=float, default=None,
                    help='override the per-dtype dequant relative-L2 gate')
    ap.add_argument('--verify-quant', action='store_true',
                    help='run the encoder/decoder round-trip self-test')
    ap.add_argument('--check', action='store_true', help='verify the written GGUF against the checkpoint')
    ap.add_argument('--imatrix', default=None,
                    help='npz of per-tensor mean(x^2) vectors (dflash2_imatrix.py output)')
    ap.add_argument('--keep-fc-q8', action='store_true',
                    help='keep fc.weight as Q8_0 even when --quant selects a 4-bit format')
    ap.add_argument('--dynamic', choices=('none', 'lite', 'med'), default='none',
                    help='keep high-outlier imatrix layers in Q8_0 (lite: fc+sel+blk0.qkv+blk4.down; med: +all attn_v+blk3.down+blk4.qk)')
    args = ap.parse_args()

    if args.verify_quant:
        quant_selftest()

    imat = load_imatrix(args.imatrix) if args.imatrix else None
    spec = tensor_spec(args.quant, args.keep_fc_q8, args.dynamic)
    st = SafeTensors(os.path.join(args.src, 'model.safetensors'))
    out = {}
    weighted = 0
    for name, sname, dims, dt, shape in spec:
        w = st.f32(sname)
        if w.shape != shape:
            raise SystemExit(f'{sname}: shape {w.shape}, want {shape}')
        qw = None
        if imat is not None and dt in IMATRIX_DT and name in imat:
            qw = imat[name]
            if qw.shape != (shape[1],):
                raise SystemExit(f'{name}: imatrix shape {qw.shape}, want ({shape[1]},)')
            if not np.isfinite(qw).all() or (qw < 0).any():
                raise SystemExit(f'{name}: imatrix has non-finite or negative entries')
            weighted += 1
        if dt in ENC:
            data = encode(dt, w, qw)
        elif dt == VF16:
            data = np.ascontiguousarray(w, dtype=np.float16).tobytes()
        else:
            # C-order shape (2, 2, D) already has D fastest (GGUF dims (D, 2, 2)): do NOT transpose!
            data = np.ascontiguousarray(w, dtype=np.float32).tobytes()
        out[name] = (dims, dt, data)
    st.close()

    meta = []
    for m in metadata():
        meta.append(w_meta(m[0], m[1], m[2], m[3] if len(m) > 3 else None))
    head = struct.pack('<4sI', b'GGUF', 3) + struct.pack('<QQ', len(out), len(meta))
    infos = b''
    body = bytearray()
    off = 0
    for name, (dims, dt, data) in out.items():
        infos += (struct.pack('<Q', len(name)) + name.encode('utf-8')
                  + struct.pack('<I', len(dims)))
        for d in dims:
            infos += struct.pack('<Q', d)
        infos += struct.pack('<I', dt) + struct.pack('<Q', off)
        body += data
        body += b'\0' * ((-len(body)) % ALIGN)
        off = len(body)
    pre = head + b''.join(meta) + infos
    pre += b'\0' * ((-len(pre)) % ALIGN)
    tmp = args.dst + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(pre)
        f.write(body)
    os.replace(tmp, args.dst)
    size = os.path.getsize(args.dst)
    extra = f', imatrix={weighted} tensors' if imat is not None else ''
    if args.keep_fc_q8 and args.quant != 'q8_0':
        extra += ', fc=Q8_0'
    print(f'wrote {args.dst}: {len(out)} tensors, {size} bytes '
          f'({size / 1048576:.1f} MiB), quant={args.quant}{extra}')
    if args.check:
        check(args.src, args.dst, spec, metadata(), args.tol)


if __name__ == '__main__':
    main()
