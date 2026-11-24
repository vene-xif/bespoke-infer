"""GGUF k-quant encoders (Q4_K, Q6_K) on the GPU, ported from ggml's reference quantizers (no importance matrix).

Spec: ggml-quants.c `quantize_row_q4_K_ref` (make_qkx2_quants, nmax 15, rmin -1, rdelta 0.1, nstep 20) and
`quantize_row_q6_K_ref` (make_qx_quants, nmax 32, rmse_type 1) — what llama-quantize runs for Q4_K_M without an
imatrix. Vectorized across blocks, sequential across the elements of a block in the C order, all in F32 with no fused
multiply-add, so the output can be compared byte for byte with the C code built with -ffp-contract=off
(`check_c.py`). Round-to-nearest is half-to-even like ggml's `nearest_int` (|v| < 2^22).

Layout per 256 weights: Q4_K 144 bytes (f16 d, f16 dmin, 12 B scales, 128 B nibbles); Q6_K 210 bytes (128 B ql,
64 B qh, 16 B int8 scales, f16 d).
"""
from __future__ import annotations

import numpy as np
import torch

QK_K = 256
Q4K_BYTES = 144
Q6K_BYTES = 210
Q80_BYTES = 34
GROUP_MAX_EPS = 1e-15


def _div(c: float, t: torch.Tensor) -> torch.Tensor:
    """c / t with IEEE division (torch computes `scalar / tensor` as reciprocal(t) * c, which rounds differently)."""
    return torch.full_like(t, c) / t


def _rint(v: torch.Tensor) -> torch.Tensor:
    return torch.round(v).to(torch.int32)  # half-to-even, as nearest_int


def _qkx2(x: torch.Tensor, w: torch.Tensor, nmax: int = 15, rmin: float = -1.0, rdelta: float = 0.1,
          nstep: int = 20):
    """make_qkx2_quants on sub-blocks. x, w: [n, N] (element-major, N sub-blocks). Returns L [n, N] int32, scale [N],
    the_min [N] (= -min, >= 0)."""
    n, N = x.shape
    mn = x.min(0).values
    mx = x.max(0).values
    sum_w = w[0].clone()
    sum_x = sum_w * x[0]
    for i in range(1, n):
        sum_w = sum_w + w[i]
        sum_x = sum_x + w[i] * x[i]
    mn = torch.where(mn > 0, torch.zeros_like(mn), mn)
    mn0 = mn
    flat = mx == mn
    rng = torch.where(flat, torch.ones_like(mx), mx - mn)
    iscale = _div(nmax, rng)
    scale = _div(1.0, iscale)
    L = torch.clamp(_rint(iscale * (x - mn)), 0, nmax)
    best = torch.zeros_like(mn)
    for i in range(n):
        d = scale * L[i].float() + mn - x[i]
        best = best + w[i] * (d * d)
    for s in range(nstep + 1):
        f32 = np.float32
        rng = torch.where(flat, torch.ones_like(mx), mx - mn)        # C uses the updated min here
        isc = _div(float(f32(f32(f32(rmin) + f32(rdelta) * f32(s)) + f32(nmax))), rng)   # C float order
        La = torch.clamp(_rint(isc * (x - mn)), 0, nmax)
        Lf = La.float()
        sl = torch.zeros_like(mn)
        sl2 = torch.zeros_like(mn)
        sxl = torch.zeros_like(mn)
        for i in range(n):
            wl = w[i] * Lf[i]
            sl = sl + wl
            sl2 = sl2 + wl * Lf[i]
            sxl = sxl + wl * x[i]
        D = sum_w * sl2 - sl * sl
        ok = D > 0
        Ds = torch.where(ok, D, torch.ones_like(D))
        ts = (sum_w * sxl - sum_x * sl) / Ds
        tm = (sl2 * sum_x - sl * sxl) / Ds
        pos = tm > 0
        tm = torch.where(pos, torch.zeros_like(tm), tm)
        ts = torch.where(pos, sxl / torch.where(sl2 != 0, sl2, torch.ones_like(sl2)), ts)
        cur = torch.zeros_like(mn)
        for i in range(n):
            d = ts * Lf[i] + tm - x[i]
            cur = cur + w[i] * (d * d)
        take = ok & (cur < best)
        L = torch.where(take, La, L)
        best = torch.where(take, cur, best)
        scale = torch.where(take, ts, scale)
        mn = torch.where(take, tm, mn)
    L = torch.where(flat, torch.zeros_like(L), L)
    scale = torch.where(flat, torch.zeros_like(scale), scale)
    mn = torch.where(flat, mn0, mn)
    return L, scale, -mn


def _qkx3(x: torch.Tensor, w: torch.Tensor, nmax: int = 15, rmin: float = -0.9, rdelta: float = 0.05, nstep: int = 36):
    """make_qkx3_quants (weights given) on sub-blocks. x, w: [n, N]. Returns L [n, N] int32, scale [N], the_min [N]."""
    n, N = x.shape
    f32 = np.float32
    mn = x.min(0).values
    mx = x.max(0).values
    sum_w = w[0].clone()
    sum_x = sum_w * x[0]
    for i in range(1, n):
        sum_w = sum_w + w[i]
        sum_x = sum_x + w[i] * x[i]
    mn = torch.where(mn > 0, torch.zeros_like(mn), mn)
    mn0 = mn
    flat = mx <= mn
    rng = torch.where(flat, torch.ones_like(mx), mx - mn)
    iscale = _div(nmax, rng)
    scale = _div(1.0, iscale)
    L = torch.clamp(_rint(iscale * (x - mn)), 0, nmax)
    best = torch.zeros_like(mn)
    for i in range(n):
        d = scale * L[i].float() + mn - x[i]
        best = best + w[i] * (d * d)
    for st in range(nstep + 1):
        rng = torch.where(flat, torch.ones_like(mx), mx - mn)
        isc = _div(float(f32(f32(f32(rmin) + f32(rdelta) * f32(st)) + f32(nmax))), rng)
        v = isc * (x - mn)
        La = torch.where(v > 0, _rint(torch.clamp(v, max=float(nmax))), torch.zeros_like(v, dtype=torch.int32))
        Lf = La.float()
        sl = torch.zeros_like(mn)
        sl2 = torch.zeros_like(mn)
        sxl = torch.zeros_like(mn)
        for i in range(n):
            wl = w[i] * Lf[i]
            sl = sl + wl
            sl2 = sl2 + wl * Lf[i]
            sxl = sxl + wl * x[i]
        D = sum_w * sl2 - sl * sl
        ok = D > 0
        Ds = torch.where(ok, D, torch.ones_like(D))
        ts = (sum_w * sxl - sum_x * sl) / Ds
        tm = (sl2 * sum_x - sl * sxl) / Ds
        pos = tm > 0
        tm = torch.where(pos, torch.zeros_like(tm), tm)
        ts = torch.where(pos, sxl / torch.where(sl2 != 0, sl2, torch.ones_like(sl2)), ts)
        cur = torch.zeros_like(mn)
        for i in range(n):
            d = ts * Lf[i] + tm - x[i]
            cur = cur + w[i] * (d * d)
        take = ok & (cur < best)
        L = torch.where(take, La, L)
        best = torch.where(take, cur, best)
        scale = torch.where(take, ts, scale)
        mn = torch.where(take, tm, mn)
    L = torch.where(flat, torch.zeros_like(L), L)
    scale = torch.where(flat, torch.zeros_like(scale), scale)
    mn = torch.where(flat, mn0, mn)
    return L, scale, -mn


def _qp(x: torch.Tensor, nmax: int, qw: torch.Tensor):
    """make_qp_quants on columns: x, qw [n, N] (n values per block, N blocks). Returns L [n, N] int32 and scale [N]."""
    n, N = x.shape
    f32 = np.float32
    mx = torch.clamp(x.max(0).values, min=0.0)
    mx = torch.where(mx > 0, mx, torch.zeros_like(mx))
    zero = mx < GROUP_MAX_EPS
    mxs = torch.where(zero, torch.ones_like(mx), mx)
    iscale = _div(float(nmax), mxs)
    L = _rint(iscale * x)
    scale = _div(1.0, iscale)
    best = torch.zeros_like(mx)
    for i in range(n):
        d = x[i] - scale * L[i].float()
        best = best + qw[i] * d * d
    for st in range(-4, 5):
        if st == 0:
            continue
        isi = _div(float(f32(f32(0.1) * f32(st)) + f32(nmax)), mxs)
        sci = _div(1.0, isi)
        mse = torch.zeros_like(mx)
        for i in range(n):
            l = torch.clamp(_rint(isi * x[i]), max=nmax)
            d = x[i] - sci * l.float()
            mse = mse + qw[i] * d * d
        take = mse < best
        best = torch.where(take, mse, best)
        iscale = torch.where(take, isi, iscale)
    L = torch.clamp(_rint(iscale * x), max=nmax)
    Lf = L.float()
    sumlx = torch.zeros_like(mx)
    suml2 = torch.zeros_like(mx)
    for i in range(n):
        sumlx = sumlx + qw[i] * x[i] * Lf[i]
        suml2 = suml2 + qw[i] * Lf[i] * Lf[i]
    active = torch.ones_like(zero)
    for _ in range(5):
        changed = torch.zeros_like(zero)
        for i in range(n):
            w = qw[i]
            li = L[i].float()
            slx = sumlx - w * x[i] * li
            sl2 = suml2 - w * li * li
            cand = active & (slx > 0) & (sl2 > 0)
            nl = torch.clamp(_rint(x[i] * sl2 / torch.where(cand, slx, torch.ones_like(slx))), max=nmax)
            diff = cand & (nl != L[i])
            nlf = nl.float()
            slx2 = slx + w * x[i] * nlf
            sl22 = sl2 + w * nlf * nlf
            acc = diff & (slx2 * slx2 * suml2 > sumlx * sumlx * sl22)
            L[i] = torch.where(acc, nl, L[i])
            sumlx = torch.where(acc, slx2, sumlx)
            suml2 = torch.where(acc, sl22, suml2)
            changed = changed | acc
        active = active & changed
    out = torch.where(suml2 > 0, sumlx / torch.where(suml2 > 0, suml2, torch.ones_like(suml2)), torch.zeros_like(suml2))
    L = torch.where(zero, torch.zeros_like(L), L)
    out = torch.where(zero, torch.zeros_like(out), out)
    return L, out


def encode_q4_K(x: torch.Tensor, qw: torch.Tensor | None = None) -> torch.Tensor:
    """x [rows, cols] F32 on the GPU -> Q4_K bytes. qw [cols]: importance weights (llama.cpp quantize_row_q4_K_impl);
    None: the reference quantizer (quantize_row_q4_K_ref)."""
    if qw is not None:
        return _encode_q4_K_w(x, qw)
    return _encode_q4_K_ref(x)


def _encode_q4_K_w(x: torch.Tensor, qw: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    nb = rows * cols // QK_K
    xb = x.reshape(nb, 8, 32).float()
    xs = xb.reshape(nb * 8, 32).t().contiguous()                        # [32, nb*8]
    x256 = xb.reshape(nb, QK_K).t().contiguous()                        # [256, nb]
    sum_x2 = torch.zeros(nb, device=x.device)
    for i in range(QK_K):
        sum_x2 = sum_x2 + x256[i] * x256[i]
    sigma2 = 2 * sum_x2 / QK_K                                          # (2 sum) / 256: exact scaling
    # qw: [cols] (one importance row for every row) or [rows, cols] (e.g. stacked experts, each its own)
    q = (qw.float().reshape(1, cols // 32, 32).expand(rows, -1, -1) if qw.dim() == 1 else qw.float().reshape(rows, cols // 32, 32))
    q = q.reshape(nb * 8, 32).t().contiguous()
    sig = sigma2.repeat_interleave(8)[None, :]
    w = q * torch.sqrt(sig + xs * xs)
    sw = torch.zeros(nb * 8, device=x.device)
    for i in range(32):
        sw = sw + w[i]
    L, sc, mins = _qkx3(xs, w)
    swb = sw.view(nb, 8).t().contiguous()
    Ls, d_block = _qp(sc.view(nb, 8).t().contiguous(), 63, swb)
    Lm, m_block = _qp(mins.view(nb, 8).t().contiguous(), 63, swb)
    ls = (Ls.t() & 0xFF).contiguous()                                   # stored into uint8 in C
    lm = (Lm.t() & 0xFF).contiguous()
    d16 = d_block.half()
    m16 = m_block.half()
    d = d16.float()[:, None] * (ls & 63).float()
    dm = m16.float()[:, None] * (lm & 63).float()
    return _pack_q4_K(xb, L, ls, lm, d16, m16, d, dm, nb, rows, cols, x.device)


def _pack_q4_K(xb, L, ls, lm, d16, m16, d, dm, nb, rows, cols, dev):
    """Final L recompute from the stored scales (as quantize_row_q4_K_*) and the 144-byte block packing."""
    Lb = L.t().reshape(nb, 8, 32)
    # (the C code unpacks the stored 6-bit scale / min back with get_scale_min_k4: values & 63, (hi bits) | ...)
    nz = d != 0
    dd = torch.where(nz, d, torch.ones_like(d))
    Ln = torch.clamp(_rint((xb + dm[..., None]) / dd[..., None]), 0, 15)
    Lb = torch.where(nz[..., None], Ln, Lb).to(torch.uint8)
    out = torch.zeros(nb, Q4K_BYTES, dtype=torch.uint8, device=dev)
    out[:, 0:2] = d16.view(torch.uint8).view(nb, 2)
    out[:, 2:4] = m16.view(torch.uint8).view(nb, 2)
    s = torch.zeros(nb, 12, dtype=torch.int32, device=dev)
    s[:, 0:4] = ls[:, 0:4]
    s[:, 4:8] = lm[:, 0:4]
    s[:, 8:12] = (ls[:, 4:8] & 0xF) | ((lm[:, 4:8] & 0xF) << 4)
    s[:, 0:4] |= (ls[:, 4:8] >> 4) << 6
    s[:, 4:8] |= (lm[:, 4:8] >> 4) << 6
    out[:, 4:16] = (s & 0xFF).to(torch.uint8)
    Lf = Lb.reshape(nb, 4, 2, 32)
    qq = Lf[:, :, 0, :] | (Lf[:, :, 1, :] << 4)
    out[:, 16:] = qq.reshape(nb, 128)
    return out.view(rows, cols // QK_K * Q4K_BYTES)


def _encode_q4_K_ref(x: torch.Tensor) -> torch.Tensor:
    """x [rows, cols] (cols % 256 == 0), F32 on the GPU -> uint8 [rows, cols / 256 * 144]."""
    rows, cols = x.shape
    nb = rows * cols // QK_K
    xb = x.reshape(nb, 8, 32).float()
    xs = xb.reshape(nb * 8, 32).t().contiguous()                     # [32, nb*8]
    sum_x2 = torch.zeros(nb * 8, device=x.device)
    for i in range(32):
        sum_x2 = sum_x2 + xs[i] * xs[i]
    av = torch.sqrt(sum_x2 / 32)
    w = av + xs.abs()
    L, sc, mins = _qkx2(xs, w)
    sc = sc.view(nb, 8)
    mins = mins.view(nb, 8)
    ms_, mm_ = sc.max(1).values, mins.max(1).values                  # C starts from +0.0 and keeps it unless >
    max_scale = torch.where(ms_ > 0, ms_, torch.zeros_like(ms_))
    max_min = torch.where(mm_ > 0, mm_, torch.zeros_like(mm_))
    inv_s = torch.where(max_scale > 0, _div(63.0, torch.where(max_scale > 0, max_scale, torch.ones_like(max_scale))),
                        torch.zeros_like(max_scale))
    inv_m = torch.where(max_min > 0, _div(63.0, torch.where(max_min > 0, max_min, torch.ones_like(max_min))),
                        torch.zeros_like(max_min))
    ls = torch.clamp(_rint(inv_s[:, None] * sc) & 0xFF, max=63)    # C stores into uint8 before MIN(63, ·)
    lm = torch.clamp(_rint(inv_m[:, None] * mins) & 0xFF, max=63)
    c63 = torch.full_like(max_scale, 63.0)                             # tensor divisor: torch turns x / scalar into
    d16 = (max_scale / c63).half()                                     # x * (1 / scalar), which rounds differently
    m16 = (max_min / c63).half()
    d = d16.float()[:, None] * ls.float()                              # [nb, 8]
    dm = m16.float()[:, None] * lm.float()
    Lb = L.t().reshape(nb, 8, 32)
    nz = d != 0
    dd = torch.where(nz, d, torch.ones_like(d))
    Ln = torch.clamp(_rint((xb + dm[..., None]) / dd[..., None]), 0, 15)
    Lb = torch.where(nz[..., None], Ln, Lb).to(torch.uint8)

    out = torch.zeros(nb, Q4K_BYTES, dtype=torch.uint8, device=x.device)
    out[:, 0:2] = d16.view(torch.uint8).view(nb, 2)
    out[:, 2:4] = m16.view(torch.uint8).view(nb, 2)
    s = torch.zeros(nb, 12, dtype=torch.int32, device=x.device)
    s[:, 0:4] = ls[:, 0:4]
    s[:, 4:8] = lm[:, 0:4]
    s[:, 8:12] = (ls[:, 4:8] & 0xF) | ((lm[:, 4:8] & 0xF) << 4)
    s[:, 0:4] |= (ls[:, 4:8] >> 4) << 6
    s[:, 4:8] |= (lm[:, 4:8] >> 4) << 6
    out[:, 4:16] = s.to(torch.uint8)
    Lf = Lb.reshape(nb, 4, 2, 32)                                      # 64-weight groups: low half / high half
    q = Lf[:, :, 0, :] | (Lf[:, :, 1, :] << 4)
    out[:, 16:] = q.reshape(nb, 128)
    return out.view(rows, cols // QK_K * Q4K_BYTES)


def _qx(x: torch.Tensor, nmax: int, qw: torch.Tensor | None = None):
    """make_qx_quants(n, nmax, x, L, rmse_type=1, qw) on sub-blocks. x [n, N], qw [n, N] or None (weights x^2).
    Returns L (offset +nmax) and scale."""
    n, N = x.shape
    idx = x.abs().argmax(0)                                             # first maximal |x|, as the strict > in C
    mx = x.gather(0, idx[None])[0]
    amax = mx.abs()
    zero = amax < GROUP_MAX_EPS
    mxs = torch.where(zero, torch.ones_like(mx), mx)
    w = x * x if qw is None else qw

    def trial(iscale):
        l = torch.clamp(_rint(iscale * x), -nmax, nmax - 1)
        lf = l.float()
        slx = torch.zeros_like(mx)
        sl2 = torch.zeros_like(mx)
        for i in range(n):
            slx = slx + w[i] * x[i] * lf[i]
            sl2 = sl2 + w[i] * lf[i] * lf[i]
        return l, slx, sl2

    iscale = _div(float(-nmax), mxs)
    L, slx, sl2 = trial(iscale)
    scale = torch.where(sl2 != 0, slx / torch.where(sl2 != 0, sl2, torch.ones_like(sl2)), torch.zeros_like(sl2))
    best = scale * slx
    for s in range(-9, 10):
        if s == 0:
            continue
        f32 = np.float32
        isc = _div(float(-(f32(nmax) + f32(0.1) * f32(s))), mxs)                          # C float order
        l, slx, sl2 = trial(isc)
        take = (sl2 > 0) & (slx * slx > best * sl2)
        L = torch.where(take, l, L)
        sc_new = slx / torch.where(sl2 > 0, sl2, torch.ones_like(sl2))
        scale = torch.where(take, sc_new, scale)
        best = torch.where(take, sc_new * slx, best)
    L = torch.where(zero, torch.zeros_like(L), L + nmax)
    scale = torch.where(zero, torch.zeros_like(scale), scale)
    return L, scale


def encode_q6_K(x: torch.Tensor, qw: torch.Tensor | None = None) -> torch.Tensor:
    """x [rows, cols] (cols % 256 == 0), F32 on the GPU -> uint8 [rows, cols / 256 * 210]. qw [cols]: importance weights
    (llama.cpp quantize_row_q6_K_impl: make_qx_quants weighted by qw); None: the reference quantizer."""
    rows, cols = x.shape
    nb = rows * cols // QK_K
    xb = x.reshape(nb, 16, 16).float()
    xs = xb.reshape(nb * 16, 16).t().contiguous()
    w = None
    if qw is not None:
        w = (qw.float().reshape(1, cols // 16, 16).expand(rows, -1, -1) if qw.dim() == 1 else qw.float().reshape(rows, cols // 16, 16))
        w = w.reshape(nb * 16, 16).t().contiguous()
    L, sc = _qx(xs, 32, w)
    sc = sc.view(nb, 16)
    a = sc.abs()
    j = a.argmax(1)                                                     # first maximal |scale|
    max_scale = sc.gather(1, j[:, None])[:, 0]
    max_abs = a.gather(1, j[:, None])[:, 0]
    zero = max_abs < GROUP_MAX_EPS
    ms = torch.where(zero, torch.ones_like(max_scale), max_scale)
    iscale = _div(-128.0, ms)
    d16 = torch.where(zero, torch.zeros_like(iscale), _div(1.0, iscale)).half()
    scl = torch.clamp(_rint(iscale[:, None] * sc), max=127)            # int8 range by construction
    d = d16.float()[:, None] * scl.float()
    Lb = L.t().reshape(nb, 16, 16)
    nz = d != 0
    dd = torch.where(nz, d, torch.ones_like(d))
    Ln = torch.clamp(_rint(xb / dd[..., None]), -32, 31) + 32
    Lb = torch.where(nz[..., None], Ln, Lb).reshape(nb, QK_K)
    out = torch.zeros(nb, Q6K_BYTES, dtype=torch.uint8, device=x.device)
    Lh = Lb.reshape(nb, 2, 4, 32)                                       # [half of 128][quarter][32]
    ql = torch.cat([(Lh[:, :, 0] & 0xF) | ((Lh[:, :, 2] & 0xF) << 4),
                    (Lh[:, :, 1] & 0xF) | ((Lh[:, :, 3] & 0xF) << 4)], dim=2)   # [nb, 2, 64]
    qh = ((Lh[:, :, 0] >> 4) | ((Lh[:, :, 1] >> 4) << 2) | ((Lh[:, :, 2] >> 4) << 4)
          | ((Lh[:, :, 3] >> 4) << 6))                                  # [nb, 2, 32]
    out[:, 0:128] = ql.reshape(nb, 128).to(torch.uint8)
    out[:, 128:192] = qh.reshape(nb, 64).to(torch.uint8)
    out[:, 192:208] = scl.to(torch.int8).view(torch.uint8)
    out[:, 208:210] = d16.view(torch.uint8).view(nb, 2)
    zrow = zero[:, None].expand(nb, Q6K_BYTES)
    out = torch.where(zrow, torch.zeros_like(out), out)
    return out.view(rows, cols // QK_K * Q6K_BYTES)


def decode_q4_K(b: torch.Tensor, cols: int) -> torch.Tensor:
    rows = b.shape[0]
    nb = rows * cols // QK_K
    b = b.reshape(nb, Q4K_BYTES)
    d = b[:, 0:2].contiguous().view(torch.float16).float()
    dm = b[:, 2:4].contiguous().view(torch.float16).float()
    s = b[:, 4:16].to(torch.int32)
    sc = torch.cat([s[:, 0:4] & 63, (s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)], 1)
    mn = torch.cat([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1)
    q = b[:, 16:].reshape(nb, 4, 32).to(torch.int32)
    L = torch.stack([q & 0xF, q >> 4], 2).reshape(nb, 8, 32).float()
    y = d * sc.float()
    m = dm * mn.float()
    return (y[..., None] * L - m[..., None]).reshape(rows, cols)


def decode_q6_K(b: torch.Tensor, cols: int) -> torch.Tensor:
    rows = b.shape[0]
    nb = rows * cols // QK_K
    b = b.reshape(nb, Q6K_BYTES)
    ql = b[:, 0:128].reshape(nb, 2, 64).to(torch.int32)
    qh = b[:, 128:192].reshape(nb, 2, 32).to(torch.int32)
    sc = b[:, 192:208].contiguous().view(torch.int8).float()
    d = b[:, 208:210].contiguous().view(torch.float16).float()
    q1 = (ql[:, :, 0:32] & 0xF) | (((qh >> 0) & 3) << 4)
    q2 = (ql[:, :, 32:64] & 0xF) | (((qh >> 2) & 3) << 4)
    q3 = (ql[:, :, 0:32] >> 4) | (((qh >> 4) & 3) << 4)
    q4 = (ql[:, :, 32:64] >> 4) | (((qh >> 6) & 3) << 4)
    L = torch.stack([q1, q2, q3, q4], 2).reshape(nb, 16, 16).float() - 32
    return (d * sc)[..., None].mul(L).reshape(rows, cols)


def encode_q8_0(x: torch.Tensor) -> torch.Tensor:
    """x [rows, cols] (cols % 32 == 0) F32 on the GPU -> Q8_0 bytes [rows, cols / 32 * 34] (ggml quantize_row_q8_0_ref:
    d = amax / 127, q = roundf(x * (1 / d)), round half away from zero)."""
    rows, cols = x.shape
    nb = rows * cols // 32
    xb = x.reshape(nb, 32).float()
    amax = xb.abs().max(1).values
    d = amax / torch.full_like(amax, 127.0)
    idv = torch.where(d != 0, _div(1.0, torch.where(d != 0, d, torch.ones_like(d))), torch.zeros_like(d))
    x0 = xb * idv[:, None]
    r = torch.round(x0)
    tr = torch.trunc(x0)
    tie = (x0 - tr).abs() == 0.5
    q = torch.where(tie, tr + torch.sign(x0), r).to(torch.int32)
    out = torch.empty(nb, Q80_BYTES, dtype=torch.uint8, device=x.device)
    out[:, 0:2] = d.half().view(torch.uint8).view(nb, 2)
    out[:, 2:] = (q & 0xFF).to(torch.uint8)
    return out.view(rows, cols // 32 * Q80_BYTES)


def decode_q8_0(b: torch.Tensor, cols: int) -> torch.Tensor:
    rows = b.shape[0]
    nb = rows * cols // 32
    b = b.reshape(nb, Q80_BYTES)
    d = b[:, 0:2].contiguous().view(torch.float16).float()
    q = b[:, 2:].contiguous().view(torch.int8).float()
    return (d * q).reshape(rows, cols)
