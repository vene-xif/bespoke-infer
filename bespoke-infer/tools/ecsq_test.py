"""Entropy-coded uniform quantization vs unsloth's IQ formats on the same expert weights (2026-11-16, owner question).

For one layer of Qwen3.8 Flash Next: take E experts' BF16 gate / up / down weights, decode unsloth's UD-IQ3_XXS GGUF
encoding of the same matrices, and compare at equal bits per weight:
  iq      unsloth's encoding (IQ2_S / IQ3_XXS / IQ4_XS / IQ4_NL), as stored
  ecsq    uniform quantizer (step = alpha x RMS of each 256-weight block, f16 block scale) + per-tensor Huffman code
  ecsq-w  the same with a GPU-friendly code: k-bit window + escapes (R2 layout of quant-study 06)
  fixed   uniform quantizer, fixed k bits (clipped), f16 block scale — the no-entropy-coding reference
Error: relative MSE  sum (w - q)^2 / sum w^2, plain and weighted by each input channel's mean squared activation
(calibration statistics /mnt/barbara/bespoke/stats/calib-v0, cuda LOG L-045). Weight error only — not KL.

  python3 ecsq_test.py LAYER [N_EXPERTS]
"""
import sys, re, json, struct, heapq, numpy as np

LAYER = int(sys.argv[1]); NE = int(sys.argv[2]) if len(sys.argv) > 2 else 24
BF = '/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-bf16'
GG = '/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-UD-IQ3_XXS-gguf/UD-IQ3_XXS'
TAB = sys.argv[3] if len(sys.argv) > 3 else '/mnt/barbara/bespoke/scratch/gguf_tables.cuh'
STATS = '/mnt/barbara/bespoke/stats/calib-v0'

# ---------------------------------------------------------------- tables (from our CUDA sources)
src = open(TAB).read()
def table(name, dt):
    m = re.search(name + r'\[\d+\]\s*=\s*\{(.*?)\};', src, re.S)
    return np.array([int(x, 0) for x in re.findall(r'-?0x[0-9a-fA-F]+|-?\d+', m.group(1))], dtype=dt)
KSIGNS = table('G_KSIGNS_IQ2XS', np.uint8); G3 = table('G_IQ3XXS_GRID', np.uint32); G2S = table('G_IQ2S_GRID', np.uint64)
KV4 = table('G_KVALUES_IQ4NL', np.int8).astype(np.float32)

# ---------------------------------------------------------------- GGUF
import glob
def gguf_index():
    out = {}
    for p in sorted(glob.glob(GG + '/*.gguf')):
        f = open(p, 'rb')
        def u(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
        def s(): n = u('Q'); return f.read(n).decode('utf-8', 'replace')
        SZ = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
        def val(t):
            if t == 8: return s()
            if t == 9:
                et = u('I'); n = u('Q'); return [val(et) for _ in range(n)]
            return u(SZ[t])
        assert f.read(4) == b'GGUF'; u('I'); nt = u('Q'); nkv = u('Q'); align = 32
        for _ in range(nkv):
            k = s(); t = u('I'); v = val(t)
            if k == 'general.alignment': align = v
        infos = []
        for _ in range(nt):
            name = s(); nd = u('I'); dims = [u('Q') for _ in range(nd)]; typ = u('I'); off = u('Q'); infos.append((name, dims, typ, off))
        base = (f.tell() + align - 1) // align * align
        for name, dims, typ, off in infos: out[name] = (p, dims, typ, base + off)
    return out
BLK = {18: (256, 98, 'IQ3_XXS'), 22: (256, 82, 'IQ2_S'), 20: (32, 18, 'IQ4_NL'), 23: (256, 136, 'IQ4_XS')}
def f16(b): return b.copy().view(np.float16).astype(np.float32).reshape(-1)

def deq(raw, typ):          # raw: [nblocks, block_bytes] -> [nblocks, values]
    n = raw.shape[0]
    if typ == 20:
        d = f16(raw[:, :2])[:, None]; q = raw[:, 2:]
        return np.concatenate([KV4[q & 15], KV4[q >> 4]], 1) * d
    if typ == 23:          # IQ4_XS: d f16, scales_h u16, scales_l[4], qs[128]
        d = f16(raw[:, :2]); sh = raw[:, 2:4].copy().view(np.uint16).reshape(-1).astype(np.int32); sl = raw[:, 4:8]; qs = raw[:, 8:]
        y = np.empty((n, 256), np.float32)
        for ib in range(8):
            ls = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 15).astype(np.int32) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * (ls - 32); q = qs[:, 16 * ib:16 * ib + 16]
            y[:, 32 * ib:32 * ib + 16] = KV4[q & 15] * dl[:, None]; y[:, 32 * ib + 16:32 * ib + 32] = KV4[q >> 4] * dl[:, None]
        return y
    if typ == 18:
        d = f16(raw[:, :2]); qs = raw[:, 2:66]; ss = raw[:, 66:98].copy().view(np.uint32)
        y = np.empty((n, 256), np.float32)
        for ib in range(8):
            aux = ss[:, ib]; db = d * (0.5 + (aux >> 28)) * 0.5
            for l in range(4):
                sg = KSIGNS[(aux >> (7 * l)) & 127]
                for h in range(2):
                    g = G3[qs[:, 8 * ib + 2 * l + h]]
                    for j in range(4):
                        mag = ((g >> (8 * j)) & 255).astype(np.float32); neg = (sg >> (4 * h + j)) & 1
                        y[:, 32 * ib + 8 * l + 4 * h + j] = db * mag * np.where(neg, -1.0, 1.0)
        return y
    if typ == 22:
        d = f16(raw[:, :2]); y = np.empty((n, 256), np.float32)
        for ib in range(8):
            sc = raw[:, 74 + ib].astype(np.int32)
            for l in range(4):
                dl = d * (0.5 + np.where(l < 2, sc & 15, sc >> 4)) * 0.25
                idx = raw[:, 2 + 4 * ib + l].astype(np.int64) | ((raw[:, 66 + ib].astype(np.int64) << (8 - 2 * l)) & 0x300)
                g = G2S[idx]; sg = raw[:, 34 + 4 * ib + l]
                for j in range(8):
                    mag = ((g >> np.uint64(8 * j)) & np.uint64(255)).astype(np.float32); neg = (sg >> j) & 1
                    y[:, 32 * ib + 8 * l + j] = dl * mag * np.where(neg, -1.0, 1.0)
        return y
    raise ValueError(typ)

def gg_matrix(idx, name, experts):
    p, dims, typ, off = idx[name]; K, R = dims[0], dims[1]; bv, bb, tn = BLK[typ]
    rowb = K // bv * bb; out = []
    for e in experts:
        raw = np.fromfile(p, dtype=np.uint8, count=R * rowb, offset=off + e * R * rowb).reshape(-1, bb)
        out.append(deq(raw, typ).reshape(R, K))
    return np.stack(out), tn, bb * 8 / bv

# ---------------------------------------------------------------- BF16
def st_tensor(name, experts):
    idx = json.load(open(BF + '/model.safetensors.index.json'))['weight_map']; p = BF + '/' + idx[name]
    f = open(p, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); t = h[name]
    shape = t['shape']; per = int(np.prod(shape[1:])); base = 8 + n + t['data_offsets'][0]
    out = [np.fromfile(p, dtype=np.uint16, count=per, offset=base + 2 * e * per).astype(np.uint32) << 16 for e in experts]
    return np.stack(out).view(np.float32).reshape(len(experts), *shape[1:])

# ---------------------------------------------------------------- coders
def huff_len(counts):
    items = [(int(c), i) for i, c in enumerate(counts) if c > 0]
    if len(items) == 1: return {items[0][1]: 1}
    heap = [(c, k, [i]) for k, (c, i) in enumerate(items)]; heapq.heapify(heap); L = {i: 0 for _, i in items}; k = len(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap); b = heapq.heappop(heap)
        for i in a[2] + b[2]: L[i] += 1
        heapq.heappush(heap, (a[0] + b[0], k, a[2] + b[2])); k += 1
    return L
def blocks(W):     # [.., K] -> rows of 256-weight blocks
    return W.reshape(-1, 256)
def ecsq(W, alpha):
    B = blocks(W); rms = np.sqrt((B * B).mean(1, keepdims=True)) + 1e-30
    step = (alpha * rms).astype(np.float16).astype(np.float32)          # the f16 block scale
    q = np.rint(B / step).astype(np.int64)
    return q, (q * step).reshape(W.shape)
def ecsq_rate(q):
    cnt = np.bincount((q - q.min()).ravel()); cnt = cnt[cnt > 0]; L = huff_len(cnt); n = q.size
    huff = sum(L[i] * c for i, c in enumerate(cnt)) / n
    p = cnt / n; H = float(-(p * np.log2(p)).sum())
    return huff + 16 / 256, H + 16 / 256
def window_rate(q, k):
    lim = 2 ** (k - 1) - 1; esc = np.abs(q) > lim
    return k + esc.mean() * 8 + 16 / 256 + 0.003, esc.mean()           # 8-bit escape payload, escape directory
def fixed(W, k, clip):
    B = blocks(W); rms = np.sqrt((B * B).mean(1, keepdims=True)) + 1e-30; lim = 2 ** (k - 1)
    step = (clip * rms / lim).astype(np.float16).astype(np.float32)
    q = np.clip(np.rint(B / step - 0.5), -lim, lim - 1) + 0.5            # 2^k mid-rise levels
    return (q * step).reshape(W.shape)

def err(W, Q, imp):        # imp: [E, K] mean squared input per expert / channel
    d = (W - Q) ** 2
    plain = d.sum() / (W * W).sum()
    wt = (d * imp[:, None, :]).sum() / ((W * W) * imp[:, None, :]).sum()
    return plain, wt

def solve(fn, target, lo, hi):   # monotone: rate decreasing in alpha
    for _ in range(26):
        mid = (lo * hi) ** 0.5
        if fn(mid) > target: lo = mid
        else: hi = mid
    return (lo * hi) ** 0.5

# ---------------------------------------------------------------- run
cnt = json.load(open(STATS + '/counts.json'))
counts = np.array(cnt['counts']).reshape(48, 512)[LAYER]
experts = list(np.argsort(-counts)[:NE * 4:4])                     # well-measured experts, spread over the ranking
gu_sq = np.fromfile(STATS + '/gu_sq.f32', dtype=np.float32).reshape(48, 512, 2560)[LAYER][experts]
dn_sq = np.fromfile(STATS + '/dn_sq.f32', dtype=np.float32).reshape(48, 512, 640)[LAYER][experts]
idx = gguf_index()
gu = st_tensor(f'model.language_model.layers.{LAYER}.mlp.experts.gate_up_proj', experts)   # [E, 1280, 2560]
dn = st_tensor(f'model.language_model.layers.{LAYER}.mlp.experts.down_proj', experts)      # [E, 2560, 640]
print(f"layer {LAYER}: {len(experts)} experts (routed-row counts {counts[experts].min()}..{counts[experts].max()})")
for role, W, imp, gname in (('gate', gu[:, :640], gu_sq, 'ffn_gate_exps'), ('up', gu[:, 640:], gu_sq, 'ffn_up_exps'), ('down', dn, dn_sq, 'ffn_down_exps')):
    Q, tn, bpw = gg_matrix(idx, f'blk.{LAYER}.{gname}.weight', experts)
    corr = np.corrcoef(W.ravel()[:2_000_000], Q.ravel()[:2_000_000])[0, 1]
    e_iq = err(W, Q, imp)
    a = solve(lambda al: ecsq_rate(ecsq(W, al)[0])[0], bpw, 0.01, 10)
    q, Qe = ecsq(W, a); hr, Hr = ecsq_rate(q); e_ec = err(W, Qe, imp)
    best = None
    for k in (2, 3, 4, 5):
        try:
            aw = solve(lambda al: window_rate(ecsq(W, al)[0], k)[0], bpw, 0.01, 10)
        except Exception:
            continue
        qw, Qw = ecsq(W, aw); r, er = window_rate(qw, k)
        if abs(r - bpw) < 0.02:
            e_w = err(W, Qw, imp)
            if best is None or e_w[1] < best[1][1]: best = (k, e_w, er, r)
    kf = int(round(bpw - 16 / 256)); fx = min((err(W, fixed(W, kf, c), imp), c) for c in np.linspace(1.5, 5.0, 15))
    print(f"\n{role:4s}: unsloth {tn} {bpw:.4f} bpw (corr with BF16 {corr:.4f})")
    print(f"  {'format':38s} {'bpw':>6s} {'rel MSE':>9s} {'weighted':>9s}  vs unsloth (weighted)")
    print(f"  {'unsloth ' + tn:38s} {bpw:6.3f} {e_iq[0]:9.5f} {e_iq[1]:9.5f}")
    print(f"  {'ecsq + Huffman (H=%.3f)' % Hr:38s} {hr:6.3f} {e_ec[0]:9.5f} {e_ec[1]:9.5f}  {100*(e_ec[1]/e_iq[1]-1):+6.1f} %")
    if best: print(f"  {'ecsq + %d-bit window + escapes (%.1f %%)' % (best[0], 100*best[2]):38s} {best[3]:6.3f} {best[1][0]:9.5f} {best[1][1]:9.5f}  {100*(best[1][1]/e_iq[1]-1):+6.1f} %")
    print(f"  {'fixed %d-bit uniform (clip %.2f rms)' % (kf, fx[1]):38s} {kf + 16/256:6.3f} {fx[0][0]:9.5f} {fx[0][1]:9.5f}  {100*(fx[0][1]/e_iq[1]-1):+6.1f} %")
