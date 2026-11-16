"""Follow-up to ecsq_test.py (quant-study 07): (1) EXL3 trellis (our 3.18 checkpoint, 3.0 bpw experts) vs IQ3_XXS vs
entropy-coded uniform on the same experts; (2) rate-controlled fixed-size groups — every 256-weight group gets the same
bit budget and the encoder picks the group's step so its Huffman-coded size fits: fixed addresses (no offset index),
groups decode independently. Weight error only, as in ecsq_test.py.

  python3 ecsq_test2.py LAYER N_EXPERTS EXL3_DUMP_BIN|- [gguf_tables.cuh]
  (EXL3 dump: `bespoke exl3 dump --model DIR --tensors gate,up,down of each expert --out FILE`, order: per expert
   gate, up, down; or - to skip EXL3)
"""
import sys, numpy as np
LAYER = int(sys.argv[1]); NE = int(sys.argv[2]); DUMP = sys.argv[3]
sys.argv = [sys.argv[0], str(LAYER), str(NE)] + sys.argv[4:]
src = open(__file__.replace('ecsq_test2.py', 'ecsq_test.py')).read()
exec(src.split('# ---------------------------------------------------------------- run')[0])

def rate_controlled(W, alpha, target_bpw, L):
    """Fixed budget per 256-group: step = alpha*rms*2^(m/8), finest m whose coded bits fit. L: code lengths by value
    (dict over the tensor's alphabet; values outside get an escape cost of 16 bits)."""
    B = blocks(W); rms = np.sqrt((B * B).mean(1, keepdims=True)) + 1e-30; budget = target_bpw * 256 - 16
    lo = min(L); hi = max(L); lut = np.full(hi - lo + 1, 16.0);
    for v, l in L.items(): lut[v - lo] = l
    best_m = np.full(B.shape[0], 99, np.int64)
    for m in range(-24, 41):                        # coarse -> fine is decreasing m; keep the finest that fits
        step = (alpha * rms * 2.0 ** (m / 8)).astype(np.float16).astype(np.float32)
        q = np.rint(B / step).astype(np.int64)
        bits = np.where((q >= lo) & (q <= hi), lut[np.clip(q - lo, 0, hi - lo)], 16.0).sum(1)
        fits = bits <= budget
        best_m = np.where(fits & (best_m == 99), m, best_m)
    best_m = np.where(best_m == 99, 40, best_m)
    step = (alpha * rms * 2.0 ** (best_m[:, None] / 8)).astype(np.float16).astype(np.float32)
    q = np.rint(B / step); return (q * step).reshape(W.shape), float(np.mean(best_m == 40))

cnt = json.load(open(STATS + '/counts.json'))
counts = np.array(cnt['counts']).reshape(48, 512)[LAYER]
experts = list(np.argsort(-counts)[:NE * 4:4])
gu_sq = np.fromfile(STATS + '/gu_sq.f32', dtype=np.float32).reshape(48, 512, 2560)[LAYER][experts]
dn_sq = np.fromfile(STATS + '/dn_sq.f32', dtype=np.float32).reshape(48, 512, 640)[LAYER][experts]
idx = gguf_index()
gu = st_tensor(f'model.language_model.layers.{LAYER}.mlp.experts.gate_up_proj', experts)
dn = st_tensor(f'model.language_model.layers.{LAYER}.mlp.experts.down_proj', experts)
ex = None
if DUMP != '-':
    raw = np.fromfile(DUMP, dtype=np.float32); per = 640 * 2560; ex = raw.reshape(len(experts), 3, per)
print(f"layer {LAYER}: experts {experts}")
for ri, (role, W, imp, gname) in enumerate((('gate', gu[:, :640], gu_sq, 'ffn_gate_exps'), ('up', gu[:, 640:], gu_sq, 'ffn_up_exps'), ('down', dn, dn_sq, 'ffn_down_exps'))):
    Q, tn, bpw = gg_matrix(idx, f'blk.{LAYER}.{gname}.weight', experts)
    e_iq = err(W, Q, imp)
    print(f"\n{role}: unsloth {tn} {bpw:.4f} bpw — weighted error {e_iq[1]:.5f} (plain {e_iq[0]:.5f})")
    rows = []
    if ex is not None:
        R, K = W.shape[1], W.shape[2]
        X = np.stack([ex[e, ri].reshape(K, R).T for e in range(len(experts))])     # [in, out] -> [out, in]
        e_x = err(W, X, imp); rows.append(("EXL3 trellis (our 3.18 checkpoint)", 3.0 + 16 * (R + K) / (R * K), e_x))
    for tgt in sorted({bpw, 3.0}):
        a = solve(lambda al: ecsq_rate(ecsq(W, al)[0])[0], tgt, 0.01, 10)
        q, Qe = ecsq(W, a); hr, Hr = ecsq_rate(q); rows.append((f"ecsq + Huffman, variable groups (+ ~0.1 index)", hr, err(W, Qe, imp)))
        vals = np.arange(q.min(), q.max() + 1); c = np.bincount((q - q.min()).ravel()); Lm = huff_len(c + 1)
        Ld = {int(v): Lm[i] for i, v in enumerate(vals)}
        Qr, sat = rate_controlled(W, a, tgt, Ld); rows.append((f"ecsq, fixed {tgt:.3f}-bit groups (rate-controlled)", tgt, err(W, Qr, imp)))
    for name, b, e in rows:
        print(f"  {name:52s} {b:6.3f} bpw  weighted {e[1]:.5f}  {100 * (e[1] / e_iq[1] - 1):+6.1f} % vs unsloth")
