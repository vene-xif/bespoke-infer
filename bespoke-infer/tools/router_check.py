#!/usr/bin/env python3
"""router_check.py DUMP [DUMP...] — WORKPLAN Q2 gate: routing agreement with a reference router. Reads the engine's
BESPOKE_ROUTER_DUMP records (router input rows x and our router logits per GGUF-path MoE call), recomputes the logits
in f64 from the file's own router weights (blk.L.ffn_gate_inp.weight, F32), and reports per dump: rows, fraction whose
top-10 expert set equals the reference's, mean / max |logit error|, and the rows whose set differs."""
import sys, struct, numpy as np
exec(open(__file__.replace('router_check.py', 'gguf_float_check.py')).read().split('def q8_0')[0])
K = 10
W = {}
def router(l):
    if l not in W:
        name = f'blk.{l}.ffn_gate_inp.weight'
        W[l] = f32(name).astype(np.float64).reshape(T[name][3][1], T[name][3][0]) if name in T else None
    return W[l]
for path in sys.argv[1:]:
    raw = open(path, 'rb').read(); off = 0; rows = same = 0; err = []; mx = 0.0; diff_layers = {}
    while off < len(raw):
        l, t, h, e = struct.unpack_from('<4I', raw, off); off += 16
        x = np.frombuffer(raw, np.float32, t * h, off).reshape(t, h); off += 4 * t * h
        ours = np.frombuffer(raw, np.float32, t * e, off).reshape(t, e); off += 4 * t * e
        w = router(l)
        if w is None: continue
        ref = x.astype(np.float64) @ w.T
        d = np.abs(ours[:, :w.shape[0]] - ref); err.append(d.mean()); mx = max(mx, d.max())
        for r in range(t):
            a = set(np.argsort(-ours[r, :w.shape[0]], kind='stable')[:K]); b = set(np.argsort(-ref[r], kind='stable')[:K])
            rows += 1; same += a == b
            if a != b: diff_layers[l] = diff_layers.get(l, 0) + 1
    print(f"{path}: {rows} layer-rows, top-{K} sets equal {100 * same / max(rows, 1):.3f} % ({rows - same} differ), "
          f"|logit err| mean {np.mean(err):.3e} max {mx:.3e}; differing rows by layer {dict(sorted(diff_layers.items()))}")
