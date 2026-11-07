# Full-vocab KL(ref || cand), top-1 agreement between two logit dirs (same manifest format), ids < V_VALID.
import json, numpy as np, sys
a, b = sys.argv[1], sys.argv[2]; V_VALID = 248077
ma = {c["id"]: c for c in json.load(open(f"{a}/manifest.json"))["cases"]}
mb = {c["id"]: c for c in json.load(open(f"{b}/manifest.json"))["cases"]}
def lsm(x):
    x = x[:, :V_VALID].astype(np.float64); x -= x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))
for cid in ma:
    if cid not in mb: continue
    n, V = ma[cid]["shape"]
    A = lsm(np.fromfile(f"{a}/{ma[cid]['logits_file']}", np.float32).reshape(n, V))
    B = lsm(np.fromfile(f"{b}/{mb[cid]['logits_file']}", np.float32).reshape(-1, V)[:n])
    kl = (np.exp(A) * (A - B)).sum(1)
    print(f"{cid}: n={n} KL mean {kl.mean():.5f} max {kl.max():.4f}  top-1 {np.mean(A.argmax(1) == B.argmax(1)):.3f}")
