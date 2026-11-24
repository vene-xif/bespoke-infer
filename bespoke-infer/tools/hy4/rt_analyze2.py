"""Routing-prediction study 2 (Hy4): smaller / longer-range predictors. Cross-domain split: train on chunks 0,1,4..7
(prose, self-generated math / code), test on chunks 2,3 (held-out code). Recall@B over layer L+d's 16 routed experts.
Predictors (input: layer L's FFN input xf_L, RMS-normalized):
  fate      frozen router of layer L+d on xf_L
  lr{r}     frozen router logits + low-rank residual B A x (zero-init B), rank r (SpecPrefetch / PROBE style)
  mlp{h}    2-layer MLP (ProMoE style), hidden h
  aff       layer L's routed experts (multi-hot) → linear → layer L+1 (inter-layer affinity)"""
import numpy as np, torch, gguf, sys
D = "/mnt/barbara/bespoke/sim/hy4/rt"
G = "/mnt/barbara/bespoke/models/Hy4-flash-Xylolabs-IQ4_XS/Hy4-flash-IQ4_XS-E4-00001-of-00002.gguf"
E, NE, K = 3072, 512, 16
dev = "cuda"
r = gguf.GGUFReader(G)
T = {t.name: t for t in r.tensors}
ten = lambda n: torch.from_numpy(np.array(T[n].data, dtype=np.float32)).to(dev)
moe = [l for l in range(42) if f"blk.{l}.ffn_gate_inp.weight" in T]
cache = {}
def load(n, l, w, dt=np.float32):
    k = (n, l)
    if k not in cache:
        cache[k] = torch.from_numpy(np.fromfile(f"{D}/{n}_{l}.bin", dtype=dt).reshape(-1, w)).to(dev)
    return cache[k]
CH = 2047
def split(n):
    c = torch.arange(n, device=dev) // CH
    te = (c == 2) | (c == 3)
    return ~te, te
def recall(scores, ids, Bs=(16, 24, 32)):
    order = scores.argsort(dim=1, descending=True)
    act = torch.zeros(ids.shape[0], NE, dtype=torch.bool, device=dev); act.scatter_(1, ids.long(), True)
    out = []
    for B in Bs:
        pm = torch.zeros_like(act); pm.scatter_(1, order[:, :B], True)
        out.append((pm & act).sum().item() / act.sum().item())
    return out
def train(model, x, y, ep=25):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = x.shape[0]
    for _ in range(ep):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 256):
            j = perm[i:i + 256]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[j]), y[j])
            opt.zero_grad(); loss.backward(); opt.step()
    return model
class LR(torch.nn.Module):
    def __init__(s, W, b, r):
        super().__init__(); s.W, s.b = W, b
        s.A = torch.nn.Linear(E, r, bias=False); s.B = torch.nn.Linear(r, NE); torch.nn.init.zeros_(s.B.weight); torch.nn.init.zeros_(s.B.bias)
        s.alpha = torch.nn.Parameter(torch.tensor(8.0))
    def forward(s, x):  # the router's own choice score (sigmoid + bias) as the prior, scaled, plus a zero-init residual
        base = (torch.sigmoid(x @ s.W.T) + s.b) * s.alpha
        return base - s.alpha * 0.5 + s.B(s.A(x))
def mlp(h):
    return torch.nn.Sequential(torch.nn.Linear(E, h), torch.nn.GELU(), torch.nn.Linear(h, NE)).to(dev)
cfg = sys.argv[1:] or ["fate", "lr32", "lr64", "lr128", "mlp256", "mlp1024", "aff"]
for d in (1, 2):
    acc = {c: [] for c in cfg}
    for i, a in enumerate(moe[:-d]):
        b = moe[i + d]
        W = ten(f"blk.{b}.ffn_gate_inp.weight").reshape(NE, E); bias = ten(f"blk.{b}.exp_probs_b.bias")
        xf = load("xf", a, E); ids = load("ids", b, K, np.int32); n = min(len(xf), len(ids)); xf, ids = xf[:n], ids[:n]
        # the router's input is RMS-normed with ffn_norm weights; xf_a already is (its own layer's norm): use as is
        tr, te = split(n)
        y = torch.zeros(n, NE, device=dev); y.scatter_(1, ids.long(), 1.0)
        for c in cfg:
            if c == "fate":
                s = torch.sigmoid(xf[te] @ W.T) + bias
            elif c.startswith("lr"):
                m = LR(W, bias, int(c[2:])).to(dev); train(m, xf[tr], y[tr])
                with torch.no_grad(): s = m(xf[te])
            elif c.startswith("mlp"):
                xn = xf / xf.norm(dim=1, keepdim=True) * E ** 0.5
                m = mlp(int(c[3:])); train(m, xn[tr], y[tr])
                with torch.no_grad(): s = m(xn[te])
            elif c == "aff":
                if d != 1: continue
                prev = load("ids", a, K, np.int32)[:n]
                xa_ = torch.zeros(n, NE, device=dev); xa_.scatter_(1, prev.long(), 1.0)
                m = torch.nn.Linear(NE, NE).to(dev); train(m, xa_[tr], y[tr])
                with torch.no_grad(): s = m(xa_[te])
            acc[c].append(recall(s, ids[te]))
        print(f"d{d} L{a}->{b} " + " ".join(f"{c}@16 {acc[c][-1][0]:.2f}" for c in cfg if acc[c]), flush=True)
    print(f"== lookahead {d}: " + " | ".join(f"{c} " + "/".join(f"{np.mean([x[k] for x in acc[c]]):.3f}" for k in range(3)) for c in cfg if acc[c]) + "  (recall @16/@24/@32)", flush=True)
