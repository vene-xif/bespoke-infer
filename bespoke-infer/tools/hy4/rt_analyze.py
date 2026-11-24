"""Routing-prediction study for Hy4 (docs/research/moe-speculation-papers.md group 2).
Inputs: HY4_DUMP_RT dumps (xa_L, xf_L f32 [T][3072], ids_L i32 [T][16]); the GGUF's routers (ffn_gate_inp, exp_probs_b);
the routing profile (static residency proxy). Recall@B: share of layer L+1's 16 routed experts inside the predicted top-B;
'miss' recall: the same over experts outside the layer's static top-R (the ones the cache likely misses)."""
import numpy as np, torch, gguf, sys, json
D = "/mnt/barbara/bespoke/sim/hy4/rt"
G = "/mnt/barbara/bespoke/models/Hy4-flash-Xylolabs-IQ4_XS/Hy4-flash-IQ4_XS-E4-00001-of-00002.gguf"
E, NE, K = 3072, 512, 16
R = int(sys.argv[1]) if len(sys.argv) > 1 else 100
dev = "cuda" if torch.cuda.is_available() else "cpu"
r = gguf.GGUFReader(G)
T = {t.name: t for t in r.tensors}
def ten(n):
    return torch.from_numpy(np.array(T[n].data, dtype=np.float32)).to(dev)
prof = np.fromfile("/mnt/barbara/bespoke/refs/hy4/prof-base4.u32", dtype=np.uint32).reshape(-1, NE)
moe = [l for l in range(42) if f"blk.{l}.ffn_gate_inp.weight" in T]
def load(n, l, w, dt=np.float32):
    a = np.fromfile(f"{D}/{n}_{l}.bin", dtype=dt)
    return torch.from_numpy(a.reshape(-1, w)).to(dev)
def route_scores(W, b, x):
    return torch.sigmoid(x @ W.T) + b
def recall(pred_scores, ids, resident, Bs):
    out = {}
    order = pred_scores.argsort(dim=1, descending=True)
    act = torch.zeros(ids.shape[0], NE, dtype=torch.bool, device=dev); act.scatter_(1, ids.long(), True)
    miss = act & ~resident[None, :]
    for B in Bs:
        pm = torch.zeros_like(act); pm.scatter_(1, order[:, :B], True)
        out[B] = ((pm & act).sum().item() / act.sum().item(), (pm & miss).sum().item() / max(miss.sum().item(), 1))
    return out, miss.sum().item() / act.shape[0]
Bs = [16, 24, 32, 48]
res = {"fate": [], "attn": [], "mlp": [], "self": []}
n_miss = []
for a, b in zip(moe, moe[1:]):
    W = ten(f"blk.{b}.ffn_gate_inp.weight").reshape(NE, E); bias = ten(f"blk.{b}.exp_probs_b.bias")
    xf_a = load("xf", a, E); xa_b = load("xa", b, E); ids_b = load("ids", b, K, np.int32); xf_b = load("xf", b, E)
    n = min(len(xf_a), len(ids_b)); xf_a, xa_b, ids_b, xf_b = xf_a[:n], xa_b[:n], ids_b[:n], xf_b[:n]
    resident = torch.zeros(NE, dtype=torch.bool, device=dev); resident[torch.from_numpy(np.argsort(-prof[b].astype(np.int64))[:R].copy()).to(dev)] = True
    rf, nm = recall(route_scores(W, bias, xf_a), ids_b, resident, Bs); n_miss.append(nm)
    ra, _ = recall(route_scores(W, bias, xa_b), ids_b, resident, Bs)
    rs, _ = recall(route_scores(W, bias, xf_b), ids_b, resident, Bs)   # sanity: the true input → recall@16 = 1
    # ProMoE-style learned predictor: xf_a → ids_b; train on the first 3/4 of tokens (chunks 0-5), test on the rest
    cut = n * 3 // 4
    y = torch.zeros(n, NE, device=dev); y.scatter_(1, ids_b.long(), 1.0)
    xin = xf_a / xf_a.norm(dim=1, keepdim=True) * E ** 0.5
    net = torch.nn.Sequential(torch.nn.Linear(E, 1024), torch.nn.GELU(), torch.nn.Linear(1024, NE)).to(dev)
    with torch.no_grad():
        net[2].bias.copy_(torch.logit(y[:cut].mean(0).clamp(1e-4, 1 - 1e-4)))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(30):
        perm = torch.randperm(cut, device=dev)
        for i in range(0, cut, 256):
            j = perm[i:i + 256]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xin[j]), y[j])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        rm, _ = recall(net(xin[cut:]), ids_b[cut:], resident, Bs)
    res["fate"].append(rf); res["attn"].append(ra); res["mlp"].append(rm); res["self"].append(rs)
    print(f"L{a}->{b}: fate@16 {rf[16][0]:.2f}/{rf[16][1]:.2f} @32 {rf[32][0]:.2f}/{rf[32][1]:.2f} | attn@16 {ra[16][0]:.2f}/{ra[16][1]:.2f} | mlp@16 {rm[16][0]:.2f}/{rm[16][1]:.2f} @32 {rm[32][0]:.2f}/{rm[32][1]:.2f} | self@16 {rs[16][0]:.2f}", flush=True)
print(f"\nmean misses per token per layer (outside static top-{R}): {np.mean(n_miss):.2f} of 16")
for k in ("fate", "attn", "mlp"):
    print(k, " ".join(f"@{B}: all {np.mean([x[B][0] for x in res[k]]):.3f} miss {np.mean([x[B][1] for x in res[k]]):.3f}" for B in Bs))
