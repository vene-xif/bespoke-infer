# Compare our reference logits with JunkInfer top-20: greedy agreement, our prob mass on junk's top-20,
# KL over junk's top-20 support (both renormalized), and our logprob of junk's argmax.
import json, numpy as np, sys
d = sys.argv[1]
man = json.load(open(f"{d}/ref/manifest.json")); junk = json.load(open(f"{d}/junk.json"))
for c in man["cases"]:
    j = junk[c["id"]]; n, V = c["shape"]
    L = np.fromfile(f"{d}/ref/{c['logits_file']}", dtype=np.float32).reshape(n, V).astype(np.float64)
    agree, kls, mass, gaps = 0, [], [], []
    for i, p in enumerate(c["positions"]):
        x = L[i] - L[i].max(); lp = x - np.log(np.exp(x).sum())
        ids = [t for t, _ in j["top"][i]]; jl = np.array([v for _, v in j["top"][i]])
        agree += int(np.argmax(lp) == j["gen"][i])
        q = np.exp(lp[ids]); mass.append(q.sum()); q /= q.sum()
        pj = np.exp(jl); pj /= pj.sum()
        kls.append(float((pj * (np.log(pj + 1e-30) - np.log(q + 1e-30))).sum()))
        gaps.append(lp.max() - lp[j["gen"][i]])
    print(f"{c['id']}: n={n} greedy agree {agree}/{n}  KL(top20) mean {np.mean(kls):.4f} max {np.max(kls):.3f}  "
          f"our mass on junk top20 {np.mean(mass):.3f}  max logit gap at disagreements {max(gaps):.3f}")
