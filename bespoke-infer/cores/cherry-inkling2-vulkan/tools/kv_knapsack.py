#!/usr/bin/env python3
"""L-008: solve the per-slot KV knapsack from the one-slot sensitivity table.

Reads tools/autoquant_results.json (kv_autoquant.py records). Sensitivity records are
named sens.s<slot><side>.<fmt> / sens2.* (slot 0..7, side k|v; sens2.swa<k|v>.<fmt> the
SWA axes). Uniform-screening records u.<fmt>.r<rot> give the measured combined KL of the
uniform format. One-slot KLs are NOT additive (measured uniform KL is ~0.28-0.67 x the
axis sum, errors partly cancel): the DP prices each axis as kl_axis * alpha(fmt) with
alpha(fmt) = uniform_KL / axis_sum(fmt), then every recipe is verified on the device and
refitted (the plan's second pass). SWA axes carry zero per-token bytes (fixed rings) but
full KL cost, so the solver only pays for cheaper SWA where the budget allows.

usage: kv_knapsack.py [--records FILE] [--targets name:kl,...]
"""
import argparse, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from kv_autoquant import side_bytes

FMTS = ["q8_0", "q6_0", "q5_0", "q4_1", "q4_0"]
U_REC = {"q8_0": "u.q8_0.r0", "q6_0": "u.q6_0.r1", "q5_0": "u.q5_0.r1",
         "q4_1": "u.q4_1.r1", "q4_0": "u.q4_0.r1"}

def load(records_path):
    axes, uni = {}, {}
    for line in open(records_path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        nm = r.get("name", "")
        if "kl" not in r:
            continue
        if nm.startswith(("sens.", "sens2.")):
            _, ax, fmt = nm.split(".")
            if ax.startswith("swa"):
                slot, side = "swa", ax[3]
            else:
                slot, side = int(ax[1]), ax[2]
            axes.setdefault((slot, side), {})[fmt] = r["kl"]
        elif nm in U_REC.values():
            uni[nm] = r["kl"]
    return axes, uni

def alphas(axes, uni):
    al = {}
    for f in FMTS:
        s = sum(axes[(slot, side)][f] for slot in list(range(8)) + ["swa"] for side in "kv")
        al[f] = uni[U_REC[f]] / s
    return al

def solve(axes, al):
    """DP over the 16 full-slot axes; the SWA format is pinned by the caller (its rings are
    fixed-size per sequence: allowing the DP to put them at bf16 would silently steal pool
    pages). The pinned SWA axis KLs are charged against the budget."""
    order = [(s, d) for s in range(8) for d in "kv"]

    def run(budget, swa):
        U = 1e6
        base = axes[("swa", "k")][swa] * al[swa] + axes[("swa", "v")][swa] * al[swa]
        if base > budget:
            return None
        cur = {0: (0, [])}
        for ax in order:
            opts = [(f, axes[ax][f] * al[f]) for f in FMTS if f in axes[ax]]
            opts.append(("bf16", 0.0))
            nxt = {}
            for kl, (b, ch) in cur.items():
                for f, k in opts:
                    nk = kl + int(k * U)
                    if nk > int((budget - base) * U):
                        continue
                    nb = b + side_bytes(f)
                    if nk not in nxt or nb < nxt[nk][0]:
                        nxt[nk] = (nb, ch + [f])
            cur = nxt
        return min(cur.values(), key=lambda x: x[0])
    return order, run

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(Path(__file__).parent / "autoquant_results.json"))
    ap.add_argument("--targets", default="")
    a = ap.parse_args()
    axes, uni = load(a.records)
    al = alphas(axes, uni)
    print("alpha (uniform_KL / axis_sum):", {f: round(al[f], 3) for f in FMTS})
    order, run = solve(axes, al)
    RING_CAP = 1056 * 8  # 40 rings x cap x 8 heads: ring MiB/seq = 40*8*cap*(k+v per head)
    perhead = {"q8_0": 136, "q6_0": 104, "q5_0": 88, "q4_1": 80, "q4_0": 72, "bf16": 256}
    for spec in filter(None, a.targets.split(",")):
        nm, tgt, swa = spec.split(":")
        r = run(float(tgt), swa)
        if r is None:
            print(f"{nm}: SWA {swa} alone exceeds budget {tgt}")
            continue
        b, ch = r
        kv = {s: ("bf16", "bf16") for s in range(8)}
        for i in range(8):
            kv[i] = (ch[2 * i], ch[2 * i + 1])
        pairs = ",".join(f"{kv[s][0]}:{kv[s][1]}" for s in range(8))
        bits = b * 8 / 16384
        ring_mib = 40 * RING_CAP * 2 * perhead[swa] / 2**20
        print(f"{nm}: budget<={tgt} swa={swa}:{swa} full={pairs} "
              f"paged_bytes/token={b} bits/elem={bits:.2f} rings={ring_mib:.0f} MiB/seq")

if __name__ == "__main__":
    main()
