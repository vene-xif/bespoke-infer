#!/usr/bin/env python3
"""Format the Step-3 sensitivity records from autoquant_results.json into the L-008
markdown table + per-axis KL-per-byte ranking. usage: sens_table.py [--records F]"""
import json, argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from kv_autoquant import side_bytes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(Path(__file__).parent / "autoquant_results.json"))
    a = ap.parse_args()
    axes = {}
    for line in open(a.records):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        nm = r.get("name", "")
        if not nm.startswith(("sens.", "sens2.")) or "kl" not in r:
            continue
        _, ax, fmt = nm.split(".")
        slot, side = ("swa", ax[3]) if ax.startswith("swa") else (int(ax[1]), ax[2])
        axes.setdefault((slot, side), {})[fmt] = r
    fmts = sorted({f for t in axes.values() for f in t}, key=lambda f: -side_bytes(f))
    order = [(s, d) for s in list(range(8)) + ["swa"] for d in "kv" if (s, d) in axes]
    print("| axis | " + " | ".join(fmts) + " |")
    print("|---" * (len(fmts) + 1) + "|")
    for s, d in order:
        row = axes[(s, d)]
        print(f"| {s} {d} | " + " | ".join(f"{row[f]['kl']:.5f}" if f in row else "-" for f in fmts) + " |")
    # KL-per-saved-byte ranking of the cheapest format (q4_0) per axis + mean dNLL
    print("\nranking by q4_0 KL (most sensitive first):")
    cheap = fmts[-1]
    rk = sorted(((axes[(s, d)][cheap]["kl"], s, d, axes[(s, d)][cheap]["nll_delta"]) for s, d in order if cheap in axes[(s, d)]), reverse=True)
    for kl, s, d, dnll in rk:
        print(f"  {'SWA' if s == 'swa' else s} {d}: KL {kl:.5f} dNLL {dnll:+.5f}")
    for f in fmts:
        ks = [axes[(s, d)][f]["kl"] for s, d in order if f in axes[(s, d)]]
        print(f"mean KL {f}: {sum(ks) / len(ks):.5f}")

if __name__ == "__main__":
    main()
