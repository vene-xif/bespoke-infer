#!/usr/bin/env python3
"""calib_cost.py — cost curves for the draft-policy replay (bespoke-infer/cores/vene-flashnext-cuda/plans/draft-policy-calibration.md §5b) from
BESPOKE_DEC_TIMING_DUMP files of fixed-width runs (BESPOKE_SPEC_T_CYCLE=1+2+...+8).

  calib_cost.py --dump copy=/path/windows.jsonl --dump dma=/path/windows.jsonl --arms cap2,s20,s35 --out cost.json

Each dump line is one request: {"plen", "arm", "seed", "w": [[rows, draft ms, verify ms, total ms, kept], ...]}.
A cost cell is "<dump label>/<arm name>". Requests below 6,000 prompt tokens (warm-ups) and each request's first 16
windows are left out (plan §6.3). Per depth band and window width T (rows): median verify ms, median other ms (total −
draft − verify); draft ms for c computed drafts = the median draft ms of width c + 1 (a fixed-width window computes
exactly T − 1 drafts). Also prints the medians with their counts and a bootstrap 90 % interval of the verify median.
"""
import argparse, json, random
import numpy as np

BANDS = {8192: "8k", 32768: "32k", 131072: "128k", 261120: "256k"}


def band_of(pos):
    return BANDS[min(BANDS, key=lambda b: abs(b - pos))]


def boot(x, n=400):
    rng = random.Random(1)
    m = sorted(np.median([rng.choice(x) for _ in x]) for _ in range(n))
    return m[int(0.05 * n)], m[int(0.95 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="append", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = a.arms.split(",")
    acc = {}
    for spec in a.dump:
        label, path = spec.split("=", 1)
        for line in open(path):
            r = json.loads(line)
            if r["plen"] < 6000:
                continue
            cell = f"{label}/{arms[max(r['arm'], 0)]}"
            b = band_of(r["plen"])
            for rows, dms, vms, tms, kept in r["w"][16:]:
                d = acc.setdefault(cell, {}).setdefault(b, {}).setdefault(rows, {"d": [], "v": [], "o": []})
                d["d"].append(dms)
                d["v"].append(vms)
                d["o"].append(tms - dms - vms)
    out = {}
    for cell, bands in sorted(acc.items()):
        out[cell] = {}
        for b, ts in bands.items():
            c = {"verify": {}, "draft": {}, "other": {}, "n": {}}
            line = []
            for t in sorted(ts):
                x = ts[t]
                c["verify"][t] = float(np.median(x["v"]))
                c["other"][t] = float(np.median(x["o"]))
                c["n"][t] = len(x["v"])
                if t >= 2:
                    c["draft"][t - 1] = float(np.median(x["d"]))
                lo, hi = boot(x["v"])
                line.append(f"T{t} {c['verify'][t]:.2f} [{lo:.2f}, {hi:.2f}] n={len(x['v'])}")
            out[cell][b] = c
            print(f"{cell} {b}: verify " + "; ".join(line))
            print(f"{'':>{len(cell)}} {b}: draft(c) " + ", ".join(f"{k}:{v:.2f}" for k, v in sorted(c["draft"].items())))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
