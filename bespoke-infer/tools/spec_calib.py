#!/usr/bin/env python3
"""spec_calib.py — offline replay of draft stop policies (bespoke-infer/cores/vene-flashnext-cuda/plans/draft-policy-calibration.md §3).

Inputs
  --log FILE ...   BESPOKE_SPEC_CALIB logs of max-length windows (BESPOKE_SPEC_T_CYCLE=8, BESPOKE_SPEC_K=7): one line per
                   draft "gate j accepted rows round_ms at draft_ms verify_ms [p32 pfull arm]" (accepted = the draft is in the
                   kept prefix; p32 = top-32 confidence, pfull = full-softmax confidence or -1, arm = in-run A/B arm).
  --conf C         gate column replayed: used (default), p32 or full (factor D; full needs BESPOKE_SPEC_CALIB's mode 3)
  --arm N          only windows of A/B arm N
  --cost FILE      JSON {depth_band: {"verify": {T: ms}, "draft_step": ms}} from fixed-width runs (BESPOKE_SPEC_T_CYCLE,
                   BESPOKE_DEC_TIMING per-width means); depth bands are the context lengths the runs were made at.

Why replay is valid: the acceptance of draft j depends on drafts <= j only (sampled acceptance draws are seeded by
position), so a max-length window says exactly what any shorter window would have kept: min(L, first rejection) drafts
plus the bonus token. Every exact policy emits text distributed as the target's, so per-window statistics from one
policy are unbiased for any other stop policy of the same draft style.

Policy: draft j is computed while j < K; if its gate probability < th[min(j, len(th) - 1)], it is proposed and drafting
stops (propose-last) or drafting stops without it (plast off). Window cost = draft_step × computed drafts +
verify(proposed + 1 rows). Predicted ms/token = Σ cost / Σ tokens.
"""
import argparse, itertools, json, sys


def rounds_from(path, conf="used", arm=None):
    col = {"used": 0, "p32": 8, "full": 9}[conf]
    ws = []   # windows: lists of split lines, a new one at each j == 0
    for line in open(path):
        f = line.split()
        if len(f) < 8:
            continue
        if f[1] == "0" or not ws:
            ws.append([])
        ws[-1].append(f)
    rs = []
    for w in ws:
        if col and any(len(f) < 11 for f in w):
            continue
        if arm is not None and any(len(f) < 11 or int(f[10]) != arm for f in w):
            continue
        g = [float(f[col]) for f in w]
        if min(g) < 0:   # confidence not computed
            continue
        rs.append({"g": g, "a": [int(f[2]) for f in w], "at": int(w[0][5]), "rows": int(w[0][3])})
    # keep full max-length windows only
    return [r for r in rs if r["rows"] == 8 and len(r["g"]) == 7]


def band_of(at, bands):
    return min(bands, key=lambda b: abs(b - at))


def replay(rs, cost, th, plast, K):
    tot_ms, tot_tok = 0.0, 0
    for r in rs:
        c = cost[band_of(r["at"], list(cost))]
        proposed = computed = 0
        for j in range(K):
            computed += 1
            if r["g"][j] < th[min(j, len(th) - 1)]:
                if plast:
                    proposed += 1
                break
            proposed += 1
        first_rej = next((j for j in range(7) if not r["a"][j]), 7)
        tok = min(proposed, first_rej) + 1
        vm = c["verify"].get(proposed + 1)
        if vm is None:
            return None
        tot_ms += c["draft_step"] * computed + vm
        tot_tok += tok
    return tot_ms / max(tot_tok, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", nargs="+", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--conf", choices=("used", "p32", "full"), default="used")
    ap.add_argument("--arm", type=int)
    a = ap.parse_args()
    cost = {int(k): {"verify": {int(t): v for t, v in c["verify"].items()}, "draft_step": c["draft_step"]}
            for k, c in json.load(open(a.cost)).items()}
    rs = [r for p in a.log for r in rounds_from(p, a.conf, a.arm)]
    if not rs:
        sys.exit("no max-length windows in the logs")
    bands = sorted(cost)
    print(f"{len(rs)} max-length windows; depth bands {bands}")
    grid = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    for b in bands:
        rb = [r for r in rs if band_of(r["at"], bands) == b]
        if not rb:
            continue
        res = []
        for K in range(1, 8):
            if max(cost[b]["verify"]) < K + 1:
                continue
            for plast in (True, False):
                for th in itertools.product(grid, repeat=2):   # first draft, later drafts
                    v = replay(rb, cost, th, plast, K)
                    if v is not None:
                        res.append((v, K, plast, th))
        res.sort()
        base = replay(rb, cost, (0.85, 0.85), True, 3)
        print(f"\ndepth ~{b}: {len(rb)} windows; today's default (0.85, propose-last, K 3): {base:.3f} ms/token (predicted)")
        for v, K, plast, th in res[: a.top]:
            print(f"  {v:.3f} ms/token ({(v / base - 1) * 100:+.1f} %)  K {K}  plast {int(plast)}  th first {th[0]} later {th[1]}")


if __name__ == "__main__":
    main()
