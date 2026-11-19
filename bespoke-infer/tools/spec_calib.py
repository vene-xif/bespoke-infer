#!/usr/bin/env python3
"""spec_calib.py — offline replay of draft stop policies (docs/plans/draft-policy-calibration.md §3).

Inputs
  --log FILE ...   BESPOKE_SPEC_CALIB logs of max-length windows (BESPOKE_SPEC_T_CYCLE=8, BESPOKE_SPEC_K=7): one line per
                   draft "gate j accepted rows round_ms at draft_ms verify_ms" (accepted = the draft is in the kept prefix).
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


def rounds_from(path):
    rs, cur = [], None
    for line in open(path):
        f = line.split()
        if len(f) < 8:
            continue
        g, j, acc, rows, _ms, at = float(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[4]), int(f[5])
        if j == 0:
            if cur:
                rs.append(cur)
            cur = {"g": [], "a": [], "at": at, "rows": rows}
        if cur is not None:
            cur["g"].append(g)
            cur["a"].append(acc)
    if cur:
        rs.append(cur)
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
    a = ap.parse_args()
    cost = {int(k): {"verify": {int(t): v for t, v in c["verify"].items()}, "draft_step": c["draft_step"]}
            for k, c in json.load(open(a.cost)).items()}
    rs = [r for p in a.log for r in rounds_from(p)]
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
