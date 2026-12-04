#!/usr/bin/env python3
"""calib_replay.py — offline replay of draft stop policies (bespoke-infer/cores/vene-flashnext-cuda/plans/draft-policy-calibration.md §3) over logging runs
of max-length windows (BESPOKE_SPEC_T_CYCLE=8, BESPOKE_SPEC_K=7, BESPOKE_SPEC_CALIB), priced by the cost curves of
tools/calib_cost.py.

  calib_replay.py --log calib.log --runs runs.jsonl --cost cost.json [--out replay.json] [--top 5]

Windows: the calibration log has one line per draft (confidence used, j, accepted, rows, round ms, position, draft ms,
verify ms, top-32 confidence, full-softmax confidence, arm). Lines group into windows (j = 0 starts one) and windows into
requests (a window that does not start where the previous one ended starts a new request); requests before 6,000 positions (the engine's and the client's warm-ups) are
dropped and the rest are matched in order to runs.jsonl's requests (cell, prompt index, arm = draft style).

Why replay is valid: draft j's acceptance depends on drafts <= j only (acceptance draws are seeded by position), so a
max-length window tells what any shorter window keeps: min(proposed, first rejection) drafts plus the bonus token.

Policies (per draft style, per depth band, per content):
  D  confidence: top-32 (p32) or full softmax (full)
  pmin rule: a computed draft j whose confidence is below th(j) stops drafting; with propose-last (H) it is still
     proposed. th(0) = th_first (0: the first draft is never cut, I), th(j > 0) = th_later; at most K drafts.
  joint rule (J): draft j is computed, then drafting stops before proposing it when the product of the confidences of
     drafts 0..j falls below theta.
Cost of a window = draft(computed) + verify(proposed + 1) + other(proposed + 1), from the cost cell's medians.
Predicted ms/token = Σ cost / Σ tokens (a ratio of sums, plan §0.3).
"""
import argparse, itertools, json, sys
import numpy as np

BANDS = {8192: "8k", 32768: "32k", 131072: "128k", 261120: "256k"}


def band_of(pos):
    return BANDS[min(BANDS, key=lambda b: abs(b - pos))]


def load(log, runs):
    reqs, cur, win = [], None, None
    for line in open(log):
        f = line.split()
        if len(f) < 11:
            continue
        j, at = int(f[1]), int(f[5])
        if j == 0:
            # a window continues the request when it starts where the previous one ended (its position plus the
            # tokens it kept: accepted drafts + 1)
            if cur is None or win is None or at != win["at"] + sum(win["a"]) + 1:
                cur = []
                reqs.append(cur)
            win = {"at": at, "rows": int(f[3]), "g": {"p32": [], "full": []}, "a": [], "arm": int(f[10])}
            cur.append(win)
        win["g"]["p32"].append(float(f[8]))
        win["g"]["full"].append(float(f[9]))
        win["a"].append(int(f[2]))
    reqs = [r for r in reqs if r and r[0]["at"] >= 6000]
    rr = [json.loads(l) for l in open(runs)]
    rr = [r for r in rr if "error" not in r]
    if len(rr) != len(reqs):
        sys.exit(f"{len(reqs)} logged requests vs {len(rr)} in runs.jsonl: cannot match")
    out = []
    for r, ws in zip(rr, reqs):
        arm = -1 if r["arm"] is None else r["arm"]
        if ws[0]["arm"] != max(arm, 0):
            sys.exit(f"arm mismatch at {r['cell']} {r['index']}")
        ws = [w for w in ws if w["rows"] == 8 and len(w["a"]) == 7]
        out.append((r["cell"], r["index"], arm, ws))
    return out


def arrays(ws, conf):
    g = np.array([w["g"][conf] for w in ws], dtype=np.float64)
    a = np.array([w["a"] for w in ws], dtype=np.int8)
    rej = np.where((a == 0).any(1), (a == 0).argmax(1), 7)
    return g, rej


def counts_pmin(g, rej, thf, thl, plast, K):
    th = np.full(7, thl)
    th[0] = thf
    below = (g < th)[:, :K]
    hit = below.any(1)
    s = np.where(hit, below.argmax(1), K)
    comp = np.where(hit, s + 1, K)
    prop = np.where(hit, s + 1 if plast else s, K)
    tok = np.minimum(prop, rej) + 1
    return comp, prop, tok


def counts_joint(g, rej, theta, K):
    chain = np.cumprod(g[:, :K], 1)
    below = chain < theta
    hit = below.any(1)
    s = np.where(hit, below.argmax(1), K)
    comp = np.where(hit, s + 1, K)
    prop = s
    tok = np.minimum(prop, rej) + 1
    return comp, prop, tok


def price(comp, prop, tok, c):
    cost = c["draft"][comp] + c["verify"][prop + 1] + c["other"][prop + 1]
    return cost.sum() / tok.sum()


def policies():
    grid = [round(0.5 + 0.05 * i, 2) for i in range(10)] + [0.96, 0.97, 0.98, 0.99]
    for conf in ("p32", "full"):
        for K in range(1, 8):
            for thf in [0.0] + grid:
                for thl in grid:
                    for plast in (True, False):
                        yield {"conf": conf, "rule": "pmin", "K": K, "th_first": thf, "th_later": thl, "plast": plast}
            for theta in [round(0.1 + 0.05 * i, 2) for i in range(17)]:
                yield {"conf": conf, "rule": "joint", "K": K, "theta": theta}


DEFAULT = {"conf": "p32", "rule": "pmin", "K": 3, "th_first": 0.85, "th_later": 0.85, "plast": True}


def cost_tables(cost):
    """cost.json {cell: {band: {"verify": {T: ms}, "draft": {c: ms}, "other": {T: ms}}}} -> arrays indexed by T / c."""
    out = {}
    for cell, bands in cost.items():
        out[cell] = {}
        for b, c in bands.items():
            v = np.full(9, np.nan)
            d = np.full(8, np.nan)
            o = np.zeros(9)
            for t, ms in c["verify"].items():
                v[int(t)] = ms
            for k, ms in c["draft"].items():
                d[int(k)] = ms
            for t, ms in c.get("other", {}).items():
                o[int(t)] = ms
            out[cell][b] = {"verify": v, "draft": d, "other": o}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--out")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    reqs = load(a.log, a.runs)
    costs = cost_tables(json.load(open(a.cost)))
    # group windows by (style arm, band, content)
    groups = {}
    for cell, idx, arm, ws in reqs:
        b, content = cell.split("-")
        groups.setdefault((arm, b, content), []).extend(ws)
    print({k: len(v) for k, v in sorted(groups.items())})
    pols = list(policies())
    res = {}
    for (arm, b, content), ws in sorted(groups.items()):
        arr = {conf: arrays(ws, conf) for conf in ("p32", "full")}
        for pi, p in enumerate(pols):
            g, rej = arr[p["conf"]]
            if p["rule"] == "pmin":
                comp, prop, tok = counts_pmin(g, rej, p["th_first"], p["th_later"], p["plast"], p["K"])
            else:
                comp, prop, tok = counts_joint(g, rej, p["theta"], p["K"])
            for cell, bands in costs.items():
                if b not in bands:
                    continue
                v = price(comp, prop, tok, bands[b])
                if np.isfinite(v):
                    res.setdefault((cell, arm, b), {}).setdefault(pi, {})[content] = v
    key_def = next(i for i, p in enumerate(pols) if p == DEFAULT)
    report = []
    for (cell, arm, b), per in sorted(res.items()):
        rows = [(np.mean(list(c.values())), max(c.values()), pi, c) for pi, c in per.items() if len(c) == 2]
        rows.sort(key=lambda x: x[0])
        d = per.get(key_def)
        dm = np.mean(list(d.values())) if d and len(d) == 2 else float("nan")
        print(f"\n[{cell}] style arm {arm}, {b}: default {dm:.3f} ms/token (code {d.get('code', float('nan')):.3f}, prose {d.get('prose', float('nan')):.3f})")
        for m, w, pi, c in rows[: a.top]:
            print(f"  {m:.3f} ({(m / dm - 1) * 100:+.1f} %) code {c['code']:.3f} prose {c['prose']:.3f}  {pols[pi]}")
        report.append({"cost_cell": cell, "style_arm": arm, "band": b, "default": dm,
                       "best": [{"mean": m, "code": c["code"], "prose": c["prose"], "policy": pols[pi]} for m, w, pi, c in rows[: a.top]]})
    # one policy for every depth (per cost cell and style): the best mean over bands of the per-band ratio to default
    print("\n# one policy for all depths (mean over bands of ms/token relative to the default)")
    for cell in costs:
        for arm in sorted({k[1] for k in res}):
            keys = [k for k in res if k[0] == cell and k[1] == arm]
            if not keys:
                continue
            score = {}
            for pi in res[keys[0]]:
                rs = []
                for k in keys:
                    c, d = res[k].get(pi), res[k].get(key_def)
                    if not c or not d or len(c) < 2 or len(d) < 2:
                        break
                    rs.append(np.mean(list(c.values())) / np.mean(list(d.values())))
                else:
                    score[pi] = (np.mean(rs), max(rs))
            best = sorted(score.items(), key=lambda x: x[1][0])[: a.top]
            for pi, (m, w) in best:
                print(f"  [{cell}] arm {arm}: mean {(m - 1) * 100:+.1f} %, worst band {(w - 1) * 100:+.1f} %  {pols[pi]}")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
