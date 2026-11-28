#!/usr/bin/env python3
"""L-008/L-020b: solve the per-slot KV knapsack from one-slot sensitivity records.

Reads JSON-lines records from kv_autoquant.py. Sensitivity axes are named
`sens.s<slot><side>.<fmt>` / `sens2.*` (slot 0..7, side k|v; `sens2.swa<k|v>.<fmt>`
for SWA). Uniform screening records `u.<fmt>.r<rot>` give the measured combined
objective of a uniform format. One-slot objectives are NOT additive (errors
partly cancel), so each axis is priced as axis_objective * alpha(fmt) with
alpha = uniform_objective / axis_sum, then recipes are re-scored on device.

The L-020b solver prices recipes by *real usable pages* (kv_autoquant.usable_pages):
SWA rings and the KVarN bf16 tail ring are fixed VRAM overhead, not free. Block-32
and mixed (block + KVarN) pools are solved separately and merged into a true
non-dominated Pareto frontier, optionally with measured bench-depth speed.

usage:
  kv_knapsack.py [--records FILE] [--targets name:kl,swa]
                 [--objective kl|tail] [--lam 0.15] [--budget-pages N]
                 [--bench-records FILE] [--neighbors SPEC] [--summary]
                 [--format text|json]
"""
import argparse, json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from kv_autoquant import (FMT, cell_bytes, parse_spec, passes_guardrails,
                          side_bytes, tail_objective, usable_pages)

# L-020b candidate ladder: quality-first order (also used by --neighbors).
CANDIDATE_FMTS = ["bf16", "kvarn8", "q8_0", "kvarn6", "q6_0", "kvarn5",
                  "q5_0", "kvarn4", "q4_0", "q4_1", "iq4_nl"]
BLOCK_FMTS = [f for f in CANDIDATE_FMTS if not f.startswith("kvarn")]
KVARN_FMTS = [f for f in CANDIDATE_FMTS if f.startswith("kvarn")]
SWA_FMTS = ["bf16", "q8_0"]
U_REC = {"q8_0": "u.q8_0.r0", "q6_0": "u.q6_0.r1", "q5_0": "u.q5_0.r1",
         "q4_1": "u.q4_1.r1", "q4_0": "u.q4_0.r1", "iq4_nl": "u.iq4nl.r1"}
ALIAS = {"iq4nl": "iq4_nl"}
U_DEFAULT_REC = "u.iq4nl.r0"

# Per-format 131k decode fallback (ms/step, RX 6900 XT, L-020a2 tables). Measured
# `bench` records override this via --bench-records. Mixed recipes are estimated
# as the mean of their 16 full sides (90 %) plus the SWA format (10 %).
SPEED_131K_MS = {"bf16": 24.0, "q8_0": 20.0, "kvarn8": 19.7, "q6_0": 18.4,
                 "kvarn6": 18.1, "q5_0": 18.3, "kvarn5": 17.8, "q4_0": 17.5,
                 "kvarn4": 17.0, "q4_1": 17.5, "iq4_nl": 23.5}
AXES = [(s, d) for s in range(8) for d in "kv"]
MAX_DP_STATES = 4000
DOMAIN_ALIASES = {"sh": "short", "ho": "heldout", "code": "code"}


def _fmt(name):
    """Normalize legacy sensitivity-record format spellings."""
    name = name.strip().lower()
    return ALIAS.get(name, name)


def _axis_value(v, objective="kl", lam=0.15):
    """A sensitivity cell can be a raw KL (legacy) or a full record dict."""
    if isinstance(v, dict):
        return tail_objective(v, lam) if objective == "tail" else float(v["kl"])
    return float(v)


def load(records_path):
    """-> (axes, uni). Cell values are record dicts; legacy numeric cells still work.

    Kept backward compatible with the L-008 CLI and `solve(axes, alphas)` callers.
    """
    axes, uni = {}, {}
    with open(records_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            nm = r.get("name", "")
            if "kl" not in r:
                continue
            if nm.startswith(("sens.", "sens2.")):
                parts = nm.split(".")
                if len(parts) != 3:
                    continue
                _, ax, fmt = parts
                fmt = _fmt(fmt)
                if ax.startswith("swa"):
                    slot, side = "swa", ax[3]
                elif len(ax) == 3 and ax[0] == "s" and ax[1].isdigit() and ax[2] in "kv":
                    slot, side = int(ax[1]), ax[2]
                else:
                    continue
                axes.setdefault((slot, side), {})[fmt] = r
            elif nm.startswith("u."):
                uni[nm] = r
    return axes, uni


def read_records(path):
    """Read all JSON-lines records (for --summary / bench speeds)."""
    if not path:
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]




def _uniform(uni, fmt):
    for key in (U_REC.get(fmt), f"u.{fmt}.r0", f"u.{fmt}.r1"):
        if key in uni:
            return uni[key]
    for key, rec in uni.items():
        parts = key.split(".")
        if len(parts) >= 2 and _fmt(parts[1]) == fmt:
            return rec
    return None


def present_formats(axes, objective="kl", lam=0.15):
    """Formats measured on *every* full-slot axis, in ladder order."""
    if not axes:
        return []
    pool = set.intersection(*(set(axes[ax]) for ax in AXES if ax in axes))
    return [f for f in CANDIDATE_FMTS if f in pool]


def alphas(axes, uni, fmts=None, objective="kl", lam=0.15):
    """Calibration alpha(fmt) = uniform_objective / sum_of_axis_objectives."""
    fmts = fmts or present_formats(axes, objective, lam)
    al = {}
    for f in fmts:
        urec = _uniform(uni, f)
        if urec is None:
            continue
        s = sum(_axis_value(axes[ax][f], objective, lam)
                for ax in AXES if ax in axes and f in axes[ax])
        if s > 0:
            al[f] = _axis_value(urec, objective, lam) / s
    return al


def solve(axes, al):
    """Legacy L-008 DP: minimize paged bytes for a KL budget, SWA pinned by caller."""
    order = AXES

    def run(budget, swa):
        U = 1e6
        base = _axis_value(axes[("swa", "k")][swa]) * al[swa] + \
               _axis_value(axes[("swa", "v")][swa]) * al[swa]
        if base > budget:
            return None
        cur = {0: (0, [])}
        for ax in order:
            opts = [(f, _axis_value(axes[ax][f]) * al[f]) for f in axes[ax] if f in al]
            opts.append(("bf16", 0.0))
            nxt = {}
            for cost, (b, ch) in cur.items():
                for f, k in opts:
                    nk = cost + int(k * U)
                    if nk > int((budget - base) * U):
                        continue
                    nb = b + side_bytes(f)
                    if nk not in nxt or nb < nxt[nk][0]:
                        nxt[nk] = (nb, ch + [f])
            cur = nxt
        return min(cur.values(), key=lambda x: x[0])
    return order, run


def make_spec(pairs, swa, tail=0):
    """Build a canonical `full=...;swa=...[;tail=N]` spec from 8 (K,V) pairs."""
    full = ",".join(f"{k}:{v}" for k, v in pairs)
    spec = f"full={full};swa={swa}:{swa}"
    if tail:
        spec += f";tail={int(tail)}"
    return spec


def speed_estimate(spec):
    """Fallback 131k ms/step from the per-format table (bench records override)."""
    d = parse_spec(spec)
    full = [SPEED_131K_MS[f] for k, v in zip(d["kfull"], d["vfull"]) for f in (k, v)]
    swa = (SPEED_131K_MS[d["kswa"]] + SPEED_131K_MS[d["vswa"]]) / 2
    return round(0.9 * sum(full) / len(full) + 0.1 * swa, 3)


def _spec_cost(spec):
    d = parse_spec(spec)
    return sum(cell_bytes(f) for f in d["kfull"] + d["vfull"])


def dp_candidates(axes, al, budget_pages=None, fmts=None, swa_fmts=None,
                  objective="tail", lam=0.15, scale=1_000_000):
    """DP over the 16 full-slot axes, priced by estimated objective, filtered by
    *real* usable pages after SWA rings / KVarN tail VRAM.

    Returns candidate dicts: name, kv, objective, usable_pages, speed_131k_ms.
    """
    fmts = fmts or present_formats(axes, objective, lam)
    swa_fmts = swa_fmts or [s for s in SWA_FMTS if ("swa", "k") in axes
                            and s in axes[("swa", "k")]]
    out, seen = [], {}
    for swa in swa_fmts:
        cur = {0: (0, [])}
        for ax in AXES:
            base_opts = [(f, _axis_value(axes[ax][f], objective, lam) * al[f])
                         for f in fmts if ax in axes and f in axes[ax] and f in al]
            base_opts.append(("bf16", 0.0))
            nxt = {}
            for cost, (b, ch) in cur.items():
                opts = base_opts
                if ax[1] == "v":
                    # engine commits a slot's K/V as a pair: both block or both KVarN
                    kfmt = ch[-1]
                    kvarn = FMT[kfmt][0] >= 12
                    opts = [(f, k) for f, k in opts if (FMT[f][0] >= 12) == kvarn]
                for f, k in opts:
                    nk = cost + int(round(k * scale))
                    nb = b + side_bytes(f)
                    if nk not in nxt or nb < nxt[nk][0]:
                        nxt[nk] = (nb, ch + [f])
            if len(nxt) > MAX_DP_STATES:
                nxt = dict(sorted(nxt.items())[:MAX_DP_STATES])
            cur = nxt
        for cost, (_, ch) in cur.items():
            pairs = [(ch[2 * i], ch[2 * i + 1]) for i in range(8)]
            spec = make_spec(pairs, swa)
            pages = usable_pages(spec)
            if budget_pages is not None and pages > budget_pages:
                continue
            est = cost / scale
            if ("swa", "k") in axes and swa in axes[("swa", "k")]:
                est += _axis_value(axes[("swa", "k")][swa], objective, lam) * al.get(swa, 1.0)
                est += _axis_value(axes[("swa", "v")][swa], objective, lam) * al.get(swa, 1.0)
            cand = dict(name=spec, kv=spec, objective=round(est, 6),
                        usable_pages=pages, speed_131k_ms=speed_estimate(spec))
            if spec not in seen or cand["objective"] < seen[spec]["objective"]:
                seen[spec] = cand
    out = sorted(seen.values(), key=lambda c: c["objective"])
    return out


def dominated(a, b, dims=("objective", "usable_pages", "speed_131k_ms")):
    """True if b is at least as good as a on every axis and strictly better on one.

    Lower objective, higher usable_pages, lower speed_131k_ms are better.
    """
    def get(c, k):
        if k == "speed_131k_ms" and c.get(k) is None:
            return speed_estimate(c.get("kv", c.get("name", "")))
        return c[k]

    signs = {"objective": -1, "speed_131k_ms": -1, "usable_pages": 1}
    pairs = [(get(a, k), get(b, k), signs[k]) for k in dims]
    ge = [(vb - va) * sign >= 0 for va, vb, sign in pairs]
    strict = [(vb - va) * sign > 0 for va, vb, sign in pairs]
    return all(ge) and any(strict)


def pareto_2d(cands):
    """Non-dominated on (min objective, max usable pages)."""
    return [a for a in cands if not any(dominated(a, b, ("objective", "usable_pages"))
                                       for b in cands if b is not a)]


def pareto_3d(cands):
    """Non-dominated on (min objective, max usable pages, min 131k ms/step)."""
    return [a for a in cands if not any(dominated(a, b) for b in cands if b is not a)]


def _fmt_table(rows, headers):
    widths = [max(len(str(h)), *(len(str(r.get(h, ""))) for r in rows)) if rows else len(str(h))
              for h in headers]
    out = ["| " + " | ".join(str(h).ljust(w) for h, w in zip(headers, widths)) + " |",
           "| " + " | ".join("-" * w for w in widths) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(h, "")).ljust(w)
                                    for h, w in zip(headers, widths)) + " |")
    return "\n".join(out)


def print_pareto_3d(frontier):
    """Print the 3D Pareto frontier as a markdown table."""
    rows = [dict(name=c.get("name", c.get("kv", "?")),
                 objective=f"{c['objective']:.4f}",
                 pages=c["usable_pages"],
                 ms131k=f"{c.get('speed_131k_ms') if c.get('speed_131k_ms') is not None else speed_estimate(c.get('kv', '')):.2f}")
            for c in frontier]
    print(_fmt_table(rows, ("name", "objective", "pages", "ms131k")))


def load_bench_speeds(path):
    """Map record name and KV spec -> measured 131k ms/step."""
    speeds = {}
    for r in read_records(path):
        ms = r.get("ms_131k", r.get("speed_131k_ms"))
        if ms is None:
            continue
        if r.get("name"):
            speeds[r["name"]] = float(ms)
        if r.get("kv"):
            speeds[r["kv"]] = float(ms)
    return speeds


def neighbors(spec):
    """One-step ladder neighbors of an anchor spec, plus the SWA toggle.

    Each of the 16 full sides moves one rung up/down CANDIDATE_FMTS. Crossing the
    block/KVarN boundary must change the slot's paired side too: the engine
    commits K/V as a pair (both block or both KVarN), so those neighbors are
    slot-level moves rather than invalid mixed pairs.
    """
    d = parse_spec(spec)
    pairs = list(zip(d["kfull"], d["vfull"]))
    tail = int(d["tail"]) if "tail=" in spec.lower() else 0
    target_swa = "q8_0" if d["kswa"] != "q8_0" else "bf16"
    out = []
    for i in range(8):
        for side in range(2):
            cur = pairs[i][side]
            if cur not in CANDIDATE_FMTS:
                continue
            idx = CANDIDATE_FMTS.index(cur)
            for j in (idx - 1, idx + 1):
                if not 0 <= j < len(CANDIDATE_FMTS):
                    continue
                new = list(pairs)
                k, v = new[i]
                nxt = CANDIDATE_FMTS[j]
                if side == 0:
                    k = nxt
                    if (FMT[k][0] >= 12) != (FMT[v][0] >= 12):
                        v = nxt
                else:
                    v = nxt
                    if (FMT[v][0] >= 12) != (FMT[k][0] >= 12):
                        k = nxt
                new[i] = (k, v)
                out.append(make_spec(new, d["kswa"], tail))
    out.append(make_spec(pairs, target_swa, tail))
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def _domain_of(rec):
    tokens = rec.get("tokens", "") or ""
    stem = Path(tokens).stem if tokens else rec.get("domain", "default")
    return stem or "default"


def _recipe_of(rec, domain):
    name = rec.get("name", "?")
    parts = name.split(".")
    if len(parts) > 1 and (parts[-1] in DOMAIN_ALIASES or parts[-1] == domain):
        return ".".join(parts[:-1]), DOMAIN_ALIASES.get(parts[-1], domain)
    return name, domain


def summary_table(records, lam=0.15, min_top1=0.98, max_kl=0.5):
    """Markdown comparison of tail-aware score + guardrail status per domain."""
    best = {}
    for r in records:
        if "kl" not in r:
            continue
        domain = _domain_of(r)
        recipe, domain = _recipe_of(r, domain)
        val = tail_objective(r, lam)
        status = "PASS" if passes_guardrails(r, min_top1, max_kl) else "FAIL"
        cell = f"{val:.4f} ({status})"
        key = (recipe, domain)
        if key not in best or val < best[key][0]:
            best[key] = (val, cell)
    domains = sorted({d for _, d in best})
    recipes = sorted({r for r, _ in best})
    rows = []
    for recipe in recipes:
        row = {"recipe": recipe}
        for domain in domains:
            row[domain] = best.get((recipe, domain), ("", "-"))[1]
        rows.append(row)
    return _fmt_table(rows, ("recipe",) + tuple(domains))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(Path(__file__).parent / "autoquant_results.json"))
    ap.add_argument("--targets", default="")
    ap.add_argument("--objective", choices=["kl", "tail"], default="tail")
    ap.add_argument("--lam", type=float, default=0.15)
    ap.add_argument("--budget-pages", type=int, default=1300)
    ap.add_argument("--bench-records", default="")
    ap.add_argument("--neighbors")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--format", choices=["text", "json"], default="text")
    a = ap.parse_args()

    if a.neighbors:
        ns = neighbors(a.neighbors)
        print(json.dumps(ns) if a.format == "json" else "\n".join(ns))
        return
    if a.summary:
        print(summary_table(read_records(a.records), a.lam))
        return

    axes, uni = load(a.records)
    al = alphas(axes, uni, objective=a.objective, lam=a.lam)
    if not al:
        raise SystemExit(f"no uniform/sensitivity records found in {a.records}")
    print("alpha (uniform / axis_sum):", {f: round(v, 3) for f, v in al.items()})

    order, run = solve(axes, al)
    for spec in filter(None, a.targets.split(",")):
        nm, tgt, swa = spec.split(":")
        r = run(float(tgt), swa)
        if r is None:
            print(f"{nm}: SWA {swa} alone exceeds budget {tgt}")
            continue
        b, ch = r
        pairs = [(ch[2 * i], ch[2 * i + 1]) for i in range(8)]
        spec_str = make_spec(pairs, swa)
        bits = b * 8 / 16384
        print(f"{nm}: budget<={tgt} swa={swa} full={spec_str.split(';')[0][5:]} "
              f"paged_bytes/token={b} bits/elem={bits:.2f} "
              f"usable_pages={usable_pages(spec_str)}")

    fmts = present_formats(axes, a.objective, a.lam)
    block_fmts = [f for f in fmts if f in BLOCK_FMTS]
    speeds = load_bench_speeds(a.bench_records)
    block = dp_candidates(axes, al, a.budget_pages, block_fmts, SWA_FMTS, a.objective, a.lam)
    mixed = dp_candidates(axes, al, a.budget_pages, fmts, SWA_FMTS, a.objective, a.lam)
    for c in block + mixed:
        ms = speeds.get(c["kv"], speeds.get(c["name"]))
        if ms is not None:
            c["speed_131k_ms"] = float(ms)
    bf, mf = pareto_2d(block), pareto_2d(mixed)
    union = pareto_2d(block + mixed)
    print(f"\nblock-32 frontier ({len(bf)}):")
    print(_fmt_table([dict(name=c["kv"], objective=f"{c['objective']:.4f}", pages=c["usable_pages"])
                      for c in bf], ("name", "objective", "pages")))
    print(f"\nmixed (block + KVarN) frontier ({len(mf)}):")
    print(_fmt_table([dict(name=c["kv"], objective=f"{c['objective']:.4f}", pages=c["usable_pages"])
                      for c in mf], ("name", "objective", "pages")))
    print(f"\nmerged Pareto frontier ({len(union)}):")
    print(_fmt_table([dict(name=c["kv"], objective=f"{c['objective']:.4f}", pages=c["usable_pages"])
                      for c in union], ("name", "objective", "pages")))
    print("\n3D Pareto frontier (min objective, max pages, min 131k ms/step):")
    print_pareto_3d(pareto_3d(union))


if __name__ == "__main__":
    main()
