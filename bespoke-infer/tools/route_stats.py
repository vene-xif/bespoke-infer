#!/usr/bin/env python3
"""Routing-trace statistics (WORKPLAN 2.2 / 3.1): reads a BESPOKE_ROUTE_TRACE file and reports expert hotness for
the main model's decode rows, the MTP drafter's drafts, and prefill passes.

Record format (cuda `Engine::trace`): u8 kind, u8 tag, u16 n, then n u16 (kinds 0, 1) or u32 (kind 2) entries.
  kind 0: one decoded/verified row, entries = layer-major top-k experts of every main layer (tag = layers)
  kind 1: one draft, entries = the MTP layer's top-k (tag = its layer index)
  kind 2: one prefill pass of one layer, entries = per-expert row counts (tag = layer)

Usage: route_stats.py TRACE [--experts 512] [--topk 10] [--json OUT]
"""
import argparse
import json
import struct
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("--experts", type=int, default=512)
ap.add_argument("--topk", type=int, default=10)
ap.add_argument("--json")
a = ap.parse_args()
data = open(a.trace, "rb").read()
o = 0
main_rows = []          # list of tuples (layer-major experts)
drafts = []
prefill = {}            # layer -> Counter
while o + 4 <= len(data):
    kind, tag, n = data[o], data[o + 1], struct.unpack_from("<H", data, o + 2)[0]
    o += 4
    if kind == 2:
        vals = struct.unpack_from(f"<{n}I", data, o)
        o += 4 * n
        c = prefill.setdefault(tag, Counter())
        for e, v in enumerate(vals):
            if v:
                c[e] += v
    else:
        vals = struct.unpack_from(f"<{n}H", data, o)
        o += 2 * n
        (main_rows if kind == 0 else drafts).append(vals)

k = a.topk
out = {"main_rows": len(main_rows), "drafts": len(drafts), "prefill_layers": len(prefill)}


def coverage(counter, total, fracs=(0.5, 0.8, 0.9, 0.95, 0.99)):
    """Experts needed (most used first) to cover each fraction of uses."""
    vals = sorted(counter.values(), reverse=True)
    res, acc, i = {}, 0, 0
    for f in fracs:
        while i < len(vals) and acc < f * total:
            acc += vals[i]
            i += 1
        res[f] = i
    return res


if main_rows:
    nl = len(main_rows[0]) // k
    per_layer = [Counter() for _ in range(nl)]
    for r in main_rows:
        for l in range(nl):
            for e in r[l * k:(l + 1) * k]:
                per_layer[l][e] += 1
    total = len(main_rows) * k
    covs = [coverage(per_layer[l], total) for l in range(nl)]
    used = [len(per_layer[l]) for l in range(nl)]
    out["main"] = {
        "layers": nl,
        "experts_ever_used_per_layer_mean": sum(used) / nl,
        "coverage_mean": {str(f): sum(c[f] for c in covs) / nl for f in covs[0]},
        "coverage_per_layer_90": [c[0.9] for c in covs],
    }
    # Global hot set: (layer, expert) pairs by use; how much of all uses the top N pairs cover.
    pairs = Counter()
    for l in range(nl):
        for e, v in per_layer[l].items():
            pairs[(l, e)] = v
    vals = sorted(pairs.values(), reverse=True)
    cum, marks = 0, {}
    for n_slots in (2048, 4096, 6000, 7200, 8192, 12288):
        marks[n_slots] = sum(vals[:n_slots]) / (total * nl)
    out["main"]["static_top_n_hit_rate"] = marks
    # Session drift: overlap between the hot sets of the first and second half of the trace.
    half = len(main_rows) // 2
    if half > 100:
        def top(rows, n=7200):
            c = Counter()
            for r in rows:
                for l in range(nl):
                    for e in r[l * k:(l + 1) * k]:
                        c[(l, e)] += 1
            return set(p for p, _ in c.most_common(n))
        t1, t2 = top(main_rows[:half]), top(main_rows[half:])
        out["main"]["hot7200_overlap_first_vs_second_half"] = len(t1 & t2) / max(1, len(t1))
if drafts:
    c = Counter(e for d in drafts for e in d)
    total = len(drafts) * k
    out["drafter"] = {"experts_ever_used": len(c), "coverage": {str(f): v for f, v in coverage(c, total).items()},
                      "top10_share": sum(v for _, v in c.most_common(10)) / total}
if prefill:
    covs = []
    for l, c in prefill.items():
        covs.append(coverage(c, sum(c.values()))[0.9])
    out["prefill"] = {"coverage90_mean": sum(covs) / len(covs),
                      "experts_used_mean": sum(len(c) for c in prefill.values()) / len(prefill)}
print(json.dumps(out, indent=1))
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
