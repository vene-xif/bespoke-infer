#!/usr/bin/env python3
"""parity_summary.py DIR [DIR ...] — the W1–W5 rows (STRATA-BASELINE definitions) from parity_bench.sh outputs, one
column per run, plus the ratio of the last column to the first (e.g. Strata first, Bespoke last). WORKPLAN N.1.
Aggregate = total tokens / total time over the cases; median = median of per-case rates."""
import json, os, statistics, sys


def jl(p):
    return [json.loads(l) for l in open(p) if l.startswith("{")] if os.path.exists(p) else []


def jf(p):
    return json.load(open(p)) if os.path.exists(p) else []


def agg_dec(rows, tok="tokens", ms="predicted_ms"):
    t = sum(r[tok] for r in rows); m = sum(r[ms] for r in rows)
    return 1e3 * t / m if m else float("nan")


def agg_pf(rows):
    t = sum(r["prompt_tokens"] for r in rows); s = sum(r["prompt_tokens"] / r["prompt_tok_s"] for r in rows if r["prompt_tok_s"])
    return t / s if s else float("nan")


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def rows_of(d):
    R = {}
    w1 = [r for f in ("w1-p1.jsonl", "w1-p2.jsonl") for r in jl(f"{d}/{f}") if r.get("case") != "warmup"]
    R["W1 decode (agg)"] = agg_dec(w1); R["W1 prefill (agg)"] = agg_pf(w1)
    R["W1 draft accept"] = sum(r["draft_n_accepted"] for r in w1) / max(1, sum(r["draft_n"] for r in w1))
    w2 = [r for f in ("w2-p1.jsonl", "w2-p2.jsonl") for r in jl(f"{d}/{f}") if r.get("case") != "warmup"]
    R["W2 decode (median)"] = med([r["decode_tok_s"] for r in w2]); R["W2 prefill (agg)"] = agg_pf(w2)
    for b in ("4k", "8k"):
        t = jf(f"{d}/w3-base{b}.json")
        if t:
            R[f"W3 {b} turn-0 prefill"] = t[0]["new_tok_s"]
            for x in t[1:]:
                R[f"W3 {b} +{x['delta_req']} turn (new tok/s)"] = x["new_tok_s"]
    w4 = [r for r in jf(f"{d}/w4.json")]
    R["W4 decode (median)"] = med([r["decode_tok_s"] for r in w4]); R["W4 prefill (median)"] = med([r["prompt_tok_s"] for r in w4])
    # Prompt time per request (lower is better): the rate misleads when the engines reuse different prefixes.
    for ps in (1, 2):
        R[f"W4 p{ps} prompt ms (median, lower=better)"] = med([1e3 * r["prompt_tokens"] / r["prompt_tok_s"] for r in w4
                                                              if r.get("pass") == ps and r.get("prompt_tok_s")])
    for dp in ("32k", "64k"):
        w5 = [r for r in jf(f"{d}/w5-{dp}.json") if not r.get("warmup")]
        if w5:
            R[f"W5 {dp} prefill (agg)"] = agg_pf(w5)
            R[f"W5 {dp} decode (agg)"] = agg_dec(w5, "generated_tokens", "decode_ms")
    groups = {}
    for r in jl(f"{d}/depth.jsonl"):
        groups.setdefault((r["kind"], r["depth"]), []).append(r)
    for (kind, dp), rs in sorted(groups.items()):
        # Aggregate over the tokens actually read (cached prefixes excluded, as Strata reports): a per-case mean
        # breaks once a case resumes a cached prefix (a few tokens read over an import's time).
        R[f"Depth {kind} {dp // 1024}k prefill (agg read)"] = sum(r["prompt_n"] for r in rs) / max(1e-9, sum(r["prompt_ms"] for r in rs) / 1e3)
        R[f"Depth {kind} {dp // 1024}k prompt ms (sum, lower=better)"] = sum(r["prompt_ms"] for r in rs)
        R[f"Depth {kind} {dp // 1024}k decode"] = statistics.mean(r["decode_tok_s"] for r in rs)
    return R


def main():
    cols = [(os.path.basename(os.path.normpath(d)), rows_of(d)) for d in sys.argv[1:]]
    keys = list(dict.fromkeys(k for _, r in cols for k in r))
    print(f"{'row':34s}" + "".join(f"{n[:14]:>15s}" for n, _ in cols) + ("   last/first" if len(cols) > 1 else ""))
    for k in keys:
        v = [r.get(k, float("nan")) for _, r in cols]
        line = f"{k:34s}" + "".join(f"{x:15.2f}" if k.endswith("accept") else f"{x:15.1f}" for x in v)
        if len(v) > 1 and v[0] == v[0] and v[0]:
            line += f"   {v[-1] / v[0]:8.2f}"
        print(line)


if __name__ == "__main__":
    main()
