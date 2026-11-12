#!/usr/bin/env python3
"""Phase V protocol (WORKPLAN): greedy gpu-spec-eval A/B of decode settings, one case per process, arms interleaved.

Each arm is NAME=ENV (space-separated KEY=VALUE pairs, may be empty; MODEL=DIR picks another model for that arm; K=n / PMIN=p set gpu-spec-eval's --k / --pmin, default 3 / 0.5). For every repetition, every case, every arm:
one `vene-flashnext-cuda gpu-spec-eval` process; the log is kept under OUT/. Reports per arm and case: plain ms per
token, verify / drafting / total ms per round, tokens per round, cache hit rate, and whether the speculative output
matched plain decoding; then per-arm means over cases.

usage: verify_ab.py OUT ARM [ARM ...] [--cases a,b] [--prompt 1024] [--n 512] [--reps 2] [--extra-env "K=V ..."]
example: verify_ab.py /mnt/barbara/bespoke/sim/v1 base= dma="BESPOKE_STAGE_DMA=1"
"""
import argparse
import os
import re
import statistics
import subprocess
import sys

REPO = "/mnt/chonker/projects/bespoke"
MODEL = "/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8"
NGRAM = "/mnt/barbara/bespoke/models/flash-next-ngram-bf16"
INPUTS = "/mnt/chonker/bespoke-data/refs/flash-next/corpus/all-cases.json"
CASES = "sql_code_1025,wiki2_r3,wiki2_r5,wiki2_r7,wiki2_r9"


def parse(path):
    s = open(path, errors="replace").read()
    r = {}
    m = re.search(r"plain ([\d.]+) t/s, speculative ([\d.]+) t/s .*?; (\d+) rounds, (\d+) drafts, (\d+) accepted .*?identical prefix (\d+)/(\d+)", s)
    if not m:
        err = re.search(r"^Error: .*$", s, re.M)
        return {"error": err.group(0)[:120] if err else "no result"}
    plain, spec, rounds, drafts, acc, ident, n = (float(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4)),
                                                  int(m.group(5)), int(m.group(6)), int(m.group(7)))
    r.update(plain_ms=1e3 / plain, spec_tps=spec, rounds=rounds, drafts=drafts, accepted=acc, identical=ident == n,
             tok_per_round=n / rounds)
    m = re.search(r"per round: verify ([\d.]+) ms, rollback \+ MTP fill ([\d.]+) ms, drafting ([\d.]+) ms.*?total ([\d.]+) ms", s)
    if m:
        r.update(verify=float(m.group(1)), drafting=float(m.group(3)), total=float(m.group(4)))
    m = re.search(r"plain decode cache hit rate ([\d.]+)", s)
    if m:
        r["hit"] = float(m.group(1))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--prompt", type=int, default=1024)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--extra-env", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    arms = []
    for spec in a.arms:
        name, _, env = spec.partition("=")
        arms.append((name, dict(kv.split("=", 1) for kv in env.split() if kv)))
    extra = dict(kv.split("=", 1) for kv in a.extra_env.split() if kv)
    cases = a.cases.split(",")
    res = {}
    for rep in range(a.reps):
        for c in cases:
            for name, env in arms:
                log = f"{a.out}/{name}-{c}-r{rep}.log"
                e = dict(os.environ, BESPOKE_MTP="1", **extra, **env)
                model = e.pop("MODEL", MODEL)
                kp = [x for key, flag in (("K", "--k"), ("PMIN", "--pmin")) if key in e for x in (flag, e.pop(key))]
                cmd = [f"{REPO}/target/release/vene-flashnext-cuda", "gpu-spec-eval", "--model", model, "--ngram", NGRAM,
                       "--inputs", INPUTS, "--case", c, "--prompt", str(a.prompt), "--n", str(a.n)] + kp
                with open(log, "w") as f:
                    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=e, cwd=REPO)
                r = parse(log)
                res.setdefault((name, c), []).append(r)
                print(f"rep {rep} {c:14s} {name:10s} " + (r["error"] if "error" in r else
                      f"verify {r.get('verify', 0):5.1f} draft {r.get('drafting', 0):4.1f} total {r.get('total', 0):5.1f} ms/round, "
                      f"{r['tok_per_round']:.2f} tok/round, plain {r['plain_ms']:5.2f} ms/tok, hit {r.get('hit', 0):.1f} %, "
                      f"identical {r['identical']}"), flush=True)
    print("\nmeans over repetitions:")
    keys = ["verify", "drafting", "total", "tok_per_round", "plain_ms", "hit"]
    for name, _ in arms:
        rows = []
        for c in cases:
            ok = [r for r in res[(name, c)] if "error" not in r]
            if not ok:
                print(f"  {name:10s} {c:14s} FAILED: {res[(name, c)][0].get('error')}")
                continue
            m = {k: statistics.mean(r.get(k, float('nan')) for r in ok) for k in keys}
            rows.append(m)
            print(f"  {name:10s} {c:14s} verify {m['verify']:5.1f} draft {m['drafting']:4.1f} total {m['total']:5.1f} ms, "
                  f"{m['tok_per_round']:.2f} tok/round → {m['total'] / m['tok_per_round']:5.2f} ms/tok; plain {m['plain_ms']:5.2f}; hit {m['hit']:.1f}")
        if rows:
            mm = {k: statistics.mean(r[k] for r in rows) for k in keys}
            print(f"  {name:10s} {'ALL':14s} verify {mm['verify']:5.1f} draft {mm['drafting']:4.1f} total {mm['total']:5.1f} ms, "
                  f"{mm['tok_per_round']:.2f} tok/round → {statistics.mean(r['total'] / r['tok_per_round'] for r in rows):5.2f} ms/tok; "
                  f"plain {mm['plain_ms']:5.2f}")


if __name__ == "__main__":
    sys.exit(main())
