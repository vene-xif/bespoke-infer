#!/usr/bin/env python3
"""calib_run.py URL OUT_DIR [CELLS] — the draft-policy calibration's client (bespoke-infer/cores/vene-flashnext-cuda/plans/draft-policy-calibration.md),
run by tools/depth.sh as CLIENT (it starts and stops the engine). Prompts: CALIB_INPUTS (tools/calib_inputs.py's JSON,
default /mnt/barbara/bespoke/sim/calib/inputs.json); CELLS (e.g. 8k-code,8k-prose; default all) × the first NPROMPT
prompts of each (default all). Sampling as depth_points.py (the owner's: temperature 1.0, top-p 0.95, top-k 20, the two
thinking tags biased by -100); seed per prompt = SEED_BASE + prompt index; DEC_N decoded tokens (default 512).

AB_REQ=N (engine with BESPOKE_AB_ARMS and BESPOKE_NO_REUSE=1): each depth's first prompt is first primed by an unmeasured
prefill (max_tokens 1; the KV cache grows on a depth's first request and keeps that size, and the engine re-snapshots its
expert cache at the next request), then every prompt is decoded once per arm (request field bespoke_ab_arm) with the
same seed, arm order rotated per prompt. One warm-up per arm first. NPROMPT_<depth> (e.g. NPROMPT_256k=4) overrides
NPROMPT per depth.

RACE=1 (with AB_REQ; plan §5, F-race): blocks = prompts, round-robin over the cells (every depth and content early and
late); priming prefills depth by depth up to the deepest prompt first (the KV cache only grows: its layout then holds
for the run);
after each block from RACE_MIN (default 4) blocks on, a Friedman test over the live arms' per-block ms/token, and at
p < 0.05 every arm whose mean rank trails the best by more than the Nemenyi critical difference is dropped (arm 0, the
default, stays as the reference). Decisions: OUT_DIR/race.jsonl.

Output: OUT_DIR/runs.jsonl, one line per request: cell, index, arm, seed, engine timings (prompt / predicted n and ms,
drafts, accepted), wall start / end, md5 of the text.
"""
import hashlib, json, os, sys, time, urllib.request

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "repetition_penalty": 1.0}
BIAS = {"248044": -100, "248046": -100}


def post(url, msgs, n, seed, arm=None):
    body = {"model": "m", "messages": msgs, "max_tokens": n, "reasoning_effort": "none", "stream": False,
            "logit_bias": BIAS, "seed": seed, **SAMPLING}
    if arm is not None:
        body["bespoke_ab_arm"] = arm
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        out = json.load(r)
    t = out.get("timings", {}) or {}
    txt = out["choices"][0]["message"].get("content") or ""
    return {"start": round(t0, 2), "end": round(time.time(), 2), "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
            "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"), "draft_n": t.get("draft_n"),
            "draft_n_accepted": t.get("draft_n_accepted"), "md5": hashlib.md5(txt.encode()).hexdigest()}


def main():
    url, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    cells = json.load(open(os.environ.get("CALIB_INPUTS", "/mnt/barbara/bespoke/sim/calib/inputs.json")))["cells"]
    names = (sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else os.environ.get("CELLS", "")).split(",")
    names = [c for c in names if c] or list(cells)
    nprompt = int(os.environ.get("NPROMPT", "0"))
    dec_n, base, nab = int(os.environ.get("DEC_N", "512")), int(os.environ.get("SEED_BASE", "100")), int(os.environ.get("AB_REQ", "0"))
    hello = [{"role": "user", "content": "Write a short paragraph about rivers."}]
    for a in (range(nab) if nab else [None]):
        post(url, hello, 128, 1, a)
    f = open(f"{out}/runs.jsonl", "a")
    if os.environ.get("RACE") == "1" and nab:
        return race(url, out, cells, names, nprompt, dec_n, base, nab, f)
    primed = None
    for ci, name in enumerate(names):
        depth = name.split("-")[0]
        k_n = int(os.environ.get(f"NPROMPT_{depth}", nprompt))
        for i, msgs in enumerate(cells[name][:k_n or None]):
            seed = base + i
            plan = [None]
            if nab:
                if primed != depth:
                    post(url, msgs, 1, seed)   # prime
                    primed = depth
                plan = [(k + i + ci) % nab for k in range(nab)]
            for arm in plan:
                try:
                    r = post(url, msgs, dec_n, seed, arm)
                except Exception as e:  # an OOM at depth is a result, not a reason to lose the rest
                    r = {"error": repr(e)[:300]}
                r.update(cell=name, index=i, arm=arm, seed=seed)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(json.dumps(r), flush=True)


# Nemenyi q_alpha at 0.05 for k = 2..10 arms (Demsar 2006, table 5a)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def race(url, out, cells, names, nprompt, dec_n, base, nab, f):
    from scipy.stats import friedmanchisquare, rankdata
    blocks = []
    for i in range(max(len(cells[n]) for n in names)):
        for name in names:
            depth = name.split("-")[0]
            k_n = int(os.environ.get(f"NPROMPT_{depth}", nprompt)) or len(cells[name])
            if i < min(k_n, len(cells[name])):
                blocks.append((name, i))
    # prime: the KV cache grown depth by depth to its largest size for the whole run (one jump from a short context to
    # 256k ran out of VRAM mid-prefill: an elastic pool granted after the KV growth, then a prefill pass's buffer)
    for name in sorted({n for n in names}, key=lambda n: len(cells[n][0][0]["content"])):
        post(url, cells[name][0], 1, base)
    live, table, rmin = list(range(nab)), [], int(os.environ.get("RACE_MIN", "4"))
    rf = open(f"{out}/race.jsonl", "a")
    for bi, (name, i) in enumerate(blocks):
        seed, row = base + i, {}
        for k in range(len(live)):
            arm = live[(k + bi) % len(live)]
            try:
                r = post(url, cells[name][i], dec_n, seed, arm)
                row[arm] = r["predicted_ms"] / r["predicted_n"]
            except Exception as e:
                r = {"error": repr(e)[:300]}
            r.update(cell=name, index=i, arm=arm, seed=seed, block=bi)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(json.dumps(r), flush=True)
        table.append(row)
        full = [t for t in table if all(a in t for a in live)]
        if len(live) > 1 and len(full) >= rmin:
            m = [[t[a] for t in full] for a in live]
            p = friedmanchisquare(*m).pvalue if len(live) > 2 else None
            ranks = [rankdata([t[a] for a in live]) for t in full]
            mr = {a: sum(r[j] for r in ranks) / len(full) for j, a in enumerate(live)}
            k = len(live)
            cd = Q05.get(k, 3.2) * (k * (k + 1) / (6 * len(full))) ** 0.5
            best = min(mr.values())
            drop = []
            if k == 2:
                from scipy.stats import wilcoxon
                p = wilcoxon(m[0], m[1]).pvalue
                if p < 0.05:
                    drop = [a for a in live if a != 0 and mr[a] > mr[0]]
            elif p is not None and p < 0.05:
                drop = [a for a in live if a != 0 and mr[a] - best > cd]
            rec = {"block": bi, "cell": name, "blocks": len(full), "live": live, "mean_rank": mr, "p": p, "cd": cd, "drop": drop}
            rf.write(json.dumps(rec) + "\n")
            rf.flush()
            print("[race]", json.dumps(rec), flush=True)
            live = [a for a in live if a not in drop]


if __name__ == "__main__":
    main()
