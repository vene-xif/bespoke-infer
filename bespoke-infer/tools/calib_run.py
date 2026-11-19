#!/usr/bin/env python3
"""calib_run.py URL OUT_DIR [CELLS] — the draft-policy calibration's client (docs/plans/draft-policy-calibration.md),
run by tools/depth.sh as CLIENT (it starts and stops the engine). Prompts: CALIB_INPUTS (tools/calib_inputs.py's JSON,
default /mnt/barbara/bespoke/sim/calib/inputs.json); CELLS (e.g. 8k-code,8k-prose; default all) × the first NPROMPT
prompts of each (default all). Sampling as depth_points.py (the owner's: temperature 1.0, top-p 0.95, top-k 20, the two
thinking tags biased by -100); seed per prompt = SEED_BASE + prompt index; DEC_N decoded tokens (default 512).

AB_REQ=N (engine with BESPOKE_AB_ARMS and BESPOKE_NO_REUSE=1): each depth's first prompt is first primed by an unmeasured
prefill (max_tokens 1; the KV cache grows on a depth's first request and keeps that size, and the engine re-snapshots its
expert cache at the next request), then every prompt is decoded once per arm (request field bespoke_ab_arm) with the
same seed, arm order rotated per prompt. One warm-up per arm first. NPROMPT_<depth> (e.g. NPROMPT_256k=4) overrides
NPROMPT per depth.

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


if __name__ == "__main__":
    main()
