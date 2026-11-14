#!/usr/bin/env python3
"""prof_points.py URL SESSION OUT_DIR — the WORKPLAN N.2 profiling points, sent identically to any server whose engine
runs under `nsys launch --session-new=SESSION` (Strata or Bespoke). Each point is one request bracketed by
`nsys start/stop`, written to OUT_DIR/<point>.nsys-rep. Owner's sampling, EOS bias (forced lengths) as W1 / W5.

Points (prompts from the W1 / W5 material, so both engines see identical text):
  pf8k    W1 case 1800000 (~7.7k tokens), max_tokens 1           prefill, cold
  dec8k   the same messages, max_tokens 512                       decode at 8k (prefix cached)
  turn512 + the reply and a ~512-token user turn, max_tokens 1    cached follow-up prefill (W3-like)
  pf32k   W5 code-1 at 32k, max_tokens 1                          prefill, cold, deep
  dec32k  the same, max_tokens 512                                decode at 32k
  pf64k   W5 code-1 at 64k, max_tokens 1                          prefill at depth (resumes the 32k prompt's 16k checkpoint)
A warm-up request (W1's) runs first, unprofiled.
"""
import json, os, subprocess, sys, time, urllib.request

sys.path.insert(0, "/mnt/chonker/bespoke-data/scratch/xolotl/tools")
from turnbench import corpus  # noqa: E402  (the W1 corpus, as bench_ab.py)

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "repetition_penalty": 1.0}
BIAS = {"248044": -100, "248046": -100}


def post(url, msgs, n):
    body = {"model": "m", "messages": msgs, "max_tokens": n, "reasoning_effort": "none", "stream": False,
            "logit_bias": BIAS, **SAMPLING}
    # PROF_SEED: fixed sampling seed, so arms of an A/B generate the same text (exact speculative sampling with a
    # counter-based RNG: the window rule / kernels do not change the tokens) and per-token times compare directly.
    if os.environ.get("PROF_SEED"):
        body["seed"] = int(os.environ["PROF_SEED"])
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.load(r)
    t = out.get("timings", {}) or {}
    return out, {"wall_s": round(time.monotonic() - t0, 3), "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
                 "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"),
                 "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted")}


def main():
    url, sess, out = sys.argv[1], sys.argv[2], sys.argv[3]
    only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
    os.makedirs(out, exist_ok=True)
    text = corpus()
    w1 = [{"role": "user", "content": "Read this code carefully:\n" + text[1800000:1828800]}]
    w5 = json.load(open("/mnt/chonker/projects/backends-ab/w5-prompts-rafid-clean.json"))
    w5c = next(c for c in w5["cases"] if c["name"] == "code-1")["depths"]["32k"]["messages"]
    w5c64 = next(c for c in w5["cases"] if c["name"] == "code-1")["depths"]["64k"]["messages"]
    post(url, [{"role": "user", "content": "Read this code carefully:\n" + text[1700000:1728800]}], 512)
    state = {}

    def turn():
        return w1 + [{"role": "assistant", "content": state["reply"]},
                     {"role": "user", "content": "Now also read this:\n" + text[2400000:2401800]}]
    points = [("pf8k", lambda: w1, 1), ("dec8k", lambda: w1, 512), ("turn512", turn, 1),
              ("pf32k", lambda: w5c, 1), ("dec32k", lambda: w5c, 512), ("pf64k", lambda: w5c64, 1)]
    res = {}
    last = max(i for i, (nm, _, _) in enumerate(points) if not only or nm in only)
    for name, msgs, n in points[:last + 1]:
        # Every point up to the last selected one runs (the earlier ones set up caches / the reply); only the selected
        # ones are captured. Strata's nsys agent survives one start/stop per launch: one point per launch there.
        m = msgs()
        prof = not only or name in only
        prof = prof and not os.environ.get("PROF_NO_NSYS")
        if prof:
            subprocess.run(["nsys", "start", f"--session={sess}", "-o", f"{out}/{name}", "-f", "true"], check=True)
        o, r = post(url, m, n)
        if prof:
            subprocess.run(["nsys", "stop", f"--session={sess}"], check=True)
        if name == "dec8k":
            state["reply"] = o["choices"][0]["message"].get("content") or ""
        res[name] = r
        print(name, json.dumps(r), flush=True)
    json.dump(res, open(f"{out}/points.json", "w"), indent=1)


if __name__ == "__main__":
    main()
