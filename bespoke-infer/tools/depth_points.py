#!/usr/bin/env python3
"""depth_points.py URL OUT_DIR [POINTS] — WORKPLAN S2 depth points against any OpenAI-compatible server (Bespoke or
Strata), prof_points' protocol: owner's sampling (temperature 1.0) and EOS bias, PROF_SEED fixed seed; MODE=greedy for
temperature 0 (S4, identical text on both engines). Inputs: depth_inputs.py's JSON (DEPTH_INPUTS, default
/mnt/barbara/bespoke/sim/depth-inputs.json). For each depth D in POINTS (default 32k,64k,128k,200k): pfD = a cold prefill
(max_tokens 1), then decD = 512 tokens (DEC_N) on the same messages (prefix cached). A short warm-up request runs first.
PROF_SESSION=<nsys session> + PROF_CAPTURE=pfD,decD,...: those points run between `nsys start/stop` into
OUT_DIR/<point>.nsys-rep (engine launched under `nsys launch --session-new=...`; Strata's agent allows one capture per
launch). Writes OUT_DIR/points.json: per point prompt_n / prompt_ms, predicted_n / predicted_ms, drafts / accepted, and its wall
start / end (unix seconds) to match against the nvidia-smi log.
"""
import json, os, subprocess, sys, time, urllib.request

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "repetition_penalty": 1.0}
BIAS = {"248044": -100, "248046": -100}


def post(url, msgs, n):
    samp = dict(SAMPLING)
    if os.environ.get("MODE") == "greedy":
        samp.update(temperature=0.0, top_k=1)
    body = {"model": "m", "messages": msgs, "max_tokens": n, "reasoning_effort": "none", "stream": False,
            "logit_bias": BIAS, **samp}
    if os.environ.get("PROF_SEED"):
        body["seed"] = int(os.environ["PROF_SEED"])
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        out = json.load(r)
    t = out.get("timings", {}) or {}
    return out, {"start": round(t0, 2), "end": round(time.time(), 2), "prompt_n": t.get("prompt_n"),
                 "prompt_ms": t.get("prompt_ms"), "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"),
                 "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted")}


def main():
    url, out = sys.argv[1], sys.argv[2]
    depths = (sys.argv[3] if len(sys.argv) > 3 else "32k,64k,128k,200k").split(",")
    os.makedirs(out, exist_ok=True)
    inputs = json.load(open(os.environ.get("DEPTH_INPUTS", "/mnt/barbara/bespoke/sim/depth-inputs.json")))
    post(url, [{"role": "user", "content": "Say hello in five words."}], 16)
    res = {}
    for d in depths:
        for name, n in ((f"pf{d}", 1), (f"dec{d}", int(os.environ.get("DEC_N", "512")))):
            if os.environ.get("SKIP_PF") and n == 1:   # SKIP_PF=1: decD cold (its own prefill, no cached prefix)
                continue
            sess, cap = os.environ.get("PROF_SESSION"), os.environ.get("PROF_CAPTURE", "").split(",")
            prof = bool(sess) and name in cap
            if prof:
                subprocess.run(["nsys", "start", f"--session={sess}", "-o", f"{out}/{name}", "-f", "true"], check=True)
            try:
                o, r = post(url, inputs[d], n)
                if n > 1:
                    txt = o["choices"][0]["message"].get("content") or ""
                    r["text_head"] = txt[:200]
                    open(f"{out}/{name}.txt", "w").write(txt)
            except Exception as e:  # an OOM / crash at depth is a result (C1), not a reason to lose the others
                r = {"error": repr(e)[:500]}
            if prof:
                subprocess.run(["nsys", "stop", f"--session={sess}"], check=True)
            res[name] = r
            print(name, json.dumps(r), flush=True)
            json.dump(res, open(f"{out}/points.json", "w"), indent=1)


if __name__ == "__main__":
    main()
