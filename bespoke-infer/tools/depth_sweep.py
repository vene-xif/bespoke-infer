#!/usr/bin/env python3
"""Depth sweep (WORKPLAN 2.1): prefill and decode speed at increasing prompt depth, run identically against any
OpenAI-compatible server (Bespoke, Strata). Standing benchmark; results are JSON lines.

  prepare  build a manifest from the owner's W5 prompt material (backends-ab/w5-prompts-rafid-clean.json):
           single prompts cut to exact token depths (default 8k/16k/32k/64k, chat template not counted), and
           "append" cases: a base conversation of depth D plus one new user turn of A tokens.
  run      send the manifest to a server. Single cases are sent cold (a distinct prefix each, so no cache helps);
           append cases send the base first (warming that conversation's cache), then base + turn, and report the
           turn's own prefill speed (the prompt tokens the server didn't reuse, over its prompt time).

Usage:
  depth_sweep.py prepare --w5 W5.json --tokenizer tokenizer.json --out manifest.json [--depths 8192,16384,32768,65536]
  depth_sweep.py run --url http://host:port --manifest manifest.json --out results.jsonl [--max-tokens 256]
"""
import argparse
import json
import time
import urllib.request

EOS_BIAS = {"248044": -100, "248046": -100}
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "repetition_penalty": 1.0}


def prepare(a):
    import tokenizers
    tk = tokenizers.Tokenizer.from_file(a.tokenizer)
    w5 = json.load(open(a.w5))
    depths = [int(x) for x in a.depths.split(",")]
    cases = []
    # Each depth takes its prompts from different source documents, so no prompt is a prefix of another (a server's
    # prefix cache can't help a deeper case).
    srcs = [tk.encode(c["depths"]["64k"]["messages"][-1]["content"], add_special_tokens=False).ids for c in w5["cases"]]
    names = [c["name"] for c in w5["cases"]]
    for j in range(a.per_depth):
        for di, d in enumerate(depths):
            k = (j * len(depths) + di) % len(srcs)
            if d > len(srcs[k]):
                continue
            # Odd passes cut from the end of the document, so a reused document never yields a shared prefix.
            text = tk.decode(srcs[k][:d] if j % 2 == 0 else srcs[k][-d:])
            cases.append({"name": f"{names[k]}@{d}", "kind": "single", "depth": d,
                          "messages": [{"role": "user", "content": text + "\n\nSummarize the material above."}]})
    # Append cases: base conversation of depth D (from the first W5 case), one new user turn of A tokens.
    src = w5["cases"][0]["depths"]["64k"]["messages"][-1]["content"]
    ids = tk.encode(src, add_special_tokens=False).ids
    tail = tk.encode(w5["cases"][1]["depths"]["64k"]["messages"][-1]["content"], add_special_tokens=False).ids
    for base in [int(x) for x in a.append_bases.split(",")]:
        for add in [int(x) for x in a.append_sizes.split(",")]:
            msgs = [{"role": "user", "content": tk.decode(ids[:base])},
                    {"role": "assistant", "content": "Understood. I have read the material."},
                    {"role": "user", "content": tk.decode(tail[:add]) + "\n\nHow does this relate to the earlier material?"}]
            cases.append({"name": f"append{add}@{base}", "kind": "append", "depth": base, "append": add, "messages": msgs})
    json.dump({"depths": depths, "cases": cases}, open(a.out, "w"))
    print(f"{len(cases)} cases -> {a.out}")


def chat(url, messages, max_tokens):
    body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "stream": False, "logit_bias": EOS_BIAS,
            "chat_template_kwargs": {"enable_thinking": False}, **SAMPLING}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        res = json.loads(r.read())
    t = res.get("timings") or {}
    u = res.get("usage") or {}
    return {"prompt_tokens": u.get("prompt_tokens"), "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
            "cache_n": t.get("cache_n"), "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"),
            "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"), "wall_s": round(time.time() - t0, 2)}


def rate(n, ms):
    return round(n / (ms / 1000), 1) if n and ms else None


def run(a):
    m = json.load(open(a.manifest))
    out = open(a.out, "a")
    for c in m["cases"]:
        if a.only and not any(s in c["name"] for s in a.only.split(",")):
            continue
        rec = {"case": c["name"], "kind": c["kind"], "depth": c["depth"], "url": a.url, "time": time.time()}
        if c["kind"] == "append":
            # The conversation so far, as an agent loop would have sent it: the base turn alone (its reply is then
            # replaced by the fixed assistant message in the measured request, as clients re-send history).
            chat(a.url, c["messages"][:1], 8)
        r = chat(a.url, c["messages"], a.max_tokens)
        rec.update(r)
        rec["prefill_tok_s"] = rate(r["prompt_n"], r["prompt_ms"])
        rec["decode_tok_s"] = rate(r["predicted_n"], r["predicted_ms"])
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps({k: rec[k] for k in ("case", "prompt_tokens", "prompt_n", "cache_n", "prefill_tok_s", "decode_tok_s")}))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("prepare")
p.add_argument("--w5", required=True)
p.add_argument("--tokenizer", required=True)
p.add_argument("--out", required=True)
p.add_argument("--depths", default="8192,16384,32768,61440")
p.add_argument("--per-depth", type=int, default=3)
p.add_argument("--append-bases", default="8192,32768")
p.add_argument("--append-sizes", default="512,2048")
r = sub.add_parser("run")
r.add_argument("--url", required=True)
r.add_argument("--manifest", required=True)
r.add_argument("--out", required=True)
r.add_argument("--max-tokens", type=int, default=256)
r.add_argument("--only", default="")
a = ap.parse_args()
prepare(a) if a.cmd == "prepare" else run(a)
