#!/usr/bin/env python3
"""Multi-conversation prompt cache check (WORKPLAN 1.2): two long conversations alternate turns; each turn reports
prompt tokens, reused (cached) tokens, prefill ms and the first generated text. Run once with the cache on and once
off (BESPOKE_PCACHE_RAM_MB=0 on the server) to compare prefill times and greedy outputs.

Usage: pcache_test.py BASE_URL CORPUS_TXT [CHARS_PER_CONV]
"""
import json
import sys
import urllib.request

base = sys.argv[1].rstrip("/")
text = open(sys.argv[2], encoding="utf-8", errors="ignore").read()
n = int(sys.argv[3]) if len(sys.argv) > 3 else 24000


def chat(messages):
    body = {"model": "x", "messages": messages, "max_tokens": 48, "temperature": 0, "reasoning_effort": "none"}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


convs = {
    "A": [{"role": "system", "content": "Reference document:\n" + text[:n]}],
    "B": [{"role": "system", "content": "Reference document:\n" + text[n:2 * n]}],
}
questions = ["Summarize the document in one sentence.", "Name one detail from it.", "What is a good title for it?"]
for q in questions:
    for name in ["A", "B"]:
        convs[name].append({"role": "user", "content": q})
        r = chat(convs[name])
        msg = r["choices"][0]["message"]
        convs[name].append({"role": "assistant", "content": msg.get("content") or ""})
        t = r.get("timings") or {}
        u = r.get("usage") or {}
        print(json.dumps({"conv": name, "q": q[:20], "prompt": u.get("prompt_tokens"),
                          "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                          "prompt_ms": round(t.get("prompt_ms", 0)), "out": (msg.get("content") or "")[:80]}))
