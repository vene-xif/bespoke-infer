#!/usr/bin/env python3
"""Request-compatibility matrix against a running `bespoke serve` (docs/MVP.md gap list).

Usage: serve_matrix.py [BASE_URL]   (default http://localhost:8095)

Each check prints PASS/FAIL with a short reason; exit code 1 if any check fails. Requests are short
(few tokens) so the whole matrix takes well under a minute on a warm server.
"""
import json
import sys
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8095").rstrip("/")
FAILS = []


def call(method, path, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def check(name, ok, why=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  ({why})"))
    if not ok:
        FAILS.append(name)


def chat(extra, messages=None, max_tokens=8):
    body = {"model": "x", "messages": messages or [{"role": "user", "content": "Say hi."}], "max_tokens": max_tokens,
            "temperature": 0}
    body.update(extra)
    return call("POST", "/v1/chat/completions", body)


def stream_chat(extra, messages=None, max_tokens=8):
    body = {"model": "x", "messages": messages or [{"role": "user", "content": "Say hi."}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    body.update(extra)
    code, text = call("POST", "/v1/chat/completions", body)
    chunks = [json.loads(l[6:]) for l in text.splitlines() if l.startswith("data: ") and l[6:] != "[DONE]"]
    return code, chunks, text


code, text = call("GET", "/health")
check("/health", code == 200 and json.loads(text).get("status") == "ok", text[:200])

code, text = call("GET", "/v1/models")
m = json.loads(text)["data"][0] if code == 200 else {}
n_ctx = m.get("meta", {}).get("n_ctx")
check("/v1/models context length", code == 200 and isinstance(n_ctx, int) and m.get("context_length") == n_ctx, text[:200])

code, text = chat({}, [{"role": "developer", "content": "Answer in one word."}, {"role": "user", "content": "Colour of the sky?"}])
check("developer role accepted", code == 200, text[:200])

code, text = chat({}, [{"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                                   {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}])
check("image part -> 400 text-only", code == 400 and "text-only" in text, f"{code} {text[:200]}")

code, text = chat({}, [{"role": "user", "content": [{"type": "text", "text": "Say hi."}]}])
check("text content parts accepted", code == 200, text[:200])

for label, extra in [("chat_template_kwargs effort high (Strata agent)", {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"}}),
                     ("top-level reasoning_effort max", {"reasoning_effort": "max"}),
                     ("reasoning_effort none", {"reasoning_effort": "none"}),
                     ("top-level enable_thinking false (qwen)", {"enable_thinking": False}),
                     ("reasoning.effort low (openrouter)", {"reasoning": {"effort": "low"}}),
                     ("unknown effort word", {"reasoning_effort": "turbo"})]:
    code, text = chat(extra)
    check(label, code == 200, f"{code} {text[:200]}")

code, text = chat({"reasoning_effort": "none"}, max_tokens=16)
msg = json.loads(text)["choices"][0]["message"] if code == 200 else {}
check("thinking off -> no reasoning_content", code == 200 and not msg.get("reasoning_content"), text[:300])

if isinstance(n_ctx, int):
    big = "word " * (n_ctx + 100)
    code, text = chat({}, [{"role": "user", "content": big}])
    check("context overflow -> 400 Pi-recognisable", code == 400 and "exceeds model's maximum context length" in text
          and "context_length_exceeded" in text, f"{code} {text[:200]}")

code, text = chat({"repeat_penalty": 1.1, "seed": -1, "top_k": 40, "top_p": 0.95, "temperature": 0.6})
check("Strata chat sampling fields (repeat_penalty, seed -1)", code == 200, text[:200])

# Cached tokens: the same conversation twice; the second reuses the prefix.
conv = [{"role": "system", "content": "You are terse. " * 50}, {"role": "user", "content": "Count to three."}]
chat({}, conv)
code, text = chat({}, conv)
u = json.loads(text).get("usage", {}) if code == 200 else {}
cached = u.get("prompt_tokens_details", {}).get("cached_tokens")
check("usage.prompt_tokens_details.cached_tokens on reuse", code == 200 and isinstance(cached, int) and cached > 0, json.dumps(u))

code, chunks, raw = stream_chat({})
last = chunks[-1] if chunks else {}
check("stream: usage chunk with cached_tokens and timings", code == 200 and "usage" in last
      and "prompt_tokens_details" in last["usage"] and "predicted_per_second" in (last.get("timings") or {}), raw[-400:])

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
