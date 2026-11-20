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

# Constrained decoding (WORKPLAN 1.3).
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}},
                         "required": ["path"]}}},
         {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                          "unit": {"type": "string", "enum": ["c", "f"]}},
                         "required": ["city", "unit"]}}}]
ask = [{"role": "user", "content": "Tell me a joke about cats."}]
for think in (False, True):
    eff = {} if think else {"reasoning_effort": "none"}
    code, text = chat({"tools": TOOLS, "tool_choice": "required", **eff}, ask, max_tokens=400 if think else 120)
    msg = json.loads(text)["choices"][0]["message"] if code == 200 else {}
    calls = msg.get("tool_calls") or []
    check(f"tool_choice required forces a call (thinking={think})", code == 200 and len(calls) >= 1, text[:300])
    code, text = chat({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, **eff}, ask,
                      max_tokens=400 if think else 120)
    msg = json.loads(text)["choices"][0]["message"] if code == 200 else {}
    calls = msg.get("tool_calls") or []
    ok = code == 200 and len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
    args = json.loads(calls[0]["function"]["arguments"]) if ok else {}
    check(f"named tool_choice → that function, enum respected (thinking={think})",
          ok and args.get("unit") in ("c", "f") and "city" in args, text[:300])
hist = [{"role": "user", "content": "Read README.md"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
         "function": {"name": "read_file", "arguments": "{\"path\": \"README.md\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "# Demo\nA demo project."}]
code, text = chat({"tools": TOOLS, "reasoning_effort": "none"}, hist, max_tokens=40)
check("tool-call history with string arguments (OpenAI format)", code == 200, f"{code} {text[:200]}")
code, text = chat({"tools": TOOLS, "tool_choice": "none", "reasoning_effort": "none"},
                  [{"role": "user", "content": "Read the file src/main.rs please."}], max_tokens=60)
msg = json.loads(text)["choices"][0]["message"] if code == 200 else {}
check("tool_choice none → no tool call", code == 200 and not msg.get("tool_calls"), text[:300])
schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"],
          "additionalProperties": False}
for think in (False, True):
    eff = {} if think else {"reasoning_effort": "none"}
    code, text = chat({"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": schema, "strict": True}}, **eff},
                      [{"role": "user", "content": "Invent a person."}], max_tokens=400 if think else 80)
    content = json.loads(text)["choices"][0]["message"].get("content") if code == 200 else None
    try:
        obj = json.loads(content or "")
        ok = isinstance(obj, dict) and set(obj) == {"name", "age"} and isinstance(obj["age"], int)
    except Exception:
        ok = False
    check(f"response_format json_schema (thinking={think})", code == 200 and ok, text[:300])
code, text = chat({"response_format": {"type": "json_object"}, "reasoning_effort": "none"},
                  [{"role": "user", "content": "Give me a JSON object describing a cat in at most five fields."}], max_tokens=400)
content = json.loads(text)["choices"][0]["message"].get("content") if code == 200 else None
try:
    ok = isinstance(json.loads(content or ""), dict)
except Exception:
    ok = False
check("response_format json_object", code == 200 and ok, text[:300])
code, text = chat({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "missing"}}})
check("named tool_choice not in tools → 400", code == 400, f"{code} {text[:200]}")

# llama.cpp native endpoints (WORKPLAN 1.4), following Pi's classifier (pi-ai llama-cpp-classify.ts).
code, text = call("GET", "/props")
pr = json.loads(text) if code == 200 else {}
# Qwen's template reads enable_thinking; Hy4's (":opensource" markup) reads reasoning_effort.
check("/props chat_template and n_ctx", code == 200 and any(k in pr.get("chat_template", "") for k in ("enable_thinking", "reasoning_effort"))
      and pr.get("default_generation_settings", {}).get("n_ctx") == n_ctx, text[:200])
def tok(content):
    c, t = call("POST", "/tokenize", {"content": content, "add_special": False, "parse_special": False})
    return json.loads(t)["tokens"] if c == 200 else None
nl, yes, no = tok("\n"), tok("\nyes"), tok("\nno")
label_ids = [yes[len(nl)], no[len(nl)]] if nl and yes and no and len(yes) == len(nl) + 1 and len(no) == len(nl) + 1 else None
check("/tokenize gives single-token labels", label_ids is not None, f"{nl} {yes} {no}")
code, text = call("POST", "/detokenize", {"tokens": yes or []})
check("/detokenize round trip", code == 200 and json.loads(text).get("content") == "\nyes", text[:200])
code, text = call("POST", "/apply-template", {"messages": [{"role": "system", "content": "Answer yes or no."},
                                                        {"role": "user", "content": "Is water wet?"}],
                                           "chat_template_kwargs": {"enable_thinking": False}})
prompt = json.loads(text).get("prompt", "") if code == 200 else ""
check("/apply-template renders with thinking off", code == 200 and prompt.endswith(("</think>\n\n", "</think:opensource>")), repr(prompt[-80:]))
code, text = call("POST", "/completion", {"prompt": prompt, "n_predict": 1, "n_probs": 256, "post_sampling_probs": False,
                                       "cache_prompt": True, "temperature": 0})
cp = json.loads(text).get("completion_probabilities", []) if code == 200 else []
top = {e["id"]: e["logprob"] for e in (cp[0].get("top_logprobs", []) if cp else [])}
check("/completion n_probs ranks the labels", code == 200 and label_ids is not None and all(i in top for i in label_ids)
      and len(top) == 256, text[:300])

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
