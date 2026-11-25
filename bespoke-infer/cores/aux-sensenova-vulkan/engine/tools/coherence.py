#!/usr/bin/env python3
"""Read-and-judge coherence probe for any OpenAI-compatible chat endpoint.

Sends 8 cases x 4 variants (greedy/sampled x thinking on/off) to
/v1/chat/completions, saves every full response as JSON and a human-readable
answers.md. Judgement is deliberately done by a human reading answers.md.

stdlib only. Example:

    python3 coherence.py --url http://127.0.0.1:8099 --out ~/sensenova/refs/coherence
"""

import argparse
import json
import pathlib
import sys
import urllib.request

VARIANTS = (
    ("greedy", 0, None, None, True, 2048),
    ("greedy", 0, None, None, False, 768),
    ("sampled", 0.7, 0.9, 1, True, 2048),
    ("sampled", 0.7, 0.9, 1, False, 768),
)

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather forecast for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                },
            },
            "required": ["city", "unit"],
        },
    },
}


def document_body(path):
    """Strip the ChatML wrapper and trailing QUESTION line from a rendered file."""
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    if lines and lines[0].strip() == "<|im_start|>user":
        lines = lines[1:]
    for i, line in enumerate(lines):
        if line.startswith("QUESTION:") or line.strip() in ("<|im_end|>", "<|im_start|>assistant"):
            lines = lines[:i]
            break
    return "\n".join(lines).rstrip()


def cases(doc_path):
    return [
        ("factual", [
            {"role": "user", "content": "What causes the seasons on Earth? Answer in 4-6 sentences."}
        ], None),
        ("reasoning", [
            {"role": "user", "content": "A train leaves at 14:35 and arrives at 17:10, with a 12-minute stop. What is the moving time? Show the steps."}
        ], None),
        ("code", [
            {"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and two asserts."}
        ], None),
        ("tool", [
            {"role": "user", "content": "Should I take an umbrella in Gdańsk tomorrow? Use the tool."}
        ], [WEATHER_TOOL]),
        ("multilingual", [
            {"role": "user", "content": "Odpowiedz po polsku: jakie są trzy zalety jazdy rowerem do pracy?"}
        ], None),
        ("multi_turn", [
            {"role": "user", "content": "My name is Ola and I keep bees."},
            {"role": "assistant", "content": "Nice to meet you, Ola! How many hives do you have?"},
            {"role": "user", "content": "Four. What should I check in them before winter?"},
        ], None),
        ("long_summary", [
            {"role": "user", "content": document_body(doc_path)
             + "\n\nSummarize this document in 6 bullet points."}
        ], None),
        ("creative", [
            {"role": "user", "content": "Write a 6-line poem about a lighthouse keeper, every line starting with the letter L."}
        ], None),
    ]


def ask(url, payload, timeout):
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def render_answer(name, variant, response):
    out = ["## %s / %s" % (name, variant), ""]
    try:
        msg = response["choices"][0]["message"]
        choice = response["choices"][0]
        usage = response.get("usage") or {}
        out += [
            "reasoning_content:",
            str(msg.get("reasoning_content", msg.get("reasoning", "")) or "(none)"),
            "",
            "content:",
            str(msg.get("content") or "(none)"),
            "",
            "tool_calls:",
            json.dumps(msg.get("tool_calls"), ensure_ascii=False, indent=2) if msg.get("tool_calls") else "(none)",
            "",
            "finish_reason: %s" % choice.get("finish_reason"),
            "tokens: completion=%s prompt=%s total=%s" % (
                usage.get("completion_tokens"), usage.get("prompt_tokens"), usage.get("total_tokens")),
            "",
        ]
    except (KeyError, IndexError, TypeError) as exc:
        out += ["RESPONSE PARSE ERROR: %s" % exc, json.dumps(response, ensure_ascii=False, indent=2), ""]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True, help="base URL, e.g. http://127.0.0.1:8099")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--model", help="optional model name to send in each request")
    p.add_argument("--doc", default=str(pathlib.Path(__file__).resolve().parent.parent
                                         / "refs" / "coherence" / "h_long_01.txt"),
                   help="rendered long document for case 7")
    p.add_argument("--timeout", type=int, default=900, help="per-request timeout, seconds")
    args = p.parse_args()

    out_dir = pathlib.Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_cases = cases(args.doc)
    md = ["# Coherence answers", "", "Endpoint: %s" % args.url, ""]

    for name, messages, tools in all_cases:
        for kind, temperature, top_p, seed, think, max_tokens in VARIANTS:
            payload = {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": think},
            }
            if top_p is not None:
                payload["top_p"] = top_p
            if seed is not None:
                payload["seed"] = seed
            if tools:
                payload["tools"] = tools
            if args.model:
                payload["model"] = args.model

            variant = "%s__%s" % (kind, "think" if think else "nothink")
            label = "%s / %s" % (name, variant)
            print("requesting", label, flush=True)
            try:
                response = ask(args.url, payload, args.timeout)
            except Exception as exc:  # keep going: a later case may still work
                response = {"error": "%s: %s" % (type(exc).__name__, exc), "request": payload}
            (out_dir / ("%s__%s.json" % (name, variant))).write_text(
                json.dumps(response, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            md.append(render_answer(name, variant, response))

    (out_dir / "answers.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote %d answers to %s" % (len(all_cases) * len(VARIANTS), out_dir))


if __name__ == "__main__":
    sys.exit(main())
