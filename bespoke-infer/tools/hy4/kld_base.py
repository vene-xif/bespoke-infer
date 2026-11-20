#!/usr/bin/env python3
"""kld_base.py OUT [N_CTX] — a tokens-only llama.cpp `--kl-divergence-base` file for Hy4-Flash (hy4-core plan P0.3).

maya-hy4 `--kld BASE --kld-save REF` scores it and writes its own log-probabilities in the same layout; that REF is our
KL reference. Layout: "_logits_", int32 n_ctx, n_vocab, n_chunk, int32 tokens[n_chunk][n_ctx], then per chunk
(n_ctx - 1 - n_ctx/2) rows of uint16[2 * ((n_vocab + 1) / 2) + 4] (f32 scale, f32 min, then the quantized log-probs).
The placeholder rows here are uniform (scale 0, min -log(n_vocab)); only the tokens matter.

Chunks (each n_ctx tokens): 0 English prose (wikitext-103 test), 1 Rust code, 2 a templated chat with thinking and tool calls, 3 technical
markdown. Needs `tokenizers` and `pyarrow` (VENE: /mnt/barbara/bespoke/venv-quant/bin/python).
"""
import glob, json, math, os, struct, sys
import tokenizers

OUT = sys.argv[1]
N_CTX = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
PACK = "/mnt/barbara/bespoke/models/Hy4-Flash-Maya-M/tokenizer.json"  # Tencent's own (bf16/tokenizer.json)
WIKI = "/mnt/chonker/bespoke-data/datasets/Salesforce__wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet"
REPO = "/mnt/chonker/projects/bespoke"
N_VOCAB = 120832
BOS = 120000

hy = tokenizers.Tokenizer.from_file(PACK)


def enc(s):
    return hy.encode(s, add_special_tokens=False).ids


def prose():
    import pyarrow.parquet as pq
    rows = pq.read_table(WIKI, columns=["text"]).column("text").to_pylist()
    return "".join(rows[:6000])


def code():
    files = sorted(glob.glob(f"{REPO}/bespoke-infer/sdk/serve/src/*.rs") + glob.glob(f"{REPO}/bespoke-infer/crates/cpu/src/*.rs"))
    return "\n".join(f"// {os.path.basename(p)}\n" + open(p).read() for p in files)


def markdown():
    files = sorted(glob.glob(f"{REPO}/docs/kb/*.md")) + [f"{REPO}/docs/DESIGN.md"]
    return "\n\n".join(open(p).read() for p in files if os.path.exists(p))


T = ":opensource"
S, M, E = f"<｜hy_start{T}｜>", f"<｜hy_middle{T}｜>", f"<｜hy_end{T}｜>"
TB, TE = f"<think{T}>", f"</think{T}>"
CB, CE, C1, C2 = f"<tool_calls{T}>", f"</tool_calls{T}>", f"<tool_call{T}>", f"</tool_call{T}>"
KB, KE, VB, VE = f"<arg_key{T}>", f"</arg_key{T}>", f"<arg_value{T}>", f"</arg_value{T}>"
RB, RE = f"<tool_response{T}>", f"</tool_response{T}>"
REASON = f"<｜reasoning_mode{T}｜>"


def chat():
    """A coding-agent transcript in the release template (tools, thinking, tool calls and responses)."""
    tools = [{"name": "read_file", "description": "Read a file from the workspace.",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
             {"name": "run", "description": "Run a shell command and return its output.",
              "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}]
    tp = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
          "signatures within <tools></tools> XML tags:\n<tools>\n" + "\n".join(
              "{" + ", ".join(f'"{k}": {json.dumps(v, ensure_ascii=False)}' for k, v in t.items()) + "}" for t in tools)
          + "\n</tools>\n\nFor function call returns, you should first print " + CB
          + "\nFor each function call, you should return object like:\n" + C1 + "{function-name}" + KB + "{arg-key-1}" + KE
          + VB + "{arg-value-1}" + VE + KB + "{arg-key-2}" + KE + VB + "{arg-value-2}" + VE + "..." + C2
          + "\nAt the end of function call returns, you should print " + CE)
    src = sorted(glob.glob(f"{REPO}/bespoke-infer/crates/cpu/src/*.rs"))
    out = S + "system" + M + tp + "\n\nYou are a careful senior engineer working in a Rust repository." + REASON \
        + "reasoning_effort:high" + E
    out += S + "user" + M + "The CPU expert tier feels slow. Find where the IQ3_XXS dot product is and explain how it " \
        "could be made faster on AVX2." + E
    for i, p in enumerate(src):
        name = p.split("/bespoke/")[1]
        out += S + "assistant" + M + TB + f"I should look at {name} to see how the kernel is structured before " \
            "proposing anything. The hot loop is probably the codebook lookup." + TE + "Let me read the file." + CB \
            + C1 + "read_file" + KB + "path" + KE + VB + name + VE + C2 + CE + E
        out += S + "tool" + M + RB + open(p).read() + RE + E
    out += S + "assistant" + M + TB + "The gathered decode builds the signs in registers; the remaining cost is the " \
        "table lookups and the horizontal sums." + TE + "Here is what I found." + E
    return out


def pack(text, bos=True):
    ids = ([BOS] if bos else []) + enc(text)
    assert len(ids) >= N_CTX, (len(ids), N_CTX)
    return ids[:N_CTX]


chunks = [pack(prose()), pack(code()), pack(chat(), bos=False), pack(markdown())]
nv = 2 * ((N_VOCAB + 1) // 2) + 4
nrow = N_CTX - 1 - N_CTX // 2
row = struct.pack("<ff", 0.0, -math.log(N_VOCAB)) + b"\0\0" * (nv - 4)
with open(OUT, "wb") as f:
    f.write(b"_logits_" + struct.pack("<iii", N_CTX, N_VOCAB, len(chunks)))
    for c in chunks:
        f.write(struct.pack(f"<{N_CTX}i", *c))
    for _ in chunks:
        f.write(row * nrow)
print(OUT, len(chunks), "chunks of", N_CTX, "tokens")
