#!/usr/bin/env python3
"""Render the W1.2 chat cases with the chat template stored inside the GGUF.

Usage: render.py <gguf> <prompts.json> <outdir>

Writes <outdir>/<id>.txt (exact rendered prompt text) and <outdir>/index.tsv.
Run with: uv run -q --no-project --with gguf --with jinja2 python render.py ...
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import gguf
from jinja2 import Environment


def _raw_bytes(part) -> bytes:
    if isinstance(part, (bytes, bytearray)):
        return bytes(part)
    if hasattr(part, "tobytes"):
        return part.tobytes()
    return bytes(part)


def _string(field) -> str:
    """Decode a GGUF scalar string field."""
    return _raw_bytes(field.parts[-1]).rstrip(b"\x00").decode("utf-8")


def _string_array(field) -> list[str]:
    """Decode a GGUF array-of-strings field (type, elem type, count, len/data...)."""
    parts = field.parts
    if len(parts) < 3:
        return []
    count = int(parts[2])
    data = parts[3:]
    out = []
    for i in range(count):
        out.append(_raw_bytes(data[2 * i + 1]).rstrip(b"\x00").decode("utf-8"))
    return out


def _scalar(field) -> int:
    part = field.parts[-1]
    return int(part[0] if hasattr(part, "__getitem__") else part)


def _special_token(fields: dict, name: str) -> str | None:
    """Resolve bos_token/eos_token from GGUF metadata, if a template needs them."""
    for key in (f"tokenizer.{name}", f"tokenizer.ggml.{name}"):
        if key in fields:
            return _string(fields[key])
    id_keys = [k for k in (f"tokenizer.ggml.{name}_id", f"tokenizer.{name}_id")
               if k in fields]
    if not id_keys:
        return None
    token_id = _scalar(fields[id_keys[0]])
    tokens_field = fields.get("tokenizer.ggml.tokens")
    if tokens_field is None:
        return None
    tokens = _string_array(tokens_field)
    return tokens[token_id] if 0 <= token_id < len(tokens) else None


def _raise_exception(message: str = "chat template error"):
    raise RuntimeError(f"chat template: {message}")


def load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise SystemExit(f"{path}: expected a non-empty JSON list of cases")
    seen = set()
    for case in cases:
        cid = case.get("id")
        if not isinstance(cid, str) or not cid or "/" in cid or cid in seen:
            raise SystemExit(f"{path}: invalid or duplicate case id {cid!r}")
        seen.add(cid)
        if case.get("split") not in ("tune", "heldout"):
            raise SystemExit(f"{cid}: bad split {case.get('split')!r}")
        if not isinstance(case.get("thinking"), bool):
            raise SystemExit(f"{cid}: thinking must be a boolean")
        messages = case.get("messages")
        if not isinstance(messages, list) or not messages:
            raise SystemExit(f"{cid}: messages must be a non-empty list")
        if messages[-1].get("role") not in ("user", "tool"):
            raise SystemExit(f"{cid}: final message must be a user or tool turn")
    return cases


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(f"usage: {argv[0]} <gguf> <prompts.json> <outdir>", file=sys.stderr)
        return 2
    gguf_path, prompts_path, out_dir = (Path(p) for p in argv[1:])

    reader = gguf.GGUFReader(str(gguf_path))
    fields = reader.fields
    if "tokenizer.chat_template" not in fields:
        raise SystemExit(f"{gguf_path}: no tokenizer.chat_template metadata")
    template_source = _string(fields["tokenizer.chat_template"])

    env = Environment(autoescape=False)
    env.globals["raise_exception"] = _raise_exception
    template = env.from_string(template_source)

    specials = {
        name: _special_token(fields, name)
        for name in ("bos_token", "eos_token")
        if name in template_source
    }

    cases = load_cases(prompts_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "index.tsv").open("w", encoding="utf-8", newline="") as index:
        writer = csv.writer(index, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "split", "thinking", "chars"])
        for case in cases:
            context = {
                "messages": case["messages"],
                "tools": case.get("tools"),
                "add_generation_prompt": True,
                "enable_thinking": case["thinking"],
                **specials,
            }
            text = template.render(**context)
            (out_dir / f"{case['id']}.txt").write_text(text, encoding="utf-8")
            writer.writerow([case["id"], case["split"],
                             str(case["thinking"]).lower(), len(text)])
    print(f"rendered {len(cases)} cases into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
