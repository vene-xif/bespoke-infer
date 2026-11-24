"""quantkit CLI. `python -m quantkit <command> --help`."""
from __future__ import annotations

import argparse
import json
import sys

import torch


def _sample_ids(ck_path: str, n: int, length: int, text_file: str | None) -> torch.Tensor:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ck_path)
    if text_file:
        text = open(text_file, encoding="utf-8", errors="replace").read()
    else:
        text = open(__file__).read() * 50
    ids = tok(text, return_tensors="pt").input_ids[0]
    need = n * length
    if ids.numel() < need:
        raise SystemExit(f"text has {ids.numel()} tokens, need {need}")
    return ids[:need].view(n, length)


def cmd_validate(a):
    from .models import open_checkpoint
    ck = open_checkpoint(a.model, a.kda_gate)
    if hasattr(ck, "harness"):  # Ling-3.2: each layer vs inclusionAI's own decoder layer, real inputs
        from .ling32 import validate_layer
        ids = _sample_ids(a.model, a.n, a.length, a.text)
        layers = sorted(int(x) for x in a.layers.split(","))
        hz = ck.harness(1)
        h = hz.embed(ids)
        rows, done = [], 0
        for i in layers:
            hz.run_layers(h, layers=range(done, i))
            done = i
            rows.append(validate_layer(ck, h, i))
            print(json.dumps(rows[-1]), flush=True)
        return
    from .sage import Checkpoint
    from .validate import validate_full, validate_layers
    ck = Checkpoint(a.model)
    ids = _sample_ids(a.model, a.n, a.length, a.text)
    if a.mode == "layers":
        rows = validate_layers(ck, ids, [int(x) for x in a.layers.split(",")])
    else:
        rows = validate_full(ck, ids, gpu_mem=a.gpu_mem, experts=a.hf_experts)
    print(json.dumps(rows, indent=1))


def cmd_dataset(a):
    from .data import build
    build(a.model, a.split, a.per_class, a.length, a.out, a.seed)


def cmd_ref(a):
    from .evalkl import make_reference
    from .models import open_checkpoint
    print(json.dumps(make_reference(open_checkpoint(a.model, a.kda_gate), a.ids, a.out, a.batch, a.routes), indent=1))


def cmd_eval(a):
    import os
    import time
    from . import formats
    from .evalkl import evaluate
    from .models import open_checkpoint
    if a.gguf:  # the stored file itself (Ling-3.2: every weight dequantized from the GGUF)
        from .ling32_gguf import GGUFCheckpoint
        res = evaluate(GGUFCheckpoint(a.gguf, a.model, only=a.gguf_only, kda_gate=a.kda_gate), a.ids, a.ref, None, a.batch)
        a.format = "gguf:" + os.path.basename(a.gguf) + (f" only={a.gguf_only}" if a.gguf_only else "")
        bpw = None
    else:
        res = evaluate(open_checkpoint(a.model, a.kda_gate), a.ids, a.ref, formats.weight_fn(a.format), a.batch)
        bpw = formats.bpw(a.format)
    res.update({"format": a.format, "bpw_experts": bpw, "ids": a.ids, "ref": a.ref, "kda_gate": a.kda_gate,
                "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "kl.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("format", "bpw_experts", "kl", "top1", "seconds", "kl_class")}, indent=1))


def cmd_gguf(a):
    from .ling32 import Checkpoint
    from .ling32_gguf import _nbytes, plan, write
    if a.plan_only:
        ts = plan(Checkpoint(a.model), a.recipe)
        by = {}
        for t in ts:
            k = ("experts " if t["stacked"] else "dense ") + t["type"]
            by[k] = by.get(k, 0) + _nbytes(t)
        for t in ts:
            if not t["stacked"] and t["type"] == "Q6_K" or (t["stacked"] and "down" in t["name"]):
                print(t["name"], t["type"])
        print(json.dumps({k: f"{v / 1e9:.2f} GB" for k, v in by.items()}, indent=1),
              f"total {sum(by.values()) / 1e9:.2f} GB, {len(ts)} tensors")
        return
    print(json.dumps(write(a.model, a.out, recipe=a.recipe, imatrix=a.imatrix, fname=a.fname), indent=1))


def cmd_report(a):
    import glob
    import os
    from .evalkl import paired_delta
    runs = []
    for d in sorted(glob.glob(a.runs)):
        f = os.path.join(d, "kl.json")
        if os.path.exists(f):
            runs.append((os.path.basename(d), json.load(open(f))))
    base = dict(runs).get(a.baseline) if a.baseline else None
    hdr = f"{'run':28} {'bpw':>6} {'KL':>9} {'top1':>7}  " + " ".join(f"{c:>7}" for c in ("code", "prose", "chat", "tool"))
    print(hdr + ("   ΔKL vs base [95% CI]  rel" if base else ""))
    for name, r in sorted(runs, key=lambda x: (x[1].get("bpw_experts", 0), x[1]["kl"])):
        kc = r.get("kl_class", {})
        line = (f"{name:28} {r.get('bpw_experts', 0):6.3f} {r['kl']:9.5f} {r['top1']:7.4f}  "
                + " ".join(f"{kc.get(c, float('nan')):7.4f}" for c in ("code", "prose", "chat", "tool")))
        if base and name != a.baseline:
            d = paired_delta(base["kl_seq"], r["kl_seq"])
            line += f"   {d['delta']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] {d['rel']:+.1%}"
        print(line)


def main(argv=None):
    p = argparse.ArgumentParser(prog="quantkit")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check the harness against HF transformers (plan E0.2)")
    v.add_argument("mode", choices=["layers", "full"])
    v.add_argument("--model", required=True)
    v.add_argument("--n", type=int, default=2)
    v.add_argument("--length", type=int, default=512)
    v.add_argument("--layers", default="0,3")
    v.add_argument("--text", default=None, help="UTF-8 text file to tokenize (default: this file, repeated)")
    v.add_argument("--gpu-mem", default="18GiB")
    v.add_argument("--hf-experts", default="eager", help="HF experts implementation for `full` (eager / grouped_mm)")
    v.add_argument("--kda-gate", default="softplus", choices=["softplus", "lowerbound"],
                     help="Ling-3.2 KDA gate form (plan D7)")
    v.set_defaults(fn=cmd_validate)
    d = sub.add_parser("dataset", help="build an eval or calibration token set (plan E0.3 / E0.5)")
    d.add_argument("split", choices=["eval", "calib"])
    d.add_argument("--model", required=True, help="checkpoint dir (for the tokenizer and chat template)")
    d.add_argument("--per-class", type=int, default=16)
    d.add_argument("--length", type=int, default=2048)
    d.add_argument("--seed", type=int, default=1234)
    d.add_argument("--out", required=True, help="output path without extension")
    d.set_defaults(fn=cmd_dataset)
    r = sub.add_parser("ref", help="cache the BF16 reference final hidden states for an id set (plan E0.3)")
    r.add_argument("--model", required=True)
    r.add_argument("--ids", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--batch", type=int, default=4)
    r.add_argument("--routes", default=None, help="also save routing counts [layers, experts] to this .npy")
    r.add_argument("--kda-gate", default="softplus", choices=["softplus", "lowerbound"],
                     help="Ling-3.2 KDA gate form (plan D7)")
    r.set_defaults(fn=cmd_ref)
    e = sub.add_parser("eval", help="KL of a fake-quantized model vs the cached reference")
    e.add_argument("--model", required=True)
    e.add_argument("--ids", required=True)
    e.add_argument("--ref", required=True)
    e.add_argument("--format", default="bf16", help='expert format spec, e.g. "nl4-g32+had" (see formats.py)')
    e.add_argument("--gguf", default=None, help="evaluate this GGUF (ling32_gguf) instead of a fake-quant format")
    e.add_argument("--gguf-only", default=None, help="regex: only matching tensors from the GGUF, the rest FP8")
    e.add_argument("--out", required=True, help="run directory (kl.json written there)")
    e.add_argument("--batch", type=int, default=4)
    e.add_argument("--kda-gate", default="softplus", choices=["softplus", "lowerbound"],
                     help="Ling-3.2 KDA gate form (plan D7)")
    e.set_defaults(fn=cmd_eval)
    g = sub.add_parser("gguf", help="write a Ling-3.2 GGUF with llama.cpp's Q4_K_M rules (ling32_gguf.py)")
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True, help="output directory")
    g.add_argument("--plan-only", action="store_true", help="print the tensor type plan and sizes, write nothing")
    g.add_argument("--recipe", default="q4km", choices=["q4km", "bq4km"])
    g.add_argument("--imatrix", default=None, help="llama.cpp imatrix GGUF (weights the K-quant experts)")
    g.add_argument("--fname", default="Ling-3.2-air-Q4_K_M.gguf")
    g.set_defaults(fn=cmd_gguf)
    rp = sub.add_parser("report", help="table of runs (kl.json) with paired bootstrap deltas vs a baseline run")
    rp.add_argument("runs", help='glob of run directories, e.g. "/…/runs/e1-*"')
    rp.add_argument("--baseline", default=None, help="run directory name to compare against")
    rp.set_defaults(fn=cmd_report)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
