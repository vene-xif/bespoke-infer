"""Byte-for-byte check of kquants.py against ggml's C reference quantizers (oracle/coracle.c).

Build the oracle once: gcc -O2 -march=native -ffp-contract=off -shared -fPIC -o oracle/coracle.so oracle/coracle.c
Usage: python -m quantkit.check_c [--model DIR] — synthetic tensors (Gaussian, heavy-tailed, constant rows, zeros) and,
with --model, real Ling-3.2 weights (an expert's gate / down, a KDA q_proj, lm_head rows).
"""
from __future__ import annotations

import argparse
import ctypes
from pathlib import Path

import numpy as np
import torch

from . import kquants as K

SO = Path(__file__).parent / "oracle" / "coracle.so"


def c_encode(x: np.ndarray, kind: str) -> np.ndarray:
    lib = ctypes.CDLL(str(SO))
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, cols = x.shape
    per = K.Q4K_BYTES if kind == "q4_K" else K.Q6K_BYTES
    out = np.zeros((rows, cols // K.QK_K * per), dtype=np.uint8)
    fn = lib.quantize_row_q4_K_ref if kind == "q4_K" else lib.quantize_row_q6_K_ref
    for r in range(rows):
        fn(x[r].ctypes.data_as(ctypes.c_void_p), out[r].ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(cols))
    return out


def compare(name: str, x: torch.Tensor) -> list[dict]:
    rows = []
    for kind, enc, dec in (("q4_K", K.encode_q4_K, K.decode_q4_K), ("q6_K", K.encode_q6_K, K.decode_q6_K)):
        ours = enc(x.cuda().float()).cpu().numpy()
        ref = c_encode(x.float().cpu().numpy(), kind)
        per = K.Q4K_BYTES if kind == "q4_K" else K.Q6K_BYTES
        bad = (ours.reshape(-1, per) != ref.reshape(-1, per)).any(1)
        y = dec(torch.from_numpy(ours).cuda(), x.shape[1]).cpu()
        rel = float((y - x.float()).pow(2).mean().sqrt() / x.float().pow(2).mean().sqrt().clamp(min=1e-30))
        rows.append({"tensor": name, "type": kind, "blocks": int(bad.size), "mismatched_blocks": int(bad.sum()),
                     "rel_rmse": rel})
        print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    g = torch.Generator().manual_seed(0)
    syn = {
        "gauss": torch.randn(64, 2560, generator=g),
        "student_t": torch.distributions.StudentT(3.0).sample((64, 2560)),
        "const_rows": torch.ones(8, 512) * 0.37,
        "zeros": torch.zeros(4, 768 * 4 // 3 // 256 * 256 or 256),
        "tiny": torch.randn(8, 1024, generator=g) * 1e-6,
    }
    out = []
    for k, v in syn.items():
        out += compare(k, v)
    if a.model:
        from .ling32 import Checkpoint
        ck = Checkpoint(a.model)
        for n in ("model.layers.3.mlp.experts.0.gate_proj.weight", "model.layers.3.mlp.experts.7.down_proj.weight",
                  "model.layers.3.attention.q_proj.weight", "model.layers.5.attention.kv_b_proj.weight"):
            out += compare(n, ck.get_f32(n).cpu()[:512])
        out += compare("lm_head[:256]", ck.get_f32("lm_head.weight").cpu()[:256])
    tot = sum(r["mismatched_blocks"] for r in out)
    print("TOTAL mismatched blocks:", tot, "of", sum(r["blocks"] for r in out))


if __name__ == "__main__":
    main()
