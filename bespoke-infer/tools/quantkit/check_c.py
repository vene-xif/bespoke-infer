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


def c_encode_w(x: np.ndarray, qw: np.ndarray, kind: str) -> np.ndarray:
    lib = ctypes.CDLL(str(SO))
    x = np.ascontiguousarray(x, dtype=np.float32)
    qw = np.ascontiguousarray(qw, dtype=np.float32)
    rows, cols = x.shape
    per = K.Q4K_BYTES if kind == "q4_K" else K.Q6K_BYTES
    out = np.zeros((rows, cols // K.QK_K * per), dtype=np.uint8)
    fn = lib.q4k_impl_rows if kind == "q4_K" else lib.q6k_impl_rows
    fn(x.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(rows), ctypes.c_int64(cols),
       qw.ctypes.data_as(ctypes.c_void_p))
    return out


def compare_w(name: str, x: torch.Tensor, qw: torch.Tensor) -> list[dict]:
    rows = []
    for kind, enc, dec in (("q4_K", K.encode_q4_K, K.decode_q4_K), ("q6_K", K.encode_q6_K, K.decode_q6_K)):
        ours = enc(x.cuda().float(), qw.cuda().float()).cpu().numpy()
        ref = c_encode_w(x.float().cpu().numpy(), qw.float().cpu().numpy(), kind)
        per = K.Q4K_BYTES if kind == "q4_K" else K.Q6K_BYTES
        bad = (ours.reshape(-1, per) != ref.reshape(-1, per)).any(1)
        y = dec(torch.from_numpy(ours).cuda(), x.shape[1]).cpu()
        e = (y - x.float())
        werr = float((e.pow(2) * qw[None].float()).sum() / (x.float().pow(2) * qw[None].float()).sum())
        rows.append({"tensor": name + " +imatrix", "type": kind, "blocks": int(bad.size), "mismatched_blocks": int(bad.sum()),
                     "weighted_rel_mse": werr})
        print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--imatrix", default=None, help="llama.cpp imatrix GGUF (in_sum2 / counts)")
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
    ck = None
    if a.model:
        from .ling32 import Checkpoint
        ck = Checkpoint(a.model)
        for n in ("model.layers.3.mlp.experts.0.gate_proj.weight", "model.layers.3.mlp.experts.7.down_proj.weight",
                  "model.layers.3.attention.q_proj.weight", "model.layers.5.attention.kv_b_proj.weight"):
            out += compare(n, ck.get_f32(n).cpu()[:512])
        out += compare("lm_head[:256]", ck.get_f32("lm_head.weight").cpu()[:256])
    g = torch.Generator().manual_seed(1)
    for k, v in (("gauss", syn["gauss"]), ("student_t", syn["student_t"])):
        qw = torch.exp(torch.randn(v.shape[1], generator=g) * 1.5)
        qw[::97] = 0.0
        out += compare_w(k, v, qw)
    if a.model and a.imatrix:
        import gguf
        r = gguf.GGUFReader(a.imatrix)
        t = {x.name: x for x in r.tensors}
        s2 = np.array(t["blk.3.ffn_gate_exps.weight.in_sum2"].data).reshape(512, 2560)
        cnt = np.array(t["blk.3.ffn_gate_exps.weight.counts"].data).reshape(512)
        e = int(np.argmax(cnt))
        qw = torch.from_numpy(s2[e] / cnt[e]).float()
        w = ck.get_f32(f"model.layers.3.mlp.experts.{e}.gate_proj.weight").cpu()
        out += compare_w(f"layer 3 expert {e} gate (bartowski imatrix)", w, qw)
    lib = ctypes.CDLL(str(SO))
    for name, v in (("gauss", syn["gauss"]), ("student_t", syn["student_t"]), ("tiny", syn["tiny"]), ("zeros", syn["zeros"])):
        xx = np.ascontiguousarray(v.float().numpy())
        ref = np.zeros((xx.shape[0], xx.shape[1] // 32 * 34), dtype=np.uint8)
        for r_ in range(xx.shape[0]):
            lib.quantize_row_q8_0_ref(xx[r_].ctypes.data_as(ctypes.c_void_p), ref[r_].ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(xx.shape[1]))
        ours = K.encode_q8_0(v.cuda().float()).cpu().numpy()
        bad = (ours.reshape(-1, 34) != ref.reshape(-1, 34)).any(1)
        out.append({"tensor": name, "type": "q8_0", "blocks": int(bad.size), "mismatched_blocks": int(bad.sum())})
        print(out[-1], flush=True)
    tot = sum(r["mismatched_blocks"] for r in out)
    print("TOTAL mismatched blocks:", tot, "of", sum(r["blocks"] for r in out))


if __name__ == "__main__":
    main()
