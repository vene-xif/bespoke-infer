"""Fake-quant formats (plan E0.7) and the weight transform built from a spec string.

Spec grammar: "<format>[+had][@seed]", e.g. "nl4-g32+had", "int3-g32", "bf16". Applied to routed-expert weights only
(plan §4.4). `+had` emulates a randomized Hadamard rotation of the weight's input dimension exactly: with an
orthogonal R (signs then normalized Walsh-Hadamard), quantize W' = W Rᵀ and use Ŵ = Q(W') R, which equals rotating
the activations at run time. One sign vector per (layer, input kind): all experts' gate/up inputs share one, all
down inputs another (QUANT-DESIGN §4.2).

Scalar table formats: each block of `g` consecutive input-dim weights in a row is scaled by one fp16 scale and
rounded to the nearest table value; the scale is chosen per block from candidates around absmax/max|T| to minimize
the block's squared error (a fair RTN for every table).
"""
from __future__ import annotations

import math
import re
from functools import lru_cache

import torch

# llama.cpp kvalues_iq4nl (IQ4_NL / IQ4_XS non-uniform 4-bit table).
NL4 = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
# Lloyd-Max optimal 8-level quantizer for a unit Gaussian.
NL3 = [-2.1520, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1520]

TABLES = {
    "int4": [float(v) for v in range(-8, 8)],
    "nl4": [float(v) for v in NL4],
    "int3": [float(v) for v in range(-4, 4)],
    "nl3": NL3,
    "int2": [-2.0, -1.0, 0.0, 1.0],
}
SCALE_BITS = 16


def table_bpw(table: str, g: int) -> float:
    return math.log2(len(TABLES[table])) + SCALE_BITS / g


@torch.no_grad()
def quant_table(w: torch.Tensor, table: str, g: int, n_cand: int = 24) -> torch.Tensor:
    """RTN to a scaled table, per block of g along the last dim, with per-block scale search. w: [out, in] float."""
    T = torch.tensor(TABLES[table], device=w.device, dtype=torch.float32)
    tmax = T.abs().max()
    rows, cols = w.shape
    b = w.float().reshape(rows, cols // g, g)
    amax = b.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_err = torch.full(amax.shape, float("inf"), device=w.device)
    best_q = torch.zeros_like(b)
    mids = (T[1:] + T[:-1]) / 2
    for f in torch.linspace(0.70, 1.10, n_cand, device=w.device):
        s = (amax * f / tmax).half().float()  # the stored scale is fp16
        idx = torch.bucketize(b / s, mids)
        q = T[idx] * s
        err = ((q - b) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better, q, best_q)
    return best_q.reshape(rows, cols)


@lru_cache(maxsize=8)
def _hadamard(n: int, device: str) -> torch.Tensor:
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n)).to(device)


def rotation(n: int, seed: int, layer: int, kind: str, device: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed * 1_000_003 + layer * 31 + (0 if kind == "gateup" else 1))
    signs = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float().to(device)
    return _hadamard(n, device) * signs[None, :]  # R = H · diag(signs); orthogonal


_NAME = re.compile(r"layers\.(\d+)\.mlp\.experts\.(gate_proj|up_proj|down_proj)$")


def parse(spec: str) -> dict:
    m = re.fullmatch(r"([a-z0-9]+)(?:-g(\d+))?((?:\+[a-z]+)*)(?:@(\d+))?", spec)
    if not m:
        raise ValueError(f"bad format spec {spec!r}")
    fmt, g, flags, seed = m.groups()
    return {"fmt": fmt, "g": int(g) if g else None, "had": "+had" in (flags or ""),
            "seed": int(seed) if seed else 0}


def bpw(spec: str) -> float:
    p = parse(spec)
    if p["fmt"] == "bf16":
        return 16.0
    if p["fmt"] in GRID_FMT:
        return GRID_FMT[p["fmt"]][3]
    return table_bpw(p["fmt"], p["g"])


def weight_fn(spec: str):
    """A WeightFn for sage.load_layer (None for bf16)."""
    p = parse(spec)
    if p["fmt"] == "bf16":
        return None

    def fn(name: str, w: torch.Tensor) -> torch.Tensor:
        m = _NAME.search(name)
        if m is None:
            return w
        layer, kind = int(m.group(1)), ("down" if m.group(2) == "down_proj" else "gateup")
        shape = w.shape
        x = w.float().reshape(-1, shape[-1])
        R = rotation(x.shape[1], p["seed"], layer, kind, str(x.device)) if p["had"] else None
        if R is not None:
            x = x @ R.T
        q = quant_grid(x, p["fmt"]) if p["fmt"] in GRID_FMT else quant_table(x, p["fmt"], p["g"])
        if R is not None:
            q = q @ R
        return q.reshape(shape).to(w.dtype)

    return fn


# ---------------------------------------------------------------------------------------------------------------
# GGUF IQ lattice formats (bit-exact layouts our engines decode; tables parsed from the Rust source of truth,
# bespoke-infer/sdk/weights/src/gguf_tables.rs, generated from ggml's ggml-common.h, MIT).
#
# All three: superblocks of 256 weights with one fp16 scale D; sub-blocks (32 for IQ3_XXS / IQ3_S, 16 for IQ2_S)
# with a 4-bit s giving the sub-block scale γ = D·(2s+1) (the formats' constant factors are absorbed into D);
# every `dim` consecutive weights are one grid entry of magnitudes (IQ3_XXS: 4 of 256 entries; IQ3_S: 4 of 512;
# IQ2_S: 8 of 1024) times signs. IQ3_XXS signs: 7 bits per 8 weights, the 8th fixed by even parity.
# The encoder here is ours (scale search + nearest grid entry + cheapest parity fix); only the format is ggml's.
# ---------------------------------------------------------------------------------------------------------------

import os

_TABLES_RS = os.environ.get("BESPOKE_GGUF_TABLES") or str(
    __import__("pathlib").Path(__file__).resolve().parents[2] / "sdk/weights/src/gguf_tables.rs")


@lru_cache(maxsize=None)
def _rust_table(name: str) -> tuple[int, ...]:
    src = open(_TABLES_RS).read()
    m = re.search(rf"pub const {name}: \[[a-z0-9]+; \d+\] = \[(.*?)\];", src, re.S)
    if not m:
        raise KeyError(name)
    return tuple(int(v, 0) for v in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(1)))


@lru_cache(maxsize=None)
def _grid(fmt: str, device: str) -> torch.Tensor:
    """[K, dim] float magnitudes."""
    if fmt == "iq3xxs":
        words, dim = _rust_table("IQ3XXS_GRID"), 4
    elif fmt == "iq3s":
        words, dim = _rust_table("IQ3S_GRID"), 4
    elif fmt == "iq2s":
        words, dim = _rust_table("IQ2S_GRID"), 8
    else:
        raise KeyError(fmt)
    g = [[(w >> (8 * j)) & 0xFF for j in range(dim)] for w in words]
    return torch.tensor(g, dtype=torch.float32, device=device)


GRID_FMT = {  # format: (dim, sub-block size, even-parity signs, bpw)
    "iq3xxs": (4, 32, True, 3.0625),
    "iq3s": (4, 32, False, 3.4375),
    "iq2s": (8, 16, False, 2.5625),
}


def _nearest(x: torch.Tensor, G: torch.Tensor, chunk: int = 1 << 18) -> torch.Tensor:
    """x [N, dim] ≥ 0 → index of the nearest grid row (L2)."""
    g2 = (G * G).sum(1)
    out = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    for s in range(0, x.shape[0], chunk):
        xs = x[s:s + chunk]
        out[s:s + chunk] = (g2[None, :] - 2 * xs @ G.T).argmin(1)
    return out


@torch.no_grad()
def quant_grid(w: torch.Tensor, fmt: str, n_cand: int = 16) -> torch.Tensor:
    dim, sub, parity, _ = GRID_FMT[fmt]
    G = _grid(fmt, str(w.device))
    gmax = G.max()
    rows, cols = w.shape
    x = w.float().reshape(-1, sub)  # sub-blocks
    a = x.abs()
    sg = torch.where(x < 0, -1.0, 1.0)
    amax = a.amax(-1, keepdim=True).clamp_min(1e-12)

    def recon(gamma):  # gamma [nsub, 1] → (quantized magnitudes [nsub, sub])
        v = (a / gamma).reshape(-1, dim)
        q = G[_nearest(v, G)].reshape(-1, sub) * gamma
        return q

    # 1) best free (unquantized) sub-block scale by search
    best_err = torch.full_like(amax, float("inf"))
    best_gamma = amax / gmax
    for f in torch.linspace(0.6, 1.3, n_cand, device=w.device):
        gamma = amax / gmax * f
        err = ((recon(gamma) - a) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_gamma = torch.where(better, gamma, best_gamma)
    # 2) snap to the format: fp16 superblock D, 4-bit odd multiples per sub-block
    per_sb = 256 // sub
    gs = best_gamma.reshape(-1, per_sb)
    D = (gs.amax(-1, keepdim=True) / 31).half().float().clamp_min(1e-12)
    s = ((gs / D - 1) / 2).round().clamp(0, 15)
    gamma = (D * (2 * s + 1)).reshape(-1, 1)
    q = recon(gamma)
    # 3) signs; even parity per `dim`*2 = 8 weights for IQ3_XXS: flip the cheapest element if the count is odd
    if parity:
        a8, q8, s8 = a.reshape(-1, 8), q.reshape(-1, 8), sg.reshape(-1, 8)
        odd = ((s8 < 0).sum(-1) % 2) == 1
        cost = a8 * q8  # error increase from flipping element i is 4·|w_i|·q_i
        i = cost.argmin(-1)
        flip = torch.zeros_like(s8, dtype=torch.bool)
        flip[torch.arange(len(i), device=w.device), i] = True
        s8 = torch.where(flip & odd[:, None], -s8, s8)
        sg = s8.reshape(-1, sub)
    return (q * sg).reshape(rows, cols)
