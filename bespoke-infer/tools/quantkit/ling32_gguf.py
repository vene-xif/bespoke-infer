"""Ling-3.2-air -> GGUF with llama.cpp's Q4_K_M type rules (no imatrix), and a reader that serves the GGUF back to the
layer-streamed harness. Plan: bespoke-infer/cores/vene-ling32-cuda/plans/ling32-core.md (D2, D3).

Source: the FP8 checkpoint, dequantized exactly in F32 (`Checkpoint.get_f32`) and encoded by `kquants` (byte-identical
to ggml's reference quantizers). Tensor names stay HF names; routed experts are stacked per layer and projection as
one 3-D tensor `model.layers.{i}.mlp.experts.{gate,up,down}_proj.weight` [512, out, in] (GGUF ne = [in, out, 512]).

Q4_K_M rules (llama.cpp `llama_tensor_get_type_impl`, ftype MOSTLY_Q4_K_M, n_expert = 512, not Falcon), mapped onto
Ling's tensors via llama.cpp's own categories for Kimi-Linear (KDA) and DeepSeek-2 (MLA):
- default Q4_K for every 2-D (and 3-D expert) weight; `lm_head` (OUTPUT) Q6_K; `word_embeddings` BF16 (plan D8;
  llama.cpp would use Q4_K);
- attn_v-like (KDA `v_proj` = attn_v, MLA `kv_b_proj` = attn_kv_b; 43 tensors in file order): Q6_K when
  use_more_bits(i_attention_wv, 43);
- FFN_DOWN (dense `mlp.down_proj`, `shared_experts.down_proj`, routed experts' down): Q6_K when
  use_more_bits(layer, n_layer_all = 43); use_more_bits(i, n) = i < n/8 || i >= 7n/8 || (i - n/8) % 3 == 2;
- not quantized (F32): 1-D tensors (norms, `A_log`, `dt_bias`, `expert_bias`), the router `mlp.gate.weight`
  (ffn_gate_inp), the short convolutions (ssm_conv1d).
"""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import kquants as K
from .ling32 import PFX, Checkpoint

ARCH = "ling32"
F32, BF16, Q4K, Q6K, Q80 = "F32", "BF16", "Q4_K", "Q6_K", "Q8_0"


def use_more_bits(i: int, n: int) -> bool:
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


def _layer(name: str) -> int | None:
    m = re.match(r"model\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


# bq4km: bartowski's Ling-3.2-air Q4_K_M layout (llama.cpp b12600, imatrix) within the engine's types: every dense /
# attention matrix and the head at Q8_0; routed experts Q4_K, with layers 2-10 and 41 entirely Q6_K (bartowski: up and down
# Q6_K on 2-10, Q8_0 on 41; the engine needs gate and up of a layer in one type) and down Q6_K on 31, 32, 35 (bartowski:
# Q5_K, Q5_K, Q6_K); imatrix-weighted Q4_K / Q6_K (bartowski's imatrix, chat / tool / reasoning calibration).
BQ_ALL6 = set(range(2, 11)) | {41}
BQ_DOWN6 = {31, 32, 35}


def plan(ck: Checkpoint, recipe: str = "q4km") -> list[dict]:
    """Ordered tensor list: {name, type, shape (logical, numpy order), src (checkpoint names; experts: a pattern)}."""
    cfg = ck.cfg
    n_all = cfg.num_hidden_layers + cfg.num_nextn_predict_layers
    E = cfg.num_experts
    names = [n for n in ck.names("") if not n.startswith("model.visual") and not n.startswith("linear_proj")]
    expert_re = re.compile(r"(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(\w+)\.weight$")
    stacked: dict[str, list] = {}
    order: list[str] = []
    for n in names:
        m = expert_re.match(n)
        if m:
            key = f"{m.group(1)}.{m.group(3)}.weight"
            if key not in stacked:
                stacked[key] = []
                order.append(key)
            continue
        order.append(n)

    pos = {n: k for k, n in enumerate(order)}

    def sort_key(n):
        li = _layer(n)
        return (-1 if n.startswith(f"{PFX}word_embeddings") else 1000 if li is None else li, pos[n])

    order.sort(key=sort_key)
    out, i_wv = [], 0
    for n in order:
        if n in stacked:
            src = n.replace(".experts.", ".experts.{e}.")
            shp0 = ck.shape(src.format(e=0))
            shape = (E,) + shp0
        else:
            src = n
            shape = ck.shape(n)
        li = _layer(n)
        if recipe == "bq4km":
            if len(shape) == 1 or n.endswith("mlp.gate.weight") or "conv1d" in n:
                t = F32
            elif n == f"{PFX}word_embeddings.weight":
                t = BF16
            elif n in stacked:
                t = Q6K if (li in BQ_ALL6 or (li in BQ_DOWN6 and n.endswith("down_proj.weight"))) else Q4K
            else:
                t = Q80
            out.append({"name": n, "type": t, "shape": shape, "src": src, "stacked": n in stacked})
            continue
        if len(shape) == 1 or n.endswith("mlp.gate.weight") or "conv1d" in n:
            t = F32
        elif n == "lm_head.weight":
            t = Q6K
        elif n == f"{PFX}word_embeddings.weight":
            t = BF16  # plan D8 (owner 2026-11-23): exact, a row lookup in host RAM
        elif n.endswith("attention.v_proj.weight") or n.endswith("attention.kv_b_proj.weight"):
            t = Q6K if use_more_bits(i_wv, 43) else Q4K
            i_wv += 1
        elif n.endswith("down_proj.weight"):
            t = Q6K if use_more_bits(li, n_all) else Q4K
        else:
            t = Q4K
        if t in (Q4K, Q6K) and shape[-1] % K.QK_K:
            raise ValueError(f"{n}: row length {shape[-1]} not a multiple of 256")
        out.append({"name": n, "type": t, "shape": shape, "src": src, "stacked": n in stacked})
    assert recipe == "bq4km" or i_wv == 43, i_wv
    return out


def _nbytes(t: dict) -> int:
    shape = t["shape"]
    rows = int(np.prod(shape[:-1]))
    if t["type"] == F32:
        return rows * shape[-1] * 4
    if t["type"] == BF16:
        return rows * shape[-1] * 2
    if t["type"] == Q80:
        return rows * shape[-1] // 32 * K.Q80_BYTES
    per = K.Q4K_BYTES if t["type"] == Q4K else K.Q6K_BYTES
    return rows * shape[-1] // K.QK_K * per


def _byte_shape(t: dict) -> tuple:
    if t["type"] == F32:
        return t["shape"]
    if t["type"] == BF16:
        return tuple(t["shape"][:-1]) + (t["shape"][-1] * 2,)
    if t["type"] == Q80:
        return tuple(t["shape"][:-1]) + (t["shape"][-1] // 32 * K.Q80_BYTES,)
    per = K.Q4K_BYTES if t["type"] == Q4K else K.Q6K_BYTES
    return tuple(t["shape"][:-1]) + (t["shape"][-1] // K.QK_K * per,)


def _encode(t: dict, w: torch.Tensor, qw: torch.Tensor | None = None) -> np.ndarray:
    """w [rows, cols] F32 on the GPU -> numpy bytes / F32 in the tensor's byte shape. qw: importance weights ([cols] or
    [rows, cols]) for the K-quants."""
    if t["type"] == F32:
        return w.float().cpu().numpy()
    if t["type"] == BF16:
        return w.to(torch.bfloat16).cpu().view(torch.uint8).numpy()
    if t["type"] == Q80:
        return K.encode_q8_0(w).cpu().numpy()
    enc = K.encode_q4_K if t["type"] == Q4K else K.encode_q6_K
    return enc(w, qw).cpu().numpy()


class Imatrix:
    """llama.cpp imatrix GGUF (in_sum2 / counts): per-column mean squared activations, per expert for stacked experts."""
    LC = {"gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps"}

    def __init__(self, path: str):
        import gguf
        r = gguf.GGUFReader(path)
        self.t = {x.name: x for x in r.tensors}

    def experts(self, hf_name: str, n_exp: int) -> np.ndarray | None:
        """[n_exp, cols] for 'model.layers.{i}.mlp.experts.{proj}.weight' (experts that never fired: the layer mean)."""
        m = re.match(r"model\.layers\.(\d+)\.mlp\.experts\.(\w+)\.weight$", hf_name)
        if not m:
            return None
        key = f"blk.{m.group(1)}.{self.LC[m.group(2)]}.weight"
        if key + ".in_sum2" not in self.t:
            return None
        s2 = np.array(self.t[key + ".in_sum2"].data, dtype=np.float64).reshape(n_exp, -1)
        cnt = np.array(self.t[key + ".counts"].data, dtype=np.float64).reshape(n_exp)
        v = np.zeros_like(s2)
        live = cnt > 0
        v[live] = s2[live] / cnt[live, None]
        if (~live).any():
            v[~live] = v[live].mean(0) if live.any() else 1.0
        return v.astype(np.float32)


def write(model: str, out_dir: str, chunk_experts: int = 32, recipe: str = "q4km", imatrix: str | None = None,
          fname: str = "Ling-3.2-air-Q4_K_M.gguf") -> dict:
    import gguf
    ck = Checkpoint(model)
    tensors = plan(ck, recipe)
    imx = Imatrix(imatrix) if imatrix else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / fname
    w = gguf.GGUFWriter(str(path), ARCH)
    w.add_string("general.name", "Ling-3.2-air")
    w.add_string("general.quantized_by", f"bespoke quantkit (ling32_gguf.py): recipe {recipe}, imatrix "
                                         f"{Path(imatrix).name if imatrix else 'none'}, BF16 embedding (plan D8)")
    w.add_string(f"{ARCH}.kda_gate", "softplus")  # plan D7: g = -exp(A_log) * softplus(f + dt_bias)
    w.add_string(f"{ARCH}.config_json", (Path(model) / "config.json").read_text())
    w.add_string(f"{ARCH}.tensor_layout", "HF names; routed experts stacked per layer/projection [512, out, in]")
    gt = {Q4K: gguf.GGMLQuantizationType.Q4_K, Q6K: gguf.GGMLQuantizationType.Q6_K,
          BF16: gguf.GGMLQuantizationType.BF16, Q80: gguf.GGMLQuantizationType.Q8_0}
    for t in tensors:
        if t["type"] == F32:
            w.add_tensor_info(t["name"], t["shape"], np.dtype(np.float32), _nbytes(t))
        else:
            w.add_tensor_info(t["name"], _byte_shape(t), np.dtype(np.uint8), _nbytes(t), raw_dtype=gt[t["type"]])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    t0 = time.time()
    stats: dict[str, int] = {}
    for k, t in enumerate(tensors):
        if t["stacked"]:
            E = t["shape"][0]
            iv = imx.experts(t["name"], E) if imx is not None else None
            parts = []
            for s in range(0, E, chunk_experts):
                ws = torch.stack([ck.get_f32(t["src"].format(e=e)) for e in range(s, min(s + chunk_experts, E))])
                n_, r_, c_ = ws.shape
                qw = None
                if iv is not None:
                    qw = torch.from_numpy(iv[s:s + n_]).to(ws.device)[:, None, :].expand(n_, r_, c_).reshape(n_ * r_, c_)
                parts.append(_encode(t, ws.reshape(n_ * r_, c_), qw).reshape((n_, r_) + _byte_shape(t)[2:]))
            data = np.concatenate(parts, 0)
        else:
            wt = ck.get_f32(t["src"])
            data = _encode(t, wt.reshape(-1, wt.shape[-1]) if wt.dim() > 1 else wt[None]).reshape(_byte_shape(t))
        assert data.nbytes == _nbytes(t), (t["name"], data.nbytes, _nbytes(t))
        w.write_tensor_data(data)
        stats[t["type"]] = stats.get(t["type"], 0) + data.nbytes
        if t["stacked"] or k % 50 == 0:
            print(f"{time.time() - t0:7.1f}s {k + 1}/{len(tensors)} {t['name']} {t['type']} {t['shape']}", flush=True)
    w.close()
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
              "generation_config.json", "special_tokens_map.json"):
        if (Path(model) / f).exists():
            shutil.copy(Path(model) / f, out / f)
    manifest = {"file": str(path), "bytes": path.stat().st_size, "bytes_by_type": stats, "seconds": time.time() - t0,
                "tensors": [{k: v for k, v in t.items() if k in ("name", "type", "shape")} for t in tensors]}
    json.dump(manifest, open(out / "quant-manifest.json", "w"), indent=1)
    return {k: manifest[k] for k in ("file", "bytes", "bytes_by_type", "seconds")}


class GGUFCheckpoint(Checkpoint):
    """The Q4_K_M GGUF served through the Checkpoint interface (weights dequantized to F32 / BF16 on the GPU), so the
    reference harness runs the quantized model exactly as stored. Config / remote code come from the FP8 checkpoint
    directory (same architecture)."""

    def __init__(self, gguf_path: str | Path, model: str | Path, device: str = "cuda", only: str | None = None,
                 kda_gate: str = "softplus"):
        """only: a regex; tensors whose (per-expert) name matches come from the GGUF, all others from the FP8
        checkpoint (ablations: which group carries the quantization loss)."""
        import gguf
        super().__init__(model, device, kda_gate)
        self.only = re.compile(only) if only else None
        self.reader = gguf.GGUFReader(str(gguf_path))
        self.t = {t.name: t for t in self.reader.tensors}
        self.map = {}
        exp = re.compile(r"(model\.layers\.\d+\.mlp\.experts)\.(\w+)\.weight$")
        for n, t in self.t.items():
            m = exp.match(n)
            if m:
                for e in range(int(t.shape[-1])):
                    self.map[f"{m.group(1)}.{e}.{m.group(2)}.weight"] = n
            else:
                self.map[n] = n

    def _src(self, name: str) -> bool:
        return self.only is not None and not self.only.search(name)

    def is_fp8(self, name: str) -> bool:
        return self._src(name) and Checkpoint.is_fp8(self, name)

    def raw(self, name: str) -> torch.Tensor:
        if self._src(name):
            return Checkpoint.raw(self, name)
        return self.get_f32(name).cpu()

    def get_f32(self, name: str) -> torch.Tensor:
        import gguf
        if self._src(name):
            return Checkpoint.get_f32(self, name)
        tn = self.map[name]
        t = self.t[tn]
        data = t.data
        if tn != name:  # one expert of a stacked tensor
            e = int(re.search(r"\.experts\.(\d+)\.", name).group(1))
            data = data[e]
        cols = int(t.shape[0])
        x = torch.from_numpy(np.ascontiguousarray(data)).to(self.device)
        if t.tensor_type == gguf.GGMLQuantizationType.F32:
            return x.float()
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            return x.contiguous().view(torch.bfloat16).float().reshape(tuple(int(d) for d in reversed(t.shape)))
        x2 = x.reshape(-1, x.shape[-1])
        dec = {gguf.GGMLQuantizationType.Q4_K: K.decode_q4_K, gguf.GGMLQuantizationType.Q6_K: K.decode_q6_K,
               gguf.GGMLQuantizationType.Q8_0: K.decode_q8_0}[t.tensor_type]
        y = dec(x2, cols)
        lead = tuple(int(s) for s in reversed(t.shape[1:]))
        if tn != name:
            lead = lead[1:]
        return y.reshape(lead + (cols,))

    def get(self, name: str) -> torch.Tensor:
        if self._src(name):
            return Checkpoint.get(self, name)
        y = self.get_f32(name)
        t = self.t[self.map[name]]
        import gguf
        if t.tensor_type == gguf.GGMLQuantizationType.F32 and name.endswith(("A_log", "dt_bias", "expert_bias",
                                                                              "mlp.gate.weight")):
            return y.cpu()  # kept F32 in the reference too
        return y.to(torch.bfloat16).cpu()

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.map if n.startswith(prefix))
