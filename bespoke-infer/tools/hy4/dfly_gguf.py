"""Hy4-Flash DFly2 drafter → GGUF for vene-hy4-cuda (bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md P4 step 1).

Reads `model.dfly_layers.*` from Tencent's BF16 checkpoint (87 tensors, one shard) and writes `dfly.gguf`:
matrices Q8_0 (the quant kit's encoder, byte-identical to ggml's quantize_row_q8_0_ref), norms / gates / sinks F32.
kv_b [H (192 + 256), 512] is split like the target's MLA layers: attn_k_b [H][512][192] (W_kb transposed per head),
attn_v_b [H][256][512]. The confidence head is kept (F32) for a later early-stop rule.

    python -m tools.hy4.dfly_gguf --model /mnt/chonker/gguf/Hy4-flash/bf16 --out DIR/dfly.gguf
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantkit import kquants as K  # noqa: E402

H, NOPE, V, KL = 32, 192, 256, 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import gguf
    idx = json.load(open(Path(a.model) / "model.safetensors.index.json"))["weight_map"]
    names = sorted(k for k in idx if k.startswith("model.dfly_layers."))
    files = {}

    def get(k):
        fn = idx[k]
        if fn not in files:
            files[fn] = safe_open(str(Path(a.model) / fn), "pt")
        return files[fn].get_tensor(k).float()

    w = gguf.GGUFWriter(a.out, "hy_v4_dfly")
    cfg = json.load(open(Path(a.model) / "config.json"))
    nl = cfg["dfly_num_hidden_layers"]
    w.add_uint32("hy_v4_dfly.block_count", nl)
    w.add_array("hy_v4_dfly.target_layers", [int(x) for x in cfg["dfly_target_kv_layers"]])
    w.add_array("hy_v4_dfly.index_layers", [int(x) for x in cfg["dfly_target_index_layer"]])
    w.add_uint32("hy_v4_dfly.mask_token_id", cfg["dfly_mask_token_id"])
    w.add_uint32("hy_v4_dfly.num_speculative", cfg["speculative_config"]["num_speculative_tokens"])

    def q8(name, t):
        t = t.contiguous()
        b = K.encode_q8_0(t.reshape(-1, t.shape[-1])).numpy()
        w.add_tensor(name, b.reshape(tuple(t.shape[:-1]) + (t.shape[-1] // 32 * K.Q80_BYTES,)), raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    def f32(name, t):
        w.add_tensor(name, t.contiguous().numpy().astype(np.float32))

    P = "model.dfly_layers."
    for i in range(nl):
        p = f"{P}{i}."
        o = f"dfly.{i}."
        f32(o + "attn_norm.weight", get(p + "input_layernorm.weight"))
        f32(o + "ffn_norm.weight", get(p + "post_attention_layernorm.weight"))
        f32(o + "attn_q_a_norm.weight", get(p + "self_attn.q_a_layernorm.weight"))
        f32(o + "attn_kv_a_norm.weight", get(p + "self_attn.kv_a_layernorm.weight"))
        f32(o + "attn_sinks.weight", get(p + "self_attn.learnable_sink_param"))
        f32(o + "post_attention_norm.weight", get(p + "self_attn.post_proj_norm.weight"))
        q8(o + "attn_q_a.weight", get(p + "self_attn.q_a_proj.weight"))
        q8(o + "attn_q_b.weight", get(p + "self_attn.q_b_proj.weight"))
        q8(o + "attn_kv_a_mqa.weight", get(p + "self_attn.kv_a_proj_with_mqa.weight"))
        q8(o + "attn_gate.weight", get(p + "self_attn.linear_gate.weight"))
        q8(o + "attn_output.weight", get(p + "self_attn.o_proj.weight"))
        kvb = get(p + "self_attn.kv_b_proj.weight").reshape(H, NOPE + V, KL)
        q8(o + "attn_k_b.weight", kvb[:, :NOPE, :].transpose(1, 2).contiguous())   # [H][512][192]
        q8(o + "attn_v_b.weight", kvb[:, NOPE:, :].contiguous())                    # [H][256][512]
        q8(o + "ffn_gate.weight", get(p + "mlp.gate_proj.weight"))
        q8(o + "ffn_up.weight", get(p + "mlp.up_proj.weight"))
        q8(o + "ffn_down.weight", get(p + "mlp.down_proj.weight"))
    f32("dfly.final_norm.weight", get(P + "final_norm.weight"))
    f32("dfly.fusion.enorm.weight", get(P + "mtp_fusion.enorm.weight"))
    f32("dfly.fusion.hnorm.weight", get(P + "mtp_fusion.hnorm.weight"))
    f32("dfly.fusion.gate.weight", get(P + "mtp_fusion.gate"))
    q8("dfly.fusion.eh_proj.weight", get(P + "mtp_fusion.eh_proj.weight"))
    f32("dfly.corr.hidden_norm.weight", get(P + "hidden_correction.hidden_norm.weight"))
    f32("dfly.corr.embed_norm.weight", get(P + "hidden_correction.embed_norm.weight"))
    q8("dfly.corr.gate.weight", get(P + "hidden_correction.gate_proj.weight"))
    q8("dfly.corr.up.weight", get(P + "hidden_correction.up_proj.weight"))
    q8("dfly.corr.down.weight", get(P + "hidden_correction.down_proj.weight"))
    f32("dfly.conf.weight", get(P + "confidence_head.proj.weight"))
    f32("dfly.conf.bias", get(P + "confidence_head.proj.bias"))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", a.out, Path(a.out).stat().st_size / 1e9, "GB")


if __name__ == "__main__":
    main()
