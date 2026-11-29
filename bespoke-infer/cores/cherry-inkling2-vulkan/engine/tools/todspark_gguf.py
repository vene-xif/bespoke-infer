#!/usr/bin/env python3
"""Convert a DSpark MTP drafter release (config.json + mtp.safetensors, e.g. intuit/Inkling-2-Mini-dspark)
to the stock dflash-arch Q8_0 GGUF consumed by cherry-inkling2-vulkan's dspark.rs (LOG L-016).

Tensor names follow the stock drafter GGUF (`dspark-Inkling-2-Mini-Q8_0.gguf`): backbone projections Q8_0,
norms/biases/fuse f32, and the chain-head trio (markov_w1, joint_proj.weight, dspark_hidden_out.weight) kept
raw BF16 (host gather / bf16 mmv paths in dspark.rs). GGUF dims are [in, out] (torch [out, in] reversed);
q8_0 rows are out-rows, in-contiguous (the L-006 6B root cause - do not flip).

usage: todspark_gguf.py <mtp dir> <out.gguf>
"""
import json, struct, sys, os
import numpy as np

VF32, VQ8_0, VBF16 = 0, 8, 30
ALIGN = 64


def enc_val(ty, v):
    if ty == 4: return struct.pack('<I', v)
    if ty == 6: return struct.pack('<f', v)
    if ty == 7: return struct.pack('<B', 1 if v else 0)
    if ty == 8:
        e = v.encode(); return struct.pack('<Q', len(e)) + e
    if ty == 10: return struct.pack('<Q', v)
    raise ValueError(ty)


def w_meta(k, ty, v, arr_ty=None):
    out = struct.pack('<Q', len(k)) + k.encode() + struct.pack('<I', ty)
    if ty == 9:
        out += struct.pack('<I', arr_ty) + struct.pack('<Q', len(v))
        for x in v:
            out += enc_val(arr_ty, x)
    else:
        out += enc_val(ty, v)
    return out


def bf16_to_f32(u16):
    return ((u16.astype(np.uint32) << 16).view(np.float32))


def q8_0_row(x):
    """quantize one contiguous row (len % 32 == 0): per block [f16 scale][32 x i8]."""
    assert len(x) % 32 == 0, len(x)
    blk = x.reshape(-1, 32)
    amax = np.abs(blk).max(axis=1)
    scale = (amax / 127.0).astype(np.float16)
    sf = scale.astype(np.float32)
    sf[sf == 0] = 1.0
    q = np.clip(np.rint(blk / sf[:, None]), -127, 127).astype(np.int8)
    out = bytearray()
    for i in range(len(scale)):
        out += scale[i].tobytes() + q[i].tobytes()
    return bytes(out)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(src, 'config.json')))
    mtp = cfg['mtp_config']
    assert mtp['num_hidden_layers'] == 3 and mtp['hidden_size'] == 2304 and mtp['intermediate_size'] == 9216 \
        and mtp['markov_rank'] == 256 and mtp['block_size'] == 8 and mtp['markov_head_type'] == 'rnn_hidden' \
        and mtp['sliding_window_size'] == 1024 and mtp['target_layer_ids'] == [5, 23, 41, 48] \
        and mtp['num_attention_heads'] == 24 and mtp['num_key_value_heads'] == 8, f'unexpected mtp_config {mtp}'
    n_layer = mtp['num_hidden_layers']
    local = set(mtp['local_layer_ids'])  # SWA layer ids -> sliding_window_pattern
    swa_pat = [i in local for i in range(n_layer)]

    f = open(os.path.join(src, 'mtp.safetensors'), 'rb')
    n = struct.unpack('<Q', f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n

    def raw(name):
        v = hdr[name]
        assert v['dtype'] == 'BF16', (name, v['dtype'])
        f.seek(base + v['data_offsets'][0])
        return np.frombuffer(f.read(v['data_offsets'][1] - v['data_offsets'][0]), dtype=np.uint16), v['shape']

    def t(name):
        a, shp = raw(name)
        return bf16_to_f32(a).reshape(shp)  # torch [out, in]

    out = {}  # gguf name -> (dims file order [in, out], dtype, bytes)

    def add_q8(name, w):  # torch [out, in] -> gguf dims [in, out]; one q8_0 row per out-row, in-contiguous
        rows, cols = w.shape
        w = np.ascontiguousarray(w)
        data = bytearray()
        for r in range(rows):
            data += q8_0_row(w[r])
        out[name] = ([cols, rows], VQ8_0, bytes(data))

    def add_f32(name, v):
        out[name] = ([len(v)] if v.ndim == 1 else list(v.shape), VF32, np.asarray(v, dtype=np.float32).tobytes())

    def add_bf16(src, name):  # raw BF16 passthrough, torch shape reversed for GGUF dims
        u16, shp = raw(src)
        out[name] = (list(reversed(shp)), VBF16, u16.tobytes())

    add_f32('dspark_fuse.weight', t('fuse_weight'))
    add_f32('mask_embd.weight', t('mask_embed').reshape(-1))
    add_f32('output_norm.weight', t('norm.weight').reshape(-1))
    for il in range(n_layer):
        s = f'layers.{il}.'
        add_f32(f'blk.{il}.attn_norm.weight', t(s + 'input_layernorm.weight').reshape(-1))
        add_f32(f'blk.{il}.dflare_norm.weight', t(s + 'dflare_norm.weight').reshape(-1))
        add_f32(f'blk.{il}.ffn_norm.weight', t(s + 'post_attention_layernorm.weight').reshape(-1))
        add_q8(f'blk.{il}.attn_q.weight', t(s + 'self_attn.q_proj.weight'))
        add_q8(f'blk.{il}.attn_k.weight', t(s + 'self_attn.k_proj.weight'))
        add_q8(f'blk.{il}.attn_v.weight', t(s + 'self_attn.v_proj.weight'))
        add_q8(f'blk.{il}.attn_k_ctx.weight', t(s + 'self_attn.k_proj_ctx.weight'))
        add_q8(f'blk.{il}.attn_v_ctx.weight', t(s + 'self_attn.v_proj_ctx.weight'))
        add_q8(f'blk.{il}.attn_output.weight', t(s + 'self_attn.o_proj.weight'))
        add_f32(f'blk.{il}.attn_q_norm.weight', t(s + 'self_attn.q_norm.weight').reshape(-1))
        add_f32(f'blk.{il}.attn_k_norm.weight', t(s + 'self_attn.k_norm.weight').reshape(-1))
        add_f32(f'blk.{il}.attn_k_ctx_norm.weight', t(s + 'self_attn.k_norm_ctx.weight').reshape(-1))
        add_q8(f'blk.{il}.ffn_gate.weight', t(s + 'mlp.gate_proj.weight'))
        add_q8(f'blk.{il}.ffn_up.weight', t(s + 'mlp.up_proj.weight'))
        add_q8(f'blk.{il}.ffn_down.weight', t(s + 'mlp.down_proj.weight'))
    # RNN chain head
    add_f32('dspark_norm.weight', t('markov_head.dflare_norm.weight').reshape(-1))
    add_bf16('markov_head.rnn_proj.weight', 'joint_proj.weight')  # torch [768, 5120] -> GGUF [5120, 768]
    add_f32('joint_proj.bias', t('markov_head.rnn_proj.bias').reshape(-1))
    add_bf16('markov_head.hidden_out.weight', 'dspark_hidden_out.weight')  # torch [2304, 256] -> GGUF [256, 2304]
    add_f32('dspark_hidden_out.bias', t('markov_head.hidden_out.bias').reshape(-1))
    add_bf16('markov_head.markov_w1.weight', 'markov_w1.weight')  # torch [201024, 256] -> GGUF [256, 201024]

    metal = []
    def M(k, ty, v, arr=None):
        metal.append(w_meta(k, ty, v, arr))
    M('general.architecture', 8, 'dflash')
    M('general.type', 8, 'model')
    M('general.name', 8, 'Inkling-2-Mini-dspark-intuit')
    M('general.size_label', 8, '318M')
    M('general.alignment', 4, ALIGN)
    M('dflash.block_count', 10, n_layer)
    M('dflash.context_length', 10, mtp['max_position_embeddings'])
    M('dflash.embedding_length', 10, mtp['hidden_size'])
    M('dflash.feed_forward_length', 10, mtp['intermediate_size'])
    M('dflash.attention.head_count', 10, mtp['num_attention_heads'])
    M('dflash.attention.head_count_kv', 10, mtp['num_key_value_heads'])
    M('dflash.rope.freq_base', 6, mtp['rope_theta'])
    M('dflash.attention.layer_norm_rms_epsilon', 6, mtp['rms_norm_eps'])
    M('dflash.attention.key_length', 10, mtp['head_dim'])
    M('dflash.attention.value_length', 10, mtp['head_dim'])
    M('dflash.vocab_size', 10, 201024)
    M('dflash.vocab_size_unpadded', 10, 200058)
    M('dflash.block_size', 10, mtp['block_size'])
    M('dflash.target_layers', 9, mtp['target_layer_ids'], arr=10)
    M('dflash.dspark.markov_rank', 10, mtp['markov_rank'])
    M('dflash.sample_from_anchor', 7, False)
    M('dflash.has_confidence_head', 7, False)
    M('dflash.attention.causal', 7, False)
    M('dflash.attention.sliding_window', 10, mtp['sliding_window_size'])
    M('dflash.attention.sliding_window_pattern', 9, swa_pat, arr=7)
    M('dflash.rope.dimension_count', 10, mtp['head_dim'])
    M('dflash.final_logit_softcapping', 6, cfg['text_config']['final_logit_softcapping'])
    nkv = len(metal)

    names = list(out.keys())
    head = struct.pack('<4sI', b'GGUF', 3) + struct.pack('<Q', len(names)) + struct.pack('<Q', nkv)

    infos = b''
    off = 0
    body = bytearray()
    for n in names:
        dims, dt, data = out[n]
        infos += struct.pack('<Q', len(n)) + n.encode() + struct.pack('<I', len(dims))
        for d in dims:
            infos += struct.pack('<Q', d)
        infos += struct.pack('<I', dt) + struct.pack('<Q', off)
        body += data
        body += b'\0' * ((-len(body)) % ALIGN)
        off = len(body)

    pre = head + b''.join(metal) + infos
    pre += b'\0' * ((-len(pre)) % ALIGN)
    with open(dst, 'wb') as fo:
        fo.write(pre)
        fo.write(body)
    print(f'wrote {dst}: {len(names)} tensors, {os.path.getsize(dst)} bytes')


main()
