#!/usr/bin/env python3
"""Convert the 2DSD DFlash drafter (safetensors + mask_embedding.pt) to a dflash-arch GGUF (Q8_0) for
cherry-inkling2-vulkan (LOG L-006 6B). Tensor names follow the stock drafter GGUF (blk.N.attn_q.weight ...),
plus the 2DSD extras (fc.weight, hidden_norm.weight, markov_w2.weight) and metadata key dflash.variant="2dsd".

usage: todsd_gguf.py <drafter dir> <out.gguf>
"""
import json, struct, sys, zipfile, os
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
    f = open(os.path.join(src, 'model.safetensors'), 'rb')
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

    # learned mask embedding: torch .pt, single tensor [2304]
    try:
        import torch
        tdata = torch.load(os.path.join(src, 'mask_embedding.pt'), map_location='cpu')
        if isinstance(tdata, dict):
            tdata = tdata[list(tdata.keys())[0]]
        mask = tdata.to(torch.float32).numpy().reshape(-1)
    except ImportError:
        zf = zipfile.ZipFile(os.path.join(src, 'mask_embedding.pt'))
        key = [z for z in zf.namelist() if z.endswith('/0')][-1]
        mask = bf16_to_f32(np.frombuffer(zf.read(key), dtype=np.uint16))
    assert mask.shape == (2304,), mask.shape

    layers = 5
    out = {}  # gguf name -> (dims file order [len, count], dtype, bytes)

    def add_q8(name, w):  # torch [out, in] -> gguf dims [in, out]; one q8_0 row per out-row, in-contiguous
        rows, cols = w.shape
        w = np.ascontiguousarray(w)
        data = bytearray()
        for r in range(rows):
            data += q8_0_row(w[r])
        out[name] = ([cols, rows], VQ8_0, bytes(data))

    def add_f32(name, v):
        out[name] = ([len(v)], VF32, np.asarray(v, dtype=np.float32).tobytes())

    for il in range(layers):
        s = f'layers.{il}.'
        add_f32(f'blk.{il}.attn_norm.weight', t(s + 'input_layernorm.weight'))
        add_q8(f'blk.{il}.attn_q.weight', t(s + 'self_attn.q_proj.weight'))
        add_q8(f'blk.{il}.attn_k.weight', t(s + 'self_attn.k_proj.weight'))
        add_q8(f'blk.{il}.attn_v.weight', t(s + 'self_attn.v_proj.weight'))
        add_q8(f'blk.{il}.attn_output.weight', t(s + 'self_attn.o_proj.weight'))
        add_f32(f'blk.{il}.attn_q_norm.weight', t(s + 'self_attn.q_norm.weight'))
        add_f32(f'blk.{il}.attn_k_norm.weight', t(s + 'self_attn.k_norm.weight'))
        add_f32(f'blk.{il}.ffn_norm.weight', t(s + 'post_attention_layernorm.weight'))
        add_q8(f'blk.{il}.ffn_gate.weight', t(s + 'mlp.gate_proj.weight'))
        add_q8(f'blk.{il}.ffn_up.weight', t(s + 'mlp.up_proj.weight'))
        add_q8(f'blk.{il}.ffn_down.weight', t(s + 'mlp.down_proj.weight'))
    add_f32('output_norm.weight', t('norm.weight'))
    add_f32('hidden_norm.weight', t('hidden_norm.weight'))
    add_q8('fc.weight', t('fc.weight'))                       # torch [2304, 11520] -> file [11520, 2304]
    add_f32('mask_embd.weight', mask)
    # markov_w1 stays BF16 (host-side gather in dspark_chain); markov_w2 device Q8_0 GEMV
    w1u16, shp = raw('markov_head.markov_w1.weight')          # torch [200058, 256]
    out['markov_w1.weight'] = ([256, shp[0]], VBF16, w1u16.tobytes())
    # markov_w2 rows are the vocab rows (rank contiguous): quantize as-is, dims [rank, vocab]
    w2 = np.ascontiguousarray(t('markov_head.markov_w2.weight'))  # [200058, 256]
    data = bytearray()
    for r in range(w2.shape[0]):
        data += q8_0_row(w2[r])
    out['markov_w2.weight'] = ([w2.shape[1], w2.shape[0]], VQ8_0, bytes(data))

    metal = []
    def M(k, ty, v, arr=None):
        metal.append(w_meta(k, ty, v, arr))
    M('general.architecture', 8, 'dflash')
    M('general.name', 8, '2dsd-dspark-drafter (converted)')
    M('general.alignment', 4, ALIGN)
    M('dflash.variant', 8, '2dsd')
    M('dflash.block_count', 10, layers)
    M('dflash.embedding_length', 10, 2304)
    M('dflash.feed_forward_length', 10, 9216)
    M('dflash.attention.head_count', 10, 24)
    M('dflash.attention.head_count_kv', 10, 8)
    M('dflash.attention.key_length', 10, 128)
    M('dflash.attention.layer_norm_rms_epsilon', 6, 1e-6)
    M('dflash.block_size', 10, 8)
    M('dflash.vocab_size', 10, 201024)
    M('dflash.vocab_size_unpadded', 10, 200058)
    M('dflash.dspark.markov_rank', 10, 256)
    M('dflash.attention.sliding_window', 10, 1024)
    M('dflash.attention.sliding_window_pattern', 9, [False] * layers, arr=7)
    # chronological visit indices of the loop-context taps (config target_layer_ids [2,31,36,41,46])
    M('dflash.target_layers', 9, [2, 31, 36, 41, 46], arr=10)
    nkv = 18  # the M() calls above, in order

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
