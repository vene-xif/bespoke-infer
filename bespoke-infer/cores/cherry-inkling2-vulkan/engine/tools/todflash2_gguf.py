#!/usr/bin/env python3
"""Convert the DFlash-2 draft checkpoint (model.safetensors + config.json) to a
dflash-arch GGUF for cherry-inkling2-vulkan.

Implements docs/plans/inkling2-dflash2.md §4.1 (metadata) and §4.2 (tensors).
Conventions are the load-bearing ones from todspark_gguf.py / todsd_gguf.py:
GGUF dims are fastest-first ([in, out] for linears), Q8_0 rows are out-rows with
in-contiguous blocks, norms/base kernels are F32, everything is 64-byte aligned.

usage: todsflash2_gguf.py <model dir> <out.gguf> [--codebooks q8_0|f16] [--check] [--tol T]

Note: plan G1's 5e-3 per-tensor gate is below the intrinsic Q8_0 round-trip
error of this checkpoint (max 7.891e-3 on selector.successor.weight). --check
enforces 5e-3 by default and reports all violations; use --tol 8e-3 to run the
gate at the measured Q8_0 noise floor. F16 codebooks pass at 8e-3.
"""
import argparse
import json
import os
import struct

import numpy as np

VF32, VF16, VQ8_0 = 0, 1, 8
ALIGN = 64
LAYERS = 5
V_PAD, V_VALID = 201024, 200058
D, F, QH, KVH, DH = 2304, 6912, 32, 8, 128


def enc_val(ty, v):
    if ty == 4:
        return struct.pack('<I', v)
    if ty == 6:
        return struct.pack('<f', v)
    if ty == 7:
        return struct.pack('<B', 1 if v else 0)
    if ty == 8:
        e = v.encode('utf-8')
        return struct.pack('<Q', len(e)) + e
    if ty == 10:
        return struct.pack('<Q', v)
    raise ValueError(f'bad metadata scalar type {ty}')


def w_meta(k, ty, v, arr_ty=None):
    out = struct.pack('<Q', len(k)) + k.encode('utf-8') + struct.pack('<I', ty)
    if ty == 9:
        out += struct.pack('<I', arr_ty) + struct.pack('<Q', len(v))
        for x in v:
            out += enc_val(arr_ty, x)
    else:
        out += enc_val(ty, v)
    return out


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def quant_q8_0(w):
    """Rows out, columns in; each 32-element block is [f16 scale][32 x i8]."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 32 == 0, (rows, cols)
    nb = cols // 32
    blk = w.reshape(rows, nb, 32)
    scale = (np.abs(blk).max(axis=2) / 127.0).astype(np.float16)
    sf = scale.astype(np.float32)
    sf[sf == 0] = 1.0
    q = np.clip(np.rint(blk / sf[:, :, None]), -127, 127).astype(np.int8)
    out = np.empty((rows, nb, 34), dtype=np.uint8)
    out[:, :, :2] = scale.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:] = q.view(np.uint8).reshape(rows, nb, 32)
    return out.tobytes()


def dequant_q8_0(raw, rows, cols):
    assert cols % 32 == 0
    nb = cols // 32
    a = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 34)
    sc = np.ascontiguousarray(a[:, :, :2]).view(np.float16).astype(np.float32).reshape(rows, nb)
    q = np.ascontiguousarray(a[:, :, 2:]).view(np.int8).reshape(rows, nb, 32)
    return (q * sc[:, :, None]).astype(np.float32).reshape(rows, cols)


class SafeTensors:
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def f32(self, name):
        v = self.hdr[name]
        if v['dtype'] != 'BF16':
            raise ValueError(f'{name}: expected BF16, got {v["dtype"]}')
        a, b = v['data_offsets']
        self.f.seek(self.base + a)
        u16 = np.frombuffer(self.f.read(b - a), dtype=np.uint16)
        return bf16_to_f32(u16).reshape(v['shape'])

    def close(self):
        self.f.close()


def tensor_spec(codebooks):
    """(gguf name, safetensors name, gguf dims, gguf dtype, source shape)."""
    spec = []

    def add(name, src, dims, dt, shape):
        spec.append((name, src, tuple(dims), dt, tuple(shape)))

    add('fc.weight', 'fc.weight', (9216, D), VQ8_0, (D, 9216))
    add('hidden_norm.weight', 'hidden_norm.weight', (D,), VF32, (D,))
    add('output_norm.weight', 'norm.weight', (D,), VF32, (D,))
    cb_dt = VQ8_0 if codebooks == 'q8_0' else VF16
    add('selector.hidden.weight', 'candidate_selector.hidden_projection.weight',
        (D, 256), VQ8_0, (256, D))
    add('selector.predecessor.weight', 'candidate_selector.predecessor_codebook',
        (256, V_PAD), cb_dt, (V_PAD, 256))
    add('selector.successor.weight', 'candidate_selector.successor_codebook',
        (256, V_PAD), cb_dt, (V_PAD, 256))

    lin = [
        ('attn_q', 'self_attn.q_proj.weight', (2304, 4096), (4096, 2304)),
        ('attn_k', 'self_attn.k_proj.weight', (2304, 1024), (1024, 2304)),
        ('attn_v', 'self_attn.v_proj.weight', (2304, 1024), (1024, 2304)),
        ('attn_output', 'self_attn.o_proj.weight', (4096, 2304), (2304, 4096)),
        ('ffn_gate', 'mlp.gate_proj.weight', (2304, F), (F, 2304)),
        ('ffn_up', 'mlp.up_proj.weight', (2304, F), (F, 2304)),
        ('ffn_down', 'mlp.down_proj.weight', (F, 2304), (2304, F)),
        ('attn_conv', 'attention_conv.kernel_projection.weight', (2304, 576), (576, 2304)),
        ('ffn_conv', 'mlp_conv.kernel_projection.weight', (2304, 576), (576, 2304)),
    ]
    norms = [
        ('attn_norm', 'input_layernorm.weight', (D,), (D,)),
        ('ffn_norm', 'post_attention_layernorm.weight', (D,), (D,)),
        ('attn_q_norm', 'self_attn.q_norm.weight', (DH,), (DH,)),
        ('attn_k_norm', 'self_attn.k_norm.weight', (DH,), (DH,)),
    ]
    bases = [
        ('attn_conv_base', 'attention_conv.base_kernel', (D, 2, 2), (2, 2, D)),
        ('ffn_conv_base', 'mlp_conv.base_kernel', (D, 2, 2), (2, 2, D)),
    ]
    for l in range(LAYERS):
        p = f'layers.{l}.'
        b = f'blk.{l}.'
        for n, src, dims, shape in lin:
            add(b + n + '.weight', p + src, dims, VQ8_0, shape)
        for n, src, dims, shape in norms:
            add(b + n + '.weight', p + src, dims, VF32, shape)
        for n, src, dims, shape in bases:
            add(b + n + '.weight', p + src, dims, VF32, shape)
    return spec


def metadata():
    return [
        ('general.architecture', 8, 'dflash'),
        ('general.name', 8, 'Inkling-2-Mini-dflash2'),
        ('general.size_label', 8, '495M'),
        ('general.alignment', 4, ALIGN),
        ('dflash.variant', 8, 'dflash2'),
        ('dflash.block_count', 10, LAYERS),
        ('dflash.embedding_length', 10, D),
        ('dflash.feed_forward_length', 10, F),
        ('dflash.attention.head_count', 10, QH),
        ('dflash.attention.head_count_kv', 10, KVH),
        ('dflash.attention.key_length', 10, DH),
        ('dflash.attention.value_length', 10, DH),
        ('dflash.attention.layer_norm_rms_epsilon', 6, 1e-6),
        ('dflash.attention.causal', 7, False),
        ('dflash.attention.sliding_window', 10, 2048),
        ('dflash.attention.sliding_window_pattern', 9, [True] * LAYERS, 7),
        ('dflash.rope.freq_base', 6, 10000.0),
        ('dflash.rope.dimension_count', 10, DH),
        ('dflash.vocab_size', 10, V_PAD),
        ('dflash.vocab_size_unpadded', 10, V_VALID),
        ('dflash.block_size', 10, 8),
        ('dflash.target_layers', 9, [5, 23, 41, 48], 10),
        ('dflash.conv_kernel_size', 10, 2),
        ('dflash.conv_group_size', 10, 16),
        ('dflash.selector.rank', 10, 256),
        ('dflash.selector.top_k', 10, 16),
        ('dflash.selector.softcap_mode', 8, 'after_correction'),
        ('dflash.final_logit_softcapping', 6, 30.0),
        ('dflash.mask_token_id', 10, 200056),
    ]


def read_gguf(path):
    """Return (metadata dict, {name: (dims, dtype, absolute offset)}, whole file as bytes)."""
    with open(path, 'rb') as f:
        blob = f.read()
    magic, ver = struct.unpack_from('<4sI', blob, 0)
    assert magic == b'GGUF' and ver == 3, (magic, ver)
    nt, nkv = struct.unpack_from('<QQ', blob, 8)
    o = 24
    meta = {}

    def rd(ty):
        nonlocal o
        if ty == 8:
            n = struct.unpack_from('<Q', blob, o)[0]
            o += 8
            v = blob[o:o + n].decode('utf-8')
            o += n
            return v
        if ty == 9:
            at, n = struct.unpack_from('<IQ', blob, o)
            o += 12
            return [rd(at) for _ in range(n)]
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[ty]
        b = blob[o:o + sz]
        o += sz
        if ty in (4, 5, 10, 11, 0, 1, 2, 3):
            return int.from_bytes(b, 'little')
        if ty == 6:
            return struct.unpack('<f', b)[0]
        if ty == 7:
            return bool(b[0])
        if ty == 12:
            return struct.unpack('<d', b)[0]
        raise ValueError(ty)

    for _ in range(nkv):
        n = struct.unpack_from('<Q', blob, o)[0]
        o += 8
        k = blob[o:o + n].decode('utf-8')
        o += n
        ty = struct.unpack_from('<I', blob, o)[0]
        o += 4
        meta[k] = rd(ty)
    align = meta.get('general.alignment', 32)
    infos = {}
    for _ in range(nt):
        n = struct.unpack_from('<Q', blob, o)[0]
        o += 8
        name = blob[o:o + n].decode('utf-8')
        o += n
        nd = struct.unpack_from('<I', blob, o)[0]
        o += 4
        dims = struct.unpack_from('<' + 'Q' * nd, blob, o)
        o += 8 * nd
        dt, off = struct.unpack_from('<IQ', blob, o)
        o += 12
        infos[name] = (tuple(dims), dt, off)
    data_start = (o + align - 1) // align * align
    infos = {k: (dims, dt, data_start + off) for k, (dims, dt, off) in infos.items()}
    return meta, infos, blob


def dequant_tensor(blob, dims, dt, off):
    n = int(np.prod(dims))
    shape = tuple(reversed(dims))  # GGUF dims are fastest-first; C-order shape is reversed(dims)
    if dt == VF32:
        return np.frombuffer(blob, dtype='<f4', count=n, offset=off).reshape(shape).copy()
    if dt == VF16:
        return np.frombuffer(blob, dtype='<f2', count=n, offset=off).astype(np.float32).reshape(shape)
    if dt == VQ8_0:
        rows = int(np.prod(dims[1:]))
        cols = dims[0]
        return dequant_q8_0(blob[off:off + rows * (cols // 32) * 34], rows, cols)
    raise ValueError(f'bad dtype {dt}')


def rel_err(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def check(src, dst, spec, meta_expected, tol=5e-3):
    st = SafeTensors(os.path.join(src, 'model.safetensors'))
    hdr_names = {k for k in st.hdr if k != '__metadata__'}
    src_names = {s for _, s, _, _, _ in spec}
    if hdr_names != src_names:
        raise SystemExit(f'check: source tensor mismatch: missing={sorted(src_names - hdr_names)} '
                         f'extra={sorted(hdr_names - src_names)}')
    with open(os.path.join(src, 'config.json')) as f:
        cfg = json.load(f)
    assert cfg['num_hidden_layers'] == LAYERS and cfg['hidden_size'] == D
    assert cfg['dflash_config']['target_layer_ids'] == [5, 23, 41, 48]
    assert cfg['dflash_config']['mask_token_id'] == 200056

    meta, infos, blob = read_gguf(dst)
    expect_meta = {m[0]: m for m in meta_expected}
    if set(meta) != set(expect_meta):
        raise SystemExit(f'check: metadata keys mismatch: missing={sorted(set(expect_meta)-set(meta))} '
                         f'extra={sorted(set(meta)-set(expect_meta))}')
    for k, exp in expect_meta.items():
        ty, want = exp[1], exp[2]
        got = meta[k]
        ok = (np.allclose(got, want, rtol=1e-6, atol=1e-7) if ty == 6 else got == want)
        if not ok:
            raise SystemExit(f'check: metadata {k}: got {got!r}, want {want!r}')
    print(f'check: {len(meta)} metadata keys match §4.1')

    if set(infos) != {s[0] for s in spec}:
        raise SystemExit('check: GGUF tensor names mismatch')
    errors = []
    bad = []
    for name, sname, dims, dt, shape in spec:
        gdims, gdt, off = infos[name]
        src_arr = st.f32(sname)
        if src_arr.shape != shape:
            raise SystemExit(f'check: {sname} shape {src_arr.shape}, want {shape}')
        if gdims != dims or gdt != dt:
            raise SystemExit(f'check: {name} dims/dtype {(gdims, gdt)}, want {(dims, dt)}')
        if off % ALIGN:
            raise SystemExit(f'check: {name} misaligned offset {off}')
        deq = dequant_tensor(blob, gdims, gdt, off)
        if deq.shape != src_arr.shape:
            raise SystemExit(f'check: {name} dequant shape {deq.shape}, want {src_arr.shape}')
        e = rel_err(deq, src_arr)
        errors.append((e, name))
        if not np.isfinite(e) or e >= tol:
            bad.append((e, name))
    st.close()
    errors.sort(reverse=True)
    print(f'check: {len(spec)} tensors, shapes/dtypes/alignment OK; '
          f'max dequant rel L2 = {errors[0][0]:.3e} ({errors[0][1]}); '
          f'gate = {tol:.1e}')
    if bad:
        worst = ', '.join(f'{n}={e:.3e}' for e, n in sorted(bad, reverse=True)[:8])
        raise SystemExit(f'check FAILED: {len(bad)}/{len(spec)} tensors exceed {tol:.1e}: {worst}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('src', help='checkpoint directory with model.safetensors + config.json')
    ap.add_argument('dst', help='output GGUF path')
    ap.add_argument('--tol', type=float, default=5e-3,
                    help='per-tensor dequant relative-L2 gate (default 5e-3, per plan G1)')
    ap.add_argument('--codebooks', choices=('q8_0', 'f16'), default='q8_0',
                    help='codebook dtype (default q8_0)')
    ap.add_argument('--check', action='store_true', help='verify the written GGUF against the checkpoint')
    args = ap.parse_args()

    spec = tensor_spec(args.codebooks)
    st = SafeTensors(os.path.join(args.src, 'model.safetensors'))
    out = {}
    for name, sname, dims, dt, shape in spec:
        w = st.f32(sname)
        if w.shape != shape:
            raise SystemExit(f'{sname}: shape {w.shape}, want {shape}')
        if dt == VQ8_0:
            data = quant_q8_0(w)
        elif dt == VF16:
            data = np.ascontiguousarray(w, dtype=np.float16).tobytes()
        else:
            # C-order shape (2, 2, D) already has D fastest (GGUF dims (D, 2, 2)): do NOT transpose!
            data = np.ascontiguousarray(w, dtype=np.float32).tobytes()
        out[name] = (dims, dt, data)
    st.close()

    meta = []
    for m in metadata():
        meta.append(w_meta(m[0], m[1], m[2], m[3] if len(m) > 3 else None))
    head = struct.pack('<4sI', b'GGUF', 3) + struct.pack('<QQ', len(out), len(meta))
    infos = b''
    body = bytearray()
    off = 0
    for name, (dims, dt, data) in out.items():
        infos += (struct.pack('<Q', len(name)) + name.encode('utf-8')
                  + struct.pack('<I', len(dims)))
        for d in dims:
            infos += struct.pack('<Q', d)
        infos += struct.pack('<I', dt) + struct.pack('<Q', off)
        body += data
        body += b'\0' * ((-len(body)) % ALIGN)
        off = len(body)
    pre = head + b''.join(meta) + infos
    pre += b'\0' * ((-len(pre)) % ALIGN)
    tmp = args.dst + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(pre)
        f.write(body)
    os.replace(tmp, args.dst)
    size = os.path.getsize(args.dst)
    print(f'wrote {args.dst}: {len(out)} tensors, {size} bytes '
          f'({size / 1048576:.1f} MiB), codebooks={args.codebooks}')
    if args.check:
        check(args.src, args.dst, spec, metadata(), args.tol)


if __name__ == '__main__':
    main()
