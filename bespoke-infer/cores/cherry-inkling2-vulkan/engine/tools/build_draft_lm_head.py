#!/usr/bin/env python3
"""Build and offline-verify hot-vocab draft LM heads for Inkling-2-Mini.

CPU-only: reads output.weight row-by-row from the source GGUF, selects a sorted
token-id shortlist using GGUF tokenizer metadata (token ids / BPE merge rank) and
measured corpus counts, then writes a two-tensor GGUF per K. By default the selected
Q5_K rows are requantized to Q4_K with the verified todfly2kv_gguf.py codec;
--raw-copy keeps the source quantization (Q5_K / Q6_K rows verbatim, 0 requant error).

Usage:
  python3 build_draft_lm_head.py --k 32768 65536
  python3 build_draft_lm_head.py --k 32768 --raw-copy         # Q5_K rows verbatim
  python3 build_draft_lm_head.py --k 32768 --map-type f32   # spec §1.3 compat

Defaults write /mnt/dura/models/inkling2/draft-lm-head-{32k,64k}-Q4_K.gguf, or
draft-lm-head-{32k,64k}-Q5_K.gguf (resp. Q6_K) with --raw-copy.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import todfly2kv_gguf as q4          # exact verified Q4_K codec (surgical-q4k recipe)
import todflash2_gguf as q56         # Q5_K reference dequantizer

SRC = '/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf'
HF = '/mnt/dura/models/inkling2/hf/tokenizer.json'
OUT_DIR = '/mnt/dura/models/inkling2'
CORPUS = (
    '/mnt/dura/models/inkling2/ref/short.tokens',
    '/mnt/dura/models/inkling2/ref/long.tokens',
    '/mnt/dura/models/inkling2/ref/deep.tokens',
    '/mnt/dura/models/inkling2/g2/deep32768.tokens',
    '/mnt/dura/models/inkling2/g2/deep131072.tokens',
    '/mnt/dura/models/inkling2/g2/deep250000.tokens',
)
COVERAGE = ('/mnt/dura/models/inkling2/ref/long.tokens',
            '/mnt/dura/models/inkling2/ref/deep.tokens')
D = 2304
V_PAD, V_VALID = 201024, 200058
ALIGN = 64
VF32, VQ4_K, VQ5_K, VQ6_K, VI32 = 0, 12, 13, 14, 26
BLOCK = {12: (256, 144), 13: (256, 176), 14: (256, 210)}
TNAME = {12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K'}
DEC = {12: q4.dequant_q4_k, 13: q56.dequant_q5_k, 14: q56.dequant_q6_k}
ENCODE_DT = {12: q4.quant_q4_k}
UNUSED = re.compile(r'^<\|unused(?:_\d+)?\|>$')


def align_up(n, a=ALIGN):
    return (n + a - 1) // a * a


def read_header(path):
    """Parse GGUF v3 header without mapping the (11.6 GB) tensor data."""
    f = open(path, 'rb')
    magic, ver = struct.unpack('<4sI', f.read(8))
    assert magic == b'GGUF' and ver == 3, (magic, ver)
    nt, nkv = struct.unpack('<QQ', f.read(16))

    def rd(ty):
        if ty == 8:
            n = struct.unpack('<Q', f.read(8))[0]
            return f.read(n).decode('utf-8')
        if ty == 9:
            at, n = struct.unpack('<IQ', f.read(12))
            return [rd(at) for _ in range(n)]
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
              7: 1, 10: 8, 11: 8, 12: 8}[ty]
        b = f.read(sz)
        if ty in (0, 1, 2, 3, 4, 5, 10, 11):
            return int.from_bytes(b, 'little')
        if ty == 6:
            return struct.unpack('<f', b)[0]
        if ty == 7:
            return bool(b[0])
        if ty == 12:
            return struct.unpack('<d', b)[0]
        raise ValueError(ty)

    meta = {}
    for _ in range(nkv):
        n = struct.unpack('<Q', f.read(8))[0]
        k = f.read(n).decode('utf-8')
        ty = struct.unpack('<I', f.read(4))[0]
        meta[k] = rd(ty)
    infos = {}
    for _ in range(nt):
        n = struct.unpack('<Q', f.read(8))[0]
        name = f.read(n).decode('utf-8')
        nd = struct.unpack('<I', f.read(4))[0]
        dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
        dt, off = struct.unpack('<IQ', f.read(12))
        infos[name] = (dims, dt, off)
    data_start = align_up(f.tell(), meta.get('general.alignment', 32))
    return f, meta, infos, data_start


def w_meta(k, ty, v):
    out = struct.pack('<Q', len(k)) + k.encode('utf-8') + struct.pack('<I', ty)
    if ty == 4:
        return out + struct.pack('<I', v)
    if ty == 8:
        e = v.encode('utf-8')
        return out + struct.pack('<Q', len(e)) + e
    raise ValueError(ty)


def write_head(path, weight, vocab_map, map_type, weight_type):
    """Two tensors: weight_type weight (2304, K) and u32 words in I32 (26) or F32 (0)."""
    k = len(vocab_map)
    meta = [w_meta('general.alignment', 4, ALIGN),
            w_meta('dflash.variant', 8, 'draft_lm_head')]
    tensors = [('draft_lm_head.weight', (D, k), weight_type, 0, weight),
               ('draft_lm_head.vocab_map', (k,), map_type, align_up(len(weight)),
                np.asarray(vocab_map, dtype='<u4').tobytes())]
    head = struct.pack('<4sI', b'GGUF', 3) + struct.pack('<QQ', len(tensors), len(meta))
    infos = b''
    body = bytearray()
    for name, dims, dt, off, data in tensors:
        infos += (struct.pack('<Q', len(name)) + name.encode('utf-8')
                  + struct.pack('<I', len(dims)))
        for d in dims:
            infos += struct.pack('<Q', d)
        infos += struct.pack('<I', dt) + struct.pack('<Q', off)
        assert off == len(body), (name, off, len(body))
        body += data
        body += b'\0' * ((-len(body)) % ALIGN)
    pre = head + b''.join(meta) + infos
    pre += b'\0' * ((-len(pre)) % ALIGN)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(pre)
        f.write(body)
    os.replace(tmp, path)
    return len(pre) + len(body)


def build_selection(meta, corpus_paths):
    tokens = meta['tokenizer.ggml.tokens']
    ttype = meta['tokenizer.ggml.token_type']
    merges = meta['tokenizer.ggml.merges']
    assert len(tokens) == len(ttype) == V_VALID, (len(tokens), len(ttype))
    assert len(merges) > V_VALID

    # GGUF has no tokenizer.ggml.scores key. The score signal is the BPE merge
    # rank: in this tokenizer id == rank for the 199998 BPE tokens (verified
    # below against hf/tokenizer.json); added tokens follow in added-token order.
    with open(HF) as f:
        hf = json.load(f)
    vocab = hf['model']['vocab']
    bpe = len(vocab)
    assert bpe == 199998 and set(vocab.values()) == set(range(bpe))
    added = sorted(hf['added_tokens'], key=lambda t: t['id'])
    assert [t['id'] for t in added] == list(range(bpe, V_VALID))
    assert [t['content'] for t in added] == tokens[bpe:], 'GGUF/HF added-token order differs'
    rank = np.arange(V_VALID, dtype=np.int64)
    rank[bpe:] = bpe + np.arange(len(added))

    counts = np.zeros(V_VALID, dtype=np.int64)
    for p in corpus_paths:
        ids = np.fromfile(p, dtype='<u4')
        assert len(ids) and ids.max() < V_PAD, (p, ids.max())
        assert ids.max() < V_VALID, (p, ids.max())
        np.add.at(counts, ids, 1)

    selected_ids = set()
    for key in ('tokenizer.ggml.eos_token_id', 'tokenizer.ggml.eot_token_id',
                'tokenizer.ggml.bos_token_id', 'tokenizer.ggml.padding_token_id'):
        if key in meta:
            selected_ids.add(int(meta[key]))
    for i in range(V_VALID):
        if ttype[i] != 1 and not UNUSED.match(tokens[i]):
            selected_ids.add(i)          # EOS/EOT + all chat-template control tokens
    base_ascii = {i for i in range(256)}  # single-byte / byte-fallback tokens
    short_ascii = {i for i in range(bpe) if tokens[i] and len(tokens[i]) <= 2
                   and all(32 <= ord(c) < 127 for c in tokens[i])}
    selected_ids |= base_ascii | short_ascii
    forced = set(selected_ids)

    unused_ids = [i for i in range(V_VALID) if UNUSED.match(tokens[i])]
    eligible = [i for i in range(V_VALID)
                if ttype[i] == 1 or not UNUSED.match(tokens[i])]
    assert len(eligible) == V_VALID - len(unused_ids)

    def key(i):
        pri = 2 if i in forced else (1 if counts[i] > 0 else 0)
        return (-pri, -int(counts[i]) if i not in forced else -10**9, int(rank[i]), i)

    order = sorted(eligible, key=key)
    stats = dict(forced=len(forced), observed=int((counts > 0).sum()),
                 total_occurrences=int(counts.sum()),
                 n_eligible=len(eligible))
    return tokens, ttype, rank, counts, forced, order, stats


def read_rows(f, data_start, row_bytes, ids, ty):
    be, bb = BLOCK[ty]
    assert D % be == 0
    out = np.empty((len(ids), D), dtype=np.float32)
    for a in range(0, len(ids), 4096):
        chunk = ids[a:a + 4096]
        raw = bytearray()
        for i in chunk:
            f.seek(data_start + int(i) * row_bytes)
            raw += f.read(row_bytes)
        assert len(raw) == len(chunk) * row_bytes
        out[a:a + len(chunk)] = DEC[ty](bytes(raw), len(chunk), D)
    return out


def read_raw_rows(f, data_start, row_bytes, ids):
    """Verbatim source weight bytes for `ids`, no decode/encode round trip."""
    out = bytearray()
    for i in ids:
        f.seek(data_start + int(i) * row_bytes)
        out += f.read(row_bytes)
    assert len(out) == len(ids) * row_bytes
    return out


def metrics(ref, deq):
    ref = ref.astype(np.float64)
    deq = deq.astype(np.float64)
    e = deq - ref
    rmse = float(np.sqrt(np.mean(e * e)))
    rel_l2 = float(np.linalg.norm(e) / np.linalg.norm(ref))
    snr = float(10 * np.log10(np.sum(ref * ref) / np.sum(e * e)))
    b = ref.reshape(-1, 256)
    rng = np.abs(b).max(axis=1)
    e2 = (e.reshape(-1, 256) ** 2).sum(axis=1)
    keep = rng > 0
    assert np.all(e2[~keep] == 0), 'non-zero error in all-zero block'
    block_rel_rmse = float(np.sqrt(e2[keep].sum() / (256 * (rng[keep] ** 2).sum())))
    return dict(rmse=rmse, rel_l2=rel_l2, snr_db=snr,
                block_rel_rmse=block_rel_rmse)


def verify(path, k, map_type, forced, eos_ids, tokens, weight_type, expect=None):
    f, meta, infos, data_start = read_header(path)
    with f:
        assert set(infos) == {'draft_lm_head.weight', 'draft_lm_head.vocab_map'}, infos.keys()
        assert meta['dflash.variant'] == 'draft_lm_head'
        assert meta['general.alignment'] == ALIGN
        dw, dt, ow = infos['draft_lm_head.weight']
        dm, tm, om = infos['draft_lm_head.vocab_map']
        assert dw == (D, k) and dt == weight_type, (dw, dt)
        assert dm == (k,) and tm == map_type, (dm, tm)
        assert ow == 0 and om % ALIGN == 0 and data_start % ALIGN == 0
        nbytes = data_start + om + 4 * k
        assert nbytes == align_up(nbytes), nbytes
        f.seek(data_start + om)
        m = np.frombuffer(f.read(4 * k), dtype='<u4')
        assert len(m) == k and len(set(m.tolist())) == k
        assert np.all(np.diff(m.astype(np.int64)) > 0), 'vocab_map not strictly ascending'
        assert int(m[0]) >= 0 and int(m[-1]) < V_VALID
        assert forced <= set(m.tolist()), f'missing forced ids: {sorted(forced - set(m.tolist()))[:10]}'
        assert set(eos_ids) <= set(m.tolist()), 'missing EOS/EOT/padding ids'
        f.seek(data_start + ow)
        rb = D // BLOCK[weight_type][0] * BLOCK[weight_type][1]
        wbytes = f.read(k * rb)
        assert len(wbytes) == k * rb
        if expect is not None:
            assert wbytes == expect, 'written weight bytes differ from the source rows'
    return dict(size=nbytes, bytes_weight=len(wbytes), bytes_map=4 * k,
                first=int(m[0]), last=int(m[-1]), sha256=hashlib.sha256(open(path, 'rb').read()).hexdigest())


def coverage(m, paths):
    s = set(m.tolist())
    out = {}
    for p in paths:
        ids = np.fromfile(p, dtype='<u4')
        hit = np.isin(ids, m)
        uniq = np.unique(ids)
        out[p] = dict(positions=int(hit.sum()), total=int(len(ids)),
                      pct=100.0 * hit.sum() / len(ids),
                      unique=int(np.isin(uniq, m).sum()), unique_total=int(len(uniq)),
                      unique_pct=100.0 * np.isin(uniq, m).sum() / len(uniq))
    return out


def main():
    global HF
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--hf', default=HF)
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--k', type=int, nargs='+', default=[32768, 65536])
    ap.add_argument('--map-type', choices=('i32', 'f32'), default='i32',
                    help='vocab_map ggml type: i32=26 (GgmlType::I32, default), f32=0 (design §1.3)')
    ap.add_argument('--raw-copy', action='store_true',
                    help='copy output.weight rows verbatim (Q4_K/Q5_K/Q6_K, no requantization)')
    ap.add_argument('--sample', type=int, default=512)
    ap.add_argument('--seed', type=int, default=20261202)
    args = ap.parse_args()
    HF = args.hf
    mt = VI32 if args.map_type == 'i32' else VF32

    f, meta, infos, data_start = read_header(args.src)
    dims, ty, off = infos['output.weight']
    assert dims == (D, V_PAD) and ty in DEC, (dims, ty)
    row_bytes = D // BLOCK[ty][0] * BLOCK[ty][1]
    print(f'source: {args.src}\n  output.weight dims={dims} ggml_type={ty} '
          f'row_bytes={row_bytes} data_start={data_start}')
    tokens, ttype, rank, counts, forced, order, stats = build_selection(meta, CORPUS)
    print(f'selection: {stats}; tokenizer tokens={len(tokens)}, BPE rank == id for 0..199997')
    eos_ids = {int(meta[key]) for key in ('tokenizer.ggml.eos_token_id',
                                          'tokenizer.ggml.eot_token_id',
                                          'tokenizer.ggml.padding_token_id') if key in meta}
    print(f'forced specials: {sorted(eos_ids)} + {len(forced)} total forced; '
          f'GGUF EOS={meta["tokenizer.ggml.eos_token_id"]} '
          f'({tokens[meta["tokenizer.ggml.eos_token_id"]]})')

    rng = np.random.default_rng(args.seed)
    for k in args.k:
        assert k in (32768, 65536) and k <= len(order)
        ids = np.array(sorted(order[:k]), dtype=np.int64)
        assert len(set(ids.tolist())) == k and np.all(np.diff(ids) > 0)
        print(f'\nK={k}: selected id range [{ids[0]}, {ids[-1]}], '
              f'observed={int((counts[ids] > 0).sum())}')
        sample = rng.choice(len(ids), size=min(args.sample, k), replace=False)
        if args.raw_copy:
            assert ty in (VQ4_K, VQ5_K, VQ6_K), \
                f'--raw-copy needs a Q4_K/Q5_K/Q6_K output.weight, got type {ty}'
            out_ty = ty
            rb_out = D // BLOCK[out_ty][0] * BLOCK[out_ty][1]
            qbytes = read_raw_rows(f, data_start + off, rb_out, ids)
            path = os.path.join(args.out_dir, f'draft-lm-head-{k // 1024}k-{TNAME[out_ty]}.gguf')
            size = write_head(path, qbytes, ids, mt, out_ty)
            info = verify(path, k, mt, forced, eos_ids, tokens, out_ty, qbytes)
        else:
            out_ty = VQ4_K
            rb_out = D // BLOCK[out_ty][0] * BLOCK[out_ty][1]
            w = read_rows(f, data_start + off, row_bytes, ids, ty)
            qbytes = ENCODE_DT[out_ty](w)
            assert len(qbytes) == k * rb_out
            path = os.path.join(args.out_dir, f'draft-lm-head-{k // 1024}k-{TNAME[out_ty]}.gguf')
            size = write_head(path, qbytes, ids, mt, out_ty)
            info = verify(path, k, mt, forced, eos_ids, tokens, out_ty)
        print(f'  wrote {path}: {size} bytes ({size / 1048576:.3f} MiB), '
              f'weight={info["bytes_weight"]} ({TNAME[out_ty]}), '
              f'map={info["bytes_map"]}, map_type={mt}')
        print(f'  sha256={info["sha256"]}')

        if args.raw_copy:
            print(f'  raw-copy {TNAME[out_ty]} rows: 0 requantization error '
                  f'(bytes identical, {rb_out} B/row)')
        else:
            ref = w[sample]
            qsample = b''.join(qbytes[int(i) * rb_out:(int(i) + 1) * rb_out]
                               for i in sample)
            rows = q4.dequant_q4_k(qsample, len(sample), D)
            m = metrics(ref, rows)
            print(f'  Q5_K->Q4_K sample({len(sample)}): RMSE={m["rmse"]:.6f} '
                  f'rel-L2={m["rel_l2"]:.6f} SNR={m["snr_db"]:.3f} dB '
                  f'block-rel-RMSE={m["block_rel_rmse"] * 100:.3f}%')
            assert m['block_rel_rmse'] <= 0.05 and m['snr_db'] >= 20.0, 'quant gate failed'
        for p, c in coverage(ids, COVERAGE).items():
            print(f'  coverage {p}: {c["positions"]}/{c["total"]} = {c["pct"]:.4f}% '
                  f'positions; {c["unique"]}/{c["unique_total"]} = {c["unique_pct"]:.4f}% unique')
    f.close()


if __name__ == '__main__':
    main()
