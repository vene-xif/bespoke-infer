# WORKPLAN Q2 / Q3 checks (2026-11-16): how many router / GDN gate / HC values our F16 storage changes, and the
# order-0 entropy of the expert block fields (lossless headroom). Paths are VENE's GGUF bundle.
import sys, struct, numpy as np, glob, collections, re
paths = sorted(glob.glob('/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-UD-IQ3_XXS-gguf/UD-IQ3_XXS/*.gguf'))
def tensors(path):
    f = open(path, 'rb')
    def u(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
    def s(): n = u('Q'); return f.read(n).decode('utf-8', 'replace')
    SZ = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def val(t):
        if t == 8: return s()
        if t == 9:
            et = u('I'); n = u('Q'); return [val(et) for _ in range(n)]
        return u(SZ[t])
    assert f.read(4) == b'GGUF'; u('I'); nt = u('Q'); nkv = u('Q'); align = 32
    for _ in range(nkv):
        k = s(); t = u('I'); v = val(t)
        if k == 'general.alignment': align = v
    infos = []
    for _ in range(nt):
        name = s(); nd = u('I'); dims = [u('Q') for _ in range(nd)]; typ = u('I'); off = u('Q'); infos.append((name, dims, typ, off))
    base = (f.tell() + align - 1) // align * align
    for name, dims, typ, off in infos: yield path, name, typ, dims, base + off
T = {}
for p in paths:
    for x in tensors(p): T[x[1]] = x
def f32(name):
    p, _, typ, dims, off = T[name]; return np.fromfile(p, dtype=np.float32, count=int(np.prod(dims)), offset=off)
def q8_0(name):
    p, _, typ, dims, off = T[name]; n = int(np.prod(dims)); nb = n // 32
    raw = np.fromfile(p, dtype=np.uint8, count=nb * 34, offset=off).reshape(nb, 34)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32); q = raw[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).ravel()
def f16_loss(v, label):
    h = v.astype(np.float16).astype(np.float32); bad = np.count_nonzero(h != v)
    rel = np.abs(h - v)[h != v] / np.maximum(np.abs(v[h != v]), 1e-30) if bad else np.array([0.0])
    print(f"  {label:42s} {v.size/1e6:7.2f}M values, {100*bad/v.size:7.3f} % change in f16 (max rel err {rel.max():.2e}, |v| range {np.abs(v[v!=0]).min():.1e}..{np.abs(v).max():.1e})")
print("1. float tensors as the engine stores them (f16):")
f16_loss(np.concatenate([f32(f'blk.{l}.ffn_gate_inp.weight') for l in range(48)]), 'router (ffn_gate_inp, F32 = bf16-exact)')
f16_loss(np.concatenate([f32(f'blk.{l}.ssm_alpha.weight') for l in range(48) if f'blk.{l}.ssm_alpha.weight' in T]), 'GDN in_proj_a (ssm_alpha)')
f16_loss(np.concatenate([f32(f'blk.{l}.ssm_beta.weight') for l in range(48) if f'blk.{l}.ssm_beta.weight' in T]), 'GDN in_proj_b (ssm_beta)')
f16_loss(np.concatenate([q8_0(f'blk.{l}.hc_attn_down.weight') for l in range(0, 48, 6)]), 'HC down (Q8_0 dequantized), 8 layers')
f16_loss(np.concatenate([q8_0(f'blk.{l}.hc_ffn_up.weight') for l in range(0, 48, 6)]), 'HC up (Q8_0 dequantized), 8 layers')

print("\n2. expert tensors: order-0 entropy of each block field (bits per stored bit = compressibility)")
def H(b, nbits=8):
    c = np.bincount(b.ravel().astype(np.int64), minlength=1 << nbits); p = c[c > 0] / c.sum(); return float(-(p * np.log2(p)).sum())
types = collections.defaultdict(list)
for name, x in T.items():
    if '_exps.weight' in name: types[x[2]].append(name)
for typ, names in sorted(types.items()):
    name = sorted(names, key=lambda n: int(re.search(r'blk\.(\d+)', n).group(1)))[len(names) // 2]
    p, _, _, dims, off = T[name]; n = int(np.prod(dims)); take = min(n, 64 * 2560 * 640)   # 64 experts
    if typ == 20:   # IQ4_NL: 32 values = f16 d + 16 bytes of nibbles
        b = np.fromfile(p, dtype=np.uint8, count=take // 32 * 18, offset=off).reshape(-1, 18)
        nib = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], 1)
        dexp = (b[:, 1] >> 2) & 31
        print(f"  IQ4_NL  {name}: 4-bit indices {H(nib,4):.3f} of 4 bits; scale f16 exponent {H(dexp,5):.2f} of 5 bits"
              f" -> index-only ideal {100*(H(nib,4)*32+16)/(18*8):.1f} % of the tensor")
    elif typ == 18:   # IQ3_XXS: 256 values = f16 d + 64 grid bytes + 32 bytes (4 x u32: 4 x 7-bit sign groups + 4-bit scale)
        b = np.fromfile(p, dtype=np.uint8, count=take // 256 * 98, offset=off).reshape(-1, 98)
        grid = b[:, 2:66]; ss = b[:, 66:98].copy().view(np.uint32)
        signs = np.concatenate([(ss >> (7 * k)) & 127 for k in range(4)], 1); sc = ss >> 28
        print(f"  IQ3_XXS {name}: grid indices {H(grid):.3f} of 8 bits, sign groups {H(signs,7):.3f} of 7, 4-bit scales {H(sc,4):.2f} of 4"
              f" -> ideal {100*(H(grid)*64 + H(signs,7)*32 + H(sc,4)*8 + 16)/(98*8):.1f} % of the tensor")
    elif typ == 22:   # IQ2_S: 256 values = f16 d + 64 qs + 32 signs + 8 qh + 8 scales
        b = np.fromfile(p, dtype=np.uint8, count=take // 256 * 82, offset=off).reshape(-1, 82)
        qs = b[:, 2:34]; signs = b[:, 34:66]; qh = b[:, 66:74]; scl = b[:, 74:82]
        # 10-bit grid index = qs byte + 2 bits of qh
        hi = np.concatenate([(qh >> (2 * k)) & 3 for k in range(4)], 1)
        idx = qs.astype(np.int64) | (hi.astype(np.int64) << 8)
        print(f"  IQ2_S   {name}: 10-bit grid indices {H(idx,10):.3f} of 10, sign bytes {H(signs):.3f} of 8, scales {H(np.concatenate([scl&15, scl>>4],1),4):.2f} of 4"
              f" -> ideal {100*(H(idx,10)*32 + H(signs)*32 + H(np.concatenate([scl&15, scl>>4],1),4)*16 + 16)/(82*8):.1f} % of the tensor")
    elif typ == 23:
        print(f"  IQ4_XS  {name}: (skipped, 0.83 GiB total)")
