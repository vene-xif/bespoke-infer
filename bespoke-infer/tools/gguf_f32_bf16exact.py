# Which F32 tensors of a GGUF hold BF16-exact values (WORKPLAN Q2, 2026-11-16). usage: python3 gguf_f32_bf16exact.py SHARD.gguf ...
import sys, struct, re, collections, numpy as np, glob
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
    for name, dims, typ, off in infos: yield name, typ, int(np.prod(dims)), base + off
agg = collections.defaultdict(lambda: [0, 0, 0])
for p in sys.argv[1:]:
    for name, typ, n, off in tensors(p):
        if typ != 0: continue
        a = np.fromfile(p, dtype=np.uint32, count=n, offset=off)
        role = re.sub(r'blk\.\d+\.', 'blk.N.', name); g = agg[role]
        g[0] += n; g[1] += int(np.count_nonzero(a & 0xFFFF)); 
        h = (a >> 16).astype(np.uint32); back = (h << 16)
        g[2] += int(np.count_nonzero(back != a))
for role, (n, nz, bad) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
    print(f"{role:40s} {n/1e6:7.2f}M F32 values, {100*(n-bad)/n:7.3f} % exactly BF16")
