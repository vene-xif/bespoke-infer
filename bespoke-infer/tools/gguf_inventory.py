# Inventory of a GGUF model: tensors grouped by role and type, sizes (WORKPLAN Q2 / Q3, 2026-11-16).
# usage: python3 gguf_inventory.py SHARD.gguf ...
import sys, struct, re, collections, glob
T = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',
     16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16'}
BPW = {'F32':32,'F16':16,'BF16':16,'Q8_0':8.5,'Q6_K':6.5625,'Q5_K':5.5,'Q4_K':4.5,'Q3_K':3.4375,'Q2_K':2.625,'IQ4_XS':4.25,'IQ4_NL':4.5,
       'IQ3_S':3.4375,'IQ3_XXS':3.0625,'IQ2_XXS':2.0625,'IQ2_XS':2.3125,'IQ2_S':2.5,'IQ1_S':1.5625,'IQ1_M':1.75,'Q5_0':5.5,'Q4_0':4.5,'I32':32}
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
    assert f.read(4) == b'GGUF'; u('I'); nt = u('Q'); nkv = u('Q')
    for _ in range(nkv): s(); t = u('I'); val(t)
    for _ in range(nt):
        name = s(); nd = u('I'); dims = [u('Q') for _ in range(nd)]; typ = u('I'); u('Q')
        n = 1
        for d in dims: n *= d
        yield name, T.get(typ, str(typ)), n, dims
agg = collections.defaultdict(lambda: [0, 0.0, set()])
for p in sys.argv[1:]:
    for name, ty, n, dims in tensors(p):
        role = re.sub(r'blk\.\d+\.', 'blk.N.', name)
        a = agg[(role, ty)]; a[0] += n; a[1] += n * BPW.get(ty, 0) / 8; a[2].add(tuple(dims))
tot = sum(a[1] for a in agg.values())
print(f"{'tensor role':52s} {'type':8s} {'values':>9s} {'MiB':>9s}  shape(s)")
for (role, ty), (n, b, sh) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
    if b / 2**20 < 0.5: continue
    print(f"{role:52s} {ty:8s} {n/1e6:8.1f}M {b/2**20:9.1f}  {sorted(sh)[:2]}")
print(f"total {tot/2**30:.2f} GiB; by type:")
bt = collections.Counter()
for (role, ty), (n, b, sh) in agg.items(): bt[ty] += b
for ty, b in bt.most_common(): print(f"  {ty:8s} {b/2**30:7.2f} GiB")
