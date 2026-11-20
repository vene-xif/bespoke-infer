"""BF16 exponent statistics of a GGUF's BF16 tensors: how well lossless pk12-style packing (a base exponent per
group + 4-bit offsets, exceptions raw) would compress them. WORKPLAN D4 (vision tower, 2026-11-16).
Usage: python3 bf16_exp.py FILE.gguf [GROUP=128]"""
import sys, struct, numpy as np
path=sys.argv[1]; G=int(sys.argv[2]) if len(sys.argv)>2 else 128
f=open(path,'rb')
def u(fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def s(): n=u('Q'); return f.read(n).decode('utf-8','replace')
SZS={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t==8: return s()
    if t==9:
        et=u('I'); n=u('Q'); return [val(et) for _ in range(n)]
    return u(SZS[t])
assert f.read(4)==b'GGUF'; u('I'); nt=u('Q'); nkv=u('Q'); align=32
for _ in range(nkv):
    k=s(); t=u('I'); v=val(t)
    if k=='general.alignment': align=v
infos=[]
for _ in range(nt):
    name=s(); nd=u('I'); dims=[u('Q') for _ in range(nd)]; typ=u('I'); off=u('Q'); infos.append((name,dims,typ,off))
base=(f.tell()+align-1)//align*align
mm=np.memmap(path,dtype=np.uint8,mode='r')
tot_vals=0; tot_bf16=0; fit4=0; groups=0; ex_hist=np.zeros(256,np.int64); zeros=0; pk_bytes=0
spreads=[]
for name,dims,typ,off in infos:
    if typ!=30: continue
    n=int(np.prod(dims)); a=np.frombuffer(mm[base+off:base+off+2*n],dtype=np.uint16)
    e=((a>>7)&0xFF).astype(np.int32)
    ex_hist+=np.bincount(e,minlength=256)
    zeros+=int(np.sum((a&0x7FFF)==0))
    m=n//G*G; eg=e[:m].reshape(-1,G)
    # exclude zero exponents from base like pk12 would need; report raw spread
    sp=eg.max(1)-eg.min(1); spreads.append(sp)
    tot_vals+=n
sp=np.concatenate(spreads)
p=ex_hist/ex_hist.sum(); H=-(p[p>0]*np.log2(p[p>0])).sum()
print(f'bf16 values {tot_vals/1e6:.1f}M, distinct exponents {np.count_nonzero(ex_hist)}, exponent entropy {H:.2f} bits, exact zeros {zeros}')
print(f'group {G}: spread median {np.median(sp):.0f} p90 {np.percentile(sp,90):.0f} p99 {np.percentile(sp,99):.0f}; groups with spread<=15: {np.mean(sp<=15)*100:.2f}%')
# pk12-like size: G values * 12 bits + 1 byte base, exceptions raw
ok=np.mean(sp<=15)
size=(ok*(G*1.5+1)+(1-ok)*(G*2+1))/(G*2)
print(f'pk12-style size vs bf16: {size*100:.1f}%  (entropy-coded bound ~{(8+H)/16*100:.1f}%)')
