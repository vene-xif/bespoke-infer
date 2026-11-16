import sys, struct, numpy as np
path=sys.argv[1]; G=160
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
below=np.zeros(64,np.int64); mant=np.zeros(128,np.int64); sign=np.zeros(2,np.int64); spread=np.zeros(64,np.int64)
for name,dims,typ,off in infos:
    if typ!=30: continue
    n=int(np.prod(dims)); a=np.frombuffer(mm[base+off:base+off+2*n],dtype=np.uint16)
    m=n//G*G; a=a[:m].reshape(-1,G)
    e=((a>>7)&0xFF).astype(np.int32)
    d=(e.max(1,keepdims=True)-e).ravel(); below+=np.bincount(np.minimum(d,63),minlength=64)
    sp=e.max(1)-e.min(1); spread+=np.bincount(np.minimum(sp,63),minlength=64)
    mant+=np.bincount((a&0x7F).ravel(),minlength=128); sign+=np.bincount((a>>15).ravel(),minlength=2)
def H(c): p=c/c.sum(); p=p[p>0]; return -(p*np.log2(p)).sum()
print("value's exponent below its row's max: share of values (and ratio to the previous step)")
p=below/below.sum()
for k in range(14): print(f"  {k:2d}: {p[k]*100:6.2f} %" + (f"  x{p[k]/p[k-1]:.2f}" if k and p[k-1]>0 else ""))
print(f"  >=14: {p[14:].sum()*100:.3f} %")
print(f"entropy: sign {H(sign):.4f} bits, mantissa {H(mant):.4f} of 7 bits, exponent-below-row-max {H(below):.2f} bits")
q=spread/spread.sum(); c=np.cumsum(q)
print("row spread (max-min exponent) percentiles: median", int(np.searchsorted(c,.5)), "p90", int(np.searchsorted(c,.9)), "p99", int(np.searchsorted(c,.99)))
