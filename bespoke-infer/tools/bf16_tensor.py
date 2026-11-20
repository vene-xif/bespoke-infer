"""Candidate lossless BF16 packings vs the entropy floor, on 160-value groups.
usage: bf16_schemes.py gguf FILE | ngram FILE N_CHUNKS ROWS_PER_CHUNK"""
import sys, struct, heapq, numpy as np
G=160
def gguf_groups(path):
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
    for name,dims,typ,off in infos:
        if typ!=30 or len(dims)<2: continue
        ne0=dims[0]; n=int(np.prod(dims))
        a=np.frombuffer(mm[base+off:base+off+2*n],dtype=np.uint16).reshape(-1,ne0)
        g=ne0//G*G
        if g==0: continue
        blk=a[:,:g].reshape(-1,G)                     # groups along the input dim
        col=np.tile(np.arange(g).reshape(-1,G),(a.shape[0],1))   # input-channel index of each value
        yield blk, col, name
def ngram_groups(path, nchunk, rows):
    mm=np.memmap(path,dtype=np.uint16,mode='r')
    nrows=mm.shape[0]//G
    for i in range(nchunk):
        r0=int(i*(nrows-rows)/max(1,nchunk-1))
        blk=np.array(mm[r0*G:(r0+rows)*G]).reshape(-1,G)
        yield blk, np.tile(np.arange(G),(blk.shape[0],1)), f'rows {r0}'
def H(c):
    c=c[c>0]; p=c/c.sum(); return float(-(p*np.log2(p)).sum())
def Hcond(joint):  # joint[cond, sym] counts -> H(sym|cond)
    tot=joint.sum(); h=0.0
    for r in joint:
        if r.sum(): h+=r.sum()/tot*H(r)
    return h
def huff_lengths(counts):
    items=[(c,i,None) for i,c in enumerate(counts) if c>0]
    if len(items)==1: L=np.zeros(len(counts),int); L[items[0][1]]=1; return L
    heap=[(c,k,[i]) for k,(c,i,_) in enumerate(items)]; heapq.heapify(heap); L=np.zeros(len(counts),int); k=len(heap)
    while len(heap)>1:
        c1,_,a=heapq.heappop(heap); c2,_,b=heapq.heappop(heap)
        for i in a+b: L[i]+=1
        heapq.heappush(heap,(c1+c2,k,a+b)); k+=1
    return L

src=gguf_groups(sys.argv[2])
per=[]   # (name, D)
for blk,col,name in src:
    e=((blk>>7)&0xFF).astype(np.int32); d=np.minimum(e.max(1,keepdims=True)-e,63).astype(np.uint8)
    per.append((name,d))
allc=sum(np.bincount(d.ravel(),minlength=64) for _,d in per)
Lg=huff_lengths(allc)
tot_g=tot_t=nv=0; rows=[]
print(f"{'tensor kind':24s} {'values':>8s} {'H(d)':>6s} {'global code':>11s} {'own code':>9s}")
kinds={}
for name,d in per:
    c=np.bincount(d.ravel(),minlength=64); Lt=huff_lengths(c)
    k=name.split('.')[-2] if name.startswith('v.blk') else name.rsplit('.',1)[0]
    a=kinds.setdefault(k,[0,0,0,np.zeros(64,np.int64)]); a[0]+=d.size; a[1]+=(c*Lg).sum(); a[2]+=(c*Lt).sum(); a[3]+=c
    tot_g+=(c*Lg).sum(); tot_t+=(c*Lt).sum(); nv+=d.size
    rows.append((Lg[d].sum(1), Lt[d].sum(1)))
for k,(n,g,t,c) in sorted(kinds.items(), key=lambda x:-x[1][0]):
    print(f"{k:24s} {n/1e6:7.1f}M {H(c):6.3f} {g/n:11.3f} {t/n:9.3f}")
print(f"all: global table {tot_g/nv:.3f} bits/exponent, per-tensor tables {tot_t/nv:.3f}  (+ {8/160:.3f} row byte, + 8 sign/mantissa)")
for label,idx in (("global",0),("per-tensor",1)):
    rb=np.concatenate([r[idx] for r in rows]); full=rb+8*G+8
    for R in (64,):
        n=len(full)//R*R; pg=full[:n].reshape(-1,R).sum(1)+12*(R-1)
        best=min(((np.percentile(pg,q)*len(pg)+ (pg>np.percentile(pg,q)).sum()*R*(12*G+8))/(n*G),q) for q in (90,95,98,99,99.5,99.9,99.95,99.99,100))
        print(f"  {label:10s} table, 64-row pages: {best[0]:.3f} bits = {best[0]/16*100:.1f} %  (budget p{best[1]})")
