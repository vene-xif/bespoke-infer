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
mode=sys.argv[1]
src=gguf_groups(sys.argv[2]) if mode=='gguf' else ngram_groups(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
DMAX=64
cnt_d=np.zeros(DMAX,np.int64); joint_me=np.zeros((256,128),np.int64); sign=np.zeros(2,np.int64)
joint_prev=np.zeros((DMAX,DMAX),np.int64); joint_col={}  # per col-key
spread=[]; dlist=[]; nv=0
for blk,col,name in src:
    e=((blk>>7)&0xFF).astype(np.int32); m=(blk&0x7F).astype(np.int32)
    mx=e.max(1,keepdims=True); d=np.minimum(mx-e,DMAX-1)
    cnt_d+=np.bincount(d.ravel(),minlength=DMAX)
    joint_me+=np.bincount((e*128+m).ravel(),minlength=256*128).reshape(256,128)
    sign+=np.bincount((blk>>15).ravel().astype(np.int64),minlength=2)
    joint_prev+=np.bincount((d[:,:-1]*DMAX+d[:,1:]).ravel(),minlength=DMAX*DMAX).reshape(DMAX,DMAX)
    key=(name.split('.')[0] if mode=='gguf' else 'ng')
    cc=(col if mode=='ngram' else col)  # column within row
    nc=int(cc.max())+1; jc=np.bincount((cc*DMAX+d).ravel(),minlength=nc*DMAX).reshape(nc,DMAX)
    tag=name if mode=='gguf' else 'ng'
    joint_col[tag]=joint_col.get(tag,0)+jc if tag in joint_col and joint_col[tag].shape==jc.shape else jc
    spread.append((mx[:,0]-e.min(1)).astype(np.int32)); dlist.append(d.astype(np.uint8)); nv+=blk.size
spread=np.concatenate(spread); D=np.concatenate(dlist)          # D: [groups, 160]
ngr=D.shape[0]
hs=H(sign); hm=H(joint_me.sum(0)); hm_e=Hcond(joint_me); hd=H(cnt_d); hd_prev=Hcond(joint_prev)
tot=sum(j.sum() for j in joint_col.values()); hd_col=sum(Hcond(j)*j.sum() for j in joint_col.values())/tot
print(f'values {nv/1e6:.1f}M in {ngr} groups of {G}')
print(f'entropy (bits/value): sign {hs:.4f} | mantissa {hm:.4f}, given exponent {hm_e:.4f} | d=rowmax-e {hd:.3f}, given previous d {hd_prev:.3f}, given column {hd_col:.3f}')
base=8/G
floor=hs+hm_e+hd+base
print(f'floor (independent fields, row max byte): {floor:.3f} bits = {floor/16*100:.1f} %')
def rep(name,bits): print(f'  {name:58s} {bits:6.3f} bits  {bits/16*100:5.1f} %')

pk12_row=np.where(spread<=15,12*G+8,16*G+8)          # bits of a row in pk12 (exception rows raw)
def page_eval(rowbits_code, label):
    """rows hold sign+mantissa raw (8G) + a base byte + rowbits_code; pages of R rows get a fixed budget; a page
    over budget keeps its slot and stores its rows in pk12 in a side store; +12-bit row offsets inside the page."""
    full=rowbits_code+8*G+8
    for R in (1,4,16,64,256):
        n=len(full)//R*R; pg=full[:n].reshape(-1,R).sum(1)+12*(R-1); pk=pk12_row[:n].reshape(-1,R).sum(1)
        best=None
        for q in (50,80,90,95,97,98,99,99.5,99.8,99.9,99.95,99.99,100):
            B=np.percentile(pg,q); over=pg>B
            bits=(B*len(pg)+pk[over].sum())/(n*G)
            if best is None or bits<best[0]: best=(bits,q,over.mean())
        print(f'  {label:34s} page {R:3d} rows: {best[0]:6.3f} bits {best[0]/16*100:5.1f} %  (budget p{best[1]}, {best[2]*100:.2f} % pages spill)')
L=huff_lengths(cnt_d); hb=(cnt_d*L).sum()/cnt_d.sum()
print(f'Huffman avg code {hb:.3f} bits on d (entropy {hd:.3f}); variable rows {8+hb+base:.3f} bits {100*(8+hb+base)/16:.1f} %')
page_eval(L[D].sum(1),'Huffman on d')
esc=(D>=7).sum(1); page_eval(3*G+4*esc,'PFOR-3 (4-bit escapes)')
