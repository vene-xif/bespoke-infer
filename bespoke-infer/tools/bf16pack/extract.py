"""Extract real tensors into a bf16pack dataset: <out>.u16 (all values, little-endian u16, tensor after tensor) and
<out>.json ({"dtype": "bf16"|"fp16", "tensors": [{"name", "n", "cols"}]}). Only 2-D (or higher, flattened by rows)
tensors are taken. Sources: safetensors files, GGUF files, or the raw n-gram table.

  extract.py OUT safetensors DTYPE MAXVALUES FILE.safetensors[:regex] ...
  extract.py OUT gguf MAXVALUES FILE.gguf[:regex]
  extract.py OUT rows FILE ROWLEN NCHUNK ROWS_PER_CHUNK      (raw bf16 table, evenly spaced chunks)
"""
import sys, json, re, struct, numpy as np

def st_tensors(path, rx):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
    for name, t in hdr.items():
        if name == '__metadata__' or len(t['shape']) < 2 or (rx and not re.search(rx, name)): continue
        yield name, t['dtype'], t['shape'], base + t['data_offsets'][0], t['data_offsets'][1] - t['data_offsets'][0]

def gguf_tensors(path, rx):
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
    for name, dims, typ, off in infos:
        if typ not in (1, 30) or len(dims) < 2 or (rx and not re.search(rx, name)): continue
        n = int(np.prod(dims)); yield name, {1: 'F16', 30: 'BF16'}[typ], dims[::-1], base + off, 2 * n

def main():
    out, kind = sys.argv[1], sys.argv[2]
    meta = {"tensors": []}; fo = open(out + '.u16', 'wb'); total = 0
    if kind == 'rows':
        path, cols, nchunk, rows = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
        mm = np.memmap(path, dtype=np.uint16, mode='r'); nrows = mm.shape[0] // cols; meta["dtype"] = "bf16"
        for i in range(nchunk):
            r0 = int(i * (nrows - rows) / max(1, nchunk - 1))
            a = np.array(mm[r0 * cols:(r0 + rows) * cols]); a.tofile(fo)
            meta["tensors"].append({"name": f"rows {r0}..{r0 + rows}", "n": int(a.size), "cols": cols}); total += a.size
    else:
        if kind == 'safetensors':
            want = {'bf16': 'BF16', 'fp16': 'F16'}[sys.argv[3]]; maxv = int(float(sys.argv[4])); srcs = sys.argv[5:]; it = st_tensors
        else:
            want = None; maxv = int(float(sys.argv[3])); srcs = sys.argv[4:]; it = gguf_tensors
        for src in srcs:
            path, _, rx = src.partition(':')
            for name, dt, shape, off, nbytes in it(path, rx):
                if want and dt != want: continue
                if total >= maxv: break
                meta["dtype"] = {'BF16': 'bf16', 'F16': 'fp16'}[dt]
                cols = int(shape[-1]); n = nbytes // 2
                take = min(n, (maxv - total) // cols * cols) if total + n > maxv else n
                if take < cols: continue
                a = np.fromfile(path, dtype=np.uint16, count=take, offset=off); a.tofile(fo)
                meta["tensors"].append({"name": name, "n": int(take), "cols": cols}); total += take
    json.dump(meta, open(out + '.json', 'w'), indent=1)
    print(f"{out}: {len(meta['tensors'])} tensors, {total / 1e6:.1f}M values, dtype {meta['dtype']}")

if __name__ == '__main__':
    main()
