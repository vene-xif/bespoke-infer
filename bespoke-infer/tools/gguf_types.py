#!/usr/bin/env python3
"""gguf_types.py URL_OR_PATH... — read GGUF v3 headers (by HTTP range or local file) and summarize tensor types:
bytes per ggml type, per tensor group (attention / GDN / experts / shared / norms / embeddings / other)."""
import struct, sys, collections, urllib.request, re

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
         29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}
# (block elements, block bytes)
BLK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),
       "Q5_1": (32, 24), "Q8_0": (32, 34), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
       "Q5_K": (256, 176), "Q6_K": (256, 210), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),
       "IQ1_S": (256, 50), "IQ4_NL": (32, 18), "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136),
       "IQ1_M": (256, 56), "I32": (1, 4), "MXFP4": (32, 17)}


class Src:
    def __init__(self, s):
        self.s, self.buf, self.off = s, b"", 0
        self.fetch(0, 1 << 20)

    def fetch(self, a, n):
        if self.s.startswith("http"):
            req = urllib.request.Request(self.s, headers={"Range": f"bytes={a}-{a + n - 1}"})
            data = urllib.request.urlopen(req, timeout=120).read()
        else:
            with open(self.s, "rb") as f:
                f.seek(a); data = f.read(n)
        self.buf += data

    def read(self, n):
        while self.off + n > len(self.buf):
            self.fetch(len(self.buf), max(n, 4 << 20))
        b = self.buf[self.off:self.off + n]; self.off += n
        return b

    def u32(self): return struct.unpack("<I", self.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.read(8))[0]
    def str(self): return self.read(self.u64()).decode("utf-8", "replace")


def value(src, t):
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    if t in fmt:
        sz = struct.calcsize(fmt[t]); return struct.unpack(fmt[t], src.read(sz))[0]
    if t == 8: return src.str()
    if t == 9:
        et = src.u32(); n = src.u64(); return [value(src, et) for _ in range(n)]
    raise ValueError(f"kv type {t}")


def group(name):
    if "exps" in name: return "routed experts"
    if "shexp" in name: return "shared expert"
    if re.search(r"attn_(q|k|v|output)\b|attn_qkv|attn_gate|\.attn_", name) and "ssm" not in name: return "attention / GDN proj"
    if "ssm" in name: return "GDN (ssm)"
    if "norm" in name: return "norms"
    if "token_embd" in name or "output.weight" == name.split("blk")[-1]: return "embeddings / head"
    return "other"


tot_type = collections.Counter(); grp = collections.defaultdict(collections.Counter); meta = {}
for s in sys.argv[1:]:
    src = Src(s)
    assert src.read(4) == b"GGUF", s
    ver = src.u32(); nt = src.u64(); nkv = src.u64()
    for _ in range(nkv):
        k = src.str(); t = src.u32(); v = value(src, t)
        if not isinstance(v, list) or len(v) < 8: meta[k] = v
    for _ in range(nt):
        name = src.str(); nd = src.u32(); dims = [src.u64() for _ in range(nd)]; tt = TYPES.get(src.u32(), "?"); src.u64()
        n = 1
        for d in dims: n *= d
        be, bb = BLK.get(tt, (1, 0)); by = n // be * bb
        tot_type[tt] += by; grp[group(name)][tt] += by
        if "blk.0." in name or "blk.3." in name or "token_embd" in name or name.startswith("output"):
            print(f"  {name:48s} {tt:8s} {dims}")
print("\nby type:", {k: f"{v / 1e9:.2f} GB" for k, v in tot_type.most_common()})
for g, c in grp.items():
    print(f"{g:22s}", {k: f"{v / 1e9:.2f}" for k, v in c.most_common()})
print("\nmeta:", {k: v for k, v in meta.items() if any(x in k for x in ("arch", "expert", "block_count", "file_type", "quantize"))})
