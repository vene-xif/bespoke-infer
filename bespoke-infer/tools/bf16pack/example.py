"""Worked example for docs/quant-study/06: how each format of the ladder encodes the first 8 values of one real
160-value group. Reads a bf16pack dataset (DATASET.u16 / DATASET.json), BF16 only.

  python3 example.py DATASET [TENSOR_INDEX] [GROUP_INDEX]
"""
import sys, json, heapq, numpy as np

pre = sys.argv[1]; ti = int(sys.argv[2]) if len(sys.argv) > 2 else 0; gi = int(sys.argv[3]) if len(sys.argv) > 3 else 0
meta = json.load(open(pre + '.json')); assert meta['dtype'] == 'bf16'
start = sum(t['n'] for t in meta['tensors'][:ti]); t = meta['tensors'][ti]
v = np.fromfile(pre + '.u16', dtype=np.uint16, count=t['n'], offset=2 * start)
e_all = ((v >> 7) & 0xFF).astype(int)
g = v[gi * 160:(gi + 1) * 160]; e = ((g >> 7) & 0xFF).astype(int); sm = (((g >> 15) << 7) | (g & 0x7F)).astype(int)
def f(x):
    b = int(x) << 16; return np.frombuffer(np.uint32(b).tobytes(), dtype=np.float32)[0]

print(f"tensor {t['name']} ({t['n']} values), group {gi}: values 0..7 of 160\n")
print("value        bf16    sign exponent mantissa   sign+mantissa byte")
for k in range(8):
    print(f"{f(g[k]):+.6e}  0x{int(g[k]):04x}  {int(g[k]) >> 15}    {e[k]:3d}      0x{int(g[k]) & 0x7F:02x}       0x{sm[k]:02x}")
lo, hi = e.min(), e.max()
print(f"\ngroup exponents: min {lo}, max {hi}, spread {hi - lo}")

print("\npk4 (pk12): base = group min, 4-bit offset e - base (spread <= 15, else the group is stored raw)")
if hi - lo <= 15:
    print(f"  base byte 0x{lo:02x}; offsets", [int(x - lo) for x in e[:8]], "-> 12 bits per value (+ 8 bits per group)")
else:
    print("  this group is an exception: its 160 exponents are stored raw")

c = np.bincount(e_all, minlength=256); b = max(range(250), key=lambda b: c[b:b + 7].sum())
print(f"\npf3z: per-tensor window of 7 exponents [{b}, {b + 6}] covers {100 * c[b:b + 7].sum() / c.sum():.2f} % of the tensor;")
print("  code = e - window + 1 (1..7), 0 = escape (exponent byte appended to the escape list)")
codes = [int(x - b + 1) if b <= x <= b + 6 else 0 for x in e[:8]]
print("  codes", codes, "escapes", [int(x) for x in e[:8] if not (b <= x <= b + 6)], "-> 11 bits per value + 8 per escape")

# canonical Huffman over this tensor's exponents (unlimited length; the tool limits to 12 bits, same codes here)
items = [(int(n), i, None) for i, n in enumerate(c) if n]
heap = [(n, k, [i]) for k, (n, i, _) in enumerate(items)]; heapq.heapify(heap); L = np.zeros(256, int); k = len(heap)
while len(heap) > 1:
    n1, _, a = heapq.heappop(heap); n2, _, bb = heapq.heappop(heap)
    for i in a + bb: L[i] += 1
    heapq.heappush(heap, (n1 + n2, k, a + bb)); k += 1
order = sorted([s for s in range(256) if L[s]], key=lambda s: (L[s], s)); code = 0; prev = L[order[0]]; cw = {}
for s in order:
    code <<= (L[s] - prev); prev = L[s]; cw[s] = format(code, f'0{L[s]}b'); code += 1
avg = (c * L).sum() / c.sum()
print(f"\nhuf: canonical Huffman code of this tensor's exponents, {avg:.3f} bits average (entropy "
      f"{-(c[c > 0] / c.sum() * np.log2(c[c > 0] / c.sum())).sum():.3f}):")
for s in sorted(cw, key=lambda s: -c[s])[:8]: print(f"  exponent {s:3d}: {100 * c[s] / c.sum():5.2f} %  code {cw[s]}")
print("  the 8 values:", " ".join(cw[int(x)] for x in e[:8]), f"-> {sum(len(cw[int(x)]) for x in e[:8])} bits for 8 exponents (raw: 64)")
