# n-gram rows in 4 KiB-aligned pages: R rows per page, each page = R u16 offsets + R x 160 sign/mantissa bytes + the
# rows' Huffman exponent codes (one table per shard sample); over-budget pages spill to a side store (pk12 rows).
import numpy as np, heapq, json
import sys
v = np.fromfile(sys.argv[1] if len(sys.argv) > 1 else '/mnt/barbara/bespoke/scratch/bf16pack/ngram.u16', dtype=np.uint16).reshape(-1, 160)
e = ((v >> 7) & 0xFF).astype(np.int64)
c = np.bincount(e.ravel(), minlength=256)
items = [(int(n), i) for i, n in enumerate(c) if n]; heap = [(n, k, [i]) for k, (n, i) in enumerate(items)]; heapq.heapify(heap)
L = np.zeros(256, np.int64); k = len(heap)
while len(heap) > 1:
    a = heapq.heappop(heap); b = heapq.heappop(heap)
    for i in a[2] + b[2]: L[i] += 1
    heapq.heappush(heap, (a[0] + b[0], k, a[2] + b[2])); k += 1
rowbits = L[e].sum(1)                                   # exponent code bits per row
rowbytes = 2 + 160 + (rowbits + 7) // 8                 # offset + sign/mantissa + codes (byte-aligned rows)
print(f"rows {len(rowbytes)}, mean row {rowbytes.mean():.1f} B (pk12 241 B, raw 320 B)")
for R in (16, 17, 18, 19):
    n = len(rowbytes) // R * R; pg = rowbytes[:n].reshape(-1, R).sum(1); spill = (pg > 4096).mean()
    per_row = 4096 / R; tot = (4096 + spill * R * 241) / R    # slot + spilled rows kept as pk12 rows
    print(f"R={R}: {per_row:.1f} B/row slot, {100*spill:.3f} % pages spill -> {100*tot/320:.1f} % of BF16, table {102.4*tot/320:.1f} GB")
print("pk12 today: 241 B/row unaligned = 75.3 %%; a row straddles two 4 KiB blocks with p = %.1f %%" % (100 * 240 / 4096))
