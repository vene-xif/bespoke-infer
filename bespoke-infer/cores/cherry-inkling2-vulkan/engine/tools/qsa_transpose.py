#!/usr/bin/env python3
"""Repack a QSAW v1 indexer file into QSAT v2: the two projection matrices per indexer are stored
in-dim-major (transposed) so the KB/Q kernels read them fully coalesced (lane = output dim).

QSAW v1 (little-endian): 64 B header + i32 vl[8] + per indexer (stride 2,950,160 B):
  wq f16[512 x 2304] @0, wk f16[128 x 2304] @2359296, q_norm_w f32[128] @2949120,
  k_norm_w f16[128] @2949632, w_head f32[4] @2950144.
QSAT v2: identical sizes/offsets, wk is now f16[2304 x 128] (wk_T - the KB kernel reads one input
dim per lane, so it wants in-dim-major); wq stays f16[512 x 2304] (the Q kernel streams its rows).
magic QSAW->QSAT, ver 1->2. Everything else byte-identical.
"""
import sys, numpy as np, hashlib

src, dst = sys.argv[1], sys.argv[2]
raw = bytearray(open(src, "rb").read())
LS, WQ, WK, NE, WQ_E, WK_E = 2_950_160, 0, 2_359_296, 2304, 512, 128
magic = int.from_bytes(raw[0:4], "little")
assert magic == 0x5153_4157, f"not QSAW: {magic:#x}"
assert len(raw) == 64 + 8 * LS, len(raw)
for l in range(8):
    base = 64 + l * LS
    wk = np.frombuffer(bytes(raw[base + WK:base + WK + WK_E * NE * 2]), dtype="<f2").reshape(WK_E, NE)
    raw[base + WK:base + WK + WK_E * NE * 2] = np.ascontiguousarray(wk.T).tobytes()
raw[0:4] = (0x5153_4154).to_bytes(4, "little")  # QSAT
raw[4:8] = (2).to_bytes(4, "little")
open(dst, "wb").write(raw)
print(dst, len(raw), "B sha256", hashlib.sha256(raw).hexdigest())
