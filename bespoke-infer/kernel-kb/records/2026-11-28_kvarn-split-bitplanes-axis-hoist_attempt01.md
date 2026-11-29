---
task: KVarN 5/6-bit KV tile decode (128 rows x 128 codes/tile, Inkling 2 Mini attn3) - split the code
stream into bitplanes and hoist the tile's affine axes out of the per-key/per-dim math
platform: gfx1030
stage: refine
state: memory-bound (decode KV read; the per-key ALU was large enough that hoisting still shows at 131k)
action: (1) split bitplanes for N==5/6 - low 4 bits of all 128 codes as a nibble plane (bytes [0,64) of
the row, one dword per 8 dims, the N==4 layout) + high N-4 bits as a second plane in dim order (N==5:
1 bit/dim at bytes [64,80), N==6: 2 bits/dim at [64,96)); unpack = two aligned dword loads + byte/u16
extract, q_j = ((lo>>4j)&15) | ((hi>>j|2j)&1|3)<<4 - zero cross-dword shifts, zero dynamic indexing.
(2) algebraic axis hoist in attn3 for ALL KVarN N: phase 1 stages QAK[h][qh][c] = QS[qh][c]*Ak[c] per
128-token tile in LDS (3x32 vec4) + subgroup-summed QBSF[h][qh] = sum_c QS[qh][c]*Bk[c], key loop = raw
codes x QAK dots, score = ck*(d_qh + QBSF) once per key x head; phase 3 keeps raw-code FMA tile
accumulators (t_acc/t_wb) and multiplies by Cv once per 128 keys on tile change.
compiled: yes (RADV, wave64)
correct: yes - selftest --filter kv 0 FAIL (attn2/attn3/attn_pf KVarN fmt 12/14/15/16/18 zero mismatches;
seal round-trip SNR bit-identical: q4 23.5/23.6 dB, q6 34.5/34.6, q8 39.4/39.0 vs block 36.2);
short.tokens KL vs same-engine bf16 EXACTLY the L-018 table (kvarn5 0.005814/99.45 %, kvarn6
0.004791/98.90 %, top-1 identical); balanced gates bit-identical (decode-check x2, spec-check long
widths 0,1,3,7 max |dlogit| 0.00e0)
tolerance: selftest attn rel 1e-3 / accrel 2e-3 (unchanged); KL/top-1 exact vs the L-018 table; logits
bit-identical on the non-KVarN paths
latency_ms: paired same-session sweep, ms/step 32k/131k (before -> after): balanced 14.4/17.7 -> 14.2/17.7,
q6_0 14.6/18.3 -> 14.4/18.4, q8_0 15.0/19.8 -> 14.7/20.0 (noise band, untouched paths);
kvarn4 14.5/17.4 -> 14.1/17.0 (hoist only), kvarn5 14.8/18.7 -> 14.6/17.8, kvarn6 14.9/19.1 ->
14.5/18.1, kvarn8 15.2/20.4 -> 14.6/19.7
speedup_vs_baseline: 131k vs the equivalent block format (after): kvarn6 1.017x of q6_0, kvarn8 1.015x of
q8_0, kvarn5 1.034x of q6_0 + ~balanced parity, kvarn4 1.041x of balanced (fastest recipe, +33 % capacity);
gains vs the 20a binary: kvarn5 1.051x, kvarn6 1.055x, kvarn8 1.036x, kvarn4 1.024x
verifier: cherry-inkling2-vulkan selftest --filter kv + selftest + kv_autoquant.py (aq.ref.short.ch64
bf16 reference) + bench-depth --depths 32768,131072 --steps 12 paired sweep + decode-check x2 + spec-check
verdict: adopted
---

## Evidence

Before the change the N==5/6 unpack (L-020a generic window path) merged 8 codes from one aligned uvec4 with
per-dim dynamic word-selects (`wd[di]`, di = (l*8+j)*N - win >> 5) and a conditional second shift; the
per-key K math was `v[j] = ck*(Ak[j]*q[j] + Bk[j])` + 3 head dots per dim, and the V math
`a[h][e] += w * Cv[c]*(Av*q[c] + Bv[c])`. After: codes read with 2 aligned dword loads + one byte/u16
extract (N==5) / u16 extract (N==6); K loop is raw-code FMA vs QAK (the query x Ak product and the whole
Q x Bk dot move per 128-token tile); V flushes Cv per 128 keys. The hoist applies to all N - kvarn4/kvarn8
(generic packer, L-020a unpack paths kept) gained 2.3-3.4 % at 131k from the hoist alone, proving the axis
math was a real cost, not the codes read. Seal packer: nibble accumulator + HN-bit accumulator per thread,
16 B vector stores (rows are 16-aligned at 80/96 B); pack/unpack mirror verified by the seal round-trip
gate + CHERRY_KV_DUMP-compatible CPU model (selftest::kvarn_row).

## Why it worked or failed

KV decode was streaming-bound, but attn3 runs 256 threads x 4 u-iterations per chunk and the per-dim
dependent shift/select chains kept the ALU busy enough to eat issue slots the loads wanted: removing ~5 of
the ~10 int/f32 ops per dim per key (K) and 2 per dim (V) landed 3.4-5.5 % on the KVarN arms. The
bitplane split kills the 8-way dynamic dword select + two-shift merge entirely (both planes dword-aligned;
`row*80/96` keeps every load aligned - 80 = 16x5). Algebra is exact (distribution over the finite sum), so
KL and seal SNR reproduce bit-for-bit - only the accumulation order of the dot moved. Bring-up red worth
recording: the QBS fold initially summed all gl_NumSubgroups slots per tile, but a 128-token tile is staged
by only half the waves - the other half's slots are never written and the LDS arena's stale bytes leaked
into every score (m = 1e21-scale in the attn3 gate). Fold only `[h*W/2, (h+1)*W/2)` + zero-init guard.

## When to apply

- Any sub-byte KV/weight packing where rows are dword-aligned: split codes into per-bitwidth planes
  (low nibble plane + high plane) instead of a contiguous bit stream - unpack becomes aligned loads.
- Any two-factor affine per (row, channel) or (token, channel) consumed inside a dot product loop against a
  loop-invariant query: hoist `Q[c]*A[c]` into LDS / registers per A-block and the `Q.B` bias-dot out of the
  row loop; keep per-row scalars (Ck, Av, Bv) as broadcasts + per-tile register accumulators.

## When not to apply

- Formats whose per-key cost is already one dword read + table lookup (N==4/8 unpack): split planes change
  nothing worth the layout fork (kept them on the contiguous stream; the hoist alone moved them).
- Non-aligned row sizes (odd N in the generic packer): plane starts lose dword alignment, back to shifts.
- LDS-starved kernels: QAK staging is +3 KiB LDS per workgroup (free on 64 KiB RDNA2, not on gfx803's 64 KiB
  at full occupancy targets).
