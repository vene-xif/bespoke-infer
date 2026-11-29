---
task: attn_pf.comp (dense-prefill flash attention, Inkling-2-Mini 48 L / 8 KV heads / hd 128), KVarN pool slots (fmt 12..18), prefill batch n = 512 rows x 8 heads x 3 j-slices, key depth up to 131072, LDS-staged block staging, f16/f32 mixed
platform: gfx1030 (RX 6900 XT, amdgpu compute TDR)
stage: refine
state: compute-bound (single-kernel runtime crossed the amdgpu compute preempt timeout)
action: split the KVarN attn_pf key range across grid.z using the tick's (ck, nch) chunk space (each dispatch scans its ck keys, writes its own partial slot, attn_merge folds it), and stage the KVarN per-tile axes (Ak f32 / Bk f16 / Cv f32) into LDS once per 128-key tile (double-slot, workgroup half per end tile) instead of reading them per (key, l-slice) item
compiled: yes
correct: yes
tolerance: selftest attn_pf kvarn round-trip vs CPU reference: 0 mismatches (fmts 12, 14, 15, 16, 18); prefill logit gates below
latency_ms: 348.6 (full forward of the 131072-token corpus at --chunk 512, whole run incl. load/quantize)
speedup_vs_baseline: baseline (single unsplit kernel over 131k keys) never completes: TDR wedge at ~297 s
verifier: see When to apply (forward --chunk 512 --last-only on g2/deep131072.tokens; selftest --filter kv)
verdict: adopted
---

## Evidence

- The unsplit KVarN attn_pf over a 131072-key row (512-row prefill batch, `--chunk 512`) ran ~297 s and died with
  "logical device has been lost" (amdgpu compute ring job timeout, self-recovering reset). The same corpus at the
  default `--chunk 64` (21-row batch) completes: ~13x less key-scan work per kernel launch.
- Block-format visits (q8_0/q6_0..., grid.z = 1, byte-identical write pattern) never wedged: KVarN per-item reads are
  wider (codes + row scalar + per-channel axes per (key, l8) item) than the 32-lane LDS stage path.
- After the split (grid.z = nch = ceil(nk / ck), ck from `attn_chunk`, min 512 keys): 131k `--chunk 512`
  forward completes in 348.6 s wall (kvarn6) / 311.0 s (kvarn4); 32k corpus: 58.7 / 57.2 s. The unsplit
  hoist-only arm was not measured on
  its own (both changes shipped in one build) - the wedge evidence above is for the un-hoisted kernel.
- Selftest: attn_pf kvarn fmt 12/14/15/16/18 prefill round-trip 0 mismatches after both changes (z = 0 path; z > 0
  covered by the 131k prefill + decode gates).

## Why it worked or failed

A single workgroup's serial key scan is the unit the TDR measures, and KVarN's per-item gather (scalar dword codes
load + row scalar + 16 axis loads per (key, l-slice)) makes the scan ~3x the cost of the block-format path. The
axis hoist (attn3's L-018 LDS-staging trick, ported to attn_pf's segment loop with a double slot for tile-
straddling 16-key blocks) removes the axis traffic but was NOT measured on its own (the split shipped in the same
build): the per-key codes + row-scalar traffic still scales with the full 131k range. The split bounds every
kernel's scan at ck keys regardless of depth - the same shape of fix as the chunked attn3 decode, reusing the tick's
chunking, the partial-slot layout and attn_merge unchanged (empty windows write m = -1e30 / l = 0 / acc = 0 slots,
which merge's softmax fold ignores). Alignment note: the split is only exact because a full-attention visit has
window = 0, so every row's lo equals the segment klo = 0 and the z-windows are exactly merge's chunk ranges.
Side effect: the replay-cache key gained the chunk-count bucket (grid.z is baked into recorded command buffers,
unlike attn3 whose grid comes from tick indirect args).

## When to apply

Any KV-format attention kernel whose per-item gather cost grows with context depth in one launch: chunk the key
range across grid.z (or workgroups) and fold with the existing partial merge before micro-optimizing the inner loop.
On gfx1030 keep every kernel's worst-case (deepest row, largest batch bucket) runtime well under the ~380 s ring
timeout (see deadends: prompts >= 160k wedge even block formats).

## When not to apply

Short contexts (nch = 1 degenerates to the old single dispatch) and block formats on the fast LDS-staged path -
their single-kernel scan is bounded and the split would only add merge traffic. Do not bake grid.z into a replayed
CB without adding its bucket to the replay key.
