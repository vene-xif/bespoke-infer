# Blueprint: DSpark Deep Speed + Prefill TDR (32k-131k)

## Scope / Files (read-only audit)
- bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/dspark_attn.comp
- bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/dspark_merge.comp
- bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/attn_pf.comp
- bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/dspark.rs
- bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs

## 1. Prefill TDR Risk

### 1.1 dspark_attn during draft rounds (not a TDR hazard itself)
- dspark.rs record_range (~line 525) dispatches dspark_attn via dispatch_indirect over dtick.sub(48|32, 12).
- dtick words 8/9/10 (full) or 12/13/14 (SWA): (nch, 8, 1) (dspark.rs lines 3735-3741). grid.x=nch, grid.y=8 (KV heads), grid.z=1.
- Shader: c=gl_WorkGroupID.x (line 30), k0=lo+c*256, k1=min(pos0+8, k0+256) (lines 33-34). Each workgroup handles <=256 keys only; never walks 0..pos.
- nch_full=(pos0+8+255)/256 capped by ACHUNK*256=131072 (dspark.rs lines 109, 300). At 131k, nch_full~512, grid.x=512, 512*8=4096 workgroups. Bounded work; no TDR from dspark_attn.

### 1.2 attn_pf: block-32 recipes (p0 / balanced) run UNSPLIT -> real TDR risk
- engine.rs lines 2071-2075:
  let gz = if sp[0] >= 12 { attn_chunk(...).1 } else { 1 };
- attn_pf.comp line 67: bool ksplit = kvn_fmt(KQ); true only for KVarN. For block formats ksplit=false, so lines 111-112 collapse to kb_lo=klo, kb_hi=khi (full range up to ~131k). Outer loop lines 113 for (kb=kb_lo; kb<kb_hi; kb+=16) stages 16 keys at a time over the entire range in one dispatch - the exact shape that exceeded the 10s amdgpu TDR at 131k (L-020a comment lines 8-13).
- kv.glsl format indices >=12 are KVarN; p0/balanced block recipes are <12, so they take the unsplit branch.

### 1.3 Work per unsplit block-format dispatch at 131k (one tile, one KV head)
- Key blocks: 131072/16 = 8192 blocks.
- Per block: stage 16 K + 16 V, then 63 queries x 16 keys x 128 dims ~ 129k MACs.
- Per tile: 8192 x 129k ~ 1.06e9 MACs; x8 KV heads ~ 8.5e9 MACs + ~1 GB K/V staging traffic.
- Splitting into ck~512-key chunks bounds each dispatch to 512/16=32 blocks ~ 4.1M MACs per head.

### 1.4 Required fix (block formats must split too)
1. attn_pf.comp: decouple ksplit from kvn_fmt. Change line 67 to split whenever the tick carries more than one chunk:
   bool ksplit = (nch > 1u);
   where nch = U32(p.tick).v[5u + 2u*p.which] (line 65). Keep KVarN tile-axis staging gated on kvn_fmt(KQ) only (line 119 condition becomes if (kvn_fmt(KQ) && ksplit && ...)), so block formats skip tile-axis staging entirely.
2. engine.rs lines 2071-2075: unify gz to always use the tick's nch:
   let gz = attn_chunk(k.n, if which==0 { k.maxkeys.0 as usize } else { k.maxkeys.1 as usize }, if which==0 { ckf_min() } else { 256 }).1 as u32;
   (KVarN matches previous; block formats rise from 1 to nch.)
3. With ksplit=true, shader writes only chunk z (line 239) and chunks=0 (line 245) skips empty-chunk fill; attn_merge (already called, engine.rs line 2136) folds the nch partials exactly as for KVarN.
4. Keep chunk floor ckf_min()=512 (engine.rs line 29, env AUX_CKF) so even at 131k, nch~256 and each dispatch scans <=512 keys - comfortably <2s (target 5x below 10s TDR).

### 1.5 dspark_attn (draft path) TDR: none, but verify chunk cap
- Full-attention nch_full capped at 512 by ACHUNK*256 (dspark.rs lines 109, 300). At pos0=131064, nch_full=512, exactly the part-buffer size (512*8*24*130 floats, dspark.rs line 284). Do not allow pos0 to push nch_full to 513; the min(ACHUNK*256) cap already prevents it. No code change needed, but keep the invariant.

## 2. Decode Speed of dspark_attn at 32k-131k

### 2.1 Current numbers
- KV precision: drafter K/V are q8_0 (136 B per 128-dim head, 8 heads -> 1088 B/pos; dspark.rs line 107 KV_POS). K/V read per full-attention pass: 2 x pos x 1088 ~ 284 MB at 131k.
- Workgroup: 256 threads; LDS ~ 12 KB (QS[24][32] vec4, line 24) + 24 KB (S[24][256] float, line 25) + 12 KB (AV[24][128], line 27) + 0.2 KB (ML[48], line 26) ~ 48 KB. On RDNA2 (64 KB LDS per WGP) this allows 1 workgroup per CU -> occupancy is LDS-limited.
- Grid: nch x 8 workgroups (nch ~ 128 at 32k, 512 at 131k). At 32k that is 1024 WGs - enough to fill 80 CUs even at 1 WG/CU. min_dctx is 16384 (dspark.rs line 304), so nch >= 64 always in practice.
- Bandwidth: ~148 MB (full layer 144 MB + 2 SWA layers ~ 4.4 MB) per draft round. RX 6900 XT 507 GB/s -> ~0.29 ms pure memory time. Attention is not the bandwidth bottleneck; GEMMs are. But LDS-limited occupancy and redundant work leave headroom unused.

### 2.2 Concrete optimizations (bit-exact or KL-safe)

A. Remove AV[24][128] and the half-split (bit-exact, -12 KB LDS)
- dspark_attn.comp lines 95-122: phase 3 splits 256 threads into two halves (128 dims x 2). Half 1 writes AV[pp][dd] (line 115), half 0 reads it (line 120) after a barrier (line 118).
- Restructure phase 3 to 128 threads, each owning one dim dd and accumulating all keys (j=0..nk, step 1) into a[24]. Delete lines 27, 114-116, 118, and the AV array. Saves 12 KB LDS (48 -> 36 KB) and one barrier; bit-identical if the loop walks keys in the same order.

B. Store S[24][256] as f16 (KL-safe, -12 KB LDS)
- Scores consumed only by exp(S-mx) and multiplied by V (f32). Storing S as float16 halves LDS from 24 KB to 12 KB, bringing total to ~24 KB -> 2 WGs/CU. Precision loss <= 1 ulp in score; argmax ties unaffected in practice. Gate behind a specialization constant like attn_pf's FP16 (constant_id) so the f32 build stays bit-identical when desired.
- Alternative if bit-exact mandatory: keep f32 S and accept 1 WG/CU.

C. Increase chunk size from 256 to 512 keys (tunable, -merge overhead)
- dspark_attn.comp assumes 256 keys per chunk (comment line 2; k0+256 lines 33/34). ACHUNK=512 is the number of chunks in the part buffer, not keys per chunk.
- Doubling keys/chunk halves nch, halves dspark_merge iterations (merge line 17: for c in 0..nch), halves dispatch overhead. Cost: S becomes [24][512] (+24 KB LDS) and AV (if kept) doubles - incompatible with B unless S is f16. Recommend making chunk size a specialization constant (256 default, 512 opt-in via AUX_DCHUNK) and benchmarking; keep 256 as safe default.

D. Avoid redundant Q loads across chunks (minor)
- Lines 39-43 load QS[24][32] in every chunk workgroup. Hoisting Q into a device-global read-only buffer and having phase-1 threads read Q directly would remove the broadcast LDS but cost 24x more bandwidth per key. Do not do this - the LDS broadcast is the better trade. No change.

E. KV precision for the drafter: keep q8_0
- q8_0 (136 B/head) vs f16 (256 B/head) saves 47% bandwidth (284 -> 152 MB at 131k) but requires changing KV_POS, the q8 unpack (lines 51-61), and V dequant (lines 103-111), and risks KL drift. Attention is already 0.29 ms, so the win is negligible. Only pursue if profiling shows attention > 1 ms per round. Deferred.

F. Merge kernel micro-optimization (dspark_merge.comp)
- Line 17 loop for c in 0..nch reads 130 floats per chunk per (row, head) workgroup. With nch up to 512, that is 66 KB of reads per workgroup x 192 workgroups = 12.7 MB - fine. The serial exp chain is the latency; unrolling not possible across nch (runtime). No change recommended unless nch grows beyond 1024.

### 2.3 Expected outcome
- Fix 1.4 eliminates the block-format prefill TDR by bounding each attn_pf dispatch to <=512 keys.
- Fixes 2.2 A+B take LDS from ~48 KB to ~24 KB, doubling occupancy on RDNA2; expected modest (5-15%) decode uplift on long-context draft rounds, dominated by GEMMs, not attention. Verify with existing harness (AUX_NO_ATTN_PF / AUX_NO_ATTN3 env toggles and selftest in selftest.rs lines 1579-1664).

## 3. Verification Plan (zero-GPU for this audit)
- Code review of the two edits above against attn_pf.comp and engine.rs.
- On the GPU owner's next run: smoke at 32k/64k/131k prefill; check TDR absence in dmesg/amdgpu logs; compare argmax parity vs. unsplit on a short context.
- For dspark_attn: rebuild with AV removed + f16 S, run selftest dspark attention reference (selftest.rs ~1579-2113) for max-error bounds.
