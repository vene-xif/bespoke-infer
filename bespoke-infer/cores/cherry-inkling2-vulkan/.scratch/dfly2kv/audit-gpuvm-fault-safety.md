# GPUVM / OOB fault-safety audit — cherry-inkling2-vulkan/engine

Read-only static audit. No GPU, Cargo, Git or repo-file writes. Scope: `engine/shaders/*.comp|*.glsl`, `engine/src/{engine,dspark,qsa,gpu,model}.rs`. There is no `layer.rs` or `vk.rs` in this core; the equivalent dispatch/BDA code is `engine.rs`, `dspark.rs`, `qsa.rs`, and `gpu.rs`.

Verdict: **not clean**. One production-reachable OOB write (DSpark partial buffer), one dead-but-wired-wrong union header (very likely the D-UNION-class fault), one intra-workgroup selection race, and a few robustness gaps. Everything else listed is bounded by the cited invariants.

---

## A. Real, production-reachable hazards

### A1. CRITICAL — `dspark_attn` / `dspark_merge` can use chunk 512 of a 512-chunk partial buffer

Chain of evidence:

1. `engine/src/dspark.rs:109` — `ACHUNK = 512`.
2. `engine/src/dspark.rs:300` — `let dctx = (budget / (2 * KV_POS * n_lin.max(1))).min(ACHUNK * 256);` so `dctx <= 131072` (and stock reaches exactly 131072: `engine/LOG.md:267`).
3. `engine/src/engine.rs:3735` — host only checks `pos0 < d.dctx`, so `pos0 == 131071` is legal.
4. `engine/src/engine.rs:3748` — `nch_full = (pos0 + 8 + 255) / 256` → **513** at `pos0 = 131071` (512·256 = 131072, remainder 7).
5. `engine/src/engine.rs:3756-3762` — writes `nch_full` into `dtick[8]`, which is the indirect dispatch x count (`engine/src/dspark.rs:529-531`, `engine/src/gpu.rs:833-847`).
6. `engine/shaders/dspark_attn.comp:30-36` — `c = gl_WorkGroupID.x`, `k0 = lo + c*256`, `k1 = min(pos0+8, k0+256)`. For `c = 512`, `k0 = 131072 < k1 = 131079`, so the workgroup is live and writes its partials.
7. `engine/shaders/dspark_attn.comp:117-126` — writes `24 * 130` floats per `(c, g)`, i.e. `8 * 24 * 130 = 24,960` floats = **99,840 bytes** beyond the intended 512-chunk footprint.
8. `engine/shaders/dspark_merge.comp:14-18` — reads the same `nch` from `spec[5]` and loops `c < nch`, so it performs the matching OOB read (same 99,840-byte overrun).
9. `engine/src/dspark.rs:284` — `part = f32(scratch, g, 512 * 8 * 24 * 130)` = 51,087,360 bytes. The scratch arena is created with `chunk_bytes = 0` (`engine/src/engine.rs:843`, `engine/src/dspark.rs:218`), and `Arena::new_chunk` creates a buffer of exactly the rounded allocation size (`engine/src/gpu.rs:456-493`, `ALIGN = 256` at `gpu.rs:116`). There is no trailing slack after `part`.

A GPUVM permission fault just past the `part` buffer is the expected result; `0x20000000000` is consistent with an unmapped page immediately after a large exact-size allocation **[INFERENCE — address not present in this repo]**. The 2DSD drafter is safe (`dctx ~5,570`), but the stock 131k drafter reaches the bad boundary.

Fix direction (not applied, per instructions): either bound `dctx <= ACHUNK*256 - 8` before allocating the KV planes and assert `nch_full <= ACHUNK` in `spec_draft`, or allocate/size `part` and `dspark_merge` for 513 chunks. The host-side bound is the cheaper fix; the shader must not be relied on to clamp its indirect grid.

### A2. MEDIUM — `qsa_sel` reads `sel[]` before thread 0 has written it

`engine/shaders/qsa_sel.comp:123-148`:

- line 123: `barrier()` after `s_thresh`/`s_pre` are published.
- lines 125-143: only `t == 0` writes `I32(selb).v[...]` (131, 139, 142).
- lines 145-147: **all 256 lanes read `I32(selb).v[k]`**, with no intervening `barrier()`.
- line 149: the barrier is *after* those reads, too late.

The dense path (lines 48-55) is safe because each lane reads back only what it wrote. In the sparse path the bitmap (`ubit`) can be polluted with stale block IDs from a previous visit (>= current `nblk_g`), and the selection can be non-deterministic. This is **not a direct fault path**: `attn_qsa.comp:101-102` skips sel keys `>= kme`, `attn_qsa.comp:244` and `:277` skip invalid/`> pos` keys, and stale ids are always `< nblk` (so their bitmap word is in bounds). Fix direction: insert `barrier()` between line 143 and line 145, or have every lane write its own `sel[k]` entries as in the dense path.

### A3. LOW — bitmap row stride uses `nblk >> 5` instead of `ceil(nblk/32)`

`qsa_sel.comp:53,147` and `qsa_union.comp:14,18-20,27,33,49` use `p.nblk >> 5`, while `qsa.rs:134,138` allocate `(nblk+31)/32` words per row. When `nblk % 32 != 0` (e.g. `ctx` not a multiple of 128 tokens), rows alias/shift. Bounds remain inside the allocation (floor stride is smaller than ceil), so this is a correctness defect, not a fault. Relevant if `qsa_union` is ever enabled; `qsa_sel` alone only writes its own row's shifted words.

---

## B. Latent / dead-code hazards — must be fixed before any D-UNION-style path is wired

### B1. CRITICAL (latent) — `qsa_union` header sizing is ~32× too small

- `qsa_union.comp:35` writes `U32(p.uhead).v[8u + pos]`, where `U` is counted at lines 18-22 and `pos < U`.
- `U <= min(nblk, nrow * kblk)`. With the intended decode geometry `nrow = 8`, `kblk = 512`, `U <= 4096`, so the last write is `uhead[4103]` = byte 16,412.
- `qsa.rs:135` allocates `8 + (4 * cfg.kblk + 288) + 8` **bytes** = 2,352 bytes for default `kblk = 512` (588 u32). That is roughly 7× too small at `U = 4096`, and ~32× too small at `kblk = 65536`.
- `qsa.rs:153` (`cache_bytes`) accounts `8 * (4 * kblk + 288) * 4` bytes for this slice — inconsistent with the actual allocation by ~32×, so pool-fit math is also wrong.
- `qsa.rs:136` allocates 12 bytes for `qargs`; `qsa_union.comp:43-45` writes exactly 3 u32 — that part is fine.
- `qsa_union.comp:33` uses `1u << r` with no `r < 32` guard, and packs a 16-bit rowmask at line 35; any `nrow > 16` silently loses rows, `nrow > 32` is undefined shift behavior.
- **No Rust dispatch site exists**: `g.pipe("qsa_union", ...)` / `dispatch` appears only in generated `target/` files, not in `engine/src/*.rs`. The shader is compiled by `build.rs` but never submitted. Current production cannot trigger this; a D-UNION bring-up that wires it without fixing `uhead` allocation will write ~10 KiB past a 51-chunk-sized buffer and likely GPUVM-fault. Fix direction: allocate at least `(8 + nrow*kblk) * 4` bytes (and make `cache_bytes` agree), or cap `U` to the header capacity.

### B2. MEDIUM (latent) — `attn_qsa_u` push layout is a BDA trap if enabled

`attn_qsa_u.comp:26` adds `uint64_t uhead` as the **12th** u64 (offset 88), shifting `nmax, slot, nsw, ...` to offset 96. `engine/src/engine.rs:2105-2128` builds the push for `attn_qsa` with only 11 u64 (no `uhead`). If someone swaps the pipeline name to `attn_qsa_u` without adding a `.p(uhead)` at that exact position, `uhead` aliases `nmax | (slot << 32)` — a plausible non-null but invalid BDA. The field is currently **unused** in the shader, so no dereference/fault today; it becomes a direct fault the moment the union gather reads it. `attn_qsa_u` has no dispatch site in `engine/src/*.rs`; it is byte-identical to `attn_qsa.comp` apart from that extra field.

### B3. LOW — push-constant range larger than the Vulkan minimum, unchecked

`engine/src/gpu.rs:407-409` hardcodes a 256-byte push-constant range and never checks `limits.max_push_constants_size` (Vulkan minimum is 128). The listed shaders need at most 144 bytes (`attn_qsa_u.comp`, `attn_pf.comp`), so a 128-byte device fails pipeline creation, not a GPUVM fault. Add a boot-time `ensure!(max_push_constants_size >= 256)` for portability; target RADV/llvmpipe expose 256.

---

## C. Clean bounds / invariants (with references)

### `qsa_sel.comp` (dispatch `engine.rs:2007-2015`)
- Grid x = `k.n <= SPARSE_ROWS = 8` (`engine.rs:657`, `engine.rs:1999-2002`); `ncap = k.n`, so `r < 8` and `slot = i < 8`.
- Score reads: `qs.score` is `8*8*nblk` f32 (`qsa.rs:128`), per-slot base at `engine.rs:2005`; `nblk_g = min((pos+1)>>2, p.nblk)` (`qsa_sel.comp:45`), all scalar/vec4 reads guarded (`63-78`, `127-136`).
- `sel` writes: base `(r*8+slot)*K*4`, `K = cfg.kblk` matching `qsa.rs:129`; max word `(64*K - 1)` (`47-54`, `131-142`).
- `ubit` writes: `b < nblk_g <= nblk`, word `(b>>5) < nblk>>5`; within `qsa.rs:134` allocation (see A3 for row aliasing).
- Histogram indices `key16(...) >> 8` and `& 255` are in `[0,255]`; tail quads are masked by `bx/by/bz/bw` (`66-78`, `99-109`).
- Only A2 (race) is open.

### `attn_qsa.comp` / `attn_qsa_u.comp` (dispatch `engine.rs:2097-2129`)
- `qattn = ceil((4*min(kblk,nblk) + 1056)/512)` (`engine.rs:2019`); with `kblk <= 65536` (`qsa.rs:171`) → `qattn <= 522`; `k.n <= 8` → at most `522*8*8 = 33,408` partials. `PART_BYTES/1568 = 42,849` partials (`engine.rs:34,147`), so `dst` at `attn_qsa.comp:79-84,241-252,317-322` stays in `b.part` (`engine.rs:875`). Default `kblk=512` uses 448 partials.
- Speculative `sel` load concern is clean: even if the compiler speculated `I32(selb + (gs>>2)*4)` for window slots (`attn_qsa.comp:50-53`, called at `:101,:243,:287`), max `gs < qattn*512 <= 4*kblk+1567`, so the address is at most `selb + (kblk+392)*4`; with slot base `7*kblk*4` the total is `< 32*kblk+1568` bytes, well inside the `256*kblk`-byte `sel` slice (`qsa.rs:129`).
- Key/DMA guards: sel keys `>= kme` skipped (`:102`), V staging requires `key <= pos` and non-sentinel (`:244-245`), phase 3 skips `VSC == 0xFFFFFFFF` (`:277`). No zero-BDA dereference.
- Pool page index `key >> 8 <= 2047` because `MAXPAGES = 2048` (`engine.rs:144`) and `key <= pos < MAXPAGES*PAGE`; batch idx `r0 + (key-base) < nmax` for rows of the same sequence; `tabr` uses `dist = min(pos-key, extent)` and `(r*24 + g*3)` with `r < 8, g < 8`, matching the `n*24*(extent+1)` f32 table (`engine.rs:873`).
- Tail-ring `key % tail_cap` (`attn_qsa.comp:46`) is only reached for KVarN slots with `tail_cap > 0`; block-format slots have `sealed == base` (`:68`), making the tail branch inert. `sealed` read `U32(p.sealed).v[res*8 + slot]` matches `engine/src/engine.rs:2035` push and the `[res][8]` allocation.
- `attn_qsa_u` is the same code plus an unused `uhead`; see B2.

### `attn_pf.comp` (dispatch `engine.rs:2057-2096`)
- Push layout matches: 12 u64 then 11 u32 + f32 (`attn_pf.comp:18-23` vs `engine.rs:2060-2084`).
- `RT=21`, `KB=16`: `QS` not used; `sidx(v4) <= 35` (`attn_pf.comp:34`) for `Ks/Vs[16][36]`; `Tb[qi][key]` with `qi <= 62, key <= 15` → index ≤ 1069 of 1071 (`:44`); LDS KVarN axes `h < 2, c < 128` (`:51-53,121-134`).
- Query load `r*3072 + (g*3+hj)*128 + sl*32 + e` < `r*3072+3072` (`b.q` has ≥ `n*3072` f32); `r/sink/rq` indices bounded by `n` and 24/384 (`engine.rs:865-867`).
- Split grid `gz` from `attn_chunk` (`engine.rs:2091-2092`) ≤ `PART_BYTES/(n*8*392*4)`, so `(r*8+g)*nch + c` fits `b.part` (`engine.rs:34,875`). The sparse `bg` stride widening `w[5] = nchf+1` (`engine.rs:1691-1694`) stays below that cap because `ck >= 512` and is 256-rounded (`engine.rs:33-36`), so `nchf <= ~2/3*nch_max` at all reachable `maxkeys <= MAXPAGES*PAGE`.
- Tail branch (`:168-170,257-261`) is guarded by `sealed <= kpos < base` with `sealed == base` for non-KVarN; `tail_cap > 0` for KVarN. `p.tres` is pushed as `ntslots()*2*tail_cap*2048` (`engine.rs:2083`), matching the tail allocation.
- `relb` load requires `dist < p.extent` (`:199-204`), so max float index is `extent*64-1`; bias table row bounded by `p.extent+1`.

### `gemm2.comp` (dispatch `engine.rs:1245-1271` dense, `1360-1393` MoE)
- Push structs match exactly: 8 u64 + 9 u32 (`gemm2.comp:88-93`; `engine.rs:1249-1266` and `1374-1391`). No field shift.
- Split-K output bound asserted on the host: `ks * NMAX * t.rows() * 4 <= gsplit.bytes` (`engine.rs:1247`), and shader writes `y + z*expert_bytes*4 + (yr*ldy + m)*4` with `m < p.M`, `tok < n_tok` (`gemm2.comp:166,300-311`).
- Weight rows guarded by `m0 + r < p.M` in all decode paths (`gemm2.comp:106,197,210,223`); `raw_load` reads at most 6 bytes past a row for `SBB=98`, covered by the 64-byte per-tensor slack (`model.rs:195-196`, `gemm2.comp:101-119`).
- Invalid-token X lanes get a valid base `p.x + 0` and are zeroed after the speculative load (`gemm2.comp:155-162,172-177,246-249`), so no null BDA even under speculation.
- MoE `wbase += e*expert_bytes` (`gemm2.comp:129-136`) uses indices emitted by `moe_route.comp:26-30`; default `cap=64`, `n_exp<=128`, `np<=8192` gives `ni <= 256`, matching `pitems` capacity (`engine.rs:890-891`). Env overrides `AUX_GU/AUX_DN` that shrink `cap` can exceed that capacity — a debug-only hazard outside the six shaders.

### `dspark_attn.comp` (dispatch `engine/src/dspark.rs:519-532`)
- Push matches: 7 u64 + 3 u32 + f32 (`dspark_attn.comp:14-23` vs `dspark.rs:527`).
- `QS[24][32]`: `u < 768` → `pp = u>>5 < 24`, `qi = u&31 < 32` (`:39-43`); `S[24][256]`, `ML[48]`, `AV[24][128]` indices bounded by `pp < 24`, `t < 256`, `dd < 128` (`:70,91,115,120`).
- q8_0 KV row: `slot = key % 1056` for SWA or `slot = key < pos0 < dctx` for linear; `(slot*8+g)*136 + blk*34 + lb + 3 <= +135` (`:52-59,103-107`). In-block rows `br = key-pos0 < 8`, `g < 8`, `dd < 128` (`:64-66,109-110`), within `self.k/v` = `8*1024` f32 (`dspark.rs:275-276`) and `self.kblk/vblk`.
- Softmax uses subgroup size-agnostic strides (`nsg = 256/nl`, `:78-92`), fixing the historic RADV wave64 bug (`engine/LOG.md:269-270`).
- Only the chunk-count bound in A1 is broken.

### BDA / descriptors / barriers
- Every listed pointer comes from `Arena::alloc` (`gpu.rs:478-493`) or `CardWeights::get` (`model.rs:153-157`); buffers are created with `buffer_device_address(true)` (`gpu.rs:216`) and addresses obtained via `get_buffer_device_address` (`gpu.rs:332,361,393,472`). No zero/null BDA is dereferenced in the listed shaders; optional zero pointers in `attn2` pushes are gated by their mask bits, and `attn_qsa` uses a sentinel branch, not a null pointer.
- Indirect args are written by the host before submit (`engine.rs:1697-1703`, `dspark.rs:268`, `engine.rs:3754-3762`); `Rec::dispatch_indirect` reads exactly 12 bytes (`gpu.rs:833-843`).
- Every dispatch is followed by a barrier unless explicitly grouped; grouped sequences are closed before the next dependent stage (`gpu.rs:666-705,787-808,833-847`). Cross-workgroup global writes in `qsa_sel` target disjoint rows.

---

## D. Bottom line

1. Production can still fault: bound `dctx`/`nch_full` to 512 chunks (A1) before claiming GPUVM safety. This is the only production-reachable OOB found.
2. The 0x20000000000 D-UNION-style fault is best explained by an enabled union-header path with a wildly undersized `uhead` (B1); that path is dead in this tree, so verify the bring-up binary did not wire it. **[INFERENCE]**
3. Fix A2 for deterministic selection; fix A3 if non-power-of-two context sizes are supported.
4. Do not enable `attn_qsa_u`/`qsa_union` without the push-layout and sizing fixes in B1/B2; add the `max_push_constants_size` boot check in B3.
5. All other bounds checked above are clean under the stated host invariants (`MAXPAGES`, `NMAX=1024`, `SPARSE_ROWS=8`, `kblk<=65536`, 64-byte weight-row slack).

No files in the repository were modified.
