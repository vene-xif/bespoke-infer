# L-027 v3 (ready) — D-DET restore + device draft→verify handoff + router-fuse / packed loop-control GEMV
## (bit-exact, GPUVM-safe, deadlock-free; every audit blocker resolved)

Hand-off target: `omp-beam-worker`. Read-only design session 2026-11-28/29; **no GPU, no cargo, no
git writes, no repo file touched**. Paths relative to `bespoke-infer/cores/cherry-inkling2-vulkan/`
unless stated. This document **supersedes** `plan-l027-device-verify-and-router-fuse.md` wherever
they conflict, and resolves **every** finding of `audit-l027-and-qsa-sel.md` (disposition map §1).
Evidence numbers inherited from the v1 plan §0 that the audit did not challenge stand (unit budget
§B.0, L-004's 4.7 µs/dispatch, the 37.04 ms/round round profile).

**v3-ready patch pass (2026-11-29, vs `audit-l027-v2-signoff.md`):** the three findings the
sign-off withheld READY on are patched **in place**; everything already signed off — D-DET §2
(audit §2 PASS), A-2 §3.4 (PASS), B-2 §4.1 (PASS), the §3.1 geometry and all HIGH/MEDIUM
resolutions — is carried **untouched**. Patch log:

1. **§3.3 (audit §1, Q4_K helper coverage):** chunk loop corrected to `n = 0..3` — four 64-value
   chunks per 256-value superblock, matching HEAD `sdk/weights/src/gguf_dequant.rs` `Q4_K | Q5_K`
   arm (line 78), whose `for (n, j) in (0..256).step_by(64).enumerate()` (line 91) covers
   n = 0,1,2,3. Adjacent required correction from the same audit section: §3.2's row-byte check
   derives from `GgmlType::block(self) -> (usize, usize)` (`sdk/weights/src/gguf.rs:65`);
   `block_bytes()`/`block_elements()` do not exist in HEAD.
2. **§4.2 (audit §3, router relay memory ordering):** replaced with an explicit Vulkan-memory-
   model pairing — uniform `memoryBarrier()` device fence → uniform workgroup `barrier()` →
   `atomicAdd(…, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease)` on the
   counter → uniform workgroup `barrier()` broadcast. **Compile-verified in-memory 2026-11-29**
   with this machine's `glslc` (shaderc 2026.1 / glslang 16.1.0, exact `engine/build.rs` flags
   `-O --target-env=vulkan1.3 -Ishaders`) against the repo's real `common.glsl`: clean compile +
   `spirv-val --target-env=vulkan1.3` pass; emitted constants disassembled and pinned in §4.2.
   Four toolchain quirks the audit's suggested transcriptions would have hit are documented there
   (the `#pragma use_vulkan_memory_model` requirement above all).
3. **§3.6 (audit §4, deferred-seal error path + CB retirement):** `pending_seal` is peeked — never
   `take()`-ed — across the fallible submit; consumed only on the `Ok` branch; the command buffer
   is freed only after a completion-proof fence wait, otherwise parked in a new `Card.cb_retire`
   list reaped at the next successful `gpu::wait(fences[0])`. No `Drop` on `Rec` (gpu.rs), so
   manual `free_command_buffers` — exactly the old seal path's discipline — is now mandatory on
   every consumption path.

**Re-anchor discipline (binds this spec):** the tree is mid-L-024c/L-025 edits; every anchor carries
its quoted symbol text, never a raw line number.

**Ownership / do-not-touch (inherits v1 §0, one carve-out):** `qsa*.comp`, `attn_qsa*.comp`,
`qsa.rs`, the QSA/attn_qsa regions of engine.rs (L-024c/D-UNION); `gemm2.comp` + `attn_pf.comp`
(L-023b); L-025's dense WAVES clamp, `CHERRY_MOE_SORTED`, XLDS probe, dspark_attn AV/f16S, dsnap
gate, serve env hoists; `mmv*.comp`/`topk.comp`/`conv.comp`/`ctrl*.comp` stay byte-identical (new
pipelines copy their source).
**Carve-out (new):** `qsa_sel.comp`'s **emission block only** (§2 below) is in scope as commit 0.
Justification: G3 is a *determinism* gate (`spec-check` must repeat identically), and HEAD's
parallel atomic emitter makes it unpassable at 32k — `engine/LOG.md` records union=1 runs 27 → 0 →
48 mismatches and union=0 runs 27 → 50 → 0 (`kernel-kb/records/2026-11-28_l024c-dunion_attempt01.md`
attributes the moving positions to `qsa_sel` threshold-bin atomic order). D-DET is a self-contained
shader hunk (no buffer/push/ABI change) that L-024c's own record names as a prerequisite. Everything
else in `qsa*` stays L-024c-owned.

---

## 1. Audit disposition map

| audit finding | severity | v2/v3 resolution |
|---|---|---|
| §1 D-DET regression (`9c4f38d` restored atomic emitter; HEAD blob `9132f28c…` = `9c4f38d`) | — | §2: commit 0 restores deterministic emission as a **parallel prefix-count scan** (NOT the `7d0dfca` thread-0 serial walk, NOT a revert of `9c4f38d`); v2 additionally fixes a non-uniform-trip-count barrier bug the L-022 §1.2 sketch contained. Sign-off audit §2: **PASS** under the wave64 contract; carried untouched |
| A-1 Q4_K sketch omits the full 6-bit scale mapping | BLOCKER | §3.3: the helper is a direct transcription of `sdk/weights/src/gguf_dequant.rs` `Q4_K | Q5_K` arm, Q4_K specialization, with exact rounded temporaries. **v3:** chunk loop `n = 0..3` — all four 64-value chunks (256 values per superblock, 2304 per row), quant bytes `16..=143`, scale pairs `sm(0/1)…sm(6/7)`, matching `gguf_dequant.rs:78` arm / `:91` loop exactly; §3.2 row check via `GgmlType::block()` (no `block_bytes`/`block_elements` in HEAD) |
| A-2 H2 uses the recorded power-of-two bucket as W | BLOCKER | §3.4: H2 derives `w = tick_n(p.tick) - 1u` device-side; `tick_nout == tick_n` asserted host-side; W=2 + all W=1..7 through the real record/replay path. Sign-off audit §2: **PASS**; carried untouched |
| A-3 deferred KVarN seal has no terminal/error drain | BLOCKER | §3.6: `Engine::drain_seal` + a mandatory call-site list (plain tick, `spec_off`, rewind flush, non-handoff round, `spec_round_begin` failure); `pending_seal` is never dropped. **v3 (sign-off §4):** `pending_seal` is peeked across the fallible submit and consumed **only** on `Ok` (a failed submit leaves the CB unqueued and the seal pending — no error-path loss); every consumed seal CB is retired on an execution-completion proof (`cb_retire` + `reap_cb`), because `Rec` has no `Drop` and a failed wait must never free a possibly-still-executing CB |
| A-4 embedding alloc lacks slack; geometry unvalidated; **the plan's `10368 B/row` and `2,086,383,040 B` are wrong** (the audit's arithmetic inherited the row_bytes error) | HIGH | §2.2/§3.7: Q4_K is `(256, 144)` per the tree's own `sdk/weights/src/gguf.rs` (`Q4_K => (256, 144)`); row_bytes = `dims[0]/256·144` = **1296 B**, total = **260,527,104 B (≈ 249 MiB)**; nothing is hardcoded — `row_bytes`/`nbytes` come from `TensorInfo::row_bytes()`/`nbytes`; `+ 64` trailing slack per `kernel-kb/deadends.md` (page-sized weight allocs); full `ensure!` geometry block at attach. Sign-off audit §1: geometry **PASS**; carried untouched |
| A-5 new round API bypasses `run_cb`'s safety planning | HIGH | §3.5: shared `plan_batch()` (KVarN straddle refusal, `multi`, `write_tick`, QSA stream/short-chain/D-UNION gates) used by both `run_cb` and `spec_round_begin` |
| A-6 `precise` placement must prove no FMA/reassociation | MEDIUM | §3.3/§3.8: explicit rounded temporaries everywhere, `precise` on every reachable mul+add/sub, RADV ISA gate, bitwise tests over random real rows **and scale-heavy rows** |
| A-7 `usize::MAX` rewind-only dcache sentinel vs `(w, dev)` key | MEDIUM | §3.9: one key space `HashMap<(usize, u8), Rec>`; rewind-only = `(usize::MAX, 0)`; draft = `(w, dev)`; no aliasing possible |
| B-1 router relay deadlock / incomplete `rlog` | BLOCKER | §4.2: relay rewritten — exactly one atomic per **workgroup** after a workgroup `barrier()` that **all** invocations enter, winner-only scan with barriers entered uniformly by that workgroup; deadlock-free proof (nobody ever waits); single-WG fusion variant **rejected** with the bandwidth arithmetic. **v3 (sign-off §3):** the pairing is made explicit and **compile-verified**: uniform `memoryBarrier()` device fence + uniform workgroup `barrier()`, then `atomicAdd(…, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease)` (module declares `VulkanMemoryModel` + `VulkanMemoryModelDeviceScope` via `#pragma use_vulkan_memory_model`; emitted SPIR-V constants pinned in §4.2); re-arm via `atomicExchange(…, gl_SemanticsRelease)` |
| B-2 mirror chosen from raw, not effective, tune choice | BLOCKER | §4.1: single helper `mmv_eff()` replicating `mmv_l`'s post-choice rewrites (`(100..4000) && nb > 1 → 0`, `AUX_NO_MMV7/3 → 0`); fused/packed shaders gate on the **effective** choice. Sign-off audit §2: **PASS**; carried untouched |
| B-3 `ctrl_down_packed` n≤8 vs `CTL_GROUP_ROWS = 64` contradiction | HIGH | §4.4: packed path gated `k.n <= 16` (single `mmv_l` chunk), `NB` spec constant = `n.next_power_of_two()` — the exact bucket `mmv_l` would have dispatched; n>16 keeps today's path |
| B-4 router gate uses nonexistent symbols, misses the `AUX_PF_FAM=dense` GEMM route | HIGH | §4.3: gate uses the actual `mmv_l` route predicate (`!k.pf() && !(k.n >= 2 && pf_fam("dense")) && !k.emu`), plus `!self.prof`; inside the existing `if !skip("moe")` block |
| B-5 conv grid micro assumes one-run without enforcing it | MEDIUM | §4.5: explicit `runs1` plan bit joins `record_into`/`K` **and** the replay key; multi-run spec=2 batches keep `grid.y = k.n` |
| B-6 Card B arms absent from the replay-cache key | MEDIUM | §4.6: `arms: u8` (router-fuse, ctrl_down-packed, ctrl_post-packed, conv-grid, + `dev`) joins the segment key; arms are computed once per recording from the *effective* choices + env at record time |
| B-7 push layouts incomplete | MEDIUM | §4.7 (+ §3.10): exact GLSL declaration + Rust builder field order + asserted byte length for **all four** new shaders; `spirv-val` offset check before GPU use (+ v3 §4.2 memory-model disassembly gate on `router_fused.spv`) |
| §5.1–5.10 summary items | — | all covered above; gate additions in §5 |

---

## 2. Commit 0 — D-DET: deterministic parallel emission in `qsa_sel.comp`

### 2.1 History and target (audit §1, verified against the objects)

| snapshot | blob | emission |
|---|---|---|
| `30c7bb6` | `fb564ae7…` | malformed: both emission loops empty, no `-1` fill — **not a valid baseline** |
| `7d0dfca` | `03a73cb5…` | thread-0 serial two-pass ascending walk (D-DET) + `ubit` scaffolding |
| `9c4f38d` | `9132f28c…` | per-lane `atomicAdd(s_out)` both passes + parallel pad |
| HEAD | `9132f28c…` | same as `9c4f38d` — never repaired |

Target semantics (oracle `tools/qsa_sel_replay.py`): `sel = [all key>thresh ascending, then
key==thresh ascending (lowest block id wins), then −1 pad]`. The strictly-above pass always emits
its full set (count `< K` by the histogram scans); only the tie-bin **subset** is rule-sensitive —
and both passes' **order** is order-sensitive because `attn_qsa` accumulates in `sel[]` order.
Do NOT wholesale-revert `9c4f38d` (that also undoes union-gather/uhead fixes); do NOT restore the
`7d0dfca` thread-0 walk (O(2·nblk_g) serial global reads ≈ 65k at 131k — the reason L-022 chose
the parallel scheme); do NOT reintroduce `ubit`.

### 2.2 The patch (L-022 §1.2 scan scheme, corrected)

The row walk is vec4 quads: iteration `u` covers blocks `4·(t + 256u) .. +3`; every block of
iteration `u` has a lower id than every block of `u+1`, so an exclusive prefix of the per-iteration
qualifying counts, scanned in thread-id order, turns the atomic rank into a deterministic one.

Replace `shared uint s_out;` with:

```glsl
shared uint s_pre;       // emitted count before this iteration (uniform at every barrier)
shared uint ssw[2][4];   // per-subgroup qualifying counts, parity double-buffered
```

`if (t == 0u) { … s_thresh = (hi_bin << 8) | lo; s_out = 0u; }` → `s_pre = 0u;` (pass-2 tail).

**Correction to the L-022 sketch (mandatory):** the sketch put both `barrier()`s inside
`for (uint b4 = t; 4u * b4 < nblk_g; b4 += 256u)` — a loop whose trip count differs per thread
(`4·b4 < nblk_g` fails earlier for large `t`), so not all invocations enter the loop's barriers.
That is invalid GLSL (and exactly the barrier misuse the audit flags for Card B at B-1.3). The
correct form keeps a **workgroup-uniform** trip count and nulls out dead lanes:

```glsl
    uint par = 0u;
    const uint iters = (nblk_g + 1023u) >> 10;               // uniform across the workgroup
    for (uint u = 0u; u < iters; ++u) {
        const uint b4 = t + (u << 8);
        const uint b = 4u * b4;
        uint m = 0u;
        if (4u * b4 < nblk_g) {                              // identical vec4 load + key16 as today
            vec4 v = vec4(0.0);
            bool bx = b < nblk_g, by = b + 1u < nblk_g, bz = b + 2u < nblk_g, bw = b + 3u < nblk_g;
            if (bw) v = V4(scb).v[b4];
            else { if (bx) v.x = F32(scb).v[b]; if (by) v.y = F32(scb).v[b + 1u]; if (bz) v.z = F32(scb).v[b + 2u]; }
            uint kx = key16(v.x), ky = key16(v.y), kz = key16(v.z), kw = key16(v.w);
            if (bx && kx CMP thresh) m |= 1u;                // pass 3: CMP = >   ; pass 4: CMP = ==
            if (by && ky CMP thresh) m |= 2u;
            if (bz && kz CMP thresh) m |= 4u;
            if (bw && kw CMP thresh) m |= 8u;
        }
        const uint c = bitCount(m);
        const uint excl = subgroupExclusiveAdd(c);           // wave64 fixed (gpu.rs required-subgroup-size)
        if (subgroupElect()) ssw[par][gl_SubgroupID] = subgroupAdd(c);
        const uint mypre = s_pre;                            // read BEFORE this iteration's first barrier
        barrier();                                           // orders ssw writes AND the s_pre read/write
        uint i = mypre + excl;
        for (uint w = 1u; w < 4u && w <= gl_SubgroupID; ++w) i += ssw[par][w - 1u];
        if ((m & 1u) != 0u) { if (i < K) I32(selb).v[i] = int(b);         ++i; }
        if ((m & 2u) != 0u) { if (i < K) I32(selb).v[i] = int(b + 1u);    ++i; }
        if ((m & 4u) != 0u) { if (i < K) I32(selb).v[i] = int(b + 2u);    ++i; }
        if ((m & 8u) != 0u) { if (i < K) I32(selb).v[i] = int(b + 3u);    ++i; }
        if (t == 0u) s_pre = mypre + ssw[par][0] + ssw[par][1] + ssw[par][2] + ssw[par][3];
        par ^= 1u;
        barrier();                                           // uniform trip count ⇒ every thread enters both
    }
```

Race argument: `mypre` is read before the barrier that orders `t == 0u`'s `s_pre` write; the
`ssw[par]` writes precede the first barrier of the same iteration and their reads follow it;
iteration `u+1` writes `ssw[par^1]` while a laggard may still read `ssw[par]` — different parity.
Pass 4 is the identical loop with `== thresh`, continuing the same `s_pre` and **sharing the same
`par` variable without re-initializing it** — the parity flip is mandatory: pass 3's last
iteration's stragglers read `ssw[par]` between that iteration's two barriers, and pass 4's first
elect-write must land on the other buffer. Tail pad:
`for (uint k = s_pre + t; k < K; k += 256u) I32(selb).v[k] = -1;` (the existing trailing barrier
orders the final `s_pre`). Update the header comment (which today falsely claims "Determinism of
the SELECTED SET is unchanged"): emission is "strictly-above ascending, then threshold-bin ties
ascending, lowest block id wins (D-DET)".

Semantics preserved: dense case (`nblk_g <= K`) untouched; dead lanes contribute `c = 0`; the
`i < K` guard drops ties beyond K exactly as the atomic version's did; pass-1/2 histograms
untouched (their atomicAdd order never affected totals). LDS +40 B; +2 barriers × ≤32 iterations
(131k) ≈ +20 µs worst case, ≤ +3 µs at 32k (L-022 §1.3) — inside the +30 µs `qsa_sel` budget.

### 2.3 D-DET gates

1. selftest (`qsa_sel_case` harness pattern): tie-dense fixture (600 blocks, K = 512: 60 blocks at
   2.0, 500 at one identical 0.5 straddling two waves), dispatched twice into two slices; assert
   (a) byte-identical `sel[]`, (b) **the exact list**: 60 high ids ascending + the 452 lowest tie
   ids ascending + −1 pad (the current 513-zero case only checks range/uniqueness — extend, do not
   replace); add an all-zero-scores row and an `nblk_g = K + 1` row; ≥ 50 repeats to expose
   scheduling. Update `tools/qsa_sel_replay.py` to the same rule and bit-match on dumped score rows.
2. `spec-check deep32768 --prompt 32000 --steps 64 --widths 0,3 --draft intuit` ×3 → **three
   identical** mismatch counts (kills the 27/0/48 flake class) AND `--prompt 2040` ×3 identical
   dlogit (replaces the logged 0.396/0.596/0.693).
3. `park-check ref/long --ctx 2048,16384` with `CHERRY_QSA` set: 12/12 bit-identical; `spec-mt
   deep131072` 6/6; `AUX_PROF` `qsa_sel` delta ≤ +30 µs.
4. kernel-kb record `records/2026-11-29_qsa-det-tiebreak-attemptNN.md` + LOG entry. Rollback:
   revert the one shader + selftest hunk.

---

## 3. Card A — device-side draft→verify handoff (greedy only)

All of v1 §A.0/§A.1/§A.2 stands (one submission `[seal?] [draft] [verify]` + one fence per round;
H0 anchor rmsnorm, H1 embedding gather, H2 accept publish; the `handoff_on` predicate; cache-key
flag threading). This section states only what **changes** vs v1, each change closing an audit
finding; anything not restated is inherited verbatim from v1 with its quoted-symbol anchors.

### 3.1 Geometry facts (corrected — A-4)

From the tree itself (`sdk/weights/src/gguf.rs`: `Q4_K => (256, 144)`; `D: usize = 2304`;
`TokenInfo::row_bytes() = ty.bytes(dims[0])`), for `token_embd.weight` Q4_K `[2304, 201024]`:

```text
superblocks per row   = D / 256        = 9
row_bytes             = 9 · 144        = 1296 B            (NOT v1's 10368 — that implies 18432-value rows)
table bytes (nbytes)  = 201024 · 1296  = 260,527,104 B     (≈ 249 MiB — NOT 2.09 GB; v1's
                                                           2,086,383,040 is not divisible by either dim)
```

The audit's mod-4096 arithmetic (finding A-4) was correct but computed on the plan's wrong
row_bytes. Consequences: the pinned copy is ~100 ms not ~1 s; risk item "check 2.09 GB RAM
headroom" is **deleted** (the RAM-KV pool already pins far more); H0's per-draft PCIe read is
1296 B not 72 KB; H1's 4-row gather ≈ 5.2 KB. **No literal ever appears in code**: `row_bytes` and
`nbytes` are read from `TensorInfo` at attach and pushed as scalars.

### 3.2 Attach-time validation (`Engine::spec_attach`, replaces v1's bare `ensure!(ty == Q4_K)`)

```rust
let info = self.model.gguf.info("token_embd.weight")?;
// (v3 — audit §1 compile-time correction: HEAD exposes
//  `GgmlType::block(self) -> (usize, usize)` — sdk/weights/src/gguf.rs:65, `Q4_K => (256, 144)`;
//  there is NO block_bytes()/block_elements(). Derive the row check from block().)
let (blk_elems, blk_bytes) = info.ty.block();
let ok = info.ty == GgmlType::Q4_K
    && info.dims.first() == Some(&D)                      // contiguous dim = n_embd
    && info.dims.len() >= 2 && info.dims[1] as usize >= self.hp.vocab_used
    && info.row_bytes() == blk_bytes * D / blk_elems     // 144·2304/256 = 1296, derived
    && info.nbytes == info.row_bytes() * info.dims[1] as usize;
// H0 additionally requires the gain tensor (the old host path checks it in spec_draft —
// `ensure!(ginfo.ty == GgmlType::F32 && ginfo.nbytes == D * 4, "unexpected token_embd_norm")`
// — the new predicate must not run H0 without it):
let gain_ok = { let g = self.model.gguf.info("token_embd_norm.weight")?;
    g.ty == GgmlType::F32 && g.nbytes == D * 4 };
if !(ok && gain_ok) { warn-once; self.c.card.emb_tab = None; /* handoff off */ }
```

Allocation (deadends GPUVM rule: page-sized weight allocations need trailing slack):
`embarena.alloc(g, info.nbytes + 64)?`, `slice.write(0, gguf.bytes("token_embd.weight")?)` writing
only `info.nbytes`. Every shader-side load stays inside the last real superblock (`sb < 9`,
byte index `≤ row_bytes` — with the §3.3 four-chunk loop the final read of the final superblock is
`blk + 143` = row offset `144·8 + 143 = 1295 = row_bytes − 1`, i.e. `nbytes − 1` overall: inside
the real tensor, before the `+64` slack; no vec4 loader in v2/v3 — scalar U8 loads as today, so
16-byte alignment is moot). H1's `emb_rows + r·D` f32 writes: 256-aligned base (`Arena` 256 B),
`r < tick_n ≤ n ≤ 8`.

### 3.3 The Q4_K helper — complete transcription (A-1, A-6)

Direct mirror of `sdk/weights/src/gguf_dequant.rs`'s `Q4_K | Q5_K` arm specialized to Q4_K
(`q5 = false`, `qs0 = 16`, `hi1 = hi2 = 0`, block base `x + 144·sb`):

```glsl
// per 256-value superblock sb (9 per row), blk = row + 144·sb:
//   d    = unpackHalf2x16(ushort(U16(blk + 0).v[0])).x;      // h(x, 0) — exact f16->f32
//   dmin = unpackHalf2x16(ushort(U16(blk + 2).v[0])).x;      // h(x, 2)
// the FULL 6-bit scale/min pair (the v1 sketch's `b1 & 15` / `b1 >> 4` alone was WRONG —
// the nibble multiplies by the complete sm() value, whose high 2 bits live in bytes q[8..12]):
//   sm(j) = j < 4 ? ( q[j] & 63u,          q[j + 4] & 63u )
//                 : ( (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4),
//                     (q[j + 4] >>  4) | ((q[j]     >> 6) << 4) );     q = bytes 4..16
// per 64-value chunk n (0..3), j = 64·n + l:                // FOUR chunks — v3, see below
//   (s1, m1) = sm(2n);   (s2, m2) = sm(2n·+1);
//   precise float d1  = precise d    * float(s1);   // Rust: d * s1 as f32
//   precise float mn1 = precise dmin * float(m1);   // Rust: dmin * m1 as f32
//   (d2, mn2 same with s2, m2)
//   for l in 0..32:  qq = U8(blk + 16 + 32n + l).v[0];                // qs0 = 16
//     precise float lo = precise d1  * float(uint(qq) &  15u);        // d1 * ((q & 0xF) + 0)
//     precise float hi = precise d2  * float(uint(qq) >> 4u);         // d2 * ((q >> 4) + 0)
//     y[64n + l]      = precise lo - mn1;                             // "- mn1" is its own op
//     y[64n + 32 + l] = precise hi - mn2;
```

**Chunk coverage (v3, closing sign-off audit §1):** HEAD's `Q4_K | Q5_K` arm
(`gguf_dequant.rs:78`) iterates `for (n, j) in (0..256).step_by(64).enumerate()`
(line 91) — **n = 0, 1, 2, 3: four 64-value chunks, 256 values per superblock, 2304 values per
row**. The v2 sketch's `n (0..2)` reached only `sm(0..5)` and quant bytes `16..111` and left the
last 64 values of every superblock undequantized (audit: all 64 omitted values in each checked
final-superblock row were nonzero) — missing data, not a bounds issue. With `n (0..3)` the chunks
consume scale pairs `sm(0/1), sm(2/3), sm(4/5), sm(6/7)`, quant bytes `16..=143` (all 128 `qs`
bytes), and write outputs `64n+l` / `64n+32+l` over `0..=255` — exactly HEAD's
`y[j + l] / y[j + 32 + l]` with `(d·s)·q − dmin·m` operation order.

Rounding contract (A-6): every expression above is one GLSL operator per Rust operator, in Rust's
order (`(d·s)` → `((d·s)·q) − mn`, never a contracted `fma`); each intermediate is an explicitly
rounded `precise` local so ACO cannot merge chains; the H0 sum is **thread 0 serial ascending**
(`for i in 0..D: s2 = precise s2 + precise xs[i]·xs[i]; s2 = s2 / float(D); inv = precise
1.0 / (precise s2 + eps).sqrt();` then `stf(cur, i, precise precise xs[i]·inv · F32(gain).v[i])`
— mirror of `*x = *x * inv * gain[i]`, mul order `(x·inv)·gain`). Verification is behavioral, not
visual: §5 selftests 1–2 compare against the host `embed_row` (+rmsnorm) **bitwise** over N random
real anchors **and** scale-heavy crafted rows (all 6-bit scale values exercised), plus the
`RADV_DEBUG=shaders` ISA gate — separate `v_mul_f32`/`v_sub_f32`/`v_add_f32`, zero `v_fma_f32`
in H0/H1's dequant and in the §4 mirrors.

### 3.4 H2's width comes from the tick, not the recorded bucket (A-2)

`record_into` receives the bucket `n = NMAX-clamped next_power_of_two`, so **no `w` field may live
in the push** (v1's `w = n − 1` reasoning is false for W=2: real rows 3, bucket 4 → H2 would read a
nonexistent fourth draft/candidate row and publish `rows = 4`). Device-side, from the live tick
(`tick_n(t) = U32(t).v[0]`, `tick_nout(t) = U32(t).v[2]` in `common.glsl`, host-written by
`write_tick`):

```glsl
const uint rows = tick_n(p.tick);           // REAL verify rows (w + 1), written per submit
if (rows < 1u || tick_nout(p.tick) != rows) return;   // belt; host also asserts below
const uint w = rows - 1u;                   // ≤ 7 by the draft width cap
```

Everything downstream is `w`/`rows`-parameterized: accept loop `for (j = 0u; j < w; ++j)`; the
replacement/bonus token is serve's `pick = cands[accepted][0].0` on a mid-loop break, else
`cands[w][0].0` when `acc == w` — device side one expression, `final = GU32(p.cands).v((acc < w ? acc : w)·32u)`
(`acc ≤ w` always, so the `acc == w` bonus row is exactly index `w·32`).
`hand[3] = rows`; `hand[4] = (acc + 1u < rows) ? 1u : 0u`; `hand[5] = (GU32(p.ctl).v[2] + acc + 1u
>= p.dctx) ? 1u : 0u`; emit ids `for (j = 0u; j < w; ++j) GU32(p.hand)[8u + j] = GU32(p.dids).v(j·32u)`.
Host side, `spec_round_begin` asserts `batch.outs.len() == batch.rows.len() == w + 1` before
submitting (greedy spec rounds are single-sequence, so `tick_nout == tick_n` by construction — the
assert is a losslessness invariant, not decoration). H1 keeps its `r >= tick_n(p.tick)` guard.
One recorded CB serves every real W ≤ bucket — the bucket stays a launch shape only.

`hand[4]`/`hand[5]` are **advisory only**: serve's `e.spec_after_round(w + 1, k)` counts `k`, the
accepted drafts **actually emitted** (stop-ID / disconnect / max_tokens truncation), and
`spec_after_round` recomputes `sp.rewind`/`sp.keep` from `k` itself (`sp.rewind = accepted + 1 <
rows`) — so the rewind the next round writes comes from `Spec`, and a truncated round cannot be
poisoned by the device's full-accept `acc`. `hand` layout, the seq echo `[0] == [15]` guard, and
the host `ensure!(hand[0] == r.seq)` stand as in v1 §A.4.

### 3.5 Shared batch planning (`run_cb` ≡ `spec_round_begin`, A-5)

Extract, verbatim from `run_cb` (quoted anchors), `fn plan_batch(&mut self, batch: &Batch, spec:
u8) -> Result<Plan>`:

* the KVarN straddle refusal — `ensure!(w[0].0 != w[1].0 || g0 == g1, "spec verify batch straddles
  KVarN seal tile {g0} …")` — a losslessness invariant, never optional;
* `multi` (incl. `AUX_NO_MULTI_PF`);
* `write_tick(0, batch)` → `maxkeys` (with the `dev_emb` skip, v1 §A.4);
* the QSA arming walk (`qsa_all_ok`, per-run frontier/contiguity, `runs <= 8`), `short_dense` /
  `qsa_chain`, the D-UNION `qsa_union` same-sequence gate.

`Plan { multi, maxkeys, qsa, qsa_chain, qsa_union, runs1 }` — `runs1` = `batch.rows.windows(2).all(|w| w[0].0 == w[1].0)`,
needed by §4.5. `run_cb` = `plan_batch` + `segment_cb` + submit/wait (unchanged behavior);
`spec_round_begin` = drain/prepend (§3.6) + `plan_batch` + `write_draft_ctl` + `hand[15] = ++seq` +
`segment_cb(dev = true)` + `dcache[(w, dev)]` + `gpu::submit_many` — it can no longer skip a safety
check, because there are no per-caller checks left to skip. `segment_cb`'s host-pool dense refusal
(`"the KV pool is host-resident (L-017 Phase B)…"`) stays inside `segment_cb` and therefore also
guards the handoff path. A refused round submits nothing: `pending_seal` (if any) was **prepended,
not consumed** — it stays pending (see §3.6 rule).

### 3.6 The deferred-seal lifecycle: drain everywhere, never drop, retire on proof (A-3, v3)

`seal_upto_record` (record-only refactor of `seal_upto_tagged`; keep the window bail and the
`c.sealed.write(res * 8 + slot, &[hi])` host advance inside, exactly as today) plus
`Engine.pending_seal: Option<Rec>` **and `Card.cb_retire: Vec<Rec>`** — the list of seal command
buffers whose execution completion is not yet proven. `Rec` has **no `Drop`** (gpu.rs
`pub struct Rec { pub cb: vk::CommandBuffer, … }`), so every consumed CB must be freed manually —
the old synchronous seal path's exact discipline (`engine.rs`, `seal_upto_tagged` tail:
`gpu::submit(…)?; gpu::wait(g, f, 0)?; unsafe { … g.device.free_command_buffers(g.pool, &[rec.cb]); }`)
is what v2 omitted, and its error path dropped the pending seal while `c.sealed` had already
advanced — the loss sign-off §4 flagged.

**Rules (v3):**

* **R1 — consume only on `submit Ok`.** `pending_seal` is **peeked** (`as_ref()`), never `take()`-ed,
  across the fallible submit call (`gpu::submit` in `drain_seal`; `gpu::submit_many` in
  `spec_round_begin`). A failed submit leaves the queue state untouched — the CB was never
  enqueued, the seal never ran — so `pending_seal` stays intact and a later drain point retries;
  no error-path loss, no host-frontier rollback needed. The `take()` happens only on the `Ok`
  branch, at the same point the CB enters queue order.
* **R2 — retirement requires an execution-completion proof.** A consumed seal CB is freed only
  after the host wait on the fence it signals (`c.fences[0]`, per-card, reused strictly in queue
  order) returns `Ok` — the same situation the old path's `wait(…, 0)` then
  `free_command_buffers(g.pool, &[rec.cb])` covered. A wait that fails or times out **must not**
  free a possibly-still-executing CB (free-while-executing is use-after-free): the `Rec` is parked
  in `cb_retire` instead, and reaped by the first *later* successful `gpu::wait(fences[0])` —
  `fences[0]` serializes the queue, so any subsequent signalled wait proves every CB queued before
  it has signalled. `fn reap_cb(&mut self)` call sites = every place that observes a
  `gpu::wait(g, c.fences[0], …)` return `Ok`: the tail wait in `run_cb`, `drain_seal`,
  `spec_round_begin`'s round wait, `spec_rewind_flush`, `spec_off`.
* **R3 — never drop.** A pending seal is consumed only by submission — prepended into the next
  ordered submission, or drained (submit + `gpu::wait(fences[0], 500_000)`) — with the `take()`
  moved behind the `Ok` (R1). There is no drop path, hence no host-frontier rollback to get wrong.

`fn drain_seal(&mut self, what: &str) -> Result<()>` — pseudocode (v3):

```rust
fn drain_seal(&mut self, what: &str) -> Result<()> {
    // R1: PEEK — an erroring submit must leave the Rec (and its CB) owned by pending_seal.
    let Some(r) = self.c.pending_seal.as_ref() else { return Ok(()); };
    gpu::submit(&g, g.cq, r.cb, self.c.fences[0])?;   // Err ⇒ queue untouched: the seal CB was
                                                      // never enqueued — still pending, retry ok
    let r = self.c.pending_seal.take().unwrap();      // Ok ⇒ the seal is consumed NOW
    let w = gpu::wait(&g, self.c.fences[0], 500_000); // host-sync point (no other CB in flight)
    match w {                                         // R2: free ONLY on completion proof
        Ok(()) => unsafe { g.device.free_command_buffers(g.pool, &[r.cb]) },
        Err(_) => self.c.cb_retire.push(r),           // possibly still executing — never free
    }
    self.reap_cb();                                   // drains cb_retire after any Ok fence wait
    w
}
```

— sound because every drain point is a host-synchronous boundary (no other CB is in flight: every
pass waits its fence before the host proceeds). Mandatory call sites, each before its own first
submit or state read of sealed-backed pool state:

1. top of `run_cb` — covers every plain/committed tick, `run`, `run_cands`, `run_cands_spec`
   ("before every plain tick"); the final plain tick can therefore never overwrite a tail-ring
   seal source before the seal ran;
2. top of `spec_draft_round` (non-handoff rounds);
3. top of `spec_rewind_flush` — covers `spec_off` and every rewind-flush caller;
4. top of `spec_off` (i.e. job end via `finish_done`, detach, park, fork-out, error paths — all
   route through `spec_off` today: `if let Err(err) = e.spec_off() { eprintln!(…) }` at job end).
   Order inside `spec_off`: drain **first**, then rewind flush, then `d.ctl.write(0, &zeros)`;
5. `spec_round_begin`: **prepends** the `pending_seal` CB — peeked via `as_ref()`, never
   `take()`-ed — into the one `submit_many` (queue order puts it after verify N−1 and before
   draft N — the exact slot the old fence occupied). `submit_many` returning `Err` ⇒ **nothing
   happened to it**: `pending_seal` is left intact for the next drain point (R1). `submit_many`
   `Ok` ⇒ `take()`: the seal is consumed even if the following `gpu::wait` errors — the CB is
   queued, the seal will execute — **but its CB retires under R2**: wait `Ok` ⇒
   `free_command_buffers` immediately; wait `Err` ⇒ `cb_retire.push(r)` and `reap_cb()` at the
   next successful fence wait. No path frees a CB without a completion proof.
6. `drop`/`spec_clear_rewind`/bail/stop paths: nothing extra — the L-019a `d.ctl.write(3, …)`
   clear discipline of v1 §A.6 stands, and the stop path's next action is a `spec_off` or a plain
   tick (both drains). After `spec_off` returns `Ok`, every seal CB recorded so far is either
   freed with proof or parked in `cb_retire`; a process killed with a non-empty `cb_retire` leaks
   CBs until process exit — the same failure posture the old synchronous path had, with no
   soundness loss. Debug builds: `debug_assert!(pending_seal.is_none() && cb_retire.is_empty())`
   after park.

Consequence for A.6 claim 4 in v1 ("a refused round leaves the seal/tick state still the host's"):
true again **because** refused rounds never consume `pending_seal` and every path that could
consume it is a drain or an ordered prepend.

**Terminal test (§5 case 6):** a round that ends at a KVarN seal boundary (accepted crosses a
128-tile) followed immediately by (a) stop-token job end → new turn on the same slot, and (b) a
plain tick — both must byte-match the non-handoff arm (`state-check` 8/8 + `park-check`
extended; debug builds additionally assert the `pending_seal`/`cb_retire` idle condition above
after each arm's park, so a seal CB lost or leaked across the boundary fails the run).

### 3.7 Predicate and caches (A-7)

`handoff_on` as v1 §A.2. Replay keys:

* segment key → `(m, nb, ob, multi, cands, spec, shallow, sparse, qsa, qsa_chain, pfz, qsa_union,
  dev, arms)` — `arms` §4.6 (`0` whenever Card B is off; `dev` only true for `spec == 2 && cands`);
* draft cache: `dcache: RefCell<HashMap<(usize, u8), Rec>>` — **one key space**:
  rewind-only (`spec_rewind_flush`) = `(usize::MAX, 0)`, draft rounds = `(w, dev as u8)`. The old
  `let key = usize::MAX;` sentinel migrates to that tuple; `(usize::MAX, 1)` is never produced
  (the rewind-only CB has no H0). `c.dcache.borrow_mut().clear()` call sites unchanged.

### 3.8–3.10 unchanged-with-fixes

* **§3.8 = v1 §A.7/A.8** (losslessness contract; GPUVM) with the geometry fix (`row_bytes` push =
  1296, `sb < 9`, `emb_tab` 249 MiB pinned) and the §3.3 rounding/ISA gate replacing the bare
  `precise` mandate. Every shader-side index still bounded: `anchor/id < vocab_used`, `r <
  tick_n ≤ 8`, `j < w ≤ 7`, `hand` words `< 16`, LDS `xs[2304]` exact.
* **§3.9 = v1 §A.3.1/A.3.2 (H0/H1)** with the §3.3 helper: H0 dequantizes the row into shared
  `xs[2304]` via 9 superblocks strided over 256 threads (`sb = t % 9`-style stride is fine —
  order inside `xs` is by element index, and the sum is a separate serial pass); H1 gathers row
  `r == 0 ? GU32(p.ctl).v[0] : GU32(p.dids).v((r − 1u)·32u)` raw into `emb_rows + r·2304`, before
  `k.rmsnorm(rec, mbb.emb.addr, … "token_embd_norm.weight" …)` (after the `spec != 0` rewind guard).
* **§3.10 push, `dspark_handoff.comp`** (`scalar`, offsets shown; H2 carries **no** `w`):

```glsl
layout(push_constant, scalar) uniform P {   // off:  Rust builder order = field order
    uint64_t emb_tab;    // 0    pinned token_embd table (H0/H1), 0 elsewhere
    uint64_t cur;        // 8    d.cur (H0)
    uint64_t gain;       // 16   globals["token_embd_norm.weight"] (H0)
    uint64_t emb_rows;   // 24   mb[0].emb (H1)
    uint64_t dids;       // 32   d.dids_dev (H1/H2)
    uint64_t ctl;        // 40   d.ctl (all)
    uint64_t hand;       // 48   mb.hand (H2)
    uint64_t cands;      // 56   mb[0].cands ids-plane base (H2)
    uint     vocab_used; // 64   200058 guard
    uint     row_bytes;  // 68   tensor.row_bytes() (1296 — derived, not literal)
    uint     dctx;       // 72   draft context bound (H2 bail word)
    float    eps;        // 76   hp.eps (H0)
};                                           // 80 B; assert_eq!(push.0.len(), 80)
```

H2 placement fix (audit §4 wording): `record_into`'s tail is
`topk&[0]` (stage 1 → `topk_p` partials) → `topk&[1]` (stage 2 → **`mbb.cands`**, ids at
`mbb.cands.addr`, vals at `+ NOUT·TOPK·4`) → `d.inject(&k, rec, spec == 1)?` → H2 dispatch →
`rec.end(g)`; v1's "topk stage-1 wrote it" comment is wrong — it is stage 2
(`topk.comp:101-123`); ordering is unchanged (every ungrouped dispatch is barrier-armed).
`submit_many`, `MicroBatch.hand = bar.alloc(g, 256)` (+ `rdone` §4.3, both on the `AUX_POISON`
zero-fill list), `Batch.dev_emb`, `write_draft_ctl` extraction and the serve greedy-branch rewrite
stand as v1 §A.5.1/§A.4/§A.5.3/§A.5.4, with the drain call sites of §3.6 threaded in, plus the
`Card.cb_retire: Vec<Rec>` field and `reap_cb()` of §3.6-R2.

---

## 4. Card B — router fusion, packed loop-control GEMV, conv grid micro

v1 §B.0's unit budget and the 240-unit correction stand. What changes is the sync design, the
gating, and the contracts.

### 4.1 The effective-choice selector (B-2 — shared by §4.3/§4.4 and the key bits)

`mmv_l` reads the raw tune choice, then **rewrites** it before dispatch. Quoted from `mmv_l`:

```rust
let chunk = 16;  while b0 < self.n {
    let nb = (self.n - b0).min(chunk).next_power_of_two() as u32;
    let ch = if v2 { self.choice(t, false, nb)? } else { 0 };
    let ch = if label == "q" && nb == 1 && !self.pf() && v2
        { crate::tune::mmv6_min_wgs(t, ch, 1, dense_wgs_min()) } else { ch };
    // mmv4 / mmv6 are batch-1 kernels
    let ch = if (100..4000).contains(&ch) && nb > 1 { 0 } else { ch };
    // debugging: AUX_NO_MMV7 / AUX_NO_MMV3 send those batched choices to mmv
    let ch = if nb > 1 && ((4000..5000).contains(&ch) && std::env::var("AUX_NO_MMV7").is_ok()
        || (1..100).contains(&ch) && std::env::var("AUX_NO_MMV3").is_ok()) { 0 } else { ch };
```

New single source of truth, **used by the fused gates only** (never rewrite `mmv_l` itself):

```rust
/// The choice `mmv_l` would ACTUALLY dispatch for this label/nb (post-rewrite). Mirror validity
/// is a property of the executed kernel, never of the raw tune value.
fn mmv_eff(&self, t: &Tensor, label: &'static str, nb: u32) -> Result<crate::tune::Choice> {
    if self.emu { return Ok(0); }
    let ch = self.choice(t, false, nb)?;
    let ch = if label == "q" && nb == 1 && !self.pf() { crate::tune::mmv6_min_wgs(t, ch, 1, dense_wgs_min()) } else { ch };
    let ch = if (100..4000).contains(&ch) && nb > 1 { 0 } else { ch };
    let ch = if nb > 1 && ((4000..5000).contains(&ch) && std::env::var("AUX_NO_MMV7").is_ok()
        || (1..100).contains(&ch) && std::env::var("AUX_NO_MMV3").is_ok()) { 0 } else { ch };
    Ok(ch)
}
```

Consequences: for any verify batch (`nb > 1`) the baseline dispatches **mmv VR=0 even when the raw
map holds a `3000+` mmv6 value** — a fused mirror may only declare `VR = 1` when
`mmv_eff(…, nb) ∈ 3000..4000` (which, given the rewrite, means `nb == 1`), and `VR = 0` iff
`mmv_eff == 0`; any other effective value ⇒ fused/packed **off for that key** (fallback dispatches,
never silently re-enabled by re-tune; checked at record time, cached per key). The dump step stays
as an open item on the GPU box: record `mmv_eff` (not the raw map) for
`f0-k2304-m128-rb9216-dense-nb{1,2,4,8}` (label `"router"`) and
`f0-k4608-m64-rb18432-dense-nb{1,2,4,8,16}` (label `"ctrl_down"`) in the kernel-kb record before
wiring. The v1 claim "AUX_NO_MMV7/AUX_NO_MMV3 cannot reach the fused path (gated on raw choice)"
is **inverted**: gates use `mmv_eff`, which folds those env rewrites in, and the replay key (§4.6)
carries the resulting arm bits.

### 4.2 The router relay: single-dispatch, deadlock-free, VMM-ordered (B-1, v3)

**Rejected alternative — single-WG fusion:** one workgroup would have to stream the whole
`ffn_gate_inp.weight` (128 rows × 9216 B F32 = 1.18 MB) from VRAM on one CU at single-wave
bandwidth (~20–50 GB/s ⇒ 25–60 µs/dispatch vs ~6–10 µs for today's 128-WG mmv), ×48 visits/step ≈
**+1…+3 ms/step regression**. The multi-WG relay is mandatory.

**Structure (what the v1 sketch got wrong, fixed):** four waves/WG (VR=0, 64 threads) or eight
(512-thread VR=1 shape); the relay is a *count-then-exit* pattern — **no invocation ever waits on
another workgroup**, so deadlock is impossible; correctness is the memory-order pairing below
(v3: pinned to Vulkan-memory-model operations, compiled and disassembly-verified — see "Toolchain
facts").

**Shader header (mandatory, first lines of `router_fused.comp`):**

```glsl
#version 460                                    // repo dialect (router.comp:1)
#pragma use_vulkan_memory_model                 // glslang: OpCapability VulkanMemoryModel +
                                                //   VulkanMemoryModelDeviceScope, OpMemoryModel … Vulkan
#extension GL_KHR_memory_scope_semantics : require   // BEFORE the include (GLSL #extension ordering);
                                                //   enables gl_Scope*/gl_StorageSemantics*/gl_Semantics*
#include "common.glsl"
```

```glsl
// Phase 1 — every wave, per batch row b < nb: byte-for-byte the mirrored host kernel's body
// (VR=0: mmv's `units = K >> 3; u = u0 + t` stride-64 walk + wg_sum; VR=1: mmv6's
// `for (g = ib; g < G; g += 8) group_dot_f32` + ShuffleXor(4,2,1) tree — re-read xv() during
// implementation to confirm XLDS/TLDS/UNR only move the LOAD, not the op sequence).
    GF32(p.rlog).v[b * p.m_exp + e] = s;                     // alpha=1, acc=0 → s unchanged
// shared uint s_won;  (new LDS scalar)
// Phase 2 — relay (ALL invocations run this uniformly; nothing branches before the barriers):
    memoryBarrier();                  // per-invocation DEVICE fence: OpMemoryBarrier, QueueFamily
    barrier();                        //   memory scope, AcquireRelease | Buffer|Image|Workgroup|
                                      //   AtomicCounter semantics (disasm constant %uint_3400)
    if (subgroupElect() && gl_SubgroupID == 0u) {            // EXACTLY ONE atomicAdd per workgroup
        uint done = atomicAdd(GU32(p.rdone).v[0], 1u,        // explicit DEVICE acquire-release RMW:
            gl_ScopeDevice, gl_StorageSemanticsBuffer,       //   OpAtomicIAdd scope = Device (1),
            gl_SemanticsAcquireRelease);                     //   semantics = 0x48 (AcquireRelease|Buffer)
        s_won = (done == GRID_W - 1u) ? 1u : 0u;             //   loser: nothing further is read
    }
    barrier();                      // broadcasts s_won to every invocation of the WG (uniform
                                    //   entry); transitively publishes the winner's device acquire
    if (s_won == 1u) {
// Phase 3 — winner workgroup ONLY, uniform across ITS 4/8 waves (all enter its barriers):
        for (uint b = 0u; b < p.n; ++b) { /* router.comp body verbatim, ne=128, 2 experts/lane,
            sel[128]/top_id[16]/top_pr[16] LDS, the barrier(); pair exactly as router.comp has
            them — legal because every invocation of THIS workgroup runs the same loop */ }
        if (subgroupElect() && gl_SubgroupID == 0u)          // re-arm: RELEASE-scoped exchange
            atomicExchange(GU32(p.rdone).v[0], 0u,           //   (semantics = 0x44 Release|Buffer);
                gl_ScopeDevice, gl_StorageSemanticsBuffer,   //   ordered after the full count by
                gl_SemanticsRelease);                        //   the winner's own acquire RMW
    }
```

Deadlock-free proof: increments are total and atomic ⇒ exactly one workgroup observes
`done == GRID_W - 1`; losers finish immediately after their increment (no barrier shared with the
winner after `s_won` — the two barriers in Phase 2 are entered by the winner WG's own invocations
only, since every other WG already ran the same static barriers **within its own workgroup**: a
`barrier()` synchronizes a workgroup, never across workgroups). The relay contains **no waiting on
other workgroups** — only fences. The re-arm `atomicExchange` is safe: `done == GRID_W − 1` means
all `GRID_W` increments landed, and the next dispatch cannot start before this CB's barrier closes.

**Memory order (v3 — the sign-off §3 core; every edge is a VMM operation, not a cache hint):**

1. *Losing WG:* its Phase-1 `GF32(p.rlog)` stores happen-before the invoking thread's
   `memoryBarrier()` in program order (`OpMemoryBarrier`, memory scope QueueFamily — ≥ Device for
   this launch — `AcquireRelease | Buffer | Image | Workgroup | AtomicCounter` semantics: a
   device-scope buffer fence of that thread's accesses); the uniform `barrier()`
   (`OpControlBarrier` Workgroup/Workgroup, `AcquireRelease | WorkgroupMemory`) makes those stores
   **visible-within-agent** to the WG's elected thread; the elected
   `atomicAdd(…, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease)` is a
   **release-scoped RMW at Device scope** — by the VMM release-availability closure it makes
   available everything visible-within-agent to it, i.e. **the whole workgroup's `rlog` stores**.
2. *Winning WG:* the same RMW's **acquire** side reads from the release sequence headed by the
   last release RMW performed on `rdone` ⇒ **synchronizes-with every WG's release** ⇒ all sibling
   stores are visible to the winner's elected thread; the second uniform `barrier()` (workgroup
   `AcquireRelease`) then transitively publishes that visibility to every invocation of the winner
   WG and orders all Phase-3 `GF32` reads after it. The v2 inner `memoryBarrierBuffer()` acquire
   inside the winner branch is **deleted** (the RMW itself is the acquire), and v2's outer
   `memoryBarrierBuffer()` is **replaced** by `memoryBarrier()`: per sign-off §3 the former is an
   invocation-scoped buffer-only fence that does not order sibling-invocation buffer stores into
   the elected leader, while `memoryBarrier()` + the uniform `barrier()` + the release RMW together
   establish the full chain in (1).
3. `GU32`/`GF32` coherent references (`common.glsl:20-23`) still kill the stale scalar-cache-line
   trap — they are NOT the happens-before edge; the fences and the RMW above are. RADV L2 is the
   coherence point.
4. *Device ask:* none. The module's `VulkanMemoryModel` + `VulkanMemoryModelDeviceScope`
   capabilities are exactly the features HEAD already forces at device create (`gpu.rs`:
   `.vulkan_memory_model(true)` / `.vulkan_memory_model_device_scope(true)`, lines 220-221) — a
   device that could run HEAD at all advertises them. If `g.pipe("router_fused", …)` nonetheless
   fails module load: warn once, arm off (fallback = today's two dispatches byte-current, §4.3).

**Toolchain facts (v3; verified 2026-11-29 on the design machine — glslc / shaderc 2026.1 with
glslang 16.1.0, the exact `engine/build.rs` flags `-O --target-env=vulkan1.3 -Ishaders`, compiling
the pattern above in-memory against the repo's real `common.glsl`; no GPU, no repo file touched):**

* The pattern **compiles cleanly and passes `spirv-val --target-env vulkan1.3`**. Emitted, pinned
  constants (SPIR-V enums: scope `Device = 1`, `Workgroup = 2`, `Subgroup = 3`; semantics
  `Acquire = 0x2`, `Release = 0x4`, `AcquireRelease = 0x8`, `Uniform(Buffer) = 0x40`):
  `OpCapability VulkanMemoryModel` + `OpCapability VulkanMemoryModelDeviceScope` +
  `OpMemoryModel PhysicalStorageBuffer64 Vulkan`; one
  `OpMemoryBarrier %uint_5 %uint_3400` (QueueFamily; AcquireRelease|Uniform|Workgroup|AtomicCounter|Image);
  exactly one `OpAtomicIAdd` with `%int_1 %uint_72` (**scope Device, semantics 0x48 =
  AcquireRelease|Buffer**); one `OpAtomicExchange` with `%uint_68` (**0x44 = Release|Buffer**);
  `OpControlBarrier %uint_2 %uint_2 %uint_264` for each `barrier()`. Assert against the NUMBERS.
* `#pragma use_vulkan_memory_model` (glslang `use_vulkan_memory_model` pragma) is **mandatory**:
  without it the module keeps `OpMemoryModel … GLSL450`, the `memoryBarrier()` fence loses the
  Vulkan-model QueueFamily mapping, and the contract claimed in (1)–(2) is not the contract the
  module declares. The audit's bare-`#extension` transcription alone is NOT sufficient; this spec
  ships the pragma form and nothing else.
* **Do not** write `barrier(gl_ScopeDevice, …)`, `memoryBarrier(gl_Scope*, …)` or
  `groupMemoryBarrier(gl_Scope*, …)`: glslang has **no such overloads** ("no matching overloaded
  function found") in any dialect/version combination tested, and `gl_StorageSemanticsWorkgroup`
  does not exist as a constant. The `memoryBarrier()` + explicit-semantics-RMW form above is the
  expressible equivalent of the audit's sketch.
* `atomicExch` has no semantics overload in the desktop dialect — the semantics-capable name is
  **`atomicExchange`**, and glslang requires the semantics argument ∈ {`gl_SemanticsAcquire`,
  `gl_SemanticsRelease`, `gl_SemanticsAcquireRelease`} whenever storage-class semantics are passed
  (`gl_SemanticsRelaxed` → *"Semantics must be …" error*). Re-arm uses `gl_SemanticsRelease`.
* The semantics overloads bind on **scalar l-values**: `atomicAdd(GU32(p.rdone).v[0], …)` — the
  v2 sketch form `atomicAdd(GU32(p.rdone), 1u)` (reference, undereferenced) does not compile in
  any overload.
* ESSL is not an escape hatch (checked and rejected): `#version 310 es` rejects the repo's
  `uint64_t` design wholesale; the repo stays desktop-460, hence the pragma.

`GRID_W`: VR=0 grid `(128, 1, 1)` @ 64 threads (mmv `g2(m)`, m = 128); VR=1 grid `(16, 1, 1)` @ 512
(mmv6 shape — read `gpu::mmv6_rpw(2304)` while wiring, v1 §4 open item (b)); the expected count is
`grid.x`, never a literal. `Bufs.rdone: bar.alloc(g, 256)`, zeroed at `Card::new` + on the
`AUX_POISON` zero-fill list next to `ids/plist/pitems`; the fused dispatch is ungrouped (own
barrier closes it before dependents).

### 4.3 Router fusion gate (B-2, B-4)

Inside the existing block `if !skip("moe") { k.mmv_l(rec, lw.get("ffn_gate_inp.weight"),
b.xn.addr, b.rlog.addr, false, "router")?; let p = g.pipe("router", &[])?; … (k.n, 1, 1) }`,
replacing **both** dispatches by one `router_fused` dispatch iff (computed once per recording into
`k.fuse.router`):

```rust
!k.pf() && !(k.n >= 2 && pf_fam("dense"))   // exactly mmv_l's GEMM route predicate (acc=false, k%64==0)
    && !k.emu                                // mmv_l's v2 guard: the emu path is mmv-with-rounding
    && !self.prof                            // stage profiler keeps per-dispatch tags (as in handoff_on)
    && k.n <= 8                              // single chunk; b0 = 0 baked; winner scans n rows
    && match mmv_eff(ffn_gate_inp, "router", n.next_power_of_two())? { 0 => VROn, e if (3000..4000).contains(&e) && n == 1 => VROne_or_off, _ => Off }
    && std::env::var("CHERRY_ROUTER_FUSE").map_or(true, |v| v != "0")
```

`prefill`/`pf_fam("moe")` (the expert route, computed later in the visit) is **not** part of this
gate — it selects expert kernels downstream, which stay untouched; `skip("moe")` already wraps the
whole site so no separate check is added. Prefill keeps `gemm` + `router.comp` untouched (bit-
identity crown jewel). Fallback = today's two dispatches byte-current.

### 4.4 Packed loop-control GEMV (B-2, B-3)

`ctrl_down_packed.comp` = the **mmv F32 body** (VR=0 only — see the eff gate below) with item
`gl_WorkGroupID.z` selecting `(p.w_i, p.x_i, p.y_i)`; grid `(g2(64).x, 1, 3)`; host contract,
replacing v1's `n ≤ 8`-under-`CTL_GROUP_ROWS(=16?)` muddle (`const CTL_GROUP_ROWS: usize = 64;` is
the actual value; `mmv_l` chunks at 16):

* gate: `batch3 && grouped && cs.len() == 3 && !k.pf() && !k.emu && !skip("ctrl") && k.n <= 16`
  → **one chunk, b0 = 0**, `NB` spec constant = `n.next_power_of_two()` — exactly the `nb` that
  `mmv_l`'s single chunk dispatch would have used, so the per-(item,row,b) lane accumulator
  sequence is bit-identical (NB tile = per-row register accumulators; the same property `mmv_l`'s
  chunking relies on across buckets);
* `mmv_eff(loop_q_ctrl_down, "ctrl_down", NB) == 0` (all three gates share one tune key ⇒ one
  mirror covers the visit; otherwise the whole batch3 branch falls back to the per-i `mmv_l`
  loop byte-current);
* `CHERRY_CTRL_PACK != 0`.
For `16 < k.n ≤ 64` (still inside today's `k.n <= CTL_GROUP_ROWS` batch3 branch) the packed path
is **not** taken — those rare multi-request batches keep three grouped `mmv_l` (chunked) dispatches.
Bit-exactness ⇒ `cgate` bitwise-equal; §5 case 5.

`ctrl_post_packed.comp` = `ctrl_post.comp` verbatim + item selector; grid `(D/64, n, 3)` — same WG
work as three `(D/64, n, 1)` dispatches, per-item arithmetic byte-identical ⇒ bit-exact by
construction; gate = the existing block condition (`!k.pf() && !self.emu &&
CHERRY_NO_CTRL_POST unset`) `&& batch3 && k.n <= 16 && CHERRY_CTRL_PACK`. Shared `cur` across the
three attention controls is fine (pass the same pointer twice; `cur` read-only, distinct
`b.nrm[j]` outputs). The single-control (ffn) path, `norms`/`ctrl_norm`, and the `norms` rmsnorm
stage stay byte-identical. Dispatch placement: inside the existing `rec.group_begin_t("L1293")` /
`rec.group_begin_t("ctrl_post")` groups, one `rec.dispatch` where the per-i loop was.

### 4.5 conv mode-2 grid micro (B-5)

`runs1` (from `Plan`, §3.5) joins `segment_cb`/`record_into`/`K` **and the replay key** (§4.6).
Only then the single line:

```rust
rec.dispatch(g, &p, &push, (ch.div_ceil(256) as u32, if mode == 2 && k.spec == 2 && k.runs1 { 1 } else { k.n }, 1));
```

Multi-run spec=2 batches (public `run_cands_spec` callers) keep `grid.y = k.n` — conv mode 2's
`if (i != 0) return;` per-run semantics stay correct. No new gate (zero risk), no `profskip`-style
invention.

### 4.6 Replay-cache arm bits (B-6)

`arms: u8` computed inside `segment_cb` from the §4.1/§4.3/§4.4/§4.5 predicates as they will be
seen by `record_into` (same inputs ⇒ same bits; env + effective choices are stable per recording),
joined to the key tuple (§3.7): bit0 router_fused (incl. which VR), bit1 ctrl_down_packed, bit2
ctrl_post_packed, bit3 conv-grid-reduced (encodes `spec==2 && runs1` — `runs1` also rides the
tuple itself), plus `dev`. A CB recorded with one arm can never replay under another;
`AUX_NO_REPLAY=1` remains the in-process A/B tool, but the ledger toggles are now correct without
it.

### 4.7 Exact push layouts, asserted (B-7)

All `layout(push_constant, scalar)`; builder order below = declaration order; `assert_eq!` on the
byte length at every dispatch site (the `assert!(push.0.len() as u32 <= p.push_bytes` floor stays);
`spirv-val` on all four new SPIRs checks the reflected offset == the computed offset **before
first GPU run** (L-024c's blueprint push-size miss: `engine/LOG.md:2119-2122`). `router_fused.comp`
additionally carries the §4.2 header (`#pragma use_vulkan_memory_model` + the KHR extension before
the include) and the §4.2 memory-model disassembly gate, same before-first-GPU-run rule.

`router_fused.comp` (92 B):

```glsl
uint64_t xn, rlog, bias, ids, rw, rdone, tick, tabs; // 0..64   (tabs: VR=1 codebooks, 0 at VR=0;
                                                     // ids/rw = b.ids / b.rw — the routing outputs)
uint n;              // 64   = tick rows (winner scan bound)
uint m_exp;          // 68   hp.n_exp (128) — expert rows = mmv grid.x
uint kdim;           // 72   t.k() (2304)
uint top_k;          // 76   hp.top_k (8)
float  wscale;       // 80   hp.wscale          (all four f32 tail values mirror today's
float  eps;          // 84   1e-20               router.comp push: .u(n_exp).u(top_k).f(wscale).f(1e-20))
float  alpha;        // 88   1.0 (mmv body)
```

`ctrl_down_packed.comp` (152 B) — mmv_l's push fields ×3 item triples, same names:

```glsl
uint64_t w0,w1,w2, x0,x1,x2, y0,y1,y2, tick, ids, ones, tabs;   // 0..104
uint row_bytes, kdim, m, n, ldx, ldy, one, zero, b0, acc;       // 104..144 (b0=0, acc=0 baked)
float  alpha;                                                    // 144..148 (1.0)
uint   one_tail;                                                 // 148..152 (mmv push tail)
```

`ctrl_post_packed.comp` (164 B) — today's `ctrl_post` push ×3 items:

```glsl
uint64_t gain0..2, forget0..2, cgate0..2, cur0..2, msg0..2, dst0..2, tick;   // 0..152
uint   d_dim, ldc, ldm;                                        // 152..164 (D, D, D)
```

`dspark_handoff.comp`: §3.10. The GPUVM notes of v1 §B.7 stand, with `GRID_W` bounds replacing the
old "counter hand-off" wording; LDS delta: `rdone` relay adds 0, `sel[128]+top_id[16]+top_pr[16]`
≈ 640 B in the winning WG only; no new indirect dispatch; no shader-header u64 table
(`deadends.md:41/42`).

---

## 5. Ship order, gates, measurement

**Commits (each independently revertable): 0 D-DET §2 → 1 Card B (router_fuse, then ctrl packs,
then conv micro) → 2 Card A.** Card B ships before Card A (pure-dispatch, no host protocol change).
G1–G4/MT/stress gates as v1 §3.1, with:

* **G3 widened:** `spec-check --widths 1,2,3,4,7` (W=2 minimum, per A-2; deep + long cells), plus
  the D-DET §2.3 repeat-identity gate, plus "max |dlogit| == deployed baseline (0.00e0 at 300)" —
  H1 rows must be **bitwise**, not acceptance-equivalent;
* **G3 determinism is now meaningful** only after commit 0 lands — run gate G3 pre/post commit 0
  once, record both (the pre-0 flake class is the canary);
* **SPIR-V pre-GPU gate (v3, §4.2):** before the first GPU use of `router_fused`,
  `spirv-val --target-env vulkan1.3` must pass AND `spirv-dis` must show:
  `OpMemoryModel … Vulkan` with `OpCapability VulkanMemoryModel` +
  `VulkanMemoryModelDeviceScope`; exactly one `OpAtomicIAdd` with scope `Device` (`%int_1`) and
  semantics `0x48` (`%uint_72` = AcquireRelease|Buffer); one `OpAtomicExchange` with semantics
  `0x44` (`%uint_68` = Release|Buffer). Any mismatch (a future glslang silently re-lowering the
  scope is the exact failure class this gate exists to catch) ⇒ arm off + kernel-kb record.

New selftests (`selftest.rs`, `qsa_case` pattern):

1. `handoff_h0`: H0 row vs host `embed_row`+rmsnorm mirror — bitwise, N random real anchors **and**
   scale-heavy rows (all 6-bit scale combinations exercised);
2. `handoff_h1`: gathered rows vs host `embed_row` — bitwise (same fixture rule);
3. `handoff_h2`: truth table over crafted `cands`/`dids` (all-accept, first-reject, mid-reject,
   tie ids) × **every W ∈ 1..7 driven through the real `record_into`/replay path with actual
   `tick_n` rows** (bucket recorded from the power-of-two, W read from the tick — the W=2
   regression case), matching the serve loop on the same inputs;
4. `router_fused`: SPIR-V gate (§4.2) first; then fused dispatch vs `mmv_l`+`router.comp` on real
   `ffn_gate_inp` with random `xn`, n ∈ {1,4,8} × 1000 repeats before adoption — `rlog`, `ids`,
   `rw` bitwise; adversarial: deliberately unbalanced wave completion (pre-touch `rdone` between
   repeats);
5. `ctrl_pack`: packed down/post vs today's three-gate sequence, n ∈ {1,4,16,17} — `cgate`, `nrm`
   bitwise (17 proves the fallback boundary);
6. terminal-round seal test (§3.6) — includes the `pending_seal`/`cb_retire` idle assertion.

Measurement: v1 §3.3 stands (paired `AUX_PROF` stage tables + wall `bench` 3× round-robin for
Card B; wall ms/round + `a.draft_n/a.draft_acc` bit-stability for Card A; ≥ −0.30 ms/card-line and
≥ −2.0 ms/round keep-thresholds; kernel-kb records + ledger toggles + LOG L-027 entry incl. the
§B.0 240-unit correction **and the §3.1 geometry correction** and the §3.3 four-chunk + §4.2
VMM-order corrections).

Open items for the owner (GPU box): (a) dump `mmv_eff` (not raw) for the two key families at all
nb buckets → picks VR / off; (b) `gpu::mmv6_rpw(2304)` while wiring VR=1; (c) draft GPU-time split
at shallow cells so the Card-A claim is measured. Fallback discipline (v1 §4): FMA ISA gate first
on any bit-drift; `CHERRY_ROUTER_FUSE=0` on any `ids`/`rw` nondeterminism; seq-echo guard covers
staleness; `emb_tab` alloc failure ⇒ warn once, handoff silently off (now a 249 MiB ask, not 2.09
GB).

## 6. Files touched (final)

* **Commit 0:** `engine/shaders/qsa_sel.comp` (emission block only), `engine/src/selftest.rs`.
* **Card B:** new `engine/shaders/router_fused.comp` (header per §4.2: `#pragma
  use_vulkan_memory_model` + `GL_KHR_memory_scope_semantics` before the include),
  `ctrl_down_packed.comp`, `ctrl_post_packed.comp`; `engine/src/engine.rs` (`visit` MoE block,
  `control_stages`, `controls` gate, `conv_mode` grid line, `Bufs.rdone`, `mmv_eff`, env gates,
  push asserts); `engine/src/selftest.rs`.
* **Card A:** new `engine/shaders/dspark_handoff.comp`; `engine/src/engine.rs` (`MicroBatch.hand`,
  `Card.emb_tab` + `embarena` + attach validation, `Batch.dev_emb`, `write_tick`, `plan_batch`
  extract, `record_into` (+`dev`), `segment_cb` key (+`dev`, `arms`, `runs1`), `spec_attach`,
  `write_draft_ctl` extract, `seal_upto_record` + `drain_seal` + `cb_retire`/`reap_cb` (§3.6-R2)
  + call sites, `spec_off`, `spec_after_round`, `spec_round_begin/end`, `dcache` key tuple);
  `engine/src/dspark.rs` (`record`/`record_range` + `dev`); `engine/src/gpu.rs` (`submit_many`);
  `src/serve.rs` (`spec_round` greedy branch); `engine/src/selftest.rs`.
* **Nothing else.** No repo file outside these. No `qsa*.comp` other than the commit-0 hunk, no
  `gemm2`/`attn_pf`/`mmv*`/`topk`/`ctrl*.comp` edits — the new pipelines copy source.
