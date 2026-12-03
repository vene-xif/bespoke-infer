# Wave-2 ROI #6 + ROI #9 — implementation-ready spec

**Scope:** two decode-attention wins in `bespoke-infer/cores/cherry-inkling2-vulkan`

- **ROI #6** — `attn3` SWA memory-level parallelism: phase-1 `kv_row32` `[[unroll]]` + 2–4-key V software prefetch in phase 3 (`engine/shaders/attn3.comp:300-310, 456, 506`).
- **ROI #9** — `attn_qsa` split-K `KMAX` 512 → 256 behind a strict toggle (`engine/src/engine.rs:3388, 3513, engine/shaders/attn_qsa.comp`, `attn_qsa_merge.comp`, QSA cache/scratch sizing).

**This document is a specification only.** No repo file is edited by this task. All file:line references are against the tree inspected on 2026-12-01 (`cherry-inkling2-vulkan/engine`, working HEAD). Owner rules (`bespoke-infer/CLAUDE.md`): read `kernel-kb/index.md`, `hardware/gfx1030/*`, `deadends.md` before writing kernels; every attempt gets a `kernel-kb/records/` entry and an engine `LOG.md` entry; no optimization lands without the oracle.

---

## 0. Baseline, machine, and non-negotiables

| Item | Value |
|---|---|
| Device | CHERRY, RX 6900 XT, `gfx1030`, 80 CU, ~507 GB/s GDDR6, 128 MiB ILV, 16,368 MiB VRAM, RADV |
| Production recipe | `CHERRY_KV='full=kvarn6:kvarn6,...,kvarn4:kvarn4;swa=f16:f16'`, `--qsa`, `--ram-kv`, `CHERRY_QSA_CACHE_MIB=256`, `CHERRY_QSA_K=1024`, `CHERRY_ADAPTIVE_W=0.45` |
| Baseline (roadmap `e8fe3f0`) | 32k warm `spec-check` `W=0` 17.2 ms/step, `W=1` 19.0, `W=3` 25.9; `bench-ram 32768` 16.88 ms/step; 0/64 mismatches |
| Gain targets | #6: 0.20–0.25 ms/step; #9: 0.10–0.15 ms/step at `W=0` |
| Wave size | `gfx1030` RADV = **64-lane subgroups**, 4 subgroups / 256-thread WG (`kernel-kb/hardware/gfx1030/subgroups.md`). `attn3` and `attn_qsa` are wave64 kernels today; `NSUB=4` is passed by the engine. Keep wave64 as the production gate. A wave32 variant would need `NSUB=8` + portable `red[]` folding — out of scope for these two wins; do not silently claim wave32 coverage. |
| SWA `f16` | KV format **7** (`engine.rs:564, 591`): a 16-B-per-8-dim plane (`kv.glsl:150-153`, `kv_row32` f16 branch `kv.glsl:168-175`). This is the format the prefetch must accelerate. |
| Known dead end (binding) | `LOG.md:350-355` (L-007): an **8-key register-prefetch array in the short-chunk (`nk <= 64`) V loop spilled** and regressed attn3 0.38 → 0.83 ms/step. `attn3.comp:396` still says “one key per step”. **Never prefetch in that branch.** |
| Other dead ends | `kernel-kb/deadends.md` lines 9 (register spills), 23 (register staging slower than direct loads), 55 (unwritten LDS halves), 59/60 (QSA cross-row reuse), 70 (non-uniform subgroup calls). Read before editing. |
| Zero-regression rule | A default flip requires a paired, interleaved A/B win on the real full-model workload. Flat or slower ⇒ leave the toggle off / revert. |

**Global gate order for each win:** G0 build + `spirv-val`; G1 selftest; G2 bit-exactness/KL oracle; G3 paired wall-time A/B; G4 kernel-kb record + LOG entry; only then a default flip and a separate commit.

---

## 1. Common verification harness (exact commands)

All GPU gates run with the live service stopped, one GPU user, exclusive lock, and `AUX_PROF=0` for wall-time:

```bash
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
systemctl --user stop inkling2-bespoke.service
trap 'systemctl --user start inkling2-bespoke.service' EXIT
flock /tmp/cherry-inkling2-gpu.lock bash -c '
  export AUX_PROF=0
  # arms here
'
```

Build / static:

```bash
cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml   # 0 warnings
cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib
cd bespoke-infer/cores/cherry-inkling2-vulkan/engine
glslc -O --target-env=vulkan1.3 -Ishaders shaders/attn3.comp -o /tmp/attn3.spv
spirv-val --target-env=vulkan1.3 --scalar-block-layout /tmp/attn3.spv
# likewise attn_qsa.comp / attn_qsa_merge.comp (and attn_qsa_u.comp if its spec vector changes)
```

Selftest filters (actual semantics — `selftest.rs:891-1154`): `--filter kv` runs `kv_check` (attn2/attn3/attn_pf/`attn_verify_case` over formats 0–6 and KVarN 12–18, QSA gather + union + cache fixtures); `--filter qsa_cache` / `qsa-cache-miss` / `qsa-cache-collide` run the L-041 fixtures; `--filter qsa_qk` runs indexer regressions. **There is currently no `--filter attn` or `--filter qsa` case** — the roadmap names are stale. Either run the real filters above or add explicit `attn` / `qsa` filter arms in `selftest.rs::run` as part of the implementation; do not report a green gate from a filter that ran zero cases.

KL oracle (non-bit-exact arms only; dumps to `/mnt/off/bespoke/g2/`, delete after compare):

```bash
forward /mnt/dura/models/inkling2/g2/deep32768.tokens /mnt/off/bespoke/g2/<arm>.f32 \
  --chunk 64 --stride 8
python3 engine/tools/cmp_logits.py <ref>.f32 <arm>.f32 200058 \
  /mnt/dura/models/inkling2/g2/deep32768.tokens --blocks 4096
```

`cmp_logits.py` prints `non-finite rows`, `KL mean / p50 / p99 / max`, `top1 %`, and NLL when tokens are supplied.

---

## 2. ROI #6 — `attn3` SWA memory-level parallelism

### 2.1 Current code and why it is slow

`attn3.comp`:

- Phase 1 (`160-359`): `for (uint u = 0u; u < KMAX / 256u; ++u)`; each thread owns `key = k0 + t + 256u`. The generic block-format loader has a **4-iteration `for (uint b32 = 0u; b32 < 4u; ++b32) kv_row32(...)`** at:
  - `259-270` — `p.tail_cap == 0u` fast path;
  - `303-314` — tail path, `cache_loc` source (`300-310` is the cited region);
  - `330-341` — batch-plane source (`KVB == 0` bf16 for KVarN slots).
  Each `kv_row32` touches a different 64-B slice of the same K cell; the four loads are independent but issued serially by the compiler in the current build.
  The KVarN phase-1 path (`275-297`) is a different, already-`[[unroll]]`ed 16-iteration axis-hoist loop — leave it alone.
- Phase 2 (`360-388`): softmax + `stage_v` + barrier.
- Phase 3 long chunk (`440-529`): `for (uint j = grp; j < nk; j += 16u)` at **line 456** — thread `(grp, l)` owns dims `8l..8l+7`, 16 keys per group. V dequant (`kv_row8`/`tail_row8`/KVarN) is per key; `a[3][8] += s*vf[e]` at `498-502`. KVarN uses the `cvc`/`prev_vd` tile state machine with the final flush at **lines 505-507** — order-sensitive.
- Phase 3 short chunk (`389-439`, `nk <= 64`): two parity halves, sequential V loads, deliberately not prefetched (L-007 regression).

SWA visits are 40 layers `f16:f16` (KV format 7); measured `293 GB/s` = 58 % of peak, `1.143 ms/step` total attn3. The two changes below target K-row load latency (phase 1) and V-row load latency (phase 3).

### 2.2 Exact edits

#### A. Phase-1 K `[[unroll]]` (always on, bit-exact by construction)

Add `[[unroll]]` immediately before each of the three `for (uint b32 = 0u; b32 < 4u; ++b32)` loops at `attn3.comp:259`, `:303`, `:330`. `#extension GL_EXT_control_flow_attributes : require` is already present (`:15`). Constraints:

- Do **not** change the loop body order: `d0/d1/d2` FMAs must remain in `b32 = 0,1,2,3` order (`kv_row32` is byte-identical to 16×`kv_row8`; see `kv.glsl:161-198`). Unrolling must not reassociate or use FMA contraction differences; verify bit-exactness.
- Do **not** touch the `l` loops at `:199`, `:318`, or the KVarN `l` loop at `:282` — 16 iterations × 3 heads would spill.
- Do **not** hoist `bat_scale` / `bat_data` address math out of the `u` loop: `key` varies per thread and the tail/pool/batch source selection is per key.

#### B. Phase-3 V software prefetch (toggle `MLP`)

New spec constant in `attn3.comp` next to `KMAX`/`NSUB`/`QGRAN` (`28-33`):

```glsl
layout(constant_id = 7) const uint MLP = 0u;  // 0 = off, 2 / 4 = V keys in flight (phase 3 only)
```

Host toggle (new helper beside `ckf_min()` at `engine.rs:30-33`):

```rust
/// ROI #6: attn3 phase-1 K unroll is unconditional; MLP selects the phase-3 V prefetch depth.
/// 0 = default until paired A/B; 2 / 4 = keys in flight. Any other value is a boot error.
fn attn3_mlp() -> u32 { /* CHERRY_ATTN3_MLP, parsed once, strict 0|2|4 */ }
```

Pass it as the 8th spec word at **every** `attn3` pipe site: `engine.rs:3530` becomes `[sp[0],sp[1],sp[2],sp[3], kmax as u32, 4, 3, mlp]` (ids 5 and 6 explicit so id 7 lands correctly), and `selftest.rs` `attn_case`/`attn_verify_case` get their own `spec3 = [kf,vf,kbf,vbf,kmax,4,3,mlp]` (do **not** append to the `attn2` spec vector). Default `MLP=0` keeps the shipped binary bit-identical to HEAD.

Prefetch design (phase-3 long branch only; `nk > 64u` and `p.spm == 0u`):

1. At the top of each iteration of the `j` loop (`:456`), for `q = 1..MLP`, compute `jq = j + 16u * q`. Issue the *first 16-B dequant input load* for this thread's `l` slice of the `jq`-th V row into an explicitly named register (no dynamically-indexed local array — that becomes scratch):
   - `mode 0 && VQ == 7` (SWA f16): `uvec4 w = U4(VAD[jq] + l * 16u)` — one load.
   - `mode 0 && VQ == 0` / `mode 1` / `mode 3` with f16/bf16: one or two `U4` loads at `vd + l*16` (`kv_row8:145-153`, `bf_unpack8`).
   - Any quantized block format, mode 2 (KVarN), `p.spm != 0u`, or `jq >= nk`: **no prefetch** for that key; fall back to the existing per-key load.
2. Keep a *fixed-depth register shift register* named per stage (`pf0`, `pf1`, `pf2`, `pf3`: `uvec4` + `uint64_t addr` + `uint mode` + `uint sc`), shifted by one key each iteration, so the load issued `MLP` iterations earlier is consumed when the loop reaches that `j`. Implement `MLP == 2` and `MLP == 4` as two spec-constant-guarded code bodies; ACO dead-strips the inactive one, so the off arm pays no VGPR cost. No new LDS, no barriers, no writes.
3. When consuming key `j`, use the staged words through the *same* dequant routine and the *same* `a[h][e] += s*vf[e]` order as today. The prefetch changes load timing only; `vf[8]` values, `s0/s1/s2` reads, subgroup/LDS reduction (`:508-528`) and the final partial layout are untouched.
4. KVarN `mode == 2` is **never** prefetched: its `prev_vd`/`cvc` reload and the final flush at `:505-507` depend on seeing tile changes in key order. Applying the change there would violate bit-exactness; leaving that path sequential satisfies the KVarN requirement.
5. Short-chunk branch (`:389-439`) and sparse-masked chunks (`p.spm & 1u`) stay exactly as they are (`attn3.comp:396` comment retained).
6. `[[unroll]]` from A stays unconditional; `MLP=0` isolates “unroll only”, `MLP=2/4` adds V prefetch. The HEAD binary vs new@`MLP=0` pair isolates the unroll itself.

**VGPR/spill gate (hard stop):** capture `RADV_DEBUG=shaderstats` for `MLP=0/2/4` with the production spec vector. Require **0 spilled VGPRs / 0 scratch** for every arm and no reduction in active waves/CU (watch the VGPR count crossing 128 / 192 / 256). If `MLP=4` spills, try `MLP=2`; if that spills or widens VGPR allocation without a wall win, reject the prefetch (keep the unroll, `MLP` default 0) and record the dead end in `kernel-kb/deadends.md`. `spirv-val` alone does not catch this.

### 2.3 Correctness matrix (all must be bit-identical to the HEAD arm)

| Axis | Cases |
|---|---|
| Shader shape | `KMAX = 256 / 512 / 1024` (engine clamps `attn3` KMAX to `[256,1024]`, `engine.rs:3527-3530`); `nk <= 64` short chunk and `nk > 64` long chunk |
| KV formats | `attn_case` matrix `attn2/attn3` × `(1,1), (0,0), (2,2), (3,3), (4,4), (5,5), (6,6), (1,4), (2,6)` with `tcap = 0` and `512`; KVarN `12,14,15,16,18`; **must include `(7,7)` f16 SWA** (add it to `selftest.rs:4838` and `:4924` loops) |
| Spec vector | `MLP = 0` (reference), `2`, `4`; same `NSUB=4`, `QGRAN=3` in all arms |
| Verify shape | `attn_verify_case` (`selftest.rs:4959+`): `n=4` rows of one sequence, bit-identical partials to `n=1` — this is the `W=1..7` verify path |
| Wave | Production gate is wave64 (`gl_SubgroupSize == 64`, 4 subgroups). Do not enable `pipe_w32` for `attn3` in this change. |
| Decode widths | `spec-check` warm 32k, `W=0,1,2,3,4,7`: 0/64 mismatches, identical accept lengths and greedy stream |
| Sparse | Run one `CHERRY_SPARSE_*` probe with masks on: prefetch is disabled there, results must match baseline |

Selftest gate: `selftest --filter kv` (all formats, `0 FAIL`) plus `selftest --filter qsa_cache` (unchanged, 3/3 `0 mismatches`) and `selftest --filter ckpt` (bit-identical) for CB replay safety. Report per-arm mismatch counts; no tolerance widening.

### 2.4 Paired A/B gate

Two questions, two pairs, both under the lock with `AUX_PROF=0`, service stopped:

1. **Unroll only:** HEAD binary vs new binary with `CHERRY_ATTN3_MLP=0`.
2. **Prefetch:** new@`MLP=0` vs new@`MLP=2` and vs new@`MLP=4`.

Measure `bench-ram 32768` (≥3 interleaved reps per arm, median after warm-up) **and** warm `spec-check --tokens /mnt/dura/models/inkling2/g2/deep32768.tokens --prompt 32000 --steps 64 --widths 0,1,3` for each arm. Accept a depth (`2` or `4`) only if:

- median improvement ≥ `0.10 ms/step` on `bench-ram 32768` and no width-regression > `0.05 ms/step` at `W=1,3`;
- `spec-check` 0/64 mismatches at `W=0,1,3` (plus `W=5,7` spot check);
- 0 spills / 0 scratch / unchanged wave occupancy.

If only the unroll wins, ship the `[[unroll]]` with `CHERRY_ATTN3_MLP` default `0` and log the prefetch as rejected. If neither wins, revert the shader entirely. ROI #6 is declared **bit-exact**, so no KL gate is required beyond the oracle checks above (the KL gate in §1 is for #9).

---

## 3. ROI #9 — `attn_qsa` split-K `KMAX` 512 → 256

### 3.1 Current code and the exact hardcode inventory

`attn_qsa.comp:40` declares `layout(constant_id = 4) const uint KMAX = 512u`, sizes `S[3][KMAX]`, `VAD[KMAX]`, `VSC[KMAX]` (`:55-59`), and uses `KMAX` in:

- `s0 = c * KMAX` (`:95`), `nk = min(KMAX, total - s0)` (`:112`);
- phase-1/phase-2 loops `for (u = 0; u < KMAX/256u; ++u)` (`:124`, `:295`);
- phase-3 16-key stride loop `for (j = grp; j < nk; j += 16u)` (`:380`) — 32 serial keys/thread at KMAX=512, 16 at 256.

`attn_qsa_merge.comp` has **no** KMAX; it folds `p.nch` partials, with `nc = uhead.v[1] + p.wch` on the union path (`:20-25`), LDS `cm[1024]` / `ce[1024]` (`:14-15`).

Host-side hardcodes that must move together (grep-verified list):

| Site | Current | Required change / verdict |
|---|---|---|
| `engine.rs:3513` | `g.pipe("attn_qsa", &[sp[0],sp[1],sp[2],sp[3],512,4,qw,...])` | spec word 4 = `qsa_kmax()`; same `pq` serves the gather and the union window dispatch at `:3514-3520` |
| `engine.rs:3388` | `qattn = (4*ki.min(nblk) + qw + 31 + 511) / 512` | `... + (kmax - 1u)) / kmax`; this is `ceil(total/KMAX)` and sets both grid.x and the partial stride `nch` |
| `engine.rs:3299` | `qwin = (qw + 31).div_ceil(512)` | `div_ceil(kmax)`; grid.x of the union **window** dispatch (`:3517`) and `wch` push to merge (`:3546`) |
| `engine.rs:468-474` | `qsa_union_cap = ceil((4k+64)/UC) + div_ceil(qw,512)`; doc says `WCH = ceil((QW+31)/512)` | window term uses `kmax`; update doc at `:469-471`. `UC=32` and the `4k+64` term stay (union chunks are 128 keys, not KMAX) |
| `engine.rs:4788-4790` | union enable guard `cap * 392 * 4 * 8 * n <= PART_BYTES` | no structural change; `cap` now comes from the kmax-aware helper. Add a matching worst-case **non-union** guard using `ceil((4*kblk + qw + 31)/kmax)` |
| `engine.rs:1613`, `1616` | boot log of `qsa_union_cap` | no change (helper) |
| `engine.rs:3476` | comment `KMAX = 512 keys` | make dynamic |
| `engine.rs:32` `ckf_min() = 512` | full-attention chunk minimum | **DO NOT CHANGE** — unrelated to QSA |
| `engine.rs:3145/3283` `8*512*4` and `512 slots` | indexer hidden dim / `qsa_q` grid | **DO NOT CHANGE** — unrelated to KMAX |
| `engine.rs:1501` `64*recs*512` | sparse metadata allocation | **DO NOT CHANGE** |
| `qsa.rs:65-66` | doc `WCH = ceil((QW+31)/512)` | update to kmax-dependent wording |
| `qsa.rs:45-49, 214-215, 256-268` | `uhead_bytes(kblk)`, `uhead`/`qargs`/`sel`/`kps`/cache allocations | **NO CHANGE**: keyed on `kblk`, `UC`, `sets`, not on split count or KMAX. `qargs` stays 12 B (one indirect triple); the window grid goes into a direct dispatch, not `qargs`. |
| `selftest.rs:2955-2958` | `spec = [kf,vf,kbf,vbf,512,4,QW]`, `nch = total.div_ceil(512)`, assert `<= 512` | derive `kmax` from the shared toggle; `nch = total.div_ceil(kmax)`, assert `total.div_ceil(nch) <= kmax` |
| `selftest.rs:3221` | `qsa_cache_case` pipe `[... 512, 4, QW, ...]` | `kmax` |
| `selftest.rs:3761` | `const WCH = ((QW+31)+511)/512` | `div_ceil(kmax)` |
| `selftest.rs:3810-3836, 3843-3877` | `qsa_union_case` spec `512`, `nch_base`, `WCH`, merge pushes | derive from `kmax`; baseline/union arms must use the **same** kmax |
| `shaders/attn_qsa.comp:40` | default 512 | keep the GLSL default 512, but engine/selftest always pass an explicit value |

No changes are needed in `attn_qsa_u.comp` (`UC=32`, `NK=128` union chunks) or in `qsa_union.comp` (`uhead.v[1] = snu` is the union chunk count, independent of KMAX). Their partial stride `p.nch` follows `qattn = nch_cap` from the kmax-aware `qsa_union_cap`.

### 3.2 Toggle and semantics

New helper in `engine.rs` near `ckf_min()`:

```rust
/// ROI #9: keys per attn_qsa split chunk. Strict: 256 or 512 only; unset = 512 (safe default).
/// Read once; every pipe spec, grid and merge-fold term must use this single value.
pub fn qsa_kmax() -> u32 { /* CHERRY_QSA_KMAX; invalid value = loud boot error */ }
```

Rules:

- One source of truth. No literal `512` may remain in a QSA chunk/spec context; the §3.1 table is the complete list. A new `debug_assert_eq!` in `Engine::new` that `qsa_kmax() == 256 || == 512`, plus `assert_eq!` on pipe spec vectors, prevents drift.
- **Default stays `512`** until all gates below pass. Flip the default to `256` only in a separate clean commit after the paired A/KL gates are green; `CHERRY_QSA_KMAX=512` must remain available as an A/B escape hatch (do not delete the old arm).
- The value is a boot-time constant, not a per-visit push: recorded decode CBs replay frozen pushes (`engine.rs:2803-3204`, `kernel-kb/deadends.md` line 77). A change requires a fresh process, never a mid-session toggle; document that in the knob table.
- With `KMAX=256`, `nch` roughly doubles (`K=1024, QW=1024`: 12 → 22 splits; `22*8 = 176 WGs` ≈ 2.2/CU vs 1.1/CU). Phase-3 serial chains halve (32 → 16 keys/thread). LDS drops by `3*256*4 + 256*8 + 256*4 = 6144 B` per WG (`S`, `VAD`, `VSC`) — verify occupancy in `RADV_DEBUG=shaderstats`.
- Because chunk boundaries move, the max/sum reduction tree and the `attn_qsa_merge` fold order change. **This arm is explicitly non-bit-exact** (roadmap global policy lists `KMAX=256` with `swa=q8_0`, `mix32`, `attn_qsa_u` 8-row).

Scratch / buffer sizing proof (must hold at boot, worst case `kblk=2048`, `qw=2048`, `n=8` rows):

- non-union `qattn = ceil((4*2048 + 2048 + 31)/256) = 41`; partials `8*8*41*392*4 ≈ 3.9 MiB`;
- union `nch_cap = ceil((4*2048+64)/32) + ceil(2079/256) = 258 + 9 = 267`; partials `8*8*267*392*4 ≈ 26 MiB`;
- both are far below `PART_BYTES = 256 MiB` (`engine.rs:465`), and `cm/ce[1024]` in the merge still cover `nc ≤ 267`. Add this as an assertion/gate rather than assuming it; if a future `kblk` change violates it, the existing union guard disables the union path — that must be visible in the boot log, not silent.

### 3.3 Correctness invariants

- The read set is unchanged: `selb` blocks below `kme` + exact window `[kme, pos]`, once per key (`attn_qsa.comp:65-70, 86-94, 118-132`). Only the partition into splits changes.
- `VSC == 0xFFFFFFFFu` invalid-slot sentinel (`:316-322, 381`) and the all-skipped guard in phase 2 (`:299-303`) must remain: no `0 * NaN`, no fake mass from an all-skipped split.
- `qsa_cache` epoch/tag logic (L-041) is KMAX-independent: same cache addresses, same `RowDesc` word 8, same `qsa_cache_enq`/`fill` pushes. Cache-on and cache-off arms must both be tested; a stale tag must still fail open.
- Union path: `qwin` (window grid and merge `wch`) and `qsa_union_cap`'s WCH term **must be computed with the same kmax**; a stale `/512` in either silently drops the newest window chunks (`attn_qsa_merge.comp:5-8`). `p.nch` for `attn_qsa_u`, `attn_qsa`, and `attn_qsa_merge` must all equal the kmax-aware `nch_cap`/`qattn`.
- `attn_qsa_merge` LDS `cm[1024]`/`ce[1024]` must not be overrun by `nc = min(nch, uhead.v[1] + wch)` — assert in selftest.
- Wave64 `NSUB=4` and the `acc2` reduction (`:415-435`) are unchanged; no wave32 claim.

### 3.4 Selftest gate

Run the QSA fixtures under **both** `CHERRY_QSA_KMAX=512` and `=256` (fresh processes), with no tolerance changes:

- `selftest --filter kv` — includes `qsa_case` (formats `1,2,6,12,14,16,18`; VRAM and `--ram-kv` host-pool placements; full/sparse/skipped sel lists) and `qsa_union_case`; `qsa_case` tolerances `rel(m,l) ≤ 1e-3`, `maxerr ≤ 2e-3` remain.
- `selftest --filter qsa_cache`, `--filter qsa-cache-miss`, `--filter qsa-cache-collide` — coverage of hit/miss/collide paths with both KMAX arms.
- `selftest --filter qsa_qk` and `--filter ckpt` — indexer chain and CB-replay/checkpoint bit-identity.
- Every fixture that hardcodes `512` in §3.1 must be driven by `qsa_kmax()`; add one explicit assertion that `nch * KMAX >= total` and `(nch-1) * KMAX < total` for at least one uneven `total` (the fixture at `pos=1199` gives `total = 4*nsel + 1040`, deliberately not a multiple of either 512 or 256).
- Failure of any case in either arm blocks the flip.

### 3.5 KL gate (required — non-bit-exact)

Three paired `forward` dumps on the same 32k corpus (`/mnt/dura/models/inkling2/g2/deep32768.tokens`, `--chunk 64 --stride 8`), each in a fresh process with the same model/QSA indexer/KV recipe:

1. **ref**: dense f16 KV, `--qsa` off (reference oracle);
2. **A**: production QSA recipe, `CHERRY_QSA_KMAX=512`;
3. **B**: production QSA recipe, `CHERRY_QSA_KMAX=256`.

Score with `python3 engine/tools/cmp_logits.py <ref> <arm> 200058 <tokens> --blocks 4096`. Require:

- `non-finite rows = 0` in all arms;
- `KL_mean(B) ≤ KL_mean(A) + 1e-4` **and** `≤ 0.015` (absolute floor from the roadmap’s non-bit-exact policy);
- `top1(B) ≥ top1(A)` and `≥ 97 %`;
- `p99(B)` and `max(B)` within 20 % of `A` (a localized tail regression is a blocker even when the mean is fine).

Additionally `spec-check --tokens deep32768.tokens --prompt 32000 --steps 64 --widths 0,1,3` must give `0/64` mismatches with identical accept lengths and greedy stream for `B`. If KL or spec-check regresses, keep default `512` and record the result in `kernel-kb/deadends.md`.

### 3.6 Paired A/B gate

Under the `flock` / stopped-service protocol, `AUX_PROF=0`, at least 3 interleaved reps per arm, medians:

- `bench-ram 32768` for `512` vs `256`;
- warm `spec-check --prompt 32000 --steps 64 --widths 0,1,3,5,7` for both arms (covers `W=0` solo and `W>0` verify rows; union path is active at `W=2..4`).

Accept `256` as default only if:

- `W=0` improves by ≥ `0.10 ms/step` (roadmap target 0.10–0.15) and `bench-ram` is not slower;
- `W=1,3,5,7` show no regression > `0.05 ms/step`;
- all correctness and KL gates above are green;
- boot log confirms `qsa_union_cap` and the partial budget still fit, and the union path is still enabled at `W=2..4` (no silent fallback).

If flat or slower, leave `CHERRY_QSA_KMAX=256` as an opt-in only and record the A/B numbers.

---

## 4. Delivery checklist (for the implementing worker, not this spec task)

1. Shader edits with `[[unroll]]` / `MLP` (#6) and the kmax-aware host wiring (#9); keep each win in its own commit.
2. `spirv-val` on all modified shaders; `cargo build --release` 0 warnings; `cargo test --lib` green; `RADV_DEBUG=shaderstats` capture for #6.
3. Selftest/KL/paired A/B gates exactly as above; include the measured medians, KL mean/top-1, VGPR/spill numbers in the report.
4. `kernel-kb/records/2026-12-01_attn3-mlp_attempt01.md` and `..._attn-qsa-kmax256_attempt01.md` with full record headers (`state`, `verifier`, `verdict`, tolerance, latency, speedup); append dead-end lines for any rejected depth/arm.
5. Engine `LOG.md` entries with the gate tables; if a default flips, update `README.md` “Best Known Default Config” and `bespoke-infer/configs/shell-cherry-inkling2.toml` in the same commit.
6. Rollback = revert the commit; never overwrite `/mnt/dura/inkling/lkg-L013/`.
