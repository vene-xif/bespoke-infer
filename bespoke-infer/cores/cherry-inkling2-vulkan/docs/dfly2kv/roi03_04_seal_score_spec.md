# Wave-1 ROI #3 + ROI #4 — implementation-ready spec (cherry-inkling2-vulkan)

Status: **read-only spec**. No repo file was edited while writing this document. All line numbers are from the
working tree inspected on 2026-12-01 (`engine/src/engine.rs`, 6786 lines; `engine/shaders/qsa_score.comp`,
149 lines). Implement both items as two independent commits/toggles so either can be reverted by the ledger.

Ground rules that bind both changes: correctness first (oracle/spec-check), every optimization is a ledger
toggle with measured effects, no hand-edits of specialized output, no scope expansion beyond the two sites.

---

## ROI #3 — Skip empty per-step `seal_after` CB submit + fence wait

### 3.1 Evidence: why `seal_upto_record` returns `Ok(Some(rec))` with zero sealed tiles

`engine/src/engine.rs`:

- `seal_after` (5153-5170) loops over sequence runs in the batch and calls `seal_upto(res, end, end)` for
  **every** run of a committed pass. In steady-state decode most passes commit < 128 tokens, so no tile
  can seal.
- `seal_upto` -> `seal_upto_tagged` (5225-5227, 5211-5223) -> `seal_upto_record` (5229-5340).
- `seal_upto_record` bails early only if **no KVarN slot exists** (`ks.is_empty()`, 5232-5235). With a
  KVarN recipe, `ks` is non-empty on every call. It then unconditionally allocates a `Rec`, calls
  `rec.begin`, and loops over slots. The only GPU command is inside `if hi > cur_eff` (5261-5295):
  `hi = committed.saturating_sub(seal_lag) / 128 * 128` (5257) and `cur_eff = cur.max(128)` (5253).
  With the shipped default `seal_lag = 256` (718-728), `hi <= cur_eff` until `committed >= 384`, so the
  common per-token step records **zero `kvarn_seal` dispatches**. `rec.end(g)` (5303) still emits a host
  barrier and ends the CB, and `Ok(Some(rec))` (5339) is returned regardless.
- `seal_upto_tagged` then does `gpu::submit` + `gpu::wait(500_000)` + `reap_cb()` (5215-5221) for that
  empty CB. `run_cb` calls this after every committed tick (4816-4818). That is one extra queue
  submission, one fence wait, one `fence_done` poll and one CB free/retire decision per decode step,
  plus a CB allocation from `g.pool`.
- Same for the speculation path: `spec_after_round` (5884-5895) calls `seal_upto_record` in handoff
  mode (records into `pending_seal`, later prepended to the merged submission at 6014-6027) or
  `seal_upto_tagged` in non-handoff mode. Empty rounds therefore put a phantom CB into the
  `[seal][draft][verify]` submission and trigger the seal-specific free/retire branch.

Root cause: **the function's `Option<Rec>` encodes "KVarN recipe present", not "GPU work planned".**
The fix is to make it encode actual dispatch work, without losing the host-side `sealed` frontier
writes in the `hi > cur` / tile-0 branch (5296-5300), which must still happen on a zero-dispatch call.

### 3.2 Exact change

Factor the host-side planning (pure) from the recording. Replace `seal_upto_record` (5229-5340) with:

```rust
struct SealJob { slot: usize, idx: usize, t0: u32, ntiles: u32, hi: u32 }

/// Pure: no GPU calls, no mutation of `cur`. Returns
///   .0 = dispatches to record; .1 = tile-0-only frontier writes (still required with zero jobs).
fn seal_plan(ks: &[usize], cur: &[u32], committed: u32, pass_end: u32,
             lag: u32, tail_cap: u32)
    -> Result<(Vec<SealJob>, Vec<(usize, u32)>)>
{
    let mut jobs = vec![];
    let mut tile0 = vec![];
    for &slot in ks {
        let cur = cur[slot];
        let cur_eff = cur.max(128);                       // preserve tile-0 pinning
        let hi = committed.saturating_sub(lag) / 128 * 128;
        if std::env::var("CHERRY_KV_DEBUG").is_ok() && hi > cur_eff {
            eprintln!("seal: slot {slot} {cur}->{cur_eff}->{hi} (committed {committed}, pass_end {pass_end})");
        }
        if hi > cur_eff {
            let ring_cap = tail_cap.saturating_sub(128);
            let oldest = cur_eff;
            if pass_end as u64 > oldest as u64 + ring_cap as u64 {
                anyhow::bail!(
                    "kvarn seal: ring window {ring_cap} cannot cover the {}-position gap since the last seal: raise the kv spec's tail= (>= pass rows + 128)",
                    pass_end - oldest
                );
            }
            jobs.push(SealJob { slot, idx: /* caller supplies via c.kvf.tslot(slot) */ 0,
                                t0: cur_eff / 128, ntiles: (hi - cur_eff) / 128, hi });
        } else if hi > cur {
            tile0.push((slot, hi.min(128)));
        }
    }
    Ok((jobs, tile0))
}
```

`seal_upto_record` becomes:

1. Same `ks` filter and `ks.is_empty() -> Ok(None)` (5232-5235); same `tail_cap`, `tres`, `dump`,
   `dfilter`, `dump_on` derivation (5236-5242).
2. Read `cur` for all `ks` from `c.sealed` (host read, `res * 8 + slot`). Call `seal_plan` with
   `c.kvf.seal_lag`. Fill `idx` per job with `c.kvf.tslot(slot)` and accumulate `newly` for dump
   (`for t in t0..hi/128 { newly.push((slot, t)) }`, 5275-5279).
3. Apply **all `tile0` writes** now: `c.sealed.write(res*8+slot, &[frontier])`. This is required on the
   empty path (the tile-0 frontier announcement is inert to the read path but observable in probes).
4. If `dump_on`, `std::fs::create_dir_all(&dir).ok()` even on the empty path (preserves current debug
   side effect; no `newly` entries means no files).
5. **If `jobs.is_empty() -> return Ok(None)` before `Rec::new`.** No CB allocation, no `begin`, no
   `end`, no submit, no wait, no `reap_cb`, no `g.pipe` lookup. `drain_seal` / `spec_round_begin`
   therefore see no pending CB.
6. Otherwise allocate/begin one `Rec`, and for each job reproduce the original push byte-for-byte:
   `.p(c.tail.addr).p(c.pool_base()).p(c.page_bytes as u64).p(c.slot_off[j.slot] as u64).p(pt0)
    .u(tail_cap).u(j.t0).u(j.slot as u32).u(res as u32).u(j.idx as u32).u(tres)
    .u((KVG_GAUGE.with(|g| *g) & 1u32) | (((KVG_MSE.with(|g| *g) != 0) as u32) << 1))`
   with `pt0 = c.pt.addr + res * MAXPAGES * 4` and pipe
   `g.pipe("kvarn_seal", &c.kvf.spec(Kind::Full(j.slot)))?`, dispatch `(j.ntiles, 8, 2)`.
   **Then** write `c.sealed.write(res*8+j.slot, &[j.hi])` immediately after the dispatch, preserving
   the original ordering (dispatch recorded -> frontier advanced; a `g.pipe` failure therefore still
   leaves the frontier untouched).
7. `rec.end(g)?`, existing `newly`/`rec2` dump loop unchanged, `Ok(Some(rec))`.

No caller changes: `seal_upto_tagged` (5212) already does `let Some(rec) = ... else { return Ok(()) }`;
`spec_after_round` handoff arm (5889-5891) already uses `if let Some(rec)`. **Do not clear
`pending_seal` on `None`** — an earlier pending CB must survive an intervening zero-work round.

Do not "optimize" by freeing an unended `Rec`: keep the early return *before* allocation. `Rec::new`
allocates one CB (`gpu.rs:815-819`) with no `Drop` impl, so creating and dropping one on the empty path
would either leak or require an `end`+free pair; both are unnecessary work.

### 3.3 Exactness preservation by path (all must hold)

| Path | Behaviour after fix |
|---|---|
| Committed tick (`run_cb`, 4816-4818) | `seal_after` still visits every run; a run with zero jobs returns `Ok(())` from `seal_upto` and skips seal submit/wait. The main tick's submit/wait/`reap_cb` (4804-4807) is untouched. |
| Multi-sequence batch | Decision is per `seal_upto` call, so a crossing run still seals while its neighbour does not. `res` remains part of every `pt0`, push and `sealed` index. |
| Speculation `spec != 2` (4816, 4822) | Verify passes still do not seal; accepted-prefix sealing happens only in `spec_after_round`. |
| `spec_after_round`, non-handoff (5893) | `seal_upto_tagged` short-circuits on `None`: no CB, no fence wait. QSA frontier advance (5898-5904) is after and unaffected. |
| `spec_after_round`, handoff (5886-5891) | Zero-work round leaves `pending_seal` as it was. `spec_round_begin` pushes it into `cbs` only if present (6014); `spec_off` (5748), `spec_draft_round` (5965), `spec_rewind_flush` (6050) drain it exactly as before. The single merged `gpu::wait` at 6020 remains; only the seal-specific free/retire branch (6021-6026) disappears for zero-work rounds. |
| Ring-gap backstop (5267-5271) | Still bails with the same message, now before any `Rec` exists; the bail remains per slot. |
| Tile-0 announcement (5296-5300) | Still writes `hi.min(128)` even when `jobs.is_empty()`; `seal_upto_record` returns `None` after writing it. |
| `CHERRY_SEAL_DUMP` / `CHERRY_KV_DUMP` (5165-5168, 5304-5338) | No new tiles means no `rec2` copies; directory creation preserved. `kv_audit` still runs from `seal_after` when enabled. |
| Checkpoint / park (`park.rs:238+`, `reset_res`, rollback) | These reach sealing only through `run` -> `run_cb` -> `seal_after`; same per-call decision. No direct caller of `seal_upto_record` outside the two sites above (grep verified). |
| `ks.is_empty()` (non-KVarN recipe) | Unchanged `Ok(None)`. |

Invariant to state in the ledger entry: `sealed[res*8+slot]` is monotonic and identical to the old code
after every call; the only removed work is a CB that contained zero `kvarn_seal` dispatches.

### 3.4 Verification — exact tests

**Unit (`cargo test -p bespoke-cherry-inkling2`, pure `seal_plan`, no GPU):**

| # | `ks` / `cur` | `committed`, `lag`, `pass_end`, `tail_cap` | Expected |
|---|---|---|---|
| 1 | `[2]`, `cur[2]=0` | 0, 256, 0, 2688 | no jobs, no tile0 |
| 2 | `[2]`, 0 | 128, 256, 128, 2688 | none (`hi=0`) |
| 3 | `[2]`, 0 | 300, 256, 300, 2688 | none — the common per-token step |
| 4 | `[2]`, 0 | 384, 256, 384, 2688 | `tile0=[(2,128)]`, **no jobs** -> record returns `None`, `sealed` becomes 128 |
| 5 | `[2]`, 384 | 512, 256, 512, 2688 | one job `(slot 2, t0=1, ntiles=1, hi=256)` |
| 6 | `[2]`, 256 | 640, 256, 640, 2688 | one job `(t0=1, ntiles=2, hi=384)` |
| 7 | `[2,4]`, both 384 | 512, 256, 512, 2688 | two jobs, one per slot; `idx` uses `tslot(slot)` |
| 8 | `[2,4]`, 384 / 512 | 512, 256, 512, 2688 | **one** job (slot 2 only) |
| 9 | `[2]`, 256 | 4096, 256, 4096, 2688 | bail, message contains `ring window 2560` and gap `3840` |
| 10 | `[2]`, 512 | 384, 256, 384, 2688 | no jobs, no writes (no rollback) |

Also assert `seal_upto_record` returns `None` iff `jobs.is_empty()` and that `Some(rec).dispatches ==
sum(ntiles)` — the latter is the direct guard against reintroducing empty CBs. `Rec.dispatches` is public
(`gpu.rs:777`) and reset in `begin` (`gpu.rs:826`).

**Selftest (`engine/src/selftest.rs`, new filter `seal_empty`, registered in `run` near the `kv` arm at
1124-1127):**

Add a debug counter on `Card`, e.g. `seal_stats: Cell<(u64,u64,u64)> // (none, some, submitted)` bumped at
the three exact points: `seal_upto_record` empty return, `seal_upto_record` `Some` return, and immediately
before each seal `gpu::submit` in `seal_upto_tagged` / `drain_seal` / `spec_round_begin`. Expose
`Engine::seal_stats()`.

Boot a real Engine with the shipped `kvarn_hi` recipe from `README.md` (and `--qsa` + `--ram-kv` for the
spec arms), drive it with the existing `park.rs` `prefill`/`decode` helpers, and assert:

1. Fresh slot, 40 one-token committed ticks from pos 0: `none == 40`, `some == 0`, `submitted == 0`,
   `sealed[slot] == 0` for all slots (lag 256 dominates). Before the fix `submitted == 40`.
2. Continue to `committed == 384`: `some == 0`, `submitted == 0` still, `sealed == 128` (tile-0 write).
3. One more tick to 512: `some == 1`, `submitted == 1`, `dispatches == 1`, `sealed == 256`.
4. Two-sequence batch where run A crosses a tile and run B does not: `some == 1`, not 2; `sealed[A]`
   advanced, `sealed[B]` unchanged.
5. Spec rounds with `accepted` below the tile boundary in handoff mode: `pending_seal.is_none()` and the
   merged CB count at `spec_round_begin` is 2 (draft+verify), not 3; after enough acceptances, exactly
   one seal CB is prepended and retired once.
6. Negative control: temporarily set `CHERRY_KV_SEAL_LAG=0` and repeat steps 1-3; `some`/`submitted`
   must track tile crossings exactly (no false `None` with real work).

Commands:

```bash
cargo test -p bespoke-cherry-inkling2
cargo build --release -p cherry-inkling2-vulkan
./target/release/cherry-inkling2-vulkan --device 03:00.0 selftest --filter seal_empty
./target/release/cherry-inkling2-vulkan --device 03:00.0 selftest --filter ckpt   # KVarN + QSA + --ram-kv
./target/release/cherry-inkling2-vulkan --device 03:00.0 selftest --filter kv     # includes kvarn_acc
```

`ckpt` and `spec-check` are the exactness oracles; a counter change with any token/logit fingerprint
difference is a fail, not a perf win.

---

## ROI #4 — `qsa_score`: guard above the LDS preamble + bounded/strided grid

### 4.1 Evidence: current waste

`engine/src/engine.rs:3301-3303` dispatches

```rust
rec.dispatch(g, &ps, &push, (qs.nblk.div_ceil(256), k.n as u32, 1));
```

With `--ctx 262144`, `QSA_BLK = 4`, `nblk = 65536` (`qsa.rs:34,185`), so `grid.x = 256` workgroups
per row **regardless of depth**. `engine/shaders/qsa_score.comp`:

- `r = gl_WorkGroupID.y`; the only early exit is `if (r >= min(tick_n(p.tick), p.ncap)) return;` (52-54).
- Immediately after: load 512 f32 Q values into `shared Q[512]` (55-58), compute four head sums with
  `subgroupAdd`, four subgroup sums and four `inversesqrt` scales (57-88), then 32 gain loads and the
  register slice fill (90-100).
- Only then does it compute `pos`, `nblk_g`, `kme`, `ncand` (101-109), and only in the block loop does
  `if (b0 >= ncand) return;` (116) fire.

Consequences: with `CHERRY_QSA_EXCLUDE_QW=1` (default) and `pos+1 <= QW` (QW = 1024 default), `kme = 0`
and `ncand = 0`: **all 256 WGs per row do the full 512-float LDS load, 4-head RMS, 16 `subgroupAdd`s,
4 `inversesqrt`s and 32 gain loads to write nothing**. At depth just past QW, `ncand = (pos+1-QW)/4`
blocks, so only a small fraction of the 256 WGs are live, yet every dead WG still runs the preamble.
This is pure fixed cost on every decode step and every verify row (grid.z = k.n, W+1 rows).

### 4.2 Exact shader change (`engine/shaders/qsa_score.comp`)

Move the candidate computation above the preamble and add a **workgroup-uniform** early exit; make the
block loop strided by `gl_NumWorkGroups.x` so a fixed grid can cover all `nblk` blocks in a bounded
number of waves.

```glsl
void main() {
    const uint r = gl_WorkGroupID.y;
    if (r >= min(tick_n(p.tick), p.ncap)) return;        // unchanged
    const uint t = gl_LocalInvocationID.x;

    // NEW: ncand depends only on (r, tick, p.*) -> identical for all 256 lanes of this WG.
    const uint pos = row_pos(p.tick, r);
    const uint nblk_g = min((pos + 1u) >> 2, p.nblk);
    const uint kme = EXQW != 0u && pos + 1u > QW ? (pos + 1u - QW) & ~31u : 0u;
    const uint ncand = min(kme >> 2u, nblk_g);
    const uint base = gl_WorkGroupID.x * 256u + (t >> 6u) * 64u;   // subgroup-uniform
    const uint wgbase = gl_WorkGroupID.x * 256u;
    if (wgbase >= ncand) return;    // WG-uniform: safe before the first barrier
    if (base >= ncand) return;      // subgroup-uniform, no barrier crossed

    // ... existing 55-100 unchanged: Q[] load, SQR[], barrier(), RMS, q0..q3 register slice ...

    const uint res = row_seq(p.tick, r);                     // moved with (101-109)
    const uint bg = (t >> 4) & 3u, lane16 = t & 15u;
    const uint64_t kcb = p.kc + uint64_t(res * 8u + QLAYER) * uint64_t(p.nblk) * 256ul;
    const uint stride = gl_NumWorkGroups.x * 256u;           // NEW: recorded grid, >= 256
    for (uint b0 = base; b0 < ncand; b0 += stride) {
        [[unroll]]
        for (uint i = 0u; i < 16u; ++i) {
            const uint b = b0 + 4u * i + bg;
            if (b >= ncand) break;   // subgroup-uniform; NO barrier inside this loop
            float d0 = 0.0, ...;
            // ... body 121-146 unchanged, including act / 1e6 sink+local / F32(score...) write ...
        }
    }
}
```

Notes that make this exact:

- Keep `if (b < p.sink || b + p.local >= ncand) sc = 1e6f;` and the `(wh*max(d,0)+...) * INV_SQRT128`
  expression verbatim. Do **not** change addition order, `max` placement or the `1e6` sentinel.
- The old `b0 = base + 4*i` and new `b0 = base + wave*stride`, `b = b0 + 4*i + bg` assign each
  `(wg, subgroup, wave, i, bg)` exactly one block, the same `(wg, subgroup, lane16, i)` as before for
  every `b < ncand`. The 16-lane butterfly and `lane16 == 0` writer are unchanged, so each score is the
  same f32 bit pattern.
- `break` (rather than `return`) on `b >= ncand` is required: a subgroup whose quad overruns the
  frontier must not skip later waves assigned to it. There are no barriers after the preamble, so
  subgroup-divergent loop exit is legal.
- The two new guards are before every `barrier()`, and both are uniform at WG granularity (`ncand`
  depends on `r`/tick only; `wgbase` on `gl_WorkGroupID.x` only). The `base >= ncand` guard is uniform
  within each 64-lane subgroup; keeping it *after* `wgbase` avoids skipping barriers for only part of
  a WG. Remove the old `ncand` computation at 101-109 and the old `if (b0 >= ncand) return;` at 116.
- `gl_NumWorkGroups` is a standard GLSL 460 compute built-in (this shader set already relies on
  compute built-ins, e.g. `gl_NumSubgroups` in `common.glsl:58-67`). Push layout must stay byte-identical;
  no new push words, no new spec constants.

### 4.3 Exact engine dispatch change (`engine.rs:3301-3303`)

Introduce one bundle constant near the QSA constants:

```rust
const QSA_SCORE_WGS: u32 = 64;   // cap workgroups per row; stride/grid formula shared with shader
```

and change only the grid argument:

```rust
let nx = qs.nblk.div_ceil(256).min(QSA_SCORE_WGS).max(1);
rec.dispatch(g, &ps, &push, (nx, k.n as u32, 1));
```

`nblk <= 65536` (boot/`--ctx` clamp), so with `nx = 64`: stride = 16384 blocks per wave, at most
4 waves; with small contexts `nx = ceil(nblk/256)` and behaviour is one wave exactly as today.
`QSA_SCORE_WGS = 32` is the alternative if 64 WGs/row costs more than it saves on 80 CUs; make it a
compile-time constant / env-gated A/B (`CHERRY_QSA_SCORE_WGS`, parsed clamped to 1..=256) so both arms
can be measured in one binary. The shader needs no change for either value because it reads
`gl_NumWorkGroups.x`.

**Why this does not break CB caching / dynamic depth:**

- `segment_cb` (`engine.rs:4231-4280`) records one CB per replay key
  `(m, nb, ob, multi, cands, spec, shallow, sparse, qsa, qsa_chain, dump; pfz, qsa_union, dev, arms,
  runs1)` at 4271. **Actual depth is not in the key**; it is written into the tick block every step
  by `build_tick` (`engine.rs:2819-2891`: `w[0]=n`, RowDesc word 1 = `pos`, word 0 = `res`).
- Shaders read per-visit depth from that tick block: `tick_n` / `row_pos` / `row_seq`
  (`common.glsl:42-45`). `qsa_score` already derives `ncand` from `row_pos` at runtime; `qsa_sel`
  uses the identical formula (`qsa_sel.comp:57-64`) with a fixed grid `(k.n, 1, 1)` (engine 3307).
  A fixed, bounded `grid.x` plus a strided loop is exactly the same replay model: the recorded CB is
  depth-independent, the data it reads is not.
- Do **not** compute `grid.x` from `ncand` at record time: it would be frozen in the cached CB and wrong
  for later deeper ticks (the cache key has no depth). Do not add an indirect-args buffer to make the
  grid dynamic either: it would need a per-tick writer dispatch plus a device barrier inside every
  replayed CB, defeating the point and risking the `rec.dispatch` barrier contract (`gpu.rs:772-774`).
  Reject both for Wave 1; record this reasoning in the ledger entry.

### 4.4 Bit-exactness argument and coverage

- Blocks `b >= ncand` were never written before (`return` at 116 before `F32(score...)`) and remain
  unwritten now; `qsa_sel` pads those entries with `-1` (`qsa_sel.comp:67-71`) and ignores stale scores
  in `[ncand, nblk_g)` (comment at 62). With `EXQW=1` and `pos+1 <= QW`, `ncand=0` means the exact
  window alone covers the context; with `EXQW=0`, `ncand=nblk_g` and the full row is scored.
- Every `b < ncand` receives exactly one writer with unchanged arithmetic and unchanged reduction
  topology, so `qsa_score_read` rows must be bit-identical (`f32::to_bits`), not merely close.
- No new push words, no layout changes -> `qsa_sel`, `qsa_union`, `qsa_cache_enq/fill`, `attn_qsa`
  and the L-041 epoch mechanism are untouched.

**Verification matrix (all must pass against the pre-change build):**

| Axis | Cases |
|---|---|
| Draft width | `W=0` (plain committed tick, `spec=0`) and `W=1..7` verify (`spec=2`, `rows=W+1`); `spec_round_begin` clamps to `DBLOCK-1`, so 7 is the max. |
| Depth | `pos+1 <= QW` (ncand=0: 0, 512, 1023), just past QW (1025, 1152, 2052 -> partial ncand), mid (4096, 32k), deep (128k, 200k, 262144 -> ncand clamped at nblk). |
| Replay | cold record, warm replay, after `AUX_NO_REPLAY=1` re-record, after `qsa_cache_bump` (L-041 epoch change), multi-sequence batch with different `pos` per row. |
| Spec constants | `EXQW=0/1`, `QW=1024/2048`, `QLAYER=0/3/7`. |
| Grid | `nx = 1, 2, 4, 64` (selftest), production `min(ceil(nblk/256),64)`. |

Commands:

```bash
./target/release/cherry-inkling2-vulkan --device 03:00.0 selftest --filter qsa_score
./target/release/cherry-inkling2-vulkan --device 03:00.0 selftest --filter kv   # qsa_qk + qsa_sel + qsa_cache regressions
./target/release/cherry-inkling2-vulkan --device 03:00.0 spec-check <tokens> --widths 0,1,2,3,4,5,6,7 --steps 300 --prompt 300
./target/release/cherry-inkling2-vulkan --device 03:00.0 selftest --filter ckpt  # --qsa + --ram-kv
./target/release/cherry-inkling2-vulkan --device 03:00.0 bench-depth ...        # short/deep timing
```

`spec-check` already asserts greedy streams and top-32 candidate rows are bit-identical to `W=0`
(`src/main.rs:193-205`, 920-921); extend its `widths` default from `0,1,2,3,4,7` to `0,1,2,3,4,5,6,7`
for this gate only. For deep rows, use the same token file/prefill settings in both builds and compare
`forward` f32 output fingerprints (or `--stride` samples at 32k/200k) byte-for-byte.

**New `qsa_score_case` selftest** (in `selftest.rs`, filter `qsa_score`, also called from `kv_check`):

1. Build a deterministic fixture (LCG seed pinned, e.g. 90210): `QLAYER=3`, `NROW=8`, `nblk=1024`;
   `qi[8][512] f32` poisoned outside rows; `w` buffer sized `QLAYER*2950160 + 2950144 + 16` with
   positive `q_norm_w[128]` and `w_head[4]` at `QN_OFF=2949120` / `WH_OFF=2950144`; `kc[8][nblk][128]`
   f16 with varied signs (relu matters); `score[8][nblk] f32` poisoned to a sentinel that no shader writes.
2. Tick: `[0]=NROW`, `[1]=1`, RowDesc word 1 = each row's `pos` from the matrix above (include one row
   with `r >= ncap` while `tick_n` is smaller, to prove the old row guard still holds).
3. For each `(exq, QW, nx)` combination dispatch with push exactly as engine 3302
   (`.p(qi).p(kc).p(w).p(score).p(tick).u(nblk).u(sink).u(local).u(ncap)`; assert push length) and grid
   `(nx, NROW, 1)`; submit/wait via the standard `qsa_submit` helper (`selftest.rs:3535-3543`).
4. Golden: capture `score` rows from the **pre-change shader** for the same seed/spec/tick combination
   once, store as a compact fixture, and compare `f32::to_bits` for every `b < ncand`. Additionally
   assert every `b >= ncand` still holds the sentinel (no out-of-range writes) and all rows `>= ncap`
   are untouched. A CPU mirror (same RMS order, tolerance <= 1e-5 on the scale) is a secondary
   independent check; the bit-exact gate is the golden, because `subgroupAdd` order is device-specific.
5. Also assert the two fast-path facts: with `ncand == 0` the score row is **entirely** sentinel (the
   new guard fires), and with `ncand == nblk` all blocks are written, across `nx = 1,2,4,64`.

### 4.5 Rollback / measurement

Both changes get their own ledger toggle: `CHERRY_SEAL_SKIP_EMPTY=1` (ROI #3; `0` restores the old
always-submit path for A/B) and `CHERRY_QSA_SCORE_WGS=64` (ROI #4; `0`/`256` restores the old grid,
i.e. `nx = ceil(nblk/256)`). Measure ms/step at depth 0 and 2052 and 32k, solo `n=1` and `n=4/8`
verify, with `--qsa` and `kvarn_hi`; keep only if speed improves with zero fingerprint changes. Ground
rule 4 applies: if either toggle stops paying for itself, delete it and the code it gates, not just the
default flip.
