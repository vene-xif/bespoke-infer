# Wiring spec — DFlash-2 full wire + 24 FFN 1-control visits

Read-only audit while the `engine.rs` cargo build runs. Every claim below is checked against the tree at
`bespoke-infer/cores/cherry-inkling2-vulkan` (uncommitted: `dflash2_conv.comp`, `dflash2_select.comp`,
`mmv7.comp`, `engine.rs`, `src/main.rs`, `src/serve.rs`), the drafter GGUF header, `~/.cache/cherry-inkling2/tune-03-00.0.json`,
`/tmp/ctrl_opt_final.log`, `/tmp/ctrl_clean_1.log`, `/tmp/bench_*_k32.log`. Numbers not measured are marked
**[INFERENCE]**; the exact command that would settle each one is given.

---

## Part 0 — Facts you must not re-derive

### 0.1 Drafter tensor formats (`/mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf`, parsed)

GGUF `dims = [ne0=k, ne1=m]`. 81 tensors, 362,900,672 B.

| tensor | k | m | type | fmt | `k%256` | IQ4_NL? | mmv7-eligible after the fix |
|---|---:|---:|---|---:|---:|:--:|:--:|
| `fc.weight` (all) | 9216 | 2304 | Q8_0 | 2 | 0 | no | already (v20: 4004) |
| `blk.N.attn_q` N=0 | 2304 | 4096 | Q8_0 | 2 | 0 | no | already (4008) |
| `blk.N.attn_q` N=1..4 | 2304 | 4096 | IQ4_NL | 10 | 0 | yes | **new** |
| `blk.N.attn_k` / `attn_v` N=0 | 2304 | 1024 | Q8_0 | 2 | 0 | no | already (0) |
| `blk.N.attn_k` / `attn_v` N=1..4 | 2304 | 1024 | IQ4_NL | 10 | 0 | yes | **new** |
| `blk.N.attn_output` (all) | 4096 | 2304 | IQ4_NL | 10 | 0 | yes | **new** |
| `blk.N.ffn_gate` / `ffn_up` (all) | 2304 | 6912 | IQ4_NL | 10 | 0 | yes | **new** |
| `blk.N.ffn_down` N=0..3 | 6912 | 2304 | IQ4_NL | 10 | 0 | yes | **new** |
| `blk.4.ffn_down` | 6912 | 2304 | Q8_0 | 2 | 0 | no | already (4004) |
| `blk.N.attn_conv` / `ffn_conv` (all) | 2304 | 576 | Q8_0 | 2 | 0 | no | already (0) |
| `selector.hidden` | 2304 | 256 | Q8_0 | 2 | 0 | no | already (0) |
| `output.weight` (target, Q5_K) | 2304 | 201024 | Q5_K | 4 | 0 | no | already (nb8: 4004) |
| `selector.predecessor` / `successor` | 256 | 201024 | Q8_0 | 2 | — | no | never (read row-wise by `dflash2_select`) |
| norms / `*_conv_base` | — | — | F32 | 0 | — | no | not GEMVs |

There is **no router** in DFlash-2 (dense FFN, no MoE); "norm-router" = `selector.hidden` (`2304 × 256`).
`dflash2_topk()` is 32 by default; `selector.top_k` is 16 (unused for the dispatch).

### 0.2 What `dspark.rs` dispatches today (answer: not mmv7 for fmt 10)

`record_dflash2` (`dspark.rs:866-950`) and `inject` (`dspark.rs:625-668`) call only `k8.mmv(...)` /
`k.mmv(...)`; there is no kernel choice in `dspark.rs`. `K::mmv` → `mmv_l` (`engine.rs:1587-1629`), which:
`n = DBLOCK = 8`, `multi = false`, `pf() = n >= gemm_min() = 16` → false, `pf_fam("dense")` off → **tuned
mat-vec path**, `chunk = 16` → one dispatch, `nb = next_power_of_two(8) = 8`, then `mmv_pipe`
(`engine.rs:1554-1585`).

So the draft's kernel is whatever the tuner chose for key `v20-f<fmt>-k<k>-m<m>-rb<rb>-dense-nb8`. From the
cache (`tune-03-00.0.json`), v20 at `nb8`:

```
f10-k2304-m1024-rb1296-dense-nb8 =  4   (mmv3 R4)
f10-k2304-m4096-rb1296-dense-nb8 =  4   (mmv3 R4)
f10-k4096-m2304-rb2304-dense-nb8 =  4   (mmv3 R4)
f10-k2304-m6912-rb1296-dense-nb8 =  0   (plain mmv)
f10-k6912-m2304-rb3888-dense-nb8 =  0   (plain mmv)
f10-k2304-m1024-rb1296-dense-nb1 = 104   (mmv4 R4, single row)
```
No `3000+` (mmv6) key exists at any draft shape, and no `4000+` (mmv7) for fmt 10.

Cause: `gpu::mmv7_fmt` (`gpu.rs:673-676`) is `matches!(fmt, 0..=5)`, and `tune_one`'s mmv7 candidate gate is
`nb > 1 && !moe && gpu::mmv7_fmt(t.fmt) && t.k() % 256 == 0` (`tune.rs:223-229`). At `nb = 8`, dense, non-MoE,
the *only* candidates are therefore `{0, mmv3 R4/R8/R16}` (`tune.rs:186-192`) — mmv4/mmv6 need `nb == 1`
(`tune.rs:230`). That is exactly why the fmt-10 draft GEMVs sit on kernels that were never proven at the
roofline. `mmv7.comp` already learned FMT 10 in the working tree (see 1.2); the host gate is the only thing
still closed.

### 0.3 Verified state of the working-tree shaders

* `dflash2_conv.comp`: MODE 3 = side-1 conv with the residual add folded in (`side = MODE==3 ? 1 : MODE`,
  `acc += F32(y)` last). Reported 0-mismatch bit-identical against MODE1+`ew(1)`.
  Bit-identity argument (holds by construction): MODE 1 writes `conv = base*x + d0*x + (base1+d1)*x[r-1]`, then
  `ew(1)` computes `cur + conv`; MODE 3 computes the same `conv` and then `conv + cur`. IEEE-754 addition is
  commutative (same rounding, no extra operation), so the two are bit-equal.
* `dflash2_select.comp`: 16th `sel_ctl` word (index 10) holds an adaptive-W threshold; when `> 0` the leader
  replays `dspark::adaptive_w` over the seven `SH_CONF[e]` and stores `uint(W)` at `out_q[231]`. The walk is
  arithmetically identical to `dspark::adaptive_w` incl. the `w_max == 0 -> 0` case (checked case by case).
  `out_q` is `7*32+8 = 232` floats, so word 231 is in-bounds and rides the existing
  `rec.copy(out_q -> out_q_rb, (7*32+8)*4)` (`dspark.rs:948`) — **no extra copy needed**.
  **It is dead code today: nothing writes `sel_ctl[10]`** (see 1.6.1).
* `mmv7.comp`: FMT 10 branch is nibble-correct vs ggml `dequantize_row_iq4_nl`:
  `w[i] = d*T[qs[4i+0..3] & 0xf]` = weights `4i..4i+3`, `w[4+i] = d*T[qs[4i+0..3] >> 4]` = weights `16+4i..19+4i`;
  the consumer indexes `vec4(XC[o+2i], XC[o+2i+1])` = activations `4i..4i+3`, so the pairing is right.
  Codebook staged in `WT[0..15]` from `U32(tabs).v[T_IQ4NL + i]` before the chunk loop; the loop's first
  `barrier()` publishes it. `WT` is sized `FMT>=6 ? DQ16_GRID_+128 : 1` = 416 uints for FMT 10 (288 default)
  — enough for 16. FMT 11 (NVFP4) has **no** `group_w` branch (falls into the `dq16` `FMT>=6` arm) — never add it.

---

## Part 1 — DFlash-2 full wiring

Order matters: 1.1/1.2 are numerics-neutral for the committed stream but change draft ids (acceptance A/B);
1.4/1.5 are bit-exact; 1.6 is analysis only (no code).

### 1.1 `gpu.rs` — open mmv7 to IQ4_NL

`engine/src/gpu.rs:673-676`:

```rust
/// Formats mmv7 (batched decode) decodes
pub fn mmv7_fmt(fmt: u32) -> bool {
    matches!(fmt, 0..=5)
}
```
→
```rust
/// Formats mmv7 (batched decode) decodes: F32 / BF16 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_NL (fmt 10, decode
/// wave 8: the 18-byte block + a 16-entry codebook staged in WT[0..15]; nibble order matches
/// dequantize_row_iq4_nl). NVFP4 (11) and the IQ2/IQ3 set stay out - no group_w branch / untested.
pub fn mmv7_fmt(fmt: u32) -> bool {
    matches!(fmt, 0..=5) || fmt == 10
}
```
Keep it a pure format predicate; the `k % 256 == 0` gate stays in `tune.rs:223` (same convention as Q8_0).
Do **not** add 6..9 (they would take the `dq16` branch; untested at `nb=8`) and **not** 11 (silently wrong).

### 1.2 `tune.rs` — CANDIDATES_VERSION 21 (yes, bump it)

`engine/src/tune.rs:126-129`:
```rust
/// 20: decode wave 1 - mmv6 flags (XLDS / UNR) and WAVES = 16 in the candidate set; ...
const CANDIDATES_VERSION: u32 = 20;
```
→ append a line and bump to 21:
```rust
/// 21: mmv7 covers IQ4_NL (fmt 10) -> the 8-row DFlash-2 draft GEMVs and the verify-row
/// drafter inject GEMVs get batched-decode candidates for the first time (v20 had only mmv/mmv3 there).
const CANDIDATES_VERSION: u32 = 21;
```
Also update the mmv7 comment at `tune.rs:219-222` to name fmt 10.

Consequences you must plan for:
* The version is part of every key, so **all 91 v20 entries are invalidated and the model re-tunes at first
  use** (warmup). Back up `~/.cache/cherry-inkling2/tune-03-00.0.json` first and diff the v21 result per key:
  non-fmt-10 keys have an unchanged candidate set, so a choice flip there is tuner noise, not progress.
* `mmv7_fmt` is also read by `selftest.rs:805/1795/1913`; the matvec matrix will now run mmv7 for any fmt-10
  tensor in the *target* model (the UD-IQ3_XXS target has none — the drafter is not loaded in selftest), so
  the shader path is **not** covered by `--filter matvec`. The fmt-10 coverage is the standalone diff already
  run plus `--filter dflash2` + `spec-check`.

### 1.3 `dspark.rs` — dispatch: no change needed, labels optional

The dispatch is generic. Two real edits are worth making:

1. Profiling labels (otherwise every draft GEMV reports as `mmv7`/`mmv3`):
   `dspark.rs:895-897, 909, 915-916, 920, 938` — replace `k8.mmv(...)` with
   `k8.mmv_l(rec, t, x, y, false, "df2_q"|"df2_k"|"df2_v"|"df2_o"|"df2_gu"|"df2_down"|"df2_hsel")`.
   `mmv_l` is `pub` and already used with labels by the engine (`"o"`, `"router"`); this does not affect
   grouping or numerics.
2. Nothing else. `acc` is `false` everywhere in the draft, `n = 8` (< `gemm_min()`), so no gemm hijack.

**Do not** "force mmv6" for fmt 10 at `nb = 8`: mmv6 is a batch-1 kernel (`mmv6_rpw` rows per wave) — 8
dispatches of 1/8 the work each, plus 8 barriers (inside a group it would still be 8 launches). It only ever
appears at `nb == 1` (the `W=0` inject pass), where it already competes.

Expected effect: no proven number. The fmt-10 draft tensors are ~150 MB of the 346 MB mandatory read set; at
the measured 502 GB/s floor that is 0.30 ms, and `mmv`/`mmv3` at 8 rows are the only unproven kernels left in
that stream. A 1.3–1.6× improvement on those ~150 MB is 0.07–0.12 ms of draft GPU **[INFERENCE]** — the audit's
"1–3 ms" is not supported by the byte count. Gate: `AUX_PROF=1` per-kernel ns for `df2_*` before/after, then
acceptance ±1 pp over ≥128 steps (draft ids *will* change: mmv7 accumulates 8 groups per 256-chunk, a different
order from mmv3). `spec-check` must stay at 0 mismatches (it will: the target still verifies).

### 1.4 `dspark.rs` — `dflash2_conv` MODE 3 (−10 dispatches)

Exact edits in `record_dflash2`:

`dspark.rs:909-911`
```rust
            k8.mmv(rec, self.blk(il, "attn_output.weight"), self.q.addr, self.opre.addr, false)?;
            conv(rec, self.opre.addr, self.conv_out.addr, self.blk(il, "attn_conv_base.weight"), 1);
            k8.ew(rec, 1, self.cur.addr, self.conv_out.addr, self.cur.addr, D, 1.0)?;
```
→
```rust
            k8.mmv(rec, self.blk(il, "attn_output.weight"), self.q.addr, self.opre.addr, false)?;
            // MODE 3: side-1 conv + residual add into cur in one dispatch (was conv mode 1 + ew mode 1)
            conv(rec, self.opre.addr, self.cur.addr, self.blk(il, "attn_conv_base.weight"), 3);
```
`dspark.rs:920-922` likewise:
```rust
            k8.mmv(rec, self.blk(il, "ffn_down.weight"), self.act.addr, self.xn.addr, false)?;
            conv(rec, self.xn.addr, self.cur.addr, self.blk(il, "ffn_conv_base.weight"), 3);
```
Preconditions, all satisfied: `x != y` in both branches (`opre|xn` vs `cur`); the conv is per-`(r,c)` with one
thread per element, so the in-place `y` read is that thread's own element; `MODE 3` forces `side = 1`, i.e. the
same base/delta half as mode 1.

Follow-up (dead weight, same commit): `conv_out` (`dspark.rs:136`, alloc at `485`/`489`, tuple at `531`) becomes
unused in `record_dflash2` — delete the field, the `let co = f32(scratch, g, DBLOCK * D)?` and its tuple slot.
`ew(mode 1)` then has no DFlash-2 caller (keep `ew` itself: other paths use it).

### 1.5 `dspark.rs` — RAW-free groups in `record_dflash2` (−22 barriers, optional −23)

Mechanics (from `gpu.rs:777-790, 828-890`): `group_begin_t(tag)` only sets `grouped = true` — it emits
nothing and does **not** clear `pending`, so the *first* command in a group still emits the barrier owed by the
previous command; every later command in the group is ordered only by the end-of-group barrier set by
`group_end` (which sets `pending`, emitted before the next command). Therefore a group of `m` commands removes
`m-1` barriers, and every pair of commands *inside* a group must be free of RAW, WAR **and** WAW (no execution
order is guaranteed). `rec.copy` follows the same rule; a copy must not read what a same-group dispatch writes.
`dispatch_indirect` must never be grouped when its args are consumed by a later command (INDIRECT_COMMAND_READ);
here the only indirect is the attention dispatch, which we leave alone.

Per-layer command order with reads → writes (after 1.4), layer body `dspark.rs:891-923`:

| # | command | reads | writes |
|---:|---|---|---|
| 1 | `rmsnorm` (892) | `cur` | `xn` |
| 2 | mmv `attn_conv` (893) | `xn`, W | `conv_delta` |
| 3 | conv mode 0 (894) | `xn`, `conv_delta`, base | `xn2` |
| 4 | mmv `attn_q` (895) | `xn2`, W | `q` |
| 5 | mmv `attn_k` (896) | `xn2`, W | `k` |
| 6 | mmv `attn_v` (897) | `xn2`, W | `v` |
| 7 | `dspark_nr` q (898-900) | `q`, norm w, ctl | `q` (in place) |
| 8 | `dspark_nr` k (901-903) | `k`, norm w, ctl | `k` (in place) |
| 9 | `dspark_attn` indirect (904-906) | `q`,`k`,`v`, kv rings, dtick args | `part` |
| 10 | `dspark_merge` (907-908) | `part` | `q` |
| 11 | mmv `attn_output` (909) | `q`, W | `opre` |
| 12 | conv mode 3 (910) | `opre`, `cur`, `conv_delta`, base | `cur` |
| 13 | `rmsnorm` (912) | `cur` | `xn` |
| 14 | mmv `ffn_conv` (913) | `xn`, W | `conv_delta` (reused) |
| 15 | conv mode 0 (914) | `xn`, `conv_delta`, base | `xn2` (reused) |
| 16 | mmv `ffn_gate` (915) | `xn2`, W | `gu` |
| 17 | mmv `ffn_up` (916) | `xn2`, W | `gup` |
| 18 | `dspark_act` (917-919) | `gu`,`gup` | `act` |
| 19 | mmv `ffn_down` (920) | `act`, W | `xn` |
| 20 | conv mode 3 (921) | `xn`, `cur`, `conv_delta`, base | `cur` |

Groups (insert exactly here; tag names matter for `AUX_NO_GROUP=...`):

```
A "df2_qkv"  : commands 4,5,6   — all read xn2, write q/k/v (disjoint). RAW/WAR/WAW: none.
               group_begin_t("df2_qkv") before 895, group_end(g) after 897.
B "df2_nr"   : commands 7,8     — in-place q and in-place k: disjoint buffers; both read ctl (read-only).
               group_begin_t("df2_nr") before 898, group_end(g) after 903.
               (9 is indirect and reads q,k,v: it must stay outside, after the group_end.)
C "df2_gu"   : commands 16,17   — both read xn2, write gu/gup. 18 reads both: outside, after group_end.
D "df2_copy" : the three copies at 946-948 — disjoint (src,dst) pairs; sources (dids_dev, cand_dev, out_q) are
               written by the selector at 945, i.e. before the group's first command (its barrier covers it).
               group_begin_t("df2_copy") before 946, group_end(g) after 948.
```
Barriers removed: A 2×5 + B 1×5 + C 1×5 + D 2 = **22** (matches the audit; 121 → 99).

Optional +1 (separate, measure alone): commands 927 (`output.weight` → `logits_dev`) and 938
(`selector.hidden` → `hsel`) are both readers of `hcorr` with disjoint outputs → `"df2_head"` around
`dspark.rs:927` and `938`. That removes 1 more barrier but reorders the huge head dispatch next to the small
selector one inside one group; keep it behind its own A/B, not in the first landing.

Hazard proof, exhaustively: every group's members (i) write pairwise-disjoint buffers, (ii) read only buffers
not written by any member, (iii) include no copy whose source a member writes, (iv) include no indirect
dispatch. The only cross-iteration state (`cur`) is written last (command 20) and read first (command 1) with a
barrier between (command 1 is outside any group, so it emits the owed barrier). `conv_delta` is written by 2 and
read by 3, and written by 14 after 3 and read by 15 — each pair straddles a group boundary (3 and 15 are outside
groups), so the WAW on `conv_delta` between 2 and 14 is separated by the barrier before 14.

Verification: `AUX_NO_GROUPS=1` run vs default must be bit-identical on the whole draft (`dids`, `cand_dev`,
`out_q` readback) and on the committed stream (`spec-check` 0 mismatches). `AUX_NO_GROUP=df2_qkv,df2_nr,df2_gu,df2_copy`
gives the per-group A/B without losing the others.

### 1.6 Device-computed W and the single-fence round — the honest answer

**Short answer: the verify batch needs `n = W+1` fixed at record time. `out_q[231]` cannot remove the fence as
the engine is built; today it is telemetry.**

1. **The device W is not even computed today.** `Draft::set_sampling` (`dspark.rs:549-557`) writes only
   `sel[0]` (temperature), `sel[1]` (greedy) and `sel[2..8]` (draws); `write_draft_ctl` (`engine.rs:5257-5267`)
   adds `sel[9]` (anchor). Nothing writes `sel[10]`, so `threshold bits == 0` → the new selector block is
   inert. To make it fire: in `set_sampling`, `s[SEL_ADAPTIVE] = match adaptive_mode() { Threshold(th) => th.to_bits(), _ => 0 }`
   (`SEL_ADAPTIVE = 10` next to the other `SEL_*` constants). Only `Threshold` is representable: `Util` needs the
   whole 8-entry ms curve and `SEL_WORDS` has exactly five free words (11..15). And see (5): even wired, no
   consumer exists.
2. **The one-fence path exists only for greedy stock DSpark.** `handoff_on` (`engine.rs:4945-4950`) requires
   `greedy` **and** `CHERRY_SPEC_HANDOFF=1` **and** rejects DFlash-2 outright when
   `adaptive_mode() != Off` (line 4948). The live DFlash-2 recipe is `CHERRY_ADAPTIVE_W=0.45` with `T=1.0`
   sampling, i.e. `greedy == false`; sampled acceptance (`serve.rs:908-928`: `spec_accept` over
   `dist_cands` + the selector's q vectors, two uniforms per slot) has no device H2 — `dspark_handoff.comp`
   H2 is the *greedy* walk (`h2()` compares `cands[j][0] == dids[j][0]`). So DFlash-2 takes `serve.rs:889`
   (`spec_draft_round`: submit + `gpu::wait` at `engine.rs:5308-5309` + `dids` read) then `serve.rs:897-899`
   (`run_cands_spec`: second submit + wait) — two fences.
3. **`n` is baked into the verify CB.** `spec_round_begin` records
   `segment_cb(0, w + 1, w + 1, pl.multi, true, 2, ...)` (`engine.rs:5146-5147`), and `segment_cb` caches in
   `dcache` under a key that contains `nb` and `ob` (`engine.rs:3643`). Grids are literal in the CB. The verify
   tick (row count, `nch`, and the attention indirect args at words 8..14) is host-written at
   `engine.rs:2429-2449` **before** the submit. A CB recorded for one `w` cannot be replayed for another.
4. **A fixed max-width CB is *correct* but not *cheaper*.** All row-dependent kernels read their count at
   runtime from the tick (`common.glsl:40-41`; `mmv/mmv3/mmv4/mmv6/mmv7` all derive `n` from `p.nmul`/`tick_n`,
   `situ`, `mix*`, `conv`, `attn2/3`, `topk` all guard on `tick_n`), so rows `>= W+1` are skipped and the
   committed prefix stays bit-identical. But the *dispatch counts* are baked and dominate: `mmv_moe`
   (`engine.rs:1925-1951`) dispatches `pairs = n * top_k` workgroup-z slices and passes `nmul = top_k`, so a
   CB recorded at `w_max` still streams `8 * top_k` expert slices (extra ids are stale-but-in-bounds) even when
   `tick_n` says 4. That is the exact cost adaptive W exists to avoid, and it is measurable: `bench_q8_T1_k32`
   (fixed W=7) vs `bench_q8_th045_k32` (adaptive) on the same box/drafter, 256-token jobs:
   85.2 / 121.5 / 126.7 / 91.1 t/s vs **98.7 / 124.2 / 129.3 / 89.4 t/s**, with *fewer* drafts issued
   (198 vs 224) and more accepted (133 vs 164). So "always verify 8 rows + accept on device" would give back
   most of a real 10–15 % win at short context.
5. **What it would actually take** (all four, none of it wiring): (a) device-written verify tick/row count
   (a 1-workgroup fixup kernel reading `out_q[231]`, writing `mb.tick[0..15]`); (b) device-written dispatch
   args for every count-bearing dispatch (`mmv_moe` pairs, `topk` rows, `situ`, `mix`, `conv`, `attn`), i.e.
   `dispatch_indirect` + an args builder, plus the INDIRECT_COMMAND_READ barrier that implies; (c) a sampled
   H2 on device (`spec_accept` with q vectors + 2 uniforms/slot, bit-equal to `bespoke_serve::sampler`); (d)
   host state after the fence anyway (`spec_after_round` at `serve.rs:973`: `dlen`, `frow`, `keep`, `rewind`,
   seal tile, `spec_rows_cap`). Until (a)–(c) exist, one fence is not on the table.

**Recommendation:** wire 1.1/1.2 + 1.4 + 1.5, leave the round at two fences. If you keep the selector's W write,
change its comment (`dflash2_select.comp:7-10`) from "the host needs no second fence to pick the next draft
width" to "exposes W to the host in the same readback that already carries the confidences; the verify CB is
still recorded per W" — the current wording overclaims.

---

## Part 2 — the 24 FFN 1-control calls (`ctrl_down_ks8` + `ctrl_post_w4`)

### 2.1 Why they still use mmv + ctrl_post

`visit` calls `controls` twice per loop-message visit: once with the 3 attention controls
(`engine.rs:2556`, `cs.len() == 3`) and once with the single FFN control
(`engine.rs:3058`: `&[(3, b.mx.addr, msg(3), Some((b.xn.addr, fnw)))]`). The model has 24 blocks, `loop.start=6`,
`loop.end=18`, `loop.count=3` → 48 visits, of which the 24 with `v.pass > 1` (`messages`, `engine.rs:2503`)
reach both call sites. So there are exactly **24 single-control FFN calls per target pass**, and no others.

`control_stages` (`engine.rs:3264-3376`) gates the new pair on

```rust
3273  let batch3 = batch_norm() && grouped && cs.len() == 3;
3277  let ks8 = batch3 && ctrl_ks8_on() && (1..=16).contains(&k.n) && ...
3284      && ["q","k","v"].iter().all(...)     // hardcoded to the 3 attention controls
3288      && ["q","k","v"].iter().all(...)
```

`controls` (`engine.rs:3253-3260`) only takes the grouped branch for `cs.len() > 1 && k.n <= 64`; a single
control always goes to the `for c in cs { control_stages(..., from_ref(c), false) }` loop with
`grouped = false` → `set(i) = ctl[0]` and `batch3 = false` → `ks8 = false` → `mmv_l(..., "ctrl_down")`
(`3395`) + `ctrl_post` (`3402-3417`). That single predicate is the whole reason.

### 2.2 Do the shaders handle `nc = 1` cleanly? Yes — verified line by line

* `ctrl_down_ks8.comp:24-30`: the item is `gl_WorkGroupID.z`; `w/x/y` are picked as
  `item == 0 ? p.w0 : item == 1 ? p.w1 : p.w2`. With `grid.z = 1` only item 0 exists, so slots 1/2 are never
  dereferenced — pass slot 0's addresses again (defensive, no nulls). Everything else is batch-row generic:
  `nb = min(NB, tick_n - b0)` (`:35-36`), slice ranges `[s*units/8, (s+1)*units/8)` (`:39-43`), partials at
  `y + ((b*S + s)*ldy + row)` with `ldy = rows = 64` (`:55-58`) → the same `[n][8][64]` layout `ctrl_post_w4`
  reads (`:3, 37-44`). Geometry is exactly the FFN control's: `blk.6..17.loop_ffn_ctrl_down.weight = [4608, 64]`
  F32 (k=2D, m=64, `row_bytes = k*4`), `loop_ffn_ctrl_{gain,forget}.weight = [64, 2304]` F32 — identical to
  q/k/v (all `[4608,64]` / `[64,2304]`), so the existing three predicate clauses pass unchanged for `j = "ffn"`.
* `ctrl_post_w4.comp`: `if (r >= tick_n) return` is uniform per workgroup (`r = gl_WorkGroupID.y`) and comes
  before any `barrier()` (`:28-40`); item select `:29-35`; the 8 slices are summed in fixed ascending order by
  lanes 0..15 before the barrier, so `n = 1` and `n = 4` give identical cgate; the gate reduction is
  `subgroupShuffleXor` over 4-lane groups (`:57-62`) → wave-size safe (`local_size_x = 64`, 4-lane groups are
  intra-subgroup for 32 and 64). `D = 2304 = 144 * 16` → `grid.x = D/16 = 144` exactly.
* Scratch: `Ctl::cgate` is `max(n*64, 16*64*8)` floats (`engine.rs:750`) → 32 KiB minimum, ≥ `1*64*8*4` B. The
  existing `ensure!` (`3293-3297`) can stay, iterated over `0..nc`.
* **Not bit-identical to the mmv path** (this is the important caveat): the ks8 dot splits K over 8 slices and
  sums in fixed slice order; the measured differential is `relL2 1.21e-7` (gate) / `3.42e-7` (out), `maxabs`
  2.0e-6 / 2.6e-6, and `n=1` vs `n=4` IS bit-identical (`/tmp/ctrl_opt_final.log`). So the FFN gate value
  changes at the 1e-7 level → the committed stream changes → the gate is a full KL/acceptance + `spec-check`
  re-baseline, **not** a bit-diff against today's goldens. (The engine already mixes this: the 24 attention
  trios run ks8 while the 24 FFN calls run mmv.)

### 2.3 Exact edits (`engine.rs::control_stages`)

1. Replace the gate (`3273-3292`):
```rust
        let nc = cs.len();
        // control sets arrive as the 3 attention controls (grouped, messages passes) or the single FFN
        // control; both are ks8-eligible when every item has the shaders' F32 [64 x 2D] / [D x 64] geometry.
        let batch3 = batch_norm() && grouped && nc == 3;
        let ks8_shape = |j: usize| {
            let t = lw.get(&format!("loop_{}_ctrl_down.weight", name(j)));
            let gn = lw.get(&format!("loop_{}_ctrl_gain.weight", name(j)));
            let fr = lw.get(&format!("loop_{}_ctrl_forget.weight", name(j)));
            t.fmt == 0 && t.row_bytes == t.k() * 4 && t.rows() == 64 && t.k() == 2 * D
                && gn.fmt == 0 && fr.fmt == 0 && gn.k() == 64 && fr.k() == 64
                && gn.rows() == D && fr.rows() == D
                && gn.row_bytes == 64 * 4 && fr.row_bytes == 64 * 4
        };
        let ks8 = ctrl_ks8_on()
            && (nc == 1 || batch3)
            && (1..=16).contains(&k.n)
            && !k.pf()
            && !self.emu
            && !self.prof
            && std::env::var("CHERRY_NO_CTRL_POST").is_err()
            && cs.iter().all(|c| ks8_shape(c.0));
```
   (`t.k() == 2 * D` is new and cheap; `name(3) == "ffn"` already resolves the right tensors. Keep `!self.prof`:
   with `AUX_PROF` the ks8 path is off by design, so the A/B must use wall time, not per-kernel stamps.)
2. The `ensure!` loop (`3293-3297`): `for i in 0..nc`.
3. Deduplicate/duplicate the push builders (`3332-3367`) into slot arrays. Minimal, exact form:
```rust
            let slots: Vec<usize> = (0..3).map(|i| if i < nc { i } else { 0 }).collect();
            let w = |s: usize| lw.get(&format!("loop_{}_ctrl_down.weight", name(cs[s].0)));
            let pd = g.pipe("ctrl_down_ks8", &[nb])?;
            let push = Push::new()
                .p(w(slots[0]).addr).p(w(slots[1]).addr).p(w(slots[2]).addr)
                .p(set(slots[0]).cg.addr).p(set(slots[1]).cg.addr).p(set(slots[2]).cg.addr)
                .p(set(slots[0]).cgate.addr).p(set(slots[1]).cgate.addr).p(set(slots[2]).cgate.addr)
                .p(k.tick).p(b.tabs.addr)
                .u(w(0).row_bytes as u32).u(w(0).k() as u32).u(w(0).rows() as u32).u(k.n as u32)
                .u(w(0).k() as u32).u(w(0).rows() as u32).u(0).u(0).f(1.0).u(1);
            rec.group_begin_t("ctrl_down_ks8");
            rec.dispatch(g, &pd, &push, (w(0).rows() as u32, 8, nc as u32));
            rec.group_end(g);
```
   and the same slot remap for the `ctrl_post_w4` push (gain/forget/cgate/cur/msg/dst), with
   `rec.dispatch(g, &pp, &push, (D.div_ceil(16) as u32, k.n as u32, nc as u32))`.
   **Trap:** the current post push indexes `cs[0..3]` literally (`3357-3361`); with `nc == 1` that panics —
   every `cs[i]` there must become `cs[slots[i]]` (slot 0 repeated), and `gw/fw` must take `cs[slots[i]].0`.
   Note `set(i)` already returns `ctl[0]` for every `i` when `grouped == false`, so for `nc == 1` all six
   pointers collapse to `ctl[0]` and only slot 0 is read.
4. Leave the pre-norm stage (`3298-3331`) untouched: `batch3 == false` for `nc == 1`, so it keeps the per-control
   `ctrl` dispatch (grid `(n, 2, 1)`) writing `ctl[0].cg` = `[n][2D]`, which is exactly what
   `ctrl_down_ks8` indexes with `ldx = k = 2D`.
5. Do not group the ks8 down with `ctrl_post_w4`: strict RAW on `cgate`. Keep each in its own one-command group
   (as today) or drop both `group_begin`/`group_end` pairs (a 1-command group is a no-op except for the tag).

Dispatch count per single-control call is unchanged (norm + down + post + rmsnorm = 4, as today). The win is
kernel shape only.

### 2.4 Expected gain at `n = 1` (and at verify `n`), with the measured basis

Measured on this box (`/tmp/ctrl_opt_final.log`, `ctrl_clean_1.log`, RX 6900 XT 03:00.0, timestampPeriod 10 ns),
per **3-control** visit, 3.54 MB down + 3.54 MB post:

| n | baseline mmv + ctrl_post | ks8 + w4 | Δ |
|---|---:|---:|---:|
| 1 | 29.7 µs (clean: 35.0) | 24.5 µs (clean: 25.3) | −5.2 … −9.7 µs |
| 4 | 77.4 µs (clean: 82.0) | 52.3 µs (clean: 53.0) | −25 … −29 µs |

A single-control call moves 1/3 of those bytes, but `ctrl_post`'s workgroup count is already per item
(`D/16 × n × z`), so the saving does **not** divide by 3 for the post stage. Bound and midpoint:

* `n = 1`: down 15.2 → 9.7 µs per trio (÷3 ≈ 5.1 → 3.2); post 20.2 → 15.6 per trio, but a 1-item dispatch is
  latency-bound at ~10–13 µs vs ~15–17 µs for 3 items. Plausible Δ per call: **2–4 µs**; 24 calls →
  **0.05–0.10 ms/step** **[INFERENCE]** (~0.3–0.6 % of a 16–17 ms step).
* `n = 4` (the dominant spec-verify case): Δ per call **6–9 µs**; 24 calls → **0.15–0.22 ms/round** **[INFERENCE]**.
* Upper bound if you (wrongly) scale the trio delta by 1/3: 0.08 ms (n=1) / 0.22 ms (n=4) — same order.

Settle it with: baseline = `CHERRY_NO_CTRL_KS8=1` (keeps the 3-control trio on the old path too, so measure both
`nc = 3` and `nc = 1` diffs separately) vs default, `CHERRY_SERVE_TIME=1`, `AUX_PROF` **cannot** be used
(`!self.prof` in the gate).

Verdict to carry into the decision: ~0.1–0.2 ms per round for a numerics-changing edit on the hot path. Worth
landing only inside a wave that is already re-baselining acceptance; standalone it is below the measurement
noise of a 16 ms step.

---

## Landing order and gates (repo untouched until the build finishes)

1. `gpu.rs` 1.1 + `tune.rs` 1.2 (candidate set only; no dispatch change until the retune). Back up the tune
   JSON. Build; `selftest --filter matvec` must stay green; then `AUX_PROF=1 … spec-check --draft
   /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf --draft-max 7 --prompt 300 --gen 128`.
   Accept only on a measured `df2_*` ns drop with acceptance within ±1 pp.
2. `dspark.rs` 1.4 (MODE 3). Bit-exact: `dids` / `cand_dev` / `out_q` readback identical with
   `CHERRY_NO_DF2_CONV3=1`-style A/B (or by reverting the two lines), then `spec-check` 0 mismatches.
3. `dspark.rs` 1.5 (groups). Bit-exact: `AUX_NO_GROUPS=1` vs default, plus `AUX_NO_GROUP=<tag>` per group; then
   `spec-check` 0 mismatches and `AUX_PROF` ns to confirm the ~22 barrier saving shows up.
4. `engine.rs` 2.3 (optional, numerics-changing): full A/B (`CHERRY_NO_CTRL_KS8=1` vs default), KL/acceptance,
   `spec-check` re-baselined; only keep if the wall win clears noise.
5. Leave 1.6 alone except for the comment fix (and, if wanted, `sel[10]` as a read-only telemetry word — it must
   not be presented as a fence removal).
