# MoE dedup: MAXR=8, IQ4_NL down, and `CHERRY_MOE_DEDUP_GU` A/B — spec

Zero-GPU, read-only audit. No repo file edited, no GPU command, no service touched.
Sources read: `engine/src/engine.rs`, `engine/src/selftest.rs`, `engine/src/gpu.rs`,
`engine/shaders/mmv6_moe_dedup.comp`, `mmv6_moe_dedup_body.glsl`,
`mmv6_moe_dedup_epilogue.glsl`, `router_dedup.comp`, `dq.glsl`, `engine/LOG.md` (L-031..L-033),
kernel-kb records of 2026-11-29, `/tmp/mmv6_dedup_opt_report.md`, and the GGUF header of
`/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`.

---

## 0. Verdicts

| item | answer |
|---|---|
| Shader supports `MAXR=8`? | Yes. `MAXR` (`constant_id 7`), `acc[8]`/`xrow[8]`, PAIR_N 1..8 bodies, `MAXR >= N` branch guards. No shader edit. |
| `router_dedup.comp` supports `MAXR=8`? | Yes, already. `maxr` is a push constant; the 3-word item stride is independent of maxr; comment says "one pipeline serves MAXR 2/4/8". |
| Engine changes for `MAXR=8` when `n > 4`? | 5 functional sites in `engine.rs` (selector, assert, router push, both dedup specs) + 3 test-model sites in `selftest.rs`; single source of truth for `maxr` is mandatory (router push and both dedup specs must agree). |
| Why IQ4_NL down falls back? | One-line gate: `engine.rs:3347` requires `fmt == 11`. The shader fully supports `FMT=10`. Model has exactly blocks 20–23 = IQ4_NL down (`GGML type 20`). |
| Is `CHERRY_MOE_DEDUP_GU=1` wired? | Yes: `engine.rs:3282`, gated on gate_up `fmt == 9` (IQ3_XXS), using PAIR_N + `WAVES=8` + direct grid `(gx,64,1)`. But IQ2_XXS/IQ2_XS/IQ2_S gate_up layers (11 of 24) are not covered by that gate. |
| Safe to A/B now with `spec-check --widths 0,3,7`? | Yes for correctness: W=0 is the un-deduped baseline and W=3/W=7 exercise n=4/n=8 dedup end-to-end. Caveat: GU arm only fires on IQ3_XXS layers (13/24); IQ2 layers are unchanged. |

---

## 1. `MAXR=8` for `n > 4`

### 1.1 Shader side: already complete

`engine/shaders/mmv6_moe_dedup.comp`:

- line 47: `layout(constant_id = 7) const uint MAXR = 4u;  // max pairs per item: 2, 4 or 8`
- lines 70–74 (`float acc[8]; uint xrow[8];` comment: "Sized for the largest pair-count
  specialization"), lines 126–165 (`group_dot_shared_1..8`) and 169–207 (`epilogue_shared_1..8`):
  all eight pair counts are instantiated.
- line 212: `else if (pair_count == N && MAXR >= N)` — instances above MAXR are dropped at compile time.
- lines 252–256: `for (uint q = 0u; q < MAXR; ++q) { ... xrow[q] = pi / xd; acc[q] = 0.0; }`.

Reported compile facts for MAXR=8 (from `/tmp/mmv6_dedup_opt_report.md`, RADV shaderstats):
down 64 VGPRs / 0 spills, code 32864 B; gate_up 120 VGPRs / 0 spills, code 48124 B; LDS 2048 B.
MAXR=4 is 11788 B / 15796 B. So MAXR=8 doubles code size but stays spill-free.

### 1.2 `router_dedup.comp`: already supports maxr 8

- line 30: `maxr is a push constant so one pipeline serves MAXR 2/4/8.`
- line 31: `Requires ... 1 <= maxr, pairs <= 64.`
- lines 103–104: item count `(c + p.maxr - 1u) / p.maxr`.
- lines 149–157: split loop `for (uint s = 0u; s < ec; s += p.maxr)` writing
  `items[4+3*it] = e; items[5+3*it] = o+s; items[6+3*it] = min(p.maxr, ec-s);`.
  The 3-word stride and the 1-word `list` packing are **independent of maxr**; only the split
  granularity and `items[0]` count change.
- Host buffers already sized for the worst case (see 1.4).

No router shader edit is needed. The only requirement is that the `maxr` push constant and the
consuming pipeline's `MAXR` constant are the same value for a given dispatch pair.

### 1.3 Why `n > 4` is the exact threshold

`router_dedup` groups routed pairs by expert. A row selects each expert at most once, so for an
`n`-row verify batch any expert appears at most `n` times. Therefore:

- `n <= 4`: `maxr = 4` already means one item per expert, zero splits.
- `n = 5..8`: `maxr = 8` covers the worst case (`cnt[e] <= n <= 8`) with one item per expert.
- `n = 8` has 64 pairs; with maxr=8, `items <= unique experts <= 64`, exactly the fixed grid.y.

So `maxr = 8` iff `n > 4` is not a heuristic — it is the smallest `maxr` that eliminates every
`min(maxr, ec-s)` split for every legal n.

### 1.4 Exact edits

`engine/src/engine.rs` — constant + selector (replace lines 121–126, keep `DEDUP_WAVES_*`/`UNR`):

```rust
/// MAXR pairs per worklist item. n <= 4 => one item per expert at 4 (no split); n > 4 => 8 is the
/// smallest value covering cnt[e] <= n, so one item per expert and no split at any legal n <= 8.
pub(crate) const DEDUP_MAXR: u32 = 4;
pub(crate) const DEDUP_MAXR_WIDE: u32 = 8;
#[inline]
pub(crate) fn dedup_maxr(n: usize) -> u32 {
    if n > 4 { DEDUP_MAXR_WIDE } else { DEDUP_MAXR }
}
```

Host-contract assert, line 3171 (before):
```rust
assert!(hp.n_exp == 128 && hp.top_k <= 16 && k.n * hp.top_k <= 64 && DEDUP_MAXR == 4, "router_dedup host contract");
```
after:
```rust
let maxr = dedup_maxr(k.n);
assert!(hp.n_exp == 128 && hp.top_k <= 16 && k.n * hp.top_k <= 64 && (maxr == 4 || maxr == 8), "router_dedup host contract");
```

Router push, line 3239: `.u(DEDUP_MAXR);` -> `.u(maxr);` (same `maxr` computed at 3171).

Down dispatch spec, line 2068:
```rust
let spec = [t.fmt, (t.k() / 32) as u32, 1, DEDUP_WAVES_DN, 64 * DEDUP_WAVES_DN, rpw as u32, 0, DEDUP_MAXR, DEDUP_UNR];
```
-> `..., 0, dedup_maxr(self.n), DEDUP_UNR];`

Gate-up dispatch spec, line 2111:
```rust
let spec = [t.fmt, (t.k() / 32) as u32, 1, DEDUP_WAVES_GU, 64 * DEDUP_WAVES_GU, rpw as u32, 1, DEDUP_MAXR, DEDUP_UNR];
```
-> `..., 1, dedup_maxr(self.n), DEDUP_UNR];`

`self.n` **is** `k.n`: `mmv6_dedup_down` / `mmv6_dedup_gate_up` are methods on `K<'a>`
(`engine.rs:1513`, `pub n: usize`), the same value the `visit()` router site uses at line 3171.
Both functions already use `self.n * self.hp.top_k` for the push's `n` field, so the selector
cannot diverge from the worklist produced earlier in the same visit. If you prefer explicitness,
pass `maxr: u32` into both functions from the `visit()` site; do not let them and the router push
compute it independently.

`engine/src/selftest.rs` — test must model the same split rule:
- line 628: `.u(gx_gu).u(gx_dn).u(crate::engine::DEDUP_MAXR);` -> compute
  `let maxr = crate::engine::dedup_maxr(n);` inside the `for n in [4usize, 8]` loop (before the push)
  and use `.u(maxr)`.
- line 644: same, use `maxr` in the `dspec` slot 7.
- lines 660/676/678: host model hardcodes `min(4)`:
  `want.extend([e, off + s, take.min(4)]); ... s += take.min(4);`
  -> `take.min(maxr)` in both places. Comment at line 660 ("items of <= 4 pairs") must say
  `<= maxr` (n=4 -> 4, n=8 -> 8).
- The expected item counts printed/checked then follow automatically; no other selftest logic
  depends on MAXR.

Nothing in `gpu.rs` or the shaders changes. `mmv6_rpw`, grid geometry, `DEDUP_GRID_ITEMS=64`,
`items` 2048 B, `dedup_list` 256 B are all unaffected:
- max items with maxr=8 and n=8: unique experts <= 64 -> `4 + 3*64 = 196` words = 784 B of 2048 B.
- `list` covers 64 pairs = 256 B exactly.

### 1.5 Risks / must-check

1. **Consistency is correctness-critical.** If the router pushes `maxr = 8` but a dedup pipeline is
   specialized at `MAXR = 4`, an 8-pair item is only partially processed (`q < 4`) -> lost pairs.
   Conversely MAXR=8 with router maxr=4 is harmless (items <= 4) but wastes code. Use one selector
   for all three sites.
2. **Two pipelines per visit family**: n<=4 uses MAXR=4 (small code), n>4 compiles MAXR=8 on first
   use. First-use pipeline compile lands in the first verify step of that width; the existing A/B
   already pays this for any new specialization.
3. **Selftest n=8 changes.** With maxr=8 the n=8 host model expects ~38 items of up to 8 pairs, not
   49 items of up to 4. Update before running `--filter moe_dedup`.
4. **No new cache/races**: n>4 still dispatches `(gx, 64, 1)` sequentially in the same CB; the
   in-shader `it >= items[0]` guard still runs before the first barrier.

### 1.6 Expected gain (from the supplied bench)

NVFP4 down, n=8: 0.1769 ms (MAXR=4, W8) -> 0.1352 ms (MAXR=8, W8), -23.6 % per down dispatch.
That is the n=8 verify cell where splits currently exist (64 pairs / maxr 4 -> some experts split
across 2 items). n=4 cells are unchanged by design (maxr stays 4) and measured neutral
(0.1128 -> 0.1127). Gate_up MAXR=8 is within noise (0.4811–0.4820 ms) and not the reason to switch;
down is.

---

## 2. `IQ4_NL` (`FMT=10`) on `moe_down_dedup`

### 2.1 Model evidence (GGUF header, zero GPU)

`Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`, tensor shapes [K=1152, rows=2304, experts=128]:

| layers | `ffn_down_exps.weight` GGML type | fmt | current path |
|---|---|---|---|
| 0–19 | 40 = NVFP4 | 11 | `mmv6_dedup_down` |
| 20–23 (coda) | 20 = IQ4_NL | 10 | `mmv6` via `mmv_moe` (fallback) |

`ffn_gate_up_exps.weight` (K=2304, rows=2304, experts=128) types:
16 = IQ2_XXS on blk.0; 17 = IQ2_XS on blk.4; 22 = IQ2_S on blk.1,2,3,5,6,7,8,12,18;
18 = IQ3_XXS on blk.9,10,11,13,14,15,16,17,19,20,21,22,23.

Note the coda (20–23) is IQ4_NL **down** but IQ3_XXS **gate_up** — so the GU A/B does cover their
gate_up; only their down is excluded.

### 2.2 Why it falls back: one line

`engine/src/engine.rs:3347`:
```rust
} else if dedup && lw.get("ffn_down_exps.weight").fmt == 11 {
```
Everything else in the chain is format-generic:
- `mmv6_dedup_down` (lines 2064–2099) passes `t.fmt` straight into specialization slot 0 and
  `gpu::mmv6_rpw(t.fmt, t.k())`; no fmt check.
- `router_dedup` already builds the shared worklist for **every** layer while `dedup` is on,
  regardless of the layer's down format, so the items/list are already valid at the coda layers.
- `dq.glsl` exports `T_IQ4NL = 3968u`; `b.tabs` carries the table.

So the intended change is exactly:
```rust
} else if dedup && matches!(lw.get("ffn_down_exps.weight").fmt, 10 | 11) {
```
The comment at 3348–3351 and the `moe_dedup_on` doc at line 97 should be updated to say
"NVFP4 + IQ4_NL down".

### 2.3 Shader already supports FMT=10

- `mmv6_moe_dedup.comp` line 40 documents `10 IQ4_NL`; line 50 `GRID_N = 288` for FMT>=10;
  line 54 `CTLDS = TLDS != 0u || FMT >= 10u` forces table staging for IQ4_NL (same as NVFP4).
- `mmv6_moe_dedup_body.glsl`: explicit branch `else if (FMT == 10u) { // IQ4_NL: ... }`, per-group
  decode `blk = row + g*18`, `TF(q & 15)` nibble expansion, `rp[pi] = d * sl`.
- Staging block (comp lines 235–244): for FMT>9 writes `WT[0..31] = T_IQ4NL` and
  `WT[32..287] = ue4m3(0..255)`; the IQ4_NL body only reads `TF(0..15)`, so the extra ue4m3 half is
  unused but harmless (it is the NVFP4 scale table and costs one 1 KiB barrier stage).
- Geometry: `mmv6_rpw(10, 1152)` returns 16 for `G = 36` (`g % 4 == 0 && g % 8 != 0`, fmt 10
  allowed explicitly at `gpu.rs:664`). So down is `RPW=16`, `WAVES=8`, 128 rows/WG, `gx = 18`;
  identical to NVFP4 down. `expert_bytes` is also identical: IQ4_NL 36 groups × 18 B = 648 B/row,
  NVFP4 18 × 36 = 648 B/row -> 1,492,992 B/expert for both.
- No per-expert scale tensor exists for the coda IQ4_NL down; `lw.opt(...)` returns `None` and the
  existing code passes `b.ones`, i.e. `escale = 1.0` in the epilogue. `mmv6` (the reference) gets
  the same ones buffer via `mmv_moe`, so the multiply is bit-identical.

### 2.4 Why it was excluded — and whether the stated reason holds

The comment says "Other formats keep `mmv_moe` ... the dedup kernel measured parity there,
kernel-kb 2026-11-29". The only 2026-11-29 dedup records are cold-bench and pair-count
specialization; both benchmark FMT=9 (gate_up) and FMT=11 (down) only. No FMT=10 cold number
exists in `kernel-kb/records`. The "all formats" line in the shader header and in
`/tmp/mmv6_dedup_opt_report.md` refers to **bit-exactness diffs**, not timing. So the fallback is a
coarse fmt-11 gate, not a measured IQ4_NL result. Treat the potential gain as unmeasured but
mechanically plausible: same bytes, same K/M/expert count, same per-group decode class as the
NVFP4 down that showed -23.6 % at n=8 / MAXR=8 and -9.8 % at n=4 / MAXR=4.

### 2.5 Verification needed (when GPU is allowed)

- `selftest --filter moe_dedup` currently hard-requires fmt 11 (`selftest.rs:558`). Either broaden
  it to run the same differential on an IQ4_NL down tensor (blk.20) or add a dedicated case.
  Zero-GPU counterpart: check the compile path (`pipe("mmv6_moe_dedup", [10, 36, 1, 8, 512, 16, 0,
  4|8, 1])`) with `glslc`; no validation of output bits without the GPU.
- Full-model `spec-check --widths 0,3,7` with the new gate is the correctness oracle: any fmt-10
  decode/rounding mismatch shows as a token/logit mismatch at W=3/7.
- Timing: compare the four coda down dispatches (`prof moe_down_dedup` vs `prof moe_down`) at
  W=3 and W=7. Do not assume the NVFP4 number transfers.

---

## 3. `CHERRY_MOE_DEDUP_GU=1` — wiring and A/B safety

### 3.1 Wiring: yes, all three "new" pieces are already in place

- Toggle: `moe_dedup_gu()` at `engine.rs:106–108`, strict `== "1"`.
- Gate: `engine.rs:3282`
  `if dedup && moe_dedup_gu() && lw.get("ffn_gate_up_exps.weight").fmt == 9 {`
  -> `mmv6_dedup_gate_up(...)`, sets `situ_fused = true`.
- Specialization: `engine.rs:2111`
  `[t.fmt, G, 1, DEDUP_WAVES_GU, 64*DEDUP_WAVES_GU, rpw, 1, DEDUP_MAXR, DEDUP_UNR]`
  with `DEDUP_WAVES_GU = 8` (line 128), `RPW = mmv6_rpw(fmt, k)` (8 for IQ3_XXS K=2304),
  `SITU=1`, `UNR=1`, `TLDS=1`.
- Grid: `engine.rs:2139` `(gx, DEDUP_GRID_ITEMS, 1)` = direct fixed grid, `gx = ff / (RPW/2*8)
  = 1152/32 = 36`.
- Shader: PAIR_N dot body + PAIR_N epilogue + in-shader `it >= items[0]` guard; same file as down,
  different constants.
- Router side: `gx_gu` is still computed at `engine.rs:3220` for the legacy `items[1..3]` header
  words; irrelevant to the direct grid but the value matches the consumer.

So for the A/B, no code change is needed: `CHERRY_MOE_DEDUP_GU=1` alone.

### 3.2 Coverage gap: the gate is IQ3_XXS only

`fmt == 9` (IQ3_XXS) covers 13 of 24 gate_up layers (blk.9,10,11,13,14,15,16,17,19,20,21,22,23).
The other 11 stay on the sorted-direct `mmv_moe_situ` path:
- 1 IQ2_XXS (blk.0), 1 IQ2_XS (blk.4), 9 IQ2_S (blk.1,2,3,5,6,7,8,12,18).
The shader body has FMT 6/7/8 branches, so extending the gate to
`matches!(fmt, 6 | 8 | 9)` is mechanically possible, but those layers were never A/B'd in this
engine configuration — do not silently fold them into the "GU=1" number. The coda layers
(20–23) are IQ3_XXS, so they *are* included.

### 3.3 `spec-check --widths 0,3,7` semantics

`src/main.rs:740–917`:
- `w=0`: plain `run_cands` single-row loop -> `n=1`; dedup gate `(2..=8).contains(&k.n)` is false.
  This is the un-deduped baseline.
- `w=3` (subject to `e.spec_rows_cap(pos0)`): verify batch has `wr+1` rows, `wr = min(3, cap-1)`
  -> normally `n=4`; dedup on.
- `w=7`: normally `n=8`; dedup on.
- Each width's greedy token stream and top-1 logit are compared against the W=0 baseline; any
  dedup/pipeline mismatch becomes `mism` and `spec-check FAILED`.
- Nav: `dedup` also requires `k.arms & 1 == 0` (no `router_fused`), `!prefill`, `!grouped`,
  `!emu`. In spec verify `k.spec == 2` forces `!grouped` (the grouped path requires
  `k.spec != 2`), so n=4/8 verify rounds hit dedup.

Therefore the A/B is safe and meaningful now:
- correctness: W=0 baseline is genuinely un-deduped; W=3/W=7 must match it bit-for-bit.
- the GU arm only affects IQ3_XXS layers; all others are identical to the current sorted-direct
  path in both arms, so the measured ms/step delta is diluted by 11/24 layers. Expect a smaller
  full-model delta than the per-layer kernel bench.
- width 1/2 (not in the requested set) exercise n=2/3 with maxr=4 and are worth adding if the
  MAXR=8 change lands (they stay on the MAXR=4 pipeline).

Suggested invocation (do **not** run in this audit; GPU is held by the coordinator):
```
CHERRY_MOE_DEDUP_GU=1 AUX_PROF=1 <binary> spec-check --widths 0,3,7 ...
```
Compare `prof moe_gate_up_dedup`/`moe_down_dedup` lines and total ms/step between the two
binaries/runs; the W=0 line is identical by construction and serves as the control.

### 3.4 Interaction with MAXR=8

If MAXR becomes n-dependent, the GU n=8 arm moves to the MAXR=8 pipeline with `WAVES=8`.
The supplied bench prefers W2 at gate_up n=8 / MAXR=8 (0.4811 ms) over the other waves, but the
spread vs production 3408 is 0.0011–0.0024 ms (noise-level); W8 at MAXR=8 was not the best arm.
Do not change `DEDUP_WAVES_GU` in the same step as MAXR; measure GU n=8 MAXR=8/W8 first, then
consider n-dependent waves only if it shows a real regression (>=2 %, ground rule 4).

---

## 4. Recommended order of landing

1. **MAXR=8 for n>4**, no behavior change at n<=4:
   `dedup_maxr(n)`, three engine sites, selftest host model. Verify `selftest --filter moe_dedup`
   (n=8 now expects up-to-8-pair items) and `spec-check --widths 0,1,2,3,4,7` bit-identity.
2. **IQ4_NL down**: one-line gate at 3347 + comment/doc update. Verify with spec-check; extend or
   add an IQ4_NL selftest case. Only then judge the four coda layers' ms/step.
3. **GU A/B**: no code change; run `CHERRY_MOE_DEDUP_GU=1` with W=0/3/7 under `AUX_PROF=1`.
   Decide with the full-model delta, not the per-layer kernel number.

## 5. Claims not supported by the files read

- "`MAXR=8` saves ~1.5 ms/verify": that is an extrapolation from one NVFP4 down cell; the
  `/tmp` report only measures one dispatch per arm. Only the per-dispatch -23.6 % at n=8 is
  measured.
- "dedup measured parity on other formats (2026-11-29)": no FMT=10 timing exists in kernel-kb;
  the record covers FMT 9 and 11. Correctness across formats was diffed, not timed.
- "gate_up dedup covers IQ2_XXS/IQ2_S/IQ3_XXS": only IQ3_XXS passes the `fmt == 9` gate today.
