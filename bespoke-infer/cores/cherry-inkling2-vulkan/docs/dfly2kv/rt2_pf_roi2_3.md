# RT2 — adversarial spec red-team: `spec_pf_roi2_3.md` (Pass 2)

Read-only. No repo file edited, no GPU binary run. CPU-only checks actually run: `glslc -O
--target-env=vulkan1.3` + `spirv-dis` on two synthetic shaders in `/tmp`, and a fetch of Mesa
`src/amd/vulkan/radv_shader.c` (main) for the RADV pass order. Findings with `[verified]` were
observed here; `[inference]` is reasoned from source.

---

## BLOCKER 1 — `C1` is baked from a chunk count the replay key does NOT pin (non-KVarN prefill)

`spec_pf_roi2_3.md:322-325` defines `chunk_keyed = !cb_pfz_stable() || pf` and sets `C1` from it;
`spec:73-75`, `spec:413` assert this is sufficient. It is not.

- `engine/src/engine.rs:4939-4946`: `pf` is true for all prefill visits, but `pf_chunks` is the real
  `attn_chunk(...).1` **only** when `pf_split || self.card.kvf.kvarn()`; otherwise it is hardcoded `1`.
- `engine/src/engine.rs:4950-4951`: the replay key contains only `pfz` — no `nchf`, no `nchs`, no
  `which`. With the default `cb_pfz_stable() = true` (`engine.rs:114-128`), a non-KVarN prefill with
  `pf_split == false` gets `pfz = (1<<1)|0 = 2` at *every* depth.
- `engine/src/engine.rs:991-993`: `kvarn()` is false for the supported block-format recipes
  (`engine.rs:885-898`: `bf16`, `k8v8`, `k6v6`, …), so this is not a hypothetical format.
- Concrete collision [verified by the formulas at `engine.rs:384-388`, `engine.rs:700-713`]: `n=2048`,
  `CHERRY_PF_CHUNK_BUDGET=1`, KV=`k8v8`, `shallow=false` at both depths.
  `maxkeys=1024` → `ck=1024, nch=1`; `maxkeys=4096` → `ck=3584, nch=2`. `pf_split` is false at
  4096 (< `ATTN_PF_SPLIT_FROM`), `kvarn()==false`, so both segments have the identical key
  `(m, nb=2048, ob, …, pfz=2, …)`. A CB recorded at 1024 bakes `C1=1`; its replay at 4096 reads a
  tick with `nch=2`, and the `C1` path (`spec:287-293`) reads only chunk 0 — half the keys vanish.
  No selftest gate covers this format (`selftest.rs:6404-6567` uses a bare tick).

`CHERRY_CB_PFZ_STABLE=0` leaves the same key gap on decode (`pf_chunks` is still pinched to 1 at
`engine.rs:4941-4945`); today `C1` usually stays off there because `shallow`/`nch` coincidentally
partition those depths — that is luck, not a contract.

**Fix (pick one, do not rely on `pf`):** (a) add the published pair `(nchf, nchs)` to the replay key
and drop the `pf_split || kvarn()` shortcut for every `chunk_keyed` segment; or (b) gate `C1` on
`pfz` actually carrying *this visit's* `which` count — `kvarn() || pf_split` is not sufficient for
`which=1`. (a) is the boring, auditable option and also fixes the SWA `which=1` key gap: the key
never contains `maxkeys.1`. Add a unit test that asserts two depths with different `nch` never
share a key when `C1=1`.

---

## MAJOR 1 — LDS dead-strip of `cm`/`ce` is driver-dependent; the spec uses the wrong pattern

`spec:239-241` says "keep the arrays declared unconditionally and gate their uses with
`if (C1 != 0u)`; RADV … so the dead branch and the arrays vanish". `attn_merge.comp:22-23` declares
`shared float cm[1024], ce[1024]` with fixed sizes; `common.glsl:60` adds `shared float wg_red[128]`.

[verified] `glslc -O` keeps fixed-size `OpVariable ... Workgroup` arrays for `cm[1024]`, `ce[1024]`,
`wg_red[128]` in SPIR-V; only when the length itself is a spec-constant `Select`
(`shared float cm[C1 == 0u ? 1024u : 1u]`) does `OpTypeArray` become specialized
(`OpSpecConstantOp %uint Select`), letting the driver allocate 4 B instead of 4096 B.
[verified] Mesa main `radv_shader.c:241` does call
`nir_remove_dead_variables(... | nir_var_mem_shared, ...)` after specialization + DCE, so on Mesa
26.0.8 the unconditional form *may* fold — but that is a driver guarantee the spec does not own,
and it is contradicted by this repo's measured practice: `engine/shaders/dspark_attn.comp:32-33`
sizes unused arrays to **0** via spec constants, and
`bespoke-infer/kernel-kb/records/2026-11-28_l025-dspark-attn-lds_attempt01.md:20-21` reports the
exact LDS drop only with that form. The spec's own LDS gate (`spec:435-436`) is the sole proof —
if it fails, the entire ROI #3 LDS/occupancy claim is void and the "win" is only the WG count.

**Fix:** specialize the lengths: `cm[C1 == 0u ? 1024u : 1u]`, `ce[...]`; do the same for `wg_red`
in `common.glsl` or accept 512 B in the budget. Keep the shaderstats `LDS <= 1 KiB` line as the
adoption gate. Do **not** use `#if C1 == 0` (`spec:241-243` is right about that).

---

## MAJOR 2 — Stated decode/spec-check gates are partly non-executable

- `spec:487`: `bench-ram 32768 --steps 96` "at n=1/4/8" — `src/main.rs:278-287` has only
  `--depth/--steps/--warm`, and `main.rs:1057-1061` always builds a **single** row. n=4/8 decode
  has no CLI path here.
- `spec:487`: `spec-check --draft-max 7 --prompt 300 --gen 128` — `src/main.rs:195-205` has
  `--prompt`, `--steps`, `--widths`, `--draft`; no `--draft-max`/`--gen`.
- `spec:488`: `spec-check 0,1,3,7` — widths is an option, not a positional (`main.rs:749-752`);
  write `--widths 0,1,2,3,4,5,6,7` for the requested 0..7 sweep. `DBLOCK = 8`
  (`engine/src/dspark.rs:20`), so w=7 (8 verify rows) is legal and is the true n<=8 boundary.

As written, the gate either fails to parse or silently tests only n=1, i.e. it cannot prove what
`spec:370-383` claims. **Fix:** correct the commands and add a real n=4/8 paired harness (or a
`bench-ram --n`) before calling the decode gate passed.

---

## MAJOR 3 — ROI #17b `xq_o` × 3-head interaction is a non-production case; the fixture must force it

`engine.rs:4155-4161` enables `xq_o` only when `!k.pf()`; spec's default `merge_3h` enables G3H only
when `k.pf()` (`spec:337-345`). So with defaults **`xq_o == 0` on every G3H=1 prefill visit** — the
`H[128]` cross-head WAR barrier (`spec:269`) is never exercised in the configuration §3.6
tabulates. §5.4 explicitly unsets `CHERRY_ATTN_MERGE_3H` (`spec:487`), so neither GPU gate touches
it either. It is reachable only with the non-production `CHERRY_ATTN_MERGE_3H=1` on decode.

[verified] The index mapping itself is sound: with `h = g*3+j`, `g ∈ 0..7`, `j ∈ 0..2`, `blk =
h*4+blk_loc` (`attn_merge.comp:131`) covers the same `0..95` blocks as the old `h = wg`, and
`oi = r*3072 + h*128 + d` (`attn_merge.comp:118`) is unchanged; the partial slot still uses `g`
(`attn_merge.comp:34`). The barrier is required, not cosmetic: head `jj+1` writes `H[d]=o` /
`H[d]=v` while head `jj` may still read `H[blk_loc*32+...]` (`attn_merge.comp:108,124,136`).

**Fix:** add an explicit `CHERRY_ATTN_MERGE_3H=1` + `CHERRY_MERGE_XQ_O=1` n<=8 fixture case and a
paired decode bench to §5.2/§5.4 (the existing Q8_1 poison/replay check at `selftest.rs:6497-6521`
is the right mechanism), or state plainly that ROI #17b and G3H never overlap and delete the
`xq_o` row from §3.6/§4.

---

## MAJOR 4 — Decode bit-identity proof has a false premise

`spec:142-143`: "`maxkeys_full` for a decode visit is `<= NMAX`". `engine.rs:3323-3326` sets it to
`max(pos+1)` with no cap; a 32k/131k decode has `maxkeys_full` = 32768/131072. The conclusion
happens to hold only because for `n<=8`, `nch_max = PART_BYTES/(n*8*1568) >= 21368`, so
`maxkeys.div_ceil(nch_max) = 1 < 512 = ckf_min()` ⇒ `ck=512` and `nchs = ceil(maxkeys/256)` for
all supported depths; `attn3` KMAX keeps its own path (`engine.rs:4093-4095`). **Fix:** replace the
`<= NMAX` premise with the `nch_max` inequality so the proof is checkable.

---

## MINOR 1 — `A` operand-order swap is untested for NaN payloads

`spec:306-307` writes `A = acc*e + 0.0`, but the general loop computes `A += q*ce` from `A=0.0`
(`attn_merge.comp:92-103`), i.e. `0.0 + q*ce`. Identical for finite values; IEEE leaves NaN payload
selection to the implementation, and ACO's `v_add_f32` may select by operand position. The fixture's
only NaN partial is at chunk **5** (`selftest.rs:6421`; acknowledged at `spec:399-401`), so a
chunks=1/C1=1 NaN case would not be caught. **Fix:** write `A = 0.0 + acc*e` verbatim and add a
C1 case with the NaN in chunk 0.

## MINOR 2 — `bg`/`nchf_stride` mismatch is reasoned around, not proven

`write_tick` bumps `w[5]` whenever `n<=8 && sparse_on && bg && !mass` (`engine.rs:3363-3365`)
without the visit-level gates used for `spv` (`engine.rs:3763-3767`) and the merge push
(`engine.rs:4174`). `C1` uses `bgv` from `spv` and `nchm` from the *unbumped* helper
(`spec:320-325`), so a widened tick `nch` can disagree with the baked `nchm`. Arithmetic still works
because `ceil(nk/ck)==1` under I2 and `p.bg==0`, but the spec's sufficiency argument should not rely
on that implicit step. **Fix:** gate `C1` on `ckm >= maxkeys.<which> && bgv == 0` (plus key pinning),
not on `nchm == 1`, and assert this in the fixture with a `bg`-armed tick.

## MINOR 3 — Barrier/LDS accounting

`spec:389-390` lists "2 explicit + wg_max + wg_sum" and "0 / 14 barriers" for C1, but omits the
`p.xq_o` staging barrier (`attn_merge.comp:125`) and the two added inter-head barriers
(`spec:269`), and `common.glsl:60`'s `wg_red[128]` is still declared. Update the table so the
shaderstats line has an exact expected number.

## MINOR 4 — Edge cases are asserted but not locked

`attn_chunk(n, 0, min)` returns `nch = 0` (`engine.rs:385-388`), which the shader turns into
`chunks = 0` and `o = A/L = 0/1 = 0` (`attn_merge.comp:32,105`); real ticks cannot hit it
(`engine.rs:3281,3325-3326`), but the fixture's `chunks=0` case always pairs `ck=0`
(`selftest.rs:6453`). Add a unit case `(maxkeys=0 → nch=0, C1=0)` and a `(ck!=0, nch=0)` tick case.
`bg=1` is covered by the general path in the fixture but not with the widened tick stride of
MINOR 2.

## Non-findings (checked, safe)

- Push ABI: 4×u64 + 4×u32 + u64 + u32 = **60 B** (`engine.rs:4173-4176`), piped with `push_bytes=256`
  (`gpu.rs:433-435`, `475-477`); unchanged by spec constants.
- Spec ABI: ids 0/1 are free in `attn_merge.comp`/`common.glsl`; `Gpu::pipe`/`pipe_w32` key on
  `(name, spec.to_vec())` in separate caches (`gpu.rs:423-451`, `465-493`), so G3H/C1 variants do not
  collide; wave32/wave64 pipelines are distinct.
- §2.4 `n → nb` for SWA is a no-op for `n<=8`: `maxkeys_swa <= 1024 < 512*min(nch_max)` ⇒ `ck=256`,
  `nchs=ceil(maxkeys/256)` for every `nb in 1..8`. `spec==2` uses exact `n` (`engine.rs:3353`).
- `G3H=0` arithmetic identity (`h = wg/3*3 + wg%3 == wg`) and `PART_BYTES` I1/I2/I4 hold as written;
  ROI #2 never increases `nch` or the dispatch count.
- `spec-check --widths 0..7` must be comma-separated; w<=7 is within `DBLOCK=8` and yields verify
  batches of <=8 rows, so it is a valid n<=8 boundary (when written as `--widths 0,1,2,3,4,5,6,7`).
