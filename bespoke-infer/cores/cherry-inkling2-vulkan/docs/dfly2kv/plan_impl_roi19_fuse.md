# ROI #19 (clean 256-K `RAW=1`): fused gate+up → SiTU → Q8_1

Scratch implementation blueprint, revised 2026-12-01. Read-only pass: NO repo file edited, NO GPU binary
run. Repo trees 1/2 of `bespoke-infer/cores/cherry-inkling2-vulkan/`; symbols are authoritative,
line numbers are from the read snapshot. No VRAM growth; every non-fused arm stays byte-identical.

## 0. Locked decisions — the shipped 256-K v4+LUT tile, unchanged

Hardware refutation (`deadends.md` 2026-12-01, `kernel-kb/records/2026-12-01_iq3-raw128-planB_attempt01.md`):
128-K Plan B records (`RAWCS=2`, replay bit 11) cost **+48 ms** on `gemm_gate_up` @4096 tok, relL2
1.493; the attempt was reverted (`f47ed2d`). `RAW=0` A256 already stood at +54 ms. Therefore:

| item | decision | consequence |
|---|---|---|
| layout | Fork **shipped `gemm_mmq.comp` v4+LUT** (fmt 9 IQ3), keep its 11-word spec `[9,1,16,4,32,1,WSKIP,RAW=1,KO,1,soa]`, `RM=8/TM=128`, `RN=4/TN=64`, `TK=32`, `BUF=2` | **ZERO** `RAW128` penalty, no new spec word (`constant_id 11` unused), no new record format |
| records | `SBB=98`, `RWW=25`, `RW[128][25]=12,800 B`, `RPS=13`, `RMIS[128]`, `WT[384]`, `SM[256]`, `Ws`, `Xs`, `Wi[2][8][128]=8,192 B`, `Xi[2][8][64]=4,096 B` | exactly the shipped **28,672 B LDS**, **2 WGs/CU**, ~128 VGPR; no `SG`/`SM4`, no 64-K/128-K path |
| work | One WG = **64 gate rows (`m0..m0+63`) + 64 matching up rows (`m0+ff..m0+ff+63`)**; the shipped two `RM=4` row groups become gate/up | grid stays **18 tiles** (`2ff/128 = ff/64`); no item or list change |
| pairing | Thread owns `g_acc[0..3]` gate + `g_acc[4..7]` up for the same token; SiTU reads both from registers | **ZERO LDS** to pair gate/up, **ZERO extra K-loop barriers**, **ZERO extra decode instructions** |
| output | Q8_1 40-B blocks → **`b.act`** (75.5 MB), XQ input stays `b.xq`, down reads `b.act` via `xq_src` | ZERO aliasing, ZERO VRAM growth |
| replay | `arms: u16 → u32`, `ARM_GU_FUSE_Q8 = 1 << 16` | bit 11 stays dead (RAW128), bit 15 stays ROI #17 |
| gate | strict opt-in `CHERRY_GU_FUSE_Q8=1`, one helper used by replay key + dispatch | decode / spec=2 / TN128 never fuse |

Constants: `D=2304`, `ff=1152`, `top_k=8`, `NMAX=2048`, `np=NMAX*top_k=16384`, `2ff=2304`.
Never reintroduce: `RAWCS`, `RAW128`, 64-K Plan A, 128-K Plan B, `SG[32]+SM4[16]`, `RPS=4`,
12-word spec, 3-WG occupancy claim, 18,880 B LDS figure. Those belong to refuted attempts.

## 1. Buffer roles and aliasing

| pointer | role | max bytes (n=2048) |
|---|---|---:|
| `p.w` | IQ3 gate+up weights; gate row `m`, up row `m+ff` | — |
| `p.x` | `b.xq.addr`, XQ input from explicit `x_quant` | `n·(K/32)·40 = 5,898,240` |
| `p.y` / down `xq_src` | **`b.act.addr`**, Q8_1 output read back by `gemm_down` | `n·top_k·(ff/32)·40 = 23,592,960` |

`b.act = np·ff·4 = 75,497,472 B`; output needs 23.6 MB → 3.2× headroom. In this arm `b.act` has no
f32 writer/reader (gate_up GEMM and `situ`/`situ_q8` dispatches are skipped); `b.gu` is never written;
`b.dn` is the down GEMM's f32 output and is never an XQ source. The 40-B Q8_1 contract needs only 4-B
alignment (`U32`/`F32` at `+8p`, `+32`, `+36`), which arena `Slice`s provide. Host asserts:

```rust
ensure!(hp.ff % 32 == 0 && hp.ff <= 2048, "gu_fuse_q8: ff geometry");
ensure!(k.n * hp.top_k * (hp.ff / 32) * 40 <= b.act.bytes, "gu_fuse_q8: Q8_1 output exceeds b.act");
ensure!(k.n * (gu.k() / 32) * 40 <= b.xq.bytes, "gu_fuse_q8: XQ input exceeds b.xq");
```

Input in `b.xq`, output in `b.act`: no WG can overwrite a block another WG still needs. `Rec`'s
implicit post-dispatch barrier is the only ordering needed; down reads `b.act` as XQ, writes `b.dn`.

**Wiring** (prefill branch near `engine.rs:4686-4742`):

1. Keep the normalized-input quantization: the fused dispatch replaces `gemm_moe(gate_up)`, so call
   `k.x_quant(rec, b.xn.addr, b.xq.addr, gu.k(), gu.k(), k.n as u32, 1, "x_quant")` explicitly before it.
2. Parameterize `K::gemm_moe` with `xq_src: u64`, used only in the push `.p(if xq { xq_src } else { x })`.
   All existing callers pass `b.xq.addr`; down passes `b.act.addr`. Do not overload `xq_pre` to move
   the pointer; leave `x_quant`'s destination at `b.xq.addr`.
3. Fused down: `dn_xq = true`, `k.gemm_moe(rec, dn, …, b.act.addr, 1, b.dn.addr, true, b.act.addr)`.
4. New push: `w, x=b.xq, y=b.act, tick, plist, pitems, scale, tabs` (8 pointers) +
   `u(row_bytes, K, M=ff, n, ldx=K, ldy=ff, expert_bytes, xdiv=top_k, acc=0)` (9) + `soa()` (3) +
   `u(F=ff)` + `f(beta)` + `f(lb)` = **124 B**; assert this once when written. `rec.tag = Some("gemm_gu_situ_q8")`.

## 2. Predicate, grid and row contract

One env/format-static helper next to `arms_for`, called from both `arms_for` and the prefill dispatch:

```rust
fn gu_fuse_q8_arm(k: &K) -> Result<bool> {
    let gu = /* layer("ffn_gate_up_exps.weight") */;
    let dn = /* layer("ffn_down_exps.weight") */;
    let (gtn, gtx, _) = moe_gu();
    let (dtn, dtx, _) = moe_dn();
    Ok(gu_fuse_q8_on()                                              // CHERRY_GU_FUSE_Q8 == "1"
        && (k.pf() || k.n >= 2 && pf_fam("moe")) && !k.emu && k.spec != 2
        && situ_q8_on()
        && k.hp.ff % 32 == 0 && k.hp.ff <= 2048
        && gu.fmt == 9 && (gu.row_bytes == 98 * (gu.k() / 256) || gu.soa.is_some())
        && mmq_on(gu.fmt) && mmq_xq() && gtn == 64 && gtx == 16
        && mmq_on(dn.fmt) && (dtn == 64 || dtn == 128) && dtx == 16 && mmq_xq())
}
```

`!k.emu` mirrors `K::visit` on both `segment_cb` / `record_into` paths. Do NOT narrow to `k.pf()`
alone: a multi-row MoE batch with `n < gemm_min()` still takes the prefill MoE arm. `gtn == 128`
(`CHERRY_MOE_TN128`) **disarms** the path; `moe_dn()` only validates the XQ consumer. Use the local
`k` (`n = nb`) inside `record_into`, never `&kp` (unrounded `n`, `segment_cb` only).

`moe_gu_rows()` stays **128** (shipped v4+LUT); the fused arm overrides only the route tile count:

```rust
let gu_tiles = if gu_fuse_q8_arm(&k)? { hp.ff.div_ceil(64) as u32 }
               else { (2 * hp.ff).div_ceil(moe_gu_rows(gu)) as u32 };
assert!(!gu_fuse_q8_arm(&k)? || gu_tiles == 18, "gu_fuse_q8: expected 18 row tiles");
k.moe_route(rec, gu_tiles as u32, dn_tiles as u32)?;
```

`gu_tiles = 18 = ff/64`; `items[1]=18`, `items[2]=item_count`, `items[3]=1`; same `plist`/`items` as
the reference chain. `p.M = ff = 1152` (NOT `2ff`). Tile count is 18 → 18 vs shipped; the replay bit
is justified by the *dispatch set* (gate_up + situ_q8 → one fused GEMM), not by a grid change.
The `p.M`/tile mismatch NaN (`deadends.md` 2026-11-25) is blocked by the `gtn == 64` gate + assert.

## 3. Shader fork — `engine/shaders/gemm_gu_situ_q8.comp`

`build.rs` auto-compiles every `shaders/*.comp` stem: add one file, no build.rs edit. Fork **only**
`gemm_mmq.comp` v4+LUT at HEAD (fmt 9, 11-word spec, 256-K `RAW=1`, `RM=8`, `WT[384]+SM[256]`).
Use `self.mmq_pipe("gemm_gu_situ_q8", &spec)` so wave64/wave32 follows `mmq_w32()`; WSKIP stays
wave-uniform. Keep every array declaration, record offset, LUT initializer and K-loop barrier verbatim.

**Mandatory shader edit #1 — pin the row origin.** In `main()`, replace the shipped
`uint m0 = gx * TM;` (`gemm_mmq.comp:400`, `TM = 128`) with **`uint m0 = gx * 64u;`** — literally
that expression, never `gx * TM` and never a derived substitute. `gx = 0..17` and grid `ff/64 = 18`,
so each WG owns gate rows `m0..m0+63` and up rows `m0+ff..m0+ff+63`. `TM = 128` stays only as the
LDS/stage tile-width constant (`idx < TM * RWW`, `Wi`/`Xi` bounds, guards); `gx * TM` would skip half
the rows and break the gate/up pairing. Keep `if (m0 >= p.M) return;` (`:417`) and `g_m0 = m0;` (`:424`).

**Mandatory shader edit #2 — row-address contract (the only staging edit).** With `m0 = gx * 64u`, the
shipped `rbase0 = tx*4` (rows 0..63) is gate and `rbase1 = 64+tx*4` (rows 64..127) is up:

```glsl
uint row_addr(uint r) { return g_m0 + (r < 64u ? r : p.M + (r - 64u)); }
```

- `r < 64`: gate row `m0 + r`, guard `row < p.M` (`ff`).
- `r >= 64`: up row `m0 + ff + (r - 64)`, guard `row < 2u * p.M` (`2ff`).
- `raw_load`: canonical `a = g_wbase + uint64_t(row_addr(r))*p.row_bytes + uint64_t(sb)*SBB`;
  SoA **`c = uint64_t(row_addr(r)) * uint64_t(p.K >> 8u) + uint64_t(sb)`** (no per-half base, never
  `+ff` to `soa_a/b/c`); `rmis` from `row_addr(g_t)`. Guard `idx < TM*RWW && row < (r<64 ? p.M : 2*p.M)`;
  keep `mis = a&3`, `q0 = SOA ? 4u : mis + 2u`.
- `stage`: use `row = row_addr(r)` for `row_bytes` base and both SoA plane bases (`srow`, `arow`);
  guard with the same split. Decode math is byte-for-byte the shipped path: `d = unpackHalf2x16(rb16(r,o)).x`,
  `aux = rb32(r, q0+64u+4u*ib)`, `qq = rb16(r, q0+8u*ib+2u*l)`, `si = (aux>>(7u*l))&127u`,
  `wsc = d*(0.5+float(aux>>28))*0.5`, `WT[qq]`, `SM[2*si]`, `SM[2*si+1]`, `apply_sign_mask4`.
- `dots_jg` / `dots` / `stage_x_q` / `stage_x`: **unchanged**. `RM=8` already consumes both `rbase`
  groups with one `Xi/Xs` staging and one dot chain; `Wi[b][k4][rbase1+i]` now simply holds up weights.

**K loop unchanged verbatim** (`gemm_mmq.comp:448-489`): one `raw_load(kb>>8)` before the loop,
double-buffered `stage(k0+TK, nb)`/`dots(b)` with one barrier per step, `raw_commit` only at
`(k0&255)==224` (its two barriers already exist in shipped v4), commit at 256-K superblock boundary.
No second K-loop, no extra barrier, no extra decode instruction, no `RAWCS`, no new LDS arrays.
`p.acc = 0`; `sc` = per-expert scale from `F32(p.scale).v[e]`, applied in the epilogue only.

## 4. Epilogue — byte-exact 40-B Q8_1 straight to `b.act`

**The shipped f32 epilogue (`gemm_mmq.comp:501-516`) is deleted outright from the fork; nothing from it
survives.** No `ybase`, no `F32(ya).v[0] = v`, no `p.acc` accumulation, no f32 writes to `b.gu`. It is
**completely replaced** by the fused SiTU + 40-byte Q8_1 block writes to `b.act` specified below;
`p.y` is used solely as the Q8_1 destination base.

For each live `tok = ty*4+j`, `token_row = GU32(p.list).v[g_off+tok]`, thread `(tx,ty)` owns gate rows
`m0+tx*4+i` and the matching up rows `m0+ff+tx*4+i` (`i=0..3`) in its own registers. The 8 threads
`tx&7 = 0..7` of one 16-lane `tx` group cover the 32 activations: `blk = (m0>>5) + (tx>>3)`,
`part = (tx&7)>>1` (dims `8p..8p+7`), `dst = p.y + (token_row*(ff/32) + blk)*40`; use the **gate-side
`blk`** for both halves (never `blk + ff/32`). Exact order (matches `situ_q8.comp:42-68`):

```glsl
for i in 0..3: v[i] = situ_act(g_acc[i][j]*sc, g_acc[i+4][j]*sc, beta, lb);   // sc FIRST; reg pairing
mx = max(max(abs(v0),abs(v1)), max(abs(v2),abs(v3)));                       // abs mandatory
sum = (((v0+v1)+v2)+v3);
vp[0..3] = subgroupShuffleXor(v[0..3], 1u);
mx = max(mx, max(max(abs(vp0),abs(vp1)), max(abs(vp2),abs(vp3))));
sum += vp0; sum += vp1; sum += vp2; sum += vp3;                              // ascending dims
mx = max(mx, subgroupShuffleXor(mx,2u));  sum += subgroupShuffleXor(sum,2u);  // 16 dims
mx = max(mx, subgroupShuffleXor(mx,4u));  sum += subgroupShuffleXor(sum,4u);  // 32 dims
dx = mx/127.0; inv = dx > 0.0 ? 1.0/dx : 0.0;
q[i] = clamp(int(round(v[i]*inv)), -127,127); q[4+i] = clamp(int(round(vp[i]*inv)), -127,127);
if ((tx&1)==0) { U32(dst+8*part) = pack4(q0..q3); U32(dst+8*part+4) = pack4(q4..q7); }
if ((tx&7)==0) { F32(dst+32) = dx; F32(dst+36) = sum; }
```

Do not reassociate `sum` (folding `vp0..vp3` into the same accumulator **before** XOR 2 is required
for byte identity with `situ_q8.comp`'s 4-lane XOR 1→2 tree). No `isnan` guard, no fixed `mx`; zero
blocks get `inv=0`, `q=0`. `tok >= g_n_tok` is group-uniform (`tx^1/2/4` stay inside the 16-lane group).
No epilogue LDS.

## 5. Replay key — widen to u32

Live bits: 0,2,3,4,5..10, 12,13,14; bit 11 is the reverted RAW128 attempt (stay unused); bit 15 is
reserved for ROI #17 (`ARM_PF_DOT4`). Mechanical widening, no disk format change:

- `K.arms: u16 → u32`, `arms_for() -> Result<u32>` / `let mut a = 0u32`, `record_into(..., arms: u32, ...)`,
  both call sites, `Cache::cache` key tuple slot `(usize, bool, bool, bool, u32, bool, bool, u16)`,
  all `ARM_*` constants `u16 → u32`. Bit masks and `nrun: u16` need no change; `dspark.rs`'s `arms: 0` infers.
- `const ARM_GU_FUSE_Q8: u32 = 1 << 16;` and in `arms_for`: `if gu_fuse_q8_arm(k)? { a |= ARM_GU_FUSE_Q8; }`.
- `segment_cb`'s `kp` and `record_into`'s local `k` re-evaluate the same helper, so bit and fused dispatch agree.

## 6. Non-vacuous selftest (`selftest --filter gu_fuse_q8`)

Add `gu_fuse_q8_check(g, arena, tabs, model)`, register next to the `situ_q8` filter; dispatch real pipes:

1. `fmt == 9` gate_up tensor, real `K=2304`, `rows=2ff=2304`, `nex >= 2`; canonical weights plus the
   `soa_repack` twin (`selftest.rs:2810` pattern) so both formats run.
2. One `plist`/`items` shared by both arms: 2 experts × (one full 64-token item + one 32-token partial)
   → ≥2 items/expert with `count == cap`; `items[1]=18`, `[2]=item_count`, `[3]=1`. `tick=[nb,1,nb,0]`,
   `beta=0.7`, `lb=0.5`, nonzero per-expert scale.
3. Quantize one random `x` to `xq_in` via `x_quant.comp` once. Reference: `gemm_mmq` v4+LUT
   `[9,1,16,4,32,1,1,1,0,1,soa]` → `gu_ref` f32 (`M=2ff`), then `situ_q8` `[144]` → reference Q8_1 bytes.
4. Fused: `gemm_gu_situ_q8`, the same 11-word v4 spec, `p.M=ff`, `p.x=xq_in`, `p.y=xq_fused` scratch
   (`pairs·36·40`), `F=ff`.
5. Gate: `byte_diff(xq_ref, xq_fused) == 0` over all bytes (print first differing block). Run the v4
   down GEMM on both byte streams (`xq_pre=true`) and require 0 f32 bit-diffs. Catches both epilogue and
   `xq_src` wiring. Assert push length 124 B and pipe existence; leave `gemm_mmq_check` / `situ_q8_check` untouched.

## 7. Verification order (no GPU run in this planning pass)

1. `cargo check`; `glslc`/`spirv-val`; `RADV_DEBUG=shaders,shaderstats`: LDS **28,672 B** (same as shipped
   `gemm_mmq`), **2 WGs/CU**, ≤128 VGPR, 0 spills, both `pipe`/`pipe_w32`; compare the fused K-loop
   barrier count against shipped — any extra barrier or decode instruction is a reject.
2. `--filter gemm_mmq` unchanged (RAW128 absence, canonical/SoA); `--filter gu_fuse_q8` → 0 byte diffs;
   `--filter situ_q8` unchanged.
3. Full model: KL/top-1 ≤2.9e-4, 32k `spec-check` 0 mismatches, `spec-check 0,1,3,7`, `n=1/4/8` decode benches unchanged.
4. `AUX_PROF=1`: `gemm_gate_up` and `situ_q8` labels gone, `gemm_down` unchanged, explicit `x_quant`
   present. Quiet-card paired A/B at n=2048/4096 vs shipped v4+LUT + `situ_q8`: accept only −25…−45 ms
   net with byte-exact Q8_1. Never retry RAW128 (+48 ms), 128-K records, or `RAW=0` (+54 ms).

## 8. Change checklist

- `engine/shaders/gemm_gu_situ_q8.comp` (new: verbatim v4+LUT 256-K fork + pinned `uint m0 = gx * 64u;` + `row_addr` split + shipped f32 epilogue `gemm_mmq.comp:501-516` fully deleted/replaced by fused SiTU + 40-B Q8_1 writes to `b.act`).
- `engine/src/engine.rs`: `gu_fuse_q8_on`, `gu_fuse_q8_arm`, `arms u32` widening + all sites,
  `ARM_GU_FUSE_Q8=1<<16`, `gemm_moe` `xq_src` parameter + callers, fused branch (explicit `x_quant`,
  dispatch to `b.act`, `dn_xq`, down `xq_src=b.act`), `gu_tiles=18`, host asserts.
- `engine/src/selftest.rs`: `gu_fuse_q8_check` + filter registration.
- No repository file was edited by this planning pass; only this scratch blueprint was updated.
