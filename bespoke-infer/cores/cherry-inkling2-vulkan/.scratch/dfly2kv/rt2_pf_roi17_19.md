# Red-Team Pass 2 — ROI #17 (`attn_pf` int8 dot4) and ROI #19 (fused gate+up→SiTU→Q8_1)

Target: `spec_pf_roi17_19.md` (rev. after rt1) vs `bespoke-infer/cores/cherry-inkling2-vulkan/`.
Read-only: no repo file edited, no GPU binary run. Evidence labels: `[M]` source/measurement read,
`[I]` arithmetic projection. Line numbers drift (the engine is being edited concurrently); symbol
names are authoritative.

Scope of this pass (as commissioned): hardware feasibility, ABI/spec-word wiring, replay/state,
and test vacuity. The 7-word/13-word spec arrays, the KVarN N=8 offset fold, the 64-K record
offsets, the Q8_1 byte contract and the replay bits are all **verified correct** — see §3.

---

## ROI #17 — attn_pf dot4

### B1 — BLOCKER: `v_dot4_i32_i8` cannot implement the PV outer product; eq (2)/(4) are mathematically wrong

`dotPacked4x8EXT(a,b)` is a *reduction*: `Σ_{i<4} a_i·b_i` (`gemm_mmq.comp` `dots_jg`). QK is a
reduction over channels, so eq (1)/(3) are sound. PV is **not**: `acc[c] += p_t·V[t][c]` for each of
4 separate channels. §17.1 eq (2)

```
acc_c += Cv_c · [ sW·Σ_t dotPacked4x8EXT(rep4(w8_t), Vu[t][w]) + beta_v[q] ]
```

with `Vu[t][w]` = the 4 channel codes (packed exactly like `Ku`, per §17.2 "same `sidx` mapping")
computes `w8_t·(v0+v1+v2+v3)` and adds **one number** to the accumulator — i.e. it adds the channel
sum to every channel. Same defect in eq (4) (`dotPacked4x8EXT(rep4(p8_t), Vu[t][w])`). Result: the
attention output is a per-block scalar smeared over 32 dims; the f32 CPU mirror (`selftest.rs`
`pf_case`) fails immediately, and no amount of band-widening hides it.

The only layout that makes PV a dot *is*: transpose V in LDS so one word holds **4 keys** of one
channel — `Vd[c][k4] = pack4(v[k0..k0+3][c])`, `pp[k4] = pack4(p[k0..k0+3])`, then
`dotPacked4x8EXT(pp, Vd[c])` = `Σ_{4 keys} p·v` for channel `c` (4 MAC/instr, 8 dot4/lane/key —
the same count §17.1 assumed). Consequences the spec does not account for:

1. The staging mapping must change. Today one thread owns one (key, 8-dim group)
   (`attn_pf.comp:145-203`), which is the *only* mapping `kvn_codes8`/`kv_row8` support. Building a
   4-key word per channel needs a cross-thread transpose (4 staging threads' codes) — an extra LDS
   round trip or a shuffle pass, i.e. materially more staging ALU than §17.1 implies.
2. **The per-(key,slice) scale `sV[t][sl]` (eq 4) becomes unfactorable**: one dot word mixes 4 keys
   with 4 different scales. PV-int8 then needs a *shared* scale over the 4 keys (max over 4 keys ×
   32 dims), which is a strictly coarser quantizer than the K path — and a second quantizer the
   selftest mirror must model.
3. `VOFF`/`beta_v` still fold correctly (all 4 keys share the code offset), so only the scale
   coarsening is new.

Recommendation: land **QK-only dot4** (verified sound), keep PV f32, and restate the target. Per
lane per key: baseline 8 vec4 dots ≈ 32 instr + 8 fma ≈ 32 instr (`attn_pf.comp:246-278`); QK-only
is 8 dot4 + 7 iadd + 1 cvt + 2 mul ≈ 18. Expected ≈ 1.6–1.9×, not the 2.5× in §17.0/§17.5 (the
103→40 ms projection assumed both phases).

### B2 — BLOCKER: `Qa` / `Qa8` are 4× undersized (per-lane private data modelled as per-query)

Four lanes share a query (`sl = t&3`) and each lane owns 32 *different* dims. `qa[q][h][w]` is that
lane's 8 packed words, so it is indexed **[query][half][lane][word]**. The spec sizes
`Qa int[63][2][8] = 4032 B` (§17.2) and the fallback `Qa8[63][8] int = 2016 B` (§17.3) — both hold
one lane's slice only. Correct size is `[63][2][4][8] = 16,128 B` (or 8,064 B for SWA).

Also note the spec's own arithmetic is internally inconsistent: `mxq[q][h]` is written as
`max_c |q_c·Ak_c|` over "the lane's 32 dims" yet `inv_s`/`beta_q` are single per-(query,half)
scalars consumed *after* the XOR-1/2 lane sum (§17.1 eq 1, §17.3 step 3). That only works if the
max is over all 128 dims (a 4-lane XOR reduction at quantize time); the spec spells the shuffle out
for the SWA staging case (§17.1 "reduce max over the 4 groups … `subgroupShuffleXor(mx,1/2)`") but
not for the Full preamble. As written, a faithful implementation produces per-lane scales with one
shared beta → wrong logits.

Cheapest correct fix: keep `qa`/`qs` **in registers** (they are per-lane private, written and read
by the same lane — LDS buys nothing and costs a 4× array). Cost 8 VGPR per half.

### B3 — BLOCKER: there is no compile-time "Full build" vs "SWA build"; the union LDS blows the 28 KiB gate

§17.2 declares two builds ("Full … 25,624 B", "SWA … 24,740 B") and dead-strips `Qa` from SWA /
`P8` from Full "at compile time". `attn_pf.comp` has **no `window`/kind specialization constant** —
`p.window` is a push value and the pipeline is keyed only on `[KQ,VQ,KVB,VVB,FP16,SRC32,(DOT4)]`
(`engine.rs:4229-4236`). One pipeline must serve SWA and full visits, and one slot's pool format can
be KVarN while the visit is SWA (`sealed = base` at `attn_pf.comp:105`, so `kpos < sealed` pool keys
still take the `kvn_fmt` branch). Therefore the single pipeline needs `Qa ∪ P8/Ps ∪ AV/BV ∪ Kscl/Vscl`
simultaneously:

| variant | bytes | WGs/CU by LDS (64 KiB) |
|---|---:|---:|
| spec's own array sizes, one pipeline (25,624 + 4,284 P8/Ps) | **29,908** | 2 (violates its own ≤28 KiB gate) |
| + correctly sized LDS `Qa` (B2) | **42,068** | **1** |
| qa in registers, keep `P8/Ps`, add missing `Ck[16]` | **25,940** | 2 |
| qa in registers, drop `P8/Ps` (m4) → 21,656, + `Ck` | **21,656** | **3** |

Note also that `Kscl/Vscl` and `AV/BV` are *both* needed by the same visit for a KVarN-pool SWA
slot (KVarN key → eq 2 path, ring key → eq 4 path), so the "SWA build has no AV/BV" line is wrong
independently of the build-fiction.

Also: the SWA figure "25,624 − 5040 − 128 + 4284 = 24,740" adds 4,284 B but labels it `Tb`; `Tb` is
already in both sums (`float[63][17] = 4284`). The 4,284 that is actually being added is `P8+Ps`,
which §17.2 says Full does not have. The total happens to be right; the sentence is not.

### M1 — MAJOR: the DOT4 pipeline is never exercised by any test; gate 2 is vacuous

Three `attn_pf` pipeline creation sites exist, the spec names one:

| site | spec words |
|---|---|
| `engine.rs:4229-4236` `g.pipe("attn_pf", &pspec)` | 6 |
| `engine.rs:4234` **`g.pipe_w32("attn_pf", &pspec)`** | 6 (not mentioned) |
| `selftest.rs:5174` `g.pipe("attn_pf", &[f.kf, f.vf, f.kbf, f.vbf, attn_pf_f16(), src32 as u32])` | 6 (**not mentioned**) |

A specialization constant that is simply not supplied keeps its GLSL default, so
`selftest --filter attn_pf` builds the **legacy** shader (`DOT4=0`) and every existing mirror keeps
passing while the new code path is dead. §17.5 gate 2 ("two CPU mirrors … held to 1e-3/2e-3") is
therefore unsatisfiable as written: `pf_case` has no way to select the DOT4 pipe and no quantized
mirror. Fix: add a `dot4: bool` parameter to `pf_case` (7-word spec, `pipe`/`pipe_w32` on the new
shader name) and a second mirror of eq (1)/(3) (integer codes, `KOFF` fold, zero-scale guards).
Also: the existing KVarN loop covers fmts `[12,14,15,16,18]` only (`selftest.rs:6218`) — the
generic windowed `kvn_codes8` path (N = 2,3,7) has no **N=3 (13)** and **N=7 (17)** case; §17.5's
"N=2,3,4,5,6,7,8 pools" is correct and requires adding 13/17. KVarN-K/non-KVarN-V mixes are also
untested (existing pairs are `(1,1)…(2,6)`, KVarN uses `nf/nf`).

### M2 — MAJOR: "VGPR ≤ 80 → 2 WGs/CU" is not a valid threshold, and the spec's own SWA budget is 77

Two mutually inconsistent occupancy models are in the repo:
`prefill_audit_attn.md:72` ("256 VGPR/SIMD32 → 128 VGPR = 8 waves/CU = exactly one 256-thread WG")
plus its own line 116 ("dropping to 2 WGs/CU needs **≤64** VGPRs"), versus
`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-prefill-playbook.md:229` ("128 KiB VGPR file per SIMD32 = 1024
dwords × 32 lanes"). Under the first model a 256-thread WG at 80 VGPR is **still 1 WG/CU**; under
the second it is 4. §17.3 adopts "≤80" (audit line 225-226 wording) while its own SWA phase table
sums to **77**, and the audit's line 116 calls that unreachable. Net: even if gate 1 passes at 68–79
VGPR, the headline "the per-block `barrier()` drains stop" is unproven and the 2.5× target has no
basis. Fix: gate on a measured resident-WG count (`shaderstats` Max Waves, or a grid-scaling probe
at fixed work), not on a VGPR proxy; state the register file size used.

### M3 — MAJOR: `attn_pf_dot4_w32` cannot exist as a pipeline name; the wave choice keys on `FP16`

`spirv::get(name)` matches **`shaders/*.comp` file stems** and `panic!("no shader {name}")`
otherwise (`engine/build.rs`). The wave32 twin is selected by `pipe_w32` on the **same** name
(`engine.rs:4234`), never by a suffixed name. The spec's "New pipe names `attn_pf_dot4` /
`attn_pf_dot4_w32`" needs either a second `.comp` file or (matching repo convention) one
`attn_pf_dot4` used by both `pipe` and `pipe_w32`.

Second half of the same defect: the dispatch's subgroup choice is
`if attn_pf_f16() != 0 && g.supports_w32() && CHERRY_ATTN_PF_W64 unset { pipe_w32 } else { pipe }`.
`DOT4=1` forces `FP16=0`, so the DOT4 arm always takes **wave64** and any w32 twin is unreachable
unless this predicate gains a DOT4 case. That matters: wave32 measured 1.208× @4k / 1.188× @16k on
this kernel (`engine.rs:4229` comment) — leaving it on the table is a ~20 % swing against the
§17.0 target, and gate 1's "gate both wave64 and (if used) wave32 twins" is unfalsifiable as
written.

### M4 — MAJOR: the KVarN staging rewrite is unspecified, and `Ck[16]` is missing from the LDS table

§17.1 says "no per-key scale and no dequant in the dot loop" and that `Ku/Vu` hold raw codes, but
the staging contract is not stated. Today the thread calls `kvn_unpack8` (`attn_pf.comp:178`), which
already applies `Ak/Bk/Ck` and returns **f32**; re-quantizing that f32 is a second (lossy, pointless)
quantization. The DOT4 build must switch the staging to `kvn_codes8` + `kvn_codes_q`
(`kv.glsl:221,250`) + `pack4`, which is exactly the split the repo already made for `attn3`. Spell
it out; the SWA path keeps the dequant-then-requantize form (correct there, since the source is
f16/f32 cells).

Missing array: the Full score path needs the per-key row scalar `Ck_t` (`attn_pf.comp:163`) and
`Av/Bv` per key after the codes-only staging. `AV/BV float[16]` is in the table; **`Ck[16]` is
not** (+64 B, and it needs a defined staging owner — the key's group-0 thread).

### m1 — MINOR: `Ks/Vs` must be *write*-guarded, not only re-sized

Sizing `shared vec4 Ks[DOT4!=0u ? 1u : KB][…]` while `attn_pf.comp:204` still writes it under
`if (FP16 == 0u)` is an out-of-bounds LDS store at runtime index `key`/`sidx()` — ACO cannot prove
the index dead. The write guard must become `FP16 == 0u && DOT4 == 0u`; the spec only mentions the
declaration.

### m2 — MINOR: §17.3 step 1 contradicts §17.1 for the Full path

Step 1 says "per segment: load q, quantize to `qa/sq` … barrier". For Full, `qa`/`qs`/`beta_q`
depend on `Ak[h]`/`Bk[h]`, which are only staged *inside* the key loop (per tile half). §17.1 is
right ("computed when the tile axis changes"); the skeleton would read stale `AKS`. The
"quantize preamble ~64 VGPR" phase budget inherits the same error.

### m3 — MINOR: the bias fallback values are misdescribed

"The existing `-1e30` / zero bias path": the code writes `-1e30` only into `sc[]` for out-of-window
keys (`attn_pf.comp:262`); `Tb` gets `acc0 - snk` for `kpos <= pos` (with `acc0 = 0` when
`dist >= extent`, i.e. `-snk`, not 0) and `0.0` for `kpos > pos` (`:216-230`). The quantized path must
reproduce `-snk`, and must gate the `relb8/relbs` read on `dist < p.extent` (the table has
`extent+1` entries; `dist == extent` must not read it).

### m4 — MINOR (free win the spec misses): `sP ≡ 1/127`; `P8/Ps` is unnecessary

After the rescale `m = m_blk` and `m_blk` is the max over **valid** keys only, so the arg-max key
gets `pp = exp2(0) = 1.0` exactly. Hence `max_t p_t = 1` and the PV scale is the compile-time
constant `sP = 1/127`; `p8_t = round(p_t·127) ∈ [0,127]` needs no first exp-only pass and no LDS
array. That deletes `P8+Ps` (4,284 B — the difference between 2 and 3 WGs/CU in B3) and the
"exp2 twice" hazard. (`p_t` ≤ 1 always, so `p8` cannot exceed i8.)

### m5 — MINOR: `extent` is a push value, not 1024

`p.extent` = `hp.extent` (`engine.rs:4309`); the precomputed table must be `extent+1` entries
(20,500 B at 1024, per §17.4 — correct only for this model). Assert or size from `hp.extent`.

---

## ROI #19 — fused gate+up → SiTU → Q8_1

### B1 — BLOCKER: the fused shader reads and writes `b.xq` — input/output aliasing inside one dispatch

The gate_up GEMM's input XQ is `b.xq` (`gemm_moe`: `x_quant(rec, x, b.xq.addr, …)` then
`push.p(if xq { b.xq.addr } else { x })`, `engine.rs:2825-2860`). §19.5 sets `p.y = b.xq.addr` for
the Q8_1 output. Numbers (`D = 2304`, `ff = 1152`, `top_k = 8`, NMAX 2048):

- input: `n · (K/32) · 40 = n · 72 · 40 = n·2,880 B` (5,898,240 B at n = 2048)
- output: `n · top_k · (ff/32) · 40 = n·8·36·40 = n·11,520 B` (23,592,960 B at n = 2048)
- `b.xq.bytes = 2048 · 8 · 36 · 40 = 23,592,960` (`engine.rs:1882`, the MoE term is the max)

So the output region *contains* the whole input region and is 4× longer. WG (gx,gy) writes token
T's 36 blocks at `T·11,520` while another WG (gx',gy') still needs tokens `≈T/4` input blocks at
`t·2,880`; no intra-kernel ordering exists. `situ_q8` is safe today only because it reads `b.gu`, not
`b.xq`. Fixes (any one): (a) write the output into **`b.gu`** (dead in the fused arm, 151 MB
allocated, `gemm_moe` needs the xq pointer parameterized for the down call); (b) grow `b.xq` by
`n·2,880` (+5.9 MB, i.e. +25 %) and offset the output; (c) `XQ=0` on the fused tile and quantize the
input on the fly — numerically identical (`stage_x` == `x_quant` byte-for-byte per the code
comments) but re-quantizes each token once per row tile (×18). The spec's "**No VRAM growth**"
(§19.5) is false for (b) and its push list does not distinguish input-xq from output-xq at all.

### B2 — BLOCKER: the arm predicate reads `moe_dn()`; under `CHERRY_MOE_TN128=1` it silently writes half the blocks

§19.5 gates on `tn ∈ {64,128}` from `moe_dn()`. The fused dispatch *replaces the gate_up GEMM*, so
the governing tile is `moe_gu()`: with `CHERRY_MOE_TN128=1` (`engine.rs` `moe_tn128`/`moe_gu`),
`moe_gu().0 = 128`, `moe_route` builds **128-token items**, and a TN=64 fused shader computes only
tokens 0..63 of each item — tokens 64..127 of every item keep stale/garbage Q8_1 blocks, and
`gemm_moe(down)` consumes them (`moe_dn().0` is also 128 there). Gate the arm on
`moe_gu().0 == 64 && moe_gu().1 == 16`, or fix the fused tile to `TN = moe_gu().0`.
(`CHERRY_ATTN_PF_F16`-style "explicit opt-in fails boot" is not applicable: this one produces wrong
numbers, not a load failure.)

### M1 — MAJOR: LDS is 18,432 B, not 13,824 B → **3** WGs/CU, not 4

`Wi` and `Ws` are declared **per half** and both halves are resident (§19.1 option B: one row pair's
`Wi/Ws` for gate *and* up, `BUF=2`). The table counts one half each
(`Wi_g + Wi_u = 4096 B`, `Ws_g + Ws_u = 512 B`), but with `TM=64`, `K4=8` (`gemm_mmq_v5.comp:31-35`):

| array | spec | actual |
|---|---:|---:|
| `Wi_g[2][8][64] + Wi_u[2][8][64]` | 4,096 | **8,192** |
| `Ws_g[2][1][64] + Ws_u[2][1][64]` | 512 | **1,024** |
| `Xi[2][8][64] + Xs[2][64]` | 4,608 | 4,608 |
| `WT[384] + SM[256]` | 2,560 | 2,560 |
| `RW64[64][7] + RMIS[64]` | 2,048 | 2,048 |
| **total** | **13,824** | **18,432** |

`3 × 18,432 = 55,296 ≤ 65,536`; `4 × 18,432 = 73,728 > 65,536`. So the fused tile is **3 WGs/CU**
(LDS-bound), the same bracket as the unfused 64-K plan, and the "13,824 B (4 WGs/CU!)" headline —
which the whole §19.2 justification rests on — is off by exactly one residency step. It only reaches
4 WGs with `BUF=1` for `Wi` (14,336 B), which forfeits stage/dot overlap. Register-side, `~100–112
VGPR × 256 threads` is 1 WG/CU under the audit's model and 4 under the playbook's — see ROI #17 M2;
the gate must measure residency rather than infer it from LDS.

### M2 — MAJOR: "`moe_gu_rows()` must report 64" is wrong and produces a 36-tile grid

`moe_route`'s grid.x **is** `(2·ff).div_ceil(moe_gu_rows(gu))` (`engine.rs:4642`), stored into
`items[1]` and consumed as the indirect dispatch x (`moe_route.comp:4,35`). The fused shader covers
`ff = 1152` gate rows with `TM = 64` → grid.x must be **18**. Reporting 64 makes it **36** (tiles
18..35 then either no-op on `m0 >= p.M` or, worse, read up-rows past `2·ff`). Build the fused grid as
`ff.div_ceil(64)` and leave `moe_gu_rows` returning 128 for this arm — or pass `M = ff` and
document it (the spec never states what `p.M` is for the fused push; v4 dispatches with `M = 2·ff`).

Corollary: §19.5's "changes the indirect grid's row-tile count (36 → 18)" is wrong on its own
baseline — the shipped gate_up is `TM = 128` → `2304/128 = 18`, i.e. **18 → 18**. The replay bit is
still justified (the dispatch *set* changes: gate_up + situ_q8 → one fused GEMM), but the stated
reason is not.

### M3 — MAJOR: 64-K records are dominated by rt2's 128-K Plan B here too

rt2 `MAJ-2`/`MAJ-3` established (and this pass confirms the mechanics against
`gemm_mmq.comp` `raw_load`/`stage`) that 64-K records collapse the prefetch distance 7 tiles → 1 and
quadruple commits. For the fused tile:

| | LDS (RW+RMIS) | commits / 256-K | prefetch distance | WGs/CU |
|---|---:|---:|---:|---:|
| shipped 98-B | 6,656 | 1 | 7 tiles | 2 |
| **64-K (spec §19.1.1)** | 2,048 | 4 | 1 tile | 3 (18,432 total) |
| **128-K** | 3,584 | 2 | 4 tiles | **3 (19,968 total)** |

128-K costs +1,536 B (record = `d` 2 B + qs 32 B + aux 16 B = 50 B → 13 words, qs at
`2+32q`/`32q`, aux at `66+16q`/`64+16q`, `ib4 = (k0>>5)&3`, commit at `(k0&127)==96`) and stays in
the same 3-WG bracket. Since §19.7 itself fears "the barriers outweigh the LDS win", shipping the
*worse* barrier/load variant as the recommended primary is a ranking inversion. §19.1.1 also omits
`rpre` double-buffering across records (rt2 MAJ-2) — without it DRAM latency is exposed for the
first time in this kernel.

*(Verified correct in §19.1.1: `d` at the superblock base `row + sb·98`, qs at `2+16q` canonical /
`16q` SOA, aux at `66+8q` / `64+8q`, `q0 = SOA ? 4 : RMIS+2`, `ib64 = kb&1`,
`aux = rb32(r,q0+16+4·ib64)`, `qq = rb16(r,q0+8·ib64+2l)`, all offsets even and ≤ 27
(`RWW64 = 7`). The previous "beyond its 28 B" class of bug is gone.)*

### M4 — MAJOR: the byte-compare gate cannot be satisfied by the existing fixture

- `situ_q8_check` (`selftest.rs:1390+`) compares **situ_q8 against itself** at WGS 256 vs 144. It has
  no f32/Q8_1 reference and no gemm path; it cannot validate a new writer.
- `gemm_mmq_check` uses `nb = 80`, `nex = 4` → 20 pairs/expert with `cap = 64/128`, i.e. **exactly
  one item per expert and never `count == cap`** (rt2 MAJ-4). Every item-shape/grid question the
  fused arm raises (multiple items, full items, `token_row` from `list`) is outside its coverage,
  and its gate is rel-L2 (`ok = bad == 0 && rel <= 1e-2`), never bytes.

§19.6 gate 2 therefore needs new test scaffolding (≥ 2 items/expert, a full item, and a
`gemm_moe(gate_up) → situ_q8` reference run over the same `b.xq` bytes), not "the selftest fixture".

### M5 — MAJOR: fork source is the wrong arm; the byte-equality premise is unmeasured

The shipped IQ3 gate_up is `gemm_mmq.comp` (v4+LUT): `engine.rs` `v5 = mmq && mmq_v5() && (t.fmt != 9
|| a256 || tn == 128)` → **false** for fmt 9 / tn 64 / A256 off, and `moe_gu_a256` is opt-in
(`CHERRY_A256`). §19.1's forked path (`v5, RM=4, TK=32, RAW=1`) is a configuration that never runs
in production; the measured byte-exact comparison in the repo (80/80) is for the **A256 RAW=0** arm,
not v5 RAW=1. The gate in §19.6 happens to compare against the right thing (v4+LUT), so this is
recoverable — but the fork should be from v4's shape (or v5 at `RM=8/TM=128/TK=32/RAW=1` for the
unfused A/B) and the spec must state that v5's RAW=1 IQ3 `stage()` is byte-identical to v4's
(it appears to be: same `q0`/aux/qq formulas at `gemm_mmq_v5.comp:305-330`), otherwise gate 2 fails
for a reason unrelated to the fusion.

### m1 — MINOR: `RAWCS` lives at two different ids in the two documents

`spec_pf_gemm_occupancy.md` §2.1 puts `RAWCS` at `constant_id = 11` in **gemm_mmq.comp** (v4 has
ids 0..10, so 11 is free ✓). §19.1 puts it at `constant_id = 12` in the **fused** shader (v5 ids
0..11 ✓). Both are individually correct; §19.1 should say explicitly that `CHERRY_MMQ_RAWCS=1`
(the unfused A/B) is a *different* pipeline/spec than the fused arm's `RAWCS`.

### m2 — MINOR: verified byte-exactness of the epilogue (no action) — but keep the exact add order

Checked against `situ_q8.comp:40-68` and `x_quant.comp:36-52`:

- 40-B layout ✓ (8 i8 words, `dx` at +32, `sum` at +36), store offset `4·dim` ✓, `blk` and the
  gate-side block index for the up half ✓, `token_row = list[g_off+tok]` ✓ (situ_q8's `pair`).
- `abs` max ✓ (spec's B4 fix landed), `dx = mx/127`, `inv = dx>0 ? 1/dx : 0` ✓.
- **Sum tree is byte-identical**, which is the non-obvious part: situ_q8 uses 4 lanes × 8 dims with
  XOR 1 → 2 (`A0+A1)+(A2+A3)` per 8-dim sequential sums; the fused 8-thread XOR 1 → 2 → 4 form
  reproduces the *same* tree **only because** `sum += vp0..vp3` is folded into the same accumulator
  before XOR 2 (sequential over dims 8p..8p+7). Any reordering (`sum = (own8) + (partner8)`) breaks
  it. Keep §19.4's literal statement order.
- Thread-group uniformity ✓: `tx^1`, `tx^2`, `tx^4` stay inside the 16-lane `tx` block, and
  `tok = jg·64 + ty·4 + j` is identical across the 8 threads of a block, so the `tok >= g_n_tok`
  guard is group-uniform (no divergence in the shuffle).
- `situ_act(g_acc·sc, …)` with `acc = 0` ✓ matches `situ.comp`/`situ_q8` semantics (`sc` = per-expert
  scale from `p.scale`, `b.ones` when the model has no `ffn_gate_up_exps.scale`, `gemm_moe` push).

---

## 3. Verified-correct items (no change needed)

1. **7-word `attn_pf` spec array**: `[sp0,sp1,sp2,sp3,0,src32,1]` with `DOT4` at `constant_id = 6`
   is right — `kv.glsl` owns ids 0–3, `attn_pf.comp:27` has 4 (`FP16`), `:31` has 5 (`SRC32`), `sp`
   is `[kf,vf,kbf,vbf]` (`engine.rs:1281`). Id 5 is not reused. Order matches the declaration.
2. **Replay bit `ARM_PF_DOT4 = 1 << 15`**: live bits are 0..10 only (`ARM_ROUTER_GEMV1 = 1<<4` …
   `ARM_QSAK_LDS = 1<<10`, plus bare bit 0 and bits 2/3/8 used inline in `arms_for`), 11–15 free;
   `arms` is `u16` through the CB key. `1<<15` is available and the "env-static + KV-format only"
   argument matches `ARM_PF_NO_KVQ`'s precedent.
3. **KVarN formats/N=8 fold**: `kv_nbits(f) = f - 10` → 12..18 = 2..8 ✓; N=8 codes are *unsigned*
   `u ∈ [0,255]`, dim `8l+j` at byte `j` (`kv.glsl:221-247`) — same little-endian 4-dim packing as
   `pack4`/`dotPacked4x8EXT` ✓; `pack4(int(u)-128)` is the byte pattern of `u ^ 0x80`, i.e. signed
   `u-128` ✓; and `β = Σ_c q_c·(Bk_c + KOFF·Ak_c)` is algebraically exact because
   `s·Σ qa(u-KOFF) + KOFF·Σ q_c Ak_c = Σ q_c Ak_c u`. N ≤ 7 codes (incl. the N=5/6 split bitplanes
   and the N=2,3,7 windowed path) are zero-extendable into signed i8 ✓.
4. **In-batch SRC32 (ROI #7) does not interact badly with DOT4**: `SRC32` only swaps the *source*
   of the dequantized `v[8]` (f32 rows instead of f16 cells, `attn_pf.comp:190-201`); the SWA-style
   i8 quantizer sits after the decode and is source-agnostic. `pspec` keeps `src32` in slot 5 ✓.
   (Note only: the pair (KVarN K, non-KVarN V) and vice versa is legal via `kvf.spec` and would mix
   the eq-1 and eq-4 paths; untested.)
5. **SWA f16→i8 staging overhead** is comfortably net-negative: +~44 ALU + 2 shuffles per 8-dim
   staging task (`abs`×8, max×7, 1 div, 8 mul/round/clamp, 2 pack) × 2 tasks/thread/block ≈ +88
   ALU per thread per 16 keys, against −24 instr per key per query-lane in the QK loop alone
   (−384/thread/block). LDS write traffic drops 32 B → 8 B per task.
6. **13-word ROI #19 spec** `[FMT=9,MOE=1,TX=16,RN=4,TK=32,KS=1,WSKIP,RAW=1,KO,XQ=1,RM=4,SOA,RAWCS=1]`
   matches v5's ids 0–11 exactly (verified against `gemm_mmq_v5.comp:10-21`) with `RAWCS` at 12;
   `RAW` is present. `p.acc = 0`, `p.y = xq output` is the open B1 item.
7. **b.xq / decode `Q4_PF_MAX`**: the entry assert is the same one situ_q8 already uses
   (`engine.rs:4674`), the buffer is exactly the output size (`engine.rs:1882`), the `attn_merge`
   o-region at `Q4_PF_MAX = 69,120` (`D = 2304`) already sits inside the prefill xq region today,
   and the fused arm is prefill-gated. No *new* decode hazard — the only xq problem is B1 (prefill
   input aliasing).

---

## 4. Sequencing recommendation

1. Fix ROI #17 B1 (drop PV-int8 or design the transposed 4-key staging + shared PV scale), B2
   (qa in registers), B3 (single-pipeline LDS, drop `P8/Ps` via `sP ≡ 1/127`) — then re-derive the
   LDS/VGPR gates and the expected gain (~1.7×, not 2.5×) before writing any shader.
2. Fix ROI #19 B1 (output buffer) and B2 (predicate) before the shader, since both change the push
   ABI and the arm predicate.
3. Adopt 128-K records and `rpre` double-buffering for the fused tile (M3).
4. Only then implement the epilogue (§19.4 is byte-exact as specified) and the QK dot4 (§17.1
   eq 1/3 are sound); wire `pf_case`/`gemm_mmq_check` to actually select the new pipelines (M1/M4)
   or the gates measure the old kernels.
