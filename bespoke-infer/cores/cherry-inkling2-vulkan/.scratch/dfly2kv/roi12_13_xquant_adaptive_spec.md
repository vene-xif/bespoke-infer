# Wave-3 ROI #12 + ROI #13 — implementation-ready spec

**Status:** implementation-ready spec, Rev 1 (2026-12-01). Read-only design pass: no repo file was edited by this task.
**Target:** `bespoke-infer/cores/cherry-inkling2-vulkan` (`engine/`, `src/`) on CHERRY / RX 6900 XT (`gfx1030`).

- **ROI #12** — fuse `x_quant` into the norm producers: remove **153 `x_quant` dispatches + 153 explicit
  barrier epochs per step** (audit figure, **0.335 ms/step** GPU) by emitting identical `Q8_1` blocks in the
  producer's epilogue. Verdict up front: **only `rmsnorm.comp` and the wave64 `mix_b.comp` qualify**;
  `ctrl_post_w4.comp` does **not** (§3.3). `mix_b_32.comp` also does not (§3.4).
- **ROI #13** — replace the placeholder `UTIL_COST_DEFAULT` in `dspark.rs` with a curve measured on the live
  RX 6900 XT under the production bundle, and reconcile the `CHERRY_ADAPTIVE_W` value between the live shell
  config and the README/config (`0.60` vs `0.45`, §9.1).

**Conventions.** `file:line` anchors are against the tree read on 2026-12-01; symbols are primary (working tree
had concurrent edits, and the line numbers in the task prompt have drifted by ~14 lines: the task's
`engine.rs:1957-1970` is `x_quant` at `1971-1988` here, `2008-2027` is `q4_pf` at `2016-2047`, `3023-3027`
is `visit` at `3029+`, `4563` is `4561`). Re-read before implementing.

**Owner rules (binding).** Read `bespoke-infer/kernel-kb/index.md`, `hardware/gfx1030/*`, `deadends.md` before
writing a kernel; every attempt (including rejected ones) gets a `kernel-kb/records/` entry and an `engine/LOG.md`
entry; no optimization lands without the oracle; every trick is a ledger toggle with measured effects; flip a
default only after a paired A/B win. This spec ran **no GPU commands**, so all performance numbers below are
audit/recorded figures, not measurements made here; mark new findings `[INFERENCE]` until measured.

---

## 0. Ground truth and non-negotiables

| Item | Value / source |
|---|---|
| Device | RX 6900 XT, `gfx1030`, 80 CU, ~507 GB/s GDDR6, 128 MiB ILV, 16,368 MiB VRAM, RADV/RDNA2 wave64 (4 subgroups per 256-thread WG — `kernel-kb/hardware/gfx1030/subgroups.md`) |
| Model / bundle | `Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`; `D=2304` (9×256, 72×32, 288×8), `NMAX=2048`; `CHERRY_MMQ=1`, `CHERRY_ATTN_PF_F16=1`; `--qsa` v3t + `--ram-kv`; KVarN `kvarn_hi`; `CHERRY_QSA_K=1024`, `CHERRY_QSA_CACHE_MIB=256` (default, requires `--ram-kv`); `CHERRY_RESERVE_MIB=384` |
| ROI #12 baseline | 153 `x_quant` dispatches/step, **0.335 ms/step** GPU, n=1 grid `(2,1)` WGs (`K/32=72`, `div_ceil(64)=2`). Source: 2026-12-01 performance audit; not remeasured here |
| ROI #12 target | −0.25…−0.30 ms/step GPU, 153 dispatches → residual only (non-fusable paths), **0** CPU commands for the fused paths; bit-identical `Q8_1` bytes and greedy streams |
| ROI #13 baseline | `UTIL_COST_DEFAULT = [16.0, 19.5, 22.5, 25.5, 28.5, 31.5, 34.5, 37.5]` — explicitly a "placeholder … to be replaced with on-GPU calibration" (`dspark.rs:179-180`). Live config uses `CHERRY_ADAPTIVE_W="0.60"`; README and repo config say `0.45` |
| Gate order (each ROI) | G0 build + `spirv-val` + 0 spills → G1 selftest → G2 losslessness (`spec-check` / `spec-mt`, 0 mismatches) → G3 paired wall A/B → G4 kernel-kb record + LOG + ledger/default flip (separate commit) |
| Zero-regression | New kernel path behind `CHERRY_XQ_FUSE=1` (opt-in during development); default flip only on paired win. Flat/slower ⇒ leave opt-in and write a dead-end |
| Known dead ends (binding) | `deadends.md:33` single-pass fused mix is slower (batch-1 latency-bound); `:52` in-process env-arm sweeps without `AUX_NO_REPLAY=1` measure the first recorded arm — use fresh processes; `:65` FP16 packing on this card costs more than it saves; `kernel-kb/index.md:112` QSA cache payload/recorded-CB findings. Do not re-litigate |

**Common GPU harness.** Live service stopped, one GPU user, `flock /tmp/cherry-inkling2-gpu.lock`,
`AUX_PROF=0` for wall time (`AUX_PROF=1` bypasses the replay CB cache and inflates wall by ~3 ms — audit),
clock settled, `journalctl -k` watched for GPUVM faults / ring resets.

```bash
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
M=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf
QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin
DF2=/mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf
KV='full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16'
TOK=/mnt/dura/models/inkling2/g2/deep32768.tokens
systemctl --user stop inkling2-bespoke.service
trap 'systemctl --user start inkling2-bespoke.service' EXIT
```

Build/static gates used by both ROIs:

```bash
cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml   # 0 warnings
cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib
cd bespoke-infer/cores/cherry-inkling2-vulkan/engine
for s in x_quant.comp rmsnorm.comp mix_b.comp; do
  glslc -O --target-env=vulkan1.3 -Ishaders shaders/$s -o /tmp/$s.spv || exit 1
  spirv-val --target-env=vulkan1.3 --scalar-block-layout /tmp/$s.spv || exit 1
done
```

`RADV_DEBUG=shaderstats` on a representative decode run: **0 spills / 0 scratch** for every modified shader.

---

# PART 1 — ROI #12: fuse `x_quant` into norm producers

## 1. Where the 153 dispatches come from (verified call graph)

`K::x_quant` (`engine/src/engine.rs:1977-1988`) does:

```rust
ensure!(k % 32 == 0 && ldx % 32 == 0, ...);
ensure!(rows * (k / 32) * 40 <= self.c.bufs.xq.bytes, ...);
let p = self.g().pipe("x_quant", &[])?;
rec.barrier(self.g());                                   // 1983
rec.dispatch(self.g(), &p, &push, ((k/32).div_ceil(64) as u32, rows as u32, 1));
rec.barrier(self.g());                                   // 1986
```

`Rec::dispatch` (`gpu.rs:894-913`) already emits one full `VkMemoryBarrier` after an ungrouped dispatch; the
post `rec.barrier` at 1986 forces a **second** one before the next command. The pre-barrier at 1983 is a no-op
when pending is already set, so each `x_quant` call costs **one dispatch + one extra device epoch**. Comment at
1990-1994 is explicit: *"per-GEMM calls inside the group serialize the whole fan-out (1,392 barriers for a
4096-token batch)"*. The hoists `x_quant_pf` (1997-2014) and `q4_pf` (2016-2047) already reduced this from
per-GEMM to 1–3 per visit; **48 visits × ~3 + head/misc ≈ 153/step** remains.

Writers/consumers of the `b.xq` scratch (`engine.rs:1431`, size `(NMAX*D/32).max(NMAX*3072/32).max(NMAX*top_k*ff/32)*40`):

| Writer | Call site | Region | Reader |
|---|---|---|---|
| `x_quant_pf` (prefill) | `visit` `3118` | `base + i*stride`, `stride=n*(D/32)*40`, i=0..2; `base` shared when all norms equal | `gemm_prexq` / `gemm_mmq` `XQ=1` inside `L1071` |
| `q4_pf` (decode/verify) | `visit` `3122` | same 3 regions (mutually exclusive with prefill by gates) | `mmv7_q8_dot4`, `mmv7_q5_q6_dot4` via `mmv_l_q4(xq_pre)` |
| per-GEMM fallback | `gemm_inner:2075`, `mmv_l_q4:1882` | `base` | same dispatch's GEMM |
| MoE down | `2255` | `b.xq.addr` | `gemm_moe` (or skipped by `situ_q8`) |
| head copy | `4661` | `b.xq.addr` | `mmv7_q8_dot4` head (`nout` rows) |

Fusing must land in the **same region addresses** the readers already receive; no consumer-side layout change.

## 2. `Q8_1` block format — verified byte-for-byte (`engine/shaders/x_quant.comp:26-56`)

The task's `:31-53` is the same block in the current tree (shifted). Verified source:

- `local_size_x=256`; `blk = WG.x*64 + (t>>2)`, `part = t & 3`, `row = WG.y`,
  `n_rows = p.n != 0 ? p.n : tick_n(p.tick)*p.xmul` (`:27-31`).
- Four lanes own one 32-value block; **lane `part` owns values `8*part .. 8*part+7`**; `blk` is uniform over the
  four lanes, so all shuffles stay in the 4-lane group — **no LDS and no barriers inside the shader** (`:32`).
- Each lane does two `V4` loads (`:34-36`: 8 consecutive f32), then in `j = 0..7` order:
  `mx = max(mx, abs(v[j])); sum += v[j]` (`:38-41`).

**40-byte block layout** (destination `p.xq + (row*(p.K/32) + blk)*40`, `:50-56`):

| Offset | Width | Content | Writer |
|---|---|---|---|
| `+0..+3` | u32 | `pack4(q0,q1,q2,q3)` — `(q_k & 255) << 8k` | `part=0` |
| `+4..+7` | u32 | `pack4(q4,q5,q6,q7)` | `part=0`, word `2*part+1` |
| `+8..+15` | u32 ×2 | part 1's two words | `part=1` |
| `+16..+23` | u32 ×2 | part 2's two words | `part=2` |
| `+24..+31` | u32 ×2 | part 3's two words | `part=3` |
| `+32..+35` | f32 | `dx` | `part=0` only |
| `+36..+39` | f32 | `sum(x[0..31])` (Q4_K min term) | `part=0` only |

`pack4` (`:22-24`) masks each signed i8 to 8 bits (`uint(a) & 255u`) → two's-complement byte, little-endian.

**Exact math that must be reproduced (no rewrites):**

1. `mx = max(mx, subgroupShuffleXor(mx,1u)); mx = max(mx, subgroupShuffleXor(mx,2u))` (`:43-44`),
   `sum += xor(sum,1); sum += xor(sum,2)` (`:45-46`). On RDNA2 wave64 these become DPP ops; lane 0's sum is
   **`((s0+s1)+(s2+s3))`**, *not* a sequential 8-term accumulation — a fused kernel that sums in one loop is
   **not** bit-exact.
2. `dx = mx / 127.0` (`:47`) — a real division; `inv = dx > 0.0 ? 1.0/dx : 0.0` (guard keeps all-zero blocks at
   `q=0`, `dx=+0`). Do **not** substitute `127.0/mx` or an approximate reciprocal: one ULP can flip a rounding
   decision and change a byte.
3. `q[j] = clamp(int(round(v[j] * inv)), -127, 127)` (`:49`). GLSL `round` is mandatory. Checked with the pinned
   toolchain: `glslc -O --target-env=vulkan1.3` emits `OpExtInst %float GLSL.std.450 Round` (8×) and
   `OpGroupNonUniformShuffleXor` (4×), **no `OpFma`**. The fused shaders must show the same opcode set in
   `spirv-dis`; `floor(x+0.5)`, FMA contraction, or a different shuffle width is a gate failure.
4. No NaN/Inf guard exists in the oracle (activations are finite). Preserve that; do not add branches that
   change the finite path.

Consumer dependence: `mmv7_q5_q6_dot4.comp` uses the `+36` `sum` term (`-m1*xsum` for Q5_K); Q8_0/Q6_K/IQ3
only need `dx`+bytes. ROI #12 emits the **full 40 bytes** — no `NEED_SUM`/36-byte layout specialization here
(that is a separate P3 research item, `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md:288-295,412-419`).

## 3. Producer feasibility — explicit verdict per shader

The audit claims `mix_b`, `rmsnorm_n`, `ctrl_post_w4` are the three producers. Code inspection narrows this.

### 3.1 `rmsnorm.comp` — QUALIFIES (primary, covers most of the 153)

Grid `(n, count=1..3)`, `local_size_x=256`, one WG per (row, triple) (`engine.rs:2494-2503`). It writes `b.nrm[j]`
(`visit:3101-3105`, `ctrl_norm:4064-4069`, `4141`), the exact buffers `x_quant_pf`/`q4_pf` quantize.

Layout for fusion: `t = 4*blk + part` owns chunk `c=t` of 8 consecutive channels, i.e. block
`blk = t>>2`, part `p = t&3`, values `x[c*8 .. c*8+7]`. `D/32 = 72` blocks ⇒ **2 passes** (64 blocks in pass 0
with all 256 threads, 8 blocks in pass 1 with `t<32`); guard `blk < D/32`. This is *exactly* `x_quant.comp`'s
4-lane mapping, so the same xor-1/xor-2 reductions apply with no shuffles at all beyond the group ones.
The RMSNorm `wg_sum(s2)` reduction and its barriers stay unchanged (`:59-70` of `common.glsl`; 2 barriers
when `gl_NumSubgroups > 1`).

### 3.2 `mix_b.comp` (wave64) — QUALIFIES (covers the FFN `b.xn` norm)

`local_size_x=64`, grid `(n, 9)`: WG `sl` owns 256 consecutive channels, `t` writes a vec4 at
`i = sl*256 + t*4` (`mix_b.comp:82-91`). When `p.eps > 0` the **final normalized value** is already computed in
registers: `a = (a*osc[qi]) * V4(nw[min(qi,2)] + i).v[0]` (`:88`) — that is the value to quantize, not the
pre-norm mix. Call site `engine.rs:3685` produces `b.xn` with `norm: Some(([fnw;3], hp.eps))`.

One 32-channel block = **8 lanes** `t=8b..8b+7`; 8 blocks per WG (`b=t>>3`, `0..7`); lane pair
`(8b+2p, 8b+2p+1)` supplies part `p`'s two vec4s. Use `subgroupShuffleXor(..., 1u)` for the partner (the WG
is a single 64-lane subgroup on RADV), then xor **2** and **4** for the part reduction (isomorphic to
`x_quant`'s xor-1/xor-2 over `p`, because here `p` lives in bits 1..2 of `t`). No LDS, no extra barrier.
Details in §5.

### 3.3 `ctrl_post_w4.comp` — DOES NOT QUALIFY (explicit negative verdict)

Inspection of `engine/shaders/ctrl_post_w4.comp` and its dispatch (`engine.rs:4046-4063`):

- Grid `(D/16 = 144, n, nc=1|3)`, `local_size_x=64`. A WG covers **16 channels**, not 32:
  `row = gl_WorkGroupID.x*16 + (t>>2)`, `ib = t & 3` (`:51`). A 32-channel `Q8_1` block therefore **straddles
  two workgroups** — emitting it needs a cross-WG barrier/cooperative group or an atomic assembly, which is
  exactly what this ROI removes.
- The 4 lanes are **per channel**, not per 32-block: they reduce the 64 cgate values (`XS[16]` LDS,
  `barrier()` at `:44`) with xor-1/xor-2 on `ga`/`fo`, and only `ib==0` computes and stores **one scalar** for
  that channel (`:69-73`). After the reduction all four lanes hold the same gate scalar; none holds 8
  consecutive f32 activation values. There is no 8-value ownership pattern to reuse.
- Its output is the loop-control state `out_` (`cur` in/out at `:72`), **not** the `nrm[]` consumed by the
  projections. The norm after it is a separate `k.rmsnorm_n(rec, &norms, D)` at `engine.rs:4064-4069`. So even
  a hypothetical fused block here would be for the wrong buffer.

**Verdict:** fuse the post-control norm in `rmsnorm_n` (§3.1); leave `ctrl_post_w4` untouched. Record this
negative result in `deadends.md` with the "16 channels/WG + 4 lanes-per-channel + wrong output buffer" reason
so it is not retried.

### 3.4 Additional negative findings (scope guards)

- `mix_b_32.comp` (opt-in `CHERRY_MIX32=1`, `engine.rs:192-193`, grid `(D/32, n)`, 32 threads, **one lane per
  channel**, `stf` at `:88`): a 32-block would require cross-lane gathering with no partner vec4 and no
  in-WG 8-value ownership. Gate fusion **off** when `w32` is selected; those visits keep the existing
  `x_quant` fallback. (`CHERRY_MIX32` is not in the production bundle.)
- The `messages` path (`visit:3090-3094`) produces `nrm[]` via `controls` (`ctrl.comp` mode 2), not via any of
  the four inspected shaders. No fusion there in this ROI; keep `x_quant` for loop passes 2/3.
- The prelude `k.rmsnorm(rec, mbb.emb.addr, b.x.addr, ...)` at `engine.rs:4561` writes the embedding norm
  consumed by `mix`, **not** by a Q8_1 reader. No fusion there.
- `situ_q8.comp` and `gemm_moe`'s down path are already fused (`engine.rs:3856-3889`); do not touch.

## 4. Exact epilogue design A — `rmsnorm.comp`

Add an optional fused-Q8 output to the existing shader (same pipeline name; no new shader file):

```glsl
// push tail (scalar layout; offsets after the existing 104 B are 8-byte aligned)
uint64_t xq0, xq1, xq2;  // 0 = this triple does not emit Q8_1
uint     xq_count;       // emitter count for the selected triple s (0/1)
```

Algorithm per WG (`s = gl_WorkGroupID.y`, `x/y/w` selection unchanged, `r = gl_WorkGroupID.x` with the existing
`n` guard):

1. **Phase 1 (reduction, bit-identical to today).** For `pass = 0..ceil((D/32)/64)-1`,
   `blk = (t>>2) + pass*64`; if `blk >= D/32` skip. Load the 8 f32 of chunk `4*blk+part` with the same two
   `V4` loads `x_quant.comp` uses (`V4(xa + (r*ldx + c*8)*4)`); accumulate `s2 += v[j]*v[j]` for the 8 values.
2. `tot = wg_sum(s2); sc = 1.0/sqrt(tot/float(p.D) + p.eps)` — **unchanged expression**, same barriers.
3. **Phase 2 (epilogue, only if `xq_s != 0`).** Reload the same 8 raw values (round-trip through L1/L2; no
   extra barrier, no LDS array), compute `yn = (v[j]*sc)*wv.v[c]` with the **same parenthesization** as the
   current `y.v[i] = (v[j]*sc)*wv.v[i]` (no FMA), and store `y`. Then compute the `Q8_1` block from the `yn`
   values, **not** from the raw `v`:
   - `mx_p`, `sum_p` over the local 8 values in `j=0..7` order;
   - `mx_p = max(mx_p, subgroupShuffleXor(mx_p,1u)); mx_p = max(mx_p, subgroupShuffleXor(mx_p,2u))`;
     `sum_p += xor(sum_p,1u); sum_p += xor(sum_p,2u)` — **same op sequence** as `x_quant.comp:43-46`;
   - `dx = mx/127.0; inv = dx>0.0 ? 1.0/dx : 0.0; q = clamp(int(round(yn*inv)), -127, 127)`;
   - `U32(xq_s + (r*blocks + blk)*40 + 2*part*4) = pack4(q0..q3)`; `+ (2*part+1)*4 = pack4(q4..q7)`;
     `part==0` stores `dx` at `+32` and `sum` at `+36`.
4. `xq_count` handles the shared-norm case (`nrm[1]==nrm[0]&&nrm[2]==nrm[0]`): only `s < xq_count` emits;
   for a shared norm `xq_count=1` and `xq0` is returned for all three regions, exactly as `x_quant_pf:2001-2010`.
   Without this, three triples would race-write the same block.

Why phase 2 reloads `x`: D=2304 means 288 chunks of 8 vs 256 threads; holding all chunks in registers needs
72 floats/thread (spills). Reloading 9 KiB/row from L1/L2 is far below the 0.335 ms/step being removed. If a
measured A/B shows the reload costs more than expected, the rejected alternative is **not** to change the
reduction order; try LDS staging of the 2304 normalized floats (9 KiB/WG) with one extra barrier, and keep the
bit-exactness gate.

`rmsnorm_n` host signature gains `xq: Option<[u64;3]>` (or a new `rmsnorm_n_xq` wrapper) that builds the extra
push words; when `None`, push zeros and the shader takes today's path bit-for-bit.

## 5. Exact epilogue design B — `mix_b.comp` (wave64 only)

Extend `mix_b.comp` with the same `xq[3]`, `xq_count` push tail (push grows 180 → 204 B; verify device
`maxPushConstantsSize >= 256` — the `Push` assertion at `gpu.rs:895` enforces it).

For each query `qi < p.nq` whose output has an assigned `xq[qi] != 0`:

```
t  = gl_LocalInvocationID.x;              // 0..63
b  = t >> 3;                              // 0..7  (8 blocks x 32 channels = 256)
p4 = (t >> 1) & 3u;                       // part 0..3
h  = t & 1u;                              // half of the part's 8 values
a  = (a * osc[qi]) * V4(p.nw[min(qi,2u)] + uint64_t(i)*4u).v[0];   // existing epilogue, unchanged
vec4 own = a; vec4 mate = V4(subgroupShuffleXor(...)) // shuffle the four components of a; see below
```

Implementation detail: `subgroupShuffleXor` is scalar, so shuffle the vec4 component-wise
(`svec4(mate, t^1u)` helper = four `subgroupShuffleXor(a.x,1u)` … `a.w`), then assemble the canonical 8-value
order:

```
vec4 first  = (h == 0u) ? own : mate;
vec4 second = (h == 0u) ? mate : own;
mx_p  = max(max4(first), max4(second));
sum_p = sum4(first) + sum4(second);       // (s0+s1+s2+s3) + (s4+s5+s6+s7) in canonical j order
mx_p  = max(mx_p,  subgroupShuffleXor(mx_p, 2u));
mx_p  = max(mx_p,  subgroupShuffleXor(mx_p, 4u));
sum_p += subgroupShuffleXor(sum_p, 2u);
sum_p += subgroupShuffleXor(sum_p, 4u);
dx = mx_p / 127.0; inv = dx > 0.0 ? 1.0/dx : 0.0;
q[k] = clamp(int(round((h==0 ? first[k] : second[k]) * inv)), -127, 127);
U32(xq[qi] + (r*(D/32) + b)*40 + uint64_t((t & 7u)*4u)).v[0] = pack4(q[0],q[1],q[2],q[3]);
if (t % 8u == 0u) { F32(xq[qi] + ... + 32ul) = dx; F32(... + 36ul) = sum_p; }
```

- xor **2/4** (not 1/2) is the part reduction because `p4` occupies `t` bits 1–2; after it all 8 lanes of a
  block hold identical `dx`/`sum_p`. The reduction tree order is `(s0+s1)+(s2+s3)` — identical to `x_quant`.
- Shuffles are within the single wave64 subgroup (`kernel-kb/hardware/gfx1030/subgroups.md`), so **no LDS and
  no extra `barrier()`**. The existing `barrier()` calls at `mix_b.comp:53,69` are for coefficients and are
  unchanged.
- `i >= p.D` guard stays before the store; the 9×256 tiling is exact for D=2304 (no partial block).
- Disabled when `w32` is chosen (`K::mixes` `w32` flag) and when `m.norm.is_none()`.
- Group semantics: `mix_b` phase 2 runs inside `rec.group_begin_t("L847")…group_end` (`engine.rs:2643-2647`).
  The fused xq write is independent of the other mix's write (disjoint `xq[qi]` regions); the existing
  `group_end` barrier flushes it before the `L1071` consumer group opens. **Do not** put an xq reader inside
  `L847`.

## 6. Host wiring, regions, hazards, toggle

New toggle `CHERRY_XQ_FUSE` (default **off** while developing; flip only after G0–G3):

1. **Eligibility (all must hold):** `mmq_active() && mmq_xq()` or a dot4 family active; producer is
   `rmsnorm_n` or wave64 `mix_b` with `norm=Some`; `!self.emu && !self.prof`; `n*(D/32)*40` fits the reserved
   region; no `CHERRY_NO_*` gate that forces the fallback. Otherwise emit today's `x_quant`.
2. **Plan before the producer.** In `visit()` compute the region triple
   (`base + i*stride`, `stride = n*(D/32)*40`) *before* the `rmsnorm_n` call at `3101-3105` and pass it in;
   change `x_quant_pf`/`q4_pf` (`engine.rs:3118,3122`) to return the already-emitted regions when the flag was
   used (`fused_reg: Option<[u64;3]>`) and skip their dispatch entirely. Same for the FFN `mixes` call at
   `engine.rs:3685` (pass per-query xq bases in `Mix`).
3. **Aliasing.** One region has exactly one writer per recording. The fused producer writes the region that
   the old `x_quant` would have written; if `x_quant_pf` and `q4_pf` are both called, their gates are mutually
   exclusive already (`1998` / `2029`). Reserve a disjoint region for `mix_b`'s `b.xn` when that input is not
   the attention norm; never let a fused write and a stale `x_quant` write target the same bytes in one CB.
4. **Barriers.** Producer dispatches are *outside* any group; `Rec::dispatch`'s implicit post barrier is
   sufficient for the reader group (see `gpu.rs:772-773,894-913`). No new `rec.barrier` calls, and **no**
   barrier inside either shader. Verify with `AUX_NO_GROUPS=1` that the reduction is still correct (it must be:
   extra barriers cannot change bytes) and with the default grouping that it is bit-identical too.
5. **Fallback matrix (must be implemented, not just documented):**

| Path | Old | New |
|---|---|---|
| `!messages, rq.is_none()` (attn input norms) | `rmsnorm_n` + 1–3 `x_quant` | `rmsnorm_n` emits regions; 0 `x_quant` |
| `ks8` control norms (`4064-4069`), other `rmsnorm_n` (`4141`) | `rmsnorm_n` + `x_quant` | fused |
| `messages` (loop passes 2/3, `controls`) | `x_quant` | unchanged fallback |
| FFN `b.xn` norm at `3685` (wave64) | `mix_b` + `x_quant` | fused |
| same with `CHERRY_MIX32=1` | `mix_b_32` + `x_quant` | unchanged fallback |
| `o` (K=3072 ≠ D), head `hg`, MoE down without `situ_q8`, per-GEMM fallbacks | `x_quant` | unchanged fallback |
| `CHERRY_XQ_FUSE=0` / `CHERRY_MMQ_NO_XQ=1` / emu | `x_quant` | unchanged |

Expected residual count: a handful of `x_quant` entries in `AUX_PROF=1` (head/o/controls), **not 153**.
Exact residual is to be measured; a number is not asserted here.

## 7. Verification (ROI #12)

### 7.1 Bit-exact `Q8_1` buffer parity selftest — new filter `xq_fuse`

Implementation: new arm in `engine/src/selftest.rs` (registered in `run()` near the `gemm_mmq` arm at
`:1073-1075`), dispatched under `selftest --filter xq_fuse`. It must:

1. Build deterministic f32 inputs (host PRNG, fixed seed) with rows `{1,2,4,8}`, K `{2304, 3072}` and cases:
   all-zero row (`dx=0`, `inv=0`), single ±127 spike, all-negative, small values straddling `round` ties,
   near-saturation, and a normal random row. Rows ≥2 use a non-unit `ldx` variant in the direct `x_quant` arm
   to prove the block indexing uses K, not `ldx`.
2. **Oracle:** dispatch the *unmodified* `x_quant.comp` into `xq_ref`. **Candidate:** fill `xq_fused` through
   (a) `rmsnorm.comp` with fused epilogue (identity weight, known eps) and (b) `mix_b.comp` with a synthetic
   single-state mix and fused norm, for the same normalized f32 values. Compare both f32 output buffers
   bit-for-bit (`f32::to_bits`) **and** all `rows*(K/32)*40` bytes of `xq_ref` vs `xq_fused` (`u8` equality).
3. Report `N blocks, M mismatching bytes, first mismatch (row, blk, byte, ref, got)`; `fails += M`; require
   **0 mismatches**, 0 non-finite, and print the case count so a filter typo cannot pass vacuously.
4. Gate the fused epilogue's SPIR-V in G0: `spirv-dis` shows GLSL.std.450 `Round` and `OpGroupNonUniformShuffleXor`
   with widths 1/2 (`rmsnorm`) or 1/2/4 (`mix_b`), no `OpFma`, no spills (`RADV_DEBUG=shaderstats`).

```bash
$BIN --model $M --device 03:00.0 selftest --filter xq_fuse        # expect "0 FAIL", cases > 0
$BIN --model $M --device 03:00.0 selftest --filter gemm_mmq       # existing XQ=1 parity unaffected
$BIN --model $M --device 03:00.0 selftest --filter mix32           # fallback path unaffected
```

### 7.2 Losslessness

```bash
# arm A = baseline (CHERRY_XQ_FUSE unset), arm B = CHERRY_XQ_FUSE=1
CHERRY_MMQ=1 CHERRY_ADAPTIVE_W=0 CHERRY_QSA_CACHE_MIB=256 CHERRY_QSA_K=1024 \
$BIN --model $M --device 03:00.0 --qsa $QSA \
  spec-check $TOK --prompt 300 --steps 128 --widths 0,1,2,3,4,5,6,7 \
  --draft /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-Q8_0.gguf
```

Gate: every width prints `0 mismatches`, `max |dlogit| 0.00e0` (bit-exact change ⇒ no KL allowance),
identical accept-length histograms; `spec-check PASS`. Repeat at `--prompt 32000` (deep QSA path) with
`--widths 0,3,7`. `spec-mt` (same command as ROI #13 §12) must also stay bit-identical. If a mismatch
appears, first suspect reduction order (`sum`), `1/dx` vs `127/mx`, and fused writes hitting a stale region.

### 7.3 Paired `bench-ram 32768` A/B

Fresh process per arm (never in-process env sweep — `deadends.md:52`), round-robin A/B/B/A × ≥5 pairs after
warm-up, `AUX_PROF=0` for wall, `--qsa --ram-kv`:

```bash
for arm in off on on off; do
  case $arm in on) export CHERRY_XQ_FUSE=1;; *) unset CHERRY_XQ_FUSE;; esac
  CHERRY_MMQ=1 CHERRY_ADAPTIVE_W=0 CHERRY_QSA_K=1024 CHERRY_QSA_CACHE_MIB=256 \
  $BIN --model $M --device 03:00.0 --qsa $QSA --ram-kv bench-ram 32768 --steps 64 --warm 8
done
```

Record `bench-ram 32768: N decode steps, X.XX ms/step` per arm; report paired median and 95 % CI of
(A−B). Adopt only if the win clears 0.20 ms/step and the CI excludes 0. Separately, one `AUX_PROF=1` run per
arm confirms the `x_quant` line drops from 153 dispatches to the residual set and the `prof sum` drops by
≈0.25–0.30 ms/step. Record both numbers in the kernel-kb record; flat/slower ⇒ `CHERRY_XQ_FUSE` stays off and
`deadends.md` gets the measured reason.

## 8. Files to touch (ROI #12)

`engine/shaders/{rmsnorm,mix_b}.comp` (epilogue + push tail), `engine/src/engine.rs` (producer plumbing,
region planning, `x_quant_pf`/`q4_pf` fused return, toggle), `engine/src/selftest.rs` (`xq_fuse` arm),
`engine/{LOG.md,SPEC.md}`, `bespoke-infer/kernel-kb/{index.md,deadends.md,records/2026-12-01_*_attempt01.md}`,
`README.md` Best Known Default Config (only on default flip). **Do not** modify `x_quant.comp` — it is the oracle.

---

# PART 2 — ROI #13: calibrate the `CHERRY_ADAPTIVE_W` cost curve on live hardware

## 9. What exists today (verified)

`engine/src/dspark.rs:169-242`:

```rust
pub enum AdaptiveMode { Off, Threshold(f32), Util([f32; 8]) }
const UTIL_COST_DEFAULT: [f32; 8] = [16.0, 19.5, 22.5, 25.5, 28.5, 31.5, 34.5, 37.5];
// parse: "0|off|false" => Off; "1|true" => Threshold(0.45); "util" => Util(DEFAULT);
//        "util:c0,..,c7" (8 finite positive floats) => Util(c); float in (0,1] => Threshold; else Off
pub fn adaptive_w_select(confs: &[f32], w_max: usize, mode: &AdaptiveMode) -> usize
// Util: cap = min(w_max, confs.len()); E(w)=1+Σ_{k<w} Π_{j<=k} confs[j]; score=E(w)/cost[w];
//       argmax over w=1..cap using cost[i+1]; cost[0] is never read; min w is 1.
```

Unit tests at `dspark.rs:1007-1046` pin Off/Threshold/Util semantics and the parser (`"util"` equals the
constant, `"util:1,2,3"` ⇒ Off, `"1.5"` ⇒ Off). Any curve update must update the `"util"` expectation.

Call sites: `src/serve.rs:903-910` (host path: after `spec_draft_round`, read DFlash-2 `out_q` confidences via
`e.dflash2_slot_confs(w)`, apply `adaptive_w_select`, `drafts.truncate(w)`), and `src/main.rs:783,863-871` in
`spec-check`. `Engine::handoff_on` (`engine.rs:5878`) **disables the device handoff whenever DFlash-2 and
adaptive W are on**, so the adaptive path measured here is the production host path, not the L-027 handoff.

### 9.1 Config discrepancy to resolve, not paper over

| Source | `CHERRY_ADAPTIVE_W` |
|---|---|
| `/mnt/dura/inkling/shell-cherry-inkling2.toml:38` (live) | `"0.60"` |
| its own header comment `:12` | `0.45` |
| `bespoke-infer/configs/shell-cherry-inkling2.toml:38` + `README.md` | `"0.45"` |

The calibration must treat these as **two separate arms** (`0.45`, `0.60`) plus the calibrated `util:` arm;
decide the winner from §12.4 and update **both** TOMLs, the header comment, and the README together so the
bundle is self-consistent (`README.md` maintenance note). Also note `CHERRY_QSA_K=1024` is present in the live
TOML but absent from the repo copy — pin it in both. `CHERRY_QSA_CACHE_MIB` is unset (default 256) — pin it
explicitly to `256` in both. `--state-slots` differs (`12` live vs `32` repo/README); leave out of ROI #13
but flag to the owner.

### 9.2 Measurement definition (important)

`spec-check`'s `W=w: … = X.X ms/step` divides by **emitted tokens**, not rounds (`main.rs:916-917`; each round
emits `1+acc` tokens). It is *not* directly `cost[w]`. `cost[w]` must be **wall ms per speculation round**
(draft + verify + host), which is what `CHERRY_SERVE_TIME=1` prints:

```
[serve] time: 50 spec rounds, fwd X.X ms/round, tick-to-fwd Y.Y ms/round
```

`src/serve.rs:329-333,495-503` wraps the whole `spec_round` (`spec_draft_round` + `run_cands_spec`). Caveat:
`tw.1 += w+1` uses the configured width, so for adaptive arms the printed row count is nominal; use the
per-round `fwd` number, not rows, for adaptive comparisons. For W=0 (no speculation) use the plain-tick line
(`serve.rs:705-710`, `fwd … ms/tick`). `cost[0]` is unused by the selector but must be finite and >0 for the
parser — store the measured W=0 value there for completeness.

## 10. Calibration protocol (live RX 6900 XT)

### 10.1 Freeze the bundle

One binary, one drafter (`$DF2`, top_k 32, `--draft-max 7`), one KV recipe, `--qsa $QSA --ram-kv`,
`CHERRY_QSA_K=1024`, `CHERRY_QSA_CACHE_MIB=256`, `CHERRY_RESERVE_MIB=384`, `CHERRY_MMQ=1`,
`CHERRY_ATTN_PF_F16=1`, `CHERRY_SPEC_HANDOFF` unset, `AUX_PROF=0`, service stopped, exclusive lock, GPUs idle,
DPM settled (discard first ~50 rounds / first request), clocks/throttles logged at 1 Hz.

### 10.2 Fixed-width cost curve `W=0..7`

Fresh process per width (no in-process sweeps), `CHERRY_ADAPTIVE_W=0` so `wr = w` exactly:

```bash
for w in 0 1 2 3 4 5 6 7; do
  CHERRY_KV="$KV" CHERRY_MMQ=1 CHERRY_ADAPTIVE_W=0 CHERRY_SERVE_TIME=1 \
  CHERRY_QSA_K=1024 CHERRY_QSA_CACHE_MIB=256 CHERRY_RESERVE_MIB=384 CHERRY_DFLASH2_TOPK=32 \
  $BIN --model $M --device 03:00.0 --qsa $QSA --ram-kv \
    serve --addr 127.0.0.1:18098 --name calib --hf /mnt/dura/models/inkling2/hf \
    --slots 2 --ctx 262144 --kv "$KV" --state-slots 12 --host-pages 4096 \
    --draft $DF2 --draft-max $w 2>&1 | tee /tmp/adaptive_w_calib_W$w.log
  # drive >=3 x 50 rounds with the fixed prompt set (§10.3), then terminate
done
```

`--draft-max $w` gives a fixed width without any adaptive truncation; for `w=0` use `--no-draft` (or
`CHERRY_NO_SPEC=1`) and read the plain `ms/tick` line. Cross-check with
`spec-check $TOK --prompt 300 --steps 128 --widths 0,1,2,3,4,5,6,7` (`CHERRY_ADAPTIVE_W=0`) for acceptance
histograms and 0 mismatches; if `--ram-kv` is refused by `spec-check`, run that correctness arm on the VRAM
pool and keep the timing arm on `--ram-kv` (do not treat a refusal as a green gate).

### 10.3 Prompt/driver set and statistics

Reuse the established 16-prompt corpus (4 code / 4 math / 4 structured / 4 chat, pattern in
`scratch/bench_16prompts.py`) plus `T=1.0` sampled runs (seed 42, top_k 32, top_p 0.95, min_p 0.05) and greedy
runs; 256 tokens per prompt. Per width: ≥3 repeats × 50 rounds, randomized block order, medians with
bootstrap 95 % CI. Run an **A/A** (same width, two processes) first to get the noise floor; if the A/A spread
exceeds 2 %, lengthen runs or discard throttled blocks. Record for each width: median `fwd ms/round`, CI,
acceptance, mean chosen W (for adaptive arms), clock/throttle notes.

Data table to publish in `engine/LOG.md`:

| W | n = W+1 rows | median fwd ms/round | 95 % CI | accept % | notes |
|---|---|---|---|---|---|
| 0 | 1 | … | … | — | plain decode |
| 1…7 | 2…8 | … | … | … | from `[serve] time:` |

`C(w)` must be monotone non-decreasing within noise; a non-monotone point ⇒ re-measure that width (e.g.
across a KVarN seal-tile boundary) rather than fitting through it. `[INFERENCE]` — this is expected from the
existing 11.8/34.4/36.4 ms/step n=1/4/8 figures, not yet measured under this bundle.

### 10.4 Updating the curve and/or mode

1. Write `UTIL_COST_DEFAULT = [C(0), C(1), …, C(7)]` (`dspark.rs:180`) with the measured medians; keep `C(0)`
   finite and positive. Update the comment from "placeholder" to "measured 2026-12-01 on CHERRY, bundle …" with
   the measurement protocol pointer. Do **not** round to a tidy linear ladder.
2. Keep `cost[0]` unused and `max(1, …)` semantics — W=0 would leave no draft row for exact verification.
   Add a unit test that the shipped curve is strictly positive/finite and that with typical measured `confs`
   the selected W lies in `1..=7`; update the `"util"` parser test to compare against the new constant.
3. Decide the mode separately, from §12.4: keep `Threshold(0.45/0.60)` if `util:` does not win; otherwise set
   `CHERRY_ADAPTIVE_W = "util"` in **both** TOMLs (so the calibrated constant is used) or
   `"util:c0,…,c7"` only if a deliberate explicit override is wanted. Update README `Key Knobs` and the
   `Best Known Default Config` paragraph with the final value and measured tok/s.
4. Document the effect per owner ground rule 4: a ledger row with speed (tok/s), memory (unchanged — same
   drafter/KV), quality (losslessness/acceptance), and the date/bundle.

## 11. Correctness gates after the change

```bash
cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib
# existing adaptive_threshold_selects_longest_confident_prefix,
# adaptive_util_trades_expected_tokens_for_step_cost, adaptive_mode_parses_env_values must pass,
# plus the new curve-shape/selection test.

CHERRY_ADAPTIVE_W=util CHERRY_MMQ=1 \
$BIN --model $M --device 03:00.0 --qsa $QSA \
  spec-check $TOK --prompt 300 --steps 128 --widths 0,1,3,7 \
  --draft /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-Q8_0.gguf
# gate: 0 mismatches at every width, same accept lengths as adaptive-off; "avg W" printed and within 1..7.

$BIN --model $M --device 03:00.0 --qsa $QSA \
  spec-mt /mnt/dura/models/inkling2/ref/deep.tokens --steps 48 --width 7
# gate: PASS: multi-turn streams bit-identical; every cached turn speculated (hot + snapshot >= 50 % of its
# own fresh-anchor acceptance and >= 15 % absolute), 0 problems. Repeat with AUX_NO_REPLAY=1 if driver
# timing is part of the measurement.
```

`spec-mt` uses the `width` argument as the cap; adaptive selection must not break prefix reuse, drafter
snapshot restore, or the rewind path (`serve.rs:899-910` truncates drafts but leaves `spec_after_round(w+1, acc)`
and KV reservation unchanged — verify that invariant in code review, do not change it).

## 12. Paired multi-turn throughput A/B (adoption gate)

### 12.1 Arms

- **A** = current live behavior: `CHERRY_ADAPTIVE_W=0.60` (and a secondary arm at `0.45` to settle the
  documented default).
- **B** = `CHERRY_ADAPTIVE_W=util` with the calibrated `UTIL_COST_DEFAULT`.
- Optional **C** = fixed `W=7` off (`0`) to show the ceiling.

All other env/CLI identical to §10.1; `spec-mt` correctness gate run once per arm.

### 12.2 Method

Fresh serve process per arm on port 18098; warmup request; then the 16-prompt corpus as **multi-turn pairs**
(turn 2 continues turn 1) to exercise prefix reuse + adaptive width on the resumed turns, both `T=0` and
`T=1.0`. Randomized arm order, round-robin A/B/B/A × ≥5 repetitions, paired by (prompt, turn, seed). Collect
`usage.completion_tokens`, wall time, and `timings.predicted_per_second`; the metric is **total generated
tokens / total decode seconds** per arm per repetition (ratio of sums, never a mean of per-request rates —
`draft-policy-calibration.md §0.3`). Record per-turn `draft_n`, `draft_accepted`, and `[serve] time:` lines to
explain the result. Discard throttled/replayed blocks; log clocks.

### 12.3 Tooling

Implement the driver as a throwaway script under `/tmp` (or extend `scratch/sweep_adaptive_w.py` pattern —
do not add a new repo tool for a one-off calibration), with the fixed arm definitions and 95 % bootstrap CI
over paired prompt totals. Delete the script after the result is recorded in `LOG.md`.

### 12.4 Decision rule

Adopt `util` only if (a) mean tok/s beats **both** threshold arms with a 95 % paired CI excluding 0, (b) no
category (code/math/struct/chat) or turn (fresh/resumed) is worse beyond the A/A noise floor, (c) `spec-check`
and `spec-mt` pass with 0 mismatches, and (d) the chosen-W histogram is not degenerate (does not always pick
1 or 7 — otherwise the fixed-width arm is simpler). If `util` is flat or worse, keep the better threshold arm,
set both TOMLs/README to that value, and record the measured curve as the reason not to use the utility rule
(acceptance confidence from top-32 `out_q` is over-confident; `draft-policy-calibration.md` factor D).

**Rollback:** known-good bundle `/mnt/dura/inkling/lkg-L013/` (git tag `lkg-L013`); restore both TOMLs and the
binary from there, restart `inkling2-bespoke.service`, re-run `/health` + `spec-mt`.

## 13. Files to touch (ROI #13)

`engine/src/dspark.rs` (curve + tests + comment), `/mnt/dura/inkling/shell-cherry-inkling2.toml`,
`bespoke-infer/configs/shell-cherry-inkling2.toml`, `README.md`, `engine/LOG.md`, `docs/WORKPLAN.md` (ledger),
`docs/kb/speculative-decoding.md` if the acceptance model changed. No shader work.

---

## 14. Cross-cutting closeout

1. Land ROI #12 and ROI #13 in **separate commits**; each gets its own G0–G4 evidence. Re-run ROI #12's
   `bench-ram` A/B after any ROI #13 mode change affecting verify widths (the width mix changes the decode
   cost baseline).
2. Never flip a default on a single run: both ROIs require paired, interleaved, single-GPU-user A/B with a
   95 % CI and an A/A noise floor.
3. Every rejected variant (including `ctrl_post_w4` fusion and `mix_b_32` fusion) goes to
   `kernel-kb/deadends.md` with the measured or structural reason and a "do not retry if" condition.
4. Final deliverable is a text bundle diff: TOML(s), LOG entries, kernel-kb record, ledger row — not just a
   binary swap.
