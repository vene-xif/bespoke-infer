# Porting QSA indexer and AutoQuant / KVarN v2 to another inference engine

Ground truth for this guide is the working `cherry-inkling2-vulkan` implementation, not the
earlier planning docs. Read alongside:

- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/qsa.rs`, `kv.rs`, `engine.rs`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/qsa_{k,q,score,sel,union}.comp`,
  `attn_qsa{,_u,_merge}.comp`, `kv.glsl`, `kvq.comp`, `kv_tail.comp`, `kvarn_seal.comp`,
  `kv_commit.comp`, `attn3.comp`, `attn_merge.comp`, `qkvr.comp`
- `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md`, `docs/plans/inkling2-sparse-attention.md`,
  `docs/KV-QUANT-DESIGN.md`, `bespoke-infer/kernel-kb/records/2026-11-*`
- deployed recipe and gates: `bespoke-infer/configs/shell-cherry-inkling2.toml`

Two plan-vs-code deltas matter before you start:

1. The shipped artifact used in production is `inkling2-qsa-indexer-v3t.bin` (**QSAT v2**, magic
   `QSAT`, version 2), a repack of the original `QSAW` v1 / `inkling2-qsa-indexer-v3.bin`. The
   loader in `qsa.rs` accepts **only v2**. `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md` §1.1 describes v1;
   the repack tool is `engine/tools/qsa_transpose.py`.
2. QSA is **not decode-only** in the current code. Every full-attention visit (prefill included)
   appends indexer block keys; prefill attention itself stays dense `attn_pf`, and the
   score/select/gather chain runs on non-prefill decode/verify batches. The plan doc's old
   `qsa_mask` + whole-context `attn3.spm` path was replaced by compact block-ID gather
   (`attn_qsa`) and, for 2–4 verify rows, a D-UNION gather (`attn_qsa_u`).

Model geometry assumed by the code: 48 layer slots, 8 full-attention slots at virtual layer ids
`5, 11, 17, 23, 29, 35, 41, 47` (40 sliding-window slots, window 1024); hidden 2304; GQA 24
query heads / 8 KV heads, head dim 128, 3 query heads per KV head; no RoPE on full attention;
learned relative bias table with `extent = 1024` (constant `sink` for distances ≥ 1024).

---

## 1. Qwen Sparse Attention (QSA) indexer

### 1.1 Artifact, file format, forward math

`Qsa::read_file` (`qsa.rs:78-97`) validates a fixed-size little-endian file:

```
size = 64 + 8 * 2_950_160 = 23_601_344 bytes
```

Header (64 B):

| offset | type | field | required value |
|---:|---|---|---|
| 0x00 | u32 | magic | `0x51534154` (`QSAT`) |
| 0x04 | u32 | version | `2` |
| 0x08 | u32 | n_full | `8` |
| 0x0c | u32 | n_embd | `2304` |
| 0x10 | u32 | h_idx | `4` |
| 0x14 | u32 | d_idx | `128` |
| 0x18 | u32 | blk_sz | `4` |
| 0x1c | f32 | rope_theta | `0.0` (NoPE only) |
| 0x20 | i32[8] | full_vls | `5,11,17,23,29,35,41,47` |

Per-indexer tensor region, stride `2_950_160 B`, no padding, in this exact order:

| offset in region | tensor | dtype / shape | bytes |
|---:|---|---|---:|
| `+0` | `wq` | f16 `[512, 2304]` **row-major** (4 heads × 128 dims; one row per output slot) | 2,359,296 |
| `+2_359_296` | `wk` | f16 `[2304, 128]` **in-dim-major** (transposed by `qsa_transpose.py`) | 589,824 |
| `+2_949_120` | `q_norm_w` | f32 `[128]` | 512 |
| `+2_949_632` | `k_norm_w` | f32 `[128]` | 512 |
| `+2_950_144` | `w_head` | f32 `[4]`, already `softplus(raw)` | 16 |

`qsa.rs`'s module comment calls `wq` "in-dim-major"; the shader that reads it (`qsa_q.comp:41-46`)
treats it as row-major `[slot][2304]` and streams 16 B `f16x8` slices per lane. Follow the shader.
`w_head` is validated to be strictly in `(0, 100)` at load. The repack changes only `wk`, magic
and version; `wq` and all norms are byte-identical to the original v1 file.

Forward math (all dimensions 128 unless noted; `x_k` = normalized k_proj input = engine `nrm[1]`,
`x_q` = normalized q_proj input = `nrm[0]`):

```
m_b[d] = (x_k[4b,d] + x_k[4b+1,d] + x_k[4b+2,d] + x_k[4b+3,d]) / 4      # mean in hidden space
z[c]   = sum_{e=0}^{2303} wk[c,e] * m_b[e]                              # in-dim-major reads
k_b[c] = f16( rsqrt( (1/128) * sum_c z[c]^2 + 1e-6 ) * k_norm_w[c] * z[c] )
u[r,h,c] = sum_e wq[h*128+c,e] * x_q[r,e]                               # RAW, no RMS in qsa_q
s_h      = rsqrt( (1/128) * sum_c u[r,h,c]^2 + 1e-6 )
score[r,b] = (1/sqrt(128)) * sum_{h=0}^{3} (w_head[h] * s_h) * relu( sum_c q_norm_w[c] * u[r,h,c] * k_b[c] )
```

RMS on the query commutes through `relu` for positive scale, so `qsa_q` stays a pure GEMV and
`qsa_score` folds `s_h` into `w_head[h]` (`qsa_score.comp:49-77`). `1/sqrt(128) =
0.08838834764831845`. Block keys are stored f16; queries are f32. There is no RoPE anywhere in
this path. A block key is written once, when its fourth token completes; `qsa_k` reads the four
rows from the current batch when present and otherwise from a 16-slot raw hidden tail `kt`
(`pos & 15`, `2304 f32` per slot).

### 1.2 Budget, forcing, causal frontier, selection

- `QsaCfg`: `kblk = 512` blocks (2048 tokens), `local = 64` blocks (256 tokens), `sink = 4`
  blocks (16 tokens). Defaults come from `CHERRY_QSA_K` / `_LOCAL` / `_SINK`; `kblk` must be in
  `64..65536` and `kblk > local + sink`. The budget **includes** sink and local.
- `nblk_g = min((pos+1) >> 2, nblk)`: only complete blocks below the causal frontier are
  scorable/selectable. The incomplete tail block (0–3 live tokens) is *always* read exactly by the
  window walk below.
- `qsa_score`: `b < sink` or `b + local >= nblk_g` gets the fixed score `1e6`; everything else gets
  the formula above. Blocks at/past `nblk_g` are never scanned (`ascending b`, early return), so
  unwritten `kc` cells are never scored.
- `qsa_sel`: deterministic 2-pass 8+8-bit histogram over the IEEE upper 16 bits of the
  non-negative score (`v > 0 ? floatBitsToUint(v)>>16 : 0`). Pass 1 picks the high byte holding
  the K-th largest; pass 2 picks the low byte inside it. Emission: strictly-above-threshold in
  ascending block id, then equal-to-threshold in ascending block id, stop at K; unfilled entries
  are `-1`. Ties therefore always favour the lowest block id, and zero/never-scored entries lose
  to any positive score. If `nblk_g <= K`, the row is dense: `sel[k] = k` for `k < nblk_g`, else
  `-1`.
- Attention read set in `attn_qsa.comp`: `kme = ((pos+1-1024) & ~31)` when `pos+1 > 1024`, else 0.
  Read every selected block's four keys **only if `key < kme`**, then the exact window
  `[kme, pos]`. Selected blocks at/past `kme` contribute nothing here — those keys come from the
  window exactly once. Worst case `4*K + 1055` keys (the engine rounds splits up with `+511`);
  `pos+1` (~42× fewer at 131k, ~84× at 262k, before counting bytes). `attn_qsa_merge` folds each
  split partial with a zero-logit sink (`M` starts at 0, `L += exp(-M)`), so the sink token is
  always in the softmax.

### 1.3 Cache buffers, exact sizing, `--ctx`

`Qsa::new` allocates, for `nres` resident slots and `ctx` tokens (`nblk = ctx/4`):

| buffer | formula | 131k / nres=2 | 262k / nres=2 |
|---|---|---:|---:|
| indexer weights | `8 * 2_950_160` | 22.51 MiB | 22.51 MiB |
| `kc` block keys | `nres*8*nblk*128*2` (f16) | 128 MiB | 256 MiB |
| `kt` raw hidden tail | `nres*8*16*2304*4` | 2.25 MiB | 2.25 MiB |
| `qi` queries | `8*8*512*4` | 0.125 MiB | 0.125 MiB |
| `score` | `8*8*nblk*4` | 8 MiB | 16 MiB |
| `sel` | `8*8*K*4` | 0.125 MiB | 0.125 MiB |
| `uhead` | `8*(8 + 4*(4*K+64))*4` | 0.258 MiB | 0.258 MiB |
| `qargs` | 12 B | — | — |
| `kps` decode partials | `nres*8*64*8*128*4` | 4 MiB | 4 MiB |
| **total** | `Qsa::cache_bytes(nres,ctx,cfg)` | **165.27 MiB** | **301.27 MiB** |

This matches the deployed config's "QSA 301 MiB" reserve at 256k. `score`/`sel`/`uhead` are
per-visit scratch (8 logical rows × 8 layers), not per-resident; `kc`/`kt`/`kps` are per-resident.

`--ctx` is the single source of truth: `Card::new` checks `256 <= ctx <= MAXPAGES*PAGE` (2048×256
= 524288) and, with `--qsa`, `ctx <= QSA_MAX_CTX = 262144`. `QSA_MAX_CTX` is not arbitrary:
`qsa_union.comp` uses a 4×2048-word LDS bitmap = 65536 blocks × 4 tokens. `qsa_ctx` is `ctx`
rounded up to a multiple of `PAGE=256`, clamped to 262144; with `--ram-kv` the full `qsa_ctx` is
allocated regardless of VRAM fit (otherwise it is shrunk to the pages that fit in VRAM).

### 1.4 Host-RAM KV and why the sparse read wins

`--ram-kv` allocates **one contiguous pinned `Place::Host` arena** for the whole page pool
(`npages >= ceil(ctx/256) + 256` headroom) and exposes it to shaders as an ordinary device
address through `card.pool_base()`. No chunk-address table inside `kv.glsl`: a `u64`
`buffer_reference` pool table reproducibly wedged the RADV compute ring. Dense passes over a host
pool are a hard error in `segment_cb` (only QSA-armed passes may read it; the short-context
`qsa_chain == false` dense fallback is allowed because its key range is bounded by `4*kblk`).
A boot guard requires `--qsa` for `--ram-kv`, and requires the `attn_qsa` KVarN gather capability
for a KVarN recipe (`QSA_KVN`).

Position → storage is entirely logical:

- pool: `page = pt[res][pos >> 8]`, `idx = pos & 255`; KVarN tile adds
  `kvh*2 + ((pos>>7)&1)` within that page (`kv.glsl::cache_loc`, `kvn_tile`);
- tail ring: `tail_idx(pos, tail_cap)` for `[sealed, base)`;
- current batch: `bkv` cell `r0 + (key - base)` for `key >= base`;
- first 128 sink tokens stay in pinned tail tile 0 even on KVarN slots.

Selection emits logical block ids; the gather resolves each key through the same mapping as dense
`attn3`. That is what makes PCIe streaming cheap: only ~3k logical rows per step are touched, not
the whole 131k–262k pool. At 13,312 B/token (uniform KVarN6 across 8 slots) that is ~41 MB (39 MiB) read
per step instead of ~1.74 GB (1.63 GiB) dense at 131k. The measured production hosts show ~+2.3 ms/step at
131k for the host pool versus ~16.9 ms/step VRAM-pool QSA and ~17.9 ms/step VRAM-pool dense.

### 1.5 Prefill, decode, speculative verify

- **Prefill**: `qkvr` then `qsa_k` append run on every full-slot visit. Two shapes:
  prefill `KB` (grid `(runs, ceil(new_blocks/2), 1)`, 2 blocks/workgroup, full 2304-dim dot per
  lane pair), then `KT` (grid `(8,1,1)`, copies the last 16 rows into `kt`, dispatched **after**
  KB so the dot reads only the old tail). Decode uses `KBs` (8-way E-slice split into `kps`) +
  `KBf` (sum slices, RMS, f16 store) when `n <= 116`. Attention itself stays dense `attn_pf`.
- **Decode**: for non-prefill batches with `n <= SPARSE_ROWS=8`, the chain is `qsa_q` →
  `qsa_score` → `qsa_sel` → `attn_qsa` → `attn_qsa_merge`. Below `maxkeys <= 4*kblk` keys the
  chain is skipped (`short_dense`) but block-key append still runs, so the frontier stays seamless;
  that path is bit-identical to dense.
- **Speculative verify (`spec=2`, m rows)**: `n <= 4`, same sequence, `kblk <= 1024` and union
  partial budget enables `qsa_union`: it ORs the per-row `sel[]` into a set of ascending blocks with
  a 4-bit row mask (`uhead[8+i] = (rowmask<<16)|block`), clears the bitmap tail so a partial final
  chunk cannot leak stale entries, and writes indirect dispatch args. `attn_qsa_u` decodes each
  union key's K/V **once** and dots/accumulates for every active row. The exact recent window stays
  per-row. Sharing row 0's `sel[]` across verify rows was measured at -45% `attn_qsa` but 8/12
  greedy mismatches — do not do it.

### 1.6 Critical Gotchas — QSA checklist

1. **Arming is a stream invariant.** A batch runs QSA only if every run is contiguous, starts
   exactly at `qsa_frontier[res]`, has at most 8 runs (matches `qsa_k` grid.x), and no slot is
   sticky-disarmed. A committed pass that skipped QSA appends disarms its sequences; only
   `reset_res` (pos 0) or an explicit snapshot restore re-arms. One gated slot inside an otherwise
   armed batch leaves `sel[]` incomplete while the frontier advances — `qsa_all_ok` and
   `qsa_slot_ok` must be the same predicate used by the per-visit append gate.
2. **KV position ≠ physical page.** `sel[]` holds block ids, never page ids. Resolve through the
   page table (`pt[pos>>8]`), tile parity (`(pos>>7)&1`), or tail index at read time. For D-UNION,
   all rows must share one sequence, or the same block id addresses a different page/tail/batch
   cell for different rows.
3. **Causal partial block and dedup.** Score only complete blocks (`nblk_g`); the incomplete block
   lives in `[kme,pos]`. Skip selected blocks with `key >= kme`; otherwise those keys are read
   twice. Invalid (`-1`, OOB, `key > pos`) slots must carry score `-1e30` and a `VSC =
   0xFFFFFFFF` sentinel, otherwise `0 * NaN` poisons softmax and `exp(0)` on an unread split fakes
   full mass (the depth-tail `-3.402e38` bug). Sink/local forcing is `1e6` in the **score**, not a
   separate mask list — it participates in top-K and dedups naturally; the budget includes them.
4. **Tie-breaking is observable.** Use exactly the 8+8 histogram threshold, strictly-above then
   threshold-tie ascending block id, `-1` pad. `tools/qsa_sel_replay.py SCORE.f32 SEL.i32 POS K
   [NBLK]` must report `identical` and `order_identical`. The zero/never-scored key is 0 and loses
   to every positive score; padded quad lanes must not enter the histogram.
5. **Tail wrap under rewind/spec.** `QSA_TAIL = 16`, not 4. After rollback to L the straddling
   block needs `[L-3, L-1]`; a stale overwrite requires `q = p + T`, and with `W <= 8`
   (`draft-max 7 + 1`) `T > 2W-1`. Verify (`spec=2`) does **not** advance the frontier;
   `spec_after_round` sets it to the accepted length only if it still equals the round start.
   `Kv::truncate` calls `qsa_advance(res, len)`; rejected rows are overwritten before any block
   covering them completes.
6. **Parking / fork / cold attach.** `QsaSnap` = `{pos, nblk, keys, tail}` copying `kc` and `kt`
   for all 8 indexers. Snapshot only when armed and `frontier >= pos`; restore copies back, sets
   `frontier = pos`, clears `disarmed`. A fork at a non-4-aligned position additionally requires
   `frontier <= (pos & ~3) + 16`, or the raw tail slots the straddling block needs have wrapped.
   A prefix with no snapshot disarms the slot (runs dense) — never silently re-arm.
7. **Validation.** Offline: dump `qi/kc/score/sel/kt` (`CHERRY_QSA_DUMP=1`,
   `AUX_MAP_SCRATCH=1`) and compare `qi` bit-exact, `kc` to f16 rounding, scores to ~2e-5 and
   top-K order via the replay tool. All-selected decode (`K > nblk_g`) must be bit-identical to
   dense. Online: paired-logit KL/top-1 (`tools/sparse_eval.py kl`, `V=200058`, f64 log-softmax)
   at 32k/131k, plus greedy spec-check 0 mismatches. Reference numbers for K=512: 32k KL mean
   0.1154 / top-1 0.938 (mean inflated by early tail steps; median KL 0.062), 131k KL 0.0817 /
   top-1 1.000. QSA is a quality/speed trade, not KL-neutral at 32k; rank by median/p90 and top-1
   at depth, keep the dense arm available for short context.

---

## 2. AutoQuant / KVarN v2 (mixed-precision per-layer KV)

### 2.1 Correct the premise: what v2 actually is

The working v2 sealer (`kvarn_seal.comp`) is **not** a non-uniform Lloyd-Max/Gaussian codebook
quantizer. It is a normalized Hadamard (WHT) rotation followed by a **Sinkhorn-style dual-axis
variance balancer** and **uniform affine N-bit codes** (`N = 2..8`) with a separately fitted
affine for every channel (K) or every token (V). Non-uniform per-layer grids are a *candidate*
in `docs/KV-QUANT-DESIGN.md` K-011, explicitly recorded as "No KL gain over linear INT4 after
Hadamard". Implement the balancer/affine path first; add codebooks only as a separately gated
experiment.

Why it beats uniform q4_0/q8_0 at comparable bytes:

- WHT spreads per-channel outliers across dimensions, so a small number of affine levels per
  group covers a near-Gaussian distribution instead of wasting codes on a few huge channels.
- Dual-axis balancing multiplies token and channel gauges (`X[r,c] / (row_s[r]*col_s[c])`) so
  neither axis monopolizes the dynamic range; 16 alternating Gauss-Seidel updates keep the best
  iterate by `max/min + max/min` imbalance. Uniform q4_0 with a single 32-dim amax pays much more
  on outlier channels.
- Tile 0 (first 128 sink tokens) and the recent tail stay **f16**; the quantized copy never has to
  represent the highest-attention tokens.
- Bits are allocated per full-attention slot and per K/V side from measured sensitivity, not
  uniformly. Production `kvarn_hi`:
  `full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16`.
  Page bytes = `2,949,120` (2880 KiB), i.e. `11,520 B/token` over 8 slots; uniform KVarN6 is
  `13,312 B/token` versus q8_0 `18,432 B/token`. At 131k dense decode: kvarn6 19.71 ms/step,
  kvarn4 19.07, q8_0 20.39 (RX 6900 XT); deep32k KL 0.002005 (kvarn6) versus 0.001676 (q8_0)
  under the same-engine bf16 reference. The deployed `kvarn_hi` config records 0.001183 KL
  versus its f16 reference, 0.0256 max KL, 98.64% top-1, 17.10 ms/step at 131k, 0 spec mismatches.

### 2.2 Formats, page layout, tile math

Specialization constants in `kv.glsl`: `KQ/VQ` = pool formats per full slot, `KVB/VVB` = batch
scratch and SWA ring formats. `0=bf16, 1=q8_0, 2=q6_0, 3=q5_0, 4=q4_0, 5=q4_1, 6=iq4_nl,
7=f16, 12..18=KVarN 2..8 bit (pool only)`. Per-slot format ids are parsed from
`full=k:v,...;swa=k:v;tail=N` (1 or 8 pairs; `kvarnN` maps to `N+10`). SWA/batch formats must be
block formats (`<12`) and K/V of a KVarN slot must *both* be KVarN.

Page (`PAGE = 256` tokens) holds all 8 slot pairs at 16 B-aligned `slot_off[s]`:

```
pool_plane_bytes(f) = 16 * (2048*N + 1024)                 if KVarN, N = f-10
                    = 256 * 8 * (data_bytes(f) + 2*scale_bytes(f))   otherwise
page_bytes          = sum_s align16(pool_plane_bytes(K_s) + pool_plane_bytes(V_s))
```

Block-format row: 128 dims / 8 KV heads; `data_bytes` = 256 (bf16/f16), 128 (q8_0), 96 (q6_0),
80 (q5_0), 64 (q4_0/q4_1/iq4_nl); `scale_bytes` = 0, 8, or 16 (q4_1 mins). Scales are one f16
per 32 dims. q8_0: `d = amax/127`, `q = round(x/d)`. q6_0/q5_0/q4_0 use llama.cpp full
signed-max (`d = signed_max/-32 / -16 / -8`, `u = q+32 / +16 / +8`). q4_1: `u` from per-32
`min/max`, `d=(max-min)/15`, `v=u*d+min`. iq4_nl: nearest of ggml's 16 `IQ4NL` values, `d=amax/127`.

KVarN tile (one 128-token × 128-channel tile per KV head; two tiles per head per 256-token page):

```
tile_bytes(N) = 2048*N + 1024          # 128 rows of N*16 B codes + 1024 B axis block
K:  K[t,c] = Ck[t] * (Ak[c] * q + Bk[c])
    Ak f32[128] @ cb+[0,512), Bk f16[128] @ cb+[512,768), Ck f16[128] @ cb+[768,1024)
V:  V[t,c] = Cv[c] * (Av[t] * q + Bv[t])
    Cv f32[128] @ cb+[0,512), Av f16[128] @ cb+[512,768), Bv f16[128] @ cb+[768,1024)
```

The 1024 B size is exact — the old 1280 B K-axis block trampled the next tile's first code row,
and folding `Ck` into the channel affine cost ~2.5 dB at 6 bits because `row_s` drifts per row.
Codes: `q = clamp(roundEven((x - mn)/step), 0, 2^N-1)`, `step = max((mx-mn)/(2^N-1),1e-10)`;
N=5/6 use split bitplanes (low nibble plane `[0,64)`, high bits `[64,64+16*(N-4))`), N=2/3/4/7/8
use a contiguous bit packer. Both must write full aligned U4/U2 words.

Sealing (`kvarn_seal.comp`): immutable f16 source tile staged in LDS `M[128][129]` (odd stride
avoids bank conflicts), unbiased mean-centered std for each axis of
`M[r,c]/(col_s[c]*row_s[r])`, std clamped `[1e-3,1e3]`, log gauges clamped `[-0.3,10]`,
16 alternating iterations (K relaxes row then column, V column then row), `<=` best-iterate
selection, optional geometric-mean gauge renormalization (`p.gauge & 1`) and optional MSE-optimal
affine shrink (`p.gauge & 2`, alphas `1.0..0.82`). `roundEven` is the deliberate GLSL choice
versus CUDA `roundf`; parity against `kvarn.cu` is not proven, so test ties if you port from CUDA.

WHT (`qkvr.comp::fwht`): 128-dim normalized Hadamard, butterfly `(x0±x1)` then XOR stages
`32..1` with the high half negated, final scale `1/sqrt(128)`; it is its own inverse. Mask bits:
bit 0 Q, bit 1 K, bit 2 V; auto-enabled per side for formats 2..6 or ≥12
(`KvCfg::rot_mask`, `CHERRY_KV_ROT` override `0/1/mask`). Q and K stay rotated (dot product is
invariant); V is unrotated once in `attn_merge.comp` / `attn_qsa_merge.comp` under bit 2. Tail and
batch rows are stored **after** `qkvr`, so every reader sees one basis.

### 2.3 Cycling tail ring + pinned tile-0 sink

Layout (f16 elements): `[res][KVarN slot index][2 planes K/V][tail_cap][8 kvh][128]`.
`tslot(s)` compacts KVarN slots; `tres = ntslots * 2 * tail_cap * 2048` bytes per resident.

```
tail_idx(pos, cap) = pos % cap                              if pos < 128 or cap <= 128
                   = 128 + (pos-128) % (cap-128)            otherwise
tail_cap           = 128 + round_up(tail + 144, 128)
```

`tail = 1280` ⇒ `tail_cap = 1664`, cycling ring = `1536` slots. The first 128 slots pin tile 0
(sink tokens); tiles are sealed **only from tile 1** (`cur_eff = max(cur,128)`), so the sink copy
in the pool is never trusted. `kv_tail` writes exact f16 rows of the *already rotated* batch K/V
after every visit.

**Sizing rule (do not violate):** the ring must hold a whole unsealed tile plus a full pass plus
the lag:

```
tail_cap - 128  >=  127 (tile rounding) + NMAX (1024) + seal_lag
```

`KvCfg::from_env` defaults `tail=1280` for KVarN, computes `max_lag = ring - (127+NMAX) = 385`
at ring 1536, and clamps `seal_lag` (default 256, `CHERRY_KV_SEAL_LAG`) to it. `seal_upto_record`
independently refuses a seal when `pass_end - oldest > ring_cap` ("raise tail"). `seal_upto`
advances to `(committed - seal_lag)/128*128`; the last `lag..lag+127` positions of every tile stay
exact f16 until they age past the frontier. Seals run after committed passes (`seal_after`) and
after a settled verify round (`spec_after_round`), reading the tail ring — **never** the shared f32
scratch, which the next layer's `qkvr` has already overwritten (that was the KL 0.46 wrong-layer
bug). `reset_res` zeroes the tail region and `sealed[]`.

Read-source selection (one compare chain shared by `attn3`, `attn_qsa`, `attn_qsa_u`):

```
key < 128  or  sealed <= key < base  -> f16 tail ring (exact)
128 <= key < sealed and KVarN       -> quantized pool tile
key >= base                         -> current batch cells (f16 for KVarN slots)
```

For block-format slots `sealed == base`, so tail/tile branches are inert.

### 2.4 Critical Gotchas — KVarN checklist

1. **Alignment.** `U4` is a 16 B load, `U2` an 8 B load. KVarN code rows (`N*16 B`) and bf16/f16
   rows (256 B) are 16 B aligned; **q8_0/q6_0/q5_0/q4_0/q4_1 cells are 136/104/88/72/80 B**, so
   consecutive cells are not 16 B aligned. Use `U2` for q8_0 (8 codes) and for q6_0 low nibbles
   plus the high-bit plane at `+64`; use `kv_row32`'s aligned U2 loads for the generic path. Never
   issue a U4 load at a cell-stride address. Pool slot offsets are 16 B aligned; ring/batch cells
   are not. `kvn_codes8` clamps the generic 2/3/7-bit window to the last valid uvec4 so `l=15`
   never reads past the row.
2. **Preserve FP order.** `kv_row32` loads scales/nibbles once per 32 dims but must stay
   byte-identical to 16 × `kv_row8` — folding the scale into the weights changes rounding.
   `kvq` quantizes with f32 `d` but stores the f16 cast (readers use the f16 value). q5_0 data is
   80 B (64 nibbles + 16 high bits), not 64; iq4_nl divisor is 127, not 7.
3. **q4_1 min/max seed.** For format 5 initialize **both** `amax` and `amin` from `src[0]`, then
   scan. Starting `amax = 0.0` makes an all-negative block get `max=0` and the wrong scale/mins.
   Other formats seed `amax = 0`, `maxv` = signed element of largest magnitude.
4. **WHT parity.** Rotation happens in `qkvr` **before** all writers (`kvq`, `kv_tail`); readers
   dot in that basis; only V is inverse-rotated at merge. If you rotate on write but forget the
   inverse (or apply it to Q/K), KL blows up without any NaN. `CHERRY_KV_ROT=0` is the escape
   hatch; a global rot override on a mixed recipe fabricated a KL floor in the AutoQuant sweep,
   so keep rotation a per-slot property.
5. **Tail ring / speculation.** Ghost verify rows are written at `pos % cap`, but `seal_upto`
   consumes only cells below `committed`, and every committed cell is rewritten before use — the
   "ghost poisons seal" model was measured false. The real drift was a verify batch **straddling
   a seal tile**: `spec=2` freezes `sealed` at the round start while plain decode advances it per
   row, so a row past `seal_lag + k*128` verifies against exact tail keys the plain stream reads
   quantized. Fix: `spec_rows_cap(pos0)` caps the round to its seal tile, `run_cb` refuses a
   straddling spec=2 batch, KVarN slot batch cells are f16 (`KvCfg::spec`), and QSA's frontier
   advances only to the accepted length. Non-KVarN pools never seal; uncapped there.
6. **Ring window backstop.** If `pass_end - oldest > tail_cap - 128`, abort the seal and raise
   `tail`; silent wrap loses the source tile. `CHERRY_SEAL_DUMP=dir` dumps each newly sealed tile
   for byte-diffing committed versus verify streams; audit-dump "pool != ring truth" on a spec
   stream is expected noise, not corruption.
7. **Validation gates.** Quantizer byte-exactness against an independent CPU model (selftest
   `kv_check`) before any KL. Seal round-trip SNR gate: within block q8_0 − 3 dB (q4 ≈23.5 dB,
   q6 ≈34.5 dB, q8 ≈39.4 dB versus q8_0 36.2 dB). Then paired per-position KL/top-1 against a
   **same-engine f16/bf16 reference at identical chunking** (`tools/kv_autoquant.py`,
   `tools/l020b_sweep.py`; objective `kl + 0.15*kl_p99`), plus spec-check widths 0..7 with
   0 mismatches and `spec-mt` 6/6. dB/SNR is a kernel-level oracle only: it cannot see
   wrong-layer source selection, stale tail cells, or attention-source mismatch — those produced
   a 0.46 KL floor and 0.28 logit drift while element-wise reconstruction looked plausible. Keep
   prefill chunking fixed; chunk changes alone move KL by ~0.024 on Flash Next.

---

## 3. Recommended porting order and acceptance checklist

Bring up in this order; each step has a gate that must pass before the next one starts.

1. **Dense baseline + oracle.** Freeze weights, tokenizer, chunk size, sampler, reference logits.
   Gate: dense f16/q8 run bit-reproducible; measured noise floor (same model, chunk 64 vs 2048)
   recorded; KL/top-1 harness matches a known reference.
2. **Paged KV + block formats.** Implement `PAGE=256`, per-res page table, `slot_off`,
   q8_0/q6_0/q5_0/q4_0/q4_1/iq4_nl writers/readers and the f16 tail source split. Handle tails and
   batch cells as separate sources from the first commit. Gate: CPU-model byte-exact quantizers;
   attention partials within f32 reassociation; mixed-source fixture (pool + tail + batch live in
   one workgroup) green.
3. **WHT rotation.** Add bit0/bit1/bit2 rotation in the pre-attention prep and inverse in merge.
   Gate: Q/K rotated dot equals unrotated dot to rounding; merge inverse bit-identical to the
   unrotated reference; KL unchanged when rotation is toggled off on q8_0.
4. **KVarN seal + tail ring.** Immutable f16 LDS source, 16 balancing iterations, exact 1024 B
   axes, pinned tile 0, cycling ring, `seal_lag` clamp. Gate: sealer tile bytes CPU-decodable;
   SNR within block −3 dB; deep32k KL vs same-engine f16 at the recipe's target (production
   `kvarn_hi`: 0.001183 mean, 98.64% top-1); tail-window refusal triggers on an intentionally
   too-small `tail`.
5. **Speculation, rewind, parking.** f16 batch cells for KVarN slots; per-round seal of the
   accepted prefix; seal-grid round cap; tail snapshot/rollback discipline. Gate: spec-check widths
   0..7 → 0 mismatches, `max|dlogit| = 0.00e0`; `spec-mt` 6/6; state-check 8/8; park-check 12/12;
   rollback/fork from unaligned positions green.
6. **QSA indexer produce side.** Load/repack QSAT v2 exactly; append block keys from the k_proj
   input and queries from the q_proj input; sink/local forcing; deterministic 8+8 histogram top-K.
   Gate: offline dump `qi` bit-exact, `kc` ≤ f16 rounding, scores ≤2e-5, `qsa_sel_replay.py`
   order-identical; all-selected path bit-identical to dense.
7. **QSA attention gather.** Compact `sel[]` gather, exact window, `-1`/OOB sentinels, zero-logit
   sink merge; KVarN tile/tail decode inside the gather (or boot-refuse the host-pool + KVarN
   combination). Gate: selected-key count ≤ `4K+1055`; greedy spec-check 0 mismatches; KL/top-1
   at 131k recorded; decode ms/step beats dense from ~64k depth on the target GPU.
8. **D-UNION for m rows (only if verifying ≥2 rows).** Per-row masks, ascending set, per-key
   decode shared across rows; same-sequence restriction. Gate: union output bit-identical to
   per-row `attn_qsa`; no stale tail entries; repeated replays byte-identical.
9. **Host-RAM pool last.** Single pinned arena, plain device address, dense-pass refusal, QSA
   arming gate, page count `ceil(ctx/256)+256`. Gate: no dense read of a host pool; 131k/262k
   selected-row traffic bounded; measured ms/step and KL unchanged from the VRAM-pool arm.

Never combine steps: a KVarN + spec + host-pool + QSA bundle with a broken seal boundary can pass
short KL and fail only a resumed multi-turn long-context check. Keep each capability behind its own
ledger toggle so a failing gate can be isolated and the last known good bundle restored.

---

## 4. KV Cache Size & Quality Comparison (`f16` vs Naive `q8_0` vs `kvarn6` vs AutoQuant `kvarn_hi`)

For Inkling 2 Mini (8 full-attention slots × K & V = 16 planes, 8 KV heads, `head_dim = 128`, 256-token pages; computed from `pool_plane_bytes` in `engine/src/engine.rs`):

| KV Format | Effective bpw | MiB / 256-tok page | **131k ctx** | **262k ctx** | **1M ctx** | Size vs naive `q8_0` |
|---|---:|---:|---:|---:|---:|---:|
| `f16` / `bf16` | 16.00 | 8.00 MiB | 4.00 GiB | 8.00 GiB | 32.00 GiB | +88% |
| **Naive `q8_0`** (unpadded 136 B/hd) | 8.50 | 4.25 MiB | **2.13 GiB** | **4.25 GiB** | 17.00 GiB | baseline |
| **Uniform `kvarn6`** (6-bit + 0.5-bit tile meta) | 6.50 | 3.25 MiB | **1.63 GiB** | **3.25 GiB** | 13.00 GiB | **−23.5%** |
| **AutoQuant `kvarn_hi`** (`6×k6, 6×k5, 4×k4`) | **5.63** | **2.81 MiB** | **1.41 GiB** | **2.81 GiB** | **11.25 GiB** | **−33.8%** (−13.5% vs `kvarn6`) |

*Fixed per-slot overhead independent of context length: `f16` SWA rings (16 SWA layers) + the KVarN fp16 cycling tail ring + pinned tile-0 sink ≈ **116 MiB/slot**.*

- **Why AutoQuant `kvarn_hi` beats both naive `q8_0` and uniform `kvarn6`**: WHT rotation + dual-axis variance balancing + pinned fp16 tile-0 sink + fp16 tail ring eliminate the channel/token outliers that force uniform `q8_0` to spend 8.5 bpw everywhere. Allocating 6-bit to the sensitive early full-attention slots (`s0–s2`) and 5/4-bit to the deeper slots (`s3–s7`) achieves **`0.001183` mean KL / `98.64%` top-1** on `deep32768` vs `f16` — while cutting KV footprint by **33.8% vs naive `q8_0`** (saving **1.44 GiB** at 262k ctx) and **65% vs `f16`** (saving **5.19 GiB** at 262k ctx).

---

## 5. Apple Silicon / Metal (M4 Pro 24 GB) Porting Notes

If you are porting QSA and KVarN v2 to an **Apple M4 Pro 24 GB** (Metal / MLX / llama.cpp Metal, unified LPDDR5X ~273 GB/s, SIMDgroup width 32), several parts get *simpler* while a few GPU assumptions change:

1. **Skip Step 9 (`--ram-kv` host-RAM pool) completely**:
   - On discrete GPUs (like our 16 GiB RX 6900 XT), QSA enables moving the full-layer KV pool across PCIe into host RAM. On M4 Pro unified memory, CPU and GPU share the exact same physical RAM pool with zero PCIe transfer.
   - Instead, **QSA is pure memory-bandwidth savings** (reading ~2k selected keys instead of 131k–262k keys at 273 GB/s gives a massive decode speedup above ~32k ctx), and **KVarN v2 is pure wired-memory capacity**: on a 24 GB Mac (where macOS gives Metal ~16–18 GB wired headroom before swapping), Inkling 2 Mini (`~11 GiB`) + drafter (`~0.3–0.5 GiB`) + QSA indexer (`~0.3 GiB`) leaves **~4.2–6.2 GiB** for KV. `f16` KV (`8.00 GiB` at 262k) swaps and naive `q8_0` (`4.25 GiB`) maxes out the budget, whereas **`kvarn_hi` (`2.81 GiB` at 262k)** fits 262k context comfortably with room to spare.
2. **SIMDgroup width 32 (not RDNA2 wave64)**:
   - Our Vulkan shaders assume `gl_SubgroupSize == 64` for some reductions and WHT butterflies. On Metal (`simdgroup` = 32), map `subgroupShuffleXor` → `simd_shuffle_xor` for strides `1, 2, 4, 8, 16`, and cross the 32→64/128 WHT butterfly stages through `threadgroup` memory (only 2 barriers for a 128-point WHT).
   - Metal `threadgroup` memory is capped at **32 KiB** per threadgroup (half of RDNA2's 64 KiB LDS): keep KVarN tile staging in `half` (`128 × 128 × 2 B = 32 KiB` right at the limit — or stage 64 tokens / 2 sub-tiles at a time so occupancy stays high!).
3. **Aligned `uint` / `half4` loads on Metal**:
   - Just like Vulkan's `U32`/`U2` rule, never cast packed sub-byte KVarN code rows or `q8_0`/`q6_0` rows to `device const uint4*` unless 16-byte aligned; use `device const uint*` (4-byte aligned) or `ushort`/`half2` pairs to avoid misaligned loads.
4. **DFlash-2 drafter + QSA synergy on 24 GB**:
   - DFlash-2 uses fixed **21.9 MiB** SWA rings (no 131k linear KV plane), so pairing QSA + `kvarn_hi` + DFlash-2 (or `IQ4_NL` DFlash-2 at 321 MiB for extra headroom) works cleanly all the way to 262k ctx on 24 GB unified memory.

