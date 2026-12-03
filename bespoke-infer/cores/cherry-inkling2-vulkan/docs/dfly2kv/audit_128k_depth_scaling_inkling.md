# QSA K=1024 + --ram-kv: 128k depth scaling audit (read-only, no GPU)

Sources: `engine/src/qsa.rs`, `engine/src/engine.rs` (qsa dispatch block ~4470-5080),
`engine/shaders/qsa_score.comp`, `qsa_sel.comp`, `attn_qsa.comp`, `qsa_cache*.comp`,
`qsa_cache.glsl`, `common.glsl`, `engine/LOG.md` (L-017/17b/21b/039c/041/041b/044).
Working tree = HEAD working tree; no GPU run, no edits.

## Geometry at 128k (ctx 131072, K=1024, QW=1024, EXQW ON)

- pos+1 = 131072; nblk = 32768; nblk_g = 32768
- kme = (131072-1024) & ~31 = 130048; ncand = min(130048/4, 32768) = **32512 blocks**
- selected keys/step = 4*1024 + 1024 window + ~15 = **5120 keys** (constant vs depth)
- attn_qsa grid (qattn=11, 8 kvh, rows) fixed per visit; nk = min(512, total-c*512)
- 8 full slots (vl 5,11,17,23,29,35,41,47); 8 indexers

## Where the +6.3 ms/step at 128k comes from

### (a) qsa_score — linear in T, ~0.3–0.5 ms/step
- Per visit: 32512 blocks × 256 B (128 f16) = 8.32 MB; ×8 layers = **66.6 MB/step**
  (vs 16.25 MB/step at 32k, 0 at depth 0 — ncand=0 → early return).
- Recorded grid (nx = min(ceil(ncand/256), 64), rows, 1) = (64, 1, 1); shader strides
  its block loop by `gl_NumWorkGroups.x * 256` = 16384, so each thread does 2 outer
  iterations × 16 block-groups = 32 block-units (16 B vec4 load + 12 xor-shuffles +
  ~48 FMA each).
- Roofline @512 GB/s spec = 0.13 ms/step. Measured at 32k: 0.09 ms/step for 16.25 MB
  ⇒ **~187 GB/s achieved (~37 % of peak)**. At 128k ≈ 0.36 ms/step.
- Honest estimate: latency-bound (dependent vec4 load → 12-shuffle butterfly chain),
  not bandwidth-bound. L1/L2 working set per WG = 64 blocks × 256 B = 16 KiB (tiny).

### (b) qsa_sel — linear in T, barrier-bound, ~1.0–1.5 ms/step
- Score row walked vec4: 32512/4 = **8128 quads**; 256 lanes → 32 iterations per pass.
- 4 histogram passes (2 coarse/fine) + 2 emission passes × **iters = ceil(32512/1024) = 32**
  u-iterations, each doing a subgroup prefix scan + 2 workgroup barriers (parity
  double-buffered ssw). Emission: 32 iters × 2 passes × 2 barriers × 8 layers = **128
  barriers/layer-step... = 1024 barriers/step**, plus 32 prefix scans per emission pass.
- Only ONE workgroup per row (grid (rows,1,1)): 256 threads on one CU; 80 CUs mostly idle.
- Measured at 32k: 0.29 ms/step (8 u-iters). At 128k (4× blocks, 4× u-iters) ≈ 1.0–1.5 ms.
- Superlinear component: per-thread latency grows as 2× blocks per thread (32 vs 16),
  plus more atomicAdd contention in the coarse histogram bins (256 bins, most blocks
  similar score → bin contention).

### (c) --ram-kv PCIe host-RAM fetch + 256 MiB VRAM block cache
- Working set: 1024 blocks × 16 KiB payload (2 planes × 8 kvh × 4 tok × 128 dim × f16)
  = **16.8 MiB payload**; 2046 sets × 8 ways × 16 KiB = 256 MiB cache (avg 0.5 blocks/set).
- Steady state: same 1024 blocks re-selected each step → **~100 % tag hits** after the
  first cold-prime visit; fill launches **ZERO workgroups** on warm visits (L-041b
  hit-filtered enq + indirect fill). Cold-prime: ~1024 fill WGs one-time (~1–3 ms,
  amortized over steps). Epoch bumps zero the tag pool → full re-prime per epoch.
- Exact window (1024 keys) never cached → reads batch planes / tail ring / recent pool
  cells (recent, mostly VRAM-resident) — cheap.
- Residual host-pool reads: misses only on cold-prime + epoch bumps; post-GPU fix
  (double-count) applied in `attn_qsa`/`attn_qsa_u`.
- The gather itself (O(K+QW) = 5120 keys) is **constant vs depth**: ~3.1 ms/step at 32k
  (L-021b: 3.09 ms W=0, 4.49 ms W=3). This is the dominant attention cost and does NOT
  scale with T.

### (d) Everything else — constant vs T
- SWA rings: 40 × 1024 tok × 4096 B = **167.8 MB/step** (constant).
- Weights (~6.5 GB/step): constant. MoE (~4.5 GB/step): constant. Merge folds (11 partials): constant.
- qsa_k (block-key append): frontier-only, constant (~0.18 ms/step).
- RoPE/relb/extent=1024/reltab: constant.

## Estimated breakdown of +6.3 ms/step (vs depth 0)

| term | est. ms/step | growth |
|---|---:|---:|
| qsa_score | 0.3–0.5 | linear in T |
| qsa_sel (barrier-bound) | 1.0–1.5 | linear in T |
| preamble (64 WGs vs 32 at 32k vs 1 at depth 0) | 0.5–1.0 | linear in T |
| attn_qsa + merge + chain | 0 | constant |
| host-pool misses | 0–0.5 | cold-prime only |
| **attributed** | **~2.0–2.5** | |
| **unattributed superlinear** | **~3.5–4.0** | not statically attributable |

Static analysis cannot fully attribute the superlinear part. Honest candidates:
(i) qsa_sel's single-workgroup-per-row occupancy (256 threads on one CU, rest idle);
(ii) qsa_score's dependent vec4-load → 12-shuffle butterfly chain (latency-bound at
    32 blocks/thread); (iii) 64 WGs × 256 threads × preamble instructions (Q/SQR staging,
    4 head reductions, 8 q_norm_w F32 loads) — all WGs non-dead at 128k.

## Zero-GPU / zero-loss optimizations (bit-identical by construction)

1. **qsa_sel: 2 quads per lane per u-iteration** — each lane processes 2 quads per u-
   iteration (u-stride 2×256 quads) → 16 u-iterations instead of 32 → halves barrier
   count (128→64 per pass... net step barriers halve) and prefix scans. Same emission
   order (ascending block id), same threshold arithmetic, same D-DET tie order.
2. **qsa_sel: skip histogram passes when ncand ≤ K** — early return already exists
   (ncand ≤ K → fill + return). Keep.
3. **qsa_score: raise QSA_SCORE_WGS cap from 64 → 128** — ceil(32512/256)=128 WGs → 1
   outer iteration per thread (16 block-units instead of 32). Costs 2× preamble
   (workgroup-uniform, all WGs non-dead anyway) but halves per-thread latency.
   Wash-to-modest-win; A/B before adopting.
4. **Block cache: default 256 MiB is oversized** for one stream (16 MiB payload) — but
   keep for verify multi-row streams; 128 MiB would still cover it. No speed change.
5. **short_dense cap (L-039c)** — past qw, attend through compact-ID gather instead of
   dense attn3 on host pool; implemented zero-GPU (engine.rs plan_batch), pending A/B.
6. **ROI #11 E1/E2 (QLOAD default 7)** — BK hoist + BW dedupe already on (engine.rs
   qsa_load_opt default 7). E5 lookahead bit 8 stays opt-in.
7. **L-041b hit-filtered enq + indirect fill** — warm visits launch zero fill WGs;
   pending GPU selftest gates.
8. **L-041 trunc16 payload** — approximate-parity (rel 1e-3 m/l), not bit-identical;
   the trunc16 is the only quality-affecting delta. Bit-identical alternative: cache
   packed KVarN tiles + dequant in attn (no win).

## Not done / honest limits

- No GPU run; no per-dispatch profiling at 128k. The unattributed ~3.5–4.0 ms/step
  superlinear part is NOT statically attributable. `AUX_PROF=1 bench-ram 131072
  --steps 64 --warm 8` at 128k would isolate qsa_score/qsa_sel/attn_qsa per-dispatch
  GPU time.
- Deployed binary may not yet include L-039c/L-041b/ROI #11 (zero-GPU, pending gates);
  the user's numbers may reflect a pre-fix engine.
- K=1024 vs 512 A/B on this binary (CHERRY_QSA_K=512 vs 1024, n=1, 128k) settles the
  constant vs K regression (audit §4.4 of qsa_ramkv_decode_audit.md).
