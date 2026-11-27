# Inkling-2-Mini Trained QSA Indexer + RAM-Resident Full KV (`L-017` / Stage 17)

Opt-in sparse attention driven by the **trained** QSA indexer
[`tamanekokoro/Inkling-2-Mini-QSA-Indexer`](https://huggingface.co/tamanekokoro/Inkling-2-Mini-QSA-Indexer)
(v3, MIT), replacing L-009's rejected training-free block scorer with the score producer that
L-009's own conclusion says is the only viable route ("revisit only with score reuse across
steps" — the indexer *is* the reusable cross-step score, distilled once, cost ~0.1 % of a step).
Strictly opt-in: `--qsa <path>` / `CHERRY_QSA=<path>`. The dense path stays 100 % bit-identical.

## 1. The artifact — `inkling2-qsa-indexer-v3.bin`

- Local: `/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3.bin`
  (23,601,344 bytes; SHA-256 `b1d68173617821a7ce4a110c3ce3a4335fdce331b8d217f1d17517302c2725f7`
  — matches the model card; md5 `61dae9a2d0f70967bc2c298518e20a25`).
- Trained per **virtual** full-attention slot (8 indexers, `vl = 5, 11, 17, 23, 29, 35, 41, 47`
  = our KV slots 0..7, same eight as `docs/plans/inkling2-sparse-attention.md` §2). Distilled on
  64 x 16,384-token sequences with remote-only block-KL (sharpened aux target, tail queries
  x2.0 weight) against dense `Inkling-2-Mini-UD-Q4_K_M --kv-q8` attention mass (teacher dump
  format `QSAT`, reader embedded in the public training script
  `tools/qsa/train_qsa_modal_v3.py`).
- Headline quality (validation remote-block recall, 4 sink + 64 local blocks excluded):
  rem@444 (= budget 2048 tokens) 61.9 .. 84.3 % per slot (worst vl=5, best vl=35).
  RX 9060 XT reference gains: +53 % pp / +14 % tg @65K, +124 % pp / +32 % tg @256K NIAH, exact
  match on the tested probes. Known limitation (model card): dense multi-needle extraction and
  verbatim multi-identifier code recall at 65K+ can lag dense.

### 1.1 QSAW v1 file format (verified against the shipped file, hex at `0x00`)

All little-endian. Header 64 B = `struct.pack("<7if", ...)` + `vl[8]`:

| off | type | field | v3 value |
|---:|---|---|---|
| 0x00 | u32 | magic `QSAW` (`0x51534157`) | 0x51534157 |
| 0x04 | u32 | version | 1 |
| 0x08 | u32 | n_full (indexers) | 8 |
| 0x0c | u32 | n_embd | 2304 |
| 0x10 | u32 | h_idx (indexer q heads) | 4 |
| 0x14 | u32 | d_idx (indexer head dim) | 128 |
| 0x18 | u32 | blk_sz (tokens per block) | 4 |
| 0x1c | f32 | rope_theta | 0.0 (NoPE) |
| 0x20 | i32[8] | full_vls | 5, 11, 17, 23, 29, 35, 41, 47 |

Then for each of the 8 indexers, raw tensors in this order (no names, no alignment padding):

| tensor | dtype | shape | bytes |
|---|---|---|---:|
| `wq` | FP16 row-major | [4 x 128, 2304] (h_idx*d_idx, n_embd) | 2,359,296 |
| `wk` | FP16 row-major | [128, 2304] | 589,824 |
| `q_norm_w` | FP32 | [128] | 512 |
| `k_norm_w` | FP32 | [128] | 512 |
| `w_head` | FP32 | [4] — **already `softplus(raw)`** (store the final multiplier) | 16 |

Per-indexer 2,950,160 B; 8 x 2,950,160 + 64 = 23,601,344 exactly. (Trainer note: `wq` rows are
init positive-aligned to `wk` so `relu(q.k)` never dies; no inference impact.)

### 1.2 Exact forward math (decoded from the training script + `strata-inkling2` kernels)

Input for **both** projections is the full-attention layer's normalized pre-attention hidden
state — the same tensor the layer's own `q_proj` / `k_proj` consume (`in_q` / `in_k` in
`inkling2_engine.cu`; the K side is fed the k_proj source). Per token at position `pos`:

- **Block key** (once per completed 4-token block, at `pos % 4 == 3`, block `b = pos >> 2`):
  `xm[d] = 0.25 * (x[4b][d] + x[4b+1][d] + x[4b+2][d] + x[4b+3][d])` (mean in **hidden space
  first**, n_embd=2304), `k[d'] = dot(wk[d'], xm)`, then RMS-norm over the 128 dims
  (`rsqrt(mean(k^2) + 1e-6) * k_norm_w`), RoPE at token position `4b` — **identity at
  rope_theta = 0 (NoPE)** — stored **FP16** `k_comp[b][128]`.
- **Query** (per token): `q[(t,h),:] = dot(wq[h*128 +:], x[t])`, RMS-norm per head (eps 1e-6,
  `q_norm_w`), NoPE, kept **FP32**.
- **Block score** (per query token, per block):
  `score = (1/sqrt(128)) * sum_h w_head[h] * relu(q[t,h] . k_comp[b])`.
  Sink blocks (`b < 4`) and the last 64 blocks before the causal frontier get a fixed `+1e6`
  (they are never "top-k'd" — they are always kept); blocks past the frontier get `-1`
  (never kept). Prompt-phase selection is amortized per **16-token group**: the group's score is
  the max over sampled representative queries (every 4th token + always the last), one selection
  serves all 16 queries of the group.
- **Selection** (per query or group): top-K **blocks** by score with a deterministic 2-level
  8+8-bit histogram select (ties: strictly-above first, then fill at threshold in ascending
  index); K = `budget_tokens / 4` and **includes** sink + local blocks (they win via +1e6). If
  `n_blocks <= K`, all blocks are selected (dense — no skip, indexer off). The incomplete tail
  block's live tokens (0..3 past the last complete block) are **always** attended exactly.
- **Attention**: standard GQA over sink + selected blocks + exact tail; unselected keys/V rows
  are never read (this is where the bandwidth win is).

Budget semantics (model card): `--qsa-budget 4096 --qsa-local 256 --qsa-sink 16` are **tokens**:
kept = remote_blocks x 4 + 256 local + 16 sink; e.g. budget 2048 = 444 remote + 64 local + 4
sink blocks (matches the recall table's `rem@444 = 2048`).

### 1.3 VRAM / RAM cost at our geometry

Indexer weights: **22.51 MiB** FP16/FP32 (static, once).

Block-key cache `k_comp`: FP16 128 dims per 4-token block = 256 B/block = **64 B/token per
full slot, 512 B/token over the 8 slots** (per resident sequence slot!):

| context | per sequence slot | 2 resident slots |
|---:|---:|---:|
| 262,144 | 128 MiB | 256 MiB |
| 512,000 | 250 MiB | 500 MiB |
| 1,000,000 | 488 MiB | 977 MiB |

Plus per-slot raw tail `4 x 2304 x f32` (36 KiB x 8), q idx + scores (`n_blocks x f32`) +
sel ids (`K x i32`) scratch — scores at 1M = 1 MiB per row-group batch, negligible.

Dense full KV (balanced recipe, measured boot): 1,088 pages x 3,031,744 B = **3.10 GiB at
262,144 ctx** (12,416 B/key across the 8 pool slots) — Phase B moves exactly this into host RAM
(31 GiB budget -> 512k = 6.1 GiB, 1M = 12.2 GiB of KV, with room for pinned staging + tail
rings). Phase A pays 256 MiB of block cache out of the pool (84 pages, context -21k); Phase B
earns back 3.1 GiB of pool.

## 2. Engine integration (cherry-inkling2-vulkan)

Reuse L-009's **apply** machinery wholesale (its oracle arm proved masking/tail/merge exact):
`attn3.spm` mask path (bit per sub-block, per (row, slot, kv head)) + `attn_merge`. Replace the
*produce* side (metadata + Quest-style scoring) with the trained indexer:

1. `qsa.rs`: QSAW loader (validate magic/version/size, SHA note) -> upload 8 indexers to VRAM.
   Toggle `--qsa <path>` / `CHERRY_QSA`; boot line logs loaded indexers + K/local/sink.
2. Per decode step, per full slot (only when `n_blocks > K`, decode only — prefill stays dense,
   equivalent to Strata's `STRATA_QSA_DECODE_ONLY`):
   `qsa_k_append` (wk GEMV + tail + mean4 + RMS + store fp16 block) -> `qsa_q` (wq + RMS) ->
   `qsa_score` (warp per block; sink/local +1e6, future -1) -> `qsa_topk` (deterministic
   histogram top-K, ascending) -> write the `spm` mask at **4-key** granularity (L-009's mask is
   8-key; QSA blocks are 4-token — the mask index shift `key >> 3 -> key >> 2` lives inside the
   spm branch only, so dense-off stays byte-identical).
3. `CHERRY_QSA_K` (blocks, default 512), `CHERRY_QSA_LOCAL` (64), `CHERRY_QSA_SINK` (4) in blocks;
   budget tokens = 4K. Gate: KL vs dense + wall-clock (L-009 gate wording) — QSA-off byte-parity
   (G1-G4 + spec gates) regardless.
4. Speculation: mask is per (row, slot, kv head) so spec verify rows select per row (rows <=
   SPARSE_ROWS=8 already gated); the DSpark drafter's own attention stays dense.

### 2.1 Implementation status (as built, 2026-11-27)

Built: `engine/src/qsa.rs` (QSAW loader + validator, caches, `from_env`), five shaders
(`qsa_k/_q/_score/_sel/_mask.comp`), engine hooks in the attention visit, `--qsa` CLI flag /
`CHERRY_QSA` env, probe `qsa` arm (`sparse-probe --modes dense,qsa`) + read-back tooling.

**Stream-arming model** (how correctness is kept without touching `kv.rs` bookkeeping): the
block-key cache `kc` is only valid for a position range that was appended contiguously. Engine
keeps per-resident-slot `qsa_frontier` (next expected stream position) + sticky `qsa_disarmed`.
A microbatch runs with QSA iff every sequence run (<= 8, matching the append kernel grid) is
armed and its rows are contiguous and start exactly at the frontier; otherwise the batch runs
dense and every slot in it is disarmed (a pass that does not append is a hole), until the
sequence restarts at position 0 (`reset_res` is the only re-arm). A committed pass advances the
frontier to the pass end. Verify (spec 2) does not advance: `spec_after_round` sets the frontier
to the accepted length. `Kv::truncate` (checkpoint rollback) resumes the stream at the new length.

*Why rollback/verify cannot poison `kc`:* rejection only removes positions >= the new frontier;
those positions' `kc` cells (and the 4-slot raw tail `kt`) are rewritten by the re-decode before
any block covering them completes - a block's key is only ever consumed once all four of its
positions have been re-appended (`nblk_g` counts completed blocks only). Blocks fully below the
rollback point hold unchanged committed tokens. So the stream stays contiguous; the only
*permanent* disarms are cold attaches (fork / takeover / unpark), which merely run dense.

Offline numerical verification (`tools`/`g2` scripts, `qsa_verify.py`): with the exact dumped
inputs, the GPU's `qi`, `kc` and per-block `scores` match a numpy reference on the raw QSAW
weights to f16 rounding (qi 0.0, kc <= 0.0018, score <= 2e-5), sink/local forcing and the
deterministic top-K selection match too (441/444 mid blocks, remainder at score ties).
All-selected decode (K > nblk_g) is **bit-identical to dense** end-to-end.

Dumps are available under `CHERRY_QSA_DUMP=1` (`score/sel/qi/kt/kc` + the last visit's
`nrm0/nrm1` rows); scratch read-back needs `AUX_MAP_SCRATCH=1` (host-maps the scratch arena
*without* the very slow per-dispatch step recording of `AUX_DEBUG=1`).

Phase B (RAM-resident full KV): host KV is **bf16 linear** in pinned host arena (RAM is cheap;
re-quantizing gather reads on GPU, no 256-key quant-block page constraint), VRAM keeps: SWA
rings + tail + QSA indexers + block cache + a small gather staging buffer. Per decode step per
slot, one gather kernel copies selected blocks (4 keys x 8 kv heads x 128 dim x bf16 = 8 KiB)
from pinned host rows into VRAM staging (top-K + sink blocks; local/sink may stay pinned in a
tiny VRAM ring), `attn3` reads staging + rings. DMA-gather vs direct host-pointer reads:
benchmark (direct reads on this BAR-resident pinned arena are ~5 GB/s scattered; staging
gather sustains ~13 GB/s = park-path numbers, L-011) — staging is the plan, direct-read only if
it measures faster. Commit path: new tokens D2H into the host rows (async, overlapped).

**Append-kernel rework (2026-11-27, after the 131k device-lost):** the first `qsa_k` walked each
run's rows serially in one workgroup (a device-wide `memoryBarrier()` per row + the 2304-loop block
dot reading the global raw tail) - at a 512-row prefill chunk that serialized into a ring watchdog
reset (`comp_1.1.0 timeout`, device lost mid-prefill at 131k). Rebuilt as two dispatches per visit:
**KB** computes every completing 4-token block in parallel (2 blocks/workgroup, x row for in-batch
positions, old tail slots only for the straddling block, `b >= pos0>>2` so committed blocks are
never recomputed) and **KT** appends the run's last 16 rows to the tail *after* KB - no device
fences anywhere. This also exposed a real rollback bug: a 4-slot tail is poisoned by spec rollback
(rejected drafts `p+4` overwrite the slot a straddling block still needs at the new frontier).
Tail is now **16 slots** (`QSA_TAIL`): after rollback to L the needed span is `[L-3, L-1]`, any
above-L append came from a round at frontier `<= L+W-1` with draft width W (accept >= 1/round) so
it is `<= L+2W-2`; a stale overwrite needs `q = p + T`, and `T = 16 > 2W - 1` for `W <= 8`.
(KB first took *absolute* block ids against a grid sized `k.n/4 + 3`: at any nonzero position the
completing blocks were outside the launched grid, so `kc` kept scratch garbage - KL 0.14-0.20,
top-1 down to 0.83, decode +18 ms (garbage masks select near-random blocks). Fixed by making the
ids run-relative (`b = (pos0>>2) + wy*2 + half`); the 32k sanity then reproduced the pre-rework
numbers (KL 0.0628 vs 0.0632, top-1 0.917) and prefill cost dropped back to +4 %.)

**Open issue - chain overhead (2026-11-27):** at 32k, QSA decode measures a stable
**+15.5 ms/step vs dense** (15.1 -> 30.7, three independent cells; dense arm first, qsa arm
second, same process). The 40 extra dispatches x ~20 us plus all micro-benchmarked shader work
sum to < 1 ms, so the cost is structural, not algorithmic: to profile with `AUX_PROF=1`
(per-dispatch GPU stamps, replay off) before Phase B. Reference point (L-016): dense attention
at 131k is only ~4 ms/step of an 18.1 ms step - QSA cannot win wall-clock at <= 250k depth on
this GPU unless the chain cost drops to a few ms; the Phase B value story (host-RAM KV, where
dense reads are ~150 ms/step) survives a 15 ms chain, but only barely.

### 2.2 Phase B as built (2026-11-27): pool retarget, no staging

`kv.glsl` addresses every pool page from the `Cache.base` pushed per attention visit - so a
RAM-resident pool is a pure *placement* change: `qsa_ram_evict(pages_copy, pages_total)` allocates
**one pinned `Place::Host` arena for the whole pool** (a Vulkan device address like any buffer,
`vkMapMemory` for the host, no staging), bulk-copies pages `[0, pages_copy)` out in one
`cmd_copy_buffer`, retargets the base (all replays dropped, dense passes over a host pool are
refused with a clear error since they would crawl at O(D^2) PCIe bytes), and decode continues
reading the same bf16 pages over PCIe - masked to exactly the QSA selection (top-K + sink + local
via `kme`; the recent tail rides the VRAM tail ring). **The original implementation used a u64
chunk-address table read inside `kv.glsl pool_page()` - a `uint64_t` buffer_reference made every
kernel that includes `kv.glsl` fault/wedge the RADV compute ring (2/2 reproducible, selftest +
probe; bisected 2026-11-27). Single contiguous arena = zero shader changes; the table is gone.**

Capacity math (CHERRY_KV=balanced geometry, 3.17 MiB/page): RAM 31 GiB (24 available): ~7750
pages ~ 1.98M tokens at a 24 GiB pinned pool. **v1 honesty note: eviction does not free the VRAM
pool buffer** (the arena is leaked after retarget); the win is *depth* (context beyond the
~1212-page VRAM pool), not VRAM reclaim. Production plumbing (park/detach/spec over a host pool,
multi-seq LRU) is v2; decode math, masks and metrics are identical either way.

Synthetic bench (`bench-ram DEPTH`): pages host-side memset(0) (valid zero rows in every quant
format, no NaN), frontier set to DEPTH, decode-only steps timed (bandwidth representative; KL is
only measured on real corpora <= 250k where prefill fits VRAM).

### 2.3 Decode-chain roofline (2026-11-27, the +13 ms hunt)

Steady-state QSA decode cost +13-15 ms/step over dense at every depth; a decode-only AUX_PROF
table (probe profile cleared after prefill) attributed 13.4 ms/step to `qsa_q` alone: a
**single** workgroup streaming 2.36 MB of wq f16 per visit from L1/L2 at latency-bound speed,
while `qsa_k` (KB) streamed the same 2.36 MB *again* with lane-strided 4 KB f16-row reads
(128 sectors per wavefront). Fixes (all in the chain kernels):

- `engine/tools/qsa_transpose.py`: repacks the artifact to **QSAT v2** (`inkling2-qsa-indexer-v3t.bin`,
  sha256 `07decb26...`): per indexer `wk` transposed to f16[2304 x 128] in-place (same offset/size);
  `wq` stays row-major (the Q kernel streams its rows) - verified byte-exact against the QSAW original.
- `qsa_k` (KB): in-dim-major dword loads of `wk_T` (the (d, d+1) pair broadcast in a lane pair;
  sub-dword loads are slow here) - adjacent waves now read adjacent 128 B.
- `qsa_q`: rewritten as a pure parallel GEMV - grid (8,1,1), each thread one (slot, e-quarter)
  slice, quad folded by two shuffles, RAW `qi` (no RMS, no LDS); the per-(row, head) RMS scale is
  derived inside `qsa_score` (sumsq of the LDS-staged q, 256 B) and folded into `w_head` - legal
  because relu(c*x) = c*relu(x) for c > 0 and the scale is uniform per (row, head).
- `qsa_score`/`qsa_sel`/`qsa_mask`/`KT` measured <= 0.6 ms/step combined (kept as is); attn3
  masked reads ~0.3 ms/step at 32k.

Result (steps 16 warm 4, service stopped): 32k dense 14.35 / qsa 15.67 (chain ~ +1.3 net);
131k dense 18.37 / qsa 16.93 (**QSA strictly faster than dense from ~64k depth**); host-pool
131k 19.22 (PCIe +2.3). Dump-vs-numpy after the rewrite: raw qi L7 bit-exact, kc blocks 861-863
match to f16 quant (0.0019), KL/top-1 unchanged (32k 0.063/0.917 band, 131k top-1 1.000).

## 3. Measurements (final, 2026-11-27; fixed chain kernels + QSAT v2 file)

Phase A (QSA on the VRAM pool; `--chunk 512`, service stopped, `CHERRY_KV=balanced
CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768`). Teacher-forced probes on the deep corpora;
KL vs the same-run dense arm (`sparse_eval.py kl`). 131k = `deep131072.tokens --prompt
130992`; timing rows use steps 12 (250k) / 16 with 4 warm (32k); the KL json counts all
steps. All runs after the qsa_q / KB roofline fixes (see 2.3):

| depth | K | dense ms/step | qsa ms/step | KL mean | KL med/p90 | top-1 |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 32k | 512 | 14.35 | 15.67 | 0.1154 | 0.062 / 0.190 | 0.938 |
| 131k | 256 | 18.34 | **16.85** | 0.0709 | 0.015 / 0.215 | **1.000** |
| 131k | 512 | 18.37 | **16.93** | 0.0817 | 0.013 / 0.257 | **1.000** |
| 131k | 1024 | 18.40 | **17.01** | 0.0545 | 0.007 / 0.159 | **1.000** |
| 250k | 512 | blocked (see below) | - | - | - | - |

**Roofline: QSA decode is strictly faster than dense from ~64k depth** (at 32k the chain
(~1.9 ms: KB 0.56 + Q ~0.2 + score 0.29 + sel 0.14 + mask 0.01 + KT) slightly outweighs the
masked-read savings: +1.3 ms net; the old pre-fix rows of 31 ms/step are deleted, they were
the qsa_q latency bug). Mean KL is inflated by early tail steps; med/p90 and top-1 1.000 at
depth are the honest quality picture.

Phase B (host-RAM KV pool, `--ram-evict` after prefill, same QSA masks):

| depth | config | ms/step | KL mean | KL med/p90 | top-1 | host pinned |
| --- | --- | ---: | ---: | --- | ---: | --- |
| 131k | dense (VRAM pool) | 17.90 | - | - | - | - |
| 131k | qsa, VRAM pool | 16.93 | 0.0817 | 0.013 / 0.257 | 1.000 | - |
| 131k | qsa, host pool | 19.22 | 0.0623 | 0.020 / 0.190 | 1.000 | 1568 MiB (512 pages) |
| 256k | qsa, host pool (synthetic zeros, `bench-ram`) | 20.45 | timing only | - | - | 3065 MiB (1001 pages) |
| 512k | qsa, host pool (synthetic zeros, `bench-ram`) | 21.41 | timing only | - | - | 6128 MiB (2001 pages) |

Read: PCIe costs ~ +2.3 ms/step at 131k - host-resident QSA still beats VRAM-resident dense
there. At 512k dense is impossible (pool = 310k tokens; the extrapolated dense curve is
~34 ms/step), so 21.4 ms/step is pure capability gain. Capacity: 3.065 MiB/page -> a 24 GiB
pinned budget = ~8150 pages ~ **2.1M tokens**; the machine has ~24 GiB available.

**Pre-existing depth ceiling (not L-017):** dense *prefill* wedges the compute ring
(job timeout, self-recovered by reset) at prompt 160000 and 250000 - reproduced **identically
on HEAD `24111bf`**, boundary between 131k (works) and 160k. All real-data probes above
131k are therefore replaced by synthetic `bench-ram` cells; fixing the deep prefill is a
separate entry (kernel-kb record).

## 4. Log

- 2026-11-26 (L-017): Stage 17 opened. Part 0 landed first: axum `DefaultBodyLimit` 2 MiB -> 64
  MiB in `sdk/serve/src/server.rs` + `shell/src/main.rs` (large-screenshot 413 fix, commit
  24111bf; verified live: 5.76 MB PNG mid-chat -> 200, cached_tokens 18). QSA v3 artifact
  downloaded + SHA-verified; format + forward math fully decoded from the model card, the
  public distillation script and the `strata-inkling2` CUDA kernels (§1). Reference code
  cached at `~/.cache/qsa-ref/` (`train_qsa_modal_v3.py`, `inkling2_engine.cu`,
  `inkling2_kernels.cuh`, `native_qsa*.cu/.hpp`, `qsa.hpp`, `qsa_select.hpp`).
- 2026-11-27 (L-017): QSA decode chain fixed (+14 ms -> +1.3 ms; `qsa_q` 13.36 ms/step ->
parallel GEMV, RMS folded into `qsa_score`, QSAT v2 `wk` transpose, KB dword pair loads);
Phase B host-RAM pool landed as ONE pinned contiguous arena (the u64 chunk-address table in
`kv.glsl` wedged the RADV ring - bisected, deleted); 131k QSA 16.93 < dense 18.37 ms/step,
host pool 19.22; bench-ram 256k/512k = 20.45/21.41; host arena lifted past the 4 GiB
single-alloc guard for `Place::Host` only; pre-existing dense-prefill ring wedge found at
160k-250k (HEAD repro, self-recovering resets).

## 3.2 L-017b re-measurements (gather attention `attn_qsa`, fixed scorer, `--ram-kv`)

Same corpora/method as §3 (deep32768/deep131072 rebuilt by tiling ref deep.tokens: the corpus
changed since the 2026-11-27-morning rows, so absolute KL is NOT comparable across rows - both
binaries were re-run on the new corpus where noted). Pairs are same-run arms. The machine
drifted: dense cells here run ~14 % slower than the §3 morning rows (clock/thermal), all pairs
below share a session. Same-pair rule applies; the rows live in the engine LOG L-017b measurements table (32k 16.60/16.37, 131k 20.14/16.66 dense/QSA, host pool 17.45; bench-ram 256k/512k 18.29/18.54).

Read: with `attn_qsa` the chain costs 0.93 ms/step (AUX scale) instead of 3.06 - QSA is faster
than dense already at 32k (-1.4 %) and -17 % at 131k; the host-pool penalty at 131k is +0.8 ms
(was +2.3, §3 Phase B). `--ram-kv` boots the pool straight into pinned host RAM (VRAM freed
3711 MiB at 1212 pages) instead of the mid-run `--ram-evict`.
- 2026-11-27 (L-017b): Stage 17b landed. `attn_qsa`(+`_merge`) compact block-ID gather attention
  (depth-invariant grid, O(K+window)/step, unselected rows never read) replaces attn3-spm+mask;
  chain kernels rooflined (0.93 ms/step total); latent L-017 scorer bugs fixed (GLSL `>>`/`*`
  precedence + LDS OOB -> indexer had been scoring ~NaN); `--ram-kv` boots the pool in pinned
  host RAM (VRAM freed 3711 MiB). QSA now beats dense at 32k and 131k; all dense-default gates
  green. kernel-kb attempt03 + deadend record.
