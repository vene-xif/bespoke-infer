# Audit: non-spec decode depth scaling under QSA K=1024 + `--ram-kv` (32k → 128k)

Read-only. No repo edits, no GPU commands, service untouched. Sources: `engine/src/qsa.rs`,
`engine/src/engine.rs`, `engine/shaders/qsa_{score,sel,k,cache_*}.comp`, `engine/shaders/attn_qsa.comp`,
`engine/LOG.md` (L-017/L-017b/L-021b/L-039c/L-040/L-041/L-041b/L-076), live boot log and
`requests.jsonl` (`/mnt/dura/inkling/shell-logs/`). Numbers marked **[M]** are measured (LOG/live);
**[D]** derived from the byte model; **[I]** inference.

## 0. Deployed config (live boot, log:3733-3746)

`budget [1024]×8 blocks` (4-token blocks ⇒ K=4096 tokens/layer), `qw 1024`, `local 0`, `sink 4`,
`qsa_ctx 262144`, `cache 256 MiB, 2046 sets x 8 ways` (**16,368 lines**, = *2.0× one step's
selected lines*), `2 slots`, recipe kvarn6/6/6/5/5/5:4/5:4/4:4 ⇒ **11,520 B/token over the 8 full slots**
[engine `qsa_cache_key_bytes`: 1440 B/key averaged; matches LOG §4.1 and the scratch roofline audit].
VRAM 14,220/16,368 MiB ⇒ **~2.1 GiB free** (a 512–768 MiB cache is bootable).

Important: under `--ram-kv` `qsa_ctx = --ctx (262144)`, so `qs.nblk = 65536`, `nx = 64 WGs`,
buffers/grids are already the deepest case. **Only `ncand = (pos+1-QW)/4` varies with depth.**
Nothing recompiles or grows a grid with T; the T-terms are byte volume and hit rate only.

## 1. Budget of one decode step (K=1024, QW=1024, n=1, 8 full layers)

| term | 32k | 128k | ms @512 GB/s (32k / 128k) | measured |
|---|---:|---:|---:|---|
| (a) `qsa_score` key scan `ncand·256 B·8` | 16.3 MB | **66.6 MB** | 0.032 / **0.130** | 0.06 [M L-021b, 32k]; 0.09 [M L-017b, 131k] |
| (b) `qsa_sel` score-row passes (`4·ncand·4 B·8`) | 1.0 MB | 4.2 MB | 0.002 / 0.008 | 0.30 [M L-021b]; 0.29 [M L-017b] |
| (c) gather **hit** path f16 `4096·4096 B·8` | 134 MB | 134 MB | 0.26 | 0.26 [M L-017b, VRAM pool] |
| (c) gather **miss** path packed `4096·1440 B·8` | 47.2 MB | 47.2 MB | PCIe, not VRAM | +0.79 [M L-017b] … +5 [D] |
| (d) window `1024·4096 B·8` (f16 tail ring) | 33.6 MB | 33.6 MB | 0.066 | — |
| (d) 40 SWA rings (~2080 tok × 4096 B) | ~341 MB | ~341 MB | 0.67 | — |
| (d) `qsa_k` append / `qsa_q` / merge | — | — | — | 0.18–0.30 / 0.09–0.14 / 0.02 [M] |

(a) is at the roofline: 66.6 MB/0.130 ms = 512 GB/s; even at the LOG's 0.09 ms it would be >700 GB/s,
which is impossible on a 512 GB/s card — so the 131k profiler sample either ran a smaller `qsa_ctx`
or mis-attributes; either way the term is **≤0.15 ms and ~1 % of the step**. Nothing to win here.
Reading it from `kc` (VRAM) is correct.

(b) is **latency, not bytes**: 1 workgroup of 256 threads per row (grid `(n,1,1)`), 8 sequential
dispatches, 4 row passes + 2 emission passes × `ceil(ncand/1024)` quad iterations × 2 workgroup
barriers = **1,056 barriers/step at 128k** (288 at 32k) on one CU. 4.2 MB / 0.29 ms = 14 GB/s =
2.8 % of peak. Contribution to the slope: **≈ +0.2 ms** (0.29 − ~0.08).

(c) is the whole story. The **miss-path byte volume is depth-independent** (47.2 MB/step at both
depths) — only the cache hit rate can scale with T:
- cache holds the last ~2 steps of one sequence's selection (16,368 vs 8,192 lines/step);
- with the service's **2 resident slots** the per-step working set is 16,384 lines ⇒ the cache is
  exactly 1.0 steps ⇒ an interleaved second sequence guarantees near-total thrash;
- the selected fraction of the candidate universe falls 1024/7936 = 12.9 % (32k) → 1024/32504 =
  3.1 % (128k), so adjacent-step selection overlap (the only thing that can produce a hit in a
  2-step LRU) shrinks with T **[I]**.

Fit to the user's numbers: +5.1 ms (32k→128k bench) = 0.1 (score) + 0.2 (sel) + **~4.7 ms gather**
⇔ h₃₂ ≈ 1, h₁₂₈ ≈ 0, effective PCIe ~10 GB/s (LOG measures 14.3–14.6 GB/s streaming D2H; 5.8 KB
scattered reads land lower). Fit to the live non-spec curve (median ms/step: 16.55 @16k, 16.78 @32k,
16.87 @64k, 17.75 @96k, 18.9 @128k, 19.4 @160k) the slope is only **+2.1 ms**, i.e. h₁₂₈ ≈ 0.5–0.6 —
same mechanism, stickier real-text selections. Both are consistent; the discriminating number is the
probe's hit rate, which is not in any log.

Note the cache is **not** a byte saving even on a hit: a miss costs 47 MB PCIe + 134 MB f16 fill write
+ 134 MB f16 read (0.52 ms VRAM), against 47 MB PCIe + in-kernel KVarN decode with the cache off. At
h→0 the cache is a ~0.5 ms *tax*; the win is purely the hit path's 0.26 ms vs 3.3–4.7 ms.

(d): everything else is T-flat — the 1024-key exact window is served by the f16 tail (`tail2304 ≥
QW+32`, VRAM), the SWA rings wrap at RING, `qsa_k` appends only the new block, RoPE/reltab and the
merge are per-selected-key. `nblk` is `--ctx`-sized, not depth-sized. The live >170k jump (to ~30 ms)
is the separate pre-existing cliff, not this slope.

## 2. Zero-quality-loss optimizations to flatten 128k

**O1 (measurement, do first).** `AUX_PROF=1 sparse-probe deep131072 --prompt 32000 --steps 16 --modes qsa`
and `--prompt 122000`, globals `--qsa <v3t> --ram-kv`. Prints the per-kernel ms (`qsa_score`,
`qsa_sel`, `qsa_cache_fill`, `attn_qsa`) and `qsa-cache: key hit X% (hits/misses) … host MiB not
read` (`src/main.rs:1257-1263`, `engine.rs:6706`). That single pair of runs splits (c) into hit rate
vs PCIe rate and confirms/refutes the all-miss-at-128k fit.

**O2 (zero code, biggest/cheapest).** `CHERRY_QSA_CACHE_MIB=512` (4,092 sets, 32,736 lines = 4 steps
of slack/seq) or `768` (6 steps). 2.1 GiB VRAM free. Cache size never changes the math (only hit vs
miss; the hit path is the shipped f16 path), so results are bit-identical. If the +5 ms is the
2-step-reuse-distance cliff, this alone should recover 1–3 ms; if it recovers nothing, churn is
inter-step, not capacity, and O3 is required.

**O3 (structural, zero loss). Prefetch the near-miss ranks.** Have `qsa_sel` also emit the reserve
band (ranks K+1 … K+M, M≈K/2; the two-pass histogram already visits every candidate, so this is the
next threshold bin). Enqueue them for the cache **after** `attn_qsa` and place the barrier only
before the *next* layer's gather, so the prefetch fill overlaps the next layer's MoE (the CB order
dispatches MoE before attention — `engine.rs:3252/3425` vs `4469+` — so the branch appears parallel
and this overlap is legal; verify the branch dependency). Prefetch is quality-neutral by
construction: attention still reads exactly `sel`; the prefetch only changes what is resident. This
moves the 47 MB/step off the critical path instead of shrinking it, and directly targets churn.

**O4 (structural, zero loss). Packed cache lines instead of f16.** Store the pool cell bytes
(~5.8 KB/block) and decode on hit with the L-040 whole-row code image + axis hoist already in
`attn_qsa`. Same VRAM holds **2.84× more lines** (5.6 steps at 256 MiB, 11 at 512) and removes
134 MB/step of f16 write + 134 MB read. Bonus: hits become bit-identical to misses (today's hit path
is f16-trunc, the miss path exact KVarN — an existing hit/miss divergence). Gate: this changes the
oracle baseline from trunc16 to exact KVarN (a parity improvement, needs a KL/bit run).

**O5 (policy, zero loss).** Admission control: second-touch promotion or a scan-resistant
(LRU-K/clock) replacement. With a 2-step window, one-hit-wonder churn evicts exactly the lines that
would have been reused. Cheap, no math change.

**O6 (kernel, zero loss).** `qsa_sel`: one dispatch for all 8 layers (`grid.y = slot`, `slot` is
already a push word) and a multi-WG histogram with a single finalize, or 1,024 threads/quad-iteration
to cut `iters`. The 1,056 single-CU barriers are ~0.2 ms of pure serialization; D-DET order must be
preserved (prefix-scan emission already is order-exact).

**O7 (engine, verify first).** Hoist `qsa_q`/`qsa_score`/`qsa_sel`/enq/fill **before** the layer's
MoE dispatches (same-layer overlap of the fill with ~0.1 ms of VRAM-bound MoE; ~0.8 ms across the 8
full layers). Only safe if attention and MoE are sibling branches, which the CB order suggests.

**Not levers.** `qsa_score` is at roofline. K is nearly free in speed (+0.16 ms for 256→1024 per
L-017) but costs 47 MB/step of host bytes when it misses. **DFly2-KV is not a KV format**: L-076 is a
205.5 MiB drafter GGUF converter (Phase-2 step 1, CPU-only, loader/shader/oracle pending). It cannot
reduce the per-step gather; and speculation at depth is currently at parity (live 122k: 19.17 ms/token
with 144/166 drafted vs 18.92 non-spec median). "150+ tok/s with DFly2-KV" at 128k requires the same
per-round fix (the 4-row verify pays `attn_qsa_u`'s union gather, ~1.5–2× one row) plus an
acceptance/drafter-depth win — not a compression lever on this slope.

## 3. Verdict

The 128k penalty is **not** the indexer and **not** the selector: score is 66.6 MB/step at the
512 GB/s roofline (+0.1 ms) and select is 4.2 MB of pure barrier latency (+0.2 ms). It is the
`--ram-kv` gather falling back to 47.2 MB/step of host KVarN reads because the 256 MiB cache holds
exactly 2.0 steps of a K=1024 selection (1.0 with the service's 2 slots) and 128k selections churn
past that reuse distance. Byte-for-byte the slope is accounted for at h₃₂≈1 → h₁₂₈≈0 (bench) or
≈0.5 (live). Zero-loss path to ~14–15 ms at 128k: O2 (cache 512/768 MiB) + O3 (near-miss prefetch
overlapped with the next layer's MoE) + O4 (packed lines, 2.8× capacity), with O5/O6 as free cleanup.
