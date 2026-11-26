# aux1 Inkling 2 core — handoff and roadmap (state 2026-11-24, evening)

Read this first when picking the core up again. It says what runs, how fast, what is switched off and why, which
designs are decided, and what to do next in order — each item with its evidence and first step. Details live in
`bespoke-infer/cores/aux-inkling2-vulkan/engine/LOG.md` (L-007 .. L-025) and `bespoke-infer/kernel-kb`
(platform `gfx803`, `deadends.md`). Update this file as items land or die.

## 1. What runs

- **Service:** `aux-inkling2.service` on aux1 (systemd, enabled at boot) runs the bespoke shell
  (`~/inkling/bin/bespoke-shell ~/inkling/shell-aux-inkling2.toml`): web UI + OpenAI-compatible API on
  **http://192.168.1.4:8080**, model id `inkling-2-mini`, 262k context. The shell starts the core lazily on the first
  request (`~/inkling/bin/aux-inkling2-vulkan serve` on 127.0.0.1:8097). Logs: `~/inkling/shell-logs/`.
- **Deployed build:** commit 77be693 (later commits only add debug tools / docs). Model: unsloth UD-IQ3_XXS GGUF
  (`~/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`), KV k6v6, 8 resident slots.
- **Deploy:** `cargo build --release -p aux-inkling2-vulkan` (repo `~/Projects/Bespoke-inkling`, branch `inkling/aux`;
  binary in `/mnt/off/bespoke/target/bespoke-inkling/release/`), scp to `aux:inkling/`, copy to `~/inkling/bin/`,
  `sudo systemctl restart aux-inkling2`.

## 2. Measured performance (card B at 75 W)

| | Server (end to end) | Offline | Floor |
|---|---|---|---|
| Decode, 1 user | 25.0 tok/s | 26.5 tok/s (37.8 ms/token); 32k context ~45.5 ms | ~15 ms (bandwidth only, cards sequential) |
| Decode, 8 users | — | ~47 tok/s aggregate (171 ms/step) | |
| Prefill, ~4.8k prompt | 203 tok/s | 4k prompt `forward --pipe`: 17.3 s = 237 tok/s | ~600-800 tok/s |
| Prefill, 27-token prompt | 1.7 s to the first token | | |
| Mixed: one prompt prefilling, another user decoding | decoder gets ~1 token per ~2 s tick | | |

Correctness (current build): G3 bit-identical at chunk 4 / 16 / 32 (chunk 1: one-microbatch vs solo differs by the
known batch-size kernel difference, pipelined exact); G4 bit-identical; `mixed-check` exact; KL vs llama.cpp 0.0033
(prefill path) - 0.0040 (decode path), top-1 ~96 %.

## 3. Switched off, and why

- **mmv7 dense** (batched decode mat-vecs; 8 users 145 instead of 171 ms/step): opt-in `AUX_MMV7=1`. Inside the
  engine it races: `decode-check` reps diverge (0.02-1.5 logits, up to 30). Alone it is bitwise deterministic
  (`mmv7-stress`, ~12k dispatches, all formats and wave counts, both cards). LOG L-021.
- **mmv7 MOE** (grouped experts for small batches; 8 users ~108 ms/step; also the right kernel for short prompts):
  opt-in `AUX_MOE7=1`; diverges by up to 15 logits on its own (dense mmv7 off). LOG L-020 / L-024.
- **Multi-row batches of one sequence below 16 rows** use the prefill kernels (the decode kernels are
  nondeterministic for them even without mmv7: ~2 runs in 8). LOG L-019.
- **ctrl gain / forget GEMMs are not grouped** on the prefill path (grouped, they made prefill logits
  nondeterministic under mixed load; root cause unknown). LOG L-020.

## 4. Hardware facts that bound the design

- Per card: ~220 GB/s streaming read under the caps; FP32 ~4-5.5 TFLOPS at the capped clocks (card B ~800-900 MHz at
  75 W, card A ~1200 MHz at 100 W); 2 waves / SIMD for every GEMM variant (VGPR- and LDS-limited).
- **No device-side cross-card sync.** gfx8 caches system memory in L2, CPU writes don't invalidate it, shaders cannot
  write L2 back (gfx9+), RADV exposes no uncached memory type on Polaris: a running kernel never sees the other card's
  (or the host's) flag. Sync only at submission boundaries: **~39 us per host-mediated hop**. LOG L-025.
- **Card B's link:** behind the B450 chipset at PCIe 2.0 x4 (5 GT/s, shared uplink): 1.27 GB/s read, 1.10 GB/s write
  from / to host memory; card A (CPU x16 Gen3) ~11 / 9 GB/s. Board: Gigabyte B450 AORUS ELITE (no x8/x8). LOG L-025.
- Dependent dispatch + barrier ~2.3 us, grid barrier inside one card ~1.8 us (`grid-test`). Small decode stages
  actually cost 8-25 us each (their own dependency latency).
- Imported host memory (userptr) adds ~14 us per MB to every submit: never import large host areas.
- ACO's device-scope acquire does not invalidate the vector L1: cross-workgroup data within a card needs coherent
  loads.
- **Power:** both cards share one daisy-chained PCIe cable (PSU fix pending, 2026-11-24). Overnight ~10 compute-ring
  hangs (mostly card B) and several abrupt resets, also on decode-only loads. Card B capped 85 -> 75 W (udev rule
  `/etc/udev/rules.d/31-amdgpu-powercap.rules`; costs ~15-20 % prefill). After the PSU fix: try 85-100 W again with
  `repro.sh` + `mixed-check` soaks. GPU recovery is disabled: a hung card needs `sudo systemctl reboot`.

## 5. Decided architecture (and what was rejected)

- **Keep the layer split** (card A layers 0-11 + head, card B 12-23; 7 segments per token, host hand-offs) and run
  several microbatches pipelined across the cards (`run_many` takes any number of batches; long prompts keep both
  cards busy).
- **Rejected: splitting each layer across both cards** (tensor / expert parallel): every sync is a ~40 us host hop
  (96 per token: ~4 ms against ~9 ms saved) and prefill all-reduces cost ~16 ms each over card B's link. ~12 % decode
  at best, prefill neutral, large rewrite. LOG L-025.
- **Rejected: buying an 8x RX 580 mining rig**: single-stream decode is latency-bound and would not improve (more
  hops, x1 risers); only multi-user throughput (~3-4x) and VRAM would.
- **Decode direction:** inside each card — stage fusion and persistent kernels per segment (grid sync works within a
  device). A naive megakernel (one phase per old dispatch) saves only ~1 ms; the gain must come from fusing row-local
  stages and cutting dependency latency.

## 6. Roadmap, in order

1. **Find the mmv7 race** (biggest unlock: batched decode 171 -> ~108 ms/step with MOE7, short-prompt latency,
   speculative decoding). Known: first divergence always in logical card A's segments 3 / 5 (layers 6-11, passes 2-3:
   loop controls / messages), follows the layers when the physical cards are swapped (software); not a stale read
   (`AUX_FILL_ALL=0` refills every buffer before each rep, still diverges); not missing barriers alone (earlier
   `AUX_NO_GROUPS` runs still diverged); rep 0 is often the odd one. Next: per-dispatch dumps inside segments 3 / 5
   (debug scratch, `AUX_DEBUG=1`) comparing reps to find the first kernel whose output differs; check every kernel
   that *reads* an mmv7 output for missing coherent loads / L1 staleness (the ACO acquire issue above).
   Repro: `AUX_TUNE_DIR=/tmp/tune7 AUX_MMV7=1 AUX_KV=k6v6 ./aux-inkling2-vulkan --model $M decode-check mA.tokens
   mB.tokens --steps 48 --reps 5` (+ `AUX_DUMP_XCH=<file>` for per-segment checksums).
2. **Correct small-batch expert path** (if 1 stalls, build one fresh): prefill GEMMs cost ~15 ms per visit regardless
   of tokens (each expert tile walks K in 144 decode + barrier steps), so a 27-token prompt takes 1.7 s and mixed
   loads stall. A grouped expert mat-vec (decode each active expert once, dot with its few tokens) would stream
   ~150 MB per visit (~0.7 ms). Target: TTFT for short prompts ~0.2-0.3 s.
3. **Decode stage fusion / persistent kernels.** First an hour-long experiment: the q/k/v loop-control chain as
   separate dispatches vs one persistent kernel with grid barriers vs row-local stages fused — sizes the real gain
   (estimate: 37.8 -> ~28-30 ms with fusions, ~22-25 ms with persistent kernels per segment).
4. **Speculative decoding** (no MTP heads in the GGUF; use an n-gram / prompt-lookup drafter): verifying k tokens
   costs about one step; ~1.3-2x on code / repetitive text. Needs the fast correct few-row path (1 or 2).
5. **Card balance** after the PSU fix: card B is the prefill bottleneck (busy ~85 % while A idles ~1/3). Raising B's
   cap is the cheap lever; moving layer 12 to A (+12-14 % prefill) costs ~11-25 % of KV capacity (needs per-card
   full / sliding / conv visit counts instead of the fixed 4 / 20 / 24).
6. **Single-card variant (owner wants it measured, 2026-11-24):** the alternative to this box is two independent
   boxes, each one RX 580 + host RAM running the whole model with a hot-expert cache in VRAM (~55 % of experts
   resident) and misses computed on the CPU or streamed (JunkInfer / Strata style). Estimate (unverified): ~17-22
   tok/s per user, ~120-160 tok/s prefill, ~70-80k tokens of KV per box. Test it on AUX1 itself before buying
   anything: card A only (x16 slot), card B idle, cold experts in AUX1's 32 GB RAM. Compare against the dual-card
   engine on the same prompts: 1-user decode, 2- and 4-user aggregate decode, short / long prefill, expert hit rate
   over a real conversation, usable context.
7. **Smaller items:** server prefill trails offline (203 vs 237 tok/s: chunking / call structure, unanalyzed); the
   residual rare 2-sequence decode divergence (0.007-0.028, ~1 rep in 3, without mmv7; L-023).

## 7. Validation checklist (run before every deploy)

On aux1 in `~/inkling`, `M=/home/vene/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`, `export AUX_KV=k6v6`,
service stopped (`sudo systemctl stop aux-inkling2`). Write long runs' output to a file on aux and check
`cat /proc/uptime` afterwards (a reset loses ssh output); never `pkill -f` a pattern that matches the ssh command.

- Self-tests: `./aux-inkling2-vulkan --model $M selftest --device 06:00.0` and `--device 05:00.0` (74 checks each).
- G3: `multi-check --len 64 --chunk {1,4,16} mA.tokens mB.tokens` (chunk 4 / 16: all four dlogits 0).
- G4: `state-check d1k.tokens` (both lines `bit-identical true`).
- KL: `forward --chunk 1 d256.tokens x.f32` and `forward --chunk 64 --pipe d256.tokens y.f32`, then
  `python3 cmp_logits.py ref/deep.ref.f32 x.f32 200058` (mean ~0.003-0.004, top-1 ~96 %).
- Races: `mixed-check mA.tokens p2k.tokens --reps 3` (prefill seq final 0.000) and
  `decode-check mA.tokens mB.tokens --steps 48 --reps 4` (identical).
- Speed: `bench-depth --depths 0,32768 --seqs 1` / `--seqs 8`; `forward --chunk 1024 --last-only --pipe p4k.tokens
  /dev/null`.
- `sudo dmesg | grep -cE "GPU fault|ring.*timeout"` must stay 0.

## 8. Debug tools added this round

`mixed-check` (decode + prefill in pipelined microbatches), `decode-check` (two sequences decoding in one batch),
`mmv7-stress` (bitwise determinism of one kernel), `xsync` (cross-card sync / link probe), `forward --pipe`,
`AUX_ITEM_STATS` (expert tile fill), `AUX_NO_GROUP=<tag>` (ungroup one dispatch group), `AUX_PF_FAM=dense,attn,moe`,
`AUX_NO_MMV7` / `AUX_NO_MMV3`, `AUX_FILL_ALL=<hex>` (refill all buffers between reps), `AUX_POISON_SCRATCH`,
`AUX_DUMP_XCH`, `AUX_MB_SEQUENTIAL`, `AUX_MB_ORDER_CARD`, `AUX_SERIAL_CARDS`, `AUX_WSKIP=0`, `AUX_MOE7=1`, `AUX_MMV7=1`.

## 9. Done / rejected (do not redo without a reason)

- Done: mmv6 (all expert + dense formats; byte-oriented K-quants), gemm2 + dq16 + raw staging + wave skip, attn_pf,
  attn3, pipelined prefill across chunk pairs, direction-only hand-offs, stage grouping, split-K by shape, 1024-row
  chunks, card B power cap.
- Rejected (kernel-kb deadends): mmv2, mmv5, mmv8 (wave staging), sign-mask table, generic dq8 in mmv6, unaligned
  loads, aligned + funnel loads for IQ2 / IQ3 / Q8_0 (slower, L-023), fused SiTU, naive megakernel, stage-exact
  barriers, dma-buf exchange, 32-token expert tiles (-7 % small chunks, +8 % large), 2048-row chunks, per-layer
  cross-card split (L-025), device-side cross-card flags (impossible on gfx8 / RADV).
