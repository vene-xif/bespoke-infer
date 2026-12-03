# Vision slowness audit — cherry-inkling2-vulkan

Read-only forensics. No repo files modified, no GPU commands run.
Sources: `/mnt/dura/inkling/shell-logs/core-inkling-2-mini.log` (3636 lines, restarts included),
`/mnt/dura/inkling/shell-logs/requests.jsonl` (1645 entries), and the tree at
`bespoke-infer/cores/cherry-inkling2-vulkan/{src/serve.rs,engine/src/vision.rs,engine/src/engine.rs,engine/src/gpu.rs}`
plus `bespoke-infer/sdk/serve/src/{server.rs,request.rs}` and `bespoke-infer/shell/src/{main.rs,cores.rs}`.

---

## 1. Verdict

**The vision tower is not the cause of the ~120 s.** Across all 23 image-bearing requests on
2026-11-30 (13:17 → 21:39), the wall-clock split is:

| phase | total | share |
|---|---:|---:|
| vision encode (uncached image) | **11.4 s** | **0.87 %** |
| prompt prefill incl. injected image rows | 19.6 s | 1.5 % |
| **decode** | **1282.4 s** | **97.6 %** |

23 requests, 1313 s wall, **84 487 generated tokens** (avg 3673/request).

The 120 s is `output_tokens / decode_rate`:

* the image questions have a 57–102-token text prompt (`usage.prompt_tokens`) plus 689–1008 image rows; the
  model then emits **2183–7656 tokens** per answer (`predicted_n`), i.e. 2.4 k–7.7 k tokens to "describe an image";
* plain decode on the currently-running server config is **37–39 t/s** (down from 67–76 t/s on the 13:xx/14:xx
  configs), so 4224 tokens = 113 s; 6589 tokens = 103 s;
* image turns are **denied the DSpark drafter** (`serve.rs:415`), so they decode at ~38 t/s where the same server
  gives text turns 65–71 t/s;
* the client sends `stream:false`, and **no 120 s deadline exists anywhere in the serve path or bespoke-shell**
  (§6). The deadline is the client's (antigravity/agent HTTP timeout), and it is measured against the *whole*
  non-streamed generation.

Worst cases, all with 95–99 % of the time in decode:

| start | total | prefill | out tok | decode | vision gap | t/s | note |
|---|---:|---:|---:|---:|---:|---:|---|
| 13:36:39 | 79.8 s | 0.77 s | 5199 | 78.6 s | 460 ms | 66.1 | |
| 19:01:50 | 78.2 s | 0.93 s | 4998 | 77.3 s | **5 ms** (cache hit) | 64.7 | |
| 19:05:35 | 104.5 s | 0.94 s | 6589 | 102.9 s | 715 ms | 64.1 | 14 overlapping reqs |
| **21:34:36** | **115.1 s** | 1.18 s | 4224 | 113.2 s | 714 ms (MISS) | 37.3 | concurrent 40 k-token stream |
| **21:39:15** | **67.4 s** | 0.81 s | 2577 | 66.6 s | **18 ms** (HIT) | 38.7 | retry of the same prompt+image |

The 21:34/21:39 pair is decisive: **identical prompt (758 tokens) and identical image bytes**; the retry had
*zero* vision cost (18 ms cache hit vs 714 ms encode) and still took 67 s. Vision cannot explain either request.

Log corroboration: `job: prompt 758 (reused 0, prefill 1.18s = 642.4 t/s), generated 4224 in 113.17s = 37.3 t/s,
drafted 0 accepted 0` (log:3626) and `generated 2577 in 66.61s = 38.7 t/s` (log:3635). An older server even hit
`generated 4080 in 119.09s = 34.3 t/s` (log:120).

**"Timing out half the time"** = the retry pattern above (failure at 115 s → re-issue 5 min later) plus one
client abort visible in requests.jsonl: at 21:39:16 a `stream:true` request with `completed:false` was dropped by
the client after 74.0 s (`wait_ms` 41 ms, no usage chunk). A job line with `generated 4470 in 118.46s` (log:3633)
has **no matching entry** in requests.jsonl — either a client that gave up before any response body was logged,
or a caller that bypassed the shell.

---

## 2. What vision actually costs (measured, not inferred)

`vision.rs` already has the instrumentation (`CHERRY_VISION_TIME`, `vision.rs:607-620, 686-698, 960-972`). Log
lines 456–553:

```
vtime 640x640  256 tok [stream true]: total 172.6 ms | preproc 1.3 stagehost 2.1 (of which streamwait 145.0) proj+readback 15.3
vtime 1680x960 1008 tok [stream true]: total 694.2 ms | preproc 13.3 stagehost 9.9 (of which streamwait 590.1) proj+readback 71.4
vtime 1680x960 1008 tok [stream true]: total 683.0 ms | preproc 13.8 stagehost 8.4 (of which streamwait 589.3) proj+readback 62.3
[vtime] emb MISS: hash 0.2 ms decode 6.8 ms encode 694.2 ms cache-write 3.0 ms
[vtime] emb cache HIT …: hash 0.2 ms cache-read 2.4 ms
```

So, per **new** image: 0.17 s (256 merged tokens) to 0.69 s (1008 tokens). Per **repeat** image: 1.6–2.4 ms
(disk cache). In-serve gaps (requests.jsonl, `ms − prompt_ms − predicted_ms`) match exactly: 460–733 ms on a
cache miss, 3–18 ms on a hit.

### Pipeline, step by step

1. **Decode** (`vision.rs:386-400`): `image` crate, EXIF orientation, RGB8. 1.6–7.0 ms. CPU.
2. **Resize + normalize** (`vision.rs:402-480`): aspect-preserving fit to `max_tokens*4*400 = 1.64 Mpx`, both
   sides rounded up to 40 px (`fit_size`), pad value pre-normalized to −1.0353, bilinear taps hoisted per axis,
   fused u8→f32 normalize. Single-threaded CPU, 13.3 ms at 1680×960; allocates a fresh `Vec<f32>` of up to
   18.5 MiB. **Not a bottleneck.**
3. **Host staging** (`vision.rs:651-675`): the pixel plane is memcpy'd into a pinned host allocation
   (`host_img_sl.write`, up to 18.5 MiB) and the RoPE position table is rebuilt on CPU for every image — the
   whole 32×32×1024 table is read out of the mmproj mapping (4 MiB), bilinearly resampled (`interp_posemb`,
   `vision.rs:485-505`, up to 4.2 M f32 taps), then written to a second pinned allocation (up to 15.8 MiB).
   8.4–9.9 ms measured.
4. **ViT, 23 blocks** (`vision.rs:731-914`): full-row GEMMs, single-chunk bidirectional attention
   (`vit_attn.comp`, 256 threads/WG, 32 queries × 16 heads per WG, online softmax over all keys).
5. **Projector** (`vision.rs:915-948`): copy the 27 MiB `mm.1|mm.2` pair into the slot area, 2×2 unshuffle
   (`vit_unshuffle.comp`), 4096→4096 and 4096→2304 Q8_0 GEMMs, then copy the result to the readback buffer and
   `read()` it to host. 61–75 ms.
6. **Cache** (`serve.rs:137-181`): SHA-256 over the image bytes + cap + mmproj hash → key; the 8.9 MiB
   `[1008][2304]` f32 embedding is written to `~/.cache/cherry-inkling2/vision/<key>_<len>.f32`. Cache write
   0.8–11 ms, read 1.6–2.4 ms + a 8.9 MiB `Vec` allocation (`serve.rs:153-159`).
7. **Injection into the text pass** (`serve.rs:638-648`, `engine.rs:2794-2801`): each image row is copied into the
   host-visible `emb` BAR buffer row-by-row (9 KiB each; 689–1008 rows ⇒ 6–9 MiB of writes), bypassing
   `token_embd_norm`; `has_img` also **disables the pre-recorded command-buffer replay for that batch**
   (`engine.rs:4059-4062`), so the prefill tick is re-recorded.

### Submits / fences / PCIe per image (uncached)

* **23 host→device block copies** of `BLK_BYTES = 14_022_656` B = **322.5 MB (307.6 MiB)** on the transfer queue
  (`copy_blk`, `vision.rs:1054-1059`), ping-ponged into two 14 MiB slots.
* **23 compute submits** (one command buffer per block, `vision.rs:748-749, 903-906`) + **23 copy submits** +
  **1 projector submit** = **47 `vkQueueSubmit`s**.
* **26 fences created and destroyed per encode** (2 parity copy fences `ft2`, 23 per-block compute fences `fqs`,
  1 projector fence; freed at `vision.rs:949-956`) — plus 2 waits per block in the copy loop.
* **~350 MB per image**: 322.5 MB blocks + 27.0 MiB projector pair + 18.5 MiB pixels + 15.8 MiB position table
  (all host→device) + 8.9 MiB readback, plus the 6–9 MiB row-wise `emb` writes on the text side.

### It is PCIe-stream bound, not kernel bound

`590–596 of 694 ms` for a 1008-token image is the host **waiting for block copies** (`streamwait`). The parity-fence
overlap (`vision.rs:705-767`) works — the copy of block *i+1* is submitted before block *i* computes — but the
copy and compute cost the same (~25 ms each), so there is nothing left to hide behind. **322.5 MB / 0.59 s ≈
546 MB/s**, and 145 ms for a 256-token image ⇒ 2.2 GB/s. Both are far below PCIe 4.0 x16; the second number shows
the transfer queue can go ~4× faster, so the large-image case is losing bandwidth to compute contention (each
ViT block streams the 33 MiB K/V set through its query tiles) and/or page behaviour.

The host region is a plain anonymous `mmap(MAP_POPULATE)` imported with `VK_EXT_external_memory_host`
(`gpu.rs:1066-1083`, `392-400`): **never `mlock`ed**, so "344 MiB pinned host" (engine.rs:1485) is nominal. That
is both a stability hazard for DMA and a plausible cause of the variable 0.55–2.2 GB/s.

---

## 3. Serve-loop interaction

* **The encode runs inline on the single worker thread**, in the admission loop, holding `e.borrow_mut()`
  (`serve.rs:351-361`). It cannot overlap with any text tick, so each cache-miss image stalls *both* active slots
  for 0.17–0.7 s. That is bounded and visible only as a latency blip; it is not the 120 s.
* Scratch is deliberately carved from idle text buffers — `gu`, `act`, `part`, the logits readback
  (`vision.rs:1-10, 319-373`; `engine.rs:2630-2637`), which is why encode is only legal between passes.
* **Image turns never speculate** (`serve.rs:410-415`: `a.spans.is_empty()` is required). Every request in the
  image table logs `drafted 0 accepted 0`. Same server, text turns: log:3603 `job: prompt 359 … 70.7 t/s,
  drafted 127 accepted 99` and log:3628 `job: prompt 40599 … 65.5 t/s, drafted 4100 accepted 3655`. So the
  image turn's 37–39 t/s is the **plain** rate and the drafter would give ~1.7–1.8×.
  The gate is justified (speculative batches have no injection path: `serve.rs:641-645`; drafter KV would be
  built from `IMG_TOK`), but it is applied to the *whole job*: a follow-up turn whose image span is already below
  `reused`/`fed` and whose new rows are pure text also loses speculation.
* **Prefix reuse is lost on image retries** (`reused 0` at 21:34 and again at 21:39 despite identical tokens and
  spans) — costs one 0.8 s prefill per retry, not the 120 s. `lcp_imgs` (`serve.rs:217-234, 1088, 1213`) demands
  tuple-identical spans; why it missed here is not proven (the sequence holding the span was detached in
  between). Minor.
* **Image prefill is not slow**: 758 rows at 806 ms = 941 t/s, versus 987 text rows at 1.46 s = 674 t/s on the
  same server (log:3635 vs log:3628). Injected rows cost the same per token as text rows.
* Concurrency is *not* the driver: the 21:34 image job shared the GPU with a 40 k-token streaming job and still
  ran at 37.3 t/s versus 38.7 t/s solo (−4 %).

---

## 4. Decode rate regression (the actual performance problem)

Same binary, three configs, plain-decode `predicted_per_second` from the image requests:

| server config (from the startup banner) | image decode rate |
|---|---:|
| 13:xx–14:25, KV in VRAM (`1088 KV pages … 3332 MiB`), no `ram-kv` | **66–76 t/s** |
| 19:01–19:05 (transition) | 64 t/s |
| 21:xx, `ram-kv: KV pool pinned in host RAM, VRAM freed 3600 MiB`, `qsa … budget 1024, local 0` | **37–39 t/s** |

Half the decode throughput is gone between 14:25 and 21:39. On the 21:xx config even *speculative* text turns
fell to 45–70 t/s (they were 95–120 t/s earlier). The image turn inherits this plus its no-drafter penalty.

If the 21:39 image job had run at the 14:xx plain rate (76 t/s) it would have taken 34 s; at the earlier
speculative rate for text (~110 t/s) it would have taken 23 s.

---

## 5. Things that are *not* the problem (checked, with evidence)

* **Image decode / resize / normalize**: 1.3–15.4 ms, single-threaded but off the critical path
  (`vision.rs:386-480`). 1008 tokens is the cap (`CHERRY_VISION_MAX_TOKENS`, default 1024,
  `vision.rs:155, 650`), so "giant patch count" is bounded at 4096 patches / 4097 attention rows.
* **Attention kernel pathology**: O(n²) by construction, but 23 blocks × 4097² × 16 heads × 64 dims is hidden
  inside the ~0.6 s copy-bound loop; `vtime` attributes 85 % of encode to copy waits, not compute.
* **Base64 / download overhead**: images must be inline data URLs; remote URLs are refused
  (`sdk/serve/src/request.rs:66-89`). Body limit is already raised to 64 MiB in both the core
  (`sdk/serve/src/server.rs:850-855`) and the shell (`shell/src/main.rs:86-89`). Cost is a whitespace-strip copy
  plus `base64` decode, single-digit ms for a few-MiB screenshot. The client re-uploads the whole base64 image
  every turn (localhost) — wasteful but ~ms.
* **SHA-256 cache key**: measured 0.1–0.2 ms on small test images (`[vtime] emb MISS: hash 0.1 ms`); ~5–15 ms
  for a multi-MB screenshot. Negligible.
* **Vision cache**: works. Same image → 1.6–2.4 ms readback (`serve.rs:153-159`).
* **GPU device-loss events** (95 s 500s on Nov 28, `fence status: logical device lost`) are a separate failure
  class; none of the Nov 30 image requests hit them (all 200/completed).

---

## 6. The 120 s deadline is client-side

* `bespoke-shell` forwards with `reqwest` and **no timeout** on the upstream call (`shell/src/main.rs:151-192`);
  the only timeouts are the 2 s/5 s health probes and the 20 s SIGTERM wait (`shell/src/cores.rs:176-180, 208`).
* The core (axum + SDK) sets no response deadline either. `wait_ms` in requests.jsonl is stamped when the
  response *headers* arrive (`shell/src/main.rs:188-190`), which is why every `stream:false` entry has
  `wait_ms == ms` — non-streaming means zero bytes (and zero heartbeat) for the entire generation.
* The only `120` in the repo near this path is `load_timeout_s = 120` in `configs/shell-cherry-ling.toml:17`
  (model-load readiness), unrelated.
* Consequence: with `stream:false`, a client read/idle timeout of 120 s is effectively a cap on *total generation
  time*. Streaming would turn it into an inter-token deadline that a 38 t/s decode never trips.

---

## 7. Fix recommendations, ranked by effect on the 120 s

1. **Cap the answer length for image turns.** The server default is `--max-tokens 32768`
   (`cores/cherry-inkling2-vulkan/src/main.rs:135-136`), used when the request omits `max_tokens`
   (`sdk/serve/src/server.rs:1063-1064`). 4224–7656-token descriptions are the whole problem: at 38 t/s,
   1024 tokens = 27 s, 2048 = 54 s. Either the client sets `max_tokens` (1024–2048) + a stop sequence for
   descriptions, or image-bearing requests get a lower `default_max_tokens`. **Expected: 113 s → 27–54 s.**
2. **Stream image requests.** Removes the all-or-nothing deadline; the client sees tokens at 38 t/s. Zero server
   change. **Expected: eliminates the timeout failure mode even when a long answer is wanted.** (The core already
   emits SSE; `serve.rs` progress plumbing exists.)
3. **Recover the lost decode throughput.** 38 t/s on the current `ram-kv` + `qsa … local 0, budget 1024` config
   versus 67–76 t/s with KV in VRAM. This is worth more than any vision work: at 67 t/s the 21:34 request would
   have been 63 s. Re-run the KV-recipe/QSA A/B before touching vision.
4. **Allow speculation on image *continuations*.** Replace the `a.spans.is_empty()` test (`serve.rs:415`) with
   "no `IMG_TOK` row in the *unfed* portion of this tick, and every span end ≤ `a.reused`". First turns still
   can't speculate (the drafter has no image injection), but later turns in an image conversation can, at the
   measured 65–71 t/s vs 38 t/s. Requires the drafter KV at the reuse depth to be valid across the span; lower
   acceptance is expected (target is image-conditioned, drafter is not) — measure.
5. **Keep the tower resident when VRAM allows.** The 21:xx banner shows `VRAM 13941 / 16368 MiB` → 2.4 GB free;
   the tower is 344 MiB. Adding a "pin mmproj in device-local memory" path removes the 322 MB/image stream and
   turns a 0.69 s encode into a ~0.1 s one. Matters for first-image latency and for the head-of-line stall, not
   for the 120 s.
6. **Fix the streaming bandwidth itself** (if residency is off): `mlock` the `HostMem` region
   (`gpu.rs:1076-1083`) or allocate it through Vulkan `HOST_VISIBLE|HOST_COHERENT` instead of an imported
   anonymous mapping; then re-measure with `CHERRY_VISION_TIME=3` (raw copy benchmark, `vision.rs:686-698`).
   A 4× gain here (546 MB/s → 2.2 GB/s) cuts encode to ~0.25 s.
7. **Small vision cleanups**: cache the interpolated position table per `(npw,nph)` (it is identical for every
   image of the same size) or interpolate it on the GPU; stage pixels in device-local memory instead of having
   `vit_patch.comp` gather them from host GTT with scalar loads (`vit_patch.comp:14-21`, reads `host_img_sl`);
   create the 26 command buffers/fences once per engine instead of per encode.

Do **not** spend time on resize/decode/base64/cache-key: measured at 1–15 ms each.

---

## 8. Open questions (not answerable from the logs)

* Why the model emits 2.4 k–7.7 k tokens for a ~70-token image question. Nothing in the logs shows the sampling
  parameters or the prompt text; if the answer is a runaway (repetition) rather than a requested long
  description, that is a separate quality bug and fix #1 only masks it. requests.jsonl records only usage/timings.
* Exact identity of the 118.46 s job (log:3633): no requests.jsonl entry — most likely a client that gave up
  before any response body was recorded.
* The 546 MB/s block stream should be re-measured with the tower resident vs imported-host to separate PCIe
  bandwidth from compute contention.
