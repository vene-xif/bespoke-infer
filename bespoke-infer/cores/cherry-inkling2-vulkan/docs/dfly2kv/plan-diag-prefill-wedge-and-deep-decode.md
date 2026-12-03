# Diagnostic Mission: Root-Cause (1) 100k–131k Live Prefill TDR Wedge & (2) 32k+ Speculative Decode Slowdown

## Context & Rules
- VENE (`192.168.1.2:8095`) is currently unreachable, so you (`omp-cc-worker`) have **exclusive GPU access**.
- **DO NOT edit/commit code yet** — this is a fast, high-precision **diagnostic + root-cause + fix-blueprint** pass! (Stop `inkling2_bespoke` during GPU profiling, and **restart `inkling2_bespoke start`** at the end so `:8088` is left live and healthy.)
- Write your complete findings + concrete fix blueprints to:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/report-prefill-wedge-and-deep-decode.md`

## Part 1: Root-Cause the 100k–131k Live HTTP Prefill `ring comp_1.3.0 timeout` (~95–103s)
Evidence already known:
- `journalctl -b 0` shows **10-second `amdgpu` compute ring TDR** (`ring comp_1.3.0 timeout`, NOT a page fault!).
- Offline `forward --chunk 512` at 131k does NOT wedge (~310–339s, 0 device losses).
- Live `serve` at 100k–131k wedges at ~95–103s even with QSA and `--ram-kv` disabled.

Investigate:
1. Read `src/serve.rs`, `engine/src/dspark.rs`, `engine/shaders/dspark_attn.comp`, and `engine/src/engine.rs` (`attn_pf` grid split & `spec=1` prefill injection):
   - What is `serve`'s prefill chunk size vs `forward --chunk 512`?
   - Does `serve` run `dspark_attn.comp` (or `dspark_prefill`) on every chunk with `spec=1`? Does `dspark_attn.comp` have a `grid.z` key-split for long context, or does a single dispatch scan `0..pos` for 512 rows until it hits 10 seconds around `pos ~ 50k–90k`?
   - Or does `serve` submit multiple chunks / a single huge command buffer without splitting, or is `attn_pf` without `kvarn` missing `grid.z` key-split (remember `L-020a` added `grid.z` key-split to `attn_pf` — check if it ONLY triggers for KVarN or for block-32 too!)?
2. Run a **fast, safe discriminator** (do NOT deliberately wedge the GPU repeatedly if you can measure single-chunk wall time at `pos = 32k`, `64k`, `96k` with `AUX_PROF=1` to see which single kernel is scaling toward 10,000 ms!).
   - Compare `serve` with `--draft` vs `--no-draft` (or inspect per-kernel `AUX_PROF=1` time of a 512-row chunk at 64k–96k).
3. Pinpoint the **EXACT kernel + line numbers** hitting the 10s TDR and design the exact fix (e.g., `grid.z` key-split in `attn_pf` for block-32 too, or `dspark_attn` key-split / chunk cap at depth).

## Part 2: Complete Millisecond Breakdown of 32k–131k Speculative Decode (`~41–44 tok/s` vs `~99–103 tok/s`)
Evidence already known:
- At ~300 tokens: live `:8088` hits **`99.3–103.0 tok/s`**.
- At 32k: live `:8088` drops to **`41.5–43.5 tok/s`** even with **`21/27` (`78%`) drafted tokens accepted** (`~2.9–3.0 tok/round` → implies **`~68–72 ms` PER SPEC ROUND**!!).
- Plain `n=1` decode at 32k is only **`14.4 ms/step`** (`69.4 tok/s`) — so **speculative decoding at 32k (`41.5 tok/s`) is currently SLOWER than plain non-speculative decode (`69.4 tok/s`)!!**

Investigate:
1. Run `AUX_PROF=1` on `spec-check --widths 0,3` (with `--qsa v3t --ram-kv` and `p0` recipe + Intuit drafter) at **prompt 300**, **prompt 32,000**, and **prompt 90,000** (or 131k if fast):
   - Measure **BOTH** GPU kernel sum AND wall-clock `ms/round` (to separate GPU compute vs host/sync/PCIe stall!).
   - Break down **every component** of a `W=3` (`n=4`) round at 32k vs 300:
     - Main verify (`n=4`): `mmv7_moe`, `mmv7` dense, `attn_qsa`, `attn_qsa_merge`, `qsa_k/q/score/sel`, `attn3` (SWA), other
     - DSpark (`3 × n=1` draft steps + `dspark_attn` over 32k linear KV!): **measure `dspark_attn` ms at 32k explicitly!**
     - `spec_rewind` / `dcache` misses / host overhead (`serve.rs` `CHERRY_SERVE_TIME=1` if helpful)
2. Identify **every single millisecond** of the `~29 ms/round (300 tok) → ~70 ms/round (32k)` gap, and write a concrete, roofline-checked fix blueprint (e.g., union-gather `attn_qsa` for `spec=2`, `dspark_attn` optimization or SWA/split-K, `dcache` replay check, etc.) with exact projected tok/s at 32k and 131k!

## Finish
- Restart `inkling2_bespoke start` and verify `http://127.0.0.1:8088/health` is `{"status":"ok"}`.
- Write the full report to `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/report-prefill-wedge-and-deep-decode.md` and return a concise executive summary of BOTH root causes + proposed fixes!
