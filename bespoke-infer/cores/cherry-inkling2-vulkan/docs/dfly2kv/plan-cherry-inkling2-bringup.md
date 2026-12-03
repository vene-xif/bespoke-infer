# Implementation Plan: `cherry-inkling2-vulkan` (M0–M4 Bring-up & Verification on CHERRY)

## Context & Pin Decisions (Owner Approved)
- **Machine**: `cherry` (`AMD Radeon RX 6900 XT (RADV NAVI21) [pci 03:00.0]`, 16 GiB VRAM, RDNA2 `gfx1030`, compute-only queue family, 514.6 GB/s VRAM bandwidth, Ryzen 5 5500, 31.2 GiB RAM).
- **Desktop Constraint**: CHERRY is actively used as a desktop (software video playback in Firefox, hardware acceleration disabled). Current desktop VRAM usage is ~350 MiB. Enforce a **768 MiB VRAM reserve buffer** (`CHERRY_RESERVE_MIB`, default `768`) so at least 768 MiB of VRAM remains outside the engine's allocations.
- **If `llama-server` on port 1247 pops up**: You may stop it (so long as it is not mid-load), though it is currently stopped.
- **Target Model & Paths on CHERRY SSD (`/mnt/dura`)**:
  - Model GGUF: `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf` (`11.66 GB`, `inkling2_loop`, `UD-IQ3_XXS`)
  - HF Tokenizer/Template dir: `/mnt/dura/models/inkling2/hf`
  - Golden Reference Logits & Tokens: `/mnt/dura/models/inkling2/ref/{short.tokens,short.ref.f32,short.ub16.f32,long.tokens,long.ref.f32,deep.tokens}`
- **Target Context & Concurrency**:
  - **256k context (`262,144` tokens = 1,024 pages of 256 tokens)**.
  - **Single-user max throughput first**, with **multi-sequence concurrency supported** (via the paged KV pool, checkpoints, prefix sharing, and host-RAM parking tier from `aux-inkling2-vulkan`, defaulting to `--slots 2` and `--kv k6v6` in `serve` so all 1,024 pages = 262,144 tokens fit 100% in VRAM alongside 2 resident slots and the 768 MiB desktop reserve).
  - Vision (`mmproj`) is in scope later, text-only first.

---

## Step-by-Step Execution Plan

### Step 1: Scaffold `bespoke-infer/cores/cherry-inkling2-vulkan` from `aux-inkling2-vulkan`
1. Copy `bespoke-infer/cores/aux-inkling2-vulkan` to `bespoke-infer/cores/cherry-inkling2-vulkan` (excluding `deploy/`).
2. Update `bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml`:
   - `name = "cherry-inkling2-vulkan"`
   - `[[bin]] name = "cherry-inkling2-vulkan"`
   - dependency `bespoke-cherry-inkling2 = { path = "engine" }`
3. Update `bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml`:
   - `name = "bespoke-cherry-inkling2"`
4. Register `"bespoke-infer/cores/cherry-inkling2-vulkan/engine"` and `"bespoke-infer/cores/cherry-inkling2-vulkan"` in both `members` and `default-members` of `/home/vene/Projects/Bespoke-inkling/Cargo.toml`.

### Step 2: Collapse Dual-Card Split into Single-GPU CHERRY Engine
Carefully adapt `bespoke-infer/cores/cherry-inkling2-vulkan/` from 2 cards (`[Card; 2]`) to 1 card (`Card` on `03:00.0`):

1. **`engine/shaders/kv.glsl` (CRITICAL)**:
   - On `aux`, each page held 4 full-attention slots per card (`uint64_t(page) * 4u + c.slot`).
   - On `cherry` (single card), each page holds **all 8 full-attention slots**!
   - In `cache_loc` (`engine/shaders/kv.glsl` line 31), change `4u` to **`8u`**:
     ```glsl
     plane = kv_plane(c.base + (uint64_t(page) * 8u + c.slot) * pair_bytes(PAGE), PAGE, kv);
     ```
   - Update comments in `kv.glsl` accordingly.
   - Remove unused `xsync.comp` and `xsync_nt.comp` shaders (or leave them unused if not referenced).

2. **`engine/src/engine.rs`**:
   - **`KvFmt`**:
     - `KvFmt::from_env()` should check `CHERRY_KV` first, then `AUX_KV`, defaulting to `"k8v8"` (and allow `serve` to set `CHERRY_KV`).
     - **`KvFmt::page_bytes(&self)`**: change `4 * self.pair_bytes(PAGE)` to **`8 * self.pair_bytes(PAGE)`** (8 full-attention slots per page on single card).
   - **`Card::new`**:
     - Upload all 24 layers: `let layers: Vec<usize> = (0..24).collect();`
     - Upload all 4 globals: `let globals: Vec<&str> = vec!["output.weight", "token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"];`
     - Collect all 48 slot visits (`for s in 0..48` without `if (ip < 12) != (idx == 0) { continue; }`).
     - Check `ensure!(nf == 8 && ns == 40 && nc == 48, "unexpected slot split {nf}/{ns}/{nc}");`
     - Set `pub const NMB: usize = 1;` (one GPU does not need 2 ping-pong microbatch slots or `xa2b`/`xb2a` exchange buffers; remove `xa2b` and `xb2a` from `MbBufs`, saving ~90 MiB).
     - Allocate `rings` for **40** sliding-window slots: `let rings = s.alloc(&g, nres * 40 * kvf.pair_bytes(RING))?;`
     - Allocate `conv` for **48** conv slots: `let conv = s.alloc(&g, 48 * nres * 3 * CONV_C * 4)?;`
     - **VRAM reserve calculation**:
       ```rust
       let reserve_mib = std::env::var("CHERRY_RESERVE_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(768);
       let reserve_Floor = reserve_mib << 20;
       // Ensure at least reserve_Floor (default 768 MiB) total remains outside our allocations (including existing desktop base_used + 256 MiB driver margin)
       let non_engine = (base_used + (256 << 20)).max(reserve_Floor);
       let ours = w.arena.allocated + scratch.allocated + bar.allocated;
       let total = g.vram_total() as usize;
       let page_bytes = kvf.page_bytes();
       let fit = total.saturating_sub(non_engine + ours) / page_bytes;
       ```
   - **In `Engine::visit`**:
     - In the push constants for `attn2` (line ~1151), `attn_pf` (line ~1177), and `kv_commit` (line ~1195), change `.u(20)` (`nsw`) to **`.u(40)`** because all 40 SWA slots are in the single card's ring set!
   - **In `Engine::record_into` (Single-Pass Forward)**:
     - Instead of 7 segments (`match seg { 1..=7 }`) with cross-card copies (`xa2b`/`xb2a`), record the entire 48-slot forward pass + output norm + head into one command buffer (`seg` parameter removed or fixed to `0`):
       1. `k.rmsnorm(rec, mbb.emb.addr, b.x.addr, Some(&c.w.globals["token_embd_norm.weight"]), D)?;`
       2. Pass 1 (`visits(0, 18)` — prelude `0..6` + core pass 1 `6..18`):
          ```rust
          for v in visits(0, 18) {
              self.visit(&k, rec, m, &v)?;
              if v.ip == 5 {
                  k.copy(rec, &b.x, &mbb.pre_out, D);
              }
          }
          k.copy(rec, &mbb.b[2], &mbb.bank_b12, D);
          k.copy(rec, &b.x, &mbb.bank_out, D);
          ```
       3. Pass 2 (`visits(24, 36)` — core pass 2 `6..18`):
          ```rust
          k.copy(rec, &mbb.pre_out, &b.x, D);
          for v in visits(24, 36) {
              self.visit(&k, rec, m, &v)?;
          }
          k.copy(rec, &mbb.b[2], &mbb.bank_b12, D);
          k.copy(rec, &b.x, &mbb.bank_out, D);
          ```
       4. Pass 3 (`visits(36, 48)` — core pass 3 `6..18`):
          ```rust
          k.copy(rec, &mbb.pre_out, &b.x, D);
          for v in visits(36, 48) {
              self.visit(&k, rec, m, &v)?;
          }
          ```
       5. Coda (`visits(18, 24)` — layers `18..23`):
          ```rust
          for v in visits(18, 24) {
              self.visit(&k, rec, m, &v)?;
          }
          ```
       6. Final output depth-mix + norm + head + softcap:
          ```rust
          let blocks: Vec<u64> = (0..4).map(|j| mbb.b[j].addr).chain([b.x.addr]).collect();
          let onw = c.w.globals["output_norm.weight"].addr;
          k.mix(rec, &blocks, c.w.globals["output_res_query.weight"].addr, 1, b.hn.addr, NMAX * D, Some(([onw; 3], self.hp.eps)))?;
          if nout > 0 {
              // gather -> head (output.weight) -> softcap (exact same logic as seg 7)
          }
          ```
   - **In `Engine` methods**:
     - `Engine::new(path: &std::path::Path, pci: &str, nres: usize, pool_pages: Option<usize>)`
     - `Engine::run(&mut self, batch: &Batch) -> Result<Vec<Vec<f32>>>`: runs the single command buffer on `self.card` (`write_tick(0, batch)`, `cb`, `gpu::submit`, `gpu::wait`, read `logits`, save `tune`).
     - `Engine::run_many(&mut self, batches: &[Batch]) -> Result<Vec<Vec<Vec<f32>>>>`: runs each batch sequentially through `self.run(b)`.
     - `reset_res`: loops `for slot in 0..48` on `self.card`.
     - `state_bytes`: `40 * self.card.kvf.pair_bytes(RING) + 48 * 3 * CONV_C * 4`.
     - `copy_state`: `rbytes = 40 * c.kvf.pair_bytes(RING)`, `for slot in 0..48`, takes `host: &Slice`.
     - `copy_pages`: takes `host: &Slice`.
     - `host_alloc(&mut self, bytes: usize) -> Result<Slice>`: allocates from `self.host_arena` on `self.card.g`.

3. **`engine/src/kv.rs`**:
   - Update `HostSlots` so `chunks: Vec<Slice>` and `slice(&self, i: usize, n: usize) -> Slice` (single card instead of `[Slice; 2]`), and pass `&h` to `e.copy_state(...)` and `e.copy_pages(...)`.

4. **`engine/src/tune.rs`**:
   - Use `CHERRY_TUNE_DIR` (falling back to `~/.cache/cherry-inkling2`) for `Tune::load`.

5. **`src/main.rs` & `src/serve.rs`**:
   - Replace `--card-a` / `--card-b` with `--device` (default `"03:00.0"`).
   - Default `--model`: `"/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf"`.
   - In `Cmd::Serve`:
     - Default `--hf`: `"/mnt/dura/models/inkling2/hf"`.
     - Default `--slots`: `2` (supports concurrency while leaving VRAM for 1,024+ KV pages = full 262,144 context!).
     - Default `--state-slots`: `8`, `--host-pages`: `1024`.
     - Default `--ctx`: `262144`.
     - Default `--kv`: `"k6v6"`.
     - Set both `CHERRY_KV` and `AUX_KV` env vars from `kv`.
     - Set `CoreInfo.extra` to `{"core": "cherry-inkling2-vulkan", "machine": "cherry", "quant": "unsloth UD-IQ3_XXS", "slots": slots}`.
   - In `src/serve.rs`:
     - In `warmup`, only call `e.run(&mk(0, 0, n, ...))` (no need to double-run `run_many` with 2 microbatches during warmup since CHERRY is a single GPU).
     - In `worker`, form microbatches of `<= NMAX` rows (no need to force 2 microbatches when 1 microbatch holds the work).
   - Remove `Cmd::Xsync` (or keep it optional if unused).

6. **`bespoke-infer/configs/shell-cherry-inkling2.toml`**:
   - Create the shell bundle config for CHERRY (listening on port `8088`, core port `8097`, model `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`, hf `/mnt/dura/models/inkling2/hf`, `--slots 2 --ctx 262144 --kv k6v6`).

---

### Step 3: Build & Execute M0–M4 Verification Gates on CHERRY (`03:00.0`)
1. Build release binary:
   ```bash
   cargo build --release -p cherry-inkling2-vulkan
   ```
2. **M0 Hardware Probes**:
   - Run `target/release/cherry-inkling2-vulkan mem-bw`
   - Run `target/release/cherry-inkling2-vulkan grid-test`
   - Run `target/release/cherry-inkling2-vulkan selftest` (G1 kernel-level oracle across all weight formats and kernel variants)
   - Run `target/release/cherry-inkling2-vulkan bench-mmv`
3. **M1/M2 Golden Reference Oracle Gate (G2)**:
   - Run `forward` on `/mnt/dura/models/inkling2/ref/short.tokens` (both `--kv k8v8` and `CHERRY_KV=k6v6`) and compare against `/mnt/dura/models/inkling2/ref/short.ref.f32` (and `short.ub16.f32`) using `python3 bespoke-infer/cores/cherry-inkling2-vulkan/engine/tools/cmp_logits.py`.
   - Run `forward` on `/mnt/dura/models/inkling2/ref/long.tokens` and compare against `/mnt/dura/models/inkling2/ref/long.ref.f32` using `cmp_logits.py`.
4. **M2/M3/M4 Determinism, Batch Invariance & State Moves (G3 & G4)**:
   - Run `state-check /mnt/dura/models/inkling2/ref/short.tokens` (verifies `park`/`unpark`, `checkpoint`/`rollback`, and `fork` bit-identity).
   - Run `multi-check /mnt/dura/models/inkling2/ref/short.tokens /mnt/dura/models/inkling2/ref/long.tokens` (verifies G3 batch invariance).
   - Run `decode-check /mnt/dura/models/inkling2/ref/short.tokens /mnt/dura/models/inkling2/ref/long.tokens`.
5. **M4/M5 Depth & 256k Context Benchmark (`bench-depth`)**:
   - Run `CHERRY_KV=k6v6 AUX_PROF=1 target/release/cherry-inkling2-vulkan bench-depth --depths 0,8192,32768,131072,250000 --seqs 1 --steps 16` (and check pool page count, VRAM used vs 768 MiB reserve, decode tok/s at each depth, and per-kernel profile breakdown).
   - Also measure prefill tok/s on `long.tokens` (`--last-only --chunk 512` and `--chunk 1024`).

---

### Step 4: Write `SPEC.md`, `LOG.md`, and `bespoke-infer/kernel-kb/` Records
1. Write `bespoke-infer/cores/cherry-inkling2-vulkan/engine/SPEC.md` (v1) tailored specifically for `cherry-inkling2-vulkan` (single RX 6900 XT `gfx1030`, 768 MiB desktop reserve, 256k context at `k6v6`, single-user throughput focus with multi-sequence concurrency supported).
2. Write `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` with entries `L-001` (M0 hardware probes & single-GPU architecture) and `L-002` (M1–M4 oracle verification G1–G4, 256k pool & depth benchmarks, kernel profile breakdown) containing all real measured numbers.
3. Create `bespoke-infer/kernel-kb/hardware/gfx1030/` files (`vram_and_desktop_budget.md`, `membw_and_matvec_baseline.md`) with the exact schema from `bespoke-infer/kernel-kb/README.md` and append them to `bespoke-infer/kernel-kb/index.md`.
