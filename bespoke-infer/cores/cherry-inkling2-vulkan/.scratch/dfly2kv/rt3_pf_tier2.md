# Pass 3 Red-Team — Tier 2 Non-GEMM Prefill (cherry-inkling2-vulkan)

Scope: uncommitted diff vs plan `plan_impl_pf_tier2.md`. Static + shader review, build + glslc/spirv-val run (clean). No GPU gate executed.

## BLOCKERS

### B1. conv_pf_fused commit tap index OOB / wrong tap
- File: `engine/shaders/conv_pf_fused.comp:50`
- Code: `h[k] = j >= 0 ? xin(r0 + uint(j), c) : hs[uint(k) + uint(3 + j)];`
- Problem: adds an extra `k` to the tap index. `3 + j == ns + k`, so index becomes `ns + 2k`, out of `hs[3]` for k>0 (GPU OOB read) and wrong tap even when in bounds. `conv_out` (line 34) correctly uses `hs[uint(3 + j)]`.
- Fix: `hs[uint(3 + j)]` (tap = 3 + j = ns + k? wait conv.comp commit past tap = k + ns; 3+j = ns+k, correct). Single token change.
- Evidence: conv.comp commit uses `past(seq, uint(int(k) + int(ns)))`; 3+j = ns+k.

### B2. mix_fused launch grid is 9x too wide -> duplicate WG stores / data race
- Files: `engine/src/engine.rs:3531` (`(self.n as u32, slices, 1)`), `engine/src/selftest.rs:2960-2976` (`grid = (n, D/256, 1)`).
- Problem: shader loops `sl=0..9` internally and writes all 9 slices from one WG, but host launches 9 WGs per row. Duplicate WGs write identical global `dst`/`part` with no synchronization -> undefined store behavior; 9x redundant work.
- Fix: launch `(self.n as u32, 1, 1)` in both engine and selftest. Shader design is one WG per row (plan §2.5).

## MAJOR

### M1. arms_for uses rec_n for legacy bits 0..18 (plan §0.4 violation)
- File: `engine/src/engine.rs:5644-5648`
- Problem: single `K { n: rec_n }` drives all bits. Plan requires legacy bits 0..10 (now 0..18) from `K { n }` (raw), Tier 2 bits 19..22 from `K { n: rec_n }`. Current code flips legacy prefill bits for n=9..15 batches, changing CB keys/dispatch vs pre-change.
- Fix: compute `arms_legacy = self.arms_for(&K { n, ... })?` (mask 0..18) and `arms_tier2 = self.arms_for(&K { n: rec_n, ... })?` (mask 19..22), then `arms = (arms_legacy & !(0x00F00000)) | (arms_tier2 & 0x00F00000)` (or two-pass). Keep decode/spec=2 paths unchanged.

### M2. attn_pf RT constant id doc/plan mismatch (minor correctness risk)
- File: `engine/shaders/attn_pf.comp:51` (constant_id=6) vs plan text "spec id 5".
- Status: code is internally consistent (7 spec words, selftest/engine both 7). No functional bug. Align docs only.

### M3. mix_fused fuse condition uses env var instead of self.prof
- File: `engine/src/engine.rs:3465-3466`
- Minor consistency; `self.prof` may differ from env var. Use `!self.prof`.

## MINOR

- `conv_pf_fused.comp`: unused `p.hist`, `p.mode`, `RUNGRID` constant (harmless).
- `conv_pf_fused.comp:27` run-walk `if (ns0 == 0u) return;` is WG-uniform but could mask malformed ticks; no action.
- `mix_fused.comp` assumes D=2304 (9 slices); guard or document. Not a fault for this target.
- `router_mrow.comp`: `winner` fallback to 0 on empty ballot; row_valid path has candidates for ne=128. OK.

## Checks performed
- `cargo build -p bespoke-cherry-inkling2`: OK.
- `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --scalar-block-layout`: all 6 shaders OK.

## Verdict
NO-GO for GPU gate until B1 and B2 are fixed. M1 should be fixed in the same pass (affects CB keys). After fixes: run full selftest (0 FAIL), new filters, spec-check widths, paired dumps, then GPU gate.
