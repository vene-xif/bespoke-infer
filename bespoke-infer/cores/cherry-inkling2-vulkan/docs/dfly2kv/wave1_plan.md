# Secondary Plan Optimization Wave 1: Exact m-row Verify + DFlash-2 Confidence-Gated Adaptive W

Do NOT run any RX 6900 XT GPU commands. Only run `glslc`, `spirv-val`, `cargo test`, and `cargo build --release`.

## Tasks

1. **Exact `m`-row speculative verify (`engine/src/engine.rs`)**:
   - In `write_tick()` (around line 1867) and `segment_cb()` (around line 2789): when `spec == 2`, use exact row counts `nb = n.min(NMAX)` and `ob = nout.min(NOUT)` instead of `next_power_of_two()`, so `W=2,4,5,6` verify batches run exact `m=3,5,6,7` rows without padding to 8.
   - Pass `spec: u8` into `write_tick()` so `write_tick` and `segment_cb` compute the identical `nb`.

2. **Deduplicate DFlash-2 draft CB cache key (`engine/src/engine.rs`)**:
   - Around lines 4214 and 4365, when `d.hp.kind == DraftKind::Dflash2`, key `dcache` by `(0usize, dev)` so only one CB is recorded per `dev` flag regardless of `w`.

3. **Calibrated per-slot confidence output (`engine/shaders/dflash2_select.comp` + `engine/src/dspark.rs`)**:
   - In `dflash2_select.comp`: for every slot `e = 0..6`, compute the `T = 1.0` softmax probability of the chosen candidate `idx`:
     `p_conf = exp(SH_S[prev][idx] - mx) / sum_{c=0..15} exp(SH_S[prev][c] - mx)`
     (works identically in both greedy and sampled modes!) and write it to `out_q[7 * 16 + e]` (indices `112..119`, ZERO push-constant layout change!).
   - In `dspark.rs`: allocate `out_q` and `out_q_rb` for `7 * 16 + 7 = 119` floats (`119 * 4` bytes) and copy `119 * 4` bytes from `out_q` to `out_q_rb`.
   - Expose `Draft::slot_confs(&self, w_max: usize) -> Vec<f32>` reading `out_q_rb[112..112 + w_max.min(7)]` (and `Engine::dflash2_slot_confs(&self, w_max: usize) -> Option<Vec<f32>>`).
   - Add `pub fn adaptive_w(confs: &[f32], w_max: usize, thresh: f32) -> usize`:
     ```rust
     let mut prod = 1.0f32;
     let mut w = 1usize;
     for (e, &p) in confs.iter().take(w_max).enumerate() {
         prod *= p;
         if prod >= thresh {
             w = e + 1;
         } else {
             break;
         }
     }
     w.min(w_max)
     ```
   - Add `pub fn adaptive_w_thresh() -> Option<f32>` reading `CHERRY_ADAPTIVE_W`:
     - unset or `"0"` -> `None` (fixed `w_max`)
     - `"1"` -> `Some(0.22)`
     - parseable `f32` in `(0.0, 1.0]` -> `Some(val)`.

4. **Wire adaptive `W` cleanly into `serve.rs` and `main.rs` (`spec-check`)**:
   - `engine/src/engine.rs`: in `handoff_on()`, return `false` when `d.hp.kind == DraftKind::Dflash2 && adaptive_w_thresh().is_some()` so serve uses the host split path (draft -> read confs -> choose exact `w` -> verify `1 + w` rows).
   - `src/serve.rs`: in `spec_round()`, after `spec_draft()` returns `drafts`, if `adaptive_w_thresh()` is `Some(th)` and `w > 1` and `dflash2_slot_confs(w)` is `Some(confs)`, set `w = adaptive_w(&confs, w, th)`, `drafts.truncate(w)`, and verify `1 + w` rows! Make sure `draft_n += w` uses the chosen `w`!
   - `src/main.rs` (`spec-check`): after `spec_draft()`, if `adaptive_w_thresh()` is `Some(th)` and `w > 1` and `dflash2_slot_confs(w)` is `Some(confs)`, apply the same `w = adaptive_w(&confs, w, th)` and `drafts.truncate(w)` before verifying `1 + w` rows (keeping 100% bit-exact greedy losslessness!). Print average chosen `W` in the summary line when adaptive is active.

5. **Update `dflash2_select` selftest (`engine/src/selftest.rs`)**:
   - Allocate `out_q` for `119` floats and verify `out_q[112..119]` confidences are finite and in `(0.0, 1.0]` and match CPU `T=1.0` softmax probability of the chosen candidate.

## Verification
- `glslc --target-env=vulkan1.2 -I engine/shaders engine/shaders/dflash2_select.comp -o /tmp/val_dflash2_select.spv && spirv-val --target-env vulkan1.2 --scalar-block-layout /tmp/val_dflash2_select.spv` (0 errors).
- `cargo test -p bespoke-sdk-sample -p bespoke-sdk-serve -p bespoke-cherry-inkling2 --lib` (all pass).
- `cargo build --release` (0 errors).
- Do NOT git commit. Report files changed and verification results concisely.
