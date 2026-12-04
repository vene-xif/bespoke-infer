# Red-team audit — `iq3xxs_repack_spec.md` vs HEAD `332de33`

Read-only. No repo edits, no GPU commands. Files checked: `engine/src/{model,engine,gpu,tune,selftest}.rs`, `engine/shaders/{mmv6.comp,mmv6_moe_dedup.comp,mmv6_moe_dedup_body.glsl,gemm2.comp,gemm_mmq.comp,gemm_mmq_v5.comp,dq.glsl,dq16.glsl}`, prototype `mmv6_soa.prototype.comp`, `sdk/weights/src/gguf.rs`.

Verdict: design is sound (permuting bytes only, FP expression trees unchanged; production plane arithmetic verified: 41,472 / 2,032,128 / 1,700,352 / 1,534,464 / 1,368,576 B, all 32-B aligned). **Two blockers and six integration gaps** must be fixed before implementation; otherwise bit-identity or prefill correctness fails.

## Blockers

### B1 — The "validated prototype" is stale: it reverts the ksigns LDS fix
`diff shaders/mmv6.comp scratch/mmv6_soa.prototype.comp` shows HEAD `mmv6.comp:322-324` has
`for (uint i = t; i < 128u; i += WGS) WT[KS_OFF+i] = ...` (commit `20f297a`), while the prototype (dated 17:10, before that commit) has `if (t < 128u) WT[KS_OFF+t] = ...`.
`group_dot_soa()` uses `TB(KS_OFF + ...)`, so with `SOA=1, TLDS=1, WAVES=1` (`WGS=64`) entries 64..127 of the ksigns LDS copy stay uninitialised → wrong dequant. Acceptance gate 1 explicitly covers WAVES=1/TLDS=1. The spec's §1.3/§4/§9.2 "full copy of mmv6.comp + patch" and `glslc`/`spirv-val` claims describe the stale file; the prototype compiles but is not the current baseline. **Fix:** regenerate the prototype from HEAD (dedup HEAD already has the same fix at `mmv6_moe_dedup.comp:238-239`), then re-run compile/validation and the bit-diff. The SoA group-dot body itself is sound.

### B2 — The shipped prefill tile is not fully specified; `gemm2`/v4/v5 decode sites are under-enumerated
`gemm_moe` (`engine.rs:2148-2194`) routes fmt 6..9 gate_up to:
- `gemm2` RAW=1 (`raw_load`/`raw_commit` + **`dq16r()` at `gemm2.comp:48-83`** — 12 hardcoded `o + …` offsets for the four formats; spec §6.6 only names `raw_load`, and its "existing decode code needs only the +2 shift" leaves `dq16r()` as an easy miss),
- `gemm_mmq` v4 RAW=1 (default for fmt 9): `stage32()` at `gemm_mmq.comp:262,264,272`,
- `gemm_mmq_v5` RAW=1: `stage32()` at `gemm_mmq_v5.comp:291,293,301`,
- `gemm_mmq_v5` A256 **RAW=0** (`engine.rs:2176-2177`, spec `v5.comp:263-311`) — see B3.

The LDS staging arithmetic itself is exact: with `d` in word 0 low half and `RMIS=0`, the canonical rows (mis=2 for all four production `row_bytes`: 882/738/666/594) shift every field by −2, and `RWW` already equals the new word count (25/21/19/17). `rb16(r,o)` uses `o&2`, so o=0/4/36/68 etc. are all valid. No FP-order change in the tile path (integer i8 dots consumed identically). **Fix:** list and patch every `o + …` site above, not only `raw_load`.

### B3 — `CHERRY_A256=1` gate_up prefill has no RAW=1 variant
`moe_gu_a256()` (`engine.rs:281-288`) selects v5 `RM=4, TN=64, TK=64, RAW=0` when `CHERRY_A256=1` (measured +14.8 %, LOG wave 7). Spec §6.6 says "force RAW=1 tile variants or bail", but no RAW=1 A256 tile exists (`v5.comp:263-315` is the RAW=0 global-decode path; `BUF=1` LDS budget at TN128/RAW=1 is already 29,696 B). Bailing violates acceptance gate 4 ("no other stage regresses"). **Fix:** either implement an A256 RAW=1 staging variant (re-budget LDS, bit-diff) or explicitly scope SoA to exclude A256 and record the measured prefill regression as a known cost.

## Integration gaps

### B4 — Push-append order breaks the fused-SiTU pushes if done "in `mk_push`"
`mmv6` push is **104 B**, not 112 (5×u64 + 10×u32 + alpha + nmul + tabs + beta + lb); appending 3 u32 gives **116 B**, not 124. Dedup 128→140 is correct. In `tune.rs:103-124` + `:281-282` and `engine.rs:2294-2295` (and selftest `:405/:435`), beta/lb are appended *after* `mk_push()`/the base chain. If `soa_a/b/c` are appended inside `mk_push` (as §5.3 suggests) they land at the beta/lb offsets. **Fix:** append offsets after `.f(beta).f(lb)` at every mmv6/dedup site; canonical sites append three zeros at that same position. Push range is 256 B (`gpu.rs:431`), so capacity is not a problem.

### M1 — Tuner profile is stale; WAVES=16 missing from the sweep
`CANDIDATES_VERSION=23` (`tune.rs:142`) generates mmv6 candidates with `WAVES∈{1,2,4,8,16}` and flags for `TLDS` off (bit 0), `XLDS=0` (bit 2), `UNR=1` (bit 4) (`tune.rs:229-245`); B1's ksigns bug was exactly a WAVES=1 issue. Spec §1.3 ("every v19 IQ entry 3002/3004/3008") and §4.6/§8.1 (WAVES 1/2/4/8) omit 16 and the TLDS-off axis. **Fix:** include WAVES=16 in the gate matrix; define SOA/PF as new specialization ids (13/14) and encode them in candidates without colliding with existing flag bits; bump version to 24 and include `-soa` in `key()` (correct) — note this invalidates *all* cached shapes, not only SoA ones.

### M2 — `expert_bytes` is overloaded as split-K output stride
Beyond per-expert weight base, `gemm2.comp:164`, `gemm_mmq.comp:392`, `gemm_mmq_v5.comp:484` use `p.expert_bytes*4` as the z-stride of the split-K y buffer. Spec §3.5's generic `align32(total)` therefore changes partial-sum addressing for any non-production shape. Production is safe (sums are exactly canonical), but the "generic safety net" is not. **Fix:** keep a separate `weight_expert_bytes` for the weight base; leave the y stride at the canonical row-count value, or assert only the production shape is repacked.

### M3 — RAW-disabling env knobs not gated
`AUX_NO_RAW` disables RAW in both `gemm_moe` (`engine.rs:2148`) and `mmq_raw` (`:2168`); `AUX_GU_RM != 8` also forces `gemm2` RAW=0 (`:2155`). Spec §5.3 hard-gates `CHERRY_NO_SITU_FUSE` but not these. **Fix:** for SoA tensors ignore/assert-off these knobs, or `bail!` before dispatch; otherwise SoA bytes are read by canonical decoders.

### M4 — IQ2_XXS staged-offset list in §6.6 is wrong
§6.6 says "IQ2_XXS: 4 + 64 = 68 B = 17 words; offsets 4/68 (per group `[grid4][aux4]` preserved)". 68 is the total byte count, not an offset. Correct staged offsets (from `dq16r`, after the +2 shift) are `a = 4 + 8*ib`, `aux = 8 + 8*ib`. Other correct shifts: IQ2_S `qs 4+4ib+l`, `sign 36+4ib+l`, `qh 68+ib`, `sc 76+ib`; IQ2_XS `q 4+8ib+2l`, `sc 68+ib`; IQ3 `qs 4+8ib+2l`, `aux 68+4ib`.

### L1 — Minor but actionable
- Spec §6.4's 17 push sites is not the full set; only mmv6/dedup sites need appended zeros, other `p(tabs.addr)` sites are other shaders.
- Existing selftests (`situ_fuse_check`, `mmv6_dedup_check`, `bench`) build weights from `model.gguf.bytes()` canonical into their own arenas; `CHERRY_IQ3_SOA=1` does not exercise SoA there. The proposed `soa_check` must repack on host and compare same-kernel outputs, not just add a flag.
- `Tune::key` has no tensor-name component; `-soa` is necessary, but so is keeping gate_up and down shapes distinct (they differ in `rb`/`m` today — do not rely on that implicitly).

## Edge cases checked (no accidental SoA hit)
- Main `upload_card` (`model.rs:182-221`) uploads 24 layers (`engine.rs:1305`) plus four named globals; exact suffix gate `ffn_gate_up_exps.weight` + `dims.len()==3` + `fmt 6..=9` + `K%256==0` excludes `ffn_down_exps.weight`, `output.weight`, embeds, ctrl/loop tensors.
- Drafter uses its own GGUF/Tensor (`dspark.rs:275,411`, `expert_bytes=0`, dense `ffn_gate/up.weight`), never `Model::upload_card`; vision uses a separate mmproj GGUF pinned in host RAM (`vision.rs:136,561`).
- `mmv7_fmt` excludes 6..9 (`gpu.rs:676`); `mmv`/`mmv3`/`mmv4` must still be banned for SoA tensors (they use `dq8`/`dotu` on canonical bytes); prefill `situ_q8`/`x_quant` read outputs/activations, not weights.
- No latent production OOB: `Plan::add` rounds to 256 B, `Slice::write`/`sub` assert bounds, and all four production SoA totals equal `nbytes`. Generic padded shapes need the exact-size `plan.add` the spec already calls for; add `ensure!(data.len() == n_exp*canonical_eb)` before repacking.
