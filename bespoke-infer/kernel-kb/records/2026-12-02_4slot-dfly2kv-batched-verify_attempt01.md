---
task: Phase 3 batched DFly2-KV verify, B<=4, W<=7 (n=sum(1+W_i)<=32), QSA 8->32-row rings + per-run 8-row D-UNION on gfx1030; spec=2 prefill-family arms
platform: gfx1030 (cherry, RX 6900 XT)
stage: draft
state: unknown
action: widened QSA sel/qi/score/uhead/qargs/req to 32 absolute batch rows, moved score from BAR warena to DeviceOnly scratch, added one 8-row union/attn_qsa_u region per run (indexed by tick row_r0), and gated B<=4 batched speculative rounds on DraftKind::Dfly2Kv + CHERRY_SPEC_B4=1 (default 0)
compiled: yes
correct: unknown
tolerance: unknown
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val (all .comp); cargo build --release -p cherry-inkling2-vulkan; cargo test --manifest-path engine/Cargo.toml; no GPU run (CPU-only worker)
verdict: inconclusive
---

**Evidence.** All `.comp` shaders compiled with `glslc -O --target-env=vulkan1.3 -Iengine/shaders` and validated with `spirv-val` (including the changed `qsa_sel`, `qsa_union`, `qsa_union8`, `qsa_cache_enq`, `attn_qsa`, `attn_qsa_merge`, `attn_qsa_u`). `cargo build --release -p cherry-inkling2-vulkan` from the workspace root succeeded; `cargo test --manifest-path engine/Cargo.toml` passed 57/57 CPU-only tests including the new `qsa::tests::row32_ring_sizing` sizing gate. No GPU command buffer was submitted; the inkling2-bespoke service was not touched.

**Design facts.** Per-run union stays 8-bit / 8 rows: a union entry is decoded once through one representative RowDesc, so a global 32-row union would read one sequence's KV for another's rows. The host dispatches `qsa_union8` and `attn_qsa_u` once per maximal same-res run (<=4 runs of <=8 rows), each into its own `uhead`/`qargs` region indexed by the tick's `row_r0`; `attn_qsa`/`attn_qsa_merge` derive the window chunk base from the same `row_r0`, so n<=8 (region 0) keeps the recorded push/layout byte-identical. `qsa_q` is dispatched per run with absolute row offsets into x/qi. `sel`/`qi`/`score` are now 32 rows; `score` (~25 MB at 128k tokens) is scratch, not BAR-mapped. `qc_ctl_bytes` and `qsa_cache_enq` use the 32-row worklist bound. `plan_batch` keys the replay cache on per-run row counts for n>8.

**Why it was designed this way.** DFly2-KV has 0 B draft KV and 0 B draft conv (`dfly2kv_zero_state()` and `Draft::inject` early-return), so four slots cost no extra ring memory; the same run grouping that keeps QSA exact also satisfies `write_tick`'s contiguous-position contract and `conv.comp` mode-2 history per sequence. Batched rounds write the single BAR draft ctl once per slot before its cached CB, then read that slot's sampled candidates before the next slot overwrites the BAR outputs. Per-slot accept/emit uses global verify-row offsets for `frow`/`keep`, because conv history rows are indexed by the combined batch row. The old `spec != 2` gates are lifted through one opt-in predicate (`CHERRY_SPEC_B4=1`); with the flag off (default) every solo path keeps its recorded arms and replay bits.

**When to apply.** Only with DFly2-KV and the explicit opt-in, on bundles that have passed the owner's GPU gates. n<=8 spec-check must remain 0 mismatches; n>=16 verify uses prefill-family GEMMs and therefore cannot be bit-identical to solo decode (different K-reduction order).

**When not to apply.** DFlash-2, stock DSpark, 2DSD, or any default-on bundle: those still have per-slot draft KV/conv state, and the B=4 ring duplication (≈65.8 MiB) was deliberately avoided. Do not claim speed or quality without the paired ABBA / oracle run; no such measurement exists in this CPU-only pass.
