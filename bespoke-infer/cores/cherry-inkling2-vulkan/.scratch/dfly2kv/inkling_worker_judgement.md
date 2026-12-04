# `omp-inkling-worker` Running Judgement vs. Peers

Evaluating **local `Inkling-2-Mini` (`UD-IQ3_XXS` on CHERRY `:8088`, `/home/vene/.local/bin/omp-inkling-worker`)** head-to-head against **`omp-hy4flash-worker`** (`opencode-go/hy4-flash`) and **`omp-deepseek-worker`** (`opencode-go/deepseek-v4.1-flash`) on identical or paired engineering tasks throughout the 4-slot concurrency + `DFly2-KV` campaign.

### Scoring Rubric (1–5 each)
- **Tool Use & Grounding**: Reads exact files/lines without inventing symbols or paths.
- **Technical Depth & Accuracy**: Math, shader/Rust invariants, edge cases, no subtle bugs.
- **Signal-to-Noise & Discipline**: Follows constraints (e.g., read-only, terse, no GPU touches).
- **Speed / Reliability**: Wall time, stalls, retries, completion cleanly.

---

## Scorecard Summary

| Round | Task | `inkling-2-mini` | `hy4-flash` | `deepseek-v4.1-flash` | Verdict |
|---:|---|---:|---:|---:|---|
| 1 | Phase 1 4-slot spec (`mix32`, `mix_conv_fuse`, `ctrl_ks8`, `serve.rs` warmup) | **4.25 / 5** (Tool 5, Tech 5, Disc 5, Speed 2) | — *(on Phase 2)* | **DNF** (stalled 17m; prior audit missed shader bug) | **`inkling-2-mini` WINS decisively** on accuracy & reliability; main flaw is verbosity (`128k` ctx / ~19m). *(Post-impl note: `hy4flash` caught `n=3` also needs warmup since `nrun` rides replay key.)* |
| 2 | 128k decode `+6.3 ms/step` depth-scaling audit (`qsa` + `--ram-kv`) | **3.75 / 5** (Tool 5, Tech 3, Disc 5, Speed 4) | — *(on Phase 2A)* | **4.5 / 5** (Tool 5, Tech 5, Disc 5, Speed 3) | **`deepseek` WINS on root-cause math** (nailed `2.0×` cache churn → PCIe misses); **`inkling` was faster (11m44s vs 12m48s)** and sharper on `qsa_score`/`qsa_sel` shaders. |
| 3 | Phase 3 4-slot batched `DFly2-KV` verify spec (`serve.rs`, `qsa.rs`, `engine.rs`) | **3.75 / 5** (Tool 5, Tech 3.5, Disc 4.5, Speed 4) | — *(on Phase 2B)* | **4.5 / 5** (Tool 5, Tech 4.5, Disc 5, Speed 3.5) | **`deepseek` WINS on systems depth** (caught BSOA `ensure!`, `warena` `+25 MB` score overflow, true 1-CB batched verify); **`inkling` was 37% faster (9m17s vs 14m44s)** and avoided `deepseek`'s DFlash-2 KV confusion (1 auto-recovered thinking loop). |
| 4 | Red-team code review of new `DFly2-KV` (8 shaders + `dspark.rs` + `engine.rs`) | **DNF (0 / 5)** — 3× thinking loops at **~174k+ context** | — *(on Phase 3)* | **DNF** (stalled 26m) | **Both DNF**; revealed `inkling-2-mini`'s hard **~150k–174k+ context looping cliff** under `UD-IQ3_XXS` + `QSA K=1024`. |
| 5 | **Code Writing (3-way)**: `qsa_sel` 2-quads-per-lane GLSL + `glslc`/`spirv-val` + Python CPU oracle | **3.25 / 5** (Tool 2.5, Tech 4, Disc 4.5, Speed 2) | **4.25 / 5** (Tool 5, Tech 4, Disc 4, Speed 5) | **4.75 / 5** (Tool 5, Tech 5, Disc 5, Speed 4) | **`deepseek` WINS code quality** (coalesced `t`/`t+256`, packed `c1<<16\|c0`, `21.7 KB` SPV, `2,486` tests); **`hy4` WINS speed (`3m55s`)**; **`inkling` wrote valid code AND uniquely caught our real 5-shader `32u→8u` Phase 3 overflow bug**, but dropped its Turn-1 tool call (`18m50s`). |

---

## Overall 5-Round Verdict on Local `omp-inkling-worker` (`Inkling-2-Mini UD-IQ3_XXS`)

- **Genuinely strong at**:
  - **Exact code/shader reading & bug-spotting** (caught TWO real bugs that cloud peers missed: `mix_a_conv`/`mix_b` row-0 hardcoding in Round 1, and our 5-shader `r * 32u + p.slot` 4× buffer overflow in Round 5!).
  - **Zero hallucination & epistemic honesty** (never invented file paths/symbols; explicitly flagged unattributed ms in Round 2 instead of hand-waving).
  - **Writing syntactically & semantically valid GLSL + Python** (`glslc` + `spirv-val` + `21/21` CPU equivalence passed on first compile once it emitted the files).
- **Clear weaknesses vs. `hy4-flash` & `deepseek-v4.1-flash`**:
  1. **Long-context looping cliff (`>150k–174k` tokens)**: Hit 3× thinking loops in Round 4 (and 1 auto-recovered loop in Round 3). Likely a combination of `UD-IQ3_XXS` (`IQ2_XXS` on half of MoE `gate_up`) and `QSA K=1024` covering only `0.59%` of context at 174k.
  2. **Verbose thinking & occasional dropped tool calls**: In Round 5, it spent ~40 KB of reasoning and emitted *"Let me write the optimized shader"* as plain text without calling `write`, needing `--continue`.
  3. **Less clever GPU micro-architecture**: Both `inkling` and `hy4` used stride-2 (`2t, 2t+1`) quad mapping, whereas `deepseek` engineered coalesced `t` & `t+256` with `(c1<<16)|c0` packed subgroup scan.
- **Practical role**: **Surprisingly valuable as a free local 2nd-opinion shader auditor & scoped spec/code peer** (keep tasks `< 50k` context; pair with `hy4-flash` for fast multi-file implementation and `deepseek` for deep algorithmic/architecture design).

---

## Detailed Round Logs

### Round 5 — 3-Way Code-Writing Shootout (`qsa_sel` 2-Quads-per-Lane)
- **Outputs**:
  - `deepseek`: [r5_qsa_sel_deepseek.comp](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/r5_qsa_sel_deepseek.comp) (`21.7 KB` SPV, `8` static barriers) + [r5_qsa_sel_test_deepseek.py](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/r5_qsa_sel_test_deepseek.py) (`2,486/2,486` + mutation tests, **`10m23s`**).
  - `hy4-flash`: [r5_qsa_sel_hy4.comp](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/r5_qsa_sel_hy4.comp) (`26.3 KB` SPV, `10` static barriers) + [r5_qsa_sel_test_hy4.py](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/r5_qsa_sel_test_hy4.py) (`369/369`, **`3m55s`**).
  - `inkling-2-mini`: [r5_qsa_sel_inkling.comp](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/r5_qsa_sel_inkling.comp) (`26 KB` SPV, `10` static barriers) + [r5_qsa_sel_test_inkling.py](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/r5_qsa_sel_test_inkling.py) (`21/21`, **`18m50s`** across Turn 1 + `--continue`).
- **Key highlights**: All 3 passed `glslc` + `spirv-val` and halved 128k runtime emission barriers (`128 → 64`, total `134 → 70`). `deepseek` produced by far the cleanest coalesced GPU shader (and is the one worth adopting into the repo); `hy4-flash` was 2.6×–4.7× faster; `inkling-2-mini` caught the real 5-shader `32u → 8u` Phase 3 bug that `deepseek` missed, and adapted cleanly when the repo fixed it mid-run, but lost points for dropping its Turn-1 tool call.

### Round 4 — `DFly2-KV` Multi-File Red-Team Code Review
- **`inkling-2-mini` (DNF, 20m48s)**: Read 10+ large shaders + Rust files, ballooning context to **`~174k` tokens**, then hit three consecutive thinking loops (`289-char × 4`, `3-char × 66`, `157-char × 7`) and exited with code 1.
- **Takeaway**: Across Rounds 1–3 (`< 130k` context), `inkling-2-mini` completed 3/3 cleanly; past **`~150k–175k` context** on heavy multi-file reasoning, `UD-IQ3_XXS` + `QSA K=1024` becomes prone to repetition loops. Keeping prompts scoped (`< 50k` context) is critical for reliable local worker runs.
- **`deepseek-v4.1-flash`**: *still running*.

### Round 3 — Phase 3 4-Slot Batched `DFly2-KV` Verify Spec
- **Outputs**: [spec_4slot_p3_inkling.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/spec_4slot_p3_inkling.md) vs. [spec_4slot_p3_deepseek.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/spec_4slot_p3_deepseek.md)
- **Wall time**: `inkling-2-mini` **9m17s** (including 1 thinking-loop retry) vs. `deepseek-v4.1-flash` **14m44s**.
- **Head-to-head technical comparison**:
  - **Where `deepseek` won**: Caught three critical, non-obvious landmines — (1) `gu_fuse_q8_arm` on BSOA is a hard `ensure!` crash at `spec == 2, n >= 16` (`gemm_moe:3296`), (2) widening QSA `score` `8→32` adds `+25 MB` at 128k and must move out of BAR-mapped `warena`, and (3) true batched verify needs 1 combined `n=32` verify CB + a `--batch4` oracle (since `n>=16` is not bit-identical to solo decode).
  - **Where `inkling` won**: Respected the `DFly2-KV` `0 B` draft KV premise (whereas `deepseek` confused it with existing DFlash-2's `21.9 MiB` rings and claimed `+65.8 MiB`), nailed the per-run QSA union layout (`4 headers + 4 indirect args`, `qsa_union(8)` per run) and conv-history safety of all 5 `spec == 2` kernels, and finished **5+ minutes faster**.
  - **Stability observation**: `omp` detected a thinking loop on `inkling-2-mini` (`repeated an exact 629-character cycle 3× back-to-back`), auto-retried, and recovered cleanly.

### Round 2 — 128k Decode Depth-Scaling Audit (`+6.3 ms/step`)
- **Outputs**: [audit_128k_depth_scaling_inkling.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/audit_128k_depth_scaling_inkling.md) vs. [audit_128k_depth_scaling.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/audit_128k_depth_scaling.md)
- **Wall time**: `inkling-2-mini` **11m44s** vs. `deepseek-v4.1-flash` **12m48s** (concise-reading prompt cut `inkling`'s time by ~38% and beat cloud `deepseek`!).
- **Head-to-head technical comparison**:
  - **Where `deepseek` won**: Correctly computed the cache capacity across all 8 full layers (`256 MiB = 16,368 lines = 2.0× K=1024/layer`, `1.0×` with 2 slots), immediately explaining why 128k selection churn (`3.1%` vs `12.9%` of candidates) spills up to `47.2 MB/step` over PCIe (`+3.3–4.7 ms/step`), and proposed the highest-ROI fixes (`CHERRY_QSA_CACHE_MIB=512/768` + KVarN-packed cache lines `2.84×` capacity).
  - **Where `inkling` slipped**: Treated the `16 MiB` single-layer working set as the total working set (`16 MiB` vs `8 × 16 = 128 MiB`), concluding `~100%` cache hits and leaving `~3.5–4.0 ms` unattributed.
  - **Where `inkling` shone**: Gave more concrete shader-level micro-optimizations (`QSA_SCORE_WGS 64→128`, `qsa_sel` 2-quads-per-lane halving barriers), cited exact `~187 GB/s` (37%) `qsa_score` efficiency, and showed **excellent epistemic discipline** by refusing to fabricate an explanation for the missing `3.5–4 ms` instead of hand-waving.

### Round 1 — Phase 1 4-Slot Plain Decode Spec (`spec_4slot_p1_inkling.md`)
- **Output**: [spec_4slot_p1_inkling.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/spec_4slot_p1_inkling.md) (`98` lines, `14 KB`, exact `file:line` citations throughout).
- **What `inkling-2-mini` nailed**:
  1. **Caught a critical correctness bug that `deepseek-v4.1-flash` missed**: `deepseek`'s earlier audit claimed 4 singleton runs already satisfy `mix_conv_fuse`'s real condition. `inkling-2-mini` actually read `mix_a_conv_32.comp:65-72`, `mix_a_conv.comp:82-88`, `mix_b_32.comp:109-116`, and `mix_b.comp:78-85` and proved that every workgroup hardcodes row 0's `(seq, r0, nseq)` and skips `commit()` when `nseq < 2` — meaning simply relaxing `runs1` would have **silently corrupted all 4 slots' conv state**. It then gave the exact 4-part per-row shader fix + `k.nrun == k.n` engine guard.
  2. **Zero hallucination & exact grounding**: Verified `mix32` is row-count invariant (`rel L2 < 1e-5`, NOT bitwise to wave64), cited `LOG L-049`, and caught a stale comment at `engine.rs:4247-4249`.
  3. **Exact `serve.rs` CB warmup insight**: Spotted that `warmup()` uses `mk(0, 0, n, n)` (`multi=true, runs1=true`), which misses the live singleton replay key (`multi=false, runs1=false`), and correctly deduced `n = 3` shares the `nb = 4` bucket so only `n ∈ {2, 4}` singleton warmups are needed.
  4. **Discipline**: Strictly respected read-only + zero-GPU constraints, gave an honest 10-line summary, refused to claim unmeasured wins.
- **Weakness**:
  - **Context & wall-time verbosity**: Expanded to ~128k context tokens (~19 min, including a 4,765-token reasoning turn) on a 4-point read-only spec. Needs tighter prompting (e.g., "read only the cited lines, keep thinking concise") to be fast, though notably **it still completed cleanly while `deepseek-v4.1-flash` timed out/stalled at 17m**.
