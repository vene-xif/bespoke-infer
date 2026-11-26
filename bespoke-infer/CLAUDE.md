# Bespoke-Infer

The backend. See `../docs/DESIGN.md` §4 (backend) and §5 (factory) for the full picture.

## Rules for this component

- **From-scratch Rust, top to bottom.** No ggml, no llama.cpp, no fork of an existing engine, no fallback backend. Own GPU runtime (Vulkan via `ash` on AMD, CUDA on `vene`), loader, tokenizer, sampler, scheduler, KV subsystem and server. Kernels are GLSL→SPIR-V and CUDA. Pin via the commit + `Cargo.lock` per bundle. Permissive crates (ash, cudarc, tokio/axum, serde, tokenizers, minijinja…) are fine; the inference hot path is ours.
- **Prior engines are specifications, not code.** Port JunkInfer / TinyInfer / RadianceMemory techniques from their source design docs (`../docs/CARRYOVER.md`), and re-measure them here.
- **Every specialist module is SPEC.md + LOG.md + code** (`../docs/DESIGN.md` §5.4a, templates in `../docs/templates/`). Read the module's LOG before proposing a change; never relitigate a REJECTED entry unless its *reopen if* condition holds. Every code change gets a LOG entry with measured results. Write and adopt SPECs yourself (the owner reviews afterwards); change them only deliberately, with a version bump.
- **Seams are coarse.** A specialized module is something like "the forward step for this layer type on this device": fully fused inside, narrow interface outside. Don't build op-level plugin systems.
- **The KV cache is the central subsystem.** Per-layer formats, storage tiers (VRAM, RAM, disk), prefix tree, stable serialization, and hooks for sparsity and compression. Design changes here carefully; most of the big wins live here.
- **This component owns all decoding and caching tricks:** prompt-lookup speculative decoding, jump-forward decoding under grammar constraints, disk-persisted KV for stable prefixes, MTP speculation, sparse attention and KV window residency. (Subagents start fresh, not as KV forks; DESIGN §4.4.)
- **Kernels are templates plus tuned parameters.** Agents write parameterized templates rarely. The autotuner sets the parameters per device, exact model shapes and batch bucket. Never hand-pick parameters.
- **Run the correctness oracle on every candidate:** golden logits or token match against the reference, randomized inputs, edge shapes, NaN/Inf checks, and perplexity on a fixed corpus. Assume any automated optimizer will try to game a weak check.
- **Report the roofline.** Every tuned kernel reports its percentage of theoretical memory bandwidth (decode) or compute (prefill). That number decides where effort goes next.
- **Benchmark honestly:** warm up, use medians, interleave candidates, run at the power limit actually used, and confirm winners end-to-end (tokens/s).
- **Kernel knowledge base (owner, 2026-11-20):** all kernel work, every core and platform, now and later, gets records in `kernel-kb/` — read its index, the platform's hardware files and dead ends first; (one file per attempt, failures included; hardware facts per platform; dead ends; index). Format and rules: `kernel-kb/README.md`.
- **Out of scope:** any existing engine as a base or fallback (vLLM, sglang, llama.cpp/ggml), tensor parallelism across nodes.
- **Serving shape is per core (owner, 2026-11-23):** paging, concurrency, batching and KV tiering are design choices each core makes for its machine and workload, never project-wide limits (e.g. `aux-inkling2-vulkan` serves 8 concurrent subagents from an elastic paged pool).
