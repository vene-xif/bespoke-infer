# Bespoke — Design Brief

Distilled from the founding design discussion (2026-11-06). This is the reference for architectural decisions. If something here turns out wrong, change this document deliberately rather than drifting away from it in code.

> **Current state (owner decisions through 2026-11-16) — these override older text below where they differ:**
> - **Active work: the VENE engine only** (`bespoke-infer/cores/vene-flashnext-cuda`). `cherry` is built by a different
>   agent (its own tree; merged into main from time to time). **Bespoke-Harness is out of scope** (that project took a
>   different path); §6 is kept as history. Our own web UI is an eventual goal after the core work.
> - **`vene` model: official Qwen3.8 Flash Next as the unsloth UD-IQ3_XXS GGUF**, loaded by our own GGUF kernels in the
>   VENE core (pivot 2026-11-14, WORKPLAN-archive Phase G) — not EXL3. No quant decisions for the foreseeable future.
> - Context **262,144, native RoPE, q8 KV** (Strata's kv_q8 format), KV streaming with a 32k-cell VRAM window.
> - The n-gram (PLE) table stays **lossless and on disk** (pk12 packing); only a ≤ 500 MiB hot set lives in memory.
> - **Bar:** parity with Strata on the same quant, then a stable **+10 %** on decode, prefill, and both at depth
>   (32k-200k). (The founding "+20 % on W1-W5" and the cutover rule in §9a apply once that bar is met.)
> - Method: copy Strata's whole mechanism where ours is slower (read its source first); ours may differ or be better.

---

## 1. Purpose and scope

Bespoke is a **factory for machine+model-specific LLM inference and agent tooling**, for one user running small-to-medium consumer hardware (three homelab machines with very different configs, e.g. `aux1` with two RX 580s).

Two components:

- **Bespoke-Infer**: an inference backend specialized per (machine, model).
- **Bespoke-Harness**: a local-first agent harness that tunes its prompts and tool presentation per model.

The thing being built is the **factory**: the oracles, search loops, ledger and bundle format that produce and re-produce specialized artifacts. It is not any single hand-tuned artifact. Doing one specific optimization is what others do; solving the whole category of problem is the point.

**Concurrency is in scope**, at modest levels: subagents, and parallel eval runs during tuning. Large-scale serving is not.

**Concurrency is decided at tuning time, per bundle (2026-11-06).** The aspiration ("holy grail") is one main agent at full context (262k; 512k on `vene`) plus ~4 concurrent subagents. (`vene`: 256k native since 2026-11-14, see §1.2.) It is a *potential* target, not a requirement. Tuning measures the feasible mixes (main context × subagent count × subagent context × per-stream t/s) and pins the chosen operating point in the bundle.

Rough budget for Sage (10 attention layers × 2 KV heads × 256 dims; 30 Gated DeltaNet layers):
- KV per token: 20 KiB f16, 10.6 KiB q8_0, 8.1 KiB KVarN-6. Main agent at 262k: 2.85 GB q8_0, 2.18 GB KVarN-6. Four subagents at 32k each: 1.4 / 1.1 GB.
- Recurrent (GDN) state: ~63 MB **per sequence**, f32.
- On `aux1` and `cherry`, every byte of KV comes out of the expert cache. In JunkInfer an expert miss costs ~1 MB of PCIe traffic.
- Batched decode of 5 independent streams touches more distinct experts than 1, with less locality than MTP verify within one stream. On gfx803 + EXL3, expert mat-vecs are ALU-bound per (token, expert): JunkInfer's 1/2/3/4-token steps cost 17 / 25 / 33 / 50 ms. Expect per-stream speed to drop well below the single-stream figure there.

Flash Next on `vene`: ~4.8 GiB of bf16 KV per 200k tokens (RadianceMemory). 512k needs window residency or KV streaming (§4.3) to fit beside the weights in 24 GB.

### 1.1 Machines

Target OS: **Linux only.**

| Machine | GPU(s) | VRAM | CPU | RAM |
|---|---|---|---|---|
| `vene` | RTX 3090 | 24 GB | i5-12400F | 128 GB DDR4 |
| `cherry` | RX 6900 XT (gfx1030) | 16 GB | Ryzen 5 5500 | 32 GB DDR4 |
| `aux1` | 2× RX 580 (gfx803) | 2× 8 GB | Ryzen 5 2600 | 32 GB DDR4 |

`cherry` is also the development machine.

`vene` as read on 2026-11-06 (`nvidia-smi`, read-only): driver 610.57.04, CUDA 13.2, **power limit 280 W, permanent and immutable** (decided 2026-11-06; all Strata baselines were measured at it; default and max 350 W), PCIe gen4 ×16, SM max 2100 MHz. CPU: 6 cores / 12 threads, AVX2, no AVX-512. RAM: 125.6 GiB usable. NVMe: WD_BLACK SN850X 4 TB (`/mnt/chonker`), Kingston NV2 4 TB, SSDPR P34B 2 TB. `aux1`: 100 W per GPU cap, permanent (JunkInfer, 2026-10-30).

### 1.2 Resident models

| Machine | Current | Target resident(s) |
|---|---|---|
| `vene` | Swift 1.5 Qwen 3.8 Flash Next (finetune, `ukisai/Swift-1.5-Qwen3.8-Flash-Next`), IQ3_S GSQ-RCO (GGUF), on Strata | **official `Qwen/Qwen3.8-Flash-Next` in EXL3** for the testing period (decided 2026-11-06). Same architecture as Swift 1.5, so a working official bundle carries over to the finetune, possibly with retuning. EXL3 source: `turboderp/Qwen3.8-Flash-Next-exl3` (plain 2.05–6.05 bpw; self-calibrated 1.66–4.18 bpw) |
| `cherry` | — | **Sage 1.5 35B-A3B** (Qwen 3.6 finetune, MoE) EXL3 4.0 bpw to start (decided 2026-11-06). Qwen 3.8 27B (dense) EXL3 3.0 bpw remains a later option |
| `aux1` | — | Sage 1.5 35B-A3B EXL3 4.0 bpw (`InternScience/Sage-A1.5`; JunkInfer served `jyohukuchan/Sage-A1.5-exl3-4.0bpw`) |

**Quant format direction: EXL3.** It is cheaper to produce than the current GGUF quants. **Superseded on `vene` (owner, 2026-11-14):** the unsloth UD-IQ3_XXS GGUF in our own GGUF kernels (KL 0.131 vs EXL3 3.18's 0.166 at the same size); EXL3 paths remain in the code.

**Quants are plug and play (decided 2026-11-06).** Each bundle pins **one** quant size. The engine must load and run **any** EXL3 checkpoint of a supported architecture unchanged: any bits per weight, including fractional and mixed per-tensor widths as in turboderp's self-calibrated quants (e.g. K=1.5 experts), and any head and n-gram-table widths (the `hN` / `ngN` suffixes in turboderp's names, e.g. H4/NG3 = 4-bit LM head, 3-bit n-gram table). Consequences:
- Kernels are templates over the bit width, not one kernel per quant.
- The expert cache uses byte-granular slots, because mixed widths differ by up to ~1.7× (JunkInfer open path #11).
- Pick the pinned size by measurement against the references.

We make our own quants only if a genuinely strong technique requires it and needs little compute.

**Context length (decided 2026-11-06):** every resident targets its trained context, **262,144 tokens**. The exception is Flash Next on `vene`, which targets **524,288** via **YaRN, factor 2**. That's what `vene` runs today: Strata with `--rope-scaling yarn --rope-scale 2 --max-context 524288`, model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`, fp16 KV with `--kv-resident 32768` (KV streaming), MTP with 4 drafts. **Changed 2026-11-14 (owner):** Flash Next on `vene` targets **262,144 with native RoPE and 8-bit KV**
(ours: Strata's kv_q8 format; Strata `--kv int8 --max-context 262144`), on both engines; YaRN ×2 to 524,288 stays an
option (`BESPOKE_ROPE_SCALING=yarn`, it costs short-context KL), DCA / LongRoPE2 are stretch items (WORKPLAN K.8 / K.9).
The consequences below apply only if 512k returns. Consequences:
- The RoPE scaling method and factor are part of the bundle.
- Quality gates for `vene` need rows beyond 262k, generated with the same YaRN settings, because no published reference goes there.
- The oracle's long rows cover 32k / 128k / 262k everywhere, plus 512k on `vene`.

Footprint notes (weights only, before KV): Sage 1.5 35B-A3B at 4.0 bpw ≈ 17.5 GB, which exceeds both `cherry` (16 GB) and `aux1` (2× 8 GB), so MoE expert offload to CPU RAM is required on both. Qwen 3.8 27B at 3.0 bpw ≈ 10 GB fits `cherry` fully on-GPU.

### 1a. Scope refinement (owner, 2026-11-08)

- **Bespoke-Infer is a full, feature-complete backend except the model-inference core.** Everything around inference
  is shared and engine-independent: OpenAI / llama.cpp APIs, chat templates, tool-call parsing, constrained decoding,
  prompt / conversation caching, sampling, metrics, the oracle and benchmarks, the quant kit, and a **Strata-parity web
  UI** (chat, agent, monitor, model management) that works with any Bespoke engine on any machine.
- **The inference core is fully modular and per machine** (the `Backend` trait boundary today): it is the part that
  gets rewritten for each (machine, model). The shared backend must make that rewrite as small as possible.
- **Knowledge base:** every machine and setup taken through the optimization loop adds to a general, documented
  base of techniques (what it is, when it pays, measured results per machine, pitfalls, and reusable implementations
  where they generalize), so no area already researched or built is redone from scratch. Goal: writing a new bespoke
  inference engine should be as easy, cheap and fast as possible.

### 1b. Program shape (owner, 2026-11-08; supersedes 1a where they differ)

Pinned in a top-down design conversation with the owner. Specifics (contract details etc.) follow in later sections.

- **Three pillars.** (1) **Shell**: the one-size-fits-all serving cruft, mostly set in stone and easy to connect to:
  web UI, endpoints (OpenAI / llama.cpp style), configuration, logging, core lifecycle; "everything llama.cpp does
  except the inference code". (2) **Core**: the inference code for one (machine, model) config: the part that is
  rewritten per machine. (3) **Technique library**: atomic, categorised techniques that make writing cores cheap.
- **Shell ↔ core contract is text-level structured chat.** The shell sends messages, tools and sampling /
  speculation config; the core applies the chat template, tokenizes, samples, speculates, manages KV and parses tool
  calls / thinking back out. Shell and core know nothing about each other beyond the contract. (1a placed templates,
  tool-call parsing and sampling in the shared backend; that is superseded.) KV / prompt caching is a borderline case:
  the shell exposes it, the core implements it (usually via the SDK, since it is near-identical across cores).
- **Out of process.** A core is its own executable; the shell talks to it over a local socket. Per-request latency
  is negligible; cores may be written in anything and restarted or swapped without restarting the shell. (Replaces
  the in-process `Backend` trait boundary of 1a.)
- **The shell manages core lifecycle** (llama-swap style): config lists cores; a request naming a model starts its
  core. Now: one core active at a time, switching stops the old one first. Later: config-driven residency rules
  (llama-swap style) or footprint budgeting.
- **A core is a bundle directory:** core binary, manifest (model, target machine, contract version, footprint,
  features), tuned params, and **everything uniquely needed to recreate it** (e.g. the tools / versions / calibration
  references / exact commands behind a custom quant). Weights are either included or referenced by pinned path +
  content hash, case by case (don't ship tens of GB needlessly).
- **Core SDK:** shared libraries every core may link (tokenizer, templates, samplers, KV / prompt cache manager,
  contract server loop, ...), every piece optional.
- **Technique library = docs**, categorised loosely by type (GPU kernel, CPU kernel, MoE, dense, KV cache,
  quantization, ...). Each page: what / why / sources / examples / measured effect, linking to its implementations:
  an SDK module when generic, or a specific core's code to crib from. **Promotion rule:** a technique is first built
  inside one core; when a second core wants it, it is lifted into the SDK and the page updated. Categories come from
  the recipe steps of actually building a core on one machine.
- **Testing tools are part of the program.** Externally measurable things (KLD, top-1, perplexity) go through an
  optional diagnostic extension of the contract (logprobs / top-logprobs for given text), so they are comparable
  across cores. Internal things (Hessians, routing traces, quant encoding) are core subcommands built from SDK pieces.
- **Recipe:** a written playbook for building a core for a (machine, model) first (written while doing it on one
  machine); then automate its mechanical steps (e.g. `bespoke new-core`). The automation is part of the core design:
  it saves tokens and gives the agent a clear path.
- **Bespoke-Harness is just another client of the shell**, no special coupling or access; developed separately,
  sharing only the per-model-tuning idea.

#### 1b.1 Shell ↔ core contract (owner, 2026-11-08)

- **Wire format: the core is itself a basic OpenAI-style HTTP + SSE endpoint** on a local port, plus a few extra
  endpoints. Any core can be tested directly with curl / Pi / the OpenAI SDK (debuggability).
- **Dialects are the shell's job.** The shell normalises every client dialect (thinking controls, tool-call and
  streaming variants, ...) into one canonical strict OpenAI subset; cores implement only that subset; the shell
  translates responses back to the client's dialect.
- **Capabilities** (tools, constrained output, vision, logprobs, speculation, ...) are declared in the manifest and on
  `/capabilities`. A request needing a missing capability is **rejected** with a clear error; the shell never
  emulates (no prompt-injected tools, no retry-until-valid JSON).
- **Prompt cache split.** KV state is core-internal (VRAM, core-specific layout / KV quant, recurrent states that can
  only be snapshotted, token-keyed), so the shell can't hold it, but it owns everything around it: **policy**
  (keep / evict / pin per session), the **index** (keyed by message-prefix hash) and the **cold tiers** (RAM / disk) of
  **opaque blobs**. The core exposes only export-state-at-point → blob and import-blob, plus its own VRAM hot tier
  (both normally from the SDK).
- **Concurrency** (owner: "good enough for now", revisit after building): the core declares **N slots**; the shell
  queues beyond that and the core batches within its slots. Blobs are immutable, write-once, ref-counted (never evict
  one in use; duplicate exports are dropped). Exports only at defined points (request end or core-announced
  checkpoints), never mid-step. The shell is the single owner of scheduling and cache state; no locks across the
  process boundary.
- **Metrics:** a fixed required set returned with every response (prompt / cached / generated tokens, prefill and
  decode t/s, draft accepted / proposed if speculating), aggregated and compared across cores by the shell; plus
  free-form namespaced key/values on `/metrics` (expert hit rate, CPU-tier use, ...) that the shell logs and the UI
  shows generically without understanding them.
- **Lifecycle:** `/health` reports `loading` (progress fraction + stage name), `ready` or `failed` (reason); the
  shell holds queued requests while loading and shows progress. Shutdown: SIGTERM → finish / cancel in-flight → exit;
  SIGKILL after a timeout. Crash: the shell marks the core failed and fails its in-flight requests with a clear error;
  **no auto-restart** (avoids crash loops re-pinning tens of GB); the next request naming the model starts it fresh.
- **Cancellation (hard rule):** when a client disconnects (or the UI stop button closes the stream) the shell closes
  its core connection, and the core must stop that sequence within one step and free the slot. No extra endpoint.
- **Versioning:** the manifest states `contract: N`. The shell supports every version still used by a configured
  bundle; additive changes (new optional fields / endpoints) don't bump N; a breaking change bumps N and old bundles
  work through a small shell-side adapter or are regenerated.

#### 1b.2 Shell internals (owner, 2026-11-08)

- **Config:** one TOML file: shell settings (host, port, API keys, logs, cache tier sizes / paths) + a list of cores
  (client-facing name, bundle path, launch overrides such as port / ctx / env), llama-swap `models:`-style.
- **Web UI is just another client of the shell:** static files embedded in the shell binary, served at `/`, using
  only the public chat API plus a small admin API (list / load / unload cores, health + load progress, metrics, logs,
  cache stats). Anything the UI does is scriptable.
- **UI v1 pages:** Chat (for easy testing: conversations, thinking toggle, sampling, live t/s), Cores (configured
  list, load / unload, progress, manifest + capabilities, **a clear editor for each core's settings** — context,
  default temperature, chat template, ... — **with a short explanation of every setting**), Monitor (live metrics,
  request log, cache stats; what people visit routinely). **No agent page** (owner actively doesn't want Strata's).
  Detailed UI design comes after the backend MVP.
- **Core settings vs sealed bundles:** the bundle declares a **settings schema** (per setting: type, default, range,
  one-line explanation); the UI editor is generated from it. The owner's edits live in the shell TOML as overrides on
  that core entry (bundle stays sealed; "reset" deletes the override). The core rejects undeclared settings and
  out-of-range values at load time.
- **Logging, three streams, size-rotated:** (1) request log, always on: one JSON line per request (time, core,
  client dialect, token counts, required metrics, finish reason / error; no prompt text); feeds Monitor. (2) traffic
  recording, opt-in in config: full prompts + responses for eval sets and workload replay (DESIGN 4.5b). (3) each
  core's stdout / stderr captured per core, viewable in the UI.
- **External APIs as front-end modules** translating to / from the canonical format. v1: OpenAI Chat Completions +
  the llama.cpp extras that make sense. `/tokenize` and raw `/completion` are **optional core capabilities**
  (`tokenize`, `raw_completion`), passed through when declared, rejected otherwise. Module boundary designed so
  Anthropic Messages, OpenAI Responses and Ollama are cheap to add later.
- **Thinking effort:** default **medium**; the client's setting (harnesses have one) controls it per request; the
  shell normalises the client's dialect to the canonical form and the core maps it to its template. Not a per-core
  decision (owner).
- **Network / auth:** shell binds `0.0.0.0` on a configurable port; optional API keys (none = open, fine on the home
  LAN). Cores bind `127.0.0.1` on shell-assigned ports, reachable only via the shell (or SSH for debugging).
- **Repo layout (target):** `bespoke-infer/shell/` (shell binary, Rust, reusing pieces of today's bespoke-serve),
  `bespoke-infer/sdk/` (core SDK crates), `bespoke-infer/cores/<machine>-<model>-<backend>/` (e.g.
  `vene-flashnext-cuda`, `cherry-sage-vulkan`), `bespoke-infer/tools/` (quant kit, oracle / eval tools),
  `docs/techniques/` (technique library by category), `docs/recipe/` (playbook). Cores live in the same repo /
  workspace (SDK via path deps); a bundle pins the source commit it was built from.
  **State 2026-11-09:** shell, `sdk/serve` (+ sample, tokenize), `cores/skeleton-qwen35-vulkan`, and
  `cores/vene-flashnext-cuda` (engine library in `engine/`, binary with serve + CUDA dev commands) exist. Shared
  libraries `crates/{exl3,model,oracle,quant,cpu,vulkan}` stay under `crates/` until a second core needs them; the
  `bespoke` CLI (`crates/cli`) keeps oracle / eval / reference / Vulkan / text commands.

#### 1b.3 Skeleton core (owner, 2026-11-08)

- **Build the first core from scratch, interactively with the owner, cribbing heavily** from existing code, so the
  recipe and technique library are extracted from real steps (the earlier Vulkan engine was built without design and
  ended at a small context with an f32 KV cache).
- **End-to-end MVP first:** a skeleton core that works at all, as soon as possible, one-size-fits-all to crib from
  and improve on; first draft of the SDK and docs (nothing final). Backends eventually ≥ 3 skeletons (Vulkan, CUDA,
  ROCm); Vulkan first.
- **Skeleton model: Qwen3.5-0.8B** (cherry `/mnt/off/kvpage/models/Qwen3.5-0.8B`, BF16 safetensors): same hybrid
  family as Sage / Flash Next (24 layers = 18 Gated DeltaNet + 6 gated full attention, 2 KV heads × 256, dense FFN,
  MTP head, tied embeddings, 248k vocab; vision ignored). Sage (MoE + expert offload) is step two.
- **Skeleton precision:** weights converted to f16 at load (RDNA2 has no bf16 math), no quantization; **f16 KV**;
  DeltaNet recurrent state f32 (`mamba_ssm_dtype`).
- **SDK-first (owner):** use the SDK as much as possible from the start; whatever can be generalised is, and the core
  calls the SDK for every reusable part. The SDK holds plumbing (tokenizer, chat templates, safetensors loading,
  oracle / KL, contract server, per-backend runtime) **and a baseline kernel set per backend** (embedding, RMSNorm,
  f16 GEMV / GEMM, RoPE, full attention + KV cache, Gated DeltaNet conv + recurrent state, SwiGLU, LM head, sampling:
  generic, shape-configured, correct-before-fast). A core is mostly **wiring** (model config → weights → SDK blocks in
  the model's order) plus whatever is genuinely model- or machine-specific. Specialised kernels (fused, quantised,
  machine-tuned) start in a core and are promoted when they generalise (the 1b promotion rule applies to those).

## 2. Core problem and principles

The underlying problem is **moving targets**. The motivating case is hermes-agent: the user's machine, model and backend stayed the same, the harness kept changing upstream, and an unchanged model got worse over time (failing tool calls, odd behavior). Hand-maintaining per-machine, per-model backends would hit the same rot from the other side.

Principles:

1. **Pin everything into bundles** (§3). Change happens only as deliberate regeneration.
2. **Regenerate, don't maintain.** Specialized code and configs come out of a loop (LLM agent and/or autotuner) gated by an oracle. Updating means re-running the loop, not editing generated output.
3. **The oracle is the product.** The eval suites (numerical correctness, speed, task success) are the hard and durable part. Search loops are comparatively cheap.
4. **Don't do the Cartesian product.** Each machine gets one resident model, maybe two. Only residents get specialization. There is **no generic fallback backend** (decided 2026-11-06): a machine serves its residents and nothing else.
5. **Scope is the win.** Generality costs performance mainly through (a) fine-grained op-level seams that prevent fusion, (b) runtime dispatch over shapes and dtypes the specialist knows in advance, and (c) policies that must be good on average. A narrow scope removes all three, and removes maintenance burden along with the features.
6. **Ledger every optimization** (§5.4).

## 3. Bundles

A **bundle** is the sealed deployable unit:

- machine identity (GPU(s), driver/runtime versions, power limit)
- model (exact weights file and hash, quant format)
- Bespoke-Infer build (pinned commit + `Cargo.lock`, compiled specialist modules and shaders)
- tuned kernel parameters (per shape and batch bucket)
- KV cache config (per-layer formats from autoquant, tier sizes)
- enabled optimization toggles (from the ledger)
- Bespoke-Harness adapter config for this model
- the eval results that justified all of the above

**Format (decided 2026-11-06): a bundle is text.** One human-readable manifest per bundle (e.g. TOML) in a git repository. It holds every setting inline: machine identity, kernel parameters, KV recipe, toggles, template variant, sampler defaults, eval results. Large binaries (weights, n-gram table, compiled-kernel caches) are referenced by content hash and path, never stored in git. A diff between two bundles is a text diff. Each machine has one active bundle, switched with one command.

A bundle is regenerated only on a deliberate change: a new resident model, new hardware, or a new optimization worth adopting. All bundles share one codebase (§4.1); they differ in which specialist modules, kernels and parameters they compile in.

## 4. Bespoke-Infer (backend)

### 4.1 Substrate

**Decided (2026-11-06): a from-scratch Rust engine, top to bottom.** No ggml, no llama.cpp, no fork of any existing engine, and no fallback backend. Bespoke-Infer owns its own GPU runtime, loader, tokenizer, sampler, scheduler, KV subsystem and server. Predecessor engines (JunkInfer, TinyInfer) are not code bases to build on. Their *designs and measurements* still carry over as specifications (§4.2, [CARRYOVER.md](CARRYOVER.md)).

This supersedes an earlier same-day decision to stay on ggml.

**"From scratch" means the inference engine, not the ecosystem (decided 2026-11-06).** The goal is efficiency and speed, plus Rust's safety, which suits LLM-written code. It's not purity. Well-known permissive crates are allowed and pinned in `Cargo.lock`, e.g. `ash` (Vulkan), `cudarc` (CUDA), `tokio` / `axum` (server), `serde`, HF `tokenizers`, `minijinja` (chat templates). Everything on the inference hot path is our own: kernels, GPU runtime use, scheduler, KV subsystem, sampler, grammar. Crate licences must be Apache-2.0-compatible (§7a); `cargo deny` enforces this.

Why this is affordable here:
- Only the resident architectures are needed (§1.2), not llama.cpp's model and kernel zoo.
- In JunkInfer, the hot paths (JDE decode, its own prefill GEMMs and flash attention) had already left ggml behind. ggml-vulkan mostly supplied buffers and the device, and its graph path was a source of bugs (lost KV writes that corrupted references).
- Kernels are GLSL/CUDA either way. The host language changes only the scaffold.
- Rust gives a KV allocator without the in-place hacks, safer host concurrency (relay threads, async fills and event teardown are where JunkInfer froze `aux1`), and `Cargo.lock` pinning.

Costs accepted:
- `vene` gets no free CUDA backend. Every CUDA kernel is ours (exllamav3 is the EXL3 reference to port from).
- The server, sampling and API surface are written from scratch.
- The oracle needs a reference implementation that isn't the engine itself (§10).

Considered and rejected as a base: **vLLM / sglang.** Their strengths (continuous batching, paged KV, radix prefix caching, fast schedulers, xgrammar, mature speculative decoding, tensor/expert parallelism, hackable PyTorch model code) are mostly aimed at many-user, high-throughput serving on large VRAM. For this project they lose on:

- **hardware:** ROCm-dependent, and the RX 580 (gfx803) is unsupported by ROCm entirely. The 6900 XT (gfx1030) is a grey zone, and sglang's AMD effort targets Instinct.
- **partial offload:** weak CPU/GPU MoE expert offload, which is essential on small cards.
- **quant formats:** no first-class EXL3 or low-bit GGUF.
- **batch-1 decode:** it is memory-bandwidth-bound, so their machinery is mostly dead weight.
- **weight and churn:** PyTorch plus a huge Python dependency tree, which is exactly the moving upstream we're avoiding.

Also looked at (2026-11-06): MLC-LLM (TVM-compiled, no partial offload, own quant formats, TVM churn), and the Rust engines `infr` (pure Rust + `ash` + SPIR-V, runs `qwen35moe`, MIT, early WIP: worth reading as prior art), mistral.rs/candle (no Vulkan backend, as far as checked), VulkanForge (RDNA4-only, GPL-3.0), llama-gguf (small, inactive).

**Borrow their ideas, not their code:** a branch-aware prefix cache, cheap always-on grammar constraints, speculative decoding.

**Weights: EXL3.** Bespoke-Infer carries its own EXL3 (trellis) kernels. JunkInfer's working Vulkan EXL3 kernels are the design to port. On `vene` since 2026-11-14: GGUF (i-quants, K-quants) with our own CUDA kernels; see the VENE engine SPEC.

**GPU API per machine (decided 2026-11-06):**

| Machine | GPU API | Why |
|---|---|---|
| `vene` | CUDA | Vulkan on NVIDIA judged worse than CUDA |
| `cherry` | Vulkan | ROCm is poor on older consumer cards |
| `aux1` | Vulkan | ROCm doesn't support gfx803 at all |

Consequences:
- Kernel templates are written for **two languages: GLSL→SPIR-V (Vulkan) and CUDA.** Vulkan specialization constants allow parameter tuning without recompiling. CUDA variants need compile caching.
- JunkInfer's EXL3 kernel designs are Vulkan, so they cover `cherry` and `aux1`. `vene` needs CUDA EXL3 kernels, and exllamav3's own CUDA kernels are the reference to port from (check the licence). They also serve as the numerical reference for EXL3 dequant in the oracle.

### 4.2 Module structure

- A **thin shared scaffold**, maintained carefully: weight loading, tokenizer, sampler, server API, KV cache subsystem, request scheduling for modest concurrency.
- **Fat specialist modules**, never hand-maintained: e.g. "forward step for layer type L on device D", fully fused, with known shapes compiled in. Seams are coarse and few.
- Specialization axes partly factor. **Device knowledge** (wave64, no matrix cores, small VRAM, PCIe-bound on RX 580) applies across models. **Architecture knowledge** applies across devices. Only the hottest fused paths are per-(machine, model). Rough cost: N device kernel sets + M architecture graphs + a few pinned per-pair fusions.

**Prior work carries over (decided 2026-11-06).** Every working optimization from JunkInfer (Qwen3.6/Sage on 2× RX 580, Vulkan, EXL3) and TinyInfer (Ling-3.0-tiny on CPU) is ported. That includes EXL3 kernels, the JDE decode engine, the expert memory hierarchy, training-free sparse attention, KVarN-6, MTP, two-card tensor parallelism, and their measurement methodology. The inventory, sources and per-item porting notes are in [CARRYOVER.md](CARRYOVER.md). Port each item from its source feature doc, not from a summary. JDE (a whole decode engine per device and architecture) is the working precedent for a "fat specialist module". The port is a reimplementation in Bespoke's own Rust engine, not a reuse of JunkInfer code.

### 4.3 The KV cache is the central subsystem

On small cards VRAM is the scarcest resource, and after weights the KV cache is what consumes it. Most of the unusual wins live here, and they interact, so design it first and on purpose:

- **Per-layer formats** (in scope; not JunkInfer's uniform KVarN-6). KV autoquant (§5.3) picks a layout per attention layer, with K and V separate, from a family of layouts and zero-bit transforms (CARRYOVER.md R2).
- **Window residency** (CARRYOVER.md R1). Where attention is sparse, keep the sinks and the recent tail in VRAM, demote the unread middle to pinned host memory, and page in the selected blocks inside the step, byte-exact. **Only for models with trained sparse attention** (Qwen 3.8 Flash Next's QSA on `vene`), whose selection is small and predictable. This is also how Strata gets its flat long-context speed: host-side KV with only the read part on the card ("KV streaming"). RadianceMemory compares both designs (its README §12). Not planned for training-free sparse attention on Sage, which reads ~50 % of the context.
- **Tiers:** VRAM, then RAM, then disk (NVMe).
- **Prefix tree** for sharing across requests and branches. For hybrid models (Gated DeltaNet + attention: Sage, Flash Next), a prefix is only resumable where a **recurrent-state snapshot** exists (~63 MB each for Sage). The tree therefore holds attention KV per block plus state checkpoints at chosen positions (turn boundaries, the end of shared leading blocks), not at every block.
- **Stable on-disk serialization.**
- **Hooks for sparsity and compression.** In JunkInfer, training-free sparse attention was a very big win at depth (200k decode +27 %, 151k prefill +29 %, KL about the size of q8_0 KV error). KVarN-6 (−23.5 % KV bytes) has been a modest net positive since its 2026-10-31 fixes (+4 % decode at 200k, VRAM returned to the expert cache). Both are default-on there. Re-evaluate them in combination with other tricks. See CARRYOVER.md J7/J8.

KV compression directly buys concurrency: a 2× smaller cache means another subagent slot.

### 4.4 Decoding and caching features (all backend-owned)

- **Constrained decoding** for tool calls. The backend derives the grammar itself from the request's `tools` and the bundle's tool-call format. Malformed tool calls become impossible rather than unlikely.
- **Jump-forward decoding.** When the grammar forces the next tokens (JSON keys, punctuation), emit them without running the model.
- **MTP speculative decoding** with the model's own MTP head where it has one (Sage 1.5 and Flash Next do): windowed draft attention, few gated drafts. Lossless: the trunk verifies every token. At the owner's real sampling (T 1.0) that means proper speculative sampling, not greedy-only verification. +14–23 % decode in JunkInfer (CARRYOVER.md J9).
  - **Pruned draft vocabulary from agentic traces (HyperQwen's trick).** Profile the tokens the model actually emits in real agent traces and keep only the most common ones (JunkInfer used 40,960 of 248k) in the MTP head's output layer. The output stays exactly the trunk's, the draft head gets much smaller and cheaper, and acceptance can rise. Build the list **per resident model** from its own traces. JunkInfer borrowed a list profiled on Qwen 3.8 27B. Strata doesn't appear to do this.
- **Prompt-lookup speculative decoding.** n-gram drafts from the context, with no draft model. Agent output repeats paths, identifiers and file contents constantly. *Conditional:* on MoE + EXL3 on gfx803, JunkInfer found that verify cost doesn't amortize, so it paid only on code rewrites (37 → 50 t/s). Ledger it per bundle.
- **Disk-persisted KV for stable prefixes.** Hash a token block, serialize its KV, and load it instead of re-prefilling. Most valuable on slow-compute GPUs (prefill on an RX 580 is slow; NVMe reads of quantized KV are fast). KV is only exactly valid at the same position after the same preceding tokens. Default to **exact prefix reuse**, which relies on the harness keeping a canonical layout. Non-prefix reuse (CacheBlend-style partial recompute, as in LMCache) is a later experiment whose quality cost must be measured, not assumed. LMCache itself is a vLLM-ecosystem daemon; implement the idea natively rather than integrating it.
- **Subagents start fresh** (decided 2026-11-06): each gets its own prompt and context, never a fork of the parent's conversation. Fresh context with different biases is the point of a subagent, along with parallelism. What they can share through the prefix tree is only an identical leading block, such as tool schemas in the canonical layout (§6.4), when the harness puts it first.
- **Backend sampling and backend grammar** (decided 2026-11-06; a first-class optimization, possible because we build from the ground up). The full sampler chain and grammar masking run **on the GPU, inside the token's submission**, with no per-token CPU round trip. As far as I know, llama.cpp evaluates grammars sequentially on the CPU, which pulls sampling onto the CPU too. That CPU work sits on the critical path. JunkInfer measured ~3 ms of host work per step (sampler over 248k vocab, twice) against a step of ~17–25 ms. At the `vene` target of ≥ 133 t/s (≤ 7.5 ms per token), that would be a large share. Design sketch:
  - **Grammar → token-level automaton, compiled ahead.** Compile the GBNF / JSON-schema / tool-call grammar into states whose **allowed-token bitmask is precomputed** (248k vocab = 31 KB per state). This follows xgrammar's split: most tokens are context-independent and cached, and only a few context-dependent tokens per state are resolved at runtime. Tool-call schemas are bounded-depth, so most compile to a finite automaton whose transition table lives on the GPU: mask = a row lookup, next state = a table read, all on the GPU. Unbounded nesting needs a small on-GPU stack, or a CPU fallback that advances state *off* the critical path, overlapped with the next step.
  - **Jump-forward** falls out: a state with exactly one allowed continuation emits it without running the model.
  - **Samplers on the GPU:** temperature, penalties (token-count buffer on the GPU), logit_bias, top-k / top-p / min_p via radix select over the vocab, the counter-based RNG (§4.7), and the MTP verify/accept decision. Samplers that are awkward on the GPU (e.g. DRY's sequence matching) get a CPU path, chosen per request, so the fast path is never slowed by features not in use.
  - This is also what lets draft + verify + sample be recorded in **one GPU submission** (JunkInfer open path D1).
- **Cache hints from clients:** optional API for the harness to say what to pin, persist or evict, instead of the backend relying on plain LRU.
- **Expert caching and prediction** for MoE layers that don't fully fit in VRAM.

### 4.5 Vision (in scope, decided 2026-11-06)

Image input is in scope for the residents. Each bundle uses one of two tower placements, chosen per bundle like any other ledger toggle:

1. **RAM-resident tower.** Weights live in pinned host RAM. Per forward, each block (and the merger) is **bulk-copied** to a VRAM scratch, run, then freed. Only the activations and one block's weights are on the card. The design is copied from HyperQwen's vision offload (`syv-ai/HyperQwen` PR #36, vLLM): an 879 MiB tower runs in ~308 MiB peak VRAM for 333 ms per 8192-patch image, vs 296 ms fully resident, bit-exact. **Not zero-copy:** reading weights over PCIe inside the GEMMs took 3327 ms (10× slower). On `aux1`, run it on the x16 card, not the chipset x4 card (~11 vs ~1.3 GB/s).
2. **Fully GPU-resident tower**, where VRAM allows (likely `vene`; on `cherry` depending on the resident).

The vision tower is part of the model's architecture graph (§4.2) and needs its own entry in the numerical oracle: image-token embeddings vs a reference, then end-to-end KL on image prompts. JunkInfer never finished its vision tower, so there is no carry-over design here beyond the placement idea.

### 4.5a Prompt cache tiers (decided 2026-11-06)

**RAM and disk prompt caches are both in the MVP.** Sizes are configurable, defaulting to **10 GB RAM** and **10 GB disk**. The disk tier survives server restarts. LMCache is the long-term inspiration (tiered KV storage, CacheBlend-style non-prefix reuse), implemented natively and later.

- **Hierarchy:** VRAM → RAM → NVMe. Eviction from a faster tier *demotes* to the next one. Only disk eviction drops data.
- **Units:** prefix-tree blocks, plus recurrent-state snapshots at chosen positions for hybrid models (§4.3). **Only leaves are evictable**, because a block without its parent is useless.
- **Keys** include the bundle identity (model hash, KV recipe, RoPE settings) as well as the token-block chain. A changed bundle can never load stale KV.
- **Eviction policy: GreedyDual-Size-Frequency (GDSF)** instead of LRU. Each leaf has priority `H = L + freq × cost / bytes`, where `cost` is the measured time to recompute (prefill) that block and `L` is a global clock. Evict the minimum-`H` leaf, then set `L` to its `H`. Every access updates `freq` and recomputes `H` with the current `L`. That's one formula and a heap. It keeps cheap-to-store, expensive-to-recompute, often-reused prefixes (system prompt, tool schemas, long documents), and it ages out stale ones through `L`. Plain LRU lets one long one-off prompt flush everything. **Flags:** `gdsf` (default), `sieve` (one FIFO plus a visited bit: scan-resistant but cost-blind) and `lru`.
- **Client cache hints** (pin / persist / evict, §7) override the policy.
- Replay logged real session traces through a cache simulator to compare policies before changing the default (as JunkInfer did for its expert cache).

### 4.5b Traffic recording (decided 2026-11-06)

Behind a flag, the server records real traffic to disk: requests and responses (as rendered tokens and as text), sampler settings, and per-token routing traces (expert ids and weights per layer). This feeds per-model MTP draft vocabularies (§4.4), expert-cache simulation and placement, and the eval suite built from real failures (§6.3).

- **Default: on in development builds, off in release builds.**
- **Retention: 30 days.** Older files are deleted automatically.
- **Size cap: 5 GB by default**, oldest first. Configurable. Routing traces dominate: roughly 48 layers × top-k ids and weights ≈ 1–2 KB per token, so 5 GB holds a few million tokens.
- Stored locally only, never sent anywhere.

### 4.5c Prefill vs decode scheduling (decided 2026-11-06)

A server flag picks the policy when a long prompt arrives while other streams are decoding:
- **`wait` (default):** decoding streams keep their full speed, and the new prompt's prefill waits until they finish.
- **`interleave`:** prefill chunks alternate with decode steps (RadianceMemory's prefill-interleave). Decoding stays usable at the cost of prompt throughput: Radiance measured a decoding session at 12 → 42 t/s while prompt throughput halved (3,534 → 1,758 t/s).

### 4.6 Runtime adapters (LoRA), switchable on demand (decided 2026-11-06)

The served backend loads **one base quant per bundle plus any number of small low-rank adapters**, switched at runtime: per request, by `model` name (e.g. `flash-next`, `flash-next+heretic`, `flash-next+cyber-frost`), with no reload. Variants are kept as adapters instead of extra 60–100 GB checkpoints.

- **Mechanism:** a low-rank side path `y = Wx + B(Ax)` at the adapted sublayers. Base weights are never modified or merged. Adapters are applied in the specialist modules (fused where possible), and an unadapted request pays nothing. Requests with different adapters in one batch each get their own side path. Determinism (§4.7) holds per adapter.
- **Abliteration is a rank-1 adapter:** `W' = W − b(aW)` is `B = −b`, `A = aᵀW`.
- **Experts:** adapting MoE experts multiplies the adapter size by the number of experts touched. Prefer adapters on the dense / shared-expert / output-projection sublayers, and measure before adapting all routed experts.
- **Gate per adapter:** KL and top-1 vs the adapter's own target model (the full finetune's BF16 references where they exist), plus base-bundle regression = 0 with the adapter off.
- **Adapters are bundle entries** (text manifest: name, source, rank, sublayers, hash, eval results), files referenced by hash.
- **MTP:** the draft head stays the base model's. Draft acceptance per adapter is measured and reported.

**Adapters planned for `vene`:**
1. **heretic** (abliterated official Flash Next): rank 1 on 36 sublayers, recovered from `jeffpeng3/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic` vs `turboderp/…:3.05bpw_h5_ng5` (§9a).
2. **CYBER-FROST-3.8** (`Blackfrost-AI/CYBER-FROST-3.8-BF16`, base `Qwen/Qwen3.8-Flash-Next`, security-domain finetune). Its card describes "security-domain fine-tuning followed by a full BF16 merge", so the delta is plausibly low-rank. **Extract a LoRA:** per tensor, SVD of (CYBER-FROST BF16 − official BF16), rank chosen per tensor by retained energy and then by measured KL. Streamed shard by shard, so neither ~360 GB checkpoint has to sit on disk whole (`/mnt/chonker` has ~568 GB free). Quality bar: its published EXL3 (`vcruz305/CYBER-FROST-3.8-EXL3-SAGE-3.87bpw`, 97.7 GiB) scores held-out KL 0.0264 / top-1 93.89 % vs its BF16. Our base + adapter should match that. Note: "SAGE" there is the name of a quantization method, unrelated to the Sage-A1.5 model. Its card says the embedded MTP head predates the final training stage, so the base model's MTP head should serve it equally well.

### 4.7 Determinism (decided 2026-11-06)

**A fixed seed reproduces the exact same output**, wherever that costs little. It's mainly a testing aid. Concretely, a row's numbers must not depend on:
- which other streams share the step (batch invariance), how many tokens the step carries (1 token vs an MTP verify window), or how the prompt was chunked for prefill;
- thread scheduling or atomics: fixed reduction orders, no float atomics in reductions.

This is the same property that makes MTP output bit-identical to non-speculative decoding, so it is mostly paid for already. A fast path that breaks it must be a ledger toggle with a measured speed gain, and "deterministic" stays the default for tests and references. Sampling uses a per-request counter-based RNG (seed, position), so draws don't depend on step boundaries.

It also tames the noise floor (§5.3). With chunk-invariant prefill, the "different prefill order" perturbation disappears inside our own engine. The floor then has to be measured with an explicit perturbation instead.

## 5. The factory

### 5.1 Oracles

- **Numerical:** golden logits or token match against a reference implementation, randomized inputs, edge-case shapes, NaN/Inf checks, tight tolerances, perplexity on a fixed corpus.
- **Speed:** tokens/s for decode and prefill at relevant batch buckets, measured end-to-end.
- **Task:** the harness eval suite (§6.3), also used as an end-to-end check of backend changes.

**Reference logits** (the distributions every KL is measured against; decided 2026-11-06). Sources, in order:

1. **Published reference datasets** (Hugging Face), when they match the exact model revision and tokenizer.
2. **Generate on rented 96 GB GPUs** (Google Colab) when nothing usable exists.
3. `vene` (24 GB + 128 GB RAM, experts in RAM) only for models that fit. JunkInfer did produce Qwen3.6-35B BF16 references this way.

The reference generator is an offline tool, not part of the engine. Pin the generator, model revision, corpus token ids and prefill chunking with every reference set.

Found so far (2026-11-06):

| Model | Dataset | What | Gap |
|---|---|---|---|
| Qwen 3.8 Flash Next | `jyohukuchan/qwen38-flash-next-bf16-logits` | official BF16 via exllamav3, full-vocab FP32, 21 cases / 32k positions (prose EN/JA/ZH, code, agent, WikiText-2), plus EXL3 3.05 bpw candidates; BF16 run is ~360 GB | longest case 4097 tokens: no long-context rows |
| Qwen3.6-35B-A3B (base, not Sage) | `phaedawg/qwen3.6-35b-a3b-distribution-fidelity-768x2048-v1` | BF16 teacher tensors, 768 × 2048, includes routing-flip analysis | Sage is a finetune and needs its own |
| Qwen3.6-27B | `phaedawg/…-27b-…`, `hipfire-models/qwen-kldref` | BF16 | our candidate is Qwen 3.8 27B: none found |

Long-context rows (32k–262k) for sparse attention and KV work will have to be generated in every case.

Full survey (2026-11-06, by a separate agent): `cherry:/mnt/off/30-work/2026-11_kld-reference-datasets/` (report + evidence). Additions: `nitinpanj/Qwen3.8-Flash-Next-reference-logits` (independent engine, crosses the QSA budget at 4,096 tokens), id-only corpora (`Vemloir/…-evaluation`, turboderp qbench), and two independent 2k sets for Qwen 3.8 27B (`malaiwah/qwen38-27b-fidelity-suite-v5` Apache-2.0, `phaedawg/…3.8-27b…`). Confirmed gaps: **nothing public above 4,097 tokens for Flash Next, nothing for Sage-A1.5.** Generators that know Flash Next: exllamav3 `eval/qbench.py` / `model_diff.py` (MIT, blocked head scoring makes 128k feasible) and hipfire's `kld_teacher.py` (Apache-2.0, handles the PLE tables, ~62 min per reference on one gfx1151 box).

**Backend quality gate (decided 2026-11-06).** The backend is judged on distribution fidelity against the BF16 references only. Task benchmarks belong to the harness. A bundle passes when, on the reference set (scored with fixed chunking, §4.7):
- **mean KL ≤ the bar** and **top-1 agreement ≥ the bar**, where the bar is Strata on the official model (§9).
**Reported now, gating decided later** (once real numbers exist, 2026-11-06):
- **KL p99.** Mean KL hides rare catastrophic positions: Strata's Swift run had mean 0.18 but p99 2.86.
- **EAR.** Expected Acceptance Rate (Helcig, Kurtić, Alistarh, *Statistically-Lossless Quantization of LLMs*, arXiv 2605.02404) is the mean over positions of Σₖ min(pₖ, qₖ) over the top-K tokens, i.e. 1 − total-variation distance. It's bounded in [0, 1] and directly readable: EAR 0.99 means that under optimal coupling the two models emit the same token 99 % of the time. It's computed from the same logits as KL at no extra cost. The paper treats EAR ≥ 0.99 as "distribution-lossless", reachable at 5–6 bits per parameter.

**Tune / held-out split (decided 2026-11-06).** Optimizing all of these on one set overfits. Every search (KV autoquant, toggle search, anything that changes numerics) sees only the **tune split**. Bundles are gated on a **held-out split** the search never reads.
- Split by **case** (document / prompt), never by position. Positions within a case are correlated.
- The held-out split also differs in **domain**, not just in sample: e.g. tune on prose + code, hold out agent traces, multilingual and long-context rows. Recorded real traffic (§4.5b) is a good source once references can be made for it.
- **Every look at the held-out split is logged** in the bundle. If a candidate fails held-out, don't iterate against held-out: that turns it into a tune set. Go back to the tune split, or refresh the held-out split with new cases.
- Both splits must be large enough to resolve the bar. Use paired per-position differences with block-bootstrap intervals (RadianceMemory reached ±0.001).
- The published Flash-Next set is small (21 cases, 32k positions), so it can't supply both splits alone. More references are needed. Generating Flash-Next BF16 (~360 GB) needs more than one 96 GB GPU, or offloading: open (§10).

Any lossy optimization may be a default if the bundle still passes. Also reported, not gating: ΔNLL on the reference text (as RadianceMemory reports), MTP acceptance (a sensitive indirect check: the small draft head can break, e.g. under 2-bit V in the cache it shares, while the trunk's KL doesn't move; CARRYOVER R4), and at depth a cheap deterministic needle / multi-key retrieval check. Sparse attention and KV tricks can fail retrieval in ways a mean over the last positions underweights. JunkInfer ran a 117k needle test through its API.

Assume every automated optimizer will try to game a weak oracle (skip work, exploit tolerances, be correct only on the test shapes). Make verification adversarial.

### 5.2 Kernel generation and tuning: three levels

1. **Parameter tuning** of kernel templates (tile sizes, workgroup size, unroll, vector width, LDS use, rows per thread). Pure search, no LLM. Runs often and unattended: per device, per exact model shape, per batch bucket (1/2/4/8). Prior art: ATLAS, FFTW, Triton autotune, Tensile (rocBLAS).
2. **Schedule search** (TVM/Ansor-style). Probably more machinery than warranted; not planned.
3. **Structural rewrites** (new algorithm, fusion, layout, quant-format kernel, sparse attention). Done by an LLM agent, rarely and deliberately.

**Split:** the LLM writes parameterized templates rarely, and the autotuner turns knobs often. A new model on the same machine or a driver update means re-running the tuner, not calling the LLM.

**Tuning budget (decided 2026-11-06):** a full `bespoke tune` may run **overnight, unattended** (explicitly intended). The target is the **Pareto frontier of value per tuning time**, not the absolute optimum: search the cheapest, highest-yield knobs first, stop a dimension when its marginal gain per hour falls below a threshold, and prefer coarse-then-refine over exhaustive grids. Every run reports where its time went and what each phase bought.

**Measurement discipline:** pin clocks if possible, warm up, take medians, interleave candidates, tune at the power limit actually used (RX 580s are power-limited), cache compiled variants (HIP compiles are slow), and confirm winners end-to-end. On Vulkan backends, specialization constants allow knob tuning without recompiling from source.

**Roofline reporting:** every tuned kernel reports its percentage of theoretical bandwidth (decode is memory-bound) or compute. This is the stopping criterion and the pointer to where the next optimization should go.

### 5.3 KV autoquant

**Design log:** [KV-QUANT-DESIGN.md](KV-QUANT-DESIGN.md) (2026-11-20) holds the current KV-quant design, candidate layouts and every decision; this section is the original summary.

Per-layer, K/V-separate KV layout search, modelled on RadianceMemory's `rad-autoquant` (CARRYOVER.md R2):

1. **Measure the noise floor first.** Run the same high-precision-cache model again with only the prefill chunk size changed (64 instead of 2048 tokens per step). The tokens, positions and math are the same; only the floating-point accumulation order differs. On Flash-Next that alone costs KL 0.0243 ± 0.0026. The rounding differences flip MoE routing decisions (by layer 30, ~60 % of tokens have a different top-10 expert set), and the divergence saturates instead of adding. Judge every recipe against that floor, not against zero, and use paired per-position differences (±0.001). The floor is model-specific: measure it per resident. Consequence for the oracle (§5.1): fix the prefill chunking in every reference and candidate run, or chunking noise swamps the effect being measured.
2. Run every candidate layout uniformly on the device against a high-precision-cache reference, and screen out dominated ones.
3. Measure per-layer costs (one layer changed at a time), then solve a knapsack for the fewest bits under a KL limit.
4. **Verify and refit on the device. Per-layer costs are not additive.** A second pass along the lower hull of the uniform layouts removed 0.25–1.87 bits per element from first-pass answers.
5. Check the MTP drafter too. It can share the last attention layer's cache: 2-bit V there cut acceptance from 0.63 to 0.41 without moving the trunk's KL.

The result is mostly a property of the model, so compute it once per resident model. The machine only constrains which layouts have fast kernels. Output: a few named recipes per bundle (near-lossless, q8/fp8-equivalent, compact), selected per deployment.

### 5.4 Optimization ledger

Every trick (sparse attention, KVarN-6, per-layer KV recipes, window residency, speculative modes, …) is a toggle with measured effects on speed, memory and quality *for this bundle*. Tricks interact: one that is marginal alone may win in combination, or vice versa. The tuner can search over toggle combinations. Tricks that stop paying for themselves get deleted, so the fun part never becomes the maintenance burden.

### 5.4a Specialist module artifacts: spec, log, code (decided 2026-11-06)

Every specialist module (a fused decode step, a kernel family, a KV layout, the sampler…) is three artifacts in one directory:

| Role | Artifact | Changes how |
|---|---|---|
| **Input** | `SPEC.md`: the requirements we start from | deliberately; each change is a version bump. **The agent writes and adopts SPECs itself; the owner reviews afterwards at leisure** (decided 2026-11-06). Owner feedback lands as a new SPEC version |
| **Progress** | `LOG.md`: every attempt and its measured result | **append-only**; nothing is ever deleted or rewritten |
| **Output** | the code | only through the loop: every change has a `LOG.md` entry |

The code is the deliverable. `SPEC.md` + `LOG.md` are what make it **regenerable**. An agent given only those two (and the oracle) can rebuild the code, knowing what is required and every path already tried. The log exists to **prevent relitigating closed paths**: before proposing anything, read the log. A rejected idea is reopened only when its recorded reopen condition is met.

Both documents have fixed formats, so they stay precise and machine-checkable. Templates are in [templates/SPEC.md](templates/SPEC.md) and [templates/LOG.md](templates/LOG.md).

- **SPEC.md** sections, all required, in this order: *Purpose* (one sentence) · *Scope* (bundle(s), device, model architecture, shapes, batch buckets) · *Interface* (inputs and outputs: names, dtypes, shapes, layouts, ownership) · *Correctness* (oracle cases, tolerances, determinism requirements) · *Performance* (targets, plus the roofline ceiling they're judged against) · *Constraints* (VRAM, licence, dependencies) · *Out of scope* · *Version history*.
- **LOG.md** entries, one per attempt, numbered and never renumbered: *ID · date · change* (what was tried, one paragraph) · *hypothesis* · *setup* (bundle, commit, conditions: clocks, power limit, workload) · *result* (numbers before → after: speed, VRAM, quality/KL, with run counts and spread) · *verdict* (`ADOPTED` / `REJECTED` / `INCONCLUSIVE` / `SUPERSEDED by N`) · *why* · *reopen if* (the concrete condition that would justify trying again; required for `REJECTED`) · *commit*.

The bundle-level optimization ledger (§5.4) is the roll-up: each toggle points at the module log entries that justify it. This continues JunkInfer's `candidate-ledger.md` ("nothing leaves this file") and its feature docs, made uniform.

### 5.5 Later phase: tiny-model kernel mutator

An exploratory idea, not part of the initial build. A small (~0.5–1.5B) code model, runnable on CPU, acts as a **mutator** in an evolutionary loop. It is not an author of kernels from scratch.

- It doesn't need to be good, just better than random edits. The verifier discards everything broken or slow.
- CPU inference uses hardware that sits idle while the GPU compiles and benchmarks.
- **Constrain its output** to a small transformation language (tile by N, move buffer to LDS, vectorize loads, fuse ops), enforced by grammar-constrained decoding. The more constrained the output, the smaller the model can be.
- Training: distill from frontier-model-plus-verifier successes, then RL with real measured speedups on the user's own hardware as reward, so hardware-specific knowledge ends up in the weights. Expect days of GPU time for rollouts.
- Reward hacking is the main risk; the adversarial verifier (§5.1) is mandatory.

## 6. Bespoke-Harness

> Out of scope since 2026-11-16 (owner: the harness project took a different path). Kept as the record of the design.

### 6.1 Role

The agent loop, tool execution, session state, subagent orchestration, and per-model prompt *content*. It does **not** implement decoding, caching or KV management (§4.4). It does not apply chat templates or parse tool calls either: it sends OpenAI chat messages plus `tools`, and receives `tool_calls` (§7).

### 6.2 Per-model adapters

Interchangeable logic covering what goes *into* the messages:

- number of tools exposed at once
- tool description verbosity
- system prompt length and variants
- few-shot examples on/off
- sampling defaults

### 6.3 Tuning mode and eval suite

- Search the adapter knobs (a small discrete space; greedy or grid is enough at first) against the eval suite; pin the winner in the bundle.
- **The eval suite is made of real failures:** log real sessions and turn each observed failure into a fixed, seeded, checkable test case. Hermes-era failures are the seed set.
- Keep a **held-out split** to prevent overfitting to the suite.
- Prefer short, deterministic tasks, since evals run on slow hardware. Tuning runs are naturally concurrent with heavily shared prefixes, which is one reason concurrency and prefix sharing matter in the backend.
- Score separately: tool-call validity, argument correctness, task completion. With backend constrained decoding, validity should be ~100%, and tuning focuses on semantic choices.

### 6.4 Being a good client

- Keep a **canonical, stable prompt layout**: system prompt, tool schemas and skills in a fixed order at the start of the context, so backend prefix and disk caches hit exactly.
- Optionally send cache hints (§4.4) when the backend supports them.
- Remain usable against any OpenAI-compatible backend. Bespoke-Infer extras are optional capabilities.

## 7. Interface between components

**Bespoke-Infer has the same responsibilities as llama.cpp's server (decided 2026-11-06).** It applies the chat template, renders `tools` into the prompt, parses tool calls (and reasoning/thinking separation) out of the output, and exposes an **OpenAI-compatible chat completions endpoint** with streaming. The harness never sees templates or raw tool-call syntax.

- **Templates, as in llama.cpp (decided 2026-11-06):** the backend applies the model's own chat template by default. It can be **overridden**: server-level template override (cf. llama.cpp `--chat-template-file`) and per-request `chat_template_kwargs`. JunkInfer's "Qwen-Sharp" template is an example of an override.
- A template is a **prompt-level, task-dependent optimization**, not a code-level model-fidelity one. So the harness's tuning mode (§6.3) may choose among template variants, which the backend then serves as an override. The responsibility doesn't split cleanly, and that's accepted.
- **Why the boundary is drawn like this:** Bespoke-Infer must be a **drop-in llama.cpp-server replacement** for a user's existing harness, and Bespoke-Harness must work against llama.cpp or any OpenAI-compatible server. So both mimic llama.cpp's behaviour at the API.
- Owning parsing and grammar together is what makes constrained decoding and jump-forward work (§4.4). One side knows the format, so it can both force it and parse it.
- OpenAI-compatible chat completions with streaming (including `tool_calls` deltas) as the baseline.
- **Reasoning / thinking (decided 2026-11-06): handled as llama.cpp's server does.** There is a default reasoning mode from server config and the chat template. Each request can toggle it (`chat_template_kwargs: {"enable_thinking": …}`). Thinking comes back separately as `reasoning_content`, including in streaming deltas, not inline in `content`. Never fixed per bundle.
- **Sampling (decided 2026-11-06): llama.cpp server's full parameter set.** That's temperature (incl. dynamic temperature), top_k, top_p, min_p, typical_p, top_n_sigma, XTC, Mirostat v1/v2, repeat/presence/frequency penalties (with last-n), DRY, logit_bias, sampler order, seed, stop strings, ignore_eos, GBNF grammar and `response_format` / JSON schema. Speculative decoding must verify drafts under the same full chain, so output stays identical to non-speculative sampling (§4.7).
- **Logprobs are supported** (`logprobs` / `top_logprobs` on both endpoints, streaming included) and **config-driven**. They're computed only when the request asks and server config allows, so they cost nothing otherwise. They're needed for future distillation work. A flag selects which distribution is reported: the model's own (before samplers truncate or reshape it, the default for distillation) or post-sampler. They always come from the trunk, never the draft head.
- **Endpoints (decided 2026-11-06):** OpenAI `/v1/chat/completions` and legacy `/v1/completions` (raw prompt, no template), nothing else. The API layer is written so that more surfaces (Responses, Anthropic Messages, tokenize, …) can be added later as thin adapters over the same request core, without touching it.
- Optional extensions: cache hints (pin/persist/evict prefix), capability discovery. (No fork-from-session: subagents start fresh, §4.4.)
- Define it once, version it, and keep it narrow. It is the stable seam between two components that otherwise change independently.

## 7a. Licence (decided 2026-11-06)

**Bespoke is Apache-2.0, and keeping it cleanly Apache-2.0 is a hard rule.**
- Code from permissive projects (MIT, Apache-2.0, BSD) may be ported with attribution in `NOTICE` and the file header. As checked on 2026-11-06: exllamav3 (MIT), RadianceMemory (Apache-2.0), infr (MIT), HyperQwen (Apache-2.0), xgrammar (Apache-2.0), LMCache (Apache-2.0). JunkInfer is the owner's own (Apache-2.0).
- **GPL / AGPL / LGPL / unlicensed / "other" code is never copied or translated.** If we need what it does, **clean-room reimplement**: one party writes a behavioural spec from the public description (docs, paper, observed behaviour), and the implementation is written from that spec alone, without access to the source. Record in the commit which spec it came from. (VulkanForge, GPL-3.0, is in this category.)
- Model licences (e.g. qwen-community-1.0) govern weights and reference data, not our code. Reference datasets are used, never redistributed in the repo.

## 8. Explicitly out of scope

- any existing engine as a substrate or fallback (vLLM/sglang, llama.cpp/ggml, MLC-LLM, …)
- multi-tenant serving, paged-KV-for-many-users machinery, large-scale continuous batching
- tensor/pipeline parallelism across nodes
- shipping bundles for other people's machines. If released, what ships is the factory (oracles, tuner, bundle format), with the author's bundles as worked examples. The harness is the more portable part and the natural first release.

## 9. Suggested order of work

*Re-ordered 2026-11-06: the backend comes first and the harness is set aside for now.*

**Two milestones, two meanings of "MVP" (decided 2026-11-06):**

1. **Minimum usable model (M0):** Bespoke-Infer on `vene` just works and serves the official Flash Next at **≥ 50 t/s decode and ≥ 500 t/s prefill**, measured on the W1–W5 workloads at their own depths (8k–64k), with **chat, tools and prefix caching** through the OpenAI API. It's a basic-usability bar, not a production target. Nothing else is required: no MTP, vision, YaRN 512k, backend grammar, RAM/disk cache tiers or Strata+20 %. Those follow.
2. **The actual MVP is the Bespoke program itself:** the factory that **ingests a bundle** (the text configuration for a machine + model, §3), **tunes the backend** for it against the oracle, and serves from it. M0 is the first thing the factory serves.

   **Command surface (agreed 2026-11-06 as a starting point; may change):** one binary, `bespoke`.
   - `bespoke ingest <manifest>`: validate a bundle manifest and fetch or verify everything it references by hash (weights, n-gram table, references).
   - `bespoke tune <bundle>`: run the autotuner and KV-recipe search against the oracle, and write the results back into the manifest as text.
   - `bespoke eval <bundle>`: run the oracle (numerical KL, speed workloads W1–W5, determinism checks) and record results in the manifest.
   - `bespoke serve <bundle>`: start the OpenAI-compatible server from the bundle. Specialist code and parameters are meant to come out of the factory's loop, not be hand-maintained (principle 2).

**First bundle (decided 2026-11-06): `vene` + Qwen 3.8 Flash Next**, 512k context taken on faith for now (256k native since 2026-11-14). Not yet validated by our own references beyond 4k.

What that bundle starts from:
- **No prior art of our own:** all JunkInfer kernels are Vulkan, and `vene` is CUDA. Flash Next's QSA (trained sparse attention with an indexer), its 512 routed experts and its 48-layer hybrid stack are new architecture work.
- **External prior art:** Strata already serves it on `vene` today, which makes it the baseline to beat. RadianceMemory/radiance has a QSA design (C++, RDNA4). exllamav3 runs its EXL3 quants (CUDA reference).
- **Pinned quant, updated 2026-11-11 (owner): branch `3.18bpw_h6_ng8`** (54.5 GB of shards, same size as Strata's
  GSQ-RCO IQ3_S without n-gram tables; experts 3 / 3.5 bpw, dense 7 bpw as before; KL 0.0948 vs IQ3_S 0.1428 vs 3.68's
  0.0714, WORKLOG "3.0"). The engine and n-gram table are unchanged; 3.68 remains runnable (`configs/shell-vene-368.toml`).
- **Pinned quant (decided 2026-11-06): `turboderp/Qwen3.8-Flash-Next-exl3`, branch `3.68bpw_h6_ng8`** (self-calibrated). Files: **62.4 GB** of model shards plus a **51.8 GB** `ngram_embedding.safetensors` (8-bit n-gram table), 114.2 GB in total. The HF API lists ~180B parameters for the BF16 checkpoint (~360 GB), n-gram table included. Strata labels the model 83B.
- **Memory:** the trunk (62 GB) goes in 24 GB VRAM + 128 GB RAM with experts in RAM, as on `aux1` but larger. **The n-gram / PLE table always lives on NVMe (decided 2026-11-06).** It's read per token from disk, never held in RAM or VRAM. Per-token reads are tiny, nowhere near SSD bandwidth. The **target table is BF16**: `vene` already runs Strata with `--ple-gguf ple-bf16.gguf`. Use it in place of the quant's 8-bit `ngram_embedding.safetensors` (the file is swappable between quants). Assumed to be the same tensor under two names; verify by tensor names and shapes.
- **Parts beyond the trunk:** an MTP head, a vision tower, and an **n-gram embedding table** (`ngram_embedding.safetensors`, swappable between quants, "usually streamed from disk" per turboderp). That's a third memory tier (NVMe) to design for.
- **References:** the published set covers ≤ 4097 tokens. Weight and kernel correctness can start there. KV work (recipes, residency) is judged against our own engine's high-precision-cache run (as RadianceMemory does), so it needs no external long rows. Residency is checked for byte-identity. Only end-to-end quality at depth and under YaRN needs new long references.
- **Baseline: Strata 0.1.56 on `vene`** (user's measurements, 2026-11-06). Qwen3.8-Flash-Next IQ3_S, 1× RTX 3090, fp16 KV, the quality-lowering Strata optimizations disabled, temperature 1.0. Reruns of one binary vary 6–13 %.

  | Workload | Prefill t/s | Decode t/s |
  |---|---|---|
  | 8K in / 5K out, code | 990 (forced 5K) | 111 |
  | 8K in / 512 out, code | — | 84 |
  | agent turn 0 | 895 | — |
  | 8 mixed short | — | 69 |
  | 32K context | 1,504 | 99 |
  | 64K context | 1,857 | 99 |
  | with a 1,216 MiB VRAM reserve: W1 / W2 | — | 98 / 80 |

  Note: our pinned quant (EXL3 3.68 bpw) is a different format and size from Strata's IQ3_S, so speed comparisons need a quality figure next to them.

  **Workload definitions and raw data:** `vene:/mnt/chonker/projects/backends-ab/`. `STRATA-BASELINE.md` there is the self-contained spec: W1 = 8 code prompts × ~8k in / 5,000 forced out; W2 = 24 code prompts ~6.5–8k in / ≤ 512 out; W3 = agent loop, turn-0 prefill at 4K and 8K start; W4 = 8 mixed short prompts, 2 passes; W5 = 6 long prompts at exactly 32,768 / 65,536 tokens, 2,048 out. Sampling is the owner's real setting: T 1.0, top_p 0.95, top_k 20. Scripts: `bench*.py`, `w5_rafid.py`, `run_rafid_*.sh`; KL: `kl_driver.py`, `kl-ds/` (a copy of the published Flash-Next BF16 references), `kl-results.json`.
  - The table above mixes campaigns. W1–W4 come from campaign A (no VRAM reserve). W5 and "W1 98 / W2 80" come from campaign C (1,216 MiB reserve, 5–10 % slower). Our runs must match each row's campaign config.
  - **These Strata numbers, speed and KL, are on the Swift 1.5 finetune** (pack `sw15-iq3s`). The KL runs score it against the *official* model's references (overall KL 0.180, top-1 0.875), so that KL mostly measures the finetune's deliberate changes, not quantization. Strata's MTP acceptance (75–95 %) is also model-specific. An official-model IQ3_S GGUF is already on `vene` (`Strata-data/models/gsq-iq3s`).

  **Re-baseline pending (2026-11-06):** the owner re-runs Strata 0.1.56 on the official model (`gsq-iq3s` pack), W1–W5 plus the KL run. Those numbers replace the Swift-1.5 table as the bars, ×1.2.

  **Goal (decided 2026-11-06, corrected the same day): beat Strata by at least 20 % on every measure in that table**, every row and use case (prefill and decode t/s), **at equal or better KL** (vs the BF16 references, on the same workloads). Given Strata's 6–13 % run-to-run variance, a row passes only when the 20 % margin holds across repeated runs. Run the two engines alternately (Strata, Bespoke, Strata, Bespoke, … at least 3 runs each, same box, same conditions), take each engine's **median**, and require Bespoke's median ≥ 1.2 × Strata's. Alternating spreads drift (thermals, page cache, background load) over both engines. The median ignores one-off outliers in either direction. A single best run never counts.

  Pass bars (Strata × 1.2), t/s:

  | Workload | Prefill | Decode |
  |---|---|---|
  | 8K in / 5K out, code | ≥ 1,188 | ≥ 133 |
  | 8K in / 512 out, code | — | ≥ 101 |
  | agent turn 0 | ≥ 1,074 | — |
  | 8 mixed short | — | ≥ 83 |
  | 32K context | ≥ 1,805 | ≥ 119 |
  | 64K context | ≥ 2,228 | ≥ 119 |
  | W1 / W2 (1,216 MiB VRAM reserve) | — | ≥ 118 / ≥ 96 |
- `vene` is also the user's daily server (Strata on :8642). During Bespoke development the owner doesn't use Strata, and development may stop `strata.service` whenever it needs the GPU (decided 2026-11-06). The owner restarts it manually. Other GPU users there (llama-swap, ollama) must be checked first. The 3090 has fallen off the bus before (Xid 79): keep runs resumable and check `dmesg` after heavy ones.

## 9a. Working agreement for autonomous development (decided 2026-11-06)

The owner watches but ideally doesn't intervene. Standing permissions on `vene`, no need to ask:
- install toolchains: rustup (user-level), CUDA toolkit / nvcc matching the driver, apt build deps via sudo;
- download model and reference files needed for bundles, to `/mnt/chonker`;
- reboot `vene` to recover a hung GPU (Xid 79). Strata stays stopped afterwards;
- stop GPU users that hold VRAM during benchmarks (`strata.service`, llama-swap, ollama) and leave them stopped. The owner restarts them.

On `cherry` and `aux1` (once work reaches them), also without asking:
- use `cherry`'s RX 6900 XT for Vulkan development and benchmarks. It's shared with an ASR service, so check what's running first;
- stop `junkinfer.service` on `aux1` to use both RX 580s, and leave it stopped;
- remote-reboot `aux1` to recover a hung Polaris GPU. A card that fails to enumerate after a hang needs a cold power cycle by the owner (JunkInfer experience);
- install rustup, the Vulkan SDK / shader tools and apt build deps (sudo) on either machine.

**Escalation (decided 2026-11-06):** interrupt the owner **only for anything that spends money, uses one of the owner's accounts (Colab, Hugging Face login, …) or publishes outside the LAN.** Everything else is decided autonomously:
- **Design contradictions:** when evidence shows a recorded decision is wrong or unworkable, change DESIGN.md deliberately. Mark the change with date and evidence, and list it in STATUS.md for review.
- **Hardware needing physical action** (power cycle, reseat): record it in STATUS.md, work around it, and carry on with other work.
- **Milestones** (pass or clear fail): record them in STATUS.md.
- **Work that needs the owner's accounts** (e.g. generating references on Colab): prepare everything (scripts, notebooks, exact instructions) so the owner only has to run it, and put the request in STATUS.md.
- **Ordering of work:** biggest measured value for least effort first. Quick, confirmable wins come before large items (the rule JunkInfer worked under).

**Never stop working (decided 2026-11-06).** Consult the owner as little as possible. If something blocks, record it in STATUS.md and **move on to the next target**. Come back when the blocker clears. When a target looks **impossible or unreachable** (e.g. above a physics ceiling), **tell the owner outright**, with the evidence, in STATUS.md and in the next message, and keep working on everything else.

**Cutover (decided 2026-11-06):** once the `vene` bundle beats Strata by ≥ 20 % on every row (at the quality bar), install `bespoke serve` as `vene`'s boot service in place of `strata.service`, with no need to ask. The owner doesn't use Flash Next on `vene` while development is ongoing. Keep `strata.service` installed but disabled, so it can be switched back.

**After the official bundle: an abliterated ("heretic") variant, switchable on demand (decided 2026-11-06).** The owner wants to try the non-Swift model for a while. No Swift 1.5 bundle for now. Build a heretic variant of the **official** Flash Next that the owner can switch to on demand.

Prior art: `jeffpeng3/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic`, made with Heretic run directly on turboderp's 3.05 bpw EXL3. Refusals went 70 → 5 per 100, with first-token KL 0.022 vs the original on harmless prompts. The abliteration is a rank-1 edit `W' = W − b(aW)` folded into **36 sublayers**: the 10 attention / Gated DeltaNet output projections and 26 MoE block outputs, shared expert included. It only exists at 3.05 bpw, and our pinned quant is 3.68.

Plan (agent's choice; the owner may veto):
1. **Preferred: abliteration as a runtime rank-1 adapter (§4.6), weights untouched.** Recover each sublayer's rank-1 edit (`a`, `b`) by diffing the dequantized heretic 3.05 weights against turboderp's 3.05 (both public, same base). Then apply `h' = h − b(a·h)` at those 36 points in our engine, on the pinned 3.68 quant. That's one tiny projection per sublayer, so it's switchable per server flag or even per request, with no second 62 GB quant. It's gated like any toggle: KL vs the plain bundle on harmless prompts (≈ 0.02 expected), plus a refusal-rate check.
2. **Fallback:** if the edit can't be recovered cleanly, re-derive it by running Heretic itself as an external tool (AGPL-3.0: used as a program, never copied into our code), or requantize the 36 edited sublayers into a 3.68 heretic quant.

**Reporting (decided 2026-11-06):** a live `docs/STATUS.md` in the repo holds the current state, latest numbers (before → after), what's running, the next step, open requests to the owner, and changed decisions. It's updated and pushed at every meaningful step. No notifications.

### 9b. Original order of work (2026-11-06; superseded by `docs/WORKPLAN.md`)

**Order (rewritten 2026-11-06; the detailed M0 plan with module SPECs supersedes this outline when written):**
1. **Oracle first:** reference ingestion (published Flash-Next set, tune / held-out split), KL / top-1 harness, Strata re-baseline on the official model (owner runs it), W1–W5 runner.
2. **M0 on `vene`:** Rust scaffold (CUDA runtime, EXL3 loader, tokenizer, templates, server, sampler) plus the Flash-Next specialist modules (QSA attention, Gated DeltaNet, MoE with experts in RAM, n-gram/PLE table from NVMe), with prefix caching. Gate: correct vs references, ≥ 50 / ≥ 500 t/s.
3. **Factory MVP:** `bespoke ingest / tune / eval / serve`, autotuner + roofline reporting, the ledger, text bundles.
4. **Toward Strata + 20 %:** MTP with a pruned draft vocabulary, backend sampling and grammar, RAM/disk prompt cache tiers, per-layer KV recipes (autoquant), window residency, YaRN 512k, vision.
5. **Runtime LoRA adapters** (§4.6) on `vene`: heretic, then CYBER-FROST.
6. **`aux1`** (Sage 1.5, two RX 580s, Vulkan). **Bar: equal to or better than JunkInfer** on its own measurements (decode 47.4 / 62.8 / 55.3 t/s on rewrite / story / explain with TP2 + MTP; prefill ~537 t/s at 6.8k, ~290 t/s at 151k; 100 W cap), at equal or better KL. JunkInfer is already well optimized, so this is expected to take a while.
   *Workloads (agent's decision, 2026-11-06):* W1–W5 from `backends-ab` are the standard set on every machine. On `aux1` the comparison also reruns JunkInfer's own measurements (rewrite / story / explain decode, prefill at 6.8k / 151k) with both engines on the same box, interleaved as in §9.
7. **`cherry`** (Sage 1.5, RX 6900 XT, Vulkan), **last**. First measure a baseline, then **beat it by 100 %** (2× on every measure) at equal or better KL. **Baseline (decided 2026-11-06): tuned mainline llama.cpp (Vulkan)** with its hot (device) expert cache enabled, on a Sage GGUF of equivalent bpw (closest to our EXL3 4.0 bpw), q8_0 KV cache. Placement, expert-cache size, ubatch and threads are tuned for the card, and the config is recorded. llama.cpp is only a measuring stick here, not a dependency. There's a lot of unused headroom on this card.
8. **Harness** (deferred): eval suite from real failures, tuning mode.
9. Later: non-prefix KV reuse, own quants if warranted, the tiny-model mutator.

## 10. Open questions

- Reference generator for the rows we must make ourselves (long context, Sage, Qwen 3.8 27B): exllamav3 / transformers / llama.cpp on Colab, and with which prefill chunking (§5.1, §5.3).
- More Flash-Next BF16 references (for a proper tune / held-out split): a multi-GPU or offloaded run, since ~360 GB doesn't fit one 96 GB Colab GPU.
- Exact shape of the hermes-agent failures (malformed calls vs. wrong tool vs. tools ignored), which decides how much constrained decoding alone fixes.
