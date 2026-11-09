# Core recipe (playbook)

How to build a Bespoke core for a (machine, model) pair. v2, revised with the owner after the first core (skeleton:
Qwen3.5-0.8B on cherry, Vulkan; DESIGN 1b.3). Mechanical steps get automated (DESIGN 1b); tooling status is in
WORKPLAN Phase S. Each step will point to its technique-library categories (`docs/techniques/`).

## Step 0: machine profile (once per machine, re-run on hardware / driver changes)

Measure what the machine actually does, not the spec sheet, and record it with the machine (`machines/<name>.toml`,
tooling S.6):

- **Roofline numbers, measured:** GPU memory bandwidth (streaming read), GPU f16 / int8 compute (peak achievable
  GEMM), host ↔ GPU transfer (PCIe, both directions, pinned), CPU memory bandwidth, CPU compute (per ISA: AVX2 /
  VNNI / ...). Every bench result (step 6) is reported as a percentage of these: that number decides where effort
  goes next.
- **Device facts that bit us:** queue families (use a compute-only queue on AMD: it doesn't block the desktop and its
  watchdog is 60 s, not 10 s), watchdog / TDR limits, shared memory per workgroup, subgroup sizes, f16 / int8 / dot
  support, memory heaps (ReBAR / host-visible VRAM), RAM size and what else lives on the machine.

How general this can be is open (owner); start with what the next core needs and grow it.

## Step 1: decisions sheet (before any code)

Unmade decisions become accidents (the old Vulkan engine shipped with an f32 KV cache at 16k because nobody decided).
Fill in a per-core questionnaire, starting from the defaults, and keep it with the core (`decisions.toml`, later in the
bundle manifest):

| Question | Default | Notes |
|---|---|---|
| Primary goal | quality (low KLD) | owner's use: coding, quality-driven. Chat users may trade quality for speed |
| Target compute unit(s) | GPU | CPU, GPU, or split (e.g. MoE experts on CPU) |
| Weight quality | Q4-class | measured as KLD vs the reference, not just bits |
| Context target | 64k | the depth gate (step 5) runs at this |
| KV cache precision | Q8 | f16 / Q8 / lower, per layer type if useful |
| Workload | coding agent (multi-turn, long prompts, tool calls) | decides prefill vs decode priority |
| Concurrency | 1 slot (+ subagents later) | |
| Bootstrap precision | f16 weights, f16 KV | only for proving correctness (step 3); not a deployment setting |

Not on the sheet: **thinking effort**. It defaults to medium, and the client's own setting (most harnesses have one)
controls it per request (owner). Add questions as cores teach us; each answer that turns out to matter becomes a default or a technique-library entry.

## Step 2: reference set (once per model; reused by every core for that model family)

Ground truth from a trusted implementation (normally HF `transformers` on CPU in a venv, f32 compute), generated once
and kept for full reproduction (`refs/<model>/`: prompts, generator, README; data under `/mnt/barbara/bespoke/refs/`
and a copy on the building machine; bundles reference it by hash). Four parts:

1. **Logits** for a fixed prompt set (~10 short cases: prose incl. non-English, code, structured text, chat with and
   without thinking, multi-turn, tool definitions + a tool result; **plus one long case**, 8k).
2. **Per-layer hidden states** for a couple of short cases (localises a bug to one block; note transformers' last
   entry is post-final-norm).
3. **Rendered chat prompts and their token ids** (catches template / tokenizer bugs that KL can't see).
4. **Greedy continuations** (64 tokens per case).

## Step 3: bootstrap — correct first, fast later

Milestones, each runnable on its own, all checked against the step-2 set:

1. `forward`: GPU forward pass, logits out. **KL vs reference at the level the precision allows** (f16: < 1e-5;
   skeleton got < 1e-6, top-1 1.0) and per-layer hidden check. Start with the simplest correct path (one code path).
2. `generate`: decode with KV / recurrent state, SDK sampler; **tokenizer + template reproduce the reference token ids
   exactly**, greedy matches the reference continuations.
3. `serve`: the contract endpoint via `sdk/serve` (a core implements `Engine`: `step`, optionally batched `prefill`).
4. Batched prefill, under the same checks.

Read the reference modeling code line by line before writing kernels and list the subtle parts first (skeleton:
zero-centred RMSNorm `1 + w` vs plain `w`, partial RoPE, per-head [q | gate] interleave, l2-normalised q/k in the delta
rule). Identify the model's **state rules** at the same time (e.g. hybrid recurrent layers can't rewind: reuse only
when a prompt extends the live sequence, branching needs snapshots); they shape the cache and the contract's
checkpoints.

## Step 4: real-client gate

Once the core serves everything a client needs: a **pinned minimal harness and a concrete multi-turn task** (Pi, a
pinned version, a fixed small task that needs several tool calls and a final answer; tooling S.6). Pass = task done,
no protocol errors, prompt reuse working. The real client catches what synthetic checks don't (skeleton: string
tool-call arguments; re-prefilling every turn).

## Step 5: depth gate

A core isn't done until it's been run at its context target (step 1): **prefill and decode at 2k, 8k and the target**
(skeleton: everything looked fine short; depth exposed a watchdog reset and attention collapsing to 3.7 t/s decode).
Correctness at depth too (the long reference case).

## Step 6: optimize, measured

From the known-good point. Every optimization is a ledger toggle, re-checked against the reference set (correctness
first) and measured with the **standard bench** (SDK tooling, S.6): prefill t/s and decode t/s at fixed depths, time to
first token, each also as % of the machine's measured roofline (step 0). Same command, same numbers, every core.

## SDK rules learned

- **Shape interfaces for the final form, implement naively.** Every block takes `rows` (decode = 1) from day one,
  even when the kernel is naive; adding batching later otherwise touches every block and call site.
- **A block is an operation with its own regime dispatch, not a kernel.** E.g. attention: one row → split over keys
  (flash-decoding), many rows → tiled with shared K / V; matmul: gemv vs gemm. Technique pages usually describe a
  kernel for one op in one regime.
- **Nothing moves into the SDK without a parity test** against the reference behaviour (the sampler / tokenizer /
  parser moved from the old server carried a latent `tojson` bug).
- **The model-specific part of a core is small** (skeleton: ~400 lines of wiring, state layout, chunking). A new model
  in a known family is mostly new blocks (e.g. Sage: MoE + expert offload / residency).

## Bring-up lessons (skeleton core, 2026-11-08)

- The skeleton matched the reference on its first run because the subtle parts were listed before writing shaders.
- Order that worked: reference set → token-by-token forward → KL → generate → serve → real client → batched prefill.
- Copying generic, tested code from the old server into the SDK (sampler, tokenizer, output parser) was cheap.
- Misleading numbers happen: a forward mode that computes all rows' logits is not prefill speed. Use the standard bench.

## Porting an existing engine into a core (VENE Flash Next, 2026-11-09)

- **Move, don't rewrite.** The engine library moved as a directory (`crates/cuda` → `cores/<core>/engine/`, only
  path deps changed); the core binary took the engine's CLI commands with a mechanical split of the old CLI
  (brace-, string- and paren-aware; first attempt mis-cut multi-line signatures). Engine code untouched = identity is
  checkable.
- **The SDK server takes the engine through the existing `Backend` trait** (optional features default to
  unsupported); `contract::run` adds `/health` (loading stage), `/capabilities`, `/metrics`.
- **Verification set, all must pass before speed work resumes:** logits byte-identical to the pre-port binary on the
  KL cases (keep the old binary until this passes), speculative decode identical, request matrix through the shell,
  owner's benchmark through the shell within noise, a real client (Pi), prompt-cache test.
- **The shell must pass through every endpoint the old server offered** (llama.cpp extras, raw completions) and
  report context length in `/v1/models`; the request matrix through the shell caught both gaps.
- Retire old launch scripts by turning them into forwarders to the new launcher so old experiment scripts still run.
