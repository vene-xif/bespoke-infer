# Core recipe (playbook)

How to build a Bespoke core for a (machine, model) pair. Draft, written while building the first skeleton core
(Qwen3.5-0.8B on cherry, Vulkan; DESIGN 1b.3). Steps are refined as we go; mechanical steps get automated later
(DESIGN 1b). Each step will point to its technique-library categories (`docs/techniques/`).

## Step 1: bootstrap — correct first, fast later (owner, 2026-11-08)

The general core bootstrapping protocol:

1. **Get the architecture running at all, against a known implementation.** Pick a trusted reference (normally the
   official HF `transformers` code, on CPU in a project venv) and generate **reference logits** for a fixed prompt set
   (prose, code, chat-templated; ~10 short prompts).
2. **Save everything for full reproduction:** the prompts, the reference logits, the exact reference versions
   (transformers / torch / checkpoint hash), and the script that produced them. Future implementations of the same
   architecture reuse this set instead of regenerating it.
3. **Prove the GPU core correct:** KL vs the reference logits (`bespoke eval kl`) at the level the precision allows
   (f16 vs bf16: ~1e-4 or lower) and identical greedy continuations for the first ~50 tokens.
4. **Only then optimize.** Every optimization after this is measured against the same references (correctness first,
   then speed) and is a ledger toggle.

**Where reference sets live:** prompts, the generating script and a manifest (versions + content hashes) in git
(`refs/<model>/`); full f32 logits (exact KL, ~1 MB per position at a 248k vocab) on disk under
`/mnt/barbara/bespoke/refs/<model>/` on VENE, copied to the machine building the core; bundles reference them by hash.
The reproduction steps are what matter; publishing the logits as a dataset is optional, later.

**Bootstrap milestones (in order, each runnable on its own):**

1. Reference set (venv, script, prompts, logits).
2. `core forward`: tokenize a prompt, run the GPU forward pass, dump logits. Done when KL passes vs the references.
   No server yet.
3. `core generate`: greedy and sampled decode with KV / recurrent state; matches the reference's greedy continuations.
4. `core serve`: the contract endpoint (`/v1/chat/completions`, `/health`, `/capabilities`) with the chat template;
   tested with curl and Pi.

When these are done and proven for a core/model, the real implementation (optimization) starts from a known-good
point.
