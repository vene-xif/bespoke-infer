# STATUS

> Live state of Bespoke development (DESIGN §9a). Current state only; history lives in git, `docs/WORKLOG.md` and the
> module LOG.md files. Rewritten 2026-11-16 with the new workplan.

**Updated:** 2026-11-20. Plan: `docs/WORKPLAN.md` (VENE engine only; old plan in `docs/archive/`).

## Now

Model fixed: unsloth UD-IQ3_XXS GGUF in the VENE core, bundle `configs/shell-vene-gguf.toml` (KV q8, 256k context,
CPU expert tier, MTP, lossless n-gram table on disk + 455 MiB Huffman hot set). Goal: parity with Strata on the same
quant, then +10 %, on decode, prefill, and both at depth.

2026-11-20 (cuda L-234..L-240): completed the neon optimization queue (#1 cold-256k prefill OOM fix, #2 CPU-tier
overhaul, #3 `qsa_select3` 2-pass bitonic + fp16 `block_keys` storage `BESPOKE_QSA_F16=1`, #4 `gdn_rows` 13→3 barrier
cut [deferred GDN `S` commit rejected: 32 vs 1,152 CTAs + spills], #5 Graph Hygiene [wired `.mlp.gate_sg.weight` +
dropped 48 duplicate tensors → +62 base resident experts, shared `gq_quant`, fused MTP HC + skipped dead MTP indexer],
#6 `gq_moe_guq` MLP fix). Prefill is +11..+39 % ahead of Strata at all depths (256k +20.9 %, zero OOMs); sampled
decode at 256k is ahead of Strata (+0.5 %, 11.67 vs 11.73 ms/t, down −5.9 % from g14's 12.40 ms/t). The remaining
32k/128k sampled decode gap (−5.1 % / −8.5 %) comes from wider sampled draft windows (1.9–2.1 d/r vs Strata's 1.2–1.6
d/r); re-calibrating the draft cutoff / max K on the new verify curve is the next lever.

**Hy4-Flash track (2026-11-20, active):** new core `vene-hy4-cuda` (Maya-M GGUF): KL vs Maya at its floor; prompt
1,181-1,213 tok/s at 8k, 1,092 at 32k (Maya 148); decode 25-29 tok/s (Maya ~13). Serving not wired yet. LOG H-001..H-010.

**aux1 Inkling 2 track (2026-11-23, new):** core `aux-inkling2-vulkan` (Inkling 2 Mini, unsloth UD-IQ3_XXS) on both
RX 580s, layer split at 12, elastic paged KV with prefix sharing, parking to host RAM, two pipelined microbatches,
8 concurrent sequences behind the OpenAI API. Quality within llama.cpp's own noise; decode 15 tok/s single, 34 tok/s
at 8 sequences; 245k-token KV pool (rotated 6-bit KV). Handoff: `docs/plans/aux-inkling2-core.md`.

## Numbers (gate g15, depth.sh h2h interleaved, seeds 11 / 22, 2026-11-20, LOG L-240)

| | Strata (g15) | Bespoke (g15) | Bespoke (g14, 2026-11-19) |
|---|---|---|---|
| prefill 8k / 32k | 1,904 / 2,596 tok/s | **2,645 / 3,052 (+38.9 / +17.6 %)** | 2,675 / 2,973 |
| prefill 128k / 256k | 2,543 / 2,344 tok/s | **2,829 / 2,834 (+11.2 / +20.9 %)** | 2,797 / 2,607 |
| sampled decode 8k / 32k | 10.08 / 10.20 ms/token | **10.24 / 10.74 (−1.6 / −5.1 %)** | 10.50 / 10.77 |
| sampled decode 128k / 256k | 11.62 / 11.73 ms/token | **12.70 / 11.67 (−8.5 / +0.5 %)** | 12.74 / 12.40 |



## Out of scope (owner, 2026-11-16)

Cherry (built by another agent), Bespoke-Harness, quant choice. Web UI: after the core work.

## Requests to the owner

- The canonical repo on VENE is a non-bare checkout; pushes fail whenever someone has uncommitted edits there.
  Workaround in use: each session builds in its own worktree (HANDOFF §9). Making it bare is still an option.
- `/mnt/chonker` (NTFS via ntfs-3g) took damage from a hard power-off on 2026-11-07; when convenient `chkdsk /f`
  from Windows. Bespoke's repo is intact.

## Decisions changed on evidence (for review)

- 2026-11-16 (owner): copy Strata's whole mechanism, not single knobs (a transplanted knob that makes us slower means
  we copied it wrong).
- 2026-11-15/16 (owner): n-gram table lossless and on disk; only a ≤ 500 MiB hot set in memory (L-160 / L-161).
- 2026-11-14 (owner): GGUF pivot; context 256k native RoPE; KV q8.
