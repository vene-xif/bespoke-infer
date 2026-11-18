# STATUS

> Live state of Bespoke development (DESIGN §9a). Current state only; history lives in git, `docs/WORKLOG.md` and the
> module LOG.md files. Rewritten 2026-11-16 with the new workplan.

**Updated:** 2026-11-18. Plan: `docs/WORKPLAN.md` (VENE engine only; old plan in `docs/archive/`).

## Now

Model fixed: unsloth UD-IQ3_XXS GGUF in the VENE core, bundle `configs/shell-vene-gguf.toml` (KV q8, 256k context,
CPU expert tier, MTP, lossless n-gram table on disk + 455 MiB Huffman hot set). Goal: parity with Strata on the same
quant, then +10 %, on decode, prefill, and both at depth.

2026-11-18 (cuda L-199..L-202): prefill kernels −1.4 s at pf32k since L-196 (HC GEMM tiles / split, GDN norm fused
into the scan, per-layer f16 weights, int8 attention codes by byte permute, narrow / under-filled hg7 launches on
128-wide tiles). A failed startup warm-up (OOM from the new weight copies) had voided one gate; fixed. Decode: at equal
window width our windows now cost what Strata's do; the remaining decode difference is tokens per window (text +
draft length). Next: pf32k (HC down GEMM vs cuBLAS, GDN prep, conversions), then decode tokens/window.

## Numbers (gate g11, depth.sh h2h interleaved, seeds 11 / 22 × 2, 2026-11-18)

| | Strata | Bespoke |
|---|---|---|
| prefill 8k / 32k | 2,012 / 2,561 tok/s | 2,327 / 2,529 (+16 / −1.3 %) |
| prefill 128k / 256k | 2,437 / 2,249 tok/s | 2,456 / 2,164 (+0.8 / −3.8 %; 256k OOM in 2 of 6 runs) |
| sampled decode 8k / 32k | 10.96 / 10.75 ms/token | 10.98 / 11.43 (0 / +6 %) |
| sampled decode 128k / 256k | 11.34 / 12.01 ms/token | 12.48 / 12.62 (+10 / +5 %) |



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
