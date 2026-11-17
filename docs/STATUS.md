# STATUS

> Live state of Bespoke development (DESIGN §9a). Current state only; history lives in git, `docs/WORKLOG.md` and the
> module LOG.md files. Rewritten 2026-11-16 with the new workplan.

**Updated:** 2026-11-17. Plan: `docs/WORKPLAN.md` (VENE engine only; old plan in `docs/archive/`).

## Now

Model fixed: unsloth UD-IQ3_XXS GGUF in the VENE core, bundle `configs/shell-vene-gguf.toml` (KV q8, 256k context,
CPU expert tier, MTP, lossless n-gram table on disk + 500 MiB hot set). Goal: parity with Strata on the same quant, then
+10 %, on decode, prefill, and both at depth (32k / 64k / 128k / 200k).

2026-11-17: WORKPLAN A-S (owner: port Strata's whole decode MoE pipeline, verify stage by stage; then "reach parity").
Ported and measured (cuda L-172..L-178): Strata's MoE pipeline, decode cache policy, sized slots, 4-row expert
chunks, its router layout, its dense drafter attention; an in-run A/B harness (BESPOKE_AB) because VENE drifts 5-10 %
between runs. Sampled served now dec8k 11.6-11.9 / dec32k 12.2-12.6 ms/token vs Strata 10.48 / 10.53 (was 12.2 /
12.2). Gap = per-row verify cost (T1 near level; ~4.9 vs ~3.7 ms per extra row) and drafter calibration (our drafter
proposes more, lower-accepted drafts). Next: A-S7 per-row costs (Strata's unprofiled overlaps), drafter quality
(A1 / draft head precision).

## Numbers (matched scripts, same quant, 2026-11-16)

| | Strata | Bespoke |
|---|---|---|
| decode (dec8k / dec32k mean) | 10.65 ms/token (~94 t/s) | ~12.2 ms/token (~82 t/s) |
| prefill 8k | ~2,520 tok/s | ~2,350-2,440 |
| prefill 32k | ~2,817 tok/s | ~2,480-2,560 |

Depth (64k-200k): not yet measured on the GGUF core (M1).

## Out of scope (owner, 2026-11-16)

Cherry (built by another agent), Bespoke-Harness, quant choice. Web UI: after the core work.

## Requests to the owner

- The canonical repo on VENE is a non-bare checkout; pushes fail whenever someone has uncommitted edits there.
  Workaround in use: each session builds in its own worktree (HANDOFF §9). Making it bare is still an option.
- `/mnt/chonker` (NTFS via ntfs-3g) took damage from a hard power-off on 2026-11-07; when convenient `chkdsk /f`
  from Windows. Bespoke's repo is intact.
- `/mnt/barbara/bespoke/models/flash-next-ngram-q8/` (54.4 GB, rejected Q8_0 n-gram table) can be deleted — say so.

## Decisions changed on evidence (for review)

- 2026-11-16 (owner): copy Strata's whole mechanism, not single knobs (a transplanted knob that makes us slower means
  we copied it wrong).
- 2026-11-15/16 (owner): n-gram table lossless and on disk; only a ≤ 500 MiB hot set in memory (L-160 / L-161).
- 2026-11-14 (owner): GGUF pivot; context 256k native RoPE; KV q8.
