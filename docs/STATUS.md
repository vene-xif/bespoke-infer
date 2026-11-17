# STATUS

> Live state of Bespoke development (DESIGN §9a). Current state only; history lives in git, `docs/WORKLOG.md` and the
> module LOG.md files. Rewritten 2026-11-16 with the new workplan.

**Updated:** 2026-11-17. Plan: `docs/WORKPLAN.md` (VENE engine only; old plan in `docs/archive/`).

## Now

Model fixed: unsloth UD-IQ3_XXS GGUF in the VENE core, bundle `configs/shell-vene-gguf.toml` (KV q8, 256k context,
CPU expert tier, MTP, lossless n-gram table on disk + 500 MiB hot set). Goal: parity with Strata on the same quant, then
+10 %, on decode, prefill, and both at depth (32k / 64k / 128k / 200k).

2026-11-17: WORKPLAN A-S (owner: port Strata's whole decode MoE pipeline, verify stage by stage). Pipeline, decode cache
policy and sized slots ported (opt-in, cuda L-172..L-174); fixed-width windows now within 13-34 % of Strata per width
(was more), served level with our default. Open: Strata's sm_86 default switches outside the MoE (A-S6: SIDE_MIXER,
ATTN_DAILY, GR_UP75, QSA_ROWS — the ~6 ms per T5 window outside the MoE), the MoE stage gaps (A-S7), greedy
comparisons (A-S8).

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
