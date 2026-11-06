# SPEC: oracle (numerical fidelity)

> Input artifact (DESIGN §5.4a).

**Version:** 1 · **Status:** adopted · **Owner review:** pending

## Purpose

Score candidate logits against reference logits so every backend change can be gated on fidelity (DESIGN §5.1).

## Scope

- **Bundle(s):** all. First use: `vene` / Qwen3.8-Flash-Next.
- **Device / API:** CPU, any x86-64 Linux host.
- **Architecture:** model-independent (logit sets + token corpus + valid vocabulary).
- **Shapes:** `[positions, vocab]` row-major little-endian f32 per case (published Flash-Next layout).
- **Batch buckets:** n/a.

## Interface

| Name | Direction | Dtype | Shape | Layout | Owner / lifetime |
|---|---|---|---|---|---|
| reference dir | in | f32 | per case `[positions, vocab]` | `manifest.json` + `<case>.f32` | read-only, mmapped |
| candidate dir | in | f32 | same | same | read-only, mmapped |
| inputs | in | json | `cases[{id, token_ids, positions?}]` | `all-cases.json` | read-only |
| vocab | in | json | `valid_token_ids` sorted unique | `vocab.json` | read-only |
| report | out | json | per case + all rows | see `bespoke eval kl --output` | written once |

## Correctness

- **Definition:** KL(softmax(ref) ‖ softmax(cand)) at temperature 1 over the valid vocabulary, f64 normalization and
  accumulation from raw f32 logits, clamped at 0. Top-1 = equal first argmax. EAR = Σ min(p, q) over the valid vocab.
  Next-token NLL of both sides where the next token exists. Quantiles = numpy "linear".
- **Tolerances:** per-position KL within 1e-10 of the set's own `compare.py`; top-1 identical.
- **Determinism:** rows scored in parallel, results aggregated in row order: same output on every run.
- **Adversarial checks:** manifest/file size consistency, non-finite counts, token-id hash vs corpus, positions match.

## Performance

- **Targets:** faster than `compare.py` on the same data.
- **Roofline ceiling:** reading both f32 sets once (I/O-bound).
- **Measured how:** wall time on `vene`, 9 short cases (3,135 positions).

## Constraints

- **Memory:** mmapped, O(vocab) per worker thread.
- **Licence:** Apache-2.0, no ported code.
- **Dependencies:** serde, memmap2, rayon, sha2.

## Out of scope

- Hidden-state + head formats (phaedawg / malaiwah) and top-k + tail formats (hipfire): added when needed.

## Version history

| Version | Date | Change | Why |
|---|---|---|---|
| 1 | 2026-11-06 | initial | M0 step 1 |
