# SPEC: <module name>

> Input artifact (DESIGN §5.4a). The requirements this module starts from. Change only deliberately, and bump the
> version on every change. Every section is required. Write "none" rather than deleting a section.

**Version:** 1 · **Status:** draft | agreed · **Owner sign-off:** <date or pending>

## Purpose

<One sentence: what this module does and why it exists.>

## Scope

- **Bundle(s):** <e.g. vene / Qwen3.8-Flash-Next / EXL3 3.68bpw_h6_ng8>
- **Device / API:** <e.g. RTX 3090, sm_86, CUDA>
- **Architecture:** <model architecture and the layer types covered>
- **Shapes:** <exact dimensions compiled in>
- **Batch buckets:** <e.g. 1 / 2 / 4 / 8 tokens per step>

## Interface

| Name | Direction | Dtype | Shape | Layout | Owner / lifetime |
|---|---|---|---|---|---|
| | in / out / in-out | | | | |

<Preconditions, postconditions, and which stream/queue it runs on.>

## Correctness

- **Oracle cases:** <reference set, positions, shapes incl. edge shapes>
- **Tolerances:** <per output: max abs / rel error, KL bound, bit-exact where required>
- **Determinism:** <invariant to batch composition / step width / chunking? (DESIGN §4.6)>
- **Adversarial checks:** <randomized inputs, NaN/Inf, shapes off the test grid>

## Performance

- **Targets:** <e.g. ≤ X µs per call at bucket B; or ≥ Y % of roofline>
- **Roofline ceiling:** <bytes or FLOPs per call and the device peak they're judged against>
- **Measured how:** <workload, warm-up, repetitions, median, power limit>

## Constraints

- **Memory:** <VRAM / host budget>
- **Licence:** Apache-2.0 compatible only. Ported sources: <list + licence, or none>
- **Dependencies:** <other modules / scaffold APIs it relies on>

## Out of scope

- <explicitly excluded behaviour>

## Version history

| Version | Date | Change | Why |
|---|---|---|---|
| 1 | | initial | |
