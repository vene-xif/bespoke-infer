# Bespoke-Harness

The agent harness. See `../docs/DESIGN.md` §6 (harness) and §5 (factory) for the full picture.

## Why this exists

General-purpose harnesses (hermes-agent was the motivating case) are tuned one-size-fits-all and keep changing upstream. An unchanged model on an unchanged backend gradually gets worse: tool calls that used to work start failing and behavior drifts. Bespoke-Harness tunes itself to each model and then **stays pinned**.

## Rules for this component

- **The harness is the agent loop, not the engine.** It owns the agent loop, tool execution, session state, subagent orchestration, and per-model prompt content. It does **not** implement decoding tricks, caching, KV management, chat templates or tool-call parsing; those belong to Bespoke-Infer, which takes OpenAI chat messages plus `tools` and returns `tool_calls`.
- **Per-model adapters are interchangeable logic, not just config.** An adapter covers system-prompt variants, how many tools are exposed at once, tool description verbosity, few-shot examples, and sampling defaults. Template and tool-call-format variants live in the backend bundle; tuning may select among them.
- **Tuning mode** searches over adapter knobs against the eval suite, picks a winner, and pins it in the bundle. Start with greedy or grid search over a small discrete space; nothing fancier until that stops being enough.
- **The eval suite is made of real failures.** Log real sessions and turn every observed failure into a fixed, seeded, checkable test case. Keep a held-out split so tuning can't overfit. Prefer short deterministic tasks; evals run on slow hardware.
- **Keep the prompt layout stable** (system prompt, tool schemas, skills in a fixed canonical order at the start of the context) so the backend's prefix and disk caches hit. This is the harness's only contribution to caching: being a predictable client.
- **Backend-agnostic at the API boundary.** Talk to Bespoke-Infer through the defined API, and keep it usable against any OpenAI-compatible server (llama.cpp etc.). Backend-specific extras (cache-pinning hints) are optional capabilities, not requirements.

See `DESIGN.md` in this directory for the full workspace, UI, and interaction architecture.

<!-- SIREN block. Append verbatim to the project's AGENTS.md (and CLAUDE.md if used). -->

## Documentation — SIREN (mandatory)

This project uses a SIREN decision log at `decisions-SIREN/`.

**Before making any change:** read `decisions-SIREN/index.md`. It lists active issues, resolved decisions, and which domain file holds the detail. Do not re-investigate a problem listed as RESOLVED. Do not re-propose an idea listed as REJECTED. If your conclusion contradicts a RESOLVED entry, that entry wins until you measure evidence that overturns it — then RETRACT it per the retraction rules, never silently override.

**After making a change:** add a dated entry (`## YYYY-MM-DD: title`, Problem / Fix / Why / Commit) to the right `current/<domain>.md`, newest first, and add a one-line summary to the Resolved list in `index.md`. Update active-issue rows the moment their state changes. The live-doc mandate: record a verified fact when it is verified, not at session end.

Files: `index.md` = index + active issues · `current/<domain>.md` = decisions · `archive/` = history · `SIREN.md` = this project's operating rules.
