# Bespoke-Harness Agent Instructions

Read `CLAUDE.md` and `DESIGN.md` in this directory first.

<!-- SIREN block. Append verbatim to the project's AGENTS.md (and CLAUDE.md if used). -->

## Documentation — SIREN (mandatory)

This project uses a SIREN decision log at `decisions-SIREN/`.

**Before making any change:** read `decisions-SIREN/index.md`. It lists active issues, resolved decisions, and which domain file holds the detail. Do not re-investigate a problem listed as RESOLVED. Do not re-propose an idea listed as REJECTED. If your conclusion contradicts a RESOLVED entry, that entry wins until you measure evidence that overturns it — then RETRACT it per the retraction rules, never silently override.

**After making a change:** add a dated entry (`## YYYY-MM-DD: title`, Problem / Fix / Why / Commit) to the right `current/<domain>.md`, newest first, and add a one-line summary to the Resolved list in `index.md`. Update active-issue rows the moment their state changes. The live-doc mandate: record a verified fact when it is verified, not at session end.

Files: `index.md` = index + active issues · `current/<domain>.md` = decisions · `archive/` = history · `SIREN.md` = this project's operating rules.
