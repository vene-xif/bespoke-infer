# SIREN Operating Rules — Bespoke-Harness

- **Language:** English only.
- **Scope:** `bespoke-harness/` only. Never modify `bespoke-infer/` from harness work; another agent owns `bespoke-infer/` and commits continuously. Coordinate only through the OpenAI-compatible HTTP contract (`docs/DESIGN.md` §7).
- **Environment:** Python managed exclusively via `uv` (`uv venv`, `uv run`). Never use `python3 -m venv` or global `pip`. Enforce strict typing (`pydantic` + `pyright`).
- **Live truth wins:** The live system (measured now) wins over the docs; after a conflict, fix the docs.
