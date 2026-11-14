# Index — Bespoke-Harness

## Active Issues
- MVP implementation (Python daemon + embedded Neovim RPC bridge + 2D Stage shell) — Status: ACTIVE | Symptom: Design settled, no runtime code written yet in `bespoke-harness/` | Cause: Greenfield component | Next step: Propose and build MVP slice 1 (daemon + Neovim RPC + Stage shell).

## Resolved
- 2026-11-12: Hybrid Tiling Shell (Embedded Neovim + 2D HTML/SVG/Canvas Stage) — Single graphical shell tiling real `nvim` (via PTY + msgpack-RPC) beside a keyboard-driven 2D web stage (see `current/architecture.md`).
- 2026-11-12: Shared Retina with Tail-Injected Viewport Telemetry — Every agent turn receives live Neovim/Stage viewport state at the message tail to preserve backend KV prefix caching (see `current/architecture.md`).
- 2026-11-12: Live Tool Radar (Spatial Tool Execution) — World tool calls animate on the 2D project map at display-time instead of scrolling past as text logs (see `current/architecture.md`).
- 2026-11-12: Fractal Zoom and Vim Verb-Noun Grammar over Global AI Modes — Dropped global Gear 1–4 mode switching in favor of spatial tree folding (`zo`/`zc`) and Vim AI operators (`ga`, `gc`, `gx`) (see `current/architecture.md`).
- 2026-11-12: Harness Implementation Language (Typed Python via `uv`) — Selected Python with Pydantic/pyright over Rust for rapid UI, RPC, and prompt-tuning iteration (see `current/architecture.md`).

## Domains
| File | Topic | Status |
|------|-------|--------|
| current/architecture.md | Core interaction model, UI shell, Neovim RPC bridge, telemetry, and language choices | ACTIVE |

## Neighbor Projects (do not duplicate)
- Bespoke-Infer: `/mnt/chonker/projects/bespoke/bespoke-infer` — Rust CUDA/Vulkan inference engine exposing the OpenAI-compatible HTTP API.
