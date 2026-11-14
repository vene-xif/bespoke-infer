# Architecture Decisions — Bespoke-Harness

## 2026-11-12: Hybrid Tiling Shell (Embedded Neovim + 2D HTML/SVG/Canvas Stage)

- **Problem:** A pure terminal TUI cannot render rich 2D call graphs, spatial tool radars, or interactive SVG/Canvas diagrams (which LLMs generate fluently). Conversely, building a custom code editor inside a web app sacrifices native Vim motions, Treesitter, and existing muscle memory.
- **Fix:** Use a single local graphical shell window that tiles (1) an embedded terminal (`xterm.js` + local PTY) running the user's real `nvim` binary connected to the Python daemon via `pynvim` msgpack-RPC, alongside (2) a keyboard-driven 2D HTML/SVG/Canvas Stage and (3) a persistent terminal pane. Use Neovim extmarks/virtual lines (`nvim_buf_set_extmark`) for inline code explanations and the 2D Stage for graphs, maps, and multi-file crux trees.
- **Why:** Combines 100% real Neovim ergonomics with full 2D graphical capabilities in one unified tiling workspace without alt-tabbing.

## 2026-11-12: Shared Retina with Tail-Injected Viewport Telemetry

- **Problem:** In standard harnesses, the user must manually describe what file, function, or line they are looking at. However, injecting dynamic cursor state at the top of the system prompt invalidates the backend's KV prefix cache on every cursor move.
- **Fix:** Query Neovim over RPC on every action for the active buffer, cursor `(row, col)`, visible line window (`w0..w$`), enclosing Treesitter node, and recent navigation trail. Keep the system prompt and tool schemas static at the prefix start, and inject the dynamic Viewport Snapshot at the tail of the prompt attached to the latest turn.
- **Why:** Gives the LLM complete situational awareness of the user's screen while preserving 100% exact KV prefix cache hits on Bespoke-Infer.

## 2026-11-12: Live Tool Radar (Spatial Tool Execution)

- **Problem:** Text-only tool logs (`[read_file] ...`) disconnect the user from what the agent is doing and prevent the user from building a spatial mental model of the codebase.
- **Fix:** Split tools into World Tools (`read`, `search`, `patch`, `bash`) and Viewport Tools (`stage_crux_tree`, `render_graph`, `stage_loupe`). Keep world tools fast and un-hobbled, but render their execution at display-time on the 2D Stage project map (lighting up visited file nodes, call edges, and read/edited line ranges).
- **Why:** Preserves fast agent execution while letting the human visually track the agent's traversal and state changes in real time.

## 2026-11-12: Fractal Zoom and Vim Verb-Noun Grammar over Global AI Modes

- **Problem:** Global AI autonomy/difficulty modes ("Gear 1..4") add cognitive overhead by forcing the user to decide which mode the tool should be in before acting, and "difficulty" labels create ego friction when stepping down to simpler explanations.
- **Fix:** Rejected global AI modes. Made zoom spatial: artifacts are foldable fractal trees where acting on a top node executes broadly (Macro), unfolding (`zo`/`zc`) exposes Plumbing vs. Crux blocks, and unfolding a single line opens an inline Loupe explanation. Bound interactions to native Vim operator-pending grammar (`ga` = ask/explain, `gc` = stage crux, `gx` = execute/auto) plus deterministic tiling WM chords.
- **Why:** Preserves continuous flow and muscle memory. The cursor's fold depth and the chosen Vim verb determine granularity and autonomy per action with zero mode-switching overhead.

## 2026-11-12: Harness Implementation Language (Typed Python via `uv`)

- **Problem:** Choosing between Rust (matching `bespoke-infer`) and Python for `bespoke-harness/`. The owner does not know Rust, and the harness is primarily UI/RPC glue, JSON transformation, and prompt/adapter tuning.
- **Fix:** Build `bespoke-harness/` in Python managed by `uv`, enforcing strict data schemas (`pydantic` / `dataclasses`) and static type checking (`pyright`).
- **Why:** Avoids borrow-checker friction on rapid UI and prompt iteration while preventing the untyped-dict rot of sprawling Python scripts.
