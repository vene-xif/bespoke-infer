# Bespoke-Harness Design

## 1. Purpose

Bespoke-Harness is a local-first, flow-oriented coding workbench and agent harness. It solves two coupled problems:

1. **Human problem (Vibe-Coding vs. Friction):** Current text-only chat harnesses force a bad trade-off. Either the AI writes everything behind a text log and the user loses comprehension of their own codebase, or the user does everything manually and drowns in lookup and boilerplate friction. Bespoke-Harness removes useless friction (file hunting, call-graph tracing, API lookup, boilerplate) while teeing up desirable friction (core logic, state transitions, architectural trade-offs) directly under the user's cursor.
2. **Model problem (Harness Drift on Local Models):** General-purpose harnesses change prompts and tool schemas upstream, breaking pinned local models. Bespoke-Harness tunes its prompt layout, tool presentation, and sampling defaults per model against a failure-derived eval suite, then seals the configuration inside the bundle.

---

## 2. Core Interaction Model

### 2.1 Fractal Zoom (No Global AI Modes)

There are no global AI difficulty or autonomy modes to switch. A mode bar forces the user to play traffic cop before every action.

Instead, **zoom is spatial and lives in the artifact tree itself**:

- Every task, plan, or explanation is a foldable hierarchy (an outliner / fractal tree of detail).
- **Acting on a high node** (folding closed, pressing execute/apply at the top level) delegates the whole subtree to the agent.
- **Unfolding a branch** (`zo` / `l` / `Enter`) splits the node into **Plumbing blocks** (collapsed by default) and **Crux blocks** (the 1–3 core decisions or tricky logic blocks).
- **Unfolding a single line or expression** opens an inline **Loupe card** directly below that line: definition of terms, concrete worked example, data shape transformation, and caller trace.

The user controls autonomy and teaching depth with the same two operations everywhere: **unfold deeper** or **act at the current level**.

### 2.2 Vim Verb-Noun Grammar

Interaction uses deterministic Vim grammar rather than mouse menus or prose chat commands:

- **Fold / Zoom verbs (`z` family):**
  - `zo` / `zc`: unfold / fold one level of detail at the cursor (task step, Crux block, or inline Loupe card).
  - `zR` / `zM`: unfold all / fold all.
- **AI Operator verbs (`g` family — work with any Vim motion, text object, or visual selection):**
  - `ga` (*go ask / unpack*): unfold an inline Loupe explanation for the target (`gal` = current line, `gaf` = enclosing function via Treesitter, visual + `ga` = selection).
  - `gc` (*go crux / stage*): stage a structured refactor or implementation plan for the target, separating plumbing from crux decisions (`gcf` = current function).
  - `gx` (*go execute / auto*): execute or auto-complete the node/block under the cursor at its current zoom altitude.
- **Tiling WM Chords (`Space` leader / `Alt` chords):**
  - Deterministic, always-active hotkeys to focus panes, toggle the 2D project map, open the quick-ask bar at cursor, or jump to the terminal.

### 2.3 Two-Way Visual Stage & Live Tool Radar

Text logs hide what the agent is doing. Bespoke-Harness splits tools into two planes:

1. **World Tools (`read`, `search`, `patch`, `bash`):** Touch the filesystem and shell. Every world tool execution emits a real-time spatial event onto the visual stage. When the agent reads or searches files, the nodes on the 2D project map light up, trace call edges, and highlight the inspected line ranges.
2. **Viewport Tools (`stage_crux_tree`, `render_graph`, `stage_loupe`, `show_diff`):** Manipulate the user's screen to teach, map territory, or stage decisions. The stage is two-way: accepting/rejecting a hunk or selecting a graph node with a keystroke sends structured state back to the agent (replacing paragraphs of corrective prose) and teleports the editor cursor to that exact file and line.

### 2.4 Shared Retina (Tail-Injected Viewport Telemetry)

The user never wastes words explaining what file, function, or line they are looking at.

Every turn automatically captures a structured **Viewport Snapshot** from the editor and stage:
- Active buffer path and cursor `(row, col)`
- Enclosing Treesitter scope (function / struct / impl)
- Exact visible line window (`w0` to `w$`)
- Active visual selection or highlighted stage node
- Recent 2-minute navigation trail (buffers and jump list)
- Currently unfolded tree nodes

**KV-Cache Rule:** To preserve exact prefix reuse in Bespoke-Infer, the system prompt, tool schemas, and pinned project context stay in a canonical, immutable prefix at the start of the conversation. The dynamic Viewport Snapshot is injected strictly at the **tail** of the message list, attached to the latest user action.

---

## 3. System Architecture

### 3.1 Single-Window Hybrid Tiling Shell

Rather than rebuilding Vim or settling for an ASCII-only TUI, the workspace is a single graphical window (local webview / chromeless app window) divided into tiled panes connected to a local Python daemon:

1. **Editor Pane — Embedded Real Neovim:**
   - Runs the user's actual `nvim` binary inside an embedded GPU-accelerated terminal tile (`xterm.js` + local PTY) linked to the Python daemon over Neovim's msgpack-RPC socket (`pynvim`).
   - Uses native Neovim **extmarks and virtual lines** (`nvim_buf_set_extmark`) to render inline Loupe cards and unfolded Crux steps directly between code lines without dirtying the file buffer.
   - Uses a tiny Lua bootstrap to register `ga`, `gc`, `gx` as native Neovim operator-pending functions (`operatorfunc`) and stream cursor/viewport telemetry to the daemon.
2. **Stage Pane — 2D HTML/SVG/Canvas Workbench:**
   - Driven over WebSocket by the Python daemon and navigable with keyboard bindings (`h/j/k/l`, `zo/zc`, `Enter`).
   - Renders the **Live Tool Radar** (project graph with real-time agent footprints), the **Fractal Task/Crux Tree**, side-by-side interactive hunk staging, and LLM-generated SVG/Canvas diagrams.
3. **Terminal Pane:**
   - Always-accessible shell tile for direct commands, test runs, and REPLs.

### 3.2 Python Daemon Core

Written in strict, statically type-checked Python (`pydantic` + `pyright`, managed with `uv`):

- **State & Telemetry Bus:** Merges Neovim RPC state and 2D Stage events into the canonical session state and Viewport Snapshot.
- **Agent Loop & Tool Executor:** Speaks OpenAI `/v1/chat/completions` to Bespoke-Infer (or any compatible server like `llama-server`). Executes world tools and translates their footprints into Stage radar events.
- **Adapter & Tuning Engine:** Loads the pinned per-model adapter from the active bundle; runs grid/greedy search in tuning mode against the failure eval suite.

---

## 4. Boundary with Bespoke-Infer

- **Bespoke-Infer (Rust)** owns model weights, kernels, KV cache, prefix reuse, chat template rendering, grammar constraints, sampling, and parsing raw model output into OpenAI `reasoning_content` and `tool_calls`.
- **Bespoke-Harness (Python)** owns the workspace UI, Neovim RPC bridge, 2D Stage, prompt/tool content, canonical prefix ordering, tail telemetry injection, tool execution, and per-model adapter tuning.
