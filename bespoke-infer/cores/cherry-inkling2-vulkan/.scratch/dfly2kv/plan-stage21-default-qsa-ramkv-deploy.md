# Stage 21 (`L-021`) — Default deploy: QSA + host-RAM KV + Intuit DSpark + winning `L-020b` KV recipe

Scope: `bespoke-infer/cores/cherry-inkling2-vulkan/src/{main.rs,serve.rs}`,
`bespoke-infer/configs/shell-cherry-inkling2.toml`, `/home/vene/.local/bin/inkling2_bespoke`.
Written read-only from the 2026-11-28 tree; no GPU, `cargo`, `git`, or repository edits were used.
`<WINNING_RECIPE>` is the literal placeholder to be substituted with the measured `L-020b` `CHERRY_KV` recipe
(e.g. `q6_0/kvarn5/kvarn4;swa=q8_0;tail=...`); do NOT substitute it with `balanced` by guesswork.

Deployment target: cherry, RX 6900 XT PCI `03:00.0`, shell `:8088`, core `127.0.0.1:8098`,
`CHERRY_RESERVE_MIB=768`, model `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`,
HF dir `/mnt/dura/models/inkling2/hf`, QSA indexer
`/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin`, Intuit drafter
`/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf`, mmproj
`/mnt/dura/models/inkling2/mmproj-Inkling-2-Mini-Q8_0.gguf`.

---

## 0. Audit findings / gotchas (read first)

1. **`--qsa` and `--ram-kv` are global CLI args, not `serve` args.** `main.rs:10-29` declares them on `Cli`
   before `#[command(subcommand)]`; they set `CHERRY_QSA` / `CHERRY_RAM_KV` at `main.rs:276-281`. They MUST be
   placed **before** `serve` in the config command array; after `serve` clap rejects them.
2. **`--ram-kv` hard-requires `--qsa`.** `engine.rs:985-986`:
   `ensure!(!ram_kv || qsa_spec.is_some(), "CHERRY_RAM_KV needs --qsa <indexer> ...")`.
   `CHERRY_QSA` is also mutually exclusive with `CHERRY_SPARSE` (`engine.rs:953-954`); the config must not set
   `CHERRY_SPARSE`.
3. **`--draft` + `--ram-kv` + KVarN is a documented no-op, and the API still advertises speculation.**
   `serve.rs:233-235` prints `[serve] --draft ignored on a KVarN KV pool ...` and skips every speculative bucket,
   but `main.rs:640` sets `features.speculation = spec_w > 0` from CLI alone. With a KVarN `<WINNING_RECIPE>` a
   client sees `"speculation": true` and zero accepted drafts. **Fix required (§1.1)** before deploy.
4. **A disarmed QSA slot is a hard error under `--ram-kv`, not a slow path.** `engine.rs:2341-2345` refuses any
   pass with `qsa == false` when the pool is host-resident. `run_cb` disarms a slot on non-contiguous rows,
   frontier mismatch, >8 runs, cold attach / fork / takeover / unpark (`engine.rs:2671-2700`, and
   `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md:137-152`). The e2e suite exercises prefix reuse and forks
   (`tools/e2e_stress.py:6-10, 320-336`), so this is the highest-risk deploy gate: see §4.3 for the exact
   diagnostic and the required fix if it trips.
5. **QSA arming must agree with the indexer gate.** `engine.rs:1794-1801` refuses the indexer append for
   `tail_cap != 0` or `spec >= 12`, while `run_cb` arms independently — fixed in Stage 20a4 (see the companion
   plan). Do not ship Stage 21 on a binary predating that fix if `<WINNING_RECIPE>` contains KVarN.
6. **mmproj default works without a flag.** `main.rs:619-633` resolves
   `mmproj-Inkling-2-Mini-Q8_0.gguf` next to `--model`; the config must NOT pass `--no-mmproj`, or vision 6/6
   and e2e vision checks fail.
7. `deploy/install.sh` copies the config into `/mnt/dura/inkling/shell-cherry-inkling2.toml` (`install.sh:12`),
   and `inkling2_bespoke` reads that copy, not the repo file. Both must be updated and the config re-copied.
   Never use `pkill -f` / broad `rm`: `inkling2_bespoke:33-64` already restricts kills to PIDs whose
   `/proc/<pid>/exe` resolves to the two deployed binaries.

## 1. Code gaps to close before deployment

### 1.1 `src/main.rs` — advertise speculation only when serve will actually run it

In `Cmd::Serve` (`main.rs:610-672`), immediately after the `CHERRY_KV` / `CHERRY_KV_TAIL` env setup and before
constructing `CoreInfo` (`:634`):

```rust
let kvarn_recipe = bespoke_cherry_inkling2::engine::KvCfg::from_env()
    .map(|c| c.kvarn())
    .unwrap_or(false);
```

(`KvCfg::from_env()` and `KvCfg::kvarn()` are public: `engine.rs:233,349`.) Change `main.rs:640`:

```rust
features: serde_json::json!({"tools": true, "thinking": true, "streaming": true,
    "logprobs": true,
    "speculation": spec_w > 0 && !kvarn_recipe,
    "tokenize": true, "raw_completion": true, "vision": mmproj.is_some()}),
```

Add one boot log (next to `:660-669`):
`eprintln!("[serve] KV recipe <{}>, qsa {}, ram-kv {}, speculation {}", kv, cli.qsa.is_some(), cli.ram_kv, spec_w > 0 && !kvarn_recipe);`
(clone `cli.qsa` / `cli.ram_kv` before the `move` closure at `:645`, or compute booleans at `:610`).

### 1.2 `src/serve.rs` — no other change required for the three flags

- `--draft` (Intuit) still flows through `main.rs:617-618` → `Engine::new_draft/new_mm` (`:647-651`) →
  `serve::worker` (`:671`); the `spec=1/2` buckets at `serve.rs:236-252` compile at warmup for non-KVarN pools.
- Do not remove the KVarN refusal at `serve.rs:233-235`; it is the L-020a guard backed by
  `kernel-kb/deadends.md` (verify-vs-plain logit drift up to 0.28).
- No `serve.rs` change for `--qsa`/`--ram-kv`: they are consumed at engine construction via env. If §4.3 fails,
  the fix belongs in `engine.rs`/`kv.rs` state-move handling, not in serve scheduling (see §4.3).

### 1.3 `deploy/install.sh` — no edit

It already rebuilds both binaries and copies the updated config (`:5-12`). Run it once after §1.1 lands.

## 2. Exact config edit — `bespoke-infer/configs/shell-cherry-inkling2.toml`

Replace the `command` array (`:20-26`) with (flags before `serve`; `<WINNING_RECIPE>` literal until filled):

```toml
command = ["/mnt/dura/inkling/bin/cherry-inkling2-vulkan",
           "--model", "/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf",
           "--device", "03:00.0",
           "--qsa", "/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin",
           "--ram-kv",
           "serve", "--addr", "127.0.0.1:{port}", "--name", "{name}", "--hf", "/mnt/dura/models/inkling2/hf",
           "--slots", "2", "--ctx", "262144", "--kv", "<WINNING_RECIPE>",
           "--state-slots", "32", "--host-pages", "4096",
           "--draft", "/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf", "--draft-max", "3"]
```

`[core.env]` (`:29-31`): add `CHERRY_KV = "<WINNING_RECIPE>"` before `CHERRY_RESERVE_MIB`; keep
`RUST_LIB_BACKTRACE = "1"`, `CHERRY_RESERVE_MIB = "768"`; do **not** add `CHERRY_SPARSE`, `CHERRY_NO_SPEC`, or
`--no-mmproj`. Update the header comment (`:1-10`) to state QSA + pinned host KV + Intuit drafter and the
`<WINNING_RECIPE>` default (replace the stale "kv recipe `balanced`, L-008" line).

## 3. Exact launcher edit — `/home/vene/.local/bin/inkling2_bespoke`

1. Header (`:7`): `Model ... (256k ctx, balanced KV)` → `(256k ctx, <WINNING_RECIPE> KV, QSA + pinned host KV)`.
2. After `PORT=...` (`:23`) add:

```bash
# Default KV recipe for direct core subcommands; `serve` takes its authoritative value from --kv in the config.
export CHERRY_KV="${CHERRY_KV:-<WINNING_RECIPE>}"
```

3. In `status)` (`:73-77`), after `/v1/models`, print the deployed recipe plus VRAM used/free:

```bash
  printf 'KV recipe: %s\n' "$(grep -o -- '--kv", "[^"]*"' "${CONFIG}" | tail -1 || true)"
  cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used 2>/dev/null || true
```

4. Leave `stop_all()` (`:43-64`) untouched — it is the safety invariant protecting
   `/mnt/dura/inkling/lkg-L013/`. Do not add `rm -rf`, `pkill -f`, or wildcard copies anywhere in the script.

## 4. Verification checklist

Set once in the executing shell (adjust the token corpus dir to whatever L-020a3 used; do **not** read or
write `/mnt/dura/inkling/lkg-L013/`):

```bash
BIN=/mnt/dura/inkling/bin/cherry-inkling2-vulkan
QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin
DRAFT=/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf
TOKENS=<TOKENS_DIR>/ref/long.tokens
DEEP=<TOKENS_DIR>/g2/deep131072.tokens
export CHERRY_RESERVE_MIB=768
```

### 4.1 Pre-deploy gates (before `install.sh`; on the freshly built binary)

| Gate | Command | Pass criterion |
|---|---|---|
| Kernel selftests | `CHERRY_KV=<WINNING_RECIPE> "$BIN" selftest --device 03:00.0` | 0 `FAIL`; KVarN + mixed spec cases 0 mismatches |
| Vision 6/6 | `CHERRY_KV=<WINNING_RECIPE> "$BIN" selftest --device 03:00.0 --filter vision` | all six `vision ... ok`, cos ≥ golden floor, 0 FAIL |
| Spec widths | `CHERRY_KV=balanced "$BIN" spec-check "$TOKENS" --widths 0,1,2,3,4,7 --draft "$DRAFT"` | 0 mismatches, max \|dlogit\| 0 (KVarN recipe: expected refusal + serve log, not FAIL) |
| Multi-turn spec | `CHERRY_KV=balanced "$BIN" spec-mt "$DEEP" --draft "$DRAFT" --width 3` | PASS, 0 mismatches, worst resumed/fresh ratio ≥ 0.50 |
| State moves | `CHERRY_KV=<WINNING_RECIPE> "$BIN" state-check "$TOKENS"` | 8/8 bit-identical |
| Park | `CHERRY_KV=<WINNING_RECIPE> "$BIN" park-check "$TOKENS" --ctx 2048,16384` | 12/12 bit-identical |
| QSA numerical (20a4) | `CHERRY_KV=<WINNING_RECIPE> "$BIN" --qsa "$QSA" sparse-probe "$TOKENS" --prompt 8192 --steps 16 --modes dense,qsa --out /tmp/l021-probe` | all-selected bit-identical; trained K=512 KL/top-1 within the L-017b envelope |
| Host speed (20a4) | `CHERRY_KV=<WINNING_RECIPE> "$BIN" --qsa "$QSA" --ram-kv bench-ram 131072 --steps 24 --warm 4` | no device loss; ms/step within 15 % of L-017b host row |

Run QSA/host gates on a binary that includes Stage 20a4. If `<WINNING_RECIPE>` is KVarN and Stage 20a4 is not
present, stop — the host pool would be read densely.

### 4.2 Deploy

```bash
bash bespoke-infer/cores/cherry-inkling2-vulkan/deploy/install.sh   # rebuild + copy config
inkling2_bespoke start                                             # stop_all, then bespoke-shell <config>
curl -sf http://127.0.0.1:8088/health
curl -sf http://127.0.0.1:8088/v1/models | python3 -m json.tool
```

Pass: shell healthy, core log shows `qsa: ... inkling2-qsa-indexer-v3t.bin`, `ram-kv: KV pool pinned in host
RAM, VRAM freed: ... MiB`, `KV recipe <...>, qsa true, ram-kv true, speculation <true|false>` (false only for
KVarN), no `CHERRY_SPARSE` mutual-exclusion error, no `only QSA-masked passes may run` line at boot.
If `<WINNING_RECIPE>` is KVarN, also require `[serve] --draft ignored on a KVarN KV pool` and
`"speculation": false` in `/v1/models` — that is the intended state, not a regression.

### 4.3 Live 54-check suite and the disarm risk

```bash
python3 bespoke-infer/cores/cherry-inkling2-vulkan/tools/e2e_stress.py
```

Pass: 54/54 `PASS`, exit 0 (all ten L-013 categories, including vision, prefix reuse/forks, >slots storm,
reserve audit). Watch `/mnt/dura/inkling/shell-logs/core-inkling-2-mini.log` during the run.

If any job fails with `the KV pool is host-resident (L-017 Phase B): only QSA-masked passes may run`, the
trigger is a disarmed slot (finding 4), not a kernel bug. Required fix: in `engine.rs:2671-2700`, stop treating a
cold attach / fork / unpark of a nonempty sequence as a dense pass — re-arm by advancing
`qsa_frontier[res]` and clearing `qsa_disarmed[res]` only after rebuilding that slot's indexer `kc` from the
restored token prefix (a single ≤1024-row `qsa_k` replay via the existing sliced KB/KT dispatches at
`engine.rs:1812-1824`), and call it from the corresponding `Kv` state-move path. Do not weaken the
`segment_cb` refusal (that would reintroduce O(depth²) PCIe reads). Re-run §4.1 QSA gates + §4.3 afterward.

### 4.4 VRAM and live 32k/131k speed

VRAM (must hold ≥768 MiB free for the desktop throughout the stress run; the e2e reserve audit also checks it):

```bash
cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used
cat /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_total
```

Live generation speed (prompt sized to ~32k / ~131k tokens via repeated text; completion counted from API usage):

```bash
python3 - <<'PY'
import json, time, urllib.request
for n in (32_000, 131_000):
    body = json.dumps({"model":"inkling-2-mini",
        "messages":[{"role":"user","content":"word "*n + "Reply with one word."}],
        "max_tokens":32,"temperature":0}).encode()
    req = urllib.request.Request("http://127.0.0.1:8088/v1/chat/completions", body,
                                 {"Content-Type":"application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r: out = json.load(r)
    dt = time.perf_counter() - t
    tok = out["usage"]["completion_tokens"]
    print(f"live {n}: {dt:.2f}s, {tok} tok, {tok/dt:.1f} tok/s")
PY
```

Record both rows plus the offline `bench-depth --depths 32768,131072 --steps 16` and `bench-ram` numbers from
§4.1 in `engine/LOG.md` under `L-021`. Accept: no 5xx, no device loss, decode tok/s within 15 % of the L-020a4
paired table at equal depth, VRAM free ≥768 MiB.

### 4.5 Safety / cleanup

- Never write to, delete from, or `git clean` under `/mnt/dura/inkling/lkg-L013/`.
- `inkling2_bespoke stop` only (uses exe-validated PIDs); never `pkill -f cherry-inkling2` or `killall`.
- Final health check after all tests: `curl -sf http://127.0.0.1:8088/health` → 200, and
  `inkling2_bespoke status` shows the recipe, `/v1/models`, and VRAM.
- Append the outcome (54/54, spec/state/park/vision results, speed table, VRAM, any disarm event) to
  `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` as `L-021`; update the `docs/WORKPLAN.md` done row
  only after every gate above passes.

## 5. Execution order

1. §1.1 (`main.rs` speculation flag) → `cargo build --release` via `install.sh` (§4.2 deploy step).
2. §2 config + §3 launcher edits; re-copy config with `install.sh` if the build step was done earlier.
3. §4.1 pre-deploy gates → §4.2 deploy → §4.3 54-check → §4.4 VRAM + speed → §4.5 LOG.
