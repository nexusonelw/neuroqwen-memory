# NeuroQwen Memory

**A personal memory client that runs entirely on your own machine.**

No cloud. No API keys. No telemetry. No vector database. Your memories are a
file on your own disk, and the model that reads them is a file on your own disk.

[简体中文说明](README.zh-CN.md)

[![Release](https://img.shields.io/github/v/release/nexusonelw/neuroqwen-memory?include_prereleases&sort=semver)](https://github.com/nexusonelw/neuroqwen-memory/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%2014%2B%20Apple%20Silicon-black)](https://github.com/nexusonelw/neuroqwen-memory/releases)

---

## What it actually does differently

Almost every "chat with your notes" tool is a retrieval pipeline bolted onto a
frozen model: chunk the text, embed the chunks, store the vectors, search by
cosine similarity, paste the top-k winners back into the prompt. The model never
learns anything — it is handed a search result and asked to read it aloud.

NeuroQwen has **no retrieval pipeline at all**:

- **zero** embeddings
- **zero** vector store
- **zero** BM25 / keyword index
- **zero** top-k gate
- **zero** RAG prompt stuffing

Instead, a memory is written directly into the model's weights as a persistent
fast-weight matrix, grafted into its own attention layers — `PersistentGatedDeltaNet`
across the linear-attention layers, `PersistentSynapticAttention` /
`PersistentGemma4Attention` / `PersistentStandardAttention` across the full-attention
layers.

Recall is then **one forward pass**. There is no search step to go wrong, because
the upper layers' attention mass over the grafted synaptic field *is* the retrieval
signal. The model does not read a search result; it remembers.

This is why it is a *memory* client and not a *search* client. Memories accumulate,
consolidate, and decay in a substrate, rather than sitting in a database waiting to
be queried.

## Why fully local matters here

A memory client sees the parts of your life you would never paste into a chat box:
your notes, your journals, your source code, your correspondence. That is exactly
the data that should never leave the machine.

So it doesn't. NeuroQwen runs the model on-device through
[MLX](https://github.com/ml-explore/mlx) on Apple Silicon. There is no account, no
sign-in, no server to talk to, and no network call in the recall path. Model weights
are **never bundled** into the app — you point it at any local MLX model directory you
already have, and it keeps using that.

Your memory vault lives in exactly one place:

```
~/Library/Application Support/NeuroQwen/brain_state_v9/
```

Back that folder up and you have backed up everything. Delete it and nothing remains.

## Install (macOS, Apple Silicon)

Download the latest `NeuroQwen.dmg` from
[**Releases**](https://github.com/nexusonelw/neuroqwen-memory/releases), drag
`NeuroQwen.app` to `/Applications`, then clear the quarantine flag:

```bash
xattr -cr /Applications/NeuroQwen.app
```

That last step is required because the build is **ad-hoc signed, not notarised** —
there is no Apple Developer certificate behind this project, so Gatekeeper blocks it
on first launch until the flag is cleared. The command is doing nothing more than
removing the "downloaded from the internet" attribute.

NeuroQwen is a **menu-bar app** (`LSUIElement`), so it shows no Dock icon. On launch
it opens the studio UI at <http://127.0.0.1:8765> and waits for you to pick a model.

### Requirements

| | |
|---|---|
| OS | macOS 14.0 (Sonoma) or newer |
| CPU | Apple Silicon (arm64) |
| Model | any local MLX model directory |
| Intel Macs | **not supported** — MLX 0.32+ publishes no macOS `x86_64` wheel |

### Pointing it at a model

Nothing is downloaded for you. On first launch, use the studio's model manager to
pick a model found on disk, or paste the absolute path of any local MLX directory.
Registered paths are remembered, and several models can be registered and switched
between (one resident at a time).

Directories scanned automatically, highest priority first:

1. `$NEURO_MODEL_DIRS` (`:`-separated, the escape hatch for external volumes)
2. `models/` next to the executable, and inside the data dir
3. `~/.cache/lm-studio/models`, `~/.lmstudio/models`
4. `~/.cache/huggingface/hub`
5. `~/Library/Caches/lm-studio/models`

Known-good architectures: **Qwen3.5 / Qwen3.8** (dense & MoE, linear-GDN + full-attention
hybrid synapses), **Gemma 4** (dense & MoE, native full-attention + layer-5 funnel),
**Qwen3**, **Qwen2**, **Gemma 3**. GGUF directories are rejected on purpose — this needs
MLX safetensors.

## Using it

### Studio UI

<http://127.0.0.1:8765> — ingest documents and whole project trees, implant single
memories, browse and prune engrams, manage memory lobes, run recall probes, chat,
and configure per-lobe index settings.

### Memory lobes

Memory is partitioned into *lobes*, each independently configurable:

- `index_mode` — `hidden_ms` (default) and `kv_budget`; `key_2bit` and
  `hybrid_h_k2` are experimental and only selectable once "experimental index
  architectures" is turned on under ⚙️ Settings → 🧪 Experimental features
- `kv_bits` — 1, 2, 3 (default) or 4
- `compile_policy` — `uncapped`, `auto_prune`, `full_rebuild`

A **Core Router Memory** lobe sits above them and holds every lobe's id, title and
short description. Queries go through two-stage routing: identify intent and target
lobes from the router memory, then dynamically load just those lobes (with idle
auto-unload) and run the real query or mutation against them.

### Command line

```bash
neuroqwen-cli paths                       # where this install reads and writes
neuroqwen-cli models [--rescan]           # discovered local MLX models
neuroqwen-cli lobes                       # memory partitions and their sizes
neuroqwen-cli ingest FILE [--lobe ID]     # stream a document into a lobe
neuroqwen-cli recall "query" [--lobe ID]  # pure retrieval, no generation
neuroqwen-cli chat "message"              # one-shot answer
```

`recall` is the same single forward pass the server exposes at
`/api/v9/recall_probe`, which makes it the quickest way to inspect retrieval
behaviour.

### HTTP API

The server speaks its own API (`/api/status`, `/api/ingest`, `/api/implant`,
`/api/chat/stream`, `/api/v9/recall_probe`, `/api/lobes/*`, …) **and** an
OpenAI-compatible surface at `/v1/models` and `/v1/chat/completions`, so existing
OpenAI clients can talk to your local memory without modification.

### MCP server — give your coding agent a memory

NeuroQwen ships an MCP (Model Context Protocol) server exposing natural-language
memory tools. Each takes one required `request`, plus an optional `project`: a unique
project name whose memories live in their own project-memory category (created on
first write; reads, updates and deletes never leave it).

| tool | what it does |
|---|---|
| `memory_query(request, project?)` | auto-route → load 1..N lobes → answer |
| `memory_add(request, project?)` | write a timestamped memory chunk, auto-creating the lobe if needed |
| `memory_update(request, project?)` | locate the exact lobe + engram, update with a fresh timestamp |
| `memory_delete(request, project?)` | locate the exact lobe + engram, delete precisely |
| `memory_route(request, project?)` | general entry point, auto-detects the intent |
| `memory_verify_list(category_id?, page_size?, cursor?)` | memory verification: page through unconfirmed memories (5 per page by default) |
| `memory_verify_update(category_id, memory_id, decision, content?, evidence?)` | memory verification: `confirm` (optionally corrected) or `skip` to manual review |
| `memory_result(task_id, wait_seconds?)` | claim the final result of the five memory tools above, by task id |

**Asynchronous tasks**: the five memory tools accept the request and return a `task_id`
immediately. The request joins the local FIFO queue (concurrency 1 by default, strict
arrival order; same-category operations always serialize) and runs on the local model in
turn. The client then claims the outcome with `memory_result`: it returns the moment the
task finishes, and otherwise waits up to `wait_seconds` (default 25, max 600) before
reporting the current queue stage — at which point the same `task_id` can simply be polled
again, as many times as needed. So **a client tool-call timeout never loses a result**: the
queue keeps running, and a finished result is held for 60 minutes before it is dropped (so
nothing accumulates in memory). The tool descriptions and the MCP `instructions` spell this
out, and tell the calling agent to repeat `memory_result` rather than resubmit the original
request, which would duplicate writes. The studio's MCP tab shows how many tasks are
pending and how many finished results are still unclaimed.

**Memory verification** is off by default (Settings → 🛡️ 记忆校验). When on, every memory
the local model writes or rewrites on its own is stored as unconfirmed and carries a
`〔⚠未确认〕` tag that both the local model and external agents see. An external agent
verifies them first via the two `memory_verify_*` tools (the studio's
*记忆校验 → AI Agent 校验* page copies a ready-made prompt for it); anything it skips for
lack of evidence lands in *记忆校验 → 人工校验* for you to confirm, edit or delete.

One-click, idempotent config injection is supported for **Codex** (`~/.codex/config.toml`),
**Claude Code** (`~/.claude.json`) and **Antigravity** (`~/.gemini/config/mcp_config.json`),
from the studio's MCP tab. There is also a zero-dependency stdio bridge:

```bash
neuroqwen-mcp
```

### Headless / server mode

```bash
neuroqwen --headless --port 8765          # no tray, no browser, foreground
neuroqwen --print-paths                   # dump resolved runtime dirs and exit
```

Useful flags: `--model`, `--data-dir`, `--host`, `--port`, `--threads`,
`--device {auto,cpu,gpu}`, `--no-browser`.

## Build from source

```bash
git clone https://github.com/nexusonelw/neuroqwen-memory.git
cd neuroqwen-memory
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[tray,build]"
.venv/bin/neuroqwen --headless --port 8765
```

To produce the app bundle and a `.dmg`:

```bash
MAKE_DMG=1 packaging/build_macos.sh
```

PyInstaller cannot cross-compile, and neither can the MLX backend libraries, so each
target must be built on its own platform. `packaging/build_linux.sh` and
`packaging/build_windows.ps1` exist and the CPU backend is wired up, but **only the
macOS arm64 build is published** — it is the only one that gets Metal acceleration and
the only one tested against real workloads.

| platform | arch | backend | published build |
|---|---|---|---|
| macOS 14+ | arm64 | Metal | ✅ yes |
| Linux (glibc 2.35+) | x86_64, aarch64 | CPU | source only |
| Windows 10+ | x86_64, arm64 | CPU | source only |

## Development

Every command this project is operated with — environment setup, the dev loop, the
quality gates, freezing the app, packing the dmg, cutting a release and verifying a
published one — is written out in **[docs/BUILD.md](docs/BUILD.md)**. The short
version:

```bash
.venv/bin/python tools/lint_invariants.py                              # architecture linter, <0.5s
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v       # 161 tests, no model load
```

`tools/lint_invariants.py` replaces prose rules with executable ones: platform-compat
shims, frozen-boot path resolution, FastAPI/Metal thread safety, MLX kernel and
quantisation safety, dependency/spec hygiene. `tests/test_architecture_invariants.py`
runs the same checks under `unittest`, so CI fails on an architectural regression and
not only on a broken function. Both run without loading a model.

### Layout

```
neuroqwen/
  surgery.py        substrate — model load, layer graft, prompts, logits processors
  layers.py         the persistent-synapse attention layers themselves
  engram_v9.py      engine — lobes, index, ingest, recall, consolidation, chat
  salience.py       what is worth remembering, and at what resolution
  memory_hub.py     Core Router Memory + concurrency-safe request scheduler
  mcp_hub.py        MCP JSON-RPC server + agent config injection
  server.py         HTTP API + studio UI
  launcher.py       menu-bar / headless entry point
  runtime_paths.py  single source of truth for every path the runtime touches
  model_registry.py local MLX model discovery and registration
```

### Three constraints the desktop build is built around

Each of these was a real crash, not a hypothetical:

1. **The tray owns the main thread.** AppKit refuses to run its event loop anywhere
   but thread 0, so the main thread runs *only* the tray and never touches an `mx.*`
   object.
2. **All MLX work stays on one thread.** Model load, layer surgery and every
   inference request happen on the single server thread with its own asyncio loop.
   Metal command buffers created on one thread and submitted from another is what
   used to take FastAPI down under load.
3. **Quitting actually quits.** An open SSE stream keeps Uvicorn's graceful shutdown
   waiting forever, leaving a zombie on port 8765. Quit cancels in-flight work, asks
   Uvicorn to exit, waits a bounded time, releases the lock, then hard-exits.

## Privacy

- No network calls in the ingest or recall path.
- No account, no sign-in, no telemetry, no crash reporting.
- Model weights are read from paths you choose and are never uploaded or bundled.
- Everything persistent lives under `~/Library/Application Support/NeuroQwen/`.
- The published repository contains no memory data, no model weights and no vault —
  see [`.gitignore`](.gitignore).

## Status

Personal research software, published because it may be useful. The memory format is
not frozen and migrations between versions are not guaranteed; **keep a backup of
`brain_state_v9/` before upgrading.** Issues and pull requests are welcome, but this
is maintained in spare time on one machine.

## License

[MIT](LICENSE) © nexusonelw
