# Build, test and release runbook

Every command this project is operated with, in the order you would actually need
them. Nothing here is implicit: if a step is needed to go from a fresh clone to a
published GitHub release, it is written out below.

[中文版](BUILD.zh-CN.md) · [← README](../README.md)

---

## 0. Prerequisites

| | |
|---|---|
| OS | macOS 14.0+ (Sonoma) for the Metal build |
| CPU | Apple Silicon (arm64) |
| Python | 3.12 or 3.13 |
| Tooling | [uv](https://github.com/astral-sh/uv), Xcode Command Line Tools |
| For releases | [GitHub CLI](https://cli.github.com) (`gh`), authenticated |

Install the tooling:

```bash
xcode-select --install
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
brew install gh
```

Check you have what you think you have:

```bash
uname -m && sw_vers -productVersion && python3 --version && uv --version
```

`uname -m` must print `arm64`. Intel Macs cannot build this: MLX 0.32+ publishes no
macOS `x86_64` wheel.

---

## 1. Clone and set up the environment

```bash
git clone https://github.com/nexusonelw/neuroqwen-memory.git
```

```bash
cd neuroqwen-memory
```

Create the virtualenv. Pin the interpreter explicitly — `uv` otherwise picks
whatever it finds first, and the frozen build must match the venv it was frozen from:

```bash
uv venv .venv --python 3.12
```

Install the package in editable mode. `tray` pulls in `rumps` for the menu-bar
entry point, `build` pulls in PyInstaller:

```bash
uv pip install --python .venv/bin/python -e ".[tray,build]"
```

Confirm MLX found the GPU rather than silently falling back to CPU:

```bash
.venv/bin/python -c "import mlx.core as mx; print(mx.default_device())"
```

Expected on Apple Silicon: `Device(gpu, 0)`.

### Reproducible environment instead of the loose contract

`pyproject.toml` carries the loose dependency contract. `requirements.txt` carries
the exact pins used for recall parity. When you need the second:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

### Rebuild the environment from scratch

```bash
rm -rf .venv && uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e ".[tray,build]"
```

---

## 2. Run it

Headless server, no tray, no browser — what CI and remote hosts use:

```bash
.venv/bin/neuroqwen --headless --port 8765
```

Desktop mode: menu-bar icon, opens the studio in your browser:

```bash
.venv/bin/neuroqwen
```

Server only — no tray, no single-instance lock, useful when you want two on
different ports:

```bash
.venv/bin/neuroqwen-server --port 8766
```

Print the resolved runtime directories and exit. Run this first whenever anything
looks like it is reading or writing the wrong place:

```bash
.venv/bin/neuroqwen --print-paths
```

Point it at a specific model directory:

```bash
.venv/bin/neuroqwen --headless --model /absolute/path/to/mlx-model-dir
```

Use a different data root (so a test run cannot touch your real vault):

```bash
.venv/bin/neuroqwen --headless --data-dir /tmp/neuro-scratch
```

Force the CPU backend:

```bash
.venv/bin/neuroqwen --headless --device cpu --threads 8
```

### Scripting surface

```bash
.venv/bin/neuroqwen-cli paths
```

```bash
.venv/bin/neuroqwen-cli models --rescan
```

```bash
.venv/bin/neuroqwen-cli lobes
```

```bash
.venv/bin/neuroqwen-cli ingest ./notes.md --lobe LOBE_ID
```

```bash
.venv/bin/neuroqwen-cli recall "what did I decide about the scheduler"
```

```bash
.venv/bin/neuroqwen-cli chat "summarise what you know about this project"
```

### MCP stdio bridge

```bash
.venv/bin/neuroqwen-mcp
```

It speaks JSON-RPC on stdin/stdout, so there is nothing to look at when it starts.
It is a *bridge*: it forwards to the server's `/mcp` endpoint, so the workbench has
to be running already or every call returns a connection error.

Start the server first, then prove the bridge is alive:

```bash
echo '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | .venv/bin/neuroqwen-mcp
```

---

## 3. Quality gates

Both of these run without loading a model, so there is no reason to skip them.

Architecture linter — static, under half a second. Checks platform-compat shims,
frozen-boot path resolution, FastAPI/Metal thread safety, MLX kernel and
quantisation safety, dependency and spec hygiene, duplicate docs:

```bash
.venv/bin/python tools/lint_invariants.py
```

Full unit suite:

```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

Quiet form, for when you only care whether it is green:

```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

One module:

```bash
.venv/bin/python -m unittest tests.test_architecture_invariants -v
```

One test:

```bash
.venv/bin/python -m unittest tests.test_port_integrity.NoLegacyResidueTests.test_no_hardcoded_machine_paths -v
```

### Standalone harness

`tests/verify_loop_guard.py` checks `ShortListLoopGuard` against realistic
streamed text. It loads `salience.py` directly by file path, so it needs no model,
no MLX and no running server:

```bash
.venv/bin/python tests/verify_loop_guard.py
```

It prints one `PASS`/`FAIL` line per check and exits non-zero if any failed. It is
deliberately **not** named `test_*.py` and so is not part of the suite CI gates on
— at the time of writing, 7 of its 8 checks pass and `trim keeps the legit header`
fails, because the guard now trips earlier than the fixture was written for. Treat
its output as a signal to read, not as a gate.

### Determinism helper

`tools/clockshim/sitecustomize.py` freezes the circadian clock so two runs can be
diffed. Put it on the path with `PYTHONPATH`:

```bash
PYTHONPATH=tools/clockshim NEURO_FREEZE_CLOCK=1800000000 .venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

### Recall parity between two builds

Runs another interpreter's build and this one side by side against the same
weights and index files, then diffs the recall results:

```bash
.venv/bin/python tools/compare_recall.py --help
```

```bash
.venv/bin/python tools/compare_recall.py \
  --python /path/to/other/.venv/bin/python \
  --model /absolute/path/to/mlx-model-dir \
  --lobe LOBE_ID \
  --freeze-clock 1800000000 \
  --tolerance 0.0
```

---

## 4. Build the application

PyInstaller cannot cross-compile and neither can the MLX backend libraries, so
every target is built on its own platform.

### macOS — the published target

```bash
packaging/build_macos.sh
```

With the disk image as well:

```bash
MAKE_DMG=1 packaging/build_macos.sh
```

Against a venv somewhere else:

```bash
VENV=/path/to/.venv MAKE_DMG=1 packaging/build_macos.sh
```

The script refuses to run on non-macOS and on non-arm64, installs PyInstaller if
missing, clears `build/` and `dist/`, freezes via the spec, ad-hoc signs the
bundle, and prints its size. Output:

```
dist/NeuroQwen.app
dist/NeuroQwen.dmg     # only with MAKE_DMG=1
```

Invoke PyInstaller directly when you want to pass your own flags:

```bash
.venv/bin/pyinstaller packaging/neuroqwen.spec --noconfirm --clean
```

### Linux and Windows — source-only, not released

```bash
packaging/build_linux.sh
```

```powershell
packaging\build_windows.ps1
```

The CPU backend is wired up and the floors are typed
(`neuroqwen.platform_compat.PLATFORM_SUPPORT_FLOORS`), but only the macOS arm64
build is published: it is the only one with Metal and the only one tested against
real workloads.

---

## 5. Verify a build before shipping it

The bundle exists:

```bash
test -d dist/NeuroQwen.app && test -x dist/NeuroQwen.app/Contents/MacOS/NeuroQwen && echo ok
```

It is arm64 and not accidentally universal or x86_64:

```bash
lipo -archs dist/NeuroQwen.app/Contents/MacOS/NeuroQwen
```

The signature stuck:

```bash
codesign -dv dist/NeuroQwen.app
```

It is menu-bar only and declares the right OS floor:

```bash
/usr/libexec/PlistBuddy -c 'Print :LSUIElement' dist/NeuroQwen.app/Contents/Info.plist
```

```bash
/usr/libexec/PlistBuddy -c 'Print :LSMinimumSystemVersion' dist/NeuroQwen.app/Contents/Info.plist
```

The frozen binary actually starts — this is the check that catches a missing
hidden import, which no static analysis will:

```bash
dist/NeuroQwen.app/Contents/MacOS/NeuroQwen --print-paths
```

Size, to catch an accidentally bundled model:

```bash
du -sh dist/NeuroQwen.app
```

Run the frozen app against a scratch data root so it cannot touch your vault:

```bash
dist/NeuroQwen.app/Contents/MacOS/NeuroQwen --headless --no-browser --data-dir /tmp/neuro-scratch --port 8799
```

---

## 6. Install a local build

```bash
rm -rf /Applications/NeuroQwen.app && cp -R dist/NeuroQwen.app /Applications/
```

```bash
xattr -cr /Applications/NeuroQwen.app
```

```bash
open /Applications/NeuroQwen.app
```

Quit it from the menu-bar icon. If it is wedged:

```bash
pkill -f NeuroQwen
```

See what is holding the port:

```bash
lsof -nP -iTCP:8765 -sTCP:LISTEN
```

---

## 7. Publish a release

Releases are built by GitHub Actions, not from a laptop. Pushing a `v*` tag is the
entire trigger: `.github/workflows/release.yml` checks out the tag on a `macos-15`
arm64 runner, asserts the runner is Apple Silicon, installs, runs the linter and
the unit suite, freezes the `.app`, packs the dmg and a zip, writes
`SHA256SUMS.txt`, and publishes the release.

Make sure the tree is green and committed first:

```bash
.venv/bin/python tools/lint_invariants.py && .venv/bin/python -m unittest discover -s tests -p "test_*.py" && git status --short
```

Bump the version in all three places that carry it — they are not derived from
each other, and a mismatch ships an `.app` whose Finder version disagrees with the
package:

| file | key |
|---|---|
| `pyproject.toml` | `version` |
| `neuroqwen/__init__.py` | `__version__` |
| `packaging/neuroqwen.spec` | `CFBundleShortVersionString`, `CFBundleVersion` |

Check they agree:

```bash
grep -n 'version = "' pyproject.toml && grep -n '__version__ = ' neuroqwen/__init__.py && grep -n 'CFBundle.*Version' packaging/neuroqwen.spec
```

Then:

```bash
git add -A && git commit -m "release: v9.1.0"
```

```bash
git push origin main
```

```bash
git tag -a v9.1.0 -m "NeuroQwen Memory v9.1.0"
```

```bash
git push origin v9.1.0
```

Watch the build:

```bash
gh run list --limit 5
```

```bash
gh run watch --exit-status
```

Read the failure, if there is one:

```bash
gh run view --log-failed
```

Rebuild an existing tag without moving it:

```bash
gh workflow run "Release (macOS arm64)" -f tag=v9.1.0
```

### Moving a tag after a failed build

Only do this while the release does not exist yet. Once people can download an
asset, cut a new version instead.

```bash
git tag -d v9.1.0 && git push --delete origin v9.1.0
```

```bash
git tag -a v9.1.0 -m "NeuroQwen Memory v9.1.0" && git push origin v9.1.0
```

---

## 8. Verify a published release

```bash
gh release view v9.1.0
```

```bash
gh release download v9.1.0 --pattern '*.dmg' --pattern 'SHA256SUMS.txt' --dir /tmp/relcheck
```

```bash
cd /tmp/relcheck && shasum -a 256 -c SHA256SUMS.txt
```

```bash
hdiutil attach -nobrowse -readonly -mountpoint /tmp/relcheck/mnt /tmp/relcheck/NeuroQwen-*.dmg
```

```bash
lipo -archs /tmp/relcheck/mnt/NeuroQwen.app/Contents/MacOS/NeuroQwen
```

```bash
hdiutil detach /tmp/relcheck/mnt
```

---

## 9. Repository bootstrap

Kept for the record — these are the commands that created the public repository,
and they are not run again:

```bash
git init -b main
```

```bash
git config user.name "nexusonelw" && git config user.email "nexusonelw@users.noreply.github.com"
```

The second line matters: without it, commits carry whatever personal address is in
your global git config, permanently, in a public log.

```bash
gh repo create nexusonelw/neuroqwen-memory --public --source=. --remote=origin --disable-wiki --description "..."
```

```bash
git push -u origin main
```

```bash
gh repo edit --add-topic mlx,apple-silicon,local-first,llm,memory,mcp,macos,privacy
```

### Before any first push, check what you are about to publish

This project sits next to a personal memory vault and tens of gigabytes of model
weights. Confirm the staged set is only source:

```bash
git add -A && git diff --cached --name-only | sort
```

```bash
git diff --cached --name-only -z | xargs -0 du -ch | tail -1
```

Scan the staged content, not just the filenames:

```bash
git grep -I --cached -nE 'BEGIN .*PRIVATE KEY|sk-[A-Za-z0-9]{16,}|ghp_|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}'
```

Confirm nothing excluded slipped in:

```bash
git ls-files | grep -E 'brain_state|\.venv/|^dist/|^build/|\.safetensors$|\.sqlite3$|\.DS_Store' || echo "clean"
```

---

## 10. Environment variables

| variable | effect |
|---|---|
| `NEURO_DATA_DIR` | writable data root holding `brain_state_v9/`, logs, the lock |
| `NEURO_MODEL_DIRS` | extra model-scan roots, `:`-separated, highest priority |
| `NEURO_DEVICE` | `auto`, `cpu` or `gpu`; read at import time |
| `NEURO_FREEZE_CLOCK` | pin the circadian clock to a unix timestamp |
| `HF_ENDPOINT` | override the Hugging Face base URL for downloads |
| `NEURO_HF_ENDPOINT` | add a custom download mirror as its own channel |
| `NEURO_MODELSCOPE_ENDPOINT` | override the ModelScope base URL |
| `HF_TOKEN` | bearer token for gated Hugging Face repos |
| `MODELSCOPE_API_TOKEN` | bearer token for gated ModelScope repos |
| `VENV` | which virtualenv `packaging/build_macos.sh` freezes from |
| `MAKE_DMG` | set to `1` to also pack `dist/NeuroQwen.dmg` |

Tokens are read from the process environment only and are never written to disk by
this program.

---

## 11. Troubleshooting

**"NeuroQwen is damaged and can't be opened"** — Gatekeeper, not corruption. The
build is ad-hoc signed and not notarised, because there is no Apple Developer
certificate behind this project:

```bash
xattr -cr /Applications/NeuroQwen.app
```

**No models listed.** Nothing is downloaded for you. Check where it looked:

```bash
.venv/bin/neuroqwen-cli paths
```

Then point it somewhere real:

```bash
NEURO_MODEL_DIRS=/Volumes/external/mlx-models .venv/bin/neuroqwen --headless
```

**Port 8765 already in use** — usually a previous instance that did not exit:

```bash
lsof -nP -iTCP:8765 -sTCP:LISTEN
```

```bash
pkill -f NeuroQwen
```

**`mx.default_device()` says CPU on Apple Silicon.** The `mlx[cpu]` wheel got
installed instead of the Metal one. Rebuild the venv from section 1.

**The frozen app works but `--onefile`-style imports fail.** A dynamically
imported module is missing from the spec's `hiddenimports`. The spec documents why
each collection exists; add yours there, not with a `--hidden-import` flag that
only lives in your shell history.

**CI fails but the laptop is green.** The runner starts from a clean checkout, so
the usual cause is something that only exists locally — an untracked file, or a
stale `.venv`. Reproduce it the way CI sees it:

```bash
git stash -u && rm -rf .venv && uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e ".[tray,build]" && .venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

```bash
git stash pop
```
