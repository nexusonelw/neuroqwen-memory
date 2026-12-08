"""
Only two memory-category index architectures ship enabled: the full hidden-layer
whitened map (`hidden_ms`) and the full/budgeted K/V synaptic field
(`kv_budget`). `key_2bit` and `hybrid_h_k2` are experimental and stay out of
reach until the user turns them on in Settings.

These tests pin that down on all three layers that can leak an experimental mode
back in: the persisted hub setting, the HTTP guard in front of category
create/update, and the studio page's own index-architecture dropdowns.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroqwen.engram_v9 import (  # noqa: E402
    INDEX_MODE_DEFAULT_NEW,
    INDEX_MODES,
    INDEX_MODES_EXPERIMENTAL,
    INDEX_MODES_STABLE,
)
from neuroqwen.memory_hub import MemoryRequestScheduler  # noqa: E402


class IndexModeTaxonomyTests(unittest.TestCase):
    def test_stable_and_experimental_partition_every_mode(self) -> None:
        self.assertEqual(set(INDEX_MODES_STABLE), {"kv_budget", "hidden_ms"})
        self.assertEqual(set(INDEX_MODES_EXPERIMENTAL), {"key_2bit", "hybrid_h_k2"})
        # Every mode is classified exactly once, and `INDEX_MODES` still carries
        # all four so categories compiled on an experimental one keep loading.
        self.assertEqual(
            set(INDEX_MODES_STABLE) | set(INDEX_MODES_EXPERIMENTAL), set(INDEX_MODES)
        )
        self.assertFalse(set(INDEX_MODES_STABLE) & set(INDEX_MODES_EXPERIMENTAL))

    def test_default_for_new_categories_is_a_stable_mode(self) -> None:
        self.assertIn(INDEX_MODE_DEFAULT_NEW, INDEX_MODES_STABLE)


class ExperimentalSettingPersistenceTests(unittest.TestCase):
    def test_off_by_default_and_survives_a_restart_once_turned_on(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            sched = MemoryRequestScheduler(root)
            self.assertFalse(sched.experimental_index_modes)
            self.assertFalse(sched.get_settings()["experimental_index_modes"])
            self.assertFalse(sched.snapshot()["experimental_index_modes"])

            # An unrelated settings save must not flip it on.
            sched.update_settings(max_concurrency=2)
            self.assertFalse(MemoryRequestScheduler(root).experimental_index_modes)

            out = sched.update_settings(experimental_index_modes=True)
            self.assertTrue(out["experimental_index_modes"])
            reborn = MemoryRequestScheduler(root)
            self.assertTrue(reborn.experimental_index_modes)
            # ...and an unrelated save on the reloaded instance keeps it on.
            reborn.update_settings(idle_unload_seconds=0)
            self.assertTrue(MemoryRequestScheduler(root).experimental_index_modes)

            reborn.update_settings(experimental_index_modes=False)
            self.assertFalse(MemoryRequestScheduler(root).experimental_index_modes)


class _FakeScheduler:
    def __init__(self, on: bool) -> None:
        self.experimental_index_modes = on


class ExperimentalModeGuardTests(unittest.TestCase):
    """`_guard_experimental_index_mode` is what stands between the HTTP API and
    a category compiled on an architecture the user never enabled."""

    def setUp(self) -> None:
        from fastapi import HTTPException

        from neuroqwen import server

        self.guard = server._guard_experimental_index_mode
        self.HTTPException = HTTPException

    def test_stable_modes_and_none_always_pass(self) -> None:
        for sched in (_FakeScheduler(False), _FakeScheduler(True)):
            self.guard(None, sched)
            for mode in INDEX_MODES_STABLE:
                self.guard(mode, sched)

    def test_experimental_modes_are_refused_while_the_switch_is_off(self) -> None:
        sched = _FakeScheduler(False)
        for mode in INDEX_MODES_EXPERIMENTAL:
            with self.assertRaises(self.HTTPException) as cm:
                self.guard(mode, sched)
            self.assertEqual(cm.exception.status_code, 400)
            self.assertRegex(cm.exception.detail, "实验|[Ee]xperimental")

    def test_experimental_modes_pass_once_the_switch_is_on(self) -> None:
        sched = _FakeScheduler(True)
        for mode in INDEX_MODES_EXPERIMENTAL:
            self.guard(mode, sched)

    def test_a_category_already_on_an_experimental_mode_stays_editable(self) -> None:
        """Re-saving the name/budget of a category compiled on an experimental
        architecture must not be read as a request for a new one."""
        sched = _FakeScheduler(False)
        self.guard("hybrid_h_k2", sched, current_mode="hybrid_h_k2")
        # But it cannot be switched to the *other* experimental mode.
        with self.assertRaises(self.HTTPException):
            self.guard("key_2bit", sched, current_mode="hybrid_h_k2")
        # And a stable category cannot be moved onto an experimental one.
        with self.assertRaises(self.HTTPException):
            self.guard("key_2bit", sched, current_mode="hidden_ms")


class ExperimentalModeHttpRouteTests(unittest.TestCase):
    """The guard has to be wired into both category routes, not merely exist."""

    def _app_and_engine(self, tmp_path: Path):
        import types

        from neuroqwen import server
        from tests.test_uncapped_and_kv_bits import _make_mini_engine, _tiny_qwen3_hd128

        model = _tiny_qwen3_hd128(n_layers=4)
        eng = _make_mini_engine(tmp_path / "state", model)
        eng.topology_cache = {}
        eng._compiled_pool_cache = {}
        eng.brain.model_path = "/fake/tiny-qwen3"
        eng.brain.model_family = "qwen3"
        eng.brain.gdn_layer_indices = []
        eng.brain._fast_batch_encode = lambda lines: [
            eng.brain.tokenizer.encode(s, add_special_tokens=False) for s in lines
        ]

        orig_cls = server.SubconsciousEngramEngine
        server.SubconsciousEngramEngine = lambda *_a, **_k: eng  # type: ignore[assignment]
        try:
            app = server.create_app(eng.brain, state_root=tmp_path / "state")
        finally:
            server.SubconsciousEngramEngine = orig_cls  # type: ignore[assignment]
        return app, eng, types

    @staticmethod
    async def _req(app, method: str, path: str, body_obj=None):
        raw = json.dumps(body_obj).encode("utf-8") if body_obj is not None else b""
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "scheme": "http",
            "headers": [(b"content-type", b"application/json")] if body_obj is not None else [],
            "client": ("127.0.0.1", 1234),
            "server": ("127.0.0.1", 8765),
        }
        import asyncio

        sent = False
        done = asyncio.Event()
        status = 500
        chunks: list[bytes] = []

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            nonlocal status
            if msg["type"] == "http.response.start":
                status = int(msg["status"])
            elif msg["type"] == "http.response.body":
                if msg.get("body"):
                    chunks.append(msg["body"])
                if not msg.get("more_body", False):
                    done.set()

        await app(scope, receive, send)
        return status, b"".join(chunks).decode("utf-8")

    def test_create_and_update_refuse_experimental_modes_until_enabled(self) -> None:
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app, eng, _ = self._app_and_engine(tmp_path)
            lid = eng.create_lobe("实验开关测试", index_mode="hidden_ms")["lobe"]["lobe_id"]

            async def _run() -> None:
                # The switch starts off, and /api/status says so.
                sc, txt = await self._req(app, "GET", "/api/status")
                self.assertEqual(sc, 200)
                self.assertFalse(json.loads(txt)["experimental_index_modes"])

                # Moving an existing category onto an experimental mode: refused.
                sc, txt = await self._req(
                    app, "POST", f"/api/lobes/{lid}/settings", {"index_mode": "key_2bit"}
                )
                self.assertEqual(sc, 400, txt)
                self.assertRegex(json.loads(txt)["detail"], "实验|[Ee]xperimental")
                self.assertEqual(eng.lobes[lid].index_mode, "hidden_ms")

                # Creating one on an experimental mode: refused.
                sc, txt = await self._req(
                    app,
                    "POST",
                    "/api/lobes",
                    {"name": "不该被创建", "index_mode": "hybrid_h_k2", "activate_query": False},
                )
                self.assertEqual(sc, 400, txt)
                self.assertRegex(json.loads(txt)["detail"], "实验|[Ee]xperimental")

                # A stable mode still goes through untouched.
                sc, txt = await self._req(
                    app, "POST", f"/api/lobes/{lid}/settings", {"index_mode": "kv_budget"}
                )
                self.assertEqual(sc, 200, txt)
                self.assertEqual(eng.lobes[lid].index_mode, "kv_budget")

                # Turn the switch on through the settings route; now it passes.
                sc, txt = await self._req(
                    app, "POST", "/api/settings", {"experimental_index_modes": True}
                )
                self.assertEqual(sc, 200, txt)
                sc, txt = await self._req(
                    app, "POST", f"/api/lobes/{lid}/settings", {"index_mode": "key_2bit"}
                )
                self.assertEqual(sc, 200, txt)
                self.assertEqual(eng.lobes[lid].index_mode, "key_2bit")

                # Turn it back off: the category keeps its architecture and stays
                # saveable, but no other experimental mode can be picked.
                sc, _ = await self._req(
                    app, "POST", "/api/settings", {"experimental_index_modes": False}
                )
                self.assertEqual(sc, 200)
                sc, txt = await self._req(
                    app,
                    "POST",
                    f"/api/lobes/{lid}/settings",
                    {"name": "改个名字", "index_mode": "key_2bit"},
                )
                self.assertEqual(sc, 200, txt)
                self.assertEqual(eng.lobes[lid].index_mode, "key_2bit")
                sc, _ = await self._req(
                    app, "POST", f"/api/lobes/{lid}/settings", {"index_mode": "hybrid_h_k2"}
                )
                self.assertEqual(sc, 400)

            asyncio.run(_run())


class StudioIndexModeDropdownTests(unittest.TestCase):
    def _script(self) -> str:
        from neuroqwen.server import STUDIO_HTML

        blocks = re.findall(r"<script>(.*?)</script>", STUDIO_HTML, re.S)
        self.assertEqual(len(blocks), 1)
        return blocks[0]

    def test_page_markup_no_longer_hardcodes_experimental_options(self) -> None:
        from neuroqwen.server import STUDIO_HTML

        for mode in INDEX_MODES_EXPERIMENTAL:
            self.assertNotIn(
                '<option value="%s"' % mode,
                STUDIO_HTML,
                f"{mode} must not be a static option; the dropdown is built in JS",
            )
        # The experimental switch itself ships on the settings page.
        self.assertIn("settingsExperimentalModes", STUDIO_HTML)
        self.assertIn("saveExperimentalSettings", STUDIO_HTML)

    def test_dropdown_hides_experimental_modes_until_the_switch_is_on(self) -> None:
        node = shutil.which("node")
        if node is None:
            self.skipTest("node not installed; cannot execute the inline script")

        harness = r"""
const fs = require('fs');
const vm = require('vm');
const script = fs.readFileSync(process.argv[2], 'utf8');

function makeEl(id) {
  return {
    id, value: '', textContent: '', innerHTML: '', title: '', checked: false,
    disabled: false, style: {}, options: [], children: [],
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    appendChild(c) { this.children.push(c); return c; },
    add(opt) { this.options.push(opt); if (opt.selected) this.value = opt.value; },
    querySelector() { return makeEl('sub'); },
    querySelectorAll() { return []; },
    addEventListener() {}, focus() {},
  };
}
const elements = new Map();
const getEl = (id) => {
  if (!elements.has(id)) elements.set(id, makeEl(id));
  return elements.get(id);
};

let expFlag = false;
const errors = [];
const sandbox = {
  console: { log() {}, warn() {}, error: (...a) => errors.push(a.map(String).join(' ')) },
  document: {
    getElementById: getEl,
    createElement: (t) => makeEl(t),
    querySelector: () => makeEl('q'),
    querySelectorAll: () => [],
    addEventListener() {},
  },
  window: { addEventListener() {}, location: { origin: 'http://127.0.0.1:8765' } },
  localStorage: { getItem: () => null, setItem() {} },
  sessionStorage: { getItem: () => null, setItem() {} },
  Option: function (text, value, defSel, sel) {
    return { text, value, defaultSelected: !!defSel, selected: !!sel, disabled: false };
  },
  setTimeout: () => 0,
  clearTimeout() {},
  fetch: async (url) => ({
    ok: true,
    json: async () => (String(url).startsWith('/api/models')
      ? { models: [] }
      : {
          engine_mode: 'v9', needs_model: false,
          experimental_index_modes: expFlag,
          active_model: { model_id: 'm1', model_name: 'M', model_path: '/m1' },
          active_query_lobes: [], active_query_names: [],
          default_write_lobe: null, default_write_lobe_name: '',
          thinking_level: 'medium', lobes: [], synapses: [],
        }),
  }),
};
sandbox.window.document = sandbox.document;
sandbox.globalThis = sandbox;
vm.runInNewContext(script, sandbox);

function optionValues(id, current) {
  const el = getEl(id);
  el.options = [];
  el.innerHTML = '';
  el.value = '';
  sandbox.renderIndexModeOptions(id, current);
  return el.options.map(o => o.value);
}

function fail(code, what) { console.error('UNEXPECTED:', JSON.stringify(what)); process.exit(code); }
const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

(async () => {
  // 1) Switch off: only the two stable architectures are offered.
  expFlag = false;
  await sandbox.refreshStatus();
  if (errors.length) fail(1, errors);
  const off = optionValues('modalIndexMode', 'hidden_ms');
  if (!same(off, ['hidden_ms', 'kv_budget'])) fail(2, off);
  if (getEl('modalIndexMode').value !== 'hidden_ms') fail(3, getEl('modalIndexMode').value);

  // 2) Switch off, editing a category already on an experimental architecture:
  //    its own mode stays selectable so saving does not rewrite it.
  const kept = optionValues('editIndexMode', 'hybrid_h_k2');
  if (!same(kept, ['hidden_ms', 'kv_budget', 'hybrid_h_k2'])) fail(4, kept);
  if (getEl('editIndexMode').value !== 'hybrid_h_k2') fail(5, getEl('editIndexMode').value);

  // 3) Switch on: all four architectures are offered.
  expFlag = true;
  await sandbox.refreshStatus();
  if (errors.length) fail(6, errors);
  const on = optionValues('modalIndexMode', 'hidden_ms');
  if (!same(on, ['hidden_ms', 'kv_budget', 'hybrid_h_k2', 'key_2bit'])) fail(7, on);
})().catch((e) => { console.error(e); process.exit(9); });
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as sf, \
             tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as hf:
            sf.write(self._script())
            hf.write(harness)
            script_path, harness_path = sf.name, hf.name
        try:
            res = subprocess.run(
                [node, harness_path, script_path], capture_output=True, text=True
            )
        finally:
            Path(script_path).unlink(missing_ok=True)
            Path(harness_path).unlink(missing_ok=True)
        self.assertEqual(res.returncode, 0, (res.stdout + res.stderr)[:2000])


if __name__ == "__main__":
    unittest.main(verbosity=2)
