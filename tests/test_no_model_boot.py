"""
Booting with no usable weights must land on the studio, not a dead end.

What used to happen: `build_app` returned a separate single-purpose setup app
whose only action registered a path and then called `/api/restart`, which the
launcher never wired to anything. The registration *worked* — the path landed in
`models_registry.json` — and the page then sat on "loading, will refresh
shortly" forever, with no route back to the workbench. These tests pin the
replacement: one app, always the studio, weights chosen from its own model list.

No weights are loaded here: every case runs against `create_app(None)`, so the
whole file is a sub-second unit test rather than a 5 GB download.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from neuroqwen import server  # noqa: E402


class ModelLessStudioTests(unittest.TestCase):
    """The HTTP surface with `brain=None`."""

    @classmethod
    def setUpClass(cls) -> None:
        import tempfile

        cls._tmp = tempfile.TemporaryDirectory()
        cls.state_root = Path(cls._tmp.name) / "brain_state_v9"
        cls.app = server.create_app(None, state_root=cls.state_root)
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_index_is_the_studio(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        # The real workbench, identified by markup only it has.
        self.assertIn("modelMgmtModal", res.text)
        self.assertIn("customModelPathInput", res.text)
        self.assertIn("noModelBanner", res.text)

    def test_status_reports_needs_model_without_faking_telemetry(self) -> None:
        body = self.client.get("/api/status").json()
        self.assertEqual(body["needs_model"], True)
        self.assertEqual(body["lobes"], [])
        self.assertIn("models_known", body)
        self.assertIn("data_dir", body["runtime"])
        # No invented engine state that the UI could one day render as real.
        for key in ("thinking_level", "active_engrams", "architecture"):
            self.assertNotIn(key, body)

    def test_engine_bound_routes_answer_503_with_a_reason(self) -> None:
        for method, path in (
            ("GET", "/v1/models"),
            ("POST", "/api/v9/clear_working_pool"),
            ("POST", "/api/lobes"),
            ("POST", "/v1/chat/completions"),
            ("DELETE", "/api/synapses"),
            # Readiness, not liveness: `compare_recall.py` starts probing the
            # moment this answers, so a model-less server must not say it is ready.
            ("GET", "/api/probe_health"),
        ):
            with self.subTest(path=path):
                res = self.client.request(method, path, json={})
                self.assertEqual(res.status_code, 503, path)
                body = res.json()
                self.assertTrue(body["needs_model"])
                self.assertRegex(body["detail"], "模型管理|Model manager")

    def test_model_free_routes_stay_reachable(self) -> None:
        for path in ("/api/status", "/api/runtime", "/api/models"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)

    def test_nothing_is_reported_as_running(self) -> None:
        body = self.client.get("/api/models").json()
        self.assertTrue(body["needs_model"])
        self.assertIsNone(body["active_model_id"])
        # The registry's own fallback marks the *saved* active id as loaded. With
        # no weights in memory that would show "currently running" in the UI with
        # no button to actually load it, which is the exact trap this replaces.
        self.assertTrue(all(m["is_loaded"] is False for m in body["models"]))

    def test_a_bad_path_is_rejected_without_taking_the_server_down(self) -> None:
        res = self.client.post(
            "/api/models/add", json={"path": "/nonexistent/not-a-model", "activate": True}
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self.client.get("/api/status").json()["needs_model"], True)


class BuildAppResilienceTests(unittest.TestCase):
    """`build_app` must survive both "no model" and "model that won't load"."""

    def test_no_model_configured_yields_the_studio(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "brain_state_v9"
            original = server.resolve_boot_model
            server.resolve_boot_model = lambda *_a, **_k: None  # type: ignore[assignment]
            try:
                app = server.build_app(state_root=root, quiet=True)
            finally:
                server.resolve_boot_model = original  # type: ignore[assignment]
            self.assertTrue(app.state.needs_model)
            self.assertIsNone(app.state.v9_engine)
            self.assertIn("modelMgmtModal", TestClient(app).get("/").text)

    def test_a_model_that_fails_to_load_is_reported_not_fatal(self) -> None:
        """
        A moved directory, an unplugged volume or an unsupported architecture used
        to propagate out of `mlx_lm.load` and kill the process — which, for a
        double-clicked desktop build, is a window that never appears.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "brain_state_v9"
            fake_model = Path(tmp) / "Broken-Model-4bit"
            fake_model.mkdir()
            (fake_model / "config.json").write_text(
                json.dumps({"model_type": "definitely_not_a_real_arch"}), encoding="utf-8"
            )
            app = server.build_app(model=str(fake_model), state_root=root, quiet=True)
            self.assertTrue(app.state.needs_model)
            self.assertIsNone(app.state.v9_engine)
            self.assertIn("Broken-Model-4bit", app.state.model_error or "")
            status = TestClient(app).get("/api/status").json()
            self.assertEqual(status["needs_model"], True)
            self.assertIn("Broken-Model-4bit", status["model_error"])


class RegistryListManagementTests(unittest.TestCase):
    """Adding a path must be reversible, and must never delete weights."""

    def test_remove_forgets_the_entry_and_leaves_the_files_alone(self) -> None:
        import tempfile

        from neuroqwen.model_registry import LocalModelRegistry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "brain_state_v9"
            model_dir = Path(tmp) / "Qwen-Fake-MLX-4bit"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3",
                        "num_hidden_layers": 4,
                        "hidden_size": 64,
                        "quantization": {"group_size": 64, "bits": 4},
                    }
                ),
                encoding="utf-8",
            )
            (model_dir / "model.safetensors").write_bytes(b"\x00" * 16)

            reg = LocalModelRegistry(state_dir=root)
            added = reg.add_custom_model_path(str(model_dir))
            self.assertIn(added.model_id, reg.models)
            self.assertIn(added.path, reg.custom_paths)

            self.assertTrue(reg.remove_model(added.model_id))
            self.assertNotIn(added.model_id, reg.models)
            self.assertNotIn(added.path, reg.custom_paths)
            # Dropped from the persisted file too, so a rescan does not resurrect it.
            saved = json.loads((root / "models_registry.json").read_text(encoding="utf-8"))
            self.assertNotIn(added.path, saved["custom_paths"])
            # And the weights are still on disk: this forgets, it does not delete.
            self.assertTrue((model_dir / "model.safetensors").is_file())

            self.assertFalse(reg.remove_model("no-such-model"))


class StudioPageIntegrityTests(unittest.TestCase):
    """
    The page is one ~95 KB inline script. A syntax error anywhere in it blanks the
    entire UI with nothing but a console message, and every server-side test would
    still pass — so the shipped page gets parsed, not just string-searched.
    """

    def test_inline_script_parses_and_exposes_the_picker(self) -> None:
        import re
        import shutil
        import subprocess
        import tempfile

        from neuroqwen.server import STUDIO_HTML

        blocks = re.findall(r"<script>(.*?)</script>", STUDIO_HTML, re.S)
        self.assertEqual(len(blocks), 1, "studio page should carry exactly one script block")

        # Everything the no-model path calls must exist in the page that ships.
        for name in (
            "noModelBanner",
            "renderNeedsModel",
            "hideNeedsModel",
            "removeModelEntry",
            "customModelPathInput",
            "switchActiveModel",
        ):
            self.assertIn(name, STUDIO_HTML, name)

        node = shutil.which("node")
        if node is None:
            self.skipTest("node not installed; cannot parse the inline script")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(blocks[0])
            path = fh.name
        try:
            res = subprocess.run([node, "--check", path], capture_output=True, text=True)
        finally:
            Path(path).unlink(missing_ok=True)
        self.assertEqual(res.returncode, 0, res.stderr[:2000])

    def test_refresh_status_populates_targets_management_and_synapses(self) -> None:
        """
        Regression guard: `node --check` only catches syntax errors, not a
        ReferenceError inside `refreshStatus()` (such as a leftover `curMode`
        from the v8->v9 port) that aborts mid-render and leaves the write-target
        dropdowns, lobe management list and synapse cards blank.
        """
        import re
        import shutil
        import subprocess
        import tempfile

        from neuroqwen.server import STUDIO_HTML

        node = shutil.which("node")
        if node is None:
            self.skipTest("node not installed; cannot execute the inline script")

        blocks = re.findall(r"<script>(.*?)</script>", STUDIO_HTML, re.S)
        self.assertEqual(len(blocks), 1)
        script = blocks[0]

        harness = r"""
const fs = require('fs');
const vm = require('vm');
const script = fs.readFileSync(process.argv[2], 'utf8');

function makeEl(id) {
  const el = {
    id,
    value: id === 'viewLobeFilter' ? 'all_active' : '',
    textContent: '',
    innerHTML: '',
    title: '',
    checked: false,
    disabled: false,
    style: {},
    options: [],
    children: [],
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    appendChild(child) { this.children.push(child); return child; },
    add(opt) { this.options.push(opt); if (opt.selected) this.value = opt.value; },
    querySelector() { return makeEl('sub'); },
    querySelectorAll() { return []; },
    addEventListener() {},
    focus() {},
  };
  return el;
}

const elements = new Map();
const getEl = (id) => {
  if (!elements.has(id)) elements.set(id, makeEl(id));
  return elements.get(id);
};

const statusPayload = {
  engine_mode: 'v9',
  needs_model: false,
  active_model: { model_id: 'm1', model_name: 'Qwen3.5-4B-MLX-8bit', model_path: '/m1' },
  active_query_lobes: ['lobe_1'],
  active_query_names: ['测试区块'],
  default_write_lobe: 'lobe_1',
  default_write_lobe_name: '测试区块',
  thinking_level: 'medium',
  global_intuition_mode: 'hybrid',
  effective_intuition_mode: 'hybrid',
  global_intuition_active: true,
  has_gdn_layers: true,
  active_metal_gb: 4.5,
  synaptic_lobe_mb: 12.3,
  total_all_engrams: 1,
  total_mlp_neurons: 64,
  total_disk_mb: 1.2,
  lobes: [
    {
      lobe_id: 'lobe_1',
      name: '测试区块',
      model_name: 'Qwen3.5-4B-MLX-8bit',
      is_model_compatible: true,
      num_engrams: 1,
      slot_count: 64,
      disk_mb: 1.2,
      index_mode: 'kv_budget',
      compile_policy: 'uncapped',
      slot_budget: 57344,
      intuition_48mb: { exists: true, compiled_count: 1, compiled_tokens: 64, total_slots: 64, file_mb: 1.0 },
    },
  ],
  synapses: [
    {
      engram_id: 0,
      lobe_id: 'lobe_1',
      lobe_name: '测试区块',
      created_time_str: '2026-12-03 10:00:00',
      age_str: '刚刚',
      neuron_count: 64,
      freshness_pct: 100,
      preview: '第一条测试记忆内容',
    },
  ],
};

const errors = [];
const sandbox = {
  console: {
    log() {},
    warn() {},
    error: (...args) => errors.push(args.map(String).join(' ')),
  },
  document: {
    getElementById: getEl,
    createElement: (tag) => makeEl(tag),
    querySelector: () => makeEl('q'),
    querySelectorAll: () => [],
    addEventListener() {},
  },
  window: { addEventListener() {}, location: { origin: 'http://127.0.0.1:8765' } },
  localStorage: { getItem: () => null, setItem() {} },
  sessionStorage: { getItem: () => null, setItem() {} },
  Option: function(text, value, defSel, sel) {
    return { text, value, defaultSelected: !!defSel, selected: !!sel, disabled: false };
  },
  setTimeout: () => 0,
  clearTimeout() {},
  fetch: async (url) => ({
    ok: true,
    json: async () => (String(url).startsWith('/api/models') ? { models: [] } : statusPayload),
  }),
};
sandbox.window.document = sandbox.document;
sandbox.globalThis = sandbox;

vm.runInNewContext(script, sandbox);

(async () => {
  await sandbox.refreshStatus();
  if (errors.length) {
    console.error('ERRORS:', errors);
    process.exit(1);
  }
  const compOpts = getEl('composerWriteLobe').options.map(o => o.value);
  const impOpts = getEl('implantWriteLobe').options.map(o => o.value);
  const mgmtCount = getEl('lobeMgmtList').children.length;
  const synCount = getEl('synList').children.length;
  if (!compOpts.includes('lobe_1') || !impOpts.includes('lobe_1') || mgmtCount !== 1 || synCount !== 1) {
    console.error('UNEXPECTED:', { compOpts, impOpts, mgmtCount, synCount });
    process.exit(2);
  }
})().catch((e) => { console.error(e); process.exit(3); });
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as sf, \
             tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as hf:
            sf.write(script)
            hf.write(harness)
            script_path, harness_path = sf.name, hf.name
        try:
            res = subprocess.run(
                [node, harness_path, script_path], capture_output=True, text=True
            )
        finally:
            Path(script_path).unlink(missing_ok=True)
            Path(harness_path).unlink(missing_ok=True)
        self.assertEqual(res.returncode, 0, res.stderr[:2000])


if __name__ == "__main__":
    unittest.main(verbosity=2)
