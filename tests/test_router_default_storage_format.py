"""
The storage format the global memory router stamps on categories it creates itself.

Before this setting existed, every category the router created was hardcoded to
`hidden_ms` (the full hidden-layer whitened map). The hub now carries a default
index architecture plus the K/V retention trio (slot budget, compile policy, KV
bit-width), and `CoreRouterManager` reads it on every self-created category.

These tests pin the three layers that can silently drop the setting: the persisted
hub config, the router's create path, and the HTTP settings route (which also has
to re-mirror the format onto the live router). Nothing here migrates existing
categories — that is deliberate, and asserted.

Run: .venv/bin/python -m unittest tests.test_router_default_storage_format -v
"""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from neuroqwen import server as srv  # noqa: E402
from neuroqwen.engram_v9 import (  # noqa: E402
    COMPILE_POLICIES,
    COMPILE_POLICY_DEFAULT,
    INDEX_MODE_DEFAULT_NEW,
    INDEX_MODES_EXPERIMENTAL,
    KV_BITS_DEFAULT,
    SLOT_BUDGET_DEFAULT,
    SLOT_BUDGET_MAX,
    SLOT_BUDGET_MIN,
    V9LobeInfo,
    clamp_slot_budget,
    normalize_compile_policy,
    normalize_index_mode,
    normalize_kv_bits,
)
from neuroqwen.memory_hub import (  # noqa: E402
    CoreRouterManager,
    MemoryRequestScheduler,
    default_new_lobe_format,
    normalize_new_lobe_format,
)


class _ProbeEngine:
    """
    Minimal engine stand-in that records exactly which storage-format kwargs reach
    `create_lobe`, and keeps real `V9LobeInfo` records so the router's own catalog
    and project-binding helpers work against it.
    """

    def __init__(self) -> None:
        self.current_model_id = "Qwen3.5-4B"
        self.current_model_path = "/fake/Qwen3.5-4B"
        self.current_model_name = "Qwen3.5-4B"
        self.lobes: Dict[str, V9LobeInfo] = {}
        self.doc_timestamps: Dict[str, Dict[int, float]] = {}
        self.lobe_last_access: Dict[str, float] = {}
        self.calls: List[Dict[str, Any]] = []

    def _is_lobe_compatible_with_path(self, info: V9LobeInfo, target_path: str) -> bool:
        return info.model_path == target_path

    def create_lobe(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(dict(kwargs))
        lid = kwargs.get("lobe_id") or f"v9lobe_{len(self.calls):04d}"
        now = time.time()
        info = V9LobeInfo(
            lobe_id=lid,
            name=str(kwargs.get("name", "")).strip(),
            created_at=now,
            model_id=kwargs.get("model_id") or self.current_model_id,
            model_path=kwargs.get("model_path") or self.current_model_path,
            model_name=kwargs.get("model_name") or self.current_model_name,
            slot_budget=int(kwargs.get("slot_budget") or SLOT_BUDGET_DEFAULT),
            compile_policy=kwargs.get("compile_policy") or COMPILE_POLICY_DEFAULT,
            kv_bits=int(kwargs.get("kv_bits") or KV_BITS_DEFAULT),
            index_mode=kwargs.get("index_mode") or INDEX_MODE_DEFAULT_NEW,
            lobe_type=kwargs.get("lobe_type") or "global",
            description=str(kwargs.get("description") or ""),
            updated_at=now,
        )
        self.lobes[lid] = info
        self.doc_timestamps[lid] = {}
        self.lobe_last_access[lid] = now
        return {"ok": True, "lobe": dataclasses.asdict(info)}

    def set_lobe_project_name(self, lobe_id: str, project_name: str) -> None:
        self.lobes[lobe_id].project_name = project_name


class EngineNormalizerTests(unittest.TestCase):
    """The hub leans on these to never raise on a hand-edited config file."""

    def test_index_mode_falls_back_instead_of_raising(self) -> None:
        self.assertEqual(normalize_index_mode("kv_budget"), "kv_budget")
        self.assertEqual(normalize_index_mode("hidden_ms"), "hidden_ms")
        for junk in (None, "", "   ", "nonsense", 7, [], {"a": 1}):
            self.assertEqual(normalize_index_mode(junk), INDEX_MODE_DEFAULT_NEW)

    def test_compile_policy_and_kv_bits_fall_back(self) -> None:
        for pol in COMPILE_POLICIES:
            self.assertEqual(normalize_compile_policy(pol), pol)
        for junk in (None, "", "prune_everything", 3):
            self.assertEqual(normalize_compile_policy(junk), COMPILE_POLICY_DEFAULT)
        for bits in (1, 2, 3, 4, "2"):
            self.assertEqual(normalize_kv_bits(bits), int(bits))
        for junk in (None, 0, 5, 64, "x", [3]):
            self.assertEqual(normalize_kv_bits(junk), KV_BITS_DEFAULT)

    def test_slot_budget_is_clamped_to_the_engine_range(self) -> None:
        self.assertEqual(clamp_slot_budget(100_000), 100_000)
        self.assertEqual(clamp_slot_budget(1), SLOT_BUDGET_MIN)
        self.assertEqual(clamp_slot_budget(99_999_999), SLOT_BUDGET_MAX)
        self.assertEqual(clamp_slot_budget("not a number"), SLOT_BUDGET_DEFAULT)

    def test_format_helpers_agree_with_the_engine_defaults(self) -> None:
        self.assertEqual(
            default_new_lobe_format(),
            {
                "index_mode": INDEX_MODE_DEFAULT_NEW,
                "slot_budget": SLOT_BUDGET_DEFAULT,
                "compile_policy": COMPILE_POLICY_DEFAULT,
                "kv_bits": KV_BITS_DEFAULT,
            },
        )
        # A half-filled or junk dict still produces a format the engine accepts.
        self.assertEqual(normalize_new_lobe_format(None), default_new_lobe_format())
        self.assertEqual(
            normalize_new_lobe_format({"index_mode": "kv_budget", "kv_bits": 1, "slot_budget": 0}),
            {
                "index_mode": "kv_budget",
                "slot_budget": SLOT_BUDGET_MIN,
                "compile_policy": COMPILE_POLICY_DEFAULT,
                "kv_bits": 1,
            },
        )


class SchedulerPersistenceTests(unittest.TestCase):
    def test_defaults_match_the_engine_until_the_user_changes_them(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sched = MemoryRequestScheduler(Path(tmp))
            self.assertEqual(sched.router_default_index_mode, INDEX_MODE_DEFAULT_NEW)
            self.assertEqual(sched.router_default_slot_budget, SLOT_BUDGET_DEFAULT)
            self.assertEqual(sched.router_default_compile_policy, COMPILE_POLICY_DEFAULT)
            self.assertEqual(sched.router_default_kv_bits, KV_BITS_DEFAULT)
            self.assertEqual(sched.new_lobe_defaults(), default_new_lobe_format())

    def test_kv_format_survives_a_restart_and_unrelated_saves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sched = MemoryRequestScheduler(root)
            out = sched.update_settings(
                router_default_index_mode="kv_budget",
                router_default_slot_budget=131072,
                router_default_compile_policy="auto_prune",
                router_default_kv_bits=2,
            )
            self.assertEqual(out["router_default_index_mode"], "kv_budget")
            self.assertEqual(out["router_default_slot_budget"], 131072)
            self.assertEqual(out["router_default_compile_policy"], "auto_prune")
            self.assertEqual(out["router_default_kv_bits"], 2)

            reborn = MemoryRequestScheduler(root)
            self.assertEqual(
                reborn.new_lobe_defaults(),
                {
                    "index_mode": "kv_budget",
                    "slot_budget": 131072,
                    "compile_policy": "auto_prune",
                    "kv_bits": 2,
                },
            )
            # An unrelated settings save must not reset the format.
            reborn.update_settings(max_concurrency=3)
            self.assertEqual(
                MemoryRequestScheduler(root).new_lobe_defaults()["index_mode"], "kv_budget"
            )
            self.assertEqual(reborn.snapshot()["router_default_kv_bits"], 2)

    def test_a_corrupt_config_value_falls_back_instead_of_crashing_boot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mcp_hub_config.json").write_text(
                json.dumps(
                    {
                        "router_default_index_mode": "teleportation",
                        "router_default_slot_budget": -4,
                        "router_default_compile_policy": "shred_everything",
                        "router_default_kv_bits": 99,
                    }
                ),
                encoding="utf-8",
            )
            sched = MemoryRequestScheduler(root)
            self.assertEqual(
                sched.new_lobe_defaults(),
                {
                    "index_mode": INDEX_MODE_DEFAULT_NEW,
                    "slot_budget": SLOT_BUDGET_MIN,
                    "compile_policy": COMPILE_POLICY_DEFAULT,
                    "kv_bits": KV_BITS_DEFAULT,
                },
            )

    def test_turning_experimental_off_takes_the_default_back_to_a_stable_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sched = MemoryRequestScheduler(Path(tmp))
            sched.update_settings(experimental_index_modes=True)
            sched.update_settings(router_default_index_mode=INDEX_MODES_EXPERIMENTAL[0])
            self.assertEqual(sched.router_default_index_mode, INDEX_MODES_EXPERIMENTAL[0])
            # Disabling the architectures must not leave the router stamping one.
            sched.update_settings(experimental_index_modes=False)
            self.assertEqual(sched.router_default_index_mode, INDEX_MODE_DEFAULT_NEW)

    def test_the_format_travels_with_a_backup_bundle(self) -> None:
        from neuroqwen.memory_hub import export_memory_bundle, import_memory_bundle

        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as dst_dir:
            src = MemoryRequestScheduler(Path(src_dir))
            src.update_settings(
                router_default_index_mode="kv_budget",
                router_default_slot_budget=65536,
                router_default_compile_policy="full_rebuild",
                router_default_kv_bits=1,
            )
            bundle = export_memory_bundle(
                Path(src_dir), engine=None, scheduler=src, scope="global", include_settings=True
            )
            self.assertEqual(bundle["settings"]["router_default_kv_bits"], 1)

            dst = MemoryRequestScheduler(Path(dst_dir))
            engine = _ProbeEngine()
            import_memory_bundle(engine, bundle, scheduler=dst, import_settings=True)
            self.assertEqual(
                dst.new_lobe_defaults(),
                {
                    "index_mode": "kv_budget",
                    "slot_budget": 65536,
                    "compile_policy": "full_rebuild",
                    "kv_bits": 1,
                },
            )


class RouterCreatePathTests(unittest.TestCase):
    """Every category the router creates on its own carries the configured format."""

    def test_default_is_the_full_hidden_layer_map(self) -> None:
        router = CoreRouterManager()
        engine = _ProbeEngine()
        router._create_global_lobe(engine, "家庭日程", "家人安排与纪念日")
        self.assertEqual(len(engine.calls), 1)
        call = engine.calls[0]
        self.assertEqual(call["index_mode"], INDEX_MODE_DEFAULT_NEW)
        self.assertEqual(call["lobe_type"], "global")
        self.assertEqual(call["slot_budget"], SLOT_BUDGET_DEFAULT)
        self.assertEqual(call["compile_policy"], COMPILE_POLICY_DEFAULT)
        self.assertEqual(call["kv_bits"], KV_BITS_DEFAULT)

    def test_configured_kv_format_reaches_create_lobe(self) -> None:
        router = CoreRouterManager()
        applied = router.set_new_lobe_defaults(
            {
                "index_mode": "kv_budget",
                "slot_budget": 98304,
                "compile_policy": "auto_prune",
                "kv_bits": 2,
            }
        )
        self.assertEqual(applied["index_mode"], "kv_budget")

        engine = _ProbeEngine()
        router._create_global_lobe(engine, "订单支付服务", "支付链路与对账")
        router._create_global_lobe(engine, "neuroqwen_v9", "项目记忆", project_name="neuroqwen_v9")
        self.assertEqual(len(engine.calls), 2)
        for call in engine.calls:
            self.assertEqual(call["index_mode"], "kv_budget")
            self.assertEqual(call["slot_budget"], 98304)
            self.assertEqual(call["compile_policy"], "auto_prune")
            self.assertEqual(call["kv_bits"], 2)

    def test_a_junk_mirror_does_not_break_the_create_path(self) -> None:
        router = CoreRouterManager()
        router.new_lobe_defaults = {"index_mode": "nonsense", "kv_bits": 77}
        engine = _ProbeEngine()
        router._create_global_lobe(engine, "杂项", "暂存")
        call = engine.calls[0]
        self.assertEqual(call["index_mode"], INDEX_MODE_DEFAULT_NEW)
        self.assertEqual(call["kv_bits"], KV_BITS_DEFAULT)


class SettingsRouteTests(unittest.TestCase):
    """The HTTP surface, with no weights loaded (the settings routes are model-free)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.app = srv.create_app(None, state_root=self.root)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_get_exposes_the_format_without_a_model(self) -> None:
        st = self.client.get("/api/settings").json()["settings"]
        self.assertEqual(st["router_default_index_mode"], INDEX_MODE_DEFAULT_NEW)
        self.assertEqual(st["router_default_slot_budget"], SLOT_BUDGET_DEFAULT)
        self.assertEqual(st["router_default_compile_policy"], COMPILE_POLICY_DEFAULT)
        self.assertEqual(st["router_default_kv_bits"], KV_BITS_DEFAULT)

    def test_post_persists_and_re_mirrors_onto_the_live_router(self) -> None:
        res = self.client.post(
            "/api/settings",
            json={
                "router_default_index_mode": "kv_budget",
                "router_default_slot_budget": 73728,
                "router_default_compile_policy": "auto_prune",
                "router_default_kv_bits": 4,
            },
        )
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(body["router_default_index_mode"], "kv_budget")
        self.assertEqual(body["router_default_slot_budget"], 73728)

        # The running router — not just the config file — now stamps the new format.
        router = self.app.state.core_router
        self.assertEqual(
            router.new_lobe_defaults,
            {
                "index_mode": "kv_budget",
                "slot_budget": 73728,
                "compile_policy": "auto_prune",
                "kv_bits": 4,
            },
        )
        engine = _ProbeEngine()
        router._create_global_lobe(engine, "新分类", "描述")
        self.assertEqual(engine.calls[0]["index_mode"], "kv_budget")
        self.assertEqual(engine.calls[0]["kv_bits"], 4)

        # And it is what the page reads back.
        st = self.client.get("/api/settings").json()["settings"]
        self.assertEqual(st["router_default_compile_policy"], "auto_prune")

    def test_out_of_range_values_are_refused_by_the_request_model(self) -> None:
        for payload in (
            {"router_default_index_mode": "teleportation"},
            {"router_default_compile_policy": "shred_everything"},
            {"router_default_kv_bits": 9},
            {"router_default_slot_budget": 12},
            {"router_default_slot_budget": SLOT_BUDGET_MAX + 1},
        ):
            res = self.client.post("/api/settings", json=payload)
            self.assertEqual(res.status_code, 422, f"{payload} -> {res.status_code}")

    def test_an_experimental_default_needs_the_experimental_switch(self) -> None:
        exp = INDEX_MODES_EXPERIMENTAL[0]
        res = self.client.post("/api/settings", json={"router_default_index_mode": exp})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertRegex(res.json()["detail"], "实验|[Ee]xperimental")
        self.assertEqual(
            self.client.get("/api/settings").json()["settings"]["router_default_index_mode"],
            INDEX_MODE_DEFAULT_NEW,
        )

        # Enabling the architectures in the same request is enough.
        res = self.client.post(
            "/api/settings",
            json={"experimental_index_modes": True, "router_default_index_mode": exp},
        )
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["router_default_index_mode"], exp)
        # Re-saving the format already stored stays allowed.
        self.client.post("/api/settings", json={"experimental_index_modes": False})
        self.assertEqual(
            self.client.get("/api/settings").json()["settings"]["router_default_index_mode"],
            INDEX_MODE_DEFAULT_NEW,
        )


class StudioCardTests(unittest.TestCase):
    def _script(self) -> str:
        blocks = re.findall(r"<script>(.*?)</script>", srv.STUDIO_HTML, re.S)
        self.assertEqual(len(blocks), 1)
        return blocks[0]

    def test_the_settings_card_ships_with_its_controls(self) -> None:
        html = srv.STUDIO_HTML
        for ident in (
            "settingsRouterIndexMode",
            "settingsRouterKvWrap",
            "settingsRouterSlotBudget",
            "settingsRouterCompilePolicy",
            "settingsRouterKvBits",
            "settingsRouterModeHint",
            "settingsRouterFmtBadge",
            "saveRouterStorageFormat",
            "renderRouterStorageFormat",
        ):
            self.assertIn(ident, html, f"{ident} missing from the studio page")
        # The architecture dropdown is still built in JS, like the other two.
        self.assertNotIn('<option value="hidden_ms"', html)
        self.assertNotIn('<option value="kv_budget"', html)

    def test_the_card_renders_and_reads_back_what_it_shows(self) -> None:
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
const errors = [];
const sandbox = {
  console: { log() {}, warn() {}, error: (...a) => errors.push(a.map(String).join(' ')) },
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
  Option: function (text, value, defSel, sel) {
    return { text, value, defaultSelected: !!defSel, selected: !!sel, disabled: false };
  },
  setTimeout: () => 0,
  clearTimeout() {},
  fetch: async () => ({ ok: true, json: async () => ({}) }),
};
sandbox.window.document = sandbox.document;
sandbox.globalThis = sandbox;
vm.runInNewContext(script, sandbox);

function fail(code, what) { console.error('UNEXPECTED:', JSON.stringify(what)); process.exit(code); }

// 1) The hidden-layer default: the K/V block stays hidden.
sandbox.renderRouterStorageFormat({
  router_default_index_mode: 'hidden_ms',
  router_default_slot_budget: 57344,
  router_default_compile_policy: 'uncapped',
  router_default_kv_bits: 3,
});
if (errors.length) fail(1, errors);
if (getEl('settingsRouterIndexMode').value !== 'hidden_ms') fail(2, getEl('settingsRouterIndexMode').value);
if (getEl('settingsRouterKvWrap').style.display !== 'none') fail(3, getEl('settingsRouterKvWrap').style.display);
if (!getEl('settingsRouterFmtBadge').textContent) fail(4, 'empty badge');

// 2) The K/V synaptic field: the retention block shows, and the budget input is
//    disabled only while the policy keeps everything.
sandbox.renderRouterStorageFormat({
  router_default_index_mode: 'kv_budget',
  router_default_slot_budget: 98304,
  router_default_compile_policy: 'auto_prune',
  router_default_kv_bits: 2,
});
if (errors.length) fail(5, errors);
if (getEl('settingsRouterIndexMode').value !== 'kv_budget') fail(6, getEl('settingsRouterIndexMode').value);
if (getEl('settingsRouterKvWrap').style.display !== 'block') fail(7, getEl('settingsRouterKvWrap').style.display);
if (getEl('settingsRouterSlotBudget').disabled !== false) fail(8, 'budget input should be editable');

// 3) What the save handler would post is exactly what the card shows.
const read = sandbox.readSlotOpts(
  'settingsRouterSlotBudget', 'settingsRouterCompilePolicy', 'settingsRouterIndexMode', 'settingsRouterKvBits');
if (read.index_mode !== 'kv_budget') fail(9, read);
if (read.slot_budget !== 98304) fail(10, read);
if (read.compile_policy !== 'auto_prune') fail(11, read);
if (read.kv_bits !== 2) fail(12, read);

// 4) An uncapped policy locks the budget input, as in the create form.
sandbox.renderRouterStorageFormat({
  router_default_index_mode: 'kv_budget',
  router_default_compile_policy: 'uncapped',
  router_default_kv_bits: 1,
});
if (getEl('settingsRouterSlotBudget').disabled !== true) fail(13, 'budget input should be locked');
if (errors.length) fail(14, errors);
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as sf, \
             tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as hf:
            sf.write(self._script())
            hf.write(harness)
            script_path, harness_path = sf.name, hf.name
        try:
            res = subprocess.run([node, harness_path, script_path], capture_output=True, text=True)
        finally:
            Path(script_path).unlink(missing_ok=True)
            Path(harness_path).unlink(missing_ok=True)
        self.assertEqual(res.returncode, 0, (res.stdout + res.stderr)[:2000])


if __name__ == "__main__":
    unittest.main(verbosity=2)
