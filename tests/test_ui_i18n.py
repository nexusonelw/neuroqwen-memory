"""
Studio interface language (English default / 中文):
  - every Chinese text run in the page has an English entry and every Chinese JS
    literal goes through `t(...)` (tools/ui_i18n_check.py)
  - the browser-side `t()` produces exactly what the reference Python splitter does
  - `/` serves English by default and Chinese once `ui_language` is set to "zh"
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

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from neuroqwen import server as srv  # noqa: E402
from neuroqwen.ui_i18n import DEFAULT_UI_LANGUAGE, UI_DATA_EN, UI_TEXT_EN  # noqa: E402
import ui_i18n_check  # noqa: E402


class TranslationCoverageTests(unittest.TestCase):
    def test_every_chinese_run_is_translated_and_wrapped(self) -> None:
        missing, unwrapped = ui_i18n_check.check(srv.STUDIO_HTML, UI_TEXT_EN)
        self.assertEqual(missing, [], "add these to neuroqwen/ui_i18n.py")
        self.assertEqual(unwrapped, [], "wrap these JS literals in t(...)")

    def test_nothing_in_the_page_script_shadows_t(self) -> None:
        # A local `const t = …` hides the translator and every `t('…')` in that
        # function throws "t is not a function" at runtime.
        self.assertEqual(ui_i18n_check.shadowed_t(srv.STUDIO_HTML), [])

    def test_no_english_value_still_contains_chinese_except_kept_labels(self) -> None:
        han = re.compile(r"[㐀-鿿]")
        # The unconfirmed tag is part of stored memory text, so it is quoted verbatim;
        # the language card keeps its Chinese label so Chinese readers can find it.
        allowed = {"中文", "界面语言", "🌐 界面语言 · Language"}
        leaked = [
            k for k, v in UI_TEXT_EN.items()
            if han.search(v.replace("〔⚠未确认〕", "")) and k not in allowed
        ]
        self.assertEqual(leaked, [])

    def test_reference_splitter_keeps_markup_and_code(self) -> None:
        src = '<button class="secondary xs" title="单独挂载此区块" onclick="solo(\'x\')">仅用此块</button>'
        out, miss = ui_i18n_check.translate(src, UI_TEXT_EN)
        self.assertEqual(miss, [])
        self.assertEqual(
            out,
            '<button class="secondary xs" title="Mount this lobe alone" onclick="solo(\'x\')">Use only this</button>',
        )


@unittest.skipUnless(shutil.which("node"), "node is required to run the page script")
class BrowserTranslateParityTests(unittest.TestCase):
    def test_js_t_matches_python_reference(self) -> None:
        page = srv.render_studio_html("en")
        js = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
        start = js.index("const I18N_EN =")
        end = js.index("/** Translate the static markup")
        block = js[start:end]
        samples = [
            ["新的会话", 0],
            ["  📌 项目：", 0],
            ['<span class="tag blue">🌐 全局记忆</span>', 0],
            ["')\">📁 编辑项目", 0],
            ["当前筛选 ", 2],
            ["块", 3],
            ["】(", 3],
            ["、", 0],
            ["完全不在词表中的一句话", 0],
            ["plain english", 0],
        ]
        data = ["Qwen3.5/3.8 线性GDN+全注意力混合突触 · MoE", "Hadamard 2-bit 9B，3.4 GB 常驻"]
        script = (
            block
            + "\nconst S = " + json.dumps(samples, ensure_ascii=False) + ";"
            + "\nconst D = " + json.dumps(data, ensure_ascii=False) + ";"
            + "\nconsole.log(JSON.stringify([S.map(([s, p]) => t(s, p)), D.map(tData)]));\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as fh:
            fh.write(script)
            path = fh.name
        res = subprocess.run(["node", path], capture_output=True, text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr[:2000])
        got, got_data = json.loads(res.stdout.strip().splitlines()[-1])
        want = [ui_i18n_check.translate(s, UI_TEXT_EN, p)[0] for s, p in samples]
        self.assertEqual(got, want)
        self.assertEqual(got[0], "New chat")
        self.assertEqual(got[2], '<span class="tag blue">🌐 Global memory</span>')
        self.assertEqual(got[5], " chunks ")
        self.assertEqual(got[6], "”(")
        self.assertEqual(got[7], ", ")
        self.assertEqual(got[8], "完全不在词表中的一句话")
        self.assertEqual(got_data, [ui_i18n_check.translate_data(d, UI_DATA_EN) for d in data])
        self.assertEqual(got_data[0], "Qwen3.5/3.8 hybrid linear-GDN + full-attention synapses · MoE")


class CatalogDataTranslationTests(unittest.TestCase):
    def test_every_catalog_label_and_note_translates_fully(self) -> None:
        from neuroqwen import model_downloader as md
        from neuroqwen.model_registry import classify_model_family

        han = re.compile(r"[\u3400-\u9fff]")
        texts = [label for _fam, label in md.FAMILY_GROUPS]
        for ch in md.channels_payload():
            texts += [ch.get("label", ""), ch.get("note", "")]
        for row in md.catalog_payload({}):
            texts += [row.get("note", ""), row.get("arch_label", "")]
        for mt in ("prism_hadamard_qwen35", "qwen3_5", "gemma4", "gpt_oss", "qwen3"):
            for moe in (False, True):
                texts.append(classify_model_family(mt, mt, moe)[1])
        left = [x for x in texts if han.search(ui_i18n_check.translate_data(x, UI_DATA_EN))]
        self.assertEqual(left, [])


class LanguageSettingTests(unittest.TestCase):
    def test_default_is_english_and_switch_persists(self) -> None:
        from neuroqwen.ui_i18n import L, set_ui_language

        self.addCleanup(set_ui_language, "en")  # the setting is process-wide
        self.assertEqual(DEFAULT_UI_LANGUAGE, "en")
        with tempfile.TemporaryDirectory() as td:
            app = srv.create_app(None, state_root=Path(td))
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/settings").json()["settings"]["ui_language"], "en")
                page = client.get("/").text
                self.assertIn('<html lang="en">', page)
                self.assertIn("const injected = 'en';", page)
                self.assertNotIn("/*__NQ_I18N_EN__*/", page)
                self.assertIn('"新的会话": "New chat"', page)
                self.assertIn('id="settingsUiLanguage"', page)

                self.assertEqual(client.post("/api/settings", json={"ui_language": "fr"}).status_code, 422)
                out = client.post("/api/settings", json={"ui_language": "zh"}).json()
                self.assertEqual(out["ui_language"], "zh")
                page_zh = client.get("/").text
                self.assertIn('<html lang="zh-CN">', page_zh)
                self.assertIn("const injected = 'zh';", page_zh)
                cfg = json.loads((Path(td) / "mcp_hub_config.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg["ui_language"], "zh")
                # Server-built messages follow the setting too.
                self.assertEqual(L("中文", "English"), "中文")
                self.assertIn("尚未加载底座模型", client.get("/api/verify/summary").json()["detail"])
                client.post("/api/settings", json={"ui_language": "en"})
                self.assertIn("No base model is loaded", client.get("/api/verify/summary").json()["detail"])
                client.post("/api/settings", json={"ui_language": "zh"})

            # Survives a restart.
            app2 = srv.create_app(None, state_root=Path(td))
            with TestClient(app2) as client2:
                self.assertIn("const injected = 'zh';", client2.get("/").text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
