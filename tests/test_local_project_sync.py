"""
Tests for Local Project Directory Tree browser, per-lobe manifest persistence,
SHA-256 hash-based incremental updates (delete-old-before-update), multi-directory
selection, and secondary paste incremental updates.

Fast & self-contained: uses a tiny randomly initialized Qwen3 model (no downloaded weights).
Run: .venv/bin/python -m unittest tests.test_local_project_sync -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroqwen import project_fs, server  # noqa: E402
from tests.test_uncapped_and_kv_bits import _make_mini_engine, _tiny_qwen3_hd128  # noqa: E402


def _make_sample_workspace(root: Path) -> dict[str, Path]:
    """Create two mock local project directories with nested subdirs, ignored dirs, and a binary file."""
    proj_a = root / "proj_alpha"
    (proj_a / "src" / "core").mkdir(parents=True)
    (proj_a / ".git").mkdir(parents=True)
    (proj_a / "node_modules" / "pkg").mkdir(parents=True)

    f_main = proj_a / "src" / "main.py"
    f_main.write_text(
        "def boot_alpha():\n    return 'ALPHA_VERSION_1'\n",
        encoding="utf-8",
    )
    f_util = proj_a / "src" / "core" / "util.py"
    f_util.write_text(
        "def helper_sum(a, b):\n    return a + b\n",
        encoding="utf-8",
    )
    f_readme = proj_a / "README.md"
    f_readme.write_text(
        "# Alpha Project\n\nThis is the alpha documentation paragraph for memory testing.\n",
        encoding="utf-8",
    )
    f_png = proj_a / "logo.png"
    f_png.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 32)
    (proj_a / ".git" / "config").write_text("[core]\n\trepositoryformatversion = 0\n", encoding="utf-8")
    (proj_a / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")

    proj_b = root / "proj_beta"
    (proj_b / "lib").mkdir(parents=True)
    f_beta = proj_b / "lib" / "worker.py"
    f_beta.write_text(
        "class BetaWorker:\n    def run(self):\n        return 'BETA_JOB'\n",
        encoding="utf-8",
    )
    return {
        "proj_a": proj_a,
        "proj_b": proj_b,
        "f_main": f_main,
        "f_util": f_util,
        "f_readme": f_readme,
        "f_png": f_png,
        "f_beta": f_beta,
    }


class ProjectFsTests(unittest.TestCase):
    def test_roots_list_expand_collect_and_restore(self) -> None:
        roots = project_fs.list_fs_roots()
        self.assertTrue(len(roots) >= 1)
        self.assertTrue(all(r["is_dir"] and os.path.isdir(r["path"]) for r in roots))

        with tempfile.TemporaryDirectory() as tmp:
            ws = _make_sample_workspace(Path(tmp))
            proj_a = str(ws["proj_a"])

            # 1) Single-level list hides dot-dirs by default and marks node_modules ignored
            listing = project_fs.list_dir_entries(proj_a, show_hidden=False)
            names = [e["name"] for e in listing["entries"]]
            self.assertIn("src", names)
            self.assertIn("README.md", names)
            self.assertIn("logo.png", names)
            self.assertNotIn(".git", names)
            nm = next(e for e in listing["entries"] if e["name"] == "node_modules")
            self.assertTrue(nm["is_ignored"])
            png_ent = next(e for e in listing["entries"] if e["name"] == "logo.png")
            self.assertTrue(png_ent["is_binary"])
            self.assertEqual(png_ent["size_bytes"], ws["f_png"].stat().st_size)

            # 2) Right-click recursive expand_subtree computes exact bottom-up sizes and skips ignored dirs
            exp = project_fs.expand_subtree(proj_a, show_hidden=False)
            self.assertIn(project_fs.normalize_fs_path(str(ws["proj_a"] / "src" / "core")), exp["expanded_dirs"])
            self.assertNotIn(project_fs.normalize_fs_path(str(ws["proj_a"] / "node_modules")), exp["expanded_dirs"])
            expected_total = (
                ws["f_main"].stat().st_size
                + ws["f_util"].stat().st_size
                + ws["f_readme"].stat().st_size
                + ws["f_png"].stat().st_size
            )
            self.assertEqual(exp["total_bytes"], expected_total)
            self.assertEqual(exp["dir_sizes"][project_fs.normalize_fs_path(proj_a)], expected_total)

            # 3) One-click folder collect skips binary files by default and includes them when requested
            col = project_fs.collect_dir_files(proj_a, include_binary=False, show_hidden=False)
            col_paths = {f["path"] for f in col["files"]}
            self.assertEqual(
                col_paths,
                {
                    project_fs.normalize_fs_path(str(ws["f_main"])),
                    project_fs.normalize_fs_path(str(ws["f_util"])),
                    project_fs.normalize_fs_path(str(ws["f_readme"])),
                },
            )
            self.assertEqual(col["skipped_binary"], 1)

            col_bin = project_fs.collect_dir_files(proj_a, include_binary=True, show_hidden=False)
            self.assertEqual(len(col_bin["files"]), 4)

            # 4) Restore saved expanded paths + selected files in one round-trip
            restored = project_fs.restore_tree_paths(
                expanded_paths=[str(ws["proj_a"] / "src"), str(ws["proj_b"])],
                selected_files=[str(ws["f_util"]), str(ws["f_beta"])],
                show_hidden=False,
            )
            norm_core = project_fs.normalize_fs_path(str(ws["proj_a"] / "src" / "core"))
            norm_lib = project_fs.normalize_fs_path(str(ws["proj_b"] / "lib"))
            self.assertIn(norm_core, restored["children_by_dir"])
            self.assertIn(norm_lib, restored["children_by_dir"])
            self.assertEqual(
                restored["file_sizes"][project_fs.normalize_fs_path(str(ws["f_util"]))],
                ws["f_util"].stat().st_size,
            )


class IncrementalLocalProjectSyncTests(unittest.TestCase):
    def test_multi_dir_hash_incremental_sync_and_secondary_paste(self) -> None:
        model = _tiny_qwen3_hd128(n_layers=8)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = _make_sample_workspace(tmp_path / "workspace")
            eng = _make_mini_engine(tmp_path / "state", model)
            eng.topology_cache = {}
            eng._compiled_pool_cache = {}
            eng.brain._fast_batch_encode = lambda lines: [
                eng.brain.tokenizer.encode(s, add_special_tokens=False) for s in lines
            ]
            eng.brain.EPISODE_GAP_SECONDS = 1800.0

            # Create a fresh lobe (kv_budget uncapped 3-bit)
            lobe_res = eng.create_lobe(
                "代码项目库",
                compile_policy="uncapped",
                index_mode="kv_budget",
                kv_bits=3,
            )
            lid = lobe_res["lobe"]["lobe_id"]

            # 1) Initial sync across TWO directories (`proj_alpha` + `proj_beta`)
            sel_initial = [
                str(ws["f_main"]),
                str(ws["f_util"]),
                str(ws["f_readme"]),
                str(ws["f_png"]),  # binary -> skipped cleanly
                str(ws["f_beta"]),
            ]
            exp_initial = [str(ws["proj_a"]), str(ws["proj_a"] / "src"), str(ws["proj_b"])]
            done1 = None
            for ev in eng.sync_local_project_stream(
                lid,
                selected_files=sel_initial,
                selected_dirs=[str(ws["proj_a"]), str(ws["proj_b"])],
                expanded_paths=exp_initial,
                split_mode="file_path",
            ):
                if ev.get("stage") == "done":
                    done1 = ev
            self.assertIsNotNone(done1)
            self.assertEqual(done1["added_files"], 4)
            self.assertEqual(done1["modified_files"], 0)
            self.assertEqual(done1["unchanged_files"], 0)
            self.assertEqual(done1["skipped_files"], 1)
            self.assertGreaterEqual(done1["chunks_implanted"], 4)

            mf1 = eng.get_lobe_project_manifest(lid)
            norm_main = project_fs.normalize_fs_path(str(ws["f_main"]))
            norm_util = project_fs.normalize_fs_path(str(ws["f_util"]))
            norm_beta = project_fs.normalize_fs_path(str(ws["f_beta"]))
            old_main_ids = list(mf1["files"][norm_main]["engram_ids"])
            old_util_ids = list(mf1["files"][norm_util]["engram_ids"])
            old_beta_ids = list(mf1["files"][norm_beta]["engram_ids"])
            self.assertEqual(len(mf1["expanded_paths"]), 3)

            # Verify status exposes linked folder groups
            st1 = eng.get_status()
            card1 = next(c for c in st1["lobes"] if c["lobe_id"] == lid)
            self.assertTrue(card1["local_project"]["has_project"])
            self.assertEqual(len(card1["local_project"]["folder_groups"]), 2)

            # 2) Re-sync with ZERO file changes -> SHA-256 hash skips ALL files (0 re-import!)
            done2 = None
            for ev in eng.sync_local_project_stream(
                lid,
                selected_files=sel_initial,
                selected_dirs=[str(ws["proj_a"]), str(ws["proj_b"])],
                expanded_paths=exp_initial,
                split_mode="file_path",
            ):
                if ev.get("stage") == "done":
                    done2 = ev
            self.assertEqual(done2["added_files"], 0)
            self.assertEqual(done2["modified_files"], 0)
            self.assertEqual(done2["unchanged_files"], 4)
            self.assertEqual(done2["chunks_implanted"], 0)
            self.assertEqual(done2["deleted_old_chunks"], 0)

            # 3) Modify `main.py`, add new `proj_gamma/extra.py`, and deselect `proj_beta/lib/worker.py`
            ws["f_main"].write_text(
                "def boot_alpha():\n    return 'ALPHA_VERSION_2_UPDATED'\n",
                encoding="utf-8",
            )
            proj_c = tmp_path / "workspace" / "proj_gamma"
            proj_c.mkdir(parents=True)
            f_extra = proj_c / "extra.py"
            f_extra.write_text("def extra_feature():\n    return 'GAMMA_NEW'\n", encoding="utf-8")

            sel_round3 = [str(ws["f_main"]), str(ws["f_util"]), str(ws["f_readme"]), str(f_extra)]
            exp_round3 = exp_initial + [str(proj_c)]
            done3 = None
            for ev in eng.sync_local_project_stream(
                lid,
                selected_files=sel_round3,
                selected_dirs=[str(ws["proj_a"]), str(proj_c)],
                expanded_paths=exp_round3,
                split_mode="file_path",
            ):
                if ev.get("stage") == "done":
                    done3 = ev
            self.assertEqual(done3["added_files"], 1)
            self.assertEqual(done3["modified_files"], 1)
            self.assertEqual(done3["unchanged_files"], 2)
            self.assertEqual(done3["removed_files"], 1)
            self.assertEqual(done3["deleted_old_chunks"], len(old_main_ids) + len(old_beta_ids))

            # Old chunks of modified `main.py` & removed `worker.py` MUST be gone from SQLite & field!
            with eng._connect_db(lid) as conn:
                rows = conn.execute("SELECT engram_id, raw_text FROM engrams;").fetchall()
            db_map = {int(r[0]): str(r[1]) for r in rows}
            for oid in old_main_ids + old_beta_ids:
                self.assertNotIn(oid, db_map, "Old chunk of modified/removed file must be deleted!")
            # Unchanged `util.py` MUST keep its exact original engram IDs!
            for uid in old_util_ids:
                self.assertIn(uid, db_map)
            joined_all = "\n".join(db_map.values())
            self.assertNotIn("ALPHA_VERSION_1", joined_all)
            self.assertIn("ALPHA_VERSION_2_UPDATED", joined_all)
            self.assertIn("GAMMA_NEW", joined_all)
            self.assertNotIn("BETA_JOB", joined_all)

            # Verify compiled synaptic field excised deleted IDs and compiled new IDs
            fld = eng._ensure_lobe_field_loaded(lid)
            self.assertTrue(fld.ready)
            fld_eids = set(int(x) for x in fld.slot_engram_ids.tolist() if int(x) >= 0)
            for oid in old_main_ids + old_beta_ids:
                self.assertNotIn(oid, fld_eids)
            mf3 = eng.get_lobe_project_manifest(lid)
            for new_id in mf3["files"][norm_main]["engram_ids"]:
                self.assertIn(new_id, fld_eids)

            # 4) Secondary paste ABOVE the indexed project:
            #    4a) Plain text article paste works cleanly without touching project files
            paste_plain_done = None
            for ev in eng.ingest_external_data_stream(
                "这是一段二次粘贴补充的架构设计笔记，不会影响已选本地项目文件。",
                lobe_id=lid,
                split_mode="full",
            ):
                if ev.get("stage") == "done":
                    paste_plain_done = ev
            self.assertEqual(paste_plain_done["chunks_implanted"], 1)

            #    4b) Pasting a `<file><file_path>` archive supports hash dedup + delete-old-on-change
            xml_v1 = (
                "<file><file_path>docs/api.py</file_path><file_content>"
                "def api_v(): return 'PASTE_V1'\n"
                "</file_content></file>\n"
                "<file><file_path>docs/const.py</file_path><file_content>"
                "CONST_X = 42\n"
                "</file_content></file>"
            )
            p1 = [e for e in eng.ingest_external_data_stream(xml_v1, lobe_id=lid, split_mode="file_path") if e.get("stage") == "done"][-1]
            self.assertEqual(p1["added_files"], 2)
            self.assertEqual(p1["skipped_unchanged_files"], 0)

            # Re-paste exact same archive -> 2 skipped, 0 implanted
            p2 = [e for e in eng.ingest_external_data_stream(xml_v1, lobe_id=lid, split_mode="file_path") if e.get("stage") == "done"][-1]
            self.assertEqual(p2["skipped_unchanged_files"], 2)
            self.assertEqual(p2["chunks_implanted"], 0)

            # Re-paste with `docs/api.py` modified -> deletes old `docs/api.py`, skips `docs/const.py`
            xml_v2 = xml_v1.replace("PASTE_V1", "PASTE_V2_FIXED")
            p3 = [e for e in eng.ingest_external_data_stream(xml_v2, lobe_id=lid, split_mode="file_path") if e.get("stage") == "done"][-1]
            self.assertEqual(p3["skipped_unchanged_files"], 1)
            self.assertEqual(p3["updated_files"], 1)
            self.assertGreaterEqual(p3["deleted_old_chunks"], 1)

            with eng._connect_db(lid) as conn:
                all_txt = "\n".join(r[0] for r in conn.execute("SELECT raw_text FROM engrams;").fetchall())
            self.assertNotIn("PASTE_V1", all_txt)
            self.assertIn("PASTE_V2_FIXED", all_txt)
            self.assertIn("二次粘贴补充的架构设计笔记", all_txt)
            self.assertIn("ALPHA_VERSION_2_UPDATED", all_txt)

            # Re-syncing local project MUST NOT delete pasted files!
            done4 = [
                e for e in eng.sync_local_project_stream(
                    lid,
                    selected_files=sel_round3,
                    selected_dirs=[str(ws["proj_a"]), str(proj_c)],
                    expanded_paths=exp_round3,
                    split_mode="file_path",
                )
                if e.get("stage") == "done"
            ][-1]
            self.assertEqual(done4["removed_files"], 0)
            with eng._connect_db(lid) as conn:
                all_txt2 = "\n".join(r[0] for r in conn.execute("SELECT raw_text FROM engrams;").fetchall())
            self.assertIn("PASTE_V2_FIXED", all_txt2)
            self.assertIn("二次粘贴补充的架构设计笔记", all_txt2)


class ProjectApiRoutesTests(unittest.TestCase):
    def test_fs_routes_and_studio_markup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = _make_sample_workspace(tmp_path / "ws")
            app = server.create_app(None, state_root=tmp_path / "state")
            client = TestClient(app)

            # Studio HTML includes the new Local Project UI hooks
            html = client.get("/").text
            for elem_id in ("pickProjectBtn", "localProjectModal", "projTreeCtxMenu", "writeLobeProjectStrip"):
                self.assertIn(elem_id, html)

            # Model-free filesystem routes respond cleanly
            r_roots = client.get("/api/fs/roots")
            self.assertEqual(r_roots.status_code, 200)
            self.assertTrue(len(r_roots.json()["roots"]) >= 1)

            r_list = client.get("/api/fs/list", params={"path": str(ws["proj_a"])})
            self.assertEqual(r_list.status_code, 200)
            self.assertTrue(any(e["name"] == "src" for e in r_list.json()["entries"]))

            r_exp = client.post("/api/fs/expand_all", json={"path": str(ws["proj_a"]), "show_hidden": False})
            self.assertEqual(r_exp.status_code, 200)
            self.assertGreater(r_exp.json()["total_bytes"], 0)

            r_col = client.post("/api/fs/collect_dir", json={"path": str(ws["proj_a"]), "include_binary": False})
            self.assertEqual(r_col.status_code, 200)
            self.assertEqual(len(r_col.json()["files"]), 3)

            r_rst = client.post(
                "/api/fs/restore",
                json={"expanded_paths": [str(ws["proj_a"])], "selected_files": [str(ws["f_main"])]},
            )
            self.assertEqual(r_rst.status_code, 200)
            self.assertIn(project_fs.normalize_fs_path(str(ws["f_main"])), r_rst.json()["file_sizes"])

    def test_lobe_project_http_save_and_sse_sync_stream(self) -> None:
        import asyncio

        model = _tiny_qwen3_hd128(n_layers=8)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = _make_sample_workspace(tmp_path / "ws")
            eng = _make_mini_engine(tmp_path / "state", model)
            eng.topology_cache = {}
            eng._compiled_pool_cache = {}
            eng.brain._fast_batch_encode = lambda lines: [
                eng.brain.tokenizer.encode(s, add_special_tokens=False) for s in lines
            ]
            eng.brain.EPISODE_GAP_SECONDS = 1800.0
            eng.brain.model_path = "/fake/tiny-qwen3"
            eng.brain.model_family = "qwen3"
            eng.brain.gdn_layer_indices = []

            orig_cls = server.SubconsciousEngramEngine
            server.SubconsciousEngramEngine = lambda *_a, **_k: eng  # type: ignore[assignment]
            try:
                app = server.create_app(eng.brain, state_root=tmp_path / "state")
            finally:
                server.SubconsciousEngramEngine = orig_cls  # type: ignore[assignment]

            lobe_res = eng.create_lobe(
                "HTTP项目测试", compile_policy="uncapped", index_mode="kv_budget", kv_bits=3
            )
            lid = lobe_res["lobe"]["lobe_id"]

            async def _asgi_req(method: str, path: str, body_obj=None) -> tuple[int, str]:
                raw = json.dumps(body_obj).encode("utf-8") if body_obj is not None else b""
                headers = [(b"content-type", b"application/json")] if body_obj is not None else []
                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": method,
                    "scheme": "http",
                    "path": path,
                    "raw_path": path.encode("utf-8"),
                    "query_string": b"",
                    "headers": headers,
                    "server": ("127.0.0.1", 8000),
                    "client": ("127.0.0.1", 12345),
                }
                sent_body = False
                done_evt = asyncio.Event()
                status_code = 500
                chunks: list[bytes] = []

                async def receive():
                    nonlocal sent_body
                    if not sent_body:
                        sent_body = True
                        return {"type": "http.request", "body": raw, "more_body": False}
                    await done_evt.wait()
                    return {"type": "http.disconnect"}

                async def send(msg):
                    nonlocal status_code
                    if msg["type"] == "http.response.start":
                        status_code = int(msg["status"])
                    elif msg["type"] == "http.response.body":
                        if msg.get("body"):
                            chunks.append(msg["body"])
                        if not msg.get("more_body", False):
                            done_evt.set()

                await app(scope, receive, send)
                return status_code, b"".join(chunks).decode("utf-8")

            async def _run_http() -> None:
                # 1) Save selection & expanded paths via HTTP
                sc, txt = await _asgi_req(
                    "POST",
                    f"/api/lobes/{lid}/project/save",
                    {
                        "selected_files": [str(ws["f_main"]), str(ws["f_util"])],
                        "selected_dirs": [str(ws["proj_a"])],
                        "expanded_paths": [str(ws["proj_a"]), str(ws["proj_a"] / "src")],
                    },
                )
                self.assertEqual(sc, 200)
                self.assertTrue(json.loads(txt)["ok"])

                # 2) Read saved project manifest back via HTTP
                sc_g, txt_g = await _asgi_req("GET", f"/api/lobes/{lid}/project")
                self.assertEqual(sc_g, 200)
                mf = json.loads(txt_g)["manifest"]
                self.assertEqual(len(mf["selected_files"]), 2)
                self.assertEqual(len(mf["expanded_paths"]), 2)

                # 3) Stream full incremental sync + compile via SSE on same thread as MLX
                sc_s, txt_s = await _asgi_req(
                    "POST",
                    f"/api/lobes/{lid}/project/sync/stream",
                    {
                        "selected_files": [str(ws["f_main"]), str(ws["f_util"]), str(ws["f_beta"])],
                        "selected_dirs": [str(ws["proj_a"]), str(ws["proj_b"])],
                        "expanded_paths": [str(ws["proj_a"]), str(ws["proj_b"])],
                        "split_mode": "file_path",
                        "auto_compile": True,
                    },
                )
                self.assertEqual(sc_s, 200)
                evts = [
                    json.loads(ln[6:])
                    for ln in txt_s.splitlines()
                    if ln.startswith("data: ")
                ]
                stages = [e.get("stage") for e in evts]
                self.assertIn("scan", stages)
                self.assertIn("scan_done", stages)
                self.assertIn("done", stages)
                done = [e for e in evts if e.get("stage") == "done"][-1]
                self.assertEqual(done["added_files"], 3)
                self.assertEqual(done["unchanged_files"], 0)
                self.assertTrue(done["local_project"]["has_project"])
                self.assertEqual(len(done["local_project"]["folder_groups"]), 2)

                # 4) Second SSE sync with 1 modified file and 2 unchanged files (delete old -> re-import -> compile)
                ws["f_beta"].write_text(
                    "class BetaWorker:\n    def run(self):\n        return 'BETA_V2'\n",
                    encoding="utf-8",
                )
                sc_s2, txt_s2 = await _asgi_req(
                    "POST",
                    f"/api/lobes/{lid}/project/sync/stream",
                    {
                        "selected_files": [str(ws["f_main"]), str(ws["f_util"]), str(ws["f_beta"])],
                        "selected_dirs": [str(ws["proj_a"]), str(ws["proj_b"])],
                        "expanded_paths": [str(ws["proj_a"]), str(ws["proj_b"])],
                        "split_mode": "file_path",
                        "auto_compile": True,
                    },
                )
                self.assertEqual(sc_s2, 200)
                done2 = [
                    json.loads(ln[6:])
                    for ln in txt_s2.splitlines()
                    if ln.startswith("data: ")
                ][-1]
                self.assertEqual(done2["stage"], "done")
                self.assertEqual(done2["unchanged_files"], 2)
                self.assertEqual(done2["modified_files"], 1)
                self.assertGreaterEqual(done2["deleted_old_chunks"], 1)

            asyncio.run(_run_http())


if __name__ == "__main__":
    unittest.main(verbosity=2)
