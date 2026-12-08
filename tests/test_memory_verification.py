"""
Tests for project memory (项目记忆) and memory verification (记忆校验):
  - unconfirmed tag helpers, project-name normalization, agent prompt contents
  - small-model writes tagged 'unconfirmed' only while verification is on
  - caller-declared `project` pins reads/writes to that project's own category
  - unconfirmed memories surfaced to external agents on query
  - cursor paging never skips memories as they leave the pending set
  - confirm / skip / delete decisions
  - MCP JSON-RPC routing of `project` and the two verify tools
  - real engine SQLite: verify_status column, tag in indexed text, project-name uniqueness
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neuroqwen import server as srv  # noqa: E402
from neuroqwen.mcp_hub import MCP_TOOLS, handle_mcp_jsonrpc  # noqa: E402
from neuroqwen.memory_hub import CoreRouterManager  # noqa: E402
from neuroqwen.verification import (  # noqa: E402
    UNCONFIRMED_TAG,
    VERIFY_MANUAL,
    VERIFY_UNCONFIRMED,
    add_unconfirmed_tag,
    apply_verification_decision,
    apply_verify_status_to_text,
    build_agent_verification_prompt,
    count_pending,
    find_project_lobe_id,
    has_unconfirmed_tag,
    list_pending_memories,
    normalize_project_name,
    normalize_verify_status,
    strip_unconfirmed_tag,
)
from test_memory_hub_mcp import _FakeEngine  # noqa: E402


class _VerifyFakeEngine(_FakeEngine):
    """`_FakeEngine` plus the verify-status / project-name surface of the real engine."""

    def implant_memory(
        self,
        experience_text: str,
        lobe_id: Optional[str] = None,
        created_at: Optional[float] = None,
        inject_into_working_pool: bool = True,
        record_as_recent: bool = True,
        verify_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        st = normalize_verify_status(verify_status)
        txt = apply_verify_status_to_text(experience_text, st) if st else experience_text
        res = super().implant_memory(
            txt,
            lobe_id=lobe_id,
            created_at=created_at,
            inject_into_working_pool=inject_into_working_pool,
            record_as_recent=record_as_recent,
        )
        self.engrams[lobe_id][res["engram_id"]]["verify_status"] = st
        res["verify_status"] = st
        return res

    def update_memory(
        self,
        engram_id: int,
        new_text: str,
        lobe_id: str,
        updated_at: Optional[float] = None,
        verify_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        row = self.engrams.get(lobe_id, {}).get(int(engram_id))
        if verify_status is not None:
            st = normalize_verify_status(verify_status)
            txt = apply_verify_status_to_text(new_text, st)
        else:
            txt = new_text
            prev = normalize_verify_status(row.get("verify_status")) if row else ""
            st = (prev or VERIFY_UNCONFIRMED) if has_unconfirmed_tag(txt) else ""
        res = super().update_memory(engram_id, txt, lobe_id, updated_at=updated_at)
        if res.get("ok"):
            self.engrams[lobe_id][int(engram_id)]["verify_status"] = st
            res["verify_status"] = st
            res["raw_text"] = txt.strip()
        return res

    def list_lobe_engrams(self, lobe_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        rows = super().list_lobe_engrams(lobe_id, limit)
        for r in rows:
            r.setdefault("verify_status", "")
        return rows

    def get_engram(self, lobe_id: str, engram_id: int) -> Optional[Dict[str, Any]]:
        row = self.engrams.get(lobe_id, {}).get(int(engram_id))
        if row is None:
            return None
        out = dict(row)
        out.setdefault("verify_status", "")
        return out

    def list_engrams_by_verify_status(
        self, lobe_id: str, statuses: List[str], after_engram_id: int = -1, limit: int = 5
    ) -> List[Dict[str, Any]]:
        sts = {normalize_verify_status(s) for s in statuses} - {""}
        rows = [
            dict(r)
            for eid, r in sorted(self.engrams.get(lobe_id, {}).items())
            if eid > after_engram_id and normalize_verify_status(r.get("verify_status")) in sts
        ]
        return rows[:limit]

    def count_engrams_by_verify_status(self, lobe_id: str, statuses: List[str]) -> int:
        sts = {normalize_verify_status(s) for s in statuses} - {""}
        return sum(
            1 for r in self.engrams.get(lobe_id, {}).values() if normalize_verify_status(r.get("verify_status")) in sts
        )

    def set_engram_verify_status(self, lobe_id: str, engram_id: int, status: Optional[str]) -> bool:
        row = self.engrams.get(lobe_id, {}).get(int(engram_id))
        if row is None:
            return False
        row["verify_status"] = normalize_verify_status(status)
        return True

    def set_lobe_project_name(self, lobe_id: str, project_name: str) -> Dict[str, Any]:
        clean = normalize_project_name(project_name)
        for lid, info in self.lobes.items():
            if lid != lobe_id and clean and info.project_name.casefold() == clean.casefold():
                raise ValueError("duplicate project")
        self.lobes[lobe_id].project_name = clean
        return {"ok": True}


def _done(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    return [e for e in events if e.get("done")][-1]


def _add(hub: CoreRouterManager, eng: _VerifyFakeEngine, text: str, **router_json: Any) -> Dict[str, Any]:
    project = router_json.pop("_project", None)
    eng.scripted_router_json = {"action": "add_memory", "target_lobe_ids": [], **router_json}
    return _done(list(hub.stream_routed_request(eng, text, forced_action="add_memory", project_name=project)))


class TagAndPromptHelperTests(unittest.TestCase):
    def test_tag_roundtrip_is_idempotent(self) -> None:
        tagged = add_unconfirmed_tag("登录态改用 Redis 滑动过期")
        self.assertTrue(tagged.endswith(UNCONFIRMED_TAG))
        self.assertEqual(add_unconfirmed_tag(tagged), tagged)
        self.assertEqual(strip_unconfirmed_tag(tagged), "登录态改用 Redis 滑动过期")
        self.assertEqual(apply_verify_status_to_text(tagged, ""), "登录态改用 Redis 滑动过期")
        self.assertEqual(apply_verify_status_to_text("x", VERIFY_MANUAL), add_unconfirmed_tag("x"))
        self.assertEqual(normalize_verify_status("UNCONFIRMED"), VERIFY_UNCONFIRMED)
        self.assertEqual(normalize_verify_status("weird"), "")

    def test_project_name_normalization(self) -> None:
        self.assertEqual(normalize_project_name("  「neuroqwen_v9」 "), "neuroqwen_v9")
        self.assertEqual(normalize_project_name("支付网关项目记忆"), "支付网关")
        self.assertEqual(normalize_project_name(""), "")

    def test_agent_prompt_describes_both_methods_and_cursor_rule(self) -> None:
        p_all = build_agent_verification_prompt()
        for needle in ("memory_verify_list", "memory_verify_update", "next_cursor", "confirm", "skip", "人工校验", "has_more"):
            self.assertIn(needle, p_all)
        self.assertIn("不要传 `category_id`", p_all)
        self.assertIn('{"page_size": 5}', p_all)
        p_one = build_agent_verification_prompt(category_id="v9lobe_x", project_name="alpha", page_size=3)
        self.assertIn('"category_id": "v9lobe_x"', p_one)
        self.assertIn("项目「alpha」", p_one)
        self.assertIn('"page_size": 3', p_one)


class ProjectMemoryRoutingTests(unittest.TestCase):
    def test_project_writes_create_one_unique_category_per_project(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _VerifyFakeEngine(Path(td))
            hub = CoreRouterManager()
            other = eng.create_lobe("通用笔记", activate_query=False, set_as_write=False, description="通用")["lobe"]["lobe_id"]

            r1 = _add(hub, eng, "接口统一返回 code/msg/data", _project="alpha")["router_result"]
            self.assertTrue(r1["ok"] and r1["auto_created_lobe"])
            alpha = r1["lobe_id"]
            self.assertEqual(eng.lobes[alpha].project_name, "alpha")
            self.assertEqual(r1["project_name"], "alpha")

            # The small model picking an unrelated category cannot pull a project write out of its project.
            r2 = _add(hub, eng, "分页参数统一为 page/size", target_lobe_ids=[other], _project="ALPHA")["router_result"]
            self.assertEqual(r2["lobe_id"], alpha)
            self.assertFalse(r2["auto_created_lobe"])

            r3 = _add(hub, eng, "beta 使用 gRPC", _project="beta")["router_result"]
            self.assertNotEqual(r3["lobe_id"], alpha)
            self.assertEqual(find_project_lobe_id(eng, "beta"), r3["lobe_id"])
            self.assertEqual(len(eng.engrams[alpha]), 2)
            self.assertEqual(len(eng.engrams[other]), 0)

    def test_project_query_is_scoped_and_reports_missing_project(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _VerifyFakeEngine(Path(td))
            hub = CoreRouterManager()
            _add(hub, eng, "alpha 的部署在 k8s", _project="alpha")
            eng.scripted_router_json = {"action": "query", "target_lobe_ids": []}
            missing = _done(list(hub.stream_routed_request(eng, "查询部署方式", forced_action="query", project_name="gamma")))
            self.assertFalse(missing["router_result"]["ok"])
            self.assertIn("项目记忆「gamma」不存在", missing["answer"])
            self.assertIn("alpha", missing["answer"])

            found = _done(list(hub.stream_routed_request(eng, "查询部署方式", forced_action="query", project_name="alpha")))
            self.assertTrue(found["router_result"]["ok"])
            self.assertEqual(found["router_result"]["target_lobe_ids"], [find_project_lobe_id(eng, "alpha")])

    def test_project_name_adopts_same_name_ordinary_category(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _VerifyFakeEngine(Path(td))
            hub = CoreRouterManager()
            lid = eng.create_lobe("alpha", activate_query=False, set_as_write=False, description="d")["lobe"]["lobe_id"]
            r = _add(hub, eng, "记录一条", _project="alpha")["router_result"]
            self.assertEqual(r["lobe_id"], lid)
            self.assertEqual(eng.lobes[lid].project_name, "alpha")
            self.assertEqual(len([i for i in eng.lobes.values() if i.lobe_type == "global"]), 1)

    def test_routing_prompt_lists_project_type_and_rules(self) -> None:
        hub = CoreRouterManager()
        cat = [
            {"lobe_id": "a", "name": "alpha", "num_engrams": 1, "description": "d", "project_name": "alpha"},
            {"lobe_id": "b", "name": "笔记", "num_engrams": 1, "description": "d", "project_name": ""},
        ]
        prompt = hub._build_routing_prompt("在 alpha 项目中记录", cat, project_name="alpha")
        self.assertIn("类型=项目记忆(项目名=alpha)", prompt)
        self.assertIn("类型=通用记忆", prompt)
        self.assertIn("项目记忆（独立且不重名）", prompt)
        self.assertIn("调用方已声明本次记忆归属项目「alpha」", prompt)
        self.assertIn(UNCONFIRMED_TAG, prompt)


class VerificationFlowTests(unittest.TestCase):
    def test_writes_are_tagged_only_while_verification_is_on(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _VerifyFakeEngine(Path(td))
            hub = CoreRouterManager()
            off = _add(hub, eng, "关闭时写入", _project="p")
            self.assertEqual(off["router_result"]["verify_status"], "")
            lid = off["router_result"]["lobe_id"]
            self.assertNotIn(UNCONFIRMED_TAG, eng.engrams[lid][off["router_result"]["engram_id"]]["raw_text"])

            eng.memory_verification_enabled = True
            on = _add(hub, eng, "开启时写入", _project="p")
            eid = on["router_result"]["engram_id"]
            self.assertEqual(on["router_result"]["verify_status"], VERIFY_UNCONFIRMED)
            self.assertTrue(eng.engrams[lid][eid]["raw_text"].endswith(UNCONFIRMED_TAG))
            self.assertIn("未确认", on["answer"])

            # Re-adding the same fact is still recognised as a duplicate despite the tag.
            dup = _add(hub, eng, "开启时写入", _project="p")
            self.assertTrue(dup["router_result"].get("duplicate"))

            # A routed small-model update of a confirmed memory puts it back to unconfirmed.
            eng.scripted_router_json = {
                "action": "update_memory",
                "target_lobe_ids": [lid],
                "target_engram_id": off["router_result"]["engram_id"],
                "memory_content": "关闭时写入（已修订）",
            }
            upd = _done(list(hub.stream_routed_request(eng, "更新", forced_action="update_memory")))
            self.assertEqual(upd["router_result"]["verify_status"], VERIFY_UNCONFIRMED)

    def test_query_surfaces_unconfirmed_memories_to_caller(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _VerifyFakeEngine(Path(td))
            hub = CoreRouterManager()
            eng.memory_verification_enabled = True
            r = _add(hub, eng, "支付回调使用幂等键 order_no 去重并重试三次", _project="pay")["router_result"]
            eng.scripted_answer = "根据记忆：支付回调使用幂等键 order_no 去重并重试三次。"
            eng.scripted_router_json = {"action": "query", "target_lobe_ids": []}
            out = _done(list(hub.stream_routed_request(eng, "回调怎么去重", forced_action="query", project_name="pay")))
            items = out["router_result"]["unconfirmed_memories"]
            self.assertEqual([(i["category_id"], i["memory_id"]) for i in items], [(r["lobe_id"], r["engram_id"])])
            self.assertIn("记忆校验提示", out["answer"])
            self.assertIn(UNCONFIRMED_TAG, out["answer"])
            self.assertNotIn(UNCONFIRMED_TAG, items[0]["raw_text"])

    def test_cursor_paging_never_skips_while_items_leave_the_set(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _VerifyFakeEngine(Path(td))
            l1 = eng.create_lobe("A", activate_query=False, set_as_write=False)["lobe"]["lobe_id"]
            time.sleep(0.002)
            l2 = eng.create_lobe("B", activate_query=False, set_as_write=False)["lobe"]["lobe_id"]
            for i in range(7):
                eng.implant_memory(f"A-{i}", lobe_id=l1, verify_status=VERIFY_UNCONFIRMED)
            eng.implant_memory("A-confirmed", lobe_id=l1)
            for i in range(5):
                eng.implant_memory(f"B-{i}", lobe_id=l2, verify_status=VERIFY_UNCONFIRMED)

            seen: List[str] = []
            cursor = ""
            pages = 0
            while True:
                page = list_pending_memories(eng, cursor=cursor, page_size=5)
                self.assertTrue(page["ok"])
                pages += 1
                for n, it in enumerate(page["items"]):
                    seen.append(it["raw_text"])
                    decision = "confirm" if n % 2 == 0 else "skip"
                    res = apply_verification_decision(
                        eng, category=it["category_id"], memory_id=it["memory_id"], decision=decision
                    )
                    self.assertTrue(res["ok"])
                if not page["has_more"]:
                    break
                cursor = page["next_cursor"]
            self.assertEqual(pages, 3)
            self.assertEqual(sorted(seen), sorted([f"A-{i}" for i in range(7)] + [f"B-{i}" for i in range(5)]))
            counts = count_pending(eng)["totals"]
            self.assertEqual(counts[VERIFY_UNCONFIRMED], 0)
            self.assertEqual(counts[VERIFY_MANUAL], 5)  # pages of 5/5/2, every odd item skipped

            only_b = list_pending_memories(eng, category="B", statuses=(VERIFY_MANUAL,), page_size=50)
            self.assertTrue(all(i["category_id"] == l2 for i in only_b["items"]))
            self.assertFalse(list_pending_memories(eng, category="nope")["ok"])

    def test_decisions_confirm_correct_skip_delete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _VerifyFakeEngine(Path(td))
            lid = eng.create_lobe("C", activate_query=False, set_as_write=False)["lobe"]["lobe_id"]
            eng.set_lobe_project_name(lid, "proj-c")
            a = eng.implant_memory("端口是 8080", lobe_id=lid, verify_status=VERIFY_UNCONFIRMED)["engram_id"]
            b = eng.implant_memory("缓存 TTL 5 分钟", lobe_id=lid, verify_status=VERIFY_UNCONFIRMED)["engram_id"]

            fixed = apply_verification_decision(eng, category="proj-c", memory_id=f"#{a}", decision="confirm", content="端口是 9090")
            self.assertTrue(fixed["ok"] and fixed["content_changed"])
            self.assertEqual(eng.engrams[lid][a]["raw_text"], "端口是 9090")
            self.assertEqual(eng.engrams[lid][a]["verify_status"], "")

            again = apply_verification_decision(eng, category=lid, memory_id=a, decision="confirm")
            self.assertTrue(again["already_confirmed"])

            skip = apply_verification_decision(eng, category=lid, memory_id=b, decision="skip")
            self.assertEqual(skip["verify_status"], VERIFY_MANUAL)
            self.assertTrue(has_unconfirmed_tag(eng.engrams[lid][b]["raw_text"]))

            self.assertFalse(apply_verification_decision(eng, category=lid, memory_id=b, decision="delete")["ok"])
            gone = apply_verification_decision(eng, category=lid, memory_id=b, decision="delete", allow_delete=True)
            self.assertTrue(gone["ok"])
            self.assertNotIn(b, eng.engrams[lid])

            plain = apply_verification_decision(eng, category=lid, memory_id=a, decision="maybe")
            self.assertFalse(plain["ok"])
            self.assertFalse(apply_verification_decision(eng, category=lid, memory_id=999, decision="confirm")["ok"])


class McpProjectAndVerifyDispatchTests(unittest.TestCase):
    def test_tool_schemas(self) -> None:
        by = {t["name"]: t for t in MCP_TOOLS}
        for name in ("memory_query", "memory_add", "memory_update", "memory_delete", "memory_route"):
            self.assertIn("project", by[name]["inputSchema"]["properties"])
            self.assertEqual(by[name]["inputSchema"]["required"], ["request"])
            self.assertIn("项目记忆", by[name]["description"])
            self.assertIn(UNCONFIRMED_TAG, by[name]["description"])
        self.assertEqual(
            by["memory_verify_update"]["inputSchema"]["required"], ["category_id", "memory_id", "decision"]
        )
        self.assertEqual(by["memory_verify_update"]["inputSchema"]["properties"]["decision"]["enum"], ["confirm", "skip"])
        self.assertIn("cursor", by["memory_verify_list"]["inputSchema"]["properties"])

    def test_jsonrpc_routes_project_and_verify_tools(self) -> None:
        calls: List[Any] = []

        async def dispatch_tool(tool, text, client, project=None):
            calls.append(("tool", tool, text, project))
            return {"answer": "ok", "unconfirmed_memories": [{"memory_id": 1}]}

        async def dispatch_verify(tool, args, client):
            calls.append(("verify", tool, args))
            return {"ok": True, "text": "page", "items": []}

        async def run(body):
            return await handle_mcp_jsonrpc(body, dispatch_tool=dispatch_tool, dispatch_verify=dispatch_verify)

        r1 = asyncio.run(run({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "memory_add", "arguments": {"request": "记录 x", "project": "alpha"}},
        }))
        self.assertEqual(calls[-1], ("tool", "memory_add", "记录 x", "alpha"))
        self.assertEqual(r1["result"]["structuredContent"]["project"], "alpha")
        self.assertEqual(r1["result"]["structuredContent"]["unconfirmed_memories"], [{"memory_id": 1}])

        r2 = asyncio.run(run({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "memory_verify_list", "arguments": {"page_size": 5}},
        }))
        self.assertEqual(calls[-1], ("verify", "memory_verify_list", {"page_size": 5}))
        self.assertFalse(r2["result"]["isError"])
        self.assertEqual(r2["result"]["content"][0]["text"], "page")
        self.assertNotIn("text", r2["result"]["structuredContent"])

    def test_http_verify_tools_respect_setting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = srv.create_app(None, state_root=Path(td))
            with TestClient(app) as client:
                body = {
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "memory_verify_list", "arguments": {}},
                }
                off = client.post("/mcp", json=body).json()["result"]
                self.assertTrue(off["isError"])
                self.assertIn("记忆校验未开启", off["content"][0]["text"])

                s = client.post("/api/settings", json={"memory_verification_enabled": True}).json()
                self.assertTrue(s["memory_verification_enabled"])
                self.assertTrue(client.get("/api/settings").json()["settings"]["memory_verification_enabled"])
                self.assertTrue(client.get("/api/status").json()["memory_verification_enabled"])

                on = client.post("/mcp", json=body).json()["result"]
                self.assertTrue(on["isError"])
                self.assertIn("尚未加载本地底座模型", on["content"][0]["text"])
                cfg = json.loads((Path(td) / "mcp_hub_config.json").read_text(encoding="utf-8"))
                self.assertTrue(cfg["memory_verification_enabled"])

    def test_studio_has_verify_submenu_and_settings_toggle(self) -> None:
        html = srv.STUDIO_HTML
        for needle in (
            'id="navVerifyGroup"', 'id="navVerifyAgentBtn"', 'id="navVerifyManualBtn"',
            'id="verifyAgentView"', 'id="verifyManualView"', 'id="settingsMemoryVerification"',
            "copyVerifyAgentPrompt()", 'id="modalNewLobeProject"', 'id="editLobeProject"',
        ):
            self.assertIn(needle, html)


class RealEngineVerifyStorageTests(unittest.TestCase):
    def test_sqlite_status_tag_and_project_uniqueness(self) -> None:
        from tests.test_uncapped_and_kv_bits import _make_mini_engine, _tiny_qwen3_hd128

        model = _tiny_qwen3_hd128(n_layers=4)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_mini_engine(Path(tmp) / "state", model)
            eng.topology_cache = {}
            eng._compiled_pool_cache = {}
            lid = eng.create_lobe("项目库", index_mode="kv_budget", compile_policy="uncapped", kv_bits=3)["lobe"]["lobe_id"]
            lid2 = eng.create_lobe("另一个", index_mode="kv_budget", compile_policy="uncapped", kv_bits=3)["lobe"]["lobe_id"]

            plain = eng.implant_memory("普通记忆", lobe_id=lid, inject_into_working_pool=False)
            self.assertEqual(plain["verify_status"], "")
            tagged = eng.implant_memory(
                "AI 写入", lobe_id=lid, inject_into_working_pool=False, verify_status=VERIFY_UNCONFIRMED
            )
            row = eng.get_engram(lid, tagged["engram_id"])
            self.assertEqual(row["verify_status"], VERIFY_UNCONFIRMED)
            self.assertTrue(row["raw_text"].endswith(UNCONFIRMED_TAG))
            self.assertEqual(eng.count_engrams_by_verify_status(lid, [VERIFY_UNCONFIRMED]), 1)
            self.assertTrue(eng._lobes_have_unconfirmed([lid]))
            self.assertFalse(eng._lobes_have_unconfirmed([lid2]))
            listed = {r["engram_id"]: r["verify_status"] for r in eng.list_lobe_engrams(lid)}
            self.assertEqual(listed, {plain["engram_id"]: "", tagged["engram_id"]: VERIFY_UNCONFIRMED})

            # Status-only change keeps the text; editing away the tag (verify_status=None) confirms it.
            self.assertTrue(eng.set_engram_verify_status(lid, tagged["engram_id"], VERIFY_MANUAL))
            self.assertEqual(eng.list_engrams_by_verify_status(lid, [VERIFY_MANUAL])[0]["engram_id"], tagged["engram_id"])
            kept = eng.update_memory(tagged["engram_id"], row["raw_text"] + "（补充）", lobe_id=lid)
            self.assertEqual(kept["verify_status"], VERIFY_MANUAL)
            done = eng.update_memory(tagged["engram_id"], "AI 写入（人工已确认）", lobe_id=lid)
            self.assertEqual(done["verify_status"], "")
            self.assertEqual(eng.count_engrams_by_verify_status(lid, [VERIFY_UNCONFIRMED, VERIFY_MANUAL]), 0)
            back = eng.update_memory(tagged["engram_id"], "再次被 AI 改写", lobe_id=lid, verify_status=VERIFY_UNCONFIRMED)
            self.assertTrue(back["raw_text"].endswith(UNCONFIRMED_TAG))

            eng.set_lobe_project_name(lid, "「Alpha」")
            self.assertEqual(eng.lobes[lid].project_name, "Alpha")
            with self.assertRaises(ValueError):
                eng.set_lobe_project_name(lid2, "alpha")
            manifest = json.loads(eng.manifest_path.read_text(encoding="utf-8"))
            saved = {x["lobe_id"]: x.get("project_name") for x in manifest["lobes"]}
            self.assertEqual(saved[lid], "Alpha")
            status_card = next(c for c in eng.get_status()["lobes"] if c["lobe_id"] == lid)
            self.assertEqual(status_card["project_name"], "Alpha")


if __name__ == "__main__":
    unittest.main(verbosity=2)
