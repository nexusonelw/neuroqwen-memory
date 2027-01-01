"""
Comprehensive unit & integration tests for the Global Core Router Memory Center:
  - Default `hidden_ms` + `lobe_type="global"` + ~200-char description + timestamps + `update_memory`
  - Dedicated 3-bit full-KV Core Router Memory + auto catalog sync
  - Two-stage auto-routing (multi-lobe load + re-query, missing category reporting,
    auto-creating global lobe on add, strict `lobe_id` update/delete)
  - Idle auto-unload (protects router lobe & hot lobes)
  - FIFO queue + configurable `max_concurrency` + same-lobe serialization
  - MCP JSON-RPC 2.0 `/mcp` server + Codex / Claude Code / Antigravity auto-injector
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import sqlite3
import tempfile
import time
import tomllib
import unittest
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence
from unittest import mock

from fastapi.testclient import TestClient

from neuroqwen import server as srv
from neuroqwen.engram_v9 import (
    INDEX_MODE_DEFAULT_NEW,
    LOBE_TYPE_DEFAULT_NEW,
    V9LobeInfo,
)
from neuroqwen.mcp_hub import (
    MCP_SERVER_KEY_JSON,
    MCP_SERVER_KEY_TOML,
    MCP_TOOLS,
    McpClientInjector,
)
from neuroqwen.memory_hub import (
    COMPOSE_SOURCE_BEGIN,
    COMPOSE_SOURCE_END,
    MEMORY_COMPOSE_MARK,
    MOVE_PLAN_MARK,
    SCAN_JUDGE_MARK,
    STORE_RECEIPT_MARK,
    CoreRouterManager,
    MemoryRequestScheduler,
    RouteDecision,
    _build_history_digest,
    _build_routing_excerpt,
    _build_store_receipt_prompt,
    _extract_recent_stored_memory_from_history,
    _is_destructive_rewrite,
    _is_short_action_nudge,
    _lobe_matches_category_label,
    _looks_like_external_article_analysis,
    _looks_like_followup_supplement,
    _extract_explicit_target_category,
    _extract_storable_fact_from_chat,
    _infer_action_heuristic,
    _is_explicit_memory_query,
    _looks_like_declarative_fact,
    _match_catalog_lobes,
    _normalize_for_dedup,
    _parse_memory_compose_output,
    _parse_scan_yes_no,
    _strip_pasted_card_chrome,
    _strip_storage_directive_prefix,
    export_memory_bundle,
    import_memory_bundle,
)


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [ord(c) % 255 + 1 for c in (text or " ")]


class _FakeEngine:
    """Fast zero-MLX fake implementing the exact SubconsciousEngramEngine surface."""

    def __init__(self, root_dir: Path, model_path: str = "/fake/Qwen3.5-4B") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.current_model_path = model_path
        self.current_model_id = "Qwen3.5-4B"
        self.current_model_name = "Qwen3.5-4B"
        self.brain = type("FakeBrain", (), {"tokenizer": _FakeTokenizer(), "model_path": model_path})()
        self.lobes: Dict[str, V9LobeInfo] = {}
        self.doc_timestamps: Dict[str, Dict[int, float]] = {}
        self.lobe_last_access: Dict[str, float] = {}
        self.loaded_in_ram: set[str] = set()
        self.engrams: Dict[str, Dict[int, Dict[str, Any]]] = {}
        self.next_eid: Dict[str, int] = {}
        self.distill_calls: List[str] = []
        self.implant_calls: List[str] = []
        self.chat_calls: List[Dict[str, Any]] = []
        self.scripted_router_json: Optional[Dict[str, Any]] = None
        self.scripted_answer: str = "这是基于已加载记忆生成的详细回答。"
        # Stage-2 AI memory composer output; None = echo the full source text back ("存储" + 原文).
        self.scripted_compose_output: Optional[str] = None
        # Stage-2 AI move planner output; None = mirror Stage-1's move plan when valid.
        self.scripted_move_plan_json: Optional[Dict[str, Any]] = None
        self.scripted_receipt: str = "好的，已经帮你记住了。"
        # Loop/scan pre-router scripting & RAM trace: map lobe_id or lobe_name -> "是"/"不是".
        self.scripted_scan_verdicts: Dict[str, str] = {}
        self.scripted_scan_thought: str = ""
        self.load_unload_trace: List[tuple] = []

    def _is_lobe_compatible_with_path(self, info: V9LobeInfo, target_path: str) -> bool:
        return info.model_path == target_path

    def create_lobe(
        self,
        name: str,
        activate_query: bool = True,
        set_as_write: bool = True,
        model_id: Optional[str] = None,
        model_path: Optional[str] = None,
        model_name: Optional[str] = None,
        slot_budget: Optional[int] = None,
        compile_policy: Optional[str] = None,
        index_mode: Optional[str] = None,
        kv_bits: Optional[int] = None,
        lobe_type: Optional[str] = None,
        description: Optional[str] = None,
        lobe_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        lid = lobe_id or f"v9lobe_{len(self.lobes) + 1:04d}"
        now = time.time()
        info = V9LobeInfo(
            lobe_id=lid,
            name=name.strip(),
            created_at=now,
            model_id=model_id or self.current_model_id,
            model_path=model_path or self.current_model_path,
            model_name=model_name or self.current_model_name,
            compile_policy=compile_policy or "uncapped",
            kv_bits=int(kv_bits) if kv_bits is not None else 3,
            index_mode=index_mode or INDEX_MODE_DEFAULT_NEW,
            lobe_type=lobe_type or LOBE_TYPE_DEFAULT_NEW,
            description=(description or "").strip(),
            updated_at=now,
        )
        self.lobes[lid] = info
        self.doc_timestamps[lid] = {}
        self.engrams[lid] = {}
        self.next_eid[lid] = 1
        self.lobe_last_access[lid] = now
        return {"ok": True, "lobe": dataclasses.asdict(info)}

    def update_lobe_settings(self, lobe_id: str, **kwargs: Any) -> Dict[str, Any]:
        info = self.lobes[lobe_id]
        for k, v in kwargs.items():
            if v is not None and hasattr(info, k):
                setattr(info, k, v)
        info.updated_at = time.time()
        return {"ok": True, "lobe": dataclasses.asdict(info)}

    def implant_memory(
        self,
        experience_text: str,
        lobe_id: Optional[str] = None,
        created_at: Optional[float] = None,
        inject_into_working_pool: bool = True,
        record_as_recent: bool = True,
    ) -> Dict[str, Any]:
        assert lobe_id in self.lobes
        eid = self.next_eid[lobe_id]
        self.next_eid[lobe_id] += 1
        ts = float(created_at if created_at is not None else time.time())
        self.engrams[lobe_id][eid] = {
            "engram_id": eid,
            "lobe_id": lobe_id,
            "created_at": ts,
            "updated_at": ts,
            "token_count": len(experience_text),
            "raw_text": experience_text.strip(),
        }
        self.doc_timestamps[lobe_id][eid] = ts
        self.lobe_last_access[lobe_id] = ts
        self.implant_calls.append(lobe_id)
        return {
            "engram_id": eid,
            "lobe_id": lobe_id,
            "lobe_name": self.lobes[lobe_id].name,
            "created_at": ts,
            "updated_at": ts,
        }

    def list_lobe_engrams(self, lobe_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        rows = list(self.engrams[lobe_id].values())
        rows.sort(key=lambda r: r["engram_id"], reverse=True)
        return rows[:limit]

    def update_memory(
        self, engram_id: int, new_text: str, lobe_id: str, updated_at: Optional[float] = None
    ) -> Dict[str, Any]:
        if lobe_id not in self.lobes:
            raise ValueError("lobe_not_found")
        row = self.engrams[lobe_id].get(int(engram_id))
        if not row:
            return {"ok": False, "reason": "not_found"}
        ts = float(updated_at if updated_at is not None else time.time())
        row["raw_text"] = new_text.strip()
        row["updated_at"] = ts
        self.doc_timestamps[lobe_id][int(engram_id)] = ts
        self.lobe_last_access[lobe_id] = ts
        return {
            "ok": True,
            "lobe_id": lobe_id,
            "lobe_name": self.lobes[lobe_id].name,
            "engram_id": int(engram_id),
            "created_at": row["created_at"],
            "updated_at": ts,
            "created_time_str": "2026-12-05 10:00:00",
            "updated_time_str": "2026-12-05 10:05:00",
        }

    def delete_memory(self, engram_id: int, lobe_id: Optional[str] = None) -> Dict[str, Any]:
        assert lobe_id in self.lobes
        if int(engram_id) not in self.engrams[lobe_id]:
            return {"ok": False, "reason": "not_found"}
        del self.engrams[lobe_id][int(engram_id)]
        self.doc_timestamps[lobe_id].pop(int(engram_id), None)
        return {
            "ok": True,
            "lobe_id": lobe_id,
            "lobe_name": self.lobes[lobe_id].name,
            "deleted_id": int(engram_id),
            "remaining_memories": len(self.engrams[lobe_id]),
        }

    def delete_lobe(self, lobe_id: str) -> Dict[str, Any]:
        if lobe_id not in self.lobes:
            return {"ok": False, "reason": "lobe_not_found"}
        lobe_name = self.lobes[lobe_id].name
        cnt = len(self.engrams.get(lobe_id, {}))
        del self.lobes[lobe_id]
        self.engrams.pop(lobe_id, None)
        self.doc_timestamps.pop(lobe_id, None)
        self.lobe_last_access.pop(lobe_id, None)
        self.loaded_in_ram.discard(lobe_id)
        return {
            "ok": True,
            "deleted_lobe_id": lobe_id,
            "deleted_lobe_name": lobe_name,
            "deleted_memories": cnt,
        }

    def _get_lobe_intuition_meta(self, lobe_id: str) -> Dict[str, Any]:
        return {"exists": True, "kv_bits": self.lobes[lobe_id].kv_bits, "needs_rebuild": False}

    def distill_global_intuition_stream(self, lobe_id: str, force_rebuild: bool = False):
        self.distill_calls.append(lobe_id)
        yield {"stage": "done"}

    def _ensure_lobe_index_loaded(self, lobe_id: str) -> None:
        self.loaded_in_ram.add(lobe_id)
        self.lobe_last_access[lobe_id] = time.time()
        self.load_unload_trace.append(("load", lobe_id, sorted(self.loaded_in_ram)))

    def is_lobe_loaded_in_ram(self, lobe_id: str) -> bool:
        return lobe_id in self.loaded_in_ram

    def touch_lobes(self, lobe_ids: Sequence[str], now: Optional[float] = None) -> None:
        ts = float(now if now is not None else time.time())
        for lid in lobe_ids:
            self.lobe_last_access[lid] = ts

    def unload_lobe(self, lobe_id: str) -> bool:
        if lobe_id in self.loaded_in_ram:
            self.loaded_in_ram.remove(lobe_id)
            self.load_unload_trace.append(("unload", lobe_id, sorted(self.loaded_in_ram)))
            return True
        return False

    def unload_idle_lobes(
        self, idle_seconds: float, protected_lobes: Optional[Sequence[str]] = None, now: Optional[float] = None
    ) -> List[str]:
        if idle_seconds <= 0:
            return []
        cur = float(now if now is not None else time.time())
        protected = set(protected_lobes or ())
        for lid, info in self.lobes.items():
            if info.lobe_type == "router":
                protected.add(lid)
        unloaded: List[str] = []
        for lid in sorted(list(self.loaded_in_ram)):
            if lid in protected:
                continue
            if cur - self.lobe_last_access.get(lid, 0.0) >= idle_seconds:
                self.loaded_in_ram.remove(lid)
                unloaded.append(lid)
        return unloaded

    def stream_chat_v9(
        self,
        user_message: str,
        *,
        query_lobes: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Generator[Dict[str, Any], None, None]:
        self.chat_calls.append(
            {
                "message": user_message,
                "query_lobes": list(query_lobes or []),
                "thinking_level": kwargs.get("thinking_level"),
                "thinking_budget": kwargs.get("thinking_budget"),
                "max_tokens": kwargs.get("max_tokens"),
            }
        )
        # Stage 1 routing prompt uses the router lobe
        is_router_call = bool(
            query_lobes
            and len(query_lobes) == 1
            and query_lobes[0] in self.lobes
            and self.lobes[query_lobes[0]].lobe_type == "router"
        )
        if is_router_call and self.scripted_router_json is not None:
            yield {"thought_delta": "分析目录匹配目标记忆分类…"}
            yield {"delta": json.dumps(self.scripted_router_json, ensure_ascii=False)}
            yield {"done": True}
            return
        if user_message.startswith(SCAN_JUDGE_MARK):
            target_lid = (query_lobes or [""])[0]
            target_name = self.lobes[target_lid].name if target_lid in self.lobes else ""
            self.load_unload_trace.append(("judge", target_lid, sorted(self.loaded_in_ram)))
            if self.scripted_scan_thought and kwargs.get("thinking_level") not in (None, "off"):
                yield {"thought_delta": f"{self.scripted_scan_thought}({target_name})"}
            verdict = self.scripted_scan_verdicts.get(
                target_lid,
                self.scripted_scan_verdicts.get(target_name, "不是"),
            )
            yield {"delta": verdict}
            yield {"done": True}
            return
        if user_message.startswith(MEMORY_COMPOSE_MARK):
            if self.scripted_compose_output is not None:
                out = self.scripted_compose_output
            else:
                src = user_message.split(COMPOSE_SOURCE_BEGIN, 1)[1].split(COMPOSE_SOURCE_END, 1)[0].strip()
                out = "存储\n" + src
            yield {"delta": out}
            yield {"done": True}
            return
        if user_message.startswith(MOVE_PLAN_MARK):
            if self.scripted_move_plan_json is not None:
                plan_obj = self.scripted_move_plan_json
            else:
                # Default test helper: mirror Stage-1 hint when it already specifies a concrete move.
                hint_part = user_message.split("【阶段 1 初步路由参考】", 1)[1].split("【", 1)[0].strip()
                hint_obj = json.loads(hint_part)
                src = str(hint_obj.get("source_lobe_id") or "")
                eid = hint_obj.get("target_engram_id")
                plan_obj = {
                    "confirm_move": bool(src and eid is not None),
                    "reason": hint_obj.get("reason") or "",
                    "source_lobe_id": src,
                    "source_engram_ids": [int(eid)] if eid is not None else [],
                    "dest_lobe_id": str(hint_obj.get("dest_lobe_id") or ""),
                    "new_lobe_name": str(hint_obj.get("new_lobe_name") or ""),
                    "new_lobe_description": str(hint_obj.get("new_lobe_description") or ""),
                    "cancel_reply": "" if (src and eid is not None) else "未定位到待迁移记忆，未执行迁移。",
                }
            yield {"delta": json.dumps(plan_obj, ensure_ascii=False)}
            yield {"done": True}
            return
        if user_message.startswith(STORE_RECEIPT_MARK):
            yield {"delta": self.scripted_receipt}
            yield {"done": True}
            return
        yield {"thought_delta": f"已基于挂载分类 {query_lobes} 深度推理…"}
        yield {"delta": self.scripted_answer}
        yield {"done": True}


class CoreRouterHubTests(unittest.TestCase):
    def test_defaults_are_hidden_ms_and_global(self) -> None:
        self.assertEqual(INDEX_MODE_DEFAULT_NEW, "hidden_ms")
        self.assertEqual(LOBE_TYPE_DEFAULT_NEW, "global")

    def test_router_lobe_is_3bit_uncapped_kv_and_syncs_global_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            eng.create_lobe(
                "支付服务",
                lobe_type="global",
                index_mode="hidden_ms",
                description="负责订单支付、退款状态机与微信/支付宝回调幂等处理。",
            )
            eng.create_lobe("临时笔记", lobe_type="normal", description="普通手动分类")

            hub = CoreRouterManager()
            res = hub.sync_router_catalog(eng)
            rlid = res["router_lobe_id"]
            self.assertEqual(res["global_count"], 1)
            r_info = eng.lobes[rlid]
            self.assertEqual(r_info.lobe_type, "router")
            self.assertEqual(r_info.index_mode, "kv_budget")
            self.assertEqual(r_info.compile_policy, "uncapped")
            self.assertEqual(r_info.kv_bits, 3)
            # Only global lobes appear in the router catalog
            router_entries = eng.list_lobe_engrams(rlid)
            self.assertEqual(len(router_entries), 1)
            self.assertIn("支付服务", router_entries[0]["raw_text"])
            self.assertIn("回调幂等处理", router_entries[0]["raw_text"])

    def test_two_stage_multi_lobe_query_and_missing_category(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            l1 = eng.create_lobe("订单服务", description="管理订单创建与库存扣减")["lobe"]["lobe_id"]
            l2 = eng.create_lobe("支付服务", description="管理支付回调与对账流程")["lobe"]["lobe_id"]
            hub = CoreRouterManager()

            # 1) Multi-lobe auto-load + Stage 2 re-query
            eng.scripted_router_json = {
                "action": "query",
                "target_lobe_ids": [l1, l2],
                "query_text": "订单服务和支付服务是如何联动完成状态流转的？",
            }
            eng.scripted_answer = "订单服务创建待支付单后由支付服务异步回调驱动状态流转。"
            events = list(hub.stream_routed_request(eng, "订单服务和支付服务是如何联动的？"))
            done = [e for e in events if e.get("done")][-1]
            self.assertTrue(done["router_result"]["ok"])
            self.assertEqual(done["router_result"]["target_lobe_ids"], [l1, l2])
            self.assertTrue(eng.is_lobe_loaded_in_ram(l1))
            self.assertTrue(eng.is_lobe_loaded_in_ram(l2))
            # Verify Phase 2 genuinely re-invoked stream_chat_v9 with BOTH lobes mounted!
            self.assertEqual(eng.chat_calls[-1]["query_lobes"], [l1, l2])
            self.assertIn("订单服务创建待支付单", done["answer"])

            # 2) Missing category reports clearly without hallucinating
            eng.scripted_router_json = {
                "action": "query",
                "target_lobe_ids": [],
                "missing_category_name": "推荐引擎",
                "query_text": "推荐引擎怎么做召回",
            }
            events2 = list(hub.stream_routed_request(eng, "帮我查询推荐引擎怎么做召回"))
            done2 = [e for e in events2 if e.get("done")][-1]
            self.assertFalse(done2["router_result"]["ok"])
            self.assertIn("记忆分类「推荐引擎」不存在", done2["answer"])

    def test_add_auto_creates_global_hidden_ms_lobe_and_crud_with_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            hub = CoreRouterManager()

            # 1) Add to non-existent project -> auto-create global hidden_ms lobe + ~200-char desc + write chunk
            eng.scripted_router_json = {
                "action": "add_memory",
                "target_lobe_ids": [],
                "new_lobe_name": "网关项目",
                "new_lobe_description": "API 网关项目，负责统一鉴权、限流熔断与灰度流量路由。",
                "memory_content": "限流采用 Redis Lua 令牌桶，单节点 QPS 上限 5000。",
            }
            ev_add = list(hub.stream_routed_request(eng, "在网关项目记录限流方案", forced_action="add_memory"))
            done_add = [e for e in ev_add if e.get("done")][-1]
            rr = done_add["router_result"]
            self.assertTrue(rr["ok"])
            self.assertTrue(rr["auto_created_lobe"])
            new_lid = rr["lobe_id"]
            self.assertEqual(eng.lobes[new_lid].lobe_type, "global")
            self.assertEqual(eng.lobes[new_lid].index_mode, "hidden_ms")
            self.assertGreater(rr["created_at"], 0)
            eid = rr["engram_id"]

            # 2) Update strictly inside exact lobe_id -> refreshes updated_at
            eng.scripted_router_json = {
                "action": "update_memory",
                "target_lobe_ids": [new_lid],
                "target_engram_id": eid,
                "memory_content": "限流升级为分布式滑动窗口，单节点 QPS 上限提升至 12000。",
            }
            ev_upd = list(hub.stream_routed_request(eng, f"更新网关项目记忆 #{eid}", forced_action="update_memory"))
            done_upd = [e for e in ev_upd if e.get("done")][-1]
            self.assertTrue(done_upd["router_result"]["ok"])
            self.assertGreaterEqual(
                done_upd["router_result"]["updated_at"], done_upd["router_result"]["created_at"]
            )
            self.assertIn("12000", eng.engrams[new_lid][eid]["raw_text"])

            # 3) Delete strictly inside exact lobe_id
            eng.scripted_router_json = {
                "action": "delete_memory",
                "target_lobe_ids": [new_lid],
                "target_engram_id": eid,
            }
            ev_del = list(hub.stream_routed_request(eng, f"删除网关项目记忆 #{eid}", forced_action="delete_memory"))
            done_del = [e for e in ev_del if e.get("done")][-1]
            self.assertTrue(done_del["router_result"]["ok"])
            self.assertEqual(done_del["router_result"]["remaining_memories"], 0)

    def test_idle_auto_unload_protects_router_and_recent_lobes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            hub = CoreRouterManager()
            rlid = hub.ensure_router_lobe(eng)
            l_old = eng.create_lobe("旧项目", description="旧项目")["lobe"]["lobe_id"]
            l_hot = eng.create_lobe("热项目", description="热项目")["lobe"]["lobe_id"]
            for x in (rlid, l_old, l_hot):
                eng._ensure_lobe_index_loaded(x)
            now = 10_000.0
            eng.lobe_last_access[rlid] = now - 9999.0
            eng.lobe_last_access[l_old] = now - 700.0
            eng.lobe_last_access[l_hot] = now - 30.0

            unloaded = eng.unload_idle_lobes(600.0, now=now)
            self.assertEqual(unloaded, [l_old])
            self.assertTrue(eng.is_lobe_loaded_in_ram(rlid))
            self.assertTrue(eng.is_lobe_loaded_in_ram(l_hot))
            self.assertFalse(eng.is_lobe_loaded_in_ram(l_old))

    def test_declarative_fact_auto_stored_checked_and_deduplicated(self) -> None:
        self.assertTrue(_looks_like_declarative_fact("有人欠了我们家 9 万块钱"))
        self.assertEqual(_infer_action_heuristic("有人欠了我们家 9 万块钱"), "add_memory")
        self.assertEqual(_infer_action_heuristic("谁欠了我们家多少钱？"), "query")

        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            hub = CoreRouterManager()
            # Even if LLM misclassifies the declarative statement as 'query', guardrail promotes to add_memory!
            eng.scripted_router_json = {
                "action": "query",
                "target_lobe_ids": [],
                "missing_category_name": "",
                "query_text": "有人欠了我们家 9 万块钱",
            }
            events = list(hub.stream_routed_request(eng, "有人欠了我们家 9 万块钱"))
            stages = [e.get("router_stage") for e in events if e.get("router_stage")]
            self.assertIn("syncing", stages)
            self.assertIn("routing", stages)
            self.assertIn("routed", stages)
            self.assertIn("composing", stages)
            self.assertIn("writing", stages)
            self.assertIn("answering", stages)
            # Live Stage-1 thinking streamed!
            self.assertTrue(any(e.get("thinking_delta") for e in events))

            done = [e for e in events if e.get("done")][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "add_memory")
            self.assertTrue(rr["auto_created_lobe"])
            self.assertEqual(rr["lobe_name"], "家庭财务与借贷记录")
            lid = rr["lobe_id"]
            self.assertEqual(eng.lobes[lid].index_mode, "hidden_ms")
            self.assertEqual(eng.lobes[lid].lobe_type, "global")

            # Sending the exact same statement a second time detects the existing duplicate!
            eng.scripted_router_json = {
                "action": "add_memory",
                "target_lobe_ids": [lid],
                "memory_content": "有人欠了我们家 9 万块钱",
            }
            events_dup = list(hub.stream_routed_request(eng, "有人欠了我们家 9 万块钱"))
            self.assertIn("checking_existing", [e.get("router_stage") for e in events_dup])
            done_dup = [e for e in events_dup if e.get("done")][-1]
            self.assertTrue(done_dup["router_result"]["duplicate"])
            self.assertEqual(len(eng.engrams[lid]), 1)

    def test_export_and_import_memory_bundle_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            eng1 = _FakeEngine(Path(td1))
            sched1 = MemoryRequestScheduler(Path(td1))
            sched1.update_settings(
                max_concurrency=2,
                idle_unload_seconds=420,
                default_router_model_id="Qwen3.5-4B",
                default_router_model_path="/fake/Qwen3.5-4B",
                router_storage_note="主工作站备份",
            )
            lid = eng1.create_lobe(
                "家庭财务与借贷记录",
                lobe_type="global",
                index_mode="hidden_ms",
                description="记录家庭借贷、欠款与重要财务往来。",
            )["lobe"]["lobe_id"]
            eng1.implant_memory("有人欠了我们家 9 万块钱", lobe_id=lid, created_at=1700000100.0)
            eng1.create_lobe("普通临时区", lobe_type="normal", description="不应出现在仅全局导出中")

            bundle = export_memory_bundle(
                Path(td1), engine=eng1, scheduler=sched1, scope="global", include_settings=True
            )
            self.assertEqual(bundle["lobe_count"], 1)
            self.assertEqual(bundle["engram_count"], 1)
            self.assertEqual(bundle["settings"]["default_router_model_id"], "Qwen3.5-4B")

            eng2 = _FakeEngine(Path(td2))
            sched2 = MemoryRequestScheduler(Path(td2))
            hub2 = CoreRouterManager()
            res1 = import_memory_bundle(eng2, bundle, router=hub2, scheduler=sched2, mode="merge")
            self.assertEqual(res1["created_lobes"], 1)
            self.assertEqual(res1["imported_engrams"], 1)
            self.assertEqual(res1["skipped_duplicates"], 0)
            self.assertEqual(sched2.default_router_model_id, "Qwen3.5-4B")
            self.assertEqual(sched2.max_concurrency, 2)

            # Re-importing in merge mode skips duplicates cleanly
            res2 = import_memory_bundle(eng2, bundle, router=hub2, scheduler=sched2, mode="merge")
            self.assertEqual(res2["imported_engrams"], 0)
            self.assertEqual(res2["skipped_duplicates"], 1)

    def test_explicit_bookmark_category_not_hijacked_by_personal_profile_lobe(self) -> None:
        """
        Regression test for the exact misrouting bug:
        With '用户基本信息与个人档案' and '家庭债务与资金往来' in the catalog,
        '存到我的个人书签记忆中, 早上刚把 Qwen4-35B...' MUST NOT be hijacked into
        '用户基本信息与个人档案' due to sharing the generic word '个人'.
        """
        user_text = (
            "存到我的个人书签记忆中,早上刚把 Qwen4-35B 塞进 16GB 内存，"
            "转头就有人给它硬挂了个 22.8 MB 的小外挂——不动原模型参数、不用 LoRA，"
            "纯粹让中间 16 层多绕 3 圈反复想。LiveCodeBench v6 从 48.3% 飙到 66.7%。"
        )
        self.assertEqual(_extract_explicit_target_category(user_text), "个人书签")
        stripped = _strip_storage_directive_prefix(user_text)
        self.assertTrue(stripped.startswith("早上刚把 Qwen4-35B"))

        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            eng.create_lobe(
                "家庭债务与资金往来",
                lobe_type="global",
                description="专门用于存储家庭及亲友间的债权债务、欠款金额、借款时间与还款记录。",
            )
            profile_lid = eng.create_lobe(
                "用户基本信息与个人档案",
                lobe_type="global",
                description="专门用于存储和管理用户的个人身份信息、籍贯背景、家庭关系、联系方式等基础档案信息。",
            )["lobe"]["lobe_id"]
            eng.implant_memory("用户籍贯：山东烟台。", lobe_id=profile_lid)

            hub = CoreRouterManager()
            catalog = hub.get_global_catalog(eng)

            # 1) Lexical matcher must NOT collide on generic '个人' / '的个'
            self.assertEqual(_match_catalog_lobes(user_text, catalog), [])
            self.assertEqual(_match_catalog_lobes(user_text, catalog, explicit_category="个人书签"), [])
            # But an explicit '个人档案' directive SHOULD still match '用户基本信息与个人档案'
            self.assertEqual(_match_catalog_lobes("存到我的个人档案里，我老家山东烟台", catalog, explicit_category="个人档案"), [profile_lid])

            # 2) Case A: LLM correctly returns target_lobe_ids=[] + new_lobe_name='个人书签'
            #    (and empty memory_content to preserve original text verbatim)
            eng.scripted_router_json = {
                "reason": "用户明确指定存入个人书签，内容为AI模型技术文章，与个人身份档案无关，需新建分类",
                "action": "add_memory",
                "target_lobe_ids": [],
                "new_lobe_name": "个人书签",
                "new_lobe_description": "用于收藏用户主动保存的网页书签、技术文章、开源项目与精选资讯摘要。",
                "memory_content": "",
            }
            events_a = list(hub.stream_routed_request(eng, user_text))
            done_a = [e for e in events_a if e.get("done")][-1]
            rr_a = done_a["router_result"]
            self.assertTrue(rr_a["ok"])
            self.assertTrue(rr_a["auto_created_lobe"])
            self.assertEqual(rr_a["lobe_name"], "个人书签")
            self.assertNotEqual(rr_a["lobe_id"], profile_lid)
            saved_text = eng.engrams[rr_a["lobe_id"]][rr_a["engram_id"]]["raw_text"]
            self.assertTrue(saved_text.startswith("早上刚把 Qwen4-35B"))
            self.assertIn("路由依据", done_a["thinking"])
            # Profile lobe remains untouched with only 1 entry
            self.assertEqual(len(eng.engrams[profile_lid]), 1)

            # 3) Second bookmark SHOULD match the newly created '个人书签' lobe!
            bookmark_lid = rr_a["lobe_id"]
            eng.scripted_router_json = {
                "reason": "已存在个人书签分类，直接归入",
                "action": "add_memory",
                "target_lobe_ids": [bookmark_lid],
                "memory_content": "DeepSeek-V4 开源权重与推理优化笔记",
            }
            events_b = list(hub.stream_routed_request(eng, "存到个人书签里：DeepSeek-V4 开源权重与推理优化笔记"))
            done_b = [e for e in events_b if e.get("done")][-1]
            self.assertEqual(done_b["router_result"]["lobe_id"], bookmark_lid)
            self.assertFalse(done_b["router_result"]["auto_created_lobe"])

        # 4) Case B: Even if a small LLM mistakenly outputs target_lobe_ids=[profile_lid]
        #    for an explicit '存到我的个人书签记忆中' request, Guardrail 1 corrects it!
        with tempfile.TemporaryDirectory() as td2:
            eng2 = _FakeEngine(Path(td2))
            profile_lid2 = eng2.create_lobe(
                "用户基本信息与个人档案",
                lobe_type="global",
                description="专门用于存储用户的个人身份信息、籍贯背景、家庭关系与联系方式。",
            )["lobe"]["lobe_id"]
            hub2 = CoreRouterManager()
            eng2.scripted_router_json = {
                "action": "add_memory",
                "target_lobe_ids": [profile_lid2],
                "memory_content": "Qwen4-35B 中间层重复推理优化技术",
            }
            events_c = list(hub2.stream_routed_request(eng2, user_text))
            done_c = [e for e in events_c if e.get("done")][-1]
            rr_c = done_c["router_result"]
            self.assertTrue(rr_c["ok"])
            self.assertTrue(rr_c["auto_created_lobe"])
            self.assertEqual(rr_c["lobe_name"], "个人书签")
            self.assertNotEqual(rr_c["lobe_id"], profile_lid2)
            self.assertEqual(len(eng2.engrams[profile_lid2]), 0)

    def test_related_engrams_ignores_unrelated_generic_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            lid = eng.create_lobe("测试分类", lobe_type="global")["lobe"]["lobe_id"]
            eng.implant_memory(
                "用户籍贯/家乡信息：山东烟台。该信息用于后续服务提供与个性化场景数据支撑。",
                lobe_id=lid,
            )
            hub = CoreRouterManager()
            exact, related = hub._find_related_engrams(
                eng,
                lid,
                "Qwen4-35B 中间层重复推理优化方案，为资源受限场景提供新方向。",
            )
            self.assertIsNone(exact)
            self.assertEqual(related, [])

    def test_fast_stage1_routing_incremental_sync_and_timings(self) -> None:
        long_article = ("第一段本地模型实测数据与吞吐分析。" * 45) + "\n\n" + ("第二段结论与总结非常关键。" * 25)
        # Stage 1 only excerpts past head+tail+40; the window matches the per-category
        # scan probe so the two routing stages never see different amounts of the input.
        self.assertGreater(len(long_article), 900)
        excerpt = _build_routing_excerpt(long_article)
        self.assertLess(len(excerpt), len(long_article))
        self.assertIn("中间省略", excerpt)

        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            l1 = eng.create_lobe("家庭债务与资金往来", lobe_type="global", description="家庭债权债务记录")["lobe"]["lobe_id"]
            l2 = eng.create_lobe("用户基本信息与个人档案", lobe_type="global", description="用户身份与籍贯档案")["lobe"]["lobe_id"]
            hub = CoreRouterManager()
            rlid = hub.ensure_router_lobe(eng)
            hub.sync_router_catalog(eng)
            self.assertEqual(eng.implant_calls.count(rlid), 2)

            # 1) Long article under 'low' mode:
            #    - Stage 1 uses fast thinking_level='off' and excerpted prompt
            #    - Full original text is preserved losslessly even with memory_content=''
            #    - Creating 1 new category ONLY implants that 1 new router entry (incremental, not wiping l1/l2!)
            eng.implant_calls.clear()
            eng.distill_calls.clear()
            eng.scripted_router_json = {
                "reason": "本地大模型评测文章，与现有分类无关，新建本地模型评测笔记",
                "action": "add_memory",
                "target_lobe_ids": [],
                "new_lobe_name": "本地模型评测笔记",
                "new_lobe_description": "记录本地大模型评测跑分与实测分析。",
                "memory_content": "",
            }
            ev1 = list(hub.stream_routed_request(eng, long_article, thinking_level="low"))
            done1 = [e for e in ev1 if e.get("done")][-1]
            rr1 = done1["router_result"]
            router_call, compose_call, receipt_call = eng.chat_calls[-3:]
            # 'low' is a small bounded CoT budget, not zero: only an explicit 'off' is zero.
            self.assertEqual(router_call["thinking_level"], "low")
            self.assertEqual(router_call["thinking_budget"], 96)
            self.assertIn("中间省略", router_call["message"])
            # The AI composer receives the FULL article (never the routing excerpt) ...
            self.assertTrue(compose_call["message"].startswith(MEMORY_COMPOSE_MARK))
            self.assertIn(long_article.strip(), compose_call["message"])
            self.assertEqual(compose_call["thinking_level"], "low")
            self.assertEqual(compose_call["thinking_budget"], 96)
            self.assertTrue(receipt_call["message"].startswith(STORE_RECEIPT_MARK))
            # ... and (fake composer echoes its source) what it writes is stored verbatim.
            self.assertEqual(eng.engrams[rr1["lobe_id"]][rr1["engram_id"]]["raw_text"], long_article.strip())
            # Incremental sync: only 1 new category implanted into router lobe (NOT 3!)
            self.assertEqual(eng.implant_calls.count(rlid), 1)
            self.assertIn("timings_ms", rr1)
            self.assertIn("⏱ 耗时定位", done1["thinking"])
            # `thought_delta` from engine forwarded into thinking!
            self.assertIn("分析目录匹配目标记忆分类", done1["thinking"])

            # 2) Appending to an EXISTING category skips router KV rebuild completely (0 router implants!)
            eng.implant_calls.clear()
            eng.distill_calls.clear()
            eng.scripted_router_json = {
                "reason": "归入已有的本地模型评测笔记",
                "action": "add_memory",
                "target_lobe_ids": [rr1["lobe_id"]],
                "memory_content": "",
            }
            ev2 = list(hub.stream_routed_request(eng, "补充一条：M5 Max 跑 Qwen4-35B 速度达 111 tok/s", thinking_level="low"))
            done2 = [e for e in ev2 if e.get("done")][-1]
            self.assertTrue(done2["router_result"]["ok"])
            self.assertEqual(eng.implant_calls.count(rlid), 0)
            self.assertEqual(eng.distill_calls.count(rlid), 0)

            # 3) Query in 'low' mode: Stage 1 runs on a bounded 96-token budget while
            #    Stage 2 Q&A gets the user's full 'low' level (no internal cap).
            eng.scripted_router_json = {
                "reason": "查询家庭债务记录",
                "action": "query",
                "target_lobe_ids": [l1],
                "query_text": "谁欠我们家钱？",
            }
            ev3 = list(hub.stream_routed_request(eng, "谁欠我们家钱？", thinking_level="low"))
            done3 = [e for e in ev3 if e.get("done")][-1]
            self.assertEqual(eng.chat_calls[-2]["thinking_level"], "low")
            self.assertEqual(eng.chat_calls[-2]["thinking_budget"], 96)
            self.assertEqual(eng.chat_calls[-1]["thinking_level"], "low")
            self.assertIsNone(eng.chat_calls[-1]["thinking_budget"])
            self.assertIn("已基于挂载分类", done3["thinking"])
            self.assertIn("⏱ 耗时定位", done3["thinking"])

    def test_chat_intent_retrieves_or_auto_stores_meaningful_fact_and_answers(self) -> None:
        user_msg = "我喜欢做一些创造性的东西,你觉得ai 时代哪些东西需要富有创造力"
        self.assertFalse(_is_explicit_memory_query(user_msg))
        self.assertTrue(_is_explicit_memory_query("帮我查询推荐引擎怎么做召回"))
        self.assertEqual(_extract_storable_fact_from_chat(user_msg), "我喜欢做一些创造性的东西")
        self.assertEqual(_extract_storable_fact_from_chat("我想知道大模型如何提高他的运行速度"), "")
        self.assertEqual(_extract_storable_fact_from_chat("为什么天空是蓝色的？"), "")

        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            eng.create_lobe("家庭债务与资金往来", lobe_type="global", description="记录家庭债权债务与资金往来。")
            profile_lid = eng.create_lobe(
                "用户基本信息与个人档案",
                lobe_type="global",
                description="存储用户基本信息、个人偏好、兴趣与背景档案。",
            )["lobe"]["lobe_id"]
            eval_lid = eng.create_lobe(
                "本地模型评测笔记",
                lobe_type="global",
                description="记录本地大模型推理速度与量化评测数据。",
            )["lobe"]["lobe_id"]
            eng.create_lobe("V2EX 热门话题精选", lobe_type="global", description="每日 V2EX 热门帖子摘要。")
            hub = CoreRouterManager()

            # 1) Regression for exact screenshot bug:
            #    Even when a 4B LLM outputs action='query', target_lobe_ids=[], missing_category_name='',
            #    guardrail promotes to 'chat', auto-stores '我喜欢做一些创造性的东西' into the existing
            #    personal profile lobe, and streams a genuine conversational answer!
            eng.scripted_router_json = {
                "action": "query",
                "target_lobe_ids": [],
                "missing_category_name": "",
                "query_text": user_msg,
            }
            eng.scripted_answer = "在 AI 时代，产品定义、跨学科审美与原创叙事最需要富有创造力。"
            eng.scripted_compose_output = "存储\n用户喜欢做一些创造性的东西"
            ev1 = list(hub.stream_routed_request(eng, user_msg))
            done1 = [e for e in ev1 if e.get("done")][-1]
            rr1 = done1["router_result"]
            self.assertTrue(rr1["ok"])
            self.assertEqual(rr1["action"], "chat")
            self.assertNotIn("不存在", done1["answer"])
            self.assertIn("产品定义", done1["answer"])
            self.assertIsNotNone(rr1["stored_memory"])
            self.assertFalse(rr1["stored_memory"]["duplicate"])
            self.assertEqual(rr1["stored_memory"]["lobe_id"], profile_lid)
            saved_profile_texts = [r["raw_text"] for r in eng.engrams[profile_lid].values()]
            self.assertIn("用户喜欢做一些创造性的东西", saved_profile_texts)
            compose_msgs = [c["message"] for c in eng.chat_calls if c["message"].startswith(MEMORY_COMPOSE_MARK)]
            self.assertIn(user_msg, compose_msgs[-1])
            # Stage 2 ran direct chat with empty query_lobes (not mounting unrelated lobes)
            self.assertEqual(eng.chat_calls[-1]["query_lobes"], [])

            # 2) Repeating the same message deduplicates cleanly and still answers!
            ev1_dup = list(hub.stream_routed_request(eng, user_msg))
            done1_dup = [e for e in ev1_dup if e.get("done")][-1]
            self.assertTrue(done1_dup["router_result"]["ok"])
            self.assertTrue(done1_dup["router_result"]["stored_memory"]["duplicate"])
            self.assertEqual(len(eng.engrams[profile_lid]), 1)
            self.assertIn("产品定义", done1_dup["answer"])

            # 3) Pure general question with NO storable personal fact:
            #    Answers directly without polluting memory, even if LLM mistakenly sets store_memory=True on the question!
            eng.scripted_router_json = {
                "action": "chat",
                "target_lobe_ids": [],
                "store_memory": True,
                "memory_content": "为什么天空是蓝色的？",
                "query_text": "为什么天空是蓝色的？",
            }
            eng.scripted_answer = "因为大气分子对短波长蓝光的瑞利散射更强。"
            total_engrams_before = sum(len(v) for k, v in eng.engrams.items() if eng.lobes[k].lobe_type == "global")
            ev2 = list(hub.stream_routed_request(eng, "为什么天空是蓝色的？"))
            done2 = [e for e in ev2 if e.get("done")][-1]
            self.assertTrue(done2["router_result"]["ok"])
            self.assertEqual(done2["router_result"]["action"], "chat")
            self.assertIsNone(done2["router_result"]["stored_memory"])
            self.assertIn("瑞利散射", done2["answer"])
            total_engrams_after = sum(len(v) for k, v in eng.engrams.items() if eng.lobes[k].lobe_type == "global")
            self.assertEqual(total_engrams_before, total_engrams_after)

            # 4) Chat that BOTH retrieves relevant memory (本地模型评测笔记) AND stores a new personal hardware fact!
            eng.scripted_router_json = {
                "action": "chat",
                "target_lobe_ids": [eval_lid],
                "store_memory": True,
                "store_lobe_id": "",
                "new_lobe_name": "个人设备与硬件配置",
                "new_lobe_description": "记录用户拥有的电脑、显卡、内存等个人硬件设备配置。",
                "memory_content": "用户刚换了 M4 Max 128G 电脑",
                "query_text": "我刚换了 M4 Max 128G 电脑，结合本地模型评测笔记，哪个模型最适合我？",
            }
            eng.scripted_compose_output = "存储\n用户的电脑换成了 M4 Max 128G"
            eng.scripted_answer = "结合你的本地模型评测笔记，M4 Max 128G 可以流畅运行 Qwen3.5-35B 4-bit。"
            ev3 = list(
                hub.stream_routed_request(
                    eng,
                    "我刚换了 M4 Max 128G 电脑，结合本地模型评测笔记，哪个模型最适合我？",
                )
            )
            done3 = [e for e in ev3 if e.get("done")][-1]
            rr3 = done3["router_result"]
            self.assertTrue(rr3["ok"])
            self.assertEqual(rr3["action"], "chat")
            self.assertEqual(rr3["target_lobe_ids"], [eval_lid])
            self.assertTrue(eng.is_lobe_loaded_in_ram(eval_lid))
            self.assertEqual(eng.chat_calls[-1]["query_lobes"], [eval_lid])
            self.assertTrue(rr3["stored_memory"]["auto_created_lobe"])
            self.assertEqual(rr3["stored_memory"]["lobe_name"], "个人设备与硬件配置")
            self.assertIn("Qwen3.5-35B", done3["answer"])

            # 5) Explicit forced_action='query' (MCP memory_query) still strictly reports missing category!
            eng.scripted_router_json = {
                "action": "query",
                "target_lobe_ids": [],
                "missing_category_name": "推荐引擎",
                "query_text": "推荐引擎怎么做召回",
            }
            ev4 = list(
                hub.stream_routed_request(eng, "帮我查询推荐引擎怎么做召回", forced_action="query")
            )
            done4 = [e for e in ev4 if e.get("done")][-1]
            self.assertFalse(done4["router_result"]["ok"])
            self.assertIn("记忆分类「推荐引擎」不存在", done4["answer"])

    def test_chat_auto_creates_interest_lobe_when_no_profile_lobe_exists(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            eng.create_lobe("家庭债务与资金往来", lobe_type="global", description="记录家庭债权债务。")
            hub = CoreRouterManager()
            eng.scripted_router_json = {
                "action": "query",
                "target_lobe_ids": [],
                "missing_category_name": "",
            }
            eng.scripted_answer = "独立创意产品和沉浸式交互体验在 AI 时代极具价值。"
            ev = list(
                hub.stream_routed_request(
                    eng, "我喜欢做一些创造性的东西,你觉得ai 时代哪些东西需要富有创造力"
                )
            )
            done = [e for e in ev if e.get("done")][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "chat")
            self.assertTrue(rr["stored_memory"]["auto_created_lobe"])
            self.assertEqual(rr["stored_memory"]["lobe_name"], "个人兴趣与偏好")
            self.assertIn("独立创意产品", done["answer"])

    def test_chat_store_is_composed_by_ai_from_full_message_not_clause_split(self) -> None:
        """
        Chat companion storage: the program only decides *whether to ask* the AI; what gets stored is
        composed by the AI from the FULL message (never a clause-split / truncated fragment), and the
        AI may also decide nothing is worth storing.
        """
        full_msg = "我爸的腿上有问题，要给他买点药膏，比如说三九啊，或者是什么治疗癣之类的药膏，你觉得买哪个好？"
        # `_extract_storable_fact_from_chat` survives only as a "might contain a fact" gate.
        self.assertTrue(_extract_storable_fact_from_chat(full_msg))
        self.assertEqual(_extract_storable_fact_from_chat("为什么天空是蓝色的？"), "")

        ai_summary = "父亲腿上有问题，计划给他买药膏，候选为三九或治疗癣之类的药膏"

        # Case 1: router says chat + store_memory=False; the gate still lets the AI judge, and the AI's
        # own composition (from the full message) is what gets stored.
        with tempfile.TemporaryDirectory() as td1:
            eng1 = _FakeEngine(Path(td1))
            hub1 = CoreRouterManager()
            eng1.scripted_router_json = {
                "reason": "用户咨询父亲腿部用药问题，归类为chat",
                "action": "chat",
                "target_lobe_ids": [],
                "store_memory": False,
                "memory_content": "",
            }
            eng1.scripted_compose_output = "存储\n" + ai_summary
            eng1.scripted_answer = "建议先到皮肤科确认是否为真菌感染，不要盲目涂含激素药膏。"
            done1 = [e for e in hub1.stream_routed_request(eng1, full_msg) if e.get("done")][-1]
            rr1 = done1["router_result"]
            self.assertTrue(rr1["ok"])
            self.assertEqual(rr1["action"], "chat")
            self.assertIn("皮肤科", done1["answer"])
            self.assertEqual(rr1["stored_memory"]["lobe_name"], "家庭健康与用药记录")
            self.assertEqual(rr1["stored_memory"]["content"], ai_summary)
            compose_msg = [c["message"] for c in eng1.chat_calls if c["message"].startswith(MEMORY_COMPOSE_MARK)][-1]
            self.assertIn(full_msg, compose_msg)

        # Case 2: router truncates its hint to the first clause -> the AI still sees the full message.
        with tempfile.TemporaryDirectory() as td2:
            eng2 = _FakeEngine(Path(td2))
            hub2 = CoreRouterManager()
            eng2.scripted_router_json = {
                "action": "chat",
                "target_lobe_ids": [],
                "store_memory": True,
                "new_lobe_name": "家庭健康与用药记录",
                "memory_content": "我爸的腿上有问题",
            }
            eng2.scripted_compose_output = "存储\n" + ai_summary
            done2 = [e for e in hub2.stream_routed_request(eng2, full_msg) if e.get("done")][-1]
            self.assertEqual(done2["router_result"]["stored_memory"]["content"], ai_summary)
            compose_msg2 = [c["message"] for c in eng2.chat_calls if c["message"].startswith(MEMORY_COMPOSE_MARK)][-1]
            self.assertIn(full_msg, compose_msg2)
            self.assertIn("参考摘要", compose_msg2)

        # Case 3: the AI decides nothing is worth remembering -> no write and no empty category created.
        with tempfile.TemporaryDirectory() as td3:
            eng3 = _FakeEngine(Path(td3))
            hub3 = CoreRouterManager()
            eng3.scripted_router_json = {
                "action": "chat",
                "target_lobe_ids": [],
                "store_memory": True,
                "new_lobe_name": "家庭健康与用药记录",
                "memory_content": "我爸的腿上有问题",
            }
            eng3.scripted_compose_output = "不存储"
            done3 = [e for e in hub3.stream_routed_request(eng3, full_msg) if e.get("done")][-1]
            self.assertTrue(done3["router_result"]["ok"])
            self.assertIsNone(done3["router_result"]["stored_memory"])
            self.assertEqual([i for i in eng3.lobes.values() if i.lobe_type == "global"], [])

    def test_long_multi_item_add_is_composed_by_ai_and_receipt_reports_location(self) -> None:
        """10 bookmarks in one message: the AI composer gets ALL of them, its output is stored as-is,
        and the storage location is handed back to the AI for the reply."""
        items = [
            f"{i}. 《第{i}篇：如何用本地模型做第 {i} 类任务？》 https://example.com/post/{i}" for i in range(1, 11)
        ]
        user_text = "帮我存到个人书签里：\n" + "\n".join(items)
        composed = "用户收藏的 10 个书签：\n" + "\n".join(items)
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            hub = CoreRouterManager()
            eng.scripted_router_json = {
                "action": "add_memory",
                "target_lobe_ids": [],
                "new_lobe_name": "个人书签",
                "memory_content": "1. 《第1篇：如何用本地模型做第 1 类任务？》",
            }
            eng.scripted_compose_output = "存储\n" + composed
            eng.scripted_receipt = "已帮你把这 10 个本地模型相关的书签收进「个人书签」。"
            done = [e for e in hub.stream_routed_request(eng, user_text) if e.get("done")][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "add_memory")
            self.assertEqual(rr["composed_by"], "ai")
            saved = eng.engrams[rr["lobe_id"]][rr["engram_id"]]["raw_text"]
            self.assertEqual(saved, composed)
            for i in range(1, 11):
                self.assertIn(f"https://example.com/post/{i}", saved)

            compose_msg = [c["message"] for c in eng.chat_calls if c["message"].startswith(MEMORY_COMPOSE_MARK)][-1]
            for it in items:
                self.assertIn(it, compose_msg)
            receipt_msg = [c["message"] for c in eng.chat_calls if c["message"].startswith(STORE_RECEIPT_MARK)][-1]
            self.assertIn("个人书签", receipt_msg)
            self.assertIn(f"#{rr['engram_id']}", receipt_msg)
            self.assertIn(composed, receipt_msg)
            self.assertTrue(done["answer"].startswith(eng.scripted_receipt))
            self.assertIn(f"#{rr['engram_id']}", done["answer"])

    def test_add_mounts_category_recalls_similar_and_ai_can_flag_duplicate(self) -> None:
        class _RecallEngine(_FakeEngine):
            def __init__(self, root: Path) -> None:
                super().__init__(root)
                self.probe_calls: List[Dict[str, Any]] = []
                self.probe_hits: List[Any] = []

            def intercept_thought_indices(self, user_message, history=None, query_lobes=None, max_fetch=10):
                self.probe_calls.append({"query": user_message, "query_lobes": list(query_lobes or [])})
                return {"triggered": bool(self.probe_hits), "matched_keys": list(self.probe_hits), "scores": []}

        with tempfile.TemporaryDirectory() as td:
            eng = _RecallEngine(Path(td))
            lid = eng.create_lobe("家庭债务与资金往来", lobe_type="global", description="家庭债权债务")["lobe"]["lobe_id"]
            other = eng.create_lobe("旅行计划", lobe_type="global", description="出行安排")["lobe"]["lobe_id"]
            eng.implant_memory("表哥 2025 年借了我们家 9 万元，约定三年内还清", lobe_id=lid)
            eng.implant_memory("下个月去杭州", lobe_id=other)
            hub = CoreRouterManager()
            eng.probe_hits = [(lid, 1)]
            eng.scripted_router_json = {"action": "add_memory", "target_lobe_ids": [lid]}
            eng.scripted_compose_output = "重复 #1"
            events = list(hub.stream_routed_request(eng, "记一下：表哥欠我们家九万块，三年内还"))
            done = [e for e in events if e.get("done")][-1]
            rr = done["router_result"]
            # Target category was mounted and the conscious recall ran ONLY on it.
            self.assertTrue(eng.is_lobe_loaded_in_ram(lid))
            self.assertFalse(eng.is_lobe_loaded_in_ram(other))
            self.assertEqual(eng.probe_calls[-1]["query_lobes"], [lid])
            # The recalled memory was shown to the composer, which flagged it as a duplicate.
            compose_msg = [c["message"] for c in eng.chat_calls if c["message"].startswith(MEMORY_COMPOSE_MARK)][-1]
            self.assertIn("#1：表哥 2025 年借了我们家 9 万元", compose_msg)
            self.assertTrue(rr["duplicate"])
            self.assertEqual(rr["engram_id"], 1)
            self.assertEqual(len(eng.engrams[lid]), 1)
            self.assertEqual(rr["recall_method"], "neural+lexical")

            # No similar memory -> the AI-composed text is written.
            eng.probe_hits = []
            eng.scripted_compose_output = "存储\n朋友小王借走 5000 元，下周还"
            rr2 = [e for e in hub.stream_routed_request(eng, "小王借走了 5000 元，说下周还") if e.get("done")][-1]["router_result"]
            self.assertFalse(rr2["duplicate"])
            self.assertEqual(eng.engrams[lid][rr2["engram_id"]]["raw_text"], "朋友小王借走 5000 元，下周还")

    def test_compose_output_parser(self) -> None:
        self.assertEqual(
            _parse_memory_compose_output("存储\n内容 A\n内容 B", []),
            {"verdict": "store", "duplicate_of": None, "update_of": None, "content": "内容 A\n内容 B"},
        )
        self.assertEqual(_parse_memory_compose_output("【存储】：内容 A", [])["content"], "内容 A")
        self.assertEqual(_parse_memory_compose_output("重复 #3", [3, 4])["duplicate_of"], 3)
        self.assertEqual(_parse_memory_compose_output("重复#3", [3])["verdict"], "duplicate")
        # A duplicate claim pointing at no recalled memory is not trusted.
        self.assertEqual(_parse_memory_compose_output("重复 #9\n新内容", [3])["verdict"], "store")
        self.assertEqual(_parse_memory_compose_output("不存储", [])["verdict"], "skip")
        # Content that merely starts with the verdict word is not a verdict line.
        self.assertEqual(_parse_memory_compose_output("存储在 NAS 上的照片备份每周日同步", [])["content"], "存储在 NAS 上的照片备份每周日同步")
        self.assertEqual(_parse_memory_compose_output("用户的笔记本是 M4 Max", [])["content"], "用户的笔记本是 M4 Max")
        # `更新 #id` merges into a recalled memory of the same category ...
        upd = _parse_memory_compose_output("更新 #3\n父亲腿上是轻微过敏或湿疹，仍需买药膏", [3, 4])
        self.assertEqual((upd["verdict"], upd["update_of"]), ("update", 3))
        self.assertEqual(upd["content"], "父亲腿上是轻微过敏或湿疹，仍需买药膏")
        self.assertEqual(_parse_memory_compose_output("UPDATE #3\n merged", [3])["verdict"], "update")
        # ... a bare `更新` with exactly one recalled memory resolves to it ...
        self.assertEqual(_parse_memory_compose_output("更新\n合并后的正文", [7])["update_of"], 7)
        # ... but an id that was never recalled, or an empty merge text, must never rewrite anything.
        self.assertEqual(_parse_memory_compose_output("更新 #9\n正文", [3])["verdict"], "store")
        self.assertEqual(_parse_memory_compose_output("更新 #3", [3])["verdict"], "store")


class _ProbeEngine(_FakeEngine):
    """Fake engine with the engine's pure-forward conscious recall (`intercept_thought_indices`)."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.probe_calls: List[Dict[str, Any]] = []
        self.probe_hits: List[Any] = []

    def intercept_thought_indices(
        self, user_message, history=None, query_lobes=None, max_fetch=10
    ) -> Dict[str, Any]:
        self.probe_calls.append({"query": user_message, "query_lobes": list(query_lobes or [])})
        return {"triggered": bool(self.probe_hits), "matched_keys": list(self.probe_hits), "scores": []}


class FollowUpSupplementAndMultiLobeTests(unittest.TestCase):
    """Second-turn supplements update the existing memory; retrieval mounts every relevant lobe."""

    def test_followup_supplement_detection_and_dialog_digest(self) -> None:
        self.assertTrue(_looks_like_followup_supplement("没那么严重,只是轻微的过敏或者是湿疹而已"))
        self.assertTrue(_looks_like_followup_supplement("之前说的不太准确，其实我爸是轻微湿疹"))
        self.assertTrue(_looks_like_followup_supplement("金额改成 5 万"))
        # Questions / advice requests are never treated as supplements.
        self.assertFalse(_looks_like_followup_supplement("其实大模型怎么提速？"))
        self.assertFalse(_looks_like_followup_supplement("你觉得其实哪些东西需要创造力"))
        self.assertFalse(_looks_like_followup_supplement("我爸的腿上有问题，要给他买点药膏"))

        digest = _build_history_digest(
            [
                {"role": "user", "content": "我爸的腿上有问题，要给他买点药膏，比如说三九"},
                {"role": "assistant", "content": "关于您父亲腿部问题的深度分析" + "详" * 400},
                {"role": "tool", "content": "ignored"},
            ]
        )
        self.assertIn("- 用户：我爸的腿上有问题", digest)
        self.assertIn("- 助手：关于您父亲腿部问题的深度分析", digest)
        self.assertNotIn("ignored", digest)
        # Assistant replies are clipped hard so routing stays fast.
        self.assertLess(len(digest), 500)
        self.assertEqual(_build_history_digest(None), "")

    def test_destructive_rewrite_guard(self) -> None:
        old = "父亲腿上有问题，要给他买药膏，考虑三九或治疗癣之类的药膏"
        self.assertFalse(_is_destructive_rewrite(old, "父亲腿上是轻微过敏或湿疹，仍要买药膏，曾考虑三九等药膏"))
        self.assertTrue(_is_destructive_rewrite(old, "今天天气不错"))
        self.assertTrue(_is_destructive_rewrite(old, ""))

    def test_second_turn_supplement_updates_the_existing_memory_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _ProbeEngine(Path(td))
            lid = eng.create_lobe("个人与生活综合备忘", description="个人生活、家人健康与待办备忘")["lobe"]["lobe_id"]
            eng.implant_memory("父亲腿上有问题，要给他买药膏，考虑三九之类的药膏", lobe_id=lid)
            eng.probe_hits = [(lid, 1)]
            hub = CoreRouterManager()
            merged = "父亲腿上的问题并不严重，是轻微的过敏或湿疹，仍需买药膏（曾考虑三九之类的药膏）"

            history = [
                {"role": "user", "content": "我爸的腿上有问题，要给他买点药膏，比如说三九"},
                {"role": "assistant", "content": "建议先就医确认病因。"},
            ]
            eng.scripted_router_json = {
                "reason": "本轮在澄清前文说过的父亲腿部问题，属于补全信息",
                "action": "chat",
                "target_lobe_ids": [lid],
                "store_memory": True,
                "store_lobe_id": lid,
                "memory_content": merged,
            }
            eng.scripted_compose_output = f"更新 #1\n{merged}"
            eng.scripted_answer = "这属于轻微过敏或湿疹，护理建议如下…"

            events = list(
                hub.stream_routed_request(
                    eng, "没那么严重,只是轻微的过敏或者是湿疹而已", history=history
                )
            )
            done = [e for e in events if e.get("done")][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            stored = rr["stored_memory"]
            self.assertTrue(stored["updated"])
            self.assertEqual(stored["engram_id"], 1)
            self.assertEqual(stored["previous_content"], "父亲腿上有问题，要给他买药膏，考虑三九之类的药膏")
            # The existing memory was rewritten in place — no contradicting second copy.
            self.assertEqual(len(eng.engrams[lid]), 1)
            self.assertEqual(eng.engrams[lid][1]["raw_text"], merged)
            self.assertIn("已识别为信息补全", done["answer"])
            self.assertIn("✏️ 已就地更新", done["thinking"])
            self.assertTrue(any(e.get("router_stage") == "memory_updated" for e in events))

            # Stage 1 and the Stage 2 composer both see the previous turn.
            router_call = next(c for c in eng.chat_calls if "核心记忆路由器" in c["message"])
            self.assertIn("【前文对话", router_call["message"])
            self.assertIn("我爸的腿上有问题", router_call["message"])
            compose_call = next(c for c in eng.chat_calls if c["message"].startswith(MEMORY_COMPOSE_MARK))
            self.assertIn("【前文对话", compose_call["message"])
            self.assertIn("更新 #编号", compose_call["message"])
            self.assertIn("#1：父亲腿上有问题", compose_call["message"])
            # The recall probe searched the refined memory using the previous turn as context,
            # not just this short clarification.
            self.assertIn("我爸的腿上有问题", eng.probe_calls[-1]["query"])
            self.assertEqual(eng.probe_calls[-1]["query_lobes"], [lid])

    def test_merge_that_would_lose_the_old_memory_appends_instead(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _ProbeEngine(Path(td))
            lid = eng.create_lobe("家庭健康与用药记录", description="家人健康与用药")["lobe"]["lobe_id"]
            eng.implant_memory("父亲腿上有问题，要给他买药膏，考虑三九或治疗癣之类的药膏", lobe_id=lid)
            eng.probe_hits = [(lid, 1)]
            hub = CoreRouterManager()
            eng.scripted_router_json = {
                "action": "chat",
                "target_lobe_ids": [lid],
                "store_memory": True,
                "store_lobe_id": lid,
                "memory_content": "父亲腿上的药膏暂时不买了",
            }
            # The composer claims an update, but its text would throw the old memory away.
            eng.scripted_compose_output = "更新 #1\n暂时不买了"
            events = list(
                hub.stream_routed_request(
                    eng,
                    "其实父亲腿上那个问题没那么严重，药膏先不买了",
                    history=[{"role": "user", "content": "我爸的腿上有问题，要给他买点药膏"}],
                )
            )
            done = [e for e in events if e.get("done")][-1]
            stored = done["router_result"]["stored_memory"]
            self.assertFalse(stored.get("updated", False))
            # Nothing was overwritten: the old memory is intact and the text was appended instead.
            self.assertEqual(len(eng.engrams[lid]), 2)
            self.assertIn("父亲腿上有问题", eng.engrams[lid][1]["raw_text"])
            self.assertIn("会丢失原记忆内容", done["thinking"])

    def test_update_target_outside_the_recalled_set_is_never_rewritten(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _ProbeEngine(Path(td))
            lid = eng.create_lobe("个人与生活综合备忘", description="个人生活备忘")["lobe"]["lobe_id"]
            eng.implant_memory("父亲腿上有问题，要给他买药膏", lobe_id=lid)
            eng.implant_memory("房贷每月 8200 元，还有 18 年", lobe_id=lid)
            eng.probe_hits = [(lid, 1)]
            hub = CoreRouterManager()
            eng.scripted_router_json = {
                "action": "chat",
                "target_lobe_ids": [lid],
                "store_memory": True,
                "store_lobe_id": lid,
                "memory_content": "父亲腿上是轻微过敏或湿疹",
            }
            # #2 was never recalled for this turn: it must not be touched.
            eng.scripted_compose_output = "更新 #2\n父亲腿上是轻微过敏或湿疹"
            done = [
                e
                for e in hub.stream_routed_request(
                    eng,
                    "没那么严重,只是轻微的过敏或者是湿疹而已",
                    history=[{"role": "user", "content": "我爸的腿上有问题"}],
                )
                if e.get("done")
            ][-1]
            self.assertFalse(done["router_result"]["stored_memory"].get("updated", False))
            self.assertEqual(eng.engrams[lid][2]["raw_text"], "房贷每月 8200 元，还有 18 年")

    def test_chat_mounts_every_relevant_category_not_just_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            l1 = eng.create_lobe("订单服务", description="管理订单创建与库存扣减")["lobe"]["lobe_id"]
            l2 = eng.create_lobe("支付服务", description="管理支付回调与对账流程")["lobe"]["lobe_id"]
            eng.create_lobe("个人书签", description="收藏网页书签与技术文章")
            hub = CoreRouterManager()

            # The router names only one of two clearly relevant categories: the other is added back.
            eng.scripted_router_json = {
                "action": "chat",
                "target_lobe_ids": [l1],
                "store_memory": False,
            }
            events = list(hub.stream_routed_request(eng, "订单服务和支付服务的状态流转是怎么联动的，帮我分析一下"))
            done = [e for e in events if e.get("done")][-1]
            mounted = done["router_result"]["target_lobe_ids"]
            self.assertEqual(mounted[0], l1)
            self.assertIn(l2, mounted)
            self.assertEqual(eng.chat_calls[-1]["query_lobes"], mounted)
            self.assertTrue(eng.is_lobe_loaded_in_ram(l2))

            # An intentionally reported missing category is still never back-filled with guesses.
            eng.scripted_router_json = {
                "action": "query",
                "target_lobe_ids": [],
                "missing_category_name": "推荐引擎",
                "query_text": "推荐引擎怎么做召回",
            }
            done2 = [
                e for e in hub.stream_routed_request(eng, "帮我查询推荐引擎怎么做召回") if e.get("done")
            ][-1]
            self.assertFalse(done2["router_result"]["ok"])
            self.assertIn("记忆分类「推荐引擎」不存在", done2["answer"])

    def test_engine_tells_the_model_to_screen_multi_lobe_recall(self) -> None:
        from neuroqwen import engram_v9 as eg

        note = eg.MULTI_LOBE_SCREENING_NOTE.format(count=2, names="「订单服务」、「支付服务」")
        self.assertIn("2 个记忆分类", note)
        self.assertIn("「订单服务」、「支付服务」", note)
        self.assertIn("可能混有与当前问题无关的内容", note)
        self.assertIn("逐块判断", note)
        self.assertIn("忽略", eg.RECALL_RELEVANCE_SCREEN_CUE)
        # The note is injected whenever more than one category is mounted ...
        chat_src = inspect.getsource(eg.SubconsciousEngramEngine.stream_chat_v9)
        self.assertIn("len(q_lids) > 1", chat_src)
        self.assertIn("MULTI_LOBE_SCREENING_NOTE.format", chat_src)
        # ... and every woken-block cue repeats the per-block screening instruction.
        engine_src = Path(inspect.getsourcefile(eg.SubconsciousEngramEngine)).read_text(encoding="utf-8")
        self.assertGreaterEqual(engine_src.count("{RECALL_RELEVANCE_SCREEN_CUE}"), 3)

    def test_routing_prompt_demands_multi_lobe_selection(self) -> None:
        hub = CoreRouterManager()
        prompt = hub._build_routing_prompt(
            "订单服务和支付服务怎么联动",
            [
                {"lobe_id": "v9lobe_a", "name": "订单服务", "num_engrams": 3, "description": "订单", "project_name": ""},
                {"lobe_id": "v9lobe_b", "name": "支付服务", "num_engrams": 2, "description": "支付", "project_name": ""},
            ],
        )
        self.assertIn("多分类联合检索", prompt)
        self.assertIn("最多 4 个", prompt)
        self.assertIn("补全/更正识别", prompt)
        self.assertNotIn("【前文对话（", prompt)


class SchedulerConcurrencyAndLockTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_concurrency_1_is_strict_fifo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched = MemoryRequestScheduler(Path(td))
            self.assertEqual(sched.max_concurrency, 1)
            order: List[int] = []
            active = 0
            peak = 0

            async def run_one(idx: int):
                async def resolve(_rec):
                    return [f"lobe_{idx}"]

                async def exec_fn(_rec):
                    nonlocal active, peak
                    active += 1
                    peak = max(peak, active)
                    order.append(idx)
                    await asyncio.sleep(0.03)
                    active -= 1
                    return {"answer": f"ok-{idx}"}

                return await sched.submit(
                    client_name="codex",
                    tool_name="memory_query",
                    request_text=f"req {idx}",
                    resolve_lock_keys=resolve,
                    execute_fn=exec_fn,
                )

            t1 = asyncio.create_task(run_one(1))
            await asyncio.sleep(0.005)
            t2 = asyncio.create_task(run_one(2))
            await asyncio.sleep(0.005)
            t3 = asyncio.create_task(run_one(3))
            await asyncio.gather(t1, t2, t3)
            self.assertEqual(order, [1, 2, 3])
            self.assertEqual(peak, 1)

    async def test_concurrency_gt_1_parallelizes_distinct_lobes_and_serializes_same_lobe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched = MemoryRequestScheduler(Path(td))
            sched.update_settings(max_concurrency=3)

            # A) Distinct lobes run concurrently
            active_distinct = 0
            peak_distinct = 0

            async def run_distinct(lid: str):
                async def resolve(_rec):
                    return [lid]

                async def exec_fn(_rec):
                    nonlocal active_distinct, peak_distinct
                    active_distinct += 1
                    peak_distinct = max(peak_distinct, active_distinct)
                    await asyncio.sleep(0.05)
                    active_distinct -= 1
                    return {"answer": lid}

                return await sched.submit(
                    client_name="claude_code",
                    tool_name="memory_query",
                    request_text=lid,
                    resolve_lock_keys=resolve,
                    execute_fn=exec_fn,
                )

            await asyncio.gather(run_distinct("lobe_A"), run_distinct("lobe_B"))
            self.assertGreaterEqual(peak_distinct, 2)

            # B) Same lobe MUST serialize even when max_concurrency=3!
            same_lobe_active = 0
            same_lobe_peak = 0
            saw_waiting_lock = False

            async def run_same(tag: str):
                async def resolve(_rec):
                    return ["lobe_SHARED"]

                async def exec_fn(rec):
                    nonlocal same_lobe_active, same_lobe_peak
                    same_lobe_active += 1
                    same_lobe_peak = max(same_lobe_peak, same_lobe_active)
                    await asyncio.sleep(0.05)
                    same_lobe_active -= 1
                    return {"answer": tag}

                return await sched.submit(
                    client_name="antigravity",
                    tool_name="memory_update",
                    request_text=tag,
                    resolve_lock_keys=resolve,
                    execute_fn=exec_fn,
                )

            task1 = asyncio.create_task(run_same("w1"))
            await asyncio.sleep(0.01)
            task2 = asyncio.create_task(run_same("w2"))
            await asyncio.sleep(0.015)
            snap = sched.snapshot()
            if any(c["status"] == "waiting_lobe_lock" for c in snap["calls"]):
                saw_waiting_lock = True
            await asyncio.gather(task1, task2)
            self.assertEqual(same_lobe_peak, 1)
            self.assertTrue(saw_waiting_lock)


class McpProtocolAndClientInjectorTests(unittest.TestCase):
    def test_all_mcp_tools_expose_single_required_request_param(self) -> None:
        names = {t["name"] for t in MCP_TOOLS}
        nl_tools = {"memory_query", "memory_add", "memory_update", "memory_delete", "memory_route"}
        self.assertEqual(
            names,
            nl_tools | {"memory_verify_list", "memory_verify_update", "memory_result"},
        )
        by_name = {t["name"]: t for t in MCP_TOOLS}
        for t in MCP_TOOLS:
            if t["name"] not in nl_tools:
                continue
            schema = t["inputSchema"]
            # `request` stays the only required argument; `project` is optional project-memory scope.
            self.assertEqual(list(schema["properties"].keys()), ["request", "project"])
            self.assertEqual(schema["required"], ["request"])
            self.assertIn("支持的不同调用能力与典型用法", t["description"])

        # Original core semantics preserved + calling capability guidance present
        q_desc = by_name["memory_query"]["description"]
        self.assertIn("查询 NeuroQwen 全局核心记忆库", q_desc)
        self.assertIn("记忆分类 xxx 不存在", q_desc)
        self.assertIn("类似", q_desc)
        self.assertIn("指定记忆分类", q_desc)

        r_desc = by_name["memory_route"]["description"]
        self.assertIn("NeuroQwen 核心记忆路由统一入口", r_desc)
        self.assertIn("类似的相关记忆", r_desc)
        self.assertIn("指定记忆分类", r_desc)

    def test_client_injector_codex_claude_antigravity_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            # Pre-seed existing Codex TOML & Claude JSON to ensure zero data loss!
            codex_path = home / ".codex" / "config.toml"
            codex_path.parent.mkdir(parents=True, exist_ok=True)
            codex_path.write_text('model = "gpt-5"\n\n[mcp_servers.other]\nurl = "http://localhost:9999"\n', encoding="utf-8")

            claude_path = home / ".claude.json"
            claude_path.write_text(json.dumps({"theme": "dark", "mcpServers": {"keep": {"command": "echo"}}}), encoding="utf-8")

            ag_dir = home / ".gemini" / "config"
            ag_dir.mkdir(parents=True, exist_ok=True)
            (ag_dir / "mcp_config.json").write_text("", encoding="utf-8")  # empty file edge case!

            inj = McpClientInjector(home_dir=home)
            url = "http://127.0.0.1:8765/mcp"

            for cid in ("codex", "claude_code", "antigravity"):
                res = inj.inject(cid, url)
                self.assertTrue(res["ok"])
                self.assertTrue(res["installed"])

            # Verify valid TOML & preserved existing keys
            codex_data = tomllib.loads(codex_path.read_text(encoding="utf-8"))
            self.assertEqual(codex_data["model"], "gpt-5")
            self.assertIn("other", codex_data["mcp_servers"])
            self.assertEqual(codex_data["mcp_servers"][MCP_SERVER_KEY_TOML]["url"], url)

            claude_data = json.loads(claude_path.read_text(encoding="utf-8"))
            self.assertEqual(claude_data["theme"], "dark")
            self.assertIn("keep", claude_data["mcpServers"])
            self.assertEqual(claude_data["mcpServers"][MCP_SERVER_KEY_JSON]["url"], url)

            ag_data = json.loads((ag_dir / "mcp_config.json").read_text(encoding="utf-8"))
            self.assertIn(MCP_SERVER_KEY_JSON, ag_data["mcpServers"])
            self.assertIn("--client", ag_data["mcpServers"][MCP_SERVER_KEY_JSON]["args"])

            # Remove all three and confirm preserved keys remain intact
            for cid in ("codex", "claude_code", "antigravity"):
                rem = inj.remove(cid)
                self.assertTrue(rem["ok"])
                self.assertFalse(rem["installed"])
            codex_after = tomllib.loads(codex_path.read_text(encoding="utf-8"))
            self.assertNotIn(MCP_SERVER_KEY_TOML, codex_after.get("mcp_servers", {}))
            self.assertIn("other", codex_after["mcp_servers"])

    def test_mcp_http_endpoints_work_even_without_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = srv.create_app(None, state_root=Path(td))
            with TestClient(app) as client:
                # MCP status & settings work before loading model
                st = client.get("/api/mcp/status")
                self.assertEqual(st.status_code, 200)
                self.assertEqual(st.json()["max_concurrency"], 1)

                upd = client.post("/api/mcp/settings", json={"max_concurrency": 3, "idle_unload_seconds": 300})
                self.assertEqual(upd.status_code, 200)
                self.assertEqual(upd.json()["max_concurrency"], 3)
                self.assertEqual(upd.json()["idle_unload_seconds"], 300)

                # Standard MCP JSON-RPC initialize & tools/list
                r_init = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                self.assertEqual(r_init.status_code, 200)
                self.assertEqual(r_init.json()["result"]["serverInfo"]["name"], "neuroqwen_memory")

                r_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
                self.assertEqual(r_list.status_code, 200)
                listed = r_list.json()["result"]["tools"]
                self.assertEqual(len(listed), 8)
                self.assertIn("memory_result", {t["name"] for t in listed})

                # Settings & Export endpoints work even before loading a model
                s_get = client.get("/api/settings")
                self.assertEqual(s_get.status_code, 200)
                self.assertTrue(s_get.json()["ok"])

                s_post = client.post(
                    "/api/settings",
                    json={
                        "default_router_model_id": "Qwen3.5-4B",
                        "default_router_model_path": "/fake/Qwen3.5-4B",
                        "auto_switch_router_model": True,
                        "idle_unload_seconds": 480,
                        "router_storage_note": "test-note",
                    },
                )
                self.assertEqual(s_post.status_code, 200)
                self.assertEqual(s_post.json()["default_router_model_id"], "Qwen3.5-4B")
                self.assertEqual(s_post.json()["idle_unload_seconds"], 480)

                s_exp = client.get("/api/settings/export?scope=global&include_settings=true")
                self.assertEqual(s_exp.status_code, 200)
                exp_json = s_exp.json()
                self.assertEqual(exp_json["format"], "neuroqwen_memory_bundle")
                self.assertEqual(exp_json["settings"]["router_storage_note"], "test-note")

    def test_router_ui_scroll_input_and_settings_tab_present(self) -> None:
        html = srv.STUDIO_HTML
        self.assertIn("#messages, #routerMessages {", html)
        self.assertIn("#chatInput, #routerInput {", html)
        self.assertIn('id="routerScrollNavBar"', html)
        self.assertIn('id="settingsView"', html)
        self.assertIn('id="navSettingsBtn"', html)
        self.assertIn('id="settingsRouterModelSelect"', html)
        self.assertIn('id="importBundleFileInput"', html)


class MoveMemoryAndAutoStoreGuardTests(unittest.TestCase):
    """Cross-category reclassification, history-anchored engram lookup, and external-article auto-store guard."""

    def test_recent_stored_anchor_preserved_in_history_digest(self) -> None:
        history = [
            {"role": "user", "content": "看下这个观点是什么，帮我分析一下"},
            {
                "role": "assistant",
                "content": (
                    "> 💾 **已自动记录至「个人与生活综合备忘」**（`#4`）：智能前沿与成本-产出前沿\n\n"
                    + "深度解析" * 200
                ),
            },
            {"role": "user", "content": "你的归类不对吧"},
            {"role": "assistant", "content": "您说得对，应该将英文文章归入「本地模型评测笔记」。"},
        ]
        recent = _extract_recent_stored_memory_from_history(history)
        self.assertIsNotNone(recent)
        self.assertEqual(recent["lobe_name"], "个人与生活综合备忘")
        self.assertEqual(recent["engram_id"], 4)
        digest = _build_history_digest(history)
        self.assertIn("[前文最近写入记忆] 分类=「个人与生活综合备忘」, 记忆ID=#4", digest)

    def test_ai_driven_multi_turn_move_memory_to_existing_lobe(self) -> None:
        """
        100% AI-driven reclassification: Stage 1 AI outputs `move_memory` and Stage 2 AI Move Planner
        inspects the real engrams + dialog digest and confirms moving #4 into 「本地模型评测笔记」.
        """
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            memo_lid = eng.create_lobe("个人与生活综合备忘", description="个人生活备忘")["lobe"]["lobe_id"]
            eval_lid = eng.create_lobe("本地模型评测笔记", description="AI 模型评测与技术笔记")["lobe"]["lobe_id"]
            for i in range(1, 4):
                eng.implant_memory(f"普通备忘 #{i}", lobe_id=memo_lid)
            article_summary = "构建智能的前沿与利用智能的前沿（cost-to-outcome frontier）核心观点"
            imp = eng.implant_memory(article_summary, lobe_id=memo_lid)
            self.assertEqual(imp["engram_id"], 4)

            history = [
                {"role": "user", "content": "看下这个观点是什么，帮我分析一下"},
                {
                    "role": "assistant",
                    "content": (
                        f"> 💾 **已自动记录至「个人与生活综合备忘」**（`#4`）：{article_summary}\n\n"
                        "## 深度解析：智能前沿与成本-产出前沿"
                    ),
                },
                {"role": "user", "content": "你的归类不对吧"},
                {
                    "role": "assistant",
                    "content": "您说得对，我应该将英文文章归入「本地模型评测笔记」（而非「个人与生活综合备忘」）。",
                },
            ]

            hub = CoreRouterManager()
            eng.scripted_router_json = {
                "reason": "结合前文对话，用户要求把个人与生活综合备忘的 #4 迁移到本地模型评测笔记",
                "action": "move_memory",
                "source_lobe_id": memo_lid,
                "target_lobe_ids": [eval_lid],
                "target_engram_id": 4,
            }
            eng.scripted_move_plan_json = {
                "confirm_move": True,
                "reason": "确认将 #4 从个人与生活综合备忘迁移至本地模型评测笔记",
                "source_lobe_id": memo_lid,
                "source_engram_ids": [4],
                "dest_lobe_id": eval_lid,
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": "",
            }
            events = list(hub.stream_routed_request(eng, "你倒是修改啊", history=history))
            done = [e for e in events if e.get("done")][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "move_memory")
            self.assertEqual(rr["source_lobe_id"], memo_lid)
            self.assertEqual(rr["source_engram_id"], 4)
            self.assertEqual(rr["lobe_id"], eval_lid)
            # Stage-2 AI Move Planner actually ran and saw the real DB memory #4!
            move_plan_call = next(c for c in eng.chat_calls if c["message"].startswith(MOVE_PLAN_MARK))
            self.assertIn("#4: 构建智能的前沿", move_plan_call["message"])
            # Removed from old category, preserved verbatim in the destination category.
            self.assertNotIn(4, eng.engrams[memo_lid])
            self.assertEqual(len(eng.engrams[memo_lid]), 3)
            self.assertEqual(len(eng.engrams[eval_lid]), 1)
            self.assertEqual(eng.engrams[eval_lid][rr["engram_id"]]["raw_text"], article_summary)
            self.assertIn("移动至「本地模型评测笔记」", done["answer"])

    def test_explicit_move_memory_auto_creates_new_destination_category(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            memo_lid = eng.create_lobe("个人与生活综合备忘", description="个人生活备忘")["lobe"]["lobe_id"]
            eng.implant_memory("旧备忘", lobe_id=memo_lid)
            eng.implant_memory("成本-产出前沿框架与斯蒂格勒信息经济学", lobe_id=memo_lid)
            history = [
                {"role": "user", "content": "帮我记住这篇前沿文章"},
                {"role": "assistant", "content": "> 💾 **已自动记录至「个人与生活综合备忘」**（`#2`）：成本-产出前沿框架"},
            ]
            hub = CoreRouterManager()
            eng.scripted_router_json = {
                "reason": "用户要求将刚才存入的记忆移到新分类 AI前沿观点",
                "action": "move_memory",
                "source_lobe_id": memo_lid,
                "target_lobe_ids": [],
                "new_lobe_name": "AI前沿观点",
                "new_lobe_description": "收藏和整理 AI 行业前沿观点、论文洞察与技术趋势分析。",
                "target_engram_id": 2,
            }
            done = [
                e for e in hub.stream_routed_request(eng, "把刚才那条移到「AI前沿观点」分类里", history=history)
                if e.get("done")
            ][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "move_memory")
            self.assertTrue(rr["auto_created_lobe"])
            self.assertEqual(rr["lobe_name"], "AI前沿观点")
            self.assertNotIn(2, eng.engrams[memo_lid])
            self.assertIn("成本-产出前沿框架", eng.engrams[rr["lobe_id"]][rr["engram_id"]]["raw_text"])

    def test_short_nudge_never_overwrites_memory_content_in_update_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            lid = eng.create_lobe("个人与生活综合备忘", description="个人生活备忘")["lobe"]["lobe_id"]
            orig = "父亲腿上是轻微过敏或湿疹，需买药膏"
            eng.implant_memory(orig, lobe_id=lid)
            history = [
                {"role": "user", "content": "我爸腿上是轻微过敏"},
                {"role": "assistant", "content": f"> 💾 **已自动记录至「个人与生活综合备忘」**（`#1`）：{orig}"},
            ]
            hub = CoreRouterManager()
            eng.scripted_router_json = {
                "reason": "用户催促修改记忆内容",
                "action": "update_memory",
                "target_lobe_ids": [lid],
                "target_engram_id": None,
                "memory_content": "",
            }
            done = [
                e for e in hub.stream_routed_request(eng, "你倒是修改啊", history=history)
                if e.get("done")
            ][-1]
            rr = done["router_result"]
            self.assertFalse(rr["ok"])
            self.assertEqual(rr["reason"], "missing_new_content")
            self.assertEqual(rr["engram_id"], 1)
            # Original memory must remain completely intact!
            self.assertEqual(eng.engrams[lid][1]["raw_text"], orig)

    def test_external_english_article_analysis_does_not_auto_store(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            memo_lid = eng.create_lobe("个人与生活综合备忘", description="个人生活备忘")["lobe"]["lobe_id"]
            hub = CoreRouterManager()
            article_prompt = (
                "看下这个观点是什么,帮我分析一下\n"
                "There are two frontiers we need to pursue: the frontier of building intelligence, "
                "and the frontier of building with intelligence. Advancing the first without the second "
                "is like building a railroad to nowhere. In 1961, the economist George Stigler introduced "
                "a framework for thinking about the economics of information."
            )
            self.assertTrue(_looks_like_external_article_analysis(article_prompt))
            # Even if the small router model mistakenly sets store_memory=True on a pure article
            # analysis prompt, the guardrail blocks it so personal memos are never polluted.
            eng.scripted_router_json = {
                "reason": "用户请求分析一段英文文章观点",
                "action": "chat",
                "target_lobe_ids": [],
                "store_memory": True,
                "store_lobe_id": memo_lid,
                "memory_content": "构建智能的前沿与利用智能的前沿",
            }
            done = [
                e for e in hub.stream_routed_request(eng, article_prompt)
                if e.get("done")
            ][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "chat")
            self.assertIsNone(rr["stored_memory"])
            self.assertEqual(len(eng.engrams[memo_lid]), 0)


class AiDrivenMigrationAndDedupTests(unittest.TestCase):
    """
    Regression tests ensuring 100% AI-driven migration with ZERO hardcoded keyword/regex auto-moves:
      - Reporting duplicates ('在 个人与生活综合备忘 原来有重复的') NEVER triggers keyword move back
      - Stage-2 AI Move Planner can cancel mistaken moves (`confirm_move: false`) with zero mutation
      - Stage-2 AI Move Planner can confirm moves to existing or newly created categories, and multi-ID dedup moves
      - Bullet/whitespace/truncated-copy dedup, description exclusion hygiene, and Stage-3 receipt consistency
    """

    _FULL_BOOKMARK_TEXT = (
        "- 谷歌账号购买资源：https://gmailbuy.com/\n"
        "- IP 纯净度检测工具：https://ip.net.coffee/claude/\n"
        "- 海妖加密货币相关邮箱：tlztanluzhe@gmail.com\n"
        "- 海妖加密货币平台链接：https://pro.kraken.com/app/home?drawer=chat\n"
        "- Facebook 广告 IP 归属地查询工具：https://www.facebook.com/ads/library/\n"
        "- 指纹信息检测工具：https://who.1ms.dog/"
    )

    _PASTED_CARD_TEXT = (
        "把下面内容,移动到专门的书签中,个人与生活综合备忘 #2 · 🕒 2026-12-06 17:19:45 周日\n"
        "✏️ 修改\n"
        "🗑️ 删除\n"
        "距今 12.1小时前 · 槽位 405 · 鲜活度 93.1%\n"
        "- 谷歌账号购买资源：https://gmailbuy.com/\n"
        "- IP 纯净度检测工具：https://ip.net.coffee/claude/\n"
        "- 海妖加密货币相关邮箱：tlztanluzhe@gmail.com\n"
        "- 海妖加密货币平台链接：https://pro.kraken.com/app/home?drawer=chat\n"
        "- Facebook 广告 IP 归属地查询工具：https://www.facebook.com/ads/library/\n"
        "- 指纹信息检测工具：https://who.1ms.do…"
    )

    def test_no_hardcoded_keyword_move_on_duplicate_feedback_and_ai_can_cancel_move(self) -> None:
        """
        Exact regression for the reported bug:
        After moving #2 from 个人与生活综合备忘 -> 个人书签 #0, saying
        '在 个人与生活综合备忘 原来有重复的' MUST NEVER move 个人书签 #0 back into 个人与生活综合备忘!
        """
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            memo_lid = eng.create_lobe("个人与生活综合备忘", description="个人生活备忘")["lobe"]["lobe_id"]
            bm_lid = eng.create_lobe("个人书签", description="网站书签与工具链接")["lobe"]["lobe_id"]
            eng.implant_memory(self._FULL_BOOKMARK_TEXT, lobe_id=memo_lid)  # duplicate leftover #1
            eng.implant_memory(self._FULL_BOOKMARK_TEXT, lobe_id=bm_lid)  # moved copy #1

            history = [
                {"role": "user", "content": self._PASTED_CARD_TEXT},
                {
                    "role": "assistant",
                    "content": f"📦 已将记忆从「个人与生活综合备忘」（`{memo_lid}` · `#2`）移动至「个人书签」（`{bm_lid}` · 新编号 `#1`）",
                },
                {"role": "user", "content": "有重复的"},
                {"role": "assistant", "content": "收到您的反馈。"},
            ]
            hub = CoreRouterManager()

            # 1) Even with no LLM router (heuristic fallback), NO keyword rule may trigger move_memory!
            dec_heur = hub.route_request(eng, "在 个人与生活综合备忘 原来有重复的", history=history, use_llm_router=False)
            self.assertNotEqual(dec_heur.action, "move_memory")

            # 2) Even if Stage-1 AI slips and emits `move_memory` with empty source/dest,
            #    Python NEVER guesses source=个人书签 / dest=个人与生活综合备忘; Stage-2 AI cancels cleanly!
            eng.scripted_router_json = {
                "reason": "误判",
                "action": "move_memory",
                "source_lobe_id": "",
                "target_lobe_ids": [],
                "target_engram_id": None,
            }
            eng.scripted_move_plan_json = {
                "confirm_move": False,
                "reason": "用户只是指出个人与生活综合备忘里存在重复记录，并未要求将个人书签移回原分类",
                "source_lobe_id": "",
                "source_engram_ids": [],
                "dest_lobe_id": "",
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": "您只是在指出「个人与生活综合备忘」中还有重复记录，未执行反向迁移。如需删除其中的重复条目请直接告诉我。",
            }
            done = [
                e for e in hub.stream_routed_request(eng, "在 个人与生活综合备忘 原来有重复的", history=history)
                if e.get("done")
            ][-1]
            rr = done["router_result"]
            self.assertFalse(rr["ok"])
            self.assertEqual(rr["reason"], "move_cancelled_by_ai")
            # Both lobes remain completely untouched!
            self.assertEqual(len(eng.engrams[bm_lid]), 1)
            self.assertEqual(len(eng.engrams[memo_lid]), 1)

    def test_ai_driven_move_to_new_or_existing_category_and_multi_engram_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            memo_lid = eng.create_lobe("个人与生活综合备忘", description="个人生活备忘")["lobe"]["lobe_id"]
            eng.implant_memory("日常随记", lobe_id=memo_lid)
            eng.implant_memory(self._FULL_BOOKMARK_TEXT, lobe_id=memo_lid)  # #2
            eng.implant_memory(self._FULL_BOOKMARK_TEXT, lobe_id=memo_lid)  # #3 duplicate copy

            hub = CoreRouterManager()
            # AI decides to create a new bookmark category and move BOTH duplicate entries (#2, #3) cleanly!
            eng.scripted_router_json = {
                "reason": "用户要求将书签记忆移入新的书签分类",
                "action": "move_memory",
                "source_lobe_id": memo_lid,
                "target_lobe_ids": [],
                "new_lobe_name": "个人书签",
                "target_engram_id": 2,
            }
            eng.scripted_move_plan_json = {
                "confirm_move": True,
                "reason": "个人与生活综合备忘中 #2 和 #3 为同一批书签，合并迁入新建的个人书签分类",
                "source_lobe_id": memo_lid,
                "source_engram_ids": [2, 3],
                "dest_lobe_id": "",
                "new_lobe_name": "个人书签",
                "new_lobe_description": "收藏常用网站书签与实用工具链接。",
                "cancel_reply": "",
            }
            done = [e for e in hub.stream_routed_request(eng, self._PASTED_CARD_TEXT) if e.get("done")][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "move_memory")
            self.assertTrue(rr["auto_created_lobe"])
            self.assertEqual(rr["lobe_name"], "个人书签")
            self.assertEqual(rr["source_engram_ids"], [2, 3])
            # Source has only #1 left; destination has ONLY ONE deduplicated copy!
            self.assertEqual(list(eng.engrams[memo_lid].keys()), [1])
            bm_lid = rr["lobe_id"]
            self.assertEqual(len(eng.engrams[bm_lid]), 1)
            self.assertEqual(eng.engrams[bm_lid][rr["engram_id"]]["raw_text"], self._FULL_BOOKMARK_TEXT)

            # Second move: AI decides to reuse the existing 个人书签 category and dedupes if already present!
            eng.implant_memory(self._FULL_BOOKMARK_TEXT, lobe_id=memo_lid)  # #4
            eng.scripted_router_json = {
                "action": "move_memory",
                "source_lobe_id": memo_lid,
                "target_lobe_ids": [bm_lid],
                "target_engram_id": 4,
            }
            eng.scripted_move_plan_json = {
                "confirm_move": True,
                "reason": "将重复的 #4 迁入已有的个人书签分类",
                "source_lobe_id": memo_lid,
                "source_engram_ids": [4],
                "dest_lobe_id": bm_lid,
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": "",
            }
            done2 = [e for e in hub.stream_routed_request(eng, "把 #4 也移到个人书签") if e.get("done")][-1]
            rr2 = done2["router_result"]
            self.assertTrue(rr2["ok"])
            self.assertFalse(rr2["auto_created_lobe"])
            self.assertTrue(rr2["deduplicated_in_destination"])
            self.assertEqual(list(eng.engrams[memo_lid].keys()), [1])
            self.assertEqual(len(eng.engrams[bm_lid]), 1)

    def test_cross_model_info_passed_to_stage2_ai_move_planner(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td), model_path="/fake/MiniCPM5-2B-8bit")
            eng.current_model_id = "MiniCPM5-2B-8bit"
            eng.current_model_name = "MiniCPM5-2B-8bit"
            eng.create_lobe(
                "个人与生活综合备忘",
                lobe_type="global",
                model_id="Qwen3.5-4B",
                model_path="/fake/Qwen3.5-4B",
                model_name="Qwen3.5-4B",
            )
            hub = CoreRouterManager()
            eng.scripted_router_json = {
                "action": "move_memory",
                "source_lobe_id": "",
                "target_lobe_ids": [],
                "new_lobe_name": "个人书签",
                "target_engram_id": 2,
            }
            eng.scripted_move_plan_json = {
                "confirm_move": False,
                "reason": "个人与生活综合备忘绑定在 Qwen3.5-4B 下，当前模型 MiniCPM5-2B-8bit 无法直接迁移",
                "source_lobe_id": "",
                "source_engram_ids": [],
                "dest_lobe_id": "",
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": "「个人与生活综合备忘」绑定在模型 Qwen3.5-4B 下，请先切回该模型后再迁移。",
            }
            done = [e for e in hub.stream_routed_request(eng, self._PASTED_CARD_TEXT) if e.get("done")][-1]
            rr = done["router_result"]
            self.assertFalse(rr["ok"])
            self.assertEqual(rr["reason"], "move_cancelled_by_ai")
            self.assertEqual(hub.get_global_catalog(eng), [])
            move_call = next(c for c in eng.chat_calls if c["message"].startswith(MOVE_PLAN_MARK))
            self.assertIn("其他模型下的全局记忆分类", move_call["message"])
            self.assertIn("Qwen3.5-4B", move_call["message"])

    def test_helpers_card_chrome_exclusion_dedup_and_receipt_prompt(self) -> None:
        stripped = _strip_pasted_card_chrome(
            "个人与生活综合备忘 #2 · 🕒 2026-12-06 17:19:45 周日\n✏️ 修改\n🗑️ 删除\n距今 12.1小时前 · 槽位 405 · 鲜活度 93.1%\n- 谷歌账号购买资源：https://gmailbuy.com/",
            lobe_name="个人与生活综合备忘",
        )
        self.assertEqual(stripped, "- 谷歌账号购买资源：https://gmailbuy.com/")

        # Description exclusion boundaries must never trigger false category matches.
        bm_item = {
            "lobe_id": "v9lobe_bm",
            "name": "个人书签",
            "description": "专门收藏用户主动保存的网页书签与在线工具，不存放个人身份档案或财务账目。",
        }
        memo_item = {
            "lobe_id": "v9lobe_memo",
            "name": "个人与生活综合备忘",
            "description": "记录个人日常生活备忘与随手记事，偶尔包含链接或书签。",
        }
        self.assertFalse(_lobe_matches_category_label(bm_item, "财务账目"))
        self.assertFalse(_lobe_matches_category_label(bm_item, "个人档案"))
        self.assertTrue(_lobe_matches_category_label(bm_item, "书签"))
        self.assertFalse(_lobe_matches_category_label(memo_item, "书签"))

        # Bullet-reformatted duplicate is caught by _normalize_for_dedup & _store_with_ai.
        reformatted = (
            "- 谷歌账号购买资源：https://gmailbuy.com/\n\n"
            "IP 纯净度检测工具：https://ip.net.coffee/claude/\n"
            "海妖加密货币相关邮箱：tlztanluzhe@gmail.com\n"
            "海妖加密货币平台链接：https://pro.kraken.com/app/home?drawer=chat\n"
            "Facebook 广告 IP 归属地查询工具：https://www.facebook.com/ads/library/\n"
            "指纹信息检测工具：https://who.1ms.dog/"
        )
        self.assertEqual(_normalize_for_dedup(self._FULL_BOOKMARK_TEXT), _normalize_for_dedup(reformatted))
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            memo_lid = eng.create_lobe("个人与生活综合备忘", description="个人生活备忘")["lobe"]["lobe_id"]
            eng.implant_memory(self._FULL_BOOKMARK_TEXT, lobe_id=memo_lid)
            hub = CoreRouterManager()
            eng.scripted_router_json = {"action": "add_memory", "target_lobe_ids": [memo_lid]}
            eng.scripted_compose_output = "存储\n" + reformatted
            done = [
                e for e in hub.stream_routed_request(eng, "把这些网址存到个人与生活综合备忘里：\n" + reformatted, forced_action="add_memory")
                if e.get("done")
            ][-1]
            self.assertTrue(done["router_result"]["duplicate"])
            self.assertEqual(len(eng.engrams[memo_lid]), 1)

        # Stage-3 receipt prompt strictly matches actual status.
        stored_prompt = _build_store_receipt_prompt(
            "记一下：测试内容",
            {"status": "stored", "result_label": "已成功写入一条新记忆", "lobe_name": "个人书签", "engram_id": 5, "content": "测试内容"},
        )
        self.assertIn("新增写入一条新记忆", stored_prompt)
        self.assertIn("严禁声称已合并/更新进某条旧记忆", stored_prompt)
        updated_prompt = _build_store_receipt_prompt(
            "更正一下",
            {"status": "updated", "result_label": "已就地合并更新", "lobe_name": "个人书签", "engram_id": 2, "content": "新内容"},
        )
        self.assertIn("就地合并更新", updated_prompt)
        dup_prompt = _build_store_receipt_prompt(
            "重复内容",
            {"status": "duplicate", "result_label": "未重复写入", "lobe_name": "个人书签", "engram_id": 2, "existing_content": "原文"},
        )
        self.assertIn("本次未重复写入", dup_prompt)

    def test_memory_existence_query_searches_existing_categories_and_never_auto_stores(self) -> None:
        """
        Exact regression for:
        '这记忆是否已经有了,谷歌账号购买资源：https://gmailbuy.com/...'
        Must stay a read-only `query`, automatically locate and mount the existing category holding
        the memory, and NEVER auto-create a new category or store a duplicate copy!
        """
        existence_query = (
            "这记忆是否已经有了,谷歌账号购买资源：https://gmailbuy.com/\n"
            "- IP 纯净度检测工具：https://ip.net.coffee/claude/\n"
            "- 海妖加密货币相关邮箱：tlztanluzhe@gmail.com\n"
            "- 海妖加密货币平台链接：https://pro.kraken.com/app/home?drawer=chat\n"
            "- Facebook 广告 IP 归属地查询工具：https://www.facebook.com/ads/library/\n"
            "- 指纹信息检测工具：https://who.1ms.do…"
        )
        self.assertTrue(_is_explicit_memory_query(existence_query))

        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            eng.create_lobe("本地模型评测笔记", description="本地模型评测数据")
            memo_lid = eng.create_lobe("个人与生活综合备忘", description="个人生活备忘")["lobe"]["lobe_id"]
            eng.implant_memory("日常随记", lobe_id=memo_lid)
            eng.implant_memory(self._FULL_BOOKMARK_TEXT, lobe_id=memo_lid)
            eng.scripted_answer = "是的，这条记忆已经存在于「个人与生活综合备忘」中。"

            hub = CoreRouterManager()
            # 1) Exact Stage-1 output from the reported transcript: query with target_lobe_ids=[]
            eng.scripted_router_json = {
                "reason": "用户询问某条记忆是否已存在，属于明确查询已有记忆的请求",
                "action": "query",
                "target_lobe_ids": [],
                "missing_category_name": "",
                "query_text": existence_query,
            }
            done = [e for e in hub.stream_routed_request(eng, existence_query) if e.get("done")][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "query")
            self.assertIn(memo_lid, rr["target_lobe_ids"])
            self.assertIn(memo_lid, eng.chat_calls[-1]["query_lobes"])
            self.assertTrue(eng.is_lobe_loaded_in_ram(memo_lid))
            # ZERO new categories created and ZERO duplicate writes!
            self.assertEqual(len(hub.get_global_catalog(eng)), 2)
            self.assertEqual(len(eng.engrams[memo_lid]), 2)

            # 2) Even if Stage-1 AI mistakenly emitted `chat` with `store_memory: true`,
            #    an explicit memory-existence query must NEVER auto-store!
            eng.scripted_router_json = {
                "action": "chat",
                "target_lobe_ids": [memo_lid],
                "store_memory": True,
                "memory_content": self._FULL_BOOKMARK_TEXT,
            }
            done2 = [e for e in hub.stream_routed_request(eng, existence_query) if e.get("done")][-1]
            self.assertIsNone(done2["router_result"]["stored_memory"])
            self.assertEqual(len(hub.get_global_catalog(eng)), 2)
            self.assertEqual(len(eng.engrams[memo_lid]), 2)

    def test_add_memory_retrieves_across_existing_categories_before_creating_new_lobe(self) -> None:
        """
        Before creating a new category or writing any memory, `_store_with_ai` must retrieve across
        plausible existing global categories first:
          - If an exact/truncated duplicate already exists in another category -> skip & do NOT create a new lobe.
          - If a paraphrased/URL-overlapping memory exists in another category -> show it to the Stage-2 AI
            composer so the AI itself can flag `重复`, again creating NO new lobe.
          - Only genuinely new content creates the new category and writes.
        """
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            memo_lid = eng.create_lobe("个人与生活综合备忘", description="个人生活备忘")["lobe"]["lobe_id"]
            eng.implant_memory("日常备忘", lobe_id=memo_lid)
            eng.implant_memory(self._FULL_BOOKMARK_TEXT, lobe_id=memo_lid)  # #2
            hub = CoreRouterManager()

            # A) Exact / UI-truncated duplicate submitted with Stage-1 proposing a NEW category
            truncated_copy = self._FULL_BOOKMARK_TEXT.replace("https://who.1ms.dog/", "https://who.1ms.do…")
            eng.scripted_router_json = {
                "action": "add_memory",
                "target_lobe_ids": [],
                "new_lobe_name": "个人书签与资料收藏",
                "new_lobe_description": "收藏常用网站书签与在线工具。",
            }
            done_a = [e for e in hub.stream_routed_request(eng, "存一下：\n" + truncated_copy) if e.get("done")][-1]
            rr_a = done_a["router_result"]
            self.assertTrue(rr_a["ok"])
            self.assertTrue(rr_a["duplicate"])
            self.assertFalse(rr_a["auto_created_lobe"])
            self.assertEqual(rr_a["lobe_id"], memo_lid)
            self.assertEqual(rr_a["engram_id"], 2)
            # '个人书签与资料收藏' was NEVER created!
            self.assertEqual(len(hub.get_global_catalog(eng)), 1)

            # B) Paraphrased / partial URL overlap -> Stage-2 AI composer sees `[已有分类「个人与生活综合备忘」] #2`
            paraphrased = "记一下几个工具网址：https://gmailbuy.com/ 和 https://ip.net.coffee/claude/"
            eng.scripted_router_json = {
                "action": "add_memory",
                "target_lobe_ids": [],
                "new_lobe_name": "个人书签",
                "new_lobe_description": "收藏网站书签。",
            }
            eng.scripted_compose_output = "重复 「个人与生活综合备忘」 #2"
            done_b = [e for e in hub.stream_routed_request(eng, paraphrased) if e.get("done")][-1]
            rr_b = done_b["router_result"]
            self.assertTrue(rr_b["ok"])
            self.assertTrue(rr_b["duplicate"])
            self.assertFalse(rr_b["auto_created_lobe"])
            self.assertEqual(rr_b["lobe_id"], memo_lid)
            self.assertEqual(rr_b["engram_id"], 2)
            compose_msg = [c["message"] for c in eng.chat_calls if c["message"].startswith(MEMORY_COMPOSE_MARK)][-1]
            self.assertIn("[已有分类「个人与生活综合备忘」] #2", compose_msg)
            self.assertEqual(len(hub.get_global_catalog(eng)), 1)

            # C) Truly new bookmark NOT present in any existing category -> creates '个人书签' and stores!
            eng.scripted_compose_output = None
            brand_new = "存一下这个新工具：https://brand-new-benchmark.example.org/"
            done_c = [e for e in hub.stream_routed_request(eng, brand_new) if e.get("done")][-1]
            rr_c = done_c["router_result"]
            self.assertTrue(rr_c["ok"])
            self.assertFalse(rr_c["duplicate"])
            self.assertTrue(rr_c["auto_created_lobe"])
            self.assertEqual(rr_c["lobe_name"], "个人书签")
            self.assertEqual(len(hub.get_global_catalog(eng)), 2)

    def test_query_promotes_5th_category_with_real_engram_match_and_move_plan_prompt_has_no_false_refusal_bias(self) -> None:
        """
        Reproduces the exact 5-category transcript bug:
          1) When Stage-1 fills all 4 query slots with the other 4 lobes and misses the 5th lobe
             ('个人与生活综合备忘') where the queried bookmark actually lives, query execution
             promotes the evidence-backed 5th lobe to the front of `target_lobe_ids`.
          2) The Stage-2 Move Planner prompt defaults `"confirm_move":true` and explicitly forbids
             refusing '把它拿出来，单独创建一个分类' / '创建新分类，移动过去' as '复制而非移动'.
        """
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            l1 = eng.create_lobe("家庭债务与资金往来", description="家庭债务")["lobe"]["lobe_id"]
            l2 = eng.create_lobe("用户基本信息与个人档案", description="个人档案")["lobe"]["lobe_id"]
            l3 = eng.create_lobe("本地模型评测笔记", description="模型评测")["lobe"]["lobe_id"]
            l4 = eng.create_lobe("V2EX 热门话题精选", description="V2EX 话题")["lobe"]["lobe_id"]
            memo_lid = eng.create_lobe("个人与生活综合备忘", description="个人生活综合备忘")["lobe"]["lobe_id"]
            eng.implant_memory("山东烟台", lobe_id=l2)
            eng.implant_memory("Qwen4-35B 推理加速", lobe_id=l3)
            eng.implant_memory(self._FULL_BOOKMARK_TEXT, lobe_id=memo_lid)

            existence_query = "这记忆是否已经有了," + self._FULL_BOOKMARK_TEXT.replace("https://who.1ms.dog/", "https://who.1ms.do…")
            hub = CoreRouterManager()
            # Stage-1 picked the first 4 lobes, completely missing the 5th lobe (`memo_lid`)!
            eng.scripted_router_json = {
                "action": "query",
                "target_lobe_ids": [l1, l2, l3, l4],
                "query_text": existence_query,
            }
            done = [e for e in hub.stream_routed_request(eng, existence_query) if e.get("done")][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "query")
            self.assertEqual(rr["target_lobe_ids"][0], memo_lid)
            self.assertIn(memo_lid, eng.chat_calls[-1]["query_lobes"])

            # Verify Stage-2 Move Planner prompt explicitly handles '把它拿出来，单独创建一个分类' without refusal bias.
            eng.scripted_router_json = {
                "action": "move_memory",
                "source_lobe_id": memo_lid,
                "target_lobe_ids": [],
                "new_lobe_name": "个人书签",
                "target_engram_id": 1,
            }
            eng.scripted_move_plan_json = {
                "confirm_move": True,
                "reason": "移出并新建个人书签",
                "source_lobe_id": memo_lid,
                "source_engram_ids": [1],
                "dest_lobe_id": "",
                "new_lobe_name": "个人书签",
                "new_lobe_description": "常用网址与工具书签。",
                "cancel_reply": "",
            }
            done_mv = [e for e in hub.stream_routed_request(eng, "把它拿出来,单独创建一个分类") if e.get("done")][-1]
            self.assertTrue(done_mv["router_result"]["ok"])
            # Single-item move must NOT delete the source category even when it had only 1 item.
            self.assertIn(memo_lid, eng.lobes)
            self.assertFalse(done_mv["router_result"]["source_lobe_deleted"])
            move_prompt = next(c["message"] for c in eng.chat_calls if c["message"].startswith(MOVE_PLAN_MARK))
            self.assertIn('"confirm_move":true', move_prompt)
            self.assertIn("把它拿出来，单独创建一个分类", move_prompt)
            self.assertIn("严禁", move_prompt)

    def test_full_category_merge_migrates_all_engrams_deduplicates_and_removes_empty_source_lobe(self) -> None:
        """
        One-shot category merge ('把这两个的记忆合并 neuroqwen-memory neuroqwen_v9'):
          - Stage-1 preserving both categories even when emitted in `target_lobe_ids=[src, dst]`
          - Stage-2 Move Planner running with >=512 thought budget (no 256-token rule-recitation cutoff)
          - Migrating >40 memories (45 items, exceeding the 40-item prompt preview) in chronological order
          - Deduplicating shared entries, deleting the emptied source category, and updating the 3-bit KV catalog
        """
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            # Pre-populate 6 unrelated categories first so the two merged categories sit at positions #7 and #8!
            for idx in range(6):
                other_lid = eng.create_lobe(f"背景分类{idx}", description=f"背景分类描述{idx}")["lobe"]["lobe_id"]
                eng.implant_memory(f"背景记录 {idx}", lobe_id=other_lid)

            src_lid = eng.create_lobe(
                "neuroqwen-memory",
                description="旧版 NeuroQwen 记忆分类",
            )["lobe"]["lobe_id"]
            dst_lid = eng.create_lobe(
                "neuroqwen_v9",
                description="NeuroQwen v9 核心架构与模块记忆",
            )["lobe"]["lobe_id"]

            shared_doc = "【代码结构与对外接口】Python 包 neuroqwen/ 核心模块分工：surgery.py / layers.py / engram_v9.py"
            eng.implant_memory("neuroqwen_v9 既有架构记录 #1", lobe_id=dst_lid, created_at=1700000010.0)
            eng.implant_memory(shared_doc, lobe_id=dst_lid, created_at=1700000020.0)

            # Implant 45 memories in source category (1 duplicate + 44 unique), exceeding the 40-row prompt preview!
            eng.implant_memory(shared_doc, lobe_id=src_lid, created_at=1700000100.0)
            for i in range(2, 46):
                eng.implant_memory(f"neuroqwen-memory 历史笔记条目 #{i}", lobe_id=src_lid, created_at=1700000100.0 + i)

            hub = CoreRouterManager()
            hub.sync_router_catalog(eng)
            rlid = hub.find_router_lobe_id(eng)
            self.assertIsNotNone(rlid)
            self.assertTrue(any("neuroqwen-memory" in r["raw_text"] for r in eng.list_lobe_engrams(rlid)))

            # Stage-1 puts both categories in target_lobe_ids with source_lobe_id="" (or explicit source_lobe_id)
            eng.scripted_router_json = {
                "reason": "用户要求把 neuroqwen-memory 与 neuroqwen_v9 的记忆合并",
                "action": "move_memory",
                "source_lobe_id": "",
                "target_lobe_ids": [src_lid, dst_lid],
                "target_engram_id": None,
            }
            eng.scripted_move_plan_json = {
                "confirm_move": True,
                "reason": "将 neuroqwen-memory 全量合并至 neuroqwen_v9 并清理空原分类",
                "source_lobe_id": src_lid,
                "source_engram_ids": [],
                "move_all_from_source": True,
                "delete_source_lobe": True,
                "dest_lobe_id": dst_lid,
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": "",
            }

            user_req = "把这两个的记忆合并\n\nneuroqwen-memory\n\nneuroqwen_v9"
            done = [
                e for e in hub.stream_routed_request(eng, user_req, thinking_level="low")
                if e.get("done")
            ][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "move_memory")
            self.assertTrue(rr["moved_all_from_source"])
            self.assertTrue(rr["source_lobe_deleted"])
            self.assertEqual(rr["deduplicated_count"], 1)
            self.assertEqual(len(rr["source_engram_ids"]), 45)
            self.assertEqual(rr["source_engram_ids"][:3], [1, 2, 3])

            # Stage-2 Move Planner saw both #7/#8 categories despite 6 earlier categories, and got >=512 thought budget!
            move_call = next(c for c in eng.chat_calls if c["message"].startswith(MOVE_PLAN_MARK))
            self.assertGreaterEqual(int(move_call["thinking_budget"] or 0), 512)
            self.assertIn(f"lobe_id={src_lid}", move_call["message"])
            self.assertIn(f"lobe_id={dst_lid}", move_call["message"])
            self.assertIn("当前共 45 条现存记忆", move_call["message"])

            # Destination now holds 2 original + 44 unique migrated = 46 memories in ascending chronological order!
            self.assertNotIn(src_lid, eng.lobes)
            self.assertEqual(len(eng.engrams[dst_lid]), 46)
            dst_texts = [eng.engrams[dst_lid][eid]["raw_text"] for eid in sorted(eng.engrams[dst_lid].keys())]
            self.assertEqual(dst_texts[2], "neuroqwen-memory 历史笔记条目 #2")
            self.assertEqual(dst_texts[-1], "neuroqwen-memory 历史笔记条目 #45")

            # 3-bit KV Core Router catalog automatically dropped the deleted source category!
            router_texts = [r["raw_text"] for r in eng.list_lobe_engrams(rlid)]
            self.assertFalse(any("neuroqwen-memory" in t for t in router_texts))
            self.assertTrue(any("neuroqwen_v9" in t for t in router_texts))

    def test_halfway_partial_move_followed_by_move_all_recovers_remaining_engrams_cleanly(self) -> None:
        """
        Exact reproduction of the two-turn transcript bug:
          - Turn 1 moved only #1 and #2 out of `neuroqwen-memory`, leaving #3 (`原分类剩余记忆：1 条`)
            behind a >220-char assistant receipt.
          - Turn 2 user says `全部迁移过去`:
              * `_build_history_digest` preserves the `原分类剩余记忆：1 条` tail instead of clipping it off at 140 chars;
              * Stage-2 Move Planner sees `现有编号=[#3]` (never stale `#1, #2`) and `move_all_from_source: true`;
              * Remaining memory `#3` migrates into `neuroqwen_v9` without `engram_not_found`.
        """
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            src_lid = eng.create_lobe("neuroqwen-memory", description="旧记忆分类")["lobe"]["lobe_id"]
            dst_lid = eng.create_lobe("neuroqwen_v9", description="新记忆分类")["lobe"]["lobe_id"]
            long_m1 = (
                "【代码结构与对外接口】\nPython 包 neuroqwen/，核心模块分工：\n"
                "surgery.py：基底（模型加载、层嫁接、提示词、logits processors）\n"
                "layers.py：持久突触注意力层本体\n"
                "engram_v9.py：引擎（分区、索引、ingest、召回、固结、chat，单文件约 73 万字节）\n"
                "salience.py：判断什么值得记以及以何分辨率记\n"
                "memory_hub.py：全局核心路由与并发调度器"
            )
            eng.implant_memory(long_m1, lobe_id=src_lid)  # #1
            eng.implant_memory("第二条：Splash 1.7.7 零反量化注意力加速细节", lobe_id=src_lid)  # #2
            eng.implant_memory("第三条：MCP 异步任务轮询与 60 分钟结果保留机制", lobe_id=src_lid)  # #3

            hub = CoreRouterManager()

            # Turn 1: simulate an older partial move that only listed [1, 2]
            eng.scripted_router_json = {
                "reason": "合并记忆分类",
                "action": "move_memory",
                "source_lobe_id": src_lid,
                "target_lobe_ids": [dst_lid],
                "target_engram_id": None,
            }
            eng.scripted_move_plan_json = {
                "confirm_move": True,
                "reason": "先迁移 #1、#2",
                "source_lobe_id": src_lid,
                "source_engram_ids": [1, 2],
                "move_all_from_source": False,
                "delete_source_lobe": False,
                "dest_lobe_id": dst_lid,
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": "",
            }
            turn1_user = "把这两个的记忆合并\n\nneuroqwen-memory\n\nneuroqwen_v9"
            done1 = [e for e in hub.stream_routed_request(eng, turn1_user) if e.get("done")][-1]
            self.assertTrue(done1["router_result"]["ok"])
            self.assertEqual(done1["router_result"]["remaining_source_memories"], 1)
            self.assertEqual(list(eng.engrams[src_lid].keys()), [3])

            history = [
                {"role": "user", "content": turn1_user},
                {"role": "assistant", "content": done1["answer"]},
            ]
            digest = _build_history_digest(history)
            self.assertIn("原分类剩余记忆：1 条", digest)
            self.assertLess(len(digest), 500)

            # Turn 2: user says "全部迁移过去" with target_engram_id=None and source_engram_ids=[]
            eng.scripted_router_json = {
                "reason": "用户明确要求将 neuroqwen-memory 分类下的记忆全部迁移到 neuroqwen_v9 分类",
                "action": "move_memory",
                "source_lobe_id": src_lid,
                "target_lobe_ids": [dst_lid],
                "target_engram_id": None,
            }
            eng.scripted_move_plan_json = {
                "confirm_move": True,
                "reason": "前文合并尚余 1 条，用户要求全部迁移过去完成分类合并",
                "source_lobe_id": src_lid,
                "source_engram_ids": [],
                "move_all_from_source": True,
                "delete_source_lobe": True,
                "dest_lobe_id": dst_lid,
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": "",
            }
            done2 = [
                e for e in hub.stream_routed_request(eng, "全部迁移过去", history=history)
                if e.get("done")
            ][-1]
            rr2 = done2["router_result"]
            self.assertTrue(rr2["ok"])
            self.assertEqual(rr2["source_engram_ids"], [3])
            self.assertTrue(rr2["moved_all_from_source"])
            self.assertTrue(rr2["source_lobe_deleted"])
            self.assertNotIn(src_lid, eng.lobes)
            self.assertEqual(len(eng.engrams[dst_lid]), 3)
            move_prompt2 = [c["message"] for c in eng.chat_calls if c["message"].startswith(MOVE_PLAN_MARK)][-1]
            self.assertIn("现有编号=[#3]", move_prompt2)
            self.assertIn("原分类剩余记忆：1 条", move_prompt2)

    def test_move_all_keep_empty_lobe_and_merge_already_empty_lobe_transfers_project(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _FakeEngine(Path(td))
            src_lid = eng.create_lobe("旧项目分类", description="旧项目记忆")["lobe"]["lobe_id"]
            eng.lobes[src_lid].project_name = "my_cool_proj"
            dst_lid = eng.create_lobe("新项目汇总", description="新汇总分类")["lobe"]["lobe_id"]
            eng.implant_memory("项目架构约定 A", lobe_id=src_lid)
            eng.implant_memory("项目部署脚本 B", lobe_id=src_lid)

            hub = CoreRouterManager()

            # 1) Move all entries while keeping the empty source category (`delete_source_lobe=False`, `"all"` sentinel)
            eng.scripted_router_json = {
                "action": "move_memory",
                "source_lobe_id": src_lid,
                "target_lobe_ids": [dst_lid],
                "target_engram_id": None,
            }
            eng.scripted_move_plan_json = {
                "confirm_move": True,
                "reason": "全部迁移但保留原空分类",
                "source_lobe_id": src_lid,
                "source_engram_ids": ["all"],
                "move_all_from_source": False,
                "delete_source_lobe": False,
                "dest_lobe_id": dst_lid,
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": "",
            }
            done1 = [e for e in hub.stream_routed_request(eng, "把旧项目分类的记忆全部移到新项目汇总，保留原分类") if e.get("done")][-1]
            rr1 = done1["router_result"]
            self.assertTrue(rr1["ok"])
            self.assertTrue(rr1["moved_all_from_source"])
            self.assertFalse(rr1["source_lobe_deleted"])
            self.assertIn(src_lid, eng.lobes)
            self.assertEqual(len(eng.engrams[src_lid]), 0)
            self.assertEqual(len(eng.engrams[dst_lid]), 2)

            # 2) Merging the now-empty source category removes it and adopts its project binding onto dest_lid
            eng.scripted_move_plan_json = {
                "confirm_move": True,
                "reason": "将已清空的旧项目分类合并移除",
                "source_lobe_id": src_lid,
                "source_engram_ids": [],
                "move_all_from_source": True,
                "delete_source_lobe": True,
                "dest_lobe_id": dst_lid,
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": "",
            }
            done2 = [e for e in hub.stream_routed_request(eng, "把旧项目分类合并到新项目汇总") if e.get("done")][-1]
            rr2 = done2["router_result"]
            self.assertTrue(rr2["ok"])
            self.assertTrue(rr2["source_lobe_deleted"])
            self.assertNotIn(src_lid, eng.lobes)
            self.assertEqual(eng.lobes[dst_lid].project_name, "my_cool_proj")


class LoopScanRouterTests(unittest.TestCase):
    """Tests for the parallel Loop/Scan Pre-Routing mode, batch load/unload, settings & UI."""

    def test_parse_scan_yes_no_handles_zh_en_and_think_tags(self) -> None:
        self.assertTrue(_parse_scan_yes_no("是"))
        self.assertTrue(_parse_scan_yes_no("是的。"))
        self.assertTrue(_parse_scan_yes_no("「是」"))
        self.assertTrue(_parse_scan_yes_no("<think>核对内容后相关</think>\n是"))
        self.assertTrue(_parse_scan_yes_no("Yes"))
        # Negative must take precedence even though '不是' contains '是'
        self.assertFalse(_parse_scan_yes_no("不是"))
        self.assertFalse(_parse_scan_yes_no("不是。"))
        self.assertFalse(_parse_scan_yes_no("<think>没有相关记录</think>\n不是"))
        self.assertFalse(_parse_scan_yes_no("否"))
        self.assertFalse(_parse_scan_yes_no("不包含"))
        self.assertFalse(_parse_scan_yes_no("No"))
        self.assertFalse(_parse_scan_yes_no(""))

    def test_scheduler_persists_loop_scan_settings_and_clamps_batch_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sched = MemoryRequestScheduler(Path(tmp))
            st0 = sched.get_settings()
            self.assertEqual(st0["router_mode"], "kv")
            self.assertEqual(st0["router_scan_thinking_level"], "off")
            self.assertEqual(st0["router_scan_batch_size"], 1)

            st1 = sched.update_settings(
                router_mode="scan",
                router_scan_thinking_level="medium",
                router_scan_batch_size=3,
            )
            self.assertEqual(st1["router_mode"], "scan")
            self.assertEqual(st1["router_scan_thinking_level"], "medium")
            self.assertEqual(st1["router_scan_batch_size"], 3)

            # Out-of-range batch sizes are safely clamped to 1..3
            st_clamp = sched.update_settings(router_scan_batch_size=99)
            self.assertEqual(st_clamp["router_scan_batch_size"], 3)
            st_clamp2 = sched.update_settings(router_scan_batch_size=0)
            self.assertEqual(st_clamp2["router_scan_batch_size"], 1)

            # Restore to 2 and verify persistence across restart
            sched.update_settings(router_mode="scan", router_scan_thinking_level="low", router_scan_batch_size=2)
            sched2 = MemoryRequestScheduler(Path(tmp))
            st2 = sched2.get_settings()
            self.assertEqual(st2["router_mode"], "scan")
            self.assertEqual(st2["router_scan_thinking_level"], "low")
            self.assertEqual(st2["router_scan_batch_size"], 2)

    def test_scan_mode_batch_load_unload_and_live_thinking_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = _FakeEngine(Path(tmp))
            hub = CoreRouterManager()
            lids = []
            for idx, name in enumerate(["工作项目", "本地模型评测", "个人书签", "家庭账目", "旅行清单"]):
                lid = eng.create_lobe(name=name, lobe_type="global", description=f"{name}记录")["lobe"]["lobe_id"]
                eng.implant_memory(f"{name}样例内容 {idx}", lobe_id=lid)
                lids.append(lid)
            # Pre-load lobe 4 to verify stale pre-loaded global lobes are unloaded before batch 1
            eng._ensure_lobe_index_loaded(lids[4])
            eng.load_unload_trace.clear()

            # Script category #2 ('个人书签') and #4 ('旅行清单') to answer '是'; others '不是'
            eng.scripted_scan_verdicts = {
                "个人书签": "是",
                "旅行清单": "是",
            }
            eng.scripted_scan_thought = "检查本分类内容"
            eng.scripted_router_json = {
                "reason": "前置循环探测命中个人书签与旅行清单",
                "action": "query",
                "target_lobe_ids": [],  # Even if Stage-1 leaves empty, scan pending-load list is honored!
                "missing_category_name": "",
                "new_lobe_name": "",
                "new_lobe_description": "",
                "memory_content": "",
                "target_memory_query": "",
                "target_engram_id": None,
                "query_text": "帮我查一下旅行相关书签",
            }

            events = list(
                hub.stream_routed_request(
                    eng,
                    "帮我查一下旅行相关书签",
                    thinking_level="low",
                    routing_mode="scan",
                    scan_thinking_level="medium",
                    scan_batch_size=2,
                )
            )
            done = [e for e in events if e.get("done")][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["routing_mode"], "scan")
            self.assertEqual(rr["action"], "query")
            self.assertEqual(rr["target_lobe_ids"], [lids[2], lids[4]])
            self.assertEqual(rr["target_lobe_names"], ["个人书签", "旅行清单"])

            # Verify live scanning events & thinking stream contain batch progress, verdicts, probe thinking, AND final answer thinking
            scan_evts = [e for e in events if e.get("router_stage") == "scanning"]
            self.assertGreaterEqual(len(scan_evts), 5)
            self.assertTrue(any(e.get("substage") == "loaded_batch" for e in scan_evts))
            self.assertTrue(any(e.get("substage") == "unloading" for e in scan_evts))
            self.assertTrue(any(e.get("substage") == "judged" and e.get("verdict") is True for e in scan_evts))
            full_thinking = done["thinking"]
            self.assertIn("循环遍历探测路由", full_thinking)
            self.assertIn("[批次 1/3]", full_thinking)
            self.assertIn("[批次 2/3]", full_thinking)
            self.assertIn("[批次 3/3]", full_thinking)
            self.assertIn("已卸载上一批旧区块", full_thinking)
            self.assertIn("检查本分类内容(个人书签)", full_thinking)
            self.assertIn("判定：是 ✅", full_thinking)
            self.assertIn("判定：不是 ❌", full_thinking)
            self.assertIn("已基于挂载分类", full_thinking)

            # Verify RAM bound during scanning: at every 'judge' trace point, <= 2 global lobes were loaded
            router_lid = hub.find_router_lobe_id(eng)
            judge_traces = [tr for tr in eng.load_unload_trace if tr[0] == "judge"]
            self.assertEqual(len(judge_traces), 5)
            for _kind, _lid, loaded_snap in judge_traces:
                global_loaded = [x for x in loaded_snap if x != router_lid]
                self.assertLessEqual(len(global_loaded), 2)

            # Verify probe calls used the configured scan_thinking_level ('medium')
            probe_calls = [c for c in eng.chat_calls if c["message"].startswith(SCAN_JUDGE_MARK)]
            self.assertEqual(len(probe_calls), 5)
            self.assertTrue(all(c["thinking_level"] == "medium" for c in probe_calls))

            # Verify Stage-2 final answer call mounted both matched lobes
            final_call = eng.chat_calls[-1]
            self.assertEqual(final_call["query_lobes"], [lids[2], lids[4]])

    def test_scan_mode_preserves_downstream_memory_creation_and_empty_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = _FakeEngine(Path(tmp))
            hub = CoreRouterManager()
            lid_misc = eng.create_lobe(
                name="个人与生活综合备忘", lobe_type="global", description="日常杂项"
            )["lobe"]["lobe_id"]
            eng.implant_memory("今天买了咖啡", lobe_id=lid_misc)

            # 1) Adding a new memory in scan mode still creates a new category unaffected!
            eng.scripted_scan_verdicts = {}  # All categories answer '不是'
            eng.scripted_router_json = {
                "reason": "用户要保存新的技术文章到个人书签，新建分类",
                "action": "add_memory",
                "target_lobe_ids": [],
                "missing_category_name": "",
                "new_lobe_name": "个人书签",
                "new_lobe_description": "收藏技术链接与工具网站。",
                "memory_content": "",
                "target_memory_query": "",
                "target_engram_id": None,
                "query_text": "",
            }
            done_add = [
                e
                for e in hub.stream_routed_request(
                    eng,
                    "存到我的个人书签：https://example.com/mlx-guide",
                    routing_mode="scan",
                    scan_thinking_level="off",
                    scan_batch_size=1,
                )
                if e.get("done")
            ][-1]
            self.assertTrue(done_add["router_result"]["ok"])
            self.assertEqual(done_add["router_result"]["action"], "add_memory")
            self.assertEqual(done_add["router_result"]["lobe_name"], "个人书签")
            self.assertTrue(done_add["router_result"]["auto_created_lobe"])

            # 2) Explicit memory-existence query when all scanned categories return '不是'
            # answers naturally via Stage-2 instead of failing with '指定项目不存在'
            eng.scripted_scan_verdicts = {}
            eng.scripted_router_json = {
                "reason": "用户查询某记忆是否已存在",
                "action": "query",
                "target_lobe_ids": [],
                "missing_category_name": "",
                "new_lobe_name": "",
                "new_lobe_description": "",
                "memory_content": "",
                "target_memory_query": "",
                "target_engram_id": None,
                "query_text": "这记忆是否已经有了，海妖账号",
            }
            done_empty_q = [
                e
                for e in hub.stream_routed_request(
                    eng,
                    "这记忆是否已经有了，海妖账号",
                    routing_mode="scan",
                    scan_thinking_level="off",
                    scan_batch_size=3,
                )
                if e.get("done")
            ][-1]
            self.assertTrue(done_empty_q["router_result"]["ok"])
            self.assertEqual(done_empty_q["router_result"]["action"], "query")
            self.assertEqual(done_empty_q["router_result"]["target_lobe_ids"], [])
            self.assertNotIn("不存在", done_empty_q["answer"])
            self.assertIn("未命中任何记忆分类", done_empty_q["thinking"])

            # 3) Default KV mode remains completely untouched (zero SCAN_JUDGE_MARK calls)
            before_calls = len(eng.chat_calls)
            eng.scripted_router_json = {
                "reason": "直接回答",
                "action": "chat",
                "target_lobe_ids": [],
                "missing_category_name": "",
                "store_memory": False,
                "store_lobe_id": "",
                "new_lobe_name": "",
                "new_lobe_description": "",
                "memory_content": "",
                "target_memory_query": "",
                "target_engram_id": None,
                "query_text": "你好",
            }
            done_kv = [
                e for e in hub.stream_routed_request(eng, "你好", routing_mode="kv") if e.get("done")
            ][-1]
            self.assertEqual(done_kv["router_result"]["routing_mode"], "kv")
            kv_new_calls = eng.chat_calls[before_calls:]
            self.assertFalse(any(c["message"].startswith(SCAN_JUDGE_MARK) for c in kv_new_calls))

    def test_api_settings_status_stream_and_ui_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = _FakeEngine(Path(tmp))
            lid = eng.create_lobe(name="个人书签", lobe_type="global", description="书签与工具链接")["lobe"]["lobe_id"]
            eng.implant_memory("谷歌账号购买资源：https://gmailbuy.com/", lobe_id=lid)
            eng.scripted_scan_verdicts = {"个人书签": "是"}
            eng.scripted_router_json = {
                "reason": "命中个人书签",
                "action": "query",
                "target_lobe_ids": [lid],
                "missing_category_name": "",
                "new_lobe_name": "",
                "new_lobe_description": "",
                "memory_content": "",
                "target_memory_query": "",
                "target_engram_id": None,
                "query_text": "有没有谷歌账号购买链接",
            }
            with mock.patch.object(srv, "SubconsciousEngramEngine", return_value=eng):
                app = srv.create_app(eng.brain, state_root=Path(tmp))
            with TestClient(app) as client:
                # Persist loop/scan mode via /api/settings
                r_set = client.post(
                    "/api/settings",
                    json={
                        "router_mode": "scan",
                        "router_scan_thinking_level": "low",
                        "router_scan_batch_size": 2,
                    },
                )
                self.assertEqual(r_set.status_code, 200)
                self.assertEqual(r_set.json()["router_mode"], "scan")
                self.assertEqual(r_set.json()["router_scan_thinking_level"], "low")
                self.assertEqual(r_set.json()["router_scan_batch_size"], 2)

                # /api/router/status exposes persisted loop/scan settings
                r_st = client.get("/api/router/status")
                self.assertEqual(r_st.status_code, 200)
                st_data = r_st.json()
                self.assertEqual(st_data["router_mode"], "scan")
                self.assertEqual(st_data["router_scan_thinking_level"], "low")
                self.assertEqual(st_data["router_scan_batch_size"], 2)

                # /api/router/chat/stream uses persisted scan mode when omitted and streams scanning events
                r_chat = client.post("/api/router/chat/stream", json={"message": "有没有谷歌账号购买链接"})
                self.assertEqual(r_chat.status_code, 200)
                sse_evts = [
                    json.loads(line[6:])
                    for line in r_chat.text.splitlines()
                    if line.startswith("data: ")
                ]
                self.assertTrue(any(e.get("router_stage") == "scanning" for e in sse_evts))
                done_evt = [e for e in sse_evts if e.get("done")][-1]
                self.assertEqual(done_evt["router_result"]["routing_mode"], "scan")
                self.assertEqual(done_evt["router_result"]["target_lobe_ids"], [lid])

            # Studio HTML exposes the top-right switcher, conditional settings button & modal controls
            html = srv.STUDIO_HTML
            for marker in (
                'id="routerModeKvBtn"',
                'id="routerModeScanBtn"',
                'id="routerScanSettingsBtn"',
                'id="routerScanSettingsModal"',
                'id="scanThinkingLevelSelect"',
                'id="scanBatchSizeSelect"',
                'setRouterMode(\'scan\')',
                'openRouterScanSettingsModal()',
            ):
                self.assertIn(marker, html)

    def test_scan_probe_sees_actual_memories_under_catchall_skips_empty_and_ignores_stale_history(self) -> None:
        """
        Exact regression for user report:
          - Category '家庭债务与资金往来' has 0 memories -> fast-skipped without wasting an LLM call.
          - Category '个人与生活综合备忘' has description '典型内容示例：我爸的腿上有问题' while
            engram #2 stores 6 bookmark URLs (without the literal word '书签').
          - Scan probe MUST ground the Yes/No prompt in the category's ACTUAL memories (not just
            its title/description), enable live prefill listen, and NOT inject misleading prior
            assistant answers that bias the probe to say '不是'.
        """
        with tempfile.TemporaryDirectory() as tmp:
            eng = _FakeEngine(Path(tmp))
            hub = CoreRouterManager()
            lid_empty = eng.create_lobe(
                name="家庭债务与资金往来", lobe_type="global", description="家庭借贷记录"
            )["lobe"]["lobe_id"]
            lid_misc = eng.create_lobe(
                name="个人与生活综合备忘",
                lobe_type="global",
                description="【个人与生活综合备忘】典型内容示例：我爸的腿上有问题",
            )["lobe"]["lobe_id"]
            eng.implant_memory("我爸的腿上有问题，考虑买三九药膏", lobe_id=lid_misc)
            eng.implant_memory(
                "- 谷歌账号购买资源：https://gmailbuy.com/\n"
                "- IP 纯净度检测工具：https://ip.net.coffee/claude/\n"
                "- 海妖加密货币相关邮箱：tlztanluzhe@gmail.com\n"
                "- 海妖加密货币平台链接：https://pro.kraken.com/app/home?drawer=chat",
                lobe_id=lid_misc,
            )

            eng.scripted_scan_verdicts = {"个人与生活综合备忘": "是"}
            eng.scripted_router_json = {
                "reason": "前置循环探测命中个人与生活综合备忘",
                "action": "query",
                "target_lobe_ids": [lid_misc],
                "missing_category_name": "",
                "new_lobe_name": "",
                "new_lobe_description": "",
                "memory_content": "",
                "target_memory_query": "",
                "target_engram_id": None,
                "query_text": "我之前存储了哪些书签",
            }
            misleading_history = [
                {"role": "user", "content": "我之前存储了哪些书签"},
                {"role": "assistant", "content": "您之前存储的书签全部是 10 条 V2EX 热门帖子，没有其他书签。"},
            ]
            events = list(
                hub.stream_routed_request(
                    eng,
                    "我之前存储了哪些书签",
                    history=misleading_history,
                    routing_mode="scan",
                    scan_thinking_level="medium",
                    scan_batch_size=1,
                )
            )
            done = [e for e in events if e.get("done")][-1]
            self.assertEqual(done["router_result"]["target_lobe_ids"], [lid_misc])
            self.assertIn("空分类", done["thinking"])

            probe_calls = [c for c in eng.chat_calls if c["message"].startswith(SCAN_JUDGE_MARK)]
            # Empty category was fast-skipped; only the non-empty catch-all category was probed by LLM.
            self.assertEqual(len(probe_calls), 1)
            self.assertEqual(probe_calls[0]["query_lobes"], [lid_misc])
            prompt_txt = probe_calls[0]["message"]
            # Actual stored bookmark URLs MUST appear in the probe prompt!
            self.assertIn("https://gmailbuy.com/", prompt_txt)
            self.assertIn("https://pro.kraken.com/app/home?drawer=chat", prompt_txt)
            # Misleading prior assistant answer must NOT pollute the per-category probe prompt!
            self.assertNotIn("10 条 V2EX 热门帖子", prompt_txt)
            # Medium probe budget raised to 512 so thinking does not truncate mid-sentence.
            self.assertGreaterEqual(int(probe_calls[0]["thinking_budget"] or 0), 512)
            # Empty lobe never entered matched targets
            self.assertNotIn(lid_empty, done["router_result"]["target_lobe_ids"])


class McpWorkflowAndSplitMonitorTests(unittest.TestCase):
    """Tests for pre-task query / post-task write MCP guidance, log deletion endpoints, and split live monitor UI."""

    def test_mcp_instructions_and_tools_enforce_query_before_and_store_after_workflow(self) -> None:
        from neuroqwen.mcp_hub import TOOL_ACTION_MAP, handle_mcp_jsonrpc

        async def _noop(*_a, **_k):
            return {}

        init_res = asyncio.run(
            handle_mcp_jsonrpc(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                dispatch_tool=_noop,
            )
        )
        instructions = init_res["result"]["instructions"]
        self.assertIn("MANDATORY AI MEMORY WORKFLOW", instructions)
        self.assertIn("BEFORE starting any task", instructions)
        self.assertIn("AFTER completing the task", instructions)
        self.assertIn("AI MEMORY WRITING GUIDELINES", instructions)

        by_name = {t["name"]: t for t in MCP_TOOLS}
        for name in TOOL_ACTION_MAP:
            desc = by_name[name]["description"]
            self.assertIn("AI 任务执行记忆闭环规范", desc, name)
            self.assertIn("执行任务前先查询记忆", desc, name)
            self.assertIn("执行任务后将记忆存储过去", desc, name)
            self.assertIn("AI 写入记忆描述规范", desc, name)

        add_tool = by_name["memory_add"]
        self.assertIn("AI 写入记忆描述撰写规范", add_tool["description"])
        self.assertIn("AI 写入记忆的自然语言描述", add_tool["inputSchema"]["properties"]["request"]["description"])
        self.assertIn("任务执行前必调", by_name["memory_query"]["description"])

    def test_delete_single_and_all_mcp_logs_while_protecting_active_records(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = srv.create_app(None, state_root=Path(td))
            with TestClient(app) as client:
                # Locate scheduler via status/routes: seed completed & active records directly on disk + reload app
                logs_path = Path(td) / "mcp_call_logs.json"
                logs_path.write_text(
                    json.dumps(
                        [
                            {
                                "call_id": "mcp_old1",
                                "seq": 1,
                                "created_at": 1700000001.0,
                                "client_name": "codex",
                                "tool_name": "memory_query",
                                "request_text": "先查询架构约定",
                                "status": "completed",
                                "result": "已有架构规范 A",
                                "project": "neuroqwen_v9",
                            },
                            {
                                "call_id": "mcp_old2",
                                "seq": 2,
                                "created_at": 1700000002.0,
                                "client_name": "claude_code",
                                "tool_name": "memory_add",
                                "request_text": "任务完成后记录模块改动",
                                "status": "completed",
                                "result": "已存入 #2",
                                "project": "neuroqwen_v9",
                            },
                        ],
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

            app2 = srv.create_app(None, state_root=Path(td))
            with TestClient(app2) as client2:
                st = client2.get("/api/mcp/status").json()
                # Newest call (#2) must be first (at the top)
                self.assertEqual([c["call_id"] for c in st["calls"]], ["mcp_old2", "mcp_old1"])
                self.assertEqual(st["calls"][0]["project"], "neuroqwen_v9")

                # Delete single record without model loaded
                del_one = client2.delete("/api/mcp/logs/mcp_old2")
                self.assertEqual(del_one.status_code, 200)
                self.assertEqual(del_one.json()["removed"], 1)

                missing = client2.delete("/api/mcp/logs/mcp_nonexistent")
                self.assertEqual(missing.status_code, 404)

                st_after = client2.get("/api/mcp/status").json()
                self.assertEqual([c["call_id"] for c in st_after["calls"]], ["mcp_old1"])

                # Clear remaining logs
                del_all = client2.delete("/api/mcp/logs")
                self.assertEqual(del_all.status_code, 200)
                self.assertEqual(del_all.json()["removed"], 1)
                self.assertEqual(client2.get("/api/mcp/status").json()["calls"], [])

        # Also verify scheduler protects active in-flight records from single delete
        with tempfile.TemporaryDirectory() as td2:
            sched = MemoryRequestScheduler(Path(td2))
            active_rec = sched.create_record(
                client_name="codex",
                tool_name="memory_query",
                request_text="正在执行的查询",
                project="demo",
            )
            active_rec.status = "running"
            active_rec.started_at = time.time() - 0.2
            self.assertGreater(active_rec.to_dict()["live_exec_ms"], 0.0)
            res_active = sched.delete_log(active_rec.call_id)
            self.assertFalse(res_active["ok"])
            self.assertEqual(res_active["reason"], "active")
            self.assertEqual(sched.clear_logs(), 0)
            self.assertEqual(len(sched.snapshot()["calls"]), 1)

    def test_split_mcp_call_monitor_ui_orders_newest_top_and_streams_live(self) -> None:
        import re
        import shutil
        import subprocess

        html = srv.STUDIO_HTML
        for token in (
            'id="mcpMonitorSplit"',
            'id="mcpCallList"',
            'id="mcpLatestMemoryBar"',
            'id="mcpCallDetail"',
            'id="deleteSelectedMcpLogBtn"',
            'id="clearMcpLogsBtn"',
            "deleteSelectedMcpLog()",
            "clearMcpLogs()",
        ):
            self.assertIn(token, html, token)

        node = shutil.which("node")
        if node is None:
            self.skipTest("node not installed")

        script = re.findall(r"<script>(.*?)</script>", html, re.S)[0]
        harness = r"""
const fs = require('fs');
const vm = require('vm');
const script = fs.readFileSync(process.argv[2], 'utf8');

function makeEl(id) {
  const el = {
    id,
    value: '',
    textContent: '',
    innerHTML: '',
    className: '',
    title: '',
    checked: true,
    disabled: false,
    open: false,
    scrollTop: 0,
    scrollHeight: 100,
    clientHeight: 100,
    style: {},
    attrs: {},
    options: [],
    children: [],
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k] || null; },
    appendChild(child) { this.children.push(child); return child; },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) this.children.splice(idx, 1);
      return child;
    },
    get firstChild() { return this.children[0] || null; },
    get lastChild() { return this.children[this.children.length - 1] || null; },
    add(opt) { this.options.push(opt); },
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

// Allow innerHTML template lookup for detail sub-elements by registering IDs parsed on write
const origMakeEl = makeEl;
function registerHtmlIds(htmlStr) {
  const re = /id="([^"]+)"/g;
  let m;
  while ((m = re.exec(String(htmlStr || '')))) {
    if (!elements.has(m[1])) elements.set(m[1], origMakeEl(m[1]));
  }
}

const sandbox = {
  console: { log() {}, warn() {}, error() {} },
  document: {
    getElementById: getEl,
    createElement: (tag) => makeEl(tag),
    querySelector: () => makeEl('q'),
    querySelectorAll: () => [],
    addEventListener() {},
  },
  window: { addEventListener() {}, location: { origin: 'http://127.0.0.1:8765' } },
  navigator: { clipboard: { writeText: async () => {} } },
  localStorage: { getItem: () => null, setItem() {} },
  sessionStorage: { getItem: () => null, setItem() {} },
  Option: function(text, value) { return { text, value }; },
  setTimeout: () => 0,
  clearTimeout() {},
  fetch: async () => ({ ok: true, json: async () => ({ models: [], lobes: [], synapses: [] }) }),
};
sandbox.window.document = sandbox.document;
sandbox.globalThis = sandbox;

// Hook mcpCallDetail innerHTML setter so detail child IDs are discoverable
const detailWrap = getEl('mcpCallDetail');
let detailHtml = '';
Object.defineProperty(detailWrap, 'innerHTML', {
  get() { return detailHtml; },
  set(v) { detailHtml = String(v || ''); registerHtmlIds(detailHtml); },
});

vm.runInNewContext(script, sandbox);

// Pass unsorted calls: seq 1 (older query) and seq 2 (newest active streaming write)
sandbox.renderMcpCallMonitor([
  {
    call_id: 'mcp_1', seq: 1, client_name: 'codex', tool_name: 'memory_query',
    request_text: '[项目: demo] 任务前查询登录模块架构', status: 'completed',
    action: 'query', target_lobe_ids: ['v9lobe_1'], target_lobe_names: ['demo'],
    thinking: '匹配 demo 分类', result: '登录采用 Redis 会话。',
    created_time_str: '2026-12-09 10:00:00', queue_wait_ms: 5, exec_ms: 420
  },
  {
    call_id: 'mcp_2', seq: 2, client_name: 'claude_code', tool_name: 'memory_add',
    request_text: '[项目: demo] 任务后记录：新增滑动过期刷新', status: 'running',
    action: 'add_memory', target_lobe_ids: ['v9lobe_1'], target_lobe_names: ['demo'],
    thinking: '正在提炼写入内容…', result: '### 正在流式写入记忆\n- Redis TTL 30m',
    created_time_str: '2026-12-09 10:01:00', queue_wait_ms: 2, live_exec_ms: 680
  }
]);

const listEl = getEl('mcpCallList');
if (listEl.children.length !== 2) throw new Error('expected 2 rows');
// Left list MUST place newest (#2) at index 0 (top)
if (listEl.children[0].getAttribute('data-call-id') !== 'mcp_2') {
  throw new Error('newest call must be at top of left list');
}
// Auto-follow selects newest streaming call (#2), disabling delete on active call
if (!getEl('deleteSelectedMcpLogBtn').disabled) {
  throw new Error('active streaming call should disable single-record delete');
}
if (!getEl('mcpLatestMemoryBar').innerHTML.includes('#2')) {
  throw new Error('latest memory bar must highlight newest call #2 at top');
}
if (!getEl('mcpDetResMd').innerHTML.includes('Redis TTL 30m')) {
  throw new Error('right panel must render streaming markdown output');
}

// Selecting older completed call (#1) enables single delete and keeps #2 in top latest bar
sandbox.selectMcpCall('mcp_1');
if (getEl('deleteSelectedMcpLogBtn').disabled) {
  throw new Error('completed call should enable single-record delete');
}
if (!getEl('mcpLatestMemoryBar').innerHTML.includes('mcp_2')) {
  throw new Error('latest memory bar should offer jump back to newest live call #2');
}
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as sf, \
             tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as hf:
            sf.write(script)
            hf.write(harness)
            sp, hp = sf.name, hf.name
        try:
            res = subprocess.run([node, hp, sp], capture_output=True, text=True, timeout=30)
        finally:
            Path(sp).unlink(missing_ok=True)
            Path(hp).unlink(missing_ok=True)
        self.assertEqual(res.returncode, 0, res.stderr[:2000])


if __name__ == "__main__":
    unittest.main(verbosity=2)
