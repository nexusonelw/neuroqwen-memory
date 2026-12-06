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
    CoreRouterManager,
    MemoryRequestScheduler,
    RouteDecision,
    _infer_action_heuristic,
    _looks_like_declarative_fact,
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
        self.chat_calls: List[Dict[str, Any]] = []
        self.scripted_router_json: Optional[Dict[str, Any]] = None
        self.scripted_answer: str = "这是基于已加载记忆生成的详细回答。"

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

    def _get_lobe_intuition_meta(self, lobe_id: str) -> Dict[str, Any]:
        return {"exists": True, "kv_bits": self.lobes[lobe_id].kv_bits, "needs_rebuild": False}

    def distill_global_intuition_stream(self, lobe_id: str, force_rebuild: bool = False):
        self.distill_calls.append(lobe_id)
        yield {"stage": "done"}

    def _ensure_lobe_index_loaded(self, lobe_id: str) -> None:
        self.loaded_in_ram.add(lobe_id)
        self.lobe_last_access[lobe_id] = time.time()

    def is_lobe_loaded_in_ram(self, lobe_id: str) -> bool:
        return lobe_id in self.loaded_in_ram

    def touch_lobes(self, lobe_ids: Sequence[str], now: Optional[float] = None) -> None:
        ts = float(now if now is not None else time.time())
        for lid in lobe_ids:
            self.lobe_last_access[lid] = ts

    def unload_lobe(self, lobe_id: str) -> bool:
        if lobe_id in self.loaded_in_ram:
            self.loaded_in_ram.remove(lobe_id)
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
        self.chat_calls.append({"message": user_message, "query_lobes": list(query_lobes or [])})
        # Stage 1 routing prompt uses the router lobe
        is_router_call = bool(
            query_lobes
            and len(query_lobes) == 1
            and query_lobes[0] in self.lobes
            and self.lobes[query_lobes[0]].lobe_type == "router"
        )
        if is_router_call and self.scripted_router_json is not None:
            yield {"thinking_delta": "分析目录匹配目标记忆分类…"}
            yield {"delta": json.dumps(self.scripted_router_json, ensure_ascii=False)}
            yield {"done": True}
            return
        yield {"thinking_delta": f"已基于挂载分类 {query_lobes} 深度推理…"}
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
            self.assertIn("checking_existing", stages)
            self.assertIn("writing", stages)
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
        self.assertEqual(
            names,
            {"memory_query", "memory_add", "memory_update", "memory_delete", "memory_route"},
        )
        for t in MCP_TOOLS:
            schema = t["inputSchema"]
            self.assertEqual(list(schema["properties"].keys()), ["request"])
            self.assertEqual(schema["required"], ["request"])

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
                self.assertEqual(len(r_list.json()["result"]["tools"]), 5)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
