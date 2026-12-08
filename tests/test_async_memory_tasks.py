"""
Asynchronous MCP memory-task handshake.

External clients (Codex, Claude Code, Antigravity) each impose their own tool
call timeout, while a routed memory call runs a local model and may first sit in
the FIFO queue behind other clients. These tests pin the contract that makes a
client timeout harmless:

  - `memory_query / add / update / delete / route` accept the request into the
    queue and answer immediately with a `task_id`.
  - `memory_result` waits for that task, returns the instant it finishes, and
    may be polled again, with the same id, as many times as needed.
  - Requests still run in strict arrival order, one at a time by default.
  - A finished result nobody comes back for is dropped after an hour, and the
    retained-task map is capped, so an abandoned client cannot leak memory.
  - Every tool description, the server `instructions`, and the accepted/pending
    replies tell the calling agent to poll instead of resubmitting.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

from fastapi.testclient import TestClient

from neuroqwen import server as srv

try:  # `-m unittest tests.…` from the repo root
    from tests.test_memory_hub_mcp import _FakeEngine
except ImportError:  # `unittest discover -s tests` puts the tests dir on sys.path
    from test_memory_hub_mcp import _FakeEngine
from neuroqwen.mcp_hub import (
    ASYNC_POLL_TOOL,
    MCP_TOOLS,
    TOOL_ACTION_MAP,
    handle_mcp_jsonrpc,
)
from neuroqwen.memory_hub import (
    ASYNC_RESULT_TTL_SECONDS,
    ASYNC_WAIT_DEFAULT_SECONDS,
    ASYNC_WAIT_MAX_SECONDS,
    MAX_ASYNC_TASKS,
    MemoryRequestScheduler,
)


def _noop_locks(lock_keys: Optional[List[str]] = None):
    async def resolve(_rec) -> List[str]:
        return list(lock_keys or [])

    return resolve


class AsyncTaskSchedulerTests(unittest.IsolatedAsyncioTestCase):
    """The scheduler side: accept now, deliver on poll, expire what is abandoned."""

    async def test_submit_returns_task_id_before_work_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched = MemoryRequestScheduler(Path(td))
            release = asyncio.Event()

            async def exec_fn(rec) -> Dict[str, Any]:
                await release.wait()
                rec.action = "add_memory"
                return {"answer": "已写入「支付服务」#7", "action": "add_memory"}

            task = sched.submit_async(
                client_name="codex",
                tool_name="memory_add",
                request_text="记录：回调改为幂等校验",
                resolve_lock_keys=_noop_locks(["v9lobe_pay"]),
                execute_fn=exec_fn,
                project="alpha",
            )
            self.assertTrue(task.task_id.startswith("nqtask_"))
            self.assertFalse(task.is_terminal)
            self.assertEqual(task.project, "alpha")

            # A zero-wait poll must come straight back, still unfinished.
            pending = await sched.await_async_task(task.task_id, 0)
            self.assertTrue(pending["found"])
            self.assertFalse(pending["finished"])
            self.assertEqual(pending["answer"], "")
            self.assertEqual(pending["poll_count"], 1)
            self.assertLess(pending["waited_seconds"], 0.5)

            # Polling with a generous budget returns the moment work completes.
            waiter = asyncio.create_task(sched.await_async_task(task.task_id, 10))
            await asyncio.sleep(0.02)
            release.set()
            done = await waiter
            self.assertTrue(done["finished"])
            self.assertEqual(done["status"], "completed")
            self.assertEqual(done["answer"], "已写入「支付服务」#7")
            self.assertEqual(done["action"], "add_memory")
            self.assertLess(done["waited_seconds"], 10.0)
            self.assertEqual(done["poll_count"], 2)

            # The result stays readable: a timed-out client can come back for it.
            again = await sched.await_async_task(task.task_id, 0)
            self.assertTrue(again["finished"])
            self.assertEqual(again["answer"], "已写入「支付服务」#7")

    async def test_poll_timeout_keeps_task_running_and_result_claimable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched = MemoryRequestScheduler(Path(td))

            async def exec_fn(_rec) -> Dict[str, Any]:
                await asyncio.sleep(0.25)
                return {"answer": "慢任务结果"}

            task = sched.submit_async(
                client_name="claude_code",
                tool_name="memory_query",
                request_text="查询慢任务",
                resolve_lock_keys=_noop_locks(["v9lobe_a"]),
                execute_fn=exec_fn,
            )
            # A short poll gives up on waiting, not on the task.
            short = await sched.await_async_task(task.task_id, 0.05)
            self.assertFalse(short["finished"])
            self.assertIn(short["status"], ("queued", "routing", "waiting_lobe_lock", "running"))
            self.assertFalse(task.is_terminal)

            final = await sched.await_async_task(task.task_id, 10)
            self.assertTrue(final["finished"])
            self.assertEqual(final["answer"], "慢任务结果")
            self.assertEqual(final["poll_count"], 2)

    async def test_async_submissions_keep_strict_fifo_and_report_queue_position(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched = MemoryRequestScheduler(Path(td))
            self.assertEqual(sched.max_concurrency, 1)
            order: List[int] = []
            active = 0
            peak = 0

            def submit(idx: int):
                async def exec_fn(_rec) -> Dict[str, Any]:
                    nonlocal active, peak
                    active += 1
                    peak = max(peak, active)
                    order.append(idx)
                    await asyncio.sleep(0.03)
                    active -= 1
                    return {"answer": f"ok-{idx}"}

                return sched.submit_async(
                    client_name=f"client_{idx}",
                    tool_name="memory_add",
                    request_text=f"req {idx}",
                    resolve_lock_keys=_noop_locks([f"lobe_{idx}"]),
                    execute_fn=exec_fn,
                )

            tasks = [submit(1), submit(2), submit(3)]
            # Third submission is behind two unfinished ones.
            self.assertEqual(sched.async_queue_position(tasks[2]), 2)
            self.assertEqual(sched.async_queue_position(tasks[0]), 0)

            results = [await sched.await_async_task(t.task_id, 10) for t in tasks]
            self.assertEqual(order, [1, 2, 3])
            self.assertEqual(peak, 1)
            self.assertEqual([r["answer"] for r in results], ["ok-1", "ok-2", "ok-3"])

    async def test_failed_task_is_terminal_and_reports_its_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched = MemoryRequestScheduler(Path(td))

            async def exec_fn(_rec) -> Dict[str, Any]:
                raise RuntimeError("目标记忆分类不存在")

            task = sched.submit_async(
                client_name="codex",
                tool_name="memory_delete",
                request_text="删除 #5",
                resolve_lock_keys=_noop_locks(["v9lobe_x"]),
                execute_fn=exec_fn,
            )
            state = await sched.await_async_task(task.task_id, 10)
            self.assertTrue(state["finished"])
            self.assertEqual(state["status"], "failed")
            self.assertIn("目标记忆分类不存在", state["error"])
            self.assertTrue(state["is_error"])
            # The scheduler's own call log records the failure too.
            self.assertTrue(
                any(c["call_id"] == task.call_id and c["status"] == "failed" for c in sched.snapshot()["calls"])
            )

    async def test_unknown_or_expired_task_id_is_reported_not_raised(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched = MemoryRequestScheduler(Path(td))
            state = await sched.await_async_task("nqtask_doesnotexist", 5)
            self.assertFalse(state["ok"])
            self.assertFalse(state["found"])
            self.assertEqual(state["status"], "unknown")
            # Must not sit on the wait budget for an id that cannot arrive.
            self.assertEqual(state["waited_seconds"], 0.0)

    async def test_finished_results_expire_after_the_ttl_and_running_ones_never_do(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched = MemoryRequestScheduler(Path(td))
            release = asyncio.Event()

            async def quick(_rec) -> Dict[str, Any]:
                return {"answer": "fast"}

            async def slow(_rec) -> Dict[str, Any]:
                await release.wait()
                return {"answer": "slow"}

            done_task = sched.submit_async(
                client_name="codex",
                tool_name="memory_query",
                request_text="fast",
                resolve_lock_keys=_noop_locks(["lobe_1"]),
                execute_fn=quick,
            )
            await sched.await_async_task(done_task.task_id, 10)
            live_task = sched.submit_async(
                client_name="codex",
                tool_name="memory_query",
                request_text="slow",
                resolve_lock_keys=_noop_locks(["lobe_2"]),
                execute_fn=slow,
            )
            await asyncio.sleep(0)

            # Just inside the TTL: the unclaimed result is still there.
            self.assertEqual(sched.purge_expired_async_tasks(now=time.time() + ASYNC_RESULT_TTL_SECONDS - 5), 0)
            self.assertIsNotNone(sched.get_async_task(done_task.task_id))

            # Past it: the finished result is dropped, the running task is kept.
            self.assertEqual(sched.purge_expired_async_tasks(now=time.time() + ASYNC_RESULT_TTL_SECONDS + 1), 1)
            self.assertIsNone(sched.get_async_task(done_task.task_id))
            self.assertIsNotNone(sched.get_async_task(live_task.task_id))

            gone = await sched.await_async_task(done_task.task_id, 0)
            self.assertFalse(gone["found"])

            release.set()
            final = await sched.await_async_task(live_task.task_id, 10)
            self.assertEqual(final["answer"], "slow")

    async def test_retained_task_map_is_capped_and_clearable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched = MemoryRequestScheduler(Path(td))

            async def quick(_rec) -> Dict[str, Any]:
                return {"answer": "ok"}

            ids: List[str] = []
            for i in range(6):
                task = sched.submit_async(
                    client_name="codex",
                    tool_name="memory_add",
                    request_text=f"r{i}",
                    resolve_lock_keys=_noop_locks([f"lobe_{i}"]),
                    execute_fn=quick,
                )
                ids.append(task.task_id)
                await sched.await_async_task(task.task_id, 10)

            snap = sched.async_tasks_snapshot()
            self.assertEqual(snap["finished_count"], 6)
            self.assertEqual(snap["pending_count"], 0)
            self.assertEqual(snap["unclaimed_count"], 0)
            self.assertEqual(snap["result_ttl_seconds"], int(ASYNC_RESULT_TTL_SECONDS))
            self.assertEqual(snap["max_retained_tasks"], MAX_ASYNC_TASKS)

            # The size cap is a second line of defence under the TTL.
            for i in range(MAX_ASYNC_TASKS + 4):
                sched.submit_async(
                    client_name="codex",
                    tool_name="memory_add",
                    request_text=f"bulk{i}",
                    resolve_lock_keys=_noop_locks([f"bulk_{i}"]),
                    execute_fn=quick,
                )
            while any(not t.is_terminal for t in list(sched._async_tasks.values())):
                await asyncio.sleep(0.01)
            sched.purge_expired_async_tasks()
            self.assertLessEqual(len(sched._async_tasks), MAX_ASYNC_TASKS)

            self.assertGreater(sched.clear_finished_async_tasks(), 0)
            self.assertEqual(sched.async_tasks_snapshot()["finished_count"], 0)

    async def test_shutdown_cancels_pending_tasks_and_wakes_pollers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched = MemoryRequestScheduler(Path(td))
            never = asyncio.Event()

            async def exec_fn(_rec) -> Dict[str, Any]:
                await never.wait()
                return {"answer": "unreachable"}

            task = sched.submit_async(
                client_name="codex",
                tool_name="memory_add",
                request_text="hangs",
                resolve_lock_keys=_noop_locks(["lobe_1"]),
                execute_fn=exec_fn,
            )
            poller = asyncio.create_task(sched.await_async_task(task.task_id, 30))
            await asyncio.sleep(0.02)

            self.assertEqual(await sched.cancel_pending_async_tasks(), 1)
            state = await poller
            self.assertTrue(state["finished"])
            self.assertEqual(state["status"], "failed")
            self.assertIn("关闭", state["error"])
            # Nothing is left pending for a second shutdown pass to find.
            self.assertEqual(await sched.cancel_pending_async_tasks(), 0)

    async def test_wait_seconds_is_clamped_to_the_supported_window(self) -> None:
        norm = MemoryRequestScheduler.normalize_wait_seconds
        self.assertEqual(norm(None), ASYNC_WAIT_DEFAULT_SECONDS)
        self.assertEqual(norm(""), ASYNC_WAIT_DEFAULT_SECONDS)
        self.assertEqual(norm("not-a-number"), ASYNC_WAIT_DEFAULT_SECONDS)
        self.assertEqual(norm(float("nan")), ASYNC_WAIT_DEFAULT_SECONDS)
        self.assertEqual(norm(-5), 0.0)
        self.assertEqual(norm(10**9), ASYNC_WAIT_MAX_SECONDS)
        self.assertEqual(norm("45"), 45.0)


class AsyncTaskMcpProtocolTests(unittest.TestCase):
    """The protocol side: tool surface and the replies a calling agent reads."""

    def test_memory_result_tool_is_exposed_with_task_id_and_wait_seconds(self) -> None:
        by_name = {t["name"]: t for t in MCP_TOOLS}
        self.assertIn(ASYNC_POLL_TOOL, by_name)
        schema = by_name[ASYNC_POLL_TOOL]["inputSchema"]
        self.assertEqual(schema["required"], ["task_id"])
        self.assertEqual(sorted(schema["properties"].keys()), ["task_id", "wait_seconds"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["wait_seconds"]["maximum"], int(ASYNC_WAIT_MAX_SECONDS))
        desc = by_name[ASYNC_POLL_TOOL]["description"]
        self.assertIn("task_id", desc)
        self.assertIn("仍在执行", desc)
        self.assertIn("重复调用", desc)

    def test_every_memory_tool_description_carries_the_async_poll_rules(self) -> None:
        by_name = {t["name"]: t for t in MCP_TOOLS}
        for name in TOOL_ACTION_MAP:
            desc = by_name[name]["description"]
            self.assertIn("异步任务调用规则", desc, name)
            self.assertIn(ASYNC_POLL_TOOL, desc, name)
            self.assertIn("task_id", desc, name)
            # The anti-timeout and anti-duplicate-write rules are the point.
            self.assertIn("超时不会丢失结果", desc, name)
            self.assertIn("严禁因为超时或等待而重复提交", desc, name)

    def test_initialize_instructions_spell_out_the_async_protocol(self) -> None:
        async def dispatch_tool(*_a, **_k):  # pragma: no cover - not reached
            return {}

        res = asyncio.run(
            handle_mcp_jsonrpc(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                dispatch_tool=dispatch_tool,
            )
        )
        instructions = res["result"]["instructions"]
        self.assertIn("ASYNCHRONOUS PROTOCOL", instructions)
        self.assertIn(ASYNC_POLL_TOOL, instructions)
        self.assertIn("NEVER resubmit", instructions)

    def test_memory_tool_call_returns_task_id_and_the_next_step(self) -> None:
        async def dispatch_tool(tool, text, client, project=None):
            return {
                "task_id": "nqtask_abc123",
                "call_id": "mcp_0001",
                "accepted": True,
                "finished": False,
                "status": "queued",
                "queue_position": 2,
                "pending_count": 3,
                "in_flight_count": 1,
                "result_ttl_seconds": int(ASYNC_RESULT_TTL_SECONDS),
            }

        res = asyncio.run(
            handle_mcp_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {"name": "memory_add", "arguments": {"request": "记录 x", "project": "alpha"}},
                },
                dispatch_tool=dispatch_tool,
            )
        )["result"]
        self.assertFalse(res["isError"])
        text = res["content"][0]["text"]
        self.assertIn("nqtask_abc123", text)
        self.assertIn(ASYNC_POLL_TOOL, text)
        self.assertIn("前方还有 2 个任务", text)
        self.assertIn("请勿重新提交", text)
        sc = res["structuredContent"]
        self.assertTrue(sc["accepted"])
        self.assertFalse(sc["finished"])
        self.assertEqual(sc["poll_tool"], ASYNC_POLL_TOOL)
        self.assertEqual(sc["poll_arguments"]["task_id"], "nqtask_abc123")
        self.assertEqual(sc["poll_arguments"]["wait_seconds"], int(ASYNC_WAIT_DEFAULT_SECONDS))
        self.assertEqual(sc["project"], "alpha")
        self.assertTrue(sc["do_not_resubmit"])

    def test_memory_result_pending_then_completed_then_expired(self) -> None:
        seen: List[Any] = []
        states = {
            "pending": {
                "ok": True,
                "found": True,
                "finished": False,
                "task_id": "nqtask_abc123",
                "status": "running",
                "queue_position": 0,
                "elapsed_ms": 4200.0,
                "waited_seconds": 25.0,
                "wait_seconds": 25.0,
                "poll_count": 1,
            },
            "done": {
                "ok": True,
                "found": True,
                "finished": True,
                "task_id": "nqtask_abc123",
                "status": "completed",
                "answer": "已写入「支付服务」#7",
                "elapsed_ms": 9100.0,
                "is_error": False,
                "payload": {"answer": "已写入「支付服务」#7", "unconfirmed_memories": [{"memory_id": 7}]},
                "action": "add_memory",
                "target_lobe_names": ["支付服务"],
                "poll_count": 2,
            },
            "gone": {"ok": False, "found": False, "task_id": "nqtask_abc123", "status": "unknown"},
        }
        key = {"v": "pending"}

        async def dispatch_task(task_id, wait_seconds, client):
            seen.append((task_id, wait_seconds, client))
            return states[key["v"]]

        def call(arguments: Dict[str, Any]):
            return asyncio.run(
                handle_mcp_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 9,
                        "method": "tools/call",
                        "params": {"name": ASYNC_POLL_TOOL, "arguments": arguments},
                    },
                    dispatch_tool=lambda *a, **k: None,
                    dispatch_task=dispatch_task,
                    client_name="codex",
                )
            )["result"]

        pend = call({"task_id": "nqtask_abc123", "wait_seconds": 25})
        self.assertEqual(seen[-1], ("nqtask_abc123", 25, "codex"))
        self.assertFalse(pend["isError"])
        self.assertIn("仍在执行", pend["content"][0]["text"])
        self.assertIn("nqtask_abc123", pend["content"][0]["text"])
        self.assertTrue(pend["structuredContent"]["poll_again"])

        key["v"] = "done"
        done = call({"task_id": "nqtask_abc123"})
        self.assertIsNone(seen[-1][1])  # no wait_seconds -> server default applies
        self.assertFalse(done["isError"])
        self.assertIn("已写入「支付服务」#7", done["content"][0]["text"])
        self.assertIn("任务已完成", done["content"][0]["text"])
        sc = done["structuredContent"]
        self.assertTrue(sc["finished"])
        self.assertFalse(sc["poll_again"])
        self.assertEqual(sc["action"], "add_memory")
        self.assertEqual(sc["target_lobe_names"], ["支付服务"])
        self.assertEqual(sc["unconfirmed_memories"], [{"memory_id": 7}])

        # A task that completed but whose memory operation reported a problem is
        # still delivered, flagged as an error rather than as "still running".
        states["done_err"] = dict(
            states["done"],
            answer="记忆分类「支付服务」不存在",
            is_error=True,
            payload={"answer": "记忆分类「支付服务」不存在", "is_error": True},
        )
        key["v"] = "done_err"
        bad = call({"task_id": "nqtask_abc123"})
        self.assertTrue(bad["isError"])
        self.assertTrue(bad["structuredContent"]["finished"])
        self.assertFalse(bad["structuredContent"]["poll_again"])
        self.assertIn("记忆分类「支付服务」不存在", bad["content"][0]["text"])

        key["v"] = "gone"
        gone = call({"task_id": "nqtask_abc123"})
        self.assertTrue(gone["isError"])
        self.assertIn("任务不存在或结果已过期", gone["content"][0]["text"])
        self.assertFalse(gone["structuredContent"]["found"])

        missing = call({})
        self.assertTrue(missing["isError"])
        self.assertIn("task_id", missing["content"][0]["text"])

    def test_memory_result_without_a_task_dispatcher_is_unavailable(self) -> None:
        res = asyncio.run(
            handle_mcp_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": ASYNC_POLL_TOOL, "arguments": {"task_id": "nqtask_x"}},
                },
                dispatch_tool=lambda *a, **k: None,
            )
        )
        self.assertEqual(res["error"]["code"], -32601)

    def test_synchronous_tool_replies_still_pass_through_unchanged(self) -> None:
        """No-model and argument errors answer directly, with no task id to poll."""

        async def dispatch_tool(tool, text, client, project=None):
            return {"answer": "NeuroQwen 尚未加载本地底座模型。", "is_error": True, "action": "query"}

        res = asyncio.run(
            handle_mcp_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "memory_query", "arguments": {"request": "查一下"}},
                },
                dispatch_tool=dispatch_tool,
            )
        )["result"]
        self.assertTrue(res["isError"])
        self.assertIn("尚未加载本地底座模型", res["content"][0]["text"])
        self.assertIsNone(res["structuredContent"]["call_id"])


class AsyncTaskHttpEndpointTests(unittest.TestCase):
    """The HTTP surface, including with no weights loaded."""

    def test_task_endpoints_and_poll_tool_answer_without_a_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = srv.create_app(None, state_root=Path(td))
            with TestClient(app) as client:
                tasks = client.get("/api/mcp/tasks")
                self.assertEqual(tasks.status_code, 200)
                body = tasks.json()
                self.assertTrue(body["ok"])
                self.assertEqual(body["poll_tool"], ASYNC_POLL_TOOL)
                self.assertEqual(body["pending_count"], 0)
                self.assertEqual(body["result_ttl_seconds"], int(ASYNC_RESULT_TTL_SECONDS))

                status = client.get("/api/mcp/status").json()
                self.assertIn("async_tasks", status)
                self.assertEqual(status["async_tasks"]["total_retained"], 0)

                # Polling an id this server never issued is reported, not raised.
                poll = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": ASYNC_POLL_TOOL, "arguments": {"task_id": "nqtask_zzz", "wait_seconds": 0}},
                    },
                ).json()["result"]
                self.assertTrue(poll["isError"])
                self.assertIn("任务不存在或结果已过期", poll["content"][0]["text"])
                self.assertFalse(poll["structuredContent"]["found"])

                # With no weights, a memory call still answers directly (nothing to queue).
                add = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "memory_add", "arguments": {"request": "记录 x"}},
                    },
                ).json()["result"]
                self.assertTrue(add["isError"])
                self.assertIn("尚未加载本地底座模型", add["content"][0]["text"])

                cleared = client.delete("/api/mcp/tasks")
                self.assertEqual(cleared.status_code, 200)
                self.assertTrue(cleared.json()["ok"])

    def test_end_to_end_query_returns_task_id_then_memory_result_delivers(self) -> None:
        """Full `/mcp` round trip over a loaded (fake) engine: accept, then claim."""
        with tempfile.TemporaryDirectory() as tmp:
            eng = _FakeEngine(Path(tmp))
            lid = eng.create_lobe(name="个人书签", lobe_type="global", description="书签与工具链接")["lobe"]["lobe_id"]
            eng.implant_memory("谷歌账号购买资源：https://gmailbuy.com/", lobe_id=lid)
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
                accepted = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_query",
                            "arguments": {"request": "有没有谷歌账号购买链接"},
                        },
                    },
                ).json()["result"]
                self.assertFalse(accepted["isError"])
                sc = accepted["structuredContent"]
                task_id = sc["task_id"]
                self.assertTrue(task_id.startswith("nqtask_"))
                self.assertTrue(sc["accepted"])
                self.assertFalse(sc["finished"])
                self.assertIn(task_id, accepted["content"][0]["text"])
                self.assertIn("memory_result", accepted["content"][0]["text"])

                # The queue keeps this task even though the submitting call already returned.
                listed = client.get("/api/mcp/tasks").json()
                self.assertIn(task_id, {t["task_id"] for t in listed["tasks"]})

                claimed = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": ASYNC_POLL_TOOL,
                            "arguments": {"task_id": task_id, "wait_seconds": 30},
                        },
                    },
                ).json()["result"]
                claimed_sc = claimed["structuredContent"]
                self.assertTrue(claimed_sc["finished"], claimed["content"][0]["text"])
                self.assertEqual(claimed_sc["status"], "completed")
                self.assertEqual(claimed_sc["task_id"], task_id)
                self.assertEqual(claimed_sc["action"], "query")
                self.assertEqual(claimed_sc["target_lobe_ids"], [lid])
                self.assertTrue(claimed_sc["answer"])
                self.assertIn("任务已完成", claimed["content"][0]["text"])

                # Re-claiming the same id is allowed: a timed-out client retries.
                again = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": ASYNC_POLL_TOOL, "arguments": {"task_id": task_id, "wait_seconds": 0}},
                    },
                ).json()["result"]
                self.assertEqual(again["structuredContent"]["answer"], claimed_sc["answer"])
                self.assertEqual(again["structuredContent"]["poll_count"], 2)

                # The call log records it under the same call_id as the task.
                calls = client.get("/api/mcp/status").json()["calls"]
                self.assertIn(claimed_sc["call_id"], {c["call_id"] for c in calls})

    def test_studio_mcp_view_shows_async_task_state(self) -> None:
        html = srv.STUDIO_HTML
        self.assertIn('id="mcpAsyncStateTag"', html)
        self.assertIn("clearMcpTasks()", html)
        self.assertIn("memory_result(task_id, wait_seconds?)", html)


if __name__ == "__main__":
    unittest.main()
