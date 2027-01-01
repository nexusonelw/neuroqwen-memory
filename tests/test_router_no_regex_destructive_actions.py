"""
A keyword guess may never delete, rewrite or invent a memory category.

The case this pins down: a 720-character development note — a Todo list, a CSS
request, and a paragraph about removing a mount path from the remote-device
lookup — routed as `delete_memory` against a category called
「了当前的设置的挂在」, which of course did not exist, so the turn died with
"记忆分类「了当前的设置的挂在」不存在，无法执行删除操作。"

Three regexes fired on text that was never a command:
  * `_infer_action_heuristic`          matched '移除这个当前记忆'        -> delete_memory
  * `_guess_category_name_from_text`   matched '在了当前的设置的挂在的记忆' -> that category name
  * `_build_routing_excerpt`           cut the message down to head+tail, leaving
                                       '移除这个当前记忆仓库挂载对应的路径' as the last
                                       line the router model read

The regexes still exist — they are the fallback for when the router model
produces no usable JSON — but they can no longer reach an irreversible action or
name a category the model never mentioned.

Run: .venv/bin/python -m unittest tests.test_router_no_regex_destructive_actions -v
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroqwen.memory_hub import (  # noqa: E402
    CoreRouterManager,
    _build_routing_excerpt,
    _guess_category_name_from_text,
    _infer_action_heuristic,
    _safe_heuristic_action,
    _stage_thinking_policy,
)

# The message that produced the bug, verbatim in the parts that matter.
BUG_REPORT_TEXT = """Todo
- [ ] 模拟 t3code ,pi gui 改造
- [ ] 自动提取 session key并运行,模拟 claude2api
- [ ] 自动进行注册流程,较少人工操作流程,修改之前的 electron 自动注册脚本
- [ ] 后面要输入东西，回答，
\t- [ ] 另外就是使用一种 ai 辅助提交，人工主动提交的能力
\t- [ ] 增加无效ip标记接口，一键标记无效ip ，并可以实现导出，到平台进行替换
- [ ] 自动提交外链平台
\t- [ ] 需要进行提取的，配合 ego 自动化浏览器
\t- [ ] https://ffee.me/product-submission/
- [x] 邮箱自动化mcp实现

帮我调整我现在的note 模块的markdown中的笔记code 渲染，现在的渲染默认是黑色背景，无法查看实际的结果，帮我改成灰色背景，淡淡的灰色，颜色不要那么中，但是也要和编辑器实际的背景颜色有一个区分
还有一个问题，就是我的 markdown 编辑现在有两个 code 部分的时候，不知道为什么，第二个code 部分无法进行渲染了，即使 也是完整的将内容放置在了 ``` ``` 中，也不行

另外，帮我调整我的对应会话的远程设备检索问题，我现在有一个挂载路径，这个挂载路径是指每一个会话的设置中的挂载路径，如果当前用户调用远程设备中的文件夹下的内容，这个文件夹下面挂在了当前的设置的挂在的记忆目录路径，
那么我需要在实际的remote_*的远程设备的检索的方法中，移除这个当前记忆仓库挂载对应的路径，否则会造成二次信息检索，如果是正在同步记忆，会造成误差，查询到的就是当前记忆仓库中的目录文件"""

CATALOG: List[Dict[str, Any]] = [
    {
        "lobe_id": "v9lobe_home01",
        "name": "回家准备物品清单",
        "description": "回家前需要准备和携带的物品",
        "index_mode": "hidden_ms",
        "num_engrams": 1,
        "created_at": 1.0,
        "updated_at": 1.0,
    },
    {
        "lobe_id": "v9lobe_macos1",
        "name": "macOS软件安装与隔离解除教程",
        "description": "macOS 下安装软件与解除 quarantine 的步骤",
        "index_mode": "hidden_ms",
        "num_engrams": 1,
        "created_at": 2.0,
        "updated_at": 2.0,
    },
]


def decide(parsed, *, text: str = BUG_REPORT_TEXT, forced_action=None, catalog=None):
    return CoreRouterManager()._finalize_decision(
        text,
        catalog if catalog is not None else CATALOG,
        parsed,
        forced_action=forced_action,
        router_thinking="",
        raw_out="" if parsed is None else "{}",
    )


class TheHeuristicsOnTheOriginalText(unittest.TestCase):
    def test_the_keyword_guess_still_reads_it_as_a_deletion(self) -> None:
        """Left as-is on purpose: it is a fallback, and it is honest about being a guess.
        What changed is that nothing lets this guess reach an actual deletion."""
        self.assertEqual(_infer_action_heuristic(BUG_REPORT_TEXT), "delete_memory")

    def test_the_name_regex_no_longer_slices_a_category_out_of_it(self) -> None:
        """'挂在了当前的设置的挂在的记忆目录路径' is not the user naming a category."""
        self.assertEqual(_guess_category_name_from_text(BUG_REPORT_TEXT), "")

    def test_it_still_reads_a_category_the_user_really_named(self) -> None:
        self.assertEqual(
            _guess_category_name_from_text("帮我新建一个记忆分类叫差旅报销"), "差旅报销"
        )
        self.assertEqual(
            _guess_category_name_from_text("存到我的个人书签记忆中，这个工具很好用"), "个人书签"
        )

    def test_irreversible_guesses_are_downgraded_and_others_pass_through(self) -> None:
        for action in ("delete_memory", "update_memory", "move_memory", "edit_lobe", "delete_lobe", "merge_lobes"):
            self.assertEqual(_safe_heuristic_action(action), "chat")
        for action in ("query", "chat", "add_memory", "create_lobe"):
            self.assertEqual(_safe_heuristic_action(action), action)


class NoRegexDeletion(unittest.TestCase):
    def test_an_unparsable_router_reply_never_deletes(self) -> None:
        dec = decide(None)
        self.assertEqual(dec.action, "chat")
        self.assertEqual(dec.source, "heuristic")
        self.assertEqual(dec.missing_category_name, "")

    def test_the_model_may_still_delete_when_it_names_a_target(self) -> None:
        """The model stays in charge: a named category it cannot find is a real answer."""
        dec = decide(
            {
                "action": "delete_memory",
                "target_lobe_ids": [],
                "missing_category_name": "旧的出差记录",
            }
        )
        self.assertEqual(dec.action, "delete_memory")
        self.assertEqual(dec.missing_category_name, "旧的出差记录")

    def test_the_model_may_delete_from_an_existing_category(self) -> None:
        dec = decide({"action": "delete_memory", "target_lobe_ids": ["v9lobe_macos1"]})
        self.assertEqual(dec.action, "delete_memory")
        self.assertEqual(dec.target_lobe_ids, ["v9lobe_macos1"])

    def test_a_delete_with_no_target_at_all_answers_instead_of_failing(self) -> None:
        dec = decide({"action": "delete_memory", "target_lobe_ids": []})
        self.assertEqual(dec.action, "chat")
        self.assertEqual(dec.missing_category_name, "")
        self.assertIn("未指向任何已有记忆分类", dec.reason)

    def test_the_same_holds_for_update(self) -> None:
        self.assertEqual(decide({"action": "update_memory", "target_lobe_ids": []}).action, "chat")
        self.assertEqual(
            decide({"action": "update_memory", "target_lobe_ids": ["v9lobe_macos1"]}).action,
            "update_memory",
        )

    def test_an_explicit_mcp_delete_call_is_not_a_guess_and_is_not_downgraded(self) -> None:
        """`memory_delete` is an external agent's deliberate API call, not keyword matching."""
        for parsed in (None, {"action": "delete_memory", "target_lobe_ids": []}):
            dec = decide(parsed, forced_action="delete_memory")
            self.assertEqual(dec.action, "delete_memory")


class NoInventedCategoryNames(unittest.TestCase):
    def test_the_sliced_category_name_never_reaches_a_decision(self) -> None:
        for parsed in (
            None,
            {"action": "delete_memory", "target_lobe_ids": []},
            {"action": "update_memory", "target_lobe_ids": []},
            {"action": "query", "target_lobe_ids": []},
            {"action": "chat", "target_lobe_ids": []},
        ):
            dec = decide(parsed)
            self.assertNotEqual(dec.missing_category_name, "了当前的设置的挂在")
            self.assertNotIn("了当前的设置的挂在", dec.new_lobe_name)

    def test_a_query_for_a_category_that_does_not_exist_still_reports_the_model_s_name(self) -> None:
        dec = decide(
            {"action": "query", "target_lobe_ids": [], "missing_category_name": "报销单据"},
            text="查一下我报销单据分类里有什么",
        )
        self.assertEqual(dec.action, "query")
        self.assertEqual(dec.missing_category_name, "报销单据")

    def test_creating_a_category_may_still_fall_back_to_a_lexical_name(self) -> None:
        """Naming something we are about to create is not the same as declaring one missing."""
        dec = decide(
            {"action": "create_lobe"},
            text="帮我创建一个新的记忆分类叫差旅报销，用来存出差相关的票据",
        )
        self.assertEqual(dec.action, "create_lobe")
        self.assertEqual(dec.new_lobe_name, "差旅报销")

    def test_an_add_without_a_model_name_still_gets_a_sensible_one(self) -> None:
        dec = decide(None, text="帮我记一下：公司服务器用的是 postgres 16，部署在 docker 里")
        self.assertEqual(dec.action, "add_memory")
        self.assertTrue(dec.new_lobe_name)
        self.assertNotIn("了当前", dec.new_lobe_name)


class RoutingStagesSeeTheSameInput(unittest.TestCase):
    def test_the_bug_report_is_no_longer_truncated_at_all(self) -> None:
        self.assertEqual(_build_routing_excerpt(BUG_REPORT_TEXT), BUG_REPORT_TEXT.strip())

    def test_the_summary_stage_window_matches_the_per_category_probe(self) -> None:
        """Two stages disagreeing about how much of the message they read is the bug."""
        from neuroqwen.memory_hub import _build_scan_judge_prompt

        defaults = inspect.signature(_build_routing_excerpt).parameters
        self.assertEqual(defaults["head_chars"].default, 600)
        self.assertEqual(defaults["tail_chars"].default, 260)
        probe_src = inspect.getsource(_build_scan_judge_prompt)
        self.assertIn("head_chars=600, tail_chars=260", probe_src)

    def test_genuinely_long_input_is_still_excerpted(self) -> None:
        long_text = "本地模型吞吐实测与分析记录。" * 120
        excerpt = _build_routing_excerpt(long_text)
        self.assertLess(len(excerpt), len(long_text))
        self.assertIn("中间省略", excerpt)


class ThinkingBudget(unittest.TestCase):
    def test_only_an_explicit_off_means_zero_chain_of_thought(self) -> None:
        self.assertEqual(_stage_thinking_policy("off"), ("off", None))
        level, budget = _stage_thinking_policy("low")
        self.assertEqual(level, "low")
        self.assertIsNotNone(budget)
        self.assertGreater(budget, 0)

    def test_the_budget_grows_with_the_level(self) -> None:
        budgets = [_stage_thinking_policy(lvl)[1] for lvl in ("low", "medium", "high")]
        self.assertEqual(budgets, sorted(budgets))
        self.assertEqual(_stage_thinking_policy(None), _stage_thinking_policy("low"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
