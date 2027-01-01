"""
External MCP (Model Context Protocol) JSON-RPC 2.0 Server & Client Auto-Injector
for NeuroQwen v9 Core Router Memory Hub.

Exposes single-parameter natural-language memory tools for Codex, Claude Code,
and Antigravity (反重力):
  - `memory_query(request)`  : auto-route -> load 1..N global lobes -> answer (or report missing category)
  - `memory_add(request)`    : write timestamped memory chunk (auto-creating global hidden_ms lobe + ~200-char desc if missing)
  - `memory_update(request)` : locate exact lobe_id & engram -> update with fresh timestamp
  - `memory_delete(request)` : locate exact lobe_id & engram -> delete precisely
  - `memory_route(request)`  : general natural-language entry (auto-detect query/add/update/delete/create_lobe)
  - optional `project` on all five: scope the call to that project's own, uniquely named project memory
    category (auto-created on first write)
  - `memory_verify_list(category_id?, page_size?, cursor?)` : cursor-paged unconfirmed memories (AI Agent pass)
  - `memory_verify_update(category_id, memory_id, decision, content?, evidence?)` : confirm or skip one memory

Also manages safe, idempotent one-click client config injection & removal for:
  - Codex       (`~/.codex/config.toml`)
  - Claude Code (`~/.claude.json`)
  - Antigravity (`~/.gemini/config/mcp_config.json`)
"""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .memory_hub import (
    ASYNC_RESULT_TTL_SECONDS,
    ASYNC_WAIT_DEFAULT_SECONDS,
    ASYNC_WAIT_MAX_SECONDS,
)
from .payloads import atomic_write_json
from .platform_compat import atomic_replace
from .ui_i18n import L
from .verification import DEFAULT_VERIFY_PAGE_SIZE, MAX_VERIFY_PAGE_SIZE, UNCONFIRMED_TAG

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SERVER_NAME = "neuroqwen_memory"
MCP_SERVER_KEY_JSON = "neuroqwen-memory"
MCP_SERVER_KEY_TOML = "neuroqwen_memory"

TOOL_ACTION_MAP: Dict[str, Optional[str]] = {
    "memory_query": "query",
    "memory_add": "add_memory",
    "memory_update": "update_memory",
    "memory_delete": "delete_memory",
    "memory_route": None,
}

VERIFY_TOOL_NAMES = ("memory_verify_list", "memory_verify_update")

#: The five natural-language memory tools above are asynchronous: they accept the
#: request into the FIFO queue and answer with a task id, which the client reads
#: back through this tool. That way an external client's tool-call timeout can
#: never lose a result, and never leaves a half-written memory behind.
ASYNC_POLL_TOOL = "memory_result"
TASK_TOOL_NAMES = (ASYNC_POLL_TOOL,)

_WAIT_DEFAULT = int(ASYNC_WAIT_DEFAULT_SECONDS)
_WAIT_MAX = int(ASYNC_WAIT_MAX_SECONDS)
_TTL_MINUTES = int(ASYNC_RESULT_TTL_SECONDS // 60)

_PROJECT_PROP: Dict[str, Any] = {
    "type": "string",
    "description": (
        "可选：本条记忆所属的具体项目名称（项目记忆）。项目名称全局唯一、不重复，每个项目对应一个独立的本地项目记忆分类。"
        "当前任务属于某个具体项目时必须传入（建议使用代码仓库名或项目正式名称，并在所有调用中保持完全一致）："
        "写入时若该项目尚无专属分类会自动单独创建；查询/修改/删除只会在该项目分类内进行，绝不跨项目。"
        "与具体项目无关的通用记忆（个人偏好、通用知识等）不要传。"
    ),
}

_ASYNC_GUIDE = (
    "\n【异步任务调用规则 · 必须遵守】本工具为异步提交：调用后会立刻返回一个任务编号 `task_id`（不会返回最终结果）。"
    f"\n1. 拿到 `task_id` 后，必须调用 `{ASYNC_POLL_TOOL}` 获取结果，参数为 "
    f'`{{"task_id": "<上一步返回的 task_id>", "wait_seconds": {_WAIT_DEFAULT}}}`；'
    f"\n2. `{ASYNC_POLL_TOOL}` 会在本地小模型执行结束的瞬间立即返回最终结果；若在 `wait_seconds`（最大 {_WAIT_MAX} 秒）内仍未完成，"
    "会返回「仍在执行」与当前排队状态，此时请带着同一个 `task_id` 继续调用，直到返回最终结果为止；"
    "\n3. 工具调用超时不会丢失结果：本地队列会继续执行，结果在完成后仍会保留，"
    f"因此超时后只需用同一个 `task_id` 重新调用 `{ASYNC_POLL_TOOL}` 即可取回；"
    f"\n4. 严禁因为超时或等待而重复提交同一条记忆请求（会造成重复写入或重复执行），只允许重复调用 `{ASYNC_POLL_TOOL}`；"
    f"\n5. 结果仅保留 {_TTL_MINUTES} 分钟，请在拿到 `task_id` 后尽快取回，不要搁置到下一个话题再取。"
)

_WORKFLOW_GUIDE = (
    "\n【AI 任务执行记忆闭环规范 · 必须遵守（先查后存）】"
    "\n1. 执行任务前先查询记忆：AI 在开始分析需求、阅读/修改代码、排查故障、设计方案或回答问题之前，"
    "必须优先调用 `memory_query`（或 `memory_route`）查询当前项目或相关主题下是否已存在需要的记忆内容"
    "（包括架构设计约束、核心模块实现细节、接口契约、历史踩坑经验与用户开发偏好），避免重复探索或违背既有约定；"
    "\n2. 执行任务后将记忆存储过去：AI 在完成任务、修复 Bug、落地功能/重构、理清关键调用链路、达成技术决策或获知用户长期偏好之后，"
    "必须主动调用 `memory_add`（若属于对既有记忆的变更或修正则调用 `memory_update` / `memory_route`）把沉淀出的关键记忆存储到记忆库；"
    "\n3. AI 写入记忆描述规范：写入的记忆描述必须自包含、准确且高信噪比，建议写明「所属项目或分类上下文 + 涉及的模块/组件/关键文件路径 + "
    "核心实现机制、架构规则、Bug 根因与修复结论或用户偏好」，确保后续跨会话检索时无需依赖当前对话上下文即可直接理解与复用；"
    "切勿将无意义的冗长终端报错堆栈、一次性临时调试输出或未经核实的猜测写入记忆。"
)

_COMMON_GUIDE = (
    _WORKFLOW_GUIDE
    + "\n【项目记忆】若记忆属于某个具体项目，请同时传入 `project`（项目名，唯一不重复），"
    "该项目的记忆会单独存放在自己的项目记忆分类中，不与其他项目或通用记忆混用。"
    "\n【补全自动合并】若本次内容讲的是某条已有记忆的同一件事，只是补充了细节、缩小了范围或更正了旧说法，"
    "系统会在同一分类内自动定位该条记忆并就地合并更新（结果中 `memory_action=\"updated\"`，并给出更新前后的正文），"
    "不会新增一条相互矛盾的副本；讲的是不同的人/物/项目时才会新增。"
    f"\n【未确认标识】若开启了记忆校验，AI 自动写入或更新的记忆会带「{UNCONFIRMED_TAG}」标识；"
    "返回结果中出现该标识（或「记忆校验提示」列表）时，表示对应内容尚未经过校验，使用前请自行核实，不要当作已确认事实。"
) + _ASYNC_GUIDE

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "memory_query",
        "description": (
            "【任务执行前必调 · 先查记忆】查询 NeuroQwen 全局核心记忆库。"
            "AI 在执行任何编码、调试、重构、架构分析或问答任务之前，必须先调用本工具查询是否已存在需要的项目背景、架构规范、模块实现、历史修复经验或用户偏好。"
            "只需传入一句自然语言描述（例如：「帮我查询 xxx 项目的某模块是如何实现的」）。"
            "核心路由记忆（3-bit KV）会自动根据描述匹配一个或多个全局项目记忆分类，按需自动加载后进行深度检索并回答；"
            "若目标记忆分类不存在，会明确返回「记忆分类 xxx 不存在」。\n"
            "支持的不同调用能力与典型用法：\n"
            "1. 按要求获取类似或相关记忆：传入具体需求、场景、问题特征或主题要求，无需提前知道分类名，由核心路由自动匹配一个或多个相关记忆分类并召回类似的历史记忆与经验（例如：「根据以下要求帮我获取类似的相关记忆：高并发限流与缓存失效处理方案」）；\n"
            "2. 获取指定记忆分类下的特定相关内容：在描述中明确指明目标记忆分类名称以及筛选/聚焦要求，定向检索该分类下与 xxx 相关的记忆内容（例如：「获取「支付服务」记忆分类下面与回调幂等相关的记忆内容，并按要点列出关键规则」）；\n"
            "3. 跨多个记忆分类联合检索：当问题同时涉及多个项目或主题时，核心路由会自动匹配并加载多个相关记忆分类进行综合检索与关联回答（例如：「对比订单服务和支付服务记忆分类中与状态流转相关的内容」）；\n"
            "4. 附带输出或筛选要求：可在自然语言描述中直接说明时间范围、关键词偏好、摘要或原始细节等要求，以按需返回对应的记忆内容。"
        ) + _COMMON_GUIDE,
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": (
                        "自然语言查询描述（AI 执行任务前先查询所需记忆），建议指明目标项目或主题名称及想查询的具体问题。"
                        "可按不同需求组织传入内容：如传入特定要求以获取类似的相关记忆、指定「某记忆分类」并附加要求获取该分类下与 xxx 相关的记忆内容，或同时描述多个相关主题以触发跨分类联合检索。"
                    ),
                },
                "project": _PROJECT_PROP,
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_add",
        "description": (
            "【任务执行后必调 · AI 写入记忆】向 NeuroQwen 全局核心记忆库新增一条带时间戳的独立记忆分块。"
            "AI 在执行完开发、重构、Bug 修复、方案设计任务，或总结出关键模块规律、架构约束与用户偏好后，必须主动调用本工具将沉淀出的记忆内容存储过去。"
            "只需传入一句清晰完整的自然语言记忆描述（例如：「在 xxx 项目中记录：登录态改用 Redis 滑动过期（TTL 30m），会话校验统一收敛在 auth/session.py」）。"
            "若目标记忆分类已存在则直接写入；若目标记忆分类尚不存在，会自动创建新的全隐藏层全局记忆分类及约 200 字简介描述，同步到核心路由后再写入。\n"
            "支持的不同调用能力与典型用法：\n"
            "1. 指定记忆分类精准写入：明确指明目标记忆分类或项目名称及待保存内容（例如：「存入「个人书签」记忆分类：…」或「在 xxx 项目中记录：…」），系统会先加载目标分类并通过意识召回检索相似记忆，再把完整原文交给 AI 整理成记忆正文后写入（已有相同记忆则不重复写入），最后由 AI 汇报存储位置与内容；\n"
            "2. 自动归类或自动建类写入：直接传入事实陈述、技术结论、偏好或笔记内容而无需提前创建分类，核心路由会自动匹配最契合的已有分类写入；若无匹配分类，则自动创建新的全局记忆分类与简介后再写入；\n"
            "3. AI 写入记忆描述撰写规范（如何写出高质量可复用记忆）：\n"
            "   - 写明归属与定位：包含项目/分类名称（项目记忆请同时传 `project` 参数）以及涉及的核心模块、函数或文件路径；\n"
            "   - 写明关键事实与机制：清晰陈述最终落地的实现方案、架构不变量、接口约定、Bug 根因与修复手段、构建验证命令或用户明确要求的工作流偏好，保证单条记忆自包含、跨会话直接可读可用；\n"
            "   - 杜绝低价值噪音：只写入经核实的有效结论与持久事实，不要写入大段临时报错日志、未验证的猜测或一次性对话寒暄。"
        ) + _COMMON_GUIDE,
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": (
                        "AI 写入记忆的自然语言描述（任务执行完成后沉淀存储）。"
                        "请以自包含、高信噪比的完整陈述写明：所属项目或分类上下文、关键模块/文件路径，以及需要持久化的核心实现结论、架构约束、问题根因与修复方案或用户偏好。"
                        "支持明确指定写入某个已有或新建的记忆分类，也支持直接传入完整事实/笔记内容交由核心路由自动归类或建类保存。"
                    ),
                },
                "project": _PROJECT_PROP,
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_update",
        "description": (
            "【既有记忆演进与修正】修改/更新 NeuroQwen 全局记忆库中指定分类下的某条已有记忆，并自动刷新更新时间戳。"
            "当 AI 在执行任务过程中发现既有实现、配置策略、架构规则或用户偏好发生变更（与任务前查询到的旧记忆不一致）时，应在任务完成后调用本工具同步更新对应记忆。"
            "只需传入一句自然语言描述（例如：「把 xxx 项目中关于缓存失效策略的记忆更新为：改为 15 分钟 TTL」或指定记忆编号 #3）。\n"
            "支持的不同调用能力与典型用法：\n"
            "1. 按「分类 + 记忆编号 #ID」精准更新：明确指明目标记忆分类、记忆编号（如 `#3`）及更新后的完整内容，直接定位并刷新该条记忆；\n"
            "2. 按「分类 + 关键词/相关要求」定位更新：无需提前记住编号，传入目标记忆分类名称、待修改记忆的关键词或相关主题描述以及新内容，系统会严格在目标分类内检索定位对应记忆后完成更新，不会误改其他分类记忆。"
        ) + _COMMON_GUIDE,
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": (
                        "自然语言更新描述，指明目标项目/分类、待更新记忆的关键词或 #ID，以及更新后的内容。"
                        "支持通过「分类 + #ID」精准定位，或通过「分类 + xxx 相关关键词/特征描述」定位后更新。"
                    ),
                },
                "project": _PROJECT_PROP,
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_delete",
        "description": (
            "从 NeuroQwen 全局记忆库中精准删除指定分类下的某条记忆分块。"
            "只需传入一句自然语言描述（例如：「删除 xxx 项目中关于旧版接口的记忆 #5」）。\n"
            "支持的不同调用能力与典型用法：\n"
            "1. 按「分类 + 记忆编号 #ID」精准删除：明确指明目标记忆分类名称及记忆编号（如 `#5`），精准移除对应条目；\n"
            "2. 按「分类 + 关键词/主题特征」定位删除：指明目标记忆分类以及待删除记忆的关键词或相关内容描述，系统仅在目标分类内定位匹配条目后执行删除，不会跨分类误删。"
        ) + _COMMON_GUIDE,
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": (
                        "自然语言删除描述，指明目标项目/分类名称以及待删除记忆的关键词或 #ID。"
                        "支持通过「分类 + #ID」直接定位，或通过「分类 + xxx 相关关键词/内容描述」在目标分类内匹配删除。"
                    ),
                },
                "project": _PROJECT_PROP,
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_route",
        "description": (
            "NeuroQwen 核心记忆路由统一入口（支持查询、新增、修改、删除记忆，以及由 AI 决策执行的记忆路由创建、编辑重命名/改简介、合并路由直接迁移 KV Cache 并删旧路由、删除整个路由）。"
            "可用于贯穿 AI「执行任务前先查询相关记忆、执行任务后将关键结论与经验沉淀写入记忆」的完整闭环："
            "只需传入一个自然语言描述参数，核心路由会自动判断意图并按需加载目标记忆分类后执行。\n"
            "支持的不同调用能力与典型用法：\n"
            "1. 按要求获取类似的相关记忆（任务前检索）：传入需求、场景或主题条件，自动匹配一个或多个记忆分类召回类似或相关的历史记忆；\n"
            "2. 定向获取指定记忆分类下与 xxx 相关的记忆内容：在请求中指明目标记忆分类及具体要求，精准检索该分类下的相关内容；\n"
            "3. 新增、更新、删除记忆与跨分类移动单条记忆（任务后写入与演进）：用自然语言清晰描述模块上下文与事实结论以写入、修改、删除或移动记忆（如：「在 xxx 项目中记录：…」），由核心路由自动分派执行；\n"
            "4. 记忆路由管理（全由 AI 决策核对后执行）：支持创建新路由、编辑路由（重命名或修改/补充/重写简介，如：「把路由 A 重命名为 B 并更新简介为…」）、合并记忆路由（将源路由全部数据与 KV Cache 零遗漏直接迁移到目标路由 KV Cache 上并删除旧路由及其 KV Cache，如：「把路由 A 合并到路由 B」）、以及删除整个记忆路由（如：「删除废弃路由 X」）；\n"
            "5. 结合记忆的综合问答与顺手归档：提出开放式问题时自动检索相关分类辅助回答，若请求中包含值得长期记住的事实或偏好也会自动去重归档。"
        ) + _COMMON_GUIDE,
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": (
                        "自然语言记忆操作请求（查询 / 新增 / 修改 / 删除记忆 / 创建、编辑、合并、删除记忆路由）。"
                        "可传入条件以获取类似的相关记忆、指定某个记忆分类获取其下与 xxx 相关的记忆内容，或直接描述新增/更新/删除/新建路由/重命名或改简介/合并路由/删除路由/结合记忆问答等任意记忆诉求。"
                    ),
                },
                "project": _PROJECT_PROP,
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
    {
        "name": ASYNC_POLL_TOOL,
        "description": (
            "【异步结果获取 · 与上面 5 个记忆工具配套使用】按任务编号 `task_id` 获取 memory_query / memory_add / "
            "memory_update / memory_delete / memory_route 的最终执行结果。\n"
            "调用规则：\n"
            f"1. `task_id` 必须原样使用记忆工具返回的任务编号；`wait_seconds` 为本次最长等待秒数（默认 {_WAIT_DEFAULT}，最大 {_WAIT_MAX}，传 0 表示只看一眼当前状态立即返回）；\n"
            "2. 任务在本地队列中按提交顺序串行执行；本工具会在任务完成的瞬间立即返回最终结果，无需额外轮询间隔；\n"
            "3. 若返回「仍在执行」（`finished=false`），请带着同一个 `task_id` 原样再次调用本工具，可反复调用直到 `finished=true`；\n"
            "4. 若本次工具调用本身超时，结果不会丢失：本地队列会继续执行并保留结果，"
            f"重新用同一个 `task_id` 调用本工具即可取回；\n"
            "5. 绝不要因为等待或超时而重新提交原始记忆请求（会造成重复写入），只重复调用本工具；\n"
            f"6. 结果在任务完成后保留 {_TTL_MINUTES} 分钟，超时未取回会被清除，此时会返回「任务不存在或已过期」，才需要重新提交原始请求。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "必填：记忆工具返回的任务编号（形如 nqtask_xxxxxxxx），原样传入。",
                },
                "wait_seconds": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": _WAIT_MAX,
                    "description": (
                        f"可选：本次最长等待秒数，默认 {_WAIT_DEFAULT}，最大 {_WAIT_MAX}。"
                        "任务完成会立即返回，不会等满；传 0 表示立即返回当前状态。"
                        "建议略小于本客户端自身的工具调用超时时间，以便超时前拿到一次明确状态。"
                    ),
                },
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_verify_list",
        "description": (
            "【记忆校验 · AI Agent 校验第 1 步】分页获取当前「未确认」的记忆原始文本（需用户已在 NeuroQwen 系统设置中开启记忆校验）。"
            "开启记忆校验后，本地小模型自动写入或更新的记忆都会被标记为未确认，等待 AI Agent 二次校验。\n"
            "用法：\n"
            "1. 不传 `category_id`：获取所有记忆分类中的未确认记忆；传入 `category_id`（分类 ID 或项目名称）：只获取该分类/项目下的未确认记忆；\n"
            f"2. 默认每页 {DEFAULT_VERIFY_PAGE_SIZE} 条（`page_size` 最大 {MAX_VERIFY_PAGE_SIZE}），返回每条记忆的 `category_id`、`memory_id`、`raw_text` 原始文本与时间戳；\n"
            "3. 递增翻页：第一页不传 `cursor`；处理完本页每一条（逐条调用 memory_verify_update）后，若 `has_more` 为 true，"
            "把返回的 `next_cursor` 作为 `cursor` 再次调用获取下一页，直到 `has_more` 为 false。"
            "已确认或已跳过的记忆会立即离开未确认列表，因此请始终使用 `next_cursor` 翻页，不要自行计算页码。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "category_id": {
                    "type": "string",
                    "description": "可选：只校验该记忆分类（分类 ID 或项目名称）下的未确认记忆；不传则获取所有分类的未确认记忆。",
                },
                "page_size": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_VERIFY_PAGE_SIZE,
                    "description": f"可选：每页条数，默认 {DEFAULT_VERIFY_PAGE_SIZE}。",
                },
                "cursor": {
                    "type": "string",
                    "description": "可选：翻页游标。第一页不传；之后传入上一页返回的 `next_cursor`。",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_verify_update",
        "description": (
            "【记忆校验 · AI Agent 校验第 2 步】提交单条未确认记忆的校验结果，与 memory_verify_list 配合使用。"
            "按记忆所属分类 ID（项目记忆即其项目分类 ID）+ 记忆 ID 精准定位，直接更新该记忆的校验状态：\n"
            "1. `decision: \"confirm\"`：有确认依据（代码、文档、提交记录、本次任务中亲自核实的事实），设为已确认并移除未确认标识；"
            "若原文有误但能确定正确内容，同时在 `content` 中传入修正后的完整正文，系统直接覆盖原文并设为已确认；\n"
            "2. `decision: \"skip\"`：没有确认依据（无法核实、依据矛盾、属于主观或个人信息）时直接跳过，"
            "该记忆转入 NeuroQwen 工作台的「人工校验」列表，由用户做二次校验。绝不要在缺乏依据时猜测确认。\n"
            "`category_id` 与 `memory_id` 必须原样使用 memory_verify_list 返回的值，每条记忆只提交一次。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "category_id": {
                    "type": "string",
                    "description": "必填：记忆所属分类 ID（原样使用 memory_verify_list 返回的 `category_id`）。",
                },
                "memory_id": {
                    "type": "integer",
                    "description": "必填：记忆 ID（原样使用 memory_verify_list 返回的 `memory_id`）。",
                },
                "decision": {
                    "type": "string",
                    "enum": ["confirm", "skip"],
                    "description": "必填：confirm = 有依据，设为已确认；skip = 无确认依据，跳过并转人工校验。",
                },
                "content": {
                    "type": "string",
                    "description": "可选，仅 confirm 时使用：修正后的完整记忆正文（不要带未确认标识）；原文正确时不要传。",
                },
                "evidence": {
                    "type": "string",
                    "description": "建议填写：一句话说明确认或跳过的依据（例如核对的文件路径、提交记录或文档出处）。",
                },
            },
            "required": ["category_id", "memory_id", "decision"],
            "additionalProperties": False,
        },
    },
]


# --------------------------------------------------------------------------- #
# Async handshake prompts (what the calling agent is told to do next)
# --------------------------------------------------------------------------- #

_STAGE_LABELS: Dict[str, str] = {
    "queued": "排队中",
    "routing": "核心路由判定中",
    "waiting_lobe_lock": "等待目标记忆分类的写入锁",
    "running": "本地小模型执行中",
    "completed": "已完成",
    "failed": "执行失败",
}


def _stage_label(status: str) -> str:
    return _STAGE_LABELS.get(str(status or ""), str(status or "未知"))


def _poll_hint(task_id: str, wait_seconds: int = _WAIT_DEFAULT) -> str:
    return (
        f'调用 `{ASYNC_POLL_TOOL}`，参数 '
        f'`{{"task_id": "{task_id}", "wait_seconds": {int(wait_seconds)}}}`'
    )


def build_accepted_text(state: Dict[str, Any]) -> str:
    """The reply to a memory tool call: accepted into the queue, here is the id."""
    task_id = str(state.get("task_id") or "")
    pos = int(state.get("queue_position") or 0)
    stage = _stage_label(state.get("status") or "queued")
    queue_line = (
        f"当前状态：{stage}（队列中前方还有 {pos} 个任务）"
        if pos > 0
        else f"当前状态：{stage}（队列中前方无等待任务）"
    )
    return (
        f"📬 请求已受理（异步任务）。task_id = {task_id}\n"
        f"{queue_line}\n"
        f"➡️ 下一步（必须执行）：{_poll_hint(task_id)}\n"
        "• 任务完成的瞬间该工具会立即返回最终结果；未完成则最多等待 wait_seconds 秒后返回当前状态，"
        "此时请带着同一个 task_id 继续调用，直到拿到最终结果。\n"
        f"• 工具调用超时不会丢失结果：本地队列会继续执行，结果保留 {_TTL_MINUTES} 分钟。\n"
        f"• 请勿重新提交本条请求（会造成重复写入或重复执行），只重复调用 {ASYNC_POLL_TOOL}。"
    )


def build_task_pending_text(state: Dict[str, Any]) -> str:
    """The reply to a poll that timed out: still running, come back with the same id."""
    task_id = str(state.get("task_id") or "")
    pos = int(state.get("queue_position") or 0)
    waited = state.get("waited_seconds")
    elapsed = state.get("elapsed_ms")
    lines = [f"⏳ 任务仍在执行中（task_id = {task_id}）。"]
    stage = _stage_label(state.get("status") or "")
    lines.append(f"当前状态：{stage}" + (f"（队列中前方还有 {pos} 个任务）" if pos > 0 else ""))
    if isinstance(elapsed, (int, float)):
        line = f"已耗时 {float(elapsed) / 1000.0:.1f} 秒"
        if isinstance(waited, (int, float)):
            line += f"，本次等待 {float(waited):.1f} 秒"
        lines.append(line)
    lines.append(f"➡️ 下一步（必须执行）：{_poll_hint(task_id)}")
    lines.append(
        f"• 请勿重新提交原始记忆请求，只重复调用 {ASYNC_POLL_TOOL}；结果在完成后保留 {_TTL_MINUTES} 分钟。"
    )
    return "\n".join(lines)


def build_task_result_text(state: Dict[str, Any]) -> str:
    """The reply to a poll that found a finished task: the real answer."""
    task_id = str(state.get("task_id") or "")
    if state.get("status") == "failed":
        return (
            f"❌ 任务执行失败（task_id = {task_id}）：{state.get('error') or '未知错误'}\n"
            "该任务已结束，不会自动重试；如需重试请重新提交原始记忆请求。"
        )
    answer = str(state.get("answer") or "").strip()
    elapsed = state.get("elapsed_ms")
    # The task ran to completion either way; `is_error` means the memory
    # operation itself reported a problem (e.g. the category does not exist).
    head = f"{'⚠️' if state.get('is_error') else '✅'} 任务已完成（task_id = {task_id}"
    if isinstance(elapsed, (int, float)):
        head += f"，耗时 {float(elapsed) / 1000.0:.1f} 秒"
    head += "）"
    return f"{head}\n\n{answer}" if answer else f"{head}\n（本次执行没有返回文本结果。）"


def build_task_unknown_text(state: Dict[str, Any]) -> str:
    """The reply to a poll for an id that is gone (expired, or server restarted)."""
    task_id = str(state.get("task_id") or "")
    return (
        f"⚠️ 任务不存在或结果已过期（task_id = {task_id or '空'}）。\n"
        f"可能原因：任务编号传错、完成后超过 {_TTL_MINUTES} 分钟未取回已被清除，"
        "或 NeuroQwen 服务在此期间重启过。\n"
        "请重新提交原始记忆请求，拿到新的 task_id 后及时取回结果。"
    )


def _jsonrpc_ok(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_err(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


async def handle_mcp_jsonrpc(
    body: Dict[str, Any],
    *,
    dispatch_tool: Callable[..., Awaitable[Dict[str, Any]]],
    client_name: str = "mcp",
    dispatch_verify: Optional[Callable[[str, Dict[str, Any], str], Awaitable[Dict[str, Any]]]] = None,
    dispatch_task: Optional[Callable[[str, Any, str], Awaitable[Dict[str, Any]]]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Handle one MCP JSON-RPC 2.0 message.
    Returns `None` for JSON-RPC notifications (no `id`), otherwise a JSON-RPC response dict.
    """
    if not isinstance(body, dict):
        return _jsonrpc_err(None, -32600, "Invalid Request: expected JSON object")

    req_id = body.get("id")
    method = str(body.get("method") or "").strip()
    params = body.get("params") if isinstance(body.get("params"), dict) else {}

    # Notifications have no `id` and expect HTTP 202 / no response body.
    if method.startswith("notifications/"):
        return None

    if method == "initialize":
        req_ver = str(params.get("protocolVersion") or MCP_PROTOCOL_VERSION)
        return _jsonrpc_ok(
            req_id,
            {
                "protocolVersion": req_ver,
                "capabilities": {
                    "tools": {"listChanged": False},
                },
                "serverInfo": {
                    "name": MCP_SERVER_NAME,
                    "version": "9.0.0",
                },
                "instructions": (
                    "NeuroQwen v9 Global Core Router Memory Center. "
                    "MANDATORY AI MEMORY WORKFLOW (Query Before Task -> Store After Task): "
                    "(1) BEFORE starting any task (coding, debugging, refactoring, architectural design, or answering "
                    "domain/project questions), ALWAYS query memory FIRST via `memory_query` (or `memory_route`, passing "
                    "`project` when working inside a specific codebase/project) to check whether relevant historical "
                    "memories, architecture constraints, module implementation details, prior bug fixes, or user "
                    "preferences already exist. "
                    "(2) AFTER completing the task (landing changes, fixing a bug, making a technical/architectural "
                    "decision, mapping a core call chain, or learning a durable user preference), ALWAYS store the "
                    "distilled findings back into memory via `memory_add` (or `memory_update` if an existing stored "
                    "rule/implementation changed). "
                    "(3) AI MEMORY WRITING GUIDELINES: write self-contained, high-signal factual descriptions specifying "
                    "the project/category context, relevant module or file paths, and the verified mechanism, architectural "
                    "invariant, root-cause fix, or user preference so future sessions can reuse it directly without "
                    "conversational context; do NOT store noisy raw terminal logs, transient trial-and-error output, or "
                    "unverified guesses. "
                    "Use memory_query / memory_add / memory_update / memory_delete / memory_route "
                    "with a single natural-language `request` parameter mentioning the target project/category. "
                    "Supports flexible natural-language calling patterns such as passing criteria/requirements to "
                    "retrieve similar or related memories across matched categories, passing requirements to fetch "
                    "specific xxx-related memory content under a named memory category, cross-category joint queries, "
                    "auto-categorized or explicit-category writes, category-scoped updates/deletes by #ID or keywords, "
                    "and AI-decided memory route management via `memory_route` (editing a route's name/description, "
                    "merging routes with zero-omission direct KV-cache migration and source KV deletion, or deleting a route). "
                    "Project memory: when the memory belongs to a specific project, also pass `project` (a unique project "
                    "name, kept identical across calls); that project's memories live in their own category, created on first write. "
                    f"Memory verification: memories marked {UNCONFIRMED_TAG} were written by the local AI and are not yet verified. "
                    "When the user asks for AI Agent memory verification, use memory_verify_list (cursor-paged, 5 per page) "
                    "together with memory_verify_update (confirm with evidence, otherwise skip to manual review). "
                    "ASYNCHRONOUS PROTOCOL (mandatory): memory_query / memory_add / memory_update / memory_delete / "
                    "memory_route do NOT return the result. They queue the request and return a `task_id` immediately. "
                    f"Always follow up with {ASYNC_POLL_TOOL} using that exact task_id and an optional `wait_seconds` "
                    f"(default {_WAIT_DEFAULT}, max {_WAIT_MAX}); it returns the moment the local model finishes, and "
                    "otherwise reports that the task is still running — then call it again with the SAME task_id, as "
                    "many times as needed. Requests run one at a time in strict arrival order across all clients, so "
                    "queueing is normal. A tool-call timeout never loses a result: the queue keeps running and the "
                    f"finished result is held for {_TTL_MINUTES} minutes. NEVER resubmit the original memory request "
                    f"because a call timed out — that duplicates writes; only repeat {ASYNC_POLL_TOOL}."
                ),
            },
        )

    if method == "ping":
        return _jsonrpc_ok(req_id, {})

    if method == "tools/list":
        return _jsonrpc_ok(req_id, {"tools": MCP_TOOLS})

    if method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        arguments = params.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}
        if tool_name in TASK_TOOL_NAMES:
            if dispatch_task is None:
                return _jsonrpc_err(req_id, -32601, f"Tool not available: {tool_name}")
            task_id = str(arguments.get("task_id") or arguments.get("id") or "").strip()
            if not task_id:
                return _jsonrpc_ok(
                    req_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "参数错误：请提供记忆工具返回的 `task_id`（形如 nqtask_xxxxxxxx）。"
                                    "若尚未提交任务，请先调用 memory_query / memory_add / memory_update / "
                                    "memory_delete / memory_route 获取 task_id。"
                                ),
                            }
                        ],
                        "isError": True,
                    },
                )
            wait_raw = arguments.get("wait_seconds")
            if wait_raw is None:
                wait_raw = arguments.get("timeout_seconds")
            if wait_raw is None:
                wait_raw = arguments.get("wait")
            try:
                state = await dispatch_task(task_id, wait_raw, client_name)
            except Exception as exc:
                return _jsonrpc_ok(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"NeuroQwen 读取异步任务结果失败：{exc}"}],
                        "isError": True,
                    },
                )
            if not isinstance(state, dict):
                state = {"found": False, "task_id": task_id}
            found = bool(state.get("found"))
            finished = bool(state.get("finished"))
            if not found:
                text_out = build_task_unknown_text(state)
                is_err = True
            elif finished:
                text_out = build_task_result_text(state)
                is_err = bool(state.get("is_error"))
            else:
                text_out = build_task_pending_text(state)
                is_err = False
            structured = {
                "task_id": state.get("task_id") or task_id,
                "call_id": state.get("call_id") or "",
                "found": found,
                "finished": finished,
                "status": state.get("status") or "",
                "queue_position": state.get("queue_position"),
                "pending_count": state.get("pending_count"),
                "poll_count": state.get("poll_count"),
                "wait_seconds": state.get("wait_seconds"),
                "waited_seconds": state.get("waited_seconds"),
                "elapsed_ms": state.get("elapsed_ms"),
                "result_ttl_seconds": state.get("result_ttl_seconds"),
                "action": state.get("action") or "",
                "target_lobe_ids": state.get("target_lobe_ids") or [],
                "target_lobe_names": state.get("target_lobe_names") or [],
                "project": state.get("project") or "",
                "answer": state.get("answer") or "",
                "error": state.get("error") or "",
                "unconfirmed_memories": (state.get("payload") or {}).get("unconfirmed_memories") or [],
                "verify_status": (state.get("payload") or {}).get("verify_status") or "",
                "poll_tool": ASYNC_POLL_TOOL,
                "poll_again": found and not finished,
                "next_step": (
                    ""
                    if finished
                    else f"再次调用 {ASYNC_POLL_TOOL}（task_id={state.get('task_id') or task_id}）"
                ),
                "ok": found and not is_err,
            }
            return _jsonrpc_ok(
                req_id,
                {"content": [{"type": "text", "text": text_out}], "isError": is_err, "structuredContent": structured},
            )

        if tool_name in VERIFY_TOOL_NAMES:
            if dispatch_verify is None:
                return _jsonrpc_err(req_id, -32601, f"Tool not available: {tool_name}")
            try:
                res = await dispatch_verify(tool_name, arguments, client_name)
            except Exception as exc:
                return _jsonrpc_ok(
                    req_id,
                    {"content": [{"type": "text", "text": f"NeuroQwen 记忆校验执行失败：{exc}"}], "isError": True},
                )
            is_err = not bool(res.get("ok", False))
            text_out = str(res.get("text") or json.dumps(res, ensure_ascii=False))
            structured = {k: v for k, v in res.items() if k != "text"}
            return _jsonrpc_ok(
                req_id,
                {"content": [{"type": "text", "text": text_out}], "isError": is_err, "structuredContent": structured},
            )
        if tool_name not in TOOL_ACTION_MAP:
            return _jsonrpc_err(req_id, -32602, f"Unknown tool: {tool_name}")

        # Accept `request` (canonical single parameter), or forgivingly fall back to single string arg.
        req_text = str(
            arguments.get("request")
            or arguments.get("query")
            or arguments.get("instruction")
            or arguments.get("prompt")
            or ""
        ).strip()
        if not req_text:
            return _jsonrpc_ok(
                req_id,
                {
                    "content": [{"type": "text", "text": "参数错误：请提供非空的 `request` 自然语言描述。"}],
                    "isError": True,
                },
            )

        project = str(arguments.get("project") or arguments.get("project_name") or "").strip()
        try:
            if project:
                res = await dispatch_tool(tool_name, req_text, client_name, project=project)
            else:
                res = await dispatch_tool(tool_name, req_text, client_name)
            # Asynchronous handshake: the call was accepted into the FIFO queue and
            # answered with a task id. The client reads the outcome back through
            # `memory_result`, so a tool-call timeout here cannot lose the result.
            if res.get("task_id") and not res.get("finished"):
                return _jsonrpc_ok(
                    req_id,
                    {
                        "content": [{"type": "text", "text": build_accepted_text(res)}],
                        "isError": False,
                        "structuredContent": {
                            "task_id": res.get("task_id"),
                            "call_id": res.get("call_id") or "",
                            "accepted": True,
                            "finished": False,
                            "status": res.get("status") or "queued",
                            "queue_position": res.get("queue_position"),
                            "pending_count": res.get("pending_count"),
                            "in_flight_count": res.get("in_flight_count"),
                            "result_ttl_seconds": res.get("result_ttl_seconds"),
                            "project": project,
                            "poll_tool": ASYNC_POLL_TOOL,
                            "poll_arguments": {
                                "task_id": res.get("task_id"),
                                "wait_seconds": _WAIT_DEFAULT,
                            },
                            "next_step": (
                                f"调用 {ASYNC_POLL_TOOL} 获取结果："
                                f'{{"task_id": "{res.get("task_id")}", "wait_seconds": {_WAIT_DEFAULT}}}'
                            ),
                            "do_not_resubmit": True,
                            "ok": True,
                        },
                    },
                )
            text_out = str(res.get("answer") or res.get("text") or json.dumps(res, ensure_ascii=False))
            is_err = bool(res.get("is_error", False))
            return _jsonrpc_ok(
                req_id,
                {
                    "content": [{"type": "text", "text": text_out}],
                    "isError": is_err,
                    "structuredContent": {
                        "call_id": res.get("call_id"),
                        "action": res.get("action"),
                        "target_lobe_ids": res.get("target_lobe_ids") or [],
                        "target_lobe_names": res.get("target_lobe_names") or [],
                        "project": project,
                        "unconfirmed_memories": res.get("unconfirmed_memories") or [],
                        "verify_status": res.get("verify_status") or "",
                        "ok": not is_err,
                    },
                },
            )
        except Exception as exc:
            return _jsonrpc_ok(
                req_id,
                {
                    "content": [{"type": "text", "text": f"NeuroQwen 记忆路由执行失败：{exc}"}],
                    "isError": True,
                },
            )

    return _jsonrpc_err(req_id, -32601, f"Method not found: {method}")


# --------------------------------------------------------------------------- #
# Client Auto-Injector (Codex, Claude Code, Antigravity / 反重力)
# --------------------------------------------------------------------------- #

def _find_stdio_command(server_url: str, client_id: str) -> Dict[str, Any]:
    """Build a reliable stdio bridge invocation pointing at this Python environment."""
    py = sys.executable
    # Prefer installed `neuroqwen-mcp` console script next to `sys.executable` when available.
    bin_dir = Path(py).parent
    cand = bin_dir / ("neuroqwen-mcp.exe" if os.name == "nt" else "neuroqwen-mcp")
    if cand.is_file():
        return {
            "command": str(cand),
            "args": ["--url", server_url, "--client", client_id],
        }
    return {
        "command": str(py),
        "args": ["-m", "neuroqwen.mcp_stdio", "--url", server_url, "--client", client_id],
    }


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"{path} root is not a JSON object")
    return data


def _upsert_codex_toml_section(content: str, section_key: str, block_lines: List[str]) -> str:
    """Idempotently replace or append `[mcp_servers.<section_key>]` in a TOML file."""
    header_re = re.compile(
        rf"(?m)^\[mcp_servers\.{re.escape(section_key)}\]\s*$"
    )
    next_header_re = re.compile(r"(?m)^\[[^\]]+\]\s*$")
    new_block = "\n".join(block_lines).rstrip() + "\n"

    m = header_re.search(content)
    if m:
        start = m.start()
        nxt = next_header_re.search(content, m.end())
        end = nxt.start() if nxt else len(content)
        before = content[:start].rstrip()
        after = content[end:].lstrip("\n")
        parts = [p for p in (before, new_block.rstrip("\n"), after.rstrip("\n")) if p]
        return "\n\n".join(parts) + "\n"

    base = content.rstrip()
    if not base:
        return new_block
    return base + "\n\n" + new_block


def _remove_codex_toml_section(content: str, section_key: str) -> str:
    header_re = re.compile(
        rf"(?m)^\[mcp_servers\.{re.escape(section_key)}\]\s*$"
    )
    next_header_re = re.compile(r"(?m)^\[[^\]]+\]\s*$")
    m = header_re.search(content)
    if not m:
        return content
    start = m.start()
    nxt = next_header_re.search(content, m.end())
    end = nxt.start() if nxt else len(content)
    before = content[:start].rstrip()
    after = content[end:].lstrip("\n")
    parts = [p for p in (before, after.rstrip("\n")) if p]
    return ("\n\n".join(parts) + "\n") if parts else ""


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    atomic_replace(tmp, path)


class McpClientInjector:
    """Detects and injects/removes NeuroQwen MCP config for Codex, Claude Code, and Antigravity."""

    def __init__(self, home_dir: Optional[Path] = None) -> None:
        self.home = Path(home_dir) if home_dir is not None else Path.home()

    def _antigravity_config_path(self) -> Path:
        p1 = self.home / ".gemini" / "config" / "mcp_config.json"
        p2 = self.home / ".gemini" / "antigravity" / "mcp_config.json"
        if p1.exists() or p1.parent.exists():
            return p1
        if p2.exists() or p2.parent.exists():
            return p2
        return p1

    def client_paths(self) -> Dict[str, Path]:
        return {
            "codex": self.home / ".codex" / "config.toml",
            "claude_code": self.home / ".claude.json",
            "antigravity": self._antigravity_config_path(),
        }

    def _is_codex_installed(self, path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            return MCP_SERVER_KEY_TOML in (data.get("mcp_servers") or {})
        except Exception:
            return f"[mcp_servers.{MCP_SERVER_KEY_TOML}]" in path.read_text(encoding="utf-8", errors="ignore")

    def _is_json_client_installed(self, path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            data = _read_json_safe(path)
            servers = data.get("mcpServers") or {}
            return isinstance(servers, dict) and MCP_SERVER_KEY_JSON in servers
        except Exception:
            return False

    def get_clients_status(self, server_url: str) -> List[Dict[str, Any]]:
        paths = self.client_paths()
        url_codex = f"{server_url.rstrip('/')}"
        url_claude = f"{server_url.rstrip('/')}"
        stdio_ag = _find_stdio_command(server_url, "antigravity")
        return [
            {
                "client_id": "codex",
                "name": "Codex",
                "description": "OpenAI Codex CLI / Desktop (Streamable HTTP MCP)",
                "config_path": str(paths["codex"]),
                "config_exists": paths["codex"].is_file(),
                "installed": self._is_codex_installed(paths["codex"]),
                "preview": (
                    f"[mcp_servers.{MCP_SERVER_KEY_TOML}]\n"
                    f'url = "{url_codex}"\n'
                    'startup_timeout_sec = 30\n'
                    'tool_timeout_sec = 600\n'
                ),
            },
            {
                "client_id": "claude_code",
                "name": "Claude Code",
                "description": "Anthropic Claude Code CLI (HTTP MCP Server)",
                "config_path": str(paths["claude_code"]),
                "config_exists": paths["claude_code"].is_file(),
                "installed": self._is_json_client_installed(paths["claude_code"]),
                "preview": json.dumps(
                    {
                        "mcpServers": {
                            MCP_SERVER_KEY_JSON: {
                                "type": "http",
                                "url": url_claude,
                                "headers": {"X-NeuroQwen-Client": "claude_code"},
                            }
                        }
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            },
            {
                "client_id": "antigravity",
                "name": L("反重力 (Antigravity)", "Antigravity"),
                "description": L(
                    "Google Antigravity MCP 配置（零依赖 stdio 桥接直连实时监控）",
                    "Google Antigravity MCP config (zero-dependency stdio bridge with live monitoring)",
                ),
                "config_path": str(paths["antigravity"]),
                "config_exists": paths["antigravity"].is_file(),
                "installed": self._is_json_client_installed(paths["antigravity"]),
                "preview": json.dumps(
                    {"mcpServers": {MCP_SERVER_KEY_JSON: stdio_ag}},
                    ensure_ascii=False,
                    indent=2,
                ),
            },
        ]

    def inject(self, client_id: str, server_url: str) -> Dict[str, Any]:
        paths = self.client_paths()
        if client_id not in paths:
            raise ValueError(
                L(
                    f"不支持的客户端：{client_id}（可选 codex / claude_code / antigravity）",
                    f"Unsupported client: {client_id} (choose codex / claude_code / antigravity)",
                )
            )
        path = paths[client_id]
        clean_url = server_url.rstrip("/")

        if client_id == "codex":
            existing = path.read_text(encoding="utf-8") if path.is_file() else ""
            block = [
                f"[mcp_servers.{MCP_SERVER_KEY_TOML}]",
                f'url = "{clean_url}"',
                "startup_timeout_sec = 30",
                "tool_timeout_sec = 600",
            ]
            updated = _upsert_codex_toml_section(existing, MCP_SERVER_KEY_TOML, block)
            # Validate TOML before replacing!
            tomllib.loads(updated)
            _atomic_write_text(path, updated)
            return {
                "ok": True,
                "client_id": client_id,
                "config_path": str(path),
                "installed": True,
                "message": L(f"已注入 Codex MCP 配置到 {path}", f"Installed the Codex MCP config into {path}"),
            }

        if client_id == "claude_code":
            data = _read_json_safe(path)
            servers = data.get("mcpServers")
            if not isinstance(servers, dict):
                servers = {}
                data["mcpServers"] = servers
            servers[MCP_SERVER_KEY_JSON] = {
                "type": "http",
                "url": clean_url,
                "headers": {"X-NeuroQwen-Client": "claude_code"},
            }
            atomic_write_json(path, data)
            return {
                "ok": True,
                "client_id": client_id,
                "config_path": str(path),
                "installed": True,
                "message": L(f"已注入 Claude Code MCP 配置到 {path}", f"Installed the Claude Code MCP config into {path}"),
            }

        # antigravity
        data = _read_json_safe(path)
        servers = data.get("mcpServers")
        if not isinstance(servers, dict):
            servers = {}
            data["mcpServers"] = servers
        servers[MCP_SERVER_KEY_JSON] = _find_stdio_command(clean_url, "antigravity")
        atomic_write_json(path, data)
        return {
            "ok": True,
            "client_id": client_id,
            "config_path": str(path),
            "installed": True,
            "message": L(f"已注入反重力 (Antigravity) MCP 配置到 {path}", f"Installed the Antigravity MCP config into {path}"),
        }

    def remove(self, client_id: str) -> Dict[str, Any]:
        paths = self.client_paths()
        if client_id not in paths:
            raise ValueError(L(f"不支持的客户端：{client_id}", f"Unsupported client: {client_id}"))
        path = paths[client_id]
        if not path.is_file():
            return {
                "ok": True,
                "client_id": client_id,
                "config_path": str(path),
                "installed": False,
                "message": L("配置文件不存在，无需移除", "Config file does not exist; nothing to remove"),
            }

        if client_id == "codex":
            existing = path.read_text(encoding="utf-8")
            updated = _remove_codex_toml_section(existing, MCP_SERVER_KEY_TOML)
            if updated.strip():
                tomllib.loads(updated)
            _atomic_write_text(path, updated)
            return {
                "ok": True,
                "client_id": client_id,
                "config_path": str(path),
                "installed": False,
                "message": L(f"已从 Codex 配置移除 {MCP_SERVER_KEY_TOML}", f"Removed {MCP_SERVER_KEY_TOML} from the Codex config"),
            }

        data = _read_json_safe(path)
        servers = data.get("mcpServers")
        if isinstance(servers, dict) and MCP_SERVER_KEY_JSON in servers:
            del servers[MCP_SERVER_KEY_JSON]
            atomic_write_json(path, data)
        return {
            "ok": True,
            "client_id": client_id,
            "config_path": str(path),
            "installed": False,
            "message": L(f"已从 {path} 移除 {MCP_SERVER_KEY_JSON}", f"Removed {MCP_SERVER_KEY_JSON} from {path}"),
        }
