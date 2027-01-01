"""
Core Router Memory Hub and Concurrency-Safe Request Scheduler for NeuroQwen v9.

Architecture:
  1. `CoreRouterManager`:
     - Maintains a dedicated global Core Router Memory lobe (`lobe_type="router"`)
       using a 3-bit uncapped full-KV synaptic field (`index_mode="kv_budget"`,
       `compile_policy="uncapped"`, `kv_bits=3`).
     - Automatically syncs every `lobe_type="global"` project memory category's
       ID, title, and ~200-char description into the Core Router Memory.
     - Performs two-stage routing:
         Stage 1: Identify intent (`query` / `create_lobe` / `add_memory` /
                  `update_memory` / `delete_memory`) and exact `target_lobe_ids`
                  from the Core Router Memory + live global catalog.
         Stage 2: Dynamically load one or more target lobes (with idle auto-unload
                  tracking) and execute the actual query or exact-`lobe_id` mutation.
                  Writes (`add_memory`, and facts embedded in `chat`) never clause-split or
                  truncate the user text: the target category is mounted, conscious recall
                  looks for similar memories, the loaded model composes the memory text from
                  the FULL original (or flags it duplicate / not worth storing), and the
                  storage result is handed back to the model to phrase the reply.
  2. `MemoryRequestScheduler`:
     - Strict FIFO arrival queue with configurable `max_concurrency` (default 1).
     - When `max_concurrency > 1`, requests targeting the SAME memory category
       (`lobe_id`) serialize cleanly on per-lobe async locks to prevent races.
     - Tracks live call state, thinking trace, routing metadata, and results for
       the MCP Management UI tab.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import datetime
import hashlib
import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Deque, Dict, Generator, List, Optional, Sequence, Set, Tuple

from .engram_v9 import (
    COMPILE_POLICY_DEFAULT,
    INDEX_MODE_DEFAULT_NEW,
    INDEX_MODES_EXPERIMENTAL,
    KV_BITS_DEFAULT,
    SLOT_BUDGET_DEFAULT,
    clamp_slot_budget,
    normalize_compile_policy,
    normalize_index_mode,
    normalize_kv_bits,
)
from .payloads import atomic_write_json
from .router_capsule import (
    ROUTER_CAPSULE_GDN_MODE_DEFAULT,
    ROUTER_CAPSULE_GDN_MODES,
    normalize_router_capsule_gdn_mode,
)
from .verification import (
    UNCONFIRMED_TAG,
    VERIFY_PENDING_STATUSES,
    VERIFY_STATUS_LABELS,
    find_project_lobe_id,
    lobe_project_name,
    normalize_project_name,
    normalize_verify_status,
    project_key,
    strip_unconfirmed_tag,
    write_verify_status,
)

ROUTER_LOBE_NAME = "核心路由记忆 (3-bit KV)"
ROUTER_LOBE_DESC = (
    "全局核心路由记忆（3-bit 全量 K/V 突触场），自动同步并常驻所有全局记忆分类的"
    "分类ID、标题与简介描述，用于自动识别问题归属、按需加载多记忆区块以及执行精准增删改查。"
)
DEFAULT_MAX_CONCURRENCY = 1
DEFAULT_IDLE_UNLOAD_SECONDS = 600
MAX_CALL_LOG_ENTRIES = 200

# --- Asynchronous task handshake for external MCP clients ------------------- #
#: Every MCP memory call (query / add / update / delete / route) is accepted into
#: the FIFO queue and answered immediately with a task id; the client then polls
#: `memory_result` for the outcome. These bound that handshake.
ASYNC_TASK_ID_PREFIX = "nqtask_"
#: A finished result is kept this long so a client whose tool call timed out can
#: still come back for it. After that it is dropped, so nothing accumulates.
ASYNC_RESULT_TTL_SECONDS = 3600.0
#: How long one `memory_result` poll waits for the task before reporting "still
#: running". Returns the instant the task finishes, so this is only a ceiling.
ASYNC_WAIT_DEFAULT_SECONDS = 25.0
ASYNC_WAIT_MIN_SECONDS = 0.0
ASYNC_WAIT_MAX_SECONDS = 600.0
#: Hard cap on retained task records (live + finished) as a second line of
#: defence against unbounded growth; oldest finished ones are dropped first.
MAX_ASYNC_TASKS = 512
ASYNC_TERMINAL_STATUSES = ("completed", "failed")
DEFAULT_ROUTER_MODE = "kv"
VALID_ROUTER_MODES = ("kv", "scan")
DEFAULT_ROUTER_SCAN_THINKING_LEVEL = "off"
VALID_SCAN_THINKING_LEVELS = ("off", "low", "medium", "high")
DEFAULT_ROUTER_SCAN_BATCH_SIZE = 1


def normalize_router_mode(val: Optional[str]) -> str:
    s = str(val or "").strip().lower()
    return s if s in VALID_ROUTER_MODES else DEFAULT_ROUTER_MODE


def normalize_scan_thinking_level(val: Optional[str]) -> str:
    s = str(val or "").strip().lower()
    return s if s in VALID_SCAN_THINKING_LEVELS else DEFAULT_ROUTER_SCAN_THINKING_LEVEL


def normalize_scan_batch_size(val: Any) -> int:
    try:
        n = int(val)
    except Exception:
        return DEFAULT_ROUTER_SCAN_BATCH_SIZE
    return max(1, min(3, n))


# Storage format stamped on memory categories the global router creates by itself
# (`create_lobe` / `add_memory` / `chat` fact capture / `move_memory` into a new
# category / first write under a `project` name). Settable in Settings; it applies
# to categories created afterwards and never rewrites or migrates existing ones.
NEW_LOBE_FORMAT_KEYS = ("index_mode", "slot_budget", "compile_policy", "kv_bits")


def default_new_lobe_format() -> Dict[str, Any]:
    """The engine's own defaults for a freshly created category."""
    return {
        "index_mode": INDEX_MODE_DEFAULT_NEW,
        "slot_budget": int(SLOT_BUDGET_DEFAULT),
        "compile_policy": COMPILE_POLICY_DEFAULT,
        "kv_bits": int(KV_BITS_DEFAULT),
    }


def normalize_new_lobe_format(raw: Any) -> Dict[str, Any]:
    """Coerce a stored/posted storage format to one the engine will accept (never raises)."""
    src_map = raw if isinstance(raw, dict) else {}
    return {
        "index_mode": normalize_index_mode(src_map.get("index_mode")),
        "slot_budget": clamp_slot_budget(src_map.get("slot_budget", SLOT_BUDGET_DEFAULT)),
        "compile_policy": normalize_compile_policy(src_map.get("compile_policy")),
        "kv_bits": normalize_kv_bits(src_map.get("kv_bits")),
    }


def _iso_ts(ts: float) -> str:
    try:
        return datetime.datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return ""


def _fit_description_200(name: str, raw_desc: str, fallback_content: str = "") -> str:
    """Normalize a category description toward ~120-200 chars (concise, non-empty, <= 260 chars)."""
    clean = re.sub(r"\s+", " ", (raw_desc or "").strip())
    if not clean:
        snippet = re.sub(r"\s+", " ", (fallback_content or "").strip())[:140]
        if snippet:
            clean = f"【{name}】全局记忆分类，专门用于存储与检索「{name}」相关的独立记忆条目。典型内容示例：{snippet}"
        else:
            clean = f"【{name}】全局记忆分类，专门用于按独立分块长期存储与检索「{name}」主题相关的记忆内容，供核心路由精准匹配与更新。"
    if len(clean) > 260:
        clean = clean[:257].rstrip("，。；,; ") + "…"
    return clean


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first valid JSON object from an LLM response (handles markdown fences)."""
    raw = (text or "").strip()
    if not raw:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    candidates = []
    if fenced:
        candidates.append(fenced.group(1))
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(raw[start : end + 1])
    candidates.append(raw)
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


_CJK_STOP_CHARS = frozenset(
    "的了在是我你他她它们这那和与或把被给到中里上下不也都就会能要将对为以及等之其该本可已未无有于从向并而但如若所个些"
)

_GENERIC_STOP_TERMS = frozenset(
    {
        # Generic Chinese category/boilerplate words that MUST NOT drive cross-domain matches
        "个人", "用户", "基本", "基础", "信息", "记录", "记忆", "分类", "区块", "目录", "内容",
        "数据", "管理", "存储", "保存", "存入", "存到", "写入", "查询", "检索", "项目", "系统",
        "服务", "模块", "相关", "核心", "重要", "主要", "专门", "用于", "提供", "场景", "后续",
        "可能", "进行", "作为", "确保", "所有", "包括", "涵盖", "适用", "旨在", "辅助", "快速",
        "完整", "历史", "背景", "情况", "综合", "备忘", "日常", "全局", "独立", "长期", "自动",
        "更新", "变更", "细节", "摘要", "简介", "描述", "方式", "方向", "问题", "方案", "功能",
        "支持", "支撑", "可靠", "准确", "清晰", "典型", "示例", "条目", "分块", "精准", "匹配",
        "我的", "这个", "那个", "一个", "指定", "新的", "知识", "知识库", "各类", "应用", "建立",
        # Generic English stopwords
        "my", "the", "and", "for", "with", "from", "this", "that", "into", "about",
        "info", "data", "note", "notes", "memory", "record", "records", "item", "items",
        "user", "personal", "general", "project", "system", "file", "list", "save", "add",
    }
)


def _tokenize_terms(text: str) -> Set[str]:
    """Extract lowercase alphanumeric words and 2-char CJK bigrams for lexical matching."""
    low = (text or "").lower()
    terms: Set[str] = set(re.findall(r"[a-z0-9_./-]{2,}", low))
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", low)
    for run in cjk_runs:
        terms.add(run)
        for i in range(len(run) - 1):
            terms.add(run[i : i + 2])
    return terms


def _extract_meaningful_terms(text: str) -> Set[str]:
    """
    Extract domain-discriminative terms while stripping Chinese functional particles
    (preventing cross-particle bigrams like '的个') and generic boilerplate words
    (like '个人', '信息', '记录', '记忆', '用户') so unrelated categories never collide.
    """
    low = (text or "").lower()
    terms: Set[str] = {
        tok for tok in re.findall(r"[a-z0-9_./-]{2,}", low)
        if tok not in _GENERIC_STOP_TERMS and not tok.isdigit()
    }
    # Split CJK runs on functional stop-characters first so '我的个人书签' -> ['个人书签'] (no '的个').
    buf: List[str] = []
    segs: List[str] = []
    for ch in low:
        if "\u4e00" <= ch <= "\u9fff" and ch not in _CJK_STOP_CHARS:
            buf.append(ch)
        else:
            if len(buf) >= 2:
                segs.append("".join(buf))
            buf.clear()
    if len(buf) >= 2:
        segs.append("".join(buf))

    for seg in segs:
        if len(seg) <= 6 and seg not in _GENERIC_STOP_TERMS:
            terms.add(seg)
        for i in range(len(seg) - 1):
            bg = seg[i : i + 2]
            if bg not in _GENERIC_STOP_TERMS:
                terms.add(bg)
    return terms


_GENERIC_DEST_NOUNS = frozenset(
    {
        "", "新", "新的", "一个", "某", "某个", "指定", "全局", "专门", "单独", "独立", "专用",
        "其他", "别的", "另一个", "合适", "对应",
        "记忆", "分类", "类别", "新分类", "新类别", "区块", "项目", "库", "记忆库", "目录",
        "位置", "新位置", "地方", "新地方", "处", "个人", "我的",
    }
)

_CATCHALL_LOBE_NAME_RE = re.compile(
    r"(?:综合备忘|日常备忘|个人备忘|通用备忘|杂项|其他备忘|个人档案|基本信息|用户画像|个人画像)"
)

_DESC_EXCLUSION_RE = re.compile(
    r"(?:不存放|不包含|不含|不包括|不收录|不用于|排除|而非)[^。；;.\n]*"
)


def _strip_desc_exclusions(desc: str) -> str:
    """Remove exclusion clauses ('不存放个人身份档案或财务账目') before lexical matching."""
    return _DESC_EXCLUSION_RE.sub("", desc or "").strip()


def _is_catchall_lobe(item: Dict[str, Any]) -> bool:
    """True for broad fallback/profile lobes that must not absorb explicit vertical categories."""
    name = str(item.get("name") or "").strip()
    return bool(_CATCHALL_LOBE_NAME_RE.search(name))


def _clean_category_candidate(raw: str) -> str:
    """Normalize an extracted category name by trimming possessive/wrapper affixes."""
    cand = (raw or "").strip(" ：:，,。.;；!！?？「」【】《》'\"()（）\t\r\n")
    # Strip leading possessives / qualifiers like '我的', '一个新的', '全局'
    cand = re.sub(
        r"^(?:我(?:们)?的?|一个|另一个|新的?|专门的?|单独的?|独立的?|专用的?|对应的?|合适的?|全局|指定|该|这个|那个)+",
        "",
        cand,
    ).strip()
    # Strip trailing wrapper words like '记忆中', '分类里', '记忆' (keep at least 2 chars)
    for suffix in ("记忆分类", "记忆区块", "记忆库", "记忆中", "记忆里", "分类中", "分类里", "的记忆", "记忆", "分类", "区块"):
        if cand.endswith(suffix) and len(cand) - len(suffix) >= 2:
            cand = cand[: -len(suffix)].strip()
    if cand in _GENERIC_DEST_NOUNS:
        return ""
    return cand


def _extract_explicit_target_category(text: str) -> str:
    """
    Extract a category name ONLY when the user explicitly names a storage destination
    (e.g. '存到我的个人书签记忆中, ...', '保存到「AI技术收藏」里：...').
    Returns '' if no explicit target category directive is present or only generic placeholder words are used.
    """
    t = (text or "").strip()
    if not t:
        return ""
    storage_verbs = r"(?:存到|存入|存储到|存储至|保存到|保存至|写入到|写入|记到|记录到|添加到|添加至|放到|放入|归档到|归入|收录到|收藏到)"
    qual = r"(?:我(?:们)?的?|一个|新的?|专门的?|单独的?|独立的?|专用的?){0,3}"
    quoted_patterns = [
        rf"{storage_verbs}\s*{qual}\s*[「【《'\"]([^「」【】《》'\"]{{1,32}})[」】》'\"]",
        r"(?:在|向|往)\s*[「【《'\"]([^「」【】《》'\"]{1,32})[」】》'\"]\s*(?:中|里|里面|内)?(?:记忆|分类|区块|项目|库)?\s*(?:里|中)?(?:存入|写入|记录|添加|保存|新增)",
    ]
    for pat in quoted_patterns:
        m = re.search(pat, t)
        if m:
            cand = _clean_category_candidate(m.group(1))
            if cand and _extract_meaningful_terms(cand):
                return cand

    plain_patterns = [
        rf"{storage_verbs}\s*{qual}\s*([A-Za-z0-9_\-\u4e00-\u9fff]{{2,24}}?)\s*(?:记忆分类|记忆区块|记忆库|记忆中|记忆里|记忆|分类中|分类里|分类|区块|项目库|项目中|项目里|库中|库里|里面|中|里)(?:[\s,，:：。\n]|$)",
        r"(?:^|[\s,，。])(?:在|向|往)\s*(?:我(?:们)?的?)?\s*([A-Za-z0-9_\-\u4e00-\u9fff]{2,20}?(?:项目|分类|区块|库|书签|笔记|档案))\s*(?:中|里|里面)?\s*(?:存入|写入|记录|添加|保存|新增)",
    ]
    for pat in plain_patterns:
        m = re.search(pat, t)
        if m:
            cand = _clean_category_candidate(m.group(1))
            if cand and _extract_meaningful_terms(cand):
                return cand
    return ""


_UI_CARD_META_LINE_RE = re.compile(
    r"^\s*(?:✏️\s*修改|🗑️\s*删除|距今\s*[^\n]*槽位[^\n]*|槽位\s*\d+[^\n]*鲜活度[^\n]*)\s*$"
)


def _strip_pasted_card_chrome(text: str, lobe_name: str = "") -> str:
    """
    Strip copied Studio UI memory card headers/buttons/metadata
    (e.g. '个人与生活综合备忘 #2 · 🕒 2026-12-06 17:19:45 周日\n✏️ 修改\n🗑️ 删除\n距今 ... · 槽位 ... · 鲜活度 ...%')
    while keeping the actual memory body intact.
    """
    t = (text or "").strip()
    if not t:
        return ""
    lines = t.splitlines()
    out: List[str] = []
    skipped_header = False
    for idx, line in enumerate(lines):
        s = line.strip()
        if idx == 0 and not skipped_header:
            if re.match(r"^[^\n]{1,40}\s*[#＃]\s*\d+\s*·\s*🕒", s):
                skipped_header = True
                continue
            if lobe_name and re.match(rf"^{re.escape(lobe_name)}\s*[#＃]\s*\d+\b.*$", s):
                skipped_header = True
                continue
        if _UI_CARD_META_LINE_RE.match(s):
            continue
        out.append(line)
    cleaned = "\n".join(out).strip()
    return cleaned if cleaned else t


def _normalize_for_dedup(text: str) -> str:
    """
    Normalize text for duplicate detection: removes `[未确认]` tags, per-line markdown list bullets
    or numbering, full-width punctuation variants (`：`, `，`, `；`), and whitespace.
    Numbers, URLs, and wording remain intact so genuinely different memories never collide.
    """
    s = strip_unconfirmed_tag(text or "").strip()
    if not s:
        return ""
    s = re.sub(r"(?m)^\s*(?:[-*•·]+|\d+[.、)）])\s*", "", s)
    s = s.translate(str.maketrans("：，；（）", ":,;()"))
    s = re.sub(r"\s+", "", s).lower()
    return s


def _strip_storage_directive_prefix(text: str) -> str:
    """
    Strip a leading routing/storage instruction like '存到我的个人书签记忆中,'
    while faithfully preserving the actual content to be stored.
    """
    t = (text or "").strip()
    if not t:
        return ""
    stripped = re.sub(
        r"^(?:请|帮我|帮忙|麻烦)?(?:把(?:下面|以下|这段|这些|这条|上述)?(?:的)?(?:内容|信息|文章|书签|链接|文字|消息|备忘|记录)?[,，\s]*)?"
        r"(?:存到|存入|存储到|存储至|保存到|保存至|写入到|写入|记到|记录到|添加到|添加至|放到|放入|归档到|归入|收录到|收藏到)"
        r"\s*(?:我(?:们)?的?|一个|新的?|专门的?|单独的?|独立的?|专用的?){0,3}\s*[「【《'\"]?[A-Za-z0-9_\-\u4e00-\u9fff]{1,28}[」】》'\"]?"
        r"\s*(?:记忆分类|记忆区块|记忆库|记忆中|记忆里|的记忆|记忆|分类中|分类里|分类|类别|区块|项目库|项目中|项目里|库中|库里|位置|地方|里面|中|里)?"
        r"\s*[,，:：;；。\-\s]+",
        "",
        t,
        count=1,
    ).strip()
    if stripped == t:
        stripped = re.sub(
            r"^(?:请|帮我|帮忙|麻烦)?(?:存一下|记一下|记住|记下来|记录一下|保存一下|收藏一下|录入一下|存上|记上)"
            r"(?:这个|这些|下面|以下)?(?:内容|信息|书签|链接|工具)?\s*[,，:：;；\-\s]+",
            "",
            t,
            count=1,
        ).strip()
    return stripped if len(stripped) >= 4 else t


def _guess_category_name_from_text(text: str) -> str:
    """Best-effort extraction of a project/category name mentioned in a natural-language prompt."""
    t = (text or "").strip()
    explicit = _extract_explicit_target_category(t)
    if explicit:
        return explicit
    patterns = [
        r"(?:创建|新建|建立|添加|增加)(?:一个)?(?:新的)?(?:全局)?(?:记忆)?(?:分类|区块|项目|库)(?:叫|名为|为|：|:)?\s*[「【《'\"]?([^\s，,。；;：:「」【】《》'\"]{1,32})[」】》'\"]?",
        # A second pattern used to accept any of 查询/删除/修改/.../在 followed by a lazy
        # 2-28 character run and a container word. Its `在` alternative matched the 在 inside
        # '挂在', so '这个文件夹下面挂在了当前的设置的挂在的记忆目录路径' produced a category
        # named '了当前的设置的挂在'. Nothing about that is the user naming a category, and
        # naming one is the only thing this function is for — so it is gone. An explicit
        # storage destination still resolves through `_extract_explicit_target_category`
        # above, and quoted names are still honoured below.
        r"「([^「」]{1,32})」",
        r"【([^【】]{1,32})】",
        r"《([^《》]{1,32})》",
        r"['\"]([^'\"]{1,32})['\"]",
    ]
    for pat in patterns:
        m = re.search(pat, t)
        if m:
            cand = _clean_category_candidate(m.group(1))
            if cand:
                return cand
    return ""


_NON_INTERROGATIVE_IDIOM_RE = re.compile(
    r"(?:"
    r"或者(?:是)?什么"
    r"|什么[^，,。；;！!?？]{0,16}(?:之类的|之类|什么的|等等|啥的|一类)"
    r"|什么的"
    r"|(?:没|没有|不|不算|不是|别|无论|不管|哪怕|随便|任何|压根)什么"
    r"|什么(?:都|也)"
    r"|(?:这|那|前|后|过|近|好|没|十|二|三|四|五|六|七|八|九)几"
    r"|几(?:天|周|个|次|下|盒|支|瓶|片|粒|张|本|条|件|把|块|毛|分|百|千|万|十|年|月|小时|分钟)(?:前|后|内|里|吧|啊|的)"
    r")"
)


def _is_interrogative(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if "?" in t or "？" in t:
        return True
    if re.search(
        r"(?:^|[\s，,])(?:帮我|请|麻烦)?(?:查询|查找|搜索|查一下|查下|看看|告诉我|请问|解释|介绍|分析|总结|列出|查看|获取)",
        t,
    ):
        return True
    cleaned = _NON_INTERROGATIVE_IDIOM_RE.sub("", t)
    if re.search(r"(?:什么|怎么|如何|为什么|为何|哪里|哪个|哪些|多少|几|谁|是否|有没有|是不是|能不能|可以吗|吗$|呢$)", cleaned):
        return True
    low = t.lower()
    if low.startswith(("what ", "how ", "why ", "where ", "who ", "when ", "which ", "is ", "are ", "does ", "do ", "can ", "find ", "search ", "query ", "list ", "show ")):
        return True
    return False


def _has_chat_request_intent(text: str) -> bool:
    """Detect conversational advice/discussion/request cues that require an AI reply."""
    t = (text or "").strip()
    if not t:
        return False
    if re.search(
        r"(?:^|[\s，,。；;])(?:你觉得|你认为|你怎么看|你怎么认为|推荐|给点建议|有什么建议|提点建议|聊聊|讲讲|说说|谈谈|"
        r"帮我(?:推荐|写|想|分析|规划|制定|生成|翻译|改写|优化|总结|整理|解释|讲|说)|"
        r"请(?:推荐|分析|解释|帮我|给我|说说|讲讲))",
        t,
    ):
        return True
    return False


def _is_explicit_memory_query(text: str) -> bool:
    """
    Distinguish explicit memory/project-category lookup requests
    (e.g. '帮我查询推荐引擎怎么做召回', '查一下书签里的文章')
    from open-ended conversational questions (e.g. '我喜欢做创造性的东西，你觉得AI时代哪些东西需要创造力').
    """
    t = (text or "").strip()
    if not t:
        return False
    low = t.lower()
    if low.startswith(("query ", "search ", "find ", "lookup ", "retrieve ", "memory ")):
        return True
    if re.search(
        r"(?:查询|查找|搜索|检索|查一下|查下|查查|翻一下|翻出|找一下|回忆一下|帮我查|帮我找|查看)",
        t,
    ):
        return True
    if re.search(
        r"(?:记忆分类|记忆库|记忆里|记忆中|记忆块|历史记录|存档|备忘录|我的记忆|我的记录|我的书签|我的笔记|我的档案|我的账单|我的欠款|"
        r"这(?:条|个|段|些)?记忆|有没有(?:存|记|保存|记录|收录)|是否(?:已经|已)?(?:有|存|记|保存|记录|存在)|已经(?:有|存|记)了(?:吗|没)|之前(?:存|记)过)",
        t,
    ):
        return True
    if re.search(r"[A-Za-z0-9_\-\u4e00-\u9fff]{2,20}(?:项目|分类|区块|记忆库)(?:里|中|的)", t):
        return True
    return False


_GENERIC_MISSING_NAMES = frozenset(
    {"", "指定项目", "未指定", "无", "none", "null", "unknown", "未知", "默认", "通用", "聊天", "对话", "闲聊"}
)

_CHAT_QUESTION_OR_FILLER_PREFIX_RE = re.compile(
    r"^(?:请问|请帮|请给|请教|请你|请|帮我|麻烦|能不能|可以|推荐|介绍|解释|分析|总结|讲讲|说说|聊聊|谈谈|"
    r"写一个|写个|生成|告诉我|你觉得|你认为|你怎么看|你怎么认为|顺便问|顺便问下|另外问|还有就是|"
    r"我想知道|我想问|我想了解|我想查|我想请教|我想咨询|我想看|我有个问题|我好奇|我在想|"
    r"我听说|我觉得|我认为|我感觉|我猜|我记得|我以为|我发现|我看到|我看过|今天天气|你好|您好|谢谢|感谢)"
)

_CHAT_PERSONAL_FACT_RE = re.compile(
    r"(?:^|\s)(?:(?:我|本人|我们|我家|我们家)"
    r"(?:平时|经常|一直|目前|现在|最近|刚|刚刚|已经|比较|很|非常|特别|挺|不太|不|对|有|是|在|住|来自|老家|出生|"
    r"从事|做|学|擅长|习惯|喜欢|偏好|热爱|热衷|讨厌|过敏|计划|打算|准备|目标|希望做|想转|想做|买了|换了|用的是|使用|养了|每天|每周)"
    r"|(?:最近|目前|现在)(?:在|正在|想转|打算|计划|准备|用的是|从事))"
)

_PERSONAL_PROFILE_FACT_RE = re.compile(
    r"(?:喜欢|偏好|热爱|热衷|兴趣|爱好|擅长|习惯|讨厌|过敏|性格|籍贯|老家|住在|来自|出生|生日|从事|职业|工作|"
    r"前端|后端|工程师|设计师|学生|毕业|每天|每周|养了|目标|想转|想做|创造)"
)

_PROFILE_LOBE_NAME_RE = re.compile(
    r"(?:个人档案|基本信息|用户画像|个人画像|个人偏好|兴趣爱好|个人兴趣|个人信息|关于我)"
)


_CHAT_QUESTION_LEADIN_PREFIX_RE = re.compile(
    r"^(?:结合|参考|对照|对比|按照|根据|基于|针对|关于|顺便|顺带|另外|还有|那|那么|所以|因此|请问|帮我|麻烦)"
)


_NON_STORE_MEMORY_CMD_RE = re.compile(
    r"(?:(?:帮我|请帮我|麻烦帮我|请|请你|给我|麻烦)\s*(?:一下|下)?\s*"
    r"(?:清理|清除|清空|删除|删掉|移除|移走|移动|合并|更新|修改|更正|替换|编辑|"
    r"查询|查找|查看|搜索|检索|检查|核对|梳理|排查|列出|展示|看看|卸载|同步|导出|备份))"
    r"|(?:(?:清理|清除|清空|删除|删掉|移除|忘掉|切除)(?:一下|下|掉)?\s*.{0,24}"
    r"(?:记忆|记录|条目|内容|待办|任务|清单|历史|旧的|过期|重复|分类))"
)


def _is_non_store_memory_command(text: str) -> bool:
    """
    Detect explicit memory-management / cleanup / delete / inspect commands
    (e.g. '帮我清理一下旧的历史任务记忆', '帮我删除过期待办', '帮我核对下历史记录').
    Strictly a NEGATIVE guard to stop management commands from being mistaken for
    storable declarative facts — never triggers any destructive action on its own.
    """
    t = (text or "").strip()
    if not t:
        return False
    return bool(_NON_STORE_MEMORY_CMD_RE.search(t))


def _extract_explicit_engram_id_from_text(text: str) -> Optional[int]:
    """Return the integer engram ID only when the user explicitly wrote `#N` or `编号 N`."""
    m = re.search(r"#(\d+)\b|(?:id|编号|记忆)\s*[:=#]?\s*(\d+)\b", text or "", re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1) or m.group(2))


def _is_clause_question_or_request(clause: str) -> bool:
    if not clause:
        return True
    if _is_interrogative(clause) or _has_chat_request_intent(clause) or _is_non_store_memory_command(clause):
        return True
    if _CHAT_QUESTION_OR_FILLER_PREFIX_RE.search(clause):
        return True
    if re.fullmatch(
        r"(?:你好|您好|hi|hello|谢谢|感谢|好的|ok|明白|收到|嗯|哈喽|早安|晚安|拜拜|再见)[!！。.~～]*",
        clause,
        re.IGNORECASE,
    ):
        return True
    return False


def _extract_storable_fact_from_chat(text: str) -> str:
    """
    Extract meaningful, self-contained declarative personal/family/project facts embedded inside
    a conversational message while preserving contiguous elaboration/plan/requirement clauses
    (e.g. '我爸的腿上有问题，要给他买点药膏，比如说三九啊，或者是什么治疗癣之类的药膏，买哪个好？'
    -> '我爸的腿上有问题，要给他买点药膏，比如说三九啊，或者是什么治疗癣之类的药膏'),
    stripping only actual question/request/filler clauses.
    """
    t = (text or "").strip()
    if len(t) < 6:
        return ""
    if re.fullmatch(r"(?:你好|您好|hi|hello|谢谢|感谢|好的|ok|明白|收到|嗯|哈喽|早安|晚安)[!！。.~～]*", t, re.IGNORECASE):
        return ""
    clauses = [
        c.strip(" \t\r\n：:；;—-。")
        for c in re.split(r"[，,。；;！!\n]+|(?<=[?？])\s*", t)
        if c.strip(" \t\r\n：:；;—-。")
    ]
    if not clauses:
        return ""

    is_non_fact = [_is_clause_question_or_request(c) for c in clauses]
    # Mark short lead-in clauses directly preceding a question (e.g. '结合本地模型评测笔记，哪个模型最适合我？')
    for i in range(len(clauses) - 2, -1, -1):
        if (
            not is_non_fact[i]
            and is_non_fact[i + 1]
            and _CHAT_QUESTION_LEADIN_PREFIX_RE.search(clauses[i])
            and not _CHAT_PERSONAL_FACT_RE.search(clauses[i])
        ):
            is_non_fact[i] = True

    kept_spans: List[str] = []
    cur_span: List[str] = []

    def _flush_span() -> None:
        if not cur_span:
            return
        meaningful = [c for c in cur_span if len(c) >= 2]
        cur_span.clear()
        if not meaningful:
            return
        joined = "，".join(meaningful).strip()
        has_anchor = any(
            len(c) >= 5 and (_CHAT_PERSONAL_FACT_RE.search(c) or _looks_like_declarative_fact(c))
            for c in meaningful
        ) or (
            len(joined) >= 6
            and (_CHAT_PERSONAL_FACT_RE.search(joined) or _looks_like_declarative_fact(joined))
        )
        if has_anchor:
            kept_spans.append(joined)

    for clause, non_fact in zip(clauses, is_non_fact):
        if non_fact:
            _flush_span()
        else:
            cur_span.append(clause)
    _flush_span()

    return "，".join(kept_spans).strip()


def _match_store_lobe_for_fact(fact: str, catalog: Sequence[Dict[str, Any]]) -> str:
    """Find the best existing global lobe for storing a fact extracted from chat, or '' to auto-create."""
    if not fact or not catalog:
        return ""
    matched = _match_catalog_lobes(fact, catalog)
    if matched:
        return matched[0]
    if _PERSONAL_PROFILE_FACT_RE.search(fact):
        for item in catalog:
            name = str(item.get("name") or "")
            if _PROFILE_LOBE_NAME_RE.search(name):
                return str(item["lobe_id"])
    return ""


def _looks_like_declarative_fact(text: str) -> bool:
    """
    Detect natural-language factual / personal / project statements that carry
    storable information even without explicit '记住/写入' commands
    (e.g., '有人欠了我们家 9 万块钱', '订单服务今天切到了 Redis 集群').
    """
    t = (text or "").strip()
    if (
        len(t) < 4
        or _is_interrogative(t)
        or _has_chat_request_intent(t)
        or _is_explicit_memory_query(t)
        or _is_non_store_memory_command(t)
    ):
        return False
    # Ignore short greetings / acknowledgments.
    if re.fullmatch(r"(?:你好|您好|hi|hello|谢谢|感谢|好的|ok|明白|收到|嗯|哈喽|早安|晚安)[!！。.~～]*", t, re.IGNORECASE):
        return False
    # Strong factual / event / numeric / ownership / state-change indicators.
    if re.search(r"\d+(?:\.\d+)?\s*(?:万|千|百|亿|元|块|块钱|美元|美金|%|年|月|日|号|点|小时|分钟|天|周|gb|mb|ms|qps|端口)", t, re.IGNORECASE):
        return True
    if re.search(
        r"(?:欠了|借了|借给|还了|花了|买了|卖了|收到|转了|赔了|赚了|存款|账单|合同|约定|答应|搬到|住在|手机号|地址是|密码是|账号是|"
        r"改成了|改为|升级为|升级到|迁移到|部署在|监听|上线了|修复了|实现了|采用了|使用的是|配置为|负责|属于|位于|决定|计划|安排|出生|生日|结婚|毕业)",
        t,
    ):
        return True
    # Do not match the '我' inside request phrases like '帮我...' / '给我...' / '告诉我...'.
    if re.search(r"(?:(?<![帮给替为让诉])我|我们|我家|我们家|爸|妈|朋友|同事|客户|老板|团队|项目|系统|服务|接口|数据库|服务器)", t) and len(t) >= 8:
        return True
    return False


def _infer_semantic_category_name(text: str) -> str:
    """Infer a sensible global category name when a declarative fact does not name an existing project."""
    explicit = _guess_category_name_from_text(text)
    if explicit:
        return explicit
    t = _strip_pasted_card_chrome(text or "").strip()
    if re.search(r"(?:书签|收藏|网页|推文|文章|帖子|链接|开源|论文|研报|https?://)", t, re.IGNORECASE):
        return "个人书签与资料收藏"
    if re.search(r"(?:欠|借|还钱|还款|钱|账|款|万|元|块钱|存款|工资|理财|房贷|车贷|报销|发票|转账)", t):
        return "家庭财务与借贷记录" if re.search(r"(?:家|我们家|爸|妈|家里|亲戚)", t) else "个人财务与账目记录"
    if re.search(r"(?:会议|出差|日程|航班|高铁|预约|体检|提醒|下周|明天|后天|生日|纪念日)", t):
        return "个人日程与重要备忘"
    if re.search(r"(?:服务器|ip|端口|域名|数据库|redis|mysql|postgres|docker|k8s|部署|接口|api|代码|仓库|架构|bug|大模型|模型|lora|qwen|deepseek|llm|gpu|推理)", t, re.IGNORECASE):
        return "技术架构与开发笔记"
    if re.search(
        r"(?:\bai\b|agent|coding\s+agent|intelligence|frontier|benchmark|evals?|copilot|openai|claude|gemini|人工智能|智能前沿|决策引擎|算法|评测|研报|观点|专栏)",
        t,
        re.IGNORECASE,
    ):
        return "AI与技术观点笔记"
    if re.search(r"(?:电脑|mac|macbook|m1|m2|m3|m4|m5|显卡|rtx|内存|硬盘|手机|iphone|ipad|设备|配置)", t, re.IGNORECASE):
        return "个人设备与硬件配置"
    if re.search(r"(?:药膏|用药|吃药|买药|看病|医院|皮肤|湿疹|皮炎|发烧|感冒|血压|血糖|糖尿病|症状|治疗|医生|生病|腿上|头痛|胃痛|咳嗽|伤口|癣|健康)", t):
        return "家庭健康与用药记录" if re.search(r"(?:家|家里|爸|妈|父|母|爷爷|奶奶|外公|外婆|老婆|老公|孩子|儿子|女儿)", t) else "个人健康与用药记录"
    if re.search(r"(?:喜欢|偏好|热爱|热衷|兴趣|爱好|擅长|习惯|讨厌|过敏|性格|创造)", t):
        return "个人兴趣与偏好"
    if re.search(r"(?:籍贯|老家|住在|来自|职业|从事|工作|前端|后端|工程师|设计师|毕业|出生)", t):
        return "用户基本信息与个人档案"
    if re.search(r"(?:联系人|电话|手机|微信|邮箱|地址|住址|客户|同事|朋友)", t):
        return "人际关系与联络信息"
    return "个人与生活综合备忘"


ROUTER_ACTIONS: Tuple[str, ...] = (
    "chat",
    "query",
    "create_lobe",
    "edit_lobe",
    "delete_lobe",
    "merge_lobes",
    "add_memory",
    "update_memory",
    "delete_memory",
    "move_memory",
)


def _infer_action_heuristic(text: str, forced_action: Optional[str] = None) -> str:
    if forced_action in ROUTER_ACTIONS:
        return forced_action
    t = (text or "").strip()
    low = t.lower()
    if re.search(r"(?:创建|新建|建立)(?:一个)?(?:新的)?(?:全局)?(?:记忆)?(?:分类|区块|项目库|数据库)", t):
        return "create_lobe"
    if re.search(r"(?:删除|移除|清除|删掉|忘掉|切除).{0,20}(?:记忆|记录|条|块|#\d+)", t) or low.startswith(("delete ", "remove ")):
        return "delete_memory"
    if re.search(r"(?:修改|更新|更正|改写|替换|编辑).{0,20}(?:记忆|记录|条|块|#\d+|为|成)", t) or low.startswith(("update ", "edit ")):
        return "update_memory"
    if re.search(r"(?:记住|记一下|记下来|记录|新增|添加|写入|存入|存到|保存|录入|收录|收藏到|归档到|放到|记到|帮我记)", t) or low.startswith(("add ", "save ", "remember ")):
        return "add_memory"
    if _looks_like_declarative_fact(t):
        return "add_memory"
    return "query"


# Actions a keyword guess is not allowed to reach on its own.
_IRREVERSIBLE_ACTIONS = frozenset(
    {"delete_memory", "update_memory", "move_memory", "edit_lobe", "delete_lobe", "merge_lobes"}
)


def _safe_heuristic_action(action: str) -> str:
    r"""
    Downgrade an irreversible keyword guess to `chat`.

    `_infer_action_heuristic` only runs when the router model produced no usable
    JSON, so nothing has actually *decided* anything — the delete pattern
    `(?:删除|移除|清除|删掉|忘掉|切除).{0,20}(?:记忆|记录|条|块|#\d+)` matches a code-change
    request like '移除这个当前记忆仓库挂载对应的路径' exactly as well as a real delete
    command. Reads and writes are recoverable, so a guess may still reach them;
    deleting, rewriting and moving memories are not, so those become `chat`: the
    user gets an answer and can restate the command explicitly.

    A caller-declared `forced_action` (the MCP `memory_delete` / `memory_update`
    tools) is an explicit API call, not a guess, and never passes through here.
    """
    return "chat" if action in _IRREVERSIBLE_ACTIONS else action


def _lobe_matches_category_label(item: Dict[str, Any], label: str) -> bool:
    """Check whether an existing catalog lobe semantically/lexically matches an explicit category label."""
    lab = _clean_category_candidate(label) or (label or "").strip()
    if not lab:
        return False
    name = str(item.get("name") or "").strip()
    desc = _strip_desc_exclusions(str(item.get("description") or "").strip())
    lab_low = lab.lower()
    name_low = name.lower()
    if lab_low == name_low:
        return True
    if len(lab_low) >= 2 and lab_low not in _GENERIC_STOP_TERMS and (lab_low in name_low or name_low in lab_low):
        return True
    lab_terms = _extract_meaningful_terms(lab)
    if not lab_terms:
        return False
    name_terms = _extract_meaningful_terms(name)
    if lab_terms & name_terms:
        return True
    # Catch-all/profile lobes (e.g. '个人与生活综合备忘') must not hijack an explicit specific
    # category (like '书签') merely because of a stray word in their description.
    if _is_catchall_lobe(item):
        return False
    # Only match positive description when the exact cleaned label (or >= 2 meaningful terms) appears
    if len(lab_low) >= 2 and lab_low in desc.lower():
        return True
    if len(lab_terms) >= 2 and len(lab_terms & _extract_meaningful_terms(desc)) >= 2:
        return True
    return False


def _match_catalog_lobes(
    text: str,
    catalog: Sequence[Dict[str, Any]],
    *,
    explicit_category: str = "",
) -> List[str]:
    """
    Match mentioned global lobes by exact ID, exact name substring, or domain-specific
    lexical overlap (excluding generic stopwords like '个人', '信息', '记录', '记忆').
    When `explicit_category` is provided, only lobes actually matching that label are returned.
    """
    if not catalog:
        return []
    low = (text or "").lower()
    exact_hits: List[str] = []
    for item in catalog:
        lid = str(item["lobe_id"])
        name = str(item["name"]).strip()
        if lid.lower() in low or (name and len(name) >= 2 and name.lower() in low):
            exact_hits.append(lid)
    if exact_hits:
        return list(dict.fromkeys(exact_hits))

    if explicit_category:
        label_hits = [
            str(item["lobe_id"])
            for item in catalog
            if _lobe_matches_category_label(item, explicit_category)
        ]
        return list(dict.fromkeys(label_hits))[:4]

    q_terms = _extract_meaningful_terms(text)
    if not q_terms:
        return []
    scored: List[Tuple[float, str]] = []
    for item in catalog:
        name_terms = _extract_meaningful_terms(str(item["name"]))
        desc_terms = _extract_meaningful_terms(_strip_desc_exclusions(str(item.get("description", ""))))
        n_hit = len(q_terms & name_terms)
        d_hit = len(q_terms & desc_terms)
        # Require at least one non-generic name term OR >= 3 distinct domain terms in description
        if n_hit == 0 and d_hit < 3:
            continue
        score = n_hit * 3.0 + d_hit * 1.0
        if score >= 3.0:
            scored.append((score, str(item["lobe_id"])))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return []
    top_score = scored[0][0]
    return [lid for sc, lid in scored if sc >= max(3.0, top_score * 0.55)][:4]


@dataclasses.dataclass
class RouteDecision:
    action: str  # chat | query | create_lobe | edit_lobe | delete_lobe | merge_lobes | add_memory | update_memory | delete_memory | move_memory
    target_lobe_ids: List[str] = dataclasses.field(default_factory=list)
    source_lobe_id: str = ""
    missing_category_name: str = ""
    new_lobe_name: str = ""
    new_lobe_description: str = ""
    memory_content: str = ""
    target_memory_query: str = ""
    target_engram_id: Optional[int] = None
    query_text: str = ""
    reason: str = ""
    router_thinking: str = ""
    raw_router_output: str = ""
    source: str = "llm"  # llm | heuristic
    timings_ms: Dict[str, Any] = dataclasses.field(default_factory=dict)
    store_memory: bool = False
    store_lobe_id: str = ""
    # The router model's own short summary. Only a hint for the Stage-2 AI memory composer;
    # what actually gets stored is composed by the model from the FULL original text.
    content_hint: str = ""
    # Project memory scope requested by the caller (MCP `project` argument); '' = none.
    project_name: str = ""


def _build_routing_excerpt(user_text: str, head_chars: int = 600, tail_chars: int = 260) -> str:
    """
    Keep routing prefill fast on long pastes by sending head + tail excerpts to Stage 1,
    while Python still preserves and stores the 100% full original user text.

    The window matches the per-category scan probe on purpose. It used to be
    320 + 120, which cut a 720-character message down to its first 320 and last 120
    characters — so the LAST thing the router model read before choosing an action
    was a mid-sentence fragment, and a multi-topic note ending in '移除这个当前记忆仓库
    挂载对应的路径' routed as a deletion. Two stages disagreeing about how much of the
    same message they see is a bug on its own.
    """
    t = (user_text or "").strip()
    if len(t) <= head_chars + tail_chars + 40:
        return t
    omitted = len(t) - head_chars - tail_chars
    return (
        f"{t[:head_chars]}\n"
        f"…[中间省略 {omitted} 字，仅用于分类路由；入库时 AI 会基于完整原文整理存储]…\n"
        f"{t[-tail_chars:]}"
    )


_HISTORY_DIGEST_TURNS = 4
_HISTORY_DIGEST_USER_CHARS = 220
_HISTORY_DIGEST_ASSISTANT_CHARS = 140


_RECENT_STORED_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"已将记忆.*?移动至「(?P<name>[^」]{1,40})」(?:（`?(?P<lid>v9lobe_[A-Za-z0-9_]+)`?[^）]*）)?[^#\n]{0,40}#(?P<id>\d+)"
    ),
    re.compile(
        r"已自动(?:创建记忆分类|记录至)「(?P<name>[^」]{1,40})」(?:并记录)?\*{0,2}（`?#(?P<id>\d+)`?）"
    ),
    re.compile(
        r"已识别为信息补全，并更新「(?P<name>[^」]{1,40})」中的原有记忆\*{0,2}（`?#(?P<id>\d+)`?）"
    ),
    re.compile(
        r"(?:存储位置|已就地更新)：「(?P<name>[^」]{1,40})」(?:（`?(?P<lid>v9lobe_[A-Za-z0-9_]+)`?[^）]*）)?\s*·\s*记忆\s*`?#(?P<id>\d+)`?"
    ),
    re.compile(
        r"已精准更新记忆分类「(?P<name>[^」]{1,40})」(?:（`?(?P<lid>v9lobe_[A-Za-z0-9_]+)`?）)?中的记忆\s*`?#(?P<id>\d+)`?"
    ),
)


def _extract_recent_stored_memory_from_history(
    history: Optional[Sequence[Dict[str, str]]],
    catalog: Optional[Sequence[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Recover the most recently stored / updated / moved memory reference (`lobe_name`, `lobe_id`,
    `engram_id`) from recent assistant turns so follow-up turns like '你的归类不对吧' -> '你倒是修改啊'
    still know exactly which memory was just written, even after an intermediate discussion turn.
    """
    if not history:
        return None
    by_id = {str(c["lobe_id"]): str(c["name"]) for c in (catalog or [])}
    by_name_low = {str(c["name"]).strip().lower(): str(c["lobe_id"]) for c in (catalog or [])}
    for msg in reversed(list(history)[-10:]):
        if not isinstance(msg, dict):
            continue
        if str(msg.get("role") or "").strip().lower() != "assistant":
            continue
        text = str(msg.get("content") or "")
        if not text:
            continue
        for pat in _RECENT_STORED_PATTERNS:
            m = pat.search(text)
            if not m:
                continue
            name = (m.group("name") or "").strip()
            lid = (m.groupdict().get("lid") or "").strip()
            eid = int(m.group("id"))
            if lid and catalog is not None and lid not in by_id:
                lid = ""
            if not lid and name:
                lid = by_name_low.get(name.lower(), "")
            if lid and not name and lid in by_id:
                name = by_id[lid]
            return {"lobe_name": name, "lobe_id": lid, "engram_id": eid}
    return None


_SHORT_ACTION_NUDGE_RE = re.compile(
    r"^(?:那|那你|你|请|快|赶紧|直接|帮我|给我|麻烦|动手|现在|就|倒是|快点|赶紧去|去|还是|那就){0,4}"
    r"(?:修改|改|改一下|改改|改过来|改过去|改吧|改呀|改啊|改掉|更新|更正|修正|调整|移动|移过去|挪过去|迁移|执行|处理|弄一下|操作)"
    r"(?:一下|下|过来|过去|好|掉|吧|啊|呀|呐|嘛|呗|了|好了){0,3}[！!。.~～?？]*$"
)


def _is_short_action_nudge(text: str) -> bool:
    """True for brief imperative nudges ('你倒是修改啊', '帮我改一下') that carry no replacement text."""
    t = re.sub(r"\s+", "", (text or "").strip())
    if not t or len(t) > 24:
        return False
    return bool(_SHORT_ACTION_NUDGE_RE.fullmatch(t))


_EXTERNAL_ARTICLE_LEAD_RE = re.compile(
    r"^(?:请|帮我|帮忙|麻烦)?(?:看下|看一下|看看|阅读|读一下|读下|分析|解读|总结|概括|翻译|点评|评价|解释|梳理)"
    r"(?:这(?:段|篇|个|条)|下面这?(?:段|篇|个|条)?|以下)?(?:观点|文章|内容|文字|段落|报道|帖子|论文|论述|材料)?"
)


def _looks_like_external_article_analysis(text: str) -> bool:
    """
    True when the user pastes an external article / essay / long English passage purely to ask
    the assistant to analyze / summarize / translate it (no explicit storage command and no
    personal/family fact anchor). Prevents `chat` auto-memorize from polluting personal memos.
    """
    t = (text or "").strip()
    if len(t) < 160:
        return False
    first_line = t.splitlines()[0].strip()
    if not (_EXTERNAL_ARTICLE_LEAD_RE.search(first_line) or _has_chat_request_intent(first_line)):
        return False
    if re.search(
        r"(?:记住|记一下|记下来|记录|新增|添加|写入|存入|存到|保存|录入|收录|收藏到|收藏|归档到|放到|记到|帮我记)",
        first_line,
    ):
        return False
    if _CHAT_PERSONAL_FACT_RE.search(first_line) or re.search(r"(?:我爸|我妈|我家|我们家|我老公|我老婆|我儿子|我女儿)", first_line):
        return False
    body = t[len(first_line):].strip() if len(t) > len(first_line) + 40 else t
    ascii_letters = sum(1 for ch in body if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    is_english_heavy = len(body) >= 120 and (ascii_letters / max(1, len(body))) >= 0.40
    is_long_pasted_article = len(body) >= 320 and not _CHAT_PERSONAL_FACT_RE.search(body[:200])
    return is_english_heavy or is_long_pasted_article


def _build_history_digest(
    history: Optional[Sequence[Dict[str, str]]],
    *,
    max_turns: int = _HISTORY_DIGEST_TURNS,
    user_chars: int = _HISTORY_DIGEST_USER_CHARS,
    assistant_chars: int = _HISTORY_DIGEST_ASSISTANT_CHARS,
) -> str:
    """
    Compact digest of the latest dialog turns so BOTH Stage 1 routing and the Stage 2 memory
    composer can tell whether this turn supplements / narrows / corrects something said earlier
    (e.g. turn 1 '我爸的腿上有问题' -> turn 2 '没那么严重，只是轻微的过敏或者是湿疹而已').
    Assistant replies are clipped hard (they run thousands of chars); the user's own wording is
    what decides whether a stored fact changed.
    """
    if not history:
        return ""
    rows: List[str] = []
    for msg in list(history)[-max_turns:]:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role not in ("user", "assistant"):
            continue
        body = re.sub(r"\s+", " ", str(msg.get("content") or "")).strip()
        if not body:
            continue
        cap = user_chars if role == "user" else assistant_chars
        if len(body) > cap:
            if role == "assistant" and cap >= 120 and (
                "原分类" in body[cap - 24 :] or "存储位置：" in body[cap - 24 :]
            ):
                head_n = max(84, cap - 36)
                body = body[:head_n].rstrip() + " … " + body[-36:].lstrip()
            else:
                body = body[:cap] + "…"
        rows.append(f"- {'用户' if role == 'user' else '助手'}：{body}")
    recent_mem = _extract_recent_stored_memory_from_history(history)
    if recent_mem:
        rows.append(
            f"- [前文最近写入记忆] 分类=「{recent_mem['lobe_name']}」, 记忆ID=#{recent_mem['engram_id']}"
        )
    return "\n".join(rows)


# Cues that mark this turn as a refinement of something already said in the dialog.
_FOLLOWUP_SUPPLEMENT_CUES = (
    "没那么", "没有那么", "不是那么", "其实", "实际上", "事实上", "准确来说", "准确地说",
    "确切地说", "严格来说", "严格地说", "应该是", "而已", "仅仅是", "只是轻微", "补充",
    "更正", "纠正", "修正", "说错", "写错", "搞错", "记错", "不太准确", "不准确",
    "夸大", "言重", "严重了", "之前说", "刚才说", "刚刚说", "上一条", "前面说",
    "我说的是", "我是说", "改成", "改为", "换成", "更新为", "变更为", "不再是",
    "已经不是", "最新情况", "忘了说", "漏了说", "漏了一点",
)


def _looks_like_followup_supplement(text: str) -> bool:
    """
    True when this turn reads like a supplement / narrowing / correction of something already
    said earlier in the dialog. Used ONLY to let the Stage-2 memory composer look at the turn
    (together with the dialog digest and the recalled similar memories) — the composer itself
    still decides update / store / skip, so a false positive costs one pass, never a bad write.
    """
    t = (text or "").strip()
    if len(t) < 3 or len(t) > 500:
        return False
    if _is_interrogative(t) or _has_chat_request_intent(t):
        return False
    return any(cue in t for cue in _FOLLOWUP_SUPPLEMENT_CUES)


def _build_recall_context_query(
    source: str,
    hint: str = "",
    history: Optional[Sequence[Dict[str, str]]] = None,
) -> str:
    """
    Query used to look for the memory this message might refine. A short follow-up turn
    ('没那么严重，只是轻微的过敏或者是湿疹而已') shares almost no wording with the memory it
    corrects, so neither the forward probe nor the lexical check would ever surface it from the
    turn alone. The previous user turn and the router's merged-fact hint are prepended, which is
    what lets the composer see `#id` and merge into it instead of writing a contradicting copy.
    """
    parts: List[str] = []
    for msg in reversed(list(history or ())):
        if isinstance(msg, dict) and str(msg.get("role") or "").strip().lower() == "user":
            prev = re.sub(r"\s+", " ", str(msg.get("content") or "")).strip()
            if prev:
                parts.append(prev[:200])
            break
    h = (hint or "").strip()
    s = (source or "").strip()
    if h and h != s:
        parts.append(h[:300])
    parts.append(s)
    return "\n".join(dict.fromkeys(p for p in parts if p))


def _is_destructive_rewrite(old_text: str, new_text: str) -> bool:
    """
    Guard for the composer's `更新 #id` verdict: a genuine supplement keeps what the old memory
    already recorded. If the proposed text is shorter AND drops most of the old memory's
    meaningful terms, it is an overwrite that would lose data, so the caller appends a NEW
    memory instead of rewriting the old one.
    """
    old = strip_unconfirmed_tag(old_text or "").strip()
    new = strip_unconfirmed_tag(new_text or "").strip()
    if not old or not new:
        return not new
    o_terms = _extract_meaningful_terms(old)
    if not o_terms:
        return False
    kept = len(o_terms & _extract_meaningful_terms(new)) / len(o_terms)
    return kept < 0.5 and len(new) < len(old) * 0.9


# --------------------------------------------------------------------------- #
# AI-composed memory storage (记忆整理 + 存储回执)
#
# Storage content is never produced by clause splitting / truncation. Instead the
# FULL user text (plus the similar memories recalled from the target category) is
# handed to the currently loaded model, which decides store / duplicate / skip and
# writes the memory text itself. After writing, the storage result is handed back to
# the model so it can describe what was stored in natural language.
# --------------------------------------------------------------------------- #

MEMORY_COMPOSE_MARK = "【记忆整理任务】"
MOVE_PLAN_MARK = "【记忆迁移规划任务】"
DELETE_PLAN_MARK = "【记忆删除核对规划任务】"
EDIT_LOBE_PLAN_MARK = "【记忆路由编辑规划任务】"
DELETE_LOBE_PLAN_MARK = "【记忆路由删除核对规划任务】"
MERGE_LOBE_PLAN_MARK = "【记忆路由合并规划任务】"
STORE_RECEIPT_MARK = "【记忆存储回执任务】"
SCAN_JUDGE_MARK = "【循环路由·单类命中判定】"
COMPOSE_SOURCE_BEGIN = "<<<用户原文开始>>>"
COMPOSE_SOURCE_END = "<<<用户原文结束>>>"
_SIMILAR_SNIPPET_CHARS = 800

_SCAN_THINKING_LABELS = {
    "off": "不思考",
    "low": "低思考",
    "medium": "中思考",
    "high": "高思考",
}


def _scan_thinking_params(level: Optional[str]) -> Tuple[str, Optional[int], int]:
    """Return `(thinking_level, thinking_budget, max_tokens)` for loop/scan Yes/No probing."""
    lvl = normalize_scan_thinking_level(level)
    if lvl == "off":
        return "off", None, 128
    if lvl == "low":
        return "low", 256, 384
    if lvl == "medium":
        return "medium", 512, 640
    return "high", 1024, 1152


def _parse_scan_yes_no(raw: str) -> bool:
    """Parse a strict Yes/No ('是' / '不是') response from loop/scan category probing."""
    txt = re.sub(r"<think>.*?</think>", "", str(raw or ""), flags=re.DOTALL | re.IGNORECASE).strip()
    if not txt:
        return False
    first_line = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")
    clean = re.sub(r'^[\s「」『』"\'`*•·\-:：()（）\[\]【】]+|[\s。\.！!，,？?；;:："\'`」』）\)]+$', "", first_line)
    low = clean.lower()
    if not clean:
        return False
    # Check negative expressions FIRST because '不是' contains '是'.
    if re.match(r"^(?:不是|否|没有|不包含|不含|不相关|无关|无|no\b|false\b|nope\b|not\b)", low):
        return False
    if re.match(r"^(?:是的|是|有|包含|可能包含|可能|相关|yes\b|true\b)", low):
        return True
    full_low = txt.lower()
    if any(tok in full_low for tok in ("不是", "不包含", "没有相关", "不相关", "无关", "no", "false")):
        return False
    return ("是" in txt) or bool(re.search(r"\b(?:yes|true)\b", full_low))


def _build_scan_judge_prompt(
    user_text: str,
    *,
    lobe_name: str,
    lobe_desc: str,
    num_engrams: int,
    recalled_snippets: Sequence[str] = (),
) -> str:
    """
    Build a focused Yes/No prompt grounded in the category's ACTUAL recalled/sampled
    memories (never relying solely on the category title/description, and omitting
    prior assistant answers to prevent confirmation bias).
    """
    req_excerpt = _build_routing_excerpt(user_text, head_chars=600, tail_chars=260)
    desc_txt = (lobe_desc or "").strip() or "（无简介）"
    if recalled_snippets:
        mem_block = "\n".join(recalled_snippets)
    else:
        mem_block = "（当前未召回到具体片段，请结合挂载记忆与分类信息判断）"
    return (
        f"{SCAN_JUDGE_MARK}\n"
        "请判断下面这个已挂载的记忆分类中，**是否可能包含**与用户问题相关的记忆内容。\n"
        f"- 分类名称：{lobe_name}（共 {int(num_engrams)} 条记忆）\n"
        f"- 分类简介（仅辅助参考，分类里可能混存其他主题）：{desc_txt}\n\n"
        f"【本分类实际记忆内容（最重要依据，请逐条核对）】\n{mem_block}\n\n"
        f"【用户当前问题】\n{req_excerpt}\n\n"
        "【判定铁律】\n"
        "1. **以【本分类实际记忆内容】为第一依据**，绝不要仅因分类标题或简介示例不符就否定！\n"
        "2. 只要实际记忆中任意一条与用户问题在内容、网址/域名、邮箱、实体或语义上相关"
        "（例如用户问「书签」，记忆中存有多个网址/工具链接清单，即使未出现「书签」二字），必须回答「是」。\n"
        "3. 若所有实际记忆都与用户问题明显无关，回答「不是」。\n"
        "4. **最终只输出「是」或「不是」**，不要输出任何多余文字。"
    )


def _stage_thinking_policy(thinking_level: Optional[str]) -> Tuple[str, Optional[int]]:
    """
    Bounded thinking for internal helper passes (routing / memory composing).

    Only `off` — which the user picks explicitly — means zero chain of thought.
    `low` (the UI default) keeps a small budget: with no budget at all a 4B-class
    router had to emit its action token cold, and a development note that merely
    *mentions* removing a path came out as `delete_memory`. 96 tokens is enough to
    separate "this text talks about deleting" from "this text asks me to delete",
    and still an order of magnitude below a full CoT pass.
    """
    lvl = (thinking_level or "low").strip().lower()
    if lvl == "off":
        return "off", None
    if lvl == "low":
        return "low", 96
    if lvl == "medium":
        return "low", 160
    return "low", 280


def _compose_max_tokens(source: str) -> int:
    """Generous output budget so the AI never has to cut a long multi-item input short."""
    return max(384, min(4096, int(len(source or "") * 1.3) + 256))


def _build_memory_compose_prompt(
    source_text: str,
    *,
    mode: str,
    lobe_name: str,
    lobe_desc: str,
    similar_rows: Sequence[Dict[str, Any]],
    hint: str = "",
    history_digest: str = "",
) -> str:
    """
    Prompt the loaded model to turn the user's full original text into the memory text to store.
    `mode="add"`: the user wants it stored; `mode="chat"`: extract only the facts worth remembering
    from a conversational message (questions are not stored).
    """
    if similar_rows:
        sim_lines = []
        for r in similar_rows:
            txt = strip_unconfirmed_tag(str(r.get("raw_text") or "")).strip()
            if len(txt) > _SIMILAR_SNIPPET_CHARS:
                txt = txt[:_SIMILAR_SNIPPET_CHARS] + "…"
            if r.get("_cross_lobe") and r.get("_lobe_name"):
                sim_lines.append(f"- [已有分类「{r['_lobe_name']}」] #{r['engram_id']}：{txt}")
            else:
                sim_lines.append(f"- #{r['engram_id']}：{txt}")
        sim_block = "\n".join(sim_lines)
    else:
        sim_block = "（检索未找到相关的已有记忆）"
    if mode == "chat":
        task = (
            "用户在对话中发来一段话。请只提取其中值得长期记住的个人/家庭/项目事实、偏好、计划、待办、具体需求与候选方案；"
            "提问、寒暄、求建议的部分不要存。若整段话没有任何值得记住的信息，第一行输出「不存储」。"
        )
    else:
        task = "用户要求把下面这段内容存入记忆。请完整理解全文后，重新整理出要存储的记忆正文。"
    hint_block = f"【路由阶段给出的参考摘要（可能不完整，仅供参考，以原文为准）】\n{hint.strip()}\n\n" if hint.strip() else ""
    hist_block = (
        "【前文对话（最近几轮，用于判断本轮是否在补全/更正已有记忆）】\n"
        f"{history_digest.strip()}\n\n"
        if history_digest.strip()
        else ""
    )
    return (
        f"{MEMORY_COMPOSE_MARK}\n"
        "你是 NeuroQwen 的记忆整理器。\n"
        f"{task}\n\n"
        "【整理要求】\n"
        "1. 通读全文，覆盖全部要点：多条内容（如多个书签/链接/条目）必须逐条保留，绝不能只保留第一句或开头部分；\n"
        "2. 原样保留所有专有名词、数字、金额、日期、网址链接、型号、人名与关键结论；\n"
        "3. 去掉「帮我存到 xx 分类」「记住」之类的存储指令、寒暄以及复制界面卡片带入的元信息（如 `#编号 · 🕒 时间`、`✏️ 修改`、`🗑️ 删除`、`距今…槽位…鲜活度`），用客观、简洁、可独立阅读的陈述句书写；\n"
        "4. 只写原文中确有的信息，不要编造或补充原文没有的内容；\n"
        "5. 与下方已有相似记忆对比（包括目标分类与其他已有分类中召回的记忆）：若新内容已被某条已有记忆完整包含、没有任何新信息，第一行输出「重复 #编号」（若来自其他分类可写「重复 「分类名」 #编号」），不要再输出正文。\n"
        "6. 主动识别「补全/更正」（极其重要，仅限同分类已有记忆，不要跨分类更新 `[已有分类「...」]` 条目）：若本轮内容讲的是下方某条同分类已有记忆 #编号 的**同一件事**，"
        "并且补充了新细节、缩小了范围、更正了夸大或推翻了旧说法（结合【前文对话】判断，例：已有记忆「父亲腿上有问题」"
        "+ 本轮「没那么严重，只是轻微的过敏或者是湿疹而已」），**不要新建一条记忆、也不要判为重复或不存储**，"
        "而要第一行输出「更新 #编号」，第二行起写出**合并后的完整记忆正文**：保留旧记忆中仍然成立的信息"
        "（人物、计划、具体要求、金额、日期等），只把被更正的部分替换为最新说法，并补上本轮新增的细节；"
        "严禁只写本轮这一句而丢掉旧记忆已有的内容。若讲的是不同的人/物/项目，则不要更新，照常输出「存储」。\n\n"
        "【输出格式（不要输出 JSON，不要解释）】\n"
        "第一行：「存储」或「更新 #编号」或「重复 #编号」" + ("或「不存储」" if mode == "chat" else "") + "\n"
        "第二行起（「存储」与「更新 #编号」时必填）：整理后 / 合并后的记忆正文\n\n"
        f"【目标记忆分类】{lobe_name}" + (f"（{lobe_desc[:120]}）" if lobe_desc else "") + "\n\n"
        f"【已检索到的相似已有记忆（含目标分类及跨分类查重结果）】\n{sim_block}\n\n"
        f"{hist_block}"
        f"{hint_block}"
        f"【用户原文】\n{COMPOSE_SOURCE_BEGIN}\n{(source_text or '').strip()}\n{COMPOSE_SOURCE_END}"
    )


# The verdict word must stand alone (end of line, whitespace, ':', '#', or a closing bracket follows),
# so content that merely starts with e.g. "存储在…" is never misread as a verdict.
_COMPOSE_VERDICT_RE = re.compile(
    r"^\s*[【\[(（]?\s*(不存储|无需存储|存储|重复|更新|补全更新|STORE|DUPLICATE|SKIP|UPDATE)(?=$|[\s:：#＃】\])）])"
    r"\s*[】\])）]?\s*(?:[:：]?\s*[#＃]\s*(\d+))?\s*[:：]?\s*",
    re.IGNORECASE,
)


def _parse_memory_compose_output(raw: str, similar_ids: Sequence[int]) -> Dict[str, Any]:
    """
    Parse the composer output into
    `{"verdict": store|update|duplicate|skip, "duplicate_of": id, "update_of": id, "content": str}`.
    Unparseable verdict lines default to `store` with the whole output as the memory text.
    An `update` / `duplicate` verdict pointing at an id that was NOT recalled from the target
    category is downgraded to `store`, so a stray id can never rewrite an unrelated memory.
    """
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    if not text:
        return {"verdict": "store", "duplicate_of": None, "update_of": None, "content": ""}
    lines = text.splitlines()
    first = lines[0]
    rest = "\n".join(lines[1:]).strip()
    m = _COMPOSE_VERDICT_RE.match(first)
    if not m:
        return {"verdict": "store", "duplicate_of": None, "update_of": None, "content": text}
    word = m.group(1).upper()
    inline = first[m.end():].strip()
    if word in ("更新", "补全更新", "UPDATE"):
        upd_id = int(m.group(2)) if m.group(2) else None
        if upd_id is None:
            m_id = re.search(r"#\s*(\d+)", first)
            upd_id = int(m_id.group(1)) if m_id else None
        valid = {int(x) for x in similar_ids}
        content = "\n".join(x for x in (inline, rest) if x).strip()
        if upd_id is None and len(valid) == 1:
            upd_id = next(iter(valid))
        if upd_id is not None and upd_id in valid and content:
            return {"verdict": "update", "duplicate_of": None, "update_of": upd_id, "content": content}
        # No identifiable target memory (or no merged text): append instead of rewriting.
        return {"verdict": "store", "duplicate_of": None, "update_of": None, "content": content}
    if word in ("重复", "DUPLICATE"):
        dup_id = int(m.group(2)) if m.group(2) else None
        if dup_id is None:
            m_id = re.search(r"[#＃]\s*(\d+)", first)
            dup_id = int(m_id.group(1)) if m_id else None
        m_lobe = re.search(r"「([^」]{1,40})」", first)
        dup_lobe_name = m_lobe.group(1).strip() if m_lobe else ""
        valid = {int(x) for x in similar_ids}
        if dup_id is not None and dup_id in valid:
            out_dup: Dict[str, Any] = {"verdict": "duplicate", "duplicate_of": dup_id, "update_of": None, "content": rest}
            if dup_lobe_name:
                out_dup["duplicate_lobe_name"] = dup_lobe_name
            return out_dup
        if dup_id is None and len(valid) == 1:
            out_dup = {"verdict": "duplicate", "duplicate_of": next(iter(valid)), "update_of": None, "content": rest}
            if dup_lobe_name:
                out_dup["duplicate_lobe_name"] = dup_lobe_name
            return out_dup
        # A duplicate claim that points at no recalled memory is not trusted: store instead.
        return {"verdict": "store", "duplicate_of": None, "update_of": None, "content": rest or inline}
    if word in ("不存储", "无需存储", "SKIP"):
        return {"verdict": "skip", "duplicate_of": None, "update_of": None, "content": ""}
    content = "\n".join(x for x in (inline, rest) if x).strip()
    return {"verdict": "store", "duplicate_of": None, "update_of": None, "content": content}


def _build_move_plan_prompt(
    user_text: str,
    *,
    history_digest: str,
    catalog: Sequence[Dict[str, Any]],
    other_model_lobes: Sequence[Dict[str, Any]],
    current_model_name: str,
    candidate_engrams_by_lobe: Sequence[Tuple[str, str, Sequence[Dict[str, Any]]]],
    stage1_hint: Dict[str, Any],
    all_engram_ids_by_lobe: Optional[Dict[str, List[int]]] = None,
) -> str:
    """
    Build the Stage-2 AI Move Planner prompt.
    All migration decisions (whether to move at all, which source lobe & engram IDs or entire
    source category to move/merge, whether to delete the emptied source category after merging,
    and whether to move into an existing category or create a new category) are made 100% by the AI.
    """
    if catalog:
        cat_block = "\n".join(
            f"- lobe_id={c['lobe_id']} | 名称={c['name']} | "
            f"类型={'项目记忆(项目名=' + str(c['project_name']) + ')' if c.get('project_name') else '通用记忆'} | "
            f"条数={c['num_engrams']} | 简介={c['description'] or '(无简介)'}"
            for c in catalog
        )
    else:
        cat_block = f"(当前模型「{current_model_name}」下无任何全局记忆分类)"

    other_block = ""
    if other_model_lobes:
        other_lines = "\n".join(
            f"- 名称={o['name']} | 绑定模型={o['model_name']}（与当前模型「{current_model_name}」不同，不可直接操作）"
            for o in other_model_lobes
        )
        other_block = f"【其他模型下的全局记忆分类（仅作排查参考，不可直接迁移）】\n{other_lines}\n\n"

    id_map = all_engram_ids_by_lobe or {}
    if candidate_engrams_by_lobe:
        cand_parts: List[str] = []
        for lid, lname, rows in candidate_engrams_by_lobe:
            full_ids = id_map.get(lid)
            if full_ids is None:
                full_ids = sorted(int(r["engram_id"]) for r in rows)
            total_cnt = len(full_ids)
            if not rows and total_cnt == 0:
                cand_parts.append(
                    f"分类「{lname}」（lobe_id={lid} · 当前共 0 条现存记忆）：\n  （当前分类已空，无待迁移记忆条目）"
                )
                continue
            if not rows:
                continue
            ids_preview = ", ".join(f"#{eid}" for eid in full_ids[:30])
            if len(full_ids) > 30:
                ids_preview += f" … 等共 {total_cnt} 条"
            shown_note = f"，下方展示最近 {len(rows)} 条" if len(rows) < total_cnt else ""
            row_lines = []
            for r in rows:
                txt = strip_unconfirmed_tag(str(r.get("raw_text") or "")).strip().replace("\n", " / ")
                if len(txt) > 220:
                    txt = txt[:220] + "…"
                row_lines.append(f"  - #{r['engram_id']}: {txt}")
            cand_parts.append(
                f"分类「{lname}」（lobe_id={lid} · 当前共 {total_cnt} 条现存记忆 · 现有编号=[{ids_preview}]{shown_note}）：\n"
                + "\n".join(row_lines)
            )
        cand_block = "\n".join(cand_parts) if cand_parts else "（当前模型各全局分类下暂无记忆条目）"
    else:
        cand_block = "（当前模型各全局分类下暂无记忆条目）"

    hist_block = (
        f"【前文对话】\n{history_digest.strip()}\n\n"
        if history_digest.strip()
        else ""
    )
    hint_json = json.dumps(stage1_hint, ensure_ascii=False)
    return (
        f"{MOVE_PLAN_MARK}\n"
        "你是 NeuroQwen 的 AI 记忆迁移规划器。请严格基于用户当前请求、前文对话与实际记忆库内容，给出精准的迁移执行 JSON（只输出一个合法 JSON 对象，不要输出任何额外文字；思考时直接核对下方目录与候选记忆编号，切勿逐条复述规则）。\n\n"
        "【核心规则】\n"
        "1. **以用户当前最新指令为准（明确要移出/单建分类/整类合并/全部迁移即执行 `confirm_move: true`）**：\n"
        "   - 只要用户当前明确要求把已有记忆**移出/拿出来/移动过去/全部迁移过去/单独创建新分类存放/重新归类/更换分类/将两个记忆分类合并**（例如「把它拿出来，单独创建一个分类」「创建新分类，移动过去」「把 #6 移到专门的书签分类」「把这两个的记忆合并 A B」「全部迁移过去」），**必须设 `confirm_move: true`**！\n"
        "   - 用户的当前最新指令永远优先于前文旧消息或助手之前的回复：**严禁**以「这是复制不是移动」「原分类会丢失」「与前文存一下冲突」为由拒绝或反问用户！\n"
        "   - **仅在以下两种情况**才设 `confirm_move: false`（并在 `cancel_reply` 中简明说明原因）：\n"
        "     (a) 用户当前根本没有要求移动、合并分类或单独建类存放（例如只是在说「有重复的」「在 XX 原来有重复的」或普通问答）；\n"
        "     (b) 要移动的原分类不在【当前模型全局记忆分类目录】中（例如位于【其他模型下的全局记忆分类】下）。\n"
        "2. **精准区分「指定条目移动」与「整类全量迁移 / 记忆分类合并」**：\n"
        "   - `source_lobe_id` 必须是【当前模型全局记忆分类目录】中真实存在的被迁出原分类 `lobe_id`；\n"
        "   - **记忆分类合并 / 整类全量迁移**：当用户要求**把两个记忆分类合并**（如「把这两个的记忆合并 A B」「把 A 合并到 B 上面」），或要求把原分类中的记忆**全部迁移过去 / 剩余全部移过去**（如「全部迁移过去」「把 A 下的所有记忆移到 B」）时：\n"
        "     * 必须设 `\"move_all_from_source\": true`（系统会自动一次性完整迁出 `source_lobe_id` 下的**全部现存记忆**并自动去重，无需受限于预览条数，`source_engram_ids` 填现有编号或 `[]` 均可）；\n"
        "     * 若用户意图是**合并两个分类**（含前文正在合并两个分类、本轮接着说「全部迁移过去」继续完成合并，或明确要求合并后删掉旧分类），设 `\"delete_source_lobe\": true`（原分类记忆全部迁空后自动移除空的冗余原分类）；若仅迁移全部记忆但需保留空分类，则设 `\"delete_source_lobe\": false`；\n"
        "     * **合并方向**：若用户指明了方向（如「把 A 合并到 B」「从 A 移到 B」），A 为 `source_lobe_id`、B 为 `dest_lobe_id`；若仅并列给出两个分类（如「把这两个的记忆合并\\nA\\nB」），默认将**第一个分类 A** 作为 `source_lobe_id`、**第二个分类 B** 作为 `dest_lobe_id`（若其中仅有一个为已绑定项目的「项目记忆」，则优先保留该项目记忆分类作为 `dest_lobe_id`）。\n"
        "   - **指定单条/多条记忆移动**：当用户只要求移动特定某条或某几条记忆（如「把刚才那条移到 XX」「把 #6 移到书签」「把它拿出来，单独创建一个分类」）时，必须设 `\"move_all_from_source\": false` 且 `\"delete_source_lobe\": false`，并在 `source_engram_ids` 中填入【候选源记忆列表】对应原分类 `现有编号` 中真实存在的整数编号（前文已移走删除的旧编号切勿再填）。\n"
        "3. **自主判别目标位置（已有分类 vs 创建新分类）**：\n"
        "   - 若目录中存在除 `source_lobe_id` 之外、主题真正对口或用户明确指定的目标分类，将其精确 `lobe_id` 填入 `dest_lobe_id`，`new_lobe_name` 留空 `\"\"`；\n"
        "   - 若目录中没有真正对口的目标分类，或用户明确要求单独创建新分类，将 `dest_lobe_id` 留空 `\"\"`，并给出准确简洁的 `new_lobe_name` 与 `new_lobe_description`（60~140 字）；\n"
        "   - `dest_lobe_id` **绝不能**等于 `source_lobe_id`。\n\n"
        "【正反例参考】\n"
        '- 正例1（用户说「把它拿出来，单独创建一个分类」或「创建新分类，移动过去」）：{"confirm_move":true,"reason":"用户明确要求将原分类中的 #6 移出并新建专属分类存放","source_lobe_id":"v9lobe_misc","source_engram_ids":[6],"move_all_from_source":false,"delete_source_lobe":false,"dest_lobe_id":"","new_lobe_name":"个人书签与工具收藏","new_lobe_description":"专门收藏用户保存的常用网站书签、在线工具与资源链接。","cancel_reply":""}\n'
        '- 正例2（用户说「把这两个的记忆合并 neuroqwen-memory neuroqwen_v9」或前文合并剩余后说「全部迁移过去」）：{"confirm_move":true,"reason":"用户明确要求将 neuroqwen-memory 分类合并至 neuroqwen_v9，需整类全量迁出并在清空后移除原冗余分类","source_lobe_id":"v9lobe_5642efe0","source_engram_ids":[],"move_all_from_source":true,"delete_source_lobe":true,"dest_lobe_id":"v9lobe_60b4c23f","new_lobe_name":"","new_lobe_description":"","cancel_reply":""}\n'
        '- 反例（用户只说「在原分类里原来有重复的」）：{"confirm_move":false,"reason":"用户仅在反馈存在重复记录，未要求反向迁移","source_lobe_id":"","source_engram_ids":[],"move_all_from_source":false,"delete_source_lobe":false,"dest_lobe_id":"","new_lobe_name":"","new_lobe_description":"","cancel_reply":"您是在指出原分类存在重复记录，未执行迁移操作。如需删除重复项请直接说明。"}\n\n'
        f"【当前运行的底座模型】{current_model_name}\n\n"
        f"【当前模型全局记忆分类目录】\n{cat_block}\n\n"
        f"{other_block}"
        f"【候选源记忆列表】\n{cand_block}\n\n"
        f"【阶段 1 初步路由参考】\n{hint_json}\n\n"
        f"{hist_block}"
        f"【用户当前请求】\n{(user_text or '').strip()}\n\n"
        "【输出 JSON】\n"
        '{"confirm_move":true,"reason":"","source_lobe_id":"","source_engram_ids":[],"move_all_from_source":false,"delete_source_lobe":false,"dest_lobe_id":"","new_lobe_name":"","new_lobe_description":"","cancel_reply":""}'
    )


def _fmt_age_zh(ts: float, now: float) -> str:
    if not ts or ts <= 0:
        return "时间未知"
    diff = max(0.0, float(now) - float(ts))
    if diff < 120:
        return "刚刚"
    if diff < 3600:
        return f"{int(diff // 60)}分钟前"
    if diff < 86400:
        return f"{int(diff // 3600)}小时前"
    return f"{int(diff // 86400)}天前"


def _build_delete_plan_prompt(
    user_text: str,
    *,
    lobe_id: str,
    lobe_name: str,
    lobe_desc: str,
    rows: Sequence[Dict[str, Any]],
    total_count: int,
    now_ts: float,
    history_digest: str,
    stage1_hint: Dict[str, Any],
) -> str:
    """
    Stage-2 AI Delete Planner prompt: presents EVERY actual engram in the target category
    with exact `#id`, creation/update timestamps, relative age, and full/bounded text so
    deletion/cleanup decisions (single, batch, or safe cancel+clarify) are verified against
    real DB contents instead of blindly trusting a Stage-1 capsule snippet guess.
    """
    now_str = _iso_ts(now_ts)
    if rows:
        item_lines: List[str] = []
        for r in rows:
            eid = int(r["engram_id"])
            c_ts = float(r.get("created_at") or 0.0)
            u_ts = float(r.get("updated_at") or c_ts)
            c_str = _iso_ts(c_ts) if c_ts > 0 else "未知"
            u_str = _iso_ts(u_ts) if u_ts > 0 else c_str
            age = _fmt_age_zh(u_ts or c_ts, now_ts)
            txt = strip_unconfirmed_tag(str(r.get("raw_text") or "")).strip().replace("\n", " / ")
            if len(txt) > 320:
                txt = txt[:320] + "…"
            item_lines.append(
                f"  - #{eid} | 创建={c_str} | 更新={u_str} ({age}) | 内容：{txt}"
            )
        rows_block = "\n".join(item_lines)
        shown_note = f"（共 {total_count} 条，以下按时间从旧到新展示 {len(rows)} 条）"
    else:
        rows_block = "  （当前分类没有任何记忆条目）"
        shown_note = "（共 0 条）"

    hist_block = (
        f"【前文对话】\n{history_digest.strip()}\n\n"
        if history_digest.strip()
        else ""
    )
    hint_json = json.dumps(stage1_hint, ensure_ascii=False)
    return (
        f"{DELETE_PLAN_MARK}\n"
        "你是 NeuroQwen 记忆删除核对规划器。只输出一个合法 JSON 对象，不要输出任何额外文字。\n"
        "你的职责：在真正执行不可逆删除之前，逐条核对目标分类里的**全部真实记忆内容与时间戳**，精准判断应该删除哪几条，或为了防误删而拒绝并列出候选请用户确认。\n\n"
        "【核心铁律】\n"
        "1. **严格核对真实内容与时间**：\n"
        "   - 只能从下方【分类现存全部记忆】中选择真实存在的整数编号填入 `delete_engram_ids`（支持单条如 `[0]`，也支持批量清理如 `[0, 2, 5]`）；\n"
        "   - **严禁误删**：绝不能仅因为某条记录的字面重复了用户的话就误删，也绝不能忽略用户真正想清理的旧历史记录；\n"
        "   - 请仔细比对【当前时间】、各条记忆的【创建时间/更新时间/距今时长】以及【内容语义】来判断是否符合用户的清理/删除条件。\n"
        "2. **何时执行 (`confirm_delete: true`) vs 何时暂停请用户确认 (`confirm_delete: false`)**：\n"
        "   - 若分类中明确存在符合用户删除/清理条件的记录（例如明确指定的主题/事件、明显过期的旧历史任务、前文刚明确指出的错误/重复记录），设 `confirm_delete: true` 并把所有应删编号填入 `delete_engram_ids`；\n"
        "   - 若分类中没有任何记录符合条件，或者多条记录都很新/均为未完成的重要待办、无法准确界定用户口中「旧的/不需要的」具体指哪几条（存在误删重要记忆风险），**必须设 `confirm_delete: false`**、`delete_engram_ids: []`，并在 `cancel_reply` 中清晰列出当前分类里各条记忆的 `#编号`、时间与简短摘要，请用户直接回复要删除的 `#编号`（例如「删除 #0」）。\n\n"
        f"【当前时间】{now_str}\n"
        f"【目标记忆分类】名称=「{lobe_name}」 | lobe_id={lobe_id} | 简介={lobe_desc or '(无简介)'}\n"
        f"【分类现存全部记忆】{shown_note}\n{rows_block}\n\n"
        f"【阶段 1 初步路由参考（仅供参考，可能未看到全部记忆，请以本页完整列表为准）】\n{hint_json}\n\n"
        f"{hist_block}"
        f"【用户当前请求】\n{(user_text or '').strip()}\n\n"
        "【输出 JSON】\n"
        '{"confirm_delete":true,"reason":"","delete_engram_ids":[],"cancel_reply":""}'
    )


def _format_route_catalog_and_samples(
    catalog: Sequence[Dict[str, Any]],
    other_model_lobes: Sequence[Dict[str, Any]],
    candidate_engrams_by_lobe: Sequence[Tuple[str, str, int, Sequence[Dict[str, Any]]]],
) -> Tuple[str, str, str]:
    """Format live global catalog, other-model lobes, and bounded candidate memory previews for Stage-2 route planners."""
    if catalog:
        cat_lines: List[str] = []
        for c in catalog:
            proj = c.get("project_name") or ""
            kind = f"项目记忆({proj})" if proj else "全局记忆"
            kb = c.get("kv_bits")
            mode_s = f"{c.get('index_mode', '')}({kb}-bit)" if c.get("index_mode") == "kv_budget" and kb else str(c.get("index_mode", ""))
            cat_lines.append(
                f"- lobe_id={c['lobe_id']} | 名称=「{c['name']}」 | 类型={kind} | 架构={mode_s} | "
                f"记忆数={c['num_engrams']} | 简介={c['description'] or '(无简介)'}"
            )
        cat_block = "\n".join(cat_lines)
    else:
        cat_block = "(当前模型下无全局记忆路由)"

    other_block = ""
    if other_model_lobes:
        o_lines = [
            f"- lobe_id={o['lobe_id']} | 名称=「{o['name']}」 | 绑定模型={o['model_name']}"
            for o in other_model_lobes
        ]
        other_block = (
            "【其他底座模型下的记忆路由（当前未加载，严禁作为操作目标；若用户提及这些路由请说明需先切换对应模型）】\n"
            + "\n".join(o_lines)
            + "\n\n"
        )

    sample_lines: List[str] = []
    for lid, lname, total_n, rows in candidate_engrams_by_lobe:
        sample_lines.append(f"### 候选路由「{lname}」(lobe_id={lid}，共 {total_n} 条记忆)：")
        if not rows:
            sample_lines.append("  （当前无记忆条目）")
        else:
            for r in rows:
                txt = strip_unconfirmed_tag(str(r.get("raw_text") or "")).strip().replace("\n", " / ")
                if len(txt) > 180:
                    txt = txt[:180] + "…"
                sample_lines.append(f"  - #{r['engram_id']}：{txt}")
            if total_n > len(rows):
                sample_lines.append(f"  - …（共 {total_n} 条，仅展示前 {len(rows)} 条预览）")
    sample_block = "\n".join(sample_lines) if sample_lines else "(无候选路由预览)"
    return cat_block, other_block, sample_block


def _build_edit_lobe_plan_prompt(
    user_text: str,
    *,
    history_digest: str,
    catalog: Sequence[Dict[str, Any]],
    other_model_lobes: Sequence[Dict[str, Any]],
    current_model_name: str,
    candidate_engrams_by_lobe: Sequence[Tuple[str, str, int, Sequence[Dict[str, Any]]]],
    stage1_hint: Dict[str, Any],
) -> str:
    """Stage-2 AI Route Edit Planner: verify target route & compute exact new name and/or description."""
    cat_block, other_block, sample_block = _format_route_catalog_and_samples(
        catalog, other_model_lobes, candidate_engrams_by_lobe
    )
    hist_block = f"【前文对话】\n{history_digest.strip()}\n\n" if history_digest.strip() else ""
    hint_json = json.dumps(stage1_hint, ensure_ascii=False)
    return (
        f"{EDIT_LOBE_PLAN_MARK}\n"
        "你是 NeuroQwen 记忆路由编辑规划器。只输出一个合法 JSON 对象，不要输出任何额外文字。\n"
        "你的职责：核对当前全局记忆路由目录、候选路由的现有名称/简介及其中存放的记忆内容，精准决定是否执行记忆路由编辑（重命名路由标题、修改/补充/重写路由简介）。\n\n"
        "【核心规则】\n"
        "1. **意图核查**：\n"
        "   - 只有当用户明确要求**重命名某个记忆路由/分类**或**修改/更新/补充/重写其简介描述**时，设 `confirm_edit: true`；\n"
        "   - 若用户只是询问路由简介、讨论命名想法、或实际想修改的是分类内的某条具体记忆正文（而不是路由本身的标题/简介），或目标路由不明确/不存在于当前模型下，设 `confirm_edit: false`，并在 `cancel_reply` 中清晰说明原因或列出候选路由请用户确认。\n"
        "2. **精准字段输出**：\n"
        "   - `target_lobe_id` 必须是上方【当前模型全局记忆路由目录】中真实存在的精确 `lobe_id`；\n"
        "   - `new_name`：仅当用户要求重命名时填写新名称（简洁明确，不带书名号或多余引号）；若用户只改简介不改名，必须留空 `\"\"`；\n"
        "   - `new_description`：仅当用户要求修改/补充/重写简介时填写新的完整简介（60~260 字，若用户要求「补充」某项说明请把原有简介与新增说明自然融合为完整简介；若用户要求根据内容重写简介，请结合下方【候选路由记忆预览】撰写准确简介）；若用户只改名不改简介，必须留空 `\"\"`；\n"
        "   - 严禁编造不存在的 `lobe_id`，严禁将路由改名成目录中已存在的另一个路由名称。\n\n"
        "【正反例参考】\n"
        '- 正例1（仅重命名）：{"confirm_edit":true,"reason":"用户明确要求将旧分类重命名为后端架构设计","target_lobe_id":"v9lobe_arch","new_name":"后端架构设计","new_description":"","cancel_reply":""}\n'
        '- 正例2（重命名 + 修改简介）：{"confirm_edit":true,"reason":"用户要求重命名并更新路由简介以涵盖部署脚本","target_lobe_id":"v9lobe_ops","new_name":"运维与部署手册","new_description":"记录服务器环境配置、Docker/CI 部署脚本、故障排查步骤与线上变更规范。","cancel_reply":""}\n'
        '- 反例（目标模糊）：{"confirm_edit":false,"reason":"用户未指明要修改哪个记忆路由的简介","target_lobe_id":"","new_name":"","new_description":"","cancel_reply":"请指明需要重命名或修改简介的具体记忆路由名称。"}\n\n'
        f"【当前运行的底座模型】{current_model_name}\n\n"
        f"【当前模型全局记忆路由目录】\n{cat_block}\n\n"
        f"{other_block}"
        f"【候选路由记忆预览】\n{sample_block}\n\n"
        f"【阶段 1 初步路由参考】\n{hint_json}\n\n"
        f"{hist_block}"
        f"【用户当前请求】\n{(user_text or '').strip()}\n\n"
        "【输出 JSON】\n"
        '{"confirm_edit":true,"reason":"","target_lobe_id":"","new_name":"","new_description":"","cancel_reply":""}'
    )


def _build_delete_lobe_plan_prompt(
    user_text: str,
    *,
    history_digest: str,
    catalog: Sequence[Dict[str, Any]],
    other_model_lobes: Sequence[Dict[str, Any]],
    current_model_name: str,
    candidate_engrams_by_lobe: Sequence[Tuple[str, str, int, Sequence[Dict[str, Any]]]],
    stage1_hint: Dict[str, Any],
) -> str:
    """Stage-2 AI Route Deletion Planner: high-risk verification before deleting entire route(s) & KV Cache."""
    cat_block, other_block, sample_block = _format_route_catalog_and_samples(
        catalog, other_model_lobes, candidate_engrams_by_lobe
    )
    hist_block = f"【前文对话】\n{history_digest.strip()}\n\n" if history_digest.strip() else ""
    hint_json = json.dumps(stage1_hint, ensure_ascii=False)
    return (
        f"{DELETE_LOBE_PLAN_MARK}\n"
        "你是 NeuroQwen 记忆路由删除核对规划器。只输出一个合法 JSON 对象，不要输出任何额外文字。\n"
        "你的职责：在执行不可逆的整路由物理删除（会彻底删除路由目录、全部记忆原文、KV Cache/索引与感知胶囊）之前，严格核对用户意图与目标记忆路由。\n\n"
        "【核心铁律】\n"
        "1. **严防误删**：\n"
        "   - 只有当用户**明确要求删除某个（或明确列举的多个）记忆路由/记忆分类本身**时，才设 `confirm_delete_lobe: true` 并把精确 `lobe_id` 填入 `target_lobe_ids`；\n"
        "   - 若用户实际只想删除分类里的某一条/某几条记忆（而非删掉整个路由），或用户只是抱怨/询问是否该删、或措辞含糊无法唯一确定是哪个路由、或目标路由属于其他模型，**必须设 `confirm_delete_lobe: false`**、`target_lobe_ids: []`，并在 `cancel_reply` 中清晰列出候选路由的名称、ID 与记忆条数请用户确认；\n"
        "   - `target_lobe_ids` 只能包含下方【当前模型全局记忆路由目录】中真实存在的 `lobe_id`。\n\n"
        "【正反例参考】\n"
        '- 正例（明确删除指定路由）：{"confirm_delete_lobe":true,"reason":"用户明确要求彻底删除临时测试路由","target_lobe_ids":["v9lobe_tmp01"],"cancel_reply":""}\n'
        '- 反例（目标含糊）：{"confirm_delete_lobe":false,"reason":"用户未指明具体要删除哪个不用的路由","target_lobe_ids":[],"cancel_reply":"删除整个记忆路由不可恢复，请明确指明要删除的路由名称（当前目录包含：…）。"}\n\n'
        f"【当前运行的底座模型】{current_model_name}\n\n"
        f"【当前模型全局记忆路由目录】\n{cat_block}\n\n"
        f"{other_block}"
        f"【候选路由记忆预览】\n{sample_block}\n\n"
        f"【阶段 1 初步路由参考】\n{hint_json}\n\n"
        f"{hist_block}"
        f"【用户当前请求】\n{(user_text or '').strip()}\n\n"
        "【输出 JSON】\n"
        '{"confirm_delete_lobe":true,"reason":"","target_lobe_ids":[],"cancel_reply":""}'
    )


def _build_merge_lobe_plan_prompt(
    user_text: str,
    *,
    history_digest: str,
    catalog: Sequence[Dict[str, Any]],
    other_model_lobes: Sequence[Dict[str, Any]],
    current_model_name: str,
    candidate_engrams_by_lobe: Sequence[Tuple[str, str, int, Sequence[Dict[str, Any]]]],
    stage1_hint: Dict[str, Any],
) -> str:
    """Stage-2 AI Route Merge Planner: verify source route(s) -> destination route direct KV Cache merge."""
    cat_block, other_block, sample_block = _format_route_catalog_and_samples(
        catalog, other_model_lobes, candidate_engrams_by_lobe
    )
    hist_block = f"【前文对话】\n{history_digest.strip()}\n\n" if history_digest.strip() else ""
    hint_json = json.dumps(stage1_hint, ensure_ascii=False)
    return (
        f"{MERGE_LOBE_PLAN_MARK}\n"
        "你是 NeuroQwen 记忆路由合并规划器。只输出一个合法 JSON 对象，不要输出任何额外文字。\n"
        "你的职责：核对当前模型下的全部全局记忆路由与内容，精准决定是否执行记忆路由合并。\n"
        "【系统执行机制说明】确认合并后，系统会将 `source_lobe_ids` 中每个源路由的全部数据与 KV Cache / 索引**零遗漏地直接迁移合并**到 `dest_lobe_id` 的 KV Cache / 索引上，随后**彻底删除旧源路由及其旧的 KV Cache**。\n\n"
        "【核心规则】\n"
        "1. **意图与方向核对**：\n"
        "   - 只有当用户明确要求将某个（或多个）记忆路由合并到另一个记忆路由时，设 `confirm_merge: true`；\n"
        "   - 明确区分合并方向：\n"
        "     * 「把 A 合并到 B」「把 A 并入 B」「将 A 和 B 合并，保留 B」→ `source_lobe_ids: [A]`，`dest_lobe_id: B`；\n"
        "     * 「把 A、B 都合到 C」→ `source_lobe_ids: [A, B]`，`dest_lobe_id: C`；\n"
        "     * 「把这两个路由合并 A B」未明确保留哪一个时，若名称/语义有明确主次（如新版/主库 vs 旧版/临时库）以主库为 `dest_lobe_id`，否则以第二个为 `dest_lobe_id`、第一个为 `source_lobe_ids`；\n"
        "   - `source_lobe_ids` 与 `dest_lobe_id` 必须是【当前模型全局记忆路由目录】中真实存在的精确 `lobe_id`，且 `dest_lobe_id` **绝不能**出现在 `source_lobe_ids` 中；\n"
        "   - 若用户要求合并的路由不存在于当前模型（例如绑定在其他模型下），或目标模糊存在高误合风险，或用户并未要求合并，必须设 `confirm_merge: false` 并在 `cancel_reply` 中清晰说明。\n"
        "2. **合并后重命名 / 简介更新（可选）**：\n"
        "   - 仅当用户明确要求合并后给目标路由改名时填 `new_dest_name`，否则留空 `\"\"`；\n"
        "   - 仅当用户明确要求合并后修改或汇总更新目标路由简介时填 `new_dest_description`，否则留空 `\"\"`。\n\n"
        "【正反例参考】\n"
        '- 正例1（A 合并到 B）：{"confirm_merge":true,"reason":"用户明确要求将旧路由 A 合并至目标路由 B，全量迁移数据与 KV Cache 后删除旧路由 A","source_lobe_ids":["v9lobe_old"],"dest_lobe_id":"v9lobe_new","new_dest_name":"","new_dest_description":"","cancel_reply":""}\n'
        '- 正例2（多源合并并改名）：{"confirm_merge":true,"reason":"用户要求将 A、B 合并到 C 并改名为统一项目记忆","source_lobe_ids":["v9lobe_a","v9lobe_b"],"dest_lobe_id":"v9lobe_c","new_dest_name":"统一项目记忆","new_dest_description":"","cancel_reply":""}\n'
        '- 反例（跨模型或模糊）：{"confirm_merge":false,"reason":"目标路由绑定在其他模型下，无法直接合并 KV Cache","source_lobe_ids":[],"dest_lobe_id":"","new_dest_name":"","new_dest_description":"","cancel_reply":"检测到所选路由不属于当前加载的模型，无法直接合并不同模型的 KV Cache，请确认路由归属。"}\n\n'
        f"【当前运行的底座模型】{current_model_name}\n\n"
        f"【当前模型全局记忆路由目录】\n{cat_block}\n\n"
        f"{other_block}"
        f"【候选路由记忆预览】\n{sample_block}\n\n"
        f"【阶段 1 初步路由参考】\n{hint_json}\n\n"
        f"{hist_block}"
        f"【用户当前请求】\n{(user_text or '').strip()}\n\n"
        "【输出 JSON】\n"
        '{"confirm_merge":true,"reason":"","source_lobe_ids":[],"dest_lobe_id":"","new_dest_name":"","new_dest_description":"","cancel_reply":""}'
    )


def _build_store_receipt_prompt(user_text: str, facts: Dict[str, Any]) -> str:
    """Hand the storage result back to the model so it replies to the user in natural language."""
    status = str(facts.get("status") or "").strip()
    lines = [f"- 处理结果：{facts.get('result_label', '')}"]
    if facts.get("lobe_name"):
        lines.append(f"- 记忆分类：「{facts['lobe_name']}」（ID `{facts.get('lobe_id', '')}`）")
    if facts.get("auto_created_lobe"):
        lines.append("- 该分类是本次为这条记忆新建的分类")
    if facts.get("engram_id") is not None:
        lines.append(f"- 记忆编号：#{facts['engram_id']}")
    if facts.get("time"):
        lines.append(f"- 时间：{facts['time']}")
    if facts.get("content"):
        lines.append(f"- 已存储的记忆正文：\n{facts['content']}")
    if facts.get("previous_content"):
        lines.append(f"- 更新前的记忆正文：\n{facts['previous_content']}")
    if facts.get("existing_content"):
        lines.append(f"- 已有记忆正文：\n{facts['existing_content']}")
    if facts.get("related"):
        rel_label = (
            "- 同分类中其他相关历史记忆（未改动，仅供参考）："
            if status == "stored"
            else "- 同分类中召回到的相关历史记忆："
        )
        lines.append(rel_label)
        lines.extend(f"  - {x}" for x in facts["related"])
    excerpt = (user_text or "").strip()
    if len(excerpt) > 300:
        excerpt = excerpt[:300] + f"…（共 {len(user_text.strip())} 字，已完整交给记忆整理步骤处理）"
    if status == "updated":
        instruction = (
            f"请用简洁自然的中文（1~4 句）直接回复用户：说明已把新信息就地合并更新进"
            f"「{facts.get('lobe_name', '')}」中原有的记忆 #{facts.get('engram_id')}（未新增重复条目），并简述更新前后的差异。"
        )
    elif status == "duplicate":
        instruction = (
            f"请用简洁自然的中文（1~4 句）直接回复用户：说明「{facts.get('lobe_name', '')}」中已存在"
            f"相同或已完整覆盖的记忆 #{facts.get('engram_id')}，本次未重复写入。"
        )
    else:
        instruction = (
            f"请用简洁自然的中文（1~4 句）直接回复用户：说明已新增写入一条新记忆（编号 #{facts.get('engram_id')}），"
            f"存放在「{facts.get('lobe_name', '')}」分类中，并概括记住了什么核心要点。"
            "严禁声称已合并/更新进某条旧记忆，也严禁说「无需重复存储」或「未重复写入」；"
            "若有其他相关历史记忆，仅可简要提及。"
        )
    return (
        f"{STORE_RECEIPT_MARK}\n"
        "你是 NeuroQwen 记忆助手。系统已根据用户的消息完成了记忆存储处理，结果如下：\n"
        + "\n".join(lines)
        + "\n\n"
        + instruction
        + "只依据上面的结果，不要编造，不要输出 JSON 或代码块。\n\n"
        f"【用户原消息】\n{excerpt}"
    )


def _fmt_ms(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{int(round(ms))}ms"


class CoreRouterManager:
    """
    Manages the global 3-bit full-KV Core Router Memory and executes two-stage
    routed queries and exact-`lobe_id` CRUD operations over global project lobes.
    """

    def __init__(self) -> None:
        self._last_catalog_sig: Dict[str, str] = {}
        # Storage format for categories this router creates on its own. The server
        # mirrors the Settings card onto it (see `set_new_lobe_defaults`); until
        # then it is the engine's own default.
        self.new_lobe_defaults: Dict[str, Any] = default_new_lobe_format()
        # Constant-size per-route capsule GDN enhancement layer depth (`off` | `top4` | `all`).
        self.router_capsule_gdn_mode: str = ROUTER_CAPSULE_GDN_MODE_DEFAULT

    def set_new_lobe_defaults(self, raw: Any) -> Dict[str, Any]:
        """Mirror the hub's configured default storage format onto this router."""
        self.new_lobe_defaults = normalize_new_lobe_format(raw)
        return dict(self.new_lobe_defaults)

    def set_capsule_gdn_mode(self, mode: Any, engine: Any = None) -> str:
        """Mirror the hub's configured route-capsule GDN depth onto router and engine."""
        self.router_capsule_gdn_mode = normalize_router_capsule_gdn_mode(mode)
        if engine is not None and hasattr(engine, "set_router_capsule_gdn_mode"):
            engine.set_router_capsule_gdn_mode(self.router_capsule_gdn_mode)
        return self.router_capsule_gdn_mode

    def rebuild_router_capsules(
        self,
        engine: Any,
        *,
        gdn_mode: Optional[str] = None,
        force_rebuild: bool = True,
    ) -> Dict[str, Any]:
        """Rebuild/update constant-size perception capsules for all existing global categories."""
        if gdn_mode is not None:
            self.router_capsule_gdn_mode = normalize_router_capsule_gdn_mode(gdn_mode)
        if engine is None or not hasattr(engine, "sync_router_capsules"):
            return {
                "ok": False,
                "gdn_mode": self.router_capsule_gdn_mode,
                "loaded_count": 0,
                "global_count": 0,
                "total_mb": 0.0,
            }
        stats = engine.sync_router_capsules(
            gdn_mode=self.router_capsule_gdn_mode, force_rebuild=force_rebuild
        )
        return {"ok": True, **stats}

    def rebuild_router_capsules_stream(
        self,
        engine: Any,
        *,
        gdn_mode: Optional[str] = None,
        force_rebuild: bool = True,
    ) -> Generator[Dict[str, Any], None, None]:
        """Streaming rebuild of all existing global categories' constant-size capsules."""
        if gdn_mode is not None:
            self.router_capsule_gdn_mode = normalize_router_capsule_gdn_mode(gdn_mode)
        if engine is None or not hasattr(engine, "rebuild_router_capsules_stream"):
            yield {
                "stage": "done",
                "ok": True,
                "total": 0,
                "done": 0,
                "gdn_mode": self.router_capsule_gdn_mode,
                "loaded_count": 0,
                "global_count": 0,
                "total_mb": 0.0,
            }
            return
        yield from engine.rebuild_router_capsules_stream(
            gdn_mode=self.router_capsule_gdn_mode, force_rebuild=force_rebuild
        )

    def router_lobe_id_for_model(self, model_path: str) -> str:
        norm = str(Path(model_path).expanduser().resolve()) if model_path else "default"
        digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]
        return f"v9router_{digest}"

    def find_router_lobe_id(self, engine: Any) -> Optional[str]:
        if engine is None:
            return None
        for lid, info in engine.lobes.items():
            if getattr(info, "lobe_type", "normal") == "router" and engine._is_lobe_compatible_with_path(
                info, engine.current_model_path
            ):
                return lid
        return None

    def ensure_router_lobe(self, engine: Any) -> str:
        """Ensure the dedicated 3-bit full-KV Core Router Memory exists for the active model."""
        existing = self.find_router_lobe_id(engine)
        if existing is not None:
            info = engine.lobes[existing]
            needs_fix = (
                info.index_mode != "kv_budget"
                or info.compile_policy != "uncapped"
                or int(info.kv_bits) != 3
            )
            if needs_fix:
                engine.update_lobe_settings(
                    existing,
                    index_mode="kv_budget",
                    compile_policy="uncapped",
                    kv_bits=3,
                    lobe_type="router",
                )
            return existing

        lid = self.router_lobe_id_for_model(engine.current_model_path)
        if lid in engine.lobes:
            lid = f"{lid}_{uuid.uuid4().hex[:4]}"
        engine.create_lobe(
            name=ROUTER_LOBE_NAME,
            activate_query=False,
            set_as_write=False,
            model_id=engine.current_model_id,
            model_path=engine.current_model_path,
            model_name=engine.current_model_name,
            compile_policy="uncapped",
            index_mode="kv_budget",
            kv_bits=3,
            lobe_type="router",
            description=ROUTER_LOBE_DESC,
            lobe_id=lid,
        )
        return lid

    def get_global_catalog(self, engine: Any) -> List[Dict[str, Any]]:
        """Return all model-compatible `lobe_type == 'global'` lobes with metadata & RAM load state."""
        if engine is None:
            return []
        out: List[Dict[str, Any]] = []
        for lid, info in engine.lobes.items():
            if getattr(info, "lobe_type", "normal") != "global":
                continue
            if not engine._is_lobe_compatible_with_path(info, engine.current_model_path):
                continue
            cnt = len(engine.doc_timestamps.get(lid, {}))
            caps_map = getattr(engine, "router_capsules", None) or {}
            cap_obj = caps_map.get(lid) if isinstance(caps_map, dict) else None
            cap_ready = bool(cap_obj is not None and getattr(cap_obj, "ready", False))
            out.append(
                {
                    "lobe_id": lid,
                    "name": info.name,
                    "description": getattr(info, "description", "") or "",
                    "project_name": lobe_project_name(info),
                    "index_mode": info.index_mode,
                    "num_engrams": cnt,
                    "created_at": float(info.created_at),
                    "updated_at": float(getattr(info, "updated_at", 0.0) or info.created_at),
                    "last_access_ts": float(getattr(engine, "lobe_last_access", {}).get(lid, 0.0)),
                    "is_loaded_in_ram": bool(
                        engine.is_lobe_loaded_in_ram(lid)
                        if hasattr(engine, "is_lobe_loaded_in_ram")
                        else False
                    ),
                    "capsule_ready": cap_ready,
                    "capsule_mb": (
                        round(float(cap_obj.total_nbytes) / (1024**2), 2)
                        if cap_ready
                        else 0.0
                    ),
                    "capsule_gdn_layers": (
                        len(getattr(cap_obj, "gdn_state_q", {}) or {})
                        if cap_ready
                        else 0
                    ),
                    "capsule_proto_count": (
                        int(getattr(cap_obj, "proto_count", 0))
                        if cap_ready
                        else 0
                    ),
                    "capsule_key_slots": (
                        int(getattr(cap_obj, "key_slots", 0))
                        if cap_ready
                        else 0
                    ),
                }
            )
        out.sort(key=lambda x: x["created_at"])
        return out

    def sync_router_catalog(self, engine: Any, force: bool = False) -> Dict[str, Any]:
        """
        Incrementally sync global memory category IDs, titles, and descriptions into
        the 3-bit full-KV Core Router Memory lobe and compile its 3-bit KV index.
        Only re-implants categories whose structural metadata (name/description/index_mode)
        actually changed, avoiding O(N) full rebuilds on every memory append.
        """
        router_lid = self.ensure_router_lobe(engine)
        catalog = self.get_global_catalog(engine)
        # Structural signature: live counts & timestamps are injected directly in the prompt;
        # the 3-bit KV router only needs to rebuild when categories are added/removed/renamed/redescribed.
        sig_payload = json.dumps(
            [
                (c["lobe_id"], c["name"], c["description"], c["index_mode"], c.get("project_name", ""))
                for c in catalog
            ],
            ensure_ascii=False,
        )
        sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()
        meta = engine._get_lobe_intuition_meta(router_lid) if hasattr(engine, "_get_lobe_intuition_meta") else {}
        meta = meta or {}
        needs_compile = bool(
            catalog
            and hasattr(engine, "distill_global_intuition_stream")
            and (not meta.get("exists") or meta.get("needs_rebuild") or int(meta.get("kv_bits", 0) or 0) != 3)
        )
        if not force and not needs_compile and self._last_catalog_sig.get(router_lid) == sig:
            cap_stats = (
                engine.sync_router_capsules(
                    gdn_mode=self.router_capsule_gdn_mode, force_rebuild=False
                )
                if hasattr(engine, "sync_router_capsules")
                else None
            )
            return {
                "ok": True,
                "router_lobe_id": router_lid,
                "synced": False,
                "global_count": len(catalog),
                "capsules": cap_stats,
            }

        desired_entries: Dict[str, str] = {}
        for item in catalog:
            desc = item["description"] or f"全局独立记忆分类「{item['name']}」"
            proj = item.get("project_name") or ""
            kind = f"项目记忆（项目名={proj}）" if proj else "通用记忆"
            desired_entries[str(item["lobe_id"])] = (
                f"[全局记忆分类目录] 分类ID={item['lobe_id']} | 分类名称={item['name']} | "
                f"类型={kind} | 索引模式={item['index_mode']}\n"
                f"简介描述：{desc}"
            )

        mutated = False
        if force or not hasattr(engine, "list_lobe_engrams"):
            existing_ids = list(engine.doc_timestamps.get(router_lid, {}).keys())
            for eid in existing_ids:
                engine.delete_memory(eid, lobe_id=router_lid)
                mutated = True
            for entry_text in desired_entries.values():
                engine.implant_memory(
                    entry_text,
                    lobe_id=router_lid,
                    inject_into_working_pool=False,
                    record_as_recent=False,
                )
                mutated = True
        else:
            existing_rows = engine.list_lobe_engrams(router_lid, limit=1000)
            kept_lids: Set[str] = set()
            for r in existing_rows:
                eid = int(r["engram_id"])
                raw = str(r.get("raw_text") or "").strip()
                m_lid = re.search(r"分类ID=([^\s|]+)", raw)
                lid_key = m_lid.group(1).strip() if m_lid else ""
                if (
                    lid_key
                    and lid_key in desired_entries
                    and lid_key not in kept_lids
                    and raw == desired_entries[lid_key].strip()
                ):
                    kept_lids.add(lid_key)
                else:
                    engine.delete_memory(eid, lobe_id=router_lid)
                    mutated = True
            for lid_key, entry_text in desired_entries.items():
                if lid_key not in kept_lids:
                    engine.implant_memory(
                        entry_text,
                        lobe_id=router_lid,
                        inject_into_working_pool=False,
                        record_as_recent=False,
                    )
                    mutated = True

        if catalog and hasattr(engine, "distill_global_intuition_stream"):
            meta_after = engine._get_lobe_intuition_meta(router_lid) or {}
            if (
                mutated
                or force
                or not meta_after.get("exists")
                or meta_after.get("needs_rebuild")
                or int(meta_after.get("kv_bits", 0) or 0) != 3
            ):
                for _ in engine.distill_global_intuition_stream(lobe_id=router_lid, force_rebuild=True):
                    pass

        cap_stats = (
            engine.sync_router_capsules(
                gdn_mode=self.router_capsule_gdn_mode, force_rebuild=force
            )
            if hasattr(engine, "sync_router_capsules")
            else None
        )
        self._last_catalog_sig[router_lid] = sig
        return {
            "ok": True,
            "router_lobe_id": router_lid,
            "synced": bool(mutated or force or needs_compile),
            "global_count": len(catalog),
            "capsules": cap_stats,
        }

    def get_router_status(self, engine: Any, idle_unload_seconds: int = DEFAULT_IDLE_UNLOAD_SECONDS) -> Dict[str, Any]:
        if engine is None:
            return {
                "ready": False,
                "router_lobe_id": None,
                "router_lobe": None,
                "global_lobes": [],
                "loaded_global_lobes": [],
                "idle_unload_seconds": int(idle_unload_seconds),
                "router_capsule_gdn_mode": self.router_capsule_gdn_mode,
                "capsules": {
                    "gdn_mode": self.router_capsule_gdn_mode,
                    "effective_gdn_mode": self.router_capsule_gdn_mode,
                    "has_gdn_layers": False,
                    "gdn_total_layers": 0,
                    "gdn_selected_layers": 0,
                    "loaded_count": 0,
                    "global_count": 0,
                    "total_mb": 0.0,
                },
            }
        router_lid = self.find_router_lobe_id(engine)
        router_info = engine.lobes.get(router_lid) if router_lid else None
        router_meta = engine._get_lobe_intuition_meta(router_lid) if router_lid else {}
        catalog = self.get_global_catalog(engine)
        now = time.time()
        loaded = []
        for item in catalog:
            if item["is_loaded_in_ram"]:
                idle_s = max(0.0, now - item["last_access_ts"]) if item["last_access_ts"] > 0 else 0.0
                rem_s = max(0.0, float(idle_unload_seconds) - idle_s) if idle_unload_seconds > 0 else None
                loaded.append(
                    {
                        "lobe_id": item["lobe_id"],
                        "name": item["name"],
                        "num_engrams": item["num_engrams"],
                        "idle_seconds": round(idle_s, 1),
                        "unload_in_seconds": round(rem_s, 1) if rem_s is not None else None,
                    }
                )
        return {
            "ready": router_info is not None,
            "router_lobe_id": router_lid,
            "router_lobe": (
                {
                    "lobe_id": router_lid,
                    "name": router_info.name,
                    "index_mode": router_info.index_mode,
                    "compile_policy": router_info.compile_policy,
                    "kv_bits": int(router_info.kv_bits),
                    "num_engrams": len(engine.doc_timestamps.get(router_lid, {})),
                    "intuition_meta": router_meta,
                }
                if router_info is not None
                else None
            ),
            "global_lobes": catalog,
            "loaded_global_lobes": loaded,
            "idle_unload_seconds": int(idle_unload_seconds),
            "router_capsule_gdn_mode": self.router_capsule_gdn_mode,
            "capsules": (
                engine.get_router_capsule_stats()
                if hasattr(engine, "get_router_capsule_stats")
                else {
                    "gdn_mode": self.router_capsule_gdn_mode,
                    "effective_gdn_mode": self.router_capsule_gdn_mode,
                    "has_gdn_layers": False,
                    "gdn_total_layers": 0,
                    "gdn_selected_layers": 0,
                    "loaded_count": 0,
                    "global_count": len(catalog),
                    "total_mb": 0.0,
                }
            ),
        }

    @staticmethod
    def _format_capsule_probe_context(
        probe: Optional[Dict[str, Any]],
    ) -> Tuple[str, str]:
        """Build (prompt_context, thinking_trace) from `engine.probe_router_capsules(...)`."""
        if not probe or not probe.get("ok") or int(probe.get("probed_count", 0)) <= 0:
            return "", ""
        rankings = list(probe.get("rankings") or [])
        tot_mb = float(probe.get("total_capsule_mb") or 0.0)
        ms = float(probe.get("elapsed_ms") or 0.0)
        gdn_mode = str(probe.get("gdn_mode") or ROUTER_CAPSULE_GDN_MODE_DEFAULT)
        has_gdn = bool(probe.get("has_gdn_signal"))
        gdn_tag = (
            f"A通用+B({gdn_mode} GDN)"
            if has_gdn
            else "A通用(深层隐藏态原型+2-bit语义Key)"
        )
        activated = [r for r in rankings if r.get("level") in ("strong", "weak")]
        if not activated:
            trace = (
                f"🧬 恒定压缩路由胶囊神经探针（{probe.get('probed_count', 0)} 个独立路由胶囊全量并发探测 · "
                f"{tot_mb:.1f} MB · {gdn_tag} · {_fmt_ms(ms)}）：全部处于静息态（未检测到强内容共振）\n"
            )
            prompt_ctx = (
                f"- 已并发探测全部 {probe.get('probed_count', 0)} 个全局分类各自的独立恒定压缩记忆胶囊（{gdn_tag}）："
                "全部处于静息态，未检测到特定分类内容的明显共振。"
            )
            return prompt_ctx, trace

        p_lines: List[str] = []
        t_lines: List[str] = [
            f"🧬 恒定压缩路由胶囊神经探针（{probe.get('probed_count', 0)} 个独立路由胶囊全量并发探测 · "
            f"{tot_mb:.1f} MB · {gdn_tag} · {_fmt_ms(ms)}）："
        ]
        for r in activated[:5]:
            lvl_lbl = "强共振" if r.get("level") == "strong" else "弱共振"
            chs = [f"H={r.get('hidden_diff', 0):.3f}", f"K2={r.get('key_gain', 0):.3f}"]
            if has_gdn:
                chs.append(f"GDN={r.get('gdn_gain', 0):.3f}")
            ch_str = ", ".join(chs)
            snips = list(r.get("evidence_snippets") or [])
            snip_txt = (" | 命中记忆线索：" + "；".join(snips)) if snips else ""
            p_lines.append(
                f"- lobe_id={r['lobe_id']} | 名称={r['name']} | 感知={lvl_lbl} "
                f"(综合={r.get('score', 0):.2f}, Z={r.get('z_score', 0):.2f}, {ch_str}){snip_txt}"
            )
            t_lines.append(
                f"  • [{lvl_lbl}] 「{r['name']}」({r['lobe_id']}) · 综合 {r.get('score', 0):.2f} "
                f"({ch_str})" + (f" · 线索 {len(snips)} 条" if snips else "")
            )
        return "\n".join(p_lines), "\n".join(t_lines) + "\n"

    def _build_routing_prompt(
        self,
        user_text: str,
        catalog: Sequence[Dict[str, Any]],
        forced_action: Optional[str] = None,
        project_name: str = "",
        history_digest: str = "",
        scan_context: str = "",
        capsule_context: str = "",
    ) -> str:
        if catalog:
            lines = [
                f"- lobe_id={c['lobe_id']} | 名称={c['name']} | "
                f"类型={'项目记忆(项目名=' + c['project_name'] + ')' if c.get('project_name') else '通用记忆'} | "
                f"条数={c['num_engrams']} | 简介={c['description'] or '(无简介)'}"
                for c in catalog
            ]
            cat_block = "\n".join(lines)
        else:
            cat_block = "(当前无任何全局记忆分类)"

        action_hint = (
            f"调用方已指定 action=\"{forced_action}\"，请严格保持。"
            if forced_action
            else "请判断最准确的 action。"
        )
        if project_name:
            action_hint += (
                f"\n调用方已声明本次记忆归属项目「{project_name}」：只能读写该项目的专属项目记忆分类，"
                "系统会自动定位或创建该项目分类，`target_lobe_ids` 留空即可。"
            )
        req_excerpt = _build_routing_excerpt(user_text)
        hist_block = (
            "【前文对话（最近几轮，用于判断本轮是否在补全/更正前文说过的事实）】\n"
            f"{history_digest.strip()}\n\n"
            if history_digest.strip()
            else ""
        )
        scan_block = (
            "【前置循环逐类探测结果（已完成逐分类挂载判定，重要参考）】\n"
            f"{scan_context.strip()}\n"
            "说明：若本轮属于问答/查询（`query` / `chat`），请优先采用上方判定为「是」的分类列表；"
            "若本轮属于新增/创建分类/更新/删除/移动记忆，请照常输出对应的写入或建类指令，不要受前置探测限制。\n\n"
            if scan_context.strip()
            else ""
        )
        return (
            "你是 NeuroQwen 核心记忆路由器。只输出一个合法 JSON 对象（不要输出任何额外文字）。\n"
            f"{action_hint}\n\n"
            "【路由与分类铁律（宁建新分类、绝不乱归类）】\n"
            "1. 动作判定：\n"
            "   - 纯事实陈述/书签/技术文章/账目/备忘/明确要求存入（无提问或聊天诉求）→ `add_memory`；\n"
            "   - 明确查询/搜索已有特定记忆分类或历史记录（如「帮我查询推荐引擎怎么做召回」「谁欠我们家钱」「这记忆是否已经有了…」「有没有存过…」）→ `query`（若用户未指定具体分类，把目录中所有可能存有该内容的分类都填入 `target_lobe_ids`，最多 4 个；**绝不能**把询问记忆是否存在的查询当成新增存储！）；\n"
            "   - 开放式提问/对话聊天/咨询建议/讨论（如「我喜欢做创造性的东西，你觉得AI时代哪些东西需要创造力」「大模型如何提速」）→ `chat`；\n"
            "   - 创建记忆路由/分类 → `create_lobe`；\n"
            "   - **编辑记忆路由/分类（重命名 / 修改简介）**：当用户明确要求**给某个记忆路由/分类重命名**或**修改/更新/补充/重写某个记忆路由/分类的简介描述**时（如「把 XX 路由改名为 YY」「修改 XX 分类的简介为…」「帮我根据内容更新一下 XX 的简介」；注意区别于修改分类内某条具体记忆正文的 `update_memory`）→ `edit_lobe`（待编辑分类填 `target_lobe_ids`，新名称填 `new_lobe_name`，新简介填 `new_lobe_description`，未要求改动的字段留空 `\"\"`）；\n"
            "   - **删除整个记忆路由/分类**：当用户明确要求**删除整个记忆路由/记忆分类本身**（如「删除 XX 这个记忆路由」「把 XX 分类整个删掉」；注意区别于仅删除分类内某条/某几条记录的 `delete_memory`）→ `delete_lobe`（待删除分类填 `target_lobe_ids`，系统将在下一阶段核对确认后彻底删除该路由及其 KV Cache）；\n"
            "   - **合并记忆路由/分类**：当用户明确要求**将某个（或多个）记忆路由/分类整体合并到另一个记忆路由**时（如「把路由 A 合并到路由 B」「把这两个记忆路由合并 A B」「将 A、B 合并到 C」「把旧路由并入新路由并删掉旧路由」）→ `merge_lobes`（被合入并随后删除的源路由填 `source_lobe_id`，保留的目标路由填 `target_lobe_ids`；系统将直接把源路由全部数据与 KV Cache 零遗漏迁移合并到目标路由 KV Cache 上，并删除旧路由及其 KV Cache）；\n"
            "   - 修改分类内单条记忆内容 → `update_memory`；删除/清理分类内单条或多条记忆（包括「帮我清理一下旧的历史任务记忆」「删掉过期的待办」「清除重复记录」「删除某条记忆」等，保留分类本身）→ `delete_memory`（**重要**：若用户未在原文中明确写出具体编号 `#N`，`target_engram_id` 必须填 `null`，并在 `target_memory_query` 写明要删除/清理的条件，切勿仅凭胶囊线索盲猜单个编号，系统将在下一阶段加载该分类全部记忆与时间戳精准核对后再删！）；\n"
            "   - **跨分类移动单条/部分记忆**：仅当用户明确要求移动/重新归类**单条或部分**记忆条目（如「归类不对，改到 XX 分类」「把刚才那条移到 XX」「把下面内容移动到专门的 XX 中，原分类名 #编号 …」「把这条存到新的位置」「你倒是修改啊」且前文正在讨论某条记忆归类错误）→ `move_memory`（原分类填 `source_lobe_id`，目标分类填 `target_lobe_ids`，无合适目标分类时 `target_lobe_ids: []` 并填 `new_lobe_name` 与 `new_lobe_description`，原记忆编号填 `target_engram_id`）。**特别注意**：\n"
            "     (a) 若用户粘贴了记忆卡片头（如 `某已有分类名 #编号 · 🕒 ...`）并明确要求移动/换分类/存到新位置，卡片头里的分类名是**原分类**（填 `source_lobe_id`），编号是 `target_engram_id`，**绝不能**把原分类填进 `target_lobe_ids` 进行重复存储；若用户并列给出两个路由要求合并（如「把这两个路由合并\\nA\\nB」），应选 `merge_lobes`，默认第一个路由 A 填 `source_lobe_id`、第二个路由 B 填 `target_lobe_ids`；\n"
            "     (b) **严禁误触发破坏性路由动作**：若用户只是在反馈某分类里有重复记忆（如「有重复的」「在 XX 原来有重复的」）或探讨命名/结构问题而未明确要求移动、合并、编辑或删除，应选 `query` 或 `chat`（把相关分类填入 `target_lobe_ids` 以便查阅回答），**绝不能**擅自输出 `move_memory` / `merge_lobes` / `delete_lobe` / `edit_lobe`！\n"
            "2. `chat` 双轨机制（同时检索记忆 + 发现有价值信息顺手存储）：\n"
            "   - 同步检索：把所有与本轮问题（以及【前文对话】中正在讨论的记忆分类）相关的分类精确 `lobe_id` **全部**填入 `target_lobe_ids`（相关的有几个就填几个，最多 4 个；确实无相关分类才填 `[]`，严禁填无关分类）；\n"
            "   - 顺手记忆：若用户话语中透露了值得长期记住的个人偏好/背景/习惯/设备/计划/待办/家人及亲友健康或用药情况/具体需求与候选方案等事实，则设 `store_memory: true`，在 `memory_content` 中**完整提取所有需记住的事实、待办计划、对象与具体要求/候选细节（仅剔除纯提问句，严禁截断只留半句话）**，并将归属分类填入 `store_lobe_id`（优先匹配合适已有分类，无合适分类则留空 `\"\"` 并填 `new_lobe_name` 与 `new_lobe_description`）。纯提问/闲聊无个人信息，或用户只是粘贴外部文章/新闻/观点请你分析、翻译、解读、总结（未要求保存/收藏）时，必须 `store_memory: false`。\n"
            "   - 补全/更正识别（极其重要）：若【前文对话】中已提到过某件事，而本轮用户在**补充细节、缩小范围、更正夸大或推翻旧说法**（例：上一轮「我爸的腿上有问题」→ 本轮「没那么严重，只是轻微的过敏或者是湿疹而已」），这属于**新增的补全信息**，必须设 `store_memory: true`，在 `memory_content` 中写出「合并后的完整事实（前文已知信息 + 本轮补充/更正后的说法）」，并把原记忆所在分类填入 `store_lobe_id`；系统随后会自动查重并**就地更新**那条旧记忆。严禁因为「这只是一句澄清/口语化短句」而设 `store_memory: false`。\n"
            "3. **自主判别「匹配已有分类」还是「创建新分类」**（严禁泛化词硬凑与兜底乱塞）：\n"
            "   - 先判断内容的真实主题领域（如网址/工具书签、家庭账目借贷、本地模型评测、健康用药、技术笔记、日常杂项备忘），再逐一核对【当前全局记忆分类目录】：\n"
            "   - 若目录中**已有真正对口的专属分类**，直接将该分类 ID 填入 `target_lobe_ids`（`new_lobe_name` 留空 `\"\"`）；\n"
            "   - 若目录中**无真正对口分类**，或用户明确指定了目标/新位置（如「存到我的个人书签记忆中」「移动到专门的书签中」「存到新的位置」），**严禁为了省事塞进「个人与生活综合备忘」或「用户基本信息与个人档案」等兜底分类**，必须 `target_lobe_ids: []` 并起一个准确简洁的 `new_lobe_name`（去除「我的/专门的/记忆/中/里」，如 `个人书签与实用工具`、`个人书签`）与 `new_lobe_description` 自动新建分类。\n"
            "4. 项目记忆（独立且不重名）：目录中「类型=项目记忆」的分类专属于某一个具体项目，项目名唯一。"
            "若请求内容属于某个具体项目（如「在 xxx 项目中记录…」「xxx 项目的接口约定…」），必须使用该项目自己的项目记忆分类；"
            "目录中没有该项目时，`target_lobe_ids: []` 并把项目名原样填入 `new_lobe_name`，系统会为该项目单独创建项目记忆分类；"
            "严禁把 A 项目的内容写进 B 项目或通用分类，也严禁把不属于任何项目的内容塞进项目记忆。\n"
            f"5. 记忆校验标识：记忆正文末尾带「{UNCONFIRMED_TAG}」表示该记忆由 AI 自动写入、尚未校验；匹配分类时照常使用，"
            "但不要在 `memory_content` 中抄写该标识。\n"
            "6. 极速无损输出（极其重要）：\n"
            "   - `add_memory` 时 **`memory_content` 必须留空 `\"\"`**！系统会在下一步把完整原文交给 AI 统一整理后存储，严禁重复抄写；\n"
            "   - 仅 `update_memory` 或 `chat` 且 `store_memory: true` 时在 `memory_content` 填入内容；\n"
            "   - `new_lobe_description` 仅需 **60~140 字**，简明写清收录主题与排除边界。\n"
            "7. 多分类联合检索（仅读取场景 `chat` / `query`）：`target_lobe_ids` 是数组。只要有多个分类都可能与本轮问题相关，就必须把它们全部填入（按相关度从高到低，最多 4 个）——读取不写库、不会污染记忆，宁可多挂一个相关分类也不要漏掉；下游模型会自行甄别哪些记忆块与问题真正相关。写入类动作（`add_memory` / `update_memory` / `delete_memory`）仍必须只指向唯一一个目标分类。\n\n"
            "【示例】\n"
            '- 例1（add_memory 显式新建）：{"reason":"用户指定存入个人书签，内容为AI技术文章，与个人身份档案无关，需新建分类","action":"add_memory","target_lobe_ids":[],"missing_category_name":"","store_memory":false,"store_lobe_id":"","new_lobe_name":"个人书签","new_lobe_description":"专门收藏用户主动保存的网页书签、技术文章、开源项目与精选资讯，不存放个人身份档案或财务账目。","memory_content":"","target_memory_query":"","target_engram_id":null,"query_text":""}\n'
            '- 例2（add_memory 匹配已有 `v9lobe_debt`）：{"reason":"属于家庭还款记录，与家庭债务与资金往来匹配","action":"add_memory","target_lobe_ids":["v9lobe_debt"],"missing_category_name":"","store_memory":false,"store_lobe_id":"","new_lobe_name":"","new_lobe_description":"","memory_content":"","target_memory_query":"","target_engram_id":null,"query_text":""}\n'
            '- 例3（chat 开放问答 + 顺手记忆个人偏好）：{"reason":"用户在探讨AI时代创造力话题并透露了个人偏好，需对话回答；无匹配检索分类，但个人偏好值得记录","action":"chat","target_lobe_ids":[],"missing_category_name":"","store_memory":true,"store_lobe_id":"v9lobe_profile","new_lobe_name":"","new_lobe_description":"","memory_content":"用户喜欢做一些创造性的东西","target_memory_query":"","target_engram_id":null,"query_text":""}\n'
            '- 例4（chat 咨询 + 完整顺手记忆家人健康与购药需求）：{"reason":"用户咨询给父亲腿部买药膏的建议，需对话回答；同时透露了父亲健康状况、购药计划与候选药膏细节，需完整记录","action":"chat","target_lobe_ids":[],"missing_category_name":"","store_memory":true,"store_lobe_id":"","new_lobe_name":"家庭健康与用药记录","new_lobe_description":"记录家人及亲友的健康状况、就医诊疗信息、购药计划与用药注意事项。","memory_content":"父亲腿上有问题，要给他买药膏，考虑三九或治疗癣之类的药膏","target_memory_query":"","target_engram_id":null,"query_text":""}\n'
            '- 例5（chat 第二轮补全/更正前文事实 → 顺手记忆合并后的完整事实）：{"reason":"前文用户说父亲腿上有问题，本轮澄清只是轻微过敏或湿疹，属于对已有记忆的补全与更正，需对话回答并把合并后的事实交给下一步就地更新","action":"chat","target_lobe_ids":["v9lobe_48ce39ce"],"missing_category_name":"","store_memory":true,"store_lobe_id":"v9lobe_48ce39ce","new_lobe_name":"","new_lobe_description":"","memory_content":"父亲腿上的问题并不严重，是轻微的过敏或湿疹，需要买药膏（曾考虑三九等药膏）","target_memory_query":"","target_engram_id":null,"query_text":""}\n'
            '- 例6（chat/query 多分类联合检索）：{"reason":"问题同时涉及订单服务与支付服务两个项目，两个分类都相关，需全部挂载","action":"query","target_lobe_ids":["v9lobe_order","v9lobe_pay"],"source_lobe_id":"","missing_category_name":"","store_memory":false,"store_lobe_id":"","new_lobe_name":"","new_lobe_description":"","memory_content":"","target_memory_query":"","target_engram_id":null,"query_text":"订单服务和支付服务如何联动完成状态流转"}\n'
            '- 例7（move_memory 跨分类重新归类至已有分类）：{"reason":"用户指出前文自动存入个人与生活综合备忘的#4归类有误，要求改存到本地模型评测笔记","action":"move_memory","source_lobe_id":"v9lobe_48ce39ce","target_lobe_ids":["v9lobe_547f9b8a"],"missing_category_name":"","store_memory":false,"store_lobe_id":"","new_lobe_name":"","new_lobe_description":"","memory_content":"","target_memory_query":"","target_engram_id":4,"query_text":""}\n'
            '- 例8（move_memory 粘贴卡片移动到新建分类）：{"reason":"用户粘贴了日常杂项备忘 #6 的出行清单并要求移动到专门的旅行攻略分类，目录中尚无旅行分类，应从原分类移出并新建分类","action":"move_memory","source_lobe_id":"v9lobe_misc","target_lobe_ids":[],"missing_category_name":"","store_memory":false,"store_lobe_id":"","new_lobe_name":"旅行攻略与清单","new_lobe_description":"专门整理出行计划、景点路线、酒店机票与行李清单，不存放日常杂项备忘。","memory_content":"","target_memory_query":"","target_engram_id":6,"query_text":""}\n'
            '- 例9（merge_lobes 合并两个记忆路由：直接迁移数据与 KV Cache 并删除旧路由）：{"reason":"用户明确要求将 neuroqwen-memory 路由合并到 neuroqwen_v9 路由，应全量迁移数据与 KV Cache 至目标路由后删除旧路由","action":"merge_lobes","source_lobe_id":"v9lobe_5642efe0","target_lobe_ids":["v9lobe_60b4c23f"],"missing_category_name":"","store_memory":false,"store_lobe_id":"","new_lobe_name":"","new_lobe_description":"","memory_content":"","target_memory_query":"","target_engram_id":null,"query_text":""}\n'
            '- 例10（edit_lobe 重命名或修改记忆路由简介）：{"reason":"用户明确要求将临时笔记路由重命名为架构设计笔记并更新简介","action":"edit_lobe","source_lobe_id":"","target_lobe_ids":["v9lobe_note01"],"missing_category_name":"","store_memory":false,"store_lobe_id":"","new_lobe_name":"架构设计笔记","new_lobe_description":"专门沉淀系统模块划分、核心调用链路与接口约定。","memory_content":"","target_memory_query":"","target_engram_id":null,"query_text":""}\n'
            '- 例11（delete_lobe 删除整个记忆路由及其 KV Cache）：{"reason":"用户明确要求删除废弃的临时草稿记忆路由","action":"delete_lobe","source_lobe_id":"","target_lobe_ids":["v9lobe_draft01"],"missing_category_name":"","store_memory":false,"store_lobe_id":"","new_lobe_name":"","new_lobe_description":"","memory_content":"","target_memory_query":"","target_engram_id":null,"query_text":""}\n\n'
            "【当前全局记忆分类目录】\n"
            f"{cat_block}\n\n"
            "【可选 action】`chat` | `query` | `create_lobe` | `edit_lobe` | `delete_lobe` | `merge_lobes` | `add_memory` | `update_memory` | `delete_memory` | `move_memory`\n"
            "【输出 JSON（先写 reason 再决定 action 与分类）】\n"
            '{"reason":"","action":"chat","source_lobe_id":"","target_lobe_ids":[],"missing_category_name":"","store_memory":false,"store_lobe_id":"","new_lobe_name":"","new_lobe_description":"","memory_content":"","target_memory_query":"","target_engram_id":null,"query_text":""}\n\n'
            f"{hist_block}"
            f"{scan_block}"
            + (
                "【各分类恒定压缩记忆胶囊神经感知结果（直接感知各分类内部压缩神经状态，重要参考）】\n"
                f"{capsule_context.strip()}\n"
                "说明：上述共振分由所有全局分类的固定大小压缩记忆胶囊与当前问题做一次原生前向共振得出，突破仅靠分类名称/简介判断的局限。"
                "若某分类名称看似不完全对应，但出现「强共振」且命中记忆线索与本轮问题直接相关，读取类动作（`query`/`chat`）应将其 `lobe_id` 纳入 `target_lobe_ids`；"
                "若全部处于静息态且属于普通闲聊，无需强行挂载。写入/修改/删除/移动动作仍须严格遵守上述动作与分类铁律；特别是 `delete_memory` 且用户未写具体 `#编号` 时，请将 `target_engram_id` 留空 `null` 交由下一阶段完整核对。\n\n"
                if capsule_context.strip()
                else ""
            )
            + f"【用户请求】\n{req_excerpt}"
        )

    def _resolve_valid_lobe_ids(
        self, raw_ids: Any, catalog: Sequence[Dict[str, Any]]
    ) -> List[str]:
        by_id = {str(c["lobe_id"]): str(c["lobe_id"]) for c in catalog}
        by_name_low = {str(c["name"]).strip().lower(): str(c["lobe_id"]) for c in catalog}
        resolved: List[str] = []
        if isinstance(raw_ids, str):
            raw_ids = [raw_ids]
        if isinstance(raw_ids, list):
            for item in raw_ids:
                s = str(item or "").strip()
                if not s:
                    continue
                if s in by_id:
                    resolved.append(s)
                elif s.lower() in by_name_low:
                    resolved.append(by_name_low[s.lower()])
        return list(dict.fromkeys(resolved))

    def _finalize_decision(
        self,
        user_text: str,
        catalog: Sequence[Dict[str, Any]],
        parsed: Optional[Dict[str, Any]],
        *,
        forced_action: Optional[str],
        router_thinking: str,
        raw_out: str,
        history_digest: str = "",
        history: Optional[Sequence[Dict[str, str]]] = None,
        project_name: str = "",
    ) -> RouteDecision:
        """Normalize & strictly verify LLM or heuristic routing decisions against the live catalog."""
        heuristic_action = _infer_action_heuristic(user_text, forced_action=forced_action)
        valid_actions = ROUTER_ACTIONS
        # A caller-declared project scope (`_apply_project_scope`) owns the category list alone.
        dec_project_pinned = bool(normalize_project_name(project_name))
        is_fact = _looks_like_declarative_fact(user_text)
        explicit_target = _extract_explicit_target_category(user_text)
        explicit_query = _is_explicit_memory_query(user_text)
        recent_stored = _extract_recent_stored_memory_from_history(history, catalog)
        cleaned_body_for_store = _strip_pasted_card_chrome(_strip_storage_directive_prefix(user_text))
        by_id = {str(c["lobe_id"]): c for c in catalog}
        by_name_low = {str(c["name"]).strip().lower(): str(c["lobe_id"]) for c in catalog}

        if parsed is not None:
            act = str(parsed.get("action") or "").strip().lower()
            if forced_action in valid_actions:
                act = forced_action
            elif act not in valid_actions:
                # The model answered, but not with an action we recognize. The keyword
                # guess may stand in for a read or a write, never for a deletion.
                act = _safe_heuristic_action(heuristic_action)
            # Guardrail: pure declarative non-question statements (e.g. '有人欠了我们家 9 万块钱')
            # must NOT fail as missing-category queries; promote `query` -> `add_memory` automatically.
            # When the LLM intentionally selects `chat` (e.g. implicit advice/consultation containing a
            # storable fact like family health + purchase plan), keep `chat` unless the user gave an
            # explicit storage command, so the user still receives an answer AND full auto-memory!
            has_explicit_store_cmd = bool(
                explicit_target
                or re.search(
                    r"(?:记住|记一下|记下来|记录|新增|添加|写入|存入|存到|保存|录入|收录|收藏到|归档到|放到|记到|帮我记)",
                    user_text,
                )
            )
            if (
                forced_action is None
                and is_fact
                and not explicit_query
                and not _is_non_store_memory_command(user_text)
                and (act == "query" or (act == "chat" and has_explicit_store_cmd))
            ):
                act = "add_memory"

            reason = str(parsed.get("reason") or "").strip()
            lids = self._resolve_valid_lobe_ids(parsed.get("target_lobe_ids"), catalog)
            src_lids = self._resolve_valid_lobe_ids(parsed.get("source_lobe_id"), catalog)
            source_lobe_id = src_lids[0] if src_lids else ""
            llm_missing = str(parsed.get("missing_category_name") or "").strip()
            if llm_missing.lower() in _GENERIC_MISSING_NAMES:
                llm_missing = ""
            llm_new_name = _clean_category_candidate(str(parsed.get("new_lobe_name") or "").strip()) or str(
                parsed.get("new_lobe_name") or ""
            ).strip()
            raw_sm = parsed.get("store_memory")
            if isinstance(raw_sm, bool):
                llm_store_memory = raw_sm
            elif isinstance(raw_sm, str):
                llm_store_memory = raw_sm.strip().lower() in ("true", "1", "yes")
            else:
                llm_store_memory = bool(raw_sm)
            llm_store_lids = self._resolve_valid_lobe_ids(parsed.get("store_lobe_id"), catalog)
            store_lobe_id = llm_store_lids[0] if llm_store_lids else ""

            # Guardrail 1: If the user explicitly named a storage destination (e.g. '存到我的个人书签记忆中'),
            # verify that any LLM-selected existing lobe actually matches that requested destination.
            # Prevents small models from cramming '个人书签' into '用户基本信息与个人档案' due to '个人'!
            if act == "add_memory" and explicit_target:
                matched_explicit_lids = [
                    str(c["lobe_id"])
                    for c in catalog
                    if _lobe_matches_category_label(c, explicit_target)
                ]
                if lids:
                    compatible = [
                        lid for lid in lids
                        if lid in by_id and _lobe_matches_category_label(by_id[lid], explicit_target)
                    ]
                    if compatible:
                        lids = compatible
                    elif matched_explicit_lids:
                        lids = matched_explicit_lids[:1]
                        reason = (
                            f"{reason}（已按用户显式指定分类「{explicit_target}」校正目标分类）"
                            if reason
                            else f"按用户显式指定分类「{explicit_target}」匹配已有分类"
                        )
                    else:
                        # LLM picked an unrelated existing lobe for an explicit non-existent target category!
                        lids = []
                        llm_new_name = (
                            llm_new_name
                            if llm_new_name and explicit_target.lower() in llm_new_name.lower()
                            else explicit_target
                        )
                        reason = (
                            f"{reason}（原匹配分类与用户显式指定的「{explicit_target}」无关，已自动切换为新建分类）"
                            if reason
                            else f"用户显式指定存入「{explicit_target}」，目录中无匹配分类，自动新建该分类"
                        )
                elif matched_explicit_lids:
                    lids = matched_explicit_lids[:1]

            # Guardrail 2: Only fall back to lexical catalog matching when the LLM did NOT
            # intentionally declare a new category (`new_lobe_name`) or a missing category (`missing_category_name`).
            # Route-level mutations (`move_memory`, `merge_lobes`, `delete_lobe`, `edit_lobe`) are 100%
            # AI-driven and NEVER fill target lobes via lexical fallback.
            if not lids and act not in ("create_lobe", "move_memory", "merge_lobes", "delete_lobe", "edit_lobe"):
                if act == "add_memory" and llm_new_name:
                    # Respect LLM's decision to create a new lobe unless an exact same-name lobe already exists.
                    exact_existing = by_name_low.get(llm_new_name.lower())
                    if exact_existing:
                        lids = [exact_existing]
                elif act in ("query", "update_memory", "delete_memory") and llm_missing:
                    exact_existing = by_name_low.get(llm_missing.lower())
                    if exact_existing:
                        lids = [exact_existing]
                else:
                    lids = _match_catalog_lobes(
                        user_text, catalog, explicit_category=explicit_target
                    )

            raw_eid = parsed.get("target_engram_id")
            eid: Optional[int] = None
            if raw_eid is not None and str(raw_eid).strip().lstrip("#").isdigit():
                eid = int(str(raw_eid).strip().lstrip("#"))
            if eid is None and act not in ("move_memory", "merge_lobes", "delete_lobe", "edit_lobe"):
                m_id = re.search(r"#(\d+)\b|(?:id|编号|记忆)\s*[:=#]?\s*(\d+)\b", user_text, re.IGNORECASE)
                if m_id:
                    eid = int(m_id.group(1) or m_id.group(2))

            # Route mutations (`move_memory`, `merge_lobes`, `delete_lobe`, `edit_lobe`) are 100%
            # AI-driven: never promote another action via hardcoded keywords, and never guess
            # source/destination lobes with regexes. Only enforce structural validity on AI fields.
            if act == "move_memory":
                if not source_lobe_id and len(lids) >= 2:
                    source_lobe_id = lids[0]
                    lids = lids[1:]
                if source_lobe_id:
                    lids = [lid for lid in lids if lid != source_lobe_id]
                    src_name_low = str(by_id[source_lobe_id]["name"]).strip().lower() if source_lobe_id in by_id else ""
                    if llm_new_name and src_name_low and llm_new_name.strip().lower() == src_name_low:
                        llm_new_name = ""
                if not lids and llm_new_name:
                    exact_existing = by_name_low.get(llm_new_name.lower())
                    if exact_existing and exact_existing != source_lobe_id:
                        lids = [exact_existing]
                        llm_new_name = ""
            elif act == "merge_lobes":
                if not source_lobe_id and len(lids) >= 2:
                    source_lobe_id = lids[0]
                    lids = lids[1:]
                if source_lobe_id:
                    lids = [lid for lid in lids if lid != source_lobe_id]
            elif act in ("update_memory", "delete_memory") and recent_stored:
                if not lids and recent_stored.get("lobe_id") and (
                    _is_short_action_nudge(user_text)
                    or re.search(r"(?:刚才|刚刚|上一条|最近|那条|这条)", user_text)
                ):
                    lids = [str(recent_stored["lobe_id"])]
                if eid is None and lids and str(recent_stored.get("lobe_id") or "") == lids[0] and (
                    _is_short_action_nudge(user_text)
                    or re.search(r"(?:刚才|刚刚|上一条|最近|那条|这条)", user_text)
                ):
                    eid = int(recent_stored["engram_id"])
            # `missing_category_name` is whatever the ROUTER MODEL named, and nothing else.
            # A regex used to fill it in here: `_guess_category_name_from_text` sliced
            # '挂在了当前的设置的挂在的记忆目录路径' into a category called '了当前的设置的挂在'
            # (its `在` alternative matched the 在 inside 挂在, and `的记忆` closed the capture),
            # and the turn then died on '记忆分类「了当前的设置的挂在」不存在'. With no model-named
            # category and no catalog match there is simply no target; Guardrail 4 below says so.
            missing = llm_missing

            # Guardrail 3: Open-ended conversational questions (not explicit memory lookups)
            # MUST NOT abort with '记忆分类「指定项目」不存在'; promote to `chat` so we retrieve any
            # relevant memory, auto-store embedded meaningful personal/factual info, and reply!
            # Conversely, an explicit memory lookup ('这记忆是否已经有了…') stays `query` so it
            # searches existing categories instead of auto-storing what the user was only checking.
            if forced_action is None and act == "query":
                if not lids and not explicit_query:
                    act = "chat"
                    missing = ""
                    if not reason:
                        reason = "判断为对话问答，同步检索记忆库并检查输入中是否包含值得记录的信息"
                elif lids and not explicit_query and (llm_store_memory or _extract_storable_fact_from_chat(user_text)):
                    act = "chat"

            # Guardrail 4: `delete_memory` / `update_memory` need something real to act on.
            # The model must either resolve to an existing category or name the one it
            # believes is missing. With neither, there is nothing to delete or rewrite, so
            # answer the turn instead of failing it against an invented category name.
            if forced_action is None and act in ("delete_memory", "update_memory") and not lids and not missing:
                act = "chat"
                note = "未指向任何已有记忆分类，也未指明缺失的分类，已按对话处理（如需删除/修改请点名分类）"
                reason = f"{reason}（{note}）" if reason else note
            elif (
                forced_action is None
                and act in ("delete_lobe", "edit_lobe")
                and not lids
                and not missing
                and not history_digest
            ):
                act = "chat"
                note = "未指向任何已有记忆路由，也未指明缺失路由，已按对话处理（如需编辑/删除路由请明确指明路由名称）"
                reason = f"{reason}（{note}）" if reason else note
            elif (
                forced_action is None
                and act == "merge_lobes"
                and not source_lobe_id
                and not lids
                and not missing
                and not history_digest
            ):
                act = "chat"
                note = "未指向任何待合并的记忆路由，已按对话处理（如需合并请明确指明源路由与目标路由）"
                reason = f"{reason}（{note}）" if reason else note

            new_desc = str(parsed.get("new_lobe_description") or "").strip()
            mem_content = str(parsed.get("memory_content") or "").strip()
            content_hint = ""
            store_memory = False

            if act == "chat":
                missing = ""
                store_memory = llm_store_memory
                extracted_full = _extract_storable_fact_from_chat(user_text)
                # Guardrail: pure analysis/translation requests on a pasted external article,
                # explicit memory lookup/existence queries ('这记忆是否已经有了…'), OR
                # memory-management/cleanup commands ('帮我清理一下旧的历史任务记忆') must NOT auto-memorize!
                if not has_explicit_store_cmd and (
                    explicit_query
                    or _is_non_store_memory_command(user_text)
                    or _looks_like_external_article_analysis(user_text)
                ):
                    store_memory = False
                    mem_content = ""
                    extracted_full = ""
                if store_memory:
                    if (
                        not mem_content
                        or len(mem_content) < 4
                        or _is_interrogative(mem_content)
                        or _has_chat_request_intent(mem_content)
                    ):
                        extracted_from_llm = _extract_storable_fact_from_chat(mem_content or user_text)
                        if extracted_from_llm:
                            mem_content = extracted_from_llm
                        else:
                            store_memory = False
                            mem_content = ""
                    elif (
                        extracted_full
                        and len(extracted_full) >= len(mem_content) + 8
                        and len(extracted_full) >= int(len(mem_content) * 1.6)
                        and (
                            mem_content in extracted_full
                            or (
                                _extract_meaningful_terms(mem_content)
                                and _extract_meaningful_terms(mem_content).issubset(
                                    _extract_meaningful_terms(extracted_full)
                                )
                            )
                        )
                    ):
                        # Small router LLM truncated a multi-clause statement (e.g. kept only
                        # '我爸的腿上有问题' and dropped the plan/requirements); restore full fact!
                        mem_content = extracted_full
                if not store_memory:
                    if extracted_full:
                        store_memory = True
                        mem_content = extracted_full
                    elif history_digest and _looks_like_followup_supplement(user_text):
                        # Turn 2 narrowing / correcting turn 1 (e.g. '没那么严重，只是轻微的过敏或者是湿疹而已').
                        # Nothing here parses as a standalone fact, so hand the turn to the Stage-2
                        # composer together with the dialog digest: it merges it into the existing
                        # memory (`更新 #id`) or decides it is not worth storing. Only done when an
                        # existing category plausibly holds that memory — a clarification on its own
                        # must never create a new category.
                        followup_lid = (
                            store_lobe_id
                            or (lids[0] if lids else "")
                            or _match_store_lobe_for_fact(user_text, catalog)
                        )
                        if followup_lid:
                            store_memory = True
                            mem_content = user_text.strip()
                            store_lobe_id = followup_lid
                            note = "本轮在补全/更正前文已记录的信息，交由记忆整理步骤合并更新"
                            reason = f"{reason}（{note}）" if reason else note

                new_name = ""
                if store_memory and mem_content:
                    if not store_lobe_id:
                        if llm_new_name:
                            exact_existing = by_name_low.get(llm_new_name.lower())
                            if exact_existing:
                                store_lobe_id = exact_existing
                            else:
                                new_name = llm_new_name
                        else:
                            matched_slid = _match_store_lobe_for_fact(mem_content, catalog)
                            if matched_slid:
                                store_lobe_id = matched_slid
                            else:
                                new_name = _infer_semantic_category_name(mem_content)
                else:
                    store_lobe_id = ""
                    mem_content = ""
            else:
                store_memory = False
                store_lobe_id = ""
                # Naming a category we are about to CREATE may still fall back to a lexical
                # guess — the name is shown to the user and checked against the catalog.
                # Declaring an existing category missing may not; that is `missing` above.
                new_name = llm_new_name or (explicit_target if act == "add_memory" and not lids else "")
                if not new_name and act == "create_lobe":
                    new_name = _guess_category_name_from_text(user_text)
                if act == "add_memory" and not lids and not new_name:
                    new_name = _infer_semantic_category_name(cleaned_body_for_store or user_text)
                if act == "add_memory":
                    # Never truncate / clause-split here: the router only saw an excerpt of long inputs.
                    # The FULL text becomes the composer's source; the router's own summary is just a hint.
                    content_hint = mem_content
                    mem_content = cleaned_body_for_store or _strip_storage_directive_prefix(user_text)
                elif act == "update_memory" and not mem_content and not _is_short_action_nudge(user_text):
                    mem_content = user_text.strip()
                elif act == "move_memory":
                    missing = ""
                elif act == "merge_lobes":
                    if source_lobe_id and lids:
                        missing = ""

            # Read-only retrieval loads 1..N categories: when the router already found at least one
            # relevant category, add any other category whose wording clearly matches the request too
            # (capped at 4). Writes stay pinned to a single category, and an intentionally reported
            # missing category (`lids == []`) is never back-filled, so nothing is ever mis-filed.
            if act in ("chat", "query") and lids and not dec_project_pinned:
                for extra in _match_catalog_lobes(user_text, catalog, explicit_category=explicit_target):
                    if extra not in lids and len(lids) < 4:
                        lids.append(extra)

            t_query = str(parsed.get("target_memory_query") or "").strip() or user_text.strip()
            q_text = str(parsed.get("query_text") or "").strip() or user_text.strip()
            return RouteDecision(
                action=act,
                target_lobe_ids=lids,
                source_lobe_id=source_lobe_id,
                missing_category_name=missing,
                new_lobe_name=new_name,
                new_lobe_description=new_desc,
                memory_content=mem_content,
                target_memory_query=t_query,
                target_engram_id=eid,
                query_text=q_text,
                reason=reason,
                router_thinking=router_thinking.strip(),
                raw_router_output=raw_out.strip(),
                source="llm",
                store_memory=store_memory,
                store_lobe_id=store_lobe_id,
                content_hint=content_hint if act == "add_memory" else (mem_content if act == "chat" else ""),
            )

        lids = (
            _match_catalog_lobes(user_text, catalog, explicit_category=explicit_target)
            if heuristic_action != "create_lobe"
            else []
        )
        # A lexical guess may NAME a category we are about to create, but it may no longer
        # claim that some category the user never mentioned is missing — see the note on
        # `missing` in the branch above.
        guessed_name = "" if lids else (explicit_target or _guess_category_name_from_text(user_text))
        if guessed_name.lower() in _GENERIC_MISSING_NAMES:
            guessed_name = ""
        missing = ""

        eff_action = heuristic_action if forced_action in valid_actions else _safe_heuristic_action(heuristic_action)
        heuristic_downgraded = eff_action != heuristic_action
        source_lobe_id = ""
        store_memory = False
        store_lobe_id = ""
        new_name = (
            guessed_name
            or (_infer_semantic_category_name(cleaned_body_for_store or user_text) if eff_action == "add_memory" else "")
        ) if eff_action in ("add_memory", "create_lobe") else ""
        fallback_content = (
            cleaned_body_for_store or _strip_storage_directive_prefix(user_text)
            if eff_action == "add_memory"
            else ("" if eff_action == "update_memory" and _is_short_action_nudge(user_text) else user_text.strip())
        )
        if forced_action is None and (eff_action == "query" or heuristic_downgraded):
            if heuristic_downgraded or (not lids and not explicit_query) or (
                lids and not explicit_query and _extract_storable_fact_from_chat(user_text)
            ):
                eff_action = "chat"
                missing = ""
                extracted = (
                    ""
                    if _looks_like_external_article_analysis(user_text)
                    else _extract_storable_fact_from_chat(user_text)
                )
                if extracted:
                    store_memory = True
                    fallback_content = extracted
                    store_lobe_id = _match_store_lobe_for_fact(extracted, catalog)
                    new_name = "" if store_lobe_id else _infer_semantic_category_name(extracted)
                elif history_digest and _looks_like_followup_supplement(user_text):
                    store_lobe_id = lids[0] if lids else _match_store_lobe_for_fact(user_text, catalog)
                    store_memory = bool(store_lobe_id)
                    fallback_content = user_text.strip() if store_lobe_id else ""
                    new_name = ""
                else:
                    fallback_content = ""
                    new_name = ""

        eid = None
        m_id = re.search(r"#(\d+)\b|(?:id|编号|记忆)\s*[:=#]?\s*(\d+)\b", user_text, re.IGNORECASE)
        if m_id:
            eid = int(m_id.group(1) or m_id.group(2))
        if eid is None and recent_stored:
            if eff_action in ("update_memory", "delete_memory") and (
                _is_short_action_nudge(user_text)
                or re.search(r"(?:刚才|刚刚|上一条|最近|那条|这条)", user_text)
            ):
                if not lids and recent_stored.get("lobe_id"):
                    lids = [str(recent_stored["lobe_id"])]
                if lids and str(recent_stored.get("lobe_id") or "") == lids[0]:
                    eid = int(recent_stored["engram_id"])
        return RouteDecision(
            action=eff_action,
            target_lobe_ids=lids,
            source_lobe_id=source_lobe_id,
            missing_category_name=missing,
            new_lobe_name=new_name,
            new_lobe_description="",
            memory_content=fallback_content,
            target_memory_query=user_text.strip(),
            target_engram_id=eid,
            query_text=user_text.strip(),
            reason="",
            router_thinking=router_thinking.strip(),
            raw_router_output=raw_out.strip(),
            source="heuristic",
            store_memory=store_memory,
            store_lobe_id=store_lobe_id,
        )

    def _scan_catalog_in_batches(
        self,
        engine: Any,
        user_text: str,
        catalog: Sequence[Dict[str, Any]],
        *,
        router_lid: str,
        batch_size: int,
        scan_thinking_level: str,
        history_digest: str = "",
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """
        Loop/scan pre-router:
          1. Splits global categories into batches of size `batch_size` (1, 2, or 3).
          2. Before each batch, unloads the previous batch's scanned lobes from RAM
             (and any stale pre-loaded global lobes outside batch 1), never unloading
             the `router` lobe.
          3. Concurrently loads the current batch's 1..3 lobes into RAM.
          4. Queries the model once per category with a strict Yes/No ('是'/'不是')
             prompt using `scan_thinking_level`, streaming live progress & thoughts.
          5. Adds every category judged '是' to `matched_lobe_ids` (pending-load list).
          6. After the final batch, unloads any non-matched lobes from the final batch.
        """
        t_scan0 = time.perf_counter()
        eff_batch = normalize_scan_batch_size(batch_size)
        scan_lvl, scan_budget, scan_max_tokens = _scan_thinking_params(scan_thinking_level)
        scan_lvl_label = _SCAN_THINKING_LABELS.get(scan_lvl, scan_lvl)
        total = len(catalog)
        batches = [list(catalog[i : i + eff_batch]) for i in range(0, total, eff_batch)]
        total_batches = len(batches)
        by_id = {str(c["lobe_id"]): str(c["name"]) for c in catalog}

        matched_lids: List[str] = []
        matched_names: List[str] = []
        results: List[Dict[str, Any]] = []
        completed = 0
        prev_batch_lids: List[str] = []

        header = (
            f"🔄 启动前置循环逐类探测：共 {total} 个全局分类 · "
            f"并发加载 {eff_batch} 个/批（共 {total_batches} 批）· 探测思考模式：{scan_lvl_label}\n"
        )
        yield {"thinking_delta": header, "phase": "scanning"}
        yield {
            "router_stage": "scanning",
            "step": 1,
            "substage": "start",
            "batch_index": 0,
            "total_batches": total_batches,
            "batch_size": eff_batch,
            "scan_thinking_level": scan_lvl,
            "completed_count": 0,
            "total_categories": total,
            "matched_count": 0,
            "matched_lobe_names": [],
            "loaded_batch_ids": [],
            "loaded_batch_names": [],
            "message": f"🔄 开始循环逐类探测（0/{total} · 并发 {eff_batch} · {scan_lvl_label}）…",
        }

        def _unload_lids(lids_to_unload: Sequence[str]) -> Tuple[List[str], List[str]]:
            unloaded_ids: List[str] = []
            unloaded_nms: List[str] = []
            if not hasattr(engine, "unload_lobe"):
                return unloaded_ids, unloaded_nms
            for ulid in lids_to_unload:
                if not ulid or ulid == router_lid:
                    continue
                info = engine.lobes.get(ulid) if hasattr(engine, "lobes") else None
                if info is not None and getattr(info, "lobe_type", "") == "router":
                    continue
                try:
                    was_unloaded = bool(engine.unload_lobe(ulid))
                except Exception:
                    was_unloaded = False
                if was_unloaded:
                    unloaded_ids.append(ulid)
                    unloaded_nms.append(by_id.get(ulid) or (info.name if info is not None else ulid))
            return unloaded_ids, unloaded_nms

        for b_idx, batch in enumerate(batches, start=1):
            batch_lids = [str(c["lobe_id"]) for c in batch]
            batch_names = [str(c["name"]) for c in batch]

            # Unload previous batch's scanned lobes (or stale pre-loaded global lobes before batch 1).
            if b_idx == 1:
                stale_lids = [
                    str(c["lobe_id"])
                    for c in catalog
                    if c.get("is_loaded_in_ram") and str(c["lobe_id"]) not in batch_lids
                ]
                if stale_lids:
                    u_ids, u_names = _unload_lids(stale_lids)
                    if u_names:
                        u_note = f"  ↳ 💤 已先卸载旧驻留区块：{'、'.join(u_names)}\n"
                        yield {"thinking_delta": u_note, "phase": "scanning"}
                        yield {
                            "router_stage": "scanning",
                            "step": 1,
                            "substage": "unloading",
                            "batch_index": b_idx,
                            "total_batches": total_batches,
                            "batch_size": eff_batch,
                            "completed_count": completed,
                            "total_categories": total,
                            "matched_count": len(matched_lids),
                            "matched_lobe_names": list(matched_names),
                            "unloaded_lobe_ids": u_ids,
                            "unloaded_lobe_names": u_names,
                            "loaded_batch_ids": [],
                            "loaded_batch_names": [],
                            "message": f"💤 [批次 {b_idx}/{total_batches}] 已先卸载旧驻留区块：{'、'.join(u_names)}",
                        }
            elif prev_batch_lids:
                u_ids, u_names = _unload_lids(prev_batch_lids)
                if u_names:
                    u_note = f"  ↳ 💤 已卸载上一批旧区块：{'、'.join(u_names)}\n"
                    yield {"thinking_delta": u_note, "phase": "scanning"}
                    yield {
                        "router_stage": "scanning",
                        "step": 1,
                        "substage": "unloading",
                        "batch_index": b_idx,
                        "total_batches": total_batches,
                        "batch_size": eff_batch,
                        "completed_count": completed,
                        "total_categories": total,
                        "matched_count": len(matched_lids),
                        "matched_lobe_names": list(matched_names),
                        "unloaded_lobe_ids": u_ids,
                        "unloaded_lobe_names": u_names,
                        "loaded_batch_ids": [],
                        "loaded_batch_names": [],
                        "message": f"💤 [批次 {b_idx}/{total_batches}] 已卸载上一批旧区块：{'、'.join(u_names)}",
                    }

            # Load the current batch's 1..3 category lobes into RAM together.
            for lid in batch_lids:
                if hasattr(engine, "_ensure_lobe_index_loaded"):
                    engine._ensure_lobe_index_loaded(lid)
            if hasattr(engine, "touch_lobes"):
                engine.touch_lobes(batch_lids)

            batch_note = (
                f"\n[批次 {b_idx}/{total_batches}] 并发加载 {len(batch)} 个记忆分类区块："
                f"{'、'.join(f'「{n}」' for n in batch_names)}\n"
            )
            yield {"thinking_delta": batch_note, "phase": "scanning"}
            yield {
                "router_stage": "scanning",
                "step": 1,
                "substage": "loaded_batch",
                "batch_index": b_idx,
                "total_batches": total_batches,
                "batch_size": eff_batch,
                "completed_count": completed,
                "total_categories": total,
                "matched_count": len(matched_lids),
                "matched_lobe_names": list(matched_names),
                "loaded_batch_ids": list(batch_lids),
                "loaded_batch_names": list(batch_names),
                "message": (
                    f"📦 [批次 {b_idx}/{total_batches}] 已加载 {' + '.join(batch_names)}"
                    f"（进度 {completed}/{total} · 已命中 {len(matched_lids)} 个）"
                ),
            }

            # Judge each category in this batch with a focused Yes/No question.
            for item in batch:
                lid = str(item["lobe_id"])
                name = str(item["name"])
                desc = str(item.get("description") or "")
                num_eng = int(item.get("num_engrams") or 0)
                idx = completed + 1
                t_item0 = time.perf_counter()

                yield {
                    "router_stage": "scanning",
                    "step": 1,
                    "substage": "judging",
                    "batch_index": b_idx,
                    "total_batches": total_batches,
                    "batch_size": eff_batch,
                    "current_index": idx,
                    "completed_count": completed,
                    "total_categories": total,
                    "current_lobe_id": lid,
                    "current_lobe_name": name,
                    "matched_count": len(matched_lids),
                    "matched_lobe_names": list(matched_names),
                    "loaded_batch_ids": list(batch_lids),
                    "loaded_batch_names": list(batch_names),
                    "message": (
                        f"🔎 [{idx}/{total}] 正在判断「{name}」是否可能包含相关记忆"
                        f"（批次 {b_idx}/{total_batches} · {scan_lvl_label}）…"
                    ),
                }
                if num_eng <= 0:
                    item_ms = round((time.perf_counter() - t_item0) * 1000.0, 1)
                    completed = idx
                    results.append(
                        {
                            "lobe_id": lid,
                            "name": name,
                            "matched": False,
                            "raw_answer": "不是（空分类）",
                            "ms": item_ms,
                        }
                    )
                    yield {
                        "thinking_delta": f"  • [{idx}/{total}] 「{name}」（0 条记忆）：空分类 → 判定：不是 ❌ · {_fmt_ms(item_ms)}\n",
                        "phase": "scanning",
                    }
                    yield {
                        "router_stage": "scanning",
                        "step": 1,
                        "substage": "judged",
                        "batch_index": b_idx,
                        "total_batches": total_batches,
                        "batch_size": eff_batch,
                        "current_index": idx,
                        "completed_count": completed,
                        "total_categories": total,
                        "current_lobe_id": lid,
                        "current_lobe_name": name,
                        "verdict": False,
                        "matched_count": len(matched_lids),
                        "matched_lobe_names": list(matched_names),
                        "loaded_batch_ids": list(batch_lids),
                        "loaded_batch_names": list(batch_names),
                        "message": (
                            f"➖ [{completed}/{total}] 「{name}」→ 不是（0 条记忆） · 已命中 {len(matched_lids)} 个"
                        ),
                    }
                    continue

                # Gather ACTUAL memories from this mounted category using clean `user_text`:
                #   1. Neural gaze (`intercept_thought_indices`) + URL/lexical recall on `user_text` (zero prompt dilution)
                #   2. Complement with recent engram previews (up to 6 total) so semantic queries like
                #      "我之前存储了哪些书签" still see URL lists stored under a catch-all category.
                probe_rows: List[Dict[str, Any]] = []
                seen_eids: Set[int] = set()
                recall_hit_count = 0
                try:
                    rec = self._recall_similar_engrams(engine, lid, user_text, limit=4)
                    for r in rec.get("rows") or []:
                        eid_r = int(r["engram_id"])
                        if eid_r not in seen_eids:
                            seen_eids.add(eid_r)
                            probe_rows.append(r)
                    recall_hit_count = len(probe_rows)
                except Exception:
                    pass
                if len(probe_rows) < 6 and hasattr(engine, "list_lobe_engrams"):
                    try:
                        for r in engine.list_lobe_engrams(lid, limit=8):
                            eid_r = int(r["engram_id"])
                            if eid_r not in seen_eids:
                                seen_eids.add(eid_r)
                                probe_rows.append(r)
                            if len(probe_rows) >= 6:
                                break
                    except Exception:
                        pass
                recalled_snippets: List[str] = []
                for r in probe_rows[:6]:
                    clean_raw = strip_unconfirmed_tag(str(r.get("raw_text") or "")).strip()
                    clean_one_line = re.sub(r"\s+", " ", clean_raw)
                    if len(clean_one_line) > 220:
                        clean_one_line = clean_one_line[:220] + "…"
                    recalled_snippets.append(f"- #{r['engram_id']}: {clean_one_line}")

                probe_meta = (
                    f"（{num_eng} 条记忆 · 已检视 {len(recalled_snippets)} 条"
                    + (f"，含召回命中 {recall_hit_count} 条" if recall_hit_count else "")
                    + "）"
                )
                yield {
                    "thinking_delta": f"  • [{idx}/{total}] 「{name}」{probe_meta}：",
                    "phase": "scanning",
                }

                raw_ans = ""
                item_thought_started = False
                if hasattr(engine, "stream_chat_v9"):
                    judge_prompt = _build_scan_judge_prompt(
                        user_text,
                        lobe_name=name,
                        lobe_desc=desc,
                        num_engrams=num_eng,
                        recalled_snippets=recalled_snippets,
                    )
                    try:
                        for jevt in engine.stream_chat_v9(
                            judge_prompt,
                            history=[],
                            auto_memorize=False,
                            max_tokens=scan_max_tokens,
                            thinking_level=scan_lvl,
                            thinking_budget=scan_budget,
                            query_lobes=[lid],
                            write_lobe=lid,
                            enable_recall_memory=False,
                            enable_prompt_injection=True,
                            enable_live_listen=True,
                        ):
                            td_raw = jevt.get("thought_delta") or jevt.get("thinking_delta")
                            if td_raw:
                                td = str(td_raw)
                                if not item_thought_started:
                                    item_thought_started = True
                                    yield {"thinking_delta": "\n      💭 ", "phase": "scanning"}
                                yield {"thinking_delta": td, "phase": "scanning"}
                            if jevt.get("delta"):
                                raw_ans += str(jevt["delta"])
                    except Exception as exc:
                        yield {"thinking_delta": f" [探测异常: {exc}]", "phase": "scanning"}

                is_hit = _parse_scan_yes_no(raw_ans)
                item_ms = round((time.perf_counter() - t_item0) * 1000.0, 1)
                completed = idx
                if is_hit:
                    matched_lids.append(lid)
                    matched_names.append(name)
                results.append(
                    {
                        "lobe_id": lid,
                        "name": name,
                        "matched": is_hit,
                        "raw_answer": raw_ans.strip()[:80],
                        "ms": item_ms,
                    }
                )
                verdict_prefix = "\n      ↳ " if item_thought_started else " "
                verdict_text = (
                    f"{verdict_prefix}判定：是 ✅（加入待加载列表） · {_fmt_ms(item_ms)}\n"
                    if is_hit
                    else f"{verdict_prefix}判定：不是 ❌ · {_fmt_ms(item_ms)}\n"
                )
                yield {"thinking_delta": verdict_text, "phase": "scanning"}
                yield {
                    "router_stage": "scanning",
                    "step": 1,
                    "substage": "judged",
                    "batch_index": b_idx,
                    "total_batches": total_batches,
                    "batch_size": eff_batch,
                    "current_index": idx,
                    "completed_count": completed,
                    "total_categories": total,
                    "current_lobe_id": lid,
                    "current_lobe_name": name,
                    "verdict": is_hit,
                    "matched_count": len(matched_lids),
                    "matched_lobe_names": list(matched_names),
                    "loaded_batch_ids": list(batch_lids),
                    "loaded_batch_names": list(batch_names),
                    "message": (
                        f"{'✅' if is_hit else '➖'} [{completed}/{total}] 「{name}」→ "
                        f"{'是（已加入待加载列表）' if is_hit else '不是'} · 已命中 {len(matched_lids)} 个"
                    ),
                }

            prev_batch_lids = list(batch_lids)

        # After the final batch, unload any non-matched lobes from the final batch so RAM stays clean.
        tail_unmatched = [lid for lid in prev_batch_lids if lid not in matched_lids]
        if tail_unmatched:
            u_ids, u_names = _unload_lids(tail_unmatched)
            if u_names:
                yield {
                    "thinking_delta": f"  ↳ 💤 探测结束，已卸载未命中区块：{'、'.join(u_names)}\n",
                    "phase": "scanning",
                }

        scan_ms = round((time.perf_counter() - t_scan0) * 1000.0, 1)
        summary_target = (
            f"「{'」、「'.join(matched_names)}」"
            if matched_names
            else "无命中分类（全部判定为「不是」）"
        )
        summary_line = (
            f"\n📋 循环逐类探测汇总（共 {total} 个分类 · 并发 {eff_batch} · {scan_lvl_label} · 耗时 {_fmt_ms(scan_ms)}）：\n"
            f"  → 待加载列表（{len(matched_lids)} 个）：{summary_target}\n\n"
        )
        yield {"thinking_delta": summary_line, "phase": "scanning"}
        yield {
            "router_stage": "scanning",
            "step": 1,
            "substage": "done",
            "batch_index": total_batches,
            "total_batches": total_batches,
            "batch_size": eff_batch,
            "scan_thinking_level": scan_lvl,
            "completed_count": total,
            "total_categories": total,
            "matched_count": len(matched_lids),
            "matched_lobe_ids": list(matched_lids),
            "matched_lobe_names": list(matched_names),
            "loaded_batch_ids": [lid for lid in prev_batch_lids if lid in matched_lids],
            "loaded_batch_names": [by_id[lid] for lid in prev_batch_lids if lid in matched_lids and lid in by_id],
            "message": (
                f"📋 循环探测完成（{total}/{total}）：命中 {len(matched_lids)} 个分类"
                + (f"【{' + '.join(matched_names)}】" if matched_names else "（无命中）")
                + "，进入总意图判定…"
            ),
        }
        return {
            "matched_lobe_ids": matched_lids,
            "matched_lobe_names": matched_names,
            "results": results,
            "scanned_count": total,
            "batch_size": eff_batch,
            "scan_thinking_level": scan_lvl,
            "ms": scan_ms,
        }

    def route_request_stream(
        self,
        engine: Any,
        user_text: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
        forced_action: Optional[str] = None,
        thinking_level: Optional[str] = None,
        use_llm_router: bool = True,
        project_name: Optional[str] = None,
        routing_mode: str = DEFAULT_ROUTER_MODE,
        scan_thinking_level: Optional[str] = None,
        scan_batch_size: Optional[int] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Live-streaming Phase 1 router: yields real-time `router_stage` and
        `thinking_delta` events while either the default 3-bit KV Core Router
        (`routing_mode="kv"`) or the Loop/Scan Pre-Router (`routing_mode="scan"`)
        decides intent & target lobes, finishing with `{"router_decision": RouteDecision}`.
        """
        eff_mode = normalize_router_mode(routing_mode)
        eff_scan_thinking = normalize_scan_thinking_level(scan_thinking_level)
        eff_scan_batch = normalize_scan_batch_size(scan_batch_size)
        history_digest = _build_history_digest(history)
        t_sync0 = time.perf_counter()
        if eff_mode == "scan":
            yield {"router_stage": "syncing", "step": 1, "message": "🔄 正在准备全局记忆分类目录并启动循环逐类探测…"}
        else:
            yield {"router_stage": "syncing", "step": 1, "message": "🧭 正在挂载 3-bit 全量 KV 核心路由记忆并同步全局分类目录…"}
        router_lid = self.ensure_router_lobe(engine)
        self.sync_router_catalog(engine)
        catalog = self.get_global_catalog(engine)
        pre_sync_ms = round((time.perf_counter() - t_sync0) * 1000.0, 1)

        scan_info: Optional[Dict[str, Any]] = None
        scan_context = ""
        capsule_probe: Optional[Dict[str, Any]] = None
        capsule_context = ""
        if eff_mode == "scan" and catalog and not normalize_project_name(project_name):
            scan_info = yield from self._scan_catalog_in_batches(
                engine,
                user_text,
                catalog,
                router_lid=router_lid,
                batch_size=eff_scan_batch,
                scan_thinking_level=eff_scan_thinking,
                history_digest=history_digest,
            )
            hit_items = [r for r in scan_info["results"] if r["matched"]]
            miss_items = [r for r in scan_info["results"] if not r["matched"]]
            hit_desc = (
                "、".join(f"{r['name']}({r['lobe_id']})" for r in hit_items)
                if hit_items
                else "（无）"
            )
            miss_desc = (
                "、".join(f"{r['name']}({r['lobe_id']})" for r in miss_items)
                if miss_items
                else "（无）"
            )
            scan_context = (
                f"- 判定为「是」（待加载列表，共 {len(hit_items)} 个）：{hit_desc}\n"
                f"- 判定为「不是」（共 {len(miss_items)} 个）：{miss_desc}"
            )
            yield {
                "router_stage": "routing",
                "step": 2,
                "global_count": len(catalog),
                "routing_mode": eff_mode,
                "message": (
                    f"🧠 前置循环探测已完成（命中 {len(hit_items)}/{len(catalog)} 个分类），"
                    "正在综合判定最终执行动作…"
                ),
            }
        else:
            if eff_mode == "scan" and not catalog:
                yield {
                    "thinking_delta": "ℹ️ 当前暂无全局记忆分类，跳过逐类探测，直接进入意图判定。\n",
                    "phase": "scanning",
                }
            if (
                eff_mode == "kv"
                and catalog
                and not normalize_project_name(project_name)
                and hasattr(engine, "probe_router_capsules")
            ):
                yield {
                    "router_stage": "probing",
                    "step": 1,
                    "global_count": len(catalog),
                    "routing_mode": eff_mode,
                    "message": f"🧬 正在通过 {len(catalog)} 个全局分类的恒定压缩记忆胶囊感知内容共振…",
                }
                try:
                    capsule_probe = engine.probe_router_capsules(
                        user_text,
                        [str(c["lobe_id"]) for c in catalog],
                        history=history,
                    )
                    capsule_context, cap_trace = self._format_capsule_probe_context(capsule_probe)
                    if cap_trace:
                        yield {"thinking_delta": cap_trace, "phase": "routing"}
                except Exception:
                    capsule_probe = None
                    capsule_context = ""
            yield {
                "router_stage": "routing",
                "step": 2,
                "global_count": len(catalog),
                "routing_mode": eff_mode,
                "capsule_probed": bool(capsule_probe and capsule_probe.get("ok")),
                "capsule_total_mb": float((capsule_probe or {}).get("total_capsule_mb") or 0.0),
                "message": (
                    f"🧠 核心路由记忆与恒定感知胶囊已就绪（{len(catalog)} 个全局分类），正在综合判定意图与目标分类…"
                    if (capsule_probe and capsule_probe.get("ok"))
                    else f"🧠 核心路由记忆已就绪（{len(catalog)} 个全局分类），正在实时分析语义与匹配目标分类…"
                ),
            }

        raw_out = ""
        router_thinking = ""
        parsed: Optional[Dict[str, Any]] = None

        # Fast-path Stage 1 thinking policy:
        #   - 'off' / 'low' ("快速路由 Low"): direct structured JSON with inline `reason` (0 CoT tokens -> 5-10x faster!),
        #     while Stage 2 Q&A still uses the user's chosen `thinking_level`.
        #   - 'medium' / 'high': bounded CoT budget (160 / 280 tokens) so Stage 1 never wastes 1400-2400 tokens.
        stage1_thinking, stage1_budget = _stage_thinking_policy(thinking_level)
        router_max_tokens = 1024 if forced_action == "update_memory" else 512

        t_llm0 = time.perf_counter()
        if use_llm_router and hasattr(engine, "stream_chat_v9"):
            prompt = self._build_routing_prompt(
                user_text,
                catalog,
                forced_action=forced_action,
                project_name=normalize_project_name(project_name),
                history_digest=history_digest,
                scan_context=scan_context,
                capsule_context=capsule_context,
            )
            try:
                for evt in engine.stream_chat_v9(
                    prompt,
                    history=[],
                    auto_memorize=False,
                    max_tokens=router_max_tokens,
                    thinking_level=stage1_thinking,
                    thinking_budget=stage1_budget,
                    query_lobes=[router_lid],
                    write_lobe=router_lid,
                    enable_recall_memory=False,
                    enable_prompt_injection=True,
                    enable_live_listen=False,
                ):
                    td_raw = evt.get("thought_delta") or evt.get("thinking_delta")
                    if td_raw:
                        td = str(td_raw)
                        router_thinking += td
                        yield {"thinking_delta": td, "phase": "routing"}
                    if evt.get("delta"):
                        dt = str(evt["delta"])
                        raw_out += dt
                        yield {"router_json_delta": dt}
                parsed = _extract_json_object(raw_out)
            except Exception as exc:
                note = f"\n[Router LLM fallback: {exc}]"
                router_thinking += note
                yield {"thinking_delta": note, "phase": "routing"}
        router_llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 1)

        dec = self._finalize_decision(
            user_text,
            catalog,
            parsed,
            forced_action=forced_action,
            router_thinking=router_thinking,
            raw_out=raw_out,
            history_digest=history_digest,
            history=history,
            project_name=normalize_project_name(project_name),
        )
        # In loop/scan pre-router mode, the pending-load list collected from per-category
        # Yes/No probes is authoritative for read actions (`query` / `chat`), while write/CRUD
        # actions (`add_memory` / `create_lobe` / `update_memory` / `delete_memory` / `move_memory`)
        # keep their full downstream behavior untouched.
        if scan_info is not None and not normalize_project_name(project_name):
            matched_lids = list(scan_info["matched_lobe_ids"])
            if dec.action in ("query", "chat"):
                dec.target_lobe_ids = matched_lids
                if matched_lids:
                    dec.missing_category_name = ""
        self._apply_project_scope(engine, dec, project_name)
        dec.timings_ms = {
            "routing_mode": eff_mode,
            "pre_sync_ms": pre_sync_ms,
            "router_llm_ms": router_llm_ms,
            "stage1_thinking": stage1_thinking,
            "router_output_chars": len(raw_out),
            "history_turns": len([x for x in (history or []) if isinstance(x, dict)]),
        }
        if capsule_probe is not None and capsule_probe.get("ok"):
            dec.timings_ms.update(
                {
                    "capsule_probe_ms": float(capsule_probe.get("elapsed_ms") or 0.0),
                    "capsule_probed_count": int(capsule_probe.get("probed_count") or 0),
                    "capsule_total_mb": float(capsule_probe.get("total_capsule_mb") or 0.0),
                    "capsule_gdn_mode": str(capsule_probe.get("gdn_mode") or self.router_capsule_gdn_mode),
                    "capsule_has_gdn": bool(capsule_probe.get("has_gdn_signal")),
                    "capsule_resting": bool(capsule_probe.get("resting", True)),
                    "capsule_top_lobe_ids": [
                        str(r["lobe_id"])
                        for r in (capsule_probe.get("rankings") or [])
                        if r.get("level") in ("strong", "weak")
                    ][:4],
                }
            )
        if scan_info is not None:
            dec.timings_ms.update(
                {
                    "scan_ms": scan_info["ms"],
                    "scan_batch_size": scan_info["batch_size"],
                    "scan_thinking_level": scan_info["scan_thinking_level"],
                    "scan_total_categories": scan_info["scanned_count"],
                    "scan_matched_count": len(scan_info["matched_lobe_ids"]),
                    "scan_matched_lobe_ids": list(scan_info["matched_lobe_ids"]),
                }
            )
        yield {"router_decision": dec}

    def route_request(
        self,
        engine: Any,
        user_text: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
        forced_action: Optional[str] = None,
        thinking_level: Optional[str] = None,
        use_llm_router: bool = True,
        project_name: Optional[str] = None,
        routing_mode: str = DEFAULT_ROUTER_MODE,
        scan_thinking_level: Optional[str] = None,
        scan_batch_size: Optional[int] = None,
    ) -> RouteDecision:
        """
        Phase 1: Mount the 3-bit full-KV Core Router Memory (or run the Loop/Scan
        pre-router when `routing_mode="scan"`) and determine exact action &
        verified `target_lobe_ids`.
        """
        dec: Optional[RouteDecision] = None
        for evt in self.route_request_stream(
            engine,
            user_text,
            history=history,
            forced_action=forced_action,
            thinking_level=thinking_level,
            use_llm_router=use_llm_router,
            project_name=project_name,
            routing_mode=routing_mode,
            scan_thinking_level=scan_thinking_level,
            scan_batch_size=scan_batch_size,
        ):
            if "router_decision" in evt:
                dec = evt["router_decision"]
        assert dec is not None
        return dec

    # ------------------------------------------------------------------ #
    # Project memory (项目记忆) scoping
    # ------------------------------------------------------------------ #
    def _apply_project_scope(self, engine: Any, dec: RouteDecision, project_name: Optional[str]) -> None:
        """
        Pin a routed decision to the caller-declared project's own category.
        Reads/updates/deletes only ever touch that category; writes create it when missing.
        """
        proj = normalize_project_name(project_name)
        if not proj:
            return
        dec.project_name = proj
        pid = find_project_lobe_id(engine, proj)
        note = f"调用方声明归属项目「{proj}」，已限定为该项目专属记忆分类"
        dec.reason = f"{dec.reason}（{note}）" if dec.reason else note
        if dec.action in ("query", "update_memory", "delete_memory", "edit_lobe", "delete_lobe"):
            dec.target_lobe_ids = [pid] if pid else []
            dec.missing_category_name = "" if pid else f"{proj}（项目记忆）"
        elif dec.action in ("move_memory", "merge_lobes"):
            dec.source_lobe_id = pid or ""
            dec.target_lobe_ids = [pid] if pid else []
            dec.missing_category_name = "" if pid else f"{proj}（项目记忆）"
        elif dec.action in ("add_memory", "create_lobe"):
            dec.target_lobe_ids = [pid] if pid else []
            dec.new_lobe_name = "" if pid else proj
            dec.missing_category_name = ""
        elif dec.action == "chat":
            dec.target_lobe_ids = [pid] if pid else []
            if dec.store_memory:
                dec.store_lobe_id = pid or ""
                dec.new_lobe_name = "" if pid else proj

    def _create_global_lobe(
        self, engine: Any, name: str, description: str, project_name: str = ""
    ) -> Dict[str, Any]:
        """
        Create a global category in the configured default storage format; with
        `project_name`, bind it as that project's memory.

        The format comes from Settings (`new_lobe_defaults`), so every category the
        router creates by itself matches what the user picked there.
        """
        proj = normalize_project_name(project_name)
        if proj:
            # Adopt an existing same-name ordinary category instead of creating a twin.
            for item in self.get_global_catalog(engine):
                if not item.get("project_name") and str(item["name"]).strip().casefold() == project_key(proj):
                    self._bind_project(engine, str(item["lobe_id"]), proj)
                    out = dict(item)
                    out["project_name"] = proj
                    out.setdefault("lobe_type", "global")
                    out.setdefault("created_at", time.time())
                    out["adopted_existing"] = True
                    return out
        fmt = normalize_new_lobe_format(self.new_lobe_defaults)
        created = engine.create_lobe(
            name=(proj or name).strip(),
            activate_query=False,
            set_as_write=False,
            model_id=engine.current_model_id,
            model_path=engine.current_model_path,
            model_name=engine.current_model_name,
            index_mode=fmt["index_mode"],
            slot_budget=fmt["slot_budget"],
            compile_policy=fmt["compile_policy"],
            kv_bits=fmt["kv_bits"],
            lobe_type="global",
            description=description,
        )
        lobe = dict(created["lobe"])
        if proj:
            self._bind_project(engine, str(lobe["lobe_id"]), proj)
            lobe["project_name"] = proj
        return lobe

    @staticmethod
    def _bind_project(engine: Any, lobe_id: str, project_name: str) -> None:
        if hasattr(engine, "set_lobe_project_name"):
            engine.set_lobe_project_name(lobe_id, project_name)
        else:
            engine.lobes[lobe_id].project_name = project_name

    # ------------------------------------------------------------------ #
    # Memory verification (记忆校验) helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _implant(engine: Any, content: str, lobe_id: str, created_at: float) -> Dict[str, Any]:
        """Small-model write: tagged 'unconfirmed' while memory verification is on."""
        kwargs: Dict[str, Any] = {"lobe_id": lobe_id, "created_at": created_at, "inject_into_working_pool": False}
        status = write_verify_status(engine)
        if status:
            kwargs["verify_status"] = status
        res = engine.implant_memory(content, **kwargs)
        res.setdefault("verify_status", status or "")
        return res

    @staticmethod
    def _update(engine: Any, engram_id: int, content: str, lobe_id: str) -> Dict[str, Any]:
        """Small-model rewrite: back to 'unconfirmed' while memory verification is on."""
        status = write_verify_status(engine)
        clean = strip_unconfirmed_tag(content) or content
        if status:
            res = engine.update_memory(engram_id, clean, lobe_id=lobe_id, verify_status=status)
        else:
            res = engine.update_memory(engram_id, clean, lobe_id=lobe_id)
        res.setdefault("verify_status", status or "")
        return res

    @staticmethod
    def _verify_note(status: str) -> str:
        if normalize_verify_status(status):
            return f"\n- 校验状态：{UNCONFIRMED_TAG} 未确认（记忆校验已开启，等待 AI Agent 二次校验）"
        return ""

    def _collect_unconfirmed(
        self,
        engine: Any,
        lobe_ids: Sequence[str],
        recalled_keys: Sequence[Tuple[str, int]],
        answer: str,
        limit: int = 12,
    ) -> List[Dict[str, Any]]:
        """
        Unconfirmed memories this answer drew on: every recalled memory still pending, plus pending
        memories of the target categories whose wording clearly shows up in the answer.
        """
        if not lobe_ids or not hasattr(engine, "count_engrams_by_verify_status"):
            return []
        out: List[Dict[str, Any]] = []
        seen: Set[Tuple[str, int]] = set()

        def _push(lid: str, row: Dict[str, Any]) -> None:
            key = (lid, int(row["engram_id"]))
            if key in seen or len(out) >= limit:
                return
            status = normalize_verify_status(row.get("verify_status"))
            if not status:
                return
            seen.add(key)
            out.append(
                {
                    "category_id": lid,
                    "category_name": engine.lobes[lid].name if lid in engine.lobes else lid,
                    "project_name": lobe_project_name(engine.lobes[lid]) if lid in engine.lobes else "",
                    "memory_id": int(row["engram_id"]),
                    "raw_text": strip_unconfirmed_tag(row.get("raw_text") or ""),
                    "verify_status": status,
                    "verify_status_label": VERIFY_STATUS_LABELS.get(status, status),
                }
            )

        for lid, eid in recalled_keys:
            if lid in engine.lobes and hasattr(engine, "get_engram"):
                row = engine.get_engram(lid, int(eid))
                if row:
                    _push(lid, row)

        ans_terms = _extract_meaningful_terms(answer or "")
        for lid in lobe_ids:
            if lid not in engine.lobes or engine.count_engrams_by_verify_status(lid, list(VERIFY_PENDING_STATUSES)) <= 0:
                continue
            rows = engine.list_engrams_by_verify_status(lid, list(VERIFY_PENDING_STATUSES), limit=300)
            for row in rows:
                txt = strip_unconfirmed_tag(row.get("raw_text") or "")
                r_terms = _extract_meaningful_terms(txt)
                if not r_terms:
                    continue
                ov = len(ans_terms & r_terms)
                if ov >= 3 or (ov >= 2 and ov / max(1, len(r_terms)) >= 0.5) or (txt and txt[:40] in (answer or "")):
                    _push(lid, row)
        return out

    @staticmethod
    def _unconfirmed_footer(items: Sequence[Dict[str, Any]]) -> str:
        if not items:
            return ""
        lines = [
            f"- [{it['category_name']} · `{it['category_id']}` · #{it['memory_id']}] {UNCONFIRMED_TAG} {str(it['raw_text'])[:120]}"
            for it in items
        ]
        return (
            "\n\n---\n⚠️ 记忆校验提示：本次回答涉及以下尚未确认的记忆（AI 自动写入、未经校验），请谨慎采信：\n"
            + "\n".join(lines)
        )

    @staticmethod
    def _collect_recalled_keys(evt: Dict[str, Any], sink: List[Tuple[str, int]]) -> None:
        """Pick `(lobe_id, engram_id)` recall keys out of a stream event (top level and one level down)."""
        if not isinstance(evt, dict) or evt.get("delta") or evt.get("thinking_delta") or evt.get("thought_delta"):
            return
        stack: List[Any] = [evt]
        stack.extend(v for v in evt.values() if isinstance(v, dict))
        for d in stack:
            for kp in d.get("matched_keys") or []:
                if isinstance(kp, (list, tuple)) and len(kp) == 2:
                    try:
                        sink.append((str(kp[0]), int(kp[1])))
                    except (TypeError, ValueError):
                        pass
            for ks in d.get("new_keys") or []:
                m = re.match(r"^(.+):#(\d+)$", str(ks))
                if m:
                    sink.append((m.group(1), int(m.group(2))))

    @staticmethod
    def _extract_norm_urls(text: str) -> Set[str]:
        urls: Set[str] = set()
        for u in re.findall(r"https?://[^\s，,。；;）】\]<>\"']+", text or "", re.IGNORECASE):
            cleaned = u.lower().rstrip("/.,;。；…")
            if len(cleaned) >= 10:
                urls.add(cleaned)
        return urls

    def _find_related_engrams(
        self, engine: Any, lobe_id: str, content: str, limit: int = 3
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """Check whether `lobe_id` already has an exact/normalized duplicate or genuinely related memories."""
        rows = engine.list_lobe_engrams(lobe_id, limit=200)
        norm_new = _normalize_for_dedup(content)
        stripped_new = strip_unconfirmed_tag(content or "").strip()
        is_truncated_copy = bool(stripped_new.endswith(("…", "...")))
        prefix_new = (
            _normalize_for_dedup(re.sub(r"(?:…|\.{3})\s*$", "", stripped_new))
            if is_truncated_copy
            else ""
        )
        exact: Optional[Dict[str, Any]] = None
        q_terms = _extract_meaningful_terms(content)
        q_urls = self._extract_norm_urls(content)
        scored: List[Tuple[int, Dict[str, Any]]] = []
        for r in rows:
            raw = strip_unconfirmed_tag(r.get("raw_text") or "")
            norm_raw = _normalize_for_dedup(raw)
            if norm_new and norm_raw == norm_new:
                exact = r
                break
            if prefix_new and len(prefix_new) >= 40 and norm_raw.startswith(prefix_new):
                exact = r
                break
            score = 0
            if q_urls:
                r_urls = self._extract_norm_urls(raw)
                shared_urls = len(q_urls & r_urls)
                if shared_urls > 0:
                    score += shared_urls * 10
            if q_terms:
                r_terms = _extract_meaningful_terms(raw)
                if r_terms:
                    ov = len(q_terms & r_terms)
                    denom = max(1, min(len(q_terms), len(r_terms)))
                    if ov >= 3 or (ov >= 2 and (ov / denom) >= 0.15):
                        score += ov
            if score > 0:
                scored.append((score, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        return exact, [r for _, r in scored[:limit]]

    def _find_evidence_lobes_for_query(
        self,
        engine: Any,
        query_text: str,
        catalog: Sequence[Dict[str, Any]],
        *,
        limit: int = 4,
    ) -> List[str]:
        """
        Return existing non-empty global categories that contain concrete exact, URL, or strong
        lexical matches for `query_text` (pure SQLite check, does not load unrelated lobes into RAM).
        """
        non_empty = [c for c in catalog if int(c.get("num_engrams") or 0) > 0 and str(c["lobe_id"]) in engine.lobes]
        if not non_empty:
            return []
        q_terms = _extract_meaningful_terms(query_text)
        q_urls = self._extract_norm_urls(query_text)
        scored: List[Tuple[int, str]] = []
        for item in non_empty:
            lid = str(item["lobe_id"])
            exact, related = self._find_related_engrams(engine, lid, query_text, limit=3)
            if exact is not None:
                scored.append((10_000, lid))
                continue
            if related:
                best = 0
                for r in related:
                    raw = strip_unconfirmed_tag(str(r.get("raw_text") or ""))
                    sc = len(q_urls & self._extract_norm_urls(raw)) * 20
                    if q_terms:
                        sc += len(q_terms & _extract_meaningful_terms(raw))
                    if sc > best:
                        best = sc
                if best > 0:
                    scored.append((best, lid))
        if not scored:
            return []
        scored.sort(key=lambda x: x[0], reverse=True)
        return [lid for _, lid in scored[:limit]]

    def _find_candidate_lobes_for_query(
        self,
        engine: Any,
        query_text: str,
        catalog: Sequence[Dict[str, Any]],
        *,
        limit: int = 4,
    ) -> List[str]:
        """
        When a memory-lookup query does not name a specific category (e.g. '这记忆是否已经有了…'),
        rank plausible existing global categories by exact/URL/lexical evidence in their stored
        engrams, falling back to the most recently updated non-empty global categories (up to `limit`)
        so neural conscious recall actually inspects the user's memory library.
        """
        ev = self._find_evidence_lobes_for_query(engine, query_text, catalog, limit=limit)
        if ev:
            return ev
        non_empty = [c for c in catalog if int(c.get("num_engrams") or 0) > 0 and str(c["lobe_id"]) in engine.lobes]
        if not non_empty:
            return []
        # No lexical/URL overlap: mount up to `limit` most recently updated non-empty global categories
        # so pure neural conscious recall can still check paraphrased / semantic matches!
        recent_sorted = sorted(
            non_empty,
            key=lambda c: float(c.get("updated_at") or c.get("created_at") or 0.0),
            reverse=True,
        )
        return [str(c["lobe_id"]) for c in recent_sorted[:limit]]

    def _recall_similar_across_catalog(
        self,
        engine: Any,
        primary_lobe_id: str,
        query_text: str,
        *,
        context_query: str = "",
        limit: int = 5,
        project_scoped: bool = False,
    ) -> Dict[str, Any]:
        """
        Pre-write retrieval across plausible existing global categories:
          1. If `primary_lobe_id` already exists, run full conscious recall (neural + lexical) on it.
          2. Unless `project_scoped`, also scan other non-empty global categories (lightweight SQLite
             check, without unnecessarily loading unrelated lobes into RAM) to catch existing exact
             or closely related memories BEFORE creating a new category or writing a duplicate.
        """
        t0 = time.perf_counter()
        if primary_lobe_id and primary_lobe_id in engine.lobes:
            primary_name = engine.lobes[primary_lobe_id].name
            primary = self._recall_similar_engrams(
                engine, primary_lobe_id, query_text, limit=limit, context_query=context_query
            )
            primary_rows = [
                {**r, "_lobe_id": primary_lobe_id, "_lobe_name": primary_name, "_cross_lobe": False}
                for r in primary["rows"]
            ]
            if primary["exact"] is not None:
                ex = {**primary["exact"], "_lobe_id": primary_lobe_id, "_lobe_name": primary_name, "_cross_lobe": False}
                return {
                    **primary,
                    "rows": primary_rows,
                    "exact": ex,
                    "exact_lobe_id": primary_lobe_id,
                    "exact_lobe_name": primary_name,
                    "cross_category_exact": False,
                    "scanned_other_lobes": 0,
                }
        else:
            primary = {"rows": [], "exact": None, "neural_hits": 0, "mounted": False, "method": "none", "ms": 0.0}
            primary_rows = []

        if project_scoped:
            return {
                **primary,
                "rows": primary_rows,
                "exact_lobe_id": "",
                "exact_lobe_name": "",
                "cross_category_exact": False,
                "scanned_other_lobes": 0,
            }

        cross_rows: List[Dict[str, Any]] = []
        scanned = 0
        for item in self.get_global_catalog(engine):
            other_lid = str(item["lobe_id"])
            if other_lid == primary_lobe_id or other_lid not in engine.lobes or int(item.get("num_engrams") or 0) <= 0:
                continue
            scanned += 1
            other_name = str(item["name"])
            other_exact, other_related = self._find_related_engrams(engine, other_lid, query_text, limit=3)
            if other_exact is not None:
                ex = {**other_exact, "_lobe_id": other_lid, "_lobe_name": other_name, "_cross_lobe": True}
                merged_rows = [ex] + [r for r in primary_rows if not (r["_lobe_id"] == other_lid and int(r["engram_id"]) == int(ex["engram_id"]))]
                return {
                    "rows": merged_rows[:limit],
                    "exact": ex,
                    "exact_lobe_id": other_lid,
                    "exact_lobe_name": other_name,
                    "cross_category_exact": True,
                    "neural_hits": primary["neural_hits"],
                    "mounted": primary["mounted"],
                    "method": primary["method"] if primary["method"] != "none" else "cross_category_lexical",
                    "scanned_other_lobes": scanned,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            for r in other_related:
                cross_rows.append({**r, "_lobe_id": other_lid, "_lobe_name": other_name, "_cross_lobe": True})

        # Merge primary rows first, then top cross-category similar rows (avoiding duplicate keys).
        merged: List[Dict[str, Any]] = list(primary_rows)
        seen_keys: Set[Tuple[str, int]] = {(str(r["_lobe_id"]), int(r["engram_id"])) for r in merged}
        for r in cross_rows:
            key = (str(r["_lobe_id"]), int(r["engram_id"]))
            if key not in seen_keys and len(merged) < limit:
                seen_keys.add(key)
                merged.append(r)

        method = primary["method"]
        if method == "none" and cross_rows:
            method = "cross_category_lexical"
        return {
            "rows": merged[:limit],
            "exact": None,
            "exact_lobe_id": "",
            "exact_lobe_name": "",
            "cross_category_exact": False,
            "neural_hits": primary["neural_hits"],
            "mounted": primary["mounted"],
            "method": method,
            "scanned_other_lobes": scanned,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def _locate_target_engram(
        self,
        engine: Any,
        lobe_id: str,
        target_engram_id: Optional[int],
        target_query: str,
        *,
        history: Optional[Sequence[Dict[str, str]]] = None,
        recent_stored: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Locate the exact engram inside ONLY `lobe_id` (strictly scoped, never cross-lobe)."""
        rows = engine.list_lobe_engrams(lobe_id, limit=300)
        if not rows:
            return None
        if target_engram_id is not None:
            for r in rows:
                if int(r["engram_id"]) == int(target_engram_id):
                    return r
            return None

        # If this turn is a short reference / nudge ('你倒是修改啊', '删掉刚才那条') and recent
        # history recorded a write in this exact category, jump directly to that engram.
        if recent_stored and str(recent_stored.get("lobe_id") or "") == lobe_id:
            if _is_short_action_nudge(target_query) or re.search(
                r"(?:刚才|刚刚|上一条|最近|那条|这条|上面|前文)", target_query or ""
            ):
                rec_eid = int(recent_stored["engram_id"])
                for r in rows:
                    if int(r["engram_id"]) == rec_eid:
                        return r

        # Build an enriched search query using recent history when the current turn is terse.
        effective_query = (target_query or "").strip()
        if history and (len(effective_query) < 20 or _is_short_action_nudge(effective_query)):
            ctx_q = _build_recall_context_query(effective_query, "", history)
            if ctx_q:
                effective_query = ctx_q

        # 1) Try neural recall probe strictly scoped to `[lobe_id]` if available.
        if hasattr(engine, "intercept_thought_indices"):
            try:
                engine._ensure_lobe_index_loaded(lobe_id)
                hit = engine.intercept_thought_indices(
                    effective_query, query_lobes=[lobe_id], max_fetch=1
                )
                matched_keys = hit.get("matched_keys") or []
                if hit.get("triggered") and matched_keys:
                    hit_lid, hit_eid = matched_keys[0]
                    if str(hit_lid) == lobe_id:
                        for r in rows:
                            if int(r["engram_id"]) == int(hit_eid):
                                return r
            except Exception:
                pass

        # 2) Lexical overlap scoring strictly within `lobe_id`.
        q_terms = _tokenize_terms(effective_query)
        best_row = None
        best_score = 0
        for r in rows:
            r_terms = _tokenize_terms(r["raw_text"])
            overlap = len(q_terms & r_terms)
            if overlap > best_score:
                best_score = overlap
                best_row = r
        if best_row is not None and best_score > 0:
            return best_row
        # If there is only 1 memory in the lobe, unambiguously select it.
        if len(rows) == 1:
            return rows[0]
        return None

    # ------------------------------------------------------------------ #
    # Stage 2 storage: mount -> conscious recall -> AI compose -> write -> AI receipt
    # ------------------------------------------------------------------ #
    def _recall_similar_engrams(
        self, engine: Any, lobe_id: str, query_text: str, limit: int = 5, context_query: str = ""
    ) -> Dict[str, Any]:
        """
        Mount `lobe_id` and look for memories similar to `query_text` inside ONLY that category:
        first the engine's pure-forward conscious recall (`intercept_thought_indices`), then the
        lexical duplicate/overlap check as a complement. Never touches any other category.

        `context_query` (the turn plus the previous user turn / routed hint) widens the search so a
        short follow-up still finds the memory it refines. Exact-duplicate detection stays on
        `query_text` alone, so resubmitting the identical text still short-circuits as before.
        """
        t0 = time.perf_counter()
        out: Dict[str, Any] = {"rows": [], "exact": None, "neural_hits": 0, "mounted": False, "method": "none", "ms": 0.0}
        if not lobe_id or lobe_id not in engine.lobes:
            return out
        all_rows = engine.list_lobe_engrams(lobe_id, limit=200)
        if not all_rows:
            out["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return out
        by_id = {int(r["engram_id"]): r for r in all_rows}
        try:
            engine._ensure_lobe_index_loaded(lobe_id)
            if hasattr(engine, "touch_lobes"):
                engine.touch_lobes([lobe_id])
            out["mounted"] = True
        except Exception:
            pass

        picked: List[Dict[str, Any]] = []
        seen: Set[int] = set()
        if out["mounted"] and hasattr(engine, "intercept_thought_indices"):
            try:
                hit = engine.intercept_thought_indices(
                    (context_query or query_text or "")[:2000], query_lobes=[lobe_id], max_fetch=limit
                )
                for kp in hit.get("matched_keys") or []:
                    if not isinstance(kp, (list, tuple)) or len(kp) != 2 or str(kp[0]) != lobe_id:
                        continue
                    eid = int(kp[1])
                    row = by_id.get(eid)
                    if row is None and hasattr(engine, "get_engram"):
                        row = engine.get_engram(lobe_id, eid)
                    if row is not None and eid not in seen:
                        seen.add(eid)
                        picked.append(row)
                out["neural_hits"] = len(picked)
            except Exception:
                pass

        exact, lexical = self._find_related_engrams(engine, lobe_id, query_text, limit=limit)
        out["exact"] = exact
        extra: List[Dict[str, Any]] = []
        ctx = (context_query or "").strip()
        if ctx and ctx != (query_text or "").strip():
            _, extra = self._find_related_engrams(engine, lobe_id, ctx, limit=limit)
        for row in ([exact] if exact is not None else []) + list(lexical) + list(extra):
            eid = int(row["engram_id"])
            if eid not in seen:
                seen.add(eid)
                picked.append(row)
        out["rows"] = picked[:limit]
        out["method"] = "neural+lexical" if out["neural_hits"] else "lexical"
        out["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return out

    @staticmethod
    def _llm_collect(
        engine: Any,
        prompt: str,
        *,
        max_tokens: int,
        thinking_level: str,
        thinking_budget: Optional[int],
        thinking_parts: List[str],
        answer_parts: Optional[List[str]] = None,
    ) -> Generator[Dict[str, Any], None, str]:
        """
        Run one memory-free generation pass on the loaded model. Thinking is forwarded live;
        answer text is streamed as `delta` only when `answer_parts` is given. Returns the text.
        """
        out: List[str] = []
        for evt in engine.stream_chat_v9(
            prompt,
            history=[],
            auto_memorize=False,
            max_tokens=max_tokens,
            thinking_level=thinking_level,
            thinking_budget=thinking_budget,
            query_lobes=[],
            write_lobe=None,
            enable_recall_memory=False,
            enable_prompt_injection=False,
            enable_live_listen=False,
        ):
            td_raw = evt.get("thought_delta") or evt.get("thinking_delta")
            if td_raw:
                td = str(td_raw)
                thinking_parts.append(td)
                yield {"thinking_delta": td}
            if evt.get("delta"):
                dt = str(evt["delta"])
                out.append(dt)
                if answer_parts is not None:
                    answer_parts.append(dt)
                    yield {"delta": dt}
        return "".join(out)

    def _compose_memory_with_ai(
        self,
        engine: Any,
        *,
        source: str,
        mode: str,
        lobe_name: str,
        lobe_desc: str,
        similar_rows: Sequence[Dict[str, Any]],
        hint: str,
        thinking_level: Optional[str],
        thinking_parts: List[str],
        history_digest: str = "",
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """Let the loaded model decide store / update / duplicate / skip and write the memory text itself."""
        t0 = time.perf_counter()
        fallback_content = (source if mode == "add" else (hint or "")).strip()
        result: Dict[str, Any] = {
            "verdict": "store",
            "duplicate_of": None,
            "update_of": None,
            "content": "",
            "raw": "",
            "fallback": False,
        }
        if hasattr(engine, "stream_chat_v9"):
            header = "\n[阶段 2 · AI 基于完整原文整理待存储的记忆]\n"
            thinking_parts.append(header)
            yield {"thinking_delta": header}
            prompt = _build_memory_compose_prompt(
                source,
                mode=mode,
                lobe_name=lobe_name,
                lobe_desc=lobe_desc,
                similar_rows=similar_rows,
                hint=hint,
                history_digest=history_digest,
            )
            c_think, c_budget = _stage_thinking_policy(thinking_level)
            try:
                raw = yield from self._llm_collect(
                    engine,
                    prompt,
                    max_tokens=_compose_max_tokens(source),
                    thinking_level=c_think,
                    thinking_budget=c_budget,
                    thinking_parts=thinking_parts,
                )
                result["raw"] = raw
                result.update(_parse_memory_compose_output(raw, [int(r["engram_id"]) for r in similar_rows]))
            except Exception as exc:
                note = f"[记忆整理失败，回退为原文存储：{exc}]\n"
                thinking_parts.append(note)
                yield {"thinking_delta": note}
        if mode == "add" and result["verdict"] == "skip":
            # The user explicitly asked to store it: a 'skip' verdict is not allowed here.
            result["verdict"] = "store"
        content = strip_unconfirmed_tag(str(result.get("content") or "")).strip()
        if result["verdict"] == "update" and len(content) < 2:
            # An update with no merged text would wipe the old memory: append instead.
            result["verdict"] = "store"
            result["update_of"] = None
        if result["verdict"] == "store" and len(content) < 2:
            content = fallback_content
            result["fallback"] = True
            if not content:
                result["verdict"] = "skip"
        result["content"] = content
        result["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return result

    @staticmethod
    def _list_all_lobe_engrams(engine: Any, lobe_id: str) -> List[Dict[str, Any]]:
        """
        Return every engram in `lobe_id` without losing rows past `list_lobe_engrams`'s
        1000-row SQLite cap when an entire category is migrated or merged.
        """
        if not lobe_id or lobe_id not in engine.lobes:
            return []
        rows = list(engine.list_lobe_engrams(lobe_id, limit=10000))
        seen = {int(r["engram_id"]) for r in rows}
        doc_ts = getattr(engine, "doc_timestamps", None)
        if isinstance(doc_ts, dict) and hasattr(engine, "get_engram"):
            lobe_ts = doc_ts.get(lobe_id) or {}
            if len(lobe_ts) > len(seen):
                for raw_eid in sorted((int(k) for k in lobe_ts.keys()), reverse=True):
                    if raw_eid not in seen:
                        extra = engine.get_engram(lobe_id, raw_eid)
                        if extra is not None:
                            seen.add(raw_eid)
                            rows.append(extra)
        return rows

    def _cleanup_merged_empty_source_lobe(
        self, engine: Any, source_lid: str, dest_lid: str
    ) -> bool:
        """
        Remove `source_lid` ONLY after a category merge has migrated all its memories into
        `dest_lid` and verified zero memories remain in `source_lid`. Never touches router lobes.
        """
        if (
            not source_lid
            or not dest_lid
            or source_lid == dest_lid
            or source_lid not in engine.lobes
            or dest_lid not in engine.lobes
        ):
            return False
        src_info = engine.lobes[source_lid]
        if getattr(src_info, "lobe_type", "normal") == "router":
            return False
        if not hasattr(engine, "delete_lobe"):
            return False
        if engine.list_lobe_engrams(source_lid, limit=1):
            return False
        src_proj = lobe_project_name(src_info)
        dst_proj = lobe_project_name(engine.lobes[dest_lid])
        del_res = engine.delete_lobe(source_lid)
        if not isinstance(del_res, dict) or not del_res.get("ok"):
            return False
        if src_proj and not dst_proj:
            try:
                self._bind_project(engine, dest_lid, src_proj)
            except Exception:
                pass
        return True

    def _plan_move_with_ai(
        self,
        engine: Any,
        *,
        user_text: str,
        dec: RouteDecision,
        history_digest: str,
        thinking_level: Optional[str],
        thinking_parts: List[str],
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """
        Stage-2 AI Move Planner: hands the full user message, recent dialog, live global catalog,
        and real candidate engrams to the loaded AI model so 100% of migration decisions
        (confirm vs cancel, exact source lobe & engram IDs or full-category merge, existing vs new
        destination category) are made by the AI with zero hardcoded keyword matching.
        """
        t0 = time.perf_counter()
        catalog = self.get_global_catalog(engine)
        by_id = {str(c["lobe_id"]): c for c in catalog}
        by_name_low = {str(c["name"]).strip().lower(): str(c["lobe_id"]) for c in catalog}
        cur_model_name = (
            getattr(engine, "current_model_name", "")
            or getattr(engine, "current_model_id", "")
            or "当前模型"
        )
        other_model_lobes = [
            {
                "lobe_id": lid,
                "name": info.name,
                "model_name": getattr(info, "model_name", "") or getattr(info, "model_id", "") or "其他模型",
            }
            for lid, info in engine.lobes.items()
            if getattr(info, "lobe_type", "normal") == "global"
            and not engine._is_lobe_compatible_with_path(info, engine.current_model_path)
        ]

        # Gather real engrams from candidate source/target lobe(s) so the AI sees actual DB entries.
        # Prioritize Stage-1 selected categories and categories mentioned in the turn or recent dialog
        # so multi-category merges are never pushed past the 6-category window in large catalogs.
        candidates: List[Tuple[str, str, Sequence[Dict[str, Any]]]] = []
        all_engram_ids_by_lobe: Dict[str, List[int]] = {}
        picked_lids: List[str] = []
        priority_lids: Set[str] = set()
        for raw_lid in (
            [dec.source_lobe_id]
            + list(dec.target_lobe_ids)
            + _match_catalog_lobes(user_text, catalog)
            + (_match_catalog_lobes(history_digest, catalog) if history_digest else [])
        ):
            if raw_lid and raw_lid in by_id and raw_lid not in picked_lids:
                picked_lids.append(raw_lid)
                priority_lids.add(raw_lid)
        for item in catalog:
            lid = str(item["lobe_id"])
            if lid not in picked_lids and len(picked_lids) < max(6, min(8, len(priority_lids))):
                picked_lids.append(lid)
        for idx, lid in enumerate(picked_lids):
            full_rows = self._list_all_lobe_engrams(engine, lid)
            all_engram_ids_by_lobe[lid] = sorted(int(r["engram_id"]) for r in full_rows)
            lim = 40 if (idx == 0 or lid in priority_lids) else 15
            rows = full_rows[:lim]
            if rows or lid in priority_lids:
                candidates.append((lid, str(by_id[lid]["name"]), rows))

        stage1_hint = {
            "reason": dec.reason,
            "source_lobe_id": dec.source_lobe_id,
            "dest_lobe_id": dec.target_lobe_ids[0] if dec.target_lobe_ids else "",
            "new_lobe_name": dec.new_lobe_name,
            "new_lobe_description": dec.new_lobe_description,
            "target_engram_id": dec.target_engram_id,
        }

        parsed: Optional[Dict[str, Any]] = None
        if hasattr(engine, "stream_chat_v9"):
            header = "\n[阶段 2 · AI 复核并规划记忆迁移方案]\n"
            thinking_parts.append(header)
            yield {"thinking_delta": header}
            yield {
                "router_stage": "checking_existing",
                "step": 3,
                "message": "🧠 正在由 AI 结合完整上下文与记忆内容规划迁移方案…",
            }
            prompt = _build_move_plan_prompt(
                user_text,
                history_digest=history_digest,
                catalog=catalog,
                other_model_lobes=other_model_lobes,
                current_model_name=cur_model_name,
                candidate_engrams_by_lobe=candidates,
                stage1_hint=stage1_hint,
                all_engram_ids_by_lobe=all_engram_ids_by_lobe,
            )
            m_think, m_budget = _stage_thinking_policy(thinking_level)
            if m_think != "off" and m_budget is not None:
                # Prevent `<think>` from truncating mid-rule before inspecting candidate engram IDs.
                m_budget = max(m_budget, 512)
            try:
                raw = yield from self._llm_collect(
                    engine,
                    prompt,
                    max_tokens=768,
                    thinking_level=m_think,
                    thinking_budget=m_budget,
                    thinking_parts=thinking_parts,
                )
                parsed = _extract_json_object(raw)
            except Exception as exc:
                note = f"[AI 迁移规划失败：{exc}]\n"
                thinking_parts.append(note)
                yield {"thinking_delta": note}

        plan_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not isinstance(parsed, dict):
            return {
                "confirm_move": False,
                "reason": "move_plan_unparseable",
                "source_lobe_id": "",
                "source_engram_ids": [],
                "move_all_from_source": False,
                "delete_source_lobe": False,
                "dest_lobe_id": "",
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": "AI 迁移规划未能生成有效结构化方案，为避免误操作，本次未执行任何迁移或建类。",
                "ms": plan_ms,
            }

        def _parse_plan_bool(val: Any) -> bool:
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                return val.strip().lower() in ("true", "1", "yes")
            return bool(val)

        confirm = _parse_plan_bool(parsed.get("confirm_move"))

        ai_reason = str(parsed.get("reason") or "").strip()
        cancel_reply = str(parsed.get("cancel_reply") or "").strip()
        if not confirm:
            return {
                "confirm_move": False,
                "reason": ai_reason or "move_cancelled_by_ai",
                "source_lobe_id": "",
                "source_engram_ids": [],
                "move_all_from_source": False,
                "delete_source_lobe": False,
                "dest_lobe_id": "",
                "new_lobe_name": "",
                "new_lobe_description": "",
                "cancel_reply": cancel_reply or (
                    f"AI 复核后判断当前请求不需要执行记忆迁移（{ai_reason}），未改动任何记忆或分类。"
                    if ai_reason
                    else "AI 复核后判断当前请求并非记忆迁移操作，未改动任何记忆或分类。"
                ),
                "ms": plan_ms,
            }

        src_lids = self._resolve_valid_lobe_ids(parsed.get("source_lobe_id"), catalog)
        source_lid = src_lids[0] if src_lids else ""
        dest_lids = self._resolve_valid_lobe_ids(parsed.get("dest_lobe_id"), catalog)
        dest_lid = next((x for x in dest_lids if x != source_lid), "")
        new_name = _clean_category_candidate(str(parsed.get("new_lobe_name") or "").strip()) or str(
            parsed.get("new_lobe_name") or ""
        ).strip()
        new_desc = str(parsed.get("new_lobe_description") or "").strip()

        if source_lid and source_lid in by_id and new_name:
            if new_name.strip().lower() == str(by_id[source_lid]["name"]).strip().lower():
                new_name = ""
        if not dest_lid and new_name:
            exact_existing = by_name_low.get(new_name.lower())
            if exact_existing and exact_existing != source_lid:
                dest_lid = exact_existing
                new_name = ""

        raw_move_all = (
            parsed.get("move_all_from_source")
            if parsed.get("move_all_from_source") is not None
            else (
                parsed.get("move_all")
                if parsed.get("move_all") is not None
                else parsed.get("merge_categories")
            )
        )
        move_all = _parse_plan_bool(raw_move_all)

        raw_ids = parsed.get("source_engram_ids")
        if raw_ids is None and parsed.get("source_engram_id") is not None:
            raw_ids = [parsed.get("source_engram_id")]
        elif isinstance(raw_ids, (int, str)):
            raw_ids = [raw_ids]
        eids: List[int] = []
        if isinstance(raw_ids, list):
            for x in raw_ids:
                if x is None or isinstance(x, bool):
                    continue
                s = str(x).strip().lstrip("#")
                if s.lower() in ("*", "all", "全部"):
                    move_all = True
                elif s.isdigit():
                    val = int(s)
                    if val not in eids:
                        eids.append(val)

        raw_del_lobe = (
            parsed.get("delete_source_lobe")
            if parsed.get("delete_source_lobe") is not None
            else (
                parsed.get("remove_source_lobe")
                if parsed.get("remove_source_lobe") is not None
                else parsed.get("merge_categories")
            )
        )
        delete_source_lobe = bool(move_all and _parse_plan_bool(raw_del_lobe))

        return {
            "confirm_move": True,
            "reason": ai_reason,
            "source_lobe_id": source_lid,
            "source_engram_ids": eids,
            "move_all_from_source": move_all,
            "delete_source_lobe": delete_source_lobe,
            "dest_lobe_id": dest_lid,
            "new_lobe_name": new_name,
            "new_lobe_description": new_desc,
            "cancel_reply": cancel_reply,
            "ms": plan_ms,
        }

    def _plan_delete_with_ai(
        self,
        engine: Any,
        *,
        user_text: str,
        target_lid: str,
        dec: RouteDecision,
        all_rows: Sequence[Dict[str, Any]],
        history_digest: str,
        thinking_level: Optional[str],
        thinking_parts: List[str],
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """
        Stage-2 AI Delete Planner: inspects ALL actual engrams & timestamps in `target_lid`
        before executing any semantic / cleanup deletion (where the user did not type an
        explicit `#N`). Supports single deletion, batch cleanup, or safe cancellation with a
        clear candidate list when ambiguous.
        """
        t0 = time.perf_counter()
        info = engine.lobes[target_lid]
        now_ts = time.time()
        ordered_rows = sorted(
            all_rows,
            key=lambda r: (float(r.get("created_at") or 0.0), int(r["engram_id"])),
        )
        valid_ids = {int(r["engram_id"]) for r in ordered_rows}
        shown_rows = ordered_rows[:60]

        def _candidate_overview(limit: int = 8) -> str:
            lines = []
            for r in ordered_rows[:limit]:
                eid = int(r["engram_id"])
                c_ts = float(r.get("created_at") or 0.0)
                c_str = _iso_ts(c_ts) if c_ts > 0 else "时间未知"
                txt = strip_unconfirmed_tag(str(r.get("raw_text") or "")).strip().replace("\n", " / ")
                if len(txt) > 90:
                    txt = txt[:90] + "…"
                lines.append(f"- `#{eid}`（{c_str}）：{txt}")
            if len(ordered_rows) > limit:
                lines.append(f"- … 等共 {len(ordered_rows)} 条记录")
            return "\n".join(lines)

        stage1_hint = {
            "reason": dec.reason,
            "target_lobe_id": target_lid,
            "target_memory_query": dec.target_memory_query,
            "stage1_engram_id": dec.target_engram_id,
        }

        header = "\n[阶段 2 · AI 核对分类全部记忆与时间戳并规划删除方案]\n"
        thinking_parts.append(header)
        yield {"thinking_delta": header}
        yield {
            "router_stage": "checking_existing",
            "step": 3,
            "message": f"🧠 正在核对「{info.name}」全部记忆与时间戳以确认待删除条目…",
        }
        prompt = _build_delete_plan_prompt(
            user_text,
            lobe_id=target_lid,
            lobe_name=info.name,
            lobe_desc=getattr(info, "description", "") or "",
            rows=shown_rows,
            total_count=len(ordered_rows),
            now_ts=now_ts,
            history_digest=history_digest,
            stage1_hint=stage1_hint,
        )
        d_think, d_budget = _stage_thinking_policy(thinking_level)
        if d_think != "off" and d_budget is not None:
            d_budget = max(d_budget, 384)
        parsed: Optional[Dict[str, Any]] = None
        try:
            raw = yield from self._llm_collect(
                engine,
                prompt,
                max_tokens=512,
                thinking_level=d_think,
                thinking_budget=d_budget,
                thinking_parts=thinking_parts,
            )
            parsed = _extract_json_object(raw)
        except Exception as exc:
            note = f"[AI 删除核对失败：{exc}]\n"
            thinking_parts.append(note)
            yield {"thinking_delta": note}

        plan_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not isinstance(parsed, dict):
            return {
                "confirm_delete": False,
                "reason": "delete_plan_unparseable",
                "delete_engram_ids": [],
                "cancel_reply": (
                    f"AI 核对「{info.name}」待删除条目时未返回有效方案，为防误删本次未执行任何删除。\n\n"
                    f"当前分类共有 {len(ordered_rows)} 条记忆：\n{_candidate_overview()}\n\n"
                    "请直接指明要删除的具体编号（例如「删除 #0」）。"
                ),
                "ms": plan_ms,
            }

        raw_confirm = parsed.get("confirm_delete")
        if isinstance(raw_confirm, bool):
            confirm = raw_confirm
        elif isinstance(raw_confirm, str):
            confirm = raw_confirm.strip().lower() in ("true", "1", "yes")
        else:
            confirm = bool(raw_confirm)

        ai_reason = str(parsed.get("reason") or "").strip()
        cancel_reply = str(parsed.get("cancel_reply") or "").strip()

        raw_ids = parsed.get("delete_engram_ids")
        if raw_ids is None and parsed.get("delete_engram_id") is not None:
            raw_ids = [parsed.get("delete_engram_id")]
        elif isinstance(raw_ids, (int, str)):
            raw_ids = [raw_ids]
        del_ids: List[int] = []
        if isinstance(raw_ids, list):
            for x in raw_ids:
                if x is None or isinstance(x, bool):
                    continue
                s = str(x).strip().lstrip("#")
                if s.isdigit():
                    v = int(s)
                    if v in valid_ids and v not in del_ids:
                        del_ids.append(v)

        if not confirm or not del_ids:
            default_cancel = (
                f"核对「{info.name}」的全部记忆后，暂未执行删除"
                + (f"（{ai_reason}）" if ai_reason else "")
                + f"。\n\n当前分类现存 {len(ordered_rows)} 条记忆：\n{_candidate_overview()}\n\n"
                "如需精准删除，请直接回复具体编号（例如「删除 #0」）。"
            )
            return {
                "confirm_delete": False,
                "reason": ai_reason or "delete_cancelled_by_ai",
                "delete_engram_ids": [],
                "cancel_reply": cancel_reply or default_cancel,
                "ms": plan_ms,
            }

        return {
            "confirm_delete": True,
            "reason": ai_reason,
            "delete_engram_ids": del_ids,
            "cancel_reply": "",
            "ms": plan_ms,
        }

    def _gather_route_plan_context(
        self,
        engine: Any,
        *,
        user_text: str,
        dec: RouteDecision,
        history_digest: str,
    ) -> Tuple[
        List[Dict[str, Any]],
        Dict[str, Dict[str, Any]],
        Dict[str, str],
        str,
        List[Dict[str, Any]],
        List[Tuple[str, str, int, Sequence[Dict[str, Any]]]],
    ]:
        """Collect live global catalog, other-model lobes, and bounded memory previews for Stage-2 route planners."""
        catalog = self.get_global_catalog(engine)
        by_id = {str(c["lobe_id"]): c for c in catalog}
        by_name_low = {str(c["name"]).strip().lower(): str(c["lobe_id"]) for c in catalog}
        cur_model_name = (
            getattr(engine, "current_model_name", "")
            or getattr(engine, "current_model_id", "")
            or "当前模型"
        )
        other_model_lobes = [
            {
                "lobe_id": lid,
                "name": info.name,
                "model_name": getattr(info, "model_name", "") or getattr(info, "model_id", "") or "其他模型",
            }
            for lid, info in engine.lobes.items()
            if getattr(info, "lobe_type", "normal") == "global"
            and not engine._is_lobe_compatible_with_path(info, engine.current_model_path)
        ]
        picked_lids: List[str] = []
        priority_lids: Set[str] = set()
        for raw_lid in (
            [dec.source_lobe_id]
            + list(dec.target_lobe_ids)
            + _match_catalog_lobes(user_text, catalog)
            + (_match_catalog_lobes(history_digest, catalog) if history_digest else [])
        ):
            if raw_lid and raw_lid in by_id and raw_lid not in picked_lids:
                picked_lids.append(raw_lid)
                priority_lids.add(raw_lid)
        for item in catalog:
            lid = str(item["lobe_id"])
            if lid not in picked_lids and len(picked_lids) < max(6, min(10, len(priority_lids) + 2)):
                picked_lids.append(lid)
        candidates: List[Tuple[str, str, int, Sequence[Dict[str, Any]]]] = []
        for lid in picked_lids:
            full_rows = self._list_all_lobe_engrams(engine, lid)
            lim = 12 if lid in priority_lids else 5
            candidates.append((lid, str(by_id[lid]["name"]), len(full_rows), full_rows[:lim]))
        return catalog, by_id, by_name_low, cur_model_name, other_model_lobes, candidates

    @staticmethod
    def _parse_plan_bool(val: Any) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("true", "1", "yes")
        return bool(val)

    def _plan_edit_lobe_with_ai(
        self,
        engine: Any,
        *,
        user_text: str,
        dec: RouteDecision,
        history_digest: str,
        thinking_level: Optional[str],
        thinking_parts: List[str],
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """Stage-2 AI Route Edit Planner: verifies target route and decides exact new name / description."""
        t0 = time.perf_counter()
        catalog, by_id, by_name_low, cur_model_name, other_model_lobes, candidates = (
            self._gather_route_plan_context(
                engine, user_text=user_text, dec=dec, history_digest=history_digest
            )
        )
        stage1_hint = {
            "reason": dec.reason,
            "target_lobe_id": dec.target_lobe_ids[0] if dec.target_lobe_ids else "",
            "new_name": dec.new_lobe_name,
            "new_description": dec.new_lobe_description,
        }
        parsed: Optional[Dict[str, Any]] = None
        if hasattr(engine, "stream_chat_v9"):
            header = "\n[阶段 2 · AI 复核并规划记忆路由编辑方案]\n"
            thinking_parts.append(header)
            yield {"thinking_delta": header}
            yield {
                "router_stage": "checking_existing",
                "step": 3,
                "message": "🧠 正在由 AI 核对记忆路由元信息并规划重命名/简介修改方案…",
            }
            prompt = _build_edit_lobe_plan_prompt(
                user_text,
                history_digest=history_digest,
                catalog=catalog,
                other_model_lobes=other_model_lobes,
                current_model_name=cur_model_name,
                candidate_engrams_by_lobe=candidates,
                stage1_hint=stage1_hint,
            )
            e_think, e_budget = _stage_thinking_policy(thinking_level)
            if e_think != "off" and e_budget is not None:
                e_budget = max(e_budget, 384)
            try:
                raw = yield from self._llm_collect(
                    engine,
                    prompt,
                    max_tokens=512,
                    thinking_level=e_think,
                    thinking_budget=e_budget,
                    thinking_parts=thinking_parts,
                )
                parsed = _extract_json_object(raw)
            except Exception as exc:
                note = f"[AI 路由编辑规划失败：{exc}]\n"
                thinking_parts.append(note)
                yield {"thinking_delta": note}

        plan_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not isinstance(parsed, dict):
            return {
                "confirm_edit": False,
                "reason": "edit_lobe_plan_unparseable",
                "target_lobe_id": "",
                "new_name": "",
                "new_description": "",
                "cancel_reply": "AI 路由编辑规划未能生成有效结构化方案，为避免误改，本次未修改任何记忆路由。",
                "ms": plan_ms,
            }

        confirm = self._parse_plan_bool(parsed.get("confirm_edit"))
        ai_reason = str(parsed.get("reason") or "").strip()
        cancel_reply = str(parsed.get("cancel_reply") or "").strip()
        if not confirm:
            return {
                "confirm_edit": False,
                "reason": ai_reason or "edit_cancelled_by_ai",
                "target_lobe_id": "",
                "new_name": "",
                "new_description": "",
                "cancel_reply": cancel_reply or "AI 判断当前不需要修改记忆路由元信息，未做任何更改。",
                "ms": plan_ms,
            }

        raw_tid = str(parsed.get("target_lobe_id") or "").strip()
        target_lid = raw_tid if raw_tid in by_id else by_name_low.get(raw_tid.lower(), "")
        new_name = str(parsed.get("new_name") or "").strip()[:120]
        new_desc = str(parsed.get("new_description") or "").strip()[:500]
        if not target_lid:
            return {
                "confirm_edit": False,
                "reason": ai_reason or "target_lobe_not_found",
                "target_lobe_id": "",
                "new_name": "",
                "new_description": "",
                "cancel_reply": cancel_reply or "未能定位到当前模型下待编辑的记忆路由，请明确指明路由名称或 ID。",
                "ms": plan_ms,
            }
        return {
            "confirm_edit": True,
            "reason": ai_reason,
            "target_lobe_id": target_lid,
            "new_name": new_name,
            "new_description": new_desc,
            "cancel_reply": "",
            "ms": plan_ms,
        }

    def _plan_delete_lobe_with_ai(
        self,
        engine: Any,
        *,
        user_text: str,
        dec: RouteDecision,
        history_digest: str,
        thinking_level: Optional[str],
        thinking_parts: List[str],
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """Stage-2 AI Route Deletion Planner: verifies target route(s) before irreversible route & KV deletion."""
        t0 = time.perf_counter()
        catalog, by_id, by_name_low, cur_model_name, other_model_lobes, candidates = (
            self._gather_route_plan_context(
                engine, user_text=user_text, dec=dec, history_digest=history_digest
            )
        )
        stage1_hint = {
            "reason": dec.reason,
            "target_lobe_ids": list(dec.target_lobe_ids),
            "missing_category_name": dec.missing_category_name,
        }
        parsed: Optional[Dict[str, Any]] = None
        if hasattr(engine, "stream_chat_v9"):
            header = "\n[阶段 2 · AI 核对记忆路由删除方案]\n"
            thinking_parts.append(header)
            yield {"thinking_delta": header}
            yield {
                "router_stage": "checking_existing",
                "step": 3,
                "message": "🧠 正在由 AI 核对待删除的记忆路由与内容以防误删…",
            }
            prompt = _build_delete_lobe_plan_prompt(
                user_text,
                history_digest=history_digest,
                catalog=catalog,
                other_model_lobes=other_model_lobes,
                current_model_name=cur_model_name,
                candidate_engrams_by_lobe=candidates,
                stage1_hint=stage1_hint,
            )
            d_think, d_budget = _stage_thinking_policy(thinking_level)
            if d_think != "off" and d_budget is not None:
                d_budget = max(d_budget, 384)
            try:
                raw = yield from self._llm_collect(
                    engine,
                    prompt,
                    max_tokens=512,
                    thinking_level=d_think,
                    thinking_budget=d_budget,
                    thinking_parts=thinking_parts,
                )
                parsed = _extract_json_object(raw)
            except Exception as exc:
                note = f"[AI 路由删除核对失败：{exc}]\n"
                thinking_parts.append(note)
                yield {"thinking_delta": note}

        plan_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not isinstance(parsed, dict):
            return {
                "confirm_delete_lobe": False,
                "reason": "delete_lobe_plan_unparseable",
                "target_lobe_ids": [],
                "cancel_reply": "AI 路由删除核对未能生成有效结构化方案，为防误删本次未删除任何记忆路由。",
                "ms": plan_ms,
            }

        confirm = self._parse_plan_bool(parsed.get("confirm_delete_lobe"))
        ai_reason = str(parsed.get("reason") or "").strip()
        cancel_reply = str(parsed.get("cancel_reply") or "").strip()
        raw_tids = parsed.get("target_lobe_ids")
        if raw_tids is None and parsed.get("target_lobe_id"):
            raw_tids = [parsed.get("target_lobe_id")]
        elif isinstance(raw_tids, str):
            raw_tids = [raw_tids]
        target_lids: List[str] = []
        if isinstance(raw_tids, list):
            for x in raw_tids:
                s = str(x or "").strip()
                if not s:
                    continue
                resolved = s if s in by_id else by_name_low.get(s.lower(), "")
                if resolved and resolved not in target_lids:
                    target_lids.append(resolved)

        if not confirm or not target_lids:
            return {
                "confirm_delete_lobe": False,
                "reason": ai_reason or "delete_lobe_cancelled_by_ai",
                "target_lobe_ids": [],
                "cancel_reply": cancel_reply or "为防误删，本次未删除任何记忆路由。如需删除，请明确指明目标记忆路由名称。",
                "ms": plan_ms,
            }
        return {
            "confirm_delete_lobe": True,
            "reason": ai_reason,
            "target_lobe_ids": target_lids,
            "cancel_reply": "",
            "ms": plan_ms,
        }

    def _plan_merge_lobes_with_ai(
        self,
        engine: Any,
        *,
        user_text: str,
        dec: RouteDecision,
        history_digest: str,
        thinking_level: Optional[str],
        thinking_parts: List[str],
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """Stage-2 AI Route Merge Planner: verifies source route(s) -> dest route direct KV Cache merge."""
        t0 = time.perf_counter()
        catalog, by_id, by_name_low, cur_model_name, other_model_lobes, candidates = (
            self._gather_route_plan_context(
                engine, user_text=user_text, dec=dec, history_digest=history_digest
            )
        )
        stage1_hint = {
            "reason": dec.reason,
            "source_lobe_id": dec.source_lobe_id,
            "target_lobe_ids": list(dec.target_lobe_ids),
            "new_dest_name": dec.new_lobe_name,
            "new_dest_description": dec.new_lobe_description,
        }
        parsed: Optional[Dict[str, Any]] = None
        if hasattr(engine, "stream_chat_v9"):
            header = "\n[阶段 2 · AI 复核并规划记忆路由合并方案]\n"
            thinking_parts.append(header)
            yield {"thinking_delta": header}
            yield {
                "router_stage": "checking_existing",
                "step": 3,
                "message": "🧠 正在由 AI 核对源路由与目标路由并规划 KV Cache 直接合并方案…",
            }
            prompt = _build_merge_lobe_plan_prompt(
                user_text,
                history_digest=history_digest,
                catalog=catalog,
                other_model_lobes=other_model_lobes,
                current_model_name=cur_model_name,
                candidate_engrams_by_lobe=candidates,
                stage1_hint=stage1_hint,
            )
            m_think, m_budget = _stage_thinking_policy(thinking_level)
            if m_think != "off" and m_budget is not None:
                m_budget = max(m_budget, 512)
            try:
                raw = yield from self._llm_collect(
                    engine,
                    prompt,
                    max_tokens=640,
                    thinking_level=m_think,
                    thinking_budget=m_budget,
                    thinking_parts=thinking_parts,
                )
                parsed = _extract_json_object(raw)
            except Exception as exc:
                note = f"[AI 路由合并规划失败：{exc}]\n"
                thinking_parts.append(note)
                yield {"thinking_delta": note}

        plan_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not isinstance(parsed, dict):
            return {
                "confirm_merge": False,
                "reason": "merge_lobe_plan_unparseable",
                "source_lobe_ids": [],
                "dest_lobe_id": "",
                "new_dest_name": "",
                "new_dest_description": "",
                "cancel_reply": "AI 路由合并规划未能生成有效结构化方案，为避免误操作，本次未合并或删除任何记忆路由。",
                "ms": plan_ms,
            }

        confirm = self._parse_plan_bool(parsed.get("confirm_merge"))
        ai_reason = str(parsed.get("reason") or "").strip()
        cancel_reply = str(parsed.get("cancel_reply") or "").strip()
        if not confirm:
            return {
                "confirm_merge": False,
                "reason": ai_reason or "merge_cancelled_by_ai",
                "source_lobe_ids": [],
                "dest_lobe_id": "",
                "new_dest_name": "",
                "new_dest_description": "",
                "cancel_reply": cancel_reply or "AI 判断当前不需要执行记忆路由合并，未改动任何记忆路由。",
                "ms": plan_ms,
            }

        raw_dest = str(parsed.get("dest_lobe_id") or parsed.get("target_lobe_id") or "").strip()
        dest_lid = raw_dest if raw_dest in by_id else by_name_low.get(raw_dest.lower(), "")

        raw_srcs = parsed.get("source_lobe_ids")
        if raw_srcs is None and parsed.get("source_lobe_id"):
            raw_srcs = [parsed.get("source_lobe_id")]
        elif isinstance(raw_srcs, str):
            raw_srcs = [raw_srcs]
        src_lids: List[str] = []
        if isinstance(raw_srcs, list):
            for x in raw_srcs:
                s = str(x or "").strip()
                if not s:
                    continue
                resolved = s if s in by_id else by_name_low.get(s.lower(), "")
                if resolved and resolved != dest_lid and resolved not in src_lids:
                    src_lids.append(resolved)

        new_dest_name = str(parsed.get("new_dest_name") or "").strip()[:120]
        new_dest_desc = str(parsed.get("new_dest_description") or "").strip()[:500]
        if not dest_lid or not src_lids:
            return {
                "confirm_merge": False,
                "reason": ai_reason or "merge_endpoints_invalid",
                "source_lobe_ids": [],
                "dest_lobe_id": "",
                "new_dest_name": "",
                "new_dest_description": "",
                "cancel_reply": cancel_reply or "未能确定当前模型下待合并的源路由与目标路由（二者必须存在且不同），本次未执行合并。",
                "ms": plan_ms,
            }
        return {
            "confirm_merge": True,
            "reason": ai_reason,
            "source_lobe_ids": src_lids,
            "dest_lobe_id": dest_lid,
            "new_dest_name": new_dest_name,
            "new_dest_description": new_dest_desc,
            "cancel_reply": "",
            "ms": plan_ms,
        }

    def _store_with_ai(
        self,
        engine: Any,
        *,
        user_text: str,
        source: str,
        mode: str,
        hint: str,
        lobe_id: str,
        lobe_name_hint: str,
        create_lobe: Optional[Callable[[str], Dict[str, Any]]],
        thinking_level: Optional[str],
        thinking_parts: List[str],
        step: int,
        history_digest: str = "",
        context_query: str = "",
        project_scoped: bool = False,
    ) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
        """
        Full storage pipeline for one routed memory:
          1. retrieve from the target category AND scan other plausible existing global categories
             BEFORE creating any new category or writing, so existing memories are never duplicated;
          2. hand the FULL original text + recent dialog + recalled memories to the model, which
             composes the memory, merges it into an existing one (`更新 #id`), flags it a duplicate,
             or decides it is not worth storing;
          3. perform a final post-compose dedup check across existing categories before creating
             a new category or writing.
        Returns `{"status": stored|updated|duplicate|skipped, ...}`.
        """
        timings: Dict[str, Any] = {}
        lobe_name = engine.lobes[lobe_id].name if lobe_id in engine.lobes else lobe_name_hint
        lobe_desc = str(getattr(engine.lobes[lobe_id], "description", "") or "") if lobe_id in engine.lobes else ""
        has_any_global = bool(self.get_global_catalog(engine)) if not project_scoped else (lobe_id in engine.lobes)
        recall: Dict[str, Any] = {
            "rows": [],
            "exact": None,
            "exact_lobe_id": "",
            "exact_lobe_name": "",
            "cross_category_exact": False,
            "neural_hits": 0,
            "mounted": False,
            "method": "none",
            "scanned_other_lobes": 0,
            "ms": 0.0,
        }
        if lobe_id in engine.lobes or has_any_global:
            yield {
                "router_stage": "checking_existing",
                "step": step,
                "message": (
                    f"🔍 正在加载「{lobe_name}」并跨分类检索是否已有相似记忆…"
                    if lobe_id in engine.lobes
                    else "🔍 正在检索已有记忆分类，核查该内容是否已存在…"
                ),
            }
            recall = self._recall_similar_across_catalog(
                engine,
                lobe_id,
                source,
                context_query=context_query,
                project_scoped=project_scoped,
            )
            timings["recall_ms"] = recall["ms"]
            if recall["rows"]:
                lines = "\n".join(
                    (
                        f"  - [{r['_lobe_name']}] #{r['engram_id']}: {strip_unconfirmed_tag(str(r.get('raw_text') or ''))[:80]}"
                        if r.get("_cross_lobe")
                        else f"  - #{r['engram_id']}: {strip_unconfirmed_tag(str(r.get('raw_text') or ''))[:80]}"
                    )
                    for r in recall["rows"]
                )
                scope_label = f"「{lobe_name}」及其他已有分类" if recall.get("scanned_other_lobes") else f"「{lobe_name}」"
                note = f"🔍 在{scope_label}中召回到 {len(recall['rows'])} 条相似记忆（{recall['method']}）：\n{lines}\n"
            else:
                scope_label = f"「{lobe_name}」及其他已有分类" if recall.get("scanned_other_lobes") else f"「{lobe_name}」"
                note = f"🔍 在{scope_label}中未召回到相似记忆，将由 AI 整理后存储。\n"
            thinking_parts.append(note)
            yield {"thinking_delta": note}

        base = {
            "lobe_id": lobe_id,
            "lobe_name": lobe_name,
            "similar": list(recall["rows"]),
            "recall_method": recall["method"],
            "neural_hits": recall["neural_hits"],
            "auto_created_lobe": None,
            "timings": timings,
        }

        # Exact/normalized/truncated duplicate already exists in target OR another existing category:
        # do NOT create a new category and do NOT write a duplicate!
        if recall["exact"] is not None:
            ex_row = recall["exact"]
            ex_lid = str(recall.get("exact_lobe_id") or lobe_id)
            ex_name = str(recall.get("exact_lobe_name") or lobe_name)
            if recall.get("cross_category_exact"):
                note = f"ℹ️ 跨分类查重命中：该内容已存在于「{ex_name}」的记忆 #{ex_row['engram_id']} 中，未新建分类也未重复写入。\n"
                thinking_parts.append(note)
                yield {"thinking_delta": note}
            return {
                **base,
                "lobe_id": ex_lid,
                "lobe_name": ex_name,
                "status": "duplicate",
                "row": ex_row,
                "content": source,
                "compose": None,
                "cross_category_duplicate": bool(recall.get("cross_category_exact")),
                "similar": [r for r in recall["rows"] if r is not ex_row],
            }

        yield {
            "router_stage": "composing",
            "step": step,
            "message": "✍️ 正在由 AI 基于完整原文整理需要存储的记忆内容…",
        }
        comp = yield from self._compose_memory_with_ai(
            engine,
            source=source,
            mode=mode,
            lobe_name=lobe_name,
            lobe_desc=lobe_desc,
            similar_rows=recall["rows"],
            hint=hint,
            thinking_level=thinking_level,
            thinking_parts=thinking_parts,
            history_digest=history_digest,
        )
        timings["compose_ms"] = comp["ms"]
        content = comp["content"]
        if comp["verdict"] == "skip":
            note = "ℹ️ AI 判断这段话中没有需要长期记住的信息，本次不存储。\n"
            thinking_parts.append(note)
            yield {"thinking_delta": note}
            return {**base, "status": "skipped", "row": None, "content": "", "compose": comp}
        if comp["verdict"] == "update":
            # In-place updates remain strictly scoped to the target category (never cross-category).
            row = next(
                (
                    r for r in recall["rows"]
                    if not r.get("_cross_lobe")
                    and int(r["engram_id"]) == int(comp.get("update_of") or -1)
                ),
                None,
            )
            old_text = strip_unconfirmed_tag(str((row or {}).get("raw_text") or "")).strip()
            if row is None or _is_destructive_rewrite(old_text, content):
                note = (
                    f"⚠️ AI 要求更新记忆 #{comp.get('update_of')}，但合并后的正文会丢失原记忆内容，"
                    "已改为新增一条记忆以免丢失信息。\n"
                    if row is not None
                    else "⚠️ AI 要求更新的记忆不在目标分类召回范围内，已改为新增一条记忆。\n"
                )
                thinking_parts.append(note)
                yield {"thinking_delta": note}
                comp["verdict"] = "store"
                comp["update_of"] = None
            else:
                yield {
                    "router_stage": "updating",
                    "step": step,
                    "message": f"✏️ 本轮是对已有记忆 #{row['engram_id']} 的补全/更正，正在就地更新「{lobe_name}」…",
                }
                t_u0 = time.perf_counter()
                upd = self._update(engine, int(row["engram_id"]), content, lobe_id)
                timings["update_ms"] = round((time.perf_counter() - t_u0) * 1000.0, 1)
                note = (
                    f"✏️ AI 判断本轮在补全/更正已有记忆 #{row['engram_id']}，已就地合并更新：\n"
                    f"  - 原记忆：{old_text[:120]}\n"
                    f"  - 更新后：{content[:160]}\n"
                )
                thinking_parts.append(note)
                yield {"thinking_delta": note}
                return {
                    **base,
                    "status": "updated",
                    "row": upd,
                    "old_content": old_text,
                    "content": content,
                    "compose": comp,
                    "similar": [r for r in recall["rows"] if r is not row],
                }
        if comp["verdict"] == "duplicate":
            dup_lobe_hint = str(comp.get("duplicate_lobe_name") or "").strip().lower()
            row = None
            if dup_lobe_hint:
                row = next(
                    (
                        r for r in recall["rows"]
                        if int(r["engram_id"]) == int(comp["duplicate_of"])
                        and str(r.get("_lobe_name") or "").strip().lower() == dup_lobe_hint
                    ),
                    None,
                )
            if row is None:
                row = next((r for r in recall["rows"] if int(r["engram_id"]) == int(comp["duplicate_of"])), None)
            if row is not None:
                dup_lid = str(row.get("_lobe_id") or lobe_id)
                dup_name = str(row.get("_lobe_name") or lobe_name)
                is_cross = bool(row.get("_cross_lobe"))
                note = f"ℹ️ AI 判断该内容已被「{dup_name}」中的已有记忆 #{row['engram_id']} 完整覆盖，不重复写入。\n"
                thinking_parts.append(note)
                yield {"thinking_delta": note}
                return {
                    **base,
                    "lobe_id": dup_lid,
                    "lobe_name": dup_name,
                    "status": "duplicate",
                    "row": row,
                    "content": content,
                    "compose": comp,
                    "cross_category_duplicate": is_cross,
                    "similar": [r for r in recall["rows"] if r is not row],
                }

        # Final post-compose exact/normalized dedup check across target + other existing global categories
        # BEFORE lazily creating a new category or implanting!
        check_lids: List[str] = []
        if lobe_id in engine.lobes:
            check_lids.append(lobe_id)
        if not project_scoped:
            for item in self.get_global_catalog(engine):
                other_lid = str(item["lobe_id"])
                if other_lid not in check_lids and other_lid in engine.lobes and int(item.get("num_engrams") or 0) > 0:
                    check_lids.append(other_lid)
        for chk_lid in check_lids:
            exact_after, _ = self._find_related_engrams(engine, chk_lid, content, limit=0)
            if exact_after is not None:
                chk_name = engine.lobes[chk_lid].name
                is_cross = chk_lid != lobe_id
                if is_cross:
                    note = f"ℹ️ 整理后跨分类查重命中：该内容已存在于「{chk_name}」的记忆 #{exact_after['engram_id']} 中，未重复写入。\n"
                    thinking_parts.append(note)
                    yield {"thinking_delta": note}
                return {
                    **base,
                    "lobe_id": chk_lid,
                    "lobe_name": chk_name,
                    "status": "duplicate",
                    "row": exact_after,
                    "content": content,
                    "compose": comp,
                    "cross_category_duplicate": is_cross,
                    "similar": [r for r in recall["rows"] if int(r["engram_id"]) != int(exact_after["engram_id"]) or str(r.get("_lobe_id") or "") != chk_lid],
                }

        auto_created = None
        if lobe_id not in engine.lobes:
            if create_lobe is None:
                return {**base, "status": "skipped", "row": None, "content": "", "compose": comp}
            auto_created = create_lobe(content)
            lobe_id = str(auto_created["lobe_id"])
            lobe_name = engine.lobes[lobe_id].name
        yield {
            "router_stage": "writing",
            "step": step,
            "message": f"💾 正在将 AI 整理后的记忆写入「{lobe_name}」…",
        }
        t_w0 = time.perf_counter()
        now_ts = time.time()
        imp = self._implant(engine, content, lobe_id, now_ts)
        timings["write_ms"] = round((time.perf_counter() - t_w0) * 1000.0, 1)
        imp.setdefault("created_at", now_ts)
        imp.setdefault("updated_at", now_ts)
        return {
            **base,
            "status": "stored",
            "lobe_id": lobe_id,
            "lobe_name": lobe_name,
            "row": imp,
            "content": content,
            "compose": comp,
            "auto_created_lobe": auto_created,
        }

    def _stream_store_receipt(
        self,
        engine: Any,
        *,
        user_text: str,
        store: Dict[str, Any],
        thinking_parts: List[str],
        answer_parts: List[str],
    ) -> Generator[Dict[str, Any], None, str]:
        """Hand the storage result (status, category, id, stored text) back to the model for the reply."""
        row = store.get("row") or {}
        status = store.get("status")
        facts: Dict[str, Any] = {
            "status": status or "",
            "result_label": {
                "stored": "已成功写入一条新记忆",
                "updated": "本轮是对已有记忆的补全/更正，已就地合并更新该记忆（未新增重复条目）",
                "duplicate": "该内容已存在相同/已覆盖的记忆，未重复写入",
            }.get(status, "未写入"),
            "lobe_id": store.get("lobe_id", ""),
            "lobe_name": store.get("lobe_name", ""),
            "auto_created_lobe": bool(store.get("auto_created_lobe")),
            "engram_id": row.get("engram_id"),
            "time": _iso_ts(row.get("updated_at") or row.get("created_at") or 0) if row else "",
        }
        if status == "stored":
            facts["content"] = store.get("content", "")
        elif status == "updated":
            facts["content"] = store.get("content", "")
            facts["previous_content"] = store.get("old_content", "")
        elif row:
            facts["existing_content"] = strip_unconfirmed_tag(str(row.get("raw_text") or ""))
        facts["related"] = [
            f"#{r['engram_id']}: {strip_unconfirmed_tag(str(r.get('raw_text') or ''))[:90]}"
            for r in (store.get("similar") or [])[:3]
        ]
        text = ""
        if hasattr(engine, "stream_chat_v9"):
            yield {"router_stage": "answering", "step": 5, "message": "💬 正在根据存储结果生成回复…"}
            header = "\n[阶段 3 · AI 基于存储结果生成回复]\n"
            thinking_parts.append(header)
            yield {"thinking_delta": header}
            mark = len(answer_parts)
            try:
                text = yield from self._llm_collect(
                    engine,
                    _build_store_receipt_prompt(user_text, facts),
                    max_tokens=384,
                    thinking_level="off",
                    thinking_budget=None,
                    thinking_parts=thinking_parts,
                    answer_parts=answer_parts,
                )
            except Exception as exc:
                note = f"[回执生成失败：{exc}]\n"
                thinking_parts.append(note)
                yield {"thinking_delta": note}
                del answer_parts[mark:]
                text = ""
        if not text.strip():
            if status == "stored":
                text = f"已记住，并存入「{facts['lobe_name']}」。"
            elif status == "updated":
                text = f"已把补充的信息合并进「{facts['lobe_name']}」中原有的记忆 #{facts['engram_id']}。"
            else:
                text = f"「{facts['lobe_name']}」中已有相同的记忆，未重复写入。"
            answer_parts.append(text)
            yield {"delta": text}
        return text

    def stream_routed_request(
        self,
        engine: Any,
        user_text: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
        forced_action: Optional[str] = None,
        thinking_level: Optional[str] = None,
        max_tokens: Optional[int] = None,
        thinking_budget: Optional[int] = None,
        decision: Optional[RouteDecision] = None,
        use_llm_router: bool = True,
        project_name: Optional[str] = None,
        routing_mode: str = DEFAULT_ROUTER_MODE,
        scan_thinking_level: Optional[str] = None,
        scan_batch_size: Optional[int] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Execute the full two-stage Core Router pipeline (supporting both default
        3-bit KV routing and parallel loop/scan pre-routing) and yield structured events:
          - `{"router_stage": "scanning", ...}` (in loop/scan mode)
          - `{"router_stage": "routing", ...}`
          - `{"router_stage": "routed", "decision": {...}, "target_lobes": [...]}`
          - `{"thinking_delta": "..."}`
          - `{"delta": "..."}`
          - `{"done": True, "router_result": {...}, "answer": "...", "thinking": "..."}`
        """
        t0 = time.perf_counter()
        eff_mode = normalize_router_mode(routing_mode)
        eff_scan_thinking = normalize_scan_thinking_level(scan_thinking_level)
        eff_scan_batch = normalize_scan_batch_size(scan_batch_size)
        thinking_parts: List[str] = []
        history_digest = _build_history_digest(history)
        dec = decision
        if dec is None:
            if eff_mode == "scan":
                lbl = _SCAN_THINKING_LABELS.get(eff_scan_thinking, eff_scan_thinking)
                phase1_banner = f"[阶段 1 · 循环遍历探测路由（并发 {eff_scan_batch} · 探测思考：{lbl}）]\n"
            else:
                phase1_banner = "[阶段 1 · 核心路由记忆 (3-bit KV) 意图与分类分析]\n"
            thinking_parts.append(phase1_banner)
            yield {"thinking_delta": phase1_banner}
            for revt in self.route_request_stream(
                engine,
                user_text,
                history=history,
                forced_action=forced_action,
                thinking_level=thinking_level,
                use_llm_router=use_llm_router,
                project_name=project_name,
                routing_mode=eff_mode,
                scan_thinking_level=eff_scan_thinking,
                scan_batch_size=eff_scan_batch,
            ):
                if "router_decision" in revt:
                    dec = revt["router_decision"]
                elif revt.get("thinking_delta"):
                    td = str(revt["thinking_delta"])
                    thinking_parts.append(td)
                    yield {"thinking_delta": td}
                elif revt.get("router_stage"):
                    yield revt
            assert dec is not None
        elif dec.router_thinking:
            header = f"[阶段 1 · 核心路由分析 · {dec.action}]\n{dec.router_thinking}\n"
            thinking_parts.append(header)
            yield {"thinking_delta": header}

        # Say who decided. Until this existed there was no way to tell from the UI whether
        # the router model chose the action or a keyword guess stood in for it, which is
        # exactly the question a surprising route raises. The raw JSON goes out as a
        # structured `router_debug` event too, for MCP callers and the test suite.
        origin_line = (
            "→ 决策来源：路由模型 JSON\n"
            if dec.source == "llm"
            else "→ 决策来源：路由模型未产出可用 JSON，已按安全兜底处理（不会据此删除或改写记忆）\n"
        )
        thinking_parts.append(origin_line)
        yield {"thinking_delta": origin_line}
        if dec.raw_router_output:
            raw_line = f"→ 路由模型原始输出：{dec.raw_router_output[:400]}\n"
            thinking_parts.append(raw_line)
            yield {"thinking_delta": raw_line}
        yield {
            "router_debug": {
                "action": dec.action,
                "source": dec.source,
                "target_lobe_ids": list(dec.target_lobe_ids),
                "missing_category_name": dec.missing_category_name,
                "raw_router_output": dec.raw_router_output,
            }
        }

        catalog_now = self.get_global_catalog(engine)
        recent_stored = _extract_recent_stored_memory_from_history(history, catalog_now)
        source_lobe_name_hint = (
            engine.lobes[dec.source_lobe_id].name
            if dec.source_lobe_id and dec.source_lobe_id in engine.lobes
            else ""
        )
        target_names = [engine.lobes[lid].name for lid in dec.target_lobe_ids if lid in engine.lobes]
        store_lobe_name_hint = (
            engine.lobes[dec.store_lobe_id].name
            if dec.store_lobe_id and dec.store_lobe_id in engine.lobes
            else ""
        )
        if dec.reason:
            reason_line = f"→ 路由依据：{dec.reason}\n"
            thinking_parts.append(reason_line)
            yield {"thinking_delta": reason_line}
        yield {
            "router_stage": "routed",
            "step": 3,
            "routing_mode": eff_mode,
            "action": dec.action,
            "source_lobe_id": dec.source_lobe_id,
            "source_lobe_name": source_lobe_name_hint,
            "target_lobe_ids": list(dec.target_lobe_ids),
            "target_lobe_names": target_names,
            "missing_category_name": dec.missing_category_name,
            "new_lobe_name": dec.new_lobe_name,
            "store_memory": bool(dec.store_memory),
            "store_lobe_id": dec.store_lobe_id,
            "store_lobe_name": store_lobe_name_hint,
            "project_name": dec.project_name,
            "reason": dec.reason,
        }

        answer_parts: List[str] = []
        recalled_keys: List[Tuple[str, int]] = []

        # ----- 1) CREATE LOBE -----
        if dec.action == "create_lobe":
            name = (dec.new_lobe_name or dec.missing_category_name or "").strip()
            if not name:
                msg = "创建记忆分类失败：请提供要创建的记忆分类名称及简介描述（约 200 字）。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {"ok": False, "action": "create_lobe", "reason": "missing_name"},
                }
                return
            # Check if a global lobe with the same name (or the same project) already exists.
            for item in self.get_global_catalog(engine):
                same_project = bool(dec.project_name) and project_key(item.get("project_name")) == project_key(dec.project_name)
                if same_project or (not dec.project_name and item["name"].strip().lower() == name.lower()):
                    msg = (
                        f"全局记忆分类「{item['name']}」已存在（ID: `{item['lobe_id']}`），"
                        f"无需重复创建。简介：{item['description']}"
                    )
                    yield {"delta": msg}
                    yield {
                        "done": True,
                        "answer": msg,
                        "thinking": "".join(thinking_parts),
                        "router_result": {
                            "ok": True,
                            "action": "create_lobe",
                            "already_exists": True,
                            "lobe_id": item["lobe_id"],
                            "lobe_name": item["name"],
                        },
                    }
                    return
            desc = _fit_description_200(name, dec.new_lobe_description, user_text)
            new_lobe = self._create_global_lobe(engine, name, desc, dec.project_name)
            t_ps0 = time.perf_counter()
            self.sync_router_catalog(engine, force=False)
            post_sync_ms = round((time.perf_counter() - t_ps0) * 1000.0, 1)
            timings = {**dict(dec.timings_ms or {}), "post_sync_ms": post_sync_ms, "total_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
            t_line = f"⏱ 耗时定位：意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} ({timings.get('stage1_thinking', 'off')}) · 目录同步 {_fmt_ms(post_sync_ms)} · 总计 {_fmt_ms(timings['total_ms'])}\n"
            thinking_parts.append(t_line)
            yield {"thinking_delta": t_line}
            msg = (
                f"✅ 已创建新的全局记忆分类「{new_lobe['name']}」并自动同步至核心路由记忆（3-bit KV）：\n"
                f"- 分类 ID：`{new_lobe['lobe_id']}`\n"
                f"- 分类类型：{'项目记忆（项目名：' + new_lobe['project_name'] + '）' if new_lobe.get('project_name') else '全局记忆 (`global`)'}\n"
                f"- 索引架构：全隐藏层 (`hidden_ms`)\n"
                f"- 创建时间：{_iso_ts(new_lobe['created_at'])}\n"
                f"- 简介描述：{new_lobe['description']}"
            )
            yield {"delta": msg}
            yield {
                "done": True,
                "answer": msg,
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": True,
                    "action": "create_lobe",
                    "lobe_id": new_lobe["lobe_id"],
                    "lobe_name": new_lobe["name"],
                    "description": new_lobe["description"],
                    "index_mode": new_lobe["index_mode"],
                    "lobe_type": new_lobe["lobe_type"],
                    "project_name": new_lobe.get("project_name", ""),
                    "elapsed_ms": timings["total_ms"],
                    "timings_ms": timings,
                },
            }
            return

        # ----- 1.2) EDIT LOBE (100% AI-driven rename & description editing) -----
        if dec.action == "edit_lobe":
            plan = yield from self._plan_edit_lobe_with_ai(
                engine,
                user_text=user_text,
                dec=dec,
                history_digest=history_digest,
                thinking_level=thinking_level,
                thinking_parts=thinking_parts,
            )
            plan_ms = float(plan.get("ms") or 0.0)
            if not plan.get("confirm_edit"):
                msg = str(plan.get("cancel_reply") or "AI 判断当前不需要编辑记忆路由，未做任何更改。")
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "edit_lobe",
                        "reason": str(plan.get("reason") or "edit_cancelled_by_ai"),
                        "timings_ms": {**dict(dec.timings_ms or {}), "edit_plan_ms": plan_ms},
                    },
                }
                return

            target_lid = str(plan.get("target_lobe_id") or "")
            if (
                not target_lid
                or target_lid not in engine.lobes
                or getattr(engine.lobes[target_lid], "lobe_type", "normal") == "router"
                or not engine._is_lobe_compatible_with_path(engine.lobes[target_lid], engine.current_model_path)
            ):
                msg = "未能定位到当前模型下可编辑的目标记忆路由，未执行任何修改。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {"ok": False, "action": "edit_lobe", "reason": "target_lobe_not_found"},
                }
                return

            if dec.project_name:
                scoped_pid = find_project_lobe_id(engine, dec.project_name)
                if scoped_pid != target_lid:
                    msg = f"调用方已限定项目作用域「{dec.project_name}」，禁止跨项目编辑其他记忆路由。"
                    yield {"delta": msg}
                    yield {
                        "done": True,
                        "answer": msg,
                        "thinking": "".join(thinking_parts),
                        "router_result": {"ok": False, "action": "edit_lobe", "reason": "project_scope_mismatch"},
                    }
                    return

            info = engine.lobes[target_lid]
            old_name = str(info.name)
            old_desc = str(getattr(info, "description", "") or "")
            req_new_name = str(plan.get("new_name") or "").strip()
            req_new_desc = str(plan.get("new_description") or "").strip()
            eff_name = req_new_name if (req_new_name and req_new_name != old_name) else None
            eff_desc = req_new_desc if (req_new_desc and req_new_desc != old_desc) else None

            if eff_name is None and eff_desc is None:
                msg = f"记忆路由「{old_name}」（`{target_lid}`）的名称与简介均未发生变化，无需修改。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": True,
                        "action": "edit_lobe",
                        "no_change": True,
                        "lobe_id": target_lid,
                        "lobe_name": old_name,
                        "description": old_desc,
                    },
                }
                return

            if eff_name is not None:
                for item in self.get_global_catalog(engine):
                    if str(item["lobe_id"]) != target_lid and str(item["name"]).strip().lower() == eff_name.lower():
                        msg = (
                            f"无法将「{old_name}」重命名为「{eff_name}」："
                            f"已存在同名记忆路由「{item['name']}」（ID: `{item['lobe_id']}`）。"
                            "如需将二者合二为一，请使用合并记忆路由功能。"
                        )
                        yield {"delta": msg}
                        yield {
                            "done": True,
                            "answer": msg,
                            "thinking": "".join(thinking_parts),
                            "router_result": {
                                "ok": False,
                                "action": "edit_lobe",
                                "reason": "duplicate_lobe_name",
                                "lobe_id": target_lid,
                                "conflict_lobe_id": item["lobe_id"],
                            },
                        }
                        return

            yield {
                "router_stage": "writing",
                "step": 4,
                "message": f"✏️ 正在更新记忆路由「{old_name}」的元信息并同步核心路由…",
            }
            t_e0 = time.perf_counter()
            engine.update_lobe_settings(target_lid, name=eff_name, description=eff_desc)
            edit_ms = round((time.perf_counter() - t_e0) * 1000.0, 1)
            t_ps0 = time.perf_counter()
            self.sync_router_catalog(engine, force=False)
            post_sync_ms = round((time.perf_counter() - t_ps0) * 1000.0, 1)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            timings = {
                **dict(dec.timings_ms or {}),
                "edit_plan_ms": plan_ms,
                "edit_ms": edit_ms,
                "post_sync_ms": post_sync_ms,
                "total_ms": total_ms,
            }
            t_line = (
                f"⏱ 耗时定位：意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} · "
                f"AI 编辑规划 {_fmt_ms(plan_ms)} · 更新路由 {_fmt_ms(edit_ms)} · "
                f"目录同步 {_fmt_ms(post_sync_ms)} · 总计 {_fmt_ms(total_ms)}\n"
            )
            thinking_parts.append(t_line)
            yield {"thinking_delta": t_line}

            final_name = str(engine.lobes[target_lid].name)
            final_desc = str(getattr(engine.lobes[target_lid], "description", "") or "")
            change_lines = [f"- 路由 ID：`{target_lid}`"]
            if eff_name is not None:
                change_lines.append(f"- 名称变更：「{old_name}」 → 「{final_name}」")
            else:
                change_lines.append(f"- 路由名称：「{final_name}」（未变更）")
            if eff_desc is not None:
                change_lines.append(f"- 新简介：{final_desc}")
            else:
                change_lines.append(f"- 路由简介：{final_desc or '(无简介)'}（未变更）")
            msg = "✏️ 已完成记忆路由编辑并自动同步至核心路由记忆（3-bit KV）与感知胶囊：\n" + "\n".join(change_lines)
            yield {"delta": msg}
            yield {
                "done": True,
                "answer": msg,
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": True,
                    "action": "edit_lobe",
                    "lobe_id": target_lid,
                    "old_name": old_name,
                    "lobe_name": final_name,
                    "old_description": old_desc,
                    "description": final_desc,
                    "renamed": eff_name is not None,
                    "description_updated": eff_desc is not None,
                    "elapsed_ms": total_ms,
                    "timings_ms": timings,
                },
            }
            return

        # ----- 1.3) DELETE LOBE (100% AI-driven verification & full route + KV Cache deletion) -----
        if dec.action == "delete_lobe":
            plan = yield from self._plan_delete_lobe_with_ai(
                engine,
                user_text=user_text,
                dec=dec,
                history_digest=history_digest,
                thinking_level=thinking_level,
                thinking_parts=thinking_parts,
            )
            plan_ms = float(plan.get("ms") or 0.0)
            if not plan.get("confirm_delete_lobe"):
                msg = str(plan.get("cancel_reply") or "AI 判断暂不执行记忆路由删除，未移除任何路由或数据。")
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "delete_lobe",
                        "reason": str(plan.get("reason") or "delete_lobe_cancelled_by_ai"),
                        "timings_ms": {**dict(dec.timings_ms or {}), "delete_lobe_plan_ms": plan_ms},
                    },
                }
                return

            scoped_pid = find_project_lobe_id(engine, dec.project_name) if dec.project_name else None
            valid_targets: List[str] = []
            for lid in plan.get("target_lobe_ids") or []:
                if (
                    lid in engine.lobes
                    and getattr(engine.lobes[lid], "lobe_type", "normal") != "router"
                    and engine._is_lobe_compatible_with_path(engine.lobes[lid], engine.current_model_path)
                ):
                    if dec.project_name and lid != scoped_pid:
                        continue
                    valid_targets.append(lid)

            if not valid_targets:
                msg = "未能定位到当前模型下可删除的目标记忆路由（系统核心路由与跨模型/跨项目路由受保护），未执行删除。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "delete_lobe",
                        "reason": "target_lobe_not_deletable",
                    },
                }
                return

            del_names_preview = "、".join(f"「{engine.lobes[lid].name}」" for lid in valid_targets)
            yield {
                "router_stage": "writing",
                "step": 4,
                "message": f"🗑️ 正在彻底删除记忆路由 {del_names_preview} 及其 KV Cache / 索引…",
            }
            t_d0 = time.perf_counter()
            deleted_items: List[Dict[str, Any]] = []
            total_deleted_memories = 0
            for lid in valid_targets:
                res = engine.delete_lobe(lid)
                if isinstance(res, dict) and res.get("ok"):
                    mc = int(res.get("deleted_memories", 0) or 0)
                    total_deleted_memories += mc
                    deleted_items.append(
                        {
                            "lobe_id": lid,
                            "lobe_name": str(res.get("deleted_lobe_name") or lid),
                            "deleted_memories": mc,
                        }
                    )
            del_ms = round((time.perf_counter() - t_d0) * 1000.0, 1)
            t_ps0 = time.perf_counter()
            self.sync_router_catalog(engine, force=True)
            post_sync_ms = round((time.perf_counter() - t_ps0) * 1000.0, 1)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            timings = {
                **dict(dec.timings_ms or {}),
                "delete_lobe_plan_ms": plan_ms,
                "delete_lobe_ms": del_ms,
                "post_sync_ms": post_sync_ms,
                "total_ms": total_ms,
            }
            t_line = (
                f"⏱ 耗时定位：意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} · "
                f"AI 删除核对 {_fmt_ms(plan_ms)} · 物理清除 {_fmt_ms(del_ms)} · "
                f"目录同步 {_fmt_ms(post_sync_ms)} · 总计 {_fmt_ms(total_ms)}\n"
            )
            thinking_parts.append(t_line)
            yield {"thinking_delta": t_line}

            if not deleted_items:
                msg = "记忆路由删除失败：未能成功移除目标记忆路由。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {"ok": False, "action": "delete_lobe", "reason": "delete_failed"},
                }
                return

            item_lines = [
                f"- 「{it['lobe_name']}」（ID: `{it['lobe_id']}`，共清除 {it['deleted_memories']} 条记忆及对应 KV Cache / 索引）"
                for it in deleted_items
            ]
            msg = (
                "🗑️ 已彻底删除指定记忆路由并同步更新核心路由记忆（3-bit KV）：\n"
                + "\n".join(item_lines)
            )
            yield {"delta": msg}
            yield {
                "done": True,
                "answer": msg,
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": True,
                    "action": "delete_lobe",
                    "lobe_id": deleted_items[0]["lobe_id"],
                    "lobe_name": deleted_items[0]["lobe_name"],
                    "deleted_lobes": deleted_items,
                    "deleted_lobe_ids": [it["lobe_id"] for it in deleted_items],
                    "deleted_memories": total_deleted_memories,
                    "elapsed_ms": total_ms,
                    "timings_ms": timings,
                },
            }
            return

        # ----- 1.4) MERGE LOBES (100% AI-driven direct KV Cache migration + old route & KV deletion) -----
        if dec.action == "merge_lobes":
            plan = yield from self._plan_merge_lobes_with_ai(
                engine,
                user_text=user_text,
                dec=dec,
                history_digest=history_digest,
                thinking_level=thinking_level,
                thinking_parts=thinking_parts,
            )
            plan_ms = float(plan.get("ms") or 0.0)
            if not plan.get("confirm_merge"):
                msg = str(plan.get("cancel_reply") or "AI 判断当前不需要执行记忆路由合并，未改动任何记忆路由。")
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "merge_lobes",
                        "reason": str(plan.get("reason") or "merge_cancelled_by_ai"),
                        "timings_ms": {**dict(dec.timings_ms or {}), "merge_plan_ms": plan_ms},
                    },
                }
                return

            if dec.project_name:
                msg = (
                    f"当前调用限定在单个项目作用域「{dec.project_name}」内，无法跨路由合并不同记忆路由。"
                    "如需合并路由，请在全局路由下发起请求（不传单一 project 限定）。"
                )
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "merge_lobes",
                        "reason": "cross_project_merge_blocked",
                    },
                }
                return

            dest_lid = str(plan.get("dest_lobe_id") or "")
            src_lids = [
                str(sid)
                for sid in (plan.get("source_lobe_ids") or [])
                if sid and str(sid) != dest_lid
            ]
            if (
                not dest_lid
                or dest_lid not in engine.lobes
                or getattr(engine.lobes[dest_lid], "lobe_type", "normal") == "router"
                or not engine._is_lobe_compatible_with_path(engine.lobes[dest_lid], engine.current_model_path)
            ):
                msg = "未能定位到当前模型下有效的目标记忆路由，未执行合并。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {"ok": False, "action": "merge_lobes", "reason": "dest_lobe_not_found"},
                }
                return

            valid_src_lids = [
                sid
                for sid in src_lids
                if sid in engine.lobes
                and getattr(engine.lobes[sid], "lobe_type", "normal") != "router"
                and engine._is_lobe_compatible_with_path(engine.lobes[sid], engine.current_model_path)
            ]
            if not valid_src_lids:
                msg = "未能定位到当前模型下有效的待合并源记忆路由（系统核心路由与跨模型路由不可合并），未执行合并。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {"ok": False, "action": "merge_lobes", "reason": "source_lobe_not_found"},
                }
                return

            if not hasattr(engine, "merge_lobes"):
                msg = "当前引擎实例不支持记忆路由直接合并（缺少 merge_lobes 能力），未执行操作。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {"ok": False, "action": "merge_lobes", "reason": "engine_merge_unsupported"},
                }
                return

            dest_name_before = str(engine.lobes[dest_lid].name)
            src_names_list = [str(engine.lobes[sid].name) for sid in valid_src_lids]
            src_names_fmt = "、".join(f"「{n}」" for n in src_names_list)
            yield {
                "router_stage": "writing",
                "step": 4,
                "message": f"🔀 正在将 {src_names_fmt} 的全部数据与 KV Cache 直接迁移合并至「{dest_name_before}」并清理旧路由 KV Cache…",
            }

            t_m0 = time.perf_counter()
            per_source_results: List[Dict[str, Any]] = []
            total_migrated = 0
            total_kv_slots_migrated = 0
            kv_modes: List[str] = []
            transferred_projects: List[str] = []
            merge_error = ""
            for sid in valid_src_lids:
                try:
                    mres = engine.merge_lobes(sid, dest_lid, delete_source=True)
                    per_source_results.append(mres)
                    total_migrated += int(mres.get("migrated_count", 0) or 0)
                    total_kv_slots_migrated += int(mres.get("kv_slots_migrated", 0) or 0)
                    km = str(mres.get("kv_migration_mode") or "")
                    if km and km not in kv_modes:
                        kv_modes.append(km)
                    pt = str(mres.get("project_transferred") or "")
                    if pt:
                        transferred_projects.append(pt)
                except Exception as exc:
                    merge_error = str(exc)
                    break

            # Optional post-merge rename / description update if explicitly planned by AI.
            post_renamed = False
            post_desc_updated = False
            new_dest_name = str(plan.get("new_dest_name") or "").strip()
            new_dest_desc = str(plan.get("new_dest_description") or "").strip()
            if per_source_results and (new_dest_name or new_dest_desc) and hasattr(engine, "update_lobe_settings"):
                cur_dst = engine.lobes[dest_lid]
                eff_n = None
                if new_dest_name and new_dest_name != cur_dst.name:
                    conflict = any(
                        str(c["lobe_id"]) != dest_lid and str(c["name"]).strip().lower() == new_dest_name.lower()
                        for c in self.get_global_catalog(engine)
                    )
                    if not conflict:
                        eff_n = new_dest_name
                eff_d = new_dest_desc if (new_dest_desc and new_dest_desc != (getattr(cur_dst, "description", "") or "")) else None
                if eff_n is not None or eff_d is not None:
                    engine.update_lobe_settings(dest_lid, name=eff_n, description=eff_d)
                    post_renamed = eff_n is not None
                    post_desc_updated = eff_d is not None

            merge_ms = round((time.perf_counter() - t_m0) * 1000.0, 1)
            t_ps0 = time.perf_counter()
            self.sync_router_catalog(engine, force=True)
            post_sync_ms = round((time.perf_counter() - t_ps0) * 1000.0, 1)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            timings = {
                **dict(dec.timings_ms or {}),
                "merge_plan_ms": plan_ms,
                "merge_ms": merge_ms,
                "post_sync_ms": post_sync_ms,
                "total_ms": total_ms,
            }
            t_line = (
                f"⏱ 耗时定位：意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} · "
                f"AI 合并规划 {_fmt_ms(plan_ms)} · KV Cache 迁移与清理 {_fmt_ms(merge_ms)} · "
                f"目录同步 {_fmt_ms(post_sync_ms)} · 总计 {_fmt_ms(total_ms)}\n"
            )
            thinking_parts.append(t_line)
            yield {"thinking_delta": t_line}

            if merge_error and not per_source_results:
                msg = f"⚠️ 记忆路由合并失败（已保持原路由完好未删）：{merge_error}"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "merge_lobes",
                        "reason": "merge_failed",
                        "error": merge_error,
                        "timings_ms": timings,
                    },
                }
                return

            dest_name_final = str(engine.lobes[dest_lid].name)
            dest_total_memories = int(per_source_results[-1].get("dest_total_memories", 0) or 0)
            dest_total_slots = int(per_source_results[-1].get("dest_total_slots", 0) or 0)
            kv_mode_labels = {
                "direct_kv_cache": "KV Cache 直接张量迁移（RoPE 位置对齐，零重算）",
                "direct_kv_cache+catchup": "KV Cache 直接张量迁移 + 未凝练条目补齐",
                "direct_neural_index": "神经索引直接张量迁移（零重算）",
                "direct_neural_index+catchup": "神经索引直接张量迁移 + 未索引条目补齐",
                "compiled_into_dest_kv": "跨模式无损写入并增量编译至目标 KV Cache",
                "compiled_into_dest_index": "跨模式无损写入并增量编译至目标神经索引",
                "empty_source": "空源路由直接合并清理",
                "sqlite_only": "原文库全量无损迁移",
            }
            mode_desc = "、".join(kv_mode_labels.get(m, m) for m in kv_modes) or "全量迁移"
            detail_lines = [
                f"- 源路由（已合并并彻底删除旧路由及旧 KV Cache）：" + "、".join(
                    f"「{r['source_lobe_name']}」（`{r['source_lobe_id']}`，迁移 {r['migrated_count']} 条）"
                    for r in per_source_results
                ),
                f"- 目标路由：「{dest_name_final}」（`{dest_lid}`，合并后共 {dest_total_memories} 条记忆）",
                f"- 迁移方式：{mode_desc}" + (f"（迁移槽位/单元 {total_kv_slots_migrated}，目标总计 {dest_total_slots}）" if dest_total_slots else ""),
            ]
            if transferred_projects:
                detail_lines.append(f"- 项目绑定继承：已自动继承项目名「{transferred_projects[0]}」")
            if post_renamed:
                detail_lines.append(f"- 合并后重命名：「{dest_name_before}」 → 「{dest_name_final}」")
            if post_desc_updated:
                detail_lines.append(f"- 合并后简介：{getattr(engine.lobes[dest_lid], 'description', '')}")
            if merge_error:
                detail_lines.append(f"- ⚠️ 部分后续源路由合并中止：{merge_error}")

            msg = (
                "🔀 已完成记忆路由合并（全部数据无遗漏迁移至目标路由，旧路由与旧 KV Cache 已彻底删除，核心路由已同步）：\n"
                + "\n".join(detail_lines)
            )
            yield {"delta": msg}
            yield {
                "done": True,
                "answer": msg,
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": not bool(merge_error),
                    "action": "merge_lobes",
                    "source_lobe_id": per_source_results[0]["source_lobe_id"],
                    "source_lobe_name": per_source_results[0]["source_lobe_name"],
                    "source_lobe_ids": [r["source_lobe_id"] for r in per_source_results],
                    "source_lobe_names": [r["source_lobe_name"] for r in per_source_results],
                    "lobe_id": dest_lid,
                    "lobe_name": dest_name_final,
                    "migrated_count": total_migrated,
                    "dest_total_memories": dest_total_memories,
                    "kv_migration_modes": kv_modes,
                    "kv_slots_migrated": total_kv_slots_migrated,
                    "dest_total_slots": dest_total_slots,
                    "source_lobe_deleted": all(bool(r.get("source_lobe_deleted")) for r in per_source_results),
                    "source_kv_deleted": all(bool(r.get("source_kv_deleted")) for r in per_source_results),
                    "post_renamed": post_renamed,
                    "post_desc_updated": post_desc_updated,
                    "per_source_results": per_source_results,
                    "error": merge_error,
                    "elapsed_ms": total_ms,
                    "timings_ms": timings,
                },
            }
            return

        # ----- 1.5) MOVE MEMORY (100% AI-driven verification, source/destination planning, and execution) -----
        if dec.action == "move_memory":
            plan = yield from self._plan_move_with_ai(
                engine,
                user_text=user_text,
                dec=dec,
                history_digest=history_digest,
                thinking_level=thinking_level,
                thinking_parts=thinking_parts,
            )
            plan_ms = float(plan.get("ms") or 0.0)
            if not plan.get("confirm_move"):
                msg = str(plan.get("cancel_reply") or "AI 判断当前不需要执行记忆迁移，未改动任何记忆或分类。")
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "move_memory",
                        "reason": "move_cancelled_by_ai",
                        "ai_reason": str(plan.get("reason") or ""),
                        "timings_ms": {**dict(dec.timings_ms or {}), "move_plan_ms": plan_ms},
                    },
                }
                return

            source_lid = str(plan.get("source_lobe_id") or "")
            if (
                not source_lid
                or source_lid not in engine.lobes
                or getattr(engine.lobes[source_lid], "lobe_type", "normal") == "router"
            ):
                msg = (
                    "未能定位到当前模型下的原记忆分类（未创建分类，也未执行移动）。"
                    "请确认已切换到包含该分类的模型，或说明原分类名称与记忆编号。"
                )
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "move_memory",
                        "reason": "source_category_not_found",
                    },
                }
                return

            src_name = engine.lobes[source_lid].name
            all_src_rows = {int(r["engram_id"]): r for r in self._list_all_lobe_engrams(engine, source_lid)}
            move_all = bool(plan.get("move_all_from_source"))
            delete_source_lobe = bool(move_all and plan.get("delete_source_lobe"))

            dest_lid = str(plan.get("dest_lobe_id") or "")
            if dest_lid and (
                dest_lid not in engine.lobes
                or dest_lid == source_lid
                or getattr(engine.lobes[dest_lid], "lobe_type", "normal") == "router"
            ):
                dest_lid = ""
            new_dest_name = str(plan.get("new_lobe_name") or "").strip()
            new_dest_desc = str(plan.get("new_lobe_description") or dec.new_lobe_description or "").strip()

            if move_all:
                source_rows = [all_src_rows[eid] for eid in sorted(all_src_rows.keys())]
            else:
                source_rows = [
                    all_src_rows[eid]
                    for eid in (plan.get("source_engram_ids") or [])
                    if eid in all_src_rows
                ]

            if not source_rows:
                if not all_src_rows:
                    if move_all and delete_source_lobe and (dest_lid or new_dest_name):
                        t_m0 = time.perf_counter()
                        auto_created_dest = None
                        if not dest_lid:
                            desc = _fit_description_200(new_dest_name, new_dest_desc, "")
                            auto_created_dest = self._create_global_lobe(
                                engine, new_dest_name, desc, dec.project_name
                            )
                            dest_lid = str(auto_created_dest["lobe_id"])
                        dest_name = engine.lobes[dest_lid].name
                        source_lobe_deleted = self._cleanup_merged_empty_source_lobe(
                            engine, source_lid, dest_lid
                        )
                        move_ms = round((time.perf_counter() - t_m0) * 1000.0, 1)
                        self.sync_router_catalog(engine, force=False)
                        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        timings = {
                            **dict(dec.timings_ms or {}),
                            "move_plan_ms": plan_ms,
                            "move_ms": move_ms,
                            "total_ms": total_ms,
                        }
                        created_tag = "（已自动新建分类）" if auto_created_dest else ""
                        cleanup_txt = (
                            f"，并已移除空的原分类「{src_name}」（`{source_lid}`）"
                            if source_lobe_deleted
                            else ""
                        )
                        msg = (
                            f"📦 原记忆分类「{src_name}」（`{source_lid}`）当前已无记忆条目（0 条），"
                            f"已完成向目标分类「{dest_name}」（`{dest_lid}`{created_tag}）的分类合并{cleanup_txt}。"
                        )
                        yield {"delta": msg}
                        yield {
                            "done": True,
                            "answer": msg,
                            "thinking": "".join(thinking_parts),
                            "router_result": {
                                "ok": True,
                                "action": "move_memory",
                                "source_lobe_id": source_lid,
                                "source_lobe_name": src_name,
                                "source_engram_id": None,
                                "source_engram_ids": [],
                                "lobe_id": dest_lid,
                                "lobe_name": dest_name,
                                "engram_id": None,
                                "engram_ids": [],
                                "auto_created_lobe": bool(auto_created_dest),
                                "moved_all_from_source": True,
                                "source_lobe_deleted": source_lobe_deleted,
                                "deduplicated_in_destination": False,
                                "deduplicated_count": 0,
                                "moved_content": "",
                                "remaining_source_memories": 0,
                                "verify_status": "",
                                "elapsed_ms": total_ms,
                                "timings_ms": timings,
                            },
                        }
                        return
                    msg = f"原记忆分类「{src_name}」（`{source_lid}`）当前已无任何记忆条目（0 条），无需执行迁移。"
                    yield {"delta": msg}
                    yield {
                        "done": True,
                        "answer": msg,
                        "thinking": "".join(thinking_parts),
                        "router_result": {
                            "ok": False,
                            "action": "move_memory",
                            "source_lobe_id": source_lid,
                            "source_lobe_name": src_name,
                            "reason": "source_category_empty",
                        },
                    }
                    return
                sorted_existing_ids = sorted(all_src_rows.keys())
                avail_ids_fmt = "、".join(f"`#{eid}`" for eid in sorted_existing_ids[:15])
                if len(sorted_existing_ids) > 15:
                    avail_ids_fmt += f" 等共 {len(sorted_existing_ids)} 条"
                msg = (
                    f"未在记忆分类「{src_name}」（`{source_lid}`）中找到 AI 指定的待移动记忆编号（未执行移动）。"
                    f"当前该分类现有记忆编号：{avail_ids_fmt}；请提供具体的记忆编号（如 `#{sorted_existing_ids[0]}`），或直接说明「全部迁移过去」。"
                )
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "move_memory",
                        "source_lobe_id": source_lid,
                        "reason": "engram_not_found",
                    },
                }
                return

            if not dest_lid and not new_dest_name:
                eids_txt = "、".join(f"`#{int(r['engram_id'])}`" for r in source_rows[:12])
                if len(source_rows) > 12:
                    eids_txt += f" 等共 {len(source_rows)} 条"
                msg = (
                    f"已定位到「{src_name}」中的记忆 {eids_txt}，但 AI 未能确定目标分类（未执行移动）。\n"
                    f"请明确说明要移入哪个已有分类，或希望新建什么名称的分类。"
                )
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "move_memory",
                        "source_lobe_id": source_lid,
                        "source_lobe_name": src_name,
                        "source_engram_id": int(source_rows[0]["engram_id"]),
                        "reason": "destination_category_not_specified",
                    },
                }
                return

            auto_created_dest = None
            t_m0 = time.perf_counter()
            first_raw = strip_unconfirmed_tag(str(source_rows[0].get("raw_text") or "")).strip() or str(source_rows[0].get("raw_text") or "").strip()
            if not dest_lid:
                desc = _fit_description_200(new_dest_name, new_dest_desc, first_raw)
                auto_created_dest = self._create_global_lobe(engine, new_dest_name, desc, dec.project_name)
                dest_lid = str(auto_created_dest["lobe_id"])

            dest_name = engine.lobes[dest_lid].name
            src_eids = [int(r["engram_id"]) for r in source_rows]
            if move_all and delete_source_lobe:
                stage_msg = f"📦 正在将「{src_name}」的全部 {len(src_eids)} 条记忆合并至「{dest_name}」…"
            elif move_all:
                stage_msg = f"📦 正在将「{src_name}」的全部 {len(src_eids)} 条记忆迁移至「{dest_name}」…"
            else:
                ids_short = ", ".join(f"#{x}" for x in src_eids[:12]) + ("…" if len(src_eids) > 12 else "")
                stage_msg = f"📦 正在将「{src_name}」的记忆 {ids_short} 移动至「{dest_name}」…"
            yield {
                "router_stage": "writing",
                "step": 4,
                "message": stage_msg,
            }
            new_eids: List[int] = []
            deduped_count = 0
            last_verify_status = ""
            res_del: Dict[str, Any] = {}
            for s_row in source_rows:
                s_eid = int(s_row["engram_id"])
                raw_content = strip_unconfirmed_tag(str(s_row.get("raw_text") or "")).strip() or str(s_row.get("raw_text") or "").strip()
                existing_dest_dup, _ = self._find_related_engrams(engine, dest_lid, raw_content, limit=1)
                if existing_dest_dup is not None:
                    deduped_count += 1
                    new_eids.append(int(existing_dest_dup["engram_id"]))
                    last_verify_status = str(existing_dest_dup.get("verify_status") or "")
                else:
                    orig_ts = float(s_row.get("created_at") or time.time())
                    imp = self._implant(engine, raw_content, dest_lid, orig_ts)
                    new_eids.append(int(imp["engram_id"]))
                    last_verify_status = str(imp.get("verify_status") or "")
                res_del = engine.delete_memory(s_eid, lobe_id=source_lid)

            rem_cnt = int(res_del.get("remaining_memories", 0))
            source_lobe_deleted = False
            if delete_source_lobe and rem_cnt == 0:
                source_lobe_deleted = self._cleanup_merged_empty_source_lobe(engine, source_lid, dest_lid)

            move_ms = round((time.perf_counter() - t_m0) * 1000.0, 1)
            self.sync_router_catalog(engine, force=False)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            timings = {
                **dict(dec.timings_ms or {}),
                "move_plan_ms": plan_ms,
                "move_ms": move_ms,
                "total_ms": total_ms,
            }
            t_line = (
                f"⏱ 耗时定位：意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} · "
                f"AI 迁移规划 {_fmt_ms(plan_ms)} · 跨分类迁移 {_fmt_ms(move_ms)} · 总计 {_fmt_ms(total_ms)}\n"
            )
            thinking_parts.append(t_line)
            yield {"thinking_delta": t_line}
            created_tag = "（已自动新建分类）" if auto_created_dest else ""
            preview = first_raw[:200] + ("…" if len(first_raw) > 200 else "")
            src_ids_fmt = "、".join(f"`#{x}`" for x in src_eids[:12])
            if len(src_eids) > 12:
                src_ids_fmt += f" 等共 {len(src_eids)} 条"
            uniq_new_eids = list(dict.fromkeys(new_eids))
            new_ids_fmt = "、".join(f"`#{x}`" for x in uniq_new_eids[:12])
            if len(uniq_new_eids) > 12:
                new_ids_fmt += f" 等共 {len(uniq_new_eids)} 条"
            deduped_all = deduped_count == len(source_rows)
            partial_dedup_line = (
                f"\n- 去重合并：共处理 {len(source_rows)} 条，其中 {deduped_count} 条与目标分类已有记忆重复，已自动去重"
                if (0 < deduped_count < len(source_rows))
                else ""
            )
            if source_lobe_deleted:
                source_tail_line = f"- 原分类状态：已将「{src_name}」完整合并至「{dest_name}」，空的原分类已自动移除"
            else:
                source_tail_line = f"- 原分类剩余记忆：{rem_cnt} 条"
            if deduped_all:
                msg = (
                    f"📦 目标分类「{dest_name}」（`{dest_lid}`）中已存在相同记忆 {new_ids_fmt}，"
                    f"未重复写入，已直接清理原分类「{src_name}」（`{source_lid}`）中的冗余记忆 {src_ids_fmt}：\n"
                    f"- 记忆内容：{preview}\n"
                    f"{source_tail_line}"
                )
            else:
                msg = (
                    f"📦 已将记忆从「{src_name}」（`{source_lid}` · {src_ids_fmt}）"
                    f"移动至「{dest_name}」（`{dest_lid}`{created_tag} · 新编号 {new_ids_fmt}）：\n"
                    f"- 迁移内容：{preview}"
                    f"{partial_dedup_line}\n"
                    f"{source_tail_line}"
                    f"{self._verify_note(last_verify_status)}"
                )
            yield {"delta": msg}
            yield {
                "done": True,
                "answer": msg,
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": True,
                    "action": "move_memory",
                    "source_lobe_id": source_lid,
                    "source_lobe_name": src_name,
                    "source_engram_id": src_eids[0],
                    "source_engram_ids": src_eids,
                    "lobe_id": dest_lid,
                    "lobe_name": dest_name,
                    "engram_id": new_eids[0],
                    "engram_ids": new_eids,
                    "auto_created_lobe": bool(auto_created_dest),
                    "moved_all_from_source": move_all,
                    "source_lobe_deleted": source_lobe_deleted,
                    "deduplicated_in_destination": deduped_all,
                    "deduplicated_count": deduped_count,
                    "moved_content": first_raw,
                    "remaining_source_memories": rem_cnt,
                    "verify_status": last_verify_status,
                    "elapsed_ms": total_ms,
                    "timings_ms": timings,
                },
            }
            return

        # ----- 2) ADD MEMORY: mount category -> conscious recall -> AI compose -> write -> AI receipt -----
        if dec.action == "add_memory":
            target_lid = dec.target_lobe_ids[0] if dec.target_lobe_ids else ""
            new_name = ""
            if not target_lid:
                new_name = (dec.new_lobe_name or dec.missing_category_name or "").strip()
                if not new_name:
                    msg = "新增记忆失败：未能识别目标记忆分类名称，请在描述中指明目标项目或记忆分类名称。"
                    yield {"delta": msg}
                    yield {
                        "done": True,
                        "answer": msg,
                        "thinking": "".join(thinking_parts),
                        "router_result": {"ok": False, "action": "add_memory", "reason": "missing_category"},
                    }
                    return
            elif target_lid not in engine.lobes:
                msg = f"新增记忆失败：记忆分类 `{target_lid}` 不存在。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {"ok": False, "action": "add_memory", "reason": "lobe_not_found"},
                }
                return

            def _create_for_add(composed: str) -> Dict[str, Any]:
                desc = _fit_description_200(new_name, dec.new_lobe_description, composed or user_text)
                return self._create_global_lobe(engine, new_name, desc, dec.project_name)

            source = (dec.memory_content or _strip_storage_directive_prefix(user_text)).strip()
            store = yield from self._store_with_ai(
                engine,
                user_text=user_text,
                source=source,
                mode="add",
                hint=dec.content_hint,
                lobe_id=target_lid,
                lobe_name_hint=new_name,
                create_lobe=_create_for_add,
                thinking_level=thinking_level,
                thinking_parts=thinking_parts,
                step=4,
                history_digest=history_digest,
                context_query=_build_recall_context_query(source, dec.content_hint, history),
                project_scoped=bool(dec.project_name),
            )
            auto_created_lobe = store.get("auto_created_lobe")
            target_lid = store["lobe_id"]
            lobe_name = store["lobe_name"]
            row = store.get("row") or {}
            is_dup = store["status"] == "duplicate"
            is_upd = store["status"] == "updated"
            if store["status"] == "skipped" or not row:
                msg = "新增记忆失败：没有可存储的内容。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {"ok": False, "action": "add_memory", "reason": "empty_content"},
                }
                return

            t_ps0 = time.perf_counter()
            # Incremental sync: only updates 3-bit KV router when a brand-new category was created!
            self.sync_router_catalog(engine, force=False)
            post_sync_ms = round((time.perf_counter() - t_ps0) * 1000.0, 1)

            t_rc0 = time.perf_counter()
            receipt = yield from self._stream_store_receipt(
                engine,
                user_text=user_text,
                store=store,
                thinking_parts=thinking_parts,
                answer_parts=answer_parts,
            )
            receipt_ms = round((time.perf_counter() - t_rc0) * 1000.0, 1)

            related_rows = list(store.get("similar") or [])
            if auto_created_lobe and auto_created_lobe.get("adopted_existing"):
                cat_note = f"已绑定为项目「{auto_created_lobe['project_name']}」的专属项目记忆"
            elif auto_created_lobe and auto_created_lobe.get("project_name"):
                cat_note = f"新建项目记忆分类（项目：{auto_created_lobe['project_name']}）"
            elif auto_created_lobe:
                cat_note = "新建全局记忆分类"
            else:
                cat_note = ""
            ts_str = _iso_ts(row.get("updated_at") or row.get("created_at") or time.time())
            if is_dup:
                footer = (
                    f"\n\n---\nℹ️ 已存在相同记忆，未重复写入：「{lobe_name}」（`{target_lid}`）· "
                    f"记忆 `#{row['engram_id']}` · {ts_str}"
                )
            elif is_upd:
                footer = (
                    f"\n\n---\n✏️ 本轮是对已有记忆的补全/更正，已就地更新：「{lobe_name}」（`{target_lid}`）· "
                    f"记忆 `#{row['engram_id']}` · {ts_str}\n"
                    f"📝 更新前：{str(store.get('old_content') or '')[:200]}\n"
                    f"📝 更新后：{store['content']}"
                    f"{self._verify_note(row.get('verify_status', ''))}"
                )
            else:
                footer = (
                    f"\n\n---\n📍 存储位置：「{lobe_name}」（`{target_lid}`{' · ' + cat_note if cat_note else ''}）· "
                    f"记忆 `#{row['engram_id']}` · {ts_str}\n"
                    f"📝 存储内容：{store['content']}"
                    f"{self._verify_note(row.get('verify_status', ''))}"
                )
                if related_rows:
                    footer += "\n📌 同分类相关历史记忆：" + "；".join(f"`#{r['engram_id']}`" for r in related_rows[:5])
            answer_parts.append(footer)
            yield {"delta": footer}

            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            timings = {
                **dict(dec.timings_ms or {}),
                **dict(store.get("timings") or {}),
                "post_sync_ms": post_sync_ms,
                "receipt_ms": receipt_ms,
                "total_ms": total_ms,
            }
            t_line = (
                f"\n⏱ 耗时定位：预同步 {_fmt_ms(float(timings.get('pre_sync_ms', 0.0)))} · "
                f"意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} ({timings.get('stage1_thinking', 'off')}, {timings.get('router_output_chars', 0)}字) · "
                f"意识召回 {_fmt_ms(float(timings.get('recall_ms', 0.0)))} · "
                f"AI 整理 {_fmt_ms(float(timings.get('compose_ms', 0.0)))} · "
                f"写入索引 {_fmt_ms(float(timings.get('write_ms', 0.0)))} · 路由更新 {_fmt_ms(post_sync_ms)} · "
                f"回执 {_fmt_ms(receipt_ms)} · 总计 {_fmt_ms(total_ms)}\n"
            )
            thinking_parts.append(t_line)
            yield {"thinking_delta": t_line}
            comp = store.get("compose") or {}
            yield {
                "done": True,
                "answer": "".join(answer_parts),
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": True,
                    "action": "add_memory",
                    "duplicate": is_dup,
                    "updated_existing": is_upd,
                    "previous_content": str(store.get("old_content") or "") if is_upd else "",
                    "lobe_id": target_lid,
                    "lobe_name": lobe_name,
                    "engram_id": row["engram_id"],
                    "created_at": row.get("created_at"),
                    "updated_at": row.get("updated_at"),
                    "auto_created_lobe": bool(auto_created_lobe),
                    "project_name": lobe_project_name(engine.lobes[target_lid]),
                    "verify_status": "" if is_dup else row.get("verify_status", ""),
                    "stored_content": "" if is_dup else store["content"],
                    "memory_action": "duplicate" if is_dup else ("updated" if is_upd else "stored"),
                    "composed_by": "fallback" if comp.get("fallback") else ("ai" if comp else "exact_match"),
                    "recall_method": store.get("recall_method", "none"),
                    "related_count": len(related_rows),
                    "elapsed_ms": total_ms,
                    "timings_ms": timings,
                },
            }
            return

        # ----- 3) UPDATE MEMORY (strict lobe_id verification) -----
        if dec.action == "update_memory":
            target_lid = dec.target_lobe_ids[0] if dec.target_lobe_ids else ""
            if not target_lid or target_lid not in engine.lobes:
                missing = dec.missing_category_name or "(未指定)"
                msg = f"记忆分类「{missing}」不存在，无法执行更新操作。"
                if dec.project_name:
                    msg = f"项目「{dec.project_name}」还没有专属的项目记忆分类，无法执行更新操作（请先用 memory_add 写入该项目的记忆）。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "update_memory",
                        "reason": "category_not_found",
                        "missing_category_name": missing,
                    },
                }
                return
            target_row = self._locate_target_engram(
                engine,
                target_lid,
                dec.target_engram_id,
                dec.target_memory_query or user_text,
                history=history,
                recent_stored=recent_stored,
            )
            if target_row is None:
                msg = (
                    f"未在记忆分类「{engine.lobes[target_lid].name}」（`{target_lid}`）中找到匹配的待更新记忆块。"
                    "请提供更具体的关键词或记忆 ID（如 `#3`）。"
                )
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "update_memory",
                        "lobe_id": target_lid,
                        "reason": "engram_not_found",
                    },
                }
                return
            new_content = (dec.memory_content or "").strip()
            if not new_content or _is_short_action_nudge(new_content):
                if not _is_short_action_nudge(user_text):
                    new_content = user_text.strip()
                else:
                    msg = (
                        f"已定位到「{engine.lobes[target_lid].name}」中的记忆 `#{target_row['engram_id']}`，"
                        "但本轮未提供要替换的新内容或目标分类（为避免误覆盖原记忆，暂未写入）。\n"
                        "- 如需**更换分类**，请说明目标分类名称（例如：`把它移到「本地模型评测笔记」`）；\n"
                        "- 如需**修改正文**，请直接给出修改后的完整内容。"
                    )
                    yield {"delta": msg}
                    yield {
                        "done": True,
                        "answer": msg,
                        "thinking": "".join(thinking_parts),
                        "router_result": {
                            "ok": False,
                            "action": "update_memory",
                            "lobe_id": target_lid,
                            "engram_id": int(target_row["engram_id"]),
                            "reason": "missing_new_content",
                        },
                    }
                    return
            t_u0 = time.perf_counter()
            upd = self._update(engine, int(target_row["engram_id"]), new_content, target_lid)
            new_content = strip_unconfirmed_tag(new_content) or new_content
            write_ms = round((time.perf_counter() - t_u0) * 1000.0, 1)
            self.sync_router_catalog(engine, force=False)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            timings = {**dict(dec.timings_ms or {}), "write_ms": write_ms, "total_ms": total_ms}
            t_line = f"⏱ 耗时定位：意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} · 更新索引 {_fmt_ms(write_ms)} · 总计 {_fmt_ms(total_ms)}\n"
            thinking_parts.append(t_line)
            yield {"thinking_delta": t_line}
            msg = (
                f"✅ 已精准更新记忆分类「{upd['lobe_name']}」（`{target_lid}`）中的记忆 `#{upd['engram_id']}`：\n"
                f"- 原创建时间：{upd['created_time_str']}\n"
                f"- 最新更新时间：{upd['updated_time_str']}\n"
                f"- 更新后内容：{new_content}"
                f"{self._verify_note(upd.get('verify_status', ''))}"
            )
            yield {"delta": msg}
            yield {
                "done": True,
                "answer": msg,
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": True,
                    "action": "update_memory",
                    "lobe_id": target_lid,
                    "lobe_name": upd["lobe_name"],
                    "engram_id": upd["engram_id"],
                    "created_at": upd["created_at"],
                    "updated_at": upd["updated_at"],
                    "verify_status": upd.get("verify_status", ""),
                    "elapsed_ms": total_ms,
                    "timings_ms": timings,
                },
            }
            return

        # ----- 4) DELETE MEMORY (strict lobe_id verification) -----
        if dec.action == "delete_memory":
            target_lid = dec.target_lobe_ids[0] if dec.target_lobe_ids else ""
            if not target_lid or target_lid not in engine.lobes:
                missing = dec.missing_category_name or "(未指定)"
                msg = f"记忆分类「{missing}」不存在，无法执行删除操作。"
                if dec.project_name:
                    msg = f"项目「{dec.project_name}」还没有专属的项目记忆分类，无法执行删除操作。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "delete_memory",
                        "reason": "category_not_found",
                        "missing_category_name": missing,
                    },
                }
                return
            explicit_user_eid = _extract_explicit_engram_id_from_text(user_text)
            all_rows = self._list_all_lobe_engrams(engine, target_lid)
            if not all_rows:
                msg = f"记忆分类「{engine.lobes[target_lid].name}」（`{target_lid}`）当前没有任何记忆条目，无需删除。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "delete_memory",
                        "lobe_id": target_lid,
                        "reason": "category_empty",
                    },
                }
                return

            rows_by_id = {int(r["engram_id"]): r for r in all_rows}
            target_rows: List[Dict[str, Any]] = []
            plan_ms = 0.0

            if explicit_user_eid is not None:
                # User explicitly typed `#N` — direct single-record deletion without extra LLM round-trip.
                row = rows_by_id.get(int(explicit_user_eid))
                if row is not None:
                    target_rows = [row]
            elif hasattr(engine, "stream_chat_v9"):
                # Semantic / cleanup deletion without explicit `#N`: run Stage-2 AI Delete Planner
                # over ALL actual timestamped records in `target_lid` to avoid blind snippet mistakes
                # and support single, batch, or safe cancel+clarify responses!
                plan = yield from self._plan_delete_with_ai(
                    engine,
                    user_text=user_text,
                    target_lid=target_lid,
                    dec=dec,
                    all_rows=all_rows,
                    history_digest=history_digest,
                    thinking_level=thinking_level,
                    thinking_parts=thinking_parts,
                )
                plan_ms = float(plan.get("ms") or 0.0)
                if not plan.get("confirm_delete") or not plan.get("delete_engram_ids"):
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    timings = {
                        **dict(dec.timings_ms or {}),
                        "delete_plan_ms": plan_ms,
                        "total_ms": total_ms,
                    }
                    t_line = (
                        f"⏱ 耗时定位：意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} · "
                        f"删除核对 {_fmt_ms(plan_ms)} · 总计 {_fmt_ms(total_ms)}\n"
                    )
                    thinking_parts.append(t_line)
                    yield {"thinking_delta": t_line}
                    msg = str(plan.get("cancel_reply") or "未确认待删除条目，本次未改动任何记忆。")
                    yield {"delta": msg}
                    yield {
                        "done": True,
                        "answer": msg,
                        "thinking": "".join(thinking_parts),
                        "router_result": {
                            "ok": False,
                            "action": "delete_memory",
                            "lobe_id": target_lid,
                            "lobe_name": engine.lobes[target_lid].name,
                            "reason": str(plan.get("reason") or "delete_cancelled_by_ai"),
                            "cancelled_by_ai": True,
                            "existing_count": len(all_rows),
                            "elapsed_ms": total_ms,
                            "timings_ms": timings,
                        },
                    }
                    return
                for eid_v in plan["delete_engram_ids"]:
                    r_obj = rows_by_id.get(int(eid_v))
                    if r_obj is not None:
                        target_rows.append(r_obj)
            else:
                target_row = self._locate_target_engram(
                    engine,
                    target_lid,
                    dec.target_engram_id,
                    dec.target_memory_query or user_text,
                    history=history,
                    recent_stored=recent_stored,
                )
                if target_row is not None:
                    target_rows = [target_row]

            if not target_rows:
                msg = (
                    f"未在记忆分类「{engine.lobes[target_lid].name}」（`{target_lid}`）中找到匹配的待删除记忆块。"
                    "请提供更具体的关键词或记忆 ID（如 `#3`）。"
                )
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": False,
                        "action": "delete_memory",
                        "lobe_id": target_lid,
                        "reason": "engram_not_found",
                    },
                }
                return

            t_d0 = time.perf_counter()
            deleted_records: List[Dict[str, Any]] = []
            res_del: Dict[str, Any] = {}
            for r_obj in target_rows:
                eid_i = int(r_obj["engram_id"])
                res_del = engine.delete_memory(eid_i, lobe_id=target_lid)
                deleted_records.append(r_obj)
            del_ms = round((time.perf_counter() - t_d0) * 1000.0, 1)
            self.sync_router_catalog(engine, force=False)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            timings = {
                **dict(dec.timings_ms or {}),
                **({"delete_plan_ms": plan_ms} if plan_ms > 0 else {}),
                "delete_ms": del_ms,
                "total_ms": total_ms,
            }
            plan_seg = f" · 删除核对 {_fmt_ms(plan_ms)}" if plan_ms > 0 else ""
            t_line = f"⏱ 耗时定位：意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))}{plan_seg} · 删除记忆 {_fmt_ms(del_ms)} · 总计 {_fmt_ms(total_ms)}\n"
            thinking_parts.append(t_line)
            yield {"thinking_delta": t_line}

            deleted_ids = [int(r["engram_id"]) for r in deleted_records]
            lobe_nm = str(res_del.get("lobe_name") or engine.lobes[target_lid].name)
            rem_cnt = int(res_del.get("remaining_memories", 0))
            if len(deleted_records) == 1:
                only_row = deleted_records[0]
                msg = (
                    f"🗑️ 已从记忆分类「{lobe_nm}」（`{target_lid}`）精准删除记忆 `#{deleted_ids[0]}`：\n"
                    f"- 原记录内容：{str(only_row['raw_text'])[:160]}\n"
                    f"- 删除时间：{_iso_ts(time.time())}\n"
                    f"- 分类剩余记忆：{rem_cnt} 条"
                )
            else:
                item_bullets = []
                for r_obj in deleted_records:
                    c_ts = float(r_obj.get("created_at") or 0.0)
                    c_tag = f"（{_iso_ts(c_ts)}）" if c_ts > 0 else ""
                    one_line = str(r_obj["raw_text"]).strip().replace("\n", " / ")[:120]
                    item_bullets.append(f"- `#{int(r_obj['engram_id'])}`{c_tag}：{one_line}")
                msg = (
                    f"🗑️ 已从记忆分类「{lobe_nm}」（`{target_lid}`）批量清理 {len(deleted_ids)} 条记忆：\n"
                    + "\n".join(item_bullets)
                    + f"\n- 清理时间：{_iso_ts(time.time())}\n"
                    + f"- 分类剩余记忆：{rem_cnt} 条"
                )
            yield {"delta": msg}
            yield {
                "done": True,
                "answer": msg,
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": True,
                    "action": "delete_memory",
                    "lobe_id": target_lid,
                    "lobe_name": lobe_nm,
                    "deleted_id": deleted_ids[0],
                    "deleted_ids": deleted_ids,
                    "deleted_count": len(deleted_ids),
                    "remaining_memories": rem_cnt,
                    "elapsed_ms": total_ms,
                    "timings_ms": timings,
                },
            }
            return

        # ----- 5) CHAT (Conversational Reply + Optional Memory Retrieval + Optional Auto-Store) -----
        if dec.action == "chat":
            valid_targets = [lid for lid in dec.target_lobe_ids if lid in engine.lobes]
            stored_memory_info: Optional[Dict[str, Any]] = None
            store_ms = 0.0

            # Step A: The router flagged possibly-storable info: recall similar memories in the store
            # category, let the AI decide (store / duplicate / nothing worth storing) and compose the
            # memory from the FULL message, then write. Pure questions never reach this step.
            if dec.store_memory:
                t_st0 = time.perf_counter()
                hint = (dec.memory_content or dec.content_hint or "").strip()
                store_lid = dec.store_lobe_id if dec.store_lobe_id in engine.lobes else ""
                new_name = ""
                if not store_lid:
                    new_name = (dec.new_lobe_name or _infer_semantic_category_name(hint or user_text)).strip()
                    if dec.project_name:
                        store_lid = find_project_lobe_id(engine, dec.project_name) or ""
                    if new_name and not store_lid and not dec.project_name:
                        # Reuse an existing global lobe with the exact same name if one exists
                        for item in self.get_global_catalog(engine):
                            if item["name"].strip().lower() == new_name.lower():
                                store_lid = str(item["lobe_id"])
                                break

                def _create_for_chat(composed: str) -> Dict[str, Any]:
                    desc = _fit_description_200(new_name, dec.new_lobe_description, composed)
                    return self._create_global_lobe(engine, new_name, desc, dec.project_name)

                if store_lid or new_name:
                    store = yield from self._store_with_ai(
                        engine,
                        user_text=user_text,
                        source=user_text.strip(),
                        mode="chat",
                        hint=hint,
                        lobe_id=store_lid,
                        lobe_name_hint=new_name,
                        create_lobe=_create_for_chat,
                        thinking_level=thinking_level,
                        thinking_parts=thinking_parts,
                        step=3,
                        history_digest=history_digest,
                        context_query=_build_recall_context_query(user_text.strip(), hint, history),
                        project_scoped=bool(dec.project_name),
                    )
                    s_row = store.get("row") or {}
                    s_lid = store["lobe_id"]
                    s_lobe_name = store["lobe_name"]
                    s_created = bool(store.get("auto_created_lobe"))
                    if store["status"] == "duplicate" and s_row:
                        stored_memory_info = {
                            "ok": True,
                            "duplicate": True,
                            "updated": False,
                            "lobe_id": s_lid,
                            "lobe_name": s_lobe_name,
                            "engram_id": s_row["engram_id"],
                            "auto_created_lobe": s_created,
                            "content": store.get("content", ""),
                        }
                        dup_note = f"ℹ️ 记忆分类「{s_lobe_name}」中已存在相同记录 (`#{s_row['engram_id']}`)，跳过重复写入。\n"
                        thinking_parts.append(dup_note)
                        yield {"thinking_delta": dup_note}
                    elif store["status"] == "updated" and s_row:
                        mem_updated = store["content"]
                        prev_content = str(store.get("old_content") or "")
                        self.sync_router_catalog(engine, force=False)
                        stored_memory_info = {
                            "ok": True,
                            "duplicate": False,
                            "updated": True,
                            "lobe_id": s_lid,
                            "lobe_name": s_lobe_name,
                            "engram_id": s_row["engram_id"],
                            "updated_at": s_row.get("updated_at"),
                            "auto_created_lobe": s_created,
                            "content": mem_updated,
                            "previous_content": prev_content,
                            "verify_status": s_row.get("verify_status", ""),
                        }
                        yield {
                            "router_stage": "memory_updated",
                            "step": 3,
                            "lobe_id": s_lid,
                            "lobe_name": s_lobe_name,
                            "engram_id": s_row["engram_id"],
                            "memory_content": mem_updated,
                            "previous_content": prev_content,
                            "message": (
                                f"✏️ 已把本轮补充的信息合并进「{s_lobe_name}」的记忆 "
                                f"#{s_row['engram_id']}，正在为您生成回答…"
                            ),
                        }
                        upd_note = (
                            f"✏️ 已就地更新「{s_lobe_name}」(`{s_lid}` #{s_row['engram_id']}) 中的记忆："
                            f"{mem_updated}\n"
                        )
                        thinking_parts.append(upd_note)
                        yield {"thinking_delta": upd_note}
                        v_tag = f" {UNCONFIRMED_TAG}" if s_row.get("verify_status") else ""
                        quoted = mem_updated.replace("\n", "\n> ")
                        callout = (
                            f"> ✏️ **已识别为信息补全，并更新「{s_lobe_name}」中的原有记忆**"
                            f"（`#{s_row['engram_id']}`）：{quoted}{v_tag}\n\n"
                        )
                        answer_parts.append(callout)
                        yield {"delta": callout}
                    elif store["status"] == "stored" and s_row:
                        mem_stored = store["content"]
                        self.sync_router_catalog(engine, force=False)
                        stored_memory_info = {
                            "ok": True,
                            "duplicate": False,
                            "updated": False,
                            "lobe_id": s_lid,
                            "lobe_name": s_lobe_name,
                            "engram_id": s_row["engram_id"],
                            "created_at": s_row.get("created_at"),
                            "auto_created_lobe": s_created,
                            "content": mem_stored,
                            "verify_status": s_row.get("verify_status", ""),
                        }
                        yield {
                            "router_stage": "memorized",
                            "step": 3,
                            "lobe_id": s_lid,
                            "lobe_name": s_lobe_name,
                            "engram_id": s_row["engram_id"],
                            "auto_created_lobe": s_created,
                            "memory_content": mem_stored,
                            "message": f"💾 已自动记住并归档至「{s_lobe_name}」（#{s_row['engram_id']}），正在为您生成回答…",
                        }
                        mem_note = (
                            f"💾 已自动{'新建分类并' if s_created else ''}归档有价值信息至"
                            f"「{s_lobe_name}」(`{s_lid}` #{s_row['engram_id']})：{mem_stored}\n"
                        )
                        thinking_parts.append(mem_note)
                        yield {"thinking_delta": mem_note}
                        v_tag = f" {UNCONFIRMED_TAG}" if s_row.get("verify_status") else ""
                        quoted = mem_stored.replace("\n", "\n> ")
                        if s_created:
                            callout = f"> 🆕 **已自动创建记忆分类「{s_lobe_name}」并记录**（`#{s_row['engram_id']}`）：{quoted}{v_tag}\n\n"
                        else:
                            callout = f"> 💾 **已自动记录至「{s_lobe_name}」**（`#{s_row['engram_id']}`）：{quoted}{v_tag}\n\n"
                        answer_parts.append(callout)
                        yield {"delta": callout}
                store_ms = round((time.perf_counter() - t_st0) * 1000.0, 1)


            # Step B: Mount any matched retrieval lobes (or fall through cleanly to direct chat).
            load_lobes_ms = 0.0
            already_loaded: List[str] = []
            newly_loaded: List[str] = []
            loaded_names: List[str] = []
            if valid_targets:
                t_load0 = time.perf_counter()
                for lid in valid_targets:
                    was_loaded = bool(
                        engine.is_lobe_loaded_in_ram(lid) if hasattr(engine, "is_lobe_loaded_in_ram") else False
                    )
                    if was_loaded:
                        already_loaded.append(lid)
                    else:
                        newly_loaded.append(lid)
                    engine._ensure_lobe_index_loaded(lid)
                engine.touch_lobes(valid_targets)
                load_lobes_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)
                loaded_names = [engine.lobes[lid].name for lid in valid_targets]
                yield {
                    "router_stage": "loaded",
                    "target_lobe_ids": valid_targets,
                    "target_lobe_names": loaded_names,
                    "already_loaded": already_loaded,
                    "newly_loaded": newly_loaded,
                    "message": f"⚡ 已挂载关联记忆分类（{' + '.join(loaded_names)}），正在结合记忆为您回答…",
                }
                phase2_header = (
                    f"\n[阶段 2 · 对话回答并挂载关联记忆分类: {', '.join(f'{engine.lobes[x].name}({x})' for x in valid_targets)}]\n"
                )
            else:
                yield {
                    "router_stage": "answering",
                    "step": 4,
                    "message": "💬 记忆检索未命中特定分类，正在直接为您生成回答…",
                }
                phase2_header = "\n[阶段 2 · 记忆检索未命中特定分类，直接进入对话回答]\n"
            thinking_parts.append(phase2_header)
            yield {"thinking_delta": phase2_header}

            # Step C: Generate the conversational response via stream_chat_v9.
            t_ans0 = time.perf_counter()
            last_done_evt: Dict[str, Any] = {}
            for evt in engine.stream_chat_v9(
                dec.query_text or user_text,
                history=history or [],
                auto_memorize=False,
                max_tokens=max_tokens,
                thinking_level=thinking_level,
                thinking_budget=thinking_budget,
                query_lobes=valid_targets,
                write_lobe=valid_targets[0] if valid_targets else None,
                enable_recall_memory=bool(valid_targets),
                enable_prompt_injection=bool(valid_targets),
                enable_live_listen=bool(valid_targets),
            ):
                self._collect_recalled_keys(evt, recalled_keys)
                td_raw = evt.get("thought_delta") or evt.get("thinking_delta")
                if td_raw:
                    td = str(td_raw)
                    thinking_parts.append(td)
                    yield {"thinking_delta": td}
                if evt.get("delta"):
                    dt = str(evt["delta"])
                    answer_parts.append(dt)
                    yield {"delta": dt}
                if evt.get("done"):
                    last_done_evt = dict(evt)

            answer_llm_ms = round((time.perf_counter() - t_ans0) * 1000.0, 1)
            unconfirmed = self._collect_unconfirmed(engine, valid_targets, recalled_keys, "".join(answer_parts))
            footer = self._unconfirmed_footer(unconfirmed)
            if footer:
                answer_parts.append(footer)
                yield {"delta": footer}
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            timings = {
                **dict(dec.timings_ms or {}),
                "store_ms": store_ms,
                "load_lobes_ms": load_lobes_ms,
                "answer_llm_ms": answer_llm_ms,
                "total_ms": elapsed_ms,
            }
            scan_seg = (
                f"循环探测 {_fmt_ms(float(timings['scan_ms']))} (并发{timings.get('scan_batch_size', eff_scan_batch)}·{timings.get('scan_thinking_level', eff_scan_thinking)}) · "
                if "scan_ms" in timings
                else ""
            )
            store_seg = f" · 顺手存储 {_fmt_ms(store_ms)}" if store_ms > 0 else ""
            load_seg = f" · 挂载分类 {_fmt_ms(load_lobes_ms)}" if valid_targets else ""
            t_line = (
                f"\n⏱ 耗时定位：{scan_seg}意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} ({timings.get('stage1_thinking', 'off')})"
                f"{store_seg}{load_seg} · 对话回答 {_fmt_ms(answer_llm_ms)} · 总计 {_fmt_ms(elapsed_ms)}\n"
            )
            thinking_parts.append(t_line)
            yield {"thinking_delta": t_line}
            out_done = dict(last_done_evt)
            out_done["done"] = True
            out_done["answer"] = "".join(answer_parts)
            out_done["thinking"] = "".join(thinking_parts)
            out_done["router_result"] = {
                "ok": True,
                "action": "chat",
                "routing_mode": eff_mode,
                "target_lobe_ids": valid_targets,
                "target_lobe_names": loaded_names,
                "already_loaded": already_loaded,
                "newly_loaded": newly_loaded,
                "stored_memory": stored_memory_info,
                "unconfirmed_memories": unconfirmed,
                "project_name": dec.project_name,
                "elapsed_ms": elapsed_ms,
                "timings_ms": timings,
            }
            yield out_done
            return

        # ----- 6) QUERY (Two-Stage: Auto-load 1..N matched global lobes -> Re-query) -----
        valid_targets = [lid for lid in dec.target_lobe_ids if lid in engine.lobes]
        if eff_mode != "scan" and not dec.missing_category_name and not dec.project_name:
            catalog = self.get_global_catalog(engine)
            evidence_lids = self._find_evidence_lobes_for_query(
                engine, dec.query_text or user_text, catalog, limit=4
            )
            if evidence_lids:
                # Prioritize categories that actually contain matching engrams (prevents a 4-lobe
                # cap from dropping the 5th category where the queried memory really lives!).
                added = [lid for lid in evidence_lids if lid not in valid_targets]
                merged_targets = list(dict.fromkeys(list(evidence_lids) + list(valid_targets)))[:4]
                if added:
                    added_names = "、".join(f"「{engine.lobes[x].name}」" for x in added if x in engine.lobes)
                    note = f"🔍 跨分类内容命中：已将含匹配记忆的分类提前加入本次检索：{added_names}\n"
                    thinking_parts.append(note)
                    yield {"thinking_delta": note}
                valid_targets = merged_targets
            elif not valid_targets:
                cand_lids = self._find_candidate_lobes_for_query(
                    engine, dec.query_text or user_text, catalog, limit=4
                )
                if cand_lids:
                    valid_targets = cand_lids
                    cand_names = "、".join(f"「{engine.lobes[x].name}」" for x in valid_targets if x in engine.lobes)
                    note = f"🔍 检索未限定单一分类，已自动从已有全局分类中筛选相关分类进行查验：{cand_names}\n"
                    thinking_parts.append(note)
                    yield {"thinking_delta": note}
        if not valid_targets:
            catalog = self.get_global_catalog(engine)
            if eff_mode == "scan" and not dec.missing_category_name and not dec.project_name and hasattr(engine, "stream_chat_v9"):
                yield {
                    "router_stage": "answering",
                    "step": 4,
                    "message": f"💬 已完成全部 {len(catalog)} 个分类逐类探测（均未命中），正在生成最终回答…",
                }
                phase2_header = (
                    f"\n[阶段 2 · 循环探测未命中任何记忆分类（共探测 {len(catalog)} 个），进入直接回答]\n"
                )
                thinking_parts.append(phase2_header)
                yield {"thinking_delta": phase2_header}
                t_ans0 = time.perf_counter()
                last_done_evt_empty: Dict[str, Any] = {}
                scan_empty_prompt = (
                    f"【系统说明】前置循环探测已逐一检查全部 {len(catalog)} 个全局记忆分类，均未找到与当前问题匹配的记忆。\n"
                    f"请基于这一事实直接、清晰地回答用户的问题（若用户在核查某记忆是否已存，请明确告知尚未找到相关记录）。\n\n"
                    f"【用户问题】\n{dec.query_text or user_text}"
                )
                for evt in engine.stream_chat_v9(
                    scan_empty_prompt,
                    history=history or [],
                    auto_memorize=False,
                    max_tokens=max_tokens,
                    thinking_level=thinking_level,
                    thinking_budget=thinking_budget,
                    query_lobes=[],
                    write_lobe=None,
                    enable_recall_memory=False,
                    enable_prompt_injection=False,
                    enable_live_listen=False,
                ):
                    td_raw = evt.get("thought_delta") or evt.get("thinking_delta")
                    if td_raw:
                        td = str(td_raw)
                        thinking_parts.append(td)
                        yield {"thinking_delta": td}
                    if evt.get("delta"):
                        dt = str(evt["delta"])
                        answer_parts.append(dt)
                        yield {"delta": dt}
                    if evt.get("done"):
                        last_done_evt_empty = dict(evt)
                answer_llm_ms = round((time.perf_counter() - t_ans0) * 1000.0, 1)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                timings = {
                    **dict(dec.timings_ms or {}),
                    "load_lobes_ms": 0.0,
                    "answer_llm_ms": answer_llm_ms,
                    "total_ms": elapsed_ms,
                }
                scan_seg = (
                    f"循环探测 {_fmt_ms(float(timings['scan_ms']))} (并发{timings.get('scan_batch_size', eff_scan_batch)}·{timings.get('scan_thinking_level', eff_scan_thinking)}) · "
                    if "scan_ms" in timings
                    else ""
                )
                t_line = (
                    f"\n⏱ 耗时定位：{scan_seg}意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} ({timings.get('stage1_thinking', 'off')}) · "
                    f"直接回答 {_fmt_ms(answer_llm_ms)} · 总计 {_fmt_ms(elapsed_ms)}\n"
                )
                thinking_parts.append(t_line)
                yield {"thinking_delta": t_line}
                out_empty = dict(last_done_evt_empty)
                out_empty["done"] = True
                out_empty["answer"] = "".join(answer_parts)
                out_empty["thinking"] = "".join(thinking_parts)
                out_empty["router_result"] = {
                    "ok": True,
                    "action": "query",
                    "routing_mode": eff_mode,
                    "target_lobe_ids": [],
                    "target_lobe_names": [],
                    "already_loaded": [],
                    "newly_loaded": [],
                    "unconfirmed_memories": [],
                    "project_name": dec.project_name,
                    "elapsed_ms": elapsed_ms,
                    "timings_ms": timings,
                }
                yield out_empty
                return
            avail = "、".join(f"「{c['name']}」" for c in catalog) if catalog else "（暂无任何全局记忆分类）"
            missing = dec.missing_category_name or "指定项目"
            msg = f"记忆分类「{missing}」不存在。当前已有全局记忆分类：{avail}。"
            if dec.project_name:
                projects = [c["project_name"] for c in catalog if c.get("project_name")]
                p_avail = "、".join(f"「{x}」" for x in projects) if projects else "（暂无任何项目记忆）"
                msg = f"项目记忆「{dec.project_name}」不存在。当前已有项目记忆：{p_avail}。"
            yield {"delta": msg}
            yield {
                "done": True,
                "answer": msg,
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": False,
                    "action": "query",
                    "routing_mode": eff_mode,
                    "reason": "category_not_found",
                    "missing_category_name": missing,
                    "available_categories": [c["name"] for c in catalog],
                },
            }
            return

        t_load0 = time.perf_counter()
        already_loaded: List[str] = []
        newly_loaded: List[str] = []
        for lid in valid_targets:
            was_loaded = bool(
                engine.is_lobe_loaded_in_ram(lid) if hasattr(engine, "is_lobe_loaded_in_ram") else False
            )
            if was_loaded:
                already_loaded.append(lid)
            else:
                newly_loaded.append(lid)
            engine._ensure_lobe_index_loaded(lid)
        engine.touch_lobes(valid_targets)
        load_lobes_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)

        loaded_names = [engine.lobes[lid].name for lid in valid_targets]
        yield {
            "router_stage": "loaded",
            "target_lobe_ids": valid_targets,
            "target_lobe_names": loaded_names,
            "already_loaded": already_loaded,
            "newly_loaded": newly_loaded,
            "message": f"⚡ 已自动挂载 {len(valid_targets)} 个记忆分类（{' + '.join(loaded_names)}），正在深度检索回答…",
        }

        phase2_header = (
            f"\n[阶段 2 · 已挂载目标记忆分类: {', '.join(f'{engine.lobes[x].name}({x})' for x in valid_targets)}]\n"
        )
        thinking_parts.append(phase2_header)
        yield {"thinking_delta": phase2_header}

        t_ans0 = time.perf_counter()
        last_done_evt: Dict[str, Any] = {}
        for evt in engine.stream_chat_v9(
            dec.query_text or user_text,
            history=history or [],
            auto_memorize=False,
            max_tokens=max_tokens,
            thinking_level=thinking_level,
            thinking_budget=thinking_budget,
            query_lobes=valid_targets,
            write_lobe=valid_targets[0],
            enable_recall_memory=True,
            enable_prompt_injection=True,
            enable_live_listen=True,
        ):
            self._collect_recalled_keys(evt, recalled_keys)
            td_raw = evt.get("thought_delta") or evt.get("thinking_delta")
            if td_raw:
                td = str(td_raw)
                thinking_parts.append(td)
                yield {"thinking_delta": td}
            if evt.get("delta"):
                dt = str(evt["delta"])
                answer_parts.append(dt)
                yield {"delta": dt}
            if evt.get("done"):
                last_done_evt = dict(evt)

        answer_llm_ms = round((time.perf_counter() - t_ans0) * 1000.0, 1)
        unconfirmed = self._collect_unconfirmed(engine, valid_targets, recalled_keys, "".join(answer_parts))
        footer = self._unconfirmed_footer(unconfirmed)
        if footer:
            answer_parts.append(footer)
            yield {"delta": footer}
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        timings = {
            **dict(dec.timings_ms or {}),
            "load_lobes_ms": load_lobes_ms,
            "answer_llm_ms": answer_llm_ms,
            "total_ms": elapsed_ms,
        }
        scan_seg = (
            f"循环探测 {_fmt_ms(float(timings['scan_ms']))} (并发{timings.get('scan_batch_size', eff_scan_batch)}·{timings.get('scan_thinking_level', eff_scan_thinking)}) · "
            if "scan_ms" in timings
            else ""
        )
        t_line = (
            f"\n⏱ 耗时定位：{scan_seg}意图路由 {_fmt_ms(float(timings.get('router_llm_ms', 0.0)))} ({timings.get('stage1_thinking', 'off')}) · "
            f"挂载分类 {_fmt_ms(load_lobes_ms)} · 检索回答 {_fmt_ms(answer_llm_ms)} · 总计 {_fmt_ms(elapsed_ms)}\n"
        )
        thinking_parts.append(t_line)
        yield {"thinking_delta": t_line}
        out_done = dict(last_done_evt)
        out_done["done"] = True
        out_done["answer"] = "".join(answer_parts)
        out_done["thinking"] = "".join(thinking_parts)
        out_done["router_result"] = {
            "ok": True,
            "action": "query",
            "routing_mode": eff_mode,
            "target_lobe_ids": valid_targets,
            "target_lobe_names": loaded_names,
            "already_loaded": already_loaded,
            "newly_loaded": newly_loaded,
            "unconfirmed_memories": unconfirmed,
            "project_name": dec.project_name,
            "elapsed_ms": elapsed_ms,
            "timings_ms": timings,
        }
        yield out_done


# --------------------------------------------------------------------------- #
# FIFO Queue + Configurable Concurrency + Per-Lobe Serialization Scheduler
# --------------------------------------------------------------------------- #

class _FifoConcurrencyGate:
    """
    Async concurrency limiter that grants permits strictly in FIFO arrival order
    and supports dynamic resizing of `max_concurrency` at runtime.
    """

    def __init__(self, max_concurrency: int = DEFAULT_MAX_CONCURRENCY) -> None:
        self._limit = max(1, min(8, int(max_concurrency)))
        self._in_use = 0
        self._waiters: Deque[asyncio.Future[None]] = collections.deque()

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def in_use(self) -> int:
        return self._in_use

    @property
    def queued_count(self) -> int:
        return sum(1 for fut in self._waiters if not fut.done())

    def set_limit(self, new_limit: int) -> int:
        self._limit = max(1, min(8, int(new_limit)))
        self._wake_next()
        return self._limit

    def _wake_next(self) -> None:
        while self._in_use < self._limit and self._waiters:
            fut = self._waiters.popleft()
            if fut.done():
                continue
            self._in_use += 1
            fut.set_result(None)

    async def acquire(self) -> None:
        if self._in_use < self._limit and not self._waiters:
            self._in_use += 1
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._waiters.append(fut)
        try:
            await fut
        except BaseException:
            if not fut.done():
                fut.cancel()
            else:
                self.release()
            raise

    def release(self) -> None:
        if self._in_use > 0:
            self._in_use -= 1
        self._wake_next()

    @contextlib.asynccontextmanager
    async def slot(self):
        await self.acquire()
        try:
            yield
        finally:
            self.release()


@dataclasses.dataclass
class McpCallRecord:
    call_id: str
    seq: int
    created_at: float
    client_name: str
    tool_name: str
    request_text: str
    status: str = "queued"  # queued | waiting_lobe_lock | routing | running | completed | failed
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    action: str = ""
    target_lobe_ids: List[str] = dataclasses.field(default_factory=list)
    target_lobe_names: List[str] = dataclasses.field(default_factory=list)
    thinking: str = ""
    result: str = ""
    error: str = ""
    queue_wait_ms: float = 0.0
    exec_ms: float = 0.0
    project: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["created_time_str"] = _iso_ts(self.created_at)
        d["started_time_str"] = _iso_ts(self.started_at) if self.started_at else ""
        d["finished_time_str"] = _iso_ts(self.finished_at) if self.finished_at else ""
        d["live_exec_ms"] = (
            round(max(0.0, time.time() - self.started_at) * 1000.0, 1)
            if (self.started_at and not self.finished_at)
            else self.exec_ms
        )
        return d


@dataclasses.dataclass
class AsyncMemoryTask:
    """
    One accepted-but-not-yet-finished memory call.

    External MCP clients (Codex, Claude Code, Antigravity) impose their own tool
    call timeouts, while a routed memory call runs a local model and may sit in
    the FIFO queue behind other clients first. So the HTTP call that submits work
    returns one of these immediately, and the client reads the outcome back with
    `memory_result` — as many times as it needs, since a timed-out poll loses
    nothing: the queue keeps running and the finished result waits here.
    """

    task_id: str
    call_id: str
    client_name: str
    tool_name: str
    request_text: str
    project: str = ""
    created_at: float = 0.0
    finished_at: Optional[float] = None
    status: str = "queued"  # queued | waiting_lobe_lock | routing | running | completed | failed
    payload: Optional[Dict[str, Any]] = None
    error: str = ""
    poll_count: int = 0
    last_polled_at: Optional[float] = None
    first_delivered_at: Optional[float] = None
    #: Live scheduler record; its `status`/`thinking` move while the task runs.
    record: Optional[McpCallRecord] = dataclasses.field(default=None, repr=False, compare=False)
    #: Set exactly once, when the task reaches a terminal state.
    done: Optional[asyncio.Event] = dataclasses.field(default=None, repr=False, compare=False)
    #: Strong reference to the background runner, so it is never garbage collected
    #: mid-flight (asyncio only keeps weak references to scheduled tasks).
    runner: Optional[Any] = dataclasses.field(default=None, repr=False, compare=False)

    @property
    def is_terminal(self) -> bool:
        return self.status in ASYNC_TERMINAL_STATUSES

    def live_status(self) -> str:
        """Terminal status if finished, else the queue stage the record is in."""
        if self.is_terminal:
            return self.status
        if self.record is not None and self.record.status not in ASYNC_TERMINAL_STATUSES:
            return self.record.status
        return self.status

    def expires_at(self) -> Optional[float]:
        if self.finished_at is None:
            return None
        return self.finished_at + ASYNC_RESULT_TTL_SECONDS

    def to_dict(self) -> Dict[str, Any]:
        rec = self.record
        age = max(0.0, time.time() - self.created_at)
        out: Dict[str, Any] = {
            "task_id": self.task_id,
            "call_id": self.call_id,
            "client_name": self.client_name,
            "tool_name": self.tool_name,
            "request_text": self.request_text,
            "project": self.project,
            "status": self.live_status(),
            "finished": self.is_terminal,
            "created_at": self.created_at,
            "created_time_str": _iso_ts(self.created_at),
            "finished_at": self.finished_at,
            "finished_time_str": _iso_ts(self.finished_at) if self.finished_at else "",
            "age_seconds": round(age, 1),
            "elapsed_ms": round(
                ((self.finished_at or time.time()) - self.created_at) * 1000.0, 1
            ),
            "poll_count": int(self.poll_count),
            "last_polled_at": self.last_polled_at,
            "error": self.error,
            "result_ttl_seconds": int(ASYNC_RESULT_TTL_SECONDS),
            "expires_at": self.expires_at(),
            "action": rec.action if rec is not None else "",
            "target_lobe_ids": list(rec.target_lobe_ids) if rec is not None else [],
            "target_lobe_names": list(rec.target_lobe_names) if rec is not None else [],
            "queue_wait_ms": rec.queue_wait_ms if rec is not None else 0.0,
            "exec_ms": rec.exec_ms if rec is not None else 0.0,
        }
        return out


class MemoryRequestScheduler:
    """
    Coordinates concurrent MCP & routed memory calls:
      - FIFO arrival order up to `max_concurrency` (default 1).
      - Per-lobe async locking: when `max_concurrency > 1`, two requests targeting
        the SAME memory category (`lobe_id`) serialize cleanly instead of racing.
      - Live call records with streaming thinking & final results for the MCP UI tab.
    """

    def __init__(self, state_root: Path) -> None:
        self.state_root = Path(state_root)
        self.config_path = self.state_root / "mcp_hub_config.json"
        self.logs_path = self.state_root / "mcp_call_logs.json"

        cfg = self._load_config()
        self.max_concurrency: int = max(1, min(8, int(cfg.get("max_concurrency", DEFAULT_MAX_CONCURRENCY))))
        self.idle_unload_seconds: int = max(
            0, min(86400, int(cfg.get("idle_unload_seconds", DEFAULT_IDLE_UNLOAD_SECONDS)))
        )
        self.default_router_model_id: str = str(cfg.get("default_router_model_id") or "").strip()
        self.default_router_model_path: str = str(cfg.get("default_router_model_path") or "").strip()
        self.auto_switch_router_model: bool = bool(cfg.get("auto_switch_router_model", True))
        self.router_storage_note: str = str(cfg.get("router_storage_note") or "").strip()
        # Experimental index architectures (`key_2bit` / `hybrid_h_k2`) are off
        # unless the user turns them on in Settings. Only the two supported modes
        # (full K/V synaptic field, full hidden-layer map) are offered by default.
        self.experimental_index_modes: bool = bool(cfg.get("experimental_index_modes", False))
        # Memory verification (记忆校验) is off until the user turns it on in Settings.
        self.memory_verification_enabled: bool = bool(cfg.get("memory_verification_enabled", False))
        # Studio interface language: "en" (default) or "zh".
        self.ui_language: str = "zh" if str(cfg.get("ui_language") or "").strip().lower() == "zh" else "en"
        # Global memory routing strategy: "kv" (default 3-bit KV core router) or "scan" (loop/scan pre-router).
        self.router_mode: str = normalize_router_mode(cfg.get("router_mode"))
        self.router_scan_thinking_level: str = normalize_scan_thinking_level(
            cfg.get("router_scan_thinking_level")
        )
        self.router_scan_batch_size: int = normalize_scan_batch_size(cfg.get("router_scan_batch_size"))
        # Default storage format for categories the global router creates by itself.
        # Changing it never touches categories that already exist.
        fmt = normalize_new_lobe_format(
            {
                "index_mode": cfg.get("router_default_index_mode"),
                "slot_budget": cfg.get("router_default_slot_budget", SLOT_BUDGET_DEFAULT),
                "compile_policy": cfg.get("router_default_compile_policy"),
                "kv_bits": cfg.get("router_default_kv_bits"),
            }
        )
        self.router_default_index_mode: str = fmt["index_mode"]
        self.router_default_slot_budget: int = fmt["slot_budget"]
        self.router_default_compile_policy: str = fmt["compile_policy"]
        self.router_default_kv_bits: int = fmt["kv_bits"]
        # Constant-size per-route capsule GDN layer depth (`off` | `top4` | `all`).
        self.router_capsule_gdn_mode: str = normalize_router_capsule_gdn_mode(
            cfg.get("router_capsule_gdn_mode")
        )

        self._gate = _FifoConcurrencyGate(self.max_concurrency)
        self._lobe_locks: Dict[str, asyncio.Lock] = {}
        self._seq = 0
        self._records: Deque[McpCallRecord] = collections.deque(maxlen=MAX_CALL_LOG_ENTRIES)
        self._records_by_id: Dict[str, McpCallRecord] = {}
        # Accepted async memory tasks, in arrival order. In-memory only and
        # TTL-bounded: a result is a handoff to one waiting client, not a log
        # (the durable call log above is `mcp_call_logs.json`).
        self._async_tasks: Dict[str, AsyncMemoryTask] = {}
        self._load_logs()

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.is_file():
            return {}
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_config(self) -> None:
        self.state_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            self.config_path,
            {
                "max_concurrency": int(self.max_concurrency),
                "idle_unload_seconds": int(self.idle_unload_seconds),
                "default_router_model_id": self.default_router_model_id,
                "default_router_model_path": self.default_router_model_path,
                "auto_switch_router_model": bool(self.auto_switch_router_model),
                "router_storage_note": self.router_storage_note,
                "experimental_index_modes": bool(self.experimental_index_modes),
                "memory_verification_enabled": bool(self.memory_verification_enabled),
                "ui_language": self.ui_language,
                "router_mode": self.router_mode,
                "router_scan_thinking_level": self.router_scan_thinking_level,
                "router_scan_batch_size": int(self.router_scan_batch_size),
                "router_default_index_mode": self.router_default_index_mode,
                "router_default_slot_budget": int(self.router_default_slot_budget),
                "router_default_compile_policy": self.router_default_compile_policy,
                "router_default_kv_bits": int(self.router_default_kv_bits),
                "router_capsule_gdn_mode": self.router_capsule_gdn_mode,
            },
        )

    def get_settings(self) -> Dict[str, Any]:
        return {
            "max_concurrency": int(self.max_concurrency),
            "idle_unload_seconds": int(self.idle_unload_seconds),
            "default_router_model_id": self.default_router_model_id,
            "default_router_model_path": self.default_router_model_path,
            "auto_switch_router_model": bool(self.auto_switch_router_model),
            "router_storage_note": self.router_storage_note,
            "experimental_index_modes": bool(self.experimental_index_modes),
            "memory_verification_enabled": bool(self.memory_verification_enabled),
            "ui_language": self.ui_language,
            "router_mode": self.router_mode,
            "router_scan_thinking_level": self.router_scan_thinking_level,
            "router_scan_batch_size": int(self.router_scan_batch_size),
            "router_default_index_mode": self.router_default_index_mode,
            "router_default_slot_budget": int(self.router_default_slot_budget),
            "router_default_compile_policy": self.router_default_compile_policy,
            "router_default_kv_bits": int(self.router_default_kv_bits),
            "router_capsule_gdn_mode": self.router_capsule_gdn_mode,
            "state_root": str(self.state_root),
            "config_path": str(self.config_path),
        }

    def new_lobe_defaults(self) -> Dict[str, Any]:
        """The storage format the global router stamps on categories it creates itself."""
        return {
            "index_mode": self.router_default_index_mode,
            "slot_budget": int(self.router_default_slot_budget),
            "compile_policy": self.router_default_compile_policy,
            "kv_bits": int(self.router_default_kv_bits),
        }

    def _load_logs(self) -> None:
        if not self.logs_path.is_file():
            return
        try:
            items = json.loads(self.logs_path.read_text(encoding="utf-8"))
            if not isinstance(items, list):
                return
            for raw in items[-MAX_CALL_LOG_ENTRIES:]:
                if not isinstance(raw, dict) or "call_id" not in raw:
                    continue
                rec = McpCallRecord(
                    call_id=str(raw["call_id"]),
                    seq=int(raw.get("seq", 0)),
                    created_at=float(raw.get("created_at", 0.0)),
                    client_name=str(raw.get("client_name", "mcp")),
                    tool_name=str(raw.get("tool_name", "")),
                    request_text=str(raw.get("request_text", "")),
                    status=str(raw.get("status", "completed")),
                    started_at=raw.get("started_at"),
                    finished_at=raw.get("finished_at"),
                    action=str(raw.get("action", "")),
                    target_lobe_ids=list(raw.get("target_lobe_ids") or []),
                    target_lobe_names=list(raw.get("target_lobe_names") or []),
                    thinking=str(raw.get("thinking", "")),
                    result=str(raw.get("result", "")),
                    error=str(raw.get("error", "")),
                    queue_wait_ms=float(raw.get("queue_wait_ms", 0.0)),
                    exec_ms=float(raw.get("exec_ms", 0.0)),
                    project=str(raw.get("project", "")),
                )
                if rec.status in ("queued", "waiting_lobe_lock", "routing", "running"):
                    rec.status = "failed"
                    rec.error = "interrupted by server restart"
                self._records.append(rec)
                self._records_by_id[rec.call_id] = rec
                self._seq = max(self._seq, rec.seq)
        except Exception:
            pass

    def _save_logs(self) -> None:
        try:
            self.state_root.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                self.logs_path,
                [r.to_dict() for r in list(self._records)[-MAX_CALL_LOG_ENTRIES:]],
            )
        except Exception:
            pass

    def update_settings(
        self,
        *,
        max_concurrency: Optional[int] = None,
        idle_unload_seconds: Optional[int] = None,
        default_router_model_id: Optional[str] = None,
        default_router_model_path: Optional[str] = None,
        auto_switch_router_model: Optional[bool] = None,
        router_storage_note: Optional[str] = None,
        experimental_index_modes: Optional[bool] = None,
        memory_verification_enabled: Optional[bool] = None,
        ui_language: Optional[str] = None,
        router_mode: Optional[str] = None,
        router_scan_thinking_level: Optional[str] = None,
        router_scan_batch_size: Optional[int] = None,
        router_default_index_mode: Optional[str] = None,
        router_default_slot_budget: Optional[int] = None,
        router_default_compile_policy: Optional[str] = None,
        router_default_kv_bits: Optional[int] = None,
        router_capsule_gdn_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        if max_concurrency is not None:
            self.max_concurrency = self._gate.set_limit(max_concurrency)
        if idle_unload_seconds is not None:
            val = int(idle_unload_seconds)
            if val != 0:
                val = max(60, min(86400, val))
            self.idle_unload_seconds = val
        if default_router_model_id is not None:
            self.default_router_model_id = str(default_router_model_id).strip()
        if default_router_model_path is not None:
            self.default_router_model_path = str(default_router_model_path).strip()
        if auto_switch_router_model is not None:
            self.auto_switch_router_model = bool(auto_switch_router_model)
        if router_storage_note is not None:
            self.router_storage_note = str(router_storage_note).strip()[:300]
        if experimental_index_modes is not None:
            self.experimental_index_modes = bool(experimental_index_modes)
            # Turning experimental architectures off also takes the router's
            # default new-category format back to a supported one, so the router
            # cannot keep stamping an architecture the user just disabled. Existing
            # categories keep theirs and stay searchable either way.
            if not self.experimental_index_modes and self.router_default_index_mode in INDEX_MODES_EXPERIMENTAL:
                self.router_default_index_mode = INDEX_MODE_DEFAULT_NEW
        if memory_verification_enabled is not None:
            self.memory_verification_enabled = bool(memory_verification_enabled)
        if ui_language is not None:
            self.ui_language = "zh" if str(ui_language).strip().lower() == "zh" else "en"
        if router_mode is not None:
            self.router_mode = normalize_router_mode(router_mode)
        if router_scan_thinking_level is not None:
            self.router_scan_thinking_level = normalize_scan_thinking_level(router_scan_thinking_level)
        if router_scan_batch_size is not None:
            self.router_scan_batch_size = normalize_scan_batch_size(router_scan_batch_size)
        if router_default_index_mode is not None:
            self.router_default_index_mode = normalize_index_mode(router_default_index_mode)
        if router_default_slot_budget is not None:
            self.router_default_slot_budget = clamp_slot_budget(router_default_slot_budget)
        if router_default_compile_policy is not None:
            self.router_default_compile_policy = normalize_compile_policy(router_default_compile_policy)
        if router_default_kv_bits is not None:
            self.router_default_kv_bits = normalize_kv_bits(router_default_kv_bits)
        if router_capsule_gdn_mode is not None:
            self.router_capsule_gdn_mode = normalize_router_capsule_gdn_mode(router_capsule_gdn_mode)
        self._save_config()
        out = self.get_settings()
        out["ok"] = True
        return out

    def clear_logs(self) -> int:
        active = [r for r in self._records if r.status in ("queued", "waiting_lobe_lock", "routing", "running")]
        removed = len(self._records) - len(active)
        self._records.clear()
        self._records_by_id.clear()
        for r in active:
            self._records.append(r)
            self._records_by_id[r.call_id] = r
        self._save_logs()
        return removed

    def delete_log(self, call_id: str) -> Dict[str, Any]:
        """Delete a single completed/failed call record while protecting active in-flight calls."""
        cid = str(call_id or "").strip()
        if not cid:
            return {"ok": False, "reason": "empty_id", "removed": 0}
        rec = self._records_by_id.get(cid)
        if rec is None:
            return {"ok": False, "reason": "not_found", "removed": 0}
        if rec.status in ("queued", "waiting_lobe_lock", "routing", "running"):
            return {"ok": False, "reason": "active", "removed": 0}
        kept = [r for r in self._records if r.call_id != cid]
        self._records.clear()
        self._records_by_id.clear()
        for r in kept:
            self._records.append(r)
            self._records_by_id[r.call_id] = r
        self._save_logs()
        return {"ok": True, "removed": 1, "call_id": cid}

    def _get_lobe_lock(self, key: str) -> asyncio.Lock:
        lock = self._lobe_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._lobe_locks[key] = lock
        return lock

    @contextlib.asynccontextmanager
    async def acquire_lobe_locks(self, lock_keys: Sequence[str], record: Optional[McpCallRecord] = None):
        """Acquire sorted per-lobe async locks (deadlock-free) so same-lobe operations serialize."""
        ordered = sorted({str(k) for k in lock_keys if k})
        if not ordered:
            yield
            return
        locks = [self._get_lobe_lock(k) for k in ordered]
        acquired: List[asyncio.Lock] = []
        try:
            for lk in locks:
                if lk.locked() and record is not None:
                    record.status = "waiting_lobe_lock"
                await lk.acquire()
                acquired.append(lk)
            yield
        finally:
            for lk in reversed(acquired):
                lk.release()

    def create_record(
        self,
        *,
        client_name: str,
        tool_name: str,
        request_text: str,
        project: str = "",
    ) -> McpCallRecord:
        self._seq += 1
        rec = McpCallRecord(
            call_id=f"mcp_{uuid.uuid4().hex[:10]}",
            seq=self._seq,
            created_at=time.time(),
            client_name=(client_name or "mcp").strip() or "mcp",
            tool_name=tool_name,
            request_text=request_text,
            status="queued",
            project=str(project or "").strip(),
        )
        if len(self._records) == self._records.maxlen:
            evicted = self._records[0]
            self._records_by_id.pop(evicted.call_id, None)
        self._records.append(rec)
        self._records_by_id[rec.call_id] = rec
        return rec

    async def submit(
        self,
        *,
        client_name: str,
        tool_name: str,
        request_text: str,
        resolve_lock_keys: Callable[[McpCallRecord], Awaitable[List[str]]],
        execute_fn: Callable[[McpCallRecord], Awaitable[Dict[str, Any]]],
        record: Optional[McpCallRecord] = None,
    ) -> Tuple[McpCallRecord, Dict[str, Any]]:
        """
        Enqueue a memory call in strict FIFO order up to `max_concurrency`,
        then serialize same-lobe operations via per-lobe locks.

        Pass `record` to reuse a record created earlier (the async handshake
        hands the client its `call_id` the moment the call is accepted, which is
        before this coroutine starts running).
        """
        rec = record if record is not None else self.create_record(
            client_name=client_name,
            tool_name=tool_name,
            request_text=request_text,
        )
        t_enqueue = time.perf_counter()
        try:
            async with self._gate.slot():
                rec.started_at = time.time()
                rec.queue_wait_ms = round((time.perf_counter() - t_enqueue) * 1000.0, 1)
                rec.status = "routing"
                lock_keys = await resolve_lock_keys(rec)
                async with self.acquire_lobe_locks(lock_keys, record=rec):
                    rec.status = "running"
                    t_exec = time.perf_counter()
                    payload = await execute_fn(rec)
                    rec.exec_ms = round((time.perf_counter() - t_exec) * 1000.0, 1)
                    rec.status = "completed"
                    rec.finished_at = time.time()
                    if not rec.result and isinstance(payload, dict):
                        rec.result = str(payload.get("answer") or payload.get("text") or "")
                    self._save_logs()
                    return rec, payload
        except Exception as exc:
            rec.status = "failed"
            rec.error = str(exc)
            rec.finished_at = time.time()
            self._save_logs()
            raise

    # ------------------------------------------------------------------ #
    # Asynchronous task handshake (accept now, deliver on poll)
    # ------------------------------------------------------------------ #

    @staticmethod
    def normalize_wait_seconds(raw: Any) -> float:
        """Clamp a client-supplied `wait_seconds` into the supported window."""
        if raw is None or raw == "":
            return ASYNC_WAIT_DEFAULT_SECONDS
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return ASYNC_WAIT_DEFAULT_SECONDS
        if val != val or val in (float("inf"), float("-inf")):  # NaN / inf
            return ASYNC_WAIT_DEFAULT_SECONDS
        return max(ASYNC_WAIT_MIN_SECONDS, min(ASYNC_WAIT_MAX_SECONDS, val))

    def get_async_task(self, task_id: str) -> Optional[AsyncMemoryTask]:
        return self._async_tasks.get(str(task_id or "").strip())

    def async_queue_position(self, task: AsyncMemoryTask) -> int:
        """How many unfinished tasks are ahead of this one (0 = it is next/running)."""
        return sum(
            1
            for t in self._async_tasks.values()
            if not t.is_terminal and t.task_id != task.task_id and t.created_at < task.created_at
        )

    def purge_expired_async_tasks(self, now: Optional[float] = None) -> int:
        """
        Drop finished tasks whose result has gone unclaimed past the TTL, so an
        abandoned client (one that never came back for its answer) cannot grow
        this map without bound. Unfinished tasks are never dropped here.
        """
        ts = time.time() if now is None else float(now)
        dropped = 0
        for task_id, task in list(self._async_tasks.items()):
            expires = task.expires_at()
            if expires is not None and ts >= expires:
                self._async_tasks.pop(task_id, None)
                dropped += 1
        # Second line of defence: never retain more than MAX_ASYNC_TASKS records.
        # Oldest finished first; unfinished ones are always kept.
        if len(self._async_tasks) > MAX_ASYNC_TASKS:
            finished = sorted(
                (t for t in self._async_tasks.values() if t.is_terminal),
                key=lambda t: (t.finished_at or t.created_at),
            )
            excess = len(self._async_tasks) - MAX_ASYNC_TASKS
            for task in finished[:excess]:
                self._async_tasks.pop(task.task_id, None)
                dropped += 1
        return dropped

    def clear_finished_async_tasks(self) -> int:
        removed = 0
        for task_id, task in list(self._async_tasks.items()):
            if task.is_terminal:
                self._async_tasks.pop(task_id, None)
                removed += 1
        return removed

    def submit_async(
        self,
        *,
        client_name: str,
        tool_name: str,
        request_text: str,
        resolve_lock_keys: Callable[[McpCallRecord], Awaitable[List[str]]],
        execute_fn: Callable[[McpCallRecord], Awaitable[Dict[str, Any]]],
        project: str = "",
    ) -> AsyncMemoryTask:
        """
        Accept a memory call into the FIFO queue and return its task handle at
        once, without waiting for the local model.

        Must be called from the server's event loop (the single thread that owns
        the engine), because the work runs as a task on that same loop and so
        still goes through `gpu_lock` exactly as a synchronous call would.
        """
        self.purge_expired_async_tasks()
        rec = self.create_record(
            client_name=client_name,
            tool_name=tool_name,
            request_text=request_text,
            project=str(project or ""),
        )
        task = AsyncMemoryTask(
            task_id=f"{ASYNC_TASK_ID_PREFIX}{uuid.uuid4().hex[:12]}",
            call_id=rec.call_id,
            client_name=rec.client_name,
            tool_name=tool_name,
            request_text=request_text,
            project=str(project or ""),
            created_at=time.time(),
            status="queued",
            record=rec,
            done=asyncio.Event(),
        )
        self._async_tasks[task.task_id] = task
        task.runner = asyncio.ensure_future(
            self._run_async_task(
                task,
                rec,
                resolve_lock_keys=resolve_lock_keys,
                execute_fn=execute_fn,
            )
        )
        return task

    async def _run_async_task(
        self,
        task: AsyncMemoryTask,
        rec: McpCallRecord,
        *,
        resolve_lock_keys: Callable[[McpCallRecord], Awaitable[List[str]]],
        execute_fn: Callable[[McpCallRecord], Awaitable[Dict[str, Any]]],
    ) -> None:
        """Run one accepted task to a terminal state and wake every poller."""
        try:
            _rec, payload = await self.submit(
                client_name=task.client_name,
                tool_name=task.tool_name,
                request_text=task.request_text,
                resolve_lock_keys=resolve_lock_keys,
                execute_fn=execute_fn,
                record=rec,
            )
            task.payload = dict(payload) if isinstance(payload, dict) else {"answer": str(payload)}
            task.status = "completed"
        except asyncio.CancelledError:
            task.status = "failed"
            task.error = task.error or "任务已被取消"
            task.finished_at = time.time()
            if task.done is not None:
                task.done.set()
            raise
        except Exception as exc:
            task.status = "failed"
            task.error = str(exc) or exc.__class__.__name__
        finally:
            if task.status not in ASYNC_TERMINAL_STATUSES:
                # Defensive: never leave a poller waiting on an event nobody sets.
                task.status = "failed"
                task.error = task.error or "任务未产生结果"
            if task.finished_at is None:
                task.finished_at = time.time()
            if task.done is not None and not task.done.is_set():
                task.done.set()

    def async_task_state(self, task: AsyncMemoryTask) -> Dict[str, Any]:
        """Client-facing view of one task (safe to serialize into a tool result)."""
        out = task.to_dict()
        out["found"] = True
        out["ok"] = True
        out["queue_position"] = self.async_queue_position(task)
        out["in_flight_count"] = self._gate.in_use
        out["pending_count"] = sum(1 for t in self._async_tasks.values() if not t.is_terminal)
        if task.is_terminal:
            payload = task.payload if isinstance(task.payload, dict) else {}
            out["payload"] = payload
            out["answer"] = str(payload.get("answer") or payload.get("text") or "")
            out["is_error"] = bool(task.status == "failed" or payload.get("is_error"))
        else:
            out["payload"] = None
            out["answer"] = ""
            out["is_error"] = False
        return out

    async def await_async_task(self, task_id: str, wait_seconds: Any = None) -> Dict[str, Any]:
        """
        Read one accepted task's outcome, waiting up to `wait_seconds` for it.

        Returns the instant the task finishes. On timeout it reports the live
        queue stage instead, and the same `task_id` can be polled again — the
        work keeps running either way, so a client tool-call timeout never loses
        a result. Unknown ids report `found: False` (expired past the TTL, or
        submitted before a server restart).
        """
        self.purge_expired_async_tasks()
        tid = str(task_id or "").strip()
        wait = self.normalize_wait_seconds(wait_seconds)
        task = self._async_tasks.get(tid)
        if task is None:
            return {
                "ok": False,
                "found": False,
                "task_id": tid,
                "status": "unknown",
                "finished": False,
                "wait_seconds": wait,
                "waited_seconds": 0.0,
                "result_ttl_seconds": int(ASYNC_RESULT_TTL_SECONDS),
                "pending_count": sum(1 for t in self._async_tasks.values() if not t.is_terminal),
            }
        task.poll_count += 1
        task.last_polled_at = time.time()
        t0 = time.perf_counter()
        if task.done is not None and not task.done.is_set() and wait > 0:
            try:
                await asyncio.wait_for(task.done.wait(), timeout=wait)
            except asyncio.TimeoutError:
                pass
        state = self.async_task_state(task)
        state["wait_seconds"] = wait
        state["waited_seconds"] = round(time.perf_counter() - t0, 3)
        if task.is_terminal and task.first_delivered_at is None:
            task.first_delivered_at = time.time()
        state["first_delivered_at"] = task.first_delivered_at
        return state

    async def cancel_pending_async_tasks(self) -> int:
        """
        Stop every unfinished task, for server shutdown.

        The tasks run detached from the HTTP request that submitted them, so
        nothing else would wait for them; cancelling marks each one failed and
        wakes its pollers instead of leaving the loop to tear them down.
        """
        pending = [t for t in self._async_tasks.values() if not t.is_terminal and t.runner is not None]
        for task in pending:
            task.error = task.error or "NeuroQwen 服务正在关闭，任务已中止"
            task.runner.cancel()
        for task in pending:
            try:
                await task.runner
            except (asyncio.CancelledError, Exception):
                pass
        return len(pending)

    def async_tasks_snapshot(self, limit: int = 40) -> Dict[str, Any]:
        self.purge_expired_async_tasks()
        tasks = sorted(self._async_tasks.values(), key=lambda t: t.created_at, reverse=True)
        return {
            "result_ttl_seconds": int(ASYNC_RESULT_TTL_SECONDS),
            "default_wait_seconds": int(ASYNC_WAIT_DEFAULT_SECONDS),
            "max_wait_seconds": int(ASYNC_WAIT_MAX_SECONDS),
            "max_retained_tasks": int(MAX_ASYNC_TASKS),
            "pending_count": sum(1 for t in self._async_tasks.values() if not t.is_terminal),
            "finished_count": sum(1 for t in self._async_tasks.values() if t.is_terminal),
            "unclaimed_count": sum(
                1 for t in self._async_tasks.values() if t.is_terminal and t.first_delivered_at is None
            ),
            "total_retained": len(self._async_tasks),
            "tasks": [t.to_dict() for t in tasks[: max(1, min(200, int(limit)))]],
        }

    def snapshot(self, limit: int = 120) -> Dict[str, Any]:
        recs = list(self._records)
        recs.reverse()  # newest first
        active_statuses = {"queued", "waiting_lobe_lock", "routing", "running"}
        return {
            "max_concurrency": self.max_concurrency,
            "idle_unload_seconds": self.idle_unload_seconds,
            "default_router_model_id": self.default_router_model_id,
            "default_router_model_path": self.default_router_model_path,
            "auto_switch_router_model": self.auto_switch_router_model,
            "experimental_index_modes": bool(self.experimental_index_modes),
            "memory_verification_enabled": bool(self.memory_verification_enabled),
            "router_default_index_mode": self.router_default_index_mode,
            "router_default_slot_budget": int(self.router_default_slot_budget),
            "router_default_compile_policy": self.router_default_compile_policy,
            "router_default_kv_bits": int(self.router_default_kv_bits),
            "in_flight_count": self._gate.in_use,
            "queued_count": self._gate.queued_count,
            "active_calls": [r.to_dict() for r in recs if r.status in active_statuses],
            "calls": [r.to_dict() for r in recs[: max(1, min(200, int(limit)))]],
            "total_logged": len(self._records),
            "async_tasks": self.async_tasks_snapshot(),
        }


# --------------------------------------------------------------------------- #
# Portable Global Memory Data Export & Import (Works With or Without Model)
# --------------------------------------------------------------------------- #

def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def get_storage_stats(state_root: Path, engine: Any = None) -> Dict[str, Any]:
    """Summarize on-disk storage footprint of global lobes and the 3-bit KV Core Router."""
    root = Path(state_root)
    lobes_dir = root / "lobes"
    manifest_path = root / "lobes_manifest.json"
    lobes_meta: List[Dict[str, Any]] = []
    if engine is not None:
        for lid, info in engine.lobes.items():
            lobes_meta.append(
                {
                    "lobe_id": lid,
                    "name": info.name,
                    "lobe_type": getattr(info, "lobe_type", "normal"),
                    "index_mode": info.index_mode,
                    "num_engrams": len(engine.doc_timestamps.get(lid, {})),
                }
            )
    elif manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in raw.get("lobes", []):
                lobes_meta.append(
                    {
                        "lobe_id": str(item.get("lobe_id", "")),
                        "name": str(item.get("name", "")),
                        "lobe_type": str(item.get("lobe_type", "normal")),
                        "index_mode": str(item.get("index_mode", "kv_budget")),
                        "num_engrams": 0,
                    }
                )
        except Exception:
            pass

    global_count = 0
    normal_count = 0
    router_count = 0
    global_bytes = 0
    router_bytes = 0
    total_engrams = 0
    for m in lobes_meta:
        lid = m["lobe_id"]
        lt = m["lobe_type"]
        sz = _dir_size_bytes(lobes_dir / lid)
        total_engrams += int(m.get("num_engrams", 0))
        if lt == "global":
            global_count += 1
            global_bytes += sz
        elif lt == "router":
            router_count += 1
            router_bytes += sz
        else:
            normal_count += 1

    total_bytes = _dir_size_bytes(root)
    return {
        "state_root": str(root),
        "lobes_dir": str(lobes_dir),
        "global_lobe_count": global_count,
        "normal_lobe_count": normal_count,
        "router_lobe_count": router_count,
        "total_engrams": total_engrams,
        "global_disk_mb": round(global_bytes / (1024**2), 2),
        "router_disk_mb": round(router_bytes / (1024**2), 2),
        "total_disk_mb": round(total_bytes / (1024**2), 2),
    }


def export_memory_bundle(
    state_root: Path,
    *,
    engine: Any = None,
    scheduler: Optional[MemoryRequestScheduler] = None,
    scope: str = "global",
    include_settings: bool = True,
) -> Dict[str, Any]:
    """
    Export global (or all non-router) memory categories, descriptions, and
    timestamped engrams plus optional router/MCP settings into a portable JSON dict.
    """
    root = Path(state_root)
    lobes_dir = root / "lobes"
    manifest_path = root / "lobes_manifest.json"
    allowed_types = {"global"} if scope == "global" else {"global", "normal"}

    raw_lobes: List[Dict[str, Any]] = []
    if engine is not None:
        for info in engine.lobes.values():
            raw_lobes.append(dataclasses.asdict(info))
    elif manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_lobes = list(data.get("lobes", []))

    exported_lobes: List[Dict[str, Any]] = []
    total_engrams = 0
    for item in raw_lobes:
        lid = str(item.get("lobe_id") or "")
        ltype = str(item.get("lobe_type") or "normal")
        if not lid or ltype not in allowed_types:
            continue
        engrams: List[Dict[str, Any]] = []
        if engine is not None and lid in engine.lobes and hasattr(engine, "list_lobe_engrams"):
            rows = engine.list_lobe_engrams(lid, limit=10000)
            rows.reverse()  # chronological order
            for r in rows:
                engrams.append(
                    {
                        "engram_id": int(r["engram_id"]),
                        "created_at": float(r.get("created_at", 0.0)),
                        "updated_at": float(r.get("updated_at", r.get("created_at", 0.0))),
                        "raw_text": str(r.get("raw_text") or ""),
                        "verify_status": normalize_verify_status(r.get("verify_status")),
                    }
                )
        else:
            db_path = lobes_dir / lid / "raw_vault.sqlite3"
            if not db_path.is_file():
                db_path = lobes_dir / lid / "engrams.sqlite3"
            if db_path.is_file():
                with sqlite3.connect(str(db_path)) as conn:
                    cols = {str(c[1]) for c in conn.execute("PRAGMA table_info(engrams);").fetchall()}
                    u_expr = "COALESCE(updated_at, created_at)" if "updated_at" in cols else "created_at"
                    v_expr = "verify_status" if "verify_status" in cols else "NULL"
                    for eid, cts, uts, txt, vst in conn.execute(
                        f"SELECT engram_id, created_at, {u_expr}, raw_text, {v_expr} FROM engrams ORDER BY engram_id ASC;"
                    ).fetchall():
                        engrams.append(
                            {
                                "engram_id": int(eid),
                                "created_at": float(cts),
                                "updated_at": float(uts),
                                "raw_text": str(txt),
                                "verify_status": normalize_verify_status(vst),
                            }
                        )
        total_engrams += len(engrams)
        exported_lobes.append(
            {
                "lobe_id": lid,
                "name": str(item.get("name") or lid),
                "lobe_type": ltype,
                "description": str(item.get("description") or ""),
                "project_name": normalize_project_name(item.get("project_name") or ""),
                "index_mode": str(item.get("index_mode") or "hidden_ms"),
                "compile_policy": str(item.get("compile_policy") or "uncapped"),
                "kv_bits": int(item.get("kv_bits", 3) or 3),
                "slot_budget": int(item.get("slot_budget", 57344) or 57344),
                "created_at": float(item.get("created_at", time.time())),
                "updated_at": float(item.get("updated_at", item.get("created_at", time.time()))),
                "engrams": engrams,
            }
        )

    bundle: Dict[str, Any] = {
        "format": "neuroqwen_memory_bundle",
        "format_version": 1,
        "exported_at": time.time(),
        "exported_time_str": _iso_ts(time.time()),
        "scope": scope,
        "storage_root": str(root),
        "source_model_id": getattr(engine, "current_model_id", "") if engine is not None else "",
        "source_model_path": getattr(engine, "current_model_path", "") if engine is not None else "",
        "lobe_count": len(exported_lobes),
        "engram_count": total_engrams,
        "lobes": exported_lobes,
    }
    if include_settings and scheduler is not None:
        bundle["settings"] = scheduler.get_settings()
    return bundle


def import_memory_bundle(
    engine: Any,
    bundle: Dict[str, Any],
    *,
    router: Optional[CoreRouterManager] = None,
    scheduler: Optional[MemoryRequestScheduler] = None,
    mode: str = "merge",
    import_settings: bool = True,
) -> Dict[str, Any]:
    """
    Import a previously exported JSON memory bundle into the active engine,
    preserving category descriptions and original timestamps, and re-syncing
    the 3-bit KV Core Router Memory.
    """
    if engine is None:
        raise ValueError("尚未加载底座模型，无法导入记忆数据并编译索引。")
    if not isinstance(bundle, dict) or not isinstance(bundle.get("lobes"), list):
        raise ValueError("无效的记忆备份文件：缺少 `lobes` 列表。")

    eff_mode = "replace" if str(mode).strip().lower() == "replace" else "merge"
    settings_applied = False
    if import_settings and scheduler is not None and isinstance(bundle.get("settings"), dict):
        s = bundle["settings"]
        scheduler.update_settings(
            max_concurrency=s.get("max_concurrency"),
            idle_unload_seconds=s.get("idle_unload_seconds"),
            default_router_model_id=s.get("default_router_model_id"),
            default_router_model_path=s.get("default_router_model_path"),
            auto_switch_router_model=s.get("auto_switch_router_model"),
            router_storage_note=s.get("router_storage_note"),
            memory_verification_enabled=s.get("memory_verification_enabled"),
            router_mode=s.get("router_mode"),
            router_scan_thinking_level=s.get("router_scan_thinking_level"),
            router_scan_batch_size=s.get("router_scan_batch_size"),
            router_default_index_mode=s.get("router_default_index_mode"),
            router_default_slot_budget=s.get("router_default_slot_budget"),
            router_default_compile_policy=s.get("router_default_compile_policy"),
            router_default_kv_bits=s.get("router_default_kv_bits"),
            router_capsule_gdn_mode=s.get("router_capsule_gdn_mode"),
        )
        settings_applied = True

    created_lobes = 0
    updated_lobes = 0
    imported_engrams = 0
    skipped_duplicates = 0

    for item in bundle["lobes"]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        ltype = str(item.get("lobe_type") or "global").strip().lower()
        if ltype not in ("global", "normal"):
            ltype = "global"
        desc = str(item.get("description") or "").strip()
        imode = str(item.get("index_mode") or "hidden_ms").strip()
        if imode not in ("hidden_ms", "hybrid_h_k2", "key_2bit", "kv_budget"):
            imode = "hidden_ms"

        # Match existing compatible lobe by name (case-insensitive)
        target_lid: Optional[str] = None
        for lid, info in engine.lobes.items():
            if (
                info.name.strip().lower() == name.lower()
                and getattr(info, "lobe_type", "normal") != "router"
                and engine._is_lobe_compatible_with_path(info, engine.current_model_path)
            ):
                target_lid = lid
                break

        if target_lid is None:
            res = engine.create_lobe(
                name=name,
                activate_query=False,
                set_as_write=False,
                model_id=engine.current_model_id,
                model_path=engine.current_model_path,
                model_name=engine.current_model_name,
                index_mode=imode,
                compile_policy=item.get("compile_policy") or "uncapped",
                kv_bits=int(item.get("kv_bits", 3) or 3),
                slot_budget=item.get("slot_budget"),
                lobe_type=ltype,
                description=desc,
            )
            target_lid = res["lobe"]["lobe_id"]
            created_lobes += 1
        else:
            engine.update_lobe_settings(
                target_lid,
                lobe_type=ltype,
                description=desc if desc else None,
            )
            updated_lobes += 1
            if eff_mode == "replace":
                for old_eid in list(engine.doc_timestamps.get(target_lid, {}).keys()):
                    engine.delete_memory(old_eid, lobe_id=target_lid)

        proj = normalize_project_name(item.get("project_name") or "")
        if proj and not lobe_project_name(engine.lobes[target_lid]):
            owner = find_project_lobe_id(engine, proj)
            if owner is None:
                CoreRouterManager._bind_project(engine, target_lid, proj)

        existing_texts: Set[str] = set()
        if eff_mode == "merge" and hasattr(engine, "list_lobe_engrams"):
            for r in engine.list_lobe_engrams(target_lid, limit=10000):
                existing_texts.add(re.sub(r"\s+", "", str(r.get("raw_text") or "")).lower())

        for eng_item in item.get("engrams") or []:
            if not isinstance(eng_item, dict):
                continue
            raw_txt = str(eng_item.get("raw_text") or "").strip()
            if not raw_txt:
                continue
            norm = re.sub(r"\s+", "", raw_txt).lower()
            if eff_mode == "merge" and norm in existing_texts:
                skipped_duplicates += 1
                continue
            cts = float(eng_item.get("created_at") or time.time())
            imp_kwargs: Dict[str, Any] = {}
            v_st = normalize_verify_status(eng_item.get("verify_status"))
            if v_st:
                imp_kwargs["verify_status"] = v_st
            engine.implant_memory(
                raw_txt,
                lobe_id=target_lid,
                created_at=cts,
                inject_into_working_pool=False,
                record_as_recent=False,
                **imp_kwargs,
            )
            existing_texts.add(norm)
            imported_engrams += 1

    if router is not None:
        router.sync_router_catalog(engine, force=True)

    return {
        "ok": True,
        "mode": eff_mode,
        "created_lobes": created_lobes,
        "updated_lobes": updated_lobes,
        "imported_engrams": imported_engrams,
        "skipped_duplicates": skipped_duplicates,
        "settings_applied": settings_applied,
    }
