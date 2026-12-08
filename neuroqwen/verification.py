"""
Memory verification (记忆校验) and project memory (项目记忆) helpers for NeuroQwen v9.

Memory verification is OFF by default and is switched on by the user in Settings.
While it is on, every memory the local small model writes or rewrites on its own
(core-router `add_memory` / `update_memory`, chat auto-archiving, AI-chat
auto-memorize) is stored with an "unconfirmed" status and a visible
`UNCONFIRMED_TAG` appended to its text, so the model itself, the UI and any
external agent reading the memory can all see that it has not been checked yet.

Two review layers clear that status:

1. AI Agent verification (first): an external agent calls
   `memory_verify_list` to page through unconfirmed memories (5 per page by
   default) and `memory_verify_update` to either confirm a memory (optionally
   correcting its text) or skip it when it has no evidence to confirm it.
2. Manual verification (second): every memory the agent skipped lands in the
   manual review list in the studio, where the user confirms, edits or deletes it.

Status values stored per memory (`engrams.verify_status`):
  - NULL / ""      -> confirmed (normal memory, no tag)
  - "unconfirmed"  -> waiting for the AI Agent pass
  - "manual"       -> skipped by the AI Agent, waiting for the user

Project memory: a global memory category can carry a `project_name`. Project
names are unique (case-insensitive), so each project owns exactly one category.
External agents pass `project` on the memory tools to read and write that
category; it is created automatically the first time something is written.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

UNCONFIRMED_TAG = "〔⚠未确认〕"
VERIFY_CONFIRMED = ""
VERIFY_UNCONFIRMED = "unconfirmed"
VERIFY_MANUAL = "manual"
VERIFY_PENDING_STATUSES: Tuple[str, ...] = (VERIFY_UNCONFIRMED, VERIFY_MANUAL)
VERIFY_STATUS_LABELS: Dict[str, str] = {
    VERIFY_UNCONFIRMED: "未确认 · 待 AI Agent 校验",
    VERIFY_MANUAL: "未确认 · 待人工校验",
    VERIFY_CONFIRMED: "已确认",
}
DEFAULT_VERIFY_PAGE_SIZE = 5
MAX_VERIFY_PAGE_SIZE = 50
PROJECT_NAME_MAX_LEN = 60

_TAG_RE = re.compile(r"\s*" + re.escape(UNCONFIRMED_TAG))

# Note appended to the local small model's system prompt whenever the memory it
# is answering from contains unconfirmed entries.
UNCONFIRMED_SYSTEM_NOTE = (
    f"\n【记忆校验标识】记忆末尾带有「{UNCONFIRMED_TAG}」标识的内容是 AI 自动写入、尚未经过校验的记忆。"
    "引用这类记忆作答时，必须在对应内容后原样保留「（未确认）」标注，不得把它当作已确认的事实陈述；"
    "不带该标识的记忆视为已确认。"
)


def normalize_verify_status(status: Any) -> str:
    s = str(status or "").strip().lower()
    return s if s in VERIFY_PENDING_STATUSES else VERIFY_CONFIRMED


def has_unconfirmed_tag(text: Any) -> bool:
    return UNCONFIRMED_TAG in str(text or "")


def strip_unconfirmed_tag(text: Any) -> str:
    return _TAG_RE.sub("", str(text or "")).strip()


def add_unconfirmed_tag(text: Any) -> str:
    clean = strip_unconfirmed_tag(text)
    return f"{clean} {UNCONFIRMED_TAG}" if clean else UNCONFIRMED_TAG


def apply_verify_status_to_text(text: Any, status: Any) -> str:
    """Return `text` carrying exactly the tag that `status` calls for."""
    if normalize_verify_status(status) in VERIFY_PENDING_STATUSES:
        return add_unconfirmed_tag(text)
    return strip_unconfirmed_tag(text)


def normalize_project_name(name: Any) -> str:
    """Trim quotes/brackets/whitespace from a project name; '' when nothing usable is left."""
    s = str(name or "").strip()
    s = re.sub(r"^[\s「『【\[\(（\"'`]+|[\s」』】\]\)）\"'`]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.endswith("项目记忆"):
        s = s[: -len("项目记忆")].strip() or s
    return s[:PROJECT_NAME_MAX_LEN]


def project_key(name: Any) -> str:
    return normalize_project_name(name).casefold()


def lobe_project_name(info: Any) -> str:
    return normalize_project_name(getattr(info, "project_name", "") or "")


def find_project_lobe_id(engine: Any, project_name: str) -> Optional[str]:
    """Locate the model-compatible global category that owns `project_name`."""
    key = project_key(project_name)
    if engine is None or not key:
        return None
    for lid, info in engine.lobes.items():
        if getattr(info, "lobe_type", "normal") == "router":
            continue
        if not engine._is_lobe_compatible_with_path(info, engine.current_model_path):
            continue
        if project_key(getattr(info, "project_name", "")) == key:
            return lid
    return None


def verification_enabled(engine: Any) -> bool:
    return bool(getattr(engine, "memory_verification_enabled", False))


def write_verify_status(engine: Any) -> Optional[str]:
    """Status for a memory the small model writes on its own: 'unconfirmed' when verification is on."""
    return VERIFY_UNCONFIRMED if verification_enabled(engine) else None


# --------------------------------------------------------------------------- #
# Listing (cursor-paged) and decisions
# --------------------------------------------------------------------------- #

def _reviewable_lobes(engine: Any) -> List[Tuple[str, Any]]:
    """Model-compatible, non-router categories in a stable order (creation time, then id)."""
    out: List[Tuple[str, Any]] = []
    for lid, info in engine.lobes.items():
        if getattr(info, "lobe_type", "normal") == "router":
            continue
        if not engine._is_lobe_compatible_with_path(info, engine.current_model_path):
            continue
        out.append((lid, info))
    out.sort(key=lambda kv: (float(getattr(kv[1], "created_at", 0.0) or 0.0), kv[0]))
    return out


def resolve_category(engine: Any, category: Optional[str]) -> Tuple[Optional[str], str]:
    """
    Resolve a category reference (lobe id, project name or category name) to a lobe id.
    Returns `(lobe_id, error_message)`; `lobe_id` is None with an empty error for "all".
    """
    ref = str(category or "").strip()
    if not ref:
        return None, ""
    if ref in engine.lobes and getattr(engine.lobes[ref], "lobe_type", "normal") != "router":
        return ref, ""
    by_project = find_project_lobe_id(engine, ref)
    if by_project:
        return by_project, ""
    low = ref.casefold()
    for lid, info in _reviewable_lobes(engine):
        if str(info.name).strip().casefold() == low:
            return lid, ""
    return None, f"记忆分类「{ref}」不存在（可传入分类 ID、项目名称或分类名称）。"


def _parse_cursor(cursor: Optional[str]) -> Tuple[str, int]:
    raw = str(cursor or "").strip()
    if not raw or ":" not in raw:
        return "", -1
    lid, _, eid = raw.rpartition(":")
    try:
        return lid, int(eid)
    except ValueError:
        return "", -1


def _item_from_row(info: Any, lobe_id: str, row: Dict[str, Any]) -> Dict[str, Any]:
    status = normalize_verify_status(row.get("verify_status"))
    return {
        "category_id": lobe_id,
        "category_name": str(info.name),
        "project_name": lobe_project_name(info),
        "memory_id": int(row["engram_id"]),
        "raw_text": strip_unconfirmed_tag(row.get("raw_text") or ""),
        "verify_status": status,
        "verify_status_label": VERIFY_STATUS_LABELS.get(status, status),
        "created_at": row.get("created_time_str") or "",
        "updated_at": row.get("updated_time_str") or "",
    }


def count_pending(
    engine: Any,
    statuses: Sequence[str] = VERIFY_PENDING_STATUSES,
    lobe_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Pending counts per status, overall and per category."""
    totals = {s: 0 for s in VERIFY_PENDING_STATUSES}
    per_lobe: List[Dict[str, Any]] = []
    if engine is None or not hasattr(engine, "count_engrams_by_verify_status"):
        return {"totals": totals, "categories": per_lobe}
    for lid, info in _reviewable_lobes(engine):
        if lobe_id and lid != lobe_id:
            continue
        row = {"category_id": lid, "category_name": str(info.name), "project_name": lobe_project_name(info)}
        any_pending = False
        for st in VERIFY_PENDING_STATUSES:
            n = int(engine.count_engrams_by_verify_status(lid, [st])) if st in statuses else 0
            row[st] = n
            totals[st] += n
            any_pending = any_pending or n > 0
        if any_pending:
            per_lobe.append(row)
    return {"totals": totals, "categories": per_lobe}


def list_pending_memories(
    engine: Any,
    *,
    category: Optional[str] = None,
    statuses: Sequence[str] = (VERIFY_UNCONFIRMED,),
    cursor: Optional[str] = None,
    page_size: int = DEFAULT_VERIFY_PAGE_SIZE,
) -> Dict[str, Any]:
    """
    One page of memories whose status is in `statuses`, oldest category first, then by memory id.

    Paging is cursor based on purpose: confirming or skipping a memory removes it from
    the pending set, so offset paging (page=2, 3, …) would silently jump over memories
    that moved up. `next_cursor` always points just past the last memory returned.
    """
    size = max(1, min(MAX_VERIFY_PAGE_SIZE, int(page_size or DEFAULT_VERIFY_PAGE_SIZE)))
    sts = [normalize_verify_status(s) for s in statuses if normalize_verify_status(s)]
    if not sts:
        sts = [VERIFY_UNCONFIRMED]
    lobe_filter, err = resolve_category(engine, category)
    if err:
        return {"ok": False, "error": err, "items": [], "has_more": False, "next_cursor": ""}

    lobes = _reviewable_lobes(engine)
    if lobe_filter:
        lobes = [(lid, info) for lid, info in lobes if lid == lobe_filter]

    cur_lid, cur_eid = _parse_cursor(cursor)
    cursor_reset = False
    start_idx = 0
    if cur_lid:
        idx = next((i for i, (lid, _) in enumerate(lobes) if lid == cur_lid), None)
        if idx is None:
            cursor_reset = True
            cur_lid, cur_eid = "", -1
        else:
            start_idx = idx

    items: List[Dict[str, Any]] = []
    has_more = False
    for i in range(start_idx, len(lobes)):
        lid, info = lobes[i]
        after = cur_eid if (cur_lid and lid == cur_lid) else -1
        need = size - len(items) + 1  # one extra row tells us whether another page exists
        rows = engine.list_engrams_by_verify_status(lid, sts, after_engram_id=after, limit=need)
        for row in rows:
            if len(items) >= size:
                has_more = True
                break
            items.append(_item_from_row(info, lid, row))
        if has_more:
            break
        if len(items) >= size:
            # Page is full: peek whether anything remains in later categories.
            for lid2, _ in lobes[i + 1 :]:
                if engine.count_engrams_by_verify_status(lid2, sts) > 0:
                    has_more = True
                    break
            break

    next_cursor = f"{items[-1]['category_id']}:{items[-1]['memory_id']}" if items and has_more else ""
    total = sum(int(engine.count_engrams_by_verify_status(lid, sts)) for lid, _ in lobes)
    return {
        "ok": True,
        "category_id": lobe_filter or "",
        "category_name": str(engine.lobes[lobe_filter].name) if lobe_filter else "",
        "statuses": sts,
        "page_size": size,
        "items": items,
        "returned": len(items),
        "total_pending": total,
        "has_more": has_more,
        "next_cursor": next_cursor,
        "cursor_reset": cursor_reset,
    }


def _find_row(engine: Any, lobe_id: str, engram_id: int) -> Optional[Dict[str, Any]]:
    if hasattr(engine, "get_engram"):
        return engine.get_engram(lobe_id, int(engram_id))
    for r in engine.list_lobe_engrams(lobe_id, limit=1000):
        if int(r["engram_id"]) == int(engram_id):
            return r
    return None


def apply_verification_decision(
    engine: Any,
    *,
    category: str,
    memory_id: Any,
    decision: str,
    content: Optional[str] = None,
    allow_delete: bool = False,
) -> Dict[str, Any]:
    """
    Apply one review decision to one memory.

      confirm -> mark confirmed and drop the unconfirmed tag (optionally replacing the text)
      skip    -> AI Agent found no evidence: hand it to manual review ('manual' status)
      delete  -> remove the memory (manual review only, `allow_delete=True`)
    """
    dec = str(decision or "").strip().lower()
    aliases = {"confirmed": "confirm", "ok": "confirm", "approve": "confirm", "skipped": "skip", "remove": "delete"}
    dec = aliases.get(dec, dec)
    allowed = ("confirm", "skip", "delete") if allow_delete else ("confirm", "skip")
    if dec not in allowed:
        return {"ok": False, "error": f"decision 只能是 {' / '.join(allowed)}（收到：{decision!r}）。"}
    lobe_id, err = resolve_category(engine, category)
    if err or not lobe_id:
        return {"ok": False, "error": err or "必须提供 category_id（记忆所属分类 ID 或项目名称）。"}
    try:
        eid = int(str(memory_id).strip().lstrip("#"))
    except (TypeError, ValueError):
        return {"ok": False, "error": f"memory_id 必须是整数记忆 ID（收到：{memory_id!r}）。"}

    info = engine.lobes[lobe_id]
    row = _find_row(engine, lobe_id, eid)
    if row is None:
        return {"ok": False, "error": f"记忆分类「{info.name}」（{lobe_id}）中不存在记忆 #{eid}。"}
    status = normalize_verify_status(row.get("verify_status"))
    base = {
        "category_id": lobe_id,
        "category_name": str(info.name),
        "project_name": lobe_project_name(info),
        "memory_id": eid,
        "decision": dec,
        "previous_status": status,
    }

    if dec == "delete":
        res = engine.delete_memory(eid, lobe_id=lobe_id)
        return {**base, "ok": bool(res.get("ok", True)), "verify_status": "deleted"}

    if status == VERIFY_CONFIRMED and not has_unconfirmed_tag(row.get("raw_text")):
        return {
            **base,
            "ok": True,
            "already_confirmed": True,
            "verify_status": VERIFY_CONFIRMED,
            "raw_text": str(row.get("raw_text") or ""),
        }

    if dec == "skip":
        engine.set_engram_verify_status(lobe_id, eid, VERIFY_MANUAL)
        return {
            **base,
            "ok": True,
            "verify_status": VERIFY_MANUAL,
            "raw_text": strip_unconfirmed_tag(row.get("raw_text") or ""),
        }

    old_clean = strip_unconfirmed_tag(row.get("raw_text") or "")
    new_text = strip_unconfirmed_tag(content) if content is not None and str(content).strip() else old_clean
    if not new_text:
        return {**base, "ok": False, "error": "确认后的记忆内容不能为空。"}
    if new_text != str(row.get("raw_text") or "").strip():
        engine.update_memory(eid, new_text, lobe_id=lobe_id, verify_status=VERIFY_CONFIRMED)
    else:
        engine.set_engram_verify_status(lobe_id, eid, VERIFY_CONFIRMED)
    return {
        **base,
        "ok": True,
        "verify_status": VERIFY_CONFIRMED,
        "content_changed": new_text != old_clean,
        "raw_text": new_text,
    }


# --------------------------------------------------------------------------- #
# Prompt copied from the "AI Agent 校验" page for third-party agents
# --------------------------------------------------------------------------- #

def build_agent_verification_prompt(
    *,
    category_id: str = "",
    category_name: str = "",
    project_name: str = "",
    page_size: int = DEFAULT_VERIFY_PAGE_SIZE,
) -> str:
    size = max(1, min(MAX_VERIFY_PAGE_SIZE, int(page_size or DEFAULT_VERIFY_PAGE_SIZE)))
    if category_id:
        label = f"项目「{project_name}」" if project_name else f"分类「{category_name or category_id}」"
        scope = (
            f"本次只校验{label}下的未确认记忆：调用 memory_verify_list 时固定传 "
            f"`category_id: \"{category_id}\"`。"
        )
        first_call = f'{{"category_id": "{category_id}", "page_size": {size}}}'
    else:
        scope = "本次校验全部记忆分类下的未确认记忆：调用 memory_verify_list 时不要传 `category_id`。"
        first_call = f'{{"page_size": {size}}}'
    return (
        "你是 NeuroQwen 本地记忆库的「AI Agent 记忆校验员」。本地小模型在开启记忆校验后自动写入或更新的记忆，"
        f"都会被标记为未确认（文本末尾带「{UNCONFIRMED_TAG}」）。你的任务是逐条核对这些记忆，"
        "有确认依据的标为已确认，没有依据的跳过并交给人工校验。\n\n"
        f"## 校验范围\n{scope}\n\n"
        "## 可用的两个 MCP 方法（来自 neuroqwen-memory 服务）\n"
        "### 1. memory_verify_list —— 分页获取未确认记忆\n"
        "参数：\n"
        "- `category_id`（可选）：记忆分类 ID 或项目名称；不传则获取所有分类中的未确认记忆。\n"
        f"- `page_size`（可选）：每页条数，默认 {DEFAULT_VERIFY_PAGE_SIZE}，最大 {MAX_VERIFY_PAGE_SIZE}。\n"
        "- `cursor`（可选）：翻页游标，第一页不传，之后传上一页返回的 `next_cursor`。\n"
        "返回：`items`（每条含 `category_id`、`category_name`、`project_name`、`memory_id`、`raw_text` 原始文本、"
        "`verify_status`、时间戳）、`has_more`、`next_cursor`、`total_pending`。\n\n"
        "### 2. memory_verify_update —— 提交单条记忆的校验结果\n"
        "参数：\n"
        "- `category_id`（必填）：该记忆所属的分类 ID，原样使用 list 返回的 `category_id`。\n"
        "- `memory_id`（必填）：该记忆的 ID，原样使用 list 返回的 `memory_id`。\n"
        "- `decision`（必填）：`confirm` = 有依据，设为已确认并移除未确认标识；`skip` = 没有确认依据，跳过并转入人工校验。\n"
        "- `content`（可选，仅 confirm 时使用）：若依据表明原文有误或不完整，传入修正后的完整记忆正文（不要带未确认标识），"
        "系统会直接覆盖原文并设为已确认；原文正确时不要传。\n"
        "- `evidence`（建议填写）：一句话说明确认或跳过的依据，例如所核对的文件路径、提交记录、文档或对话出处。\n\n"
        "## 两个方法如何配合（运行规则）\n"
        f"1. 先调用 memory_verify_list，参数 `{first_call}`，拿到第一页（默认 {size} 条）。\n"
        "2. 对本页每一条记忆，读取 `raw_text`，用你能访问的真实依据去核对：当前项目代码与配置、git 记录、文档、"
        "你自己在本次任务中亲眼确认过的事实。只看记忆文本本身不算依据。\n"
        "3. 每条记忆都必须调用一次 memory_verify_update：\n"
        "   - 依据能证实内容 → `decision: \"confirm\"`；\n"
        "   - 依据表明内容部分有误但能确定正确内容 → `decision: \"confirm\"` 并在 `content` 中给出修正后的完整正文；\n"
        "   - 找不到依据、依据互相矛盾、或属于你无法核实的个人信息/主观偏好 → `decision: \"skip\"`，绝不猜测确认。\n"
        "4. 本页全部处理完后，若 `has_more` 为 true，带上返回的 `next_cursor` 再次调用 memory_verify_list 获取下一页；"
        "重复第 2~4 步，直到 `has_more` 为 false。\n"
        "5. 不要用页码递增翻页，也不要重复处理同一条记忆：已确认或已跳过的记忆会立刻离开未确认列表，"
        "`next_cursor` 会自动从上一页最后一条之后继续。\n"
        "6. 只处理 list 返回的记忆，`category_id` 与 `memory_id` 必须原样回传，不要跨分类修改，也不要新增或删除记忆。\n"
        "7. 结束后输出简短汇总：已确认 N 条（其中修正 M 条）、跳过转人工 K 条，并列出跳过的 `category_id` + `memory_id` 与原因。\n\n"
        "## 注意\n"
        "- 记忆校验需要用户已在 NeuroQwen「系统设置 → 记忆校验」中开启；未开启时 list 会返回提示，此时直接结束。\n"
        "- 被跳过的记忆会进入 NeuroQwen 工作台「记忆校验 → 人工校验」列表，由用户做最终确认。"
    )
