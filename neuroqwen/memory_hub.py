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

from .payloads import atomic_write_json

ROUTER_LOBE_NAME = "核心路由记忆 (3-bit KV)"
ROUTER_LOBE_DESC = (
    "全局核心路由记忆（3-bit 全量 K/V 突触场），自动同步并常驻所有全局记忆分类的"
    "分类ID、标题与简介描述，用于自动识别问题归属、按需加载多记忆区块以及执行精准增删改查。"
)
DEFAULT_MAX_CONCURRENCY = 1
DEFAULT_IDLE_UNLOAD_SECONDS = 600
MAX_CALL_LOG_ENTRIES = 200


def _iso_ts(ts: float) -> str:
    try:
        return datetime.datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return ""


def _fit_description_200(name: str, raw_desc: str, fallback_content: str = "") -> str:
    """Normalize a category description toward ~200 chars (concise, non-empty, <= 260 chars)."""
    clean = re.sub(r"\s+", " ", (raw_desc or "").strip())
    if not clean:
        snippet = re.sub(r"\s+", " ", (fallback_content or "").strip())[:160]
        if snippet:
            clean = f"【{name}】全局独立项目记忆库，用于持久化存储与检索「{name}」相关的架构设计、实现细节、经验与变更记录。核心内容摘要：{snippet}"
        else:
            clean = f"【{name}】全局独立项目记忆库，用于按独立分块长期存储「{name}」项目的架构方案、代码实现、接口规范与历史演进记录，供核心路由自动检索与更新。"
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


def _tokenize_terms(text: str) -> Set[str]:
    """Extract lowercase alphanumeric words and 2-char CJK bigrams for lexical fallback matching."""
    low = (text or "").lower()
    terms: Set[str] = set(re.findall(r"[a-z0-9_./-]{2,}", low))
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", low)
    for run in cjk_runs:
        terms.add(run)
        for i in range(len(run) - 1):
            terms.add(run[i : i + 2])
    return terms


def _guess_category_name_from_text(text: str) -> str:
    """Best-effort extraction of a project/category name mentioned in a natural-language prompt."""
    t = (text or "").strip()
    patterns = [
        r"「([^「」]{1,40})」",
        r"【([^【】]{1,40})】",
        r"《([^《》]{1,40})》",
        r"['\"]([^'\"]{1,40})['\"]",
        r"(?:创建|新建|建立|添加|增加)(?:一个)?(?:新的)?(?:全局)?(?:记忆)?(?:分类|区块|项目|库)(?:叫|名为|为|：|:)?\s*([^\s，,。；;：:]{1,32})",
        r"(?:查询|查找|搜索|删除|修改|更新|写入|记录|存入|关于|在)\s*([A-Za-z0-9_\-\u4e00-\u9fff]{2,28}?)(?:项目|分类|区块|模块|库|的记忆|中的|里的|里|中)",
    ]
    for pat in patterns:
        m = re.search(pat, t)
        if m:
            cand = m.group(1).strip(" ：:，,。.;；")
            if cand and cand not in ("新", "一个", "某", "某个", "指定", "全局", "记忆"):
                return cand
    return ""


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
    if re.search(r"(?:什么|怎么|如何|为什么|为何|哪里|哪个|哪些|多少|几|谁|是否|有没有|是不是|能不能|可以吗|吗$|呢$)", t):
        return True
    low = t.lower()
    if low.startswith(("what ", "how ", "why ", "where ", "who ", "when ", "which ", "is ", "are ", "does ", "do ", "can ", "find ", "search ", "query ", "list ", "show ")):
        return True
    return False


def _looks_like_declarative_fact(text: str) -> bool:
    """
    Detect natural-language factual / personal / project statements that carry
    storable information even without explicit '记住/写入' commands
    (e.g., '有人欠了我们家 9 万块钱', '订单服务今天切到了 Redis 集群').
    """
    t = (text or "").strip()
    if len(t) < 4 or _is_interrogative(t):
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
    if re.search(r"(?:我|我们|我家|我们家|爸|妈|朋友|同事|客户|老板|团队|项目|系统|服务|接口|数据库|服务器)", t) and len(t) >= 8:
        return True
    return False


def _infer_semantic_category_name(text: str) -> str:
    """Infer a sensible global category name when a declarative fact does not name an existing project."""
    explicit = _guess_category_name_from_text(text)
    if explicit:
        return explicit
    t = (text or "").strip()
    if re.search(r"(?:欠|借|还钱|还款|钱|账|款|万|元|块钱|存款|工资|理财|房贷|车贷|报销|发票|转账)", t):
        return "家庭财务与借贷记录" if re.search(r"(?:家|我们家|爸|妈|家里|亲戚)", t) else "个人财务与账目记录"
    if re.search(r"(?:会议|出差|日程|航班|高铁|预约|体检|提醒|下周|明天|后天|生日|纪念日)", t):
        return "个人日程与重要备忘"
    if re.search(r"(?:服务器|ip|端口|域名|数据库|redis|mysql|postgres|docker|k8s|部署|接口|api|代码|仓库|架构|bug)", t, re.IGNORECASE):
        return "技术架构与开发笔记"
    if re.search(r"(?:联系人|电话|手机|微信|邮箱|地址|住址|客户|同事|朋友)", t):
        return "人际关系与联络信息"
    return "个人与生活综合备忘"


def _infer_action_heuristic(text: str, forced_action: Optional[str] = None) -> str:
    if forced_action in ("query", "create_lobe", "add_memory", "update_memory", "delete_memory"):
        return forced_action
    t = (text or "").strip()
    low = t.lower()
    if re.search(r"(?:创建|新建|建立)(?:一个)?(?:新的)?(?:全局)?(?:记忆)?(?:分类|区块|项目库|数据库)", t):
        return "create_lobe"
    if re.search(r"(?:删除|移除|清除|删掉|忘掉|切除).{0,20}(?:记忆|记录|条|块|#\d+)", t) or low.startswith(("delete ", "remove ")):
        return "delete_memory"
    if re.search(r"(?:修改|更新|更正|改写|替换|编辑).{0,20}(?:记忆|记录|条|块|#\d+|为|成)", t) or low.startswith(("update ", "edit ")):
        return "update_memory"
    if re.search(r"(?:记住|记一下|记下来|记录|新增|添加|写入|存入|保存|录入|帮我记)", t) or low.startswith(("add ", "save ", "remember ")):
        return "add_memory"
    if _looks_like_declarative_fact(t):
        return "add_memory"
    return "query"


def _match_catalog_lobes(text: str, catalog: Sequence[Dict[str, Any]]) -> List[str]:
    """Match mentioned global lobes by exact ID, exact name substring, or strong lexical overlap."""
    if not catalog:
        return []
    low = (text or "").lower()
    exact_hits: List[str] = []
    for item in catalog:
        lid = str(item["lobe_id"])
        name = str(item["name"]).strip()
        if lid.lower() in low or (name and name.lower() in low):
            exact_hits.append(lid)
    if exact_hits:
        return list(dict.fromkeys(exact_hits))

    q_terms = _tokenize_terms(text)
    if not q_terms:
        return []
    scored: List[Tuple[float, str]] = []
    for item in catalog:
        name_terms = _tokenize_terms(str(item["name"]))
        desc_terms = _tokenize_terms(str(item.get("description", "")))
        n_hit = len(q_terms & name_terms)
        d_hit = len(q_terms & desc_terms)
        score = n_hit * 3.0 + d_hit * 1.0
        if score >= 2.0:
            scored.append((score, str(item["lobe_id"])))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return []
    top_score = scored[0][0]
    return [lid for sc, lid in scored if sc >= max(2.0, top_score * 0.55)][:4]


@dataclasses.dataclass
class RouteDecision:
    action: str  # query | create_lobe | add_memory | update_memory | delete_memory
    target_lobe_ids: List[str] = dataclasses.field(default_factory=list)
    missing_category_name: str = ""
    new_lobe_name: str = ""
    new_lobe_description: str = ""
    memory_content: str = ""
    target_memory_query: str = ""
    target_engram_id: Optional[int] = None
    query_text: str = ""
    router_thinking: str = ""
    raw_router_output: str = ""
    source: str = "llm"  # llm | heuristic


class CoreRouterManager:
    """
    Manages the global 3-bit full-KV Core Router Memory and executes two-stage
    routed queries and exact-`lobe_id` CRUD operations over global project lobes.
    """

    def __init__(self) -> None:
        self._last_catalog_sig: Dict[str, str] = {}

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
            out.append(
                {
                    "lobe_id": lid,
                    "name": info.name,
                    "description": getattr(info, "description", "") or "",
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
                }
            )
        out.sort(key=lambda x: x["created_at"])
        return out

    def sync_router_catalog(self, engine: Any, force: bool = False) -> Dict[str, Any]:
        """
        Sync all global memory category titles, IDs, and descriptions into the
        3-bit full-KV Core Router Memory lobe and compile its 3-bit KV index.
        """
        router_lid = self.ensure_router_lobe(engine)
        catalog = self.get_global_catalog(engine)
        sig_payload = json.dumps(
            [
                (c["lobe_id"], c["name"], c["description"], c["num_engrams"], round(c["updated_at"], 1))
                for c in catalog
            ],
            ensure_ascii=False,
        )
        sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()
        if not force and self._last_catalog_sig.get(router_lid) == sig:
            return {
                "ok": True,
                "router_lobe_id": router_lid,
                "synced": False,
                "global_count": len(catalog),
            }

        # Clear old catalog entries inside the router lobe and rewrite fresh directory chunks.
        existing_ids = list(engine.doc_timestamps.get(router_lid, {}).keys())
        for eid in existing_ids:
            engine.delete_memory(eid, lobe_id=router_lid)

        for item in catalog:
            desc = item["description"] or f"全局独立记忆分类「{item['name']}」"
            entry_text = (
                f"[全局记忆分类目录] 分类ID={item['lobe_id']} | 分类名称={item['name']} | "
                f"索引模式={item['index_mode']} | 记忆条数={item['num_engrams']} | "
                f"更新时间={_iso_ts(item['updated_at'])}\n"
                f"简介描述：{desc}"
            )
            engine.implant_memory(
                entry_text,
                lobe_id=router_lid,
                inject_into_working_pool=False,
                record_as_recent=False,
            )

        if catalog and hasattr(engine, "distill_global_intuition_stream"):
            # Ensure the 3-bit full-KV index is compiled & ready on disk/RAM.
            meta = engine._get_lobe_intuition_meta(router_lid) or {}
            if not meta.get("exists") or meta.get("needs_rebuild") or int(meta.get("kv_bits", 0) or 0) != 3:
                for _ in engine.distill_global_intuition_stream(lobe_id=router_lid, force_rebuild=True):
                    pass

        self._last_catalog_sig[router_lid] = sig
        return {
            "ok": True,
            "router_lobe_id": router_lid,
            "synced": True,
            "global_count": len(catalog),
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
        }

    def _build_routing_prompt(
        self,
        user_text: str,
        catalog: Sequence[Dict[str, Any]],
        forced_action: Optional[str] = None,
    ) -> str:
        if catalog:
            lines = [
                f"- lobe_id={c['lobe_id']} | 名称={c['name']} | 记忆条数={c['num_engrams']} | 简介={c['description'] or '(无简介)'}"
                for c in catalog
            ]
            cat_block = "\n".join(lines)
        else:
            cat_block = "(当前还没有任何全局记忆分类)"

        action_hint = (
            f"注意：调用方已明确指定动作 action=\"{forced_action}\"，请严格保持该 action。"
            if forced_action
            else "请根据用户输入判断最准确的 action。"
        )
        return (
            "你是 NeuroQwen 核心记忆路由器。你的唯一任务是分析用户请求与下方「全局记忆分类目录」，"
            "只输出一个合法 JSON 对象（不要输出任何额外解释）。\n"
            f"{action_hint}\n\n"
            "【核心判定准则（极其重要）】\n"
            "- 如果用户说的是**事实陈述 / 信息告知 / 财务债务 / 生活备忘 / 项目变更记录**（无提问意图，例如：「有人欠了我们家 9 万块钱」「我们的支付网关改用 Redis 限流了」「我下周三要去北京出差」），即使没有出现「记住」「保存」等指令词，也必须判定为 `add_memory`！\n"
            "  * 先检查下方目录中是否已有语义匹配的分类（如家庭财务/债务/个人备忘/对应项目）；若有，将精确 `lobe_id` 填入 `target_lobe_ids`；\n"
            "  * 若目录中尚无合适分类，`target_lobe_ids` 置为 `[]`，并给出贴切的 `new_lobe_name` 与约 200 字的 `new_lobe_description`，系统会自动创建该全局分类并存入该记忆！\n"
            "- 只有当用户明确在**提问 / 查询 / 检索 / 总结已有信息**时，才判定为 `query`。\n\n"
            "【当前全局记忆分类目录】\n"
            f"{cat_block}\n\n"
            "【可选 action】\n"
            '1. "query": 查询一个或多个已有分类中的记忆。target_lobe_ids 填入匹配的精确 lobe_id（可多个）；如果用户提到的项目/分类不在目录中，target_lobe_ids 留空数组 [] 并在 missing_category_name 填该分类名。\n'
            '2. "create_lobe": 创建新的全局记忆分类。填写 new_lobe_name 和约200字的 new_lobe_description。\n'
            '3. "add_memory": 存储一条新的事实陈述或记忆。如果分类已存在，填 target_lobe_ids=[精确lobe_id] 与 memory_content；如果分类不存在，target_lobe_ids=[] 并填 new_lobe_name、约200字的 new_lobe_description 和 memory_content（系统会自动建新分类再写入）。\n'
            '4. "update_memory": 更新某个已有分类里的某条记忆。必须填精确 target_lobe_ids=[lobe_id]、target_engram_id(如明确提及ID否则null)、target_memory_query(用于定位旧记忆的关键词)、memory_content(更新后的完整内容)。\n'
            '5. "delete_memory": 删除某个已有分类里的某条记忆。必须填精确 target_lobe_ids=[lobe_id]、target_engram_id(如明确提及ID否则null)、target_memory_query(用于定位待删记忆的关键词)。\n\n'
            "【严格输出 JSON 格式】\n"
            "{\n"
            '  "action": "add_memory",\n'
            '  "target_lobe_ids": [],\n'
            '  "missing_category_name": "",\n'
            '  "new_lobe_name": "",\n'
            '  "new_lobe_description": "",\n'
            '  "memory_content": "",\n'
            '  "target_memory_query": "",\n'
            '  "target_engram_id": null,\n'
            '  "query_text": ""\n'
            "}\n\n"
            f"【用户请求】\n{user_text}"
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
    ) -> RouteDecision:
        """Normalize & strictly verify LLM or heuristic routing decisions against the live catalog."""
        heuristic_action = _infer_action_heuristic(user_text, forced_action=forced_action)
        valid_actions = ("query", "create_lobe", "add_memory", "update_memory", "delete_memory")
        is_fact = _looks_like_declarative_fact(user_text)

        if parsed is not None:
            act = str(parsed.get("action") or "").strip().lower()
            if forced_action in valid_actions:
                act = forced_action
            elif act not in valid_actions:
                act = heuristic_action
            # Guardrail: declarative non-question statements (e.g. '有人欠了我们家 9 万块钱')
            # must NOT fail as missing-category queries; promote to add_memory automatically!
            if forced_action is None and act == "query" and is_fact:
                act = "add_memory"

            lids = self._resolve_valid_lobe_ids(parsed.get("target_lobe_ids"), catalog)
            if not lids and act != "create_lobe":
                lids = _match_catalog_lobes(user_text, catalog)
            raw_eid = parsed.get("target_engram_id")
            eid: Optional[int] = None
            if raw_eid is not None and str(raw_eid).strip().lstrip("#").isdigit():
                eid = int(str(raw_eid).strip().lstrip("#"))
            if eid is None:
                m_id = re.search(r"#(\d+)\b|(?:id|编号|记忆)\s*[:=#]?\s*(\d+)\b", user_text, re.IGNORECASE)
                if m_id:
                    eid = int(m_id.group(1) or m_id.group(2))
            missing = str(parsed.get("missing_category_name") or "").strip()
            if not lids and not missing:
                missing = _guess_category_name_from_text(user_text)
            new_name = str(parsed.get("new_lobe_name") or "").strip() or missing
            if act == "add_memory" and not lids and not new_name:
                new_name = _infer_semantic_category_name(user_text)
            new_desc = str(parsed.get("new_lobe_description") or "").strip()
            mem_content = str(parsed.get("memory_content") or "").strip()
            if act in ("add_memory", "update_memory") and not mem_content:
                mem_content = user_text.strip()
            t_query = str(parsed.get("target_memory_query") or "").strip() or user_text.strip()
            q_text = str(parsed.get("query_text") or "").strip() or user_text.strip()
            return RouteDecision(
                action=act,
                target_lobe_ids=lids,
                missing_category_name=missing,
                new_lobe_name=new_name,
                new_lobe_description=new_desc,
                memory_content=mem_content,
                target_memory_query=t_query,
                target_engram_id=eid,
                query_text=q_text,
                router_thinking=router_thinking.strip(),
                raw_router_output=raw_out.strip(),
                source="llm",
            )

        lids = _match_catalog_lobes(user_text, catalog) if heuristic_action != "create_lobe" else []
        missing = "" if lids else _guess_category_name_from_text(user_text)
        new_name = missing or (_infer_semantic_category_name(user_text) if heuristic_action == "add_memory" else "")
        eid = None
        m_id = re.search(r"#(\d+)\b|(?:id|编号|记忆)\s*[:=#]?\s*(\d+)\b", user_text, re.IGNORECASE)
        if m_id:
            eid = int(m_id.group(1) or m_id.group(2))
        return RouteDecision(
            action=heuristic_action,
            target_lobe_ids=lids,
            missing_category_name=missing,
            new_lobe_name=new_name,
            new_lobe_description="",
            memory_content=user_text.strip(),
            target_memory_query=user_text.strip(),
            target_engram_id=eid,
            query_text=user_text.strip(),
            router_thinking=router_thinking.strip(),
            raw_router_output=raw_out.strip(),
            source="heuristic",
        )

    def route_request_stream(
        self,
        engine: Any,
        user_text: str,
        *,
        forced_action: Optional[str] = None,
        thinking_level: Optional[str] = None,
        use_llm_router: bool = True,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Live-streaming Phase 1 router: yields real-time `router_stage` and
        `thinking_delta` events while the 3-bit KV Core Router decides intent &
        target lobes, finishing with `{"router_decision": RouteDecision}`.
        """
        yield {"router_stage": "syncing", "step": 1, "message": "🧭 正在挂载 3-bit 全量 KV 核心路由记忆并同步全局分类目录…"}
        router_lid = self.ensure_router_lobe(engine)
        self.sync_router_catalog(engine)
        catalog = self.get_global_catalog(engine)

        yield {
            "router_stage": "routing",
            "step": 2,
            "global_count": len(catalog),
            "message": f"🧠 核心路由记忆已就绪（{len(catalog)} 个全局分类），正在实时分析语义与匹配目标分类…",
        }

        raw_out = ""
        router_thinking = ""
        parsed: Optional[Dict[str, Any]] = None

        if use_llm_router and hasattr(engine, "stream_chat_v9"):
            prompt = self._build_routing_prompt(user_text, catalog, forced_action=forced_action)
            try:
                for evt in engine.stream_chat_v9(
                    prompt,
                    history=[],
                    auto_memorize=False,
                    max_tokens=768,
                    thinking_level=thinking_level or "low",
                    query_lobes=[router_lid],
                    write_lobe=router_lid,
                    enable_recall_memory=False,
                    enable_prompt_injection=True,
                    enable_live_listen=False,
                ):
                    if evt.get("thinking_delta"):
                        td = str(evt["thinking_delta"])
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

        dec = self._finalize_decision(
            user_text,
            catalog,
            parsed,
            forced_action=forced_action,
            router_thinking=router_thinking,
            raw_out=raw_out,
        )
        yield {"router_decision": dec}

    def route_request(
        self,
        engine: Any,
        user_text: str,
        *,
        forced_action: Optional[str] = None,
        thinking_level: Optional[str] = None,
        use_llm_router: bool = True,
    ) -> RouteDecision:
        """
        Phase 1: Mount the 3-bit full-KV Core Router Memory and determine exact
        action & verified `target_lobe_ids`.
        """
        dec: Optional[RouteDecision] = None
        for evt in self.route_request_stream(
            engine,
            user_text,
            forced_action=forced_action,
            thinking_level=thinking_level,
            use_llm_router=use_llm_router,
        ):
            if "router_decision" in evt:
                dec = evt["router_decision"]
        assert dec is not None
        return dec

    def _find_related_engrams(
        self, engine: Any, lobe_id: str, content: str, limit: int = 3
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """Check whether `lobe_id` already has an exact duplicate or semantically related memories."""
        rows = engine.list_lobe_engrams(lobe_id, limit=200)
        norm_new = re.sub(r"\s+", "", (content or "").strip()).lower()
        exact: Optional[Dict[str, Any]] = None
        q_terms = _tokenize_terms(content)
        scored: List[Tuple[int, Dict[str, Any]]] = []
        for r in rows:
            raw = str(r.get("raw_text") or "")
            if norm_new and re.sub(r"\s+", "", raw).lower() == norm_new:
                exact = r
                break
            if q_terms:
                ov = len(q_terms & _tokenize_terms(raw))
                if ov >= 2:
                    scored.append((ov, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        return exact, [r for _, r in scored[:limit]]

    def _locate_target_engram(
        self,
        engine: Any,
        lobe_id: str,
        target_engram_id: Optional[int],
        target_query: str,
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

        # 1) Try neural recall probe strictly scoped to `[lobe_id]` if available.
        if hasattr(engine, "intercept_thought_indices"):
            try:
                engine._ensure_lobe_index_loaded(lobe_id)
                hit = engine.intercept_thought_indices(
                    target_query, query_lobes=[lobe_id], max_fetch=1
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
        q_terms = _tokenize_terms(target_query)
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
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Execute the full two-stage Core Router pipeline and yield structured events:
          - `{"router_stage": "routing", ...}`
          - `{"router_stage": "routed", "decision": {...}, "target_lobes": [...]}`
          - `{"thinking_delta": "..."}`
          - `{"delta": "..."}`
          - `{"done": True, "router_result": {...}, "answer": "...", "thinking": "..."}`
        """
        t0 = time.perf_counter()
        thinking_parts: List[str] = []
        dec = decision
        if dec is None:
            phase1_banner = "[阶段 1 · 核心路由记忆 (3-bit KV) 意图与分类分析]\n"
            thinking_parts.append(phase1_banner)
            yield {"thinking_delta": phase1_banner}
            for revt in self.route_request_stream(
                engine,
                user_text,
                forced_action=forced_action,
                thinking_level=thinking_level,
                use_llm_router=use_llm_router,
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

        target_names = [engine.lobes[lid].name for lid in dec.target_lobe_ids if lid in engine.lobes]
        yield {
            "router_stage": "routed",
            "step": 3,
            "action": dec.action,
            "target_lobe_ids": list(dec.target_lobe_ids),
            "target_lobe_names": target_names,
            "missing_category_name": dec.missing_category_name,
            "new_lobe_name": dec.new_lobe_name,
        }

        answer_parts: List[str] = []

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
            # Check if a global lobe with the same name already exists.
            for item in self.get_global_catalog(engine):
                if item["name"].strip().lower() == name.lower():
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
            created = engine.create_lobe(
                name=name,
                activate_query=False,
                set_as_write=False,
                model_id=engine.current_model_id,
                model_path=engine.current_model_path,
                model_name=engine.current_model_name,
                index_mode="hidden_ms",
                lobe_type="global",
                description=desc,
            )
            new_lobe = created["lobe"]
            self.sync_router_catalog(engine, force=True)
            msg = (
                f"✅ 已创建新的全局记忆分类「{new_lobe['name']}」并自动同步至核心路由记忆（3-bit KV）：\n"
                f"- 分类 ID：`{new_lobe['lobe_id']}`\n"
                f"- 分类类型：全局记忆 (`global`)\n"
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
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                },
            }
            return

        # ----- 2) ADD MEMORY (auto-creates global hidden_ms lobe if missing) -----
        if dec.action == "add_memory":
            auto_created_lobe = None
            target_lid = dec.target_lobe_ids[0] if dec.target_lobe_ids else ""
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
                desc = _fit_description_200(new_name, dec.new_lobe_description, dec.memory_content or user_text)
                created = engine.create_lobe(
                    name=new_name,
                    activate_query=False,
                    set_as_write=False,
                    model_id=engine.current_model_id,
                    model_path=engine.current_model_path,
                    model_name=engine.current_model_name,
                    index_mode="hidden_ms",
                    lobe_type="global",
                    description=desc,
                )
                auto_created_lobe = created["lobe"]
                target_lid = auto_created_lobe["lobe_id"]

            if target_lid not in engine.lobes:
                msg = f"新增记忆失败：记忆分类 `{target_lid}` 不存在。"
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {"ok": False, "action": "add_memory", "reason": "lobe_not_found"},
                }
                return

            content = (dec.memory_content or user_text).strip()
            lobe_name = engine.lobes[target_lid].name
            yield {
                "router_stage": "checking_existing",
                "step": 4,
                "message": f"🔍 正在检索「{lobe_name}」中是否已有重复或关联记忆…",
            }
            exact_dup, related_rows = self._find_related_engrams(engine, target_lid, content)
            if exact_dup is not None:
                dup_ts = _iso_ts(exact_dup.get("updated_at") or exact_dup.get("created_at") or time.time())
                msg = (
                    f"ℹ️ 已检测到记忆分类「{lobe_name}」（`{target_lid}`）中已存在完全相同的记忆，未重复写入：\n"
                    f"- 已有记忆 ID：`#{exact_dup['engram_id']}`\n"
                    f"- 记录时间戳：{dup_ts}\n"
                    f"- 已有内容：{exact_dup['raw_text']}"
                )
                yield {"delta": msg}
                yield {
                    "done": True,
                    "answer": msg,
                    "thinking": "".join(thinking_parts),
                    "router_result": {
                        "ok": True,
                        "action": "add_memory",
                        "duplicate": True,
                        "lobe_id": target_lid,
                        "lobe_name": lobe_name,
                        "engram_id": exact_dup["engram_id"],
                        "created_at": exact_dup.get("created_at"),
                        "updated_at": exact_dup.get("updated_at"),
                        "auto_created_lobe": bool(auto_created_lobe),
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    },
                }
                return

            yield {
                "router_stage": "writing",
                "step": 4,
                "message": f"💾 正在向「{lobe_name}」写入带时间戳的独立记忆分块并同步核心路由…",
            }
            now_ts = time.time()
            imp = engine.implant_memory(
                content,
                lobe_id=target_lid,
                created_at=now_ts,
                inject_into_working_pool=False,
            )
            self.sync_router_catalog(engine, force=True)
            prefix_note = (
                f"🆕 检测到这是一条信息陈述，且当前尚未建立对应分类，已自动创建全局记忆分类「{auto_created_lobe['name']}」"
                f"（`{target_lid}` · 全隐藏层 `hidden_ms`）并同步至 3-bit KV 核心路由。\n"
                f"- 自动生成简介：{auto_created_lobe['description']}\n\n"
                if auto_created_lobe
                else ""
            )
            rel_note = ""
            if related_rows:
                rel_lines = [
                    f"  - `#{r['engram_id']}` ({_iso_ts(r.get('updated_at') or r.get('created_at') or 0)}): {str(r['raw_text'])[:90]}"
                    for r in related_rows
                ]
                rel_note = "\n\n📌 该分类中同时检索到的相关历史记忆：\n" + "\n".join(rel_lines)
            msg = (
                f"{prefix_note}✅ 已将独立记忆分块存入「{lobe_name}」（`{target_lid}`）：\n"
                f"- 记忆 ID：`#{imp['engram_id']}`\n"
                f"- 写入时间戳：{_iso_ts(imp.get('created_at', now_ts))}\n"
                f"- 存储内容：{content}{rel_note}"
            )
            yield {"delta": msg}
            yield {
                "done": True,
                "answer": msg,
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": True,
                    "action": "add_memory",
                    "lobe_id": target_lid,
                    "lobe_name": lobe_name,
                    "engram_id": imp["engram_id"],
                    "created_at": imp.get("created_at", now_ts),
                    "updated_at": imp.get("updated_at", now_ts),
                    "auto_created_lobe": bool(auto_created_lobe),
                    "related_count": len(related_rows),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                },
            }
            return

        # ----- 3) UPDATE MEMORY (strict lobe_id verification) -----
        if dec.action == "update_memory":
            target_lid = dec.target_lobe_ids[0] if dec.target_lobe_ids else ""
            if not target_lid or target_lid not in engine.lobes:
                missing = dec.missing_category_name or "(未指定)"
                msg = f"记忆分类「{missing}」不存在，无法执行更新操作。"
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
                engine, target_lid, dec.target_engram_id, dec.target_memory_query or user_text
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
            new_content = (dec.memory_content or user_text).strip()
            upd = engine.update_memory(
                int(target_row["engram_id"]),
                new_content,
                lobe_id=target_lid,
            )
            self.sync_router_catalog(engine, force=True)
            msg = (
                f"✅ 已精准更新记忆分类「{upd['lobe_name']}」（`{target_lid}`）中的记忆 `#{upd['engram_id']}`：\n"
                f"- 原创建时间：{upd['created_time_str']}\n"
                f"- 最新更新时间：{upd['updated_time_str']}\n"
                f"- 更新后内容：{new_content}"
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
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                },
            }
            return

        # ----- 4) DELETE MEMORY (strict lobe_id verification) -----
        if dec.action == "delete_memory":
            target_lid = dec.target_lobe_ids[0] if dec.target_lobe_ids else ""
            if not target_lid or target_lid not in engine.lobes:
                missing = dec.missing_category_name or "(未指定)"
                msg = f"记忆分类「{missing}」不存在，无法执行删除操作。"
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
            target_row = self._locate_target_engram(
                engine, target_lid, dec.target_engram_id, dec.target_memory_query or user_text
            )
            if target_row is None:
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
            res_del = engine.delete_memory(int(target_row["engram_id"]), lobe_id=target_lid)
            self.sync_router_catalog(engine, force=True)
            msg = (
                f"🗑️ 已从记忆分类「{res_del['lobe_name']}」（`{target_lid}`）精准删除记忆 `#{res_del['deleted_id']}`：\n"
                f"- 原记录内容：{str(target_row['raw_text'])[:160]}\n"
                f"- 删除时间：{_iso_ts(time.time())}\n"
                f"- 分类剩余记忆：{res_del['remaining_memories']} 条"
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
                    "lobe_name": res_del["lobe_name"],
                    "deleted_id": res_del["deleted_id"],
                    "remaining_memories": res_del["remaining_memories"],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                },
            }
            return

        # ----- 5) QUERY (Two-Stage: Auto-load 1..N matched global lobes -> Re-query) -----
        valid_targets = [lid for lid in dec.target_lobe_ids if lid in engine.lobes]
        if not valid_targets:
            catalog = self.get_global_catalog(engine)
            avail = "、".join(f"「{c['name']}」" for c in catalog) if catalog else "（暂无任何全局记忆分类）"
            missing = dec.missing_category_name or "指定项目"
            msg = f"记忆分类「{missing}」不存在。当前已有全局记忆分类：{avail}。"
            yield {"delta": msg}
            yield {
                "done": True,
                "answer": msg,
                "thinking": "".join(thinking_parts),
                "router_result": {
                    "ok": False,
                    "action": "query",
                    "reason": "category_not_found",
                    "missing_category_name": missing,
                    "available_categories": [c["name"] for c in catalog],
                },
            }
            return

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
            if evt.get("thinking_delta"):
                td = str(evt["thinking_delta"])
                thinking_parts.append(td)
                yield {"thinking_delta": td}
            if evt.get("delta"):
                dt = str(evt["delta"])
                answer_parts.append(dt)
                yield {"delta": dt}
            if evt.get("done"):
                last_done_evt = dict(evt)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out_done = dict(last_done_evt)
        out_done["done"] = True
        out_done["answer"] = "".join(answer_parts)
        out_done["thinking"] = "".join(thinking_parts)
        out_done["router_result"] = {
            "ok": True,
            "action": "query",
            "target_lobe_ids": valid_targets,
            "target_lobe_names": loaded_names,
            "already_loaded": already_loaded,
            "newly_loaded": newly_loaded,
            "elapsed_ms": elapsed_ms,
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

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["created_time_str"] = _iso_ts(self.created_at)
        d["started_time_str"] = _iso_ts(self.started_at) if self.started_at else ""
        d["finished_time_str"] = _iso_ts(self.finished_at) if self.finished_at else ""
        return d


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

        self._gate = _FifoConcurrencyGate(self.max_concurrency)
        self._lobe_locks: Dict[str, asyncio.Lock] = {}
        self._seq = 0
        self._records: Deque[McpCallRecord] = collections.deque(maxlen=MAX_CALL_LOG_ENTRIES)
        self._records_by_id: Dict[str, McpCallRecord] = {}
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
            "state_root": str(self.state_root),
            "config_path": str(self.config_path),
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
    ) -> Tuple[McpCallRecord, Dict[str, Any]]:
        """
        Enqueue a memory call in strict FIFO order up to `max_concurrency`,
        then serialize same-lobe operations via per-lobe locks.
        """
        rec = self.create_record(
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

    def snapshot(self, limit: int = 80) -> Dict[str, Any]:
        recs = list(self._records)
        recs.reverse()  # newest first
        active_statuses = {"queued", "waiting_lobe_lock", "routing", "running"}
        return {
            "max_concurrency": self.max_concurrency,
            "idle_unload_seconds": self.idle_unload_seconds,
            "default_router_model_id": self.default_router_model_id,
            "default_router_model_path": self.default_router_model_path,
            "auto_switch_router_model": self.auto_switch_router_model,
            "in_flight_count": self._gate.in_use,
            "queued_count": self._gate.queued_count,
            "active_calls": [r.to_dict() for r in recs if r.status in active_statuses],
            "calls": [r.to_dict() for r in recs[: max(1, min(200, int(limit)))]],
            "total_logged": len(self._records),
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
                    }
                )
        else:
            db_path = lobes_dir / lid / "engrams.sqlite3"
            if db_path.is_file():
                with sqlite3.connect(str(db_path)) as conn:
                    cols = {str(c[1]) for c in conn.execute("PRAGMA table_info(engrams);").fetchall()}
                    u_expr = "COALESCE(updated_at, created_at)" if "updated_at" in cols else "created_at"
                    for eid, cts, uts, txt in conn.execute(
                        f"SELECT engram_id, created_at, {u_expr}, raw_text FROM engrams ORDER BY engram_id ASC;"
                    ).fetchall():
                        engrams.append(
                            {
                                "engram_id": int(eid),
                                "created_at": float(cts),
                                "updated_at": float(uts),
                                "raw_text": str(txt),
                            }
                        )
        total_engrams += len(engrams)
        exported_lobes.append(
            {
                "lobe_id": lid,
                "name": str(item.get("name") or lid),
                "lobe_type": ltype,
                "description": str(item.get("description") or ""),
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
            engine.implant_memory(
                raw_txt,
                lobe_id=target_lid,
                created_at=cts,
                inject_into_working_pool=False,
                record_as_recent=False,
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
