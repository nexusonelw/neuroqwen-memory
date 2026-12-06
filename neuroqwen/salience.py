"""
Autonomous Prefrontal-Hippocampal Salience Monitor.

Mimics biological neuromodulatory gating (acetylcholine / dopamine novelty & personal-relevance
gating): during normal conversation, humans do NOT memorize "你好" or "帮我算一下 23*19",
but automatically encode durable personal facts, preferences, identities, schedules, rules,
and state updates into synaptic memory without explicit training.
"""

from __future__ import annotations

import html
import json
import os
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


# Fast heuristic pre-filter to avoid running cortical comprehension on pure queries/greetings
PURE_CHITCHAT_PATTERNS = re.compile(
    r"^(你好|嗨|哈喽|早上好|晚上好|谢谢|多谢|再见|拜拜|嗯|好的|收到|ok|hello|hi|thanks)[！!。.~～\s]*$",
    re.IGNORECASE,
)

PURE_QUESTION_STARTERS = (
    "什么是",
    "为什么",
    "怎么",
    "如何",
    "请问",
    "帮我写",
    "帮我算",
    "用一句话",
    "解释一下",
    "翻译",
)

QUESTION_ENDINGS = ("？", "?", "吗", "呢", "多少", "是谁", "在哪", "什么")

HIGH_SALIENCE_CUES = (
    "我叫",
    "我是",
    "我的",
    "我住",
    "我在",
    "我喜欢",
    "我不喜欢",
    "我讨厌",
    "我对",
    "过敏",
    "记住",
    "别忘了",
    "更新",
    "改成",
    "改为",
    "变更为",
    "密码",
    "口令",
    "解锁码",
    "代号",
    "分机",
    "电话",
    "邮箱",
    "生日",
    "项目",
    "习惯",
    "禁止",
    "必须",
    "服务器",
    "端口",
    "今天",
    "明天",
    "后天",
    "昨天",
    "下周",
    "下个月",
    "会议",
    "日程",
    "安排",
    "截止",
    "提醒",
)


@dataclass
class SalienceDecision:
    should_encode: bool
    salience_score: float
    reason: str
    is_update_cue: bool = False


@dataclass
class ForgetDecision:
    should_forget: bool
    explicit_ids: List[int]
    target_topic: str = ""
    recent_seconds: Optional[float] = None
    older_than_seconds: Optional[float] = None
    last_n_count: Optional[int] = None


# External-ingest split modes (see `chunk_external_document`).
INGEST_SPLIT_MODES = ("file_path", "full")


def normalize_ingest_split_mode(mode: Optional[str]) -> str:
    """Map any unknown/empty value back to the legacy "file_path" behaviour."""
    m = str(mode or "").strip().lower()
    return m if m in INGEST_SPLIT_MODES else "file_path"


class AutonomousPlasticityMonitor:
    """
    Evaluates conversational inputs to decide whether neuromodulatory synaptic
    plasticity should automatically trigger one-shot neural surgery.
    """

    UPDATE_CUES = ("改成", "改为", "变更为", "修改为", "换成", "不再是", "废弃", "更新为", "最新")
    FORGET_VERBS = ("忘掉", "忘记", "删掉", "删除", "清除", "抹掉", "抹除", "移除", "不再记住", "不要记住")

    def evaluate_forget_command(self, user_text: str) -> ForgetDecision:
        """
        Detect whether the user is instructing the brain in natural language inside the
        chat box to forget/delete specific stored memories (e.g. '忘掉我90岁那条记忆', '删除记忆 #2').
        """
        text = user_text.strip()
        if len(text) < 3:
            return ForgetDecision(False, [])

        # Never treat questions about deletion ("能删除吗？", "怎么删除？") as a delete command!
        if text.endswith(("？", "?", "吗", "吗。", "呢")) or any(
            q in text for q in ("怎么删", "如何删", "能删", "可以删", "能在聊天框", "原理是什么")
        ):
            return ForgetDecision(False, [])

        has_forget_verb = any(v in text for v in self.FORGET_VERBS)
        if not has_forget_verb:
            return ForgetDecision(False, [])

        has_mem_context = any(
            k in text
            for k in (
                "记忆",
                "记录",
                "忘掉",
                "忘记",
                "刚才说",
                "之前说",
                "刚存",
                "最后一条",
                "最新一条",
                "上一条",
                "关于",
                "#",
            )
        )
        if not has_mem_context:
            return ForgetDecision(False, [])

        # Check time-based deletion rules:
        # 1) "最近/刚存的 N 分钟/小时/天" -> recent_seconds
        recent_sec: Optional[float] = None
        older_sec: Optional[float] = None
        last_n: Optional[int] = None

        unit_map = {"秒": 1.0, "分钟": 60.0, "分": 60.0, "小时": 3600.0, "个小时": 3600.0, "天": 86400.0}
        m_recent = re.search(r"(?:最近|过去|近|刚才)\s*(\d+(?:\.\d+)?)\s*(秒|分钟|分|个小时|小时|天)", text)
        m_older = re.search(r"(\d+(?:\.\d+)?)\s*(秒|分钟|分|个小时|小时|天)\s*(?:以前|之前|前)", text)
        m_last_n = re.search(r"(?:最后|最新|最近|刚存的)\s*(\d+)\s*[条块个]", text)

        if m_recent:
            recent_sec = float(m_recent.group(1)) * unit_map[m_recent.group(2)]
        elif m_older:
            older_sec = float(m_older.group(1)) * unit_map[m_older.group(2)]
        elif m_last_n:
            last_n = int(m_last_n.group(1))
        elif any(k in text for k in ("最后一条", "最新一条", "刚存的那条", "上一条记忆")):
            last_n = 1

        # Check explicit numeric IDs like "#2", "第2条", "2号记忆" (only if not matched as time/count)
        explicit_ids: List[int] = []
        if recent_sec is None and older_sec is None and last_n is None:
            id_matches = re.findall(r"(?:#|第\s*|ID\s*)(\d+)(?:\s*[号条块])?", text, flags=re.IGNORECASE)
            explicit_ids = [int(m) for m in id_matches]

        # Extract core topic keywords by stripping command wrappers
        topic = re.sub(
            r"(请|帮我|把|将|关于|有关|我之前说的|刚才说的|那条|这条|那些|所有的|全部|记忆块|记忆|记录|忘掉|忘记|删掉|删除|清除|抹掉|抹除|移除|了吧|吧|掉|了|#\d+)",
            " ",
            text,
        )
        topic = re.sub(r"[，。！？,!?\s]+", " ", topic).strip()
        topic = re.sub(r"^(我的|我)\s*|\s*的$", "", topic).strip()
        return ForgetDecision(
            True,
            explicit_ids,
            target_topic=topic,
            recent_seconds=recent_sec,
            older_than_seconds=older_sec,
            last_n_count=last_n,
        )

    def evaluate_utterance(self, user_text: str) -> SalienceDecision:
        if self.evaluate_forget_command(user_text).should_forget:
            return SalienceDecision(False, 0.0, "forget_command_not_memorized")
        text = user_text.strip()
        if PURE_CHITCHAT_PATTERNS.match(text):
            return SalienceDecision(False, 0.02, "greeting_or_ack")

        if len(text) < 4:
            return SalienceDecision(False, 0.05, "utterance_too_short")

        has_salience_cue = any(cue in text for cue in HIGH_SALIENCE_CUES)
        is_update = any(u in text for u in self.UPDATE_CUES)
        explicit_remember = any(k in text for k in ("记住：", "记住:", "请记住", "顺便说一下", "顺便记住"))

        # Block meta-complaints / recall-correction prompts (e.g. "你记错了吧？我是说...") from polluting memory
        is_meta_correction = any(
            m in text
            for m in (
                "你记错",
                "记错了吧",
                "不对吧",
                "查不到",
                "没查到",
                "查询不到",
                "回答不全",
                "你漏了",
                "再查一下",
            )
        ) or (("？" in text or "?" in text) and any(p in text for p in ("我是说", "我之前说", "刚才问")))
        if is_meta_correction and not explicit_remember:
            return SalienceDecision(False, 0.06, "meta_correction_or_recall_clarification")

        # Check if it's purely a question asking for recall rather than stating new info
        is_interrogative = text.endswith(("？", "?")) or any(
            q in text
            for q in (
                "是谁",
                "是多少",
                "是什么",
                "有什么",
                "有啥",
                "有哪些",
                "哪些",
                "你觉得",
                "你认为",
                "你怎么看",
                "需要改进",
                "优缺点",
                "有什么缺点",
                "有什么不足",
                "有什么问题",
                "聊过",
                "能吃吗",
                "适合吃",
                "在哪里",
                "哪个",
                "怎么",
                "如何",
                "为什么",
                "什么时候",
                "几点",
                "哪天",
                "多久前",
                "存了什么",
                "说了什么",
                "分机号多少",
                "讲讲",
                "介绍一下",
            )
        )

        # If user asks a pure question without explicit "记住..." declarative content, don't memorize the question!
        if is_interrogative and not explicit_remember:
            return SalienceDecision(False, 0.10, "interrogative_recall_query")

        if text.startswith(PURE_QUESTION_STARTERS) and not has_salience_cue:
            return SalienceDecision(False, 0.08, "general_task_instruction")

        score = 0.35
        if has_salience_cue:
            score += 0.45
        if is_update:
            score += 0.20
        if any(ch.isdigit() for ch in text):
            score += 0.10

        score = min(score, 1.0)
        if score >= 0.60:
            return SalienceDecision(
                True,
                round(score, 3),
                "salient_declarative_experience",
                is_update_cue=is_update,
            )

        return SalienceDecision(False, round(score, 3), "below_plasticity_threshold")

    @staticmethod
    def _try_extract_structured_json_text(raw_text: str) -> Optional[str]:
        """
        If `raw_text` is a structured JSON memory export (e.g. 织忆 / Nowledge Mem / JSONL),
        convert records into clean human-readable lines instead of noisy raw JSON syntax!
        """
        s = raw_text.strip()
        if not s:
            return None
        # Check JSON array or dict
        if s[0] in ("[", "{"):
            try:
                obj: Any = json.loads(s)
                records = None
                if isinstance(obj, list):
                    records = obj
                elif isinstance(obj, dict):
                    for key in ("memories", "items", "data", "records", "nodes", "results", "entries"):
                        if isinstance(obj.get(key), list):
                            records = obj[key]
                            break
                if isinstance(records, list) and records and isinstance(records[0], dict):
                    lines: List[str] = []
                    for rec in records:
                        if not isinstance(rec, dict):
                            continue
                        parts = []
                        for tk in ("created_at", "timestamp", "time", "date", "updated_at"):
                            if rec.get(tk):
                                parts.append(f"[{rec[tk]}]")
                                break
                        for nk in ("title", "name", "topic", "category"):
                            if rec.get(nk):
                                parts.append(str(rec[nk]).strip())
                                break
                        body = ""
                        for bk in ("content", "text", "summary", "body", "value", "fact", "description", "note"):
                            if rec.get(bk):
                                body = str(rec[bk]).strip()
                                break
                        if not body:
                            body = json.dumps(rec, ensure_ascii=False)
                        parts.append(body)
                        lines.append(" ".join(parts))
                    if lines:
                        return "\n\n".join(lines)
            except Exception:
                pass
        return None

    @staticmethod
    def _strip_binary_base64_lines(text: str) -> str:
        """
        Strip raw binary Base64 / hex dumps (e.g. non-UTF8 image/binary blocks in
        WaveMemory / 织忆 exports) so they don't burn hundreds of thousands of GPU tokens.
        """
        out_lines: List[str] = []
        skipped_b64 = False
        for line in text.splitlines():
            s = line.strip()
            if len(s) >= 160 and " " not in s and re.fullmatch(r"[A-Za-z0-9+/=_-]+", s):
                if not skipped_b64:
                    out_lines.append("[二进制Base64数据块已自动略过]")
                    skipped_b64 = True
                continue
            skipped_b64 = False
            out_lines.append(line)
        return "\n".join(out_lines)

    _XML_FILE_PAIR_RE = re.compile(
        r"<file>\s*<file_path>(.*?)</file_path>\s*<file_content>(.*?)</file_content>\s*</file>",
        re.DOTALL,
    )
    _XML_FILE_ATTR_RE = re.compile(
        r'<file\s+[^>]*path=["\']([^"\']+)["\'][^>]*>(.*?)</file>',
        re.DOTALL,
    )
    _FS_STRUCT_RE = re.compile(
        r"<filesystem-structure>(.*?)</filesystem-structure>",
        re.DOTALL,
    )
    _DIVIDER_FILE_RE = re.compile(
        r"(?:^|\n)={16,}\r?\nFile:\s*([^\r\n]+)\r?\n={16,}\r?\n",
    )
    _CODE_DECL_LINE_RE = re.compile(
        r"^(?:"
        r"(?:public|private|protected|internal|static|virtual|override|abstract|sealed|partial|async|extern)\s+[\w<>\[\],\.\?\s]+\s+[A-Za-z_]\w*\s*[\(<]|"
        r"(?:public|private|protected|internal|export|default|abstract|sealed|partial|\s)*(?:class|interface|struct|enum|record|namespace|module|trait|impl)\s+[A-Za-z_]\w*|"
        r"(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(|"
        r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+[A-Za-z_]\w*|"
        r"func\s+(?:\([^)]+\)\s*)?[A-Za-z_]\w*\s*\(|"
        r"(?:export\s+)?(?:async\s+)?function\s+[A-Za-z_]\w*|"
        r"#region\b"
        r")"
    )
    _DOC_OR_ATTR_LINE_RE = re.compile(
        r"^(?:///|/\*\*|\*\s|/\*|\[[A-Za-z_][\w\.\(\)=\",\s]*\]$|@[A-Za-z_]\w*)"
    )
    _TYPE_SCOPE_RE = re.compile(
        r"\b(?:class|interface|struct|enum|record|trait|impl)\s+([A-Za-z_]\w*)"
    )
    _NAMESPACE_RE = re.compile(r"(?:^|\n)\s*namespace\s+([A-Za-z_][\w\.]*)")
    _XAML_CLASS_RE = re.compile(r'x:Class=["\']([^"\']+)["\']')
    _METHOD_NAME_RE = re.compile(
        r"(?:"
        r"(?:public|private|protected|internal|static|virtual|override|async)\s+(?:[\w<>\[\],\.\?]+\s+)+([A-Za-z_]\w*)\s*\(|"
        r"\b(?:def|fn|func|function)\s+([A-Za-z_]\w*)\s*[\(<]"
        r")"
    )
    _XAML_NAME_RE = re.compile(
        r'(?:x:Name|Name|Command|Click|MouseDoubleClick)=["\'](?:{Binding\s+)?([A-Za-z0-9_\.]+)'
    )

    @classmethod
    def _normalize_repo_paths(cls, raw_paths: List[str]) -> Tuple[str, List[str]]:
        cleaned = [p.strip().replace("\\", "/") for p in raw_paths if p.strip()]
        if not cleaned:
            return "", raw_paths
        if len(cleaned) == 1:
            parts = [seg for seg in cleaned[0].split("/") if seg]
            short = "/".join(parts[-3:]) if len(parts) > 3 else cleaned[0]
            prefix = cleaned[0][: max(0, len(cleaned[0]) - len(short))]
            return prefix, [short]
        try:
            common = os.path.commonpath(cleaned)
        except ValueError:
            common = ""
        if common and common != "/":
            prefix = common.rstrip("/") + "/"
        else:
            prefix = ""
        rels: List[str] = []
        for p in raw_paths:
            ps = p.strip().replace("\\", "/")
            if prefix and ps.startswith(prefix):
                r = ps[len(prefix) :].lstrip("/")
                rels.append(r if r else os.path.basename(ps))
            else:
                rels.append(ps)
        return prefix, rels

    @classmethod
    def _extract_file_scope(cls, rel_path: str, content: str) -> str:
        xm = cls._XAML_CLASS_RE.search(content[:2400])
        if xm:
            return xm.group(1).strip().split(".")[-1]
        types = []
        for tm in cls._TYPE_SCOPE_RE.finditer(content[:8000]):
            tname = tm.group(1)
            if tname not in types:
                types.append(tname)
            if len(types) >= 2:
                break
        if types:
            return ", ".join(types)
        ns_m = cls._NAMESPACE_RE.search(content[:3000])
        if ns_m:
            return ns_m.group(1).strip()
        return os.path.basename(rel_path)

    @classmethod
    def _extract_chunk_symbols(cls, rel_path: str, chunk_body: str) -> List[str]:
        syms: List[str] = []
        skip = {
            "if",
            "for",
            "foreach",
            "while",
            "switch",
            "catch",
            "using",
            "lock",
            "return",
            "nameof",
            "typeof",
            "sizeof",
        }
        is_markup = rel_path.lower().endswith((".xaml", ".xml", ".axaml", ".html", ".vue"))
        if is_markup:
            for m in cls._XAML_NAME_RE.finditer(chunk_body):
                val = m.group(1).strip()
                if val and val not in syms and not val.startswith("Static"):
                    syms.append(val)
                if len(syms) >= 6:
                    break
            return syms

        for m in cls._METHOD_NAME_RE.finditer(chunk_body):
            cand = (m.group(1) or m.group(2) or "").strip()
            if cand and cand not in skip and cand not in syms:
                syms.append(cand)
            if len(syms) >= 10:
                break
        return syms

    @classmethod
    def _split_single_code_file(
        cls, rel_path: str, raw_content: str, code_max_chars: int = 3600
    ) -> List[str]:
        # Unescape XML/HTML entities (`&lt;`, `&gt;`, `=&gt;`, `&amp;`, `&quot;`) if XML-escaped
        text = raw_content.replace("\r\n", "\n").replace("\r", "\n")
        if any(ent in text for ent in ("&lt;", "&gt;", "&amp;", "&quot;", "&#39;", "&apos;")):
            text = html.unescape(text)
        text = text.strip()
        if not text:
            return []

        scope = cls._extract_file_scope(rel_path, text)
        raw_lines = text.split("\n")
        lines: List[str] = []
        for rln in raw_lines:
            if len(rln) <= code_max_chars:
                lines.append(rln)
            else:
                for p_s in range(0, len(rln), code_max_chars):
                    lines.append(rln[p_s : p_s + code_max_chars])
        n_lines = len(lines)

        # Group contiguous lines into logical code blocks (keeping doc comments & attributes attached!)
        blocks: List[str] = []
        cur_lines: List[str] = []
        in_doc_prefix = False
        is_markup = rel_path.lower().endswith((".xaml", ".xml", ".axaml", ".html"))

        for idx, ln in enumerate(lines):
            s = ln.strip()
            is_doc = bool(cls._DOC_OR_ATTR_LINE_RE.match(s))
            is_decl = bool(cls._CODE_DECL_LINE_RE.match(s)) or (
                is_markup
                and idx > 0
                and any(
                    s.startswith(tag)
                    for tag in (
                        "<MenuItem",
                        "<Button",
                        "<DataGrid",
                        "<Grid",
                        "<StackPanel",
                        "<TabItem",
                        "<ContextMenu",
                        "<Style",
                        "<Window.",
                        "<UserControl.",
                    )
                )
            )

            if is_doc and not in_doc_prefix and cur_lines:
                # Start new block BEFORE doc-comments / attributes so they stay with the method below!
                blocks.append("\n".join(cur_lines))
                cur_lines = [ln]
                in_doc_prefix = True
                continue

            if is_decl and not in_doc_prefix and cur_lines:
                blocks.append("\n".join(cur_lines))
                cur_lines = [ln]
                in_doc_prefix = False
                continue

            cur_lines.append(ln)
            if s and not is_doc:
                in_doc_prefix = False

        if cur_lines:
            blocks.append("\n".join(cur_lines))

        # Pack logical blocks into chunks up to `code_max_chars` without slicing methods mid-body!
        raw_bodies: List[str] = []
        buf = ""
        for blk in blocks:
            blk_s = blk.strip("\n")
            if not blk_s.strip():
                continue
            if len(buf) + len(blk_s) + 1 <= code_max_chars:
                buf = f"{buf}\n{blk_s}" if buf else blk_s
                continue
            if buf:
                raw_bodies.append(buf)
                buf = ""
            if len(blk_s) <= code_max_chars:
                buf = blk_s
            else:
                # Oversized single block: split strictly on line boundaries (preferring closing braces `}`)
                sub_lines = blk_s.split("\n")
                sub_buf: List[str] = []
                sub_len = 0
                for sl in sub_lines:
                    if sub_len + len(sl) + 1 > code_max_chars and sub_buf:
                        raw_bodies.append("\n".join(sub_buf))
                        sub_buf = []
                        sub_len = 0
                    sub_buf.append(sl)
                    sub_len += len(sl) + 1
                    if sub_len >= int(code_max_chars * 0.78) and sl.strip() in ("}", "};"):
                        raw_bodies.append("\n".join(sub_buf))
                        sub_buf = []
                        sub_len = 0
                if sub_buf:
                    buf = "\n".join(sub_buf)

        if buf:
            raw_bodies.append(buf)

        tot_parts = len(raw_bodies)
        base_name = os.path.basename(rel_path)
        out_chunks: List[str] = []
        for p_idx, body in enumerate(raw_bodies):
            syms = cls._extract_chunk_symbols(rel_path, body)
            sym_part = f" | 成员: {', '.join(syms)}" if syms else f" | 类: {scope}"
            part_str = f" ({p_idx + 1}/{tot_parts})" if tot_parts > 1 else ""
            hdr = f"[文件: {base_name}{sym_part} | 路径: {rel_path}{part_str}]"
            out_chunks.append(f"{hdr}\n{body}")
        return out_chunks

    @classmethod
    def _try_chunk_code_archive(
        cls, source_text: str, max_chars: Optional[int] = None
    ) -> Optional[List[str]]:
        code_budget = max(1400, int(max_chars)) if max_chars is not None else 3600

        # 1) XML `<file><file_path>...</file_path><file_content>...</file_content></file>`
        xml_pairs = cls._XML_FILE_PAIR_RE.findall(source_text)
        if not xml_pairs:
            # 2) RepoMix XML `<file path="...">...</file>`
            xml_pairs = cls._XML_FILE_ATTR_RE.findall(source_text)

        if xml_pairs:
            out: List[str] = []
            raw_paths = [p for p, _ in xml_pairs]
            common_prefix, rel_paths = cls._normalize_repo_paths(raw_paths)

            # Extract & clean `<filesystem-structure>` overview if present
            fs_m = cls._FS_STRUCT_RE.search(source_text)
            if fs_m:
                fs_raw = html.unescape(fs_m.group(1)).strip()
                if common_prefix:
                    fs_raw = fs_raw.replace(common_prefix, "")
                fs_raw = re.sub(r"\s*-\s*\[(DIR|FILE)\]\s*", r"\n- [\1] ", fs_raw).strip()
                fs_lines = [ln.strip() for ln in fs_raw.splitlines() if ln.strip()]
                fs_slices: List[str] = []
                f_buf: List[str] = []
                f_len = 0
                for fln in fs_lines:
                    if f_len + len(fln) + 1 > code_budget and f_buf:
                        fs_slices.append("\n".join(f_buf))
                        f_buf = []
                        f_len = 0
                    f_buf.append(fln)
                    f_len += len(fln) + 1
                if f_buf:
                    fs_slices.append("\n".join(f_buf))
                for idx_s, sl_txt in enumerate(fs_slices):
                    out.append(
                        f"[项目目录结构总览 ({idx_s + 1}/{len(fs_slices)})]\n{sl_txt}"
                    )

            seen_code: set[str] = set()
            for (_, f_content), rel_p in zip(xml_pairs, rel_paths):
                for c_blk in cls._split_single_code_file(
                    rel_p, f_content, code_max_chars=code_budget
                ):
                    if c_blk not in seen_code:
                        seen_code.add(c_blk)
                        out.append(c_blk)
            if out:
                return out

        # 3) Gitingest / Divider-packed multi-file repository (`====\nFile: path\n====`)
        div_parts = cls._DIVIDER_FILE_RE.split(source_text)
        if len(div_parts) >= 3:
            out_div: List[str] = []
            raw_paths_d = [div_parts[i] for i in range(1, len(div_parts), 2)]
            bodies_d = [div_parts[i + 1] for i in range(1, len(div_parts), 2)]
            _, rel_paths_d = cls._normalize_repo_paths(raw_paths_d)
            for rel_p, f_body in zip(rel_paths_d, bodies_d):
                out_div.extend(
                    cls._split_single_code_file(rel_p, f_body, code_max_chars=code_budget)
                )
            if out_div:
                return out_div

        return None

    @classmethod
    def extract_code_archive_entries(
        cls, source_text: str, max_chars: Optional[int] = None
    ) -> Optional[List[Tuple[str, str, List[str]]]]:
        """
        Parse multi-file code archives (`<file><file_path>`, RepoMix `<file path=...>`,
        or Gitingest dividers) into per-file `(rel_path, raw_content, chunks)` entries so
        secondary paste imports can deduplicate & incrementally update changed files by hash.
        Returns None if `source_text` is not a recognized multi-file archive.
        """
        code_budget = max(1400, int(max_chars)) if max_chars is not None else 3600

        xml_pairs = cls._XML_FILE_PAIR_RE.findall(source_text)
        if not xml_pairs:
            xml_pairs = cls._XML_FILE_ATTR_RE.findall(source_text)

        if xml_pairs:
            entries: List[Tuple[str, str, List[str]]] = []
            raw_paths = [p for p, _ in xml_pairs]
            common_prefix, rel_paths = cls._normalize_repo_paths(raw_paths)

            fs_m = cls._FS_STRUCT_RE.search(source_text)
            if fs_m:
                fs_raw = html.unescape(fs_m.group(1)).strip()
                if common_prefix:
                    fs_raw = fs_raw.replace(common_prefix, "")
                fs_raw = re.sub(r"\s*-\s*\[(DIR|FILE)\]\s*", r"\n- [\1] ", fs_raw).strip()
                fs_lines = [ln.strip() for ln in fs_raw.splitlines() if ln.strip()]
                fs_slices: List[str] = []
                f_buf: List[str] = []
                f_len = 0
                for fln in fs_lines:
                    if f_len + len(fln) + 1 > code_budget and f_buf:
                        fs_slices.append("\n".join(f_buf))
                        f_buf = []
                        f_len = 0
                    f_buf.append(fln)
                    f_len += len(fln) + 1
                if f_buf:
                    fs_slices.append("\n".join(f_buf))
                if fs_slices:
                    fs_chunks = [
                        f"[项目目录结构总览 ({idx_s + 1}/{len(fs_slices)})]\n{sl_txt}"
                        for idx_s, sl_txt in enumerate(fs_slices)
                    ]
                    entries.append(("__filesystem_structure__", fs_raw, fs_chunks))

            for (_, f_content), rel_p in zip(xml_pairs, rel_paths):
                c_blks = cls._split_single_code_file(
                    rel_p, f_content, code_max_chars=code_budget
                )
                if c_blks:
                    entries.append((rel_p, html.unescape(f_content), c_blks))
            return entries if entries else None

        div_parts = cls._DIVIDER_FILE_RE.split(source_text)
        if len(div_parts) >= 3:
            entries_d: List[Tuple[str, str, List[str]]] = []
            raw_paths_d = [div_parts[i] for i in range(1, len(div_parts), 2)]
            bodies_d = [div_parts[i + 1] for i in range(1, len(div_parts), 2)]
            _, rel_paths_d = cls._normalize_repo_paths(raw_paths_d)
            for rel_p, f_body in zip(rel_paths_d, bodies_d):
                c_blks = cls._split_single_code_file(
                    rel_p, f_body, code_max_chars=code_budget
                )
                if c_blks:
                    entries_d.append((rel_p, f_body, c_blks))
            return entries_d if entries_d else None

        return None

    @classmethod
    def chunk_local_project_file(
        cls,
        rel_path: str,
        content: str,
        *,
        split_mode: str = "file_path",
        max_chars: Optional[int] = None,
    ) -> List[str]:
        """
        Chunk a single local project file while attaching its `rel_path` header to every chunk.
        Source/config files use `_split_single_code_file` (class/method boundaries); prose
        documents (`.txt`/`.md`/`.rst`) use natural-language paragraph chunking with file header.
        """
        text = content or ""
        if not text.strip():
            return []
        _, ext = os.path.splitext(rel_path.lower())
        base_name = os.path.basename(rel_path)
        mode = normalize_ingest_split_mode(split_mode)
        prose_exts = {".txt", ".md", ".markdown", ".rst"}

        if mode == "full" or ext in prose_exts:
            raw_chunks = cls.chunk_external_document(
                text, max_chars=max_chars, split_mode="full"
            )
            if not raw_chunks:
                return []
            tot = len(raw_chunks)
            out: List[str] = []
            for idx, body in enumerate(raw_chunks):
                part = f" ({idx + 1}/{tot})" if tot > 1 else ""
                out.append(f"[文件: {base_name} | 路径: {rel_path}{part}]\n{body}")
            return out

        code_budget = max(1400, int(max_chars)) if max_chars is not None else 3600
        return cls._split_single_code_file(rel_path, text, code_max_chars=code_budget)

    @staticmethod
    def chunk_external_document(
        raw_text: str,
        max_chars: Optional[int] = None,
        split_mode: str = "file_path",
    ) -> List[str]:
        """
        Split external documents/archives into semantic chunks with adaptive sizing.

        `split_mode`:
          - "file_path" (default): auto-detect `<file><file_path>` / RepoMix / Gitingest
            multi-file code archives and keep ONLY the per-file contents (legacy behaviour).
          - "full": skip code-archive detection entirely and chunk the WHOLE document as
            natural-language text, so long chat transcripts that merely *mention* or paste a
            few `<file>` blocks are not reduced to those blocks.

        Details:
          - Automatically detects multi-file code archives (RepoMix / PromptX `<file>` XML,
            Gitingest dividers), unescapes HTML/XML entities (`&lt;`, `=&gt;`, `&amp;`),
            splits along method/class boundaries (`~2300` chars), and prepends
            `[源码文件: path | 作用域: Class | 成员: ...]` to EVERY chunk so zero orphan
            code fragments exist!
          - Uses `max_chars=900` for large natural-language archives (>12 KB, e.g. 织忆 exports),
            strips raw Base64 binary noise, preserves line breaks, and deduplicates identical blocks.
        """
        extracted = AutonomousPlasticityMonitor._try_extract_structured_json_text(raw_text)
        source_text = extracted if extracted is not None else raw_text
        if len(source_text) > 4096:
            source_text = AutonomousPlasticityMonitor._strip_binary_base64_lines(source_text)

        if normalize_ingest_split_mode(split_mode) != "full":
            code_chunks = AutonomousPlasticityMonitor._try_chunk_code_archive(
                source_text, max_chars=max_chars
            )
            if code_chunks is not None:
                return code_chunks

        eff_max = (
            max_chars
            if max_chars is not None
            else (900 if len(source_text) > 12000 else 360)
        )

        paragraphs = [
            p.strip() for p in re.split(r"\n{2,}|\r\n{2,}", source_text) if p.strip()
        ]
        chunks: List[str] = []
        seen_long: set[str] = set()
        buf = ""

        def _flush():
            nonlocal buf
            cleaned = buf.strip()
            if len(cleaned.strip(" -*=—_#~`")) >= 4:
                if len(cleaned) >= 120:
                    if cleaned in seen_long:
                        buf = ""
                        return
                    seen_long.add(cleaned)
                chunks.append(cleaned)
            buf = ""

        for para in paragraphs:
            if len(para.strip(" -*=—_#~`")) < 4:
                continue
            if len(buf) + len(para) + 1 <= eff_max:
                buf = f"{buf}\n{para}" if buf else para
                continue
            if buf:
                _flush()
            if len(para) <= eff_max:
                buf = para
            else:
                sentences = [
                    s
                    for s in re.split(r"(?<=[。！？.!?\n])", para)
                    if s.strip()
                ]
                for sent in sentences:
                    s_clean = sent.rstrip("\r\n")
                    sep = "\n" if (buf and sent.endswith("\n")) else ""
                    if len(s_clean) <= eff_max:
                        if len(buf) + len(sep) + len(s_clean) <= eff_max:
                            buf = f"{buf}{sep}{s_clean}" if buf else s_clean
                        else:
                            if buf:
                                _flush()
                            buf = s_clean.lstrip()
                    else:
                        if buf:
                            _flush()
                        s_trim = s_clean.strip()
                        for k in range(0, len(s_trim), eff_max):
                            piece = s_trim[k : k + eff_max]
                            if len(piece) == eff_max:
                                chunks.append(piece)
                            else:
                                buf = piece
        if buf:
            _flush()
        return chunks


# ---------------------------------------------------------------------------
# Short-Line Enumeration Limit-Cycle Guard
# ---------------------------------------------------------------------------
# Token-level anti-loop penalties key on exact token ids, so a degenerate list such as
#   - normalize / - Selection / - Remote / - Probe / - Normalized / - probing / ...
# slips through: every case / inflection / CamelCase fragment is a *different* token id,
# each one stays under the per-id frequency floor, and permutations dodge exact n-grams.
# This guard works on completed text lines instead: it folds case, splits CamelCase,
# reduces words to 4-char stems and flags a run of short list items that adds no new
# stems (and keeps repeating earlier items verbatim).

_LOOP_GUARD_WORD_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[一-鿿]")
_LOOP_GUARD_ITEM_RE = re.compile(r"^\s*(?:[-*+•·]\s+|\d{1,4}[\.、\)]\s+)")
_LOOP_GUARD_BARE_RE = re.compile(r"^\s*[A-Za-z_][\w.()]*\s*$")
_LOOP_GUARD_NORM_RE = re.compile(r"[\s`*_~。，、；：！？.,;:!?()（）\[\]【】\"'<>/\-]+")


def _loop_guard_stems(text: str) -> set:
    stems = set()
    for w in _LOOP_GUARD_WORD_RE.findall(text):
        if "一" <= w[0] <= "鿿":
            stems.add(w)
        elif len(w) >= 2:
            stems.add(w.lower()[:4])
    return stems


_DECORATIVE_BORDER_CHARS = "─━═—–-=*_~|+┌┐└┘├┤┬┴┼│║/\\ \t\r\n"


def detect_true_char_loop(
    tail: str,
    *,
    in_fence: bool = False,
    formal_answer: bool = True,
) -> int:
    """
    Detect a genuine runaway inline or paragraph-level character cycle without false-aborting
    on legitimate Markdown horizontal rules, table dividers, or ASCII wireframe boxes.
    Uses backward C-level `rfind` anchor lookup so scanning periods up to 480 chars takes
    sub-microsecond time on non-looping text.
    Returns the number of trailing redundant characters to trim (>0) if a true loop is
    detected, else 0.
    """
    n = len(tail) if tail else 0
    if n < 48:
        return 0

    anchor_len = 12
    anchor = tail[-anchor_len:]
    if not anchor.strip():
        return 0

    # Fast decorative border handling (e.g. `┌──────────────────────────`)
    if anchor.strip(_DECORATIVE_BORDER_CHARS) == "":
        max_b = min(110, n // 3)
        for plen in range(12, max_b + 1):
            seg = tail[-plen:]
            if seg.strip(_DECORATIVE_BORDER_CHARS) == "":
                if n >= 240 and tail.endswith(seg * max(1, 240 // plen)):
                    return plen * 2
        return 0

    if formal_answer:
        max_p = min(360, n // 3)
        base_reps = 5 if in_fence else 4
    else:
        max_p = min(480, n // 2)
        base_reps = 3

    min_start = max(0, n - anchor_len - max_p)
    search_end = n - anchor_len
    checked = 0
    while search_end > min_start and checked < 128:
        pos = tail.rfind(anchor, min_start, search_end)
        if pos < 0:
            break
        checked += 1
        plen = (n - anchor_len) - pos
        search_end = pos + anchor_len - 1
        if plen < 12 or plen > max_p:
            continue
        seg = tail[-plen:]
        if not seg.strip():
            continue
        if seg.strip(_DECORATIVE_BORDER_CHARS) == "":
            if n >= 240 and tail.endswith(seg * max(1, 240 // plen)):
                return plen * 2
            continue
        if in_fence and formal_answer:
            has_word = any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in seg)
            if not has_word:
                if "\n" in seg and n >= plen * 8 and tail.endswith(seg * 8):
                    return plen * 4
                continue
            req_reps = base_reps
        elif formal_answer:
            req_reps = 3 if plen >= 140 else base_reps
        else:
            # In internal `<think>`, an exact >=120-char verbatim paragraph repeated twice
            # back-to-back is already an unmistakable paragraph limit-cycle!
            req_reps = 2 if plen >= 120 else base_reps

        if n >= plen * req_reps and tail.endswith(seg * req_reps):
            return plen if req_reps == 2 else plen * max(2, req_reps - 1)
    return 0


class ShortListLoopGuard:
    """
    Streaming detector for short-item list limit cycles (e.g. `- Probe`, `- normalize`,
    or degenerate numbered fragment runs like `189. **可** - 可 / 190. **可** - 法 / ...`)
    AND multi-line / paragraph-level repeating cycles (e.g. prose + numbered summary blocks
    replaying verbatim after a tool call).

    Feed generated text incrementally with `feed(piece)`; it returns True once a degenerate run
    is detected. `trim_chars` then tells how many trailing characters (counted over all text fed)
    belong to the degenerate run, so callers can cut it from their buffers.
    """

    def __init__(
        self,
        max_item_chars: int = 48,
        dup_run: int = 10,
        min_dups: int = 4,
        hard_run: int = 24,
        max_total_short_items: int = 44,
        max_tiny_frag_run: int = 12,
        allow_unique_long_list: bool = False,
    ) -> None:
        self.max_item_chars = max_item_chars
        self.dup_run = dup_run
        self.min_dups = min_dups
        self.hard_run = hard_run
        self.max_total_short_items = max_total_short_items
        self.max_tiny_frag_run = max_tiny_frag_run
        self.allow_unique_long_list = bool(allow_unique_long_list)
        self.pos = 0
        self.line_buf = ""
        self.line_start = 0
        self.in_fence = False
        self.seen_stems: set = set()
        self.seen_items: set = set()
        self.run = 0
        self.run_dups = 0
        self.run_start = 0
        self.prev_norm = ""
        self.consec_same = 0
        self.consec_same_start = 0
        # Consecutive short-item / tiny-fragment counters (never reset by single novel CJK char!)
        self.total_short_run = 0
        self.total_short_start = 0
        self.tiny_frag_run = 0
        self.tiny_frag_start = 0
        # Sliding window over consecutive short list items `(line_start, norm, stems, was_dup, was_novel, head_tok)`
        self.item_win: List[Tuple[int, str, set, bool, bool, str]] = []
        # Non-adjacent multi-line / paragraph cycle trackers (NEVER reset by non-list prose lines!)
        self.substantial_raw_counts: Dict[str, int] = {}
        self.substantial_raw_first_dup: Dict[str, int] = {}
        self.substantial_norm_counts: Dict[str, int] = {}
        self.substantial_norm_first_dup: Dict[str, int] = {}
        # Sliding window of recent non-empty lines `(start, raw_norm, norm, raw_was_dup, norm_was_dup, stems, novel)`
        self.recent_lines_win: List[Tuple[int, str, str, bool, bool, set, bool]] = []
        # Formal-answer non-list prose history `(start, stems, is_echo, match_cnt)` for
        # catching paraphrased paragraph loops (where 1-2 words change per cycle to evade exact match)
        self.formal_prose_win: List[Tuple[int, set, bool, int]] = []
        # Consecutive formal-answer prose lines sharing the exact same >=6-char opening prefix
        # (catches shrinking/mutating prefix spirals like `根据记忆库中的信息，严鸿逵/严洪逵/红逵/洪是严`)
        self.formal_prefix_key: str = ""
        self.formal_prefix_win: List[Tuple[int, set, str]] = []
        self.triggered = False
        self.trim_chars = 0
        self.run_samples: List[str] = []

    def advance_boundary(self, n_chars: int = 0) -> None:
        """
        Flush any partial line and advance cursor across an injected UI/tool boundary
        (e.g. `<tool_response>` note) without treating the UI note as model output,
        while retaining `seen_items` and `substantial_*_counts` so post-tool echoes of
        pre-tool paragraphs are still caught cleanly.
        """
        if self.line_buf:
            if not self.triggered and self._complete_line(self.line_buf, self.line_start):
                self.triggered = True
                self.trim_chars = max(0, self.pos - self.run_start)
            self.line_buf = ""
        self.pos += max(0, int(n_chars))
        self.line_start = self.pos
        self.prev_norm = ""
        self.consec_same = 0
        self._reset_all_runs()

    def _reset_run(self) -> None:
        self.run = 0
        self.run_dups = 0
        self.run_samples = []

    def _reset_all_runs(self) -> None:
        self._reset_run()
        self.total_short_run = 0
        self.tiny_frag_run = 0
        self.item_win.clear()

    def _complete_line(self, line: str, start: int) -> bool:
        st = line.strip()
        if st.startswith("```"):
            self.in_fence = not self.in_fence
            self._reset_all_runs()
            self.formal_prefix_key = ""
            self.formal_prefix_win.clear()
            self.prev_norm = ""
            self.consec_same = 0
            return False
        if self.in_fence or not st:
            return False
        stems = _loop_guard_stems(st)
        if not stems:
            # Pure punctuation / separators / numbers: neutral, neither extends nor breaks a run
            return False
        m_item = _LOOP_GUARD_ITEM_RE.match(st)
        body = st[m_item.end() :] if m_item else st
        is_item = bool(m_item) or bool(_LOOP_GUARD_BARE_RE.match(st))
        norm = _LOOP_GUARD_NORM_RE.sub("", body).lower()

        # 0) Immediate consecutive identical normalized line breaker
        consec_limit = 4 if self.allow_unique_long_list else 3
        if len(norm) >= 4 and norm == self.prev_norm:
            self.consec_same += 1
            if self.consec_same >= consec_limit:
                self.run_start = self.consec_same_start
                if body.strip() and len(self.run_samples) < 6:
                    self.run_samples.append(body.strip())
                return True
        else:
            self.prev_norm = norm
            self.consec_same = 1
            self.consec_same_start = start

        was_dup = bool(norm and norm in self.seen_items)
        new_stems = stems - self.seen_stems
        novel = bool(new_stems)
        high_reuse = (len(stems) >= 4) and (
            (len(stems) - len(new_stems)) / float(len(stems)) >= 0.80
        )
        self.seen_stems |= stems
        if norm:
            self.seen_items.add(norm)

        # 0b) Non-adjacent multi-line / paragraph-level cycle detector (survives interleaved
        #     prose headers + long numbered lines that previously reset `item_win` every cycle!).
        #     Uses exact whitespace-folded raw line (`raw_norm`, keeping list indices like `1.` vs `5.`)
        #     so legitimate monotonically numbered lists never false-trigger.
        raw_norm = re.sub(r"\s+", " ", st).lower()
        is_substantial = len(raw_norm) >= 18 and len(stems) >= 4
        raw_cnt = 0
        norm_cnt = 0
        if is_substantial:
            raw_cnt = self.substantial_raw_counts.get(raw_norm, 0) + 1
            self.substantial_raw_counts[raw_norm] = raw_cnt
            if raw_cnt == 2 and raw_norm not in self.substantial_raw_first_dup:
                self.substantial_raw_first_dup[raw_norm] = start
            if len(norm) >= 18:
                norm_cnt = self.substantial_norm_counts.get(norm, 0) + 1
                self.substantial_norm_counts[norm] = norm_cnt
                if norm_cnt == 2 and norm not in self.substantial_norm_first_dup:
                    self.substantial_norm_first_dup[norm] = start
            self.recent_lines_win.append(
                (start, raw_norm, norm, raw_cnt >= 2, norm_cnt >= 2, stems, high_reuse)
            )
            if len(self.recent_lines_win) > 16:
                self.recent_lines_win.pop(0)

            if not self.allow_unique_long_list:
                # Thinking mode: catch multi-line repeating paragraph blocks by rep #3!
                win12 = self.recent_lines_win[-12:]
                raw_dup_distinct = len({x[1] for x in win12 if x[3]})
                if (raw_cnt >= 3 and raw_dup_distinct >= 2) or (
                    raw_cnt >= 4 and len(raw_norm) >= 24
                ):
                    dup_starts = [x[0] for x in win12 if x[3]]
                    self.run_start = (
                        min(dup_starts)
                        if dup_starts
                        else self.substantial_raw_first_dup.get(raw_norm, start)
                    )
                    self.run = max(self.run, raw_cnt)
                    self.run_dups = max(self.run_dups, raw_cnt - 1)
                    self.run_samples = [x[1][:64] for x in win12 if x[3]][:6]
                    return True
                # Also catch incrementing-number repeating blocks on rep #4 (`norm_cnt >= 4`)
                if norm_cnt >= 4 and len(self.recent_lines_win) >= 10:
                    win10 = self.recent_lines_win[-10:]
                    n_dups = sum(1 for x in win10 if x[4])
                    n_uniq = len({x[2] for x in win10})
                    if n_dups >= 7 and n_uniq <= 5:
                        dup_starts = [x[0] for x in win10 if x[4]]
                        self.run_start = (
                            min(dup_starts)
                            if dup_starts
                            else self.substantial_norm_first_dup.get(norm, start)
                        )
                        self.run = max(self.run, norm_cnt)
                        self.run_dups = max(self.run_dups, n_dups)
                        self.run_samples = [x[1][:64] for x in win10 if x[4]][:6]
                        return True
                # Catch paraphrased semantic-loop numbered sections in `<think>`
                # (e.g., items 7..15 tweaking headings while recycling >=80% of the same stems)
                if len(self.recent_lines_win) >= 14:
                    win14 = self.recent_lines_win[-14:]
                    reused_14 = sum(1 for x in win14 if x[6])
                    if reused_14 >= 10:
                        all_stems_14: set = set()
                        tot_mentions_14 = 0
                        for x in win14:
                            all_stems_14 |= x[5]
                            tot_mentions_14 += len(x[5])
                        stem_div_14 = len(all_stems_14) / float(max(1, tot_mentions_14))
                        if stem_div_14 <= 0.34:
                            r_starts = [x[0] for x in win14 if x[6]]
                            self.run_start = min(r_starts) if r_starts else win14[0][0]
                            self.run = max(self.run, reused_14)
                            self.run_dups = max(self.run_dups, reused_14)
                            self.run_samples = [x[1][:64] for x in win14 if x[6]][:6]
                            return True
            else:
                # Formal answer mode:
                # 1) Exact long-line block repetition (>=4x)
                if len(raw_norm) >= 24 and raw_cnt >= 4 and len(self.recent_lines_win) >= 10:
                    win10 = self.recent_lines_win[-10:]
                    r_dups = sum(1 for x in win10 if x[3])
                    r_uniq = len({x[1] for x in win10})
                    if r_dups >= 7 and r_uniq <= 5:
                        dup_starts = [x[0] for x in win10 if x[3]]
                        self.run_start = min(dup_starts) if dup_starts else start
                        self.run = max(self.run, raw_cnt)
                        self.run_dups = max(self.run_dups, r_dups)
                        self.run_samples = [x[1][:64] for x in win10 if x[3]][:6]
                        return True

        # 0c) Formal-answer paraphrased / shrinking-prefix prose loop detector
        #     (runs for non-list, non-heading, non-table prose lines down to 12 chars so
        #     short mutating/shrinking lines like `根据记忆库中的信息，洪逵是严洪逵的后代。`
        #     never slip below the `is_substantial` length floor!)
        if self.allow_unique_long_list:
            if not is_item and not st.startswith(("#", "|")) and len(raw_norm) >= 12 and len(stems) >= 3:
                matches = 0
                first_match_start = start
                for p_start, p_st, _, _ in self.formal_prose_win[-20:]:
                    inter = len(stems & p_st)
                    if inter == 0:
                        continue
                    jacc = inter / float(len(stems | p_st))
                    min_s = min(len(stems), len(p_st))
                    cont = inter / float(min_s)
                    if (
                        jacc >= 0.50
                        or (min_s >= 5 and cont >= 0.72)
                        or (min_s >= 3 and cont >= 0.80 and jacc >= 0.42)
                    ):
                        matches += 1
                        if matches == 1:
                            first_match_start = p_start
                self.formal_prose_win.append((start, stems, matches >= 1, matches))
                if len(self.formal_prose_win) > 24:
                    self.formal_prose_win.pop(0)
                if len(raw_norm) >= 48 and matches >= 3:
                    self.run_start = start
                    self.run = max(self.run, matches + 1)
                    self.run_dups = max(self.run_dups, matches)
                    self.run_samples = [raw_norm[:64]]
                    return True
                if len(self.formal_prose_win) >= 8:
                    w8 = self.formal_prose_win[-8:]
                    echo8 = sum(1 for x in w8 if x[2])
                    max_m = max(x[3] for x in w8)
                    if echo8 >= 6 and max_m >= 2:
                        u_st: set = set()
                        tot_m = 0
                        for x in w8:
                            u_st |= x[1]
                            tot_m += len(x[1])
                        if len(u_st) / float(max(1, tot_m)) <= 0.38:
                            e_starts = [x[0] for x in w8 if x[2]]
                            self.run_start = min(e_starts) if e_starts else first_match_start
                            self.run = max(self.run, echo8)
                            self.run_dups = max(self.run_dups, echo8)
                            self.run_samples = [raw_norm[:64]]
                            return True
                # Consecutive shared-opening-prefix shrinking/mutating spiral check
                pref6 = norm[:6] if len(norm) >= 8 else ""
                if pref6 and pref6 == self.formal_prefix_key:
                    self.formal_prefix_win.append((start, stems, raw_norm))
                    if len(self.formal_prefix_win) >= 5:
                        w5 = self.formal_prefix_win[-5:]
                        u_p: set = set()
                        tot_p = 0
                        for _, p_s, _ in w5:
                            u_p |= p_s
                            tot_p += len(p_s)
                        if len(u_p) / float(max(1, tot_p)) <= 0.45:
                            self.run_start = w5[1][0]
                            self.run = max(self.run, len(self.formal_prefix_win))
                            self.run_dups = max(self.run_dups, len(self.formal_prefix_win) - 1)
                            self.run_samples = [x[2][:64] for x in w5]
                            return True
                elif pref6:
                    self.formal_prefix_key = pref6
                    self.formal_prefix_win = [(start, stems, raw_norm)]
                else:
                    self.formal_prefix_key = ""
                    self.formal_prefix_win.clear()
            else:
                self.formal_prefix_key = ""
                self.formal_prefix_win.clear()

        if not is_item or len(norm) > self.max_item_chars:
            self._reset_all_runs()
            return False

        # Extract leading head token of list item (e.g. `可` from `**可** - 守`)
        head_tok = norm[:2] if len(norm) >= 2 and norm[0].isascii() else (norm[:1] if norm else "")
        if len(norm) <= 28:
            if self.total_short_run == 0:
                self.total_short_start = start
            self.total_short_run += 1
        else:
            self.total_short_run = 0

        if len(norm) <= 6:
            if self.tiny_frag_run == 0:
                self.tiny_frag_start = start
            self.tiny_frag_run += 1
        else:
            self.tiny_frag_run = 0

        # Track sliding short-bullet window (survives stray single novel words injected mid-loop!)
        self.item_win.append((start, norm, stems, was_dup, novel, head_tok))
        if len(self.item_win) > 20:
            self.item_win.pop(0)

        # 1) Ultra-short fragment run breaker (e.g. `189. **可** - 可 / 190. **可** - 法 / ...`)
        if self.tiny_frag_run >= self.max_tiny_frag_run:
            if self.allow_unique_long_list:
                # In formal answers, only trip if items actually repeat/lack diversity (or extreme runaway >=48)
                t_win = self.item_win[-16:]
                t_dups = sum(1 for x in t_win if x[3] or not x[4])
                if self.tiny_frag_run >= 48 or (len(t_win) >= 10 and t_dups >= int(len(t_win) * 0.5)):
                    self.run_start = self.tiny_frag_start
                    self.run = max(self.run, self.tiny_frag_run)
                    self.run_samples = [x[1] for x in self.item_win[-6:]]
                    return True
            else:
                self.run_start = self.tiny_frag_start
                self.run = max(self.run, self.tiny_frag_run)
                self.run_samples = [x[1] for x in self.item_win[-6:]]
                return True

        # 2) Same-head fragment cluster breaker (`>= 5` items in last 10 sharing same 1st char & `len <= 10`)
        #    In formal answers (`allow_unique_long_list`), allow unique same-prefix enumerations
        #    (e.g. `青绿 / 青灰 / 青白 / 青碧 / 青黛`); only trip if heavily duplicated!
        if len(self.item_win) >= 8:
            tail10 = self.item_win[-10:]
            short10 = [x for x in tail10 if len(x[1]) <= 10 and x[5]]
            min_head_c = 8 if self.allow_unique_long_list else 5
            if len(short10) >= min_head_c:
                h_cnts: Dict[str, int] = {}
                for x in short10:
                    h_cnts[x[5]] = h_cnts.get(x[5], 0) + 1
                top_h, top_c = max(h_cnts.items(), key=lambda kv: kv[1])
                if top_c >= min_head_c:
                    same_h_items = [x for x in short10 if x[5] == top_h]
                    uniq_h = len({x[1] for x in same_h_items})
                    if not self.allow_unique_long_list or uniq_h <= max(2, len(same_h_items) // 2):
                        first_h = same_h_items[0][0]
                        self.run_start = first_h
                        self.run = max(self.run, top_c)
                        self.run_samples = [x[1] for x in same_h_items[:6]]
                        return True

        # 3) Runaway numbered/bullet short-item overflow cap (stops 194-item runaway lists!)
        if self.total_short_run >= self.max_total_short_items:
            if self.allow_unique_long_list:
                w_dups = sum(1 for x in self.item_win if x[3])
                if self.total_short_run >= max(240, self.max_total_short_items * 2) or w_dups >= 5:
                    self.run_start = self.item_win[0][0] if self.item_win else self.total_short_start
                    self.run = max(self.run, self.total_short_run)
                    self.run_samples = [x[1] for x in self.item_win[-6:]]
                    return True
            else:
                self.run_start = self.item_win[0][0] if self.item_win else self.total_short_start
                self.run = max(self.run, self.total_short_run)
                self.run_samples = [x[1] for x in self.item_win[-6:]]
                return True

        if len(self.item_win) >= 14:
            win_len = len(self.item_win)
            win_dups = sum(1 for x in self.item_win if x[3])
            win_non_novel = sum(1 for x in self.item_win if not x[4])
            uniq_norms = len({x[1] for x in self.item_win if x[1]})
            all_win_stems: set = set()
            tot_stem_mentions = 0
            for _, _, st_s, _, _, _ in self.item_win:
                all_win_stems |= st_s
                tot_stem_mentions += len(st_s)
            stem_div = len(all_win_stems) / float(max(1, tot_stem_mentions))
            if self.allow_unique_long_list:
                hit_win = (win_dups >= 7 and uniq_norms <= win_len - 6) or (
                    win_non_novel >= 16 and stem_div <= 0.25 and uniq_norms <= win_len - 4
                )
            else:
                hit_win = (win_dups >= 5 and uniq_norms <= win_len - 4) or (
                    win_non_novel >= 10 and stem_div <= 0.45
                )
            if hit_win:
                # Trim from the first duplicate / non-novel entry in the degenerate window
                first_bad = next(
                    (x[0] for x in self.item_win if (x[3] or not x[4])),
                    self.item_win[0][0],
                )
                self.run_start = first_bad
                self.run = max(self.run, win_len)
                self.run_dups = max(self.run_dups, win_dups)
                if not self.run_samples:
                    self.run_samples = [x[1] for x in self.item_win[:6]]
                return True

        if novel:
            self._reset_run()
            return False
        if self.run == 0:
            self.run_start = start
        self.run += 1
        if was_dup:
            self.run_dups += 1
        if len(self.run_samples) < 6:
            self.run_samples.append(body.strip())
        if self.allow_unique_long_list:
            return self.run >= max(self.dup_run, 14) and self.run_dups >= 6
        return (self.run >= self.dup_run and self.run_dups >= self.min_dups) or (
            self.run >= self.hard_run
        )

    def feed(self, piece: str) -> bool:
        if self.triggered or not piece:
            return self.triggered
        for ch in piece:
            self.pos += 1
            if ch == "\n":
                if self._complete_line(self.line_buf, self.line_start):
                    self.triggered = True
                self.line_buf = ""
                self.line_start = self.pos
            else:
                self.line_buf += ch
        if self.triggered:
            self.trim_chars = max(0, self.pos - self.run_start)
        return self.triggered

    def report(self) -> dict:
        return {
            "triggered": self.triggered,
            "run_lines": self.run,
            "duplicate_lines": self.run_dups,
            "trimmed_chars": self.trim_chars,
            "samples": list(self.run_samples),
        }
