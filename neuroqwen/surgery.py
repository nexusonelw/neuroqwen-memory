"""
Phase-Coherent Persistent Synaptic **Substrate** (`BioBrainEngine`).

This is the v9 base layer, not an engine in its own right. `SubconsciousEngramEngine`
in :mod:`engram_v9` owns all memory behaviour — ingest, recall, consolidation,
chat — and borrows 27 low-level capabilities from here through `self.brain`:

  * the loaded MLX model, its tokenizer and context window
  * the surgical graft itself: every linear-attention layer wrapped in
    `PersistentGatedDeltaNet` and every full-attention layer in
    `PersistentSynapticAttention` / `PersistentGemma4Attention` /
    `PersistentStandardAttention`, plus the resulting layer index lists
  * the cortical boundary embeddings (`_header_ids` / `_footer_ids`)
  * the chat prompt template and live circadian clock messages
  * the Qwen3.5-native and generic anti-loop `LogitsProcessor` factories
  * the plasticity-suspension context manager

The v8 business layer that used to live here — `implant_memory`, `delete_memory`,
`ingest_external_data*`, `consolidate_sleep`, `chat`/`stream_chat`,
`save_brain`/`load_brain` and the `MultiLobeMixin` lobe directory manager — is gone;
v9 reimplements all of it on top of its own cortical synaptic field and SQLite vault.

This file is generated from the legacy dual-engine `surgery.py` by
``tools/slim_surgery.py``, which keeps only the transitive closure of what v9
actually reaches for (verified by ``tests/test_port_integrity.py``).
"""

from __future__ import annotations

import contextlib
import datetime
import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import mlx.core as mx
from mlx_lm import load

from .layers import (
    PersistentGatedDeltaNet,
    PersistentGemma4Attention,
    PersistentStandardAttention,
    PersistentSynapticAttention,
)
from .platform_compat import active_memory_bytes, clear_cache, set_cache_limit
from .salience import AutonomousPlasticityMonitor


WEEKDAY_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

EXEMPT_BOILERPLATE_TOKENS = frozenset(
    {
        "http", "https", "www", "github", "com", "org", "io", "net", "ai", "dev", "cn",
        "blob", "main", "master", "tree", "linux", "do", "topic", "post", "html", "md",
        "readme", "code", "api", "web", "app", "cli",
        "的", "了", "是", "在", "和", "与", "或", "及", "等", "中", "对", "为", "有", "无",
        "可", "能", "将", "把", "从", "到", "按", "用", "以", "于",
        "支持", "用于", "基于", "提供", "实现", "项目", "工具", "本地", "模型", "运行",
        "开源", "在线", "平台", "记录", "地址", "链接", "相关", "系统", "管理", "服务",
    }
)

CORTICAL_HEADER_TEXT = (
    "<|im_start|>user\n"
    "以下是你长期记忆中按时间先后排列的真实记录（每条均带有精确的[记录时间]；"
    "若同一事项在不同时间发生变更，以时间戳最晚的最新记录为准，同时可回答历史演变时间）：\n"
)
CORTICAL_FOOTER_TEXT = (
    "<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    "明白，以上带时间戳的长期记忆我已全部按时间轴牢记，随时结合当前时间为您准确作答。<|im_end|>\n"
)


def format_episodic_timestamp(ts: float) -> str:
    dt = datetime.datetime.fromtimestamp(ts).astimezone()
    wd = WEEKDAY_CN[dt.weekday()]
    return f"{dt.strftime('%Y-%m-%d %H:%M:%S')} {wd}"


def format_relative_age(ts: float, now_ts: Optional[float] = None) -> str:
    """Ebbinghaus-style freshness label. Imported lazily by `engram_v9.get_status`."""
    now = now_ts if now_ts is not None else time.time()
    diff = max(0.0, now - ts)
    if diff < 60:
        return f"{int(diff)}秒前"
    if diff < 3600:
        return f"{int(diff // 60)}分钟前"
    if diff < 86400:
        return f"{diff / 3600:.1f}小时前"
    return f"{diff / 86400:.1f}天前"


class ContextLengthExceededError(ValueError):
    pass


class BioBrainEngine:
    """
    Time-aware persistent synaptic substrate: a loaded MLX causal LM whose attention
    layers have been surgically replaced with persistent-synapse variants.

    Holds no memories of its own. `SubconsciousEngramEngine` drives it.
    """

    QUANT_GROUP_SIZE = 64
    QUANT_BITS = 4
    CONSOLIDATE_CHUNK_SIZE = 1024
    REPLAY_CHUNK_SIZE = 1024
    EPISODE_GAP_SECONDS = 15.0

    # Qwen3.5-specific native `<tool_call>` schema so memory recall uses the model's
    # RL-trained role boundary (`<tool_call>` / `<|im_start|>user <tool_response>`)
    # instead of injecting pseudo-bracket logs inside `<think>`.
    QWEN35_MEMORY_TOOLS: List[Dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "recall_memory",
                "description": (
                    "从用户当前已选中的专属长期记忆库中按线索词唤醒高相关记忆片段。"
                    "当用户提及「这个项目」「文档」「书中」「之前的记录」等指代，或已挂载记忆缺少关键事实、具体细节或章节时，请直接调用本工具检索，切勿反问用户项目或文件名称。"
                    "调用后 tool_response 会直接返回高相关记忆片段（或在超长上下文时返回 KV 记忆池索引锚点），收到后请立即依据返回内容继续推演并给出完整回答。"
                    "若问题属通用常识或闲聊，或当前记忆已足够回答，请直接作答，不要调用。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "queries": {
                            "type": "string",
                            "description": "具体检索主题或线索词，多个线索用 | 分隔，例如：项目架构 编程语言 框架 | 配置文件",
                        }
                    },
                    "required": ["queries"],
                },
            },
        }
    ]

    CHAT_PREFILL_STEP_SIZE = 512

    # Splash 1.7.7 `kQwenDraftVocabulary` active vocabulary subset for 248,320-row Qwen models:
    # Leading 148,288 rows (English, code, and CJK 95,726..148,274) + trailing 320 rows
    # (chat, tool, and thinking special tokens) = 59.8% of lm_head rows covering 99.98% of tokens.
    QWEN_DRAFT_VOCAB_HEAD = 148288
    QWEN_DRAFT_VOCAB_TAIL = 320
    QWEN_FULL_VOCAB_FLOOR = 248000

    def __init__(self, model_path: str, lobe_dir: Optional[str | Path] = None):
        # Cap MLX free buffer pool at 128 MB (default is 64 GB!) so freed Metal
        # buffers are immediately reclaimed instead of ballooning Unified Memory.
        # No-op under the CPU backend, where the system allocator owns reclamation.
        set_cache_limit(128 * 1024 * 1024)
        self.model_path = str(model_path)
        # Kept purely so v9 can report where its state lives; this class no longer
        # reads or writes anything under it (the v8 lobe directory manager is gone).
        self.lobe_dir = Path(lobe_dir) if lobe_dir else None

        initial_active_bytes = active_memory_bytes()
        t0 = time.perf_counter()
        self.model, self.tokenizer = load(self.model_path)
        self.load_seconds = time.perf_counter() - t0

        self.salience_monitor = AutonomousPlasticityMonitor()
        self._tok_penalize_cache: Dict[int, bool] = {}

        # v9 flips these two to invalidate any previously mounted field before it
        # mounts its own working pool. Previously supplied by MultiLobeMixin.
        self._mounted_single_lobe: Optional[str] = None
        self._mounted_combo_key: str = ""

        self._perform_surgical_graft()
        self._init_cortical_boundary_embeddings()
        self.context_window_tokens = self._read_context_window()
        self.base_model_memory_bytes = max(0, active_memory_bytes() - initial_active_bytes)
        clear_cache()

    @property
    def causal_lm(self):
        return (
            self.model.language_model
            if hasattr(self.model, "language_model")
            else self.model
        )

    @property
    def text_model(self):
        return self.causal_lm.model

    def _perform_surgical_graft(self) -> None:
        tm = self.text_model
        self.gdn_layer_indices: List[int] = []
        self.fa_layer_indices: List[int] = []
        self.shared_fa_layer_indices: List[int] = []

        if tm.layers and hasattr(tm.layers[0], "is_linear"):
            self.model_family = "qwen3_5"
            for idx, layer in enumerate(tm.layers):
                if layer.is_linear:
                    layer.linear_attn = PersistentGatedDeltaNet(
                        layer.linear_attn, layer_idx=idx
                    )
                    self.gdn_layer_indices.append(idx)
                else:
                    layer.self_attn = PersistentSynapticAttention(
                        layer.self_attn, layer_idx=idx
                    )
                    self.fa_layer_indices.append(idx)
        elif hasattr(tm, "previous_kvs") and tm.layers and hasattr(tm.layers[0], "layer_type"):
            self.model_family = "gemma4"
            for idx, layer in enumerate(tm.layers):
                if layer.layer_type == "full_attention" and getattr(
                    layer.self_attn, "has_kv", True
                ):
                    layer.self_attn = PersistentGemma4Attention(
                        layer.self_attn, layer_idx=idx
                    )
                    self.fa_layer_indices.append(idx)
            for idx, layer in enumerate(tm.layers):
                if layer.layer_type == "full_attention" and not getattr(
                    layer.self_attn, "has_kv", True
                ):
                    src_idx = int(tm.previous_kvs[idx])
                    src_mod = tm.layers[src_idx].self_attn
                    layer.self_attn = PersistentGemma4Attention(
                        layer.self_attn,
                        layer_idx=idx,
                        kv_source=src_mod if isinstance(src_mod, PersistentGemma4Attention) else None,
                    )
                    self.shared_fa_layer_indices.append(idx)
        else:
            self.model_family = "standard_fa"
            ltypes = getattr(tm, "layer_types", None)
            for idx, layer in enumerate(tm.layers):
                if ltypes and idx < len(ltypes) and ltypes[idx] != "full_attention":
                    continue
                layer.self_attn = PersistentStandardAttention(
                    layer.self_attn, layer_idx=idx
                )
                self.fa_layer_indices.append(idx)

    def _init_cortical_boundary_embeddings(self) -> None:
        tm = self.text_model
        if self.model_family == "qwen3_5":
            h_txt = CORTICAL_HEADER_TEXT
            f_txt = CORTICAL_FOOTER_TEXT
        else:
            marker = "__NEURO_CORTICAL_SPLIT_MARKER__"
            hdr_intro = (
                "以下是你长期记忆中按时间先后排列的真实记录（每条均带有精确的[记录时间]；"
                "若同一事项在不同时间发生变更，以时间戳最晚的最新记录为准，同时可回答历史演变时间）：\n"
            )
            ack = "明白，以上带时间戳的长期记忆我已全部按时间轴牢记，随时结合当前时间为您准确作答。"
            tpl_msgs = [
                {"role": "user", "content": f"{hdr_intro}{marker}"},
                {"role": "assistant", "content": ack},
            ]
            try:
                rendered = self.tokenizer.apply_chat_template(
                    tpl_msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
            except TypeError:
                rendered = self.tokenizer.apply_chat_template(
                    tpl_msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            if marker in rendered:
                h_txt, f_txt = rendered.split(marker, 1)
            else:
                h_txt, f_txt = CORTICAL_HEADER_TEXT, CORTICAL_FOOTER_TEXT

        h_ids = self.tokenizer.encode(h_txt, add_special_tokens=False)
        f_ids = self.tokenizer.encode(f_txt, add_special_tokens=False)
        self._header_ids: List[int] = list(h_ids)
        self._footer_ids: List[int] = list(f_ids)
        self._header_emb = mx.contiguous(
            tm.embed_tokens(mx.array([h_ids], dtype=mx.int32)).astype(mx.bfloat16)
        )
        self._footer_emb = mx.contiguous(
            tm.embed_tokens(mx.array([f_ids], dtype=mx.int32)).astype(mx.bfloat16)
        )
        mx.eval(self._header_emb, self._footer_emb)

    def _read_context_window(self) -> Optional[int]:
        config_path = Path(self.model_path) / "config.json"
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(config, dict):
            return None
        for section in (config.get("text_config"), config):
            if isinstance(section, dict):
                for key in ("max_position_embeddings", "max_seq_len", "context_length"):
                    value = section.get(key)
                    if type(value) is int and value > 0:
                        return value
        return None

    def format_chat_prompt(
        self,
        msgs: List[Dict[str, str]],
        enable_thinking: bool = False,
        thinking_level: str = "medium",
        allow_focus_gaze: bool = True,
        enable_prompt_injection: bool = True,
        reserved_tokens: int = 0,
    ) -> str:
        def render(messages: List[Dict[str, str]]) -> str:
            return self._render_chat_prompt(
                messages,
                enable_thinking,
                thinking_level,
                allow_focus_gaze,
                enable_prompt_injection=enable_prompt_injection,
            )

        prompt = render(msgs)
        if not reserved_tokens or self.context_window_tokens is None:
            return prompt
        limit = self.context_window_tokens - reserved_tokens
        if len(self.tokenizer.encode(prompt, add_special_tokens=False)) <= limit:
            return prompt

        first_turn = next(
            (i for i, msg in enumerate(msgs) if msg["role"] != "system"), len(msgs)
        )
        system = msgs[:first_turn]
        turns = [
            i for i in range(first_turn + 1, len(msgs)) if msgs[i]["role"] == "user"
        ]
        # Keep system instructions and the current user message, and drop older
        # turns as units so the model template never starts on an orphan reply.
        best = None
        lo, hi = 0, len(turns)
        while lo < hi:
            mid = (lo + hi) // 2
            candidate = render([*system, *msgs[turns[mid]:]])
            if len(self.tokenizer.encode(candidate, add_special_tokens=False)) <= limit:
                best = candidate
                hi = mid
            else:
                lo = mid + 1
        if best is None:
            raise ContextLengthExceededError(
                f"当前消息和生成预算超出模型的 {self.context_window_tokens:,} Token 上下文窗口。"
            )
        return best

    def _render_chat_prompt(
        self,
        msgs: List[Dict[str, str]],
        enable_thinking: bool,
        thinking_level: str,
        allow_focus_gaze: bool,
        enable_prompt_injection: bool = True,
    ) -> str:
        """
        Render `msgs` with the model's native chat template while keeping `<bos>`,
        system-turn placement, and `reasoning_effort` (`low` / `medium` / `xhigh`)
        100% phase-coherent when persistent synapses are mounted.
        """
        lvl = (thinking_level or "").strip().lower()
        if lvl == "off":
            eff_think = False
        elif lvl in ("low", "medium", "high", "xhigh"):
            eff_think = True
        else:
            eff_think = bool(enable_thinking)
            lvl = "medium" if eff_think else "off"

        jinja_effort = {
            "low": "low",
            "medium": "medium",
            "high": "xhigh",
            "xhigh": "xhigh",
        }.get(lvl, "medium")

        eff_msgs = [dict(m) for m in msgs]
        use_qwen35_tools = bool(
            self.model_family == "qwen3_5" and eff_think and allow_focus_gaze
        )
        if eff_think and eff_msgs and enable_prompt_injection:
            if use_qwen35_tools:
                # Qwen3.5 native `<tool_call>` adaptation: NEVER inject legacy `【意识追索】`
                # bracket-tag prose into `<think>`; rely on native `tools` role isolation!
                q35_hint = {
                    "low": "\n简短核验关键事实后给出完整详细的正式回答。",
                    "medium": "",
                    "high": "\n请结合已挂载记忆全面核验关键细节；若发现缺失关键事实或章节，可调用 recall_memory 工具补充，信息充足后给出详尽、结构化、内容充实的正式回答。",
                    "xhigh": "\n请结合已挂载记忆全面核验关键细节；若发现缺失关键事实或章节，可调用 recall_memory 工具补充，信息充足后给出详尽、结构化、内容充实的正式回答。",
                }.get(lvl, "")
                if q35_hint:
                    if eff_msgs[0].get("role") == "system":
                        eff_msgs[0]["content"] = f"{eff_msgs[0]['content']}{q35_hint}"
                    else:
                        eff_msgs.insert(0, {"role": "system", "content": q35_hint.strip()})
            else:
                sys_existing = (
                    str(eff_msgs[0].get("content", ""))
                    if eff_msgs[0].get("role") == "system"
                    else ""
                )
                if allow_focus_gaze and "【意识追索" not in sys_existing:
                    consciousness_proto = (
                        "\n思考阶段请直奔要点、切勿反复确认或复述规则。"
                        "若当前记忆缺少关键条文或事实，可另起一行输出【意识追索: 要查的具体词】"
                        "（例：【意识追索: 产品保修期 | 退换货条件】，最多2次）等待补注；"
                        "若记忆已包含或收到补注回执，结束思考并给出详尽、结构化、内容充实的正式回答。"
                    )
                elif allow_focus_gaze:
                    consciousness_proto = "\n思考阶段请直奔要点，勿复述规则；正式回答须充分展开、详尽清晰。"
                else:
                    consciousness_proto = ""
                depth_hint = {
                    "low": f"{consciousness_proto}\n快速核验后给出完整详细的正式回答。",
                    "medium": consciousness_proto,
                    "high": f"{consciousness_proto}\n深入核验关键细节后，给出全面、详尽、结构化的正式回答。",
                    "xhigh": f"{consciousness_proto}\n深入核验关键细节后，给出全面、详尽、结构化的正式回答。",
                }.get(lvl, consciousness_proto)
                if depth_hint and depth_hint.strip():
                    if eff_msgs[0].get("role") == "system":
                        eff_msgs[0]["content"] = f"{eff_msgs[0]['content']}{depth_hint}"
                    else:
                        eff_msgs.insert(0, {"role": "system", "content": depth_hint.strip()})

        has_syn = self.total_synaptic_slots > 0
        if (
            self.model_family == "gemma4"
            and has_syn
            and not eff_think
            and len(eff_msgs) >= 2
            and eff_msgs[0].get("role") == "system"
            and eff_msgs[1].get("role") == "user"
        ):
            # Persistent KV already holds turn 0 (`<bos><|turn>user...<turn|>\n<|turn>model...`);
            # fold system clock into first session user turn so Gemma 4 sees clean user/model turns!
            sys_txt = eff_msgs[0]["content"]
            eff_msgs = [
                {"role": "user", "content": f"【系统指令与时间：{sys_txt}】\n\n{eff_msgs[1]['content']}"},
                *eff_msgs[2:],
            ]

        tpl_kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": eff_think,
        }
        if use_qwen35_tools:
            tpl_kwargs["tools"] = self.QWEN35_MEMORY_TOOLS

        try:
            prompt = self.tokenizer.apply_chat_template(
                eff_msgs,
                reasoning_effort=jinja_effort,
                **tpl_kwargs,
            )
        except Exception:
            try:
                prompt = self.tokenizer.apply_chat_template(
                    eff_msgs,
                    **tpl_kwargs,
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    eff_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )

        if self.model_family == "gemma4" and has_syn and prompt.startswith("<bos>"):
            prompt = prompt[len("<bos>") :]
        if (
            not eff_think
            and getattr(self.causal_lm, "model_type", "") == "gpt_oss"
            and prompt.rstrip().endswith("<|start|>assistant")
        ):
            prompt = prompt.rstrip() + "<|channel|>final<|message|>"
        return prompt

    def release_gpu_resources(self) -> None:
        """Strictly free all MLX model & persistent synaptic buffers before hot-switching."""
        try:
            if getattr(self, "model", None) is not None:
                tm = self.text_model
                for idx in getattr(self, "gdn_layer_indices", []):
                    tm.layers[idx].linear_attn.clear_persistent()
                for idx in getattr(self, "fa_layer_indices", []):
                    tm.layers[idx].self_attn.clear_persistent()
                for idx in getattr(self, "shared_fa_layer_indices", []):
                    object.__setattr__(tm.layers[idx].self_attn, "_kv_source", None)
        except Exception:
            pass
        self._header_emb = None  # type: ignore[assignment]
        self._footer_emb = None  # type: ignore[assignment]
        self.model = None  # type: ignore[assignment]
        self.tokenizer = None  # type: ignore[assignment]
        gc.collect()
        clear_cache()


    def _fast_batch_encode(self, texts: List[str]) -> List[List[int]]:
        """Multi-threaded Rust batch tokenizer (~50x faster than Python loop on 2000+ chunks)."""
        if not texts:
            return []
        inner = getattr(self.tokenizer, "_tokenizer", None)
        if inner is not None and callable(inner):
            try:
                out = inner(texts, add_special_tokens=False)
                if isinstance(out, dict) or hasattr(out, "__getitem__"):
                    return list(out["input_ids"])
            except Exception:
                pass
        return [self.tokenizer.encode(t, add_special_tokens=False) for t in texts]


    @contextlib.contextmanager
    def suspend_plasticity(self) -> Generator[None, None, None]:
        tm = self.text_model
        prev_gdn = {}
        prev_fa = {}
        for idx in self.gdn_layer_indices:
            gdn: PersistentGatedDeltaNet = tm.layers[idx].linear_attn
            prev_gdn[idx] = gdn.plasticity_enabled
            gdn.plasticity_enabled = False
        for idx in [*self.fa_layer_indices, *getattr(self, "shared_fa_layer_indices", [])]:
            fa: PersistentSynapticAttention = tm.layers[idx].self_attn
            prev_fa[idx] = fa.plasticity_enabled
            fa.plasticity_enabled = False
        try:
            yield
        finally:
            for idx, st in prev_gdn.items():
                tm.layers[idx].linear_attn.plasticity_enabled = st
            for idx, st in prev_fa.items():
                tm.layers[idx].self_attn.plasticity_enabled = st


    def build_circadian_messages(
        self,
        user_message: str,
        history: Optional[List[Dict[str, str]]] = None,
        has_unmounted_memory: Optional[bool] = None,
        force_mounted_style: bool = False,
        use_native_tool_recall: bool = False,
        enable_prompt_injection: bool = True,
        allow_recall_memory: bool = True,
    ) -> List[Dict[str, str]]:
        """
        Inject live Prefrontal Circadian Clock signal (`当前现实时间`) so the brain can
        reason over relative time deltas, age, schedules, and recency vs `[记录时间]`.
        When 0 memory slots are currently mounted (`total_synaptic_slots == 0`) and
        `has_unmounted_memory` is explicitly provided, inform the model honestly so it
        never hallucinates phantom memory ("根据记忆内容...") and instead triggers
        native `recall_memory` tool (Qwen3.5 thinking mode) or `【意识追索: ...】`
        or answers general questions directly.
        """
        msgs = []
        for previous in history or ():
            msg = dict(previous)
            reasoning = (msg.pop("reasoning_content", "") or "").strip()
            if enable_prompt_injection and msg["role"] == "assistant" and reasoning:
                # Native templates can discard prior <think> blocks. Include
                # the displayed reasoning as part of the previous reply.
                reasoning = re.sub(r"</?think>", "", reasoning)
                msg["content"] = f"【上一轮思考】\n{reasoning}\n【正式回答】\n{msg['content']}"
            msgs.append(msg)
        if not enable_prompt_injection:
            msgs.append({"role": "user", "content": user_message})
            return msgs

        now_str = format_episodic_timestamp(time.time())
        detail_rule = (
            "对于技术原理、项目实现、代码解析、资料分析或知识问答类问题，请给出全面、深入、结构化的详细解答"
            "（充分展开核心机制、关键文件/函数/参数或原文依据、完整流程、细节拆解与总结，篇幅尽量充实、建议不少于1000字，切勿一两百字草率收尾）；"
            "仅在简单打招呼或一句话闲聊时简短自然回复。"
        )
        if force_mounted_style or self.total_synaptic_slots > 0 or has_unmounted_memory is None:
            clock_sys = (
                f"当前时间：{now_str}。"
                "请严格依据记忆中的真实内容全面、准确、详尽地作答，切勿编造记忆中未提及的细节。"
                f"{detail_rule}"
            )
        elif has_unmounted_memory:
            if not allow_recall_memory:
                clock_sys = (
                    f"当前时间：{now_str}。"
                    "请严格依据已载入记忆或对话上下文如实、详尽地作答，切勿编造未提及的细节。"
                    f"{detail_rule}"
                )
            elif use_native_tool_recall:
                clock_sys = (
                    f"当前时间：{now_str}。"
                    "用户已选中专属长期记忆库，当前暂未自动载入具体片段。"
                    "若问题涉及「这个项目」「文档」「书里」或任何特定代码/资料/个人记录，切勿臆测也不要反问项目名称，请立即调用 recall_memory 工具检索后再作答；"
                    "若属通用常识或日常闲聊，则直接作答，无需调用工具。"
                    f"{detail_rule}"
                )
            else:
                clock_sys = (
                    f"当前时间：{now_str}。"
                    "尚未载入具体片段；若问题涉及特定项目或个人记录，切勿臆测，"
                    "请另起一行输出【意识追索: 要查的具体词】检索后再作答。"
                    f"{detail_rule}"
                )
        else:
            clock_sys = (
                f"当前时间：{now_str}。"
                "当前未载入特定参考资料，切勿假装看过资料；通用问题可直接详尽回答，缺少上下文时请直接说明。"
                f"{detail_rule}"
            )
        if any(msg["role"] in ("user", "assistant") for msg in msgs):
            clock_sys += (
                "\n当前对话的前文（包括可见的上一轮思考）已随消息提供。"
                "追问前文时先用这些消息；长期记忆库用于补充对话里没有的项目或资料。"
            )
        if msgs and msgs[0].get("role") == "system":
            msgs[0] = {
                "role": "system",
                "content": f"{clock_sys}\n{msgs[0]['content']}",
            }
        else:
            msgs.insert(0, {"role": "system", "content": clock_sys})
        msgs.append({"role": "user", "content": user_message})
        return msgs




    @contextlib.contextmanager
    def _boost_scratch_cache(self, mb: int = 512) -> Generator[None, None, None]:
        prev = set_cache_limit(mb * 1024 * 1024)
        try:
            yield
        finally:
            set_cache_limit(prev)
            clear_cache()



















    def _is_penalizable_token(self, tok_id: int) -> bool:
        """
        Return True for lexical/entity content tokens (e.g. repo names, proper nouns,
        specific words), while exempting Markdown syntax, punctuation, whitespace,
        digits, and common URL/Chinese grammatical boilerplate so long Markdown lists
        stay 100% fluent without ever looping on the same item.
        """
        cached = self._tok_penalize_cache.get(tok_id)
        if cached is not None:
            return cached
        s = self.tokenizer.decode([tok_id]).strip()
        if not s or not any(ch.isalnum() for ch in s):
            res = False
        elif s.isdigit() and len(s) <= 2:
            res = False
        elif s.lower() in EXEMPT_BOILERPLATE_TOKENS:
            res = False
        else:
            res = True
        self._tok_penalize_cache[tok_id] = res
        return res

    def _get_qwen35_special_tids(self) -> Dict[str, int]:
        cached = getattr(self, "_q35_special_tids", None)
        if cached is not None:
            return cached
        tids: Dict[str, int] = {}
        for tok_s in ("<tool_call>", "<tool_response>", "</tool_response>"):
            ids = self.tokenizer.encode(tok_s, add_special_tokens=False)
            if len(ids) == 1:
                tids[tok_s] = int(ids[0])
        self._q35_special_tids = tids
        return tids

    def _make_qwen35_native_processor(
        self,
        prompt_len: int,
        history_prefix: Optional[List[int]] = None,
        presence_penalty: float = 0.40,
        window_size: int = 256,
        ban_tool_call: bool = False,
        clause_ngram: int = 0,
    ):
        """
        Qwen3.5-native lightweight logits processor (replaces heavy 3-gram/5-gram hammers):
          1) Role-boundary safety: ALWAYS masks `<tool_response>` / `</tool_response>` so the
             assistant never hallucinates fake tool responses; when `ban_tool_call=True`
             (formal answer or post-quota final pass), masks `<tool_call>` with 0ms overhead.
          2) Official Qwen3.5-style gentle flat `presence_penalty` over a 256-token window
             for content tokens (no unbounded stacking that mutates table terms or forces EOS!).
          3) Tiny capped excess frequency damping ONLY when a content token repeats > 16 times
             inside 256 tokens (`<= 1.2` total).
          4) Exact raw-token 1/2/3/4-period consecutive cycle breaker (INCLUDING punctuation like `[`/`\n`)
             when an exact cycle repeats `>= 4` times back-to-back — zero punctuation blind spot!
          5) Optional long-clause N-gram loop damper (`clause_ngram > 0`, e.g. `10` in `<think>`,
             `14` in formal answers): blocks a 3rd verbatim copy of an `N`-token clause (and,
             in `<think>`, gently damps a 2nd verbatim copy of an 18-token full sentence) across
             the last 768 generated tokens, eliminating 60–150 token paragraph loops while leaving
             technical identifiers, Markdown, and ASCII borders 100% untouched!
        """
        clause_n = int(clause_ngram) if clause_ngram and int(clause_ngram) >= 6 else 0
        clause_win = 768 if clause_n > 0 else window_size
        hist_prefix: List[int] = [int(t) for t in (history_prefix or [])][-clause_win:]
        pres_pen = max(0.0, float(presence_penalty))
        sp_tids = self._get_qwen35_special_tids()
        banned_list: List[int] = []
        for k in ("<tool_response>", "</tool_response>"):
            if k in sp_tids:
                banned_list.append(sp_tids[k])
        if ban_tool_call and "<tool_call>" in sp_tids:
            banned_list.append(sp_tids["<tool_call>"])
        banned_mx = mx.array(banned_list, dtype=mx.int32) if banned_list else None

        border_tok_cache: Dict[int, bool] = {}

        def _is_border_tok(tid: int) -> bool:
            hit = border_tok_cache.get(tid)
            if hit is not None:
                return hit
            s = self.tokenizer.decode([tid])
            res = bool(s) and s.strip("─━═—–-=*_~|+┌┐└┘├┤┬┴┼│║ \t") == ""
            border_tok_cache[tid] = res
            return res

        def _processor(tokens: mx.array, logits: mx.array) -> mx.array:
            out_logits = logits
            if banned_mx is not None:
                out_logits = out_logits.at[:, banned_mx].subtract(
                    mx.array(1e4, dtype=out_logits.dtype)
                )
            n_new = 0 if tokens is None else int(tokens.size) - prompt_len
            if n_new <= 0 and not hist_prefix:
                return out_logits
            new_ids = tokens[prompt_len:][-clause_win:].tolist() if n_new > 0 else []
            full_ids = (hist_prefix + new_ids)[-clause_win:] if hist_prefix else new_ids
            gen_ids = full_ids[-window_size:]
            n_gen = len(gen_ids)
            if n_gen == 0:
                return out_logits

            pen_map: Dict[int, float] = {}

            # 1) Exact raw-token consecutive cycle breaker (p = 1, 2, 3, 4; covers punctuation too!)
            #    For pure ASCII/box-drawing border tokens (e.g. `────────`), allow long wireframes
            #    (up to 24 consecutive tokens) before breaking runaway separator loops.
            for p in (1, 2, 3, 4):
                need = p * 4
                if n_gen >= need:
                    seg = gen_ids[-p:]
                    if gen_ids[-need:] == seg * 4:
                        if p == 1 and _is_border_tok(seg[0]):
                            if n_gen < 24 or gen_ids[-24:] != seg * 24:
                                continue
                        nxt_cyc = seg[0]
                        pen_map[nxt_cyc] = max(pen_map.get(nxt_cyc, 0.0), 6.0)

            # 1b) Long-clause paragraph-loop damper across recent 768 generated tokens
            n_full = len(full_ids)
            if clause_n > 0 and n_full >= clause_n:
                pref_len = clause_n - 1
                tail_p = full_ids[-pref_len:]
                t_last = tail_p[-1]
                follow_cnts: Dict[int, int] = {}
                scan_lim = n_full - 1
                for i in range(pref_len, scan_lim):
                    if full_ids[i - 1] == t_last and full_ids[i - pref_len : i] == tail_p:
                        nxt_t = full_ids[i]
                        follow_cnts[nxt_t] = follow_cnts.get(nxt_t, 0) + 1
                for nxt_t, fcnt in follow_cnts.items():
                    if fcnt >= 2 and not _is_border_tok(nxt_t):
                        pen_map[nxt_t] = max(pen_map.get(nxt_t, 0.0), 8.0)

                # In thinking mode (`clause_n <= 10`), also steer away from a 2nd exact verbatim
                # copy of an 18-token (~35+ char) full sentence so post-tool thinking never gets
                # captured by an induction-head replay of pre-tool self-doubt!
                long_n = 18
                if clause_n <= 10 and n_full >= long_n:
                    lp_len = long_n - 1
                    tail_l = full_ids[-lp_len:]
                    tl_last = tail_l[-1]
                    for i in range(lp_len, scan_lim):
                        if full_ids[i - 1] == tl_last and full_ids[i - lp_len : i] == tail_l:
                            nxt_t = full_ids[i]
                            if not _is_border_tok(nxt_t):
                                pen_map[nxt_t] = max(pen_map.get(nxt_t, 0.0), 6.0)

            # 2) Gentle Qwen3.5-native presence penalty + ultra-mild excess cap (>16 uses in 256 tok)
            if pres_pen > 0.0:
                counts: Dict[int, int] = {}
                for tid in gen_ids:
                    if self._is_penalizable_token(tid):
                        counts[tid] = counts.get(tid, 0) + 1
                for tid, cnt in counts.items():
                    pv = pres_pen
                    if cnt > 16:
                        pv += min(1.2, 0.08 * float(cnt - 16))
                    if pv > pen_map.get(tid, 0.0):
                        pen_map[tid] = pv

            if not pen_map:
                return out_logits
            p_ids = mx.array(list(pen_map.keys()), dtype=mx.int32)
            p_vals = mx.array(list(pen_map.values()), dtype=out_logits.dtype)
            return out_logits.at[:, p_ids].subtract(p_vals)

        return _processor

    def _make_antiloop_processor(
        self, prompt_len: int, history_prefix: Optional[List[int]] = None
    ):
        """
        Dual-Horizon Lexical & 5-Gram Anti-Loop Logits Processor:
          1) Full-Response 5-Gram Continuation Blocker (`max_hist = 1200` tokens):
             Prevents re-emitting any previously generated 5-token clause/heading 300~1000 tokens
             later (`-7.5` per prior exact 5-gram match), while keeping single technical terms
             (e.g. `ONNX`, `llama.cpp`, `sqlite-vec`) in new sentences 100% unpenalized!
          2) Long-Window Excess Frequency Penalty (`window_size = 384`, `repeat_floor = 5`):
             Allows legitimate technical terms across comparison sections/tables (`<= 5` free uses)
             while curbing multi-item degenerate repetition cycles.

        `history_prefix`: tokens already generated in earlier segments of the same response
        (e.g. `<think>` resumed after a mid-thought re-anchor) so the n-gram / frequency
        horizons keep seeing them instead of restarting from zero after every re-anchor.
        """
        hist_prefix: List[int] = [int(t) for t in (history_prefix or [])][-1200:]
        window_size = 384
        repeat_floor_cjk = 12
        repeat_floor_ascii = 14
        freq_penalty = 0.12
        freq_penalty_cap = 1.2
        rep_penalty = 1.04
        max_ngram_hist = 1200
        ascii_tok_cache: Dict[int, bool] = {}
        tok_str_cache: Dict[int, str] = {}
        bullet_variant_cache: Dict[str, List[int]] = {}

        slash_seed_tids = list(
            dict.fromkeys(
                t
                for probe_s in ("/", " /", "/ ")
                for t in self.tokenizer.encode(probe_s, add_special_tokens=False)
                if self.tokenizer.decode([t]).strip() == "/"
            )
        )
        dunhao_seed_tids = list(
            dict.fromkeys(
                t
                for probe_s in ("、", " 、")
                for t in self.tokenizer.encode(probe_s, add_special_tokens=False)
                if "、" in self.tokenizer.decode([t])
            )
        )
        delim_tid_set = set(slash_seed_tids) | set(dunhao_seed_tids)

        def _tok_str(tid: int) -> str:
            s = tok_str_cache.get(tid)
            if s is None:
                s = self.tokenizer.decode([tid])
                tok_str_cache[tid] = s
            return s

        def _is_ascii_tok(tid: int) -> bool:
            v = ascii_tok_cache.get(tid)
            if v is None:
                v = _tok_str(tid).isascii()
                ascii_tok_cache[tid] = v
            return v

        def _processor(tokens: mx.array, logits: mx.array) -> mx.array:
            n_new = 0 if tokens is None else int(tokens.size) - prompt_len
            if n_new <= 0 and not hist_prefix:
                return logits
            new_ids = tokens[prompt_len:][-max_ngram_hist:].tolist() if n_new > 0 else []
            gen_ids = (hist_prefix + new_ids)[-max_ngram_hist:] if hist_prefix else new_ids
            if not gen_ids:
                return logits
            n_gen = len(gen_ids)

            # 0) Intra-Clause Slash / Enumeration Delimiter Saturation Damper:
            #    Prevents 3-bit induction heads from locking onto `a/b/c/d/e/f/g/h/...`
            #    infinite synonym/filename slash-chains on a single line, guiding the model
            #    to naturally close the list (`等...。`) instead of getting hard-chopped!
            if n_gen >= 8 and (slash_seed_tids or dunhao_seed_tids):
                slash_cnt = 0
                dunhao_cnt = 0
                scan_tail = gen_ids[-96:]
                for tid_c in reversed(scan_tail):
                    sc = _tok_str(tid_c)
                    if any(ch in sc for ch in ("\n", "。", "；", "！", "？", ";")):
                        break
                    sc_st = sc.strip()
                    if sc_st == "/":
                        slash_cnt += 1
                    elif "、" in sc:
                        dunhao_cnt += 1
                if slash_cnt >= 6 and slash_seed_tids:
                    pen_s = min(20.0, 5.0 * float(slash_cnt - 5))
                    logits = logits.at[
                        :, mx.array(slash_seed_tids, dtype=mx.int32)
                    ].subtract(pen_s)
                tot_delim = slash_cnt + dunhao_cnt
                if tot_delim >= 9:
                    both_tids = slash_seed_tids + dunhao_seed_tids
                    if both_tids:
                        pen_d = min(20.0, 4.5 * float(tot_delim - 8))
                        logits = logits.at[
                            :, mx.array(both_tids, dtype=mx.int32)
                        ].subtract(pen_d)

            # 0b) Case-Insensitive Bullet-Head Stem Saturation Damper:
            #     Stops `- probe / - remote / - normalize / - Probe / - Probing ...` loops
            #     at the logit level across capitalization & leading-space token variants!
            if n_gen >= 6:
                tail_s3 = "".join(_tok_str(t) for t in gen_ids[-3:])
                if (
                    tail_s3.endswith("\n- ")
                    or tail_s3.endswith("\n-")
                    or tail_s3.endswith("\n* ")
                    or tail_s3.endswith("\n• ")
                ):
                    b_win = gen_ids[-200:]
                    stem_counts: Dict[str, int] = {}
                    stem_tids: Dict[str, set] = {}
                    stem_words: Dict[str, set] = {}
                    saw_nl = False
                    saw_bullet = False
                    for tid_b in b_win:
                        sb = _tok_str(tid_b)
                        if not sb:
                            continue
                        if saw_bullet:
                            st_b = sb.strip(" `*\"'()[]")
                            if st_b and any(c.isalnum() for c in st_b):
                                stem_k = st_b.lower()[:4]
                                if len(stem_k) >= 3 or any(
                                    "\u4e00" <= c <= "\u9fff" for c in st_b
                                ):
                                    stem_counts[stem_k] = stem_counts.get(stem_k, 0) + 1
                                    stem_tids.setdefault(stem_k, set()).add(tid_b)
                                    if st_b.isascii():
                                        stem_words.setdefault(stem_k, set()).add(st_b.lower())
                                saw_bullet = False
                                saw_nl = "\n" in sb
                                continue
                            if "\n" in sb:
                                saw_bullet = False
                                saw_nl = True
                            continue
                        if "\n" in sb:
                            after_nl = sb.rsplit("\n", 1)[-1].lstrip(" ")
                            if after_nl in ("-", "*", "•", "·"):
                                saw_bullet = True
                                saw_nl = False
                            elif not after_nl:
                                saw_nl = True
                            else:
                                saw_nl = False
                        elif saw_nl:
                            st_m = sb.strip(" ")
                            if st_m in ("-", "*", "•", "·"):
                                saw_bullet = True
                                saw_nl = False
                            elif st_m:
                                saw_nl = False

                    pen_by_tid: Dict[int, float] = {}
                    for stem_k, scnt in stem_counts.items():
                        if scnt < 2:
                            continue
                        pen_v = min(18.0, 5.5 * float(scnt - 1))
                        cands = set(stem_tids.get(stem_k, ()))
                        for w_low in stem_words.get(stem_k, ()):
                            vtids = bullet_variant_cache.get(w_low)
                            if vtids is None:
                                v_set = set()
                                for v_str in (
                                    w_low,
                                    " " + w_low,
                                    w_low.capitalize(),
                                    " " + w_low.capitalize(),
                                    w_low.upper(),
                                    " " + w_low.upper(),
                                ):
                                    enc_v = self.tokenizer.encode(
                                        v_str, add_special_tokens=False
                                    )
                                    if enc_v:
                                        v_set.add(int(enc_v[0]))
                                vtids = list(v_set)
                                bullet_variant_cache[w_low] = vtids
                            cands.update(vtids)
                        for ct in cands:
                            if pen_v > pen_by_tid.get(ct, 0.0):
                                pen_by_tid[ct] = pen_v
                    if pen_by_tid:
                        p_ids_arr = mx.array(list(pen_by_tid.keys()), dtype=mx.int32)
                        p_vals_arr = mx.array(
                            list(pen_by_tid.values()), dtype=logits.dtype
                        )
                        logits = logits.at[:, p_ids_arr].subtract(p_vals_arr)

            # 1a) Local 120-token Delimiter-2Gram & Prefix-3Gram Induction Blocker
            #     (Stops `/完整凭据A/完整凭据B/完整凭据C/...` and `.json`/`...` chains cleanly!)
            if n_gen >= 4:
                loc_win = gen_ids[-120:]
                n_loc = len(loc_win)
                last1 = loc_win[-1]
                last2 = loc_win[-2]
                ind_pen: Dict[int, float] = {}

                if last1 in delim_tid_set:
                    cnt_2g: Dict[int, int] = {}
                    for i2 in range(n_loc - 2):
                        if loc_win[i2] == last1:
                            nx2 = loc_win[i2 + 1]
                            cnt_2g[nx2] = cnt_2g.get(nx2, 0) + 1
                    for nx2, c2 in cnt_2g.items():
                        if c2 >= 3:
                            ind_pen[nx2] = ind_pen.get(nx2, 0.0) + min(
                                18.0, 6.0 * float(c2 - 2)
                            )

                cnt_3g: Dict[int, int] = {}
                for i3 in range(n_loc - 3):
                    if loc_win[i3] == last2 and loc_win[i3 + 1] == last1:
                        nx3 = loc_win[i3 + 2]
                        if self._is_penalizable_token(nx3):
                            cnt_3g[nx3] = cnt_3g.get(nx3, 0) + 1
                for nx3, c3 in cnt_3g.items():
                    if c3 >= 3:
                        ind_pen[nx3] = ind_pen.get(nx3, 0.0) + min(
                            18.0, 5.5 * float(c3 - 2)
                        )

                if ind_pen:
                    for tid_p, pen_v in ind_pen.items():
                        logits = logits.at[
                            :, mx.array([tid_p], dtype=mx.int32)
                        ].subtract(pen_v)

            # 1b) Full-response 5-gram exact continuation blocker
            if n_gen >= 5:
                g0, g1, g2, g3 = gen_ids[-4], gen_ids[-3], gen_ids[-2], gen_ids[-1]
                ngram_counts: Dict[int, int] = {}
                search_from = 0
                limit_i = n_gen - 4
                while search_from < limit_i:
                    try:
                        idx_m = gen_ids.index(g0, search_from, limit_i)
                    except ValueError:
                        break
                    if (
                        gen_ids[idx_m + 1] == g1
                        and gen_ids[idx_m + 2] == g2
                        and gen_ids[idx_m + 3] == g3
                    ):
                        nxt_tid = gen_ids[idx_m + 4]
                        if self._is_penalizable_token(nxt_tid):
                            ngram_counts[nxt_tid] = ngram_counts.get(nxt_tid, 0) + 1
                    search_from = idx_m + 1
                if ngram_counts:
                    ng_pen_ids: List[int] = []
                    for nxt_tid, cnt5 in ngram_counts.items():
                        if not _is_ascii_tok(nxt_tid):
                            ng_pen_ids.extend([nxt_tid] * min(3, cnt5))
                        elif cnt5 >= 2:
                            ng_pen_ids.extend([nxt_tid] * min(3, cnt5 - 1))
                    if ng_pen_ids:
                        ng_arr = mx.array(ng_pen_ids, dtype=mx.int32)
                        logits = logits.at[:, ng_arr].subtract(7.5)

            # 2) Long-window lexical excess frequency & repetition penalty (capped so long
            #    1000+ char technical answers never get pushed toward premature `<eos>`!)
            win_ids = gen_ids[-window_size:]
            counts: Dict[int, int] = {}
            for tid in win_ids:
                if self._is_penalizable_token(tid):
                    counts[tid] = counts.get(tid, 0) + 1
            uniq_over: List[int] = []
            over_vals: List[float] = []
            for tid, cnt in counts.items():
                flr = repeat_floor_ascii if _is_ascii_tok(tid) else repeat_floor_cjk
                if cnt > flr:
                    uniq_over.append(tid)
                    over_vals.append(min(freq_penalty_cap, freq_penalty * float(cnt - flr)))
            if not uniq_over:
                return logits

            uniq_arr = mx.array(uniq_over, dtype=mx.int32)
            pen_arr = mx.array(over_vals, dtype=logits.dtype)
            logits = logits.at[:, uniq_arr].subtract(pen_arr)

            sel = logits[:, uniq_arr]
            logits[:, uniq_arr] = mx.where(sel < 0, sel * rep_penalty, sel / rep_penalty)
            return logits

        return _processor

    @staticmethod
    def _normalize_dedup_line(raw_line: str, is_heading: bool = False) -> str:
        s = raw_line.strip()
        if not s or s.startswith("```") or s.startswith("|---") or s.startswith("| ---"):
            return ""
        # Strip leading Markdown heading hashes, item numbers (`### 11. `, `11. `), bullets, and bold labels
        s = re.sub(r"^#{1,6}\s*", "", s)
        s = re.sub(r"^\d+[\.、\)]\s*", "", s)
        if not is_heading:
            s = re.sub(r"^[-*+>•]\s*", "", s)
            s = re.sub(r"^\*\*[^*]{1,8}\*\*\s*[：:]\s*", "", s)
        s = re.sub(r"[\s`*_~。，、；：！？.,;:!?()（）\[\]【】\"'<>/-]+", "", s).lower()
        return s




    @property
    def total_synaptic_slots(self) -> int:
        if not self.fa_layer_indices:
            return 0
        return self.text_model.layers[self.fa_layer_indices[0]].self_attn.persistent_slots

    @property
    def synaptic_memory_bytes(self) -> int:
        if self.total_synaptic_slots == 0:
            return 0
        total = 0
        for idx in self.gdn_layer_indices:
            total += self.text_model.layers[idx].linear_attn.synaptic_nbytes
        for idx in self.fa_layer_indices:
            total += self.text_model.layers[idx].self_attn.synaptic_nbytes
        return total

    def project_lm_head_subset(
        self,
        hidden: mx.array,
        *,
        force_full: bool = False,
    ) -> Tuple[mx.array, Optional[Tuple[int, int, int]]]:
        """
        Project `hidden` through `lm_head` using Splash's `kQwenDraftVocabulary` subset
        when running on 248k-vocab Qwen3.5/3.8 models and `force_full=False`.
        Returns `(logits, slice_meta)` where `slice_meta` is `(head_rows, tail_start, full_vocab)`
        or `None` when full vocabulary projection was used.
        """
        clm = self.causal_lm
        head_mod = getattr(clm, "lm_head", None)
        if force_full or self.model_family != "qwen3_5" or head_mod is None:
            if head_mod is not None:
                return head_mod(hidden), None
            return self.text_model.embed_tokens.as_linear(hidden), None

        w = getattr(head_mod, "weight", None)
        if w is None or int(w.shape[0]) < self.QWEN_FULL_VOCAB_FLOOR:
            return head_mod(hidden), None

        v_tot = int(w.shape[0])
        h_lim = self.QWEN_DRAFT_VOCAB_HEAD
        t_start = v_tot - self.QWEN_DRAFT_VOCAB_TAIL
        if hasattr(head_mod, "scales"):
            gsz = int(getattr(head_mod, "group_size", 64))
            bits = int(getattr(head_mod, "bits", 4))
            biases = getattr(head_mod, "biases", None)
            s = head_mod.scales
            b_head = biases[:h_lim] if biases is not None else None
            b_tail = biases[t_start:] if biases is not None else None
            logits_head = mx.quantized_matmul(
                hidden, w[:h_lim], s[:h_lim], b_head, transpose=True, group_size=gsz, bits=bits
            )
            logits_tail = mx.quantized_matmul(
                hidden, w[t_start:], s[t_start:], b_tail, transpose=True, group_size=gsz, bits=bits
            )
        else:
            logits_head = hidden @ mx.transpose(w[:h_lim])
            logits_tail = hidden @ mx.transpose(w[t_start:])
        return mx.concatenate([logits_head, logits_tail], axis=-1), (h_lim, t_start, v_tot)

    @staticmethod
    def map_subset_token_id(sub_tid: int, slice_meta: Optional[Tuple[int, int, int]]) -> int:
        """Map an index from `project_lm_head_subset` back to the full vocabulary token ID."""
        if slice_meta is None:
            return int(sub_tid)
        h_lim, t_start, _ = slice_meta
        idx = int(sub_tid)
        return idx if idx < h_lim else (t_start + (idx - h_lim))

    @staticmethod
    def propose_lookup_draft_tokens(
        history_tokens: List[int],
        max_draft: int = 8,
        min_ngram: int = 3,
        max_ngram: int = 5,
    ) -> List[int]:
        """
        Splash 1.7.7 `model::LookupIndex` prompt-lookup drafter:
        Finds the latest earlier occurrence of the trailing `3..5` tokens in `history_tokens`
        and proposes up to `max_draft` following tokens (`L = 1 + len(draft) <= 16`) at zero
        extra model weight cost.
        """
        n_tot = len(history_tokens)
        cap = max(1, min(15, int(max_draft)))
        if n_tot < min_ngram * 2:
            return []
        for n_len in range(min(max_ngram, n_tot // 2), min_ngram - 1, -1):
            needle = history_tokens[-n_len:]
            last_tok = needle[-1]
            for pos in range(n_tot - n_len - 1, n_len - 2, -1):
                if history_tokens[pos] == last_tok and history_tokens[pos - n_len + 1 : pos + 1] == needle:
                    start = pos + 1
                    end = min(n_tot - n_len, start + cap)
                    if end > start:
                        return [int(t) for t in history_tokens[start:end]]
        return []

    def verify_speculative_block(
        self,
        anchor_token: int,
        draft_tokens: List[int],
        cache: List[Any],
        logits_processor: Optional[Any] = None,
        history_tokens: Optional[List[int]] = None,
    ) -> Tuple[List[int], int]:
        """
        Path 2 — DFlash / Lookup-Chain 1-Pass Block Verification (`L <= 16`):
        Verifies `[anchor_token, *draft_tokens]` (up to 16 tokens) in ONE forward pass
        across all persistent-synapse layers (scanning 4-bit persistent synapses once),
        accepts the longest lossless greedy prefix + 1 bonus token, and rolls back any
        rejected suffix from both `PersistentGatedDeltaNet` (`ArraysCache`) and
        `KVCache` / `QuantizedKVCache`.
        Returns `(emitted_tokens, accepted_draft_count)`.
        """
        d_lim = PersistentSynapticAttention.VERIFY_BLOCK_LIMIT - 1
        draft = [int(t) for t in draft_tokens[:d_lim]]
        if not draft:
            inp = mx.array([[int(anchor_token)]], dtype=mx.int32)
            logits = self.causal_lm(inp, cache=cache)
            step_logits = logits[:, -1, :]
            if logits_processor is not None:
                ctx_arr = (
                    mx.array([*history_tokens, int(anchor_token)], dtype=mx.int32)
                    if history_tokens is not None
                    else mx.array([int(anchor_token)], dtype=mx.int32)
                )
                step_logits = logits_processor(ctx_arr, step_logits)
            next_tok = int(mx.argmax(step_logits, axis=-1).item())
            return [next_tok], 0

        gdn_snaps: Dict[int, Optional[Tuple[mx.array, mx.array]]] = {}
        kv_offsets: Dict[int, int] = {}
        for idx, c_slot in enumerate(cache):
            if hasattr(c_slot, "offset"):
                kv_offsets[idx] = int(c_slot.offset)
            else:
                gdn_snaps[idx] = PersistentGatedDeltaNet.snapshot_recurrent(c_slot)

        block_ids = [int(anchor_token), *draft]
        L_blk = len(block_ids)
        inp = mx.array([block_ids], dtype=mx.int32)
        all_logits = self.causal_lm(inp, cache=cache)
        mx.eval(all_logits)

        emitted: List[int] = []
        accepted_draft = 0
        running_hist = list(history_tokens) if history_tokens is not None else []
        running_hist.append(int(anchor_token))

        for pos_i in range(L_blk):
            step_l = all_logits[:, pos_i, :]
            if logits_processor is not None:
                ctx_arr = mx.array(running_hist, dtype=mx.int32)
                step_l = logits_processor(ctx_arr, step_l)
            target_tok = int(mx.argmax(step_l, axis=-1).item())
            emitted.append(target_tok)
            if pos_i < len(draft):
                if target_tok == draft[pos_i]:
                    accepted_draft += 1
                    running_hist.append(target_tok)
                else:
                    break

        rejected_count = L_blk - (1 + accepted_draft)
        if rejected_count > 0:
            for idx, prev_off in kv_offsets.items():
                c_slot = cache[idx]
                target_off = prev_off + 1 + accepted_draft
                cur_off = int(c_slot.offset)
                trim_n = cur_off - target_off
                if trim_n > 0:
                    if hasattr(c_slot, "trim") and callable(c_slot.trim):
                        c_slot.trim(trim_n)
                    else:
                        c_slot.offset = target_off
            if gdn_snaps:
                for idx, snap in gdn_snaps.items():
                    PersistentGatedDeltaNet.restore_recurrent(cache[idx], snap)
                if accepted_draft > 0:
                    for idx, prev_off in kv_offsets.items():
                        c_slot = cache[idx]
                        trim_back = int(c_slot.offset) - prev_off
                        if trim_back > 0 and hasattr(c_slot, "trim"):
                            c_slot.trim(trim_back)
                    acc_inp = mx.array([block_ids[: 1 + accepted_draft]], dtype=mx.int32)
                    mx.eval(self.causal_lm(acc_inp, cache=cache))

        return emitted, accepted_draft





