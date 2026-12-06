"""Ephemeral Suffix Injection + Post-Think Trim on a hybrid GDN/FA stack.

Uses a tiny randomly initialized mlx_lm `qwen3_next` model (3 GatedDeltaNet layers + 1
full-attention layer, same 3:1 layout as Qwen3.5), so no weights are needed.
"""

import ast
import inspect
import types
import unittest
from pathlib import Path

import mlx.core as mx

from mlx_lm.models import qwen3_next
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache

from neuroqwen.engram_v9 import SubconsciousEngramEngine


def _tiny_hybrid(n_layers: int = 4) -> qwen3_next.Model:
    args = qwen3_next.ModelArgs(
        model_type="qwen3_next",
        hidden_size=64,
        num_hidden_layers=n_layers,
        intermediate_size=128,
        num_attention_heads=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=0,
        num_experts_per_tok=1,
        decoder_sparse_step=1,
        shared_expert_intermediate_size=128,
        mlp_only_layers=list(range(n_layers)),
        moe_intermediate_size=128,
        rms_norm_eps=1e-6,
        vocab_size=100,
        num_key_value_heads=2,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        max_position_embeddings=4096,
        head_dim=16,
        full_attention_interval=4,
    )
    mx.random.seed(0)
    model = qwen3_next.Model(args)
    model.set_dtype(mx.float32)
    return model


class _MergingTokenizer:
    """Char-level tokenizer that merges `。` + following newlines into one token,
    mimicking Qwen BPE pre-tokenization across a boundary."""

    def __init__(self):
        self.vocab = {}
        self.inv = {}

    def _id(self, piece):
        if piece not in self.vocab:
            self.vocab[piece] = len(self.vocab)
            self.inv[self.vocab[piece]] = piece
        return self.vocab[piece]

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            if text[i] == "。":
                j = i + 1
                while j < len(text) and text[j] == "\n":
                    j += 1
                out.append(self._id(text[i:j]))
                i = j
            else:
                out.append(self._id(text[i]))
                i += 1
        return out

    def decode(self, ids):
        return "".join(self.inv[i] for i in ids)


def _engine(tokenizer=None) -> SubconsciousEngramEngine:
    eng = object.__new__(SubconsciousEngramEngine)
    eng.brain = types.SimpleNamespace(tokenizer=tokenizer or _MergingTokenizer())
    return eng


def _ids(n, start):
    return mx.array([[(start + 7 * i) % 100 for i in range(n)]])


class HybridCacheSuffixTests(unittest.TestCase):
    def setUp(self):
        self.model = _tiny_hybrid()
        self.eng = _engine()

    def _close(self, a, b, tol=2e-4):
        self.assertLess(float(mx.max(mx.abs(a - b))), tol)

    def test_cache_layout_is_hybrid(self):
        cache = make_prompt_cache(self.model)
        kinds = [type(c) for c in cache]
        self.assertEqual(kinds.count(ArraysCache), 3)
        self.assertEqual(kinds.count(KVCache), 1)

    def test_suffix_append_equals_full_rerun(self):
        a, b = _ids(23, 1), _ids(11, 50)
        cache = make_prompt_cache(self.model)
        self.model(a, cache=cache)
        hot = self.model(b, cache=cache)[:, -1]
        ref = self.model(mx.concatenate([a, b], axis=1))[:, -1]
        self._close(hot, ref)

    def test_snapshot_trim_restore_equals_prefix_rerun(self):
        a, b, c, d = _ids(19, 3), _ids(9, 40), _ids(6, 70), _ids(8, 11)
        cache = make_prompt_cache(self.model)
        self.model(a, cache=cache)
        snap = self.eng._snapshot_live_cache(cache, a.shape[1])
        self.assertIsNotNone(snap)
        self.assertEqual(len(snap), 3)
        self.model(b, cache=cache)
        self.model(c, cache=cache)
        cur = a.shape[1] + b.shape[1] + c.shape[1]
        self.eng._restore_live_cache(cache, snap, cur, a.shape[1])
        for cc in cache:
            if type(cc) is KVCache:
                self.assertEqual(cc.offset, a.shape[1])
        hot = self.model(d, cache=cache)[:, -1]
        ref = self.model(mx.concatenate([a, d], axis=1))[:, -1]
        self._close(hot, ref)

    def test_snapshot_rejects_misaligned_or_unknown_caches(self):
        cache = make_prompt_cache(self.model)
        self.model(_ids(5, 2), cache=cache)
        self.assertIsNone(self.eng._snapshot_live_cache(cache, 4))
        self.assertIsNone(self.eng._snapshot_live_cache(None, 0))
        self.assertIsNone(self.eng._snapshot_live_cache([object()], 0))


class DeltaIdsTests(unittest.TestCase):
    def setUp(self):
        self.eng = _engine()
        self.tok = self.eng.brain.tokenizer

    def test_token_prefix_path(self):
        cached = self.tok.encode("ab cd")
        full = self.tok.encode("ab cdef")
        self.assertEqual(
            self.eng._live_cache_delta_ids("ab cdef", full, cached), self.tok.encode("ef")
        )

    def test_text_anchor_fallback_across_bpe_merge(self):
        cached = self.tok.encode("想一想。")
        prompt = "想一想。\n\n[记忆闪回]"
        full = self.tok.encode(prompt)
        self.assertNotEqual(full[: len(cached)], cached)
        delta = self.eng._live_cache_delta_ids(prompt, full, cached)
        self.assertEqual(delta, self.tok.encode("\n\n[记忆闪回]"))
        self.assertEqual(self.tok.decode(cached + delta), prompt)

    def test_diverged_text_forces_rebuild(self):
        cached = self.tok.encode("abc")
        self.assertIsNone(self.eng._live_cache_delta_ids("abX123", self.tok.encode("abX123"), cached))
        self.assertIsNone(self.eng._live_cache_delta_ids("abc", self.tok.encode("abc"), cached))
        self.assertIsNone(self.eng._live_cache_delta_ids("abc", [], []))


class SuffixBlockTests(unittest.TestCase):
    def test_native_tool_round_starts_on_special_end_tag(self):
        blk = SubconsciousEngramEngine._build_ephemeral_suffix_block(
            "BODY", "</think>", True, "config\nloader"
        )
        self.assertTrue(blk.startswith("</think>\n\n<tool_call>"))
        self.assertIn("<parameter=queries>\nconfig loader\n</parameter>", blk)
        self.assertIn("<tool_response>\nBODY\n</tool_response>", blk)
        self.assertTrue(blk.endswith("<|im_start|>assistant\n<think>\n"))
        self.assertEqual(
            SubconsciousEngramEngine._parse_qwen35_tool_call_queries(blk), ["config loader"]
        )
        blk_lead = SubconsciousEngramEngine._build_ephemeral_suffix_block(
            "BODY", "</think>", True, "config", resume_lead="已收到上述记忆片段：\n"
        )
        self.assertTrue(blk_lead.startswith("</think>\n\n<tool_call>"))
        self.assertTrue(
            blk_lead.endswith("<|im_start|>assistant\n<think>\n已收到上述记忆片段：\n")
        )

    def test_inline_block_stays_inside_thought(self):
        blk = SubconsciousEngramEngine._build_ephemeral_suffix_block(
            "BODY", "<channel|>", False
        )
        self.assertNotIn("<channel|>", blk)
        self.assertIn("BODY", blk)

    def test_clean_thought_tap_boundary_rejects_list_markers_and_headings(self):
        fn = SubconsciousEngramEngine._is_clean_thought_tap_boundary
        self.assertFalse(fn(".", "4. 关于嘉靖年间。\n\n5."))
        self.assertFalse(fn(".", "版本号为 3.14"))
        self.assertFalse(fn("\n", "1. **关于明朝灭亡时间**：\n"))
        self.assertFalse(fn("\n", "5.\n"))
        self.assertTrue(fn("。", "三月十九日拂晓投缳自尽。"))
        self.assertTrue(fn("\n", "多处提到1644年明朝灭亡，李自成攻占北京\n"))
        self.assertTrue(fn(".", "End of sentence."))

    def test_qwen35_live_tap_policy_paced_for_speed(self):
        self.assertEqual(
            SubconsciousEngramEngine._resolve_live_tap_policy(8, [], is_qwen35=True),
            (24, 64, 16),
        )


class AnswerSuffixBlockTests(unittest.TestCase):
    def test_answer_round_resumes_from_seed(self):
        blk = SubconsciousEngramEngine._build_answer_suffix_block("BODY", "框架", "项目使用的框架是")
        self.assertTrue(blk.startswith("\n\n<tool_call>\n<function=recall_memory>"))
        self.assertIn("<tool_response>\nBODY\n</tool_response><|im_end|>", blk)
        self.assertTrue(blk.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n项目使用的框架是"))
        self.assertEqual(SubconsciousEngramEngine._parse_qwen35_tool_call_queries(blk), ["框架"])

    def test_extract_answer_suffix_seed_never_returns_blank_on_sentence_boundary(self):
        fn = SubconsciousEngramEngine._extract_answer_suffix_seed
        # 1) Mid-sentence cut keeps unfinished fragment
        txt_mid = "第一句已完结。项目使用的框架是"
        seed_mid = fn(txt_mid)
        self.assertEqual(seed_mid, "项目使用的框架是")
        self.assertTrue(txt_mid.endswith(seed_mid))

        # 2) Sentence-end period anchors with the already-shown trailing sentence (not "")
        txt_end = "因此，记忆中只提到了严嵩。\n\n需要指出的是，无法确定记忆中是否有关于严嵩父子的记录。"
        seed_end = fn(txt_end)
        self.assertIsNotNone(seed_end)
        self.assertTrue(len(seed_end) > 10)
        self.assertTrue(txt_end.endswith(seed_end))

        # 3) Indented bullet list boundary keeps bullet context + exact cursor alignment
        txt_list = (
            "3. **严嵩父子的其他信息**：\n"
            "   - 书中并未详细展开严嵩父子的政治作为。\n"
            "   - 书中还提到，严嵩父子的受贿行为反映了当时政治生态的恶劣。"
        )
        seed_list = fn(txt_list)
        self.assertIsNotNone(seed_list)
        self.assertIn("反映了当时政治生态的恶劣。", seed_list)
        self.assertTrue(txt_list.endswith(seed_list))

        # 4) Trailing newlines preserved so emitted_text.endswith(seed) always holds
        txt_nl = "第一段详细介绍了历史背景与人物关系。\n\n第二段结束。\n\n"
        seed_nl = fn(txt_nl)
        self.assertEqual(seed_nl, "第二段结束。\n\n")
        self.assertTrue(txt_nl.endswith(seed_nl))

        # 5) Single-line opening without prior context must return None (never duplicate opening)
        txt_line1 = "根据记忆库中的信息，本书确实提到了严嵩父子，但具体是严鸿逵（严嵩的后代）"
        self.assertIsNone(fn(txt_line1))

        # 6) Angle brackets in tail safely reject suffix seed
        self.assertIsNone(fn("前面已有一段正文。\n\n输出包含 <tag> 结束。"))

    def test_suffix_event_and_timing_shape(self):
        tap = {"matched_keys": [("lobe", 7)], "peak_sim": 0.5, "peak_z": 9.0, "probe_ms": 3.0}
        evt = SubconsciousEngramEngine._make_suffix_fb_evt(
            "mid_answer_ephemeral_suffix", tap, {"live_toks": 120, "live_slices": {}}, 1.5, 42
        )
        self.assertEqual(evt["new_keys"], ["lobe:#7"])
        self.assertEqual(evt["new_engram_ids"], [7])
        self.assertEqual(evt["live_suffix_tokens"], 120)
        evt["rebuild_prefill_ms"], evt["total_pause_ms"] = 80.0, 81.5
        tm = SubconsciousEngramEngine._flashback_timing(evt)
        self.assertEqual(tm["phase"], "mid_answer_ephemeral_suffix")
        self.assertEqual(tm["total_pause_ms"], 81.5)


class SelfCallKwargsTests(unittest.TestCase):
    """Every `self.<method>(kw=...)` call in engram_v9 must name real parameters."""

    def test_self_method_calls_use_known_kwargs(self):
        src = Path(inspect.getsourcefile(SubconsciousEngramEngine)).read_text(encoding="utf-8")
        bad = []
        for node in ast.walk(ast.parse(src)):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "self"
            ):
                continue
            fn = getattr(SubconsciousEngramEngine, node.func.attr, None)
            if not callable(fn):
                continue
            try:
                params = inspect.signature(fn).parameters
            except (TypeError, ValueError):
                continue
            if any(p.kind is p.VAR_KEYWORD for p in params.values()):
                continue
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in params:
                    bad.append(f"L{node.lineno}: {node.func.attr}({kw.arg}=)")
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
