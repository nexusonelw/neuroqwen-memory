"""Unit tests for:
  1) Gemma 4 direct early-stop path in `_extract_batch_neural_features`
     (both batched `<=2048` and rolling `>2048`, including KV-shared layers)
  2) Continuous 1-deep `async_eval` pipelining & token-weighted `eta_s` in
     `_distill_neural_index_stream`
  3) Long-form detailed answer prompt guidance, relaxed `_make_antiloop_processor`
     (capped excess penalty so domain terms don't force premature `<eos>`),
     and `<|channel>thought` tag stripping.

Run: .venv/bin/python -m unittest tests/test_gemma4_indexing_and_answer_length.py -v
"""

from __future__ import annotations

import contextlib
import inspect
import json
import tempfile
import types
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import gemma4_text

from neuroqwen.engram_v9 import SubconsciousEngramEngine, V9LobeInfo
from neuroqwen.layers import PersistentGemma4Attention
from neuroqwen.surgery import BioBrainEngine


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return [10 + (ord(ch) % 50) for ch in text] or [10]

    def decode(self, ids):
        return "".join("字" if (i % 2 == 0) else "a" for i in ids)

    def apply_chat_template(self, msgs, **kwargs):
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs)


def _tiny_gemma4_model(n_layers: int = 8, num_kv_shared: int = 0) -> gemma4_text.Model:
    # Layer pattern: every 2nd layer is full_attention so we have multiple FA taps
    layer_types = [
        "full_attention" if (i % 2 == 1) else "sliding_attention"
        for i in range(n_layers)
    ]
    args = gemma4_text.ModelArgs(
        model_type="gemma4_text",
        hidden_size=64,
        num_hidden_layers=n_layers,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=64,
        global_head_dim=64,
        vocab_size=256,
        sliding_window=32,
        layer_types=layer_types,
        attention_k_eq_v=True,
        num_kv_shared_layers=num_kv_shared,
        hidden_size_per_layer_input=0,
        enable_moe_block=False,
    )
    model = gemma4_text.Model(args)
    mx.eval(model.parameters())
    return model


def _wrap_tiny_gemma4_brain(n_layers: int = 8, num_kv_shared: int = 0) -> types.SimpleNamespace:
    model = _tiny_gemma4_model(n_layers=n_layers, num_kv_shared=num_kv_shared)
    tm = model.model
    fa_indices = []
    shared_fa_indices = []
    for idx, lyr in enumerate(tm.layers):
        if lyr.layer_type == "full_attention" and getattr(lyr.self_attn, "has_kv", True):
            lyr.self_attn = PersistentGemma4Attention(lyr.self_attn, layer_idx=idx)
            fa_indices.append(idx)
    for idx, lyr in enumerate(tm.layers):
        if lyr.layer_type == "full_attention" and not getattr(lyr.self_attn, "has_kv", True):
            src_idx = int(tm.previous_kvs[idx])
            src_mod = tm.layers[src_idx].self_attn
            lyr.self_attn = PersistentGemma4Attention(
                lyr.self_attn,
                layer_idx=idx,
                kv_source=src_mod if isinstance(src_mod, PersistentGemma4Attention) else None,
            )
            shared_fa_indices.append(idx)

    brain = types.SimpleNamespace(
        model=model,
        causal_lm=model,
        text_model=tm,
        tokenizer=_DummyTokenizer(),
        model_family="gemma4",
        model_path="/tmp/tiny-gemma4",
        gdn_layer_indices=[],
        fa_layer_indices=fa_indices,
        shared_fa_layer_indices=shared_fa_indices,
        total_synaptic_slots=0,
        _tok_penalize_cache={},
    )

    @contextlib.contextmanager
    def _suspend():
        yield

    @contextlib.contextmanager
    def _boost(mb: int = 512):
        yield

    brain.suspend_plasticity = _suspend
    brain._boost_scratch_cache = _boost
    return brain


def _make_engine(brain, root_dir: Path) -> SubconsciousEngramEngine:
    eng = SubconsciousEngramEngine.__new__(SubconsciousEngramEngine)
    eng.brain = brain
    eng.root_dir = root_dir
    eng.lobes_dir = root_dir / "lobes"
    eng.lobes_dir.mkdir(parents=True, exist_ok=True)
    eng.manifest_path = root_dir / "lobes_manifest.json"
    eng.lobes = {}
    eng.fields = {}
    eng.neural_indices = {}
    eng.active_query_lobes = []
    eng.default_write_lobe = "personal"
    eng.cancel_ingest_requested = False
    eng.default_max_tokens = 4096
    eng._last_h_cap_layers = []
    eng._last_q_cap_layers = []
    return eng


class Gemma4DirectEarlyStopTests(unittest.TestCase):
    def test_gemma4_direct_early_stop_matches_full_forward_and_skips_upper_layers(self) -> None:
        brain = _wrap_tiny_gemma4_brain(n_layers=8, num_kv_shared=0)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(brain, Path(td))
            h_layers = [3, 5]
            k_layers = [1, 3, 5]
            max_layer = 5
            batch = [
                (1, [10 + (i % 80) for i in range(48)]),
                (2, [20 + (i % 70) for i in range(32)]),
            ]

            # Track calls on layers > max_layer (6, 7) via instance-level `input_layernorm`
            # (Python resolves `__call__` on the class, whereas `self.input_layernorm` is looked up on the instance).
            upper_calls = []
            for u_idx in (6, 7):
                orig_lyr = brain.text_model.layers[u_idx]
                orig_ln = orig_lyr.input_layernorm

                def _make_spy(fn, idx=u_idx):
                    def _spy(*a, **kw):
                        upper_calls.append(idx)
                        return fn(*a, **kw)
                    return _spy

                orig_lyr.input_layernorm = _make_spy(orig_ln)  # type: ignore[assignment]

            res_direct = eng._extract_batch_neural_features(
                batch, h_layers=h_layers, k_layers=k_layers, max_layer=max_layer
            )
            self.assertEqual(upper_calls, [], "Upper layers > max_layer must not be invoked")

            # Compare against legacy full-model fallback
            brain.model_family = "gemma4_legacy_ref"
            res_ref = eng._extract_batch_neural_features(
                batch, h_layers=h_layers, k_layers=k_layers, max_layer=max_layer
            )
            self.assertGreater(len(upper_calls), 0, "Legacy fallback should run upper layers")

            for eid in (1, 2):
                for l in h_layers:
                    d_chk = float(
                        mx.max(
                            mx.abs(
                                res_direct[eid]["chk_h"][l].astype(mx.float32)
                                - res_ref[eid]["chk_h"][l].astype(mx.float32)
                            )
                        )
                    )
                    self.assertLessEqual(d_chk, 1e-5)
                    for j in range(3):
                        d_wq = float(
                            mx.max(
                                mx.abs(
                                    res_direct[eid]["win_h_q"][l][j].astype(mx.float32)
                                    - res_ref[eid]["win_h_q"][l][j].astype(mx.float32)
                                )
                            )
                        )
                        self.assertEqual(d_wq, 0.0)
                for l in k_layers:
                    for j in range(3):
                        d_k2 = float(
                            mx.max(
                                mx.abs(
                                    res_direct[eid]["k2"][l][j].astype(mx.float32)
                                    - res_ref[eid]["k2"][l][j].astype(mx.float32)
                                )
                            )
                        )
                        self.assertEqual(d_k2, 0.0)

    def test_gemma4_direct_early_stop_supports_kv_shared_layers(self) -> None:
        brain = _wrap_tiny_gemma4_brain(n_layers=8, num_kv_shared=2)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(brain, Path(td))
            h_layers = [3, 5]
            batch = [(1, [12 + (i % 60) for i in range(40)])]
            res_direct = eng._extract_batch_neural_features(
                batch, h_layers=h_layers, k_layers=[], max_layer=5
            )
            brain.model_family = "gemma4_legacy_ref"
            res_ref = eng._extract_batch_neural_features(
                batch, h_layers=h_layers, k_layers=[], max_layer=5
            )
            for l in h_layers:
                diff = float(
                    mx.max(
                        mx.abs(
                            res_direct[1]["chk_h"][l].astype(mx.float32)
                            - res_ref[1]["chk_h"][l].astype(mx.float32)
                        )
                    )
                )
                self.assertLessEqual(diff, 1e-5)

    def test_gemma4_rolling_over_2048_matches_legacy_and_skips_upper_layers(self) -> None:
        brain = _wrap_tiny_gemma4_brain(n_layers=6, num_kv_shared=0)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(brain, Path(td))
            h_layers = [1, 3]
            max_layer = 3
            tids = [10 + (i % 90) for i in range(2080)]

            upper_calls = []
            for u_idx in (4, 5):
                orig_lyr = brain.text_model.layers[u_idx]
                orig_ln = orig_lyr.input_layernorm

                def _make_spy(fn, idx=u_idx):
                    def _spy(*a, **kw):
                        upper_calls.append(idx)
                        return fn(*a, **kw)
                    return _spy

                orig_lyr.input_layernorm = _make_spy(orig_ln)  # type: ignore[assignment]

            res_direct = eng._extract_batch_neural_features(
                [(7, tids)], h_layers=h_layers, k_layers=[], max_layer=max_layer
            )
            self.assertEqual(upper_calls, [])

            brain.model_family = "gemma4_legacy_ref"
            res_ref = eng._extract_batch_neural_features(
                [(7, tids)], h_layers=h_layers, k_layers=[], max_layer=max_layer
            )
            self.assertGreater(len(upper_calls), 0)
            for l in h_layers:
                diff = float(
                    mx.max(
                        mx.abs(
                            res_direct[7]["chk_h"][l].astype(mx.float32)
                            - res_ref[7]["chk_h"][l].astype(mx.float32)
                        )
                    )
                )
                self.assertLessEqual(diff, 1e-4)

    def test_distill_neural_stream_ev_out_and_token_eta(self) -> None:
        brain = _wrap_tiny_gemma4_brain(n_layers=6, num_kv_shared=0)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(brain, Path(td))
            ev_out: list = []
            res = eng._extract_batch_neural_features(
                [(1, [10, 11, 12, 13])],
                h_layers=[1, 3],
                k_layers=[],
                max_layer=3,
                prefetch=True,
                ev_out=ev_out,
            )
            self.assertIn(1, res)
            self.assertGreater(len(ev_out), 0)
            mx.eval(ev_out)
            src = inspect.getsource(SubconsciousEngramEngine._distill_neural_index_stream)
            self.assertIn("todo_tokens", src)
            self.assertIn("rem_toks", src)
            self.assertIn("pending_ev", src)


class AnswerLengthAndAntiloopTests(unittest.TestCase):
    def _dummy_brain_for_prompts(self) -> BioBrainEngine:
        b = BioBrainEngine.__new__(BioBrainEngine)
        b.tokenizer = _DummyTokenizer()
        b.model_family = "gemma4"
        b.fa_layer_indices = []
        b._tok_penalize_cache = {}
        return b

    def test_circadian_messages_encourage_detailed_long_answers(self) -> None:
        b = self._dummy_brain_for_prompts()
        for kwargs in (
            dict(has_unmounted_memory=True, use_native_tool_recall=True),
            dict(has_unmounted_memory=True, use_native_tool_recall=False),
            dict(has_unmounted_memory=True, allow_recall_memory=False),
            dict(has_unmounted_memory=False),
            dict(force_mounted_style=True),
        ):
            msgs = b.build_circadian_messages("解释这个项目的核心架构", **kwargs)
            sys_txt = msgs[0]["content"]
            self.assertIn("1000字", sys_txt)
            self.assertNotIn("直接简洁回答", sys_txt)

    def test_antiloop_processor_caps_domain_frequency_penalty(self) -> None:
        b = self._dummy_brain_for_prompts()
        proc = b._make_antiloop_processor(prompt_len=0)
        # Simulate a domain token (id=20) appearing 10 times in a 100-token technical answer:
        # with repeat_floor_cjk=12 it should NOT be penalized at all!
        hist = []
        for i in range(10):
            hist.extend([20, 30 + (i % 7), 40 + (i % 5), 50 + (i % 3), 60 + i, 70 + i])
        toks = mx.array(hist, dtype=mx.int32)
        logits = mx.zeros((1, 100), dtype=mx.float32)
        out = proc(toks, logits)
        mx.eval(out)
        self.assertEqual(float(out[0, 20]), 0.0)

        # Even if a domain token appears 40 times across a long 1000-char answer,
        # frequency penalty is capped at <= 1.2 (never forces premature <eos>!).
        hist_long = []
        for i in range(40):
            hist_long.extend([20, 30 + (i % 19), 50 + (i % 17), 70 + (i % 13)])
        out_long = proc(mx.array(hist_long, dtype=mx.int32), mx.zeros((1, 100), dtype=mx.float32))
        mx.eval(out_long)
        self.assertGreaterEqual(float(out_long[0, 20]), -1.25)

    def test_mid_answer_suffix_never_orders_immediate_stop_and_strips_gemma_channel(self) -> None:
        src = inspect.getsource(SubconsciousEngramEngine._stream_direct_with_live_flashback)
        self.assertNotIn("请立即结束回复", src)
        self.assertIn("<|channel>", src)
        self.assertIn("swallow_gemma_thought_label", src)


if __name__ == "__main__":
    unittest.main()
