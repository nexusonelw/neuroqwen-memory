"""Qwen3-style stacks share Qwen3.5's streaming funnel compile path.

Uses a tiny randomly initialized mlx_lm Qwen3 model, so no weights are needed.
"""

import types
import unittest

import mlx.core as mx
import numpy as np

from mlx_lm.models import qwen3

from neuroqwen.engram_v9 import SubconsciousEngramEngine
from neuroqwen.layers import FunnelQuantWindow, PersistentStandardAttention


def _tiny_qwen3(n_layers: int = 8) -> qwen3.Model:
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=n_layers,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=100,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        head_dim=16,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    mx.random.seed(0)
    model = qwen3.Model(args)
    model.set_dtype(mx.float32)
    for idx, lyr in enumerate(model.model.layers):
        lyr.self_attn = PersistentStandardAttention(lyr.self_attn, layer_idx=idx)
    return model


def _engine_for(model, model_type="qwen3", fa=None) -> SubconsciousEngramEngine:
    n = len(model.model.layers)
    brain = types.SimpleNamespace(
        model_family="standard_fa",
        causal_lm=types.SimpleNamespace(model_type=model_type),
        text_model=model.model,
        fa_layer_indices=list(range(n)) if fa is None else fa,
        gdn_layer_indices=[],
    )
    eng = object.__new__(SubconsciousEngramEngine)
    eng.brain = brain
    return eng


class StandardFunnelLayerTests(unittest.TestCase):
    def setUp(self):
        self.model = _tiny_qwen3()
        self.layer = self.model.model.layers[2]
        mx.random.seed(1)
        self.x = mx.random.normal((1, 72, 64))

    def _close(self, a, b):
        self.assertLess(float(mx.max(mx.abs(a - b))), 1e-3)

    def test_matches_block_forward_in_one_slice(self):
        ref = self.layer(self.x, mask="causal", cache=None)
        win = FunnelQuantWindow(header_keep=48, window_size=512, store_quant_shards=False)
        out = self.layer.self_attn.forward_funnel_layer(self.layer, self.x, win, keep_ratio=1.0)
        self._close(out, ref)
        self.assertEqual(win.offset, 72)

    def test_window_carries_positions_across_slices(self):
        ref = self.layer(self.x, mask="causal", cache=None)
        win = FunnelQuantWindow(header_keep=48, window_size=512, store_quant_shards=False)
        attn = self.layer.self_attn
        a = attn.forward_funnel_layer(self.layer, self.x[:, :30], win, keep_ratio=1.0)
        b = attn.forward_funnel_layer(self.layer, self.x[:, 30:], win, keep_ratio=1.0)
        self._close(mx.concatenate([a, b], axis=1), ref)

    def test_pruning_without_output_gate(self):
        win = FunnelQuantWindow(header_keep=48, window_size=512, store_quant_shards=False)
        owners = np.array([0] * 40 + [1] * 32, dtype=np.int32)
        h, tok_idx = self.layer.self_attn.forward_funnel_layer(
            self.layer,
            self.x,
            win,
            keep_ratio=0.5,
            return_indices=True,
            owner_ids=owners,
            min_spans_per_owner=1,
        )
        n_keep = int(tok_idx.shape[0])
        self.assertLess(n_keep, 72)
        self.assertEqual(n_keep % 8, 0)
        self.assertEqual(h.shape, (1, n_keep, 64))
        self.assertEqual(win.offset, n_keep)


class StackDetectionTests(unittest.TestCase):
    def test_qwen3_stack_uses_streaming_funnel(self):
        eng = _engine_for(_tiny_qwen3(32))
        self.assertTrue(eng._plain_decoder_stack())
        self.assertTrue(eng._direct_layer_stack())
        self.assertEqual(eng._kv_funnel_layer(), 3)
        self.assertEqual(eng._peripheral_fa_layers(), list(range(24, 32)))
        self.assertTrue(eng._kv_stream_funnel_supported())

    def test_unknown_or_partial_stacks_fall_back(self):
        model = _tiny_qwen3(32)
        self.assertFalse(_engine_for(model, model_type="gemma3_text")._plain_decoder_stack())
        sliding = _engine_for(model, fa=list(range(0, 32, 2)))
        self.assertFalse(sliding._plain_decoder_stack())
        self.assertFalse(sliding._kv_stream_funnel_supported())


if __name__ == "__main__":
    unittest.main()
