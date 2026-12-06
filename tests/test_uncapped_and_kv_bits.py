"""Unit tests for zero-drop `uncapped` full K/V compilation and 2/3/4-bit KV quantization.

Runs fast on a tiny randomly initialized mlx_lm Qwen3 model (no downloaded weights needed).
Run: .venv/bin/python -m unittest tests/test_uncapped_and_kv_bits.py -v
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import types
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models import qwen3

from neuroqwen import index_storage
from neuroqwen.engram_v9 import (
    CorticalSynapticField,
    SubconsciousEngramEngine,
    V9LobeInfo,
    WorkingSynapsePool,
)
from neuroqwen.layers import (
    FunnelQuantWindow,
    PersistentStandardAttention,
    infer_quant_params,
)
from neuroqwen.salience import ShortListLoopGuard


def _tiny_qwen3_hd128(n_layers: int = 8) -> qwen3.Model:
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=256,
        num_hidden_layers=n_layers,
        intermediate_size=256,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=128,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        head_dim=128,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    mx.random.seed(7)
    model = qwen3.Model(args)
    model.set_dtype(mx.bfloat16)
    for idx, lyr in enumerate(model.model.layers):
        lyr.self_attn = PersistentStandardAttention(lyr.self_attn, layer_idx=idx)
    return model


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return [(ord(ch) % 100) + 1 for ch in text[:12]]


def _make_mini_engine(root: Path, model: qwen3.Model) -> SubconsciousEngramEngine:
    n = len(model.model.layers)

    class _NoOpCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    brain = types.SimpleNamespace(
        model=model,
        causal_lm=types.SimpleNamespace(model_type="qwen3"),
        text_model=model.model,
        model_family="standard_fa",
        fa_layer_indices=list(range(n)),
        gdn_layer_indices=[],
        tokenizer=_DummyTokenizer(),
        _header_ids=[1, 2, 3, 4],
        _footer_ids=[5, 6, 7, 8],
        EPISODE_GAP_SECONDS=3600.0,
        _boost_scratch_cache=lambda *_a, **_k: _NoOpCtx(),
        suspend_plasticity=lambda *_a, **_k: _NoOpCtx(),
        _mounted_single_lobe=None,
        _mounted_combo_key=None,
        context_window_tokens=4096,
        base_model_memory_bytes=0,
    )
    eng = object.__new__(SubconsciousEngramEngine)
    eng.brain = brain
    eng.state_dir = root
    eng.lobes_dir = root / "lobes"
    eng.lobes_dir.mkdir(parents=True, exist_ok=True)
    eng.manifest_path = root / "lobes_manifest.json"
    eng.current_model_path = "/fake/model"
    eng.current_model_id = "fake-model"
    eng.current_model_name = "fake-model"
    eng.lobes = {}
    eng.fields = {}
    eng.neural_indices = {}
    eng.doc_timestamps = {}
    eng.active_query_lobes = []
    eng.default_write_lobe = ""
    eng.working_pool = WorkingSynapsePool()
    eng._compiled_pool_cache = {}
    eng.cancel_ingest_requested = False
    eng.global_intuition_mode = "hybrid"
    eng._mounted_on_brain = False
    eng.default_thinking_level = "medium"
    eng.thinking_budget_override = None
    eng.default_max_tokens = 4096
    eng.short_term_residency = False
    eng._topology_cache = {}
    eng.last_live_mount = {}
    eng.last_gaze = {}
    return eng


def _populate_lobe(
    eng: SubconsciousEngramEngine,
    lobe_id: str,
    *,
    compile_policy: str = "uncapped",
    slot_budget: int = 128,
    kv_bits: int = 3,
    n_chunks: int = 6,
    tokens_per_chunk: int = 80,
) -> int:
    eng.lobes[lobe_id] = V9LobeInfo(
        lobe_id=lobe_id,
        name=lobe_id,
        created_at=time.time(),
        model_id="fake-model",
        model_path="/fake/model",
        model_name="fake-model",
        slot_budget=slot_budget,
        compile_policy=compile_policy,
        kv_bits=kv_bits,
        index_mode="kv_budget",
    )
    eng.fields[lobe_id] = CorticalSynapticField()
    eng.doc_timestamps[lobe_id] = {}
    eng.active_query_lobes = [lobe_id]
    eng.default_write_lobe = lobe_id

    base_ts = 1700000000.0
    total_toks = 0
    with eng._connect_db(lobe_id) as conn:
        for i in range(n_chunks):
            tids = [((i * 17 + j) % 120) + 1 for j in range(tokens_per_chunk)]
            conn.execute(
                "INSERT INTO engrams(created_at, raw_text, token_count, token_ids_json) "
                "VALUES (?, ?, ?, ?);",
                (base_ts + i * 10.0, f"chunk_{i}", len(tids), json.dumps(tids)),
            )
            total_toks += len(tids)
    eng._refresh_lobe_timestamps(lobe_id)
    return total_toks


class LowBitQuantLayerTests(unittest.TestCase):
    def test_infer_quant_params_and_funnel_window_disk_savings(self) -> None:
        mx.random.seed(11)
        k = mx.random.normal((1, 2, 1024, 256)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 1024, 256)).astype(mx.bfloat16)

        sizes = {}
        with tempfile.TemporaryDirectory() as tmp:
            for bits, gsz in ((4, 64), (3, 128), (2, 64), (1, 32)):
                win = FunnelQuantWindow(
                    header_keep=16,
                    window_size=64,
                    store_quant_shards=True,
                    quant_bits=bits,
                    quant_group_size=gsz,
                )
                win.append_kv(k[:, :, :512, :], v[:, :, :512, :])
                win.append_kv(k[:, :, 512:, :], v[:, :, 512:, :])
                qk, qv = win.finalize_quantized()
                self.assertEqual(infer_quant_params(qk, 256), (bits, gsz))
                self.assertEqual(infer_quant_params(qv, 256), (bits, gsz))

                # Verify seed_from_persistent works with non-4-bit shards
                win2 = FunnelQuantWindow(
                    header_keep=16,
                    window_size=64,
                    store_quant_shards=True,
                    quant_bits=bits,
                    quant_group_size=gsz,
                )
                win2.seed_from_persistent(qk, qv, body_slots=1024)
                self.assertEqual(win2.offset, 1024)
                self.assertEqual(win2.win_k.shape, (1, 2, 80, 256))

                p = Path(tmp) / f"kv_{bits}b_{gsz}.safetensors"
                index_storage.save_index(
                    p,
                    {
                        "kw": qk[0], "ks": qk[1], "kb": qk[2],
                        "vw": qv[0], "vs": qv[1], "vb": qv[2],
                    },
                )
                sizes[bits] = p.stat().st_size

        self.assertLess(sizes[1], sizes[2])
        self.assertLess(sizes[2], sizes[3])
        self.assertLess(sizes[3], sizes[4])

    def test_persistent_attention_supports_1_2_3_4_bits_automatically(self) -> None:
        model = _tiny_qwen3_hd128(n_layers=2)
        attn: PersistentStandardAttention = model.model.layers[0].self_attn
        mx.random.seed(3)
        k_ref = mx.random.normal((1, 2, 128, 128)).astype(mx.bfloat16)
        v_ref = mx.random.normal((1, 2, 128, 128)).astype(mx.bfloat16)
        q_dec = mx.random.normal((1, 4, 1, 128)).astype(mx.bfloat16)
        q_pre = mx.random.normal((1, 4, 8, 128)).astype(mx.bfloat16)

        for bits, gsz in ((4, 64), (3, 128), (2, 64), (1, 32)):
            qk = mx.quantize(k_ref, group_size=gsz, bits=bits)
            qv = mx.quantize(v_ref, group_size=gsz, bits=bits)
            attn.set_persistent_quantized(qk, qv, body_slots=128)
            self.assertEqual(attn.persistent_k_bits, bits)
            self.assertEqual(attn.persistent_k_group_size, gsz)
            self.assertEqual(attn.persistent_v_bits, bits)
            self.assertEqual(attn.persistent_v_group_size, gsz)

            out_dec = attn._fused_two_part_attention(q_dec, None, None, causal_sess=False)
            out_pre = attn._fused_two_part_attention(q_pre, None, None, causal_sess=True)
            mass = attn.compute_persistent_slot_attention(q_pre)
            mx.eval(out_dec, out_pre, mass)
            self.assertEqual(out_dec.shape, (1, 4, 1, 128))
            self.assertEqual(out_pre.shape, (1, 4, 8, 128))
            self.assertEqual(mass.shape, (128,))
            self.assertFalse(bool(mx.any(mx.isnan(out_dec)).item()))
            self.assertFalse(bool(mx.any(mx.isnan(mass)).item()))


class UncappedZeroDropAndEngramTests(unittest.TestCase):
    def test_uncapped_keeps_100_percent_tokens_above_slot_budget(self) -> None:
        model = _tiny_qwen3_hd128(n_layers=8)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_mini_engine(Path(tmp), model)
            # 6 chunks * 80 tokens = 480 raw tokens, well above slot_budget=128!
            raw_toks = _populate_lobe(
                eng,
                "lobe_uncapped",
                compile_policy="uncapped",
                slot_budget=128,
                kv_bits=3,
                n_chunks=6,
                tokens_per_chunk=80,
            )
            done = None
            for evt in eng.distill_global_intuition_stream(lobe_id="lobe_uncapped", force_rebuild=True):
                if evt.get("stage") == "done":
                    done = evt
            self.assertIsNotNone(done)
            fld = eng.fields["lobe_uncapped"]
            owned = int(np.count_nonzero(fld.slot_engram_ids >= 0))
            self.assertEqual(owned, raw_toks, "uncapped mode MUST preserve 100% of raw tokens")
            self.assertFalse(eng._field_is_compressed(fld))
            self.assertEqual(fld.kv_bits, 3)
            self.assertEqual(fld.kv_group_size, 128)
            self.assertEqual(done["kv_bits"], 3)

            # Status must NOT report over_budget when uncapped
            status = eng.get_status()
            card = next(c for c in status["lobes"] if c["lobe_id"] == "lobe_uncapped")
            self.assertFalse(card["over_budget"])
            self.assertEqual(card["kv_bits"], 3)
            self.assertEqual(card["intuition_48mb"]["kv_bits"], 3)

            # Reload from disk and verify exact kv_bits / kv_group_size restoration
            eng.fields["lobe_uncapped"].clear()
            reloaded = eng._ensure_lobe_field_loaded("lobe_uncapped")
            self.assertTrue(reloaded.ready)
            self.assertEqual(reloaded.kv_bits, 3)
            self.assertEqual(reloaded.kv_group_size, 128)
            self.assertEqual(int(np.count_nonzero(reloaded.slot_engram_ids >= 0)), raw_toks)

            # Switching kv_bits to 2 via update_lobe_settings triggers needs_compile and shrinks disk on sync
            upd = eng.update_lobe_settings("lobe_uncapped", kv_bits=2)
            self.assertTrue(upd["kv_bits_changed"])
            self.assertTrue(upd["needs_compile"])
            self.assertFalse(upd["over_budget"])
            sz_3b = eng._synapses_path("lobe_uncapped").stat().st_size
            for _ in eng.distill_global_intuition_stream(lobe_id="lobe_uncapped", force_rebuild=False):
                pass
            fld2 = eng.fields["lobe_uncapped"]
            self.assertEqual(fld2.kv_bits, 2)
            self.assertEqual(fld2.kv_group_size, 64)
            self.assertEqual(int(np.count_nonzero(fld2.slot_engram_ids >= 0)), raw_toks)
            self.assertLess(eng._synapses_path("lobe_uncapped").stat().st_size, sz_3b)

            # Contrast: `full_rebuild` policy MUST still obey `slot_budget`
            _populate_lobe(
                eng,
                "lobe_budgeted",
                compile_policy="full_rebuild",
                slot_budget=128,
                kv_bits=3,
                n_chunks=6,
                tokens_per_chunk=80,
            )
            for _ in eng.distill_global_intuition_stream(lobe_id="lobe_budgeted", force_rebuild=True):
                pass
            fld_b = eng.fields["lobe_budgeted"]
            self.assertLess(int(np.count_nonzero(fld_b.slot_engram_ids >= 0)), raw_toks)

    def test_1bit_and_2bit_skip_instant_foveation_while_3bit_uses_it(self) -> None:
        model = _tiny_qwen3_hd128(n_layers=8)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_mini_engine(Path(tmp), model)
            for lid, bits, expect_instant, expect_live_fa in (
                ("lobe_1b", 1, False, False),
                ("lobe_2b", 2, False, True),
                ("lobe_3b", 3, True, True),
            ):
                _populate_lobe(
                    eng, lid, compile_policy="uncapped", slot_budget=128, kv_bits=bits,
                    n_chunks=3, tokens_per_chunk=40,
                )
                for _ in eng.distill_global_intuition_stream(lobe_id=lid, force_rebuild=True):
                    pass
                fld = eng.fields[lid]
                self.assertEqual(fld.kv_bits, bits)
                self.assertEqual(fld.kv_group_size, {1: 128, 2: 64, 3: 128}[bits])
                self.assertFalse(eng._field_is_compressed(fld))
                # 1-bit stores K-only on gaze layers; 2/3-bit keep full peripheral FA layers
                if bits == 1:
                    self.assertEqual(fld.fa_qv, {})
                    for idx in eng._gaze_kv_owner_layers():
                        self.assertIn(idx, fld.fa_qk)
                else:
                    for idx in eng.brain.fa_layer_indices:
                        self.assertIn(idx, fld.fa_qk)
                ok = eng._try_instant_synaptic_foveation([(lid, 1)])
                self.assertEqual(ok, expect_instant)
                # 1-bit keeps FA unmounted in hybrid live-mount so 1-bit V noise never corrupts text
                live_ok = eng._mount_peripheral_field_live(
                    fld.post_gdn_conv, fld.post_gdn_state, fld.fa_qk, fld.fa_qv, fld.total_slots
                )
                self.assertEqual(live_ok, expect_live_fa)

            # Verify 1-bit < 2-bit < 3-bit disk file size ordering
            sz_1b = eng._synapses_path("lobe_1b").stat().st_size
            sz_2b = eng._synapses_path("lobe_2b").stat().st_size
            sz_3b = eng._synapses_path("lobe_3b").stat().st_size
            self.assertLess(sz_1b, sz_2b)
            self.assertLess(sz_2b, sz_3b)

            # Verify multi-lobe fusion of mismatched 1-bit (K-only) + 2-bit + 3-bit lobes succeeds cleanly
            _, _, comb_qk, comb_qv, _, _, tot_s = eng._assemble_combined_peripheral_field(
                ["lobe_1b", "lobe_2b", "lobe_3b"]
            )
            self.assertEqual(
                tot_s,
                eng.fields["lobe_1b"].total_slots
                + eng.fields["lobe_2b"].total_slots
                + eng.fields["lobe_3b"].total_slots,
            )
            self.assertTrue(len(comb_qk) > 0)
            self.assertEqual(len(comb_qv), 0)

    def test_legacy_4bit_file_without_kv_bits_tensor_loads_cleanly(self) -> None:
        model = _tiny_qwen3_hd128(n_layers=8)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_mini_engine(Path(tmp), model)
            _populate_lobe(
                eng, "lobe_legacy", compile_policy="uncapped", kv_bits=4,
                n_chunks=2, tokens_per_chunk=32,
            )
            for _ in eng.distill_global_intuition_stream(lobe_id="lobe_legacy", force_rebuild=True):
                pass
            # Strip `kv_bits` and `kv_group_size` from the saved file to emulate a legacy v9 file
            st_p = eng._synapses_path("lobe_legacy")
            raw = index_storage.load_index(st_p)
            raw.pop("kv_bits", None)
            raw.pop("kv_group_size", None)
            index_storage.save_index(st_p, raw)

            eng.fields["lobe_legacy"].clear()
            reloaded = eng._ensure_lobe_field_loaded("lobe_legacy")
            self.assertTrue(reloaded.ready)
            self.assertEqual(reloaded.kv_bits, 4)
            self.assertEqual(reloaded.kv_group_size, 64)

    def test_shift_quantized_keys_handles_partial_rot_in_gs128(self) -> None:
        model = _tiny_qwen3_hd128(n_layers=2)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_mini_engine(Path(tmp), model)
            mx.random.seed(99)
            k = mx.random.normal((1, 2, 16, 256)).astype(mx.bfloat16)
            rot = 64
            theta = np.power(10000.0, -np.arange(rot // 2, dtype=np.float64) * 2.0 / rot)
            delta = np.arange(-16, 0, dtype=np.int64)
            for bits, gsz in ((4, 64), (3, 128), (2, 64), (1, 32)):
                qk = mx.quantize(k, group_size=gsz, bits=bits)
                shifted = eng._shift_quantized_keys(qk, delta, rot, theta, bits=bits, group_size=gsz)
                self.assertEqual(infer_quant_params(shifted, 256), (bits, gsz))
                # Trailing non-rotary dims beyond cover_dims must be bit-identical
                cover = ((rot + gsz - 1) // gsz) * gsz
                w_rot = (cover * bits) // 32
                np.testing.assert_array_equal(
                    np.asarray(shifted[0][..., w_rot:]),
                    np.asarray(qk[0][..., w_rot:]),
                )

    def test_formal_answer_paraphrased_prose_loop_trips_without_false_positives(self) -> None:
        # 1) Real user regression: paraphrased 4-paragraph formal-answer loop with 1-word tweaks
        g_loop = ShortListLoopGuard(
            max_total_short_items=160,
            max_tiny_frag_run=24,
            allow_unique_long_list=True,
        )
        paraphrase_loop = (
            "根据从长期记忆库检索的内容，其中明确提到了“明朝嘉靖年间的内阁大学土严嵩”，但并没有明确提到“严嵩父子”。\n\n"
            "不过，记忆中确实提到了严嵩的受贿行为：“明朝嘉靖年间的内阁大学土严嵩虽然也以受贿而恶名昭著，但他在受贿的数额上尚不能与和珅相提并论。”\n\n"
            "根据从长期记忆库检索的内容（记忆块 #170），其中明确提到了“明朝嘉靖年间的内阁大学士严嵩”，但并没有明确提到“严嵩父子”。\n\n"
            "不过，记忆中确实提到了严嵩的受贿行径，说他“以受贿而恶名昭著，但他在受贿数额上尚不能与和珅相提并论”。\n\n"
            "根据检索结果，记忆中只提到了“明朝嘉靖年间的内阁大学士严嵩”，没有明确提到“严嵩父子”这一组合。\n\n"
            "需要指出的是，记忆中确实提到了严嵩的受贿行为，说他“以受贿恶名昭著，但在受贿数额上尚不能与和珅相提并论”。\n\n"
            "根据检索内容，记忆中仅仅提到了“明朝嘉靖年间的内阁大学士严嵩”，并未明确提及“严嵩父子”。\n\n"
            "综上所述，记忆中只提及严嵩受贿恶名昭著但数额尚不能与和珅相提并论，并未提到严嵩父子。\n"
        )
        self.assertTrue(
            g_loop.feed(paraphrase_loop),
            "Formal-answer paraphrased prose loop MUST trip ShortListLoopGuard!",
        )

        # 2) Legitimate rich multi-section historical formal answer MUST NOT trip
        g_legit = ShortListLoopGuard(
            max_total_short_items=160,
            max_tiny_frag_run=24,
            allow_unique_long_list=True,
        )
        legit_answer = (
            "## 一、万历时期的财政危机\n\n"
            "明朝为万历三大征（援朝战争、宁夏之乱、播州之乱）花费了数以千万计的银两，而常规经费每年仅四百万两。\n\n"
            "万历三十年皇太子朱常洛大婚，操办婚事花费二百多万两白银，是父亲万历帝大婚费用的两倍还多。\n\n"
            "万历二十四年开始派遣矿税太监征收矿税，陈奉在湖广勒索大户人家，甚至谎称宅基下有矿脉。\n\n"
            "万历二十九年江南苏州爆发两千多名丝织工人纵火打砸事件，反抗矿税太监的残酷搜刮。\n\n"
            "## 二、崇祯年间明朝灭亡评价\n\n"
            "崇祯帝自杀前在衣襟写下任贼分裂无伤百姓一人的遗言，说明他并非典型的亡国昏君。\n\n"
            "广为流传的评价指出明之亡非亡于崇祯实亡于万历，在半个世纪的积弊之后明帝国已积重难返。\n\n"
            "崇祯十七年三月十八日李自成大顺军合围北京，近卫军一触即溃，外城于傍晚失守。\n\n"
            "清军随后借机入关并在山海关击败大顺军，最终建立起统治全国近三百年的清王朝。\n"
        )
        self.assertFalse(
            g_legit.feed(legit_answer),
            "Legitimate multi-paragraph formal answer must NOT false-trigger!",
        )

        # 3) Real user regression #2: short shrinking/mutating prefix spiral (<24 chars/line)
        #    MUST trip early (within first 6 lines, NOT after 44 lines)!
        g_shrink = ShortListLoopGuard(
            max_total_short_items=160,
            max_tiny_frag_run=24,
            allow_unique_long_list=True,
        )
        shrink_lines = [
            "根据记忆库中的信息，本书确实提到了严嵩父子，但具体是严鸿逵（严嵩的后代）\n\n",
            "根据记忆库中的信息，本书确实提到了严嵩父子，但具体是严鸿逵（严嵩的后代）\n\n",
            "根据记忆库中的信息，本书确实提到了严嵩父子，但具体是严洪逵（严嵩的后代）\n\n",
            "根据记忆库中的信息，严洪逵是严嵩的后代，在清朝雍正年间被处死。\n\n",
            "根据记忆库中的信息，严洪逵是严嵩的后代，在清朝雍正年间被处死。\n\n",
            "根据记忆库中的信息，严洪逵是严嵩的后代。\n\n",
            "根据记忆库中的信息，严洪逵是严洪逵。\n\n",
            "根据记忆库中的信息，洪逵是严洪逵的后代。\n\n",
        ]
        tripped_at = -1
        for i_ln, ln in enumerate(shrink_lines, 1):
            if g_shrink.feed(ln):
                tripped_at = i_ln
                break
        self.assertGreater(tripped_at, 0, "Shrinking prefix spiral MUST trip ShortListLoopGuard!")
        self.assertLessEqual(tripped_at, 6, f"Expected early trip <= line 6, tripped at line {tripped_at}")

        # 4) Parallel-opening legitimate historical prose (same 6-char prefix, diverse content) MUST NOT trip
        g_para = ShortListLoopGuard(
            max_total_short_items=160,
            max_tiny_frag_run=24,
            allow_unique_long_list=True,
        )
        parallel_legit = (
            "根据历史文献的记载，朱元璋在洪武年间废除丞相制度并设立锦衣卫加强集权。\n\n"
            "根据历史文献的记载，郑和七下西洋最远抵达东非红海沿岸并开展朝贡贸易。\n\n"
            "根据历史文献的记载，张居正在万历初年推行一条鞭法与考成法大幅充盈国库。\n\n"
            "根据历史文献的记载，戚继光在东南沿海编练戚家军并发明鸳鸯阵成功平定倭患。\n\n"
            "根据历史文献的记载，徐光启翻译几何原本并编撰农政全书推动明末科技交流。\n\n"
            "根据历史文献的记载，康熙帝平定三藩收复台湾并与俄国签订尼布楚条约划定疆界。\n"
        )
        self.assertFalse(
            g_para.feed(parallel_legit),
            "Legitimate diverse prose sharing an opening phrase must NOT false-trigger!",
        )

    def test_uncapped_slice1024_async_packing_mixed_and_incremental_chunks(self) -> None:
        """Verify SLICE=1024 + constant-shape packing + async_eval preserves 100% exact
        per-engram token ownership across short & oversized (>1024) chunks and incremental append."""
        # 12 layers -> _peripheral_fa_layers()=[4..11], _kv_funnel_layer()=1 -> streaming funnel path!
        model = _tiny_qwen3_hd128(n_layers=12)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_mini_engine(Path(tmp), model)
            self.assertTrue(eng._kv_stream_funnel_supported())
            lid = "lobe_slice1024"
            eng.lobes[lid] = V9LobeInfo(
                lobe_id=lid,
                name=lid,
                created_at=time.time(),
                model_id="fake-model",
                model_path="/fake/model",
                model_name="fake-model",
                slot_budget=512,
                compile_policy="uncapped",
                kv_bits=1,
                index_mode="kv_budget",
            )
            eng.fields[lid] = CorticalSynapticField()
            eng.doc_timestamps[lid] = {}
            eng.active_query_lobes = [lid]
            eng.default_write_lobe = lid

            # Mix of short and >1024 oversized chunks totaling 4,400 tokens (>4 slices of 1024)
            initial_sizes = [300, 1500, 200, 2100, 300]
            base_ts = 1700000000.0
            expected_counts = {}
            with eng._connect_db(lid) as conn:
                for i, sz in enumerate(initial_sizes):
                    tids = [((i * 31 + j) % 120) + 1 for j in range(sz)]
                    cur = conn.execute(
                        "INSERT INTO engrams(created_at, raw_text, token_count, token_ids_json) "
                        "VALUES (?, ?, ?, ?);",
                        (base_ts + i * 5.0, f"mix_{i}", len(tids), json.dumps(tids)),
                    )
                    expected_counts[int(cur.lastrowid)] = len(tids)
            eng._refresh_lobe_timestamps(lid)

            prog_evts = []
            done_evt = None
            for evt in eng.distill_global_intuition_stream(lobe_id=lid, force_rebuild=True):
                if evt.get("stage") == "progress":
                    prog_evts.append(evt)
                elif evt.get("stage") == "done":
                    done_evt = evt

            self.assertIsNotNone(done_evt)
            self.assertGreaterEqual(len(prog_evts), 2, "Expected smooth progress updates across 4+ slices")
            for p in prog_evts:
                self.assertGreater(p["tokens_per_sec"], 0)
                self.assertGreater(p["cur_slots"], 0)

            fld = eng.fields[lid]
            self.assertEqual(fld.kv_bits, 1)
            self.assertEqual(fld.kv_group_size, 128)
            self.assertEqual(fld.fa_qv, {})
            self.assertEqual(
                int(np.count_nonzero(fld.slot_engram_ids >= 0)),
                sum(initial_sizes),
            )
            for eid, cnt in expected_counts.items():
                self.assertEqual(
                    int(np.count_nonzero(fld.slot_engram_ids == eid)),
                    cnt,
                    f"Exact slot ownership mismatch for engram #{eid}",
                )
            for idx, qk in fld.fa_qk.items():
                self.assertEqual(int(qk[0].shape[2]), fld.total_slots)
                self.assertFalse(bool(mx.any(mx.isnan(qk[1])).item()))

            # Incremental append of mixed short + >1024 chunks on top of existing field
            append_sizes = [400, 1300]
            with eng._connect_db(lid) as conn:
                for k, sz in enumerate(append_sizes):
                    tids = [((k * 47 + j) % 120) + 1 for j in range(sz)]
                    cur = conn.execute(
                        "INSERT INTO engrams(created_at, raw_text, token_count, token_ids_json) "
                        "VALUES (?, ?, ?, ?);",
                        (base_ts + (len(initial_sizes) + k) * 5.0, f"inc_{k}", len(tids), json.dumps(tids)),
                    )
                    expected_counts[int(cur.lastrowid)] = len(tids)
            eng._refresh_lobe_timestamps(lid)

            done_inc = None
            for evt in eng.distill_global_intuition_stream(lobe_id=lid, force_rebuild=False):
                if evt.get("stage") == "done":
                    done_inc = evt
            self.assertIsNotNone(done_inc)
            fld2 = eng.fields[lid]
            self.assertEqual(
                int(np.count_nonzero(fld2.slot_engram_ids >= 0)),
                sum(initial_sizes) + sum(append_sizes),
            )
            for eid, cnt in expected_counts.items():
                self.assertEqual(
                    int(np.count_nonzero(fld2.slot_engram_ids == eid)),
                    cnt,
                    f"Exact incremental slot ownership mismatch for engram #{eid}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
