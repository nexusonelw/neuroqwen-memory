"""Unit tests for post-recall KV visibility (anchor cues + targeted focus bias)
and paragraph-level anti-loop defenses (`detect_true_char_loop`, `ShortListLoopGuard`,
`_make_qwen35_native_processor`).

Run: .venv/bin/python tests/test_recall_and_paragraph_loop.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neuroqwen.engram_v9 import SubconsciousEngramEngine, WorkingSynapsePool
from neuroqwen.layers import PersistentSynapticAttention
from neuroqwen.salience import ShortListLoopGuard, detect_true_char_loop
from neuroqwen.surgery import BioBrainEngine


USER_LOOP_PARA = (
    "从记忆中我可以看到：\n"
    "1. `ingest_external_data_stream` 中有 `_fast_batch_encode` 用于批量编码\n"
    "2. 有 SQLite 数据库存储 `engrams` 表，包含 `token_ids_json`\n"
    "3. 有关于 `distill_global_intuition_stream` 的蒸馏过程\n\n"
    "我需要查看记忆中关于索引和查询的更多细节。让我分析记忆中已有的信息...\n\n"
)


def test_detect_true_char_loop_paragraph():
    # 1) Thinking mode catches 175-char verbatim paragraph immediately on rep #2!
    text_2x = "前面正常思考。\n\n" + USER_LOOP_PARA * 2
    cut_think = detect_true_char_loop(text_2x[-1800:], in_fence=False, formal_answer=False)
    assert cut_think == len(USER_LOOP_PARA), f"expected {len(USER_LOOP_PARA)}, got {cut_think}"

    # 2) Formal answer mode requires 3x for >=140-char paragraphs (not 2x)
    assert detect_true_char_loop(text_2x[-1400:], in_fence=False, formal_answer=True) == 0
    text_3x = "前面正常说明。\n\n" + USER_LOOP_PARA * 3
    cut_ans = detect_true_char_loop(text_3x[-1400:], in_fence=False, formal_answer=True)
    assert cut_ans > 0, "formal answer should catch 3x repeated 175-char paragraph"

    # 3) Decorative Markdown rules / ASCII wireframes must NOT false-trigger
    box = "┌" + "─" * 44 + "┐\n│ 模块 A │\n└" + "─" * 44 + "┘\n"
    assert detect_true_char_loop(box, in_fence=False, formal_answer=True) == 0
    assert detect_true_char_loop(box, in_fence=False, formal_answer=False) == 0

    # 4) Fenced repeated boilerplate code must NOT false-trigger under 5x
    code = "if err != nil {\n    return err\n}\n" * 4
    assert detect_true_char_loop(code, in_fence=True, formal_answer=True) == 0
    print("PASS test_detect_true_char_loop_paragraph")


def test_short_list_loop_guard_paragraph_and_boundary():
    # 1) Pre-tool thought + recall boundary + post-tool verbatim paragraph echo -> caught by rep #3
    g = ShortListLoopGuard(max_total_short_items=64, max_tiny_frag_run=16)
    pre_tool = (
        "用户问的是非常关键的问题：模型毕竟不认识这些，是基于 key 吗？\n\n"
        + USER_LOOP_PARA
        + "但我发现记忆中缺少一些关键细节。\n让我调用工具来补充记忆。\n"
    )
    assert not g.feed(pre_tool), "pre-tool single occurrence should not trip"
    ui_note = "\n\n🔍 [原生追索 recall_memory: 「key 检索」 → 已注入 5 块 (#607, #546, #370, #608, #547)]\n\n"
    g.advance_boundary(len(ui_note))
    assert not g.triggered
    # Post-tool rep #1 (overall occurrence #2) allowed once
    assert not g.feed(USER_LOOP_PARA), "2nd overall occurrence allowed once"
    # Post-tool rep #2 (overall occurrence #3) MUST trigger!
    assert g.feed(USER_LOOP_PARA), "3rd overall occurrence MUST trip ShortListLoopGuard!"
    assert g.trim_chars > 0

    # 2) Formal answer with repeated short Markdown headings must NOT trip
    g_ans = ShortListLoopGuard(allow_unique_long_list=True)
    formal_doc = ""
    for i in range(6):
        formal_doc += (
            f"## 模块 {i}\n\n"
            "### 核心机制\n"
            f"- 该模块负责处理阶段 {i} 的独立状态流转与内存隔离机制。\n\n"
            "**处理流程：**\n"
            f"1. 步骤 {i}A：执行独立预处理逻辑并验证第 {i} 组参数。\n"
            f"2. 步骤 {i}B：将阶段 {i} 的张量提交至 Metal 显存池。\n\n"
        )
    assert not g_ans.feed(formal_doc), "legit formal doc with repeated subheaders must NOT trip"

    # 3) Paraphrased semantic-loop numbered sections in `<think>` (tweaked headings, same stems)
    g_para = ShortListLoopGuard(max_total_short_items=64, max_tiny_frag_run=16)
    paraphrase_loop = (
        '7. **关于"南倭北虏"**：\n'
        '- #46 明确提到"正德帝、嘉靖帝因北方蒙古人以及东南沿海的倭寇问题而头疼不已"\n'
        '- #47 提到"以倭寇为名并活跃于巨港、婆罗洲、吕宋等地"，这似乎暗示倭寇活动范围更广\n'
        '这里可能存在表述上的不一致：#46 强调倭寇主要威胁东南沿海，而#47 提到倭寇活动范围更广，两者并不矛盾。\n\n'
        '8. **关于"南倭北虏"的时间线**：\n'
        '- #46 提到"南倭北虏"之祸，指明朝同时面临北方蒙古人和东南倭寇的问题\n'
        '- #47 提到"以倭寇为名并活跃于巨港、婆罗洲、吕宋等地的海盗集团"，这似乎暗示倭寇活动范围更广\n'
        '这里可能存在表述上的一致性：#46 强调倭寇对明朝东南沿海的威胁，而#47 提到倭寇活动范围更广，两者并不矛盾。\n\n'
        '9. **关于"南倭北虏"与"倭寇"的关系**：\n'
        '- #46 提到"南倭北虏"之祸，指同时面临北方蒙古人和东南倭寇的问题\n'
        '- #47 提到倭寇活动范围，但没有明确提到"南倭北虏"概念\n'
        '这可能是表述上的一致性问题：#46 使用了"南倭北虏"这一概念，而#47 只是描述了倭寇活动情况，两者并不矛盾。\n\n'
        '10. **关于"南倭北虏"与"倭寇"的表述一致性**：\n'
        '- #46 明确提出了"南倭北虏"概念，强调东南沿海的倭寇问题与北方蒙古人\n'
        '- #47 没有使用这个概念，只是描述了倭寇活动范围更广\n'
        '这可能是表述上的一致性问题，但考虑到#47 没有明确否定"南倭北虏"概念，应该不算矛盾。\n\n'
        '11. **关于"南倭北虏"的矛盾点**：\n'
        '- #46 明确提到"正德帝、嘉靖帝"时期面临"南倭北虏"之祸与东南沿海倭寇问题\n'
        '- #47 提到倭寇活动范围，但没有明确时间，只是描述了倭寇活动情况\n'
        '这里可能存在表述上的一致性问题：#46 强调倭寇对明朝的威胁，而#47 描述倭寇活动范围，两者并不矛盾。\n\n'
    )
    assert g_para.feed(paraphrase_loop), "paraphrased semantic-loop numbered sections in <think> MUST trip!"
    assert g_para.trim_chars > 0
    print("PASS test_short_list_loop_guard_paragraph_and_boundary")


def test_qwen35_native_clause_ngram_damper():
    class DummyTok:
        def encode(self, s, add_special_tokens=False):
            return []

        def decode(self, ids):
            if ids == [999]:
                return "────"
            return f"tok{ids[0]}"

    dummy = SimpleNamespace(
        tokenizer=DummyTok(),
        _q35_special_tids={},
        _get_qwen35_special_tids=lambda: {},
        _is_penalizable_token=lambda tid: True,
    )
    # 1) Thinking mode (`clause_ngram=10`):
    #    - 10-gram occurs twice earlier -> 3rd continuation gets >= 8.0 penalty
    p_think = BioBrainEngine._make_qwen35_native_processor(
        dummy, prompt_len=0, history_prefix=[], presence_penalty=0.0, clause_ngram=10
    )
    seq10 = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    # Two prior copies + trailing 9-token prefix `[10..18]`
    hist = seq10 + [50, 51] + seq10 + [60, 61] + seq10[:-1]
    logits = mx.zeros((1, 1024), dtype=mx.float32)
    out = p_think(mx.array(hist, dtype=mx.int32), logits)
    mx.eval(out)
    assert float(out[0, 19].item()) <= -7.9, f"expected -8.0 block, got {out[0, 19].item()}"
    assert float(out[0, 20].item()) == 0.0, "unrelated token should remain untouched"

    #    - 18-token full sentence occurs ONCE earlier -> 2nd continuation damped by -6.0 in think mode
    seq18 = list(range(100, 118))
    hist18 = seq18 + [200, 201] + seq18[:-1]
    out18 = p_think(mx.array(hist18, dtype=mx.int32), logits)
    mx.eval(out18)
    assert float(out18[0, 117].item()) <= -5.9, f"expected -6.0 damper, got {out18[0, 117].item()}"

    #    - Border token (999 -> "────") must NOT be penalized even on repeat
    seq_b = [30, 31, 32, 33, 34, 35, 36, 37, 38, 999]
    hist_b = seq_b + [40] + seq_b + [41] + seq_b[:-1]
    out_b = p_think(mx.array(hist_b, dtype=mx.int32), logits)
    mx.eval(out_b)
    assert float(out_b[0, 999].item()) == 0.0, "border token must stay unpenalized"

    # 2) Formal answer mode (`clause_ngram=14`):
    #    - 18-token 2nd-copy damper is OFF in formal mode; 14-token 3rd-copy block IS ON!
    p_ans = BioBrainEngine._make_qwen35_native_processor(
        dummy, prompt_len=0, history_prefix=[], presence_penalty=0.0, clause_ngram=14
    )
    out18_ans = p_ans(mx.array(hist18, dtype=mx.int32), logits)
    mx.eval(out18_ans)
    assert float(out18_ans[0, 117].item()) == 0.0, "formal mode should NOT damp 2nd copy"
    seq14 = list(range(300, 314))
    hist14 = seq14 + [400] + seq14 + [401] + seq14[:-1]
    out14_ans = p_ans(mx.array(hist14, dtype=mx.int32), logits)
    mx.eval(out14_ans)
    assert float(out14_ans[0, 313].item()) <= -7.9, "formal mode MUST block 3rd copy of 14-gram"
    print("PASS test_qwen35_native_clause_ngram_damper")


def test_format_recalled_anchor_cues():
    pool = WorkingSynapsePool()
    eng = SimpleNamespace(
        working_pool=pool,
        _CODE_SYM_DECL_RE=SubconsciousEngramEngine._CODE_SYM_DECL_RE,
        _fetch_raw_records=lambda keys: [],
    )
    db_path = ROOT / "brain_state_v9" / "lobes" / "v9lobe_905104d3" / "raw_vault.sqlite3"
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        pairs = []
        raw_total = 0
        for eid in (607, 546, 370, 608, 547):
            row = conn.execute("SELECT raw_text FROM engrams WHERE engram_id=?", (eid,)).fetchone()
            if row:
                pool.key_Previews[("v9lobe_905104d3", eid)] = row[0]
                pairs.append(("v9lobe_905104d3", eid))
                raw_total += len(row[0])
        conn.close()
        cues = SubconsciousEngramEngine._format_recalled_anchor_cues(eng, pairs)
        print("Sample recalled anchor cues:\n" + cues)
        assert "_attend_single_chunk" in cues
        assert "compute_multi_span_slot_attention" in cues
        assert "SubconsciousEngramEngine" in cues
        assert len(cues) < raw_total * 0.08, f"cues too large ({len(cues)} vs {raw_total})"

    # Plain prose chunk truncation check
    pool.key_Previews[("prose", 1)] = "这是一段很长的中文散文记录，包含大量详细背景故事。" * 10
    prose_cue = SubconsciousEngramEngine._format_recalled_anchor_cues(eng, [("prose", 1)])
    assert prose_cue.startswith("- #1: ") and len(prose_cue) <= 90 and prose_cue.endswith("...")
    print("PASS test_format_recalled_anchor_cues")


def test_attention_focus_bias_math():
    # Minimal mock PersistentSynapticAttention to verify decode-path focus bias math
    class MockAttn:
        pass

    attn = MockAttn()
    attn.num_key_value_heads = 2
    attn.num_attention_heads = 4
    attn.head_dim = 8
    attn.scale = 1.0 / np.sqrt(8.0)
    attn.persistent_qk = None
    attn.persistent_qv = None
    attn.persistent_full_k = None
    attn.persistent_full_v = None
    attn.body_slots = 0
    attn.rope_base_offset = 0
    attn.recent_focus_range = None
    attn.recent_focus_bias = 0.0
    attn._focus_bias_vec = None
    attn.capture_last_queries = False
    attn.sinks = None

    # 8 persistent slots: slots [0..4) have Value = 0, slots [4..8) (recalled!) have Value = +10
    k_pers = mx.ones((1, 2, 8, 8), dtype=mx.bfloat16)
    v_old = mx.zeros((1, 2, 4, 8), dtype=mx.bfloat16)
    v_new = mx.full((1, 2, 4, 8), 10.0, dtype=mx.bfloat16)
    v_pers = mx.concatenate([v_old, v_new], axis=2)

    k_sess = mx.ones((1, 2, 4, 8), dtype=mx.bfloat16)
    v_sess = mx.zeros((1, 2, 4, 8), dtype=mx.bfloat16)
    q = mx.ones((1, 4, 1, 8), dtype=mx.bfloat16)

    # Without focus bias: 4 slots of +10 out of 12 total equal-logit slots -> mean = 4/12 * 10 = 3.333
    PersistentSynapticAttention.set_persistent_full_precision(
        attn, k_pers, v_pers, body_slots=8, focus_range=(4, 8), focus_bias=0.0
    )
    out0 = PersistentSynapticAttention._fused_two_part_attention(attn, q, k_sess, v_sess, False)
    mx.eval(out0)
    val0 = float(mx.mean(out0).item())
    assert abs(val0 - 10.0 * (4.0 / 12.0)) < 0.15, f"unexpected unbiased mean {val0}"

    # With focus_bias = ln(2) ~= 0.693 on [4, 8): 4*2 / (8 + 4*2) * 10 = 8/16 * 10 = 5.0
    PersistentSynapticAttention.set_persistent_full_precision(
        attn, k_pers, v_pers, body_slots=8, focus_range=(4, 8), focus_bias=float(np.log(2.0))
    )
    out1 = PersistentSynapticAttention._fused_two_part_attention(attn, q, k_sess, v_sess, False)
    mx.eval(out1)
    val1 = float(mx.mean(out1).item())
    assert abs(val1 - 5.0) < 0.15, f"unexpected biased mean {val1}"

    # With boolean focus_mask on same slots: identical result!
    f_mask = np.array([False] * 4 + [True] * 4, dtype=bool)
    PersistentSynapticAttention.set_persistent_full_precision(
        attn, k_pers, v_pers, body_slots=8, focus_mask=f_mask, focus_bias=float(np.log(2.0))
    )
    out2 = PersistentSynapticAttention._fused_two_part_attention(attn, q, k_sess, v_sess, False)
    mx.eval(out2)
    val2 = float(mx.mean(out2).item())
    assert abs(val2 - 5.0) < 0.15, f"unexpected mask-biased mean {val2}"
    print(f"PASS test_attention_focus_bias_math (unbiased={val0:.3f}, biased={val1:.3f}, mask={val2:.3f})")


def test_parse_qwen35_tool_call_variants():
    cases = [
        "<tool_call>\n<function=recall_memory>\n<parameter=queries>layers.py | quantized_matmul</parameter>\n</function>\n</tool_call>",
        '<tool_call>\n<function=recall_memory>\n<parameter="queries">神经编码 | persistent_qk</parameter>\n</function>\n</tool_call>',
        "<tool_call>\n<function=recall_memory>\n<parameter=query>SubconsciousEngramEngine\n</function>\n</tool_call>",
        "<tool_call>\n<function=recall_memory>\n<parameter=keywords>compute_multi_span_slot_attention</parameter>\n</function>\n</tool_call>",
        '<tool_call>\n{"name": "recall_memory", "arguments": {"queries": "KV 注入 | ΔAttn"}}\n</tool_call>',
        '<tool_call>\n{"name": "recall_memory", "arguments": {"topic": ["layers.py", "engram_v9.py"]}}\n</tool_call>',
    ]
    for raw in cases:
        parsed = SubconsciousEngramEngine._parse_qwen35_tool_call_queries(raw)
        assert parsed, f"failed to parse tool_call variant: {raw}"
    print("PASS test_parse_qwen35_tool_call_variants")


def test_build_tool_response_live_kv_payload_dedup_and_cap():
    db_path = ROOT / "brain_state_v9" / "lobes" / "v9lobe_905104d3" / "raw_vault.sqlite3"
    if not db_path.exists():
        print("SKIP test_build_tool_response_live_kv_payload_dedup_and_cap (no ceshi db)")
        return
    conn = sqlite3.connect(str(db_path))
    rows = {}
    for eid in (609, 265, 546, 547, 370):
        r = conn.execute(
            "SELECT engram_id, created_at, raw_text, token_ids_json FROM engrams WHERE engram_id=?",
            (eid,),
        ).fetchone()
        if r:
            import json as _json
            rows[eid] = ("v9lobe_905104d3", int(r[0]), float(r[1]), str(r[2]), _json.loads(r[3]))
    conn.close()

    pool = WorkingSynapsePool()
    dummy_tok = SimpleNamespace(decode=lambda ids: f"<decoded {len(ids)} toks>")
    eng = SimpleNamespace(
        working_pool=pool,
        lobes={},
        brain=SimpleNamespace(tokenizer=dummy_tok),
        _CODE_SYM_DECL_RE=SubconsciousEngramEngine._CODE_SYM_DECL_RE,
        _fetch_raw_records=lambda keys: [rows[e] for _, e in keys if e in rows],
        _slice_records_to_hit_windows=lambda recs, hs: (recs, {}),
        _format_recalled_anchor_cues=lambda pairs: SubconsciousEngramEngine._format_recalled_anchor_cues(eng, pairs),
    )
    # `#609` and `#265` are mirrored duplicates of `server.py: _hot_switch_to_model_sync`!
    pairs = [("v9lobe_905104d3", e) for e in (609, 265, 546, 547, 370)]
    body, used_toks, slices = SubconsciousEngramEngine._build_tool_response_live_kv_payload(
        eng, pairs, hit_spans=None, max_total_tokens=3000, max_chunk_tokens=760
    )
    assert "正文与上方 #609 相同，已省略重复" in body, "mirrored duplicate #265 should be deduplicated!"
    assert "【记忆块 #546】" in body and "【记忆块 #547】" in body and "【记忆块 #370】" in body
    assert used_toks <= 3100, f"token cap exceeded: {used_toks}"
    print(f"PASS test_build_tool_response_live_kv_payload_dedup_and_cap (used_toks={used_toks}, slices={slices})")


if __name__ == "__main__":
    test_detect_true_char_loop_paragraph()
    test_short_list_loop_guard_paragraph_and_boundary()
    test_qwen35_native_clause_ngram_damper()
    test_format_recalled_anchor_cues()
    test_attention_focus_bias_math()
    test_parse_qwen35_tool_call_variants()
    test_build_tool_response_live_kv_payload_dedup_and_cap()
    print("ALL TESTS PASSED")
