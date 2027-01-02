"""Comprehensive unit tests for Steno 3.5.4 + V16 Unified Complete modules (calendar, pruner, assistant folder, engine)."""
from __future__ import annotations

import datetime as dt
import os
import pytest

from reme.twinwake.steno_v3.l4_renderer import ANTI_FABRICATION_CONTRACT, count_tokens
from reme.twinwake.steno_v3.v16_calendar import (
    attach_english_calendar_clues,
    extract_calendar_clues,
    resolve_relative_expr,
)
from reme.twinwake.steno_v3.v16_pruner import (
    choose_v16_short_drop_ids,
    fold_assistant_smart_v2,
    select_and_pack_long_assistant,
)
from reme.twinwake.steno_v3.v16_complete import (
    StenoCompleteV16Engine,
    detect_scene,
    get_complete_v16_env,
)


def test_resolve_relative_expr_calendar_math():
    mon = dt.date(2023, 5, 8)  # Monday
    assert resolve_relative_expr(mon, "yesterday") == "7 May 2023 (Sun)"
    assert resolve_relative_expr(mon, "tomorrow") == "9 May 2023 (Tue)"
    assert resolve_relative_expr(mon, "last Friday") == "5 May 2023 (Fri)"
    assert resolve_relative_expr(mon, "next Wednesday") == "10 May 2023 (Wed)"
    assert resolve_relative_expr(mon, "two weeks ago") == "24 April 2023 (Mon)"
    assert resolve_relative_expr(mon, "3 days ago") == "5 May 2023 (Fri)"
    assert resolve_relative_expr(mon, "last month") == "April 2023"
    assert resolve_relative_expr(mon, "last year") == "2022"
    assert resolve_relative_expr(mon, "last weekend") == "6–7 May 2023"
    # Leap year boundary
    mar1 = dt.date(2024, 3, 1)
    assert resolve_relative_expr(mar1, "yesterday") == "29 February 2024 (Thu)"


def test_attach_english_calendar_clues_verbatim_and_budget():
    user_line = "Caroline: I went to the support group yesterday and loved it."
    payload = (
        f"[2023-05-08T13:56:00+08:00] 用户：{user_line}\n\n"
        f"{ANTI_FABRICATION_CONTRACT}"
    )
    top_blocks = [{"date": "2023-05-08T13:56:00+08:00", "user": user_line, "assistant": ""}]
    new_pay, new_tok = attach_english_calendar_clues(
        payload, "When did Caroline go to the support group?", top_blocks, budget=4500
    )
    assert user_line in new_pay
    assert "[2023-05-08 Mon 13:56:00+08:00]" in new_pay
    assert "MonT" not in new_pay
    assert "[Calendar Reference]" in new_pay
    assert "7 May 2023 (Sun)" in new_pay
    assert new_pay.endswith(ANTI_FABRICATION_CONTRACT)
    assert new_tok == count_tokens(new_pay) <= 4500

    # Non-temporal query should NOT inject [Calendar Reference]
    non_t_pay, _ = attach_english_calendar_clues(
        payload, "What is Caroline's favorite hobby?", top_blocks, budget=4500
    )
    assert "[Calendar Reference]" not in non_t_pay
    assert user_line in non_t_pay

    # Tight budget fallback never overflows
    tight_pay, tight_tok = attach_english_calendar_clues(
        payload, "When did Caroline go?", top_blocks, budget=count_tokens(payload)
    )
    assert tight_tok <= count_tokens(payload)
    assert tight_pay.endswith(ANTI_FABRICATION_CONTRACT)


def test_fold_assistant_smart_v2_invariants():
    long_essay = " ".join(["This is a very long irrelevant recipe paragraph about baking bread."] * 40)
    qt = {"marathon", "boston"}

    # Rank 1 with short reply -> verbatim
    assert fold_assistant_smart_v2("Sure, noted!", "I ran Boston marathon.", qt, is_asst_query=False, rank=1) == "Sure, noted!"
    # Past-tense assistant query -> Top 6 verbatim even if long
    assert fold_assistant_smart_v2(long_essay, "Give me a recipe.", qt, is_asst_query=True, rank=5) == long_essay
    # Rank 3 irrelevant long essay on user query -> omitted cleanly (no placeholder clutter)
    assert fold_assistant_smart_v2(long_essay, "I ran Boston marathon.", qt, is_asst_query=False, rank=3) == ""
    # Rank 1 irrelevant long essay on user query -> folded to concise opening (not 600-tok wall)
    r1 = fold_assistant_smart_v2(long_essay, "I ran Boston marathon.", qt, is_asst_query=False, rank=1)
    assert count_tokens(r1) < 80 and r1.endswith("[...]")


def test_choose_v16_short_drop_ids_protects_anchors_and_neighbors():
    blocks = []
    for i in range(40):
        blocks.append({
            "id": i,
            "rank": i + 1,
            "protected": (i == 0),
            "in_base": (i < 15),
            "session_id": "s1" if i < 10 else f"s{i}",
            "turn": i + 1,
            "views15": [{
                "main_rank_logits": 6.0 if i == 0 else (-2.0 - 0.1 * i),
                "memory_rank_logits": 5.5 if i == 0 else (-2.5 - 0.1 * i),
                "lora_rank_logits": 5.8 if i == 0 else (-2.2 - 0.1 * i),
                "main_keep_prob": 0.95 if i == 0 else 0.02,
                "memory_keep_prob": 0.90 if i == 0 else 0.02,
                "lora_keep_prob": 0.92 if i == 0 else 0.02,
            }],
        })
    c15 = [3.0 if i == 0 else (-2.5 - 0.05 * i) for i in range(40)]
    desc = {"query": "Where did Alice buy her violin?", "n_query": 1, "blocks": blocks}
    drops = choose_v16_short_drop_ids(desc, c15)
    drop_set = set(drops)
    # Protected block 0 and ±1 neighbor block 1 must NEVER be dropped
    assert 0 not in drop_set
    assert 1 not in drop_set
    # Tail low-confidence filler on sharp single-hop query SHOULD be dropped
    assert len(drops) >= 15
    assert len(drops) < len(blocks)


def test_select_and_pack_long_assistant_preserves_verbatim_user_and_budget():
    long_asst = " ".join(["Here is an exhaustive 500-word essay with extra background details."] * 45)
    cands = [
        {
            "rid": f"t{i}", "turn": i, "session_id": f"s{i % 5}",
            "time": f"2023-05-{10 + (i % 15):02d}T10:00:00+08:00",
            "user": f"My unique user fact number {i} happened yesterday.",
            "assistant": long_asst,
            "b_score": 5.0 - 0.3 * i, "main_kp": max(0.01, 0.9 - 0.05 * i), "has06": True,
        }
        for i in range(1, 30)
    ]
    payload, ftok, picked = select_and_pack_long_assistant(
        "When did my unique user fact number 1 happen?", cands, total_budget=4500, add_calendar=True
    )
    assert "My unique user fact number 1 happened yesterday." in payload
    assert payload.endswith(ANTI_FABRICATION_CONTRACT)
    assert ftok == count_tokens(payload) <= 2200
    assert "[Calendar Reference]" in payload
    assert len(picked) >= 4


def test_complete_env_and_cpu_fallback_engine():
    from types import SimpleNamespace as NS

    env = get_complete_v16_env()
    assert env["STENO_354_UNIFIED_INDEX"] == "1"
    assert env["STENO_354_PRECLIFF_FUSION"] == "1"
    assert env["STENO_351_TAIL_MMR_LAMBDA"] == "0.78"
    assert env["STENO_354_V4_DUE_FULL_CHAIN"] == "1"
    assert env["STENO_353_M02_TIERED_PACK"] == "1"
    eng = StenoCompleteV16Engine(backbone_dir=None, device="cpu_fallback")
    assert not eng.has_reranker

    # 3-regime physical scene router: short_3view vs long_fast_06b vs mega-doc cpu_w2
    def _mk_ev(u_words: int, a_words: int):
        u = " ".join(["fact"] * u_words)
        a = " ".join(["detail"] * a_words)
        return {
            f"t{i}": NS(source={"utterances": [{"speaker": "user", "text": u}, {"speaker": "assistant", "text": a}]})
            for i in range(1, 12)
        }

    assert detect_scene(_mk_ev(20, 20), [f"t{i}" for i in range(1, 12)]) == "v17_single_view"
    assert detect_scene(_mk_ev(30, 260), [f"t{i}" for i in range(1, 12)]) == "v17_single_view"
    assert detect_scene(_mk_ev(110, 1200), [f"t{i}" for i in range(1, 12)]) == "cpu_w2"


def test_steno_354_final_invariants_h3_tc_fusion_and_capped_packer(monkeypatch):
    from reme.twinwake.nextgen_v12._p0b1_tracks import adaptive_pool_size
    from reme.twinwake.steno_v3.l4_renderer import ANTI_FABRICATION_CONTRACT, _compact_iso_ts, clean_assistant_safe
    from reme.twinwake.steno_v3.v16_calendar import attach_english_calendar_clues
    from reme.twinwake.steno_v3.v16_complete import _compute_conf_boost_fusion
    from reme.twinwake.steno_v3.v17_packer import pack_v17_card, prune_assistant_text_with_v17

    # 1. COMPLETE_V16_BASE_ENV verified flags (SinglePoolPrior OFF, H3 + FINAL_TC ON)
    env = get_complete_v16_env()
    assert env["STENO_354_SINGLE_POOL_PRIOR"] == "0"
    assert env["STENO_354_UNIFIED_POOL_240"] == "1"
    assert env["STENO_354_D2_EMIT_200"] == "0"
    assert env["STENO_TC_PURE_HEADER"] == "1"
    assert env["STENO_TC_CLEAN_ASST"] == "1"
    assert env["STENO_TC_ANTI_PAD"] == "0"

    # 2. H3 small-corpus cap=240 fix (gated)
    monkeypatch.setenv("STENO_354_UNIFIED_POOL_240", "1")
    assert adaptive_pool_size(180) == 180
    assert adaptive_pool_size(500) == 240
    monkeypatch.setenv("STENO_354_UNIFIED_POOL_240", "0")
    assert adaptive_pool_size(180) == 120

    # 3. Pure-numeric timestamp + safe assistant cleanup + Chinese calendar bleed block
    assert _compact_iso_ts("2026-03-14T10:30:00+08:00") == "2026-03-14 10:30"
    assert _compact_iso_ts("2026-03-14T00:00:00+00:00") == "2026-03-14"
    cleaned = clean_assistant_safe("Sure! Here is a summary:\n## Details\n**Important** value is 42.\n\nLet me know if you need more help!")
    assert "Important value is 42." in cleaned
    assert "**" not in cleaned
    monkeypatch.setenv("STENO_TC_PURE_HEADER", "1")
    zh_payload = "【相关记忆】\n[user @ 2026-03-14 10:00] 明天去开会\n\n" + ANTI_FABRICATION_CONTRACT
    out_zh, _ = attach_english_calendar_clues(zh_payload, "明天开会是几点？", [], budget=4500)
    assert out_zh == zh_payload

    # 4. Asymmetric confidence-gated fusion NEVER penalizes D2 when 0.6B <= 0, promotes strong hits
    from reme.twinwake.steno_v3.v16_complete import _map_fused_order_to_d2_scale

    pool = ["t1", "t2", "t3", "t4"]
    d2_sc = {"t1": 100.0, "t2": 99.9, "t3": 99.8, "t4": 99.7}
    v17_logits = {"t1": -5.0, "t2": -2.0, "t3": -1.0, "t4": 4.0}
    _, order = _compute_conf_boost_fusion(pool, d2_sc, v17_logits, {k: i for i, k in enumerate(pool, 1)})
    assert order[0] == "t4"
    assert order.index("t1") < order.index("t2") < order.index("t3")

    # 4b. Native D2-quantile handoff scale preserves fused_order AND native negative tail spread
    big_order = [f"r{i}" for i in range(1, 41)]
    d2_big = {f"r{i}": (100.0 - 0.1 * (i - 1) if i <= 18 else 1.5 - 0.4 * (i - 18)) for i in range(1, 41)}
    handoff, raw_arr = _map_fused_order_to_d2_scale(big_order, d2_big, top_k=18)
    assert len(handoff) == 40
    assert handoff["r1"] == 100.0 and handoff["r18"] == 98.3
    assert handoff["r19"] < 50.0 and handoff["r40"] < -5.0  # genuine negative tail preserved!
    assert all(raw_arr[i] >= raw_arr[i + 1] for i in range(len(raw_arr) - 1))

    # 5. Safe non-blanking assistant pruner & strictly hard-capped <= 5 Pass-2 packer (ZERO negative scraping)
    long_a = " ".join(f"Sentence number {i} with extra filler text for length check." for i in range(15))
    sents = [{"role": "assistant", "text": f"Sentence number {i} with extra filler text for length check."} for i in range(15)]
    pruned = prune_assistant_text_with_v17(
        {"assistant": long_a, "sents": sents, "sent_probs": [0.01] * 15, "scored_mask": [True] * 15, "doc_logit": -1.0},
        rank=12,
        tau_sent=0.35,
    )
    assert pruned != "" and "Sentence number" in pruned

    # Pass-2 hard cap <= 5 and ZERO negative-score filler
    ranked = [
        {
            "rid": f"r{i}", "timestamp": f"2026-03-{10 + (i % 15):02d} 10:00", "turn": i,
            "doc_logit": 3.0 if i <= 2 else (-2.0 if i >= 16 else 2.0),
            "rank_score": 3.0 if i <= 2 else (-2.0 if i >= 16 else 2.0),
            "max_sent_prob": 0.9 if i < 16 else 0.08,
            "user": f"User fact {i} " + ("word " * 140),
            "assistant": "",
            "sents": [{"role": "user", "text": f"User fact {i} key sentence.", "char_len": 28}] + [
                {"role": "user", "text": f"Filler sentence {j} for turn {i}.", "char_len": 32} for j in range(10)
            ],
            "sent_probs": ([0.9] if i < 16 else [0.08]) + [0.05] * 10,
            "scored_mask": [True] * 11,
            "was_cut": False,
        }
        for i in range(1, 25)
    ]
    _, _, picked, stats = pack_v17_card("test query", ranked, total_budget=600, max_todo1_items=6, enable_calendar=False)
    assert stats["todo1_added"] <= 6
    assert stats["sameday_added"] == 0
    assert all(int(x["rid"][1:]) < 16 for x in picked)

    # 6. Unified mainline pool=120 default, max_todo1_items=6 default, and _attach_todo1_matched_sentences_unified
    import inspect
    from types import SimpleNamespace as _NS
    from dataclasses import dataclass as _dc
    from reme.twinwake.steno_v3.contracts import BudgetLedger, DeliveredSpan, PackingPlan, PipelineProfile, RenderReceipt

    @_dc(frozen=True)
    class _StubTrace:
        delivered_spans: tuple[DeliveredSpan, ...]

    sig = inspect.signature(StenoCompleteV16Engine.run_authorized_view)
    assert sig.parameters["top_n"].default == 120
    eng_u = StenoCompleteV16Engine(backbone_dir=None, device="cpu_fallback")
    assert eng_u._max_todo1_items == 6
    assert env["STENO_354_V17_UNIFIED_TODO1"] == "1"

    base_txt = "【相关记忆】\n[user @ 2026-03-10 10:00] 已有核心记忆\n\n" + ANTI_FABRICATION_CONTRACT
    base_tok = count_tokens(base_txt)
    dummy_rec = RenderReceipt(
        text=base_txt,
        final_tokens=base_tok,
        commit_ok=True,
        commit_reject_reason=None,
        plan=PackingPlan(
            p1_primary=(), p1_anchored=(), p2_verbatim=(), p2_date_clues=(),
            p2_events=(), p2_broad=(), p3_neighbors=(), p3_recent=(),
            text_overrides={}, dropped_reasons={},
            ledger=BudgetLedger(4500, 0, base_tok, 0, 0, 0, 0, base_tok, 0, 0, 0, 0, 0, 0),
        ),
        trace=_StubTrace(delivered_spans=(DeliveredSpan("r0", "dialogue", "r0", "v1", 0, 0, True),)),
    )
    recs_map = {f"r{i}": _NS(source_version="v1") for i in range(1, 12)}
    ranked_map = {
        f"r{i}": (
            i,
            {
                "rid": f"r{i}",
                "timestamp": f"2026-03-{10 + i:02d}T10:00:00+08:00",
                "doc_logit": 2.5,
                "max_sent_prob": 0.85,
                "user": f"命中关键事实编号{i}。无关废话。",
                "assistant": "",
                "text": "",
                "sents": [
                    {"role": "user", "text": f"命中关键事实编号{i}。", "char_len": 10},
                    {"role": "user", "text": "无关废话。", "char_len": 5},
                ],
                "sent_probs": [0.85, 0.05],
                "scored_mask": [True, True],
                "was_cut": False,
            },
        )
        for i in range(1, 12)
    }
    dummy_view = _NS(profile=PipelineProfile(total_budget=4500))
    new_rec, n_added = eng_u._attach_todo1_matched_sentences_unified(
        dummy_rec,
        dummy_view,
        recs_map,
        [f"r{i}" for i in range(1, 12)],
        ranked_map,
        auth_check=lambda rid: rid != "r2",  # r2 revoked!
    )
    assert n_added == 6
    assert "【补充命中句】" in new_rec.text
    assert "编号2" not in new_rec.text  # Revoked turn NEVER leaks!
    assert new_rec.text.endswith(ANTI_FABRICATION_CONTRACT)
    assert new_rec.final_tokens == count_tokens(new_rec.text) <= 4500
    assert len(new_rec.trace.delivered_spans) == 7

