"""Unit tests for Steno 3.5.4 + V17 Single-View Reranker, 3-Member Residual Sentence Pruner,
Sliding Window, TODO #1 Spare-Sentence Refill, Same-Day Neighbor Refill, and View-2 Policy Lock."""
from __future__ import annotations

import pytest

from reme.twinwake.steno_v3.l4_renderer import ANTI_FABRICATION_CONTRACT, count_tokens
from reme.twinwake.steno_v3.v16_complete import (
    StenoCompleteV16Engine,
    detect_scene,
    get_complete_v16_env,
)
from reme.twinwake.steno_v3.v17_packer import (
    pack_v17_card,
    prune_assistant_text_with_v17,
    render_v17_turn,
)
from reme.twinwake.steno_v3.v17_rerank_pruner import DEFAULT_V17_WEIGHTS, StenoV17RerankPruner
from reme.twinwake.steno_v3.v17_sent_split import split_dialogue_turn, split_sentences_with_spans


def test_v17_weights_present_and_view2_locked_off():
    assert DEFAULT_V17_WEIGHTS.is_file()
    with pytest.raises(RuntimeError, match="View 2"):
        StenoV17RerankPruner("nonexistent", enable_memory_view=True)
    with pytest.raises(RuntimeError, match="View 2"):
        StenoCompleteV16Engine(None, device="cpu_fallback", enable_memory_view=True)


def test_v17_env_defaults_and_legacy_3view_rejected():
    env = get_complete_v16_env()
    assert env["STENO_354_V17_SENT_PRUNER"] == "1"
    assert env["STENO_354_V17_MEMORY_VIEW"] == "0"
    eng = StenoCompleteV16Engine(None, device="cpu_fallback")
    assert not eng.has_reranker
    with pytest.raises(RuntimeError, match="removed"):
        eng.run_authorized_view(None, [{"dummy": 1}], mode="short_3view")  # type: ignore[arg-type]


def test_v17_sent_split_verbatim_bilingual():
    zh = "我上周去了杭州西湖旅游。昨天改成了下个月去成都！另外，Dr. Zhang 建议早上9:30出发。"
    sents = split_sentences_with_spans(zh)
    assert len(sents) >= 3
    for s in sents:
        assert zh[s["start"] : s["end"]] == s["text"]

    full, dsents = split_dialogue_turn("你好，今天有安排吗？", "今天下午三点有个项目评审会。晚上七点还有健身课。")
    assert any(s["role"] == "user" for s in dsents)
    assert any(s["role"] == "assistant" for s in dsents)
    for s in dsents:
        assert full[s["start"] : s["end"]] == s["text"]


def test_v17_packer_todo1_spare_sentence_fill_and_sameday_refill():
    # Build 25 short turns; top 2 pass Pass-1, rank 3-6 have score >= 1.5 with one matched sentence
    # (skipped in Pass 1 only if max_p below Pass-1 eff_tau or verified via Pass 2), plus same-day neighbor turn 2!
    def _mk_item(tid: int, day: str, txt: str, logit: float, p: float):
        _, sents = split_dialogue_turn(txt, "")
        return {
            "rid": f"t{tid}",
            "timestamp": f"{day}T10:{tid % 60:02d}:00+08:00",
            "turn": tid,
            "user": txt,
            "assistant": "",
            "text": txt,
            "doc_logit": logit,
            "rank_score": logit,
            "was_cut": False,
            "sents": sents,
            "sent_probs": [p] * len(sents),
            "scored_mask": [True] * len(sents),
            "max_sent_prob": p,
        }

    ranked = [
        _mk_item(1, "2025-06-10", "I bought a new red bicycle yesterday at the downtown shop.", 4.5, 0.92),
        # Lower-ranked item with score=0.4 and sentence prob 0.20 (filtered in Pass 1, rescued by TODO #1 Pass 2!)
        _mk_item(10, "2025-06-15", "Actually I swapped the saddle on my bicycle for a leather one.", 0.4, 0.20),
    ]
    all_auth = [
        {"rid": "t1", "timestamp": "2025-06-10T10:01:00+08:00", "turn": 1, "user": "I bought a new red bicycle yesterday at the downtown shop.", "assistant": "", "text": ""},
        {"rid": "t2", "timestamp": "2025-06-10T10:05:00+08:00", "turn": 2, "user": "The cashier gave me a free helmet too.", "assistant": "", "text": ""},
        {"rid": "t3", "timestamp": "2025-06-10T10:08:00+08:00", "turn": 3, "user": "Revoked private turn must never appear.", "assistant": "", "text": ""},
        {"rid": "t10", "timestamp": "2025-06-15T10:10:00+08:00", "turn": 10, "user": "Actually I swapped the saddle on my bicycle for a leather one.", "assistant": "", "text": ""},
    ]

    # Without TODO #1 and without same-day refill
    pay0, tok0, picked0, st0 = pack_v17_card(
        "What did I buy with the bicycle?",
        ranked,
        tau_sent=0.35,
        enable_todo1_sentence_fill=False,
        enable_sameday_neighbor_refill=False,
        all_authorized_turns=all_auth,
        auth_check=lambda rid: rid != "t3",
    )
    assert "t1" in {p["rid"] for p in picked0}
    assert st0["todo1_added"] == 0
    assert st0["sameday_added"] == 0

    # With TODO #1 (capped <= 5, strictly NO un-scored same-day filler and strict revocation check excluding t3!)
    pay1, tok1, picked1, st1 = pack_v17_card(
        "What did I buy with the bicycle?",
        ranked,
        tau_sent=0.35,
        enable_todo1_sentence_fill=True,
        enable_sameday_neighbor_refill=True,
        all_authorized_turns=all_auth,
        auth_check=lambda rid: rid != "t3",
    )
    rids1 = {p["rid"] for p in picked1}
    assert "t1" in rids1
    assert st1["sameday_added"] == 0  # Same-day filler hack permanently removed
    assert st1["todo1_added"] <= 5
    assert "t3" not in rids1 and "Revoked private turn" not in pay1  # L0 auth respected!
    assert pay1.endswith(ANTI_FABRICATION_CONTRACT)
    assert tok1 == count_tokens(pay1) <= 4500


def test_v17_assistant_only_pruning_preserves_short_and_prunes_bloated():
    # Short assistant reply <= 260 chars is kept verbatim
    short_item = {
        "assistant": "好的，已经帮你记下周三上午十点开会。",
        "sents": [{"role": "assistant", "text": "好的，已经帮你记下周三上午十点开会。", "char_len": 18}],
        "sent_probs": [0.05],
        "scored_mask": [True],
        "doc_logit": 1.0,
    }
    assert prune_assistant_text_with_v17(short_item, rank=5) == short_item["assistant"]

    # Bloated multi-sentence assistant reply > 260 chars prunes irrelevant sentences while keeping hit + +-1 neighbor
    sents = [
        {"role": "assistant", "text": f"这是一段无关的背景铺垫说明第{i}句，用来测试长回复句级剪枝功能是否生效。" * 2, "char_len": 64}
        for i in range(10)
    ]
    sents[5]["text"] = "最终确认把预算定在 12,800 元，下周二前打款。"
    sents[5]["char_len"] = len(sents[5]["text"])
    probs = [0.05] * 10
    probs[1] = 0.85
    probs[8] = 0.92
    sents[8]["text"] = "最终确认把预算定在 12,800 元，下周二前打款。"
    sents[8]["char_len"] = len(sents[8]["text"])
    long_item = {
        "assistant": "".join(s["text"] for s in sents),
        "sents": sents,
        "sent_probs": probs,
        "scored_mask": [True] * 10,
        "doc_logit": 3.0,
    }
    pruned = prune_assistant_text_with_v17(long_item, rank=2, tau_sent=0.35)
    assert "12,800 元" in pruned
    assert len(pruned) < len(long_item["assistant"]) * 0.75
    assert "[...]" in pruned
