"""Steno 3.4.0 Unit & Regression Tests: RC1.2 (L1A/L1B + P2 Monotone + S1) & P0-A Bugfixes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from unittest.mock import patch

from reme.twinwake.nextgen_v12 import (
    _recall_tracks as rt_mod,
    _recall_utils as ru_mod,
    multipath_recall as mp_mod,
    v12_bridge as vb_mod,
)
from reme.twinwake.steno_v3 import (
    PipelineProfile,
    StenoV3Pipeline,
    balanced_refill as br,
    l4_renderer as l4,
    rc1_postpack as rc1,
)
from reme.twinwake.steno_v3.contracts import ChannelKind, EvidenceItem, SpanRef


@dataclass
class _FakeChunk:
    embedding: list[float] | None


@dataclass
class _FakeEntry:
    body: str
    source: dict
    first_time: datetime | None
    last_time: datetime | None
    chunk: _FakeChunk


def test_p2_monotone_soft_gating_no_cliff():
    # Strict monotonicity across all raw_fit for offers=27 (former 3.3.0 cliff at 17..26!)
    prev = 0
    for c in range(28):
        cur = br.target_s3_count(c, 27)
        assert cur >= prev, f"Non-monotonic at c={c}: {cur} < {prev}"
        prev = cur
    assert br.target_s3_count(16, 27) == 16
    assert br.target_s3_count(20, 27) == 16
    assert br.target_s3_count(26, 27) == 16
    assert br.target_s3_count(27, 27) == 27
    # When offers > 512 (32 * 16), partial remains 0 until complete
    assert br.target_s3_count(16, 513) == 0
    assert br.target_s3_count(513, 513) == 513


def test_rc12_l1b_same_timestamp_anchor_and_roundtrip():
    # Same timestamp, reversed turn vs item_id order -> anchor MUST be `z_early` (turn=1), NOT `a_late` (turn=2)!
    it_early = EvidenceItem(
        item_id="z_early", channel=ChannelKind.DIALOGUE, span=SpanRef("z_early", "s.jsonl", 1, 1, "v1"),
        text="用户：早一点\n助手：好的", user_text="早一点", assistant_text="好的",
        turn=1, timestamp="2026-12-20T09:30:00+08:00", known_at="2026-12-20T09:30:00+08:00",
    )
    it_late = EvidenceItem(
        item_id="a_late", channel=ChannelKind.DIALOGUE, span=SpanRef("a_late", "s.jsonl", 2, 2, "v1"),
        text="用户：晚一点\n助手：收到", user_text="晚一点", assistant_text="收到",
        turn=2, timestamp="2026-12-20T09:30:00+08:00", known_at="2026-12-20T09:30:00+08:00",
    )

    class _DummyPlan:
        p1_primary = (it_early, it_late)
        p1_anchored = ()
        p2_verbatim = ()
        p2_events = ()
        p2_broad = ()
        p3_neighbors = ()
        p3_recent = ()

    class _DummySpan:
        def __init__(self, iid):
            self.item_id = iid

    ctx = rc1.build_package_l1_context(
        _DummyPlan(), (_DummySpan("z_early"), _DummySpan("a_late")), "bijective", is_atomic_stream=False
    )
    assert ctx.l1b_eligible and ctx.l1b_tz == "+08:00"
    assert ctx.l1b_anchor_item_id == "z_early"
    assert rc1._shortened_ts(it_early, ctx) is None
    assert rc1._shortened_ts(it_late, ctx) == "2026-12-20 09:30"

    # Exact bijective roundtrip through DisplayOverrides
    ovr = l4.DisplayOverrides({}, frozenset({"a_late"}), {"a_late": "2026-12-20 09:30"})
    enc = l4._format_item_block(it_late, ovr)
    canon = l4._format_item_block(it_late, {})
    assert enc != canon
    assert rc1.decode_block_l1(it_late, {}, enc, ctx) == canon


def test_rc12_l1b_rejects_mixed_tz_and_naive_ts():
    it1 = EvidenceItem(
        item_id="t1", channel=ChannelKind.DIALOGUE, span=SpanRef("t1", "s.jsonl", 1, 1, "v1"),
        text="u1", user_text="u1", turn=1, timestamp="2026-12-20T09:30:00+08:00",
    )
    it2 = EvidenceItem(
        item_id="t2", channel=ChannelKind.DIALOGUE, span=SpanRef("t2", "s.jsonl", 2, 2, "v1"),
        text="u2", user_text="u2", turn=2, timestamp="2026-12-20T09:30:00Z",
    )
    it_naive = EvidenceItem(
        item_id="t3", channel=ChannelKind.DIALOGUE, span=SpanRef("t3", "s.jsonl", 3, 3, "v1"),
        text="u3", user_text="u3", turn=3, timestamp="2026-12-20T09:30:00",
    )

    class _P:
        p1_anchored = p2_verbatim = p2_events = p2_broad = p3_neighbors = p3_recent = ()

        def __init__(self, items):
            self.p1_primary = items

    class _S:
        def __init__(self, iid):
            self.item_id = iid

    ctx_mix = rc1.build_package_l1_context(_P((it1, it2)), (_S("t1"), _S("t2")), "bijective", is_atomic_stream=False)
    assert not ctx_mix.l1b_eligible and not ctx_mix.l1a_eligible

    ctx_naive = rc1.build_package_l1_context(_P((it_naive,)), (_S("t3"),), "bijective", is_atomic_stream=False)
    assert not ctx_naive.l1b_eligible and not ctx_naive.l1a_eligible


def test_bug1_session_key_propagation_no_collapse():
    now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
    ev = {
        "c1": _FakeEntry("ProjectOrion uses DuckDB.", {"path": "notes/orion_arch.md"}, None, None, _FakeChunk([1.0, 0.0, 0.0, 0.0])),
        "c2": _FakeEntry("ProjectOrion deadline is Friday.", {"path": "notes/orion_plan.md"}, None, None, _FakeChunk([0.8, 0.2, 0.0, 0.0])),
        "c3": _FakeEntry("Tomato gardening log.", {"path": "notes/garden.md"}, None, None, _FakeChunk([0.0, 0.0, 1.0, 0.0])),
    }
    turns, vecs, qv, _, _, now_str = vb_mod.project_evidence_to_v12_turns(ev, now=now, q_vec=[1.0, 0.0, 0.0, 0.0])
    assert turns[0]["session"] == "notes/orion_arch.md"
    idx = mp_mod.MultiPathRecallIndex.from_visible_subset(turns, vecs, list(range(len(turns))), now_str=now_str)
    assert len(set(idx.turn_sessions)) == 3
    assert "projectorion" in idx.graph_2hop.e2p


def test_bug2_partial_embeddings_do_not_wipe_corpus():
    now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
    ev = {
        "c1": _FakeEntry("Alpha note", {"path": "a.md"}, None, None, _FakeChunk([1.0, 0.0, 0.0, 0.0])),
        "c2": _FakeEntry("Daily cleaned row", {"path": "daily.md"}, None, None, _FakeChunk(None)),
    }
    _, vecs, qv, _, _, _ = vb_mod.project_evidence_to_v12_turns(ev, now=now, q_vec=[1.0, 0.0, 0.0, 0.0])
    assert vecs is not None and qv is not None
    assert vecs[0] == [1.0, 0.0, 0.0, 0.0] and vecs[1] == [0.0, 0.0, 0.0, 0.0]


def test_bug4_cjk_hygiene_dual_window_and_soft_idf():
    ents = ru_mod._extract_turn_entities({"user": "我的是一个可以没有问题的杭州量子肝功能复查方案", "assistant": ""})
    for bad in ("的是", "我的", "是一", "题的", "的杭", "问题"):
        assert bad not in ents
    for good in ("杭州", "量子", "肝功", "复查"):
        assert good in ents

    filler = "这是一段常规的背景铺垫说明文字内容。" * 65
    asst = filler + " 最终确认采用方案Alpha9987并在成都天府机场汇合。"
    turns = [
        {"id": 1, "user": "请总结", "assistant": asst, "spoken_at": "2026-11-01T10:00:00Z", "known_at": "2026-11-01T10:00:00Z", "date": "2026-11-01", "session": "s1", "authorized": True},
        {"id": 2, "user": "闲聊", "assistant": "天气不错", "spoken_at": "2026-11-02T10:00:00Z", "known_at": "2026-11-02T10:00:00Z", "date": "2026-11-02", "session": "s2", "authorized": True},
    ]
    bm = rt_mod.FieldedBM25FClean(turns)
    assert float(bm.score_all("Alpha9987 成都天府机场")[0]) > 0.0
    assert "alpha9987" in ru_mod._extract_turn_entities(turns[0])

    # Soft-IDF core-entity retention on N=1000 where ProjectPhoenix appears in 80 turns (8%)
    big_turns = [
        {
            "id": i + 1,
            "user": f"ProjectPhoenix milestone {i}" if i < 80 else f"Random note {i}",
            "assistant": "ok",
            "spoken_at": "2026-11-01T10:00:00Z",
            "known_at": "2026-11-01T10:00:00Z",
            "date": f"2026-11-{(i % 28) + 1:02d}",
            "session": f"sess_{i}",
            "authorized": True,
        }
        for i in range(1000)
    ]
    g = rt_mod.EntityPassageGraph2HopClean(big_turns, [t["session"] for t in big_turns])
    assert "projectphoenix" in g.e2p and len(g.e2p["projectphoenix"]) == 80


def test_steno_34_flag_disable_rollback():
    records = [
        {"id": "t1", "tid": 1, "turn": 1, "session": "s1", "timestamp": "2026-12-20T09:00:00+08:00", "user": "Remember alpha 42", "assistant": "Noted alpha 42."},
        {"id": "t2", "tid": 2, "turn": 2, "session": "s1", "timestamp": "2026-12-20T09:05:00+08:00", "user": "Update alpha to 99", "assistant": "Updated to 99."},
    ]
    pipe = StenoV3Pipeline(profile=PipelineProfile(max_primary=12))
    with patch.dict(os.environ, {"STENO_34_ENABLED": "0", "STENO_BALANCED_REFILL": "1"}):
        rec_off = pipe.run(query="alpha", raw_records=records, now="2026-12-27T12:00:00+08:00")
    with patch.dict(os.environ, {"STENO_34_ENABLED": "1", "STENO_BALANCED_REFILL": "1"}):
        rec_on = pipe.run(query="alpha", raw_records=records, now="2026-12-27T12:00:00+08:00")
    assert rec_off.commit_ok and rec_on.commit_ok
    assert rec_off.final_tokens <= 4500 and rec_on.final_tokens <= 4500
