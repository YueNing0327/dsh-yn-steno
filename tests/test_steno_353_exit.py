"""Synthetic only. No corpus or external service required."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from reme.twinwake.steno_v3 import ChannelKind, EvidenceItem, PipelineProfile, SpanRef, run_steno_v3
from reme.twinwake.steno_v3 import diagnostic_events as d
from reme.twinwake.steno_v3 import l2_adjudicator as l2


def item(key, **changes):
    return replace(EvidenceItem(key, ChannelKind.DIALOGUE, SpanRef(key, "private-marker"), "mock"),
                   **changes)


def select(items, scores, k=6):
    view = SimpleNamespace(profile=PipelineProfile(max_primary=k, dynamic_primary_k=False), records=())
    return l2.adjudicate(view, dialogue_items=items, verbatim_items=[], event_items=[], broad_items=[],
                         neighbor_items=[], recent_items=[], external_rank_scores=scores)


def test_note_exemptions(monkeypatch):
    notes = [item(str(i), metadata={"_note_body": True}) for i in range(5)]
    notes[1] = replace(notes[1], date_clue_text="2099-01-01")
    notes[2] = replace(notes[2], supersedes_ids=("1",))
    notes[3] = replace(notes[3], user_text="mock")
    monkeypatch.setenv(l2._ENV_ISOLATE_UNRANKED_NOTES, "1")
    result = select(notes, {"4": 1.0})
    assert result.dropped_reasons == {"0": "unranked_note_isolated_from_l2"}
    assert {x.item_id for x in result.primary_items} == set("1234")
    assert len(select(notes, {}).primary_items) == 5


@pytest.mark.parametrize("raw,expected", [("nan", .5), ("", .5), ("2", 1), ("-1", 0), (".31", .31)])
def test_lambda(monkeypatch, raw, expected):
    monkeypatch.setenv(l2._ENV_TAIL_MMR_LAMBDA, raw)
    assert l2._parse_clamped_float_env(l2._ENV_TAIL_MMR_LAMBDA, .5) == expected


def test_cliff(monkeypatch):
    items = [item(str(i), user_text="mock", embedding=(float(i), 1.)) for i in range(12)]
    flat = {x.item_id: -i for i, x in enumerate(items)}
    monkeypatch.setenv(l2._ENV_TAIL_MODE, "")
    baseline = select(items, flat)
    monkeypatch.setenv(l2._ENV_TAIL_MODE, "hc_mmr")
    assert select(items, flat) == baseline
    result = select(items, dict(flat, **{"0": 100}))
    assert result.ranking_notes["head_cliff_k"] == 1
    assert result.primary_items[0].item_id == "0"


@pytest.mark.parametrize("mode", ["", "hc_mmr"])
def test_sha(monkeypatch, mode):
    monkeypatch.setenv(l2._ENV_TAIL_MODE, mode)
    monkeypatch.setenv(l2._ENV_ISOLATE_UNRANKED_NOTES, str(int(bool(mode))))
    rows = [dict(id=f"marker{i}", path="sessions/mock.jsonl", start_line=i, turn=i,
                 timestamp="2026-01-01T01:00:00Z", user=f"mock {i}", assistant="mock reply") for i in range(1, 61)]
    scores = {r["id"]: (200 if i < 4 else 0) - i for i, r in enumerate(rows)}
    hashes = []
    for value in ("0", "1"):
        monkeypatch.setenv("STENO_351_TRACE_EXIT", value)
        with d.observe_exits() as trace:
            rec = run_steno_v3(query="mock", raw_records=rows, now="2026-01-02T01:00:00Z",
                               external_rank_scores=scores, r4_ids=list(scores))
            assert rec.commit_ok and rec.text
            hashes.append(sha256(rec.text.encode()).digest())
            if value == "0":
                assert trace is None
            else:
                assert trace.errors == 0
                assert {1, 2, 3, 4, 5, 6} <= {e.stage for e in trace.events}
                assert all(type(x) is int for e in trace.events for x in e)
                assert set(trace.outcomes.values()).isdisjoint({0, 1})
                assert {trace.number(s.root_id) for s in rec.trace.delivered_spans} == {
                    n for n, code in trace.outcomes.items() if code == d.Reason.DELIVERED}
    assert "marker" not in repr(vars(trace))
    assert hashes[0] == hashes[1]


def test_duplicate_and_recovery():
    t = d.ExitTrace()
    a = item("a", assistant_text="fake")
    b = replace(a, item_id="b", channel=ChannelKind.NEIGHBOR)
    t.snapshot(d.Stage.MERGE, [a, b])
    rec = SimpleNamespace(final_tokens=10, commit_ok=True, trace=SimpleNamespace(
        delivered_spans=[SimpleNamespace(item_id="a", user_verbatim_intact=True)]))
    t.snapshot(d.Stage.L4, [a], receipt=rec, drops={"b": "dedup_covered"})
    assert t.outcomes == {1: d.Reason.DELIVERED}
    for stage in (d.Stage.REFILL, d.Stage.S1):
        t.snapshot(d.Stage.POSTPACK, [])
        t.snapshot(stage, [a], receipt=rec)
        assert t.events[-1].action == d.Action.RESTORE
        assert t.outcomes[1] == d.Reason.DELIVERED


@pytest.mark.parametrize("reason", list(d.Reason)[4:25])
def test_drop_codes(reason):
    t = d.ExitTrace()
    t.snapshot(d.Stage.MERGE, [item("a")])
    t.snapshot(d.Stage.L3, [], drops={"a": reason.name.lower()})
    assert t.outcomes[1] == reason

def test_no_work_when_disabled(monkeypatch):
    monkeypatch.delenv("STENO_351_TRACE_EXIT", raising=False)
    monkeypatch.setattr(d, "ExitTrace", lambda: pytest.fail("allocated"))
    with d.observe_exits() as trace:
        assert trace is None
        d.trace_scores(None, None)


def test_score_and_recovery(monkeypatch):
    monkeypatch.setenv("STENO_351_TRACE_EXIT", "1")
    with d.observe_exits() as t:
        d.trace_scores(["a", "b"], {"b": 2})
        assert t.outcomes == {1: d.Reason.HANDOFF_CUT, 2: d.Reason.PRESENT}
        t.snapshot(d.Stage.MERGE, [item("a")])
        assert t.outcomes[2] == d.Reason.NOT_GENERATED
        assert t.events[-1].action == d.Action.RESTORE
        for stage, why in [(d.Stage.REFILL, d.Reason.REFILL_REMOVED),
                           (d.Stage.POSTPACK, d.Reason.POSTPACK_REMOVED),
                           (d.Stage.S1, d.Reason.S1_REMOVED),
                           (d.Stage.L4, d.Reason.NOT_RENDERED)]:
            t.snapshot(stage, [])
            assert t.outcomes[1] == why
            t.snapshot(stage, [item("a")])
        denied = SimpleNamespace(commit_ok=False, final_tokens=0)
        t.snapshot(d.Stage.L4, [], receipt=denied)
        assert t.outcomes[1] == d.Reason.COMMIT_REJECT


def test_no_anchor_and_budget_are_distinct(monkeypatch):
    monkeypatch.setenv("STENO_351_TRACE_EXIT", "1")
    a = item("a", channel=ChannelKind.NEIGHBOR, anchor_ids=("x",))
    b = item("b", channel=ChannelKind.NEIGHBOR, anchor_ids=("y",))
    plan = SimpleNamespace(**{k: () for k in d._FIELDS}, text_overrides={},
                           ledger=SimpleNamespace(final_tokens=0), dropped_reasons={"b": "p3_neighbor_exceeded_budget"})
    with d.observe_exits() as t:
        t.snapshot(d.Stage.L2, [a, b])
        t.record(d.Stage.L3, plan, (), {"adj": SimpleNamespace(refill_candidates=[a, b])})
        assert t.outcomes == {1: d.Reason.NEIGHBOR_NO_PACKED_ANCHOR, 2: d.Reason.P3_NEIGHBOR_EXCEEDED_BUDGET}


def test_unknown_preserved():
    t = d.ExitTrace()
    t.snapshot(d.Stage.L2, [item("a")])
    t.snapshot(d.Stage.L3, [], drops={"a": "unexpected"})
    assert t.outcomes[1] == d.Reason.UNKNOWN
