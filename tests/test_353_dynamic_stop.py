"""Synthetic, authorized fixtures only."""
from dataclasses import replace

import pytest

from reme.twinwake.steno_v3 import balanced_refill, l4_renderer
from reme.twinwake.steno_v3.contracts import ChannelKind, EvidenceItem, PipelineProfile
from reme.twinwake.steno_v3.dynamic_stop import stop_index
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.l1_channels import _format_dialogue_text, _make_span
from reme.twinwake.steno_v3.l2_adjudicator import adjudicate
from reme.twinwake.steno_v3.l3_arbiter import arbitrate_and_pack
from reme.twinwake.steno_v3.refill_rank import rank_candidates

MODE = "STENO_351_DYNAMIC_STOP"


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    monkeypatch.setenv("STENO_351_L2_TAIL_MODE", "hc_mmr")
    monkeypatch.setenv(MODE, "conservative")
    for key in ("STENO_351_DYNAMIC_MIN_TAIL", "STENO_351_DYNAMIC_PATIENCE"):
        monkeypatch.delenv(key, raising=False)


def fixture(query="零件", length=3, cliff=True):
    rows = [dict(id=str(i), turn=2*i, path="synthetic", start_line=i, end_line=i,
                 user="零件" + "甲" * length + chr(0x5000 + i), timestamp="2026-01-01T00:00:00Z")
            for i in range(1, 49)]
    view = build_authorized_view(query=query, raw_records=rows, now="2026-01-02T00:00:00Z",
                                 profile=PipelineProfile(max_primary=18))
    items = [EvidenceItem(r.record_id, ChannelKind.DIALOGUE, _make_span(r),
                          _format_dialogue_text(r, pair_enabled=True), user_text=r.user_text,
                          timestamp=r.timestamp, known_at=r.known_at, turn=r.turn,
                          score=100.0 if cliff and i == 0 else 1.0)
             for i, r in enumerate(view.records)]
    return view, items


def select(view, items, **kwargs):
    return adjudicate(view, dialogue_items=items, verbatim_items=(), event_items=(),
                      broad_items=(), neighbor_items=(), recent_items=(), **kwargs)


def render(view, adj):
    plan = arbitrate_and_pack(view, adj)
    rec = l4_renderer.commit_and_render(view, plan, l1_counts={}, l2_dropped=adj.dropped_reasons,
                                        l2_primary_ids=tuple(it.item_id for it in adj.primary_items))
    assert rec.commit_ok and 0 < rec.final_tokens <= 4500
    return rec


def test_default_and_explicit_off_bytes(monkeypatch):
    view, items = fixture()
    monkeypatch.delenv(MODE)
    baseline = select(view, items)
    assert len(baseline.primary_items) == 48
    monkeypatch.setenv(MODE, "off")
    explicit = select(view, items)
    assert baseline == explicit
    assert render(view, baseline).text.encode() == render(view, explicit).text.encode()
    monkeypatch.setenv(MODE, "conservative")
    adj = select(view, items)
    assert adj.primary_items == baseline.primary_items[:22]
    assert adj.ranking_notes["saturated_skip"] == baseline.primary_items[22:]
    assert set(adj.dropped_reasons.values()) == {"saturated_skip"}
    assert render(view, adj).final_tokens < render(view, baseline).final_tokens


@pytest.mark.parametrize("query", ["aggregate", "时间线", "汇总", "分别说明", "跨会话", "multiple sources"])
def test_query_bypass(query):
    assert len(select(*fixture(query)).primary_items) == 48


def test_flat_and_long_bypass():
    assert len(select(*fixture(cliff=False)).primary_items) == 48
    view, items = fixture(length=600)
    adj = select(view, items)
    assert len(adj.primary_items) == 18 and "saturated_skip" not in adj.ranking_notes
    render(view, adj)


@pytest.mark.parametrize("field", [dict(supersedes_ids=("1",)), dict(date_clue_text="提醒"),
                                    dict(anchor_ids=("3",)), dict(metadata={"status_tag": "cancelled"})])
def test_pending_anywhere(field):
    view, items = fixture()
    items[-1] = replace(items[-1], **field)
    assert stop_index(view, items, {}, 1, ()) == 48
    assert stop_index(view, fixture()[1], {}, 1, {"48"}) == 48


def test_minimum_patience_and_lookahead(monkeypatch):
    view, items = fixture()
    assert stop_index(view, items, {}, 1, ()) == 22
    monkeypatch.setenv("STENO_351_DYNAMIC_PATIENCE", "6")
    assert stop_index(view, items, {}, 1, ()) == 24
    monkeypatch.setenv("STENO_351_DYNAMIC_MIN_TAIL", "8")
    assert stop_index(view, items, {}, 1, ()) == 26
    items[28] = replace(items[28], entity_keys=("仓库",), text="仓库 2028-03-07")
    assert stop_index(view, items, {}, 1, ()) >= 29


def test_refill_recovers_deferred_not_saturated():
    view, items = fixture()
    adj = select(view, items)
    assert len(adj.primary_items) == 22
    # Simulate a budget reservation released before the real refill transaction.
    deferred = adj.primary_items[2:]
    base = render(view, replace(adj, primary_items=adj.primary_items[:2]))
    base = replace(base, plan=replace(base.plan, dropped_reasons={it.item_id: "budget_deferred" for it in deferred}))
    scores = {it.item_id: it.score for it in items}
    eligible = frozenset(scores)
    saturated = adj.ranking_notes["saturated_skip"]
    ranked = rank_candidates(items, scores, adj.primary_items, alpha=.2, correction_exempt=True,
                             query=view.query, eligible=eligible, vectors=None, head=18,
                             saturated_skip=saturated)
    assert not {it.item_id for it in saturated}.intersection(ranked.scores)
    rec = balanced_refill.refill(view, base, ranked=ranked, eligible=eligible, observations={})
    assert rec.commit_ok and rec.final_tokens <= 4500
    assert len(rec.plan.p1_primary) > 2
    assert all(it in adj.primary_items for it in rec.plan.p1_primary)


def test_real_budget_pressure():
    view, items = fixture(length=210)
    adj = select(view, items)
    assert adj.ranking_notes["saturated_skip"]
    rec = render(view, adj)
    assert "budget_deferred" in rec.plan.dropped_reasons.values()


def test_dense_candidate_resets_low_run():
    view, items = fixture()
    # A short, high-scoring row in the middle of a low-density run.
    items[20] = replace(items[20], score=99., user_text="新", text="新", entity_keys=("新",))
    assert stop_index(view, items, {}, 1, ()) == 24


def test_numeric_exit_reasons(monkeypatch):
    from reme.twinwake.steno_v3.diagnostic_events import Reason, observe_exits

    monkeypatch.setenv("STENO_351_TRACE_EXIT", "1")
    view, items = fixture(length=210)
    with observe_exits() as trace:
        render(view, select(view, items))
        assert not trace.errors
        reasons = {event.reason for event in trace.events}
        assert {Reason.SATURATED_SKIP, Reason.BUDGET_DEFERRED} <= reasons
