"""Real event generation, packing and rendering with synthetic histories; no model or network calls."""

from __future__ import annotations

import os
from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from reme.twinwake.steno_v3 import production_354
from reme.twinwake.steno_v3.contracts import (
    AuthorizedRecord,
    AuthorizedView,
    BudgetLedger,
    ChannelKind,
    EvidenceItem,
    PackingPlan,
    PipelineProfile,
    RenderReceipt,
    SpanRef,
    StageTrace,
)
from reme.twinwake.steno_v3.event_restore import restore_event_text
from reme.twinwake.steno_v3.l4_renderer import ANTI_FABRICATION_CONTRACT, count_tokens, render_draft
from reme.twinwake.steno_v3.v16_complete import StenoCompleteV16Engine


@pytest.fixture(autouse=True)
def managed_environment():
    with patch.dict(os.environ, {"STENO_354_ENABLED": "1"}):
        for name in tuple(os.environ):
            if name.startswith(("STENO_", "REME_STENO_")) and name != "STENO_354_ENABLED":
                del os.environ[name]
        assert production_354.configure_read_defaults()
        yield


def temporal_map():
    query = "How many days elapsed between the first and last changes of the Orbit delivery date?"
    evidence = {}
    rng = np.random.default_rng(17)

    def vec():
        v = rng.normal(size=1024).astype(np.float32)
        return v / np.linalg.norm(v)

    q = vec()
    dt = datetime(2026, 2, 1, tzinfo=timezone.utc)
    for i in range(1, 31):
        when = dt + timedelta(days=i)
        text = (
            f"Turn {i}: Orbit delivery date original schedule report. "
            + ("Additional information about partner conditions and outstanding action items. " * 3)
            + f"Changed yesterday to March {i}."
        )
        path = f"sessions/d{i}.jsonl"
        rid = f"r{i}"
        v = 0.7 * q + 0.3 * vec()
        src = dict(
            source_id=rid,
            path=path,
            session=rid,
            session_id=rid,
            turn=i,
            time=when.isoformat(),
            start_line=i,
            end_line=i,
            utterances=[dict(speaker="user", text=text), dict(speaker="assistant", text="Noted.")],
        )
        evidence[rid] = SimpleNamespace(
            source=src,
            body=text,
            chunk=SimpleNamespace(id=rid, path=path, embedding=v / np.linalg.norm(v), metadata={}),
            first_time=when,
            last_time=when,
        )
    return dict(
        query=query,
        inputs=[(query, q, evidence)],
        evidence_map=evidence,
        now=dt + timedelta(days=31),
        profile=PipelineProfile(max_primary=4, max_primary_cap=4, dynamic_primary_k=False),
        cutoff_turn=30,
        allowed_paths=None,
        revoked_ids=frozenset(),
        scoped_filter_active=False,
        live_auth_checker=None,
        request_id="event-test",
        due_request=None,
    )


class SyntheticScores:
    def score_and_prune_candidates(self, query, now, cands, **kwargs):
        return [dict(it, doc_logit=float(i) / 4, rank_score=float(i) / 4) for i, it in enumerate(cands)]


def test_opt_in_runs_after_real_event_channel_and_keeps_sources():
    """Only model scores are substitutes. Exercise L0, retrieval, native packing, L4 and calendar."""
    engine = StenoCompleteV16Engine(device="cpu_fallback")
    engine._v17 = SyntheticScores()
    kwargs = temporal_map()
    with (
        patch.object(production_354, "_load_engine", return_value=(engine, None)),
        patch("reme.twinwake.steno_v3.debiased_reranker._can_use_r5_d2", return_value=True),
        patch("reme.twinwake.steno_v3.v16_complete.get_default_d2_h2_scorer") as d2,
    ):
        d2.return_value.score_evidence_map.return_value = {f"r{i}": float(i) / 100 for i in range(1, 31)}
        original, _ = production_354.run_complete(**kwargs)
        os.environ["STENO_EVENT_RESTORE"] = "0"
        disabled, _ = production_354.run_complete(**kwargs)
        os.environ["STENO_EVENT_RESTORE"] = "1"
        enabled, _ = production_354.run_complete(**kwargs)
    assert original.commit_ok and enabled.commit_ok
    assert original.text == disabled.text
    assert original.trace.delivered_spans == disabled.trace.delivered_spans
    assert "event_restore" not in original.trace.pruning_trace
    assert [sp.root_id for sp in original.trace.delivered_spans] == [sp.root_id for sp in enabled.trace.delivered_spans]
    clipped = {it.span.root_id for it in original.plan.p2_events if it.text.endswith("…")}
    assert clipped and enabled.trace.pruning_trace["event_restore"]["restored"] == len(clipped)
    for rid in clipped:
        expected = kwargs["evidence_map"][rid].body
        assert expected not in original.text and enabled.text.count(expected) == 1
    assert enabled.final_tokens == enabled.plan.ledger.final_tokens == count_tokens(enabled.text) <= 4500
    assert enabled.text.endswith(ANTI_FABRICATION_CONTRACT)


@pytest.fixture
def example():
    """Two events share the same clipped prefix, but only the second-ranked tail includes a time cue."""

    def rec(i, u):
        return AuthorizedRecord(
            f"r{i}", "test/test", i, i, "v2", "test", i, f"2025-03-0{i}T12:00:00+08:00", None, u, "", ""
        )

    rr = [
        rec(1, "stub"),
        rec(2, "Shared original sentence. " * 5 + "Friday postponed to next Tuesday."),
        rec(3, "Shared original sentence. " * 5 + "Unrelated free text. "),
        rec(4, "Later"),
    ]

    def ev(i):
        r = rr[i - 1]
        it = EvidenceItem(
            f"ev:r{i}",
            ChannelKind.EVENT,
            SpanRef(r.record_id, r.path, i, i, "v2"),
            f"[{r.timestamp[:10]} | Event] " + r.user_text[:110] + "…",
            timestamp=r.timestamp,
            metadata={"temporal_mode": True},
        )
        return it

    items = (replace(ev(1), item_id="r1", channel=ChannelKind.DIALOGUE, user_text="stub", metadata={}),)
    recent = (replace(ev(4), item_id="r4", channel=ChannelKind.RECENT, user_text="Later", metadata={}),)
    kwargs = dict(
        p1_primary=items,
        p1_anchored=(),
        p2_verbatim=(),
        p2_date_clues=(),
        p2_events=(ev(2), ev(3)),
        p2_broad=(),
        p3_neighbors=(),
        p3_recent=recent,
        text_overrides={},
    )
    text, spans = render_draft(**kwargs)
    assert text.endswith(ANTI_FABRICATION_CONTRACT)
    ledger = BudgetLedger(**{f.name: 0 for f in fields(BudgetLedger)})
    n = count_tokens(text)
    plan = PackingPlan(**kwargs, dropped_reasons={}, ledger=replace(ledger, total_budget=4500, final_tokens=n))
    tr = StageTrace("a", "a", 4, {}, {}, (), {}, {}, spans, True, None, 0.0)
    raw = RenderReceipt(text, n, plan, tr, True)
    view = AuthorizedView(
        "r",
        "s",
        "When was it?",
        datetime.fromisoformat("2025-03-07T00:00:00+08:00"),
        4,
        "v2",
        None,
        frozenset(),
        tuple(rr),
        PipelineProfile(),
    )
    final = StenoCompleteV16Engine._attach_calendar_if_ok(None, raw, view, {r.record_id: r for r in rr}, True)
    return view, raw, final


ORDER = ["r3", "r2", "r1", "r4"]


def test_calendar_offsets_source_binding_and_idempotence(example):
    view, raw, calendar = example
    result = restore_event_text(raw, calendar, view, ORDER)
    assert calendar.text != raw.text
    assert "[Calendar Reference]" in calendar.text
    assert result.text.split("[Calendar Reference]")[1] == calendar.text.split("[Calendar Reference]")[1]
    assert result.text.endswith(ANTI_FABRICATION_CONTRACT)
    for sp in result.trace.delivered_spans:
        body = next(r.user_text.strip() for r in view.records if r.record_id == sp.root_id)
        assert body in result.text[sp.char_start : sp.char_end]
    assert restore_event_text(result, result, view, ORDER) == result


def test_one_slot_prioritizes_temporal_tail_and_never_exceeds_budget(example):
    view, raw, calendar = example
    body = view.records[1].user_text.strip()
    short = calendar.text.replace(body[:110] + "…", body, 1)

    def run(limit):
        limited = replace(view, profile=replace(view.profile, total_budget=limit))
        return restore_event_text(raw, calendar, limited, ORDER)

    recovered = run(count_tokens(short))
    assert recovered.text == short
    assert recovered.final_tokens == count_tokens(short) == recovered.plan.ledger.final_tokens
    assert run(calendar.final_tokens) == calendar


def test_no_revival_under_pruning_or_duplicate_sources(example):
    view, raw, calendar = example
    for trace in (
        replace(calendar.trace, pruning_trace={"mode": "keep"}),
        replace(calendar.trace, pruning_trace={"mode": "empty"}),
        replace(calendar.trace, delivered_spans=calendar.trace.delivered_spans * 2),
    ):
        blocked = replace(calendar, trace=trace)
        assert restore_event_text(raw, blocked, view, ORDER) is blocked
    denied = replace(calendar, commit_ok=False)
    assert restore_event_text(raw, denied, view, ORDER) is denied


def test_fail_closed_on_revocation_or_source_version_change(example):
    view, raw, calendar = example
    for denied in (
        replace(view, revoked_ids=frozenset({"r2"})),
        replace(view, live_auth_checker=lambda rid, *args: rid != "r2"),
        replace(view, records=tuple(replace(r, source_version="changed") for r in view.records)),
        replace(view, records=tuple(r for r in view.records if r.record_id != "r2")),
    ):
        with pytest.raises(PermissionError):
            restore_event_text(raw, calendar, denied, ORDER)
