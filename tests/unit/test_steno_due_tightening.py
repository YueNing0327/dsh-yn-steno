"""Regression tests for precision tightening of Steno due reminders (Cuts 1-3)."""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from reme.twinwake.projection import Evidence
from reme.twinwake.steno_v3.due_runtime import DueRequest, DueSnapshotCache
from reme.twinwake.steno_v3.due_time_index import DueTimeIndex, apply_due_time_boost
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.reme_adapter import run_reme_with_steno_v3


DAY = "2026-04-20T12:00:00+08:00"
NOW = datetime.fromisoformat(DAY)
START = "2026-04-19T11:00:00+08:00"


def _note(path: str, text: str, rid: str, **metadata):
    chunk = SimpleNamespace(id=rid, path=path, metadata=metadata)
    src = {"source_id": rid, "path": path, "utterances": [{"speaker": None, "text": text}]}
    return Evidence(chunk, src, text, None, None)


def test_cut1_derived_note_skips_duplicate_entry_but_propagates_invalidation_and_keeps_pure_notes():
    """Mixed vaults skip creating duplicate DueEntry from derived _note_body when parent turn exists,
    while preserving cancel/supersedes propagation; pure note vaults remain 100% indexed."""
    parent_turn = dict(
        id="t1",
        path="session/dialog/s1.jsonl",
        session_id="s1",
        turn=1,
        timestamp="2026-04-10T10:00:00+08:00",
        user="我定在下周一4月20日去医院复查。",
    )
    derived_note = dict(
        id="n1",
        path="digest/n1.md",
        session_id="s1",
        turn=1,
        timestamp="2026-04-10T10:00:00+08:00",
        user="",
        text="复查：2026-04-20去医院复查，还要顺便2026-04-20体检。",
        extra={"_note_body": True, "source_turn": 1, "five4_op": "new"},
    )
    # 1. Mixed vault: only parent turn produces a DueEntry; derived note does NOT duplicate it.
    cache = DueSnapshotCache()
    view = build_authorized_view(raw_records=[parent_turn, derived_note], query="你好", now=NOW)
    req = DueRequest(cache, NOW, "daily")
    _, ranked = req.apply(view, "你好", {}, {})
    assert req.hits == {"t1"}
    assert "n1" not in ranked

    # 1b. A later non-cancelling edit note referencing n1 MUST NOT kill parent turn t1's reminder.
    edit_note = dict(
        id="n1_edit",
        path="digest/n1_edit.md",
        session_id="s1",
        turn=2,
        timestamp="2026-04-11T10:00:00+08:00",
        user="",
        text="复查：带好历史病历本。",
        five4_op="edit",
        five4_target="digest/n1.md",
        extra={"_note_body": True, "source_turn": 2, "five4_op": "edit", "five4_target": "digest/n1.md"},
    )
    parent_turn_edit = dict(
        id="t1_edit",
        path="session/dialog/s1.jsonl",
        session_id="s1",
        turn=2,
        timestamp="2026-04-11T10:00:00+08:00",
        user="顺便记得带好病历本。",
    )
    view_edited = build_authorized_view(
        raw_records=[parent_turn, derived_note, parent_turn_edit, edit_note],
        query="你好",
        now=NOW,
    )
    req_edit = DueRequest(cache, NOW, "daily")
    req_edit.apply(view_edited, "你好", {}, {})
    assert req_edit.hits == {"t1"}

    # 2. A later derived cancel note targeting n1 (by path or record_id) still invalidates parent t1.
    cancel_note = dict(
        id="n2",
        path="digest/n2.md",
        session_id="s1",
        turn=2,
        timestamp="2026-04-12T10:00:00+08:00",
        user="",
        text="变更",
        five4_op="cancel",
        five4_target="digest/n1.md",
        extra={"_note_body": True, "source_turn": 2, "five4_op": "cancel", "five4_target": "digest/n1.md"},
    )
    parent_turn_2 = dict(
        id="t2",
        path="session/dialog/s1.jsonl",
        session_id="s1",
        turn=2,
        timestamp="2026-04-12T10:00:00+08:00",
        user="那件事先算了。",
    )
    view_cancelled = build_authorized_view(
        raw_records=[parent_turn, derived_note, parent_turn_2, cancel_note],
        query="你好",
        now=NOW,
    )
    req2 = DueRequest(cache, NOW, "daily")
    req2.apply(view_cancelled, "你好", {}, {})
    assert not req2.hits
    assert "t1" in req2.invalidated_ids

    # 3. Pure note vault (no parent dialogue turn in view): note MUST still fire normally.
    standalone_note = dict(
        id="pure_n1",
        path="daily/2026-04-19.md",
        turn=1,
        user="",
        text="提醒我明天交房租。",
        extra={"_note_body": True},
    )
    view_pure = build_authorized_view(raw_records=[standalone_note], query="你好", now=NOW)
    req3 = DueRequest(DueSnapshotCache(), NOW, "daily")
    req3.apply(view_pure, "你好", {}, {})
    assert req3.hits == {"pure_n1"}


@pytest.mark.parametrize(
    "text,ts,now_iso",
    [
        # Casual "明天" without explicit reminder verb or reschedule
        ("明天要开会讨论这个需求。", START, DAY),
        # Bare weekday without prefix ("这/本/下") or explicit reminder verb
        ("周三要去医院复查。", "2026-04-13T10:00:00+08:00", "2026-04-15T12:00:00+08:00"),
        # Casual bare weekend without explicit reminder verb
        ("周末打算去体检。", "2026-04-15T10:00:00+08:00", "2026-04-18T12:00:00+08:00"),
    ],
)
def test_cut2_casual_tomorrow_bare_weekday_and_weekend_do_not_false_trigger(text, ts, now_iso):
    index = DueTimeIndex()
    index.ingest_records([dict(id="t1", turn=1, timestamp=ts, user=text)])
    assert apply_due_time_boost(index, "你好", now_iso, {}) == ({}, {})


@pytest.mark.parametrize(
    "rec,now_iso",
    [
        # Explicit reminder verb + "明天" -> allowed
        (dict(id="r1", turn=1, timestamp=START, user="提醒我明天交房租。"), DAY),
        # Explicit reschedule + "明天" -> allowed
        (dict(id="r2", turn=1, timestamp=START, user="开会改到明天。", five4_op="update"), DAY),
        # Standalone day-only calendar note + "tomorrow" -> allowed
        (dict(id="r3", turn=1, timestamp="2026-04-19", date_only=True, text="Dentist appointment tomorrow."), DAY),
        # Specific calendar date (0.78 prospective, no strict cue) -> preserved
        (dict(id="r4", turn=1, timestamp="2026-04-10T10:00:00+08:00", user="下周一要给朋友带伴手礼。"), "2026-04-13T12:00:00+08:00"),
        # Specific month-day (0.78 prospective) -> preserved
        (dict(id="r5", turn=1, timestamp="2026-04-01T10:00:00+08:00", user="本月20号打算把资料整理寄过去。"), DAY),
        # Specific festival date -> preserved
        (dict(id="r6", turn=1, timestamp="2026-06-01T10:00:00+08:00", user="端午节要准备粽子送长辈。"), "2026-06-19T12:00:00+08:00"),
        # Intraday minute countdown -> 100% preserved
        (dict(id="r7", turn=1, timestamp="2026-04-20T11:30:00+08:00", user="Remind me in 30 minutes to check oven."), DAY),
    ],
)
def test_cut2_whitelisted_and_specific_calendar_dates_still_trigger(rec, now_iso):
    index = DueTimeIndex()
    index.ingest_records([rec])
    ranked, clues = apply_due_time_boost(index, "你好", now_iso, {})
    assert rec["id"] in ranked and rec["id"] in clues


def test_cut2_assistant_does_not_emit_low_confidence_068_day_reminder():
    index = DueTimeIndex()
    index.ingest_records([
        dict(
            id="a1",
            turn=1,
            timestamp="2026-04-10T10:00:00+08:00",
            user="嗯知道了。",
            assistant="好的帮你记下来，本月20号打算去买东西。",
        )
    ])
    assert apply_due_time_boost(index, "你好", DAY, {}) == ({}, {})


def test_cut3_clockwork_tomorrow_mutes_on_unrelated_chitchat_but_fires_on_relevant_query():
    note = _note("digest/next.md", "提醒我2026-04-21去医院复查。", "next", timestamp="2026-04-19T11:00:00+08:00")
    # Unrelated chitchat (zero lexical overlap): no unsolicited "(明日事项)"
    req_chat = DueRequest(DueSnapshotCache(), NOW, "daily")
    res_chat = run_reme_with_steno_v3(query="hello", evidence_map={"next": note}, now=NOW, due_request=req_chat)
    assert not req_chat.hits
    assert "(明日事项)" not in res_chat.text and "【今日事项线索】" not in res_chat.text

    # Query-relevant lookup: Clockwork "(明日事项)" still annotates normally
    req_rel = DueRequest(DueSnapshotCache(), NOW, "daily")
    res_rel = run_reme_with_steno_v3(query="医院复查", evidence_map={"next": note}, now=NOW, due_request=req_rel)
    assert not req_rel.hits
    assert res_rel.commit_ok and "[2026-04-21 (明日事项)]" in res_rel.text
