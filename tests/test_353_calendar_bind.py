"""No models or stores: source-local calendar and Due/Clockwork lifecycle checks."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from unittest.mock import patch

import pytest

from reme.twinwake.steno_v3 import clockwork_gate, due_time_index as due, five4_engine, p1_context
from reme.twinwake.steno_v3.due_runtime import DueRequest, DueSnapshotCache
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.pipeline import StenoV3Pipeline

BIND = "STENO_353_CALENDAR_BIND"
GATE = "STENO_351_CLOCK_GATE"
START = datetime.fromisoformat("2026-12-30T09:00:00+08:00")
PATH = "session/dialog/demo.jsonl"
BASE = "提醒我后天下午三点开会"
CASES = (
    (BASE, 2),
    ("提醒我下周三下午三点开会", 7),
    ("提醒我1月3日下午三点开会", 4),
    ("Remind me to submit tomorrow at 3 pm", 1),
    ("Remind me to submit the day after tomorrow at 3 pm", 2),
    ("Remind me to submit the day after tomorrow", 2),
)


@pytest.fixture(autouse=True)
def explicit_mode(monkeypatch):
    monkeypatch.setenv(BIND, "1")
    monkeypatch.setenv(GATE, "off")
    monkeypatch.setenv("STENO_DUE_INDEX_ENABLED", "1")


def row(text=BASE, stamp=START, **kwargs):
    return dict(dict(id="a", timestamp=stamp.isoformat(), user=text, turn=1, session="demo", path=PATH), **kwargs)


def candidate(text, stamp=START, **kwargs):
    return due.DueRowParser().prepare(row(text, stamp, **kwargs))[1]


def read(rows, now, *, cache=None, live=None, paths=(PATH,), revoked=(), cutoff=2, query="早上好"):
    req = DueRequest(cache or DueSnapshotCache(), now, "daily")
    result = StenoV3Pipeline(due_request=req).run(
        query=query, raw_records=rows, now=now, domain="demo", cutoff_turn=cutoff, allowed_paths=paths,
        revoked_ids=revoked, live_auth_checker=live, external_rank_scores={r["id"]: 1.0 for r in rows},
    )
    assert result.final_tokens <= 4500
    return req, result


@pytest.mark.parametrize(("text", "days"), CASES)
def test_reproduce_then_rebind_same_parser_and_snapshot(text, days, monkeypatch):
    record = row(text)
    parser = due.DueRowParser()
    cache = DueSnapshotCache()
    early = START.replace(hour=14, minute=50)
    view = build_authorized_view(query="你好", raw_records=[record], now=early)
    expected = (START + timedelta(days=days)).date().isoformat()
    legacy = "2026-12-30T15:00" if text != CASES[-1][0] else "2026-12-31"
    prior = None
    for flag in (None, "1", "0", "1", "unknown"):
        if flag is None:
            monkeypatch.delenv(BIND)
        else:
            monkeypatch.setenv(BIND, flag)
        target = expected if flag == "1" else legacy
        assert parser.prepare(record)[1].due_iso == target
        cache.prepare([record], early.tzinfo, "daily")
        index = cache.get(view, early, "daily")
        assert index is not prior and cache.get(view, early, "daily") is index
        prior = index
        assert index._entries_by_rid["a"].due_iso == target
        assert bool(index.query(early)) == ("T" in target)
    assert parser._memo.cache_info().currsize == cache._parser._memo.cache_info().currsize == 2


@pytest.mark.parametrize(("text", "days"), CASES)
@pytest.mark.parametrize("mode", ["off", "render_only", "full"])
def test_native_early_correct_day_and_expiry(text, days, mode, monkeypatch):
    monkeypatch.setenv(GATE, mode)
    cache = DueSnapshotCache()
    rows = [row(text)]
    early = START.replace(hour=14, minute=50)
    target = START + timedelta(days=days)
    req, rec = read(rows, early, cache=cache, query="开会" if "开会" in text else "submit")
    assert not req.hits and rec.commit_ok and "定时提醒/" not in rec.text
    assert "(今日事项)" not in rec.text and "2026-12-30T15:00" not in rec.text and text in rec.text
    req, rec = read(rows, target, cache=cache)
    assert req.hits == {"a"} and rec.commit_ok
    assert f"[{target.date().isoformat()} (今日事项)]" in rec.text
    assert any(s.root_id == "a" for s in rec.trace.delivered_spans)
    again, warm = read(rows, target, cache=cache)
    assert again.hits == req.hits and rec.text == warm.text and rec.final_tokens == warm.final_tokens
    if text != CASES[-1][0]:
        req, rec = read(rows, target.replace(hour=15, minute=1), cache=cache)
        assert bool(req.hits) is (mode != "full")
        assert ("(今日事项)" in rec.text) is (mode == "off")
    req, rec = read(rows, target + timedelta(days=1), cache=cache)
    assert not req.hits and "【今日事项线索】" not in rec.text


@pytest.mark.parametrize(("text", "want"), [
    ("明天凌晨三点提醒我提交预算", "2026-12-31T03:00"),  # inclusive 18 h
    ("明天凌晨三点01分提醒我提交预算", "2026-12-31"),
    ("Remind me to submit tomorrow at midnight.", "2026-12-31T00:00"),
    ("Remind me to submit tomorrow at 03:00.", "2026-12-31T03:00"),
    ("Remind me to submit tomorrow at 3:01 am.", "2026-12-31"),
    ("Remind me to submit on January 3 at noon.", "2027-01-03"),
    ("Remind me next Wednesday at 15:30 to submit.", "2027-01-06"),
    ("提醒我2027年1月3日下午三点开会", "2027-01-03"),
    ("提醒我下个月3号下午三点开会", "2027-01-03"),
    ("提醒我大后天下午三点开会", "2027-01-02"),
    ("提醒我三天后下午三点开会", "2027-01-02"),
    ("提醒我今天下午三点开会", "2026-12-30T15:00"),
    ("提醒我下午三点开会", "2026-12-30T15:00"),
    ("提醒我三十分钟后开会", "2026-12-30T09:30"),
    ("Remind me in 45 minutes to leave.", "2026-12-30T09:45"),
    ("Remind me in 30 minutes about the meeting tomorrow at 3 pm", "2026-12-30T09:30"),
    ("Remind me tomorrow at 3 pm for 30 minutes", "2026-12-31"),
    ("提醒我明天下午三点开会，改到后天下午四点", "2027-01-01"),
])
def test_calendar_and_relative_windows(text, want):
    assert candidate(text).due_iso == want


@pytest.mark.parametrize("text", [
    "提醒我下周下午三点开会", "提醒我下周末下午三点开会", "提醒我昨天上午十一点开会",
    "提醒我明天或后天下午三点开会", "提醒我明天凌晨三点或四点开会", "提醒我后天或大后天下午三点开会",
    "提醒我2027年2月29日下午三点开会", "提醒我2026-12-29下午三点开会",
    "Remind me tomorrow or the day after tomorrow at 2 pm", "Remind me yesterday at 3 pm",
    "Remind me to submit on February 30 at 3 pm", "明天要开会讨论这个需求", "提醒我2029-01-01下午3点交稿",
])
def test_no_date_guess_or_wider_horizon(text):
    assert candidate(text) is None


def test_standalone_tomorrow_not_consumed_or_doubled():
    one = START.date() + timedelta(days=1)
    two = START.date() + timedelta(days=2)
    for resolve in (due._resolve_dates_extended, five4_engine.resolve_dates_v3):
        assert resolve("THE DAY AFTER TOMORROW", START) == [two]
        assert resolve("tomorrow or the day after tomorrow", START) == [one, two]
    assert five4_engine._resolve_relative_date("the day after tomorrow", START) == two
    assert due._resolve_dates_extended("2027年12月31日", START) == [datetime(2027, 12, 31).date()]
    d = due.DueTimeIndex()
    d.ingest_records([row("提醒我明天开会"), row("提醒我后天体检", id="b")])
    assert [e.record_id for e, _ in d.query(START, query_text="the day after tomorrow")] == ["b"]
    assert [e.record_id for e, _ in d.query(START, query_text="tomorrow")] == ["a"]


def test_role_boundary_and_day_without_source_time():
    text = "Remind me to submit tomorrow at 3 pm"
    item = candidate(text, assistant="I will remind you at 3 pm")
    assert item.due_iso == "2026-12-31" and item.action_summary == text
    assert candidate("谢谢", assistant="The meeting is tomorrow at 3 pm") is None
    assert candidate("谢谢", assistant="I will remind you on January 3 at 3 pm").due_iso == "2027-01-03"
    assert candidate("提醒我今天下午三点开会", date_only=True) is None
    assert candidate("提醒我明天凌晨两点开会", date_only=True).granularity == "day"


def test_local_midnight_after_utc_storage_and_gate_consistency(monkeypatch):
    monkeypatch.setenv(GATE, "full")
    local = START.replace(hour=1)
    stored = local.astimezone(timezone.utc)
    r = row(BASE, stored)
    target = local + timedelta(days=2, hours=8)
    req, rec = read([r], target)
    assert req.hits == {"a"} and "[2027-01-01 (今日事项)]" in rec.text
    view = build_authorized_view(query="你好", raw_records=[r], now=target)
    clue = five4_engine.evaluate_clockwork_clue(view.records[0], now_dt=target, status=None)
    assert clue == "[2027-01-01 (今日事项)] " + BASE
    assert not clockwork_gate.ClockGate("full", "你好", target).decide(
        "[2026-12-31 (今日事项)] " + BASE, view.records[0]
    ).allow_banner


def test_cancellation_reschedule_revoke_rollback_and_authorization():
    cache = DueSnapshotCache()
    target = START + timedelta(days=2)
    old = row()
    edit = row("开会改到下周三下午三点", START + timedelta(hours=1), id="b", turn=2, supersedes_ids=["a"])
    remove = dict(edit, user="取消开会提醒")
    for change in (remove, edit):
        req, rec = read([old, change], target, cache=cache)
        assert "a" in req.invalidated_ids and not req.hits and "今日事项)" not in rec.text
        req, rec = read([old, change], target, cache=cache, cutoff=1)
        assert req.hits == {"a"} and "今日事项)" in rec.text
    req, rec = read([old, edit], START + timedelta(days=7), cache=cache)
    assert req.hits == {"b"} and "[2027-01-06 (今日事项)]" in rec.text
    for denied in (dict(revoked=["a"]), dict(paths=["other"]), dict(cutoff=0)):
        req, rec = read([old], target, cache=cache, **denied)
        assert not req.hits and BASE not in rec.text
    access = iter([True, False])
    req, rec = read([old], target, cache=cache, live=lambda *_: next(access, False))
    assert req.hits == {"a"} and BASE not in rec.text and "今日事项)" not in rec.text
    assert not read([dict(old, known_at=(target + timedelta(minutes=1)).isoformat())], target, cache=cache)[0].hits
    assert read([old], target, cache=cache)[0].hits == {"a"}


def test_context_pins_both_caches_until_release():
    parser = due.DueRowParser()
    view = build_authorized_view(query="你好", raw_records=[row()], now=START)
    cache = DueSnapshotCache()

    @p1_context.with_p1_context
    def execute(_self, snapshot):
        with patch.dict(os.environ, {BIND: "0"}):
            assert parser.prepare(row())[1].due_iso == "2027-01-01"
            assert cache.get(snapshot, START, "daily")._entries_by_rid["a"].due_iso == "2027-01-01"

    execute(None, view)
    with patch.dict(os.environ, {BIND: "0"}):
        assert parser.prepare(row())[1].due_iso == "2026-12-30T15:00"
        assert cache.get(view, START, "daily")._entries_by_rid["a"].due_iso == "2026-12-30T15:00"



def test_raw_note_timestamp_prefix_and_banner_both_follow_reversible_binding(monkeypatch):
    cache = DueSnapshotCache()
    note = dict(row(""), text=BASE, extra={"_note_body": True})
    now = START.replace(hour=14, minute=50)
    old = "[2026-12-30T15:00 (定时提醒/约10分钟后到期)]"
    target = "[2027-01-01 (今日事项)]"
    outputs = []
    for switch in ("0", "1", "0"):
        monkeypatch.setenv(BIND, switch)
        req, rec = read([note], now, query="开会", cache=cache)
        assert rec.commit_ok and BASE in rec.text
        assert rec.text.count(old) == (2 if switch == "0" else 0)
        assert bool(req.hits) == ("【今日事项线索】" in rec.text) == (switch == "0")
        outputs.append(rec.text)
        if switch == "1":
            req, active = read([note], START + timedelta(days=2), query="开会", cache=cache)
            assert req.hits == {"a"} and active.text.count(target) == 2 and old not in active.text
    assert outputs[0] == outputs[2] and outputs[1] != outputs[0]


def test_inline_date_disagreed_with_correct_banner_while_nested_tomorrow_was_annotated(monkeypatch):
    from reme.twinwake.steno_v3.p1_display import inverse_receipt

    source = row(CASES[-1][0])
    target = START + timedelta(days=2)
    monkeypatch.setenv("STENO_351_INLINE_DATE", "off")
    _, bare = read([source], target, query="submit")
    monkeypatch.setenv("STENO_351_INLINE_DATE", "strict")
    _, annotated = read([source], target, query="submit")
    assert "day after tomorrow(2027-01-01" in annotated.text
    assert "2026-12-31" not in annotated.text
    assert inverse_receipt(annotated).text == bare.text
    assert not clockwork_gate._usable("Remind me the day after tomorrow", START, target, target.date(), None)


def test_real_minute_window_preserves_same_day_and_midnight():
    for source, text, when in (
        (START, "提醒我今天下午三点开会", START.replace(hour=15)),
        (START.replace(hour=22), "Remind me tomorrow at 2 am to leave.", START.replace(day=31, hour=2)),
    ):
        index = due.DueTimeIndex()
        entry = index.ingest_record(row(text, source))
        assert entry.granularity == "minute" and entry.due_ts_epoch == when.timestamp()
        for minutes, expected in [(-31, False), (-30, True), (0, True), (15, True), (16, False)]:
            assert bool(index.query(when + timedelta(minutes=minutes))) == expected



@pytest.mark.parametrize("text", [
    "周六提交验收资料，下午三点提醒我去取快递",
    "行程：周一答辩，地点：大厦，提醒我下午三点回电话",
    "提醒我下午三点体检，下周六还有复查",
    "Remind me at 3 pm to file the report, the meeting is next Wednesday.",
])
def test_unrelated_calendar_does_not_cancel_or_move_an_independent_time(text, monkeypatch):
    with monkeypatch.context() as context:
        context.delenv(BIND)
        legacy = candidate(text)
    assert due._calendar_clock(text, START) is None
    assert candidate(text) == legacy
    assert legacy.due_iso == "2026-12-30T15:00"


@pytest.mark.parametrize(("text", "expected"), [
    ("行程：提醒我周六下午三点回电话，别忘带材料", "2027-01-02"),
    ("记得整理资料，提醒我后天下午三点交稿", "2027-01-01"),
    ("Remind me to submit on January 3, 2027 at 15:30, bring the invoice", "2027-01-03"),
    ("提醒我先准备材料，开会改到明天凌晨两点", "2026-12-31T02:00"),
])
def test_date_and_clock_in_one_clause_still_bind(text, expected):
    assert candidate(text).due_iso == expected



@pytest.mark.parametrize("multi", [False, True])
def test_note_adapter_preserves_authorized_source_and_unifies_both_displays(multi, monkeypatch):
    from types import SimpleNamespace
    from reme.twinwake.projection import Evidence
    from reme.twinwake.steno_v3.reme_adapter import run_reme_multi_with_steno_v3, run_reme_with_steno_v3

    path = "digest/synthetic.md"
    chunk = SimpleNamespace(id="a", path=path, metadata={"timestamp": START.isoformat()})
    source = {"source_id": "a", "path": path, "utterances": [{"speaker": None, "text": BASE}]}
    note = Evidence(chunk, source, BASE, None, None)
    cache = DueSnapshotCache()
    for flag, hours, tag in (("0", 5, "2026-12-30T15:00"), ("1", 5, None), ("1", 48, "2027-01-01")):
        monkeypatch.setenv(BIND, flag)
        now = START + timedelta(hours=hours, minutes=50)
        req = DueRequest(cache, now, "daily")
        args = dict(evidence_map={"a": note}, due_request=req, now=now)
        result = (run_reme_multi_with_steno_v3(queries=["开会", "安排"], **args) if multi
                  else run_reme_with_steno_v3(query="开会", **args))
        assert result.commit_ok and BASE in result.text and result.final_tokens <= 4500
        assert "date_clue_text" not in note.source
        if tag:
            assert result.text.count("[" + tag + " (") == 2 and req.hits == {"a"}
        else:
            assert not req.hits and "2026-12-30T15:00" not in result.text and "【今日事项线索】" not in result.text


def test_parallel_frozen_contexts_do_not_share_wrong_rows():
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    view = build_authorized_view(query="你好", raw_records=[row()], now=START)
    cache = DueSnapshotCache()

    @p1_context.with_p1_context
    def saved_context(_self, snapshot):
        return copy_context()

    def lookup(ctx):
        index = ctx.run(cache.get, view, START, "daily")
        return index._entries_by_rid["a"].due_iso

    with patch.dict(os.environ, {BIND: "0"}):
        legacy = saved_context(None, view)
    candidate_context = saved_context(None, view)
    with ThreadPoolExecutor(max_workers=4) as pool:
        out = list(pool.map(lookup, [ctx.copy() for ctx in [legacy, candidate_context] * 20]))
    assert out == ["2026-12-30T15:00", "2027-01-01"] * 20



def test_local_month_end_sweep_including_leap_year_and_rollover():
    parser = due.DueRowParser()
    for year in (2024, 2026, 2027):
        for month in range(1, 13):
            for zone in (-11, 0, 8, 14):
                for hour in (9, 21, 23):
                    start = datetime(year, month, 1, hour, tzinfo=timezone(timedelta(hours=zone))) - timedelta(days=1)
                    target = start + timedelta(days=2)
                    for delta, phrase in (
                        (1, "明天"), (2, "后天"), (3, "大后天"), (9 - start.weekday(), "下周三"),
                        (2, f"{target.year}年{target.month}月{target.day}日"), (2, f"{target.month}月{target.day}日"),
                        (1, "tomorrow"), (2, "the day after tomorrow"),
                    ):
                        goal = (start + timedelta(days=delta)).replace(hour=15)
                        text = (f"Remind me to submit {phrase} at 3 pm" if phrase.isascii()
                                else f"提醒我{phrase}下午三点开会")
                        expected = (goal.strftime("%Y-%m-%dT%H:%M") if goal - start <= timedelta(hours=18)
                                    else goal.date().isoformat())
                        assert parser.prepare(row(text, start))[1].due_iso == expected



def test_split_event_and_foreign_clause_transfer():
    # Labels come from arithmetic on the start day, never from the parser.
    parser = due.DueRowParser()
    for zone in (-7, 5.5, 12):
        for hour in (8, 18, 22):
            source = datetime(2028, 2, 28, hour, tzinfo=timezone(timedelta(hours=zone)))
            for days, zh, en in ((1, "明天", "tomorrow"), (2, "后天", "the day after tomorrow")):
                for wall, chinese, english in ((10, "上午十点", "at 10 am"), (16, "下午四点", "at 4 pm")):
                    target = (source + timedelta(days=days)).replace(hour=wall)
                    result = (target.strftime("%Y-%m-%dT%H:%M") if target - source <= timedelta(hours=18)
                              else target.date().isoformat())
                    cases = [
                        f"{zh}，{chinese}，提醒我复诊",
                        f"请提醒我：{zh}，{chinese}去复诊",
                        f"提醒我复诊，{zh}，{chinese}",
                        f"考试是下周二，{zh}{chinese}提醒我去复诊",
                        f"通知：{zh}{chinese}提醒我去复诊，体检改在周日",
                        f"下周一上午八点要交稿，提醒我{zh}{chinese}去复诊",
                        f"{zh}{chinese}提醒我去复诊，今天晚上七点先核对票据",
                        f"{en}, {english}, remind me to collect the keys.",
                        f"Remind me to collect the keys {en}, {english}.",
                        f"Remind me, {en} {english}, to collect the keys.",
                        f"Remind me {en} {english} to collect the keys, the workshop is on Friday.",
                        f"Friday at 9 pm is the workshop, remind me {en} {english} to collect the keys.",
                    ]
                    for text in cases:
                        entry = parser.prepare(row(text, source))[1]
                        assert entry is not None and entry.due_iso == result, text


@pytest.mark.parametrize("text", [
    "后天，上午十点，提醒我缴费",
    "提醒我：后天，上午十点缴费",
    "The day after tomorrow, at 10 am, remind me to pay rent.",
])
def test_neutral_fragments_also_reach_full_gate(text, monkeypatch):
    monkeypatch.setenv(GATE, "full")
    req, rec = read([row(text)], START + timedelta(days=2))
    assert req.hits == {"a"} and "[2027-01-01 (今日事项)]" in rec.text


def test_no_imported_activity_foreign_recaps_or_mixed_lists():
    assert due._calendar_clock("出发时记得带包，周五下午三点，其他未定", START) is None
    for sentence in (
        "昨天办的事今天下午三点我还得去跟进",
        "这周三下午三点开会和下周六的工作安排一起记录",
        "我今天下午三点还要提交预算，前天已有初稿",
    ):
        with patch.dict(os.environ, {BIND: "0"}):
            before = candidate(sentence)
        assert before and candidate(sentence) == before


def test_corrected_future_day_no_longer_skips_a_later_implicit_update():
    entries = [
        row("提醒我后天下午三点提交项目预算"),
        row("提交项目预算改到下周二上午九点", START + timedelta(hours=33), id="b", turn=2),
    ]
    for flag, expected in (("0", "active"), ("1", "superseded")):
        with patch.dict(os.environ, {BIND: flag}):
            index = due.DueTimeIndex()
            index.ingest_records(entries)
            assert index._entries_by_rid["a"].status == expected
            assert index._entries_by_rid["b"].status == "active"
            if flag == "1":
                assert "a" in index.invalidated_ids
                assert not index.query(START + timedelta(days=2))
