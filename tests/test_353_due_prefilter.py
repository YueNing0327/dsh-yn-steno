"""Differential checks for the optional prefilter, including text-free invalidations."""
from datetime import datetime
from itertools import product
from random import Random
from unittest.mock import patch

import pytest

from reme.twinwake.steno_v3 import due_time_index as due
from reme.twinwake.steno_v3.due_runtime import DueSnapshotCache
from reme.twinwake.steno_v3.l0_auth import build_authorized_view

FLAG = "STENO_353_DUE_PREFILTER"
STAMP = "2026-04-20T08:00:00+08:00"
BASE = datetime.fromisoformat(STAMP)

DATES = (
    "2026-04-28", "2026/5/01", "2026年五一", "2026年5月2日", "２０２６年４月２８日", "١٢月٣号",
    "4月22日", "十二月三十一日", "May 2", "22nd of April", "春节前两天", "除夕", "元旦", "国庆",
    "清明", "端午", "中秋", "五一", "劳动节", "圣诞", "元宵", "大后天", "明天", "明日", "后天", "今日",
    "今天", "今晚", "下周末", "周一", "下下星期五", "本礼拜六", "过三天后", "再过两周以后",
    "下个月三号", "下月初", "下月底", "月末", "Tomorrow", "today", "Tonight", "day after tomorrow",
    "in TWO DAYS", "after a week", "Monday", "next Friday", "this SUNDAY",
)
CLOCKS = (
    "in one hour and fifteen minutes", "in two hrs", "in thirty mins", "HALF AN HOUR LATER",
    "2 hours after activation", "半小时后", "过一刻钟", "三小时以后", "三十分钟后", "at noon",
    "by Midnight", "at 10 a.m.", "5:15pm", "until 12:00", "晚上六点半", "上午十一时三刻", "十点一刻",
)


def parse(text, *, assistant=False, day=False, op="", targeted=False):
    # Use a new uncached call so that a previous result cannot hide a mismatch.
    return due.DueRowParser._parse(
        "" if assistant else text, text if assistant else "", STAMP, day, op, targeted
    )


def test_required_markers_cover_resolvers():
    for stamp in DATES:
        assert due._resolve_dates_extended(stamp, BASE), stamp
        assert due._may_resolve_due(stamp)
    for stamp in CLOCKS:
        text = f"提醒我 remind me {stamp}"
        assert due._resolve_intraday_due(text, BASE) is not None, stamp
        assert due._may_resolve_due(stamp)


def test_parser_differential_multiscript(monkeypatch):
    rng = Random(303)
    examples = [f"请提醒我交款 {x}" for x in DATES + CLOCKS]
    tokens = DATES + CLOCKS + (
        "", " ", "取消", "改为", "改期", "别提醒我", "下周请假", "已经完成", "预约",
        "答应提醒你", "don't forget", "办完了", "please remind me", "傍晚", "春节账单", "no longer need",
    )
    for _ in range(1000):
        examples.append(rng.choice(("", "？", "；", "\n", " ")).join(rng.choices(tokens, k=rng.randrange(1, 6))))
    for example in examples:
        if not due._may_resolve_due(example):
            assert due._resolve_dates_extended(example, BASE) == []
            assert due._resolve_intraday_due(example, BASE) is None
    options = list(product((False, True), repeat=2))
    monkeypatch.delenv(FLAG, raising=False)
    reference = [parse(x, day=day, assistant=role) for day, role in options for x in examples]
    monkeypatch.setenv(FLAG, "1")
    assert [parse(x, day=day, assistant=role) for day, role in options for x in examples] == reference


@pytest.mark.parametrize("word,op,targeted", [("取消预约", "", False), ("改期", "", True), ("变更", "update", True),
                                            ("已完成", "done", False), ("撤回", "retract", True), ("改稿", "", True)])
def test_timeless_invalidation_is_not_filtered(monkeypatch, word, op, targeted):
    assert not due._may_resolve_due(word)
    monkeypatch.delenv(FLAG, raising=False)
    change, candidate = parse(word, op=op, targeted=targeted)
    assert change and candidate is None
    monkeypatch.setenv(FLAG, "1")
    assert parse(word, op=op, targeted=targeted) == (change, None)


def test_only_exact_one_enables_skip(monkeypatch):
    with patch.object(due, "_resolve_intraday_due", wraps=due._resolve_intraday_due) as check:
        for mode in ("0", "", "on", "true", "1"):
            monkeypatch.setenv(FLAG, mode)
            check.reset_mock()
            assert parse("清单已发") == (None, None)
            assert check.call_count == int(mode != "1")


def test_undated_cancel_still_uses_current_authorization(monkeypatch):
    records = [
        dict(id="a", path="a.md", turn=1, user="提醒我明天交房租。", timestamp="2026-04-19T09:12:00+08:00"),
        dict(id="b", path="b.md", turn=2, user="不用提醒", timestamp=STAMP, supersedes_ids=["a"]),
    ]
    for mode in ("0", "1"):
        monkeypatch.setenv(FLAG, mode)
        cache = DueSnapshotCache()
        for revoked in (set(), {"b"}, set()):
            view = build_authorized_view(raw_records=records, query="提醒", now=BASE, revoked_ids=revoked)
            index = cache.get(view, BASE, "daily")
            assert ("a" in index.invalidated_ids) == (not revoked)


def test_all_supported_calendar_and_duration_families_are_admitted():
    # Even valid dates too far in the past to become candidates must reach the resolver.
    for month in due._EN_MONTH:
        for text in (f"{month.upper()} 5", f"5th of {month}"):
            assert due._resolve_dates_extended(text, BASE)
            assert due._may_resolve_due(text)
    for day in "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split():
        assert due._may_resolve_due(day.upper())
    for suffix in ("点", "时", "分钟后", "小时以后"):
        for digit in "一二两三四五六七八九十０３٤":
            assert due._may_resolve_due(digit + suffix)
    for text in ("a.m.", "P.M.", "two HRS", "a MIN", "12:05", "2027-02-01", "2027/02/01"):
        assert due._may_resolve_due(text)
    for text in ("普通说明", "清单第２０号", "文件 123456", "文本便签和备注", "别提醒我", "别忘了"):
        assert not due._may_resolve_due(text)


def test_scope_and_memo_differential(monkeypatch):
    parser = due.DueRowParser()
    rows = [
        dict(timestamp=STAMP, user="普通工作记录，不是时间说明。", assistant="提醒你明天交房租。"),
        dict(timestamp=STAMP, user="不用再提醒。改期到下周三，帮我记。", five4_target="abc"),
        dict(timestamp="2026-04-20", user="提醒我三十分钟后出发。"),
        dict(timestamp="2026-04-20T18:00:00-05:00", user="Reminder: remind me in 10 minutes."),
        dict(timestamp="2026-04-20", text="五一预约体检。", five4_op="replace"),
    ]
    monkeypatch.delenv(FLAG, raising=False)
    reference = [parser.prepare(r) for r in rows]
    monkeypatch.setenv(FLAG, "1")
    fresh = due.DueRowParser()
    assert [fresh.prepare(r) for r in rows] == [parser.prepare(r) for r in rows] == reference
