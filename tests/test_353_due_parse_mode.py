"""A prepared calendar mode is part of the row and snapshot identity."""
from datetime import datetime
from unittest.mock import patch

import pytest

from reme.twinwake.steno_v3 import due_runtime as runtime, due_time_index as due
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.p1_context import with_p1_context
from reme.twinwake.steno_v3.pipeline import StenoV3Pipeline

FLAG = "STENO_353_CALENDAR_BIND"
SOURCE = datetime.fromisoformat("2026-04-20T08:00:00+08:00")
NOW = SOURCE.replace(hour=15, minute=31)
TEXT = "提醒我下午四点二十分取胶卷"
ROW = dict(id="x", user=TEXT, timestamp=SOURCE.isoformat(), path="session/dialog/q.jsonl", session="q", turn=1)


def parse(text, *mode):
    return due.DueRowParser._parse(text, "", SOURCE.isoformat(), False, "", False, *mode)


@pytest.mark.parametrize("ambient", ["0", "1"])
@pytest.mark.parametrize("prefilter", ["0", "1"])
def test_legacy_and_explicit_modes_are_self_contained(monkeypatch, ambient, prefilter):
    monkeypatch.setenv(FLAG, ambient)
    monkeypatch.setenv("STENO_353_DUE_PREFILTER", prefilter)
    with patch.object(due, "calendar_bind_enabled", side_effect=AssertionError("mode re-read")):
        assert parse(TEXT) == parse(TEXT, False)
        assert parse(TEXT)[1].due_iso == "2026-04-20T16:00"
        assert parse(TEXT, True)[1].due_iso == "2026-04-20T16:20"
        cancel = "取消2027年5月6日取胶卷"
        assert parse(cancel)[0].dates == {"2026-05-06", "2027-05-06"}
        assert parse(cancel, True)[0].dates == {"2027-05-06"}
        future = "remind me to post the film the day after tomorrow"
        assert parse(future)[1].due_iso == "2026-04-21"
        assert parse(future, True)[1].due_iso == "2026-04-22"
        assert parse("提醒我2027年5月6日下午四点二十分取胶卷", True)[1].due_iso == "2027-05-06"
        assert due._resolve_intraday_due(TEXT, SOURCE, binding=None).minute == 0
        assert due._resolve_intraday_due(TEXT, SOURCE, binding=None, bind_calendar=True).minute == 20


@pytest.mark.parametrize("mode", [False, True])
def test_snapshot_and_two_argument_auto(monkeypatch, mode):
    view = build_authorized_view(query="今天有哪些日程？", raw_records=[ROW], now=NOW)
    monkeypatch.setenv(FLAG, str(int(mode)))
    parser = due.DueRowParser()

    @with_p1_context
    def run(_, view):
        monkeypatch.setenv(FLAG, str(int(not mode)))
        assert due._resolve_intraday_due(TEXT, SOURCE).minute == (20 if mode else 0)
        assert parser.prepare(ROW)[1] == parse(TEXT, mode)[1]
        assert parse(TEXT)[1].due_iso.endswith("16:00")

    run(None, view)
    assert due._resolve_intraday_due(TEXT, SOURCE).minute == (0 if mode else 20)
    assert parser.prepare(ROW)[1] == parse(TEXT, not mode)[1]
    monkeypatch.setenv(FLAG, str(int(mode)))
    assert parser.prepare(ROW)[1] == parse(TEXT, mode)[1]
    assert parser._memo.cache_info().hits == 1 and parser._memo.cache_info().misses == 2


@pytest.mark.parametrize("mode", [False, True])
@pytest.mark.parametrize("entry", ["row", "prepare", "get"])
def test_switch_after_key_capture_cannot_poison_l4(monkeypatch, mode, entry):
    monkeypatch.setenv(FLAG, str(int(mode)))
    monkeypatch.setenv("STENO_351_CLOCK_GATE", "off")
    cache = runtime.DueSnapshotCache()
    view = build_authorized_view(query="今天有哪些日程？", raw_records=[ROW], now=NOW)
    module, name = (runtime, "_row") if entry == "get" else (due, "_parse_iso_dt")
    real = getattr(module, name)

    def switch(*args, **kwargs):
        # Only the environment changes. Keep the real parser, memo, L0 and index.
        monkeypatch.setenv(FLAG, str(int(not mode)))
        return real(*args, **kwargs)

    with patch.object(module, name, side_effect=switch) as hook:
        if entry == "row":
            cache._parser.prepare(ROW)
        elif entry == "prepare":
            cache.prepare([ROW], SOURCE.tzinfo, "daily")
        else:
            cache.get(view, NOW, "daily")
        assert hook.called
    for current in (mode, not mode, mode):
        monkeypatch.setenv(FLAG, str(int(current)))
        req = runtime.DueRequest(cache, NOW, "daily")
        packet = StenoV3Pipeline(due_request=req).run_view(view)
        assert packet.commit_ok and packet.final_tokens <= 4500
        assert cache._index._entries_by_rid["x"].due_iso == ("2026-04-20T16:20" if current else "2026-04-20T16:00")
        assert req.hits == (set() if current else {"x"})
        assert ("16:00 (定时提醒/" in packet.text) == (not current)
    assert cache._parser._memo.cache_info().misses == 2
