"""Independent synthetic checks: no provider, copied fixture or stored vector."""
from datetime import datetime, timedelta, timezone

import pytest

from reme.twinwake.steno_v3 import due_time_index as due, five4_engine
from reme.twinwake.steno_v3.due_runtime import DueRequest, DueSnapshotCache
from reme.twinwake.steno_v3.pipeline import StenoV3Pipeline

BIND = "STENO_353_CALENDAR_BIND"
CLOCK = "STENO_351_CLOCK_GATE"
NIGHT = datetime.fromisoformat("2028-02-28T23:00:00+05:30")
DAY = NIGHT.replace(hour=9)


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setenv(BIND, "1")
    monkeypatch.setenv(CLOCK, "off")
    monkeypatch.setenv("STENO_DUE_INDEX_ENABLED", "1")


def entry(text, start=NIGHT):
    return due.DueRowParser().prepare(dict(timestamp=start.isoformat(), user=text))[1]


def run(source, text, now, *, raw=False, cache=None, live=None):
    item = dict(id="r", path="digest/demo.md", session="s", turn=1, timestamp=source.isoformat(), text=text)
    if not raw:
        item["user"] = text
    req = DueRequest(cache or DueSnapshotCache(), now, "daily")
    rec = StenoV3Pipeline(due_request=req).run(
        query="今天还有什么安排？", raw_records=[item], now=now, domain="demo", cutoff_turn=1,
        allowed_paths=["digest/demo.md"], live_auth_checker=live, precomputed_vec_scores={"r": 0.9},
        external_rank_scores={"r": 1},
    )
    assert rec.final_tokens <= 4500
    return req, rec


@pytest.mark.parametrize("raw", [False, True])
def test_tail_request_does_not_detach_the_only_calendar_and_clock(raw, monkeypatch):
    source = datetime.fromisoformat("2027-01-30T09:00:00+08:00")
    text = "后天下午三点开会，记得提醒我去参加青篱例会"
    early = source.replace(hour=14, minute=50)
    cache = DueSnapshotCache()
    with monkeypatch.context() as off:
        off.delenv(BIND)
        req, old = run(source, text, early, cache=cache, raw=raw)
        assert req.hits == {"r"} and "2027-01-30T15:00" in old.text
    req, new = run(source, text, early, cache=cache, raw=raw)
    assert not req.hits and new.commit_ok and "2027-01-30T15:00" not in new.text
    req, recovered = run(source, text, early + timedelta(days=2), cache=cache, raw=raw)
    assert req.hits == {"r"} and recovered.commit_ok and "2027-02-01" in recovered.text
    assert text in recovered.text
    check = iter([True, False])
    req, denied = run(source, text, early + timedelta(days=2), raw=raw, live=lambda *_: next(check, False))
    assert req.hits == {"r"} and text not in denied.text and "今日事项)" not in denied.text


@pytest.mark.parametrize(("statement", "expected"), [
    ("明天下午，三点二十分提醒我提交验收单", "15:20"),
    ("明天中午一点提醒我去入场", "13:00"),
    ("明天中午十二点半提醒我提交验收单", "12:30"),
    ("明天凌晨十二点零五分提醒我提交验收单", "00:05"),
    ("明天凌晨一点一刻提醒我检票", "01:15"),
    ("明天凌晨两点三刻提醒我检票", "02:45"),
    ("明天八点二十提醒我开标", "08:20"),
    ("明天上午八点零七分提醒我检票", "08:07"),
    ("明天上午十点四十五分提醒我复诊", "10:45"),
    ("明天十五点二十五分提醒我打印", "15:25"),
    ("明天预约下午四点二十分去复诊，记得提醒我", "16:20"),
    ("明天早上九点过来开会，提醒我参加", "09:00"),
    ("班级会议定在明天，上午八点半提醒我签到", "08:30"),
    ("The workshop is tomorrow, remind me at 8 am to check in.", "08:00"),
    ("明天上午九点到十一点培训，开课时提醒我", "09:00"),
    ("明天上午九点到十一点培训，结束时提醒我", "11:00"),
    ("明天下午一点至四点半讲座，闭幕时提醒我", "16:30"),
    ("明天下午一点至四点半讲座，开幕时提醒我", "13:00"),
    ("明天下午两点半培训，下午两点半提醒我", "14:30"),
    ("明天下午两点半培训，提醒我两点半", "14:30"),
    ("明天下午三点培训，三点提醒我", "15:00"),
    ("提醒我明天下午四点（16点）参加讲座", "16:00"),
])
def test_verified_calendar_meridiem_or_endpoint(statement, expected):
    got = entry(statement)
    assert got and got.due_iso == "2028-02-29T" + expected
    assert got.action_summary == statement


@pytest.mark.parametrize("text", [
    "明天晚上十二点提醒我入场",
    "明天下午三点几分提醒我带票", "明天下午三点六十分提醒我带票",
    "明天下午三点左右提醒我带票", "明天下午三点半左右提醒我带票",
    "明天下午四点二十来分提醒我递交资料", "明天下午四点20分35秒提醒我交材料",
    "明天下午四点不到提醒我提交验收单", "明天下午三点过五分提醒我提交验收单",
    "明天下午两点到五点培训，开始和结束都提醒我",
    "明天下午两点到五点培训，结束前提醒我",
    "明天下午两点到五点培训，提醒我去一下",
    "明天早上十一点至一点培训，结束时提醒我",
    "明天晚上十一点到凌晨一点演出，结束时提醒我",
])
def test_no_made_up_minute_for_partial_ambiguous_or_unsupported_clock(text):
    got = entry(text)
    assert got and got.due_iso == "2028-02-29" and got.granularity == "day"
    assert due._resolve_intraday_due(text, NIGHT) is None



def test_month_and_year_tail_transfer():
    parser = due.DueRowParser()
    for day in (datetime(2024, 2, 28), datetime(2027, 12, 30), datetime(2029, 4, 29)):
        for zone in (-9, 0, 5.5, 13):
            for hour in (8, 18, 23):
                start = day.replace(hour=hour, tzinfo=timezone(timedelta(hours=zone)))
                for days, word in ((1, "明天"), (2, "后天")):
                    stamp = start + timedelta(days=days)
                    for phrase in (word, f"{stamp.month}月{stamp.day}号", stamp.strftime("%Y年%m月%d日")):
                        for spoken, h, m in (("下午四点十五分", 16, 15), ("上午九点半", 9, 30), ("中午一点", 13, 0)):
                            deadline = stamp.replace(hour=h, minute=m)
                            want = (deadline.isoformat()[:16] if deadline - start <= timedelta(hours=18)
                                    else deadline.date().isoformat())
                            for tail in ("记得提醒我参加新楼培训", "别忘了提醒我带相关证明"):
                                text = phrase + spoken + "培训，" + tail
                                item = parser.prepare(dict(user=text, timestamp=start.isoformat()))[1]
                                assert item and item.due_iso == want and item.action_summary == text


def test_undated_clock_never_rolls_and_countdowns_are_not_calendar_offsets():
    assert entry("中午一点提醒我提交预算", DAY).due_iso == "2028-02-28T13:00"
    assert entry("中午一点提醒我提交预算", NIGHT) is None
    assert entry("下午三点几分提醒我缴费", DAY) is None
    assert entry("提醒我二十分钟后出发", DAY).due_iso == "2028-02-28T09:20"


def test_mixed_activities_and_ambiguous_directives_do_not_become_restatements():
    for text in (
        "后天下午三点开会，下午三点提醒我签另一份文件",
        "后天下午三点开会，上午三点提醒我",
        "明天下午三点开会，后天下午三点提醒我签到",
        "提醒我明天早上八点复诊，下午三点另外提醒我开会",
    ):
        result = due._calendar_clock(text, NIGHT)
        assert not (result and result.same_clock)
    assert entry("明天上午九点复查，今天下午三点提醒我寄钥匙", DAY).due_iso == "2028-02-28T15:00"
    assert entry("明天上午九点复查，后天下午三点提醒我寄钥匙", DAY).due_iso == "2028-03-01"
    assert entry("明天上午九点复查，后天下午三点提醒我寄钥匙。取消提醒", DAY) is None


@pytest.mark.parametrize("gate", ["off", "full", "render_only"])
@pytest.mark.parametrize(("directive", "hour"), [("开场", 14), ("结束", 16)])
def test_interval_is_one_request_and_only_its_directed_endpoint(gate, directive, hour, monkeypatch):
    monkeypatch.setenv(CLOCK, gate)
    text = f"明天下午两点至四点培训，{directive}时提醒我"
    target = NIGHT.replace(hour=hour) + timedelta(days=1)
    other = NIGHT.replace(hour=16 if hour == 14 else 14) + timedelta(days=1)
    req, rec = run(NIGHT, text, target - timedelta(minutes=5))
    assert req.hits == {"r"} and f"T{hour}:00 (定时提醒/" in rec.text
    req, rec = run(NIGHT, text, other - timedelta(minutes=5))
    assert not req.hits and "定时提醒/" not in rec.text


def test_no_new_timeout_or_shift_of_independent_clocks():
    texts = ("明天中午一点提醒我复诊", "明天下午，三点二十分提醒我复诊", "明天凌晨十二点半提醒我复诊")
    for text, hh, mm in zip(texts, (13, 15, 0), (0, 20, 30), strict=True):
        goal = NIGHT.replace(hour=hh, minute=mm) + timedelta(days=1)
        for lag in (18 * 60, 18 * 60 + 1):
            source = goal - timedelta(minutes=lag)
            if source.date() == goal.date():
                continue
            item = entry(text, source)
            assert item.granularity == ("minute" if lag == 18 * 60 else "day")
        assert five4_engine.resolve_dates_v3(text, NIGHT) == [goal.date()]



def test_no_transfer_to_unrelated_subject_or_unnamed_event():
    for ending in ("提醒我去领取材料", "提醒我参加另一场会议", "提醒我去参加比赛"):
        text = "会议安排在后天，下午三点" + ending
        assert due._calendar_clock(text, DAY) is None
    reference = "会议安排在后天，下午三点提醒我入场"
    got = entry(reference, DAY)
    assert got.granularity == "day" and got.due_iso == "2028-03-01"


def test_calendar_context_with_and_without_explicit_local_day():
    assert entry("明天我回老家。下午三点提醒我缴费", DAY).due_iso == "2028-02-28T15:00"
    assert entry("明天我回老家，今天下午三点提醒我缴费", DAY).due_iso == "2028-02-28T15:00"
    # With a single comma and no second date there is no positive license
    # to move an implied date earlier. Keep the old parser's interpretation.
    assert due._calendar_clock("明天我回老家，下午三点提醒我缴费", DAY) is None



@pytest.mark.parametrize(("cue", "hour"), [("开场", 14), ("结束", 16)])
@pytest.mark.parametrize("gate", ["off", "render_only", "full"])
def test_bare_range_uses_only_future_requested_endpoint_on_source_day(cue, hour, gate, monkeypatch):
    monkeypatch.setenv(CLOCK, gate)
    text = f"下午两点至四点培训，{cue}时提醒我"
    assert five4_engine.resolve_dates_v3(text, DAY) == []
    assert entry(text, NIGHT) is None
    target = DAY.replace(hour=hour)
    assert entry(text, DAY).due_iso == target.isoformat()[:16]
    req, rec = run(DAY, text, target - timedelta(minutes=10))
    assert req.hits == {"r"} and f"T{hour}:00 (定时提醒/" in rec.text
    for other in (DAY.replace(hour=14 if hour == 16 else 16), target + timedelta(days=1)):
        req, rec = run(DAY, text, other - timedelta(minutes=10))
        assert not req.hits and "【今日事项线索】" not in rec.text


@pytest.mark.parametrize("cue", ["开始和结束都", "结束前", "结束后", "开场前", "提前十分钟", ""])
def test_bare_unsupported_endpoint_never_defaults_to_the_first_clock(cue):
    text = f"下午两点至四点培训，{cue}提醒我"
    assert entry(text, DAY) is None
    assert due._resolve_intraday_due(text, DAY) is None
    assert five4_engine.resolve_dates_v3(text, DAY) == []



def test_countdown_preceding_range_is_not_an_endpoint_request():
    text = "半小时后提醒我整理下午两点至四点培训的讲义"
    assert entry(text, DAY).due_iso == "2028-02-28T09:30"



@pytest.mark.parametrize("raw", [False, True])
def test_handoff_does_not_duplicate_or_advance_the_date_in_the_packet(raw):
    text = "后天下午三点半下课，下午三点半提醒我带课件"
    source_day = DAY.replace(hour=15, minute=20)
    req, rec = run(DAY, text, source_day, raw=raw)
    assert not req.hits and "T15:30 (定时提醒/" not in rec.text
    req, rec = run(DAY, text, source_day + timedelta(days=2), raw=raw)
    assert req.hits == {"r"} and "2028-03-01" in rec.text and text in rec.text



def test_clock_and_date_owner_is_independent_of_event_vocabulary():
    # None of these invented activities needs to occur in a schedule vocabulary.
    for title in ("岚星折页", "访青台", "桐格会合", "合页采样", "Q3 service review"):
        for tail in ("记得提醒我去到场", "请提醒我准时抵达", "记得提醒我参加下半场"):
            for stamp, hour, minute in (("上午十点半", 10, 30), ("中午一点", 13, 0), ("下午三点二十分", 15, 20)):
                for name in ("明天", "2月29日", "2028-02-29"):
                    text = f"{name}{stamp}{title}，{tail}"
                    item = entry(text, NIGHT)
                    assert item and item.due_iso == f"2028-02-29T{hour:02d}:{minute:02d}"
                    assert item.action_summary == text
                    early = entry(text, DAY)
                    assert early.due_iso == "2028-02-29" and early.granularity == "day"


def test_coincident_unproven_activity_uses_only_the_owner_not_the_other_request():
    from reme.twinwake.steno_v3.l0_auth import build_authorized_view

    for fact in ("后天下午三点下课", "后天下午三点岚星折页", "后天下午三点散会"):
        for action in ("拿讲义", "交水费", "另行拿包裹", "收文件", "寄钥匙"):
            text = f"{fact}，下午三点提醒我{action}"
            value = due._calendar_clock(text, DAY)
            assert value and value.owner_only and not value.same_clock
            got = entry(text, DAY)
            assert got and got.due_iso == "2028-03-01" and got.action_summary == fact
            now = DAY + timedelta(days=2)
            view = build_authorized_view(
                query="今天有什么安排", raw_records=[dict(id="r", timestamp=DAY.isoformat(), user=text)], now=now,
            )
            clue = five4_engine.evaluate_clockwork_clue(view.records[0], now_dt=now, status=None)
            assert clue.endswith(fact) and action not in clue
            req, rec = run(DAY, text, now)
            assert req.hits == {"r"} and text in rec.text
            assert action not in rec.text.split("【今日事项线索】", 1)[1]
    assert entry("后天下午三点岚星折页，今天下午三点提醒我寄材料", DAY).due_iso == "2028-02-28T15:00"
    repeated = "后天下午四点归还样品，四点提醒我归还样品"
    assert due._calendar_clock(repeated, DAY).same_clock
    assert entry(repeated, DAY).action_summary == repeated
