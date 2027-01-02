"""Syntax-only clock evidence for STENO_353_CALENDAR_BIND. Never rendered as source text."""
from __future__ import annotations

from datetime import time
import re

_PERIOD = r"凌晨|清晨|早上|早晨|上午|中午|午后|下午|傍晚|晚上|今晚|明早|明晚"
_NUM = r"[零〇一二两三四五六七八九十]"
_HOUR = rf"(?:\d{{1,2}}|[一二]?十[一二三四五六七八九]?|{_NUM})[点时]"
_JOIN = re.compile(rf"(?P<p>{_PERIOD})\s*[,，:：]\s*(?={_HOUR})")
ZH_WALL = re.compile(
    rf"(?:(?P<p>{_PERIOD})\s*)?(?P<h>\d{{1,2}}|[一二]?十[一二三四五六七八九]?|{_NUM})[点时]"
    rf"(?:\s*(?P<m>一刻|三刻|半|(?:\d{{1,2}}|{_NUM}{{1,3}})分?))?"
)
_BAD_TAIL = re.compile(
    rf"^(?:{_NUM}|\d|几|多|不到|左右|上下|半|刻|过(?={_NUM}|\d|几)|差|分(?:$|钟)|秒|[:：]\d|钟(?:后|左右|上下)|来分)"
)
_BAD_HEAD = re.compile(r"(?:大约|约莫|(?<![预签])约|接近|快到|还差|大概|将近)\s*$")
_RANGE = re.compile(r"\s*(?:到|至|[-－~～—])\s*")
_BEGIN = re.compile(r"开场|开幕|开始|起始|开赛|开播|开演|开课")
_END = re.compile(r"结束|散会|闭幕|收场|闭场|下课|到期时")
_DELAY = re.compile(
    rf"提前|推迟|延后|稍后|(?:{_BEGIN.pattern}|{_END.pattern})(?:前|后)|(?:\d|{_NUM})+\s*(?:分钟|小时)"
)
_ANAPHORA = re.compile(r"开场|开始|签到|报到|参会|参加|入场|到场|登机|届时|到时|当天|\b(?:check in|join|attend)\b", re.I)
_NAMED_EVENT = re.compile(
    r"会议|开会|例会|讲座|培训|典礼|考试|面试|答辩|演出|展览|活动|航班|比赛|课程|复诊|预约|"
    r"\b(?:meeting|appointment|interview|seminar|flight|training|workshop)\b", re.I,
)
_NEW_TOPIC = re.compile(r"另外|另一|别的|无关|另行|换个话题|\b(?:separately|unrelated|another|different)\b", re.I)
_RESTATE = re.compile(r"(?:再说一遍|重复一遍|就是|也即|没错|同一时[刻间]|再次确认|再确认)")
_TAIL_REQUEST = re.compile(r"(?:请|准时|到点|记得|务必|就|再|在|按时|一定|记住|提醒我|提醒一下|别忘了|好的|一遍|[，,\s])*")


def join_meridiem(text: str) -> str:
    return _JOIN.sub(r"\g<p>", text)


def tied_event(descriptor: str, request: str) -> bool:
    if not _ANAPHORA.search(request) or _NEW_TOPIC.search(request):
        return False

    def subjects(text: str) -> set[str]:
        return {"会议" if title in ("会议", "例会", "开会", "meeting") else title
                for title in _NAMED_EVENT.findall(text.lower())}

    given, asked = subjects(descriptor), subjects(request)
    return len(given) == 1 and (not asked or given == asked)


def _minutes(raw: str) -> int | None:
    from .due_time_index import _parse_cn_int

    short = {"": 0, "半": 30, "一刻": 15, "三刻": 45}
    if raw in short:
        return short[raw]
    digits = raw.removesuffix("分").replace("〇", "零")
    if digits.startswith("零"):
        return _parse_cn_int(digits[1]) if len(digits) == 2 and digits[1] in "一二两三四五六七八九" else None
    if len(digits) == 1 and digits != "十" and not raw.endswith("分"):
        return None
    return _parse_cn_int(digits)


def interpreted(match: re.Match, inherited: str = "") -> time | None:
    """Consume the whole clock. Never read fifteen as five or twenty minutes as zero."""
    from .due_time_index import _parse_cn_int

    text = match.string
    if _BAD_HEAD.search(text[:match.start()]) or _BAD_TAIL.search(text[match.end():].lstrip()):
        return None
    prefix = text[:match.start()]
    if prefix and not match["p"]:
        if prefix[-1].isdecimal() and match["h"][0].isdecimal():
            return None
        if (not match["h"][0].isdecimal() and re.fullmatch(_NUM + "|百", prefix[-1])
                and not prefix[:-1].endswith(("周", "星期", "礼拜"))):
            return None
    hour = _parse_cn_int(match["h"].replace("〇", "零"))
    minute = _minutes(match["m"] or "")
    if hour is None or minute is None or not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return None
    period = match["p"] or inherited
    if period in ("下午", "午后", "傍晚", "晚上", "今晚", "明晚"):
        if hour in (0, 12):  # 晚上十二点 has an unresolved day boundary.
            return None
        if hour <= 11:
            hour += 12
    elif period == "中午":
        if hour in (1, 2):
            hour += 12
        if not 11 <= hour <= 14:
            return None
    elif period == "凌晨":
        if hour == 12:
            hour = 0
        if hour > 6:
            return None
    elif period and hour >= 12:
        return None
    return time(hour, minute)


def _inherited(first: re.Match, other: re.Match) -> str:
    """The right-hand clock may omit a shared period. Never invent one for both."""
    if other["p"] or not first["p"]:
        return ""
    from .due_time_index import _parse_cn_int

    hour = _parse_cn_int(other["h"])
    return first["p"] if hour is not None and 1 <= hour <= 12 else ""


def _connected_request(text: str, a: re.Match, b: re.Match) -> bool:
    """Require an adjacent delegated continuation, not two independent alarms."""
    gap = re.split("[，,]", text[a.end():b.start()])
    if len(gap) != 2:
        return False
    event = re.split("[，,]", text[:a.start()])[-1] + gap[0]
    request = gap[1] + re.split("[，,]", text[b.end():])[0]
    if "提醒" in event or _NEW_TOPIC.search(request) or re.search(r"别人的|其他|另一|无须|无需|不必|不用|不要", request):
        return False
    marker = re.search("提醒我|提醒一下|别忘了", request)
    if not marker:
        return False
    task = request[marker.end():].strip()
    return len(task) >= 2 and event.endswith(task)


def paired_clock(text: str) -> tuple[str, bool] | None:
    """Only select a directed endpoint or an actual restatement.

    The caller verifies one local date and one delegated event. False
    means retain its date but do not claim a precise minute.
    """
    matches = list(ZH_WALL.finditer(text))
    if len(matches) != 2:
        return None
    a, b = matches
    middle = text[a.end():b.start()]
    pieces = re.split("[，,]", text)
    if any(_NEW_TOPIC.search(fragment.strip()) for fragment in pieces[1:]):
        return None
    inherited = _inherited(a, b)
    start, end = interpreted(a), interpreted(b, inherited)
    if _RANGE.fullmatch(middle):
        request = " ".join(part for part in pieces if re.search(r"提醒|别忘|帮我记|闹钟|定时", part))
        begin, finish = bool(_BEGIN.search(request)), bool(_END.search(request))
        if begin == finish or _DELAY.search(text) or not start or not end or start >= end:
            return text, False
        token = a[0] if begin else inherited + b[0].strip()
        if not (a["p"] if begin else b["p"] or inherited) and 1 <= (start if begin else end).hour <= 12:
            return text, False
        return text[:a.start()] + token + text[b.end():], True
    if not start or start != end:
        return None
    tail = text[b.end():]
    parens = middle.rstrip().endswith(("（", "(")) and tail.lstrip().startswith(("）", ")"))
    request = re.split("[，,]", middle)[-1] + tail
    if not (_RESTATE.search(middle) or parens or ("提醒" in request and _TAIL_REQUEST.fullmatch(request))
            or _connected_request(text, a, b)):
        return None
    if not a["p"] and 1 <= start.hour <= 12:
        return text, False
    return text[:b.start()] + text[b.end():], True
