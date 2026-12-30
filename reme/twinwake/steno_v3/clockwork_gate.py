"""Opt-in Clockwork policy. No state travels between authorized snapshots."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import cached_property
import re

from . import due_time_index as due
from .contracts import AuthorizedRecord
from .p1_context import calendar_bind_enabled, setting


@dataclass(frozen=True)
class ClockDecision:
    mode: str
    allow_retrieval_boost: bool
    allow_banner: bool
    max_active: int
    reason: str


_CLOSED = re.compile(r"别.{0,4}提醒|不要.{0,4}提醒|不想.{0,4}提醒|别提日程|别提待办|不用.{0,4}提醒|关闭提醒|免打扰|勿扰|别打扰|don't remind|no reminders", re.I)
_QUIET = re.compile(r"安静|静音|别说话|陪陪我|只想倾诉|先听我说|不想被打扰|静一静|just listen|overwhelmed", re.I)
_HISTORY = re.compile(r"之前|过去|历史|当时|回顾|回忆|昨天|上周|去年|曾经|那天|以前|\b(?:yesterday|previously|history|last week)\b", re.I)
_SCHEDULE = re.compile(
    r"日程|待办|行程|安排了什么|有什么安排|什么事要做|有什么事|有啥安排|有安排吗|有约吗|有什么要做|要忙什么|有啥事|要做什么|有空吗|有冲突|空档|哪天|几点.{0,6}(?:开会|面试|预约)"
    r"|\b(?:agenda|schedule|calendar|plans|what.*due|am i free)\b", re.I
)
_FOCUSED = re.compile(r"专注|只(?:要|看|说|讲|答|聊|讨论|处理|关注|输出)|代码|编程|调试|报错|翻译|改写|推导|写一|分析一下|debug|translate|focus", re.I)
_INCIDENTAL = re.compile(r"顺便|随口|顺带|随便|说起来|对了|闲聊|天气|聊聊|by the way|btw", re.I)
_INACTIVE = re.compile(r"不再|已办|完成了|已提交|已结束|交完了|失效|过期|已改期|改天再说|已取消|不用了|不必|未确认|还没确定|无需|不需要|不打算|不参加|不开会|\b(done|finished|expired|not going)\b", re.I)
_UNCERTAIN = re.compile(r"如果|假设|要是|可能|或许|大概|要不要|看能不能|假如|希望|未定|考虑|例子|例如|比如|会不会|吗[？?]?$|[“”「」\"]|\b(if|possibly|perhaps|suppose|example)\b", re.I)
_DELEGATE = re.compile(r"提醒我|记得提醒|提醒一下|帮我记|设.{0,3}闹钟|remind me|set (?:a |an )?(?:timer|alarm|reminder)", re.I)
_DEADLINE = re.compile(r"截止|到期|最后期限|最晚|不得晚于|deadline|\bdue\b", re.I)
_BOOKED = re.compile(r"约好|约了|已预约|预约了|预约成功|已确认|订好|定于|定在|booked|confirmed|scheduled", re.I)
_COMMIT = re.compile(r"务必|一定|答应|必须|别忘|保证|承诺|我得|我会|我[还需]?要|must|have to|promise|will", re.I)
_TIME = re.compile(r"(?:\d{1,2}[:：]\d{2}|[\d一二三四五六七八九十两]+点|分钟后|小时后|\d+\s*(?:am|pm|minutes|hours))", re.I)
_HEADER = re.compile(r"^\[(\d{4}-\d\d-\d\d)(?:T(\d\d:\d\d))? \((今日事项|明日事项|日程冲突线索|定时提醒/[^)\n]+)\)\] (.+)$")
_DATE_WORDS = re.compile(r"大?后天|明天|今天|明日|今日|今晚|明早|明晚|today|tomorrow|tonight", re.I)


def conversation_mode(query: str) -> str:
    if _CLOSED.search(query):
        return "closed"
    if _QUIET.search(query) or due._EMOTIONAL_DISTRESS_RE.search(query):
        return "quiet"
    if _HISTORY.search(query):
        return "historical"
    if due._CANCEL_CUE_RE.search(query) or due._RESCHEDULE_CUE_RE.search(query) or _INACTIVE.search(query):
        return "updating"
    if _SCHEDULE.search(query):
        return "explicit_schedule"
    if _FOCUSED.search(query):
        return "focused"
    if _INCIDENTAL.search(query):
        return "incidental"
    return "ordinary"


_STOP_STATUS = {
    "cancel", "canceled", "cancelled", "completed", "complete", "superseded", "withdrawn", "revoked",
    "done", "expired", "inactive", "deleted", "retracted", "delete", "retract",
}


def _without_date_words(text: str) -> str:
    if calendar_bind_enabled():
        text = due._DAY_AFTER_TOMORROW.sub("", text)
    return _DATE_WORDS.sub("", text)


def _topic(text: str) -> str:
    text = due._ABS_DATE_RE.sub("", _without_date_words(text))
    text = _DELEGATE.sub("", text)
    return re.sub(r"[\W_]+|请|记得|一下|提醒你|提醒您|到时候", "", text.lower())


def event_key(clue: str) -> str:
    match = _HEADER.fullmatch(clue)
    return match[1] + ":" + _topic(match[4]) if match else clue


def _inactive(text: str) -> bool:
    return bool(
        due._CANCEL_CUE_RE.search(text) or due._PURE_DATE_PAST_RECAP_RE.search(text)
        or due._TENTATIVE_HEDGE_RE.search(text) or due._is_hypothetical_text(text)
        or _UNCERTAIN.search(text) or _INACTIVE.search(text)
    )


def _usable(text: str, stamp: datetime, now: datetime, target: date, minute: str | None) -> bool:
    """Bind the activity and one real date to a single clause, never across speakers."""
    for match in due._ABS_DATE_RE.finditer(text):
        try:
            if date(*(int(match[k]) for k in ("y", "m", "d"))) != target:
                return False
        except ValueError:
            return False
    dates = set(due._resolve_dates_extended(text, stamp))
    binding = due._calendar_clock(text, stamp) if calendar_bind_enabled() else None
    if len(_TIME.findall(text)) > 1 and not (binding and binding.same_clock):
        return False
    intraday = due._intraday(text, stamp, binding)
    implicit_day = not dates and intraday is not None
    if implicit_day:
        dates.add(intraday.date())
    if dates != {target} or target < stamp.date():
        return False
    if minute:
        if not intraday or intraday.date() != target or intraday.strftime("%H:%M") != minute:
            return False
        if intraday < now:
            return False
    elif binding:
        # The source already binds its wall time to the target. Re-anchoring e.g.
        # "next Wednesday" at the target's midnight would add another week.
        if not intraday or intraday.date() != target or intraday < now:
            return False
    elif _TIME.search(text):
        # Re-resolve wall time on the target day, not the statement day.
        midnight = datetime.combine(target, datetime.min.time(), tzinfo=stamp.tzinfo)
        wall = due._resolve_intraday_due(_without_date_words(text), midnight)
        if not wall or wall.date() != target or wall < now:
            return False
    # Only join the already validated neutral date/time fragments. Mixed
    # days, multiple clocks and inactive sources still fail above.
    scope = binding.clause if binding and binding.day == target else text
    for clause in re.split(r"[,，]", scope):
        has_date = target in due._resolve_dates_extended(clause, stamp)
        if not has_date and not (implicit_day and _TIME.search(clause)):
            continue
        if _DELEGATE.search(clause):
            if len(_topic(_TIME.sub("", clause))) >= 2:
                return True
            continue
        if due._STRICT_SCHED_RE.search(clause) and (
            _COMMIT.search(clause) or _BOOKED.search(clause) or _DEADLINE.search(clause) or _TIME.search(clause)
        ):
            return True
    return False


class ClockGate:
    """One policy for ranking and rendering within the authorized snapshot."""

    @classmethod
    def create(cls, query: str, now: datetime, records=()) -> ClockGate | None:
        arm = setting("STENO_351_CLOCK_GATE")
        return cls(arm, query, now, records) if arm in {"render_only", "full"} else None

    def __init__(self, arm: str, query: str, now: datetime, records=()):
        self.arm = arm
        self.query = query
        self.now = due._parse_iso_dt(now)
        self.mode = conversation_mode(query)
        self.targets = set(due._resolve_dates_extended(query, self.now)) if 1 < self.now.year < 9998 else set()
        self.records = records
        self.by_id = {r.record_id: r for r in records}
        try:
            self.limit = max(0, min(2, int(setting("STENO_351_CLOCK_MAX_ACTIVE", "2"))))
        except ValueError:
            self.limit = 2

    @property
    def muted(self) -> bool:
        return not self.limit or self.mode in {"closed", "quiet", "historical", "updating"}

    @cached_property
    def later_changes(self):
        """Five4-only candidates may never have entered the due index."""
        changes = []
        for record in self.records:
            text = record.user_text or (record.raw_text if not record.assistant_text else "")
            if not (due._CANCEL_CUE_RE.search(text) or due._RESCHEDULE_CUE_RE.search(text) or _INACTIVE.search(text)):
                continue
            stamp = due._parse_iso_dt(record.timestamp)
            if not stamp or stamp > self.now:
                continue
            for sentence in due._SENT_SPLIT_RE.split(text):
                if (due._CANCEL_CUE_RE.search(sentence) or due._RESCHEDULE_CUE_RE.search(sentence)
                        or _INACTIVE.search(sentence)):
                    words = set(due._extract_content_tokens(_without_date_words(sentence)))
                    changes.append((stamp, words, set(due._resolve_dates_extended(sentence, stamp))))
        return tuple(changes)

    @cached_property
    def recent_reminders(self) -> tuple[tuple[datetime, str, set[date]], ...]:
        """Only explicit reminders already visible in this authorized snapshot."""
        recent = []
        for other in self.records:
            if not other.assistant_text or not re.search(r"提醒你|提醒您|别忘|reminder", other.assistant_text, re.I):
                continue
            stamp = due._parse_iso_dt(other.timestamp)
            if stamp and stamp <= self.now and self.now - stamp <= timedelta(minutes=30):
                dates = set(due._resolve_dates_extended(other.assistant_text, stamp))
                recent.append((stamp, _topic(other.assistant_text), dates))
        return tuple(recent)

    def decide(
        self, clue: str, rec: AuthorizedRecord | None, status: str | None = None, *, source: datetime | None = None,
    ) -> ClockDecision:
        reason = self._reason(clue, rec, status, source)
        allowed = reason == "active"
        return ClockDecision(self.mode, self.arm != "full" or allowed, allowed, self.limit, reason)

    def _reason(self, clue, rec, status, source):
        if self.muted:
            return "muted"
        if str(status).strip().lower() in _STOP_STATUS:
            return "inactive"
        match = _HEADER.fullmatch(clue)
        if not match:
            return "unverified"
        day, minute, label, summary = match.groups()
        try:
            target = date.fromisoformat(day)
        except ValueError:
            return "invalid_date"
        delta = (target - self.now.date()).days
        if delta < 0 or (delta > 1 and target not in self.targets):
            return "outside_window"
        if (label == "今日事项" and delta != 0) or (label == "明日事项" and delta != 1):
            return "wrong_label"
        if self.mode == "explicit_schedule" and self.targets and target not in self.targets:
            return "wrong_day"
        if bool(minute) != label.startswith("定时提醒/") or (label == "日程冲突线索" and target not in self.targets):
            return "wrong_label"
        text = summary
        if rec:
            op = str(rec.extra.get("five4_op", "")).lower()
            state = str(rec.extra.get("status", "")).strip().lower()
            top_state = str(rec.extra.get("_source_status", "")).strip().lower()
            if {op, state, top_state} & _STOP_STATUS or rec.extra.get("_uncertain_timestamp"):
                return "inactive"
            source = due._parse_iso_dt(rec.timestamp)
            primary = rec.user_text or (rec.raw_text if not rec.assistant_text else "")
            if _inactive(primary):
                return "inactive"
            text = next((s.strip() for s in due._SENT_SPLIT_RE.split(primary)
                         if summary.rstrip("…") and s.strip().startswith(summary.rstrip("…"))), "")
            if not text:
                return "unsupported"
        if not source or not 1 < source.year < 9998 or source > self.now or _inactive(text):
            return "invalid_source"
        source = due._calendar_source(source, self.now, text)
        if not _usable(text, source, self.now, target, minute):
            return "weak"
        delegated = bool(_DELEGATE.search(text))
        deadline = bool(_DEADLINE.search(text))
        if self.mode == "focused" and not (delegated and _TIME.search(text) and (deadline or _COMMIT.search(text))):
            return "focused"
        if self.mode == "incidental" and not (delegated or deadline or _BOOKED.search(text)):
            return "incidental"
        activity = _DELEGATE.sub("", _without_date_words(due._ABS_DATE_RE.sub("", text)))
        words = set(due._extract_content_tokens(activity))
        for stamp, changed, dates in self.later_changes:
            if source < stamp and len(words & changed) >= (1 if target in dates else 2):
                return "updated"
        overlap = words.intersection(due._extract_content_tokens(self.query))
        precise = self.mode == "explicit_schedule" and self.targets == {target}
        if delta == 1 and not (delegated or precise or overlap):
            return "unrelated_tomorrow"
        if delta > 1 and not (precise or overlap):
            return "unrelated_future"
        if self.mode != "explicit_schedule":
            for stamp, topic, dates in self.recent_reminders:
                if source < stamp and target in dates and _topic(text) in topic:
                    return "recently_shown"
        return "active"
