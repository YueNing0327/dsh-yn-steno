"""Deterministic, zero-LLM, verbatim-safe English Weekday & Relative-Date Calendar Reference.

Adds 3-letter weekdays (`Mon`..`Sun`) inside ISO date headers and emits a concise
`[Calendar Reference]` section strictly before `【作答契约】` on temporal queries,
enforcing the hard token budget and never altering a single character of dialogue body.
"""
from __future__ import annotations

import calendar
import datetime as dt
import os
import re
from typing import Any, Mapping, Sequence

from .l4_renderer import ANTI_FABRICATION_CONTRACT, count_tokens

NUM_WORDS: dict[str, int] = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "couple": 2, "couple of": 2, "few": 3,
}
WEEKDAYS: dict[str, int] = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
WD_SHORT = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTH_NAMES = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

TEMP_Q_RX = re.compile(
    r"\b(?:when|what\s+date|what\s+day|what\s+month|what\s+year|how\s+long|"
    r"how\s+many\s+(?:days|weeks|months|years)|before|after|first|last|earliest|latest|"
    r"recently|ago|since|until|duration|timeline|order|earlier|later|came\s+first|date|time|month|year)\b",
    re.I,
)

REL_RX = re.compile(
    r"\b("
    r"yesterday|"
    r"tomorrow|"
    r"the\s+day\s+before(?:\s+yesterday)?|"
    r"the\s+day\s+after(?:\s+tomorrow)?|"
    r"(?:last|this\s+past)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|weekend|month|year)|"
    r"next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|weekend|month|year)|"
    r"this\s+(?:coming\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend)|"
    r"(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple(?:\s+of)?)\s+"
    r"(?:days?|weeks?|months?|years?)\s+ago|"
    r"in\s+(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?)"
    r")\b",
    re.I,
)

DATE_TAG_RX = re.compile(r"(20\d{2}-\d{2}-\d{2})")
ISO_HEADER_RX = re.compile(
    r"(\[(?:(?:user|assistant)\s*@\s*)?)(20\d{2}-\d{2}-\d{2})"
    r"(T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?|\s+\d{2}:\d{2})?(\])"
)


def _add_months(d: dt.date, delta: int) -> dt.date:
    m0 = d.month - 1 + delta
    y = d.year + m0 // 12
    m = m0 % 12 + 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return dt.date(y, m, day)


def _fmt_date(d: dt.date) -> str:
    return f"{d.day} {MONTH_NAMES[d.month]} {d.year} ({WD_SHORT[d.weekday()]})"


def resolve_relative_expr(anchor: dt.date, expr: str) -> str | None:
    """Deterministically resolve an English relative date phrase against `anchor`."""
    s = re.sub(r"\s+", " ", (expr or "").strip().lower())
    if s == "yesterday":
        return _fmt_date(anchor - dt.timedelta(days=1))
    if s == "tomorrow":
        return _fmt_date(anchor + dt.timedelta(days=1))
    if s == "the day before yesterday":
        return _fmt_date(anchor - dt.timedelta(days=2))
    if s == "the day before":
        return _fmt_date(anchor - dt.timedelta(days=1))
    if s == "the day after tomorrow":
        return _fmt_date(anchor + dt.timedelta(days=2))
    if s == "the day after":
        return _fmt_date(anchor + dt.timedelta(days=1))

    m = re.match(r"^(?:last|this past)\s+(\w+)$", s)
    if m:
        unit = m.group(1)
        if unit in WEEKDAYS:
            delta = (anchor.weekday() - WEEKDAYS[unit]) % 7 or 7
            return _fmt_date(anchor - dt.timedelta(days=delta))
        if unit == "week":
            mon = anchor - dt.timedelta(days=anchor.weekday() + 7)
            sun = mon + dt.timedelta(days=6)
            return f"week of {mon.day}–{sun.day} {MONTH_NAMES[sun.month]} {sun.year} (around {_fmt_date(anchor - dt.timedelta(days=7))})"
        if unit == "weekend":
            days_to_sun = (anchor.weekday() - 6) % 7 or 7
            sun = anchor - dt.timedelta(days=days_to_sun)
            sat = sun - dt.timedelta(days=1)
            return f"{sat.day}–{sun.day} {MONTH_NAMES[sun.month]} {sun.year}"
        if unit == "month":
            prev = _add_months(anchor, -1)
            return f"{MONTH_NAMES[prev.month]} {prev.year}"
        if unit == "year":
            return f"{anchor.year - 1}"

    m = re.match(r"^next\s+(\w+)$", s)
    if m:
        unit = m.group(1)
        if unit in WEEKDAYS:
            delta = (WEEKDAYS[unit] - anchor.weekday()) % 7 or 7
            return _fmt_date(anchor + dt.timedelta(days=delta))
        if unit == "week":
            mon = anchor + dt.timedelta(days=7 - anchor.weekday())
            sun = mon + dt.timedelta(days=6)
            return f"week of {mon.day}–{sun.day} {MONTH_NAMES[sun.month]} {sun.year}"
        if unit == "weekend":
            days_to_sat = (5 - anchor.weekday()) % 7 or 7
            sat = anchor + dt.timedelta(days=days_to_sat)
            sun = sat + dt.timedelta(days=1)
            return f"{sat.day}–{sun.day} {MONTH_NAMES[sun.month]} {sun.year}"
        if unit == "month":
            nxt = _add_months(anchor, 1)
            return f"{MONTH_NAMES[nxt.month]} {nxt.year}"
        if unit == "year":
            return f"{anchor.year + 1}"

    m = re.match(r"^this\s+(?:coming\s+)?(\w+)$", s)
    if m:
        unit = m.group(1)
        if unit in WEEKDAYS:
            delta = (WEEKDAYS[unit] - anchor.weekday()) % 7
            return _fmt_date(anchor + dt.timedelta(days=delta))
        if unit == "weekend":
            days_to_sat = (5 - anchor.weekday()) % 7
            sat = anchor + dt.timedelta(days=days_to_sat)
            sun = sat + dt.timedelta(days=1)
            return f"{sat.day}–{sun.day} {MONTH_NAMES[sun.month]} {sun.year}"

    m = re.match(
        r"^(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple(?:\s+of)?)\s+"
        r"(days?|weeks?|months?|years?)\s+ago$",
        s,
    )
    if m:
        raw_n, unit = m.group(1), m.group(2)
        n = int(raw_n) if raw_n.isdigit() else NUM_WORDS.get(raw_n, 0)
        if n <= 0:
            return None
        if unit.startswith("day"):
            return _fmt_date(anchor - dt.timedelta(days=n))
        if unit.startswith("week"):
            return _fmt_date(anchor - dt.timedelta(days=7 * n))
        if unit.startswith("month"):
            d = _add_months(anchor, -n)
            return f"{MONTH_NAMES[d.month]} {d.year} (around {_fmt_date(d)})"
        if unit.startswith("year"):
            return f"{anchor.year - n}"

    m = re.match(
        r"^in\s+(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(days?|weeks?|months?|years?)$",
        s,
    )
    if m:
        raw_n, unit = m.group(1), m.group(2)
        n = int(raw_n) if raw_n.isdigit() else NUM_WORDS.get(raw_n, 0)
        if n <= 0:
            return None
        if unit.startswith("day"):
            return _fmt_date(anchor + dt.timedelta(days=n))
        if unit.startswith("week"):
            return _fmt_date(anchor + dt.timedelta(days=7 * n))
        if unit.startswith("month"):
            d = _add_months(anchor, n)
            return f"{MONTH_NAMES[d.month]} {d.year}"
        if unit.startswith("year"):
            return f"{anchor.year + n}"
    return None


def extract_calendar_clues(
    query: str,
    top_blocks: Sequence[Mapping[str, Any]],
    *,
    max_blocks: int = 12,
    max_clues: int = 8,
) -> list[str]:
    """Extract deterministic `[Calendar Reference]` bullet lines from top-ranked excerpts on temporal queries."""
    if not TEMP_Q_RX.search(query or ""):
        return []
    seen: set[tuple[str, str]] = set()
    clues: list[str] = []
    for b in top_blocks[:max_blocks]:
        dstr = str(b.get("date") or b.get("time") or "")[:10]
        if not re.fullmatch(r"20\d{2}-\d{2}-\d{2}", dstr):
            continue
        try:
            anc = dt.date.fromisoformat(dstr)
        except ValueError:
            continue
        txt = " ".join(
            str(b.get(k) or "")
            for k in ("user", "assistant", "asst_shown", "other", "text")
            if b.get(k)
        )
        for m in REL_RX.finditer(txt):
            expr = m.group(1)
            res = resolve_relative_expr(anc, expr)
            if res:
                ck = (dstr, expr.lower())
                if ck not in seen and len(clues) < max_clues:
                    seen.add(ck)
                    clues.append(f'- On {dstr} ({WD_SHORT[anc.weekday()]}), "{expr}" refers to {res}')
    return clues


def attach_english_calendar_clues(
    payload: str,
    query: str,
    top_blocks: Sequence[Mapping[str, Any]] | None = None,
    *,
    budget: int = 4500,
    max_blocks: int = 12,
    max_clues: int = 8,
    add_weekdays: bool = True,
) -> tuple[str, int]:
    """Attach 3-letter weekdays in headers and deterministic `[Calendar Reference]` strictly within `budget`.

    Never edits dialogue body text and preserves the exact `ANTI_FABRICATION_CONTRACT` suffix.
    """
    if not payload:
        return payload, 0
    # Prevent English weekday/calendar prose bleed into Chinese cards when pure-numeric headers are active.
    if os.getenv("STENO_TC_PURE_HEADER", "0").strip().lower() in {"1", "true", "on", "yes"}:
        if sum(1 for ch in (query or "") if "\u4e00" <= ch <= "\u9fff") >= 2:
            return payload, count_tokens(payload)
    c_marker = "【作答契约】"
    c_pos = payload.rfind(c_marker)
    if c_pos >= 0:
        body, contract = payload[:c_pos].rstrip(), "\n\n" + payload[c_pos:]
    else:
        body, contract = payload, ""

    body_wd = body
    if add_weekdays:
        out_lines = []
        for line in body.splitlines():
            dm = DATE_TAG_RX.search(line)
            if dm and ("[" in line[: dm.start() + 1] or line.lstrip().startswith("[")):
                try:
                    cd = dt.date.fromisoformat(dm.group(1))
                    wd = WD_SHORT[cd.weekday()]
                    # Only add weekday if not already annotated on this header
                    if f"{dm.group(1)} {wd}" not in line:
                        def _fmt_hdr(m: re.Match[str], _wd: str = wd) -> str:
                            tail = m.group(3) or ""
                            if tail.startswith("T"):
                                tail = " " + tail[1:]
                            return f"{m.group(1)}{m.group(2)} {_wd}{tail}{m.group(4)}"

                        line = ISO_HEADER_RX.sub(_fmt_hdr, line, count=1)
                except ValueError:
                    pass
            out_lines.append(line)
        body_wd = "\n".join(out_lines)

    clues = extract_calendar_clues(query, top_blocks or (), max_blocks=max_blocks, max_clues=max_clues)
    suffix = ("\n\n[Calendar Reference]\n" + "\n".join(clues) + contract) if clues else contract

    cand = body_wd + suffix
    t_cand = count_tokens(cand)
    if t_cand <= budget:
        return cand, t_cand

    # Fallback 1: keep clues without weekday header tags if card is close to 4500
    if clues:
        cand2 = body + suffix
        t2 = count_tokens(cand2)
        if t2 <= budget:
            return cand2, t2
        # Fallback 2: trim clues until within budget
        for k in range(len(clues) - 1, 0, -1):
            sub_suf = "\n\n[Calendar Reference]\n" + "\n".join(clues[:k]) + contract
            cand3 = body + sub_suf
            t3 = count_tokens(cand3)
            if t3 <= budget:
                return cand3, t3

    return payload, count_tokens(payload)
