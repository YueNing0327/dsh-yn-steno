"""Restore provenance-bound user event text in residual space, after the calendar pass."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import replace
import re

from .l4_renderer import ANTI_FABRICATION_CONTRACT, count_tokens
from .v16_calendar import REL_RX

_TIME = re.compile(
    r"\b(?:\d{1,4}(?:[/:.-]\d{1,4}){1,2}|(?:mon|tues?|wed|thu(?:rs)?|fri|sat|sun)(?:day)?|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:tember)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|before|after|since|until|earlier|later|today|"
    r"days?|weeks?|months?|years?|hours?|minutes?|am|pm)\b|"
    r"昨天|今天|明天|前天|后天|上周|本周|下周|去年|今年|明年|星期|之前|之后|[零一二三四五六七八九十\d]+[年月日号点周天时分]",
    re.I,
)


def _align(raw, final, spans):
    """Project line-boundary spans through weekday insertion. Never locate a snippet by string search."""
    if raw == final:
        return spans
    starts = [0, *(m.end() for m in re.finditer("\n", raw))]
    ends = [pos - 1 for pos in starts[1:]] + [len(raw)]
    mapped = [0, *(m.end() for m in re.finditer("\n", final))]
    out = []
    for sp in spans:
        if sp.char_start == sp.char_end == 0 and sp.item_id.startswith("todo1:"):
            out.append(sp)  # pre-existing non-positional TODO receipt
            continue
        a = bisect_right(starts, sp.char_start) - 1
        b = bisect_right(starts, sp.char_end) - 1
        if (
            not 0 <= a <= b < len(mapped) - 1
            or starts[a] != sp.char_start
            or ends[b] != sp.char_end
            or sp.char_end <= sp.char_start
        ):
            return None
        out.append(replace(sp, char_start=mapped[a], char_end=mapped[b + 1] - 1))
    return tuple(out)


def restore_event_text(raw, receipt, view, fused_order):
    if (
        not receipt.commit_ok
        or receipt.commit_reject_reason
        or not receipt.trace.commit_ok
        or not receipt.plan.p2_events
        or not receipt.text.endswith(ANTI_FABRICATION_CONTRACT)
        or receipt.trace.pruning_trace.get("mode") in {"keep", "empty"}
    ):
        return receipt
    events = {it.item_id: it for it in receipt.plan.p2_events if it.metadata.get("temporal_mode")}
    if not events:
        return receipt
    spans = _align(raw.text, receipt.text, receipt.trace.delivered_spans)
    if spans is None:
        return receipt
    records = {r.record_id: r for r in view.records}
    ranks = {rid: i for i, rid in enumerate(fused_order)}
    seen = Counter(s.root_id for s in spans)
    budget = min(4500, view.profile.total_budget, receipt.plan.ledger.total_budget)
    candidates = []
    for index, sp in enumerate(spans):
        it = events.get(sp.item_id)
        if not it or sp.channel != "event" or seen[sp.root_id] != 1:
            continue
        rec = records.get(sp.root_id)
        if (
            rec is None
            or sp.root_id in view.revoked_ids
            or sp.root_id in view.rejected_by_l0
            or it.span.root_id != sp.root_id
            or rec.source_version != sp.source_version
            or rec.source_version != it.span.source_version
            or rec.path != it.span.path
            or (rec.start_line, rec.end_line) != (it.span.start_line, it.span.end_line)
        ):
            raise PermissionError("event source is no longer authorized")
        if (
            rec.is_daily_index
            or (rec.extra or {}).get("_note_body")
            or it.item_id in receipt.plan.text_overrides
            or it.span.char_start is not None
            or it.span.char_end is not None
        ):
            continue
        body = (rec.user_text or "").strip()
        if len(body) <= 110 or body in receipt.text:
            continue
        short = body[:110] + "…"
        block = receipt.text[sp.char_start : sp.char_end]
        if not (it.text.endswith("] " + short) and block.endswith(it.text)):
            continue
        tail = body[110:]
        rank = ranks.get(sp.root_id, len(ranks))
        time_signal = bool(_TIME.search(tail) or REL_RX.search(tail))
        priority = (rank >= 18, not time_signal, rank, -it.score, index)
        candidates.append((priority, index, body, short, it))
    if not candidates:
        return receipt
    edits = {}
    changed = {}
    total = receipt.final_tokens
    text = receipt.text

    def render():
        parts, cursor = [], 0
        for i in sorted(edits, key=lambda n: spans[n].char_end):
            b = spans[i].char_end
            short, original = edits[i]
            parts.extend((receipt.text[cursor : b - len(short)], original))
            cursor = b
        return "".join(parts) + receipt.text[cursor:]

    for _, index, body, short, it in sorted(candidates):
        if body in text:
            continue
        edits[index] = (short, body)
        proposed = render()
        cost = count_tokens(proposed)
        if cost > budget:
            del edits[index]
            continue
        text, total = proposed, cost
        changed[it.item_id] = replace(it, text=it.text[: -len(short)] + body, user_text=body)
    if not edits:
        return receipt
    # No roots are added. Revalidate every delivered source, including those after a changed event.
    for sp in spans:
        rec = records.get(sp.root_id)
        if (
            not rec
            or sp.root_id in view.revoked_ids
            or rec.source_version != sp.source_version
            or (
                view.live_auth_checker is not None
                and not view.live_auth_checker(sp.root_id, rec.path, rec.source_version)
            )
        ):
            raise PermissionError("authorization changed during event restoration")
    offsets = sorted((spans[i].char_end, len(body) - len(short)) for i, (short, body) in edits.items())

    def shifted(pos):
        return pos + sum(delta for end, delta in offsets if end <= pos)

    updated = tuple(replace(sp, char_start=shifted(sp.char_start), char_end=shifted(sp.char_end)) for sp in spans)
    for i, (_, body) in edits.items():
        if not text[updated[i].char_start : updated[i].char_end].endswith(body):
            raise ValueError("event span alignment failed")
    trace = dict(receipt.trace.pruning_trace)
    trace["event_restore"] = dict(
        offsets=1, eligible=len(candidates), restored=len(edits), extra_tokens=total - receipt.final_tokens
    )
    ledger = receipt.plan.ledger
    return replace(
        receipt,
        text=text,
        final_tokens=total,
        trace=replace(receipt.trace, delivered_spans=updated, pruning_trace=trace),
        plan=replace(
            receipt.plan,
            p2_events=tuple(changed.get(it.item_id, it) for it in receipt.plan.p2_events),
            ledger=replace(
                ledger, final_tokens=total, p2_tokens_used=ledger.p2_tokens_used + total - receipt.final_tokens
            ),
        ),
    )
