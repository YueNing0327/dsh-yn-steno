"""B2: restore omitted source sentences after S1, without reopening L3."""
from __future__ import annotations

import os
import re
from dataclasses import replace
from datetime import timedelta

from ..rb_v10_distill_bala.bala_packer import ELLIPSIS, render_kept_spans
from ..rb_v10_distill_bala.sentence_split import split_sentences
from .balanced_refill import _authorized, _drop_from_overrides, _render, _utc
from .contracts import AdjudicationPlan, AuthorizedView, RenderReceipt
from .l2_adjudicator import latest_authorized_dialogue_id
from .l3_arbiter import _g8_extract_proper_nouns
from .l4_renderer import DisplayOverrides, _detect_self_contradictions, count_tokens, render_draft
from .refill_checks import delivered_items


_EXPLICIT = re.compile(
    r"依赖|前提是|必须先|更正|纠正|说错|改为|不是.{1,30}而是|承诺|答应|我(?:们)?会|我保证|"
    r"\b(?:depends? on|requires?|prerequisite|correction|i was wrong|i meant|"
    r"instead of|promise[ds]?|(?:i|we)(?: will|['’]ll)|committed to)\b", re.I,
)
_FACT = re.compile(
    r"\d+(?:[.:/-]\d+)*(?:年|月|日|号|点|元|个|%|次)?|星期[一二三四五六日天]|周[一二三四五六日天]|"
    r"明天|后天|下周|《[^》\n]{1,48}》|[`“][^`”\n]{1,48}[`”]|"
    r"已(?:完成|取消|提交|确认|关闭|开通|更新|预订|通过|发送)|改为|延期至|推迟到|"
    r"\b(?:tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"cancelled|canceled|confirmed|completed|rescheduled|postponed|approved|rejected|"
    r"booked|shipped|submitted|changed to|switched to)\b", re.I,
)


def _facts(text):
    # Do not treat enumeration markers as newly supplied quantities.
    text = re.sub(r"(?m)^\s*\d{1,3}[.)、]\s+", "", text)
    return {m.group().casefold() for m in _FACT.finditer(text)}


def _offers(item, folded):
    """Invert only a byte-exact native fold. Never guess at ambiguous edits."""
    source = item.assistant_text
    prefix = f"用户：{item.user_text}\n助手：" if item.user_text else "助手："
    if not folded.startswith(prefix) or ELLIPSIS in source or "```" in source:
        return
    body = folded[len(prefix):]
    spans = split_sentences(source)
    starts = {s.start: s.idx for s in spans}
    ends = {s.end: s.idx for s in spans}
    kept = set()
    cursor = 0
    for part in body.split(ELLIPSIS):
        part = part.strip()
        if not part:
            continue
        start = source.find(part, cursor)
        cursor = start + len(part)
        if start not in starts or cursor not in ends:
            return
        kept.update(range(starts[start], ends[cursor] + 1))
    if not kept or render_kept_spans(source, spans, sorted(kept))[0] != body:
        return
    known = _facts(item.user_text) | _facts(body)
    seen = (item.user_text + "\n" + body).casefold()
    for span in spans:
        if span.idx in kept or span.text in item.user_text:
            continue
        if _facts(span.text) - known or any(n not in seen for n in _g8_extract_proper_nouns(span.text)):
            yield prefix + render_kept_spans(source, spans, sorted(kept | {span.idx}))[0]


def _tail_plans(view, adj, plan, items, pairs):
    k = max(1, view.profile.max_primary)
    expanded = {it.item_id for it in adj.primary_items[k:]}
    protected = {latest_authorized_dialogue_id(view.records),
                 latest_authorized_dialogue_id([r for r in view.records if r.user_text or r.assistant_text])}
    last = adj.ranking_notes.get("_s1_v2_last_item")
    if last:
        protected.add(last.span.root_id)
    for it in items:
        protected.update((*it.anchor_ids, *it.date_clue_sources, *it.supersedes_ids))
    for _, cited in plan.p2_date_clues:
        protected.update(cited)
    for it in (*adj.primary_items[:k], *plan.p1_primary[:k]):
        protected.add(it.span.root_id)
    for victim in reversed(plan.p1_primary[k:]):
        key = victim.item_id
        if (key not in expanded or key in protected or victim.span.root_id in protected
                or victim.metadata.get("_mq_head_tier") or victim.atomic_group_id or victim.anchor_ids):
            continue
        remaining = tuple(it for it in plan.p1_primary if it.item_id != key)
        if _detect_self_contradictions(remaining, view.query) != pairs:
            continue
        plan = replace(plan, p1_primary=remaining,
                       text_overrides=_drop_from_overrides(plan.text_overrides, key),
                       dropped_reasons={**plan.dropped_reasons, key: "assistant_guard_reserved"})
        yield plan


def _draft(view, plan, pairs):
    return render_draft(
        p1_primary=plan.p1_primary, p1_anchored=plan.p1_anchored, p2_verbatim=plan.p2_verbatim,
        p2_date_clues=plan.p2_date_clues, p2_events=plan.p2_events, p2_broad=plan.p2_broad,
        p3_neighbors=plan.p3_neighbors, p3_recent=plan.p3_recent, text_overrides=plan.text_overrides,
        include_contract=view.profile.include_contract, contradiction_pairs=pairs,
    )[0]


def restore(view: AuthorizedView, adj: AdjudicationPlan, rec: RenderReceipt,
            limit: int) -> tuple[RenderReceipt, int]:
    """Return gross restored tokens: reserved tail removals never buy more shared credit."""
    mode = os.getenv("STENO_351_ASSISTANT_GUARD", "off").strip().lower()
    if (mode not in {"residual", "reserved"} or limit <= 0 or not rec.commit_ok
            or rec.commit_reject_reason or not rec.plan.text_overrides or not rec.text):
        return rec, 0
    try:
        reserve = min(192, int(os.getenv("STENO_351_ASSISTANT_RESERVE_TOK", "192")))
    except ValueError:
        reserve = 0
    if mode != "reserved" or not view.profile.dynamic_primary_k:
        reserve = 0
    plan = rec.plan
    records = {r.record_id: r for r in view.records}
    primary = {it.item_id: it for it in plan.p1_primary}
    spent = released = 0
    restored = set()
    pairs = None
    for ranked in adj.primary_items[:min(6, max(1, view.profile.max_primary))]:
        if spent >= limit or len(restored) >= 2:
            break
        key = ranked.item_id
        item = primary.get(key)
        if not item or key not in plan.text_overrides or not item.allow_assistant_compress:
            continue
        root = item.span.root_id
        if root in restored or not _authorized(item, records.get(root), view):
            continue
        timestamp = _utc(item.timestamp)
        recent = timestamp and timedelta(0) <= view.now - timestamp <= timedelta(days=1)
        if not recent and not _EXPLICIT.search(item.user_text + "\n" + item.assistant_text):
            continue
        for body in _offers(item, plan.text_overrides[key]):
            if pairs is None:
                items = delivered_items(rec)
                pairs = _detect_self_contradictions(plan.p1_primary, view.query)
                if not items or _draft(view, plan, pairs) != rec.text:
                    return rec, 0
                current = rec.final_tokens
            overrides = plan.text_overrides
            updated = {**overrides, key: body}
            if isinstance(overrides, DisplayOverrides):
                updated = DisplayOverrides(updated, overrides.compact_ids, overrides.ts_overrides)
            trial = replace(plan, text_overrides=updated)
            size = count_tokens(_draft(view, trial, pairs))
            charge = size - current
            if not 0 < charge <= min(96, limit - spent):
                continue
            freed = 0
            if size > view.profile.total_budget:
                if size - view.profile.total_budget > reserve - released:
                    continue
                for smaller in _tail_plans(view, adj, trial, items, pairs):
                    new_size = count_tokens(_draft(view, smaller, pairs))
                    if size - new_size > reserve - released:
                        break
                    if new_size <= view.profile.total_budget:
                        trial, freed = smaller, size - new_size
                        break
                if not freed:
                    continue
            spent += charge
            released += freed
            restored.add(root)
            plan, current = trial, size - freed
            break
    if not spent:
        return rec, 0
    ledger = replace(plan.ledger, final_tokens=current,
                     p1_tokens=plan.ledger.p1_tokens + current - rec.final_tokens)
    out = _render(view, rec, replace(plan, ledger=ledger))
    if out.commit_reject_reason or not out.commit_ok:
        return out, 0  # Never roll back a live denial to a stale receipt.
    if out.final_tokens != current or out.text != _draft(view, plan, pairs):
        return rec, 0
    return out, spent
