"""Opt-in 24-hour dialogue stream and loss-averse last-speaker safety net."""
from __future__ import annotations

import os
import re
from dataclasses import replace
from datetime import timedelta

from .contracts import ChannelKind, EvidenceItem
from .l1_channels import _format_dialogue_text, _make_span


def enabled():
    return os.getenv("STENO_353_RECENT_POLICY") in ("candidates", "display")


def _speaker(view, r):
    return (not r.is_daily_index and not r.extra.get("_note_body")
            and r.record_id not in view.revoked_ids and (r.user_text.strip() or r.assistant_text.strip())
            and (view.cutoff_turn is None or r.turn is not None and r.turn <= view.cutoff_turn))


def _item(view, r):
    return EvidenceItem(
        item_id=r.record_id, channel=ChannelKind.DIALOGUE, span=_make_span(r),
        text=_format_dialogue_text(r, pair_enabled=view.profile.enable_dialogue_pairing),
        user_text=r.user_text, assistant_text=r.assistant_text, session_id=r.session_id,
        turn=r.turn, timestamp=r.timestamp, known_at=r.known_at, entity_keys=r.entity_keys,
        supersedes_ids=r.supersedes_ids, embedding=r.embedding, allow_assistant_compress=bool(r.assistant_text),
    )


def latest_speaker(view, pool):
    from .l2_adjudicator import latest_authorized_dialogue_id
    speakers = [r for r in view.records if _speaker(view, r)]
    key = latest_authorized_dialogue_id(speakers)
    if key is None:
        return None
    for it in pool:
        if it.item_id == key:
            return it
    return _item(view, next(r for r in speakers if r.record_id == key))


_FILLER = re.compile(
    r"(?:嗯+|哦+|好[的吧呀啊]?|谢谢你?|多谢|不客气|没问题|收到|知道了|明白了?|你好|早安|晚安|再见|"
    r"哈+|ok(?:ay)?|hi|hello|thanks?|thankyou|yourewelcome|sure|gotit|bye|goodnight|yes|no)+"
)


def _key(r):
    return tuple(re.sub(r"[\W_]+", "", s.casefold()) for s in (r.user_text, r.assistant_text))


def select_recent(view):
    from .balanced_refill import _utc
    rows = []
    for i, r in enumerate(view.records):
        if not _speaker(view, r):
            continue
        ts = _utc(r.timestamp)
        if not ts or not timedelta(0) <= view.now - ts <= timedelta(hours=24):
            continue
        known = _utc(r.known_at)
        if r.known_at and (not known or known > view.now):
            continue
        key = _key(r)
        if any(s and not _FILLER.fullmatch(s) and (len(s) >= 4 or any(c.isdigit() for c in s)) for s in key):
            rows.append((ts, r.turn or 0, i, key))
    if not rows:
        return {}
    session = view.records[max(rows)[2]].session_id
    rows.sort(key=lambda x: (bool(session and view.records[x[2]].session_id == session), x), reverse=True)
    seen, selected = set(), {}
    for _, _, i, key in rows:
        if key not in seen:
            seen.add(key)
            selected[i] = len(selected) + 1
            if len(selected) == 8:
                break
    return selected


def dual_route(view, items, scores, supersedes, status):
    """Keep normal hits in place; directly route eligible hints even outside max_pool."""
    chosen = select_recent(view)
    by_id = {it.item_id: it for it in items}
    for i, r in enumerate(view.records):
        rank = chosen.get(i)
        if not rank and not (r.extra.get("is_recent") and _speaker(view, r) and scores[i] > 0):
            continue
        if r.record_id not in by_id:
            by_id[r.record_id] = replace(
                _item(view, r), score=scores[i],
                supersedes_ids=tuple(dict.fromkeys((*r.supersedes_ids, *(supersedes or {}).get(r.record_id, ())))),
                metadata={"status_tag": (status or {}).get(r.record_id)},
            )
        if rank:
            it = by_id[r.record_id]
            by_id[r.record_id] = replace(it, metadata={**it.metadata, "recent_candidate": rank})
    return list(by_id.values())


def _attempt(view, rec, item, items, limit, victim=None, user_only=False):
    from .assistant_guard import _draft
    from .balanced_refill import _drop_from_overrides, _render, _sanitize_ts_overrides_for_s1_v2
    from .l4_renderer import _detect_self_contradictions, count_tokens

    plan = rec.plan
    primary = plan.p1_primary
    drops = dict(plan.dropped_reasons)
    overrides = plan.text_overrides
    if victim:
        primary = tuple(it for it in primary if it.item_id != victim.item_id)
        overrides = _drop_from_overrides(overrides, victim.item_id)
        drops[victim.item_id] = "redundant_speaker_tail"
    recent = item.channel == ChannelKind.RECENT
    drops.pop(item.item_id, None)
    dialogue = [it for it in items if it.channel in (ChannelKind.DIALOGUE, ChannelKind.NEIGHBOR, ChannelKind.RECENT)
                and it is not victim]
    if not recent:
        # Compact only repeated assistant timestamp headers, never an existing source body.
        from .l4_renderer import DisplayOverrides
        bodies = dict(overrides)
        if user_only:
            bodies[item.item_id] = "用户：" + item.user_text
        compact = frozenset(x.item_id for x in (*primary, item) if x.user_text and x.assistant_text)
        overrides = DisplayOverrides(bodies, getattr(overrides, "compact_ids", frozenset()) | compact,
                                     getattr(overrides, "ts_overrides", {}))
    trial = replace(plan, p1_primary=primary if recent else (*primary, item),
                    p3_recent=(*plan.p3_recent, item) if recent else plan.p3_recent,
                    text_overrides=_sanitize_ts_overrides_for_s1_v2(dialogue, item, overrides),
                    dropped_reasons=drops)
    draft = _draft(view, trial, _detect_self_contradictions(trial.p1_primary, view.query))
    size = count_tokens(draft)
    delta = size - rec.final_tokens
    if size > min(view.profile.total_budget, 4500) or delta > limit:
        return rec
    ledger = replace(plan.ledger, final_tokens=size, p1_tokens=plan.ledger.p1_tokens + (0 if recent else delta),
                     p3_refill_tokens=plan.ledger.p3_refill_tokens + (delta if recent else 0))
    out = _render(view, rec, replace(trial, ledger=ledger))
    if out.commit_reject_reason or not out.commit_ok:
        return out
    return out if out.text == draft else rec


def _redundant_tail(adj, plan, items):
    protected = {it.span.root_id for it in adj.primary_items[:6]}
    for it in items:
        protected.update((*it.anchor_ids, *it.date_clue_sources, *it.supersedes_ids))
    for _, ids in plan.p2_date_clues:
        protected.update(ids)
    for it in reversed(plan.p1_primary[6:]):
        if (it.span.root_id in protected or it.item_id in protected or it.metadata.get("_mq_head_tier")
                or it.atomic_group_id or it.anchor_ids or it.supersedes_ids or it.date_clue_text):
            continue
        # Only a fully duplicated displayed body may leave; never infer redundancy from rank.
        body = plan.text_overrides.get(it.item_id, it.text)
        if body and any(other.item_id != it.item_id and body in plan.text_overrides.get(other.item_id, other.text)
                        for other in items):
            yield it


def supplement(view, adj, rec, pool, remaining):
    from .balanced_refill import _authorized
    from .refill_checks import delivered_items

    if not rec.commit_ok or rec.commit_reject_reason:
        return rec
    items = delivered_items(rec)
    if not items:
        return rec
    records = {r.record_id: r for r in view.records}

    def eligible(it):
        return (it and _authorized(it, records.get(it.span.root_id), view)
                and all(x.span.root_id != it.span.root_id for x in items))

    last = adj.ranking_notes.get("_speaker_last")
    if eligible(last):
        out = _attempt(view, rec, last, items, 4500)
        if out is rec and last.user_text and last.assistant_text:
            out = _attempt(view, rec, last, items, 4500, user_only=True)
        if out is rec:
            for victim in _redundant_tail(adj, rec.plan, items):
                out = _attempt(view, rec, last, items, 4500, victim)
                if out is not rec:
                    break
        rec = out
        if not rec.commit_ok or rec.commit_reject_reason:
            return rec
        items = delivered_items(rec)
    if not items or remaining <= 0 or os.getenv("STENO_353_RECENT_POLICY") != "display":
        return rec
    ranked = sorted((it for it in pool if it.metadata.get("recent_candidate")),
                    key=lambda it: it.metadata["recent_candidate"])
    for candidate in ranked:
        if not eligible(candidate) or any(_key(candidate) == _key(x) for x in items):
            continue
        item = replace(candidate, item_id="rec:" + candidate.item_id, channel=ChannelKind.RECENT)
        out = _attempt(view, rec, item, items, remaining)
        if out is not rec:
            return out  # At most one additional full recent pair.
    return rec
