"""Conservative stop on the selected MMR order, never on raw retrieval order."""
import os
import re
from bisect import bisect_left
from statistics import median

from .l4_renderer import dry_run_tokens, _get_cl100k_encoder
from .refill_rank import _terms, _VALUE, _STATE

_MULTI = re.compile(
    r"汇总|总结|所有|全部|哪些|分别|各自|比较|对比|梳理|综合|时间线|先后|历次|变化|"
    r"跨.{0,4}(?:会话|对话|时间)|多(?:个|次|条|方|段|种|来源|目标)|不同来源|"
    r"同时|以及|还有|和|与|及|、|一共|总共|至少|[?？].+[?？]|"
    r"\b(?:aggregate|all|both|and|each|multiple|several|sources|compare|across|"
    r"timeline|chronological|summari[sz]e|list|history|evolution|how many)\b", re.I)
_PENDING = re.compile(r"更正|纠正|改为|改成|改期|撤回|提醒|之前.{0,12}现在|\b(?:correction|instead|remind\w*|rescheduled)\b", re.I)


def _positive(name, default):
    try:
        value = int(os.getenv(name, default))
        return value if value > 0 else default
    except ValueError:
        return default


def _cost(items, contract):
    return dry_run_tokens(
        p1_primary=items, p1_anchored=(), p2_verbatim=(), p2_date_clues=(),
        p2_events=(), p2_broad=(), p3_neighbors=(), p3_recent=(),
        text_overrides={}, include_contract=contract,
    )


def stop_index(view, items, scores, cliff, dependencies):
    """Return the retained prefix length. Keep the inspected low run as a safety margin."""
    n = len(items)
    core = max(18, view.profile.max_primary)
    patience = _positive("STENO_351_DYNAMIC_PATIENCE", 3)
    minimum = _positive("STENO_351_DYNAMIC_MIN_TAIL", 4)
    if (not cliff or cliff > core or n <= core + max(minimum, patience)
            or _MULTI.search(view.query) or _get_cl100k_encoder() is None):
        return n

    facets = []
    states = []
    required = set(dependencies)
    for it in items:
        facets.append(set(it.entity_keys) | {m[0] for m in _VALUE.finditer(it.text)})
        states.append({m[0].lower() for m in _STATE.finditer(it.text)})
        required.update(it.supersedes_ids)
        required.update(it.anchor_ids)
    protected = core
    for i, it in enumerate(items[core:], core):
        if (it.date_clue_text or it.supersedes_ids or it.anchor_ids or it.metadata.get("status_tag")
                or it.item_id in required or it.span.root_id in required or _PENDING.search(it.text)):
            protected = i + 1
    if protected == n:
        return n

    levels = sorted(scores.get(it.item_id, it.score) for it in items)
    seen, covered, status, roots, turns = set(), set(), set(), set(), set()
    head = []
    previous = low = 0
    for i, it in enumerate(items):
        terms = _terms(it.text)
        relevance = bisect_left(levels, scores.get(it.item_id, it.score)) / (n - 1)
        novelty = len(terms - seen) / max(1, len(terms))
        facts = max(novelty, float(bool(facets[i] - covered)))
        temporal = bool(states[i] - status or any(re.search(r"\d|天|星期|周", x) for x in facets[i] - covered))
        adjacent = it.turn is not None and any((it.session_id, it.turn + d) in turns for d in (-1, 1))
        continuity = adjacent or bool(roots.intersection(it.anchor_ids))
        duplicate = len(terms & seen) / max(1, len(terms))
        value = .40 * relevance + .25 * facts + .20 * temporal + .15 * continuity - .25 * duplicate
        current = _cost(items[:i + 1], view.profile.include_contract)
        density = value / max(1, current - previous)
        previous = current
        seen.update(terms)
        covered.update(facets[i])
        status.update(states[i])
        roots.update((it.item_id, it.span.root_id))
        turns.add((it.session_id, it.turn))
        if i < core:
            head.append(density)
            continue
        reference = median(head[:cliff])
        low = low + 1 if reference > 0 and density < .20 * reference else 0
        end = i + 1
        if end >= max(protected, core + minimum) and low >= patience and end < n:
            if not any(facets[j] - covered or states[j] - status for j in range(end, min(n, end + 4))):
                return end
    return n
