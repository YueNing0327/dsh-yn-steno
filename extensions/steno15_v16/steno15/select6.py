from __future__ import annotations
from dataclasses import replace
from functools import wraps
from math import isfinite
MAX_INSERTIONS = 24
MAX_LOOK = 64
MIN_SLACK = 32

def _is_superset(base, final, added):
    """Remove only the displayed new blocks with their own separators; compare bytes."""
    from reme.twinwake.steno_v3 import balanced_refill as br
    from reme.twinwake.steno_v3.rc1_postpack import dual_audit_receipt, PackageL1Context
    old = base.trace.delivered_spans
    spans = final.trace.delivered_spans
    if len(spans) != len(old) + len(added) or br.delivered_items(final) is None:
        return False
    if any(dual_audit_receipt(base, final, PackageL1Context('off', None, None, None, False, False)).values()):
        return False
    originals = {x.item_id for x in (*base.plan.p1_primary, *base.plan.p3_neighbors)}
    new = {x.item_id: x for x in added}
    if not originals or len(new) != len(added):
        return False
    prior = False
    start = 0
    retained = []
    seen = 0
    offset = 0
    for sp in spans:
        key = sp.item_id
        if key not in new:
            if key in originals:
                prior = True
            if seen >= len(old):
                return False
            orig = old[seen]
            seen += 1
            if sp != replace(orig, char_start=orig.char_start + offset, char_end=orig.char_end + offset) or final.text[sp.char_start:sp.char_end] != base.text[orig.char_start:orig.char_end]:
                return False
            continue
        cand = new.pop(key)
        if not sp.user_verbatim_intact or sp.root_id != cand.span.root_id or sp.source_version != cand.span.source_version or (sp.channel != cand.channel.value):
            return False
        a, b = (sp.char_start, sp.char_end)
        if prior:
            a -= 2
            if final.text[a:sp.char_start] != '\n\n':
                return False
        else:
            b += 2
            if final.text[sp.char_end:b] != '\n\n':
                return False
        if a < start or b > len(final.text):
            return False
        retained.append(final.text[start:a])
        start = b
        offset += b - a
    retained.append(final.text[start:])
    return not new and seen == len(old) and (''.join(retained) == base.text)

def _valid_ctx(base, added):
    from reme.twinwake.steno_v3.rc1_postpack import build_package_l1_context
    if not getattr(base.plan.text_overrides, 'ts_overrides', None):
        return True

    def context(extras):
        return build_package_l1_context(base.plan, base.trace.delivered_spans, 'bijective', is_atomic_stream=False, extra_items=tuple(extras))
    a = context(())
    return (a.l1a_eligible or a.l1b_eligible) and context(added) == a

def extend(view, base, kw, stats):
    from reme.twinwake.steno_v3 import balanced_refill as br, l4_renderer as l4
    cap = min(view.profile.total_budget, br.TOTAL_BUDGET)
    room = cap - base.final_tokens
    scores = kw.get('external_rank_scores') or {}
    if not base.commit_ok or base.commit_reject_reason or (not base.text) or (not base.plan.p1_primary) or (not view.profile.include_contract) or (not base.text.endswith(l4.ANTI_FABRICATION_CONTRACT)) or (base.trace.request_id != view.request_id) or (not scores) or (room < MIN_SLACK):
        return base
    eligible = frozenset(kw['r4_ids']).intersection(scores)
    if not eligible:
        return base
    old = br.delivered_items(base)
    if not old:
        return base
    candidates = tuple((i for i in kw['dialogue_items'] if i.item_id in eligible))
    if not candidates:
        return base
    packed = br._Packed(view, old, candidates)
    records = {r.record_id: r for r in view.records}
    invalid = set(kw.get('invalidated_due_ids') or ())
    invalid.update(getattr(kw.get('v4_idx'), 'retracted_ids', None) or ())
    invalid.update(kw.get('due_reserved_clues') or ())
    inactive = {'cancelled', 'canceled', 'superseded', 'retracted', 'dropped', 'done', 'completed', 'revoked', 'withdrawn'}
    for rec in view.records:
        op = str(rec.extra.get('five4_op') or '').strip().lower()
        if op in {'cancel', 'retract', 'drop', 'replace', 'edit', 'update'}:
            invalid.add(rec.record_id)
            for target in ('five4_target', 'target_record_id', 'related_target_id', 'related_target_path'):
                old_key = rec.extra.get(target)
                if old_key:
                    invalid.add(str(old_key).strip())
    status = kw.get('status_map') or {}
    heads = kw.get('head_map') or {}
    offers = []
    for i in candidates:
        key = i.item_id
        if key in packed.ids or key in view.revoked_ids or key in invalid or i.supersedes_ids or i.atomic_group_id or i.anchor_ids or i.date_clue_text or packed.newer.get(key) or (heads.get(key) and key not in heads[key]) or i.metadata.get('_note_body') or (not (i.user_text or i.assistant_text)) or (str(i.metadata.get('status_tag', '')).strip().lower() in inactive) or (str(status.get(key, '')).strip().lower() in inactive) or (i.span.path in invalid) or (not isfinite(float(scores[key]))) or (not br._authorized(i, records.get(key), view)):
            continue
        offers.append(i)
    offers.sort(key=lambda i: (-float(scores[i.item_id]), i.turn or 0, i.item_id))
    active = []
    for pos, i in enumerate(offers[:MAX_LOOK]):
        if packed.blocked(i, base.plan):
            continue
        stats['considered'] += 1
        cost = l4.count_tokens(l4._format_item_block(i, {}) + '\n\n')
        if cost <= room:
            active.append(((pos + 12) * max(32, cost) ** 0.25, i, cost))
        if len(active) >= MAX_INSERTIONS * 2:
            break
    if not active:
        return base
    active.sort(key=lambda r: r[0])
    chosen = []
    for _, i, cost in active:
        if room < MIN_SLACK or len(chosen) >= MAX_INSERTIONS:
            break
        if cost > room or packed.blocked(i, base.plan):
            continue
        if not _valid_ctx(base, chosen + [i]):
            continue
        chosen.append(i)
        packed.add(i)
        room -= cost
    if not chosen:
        return base
    pairs = l4._detect_self_contradictions(base.plan.p1_primary, view.query)
    for trial in range(1, 5):
        if not chosen:
            break
        ids = {i.item_id for i in chosen}
        draft = replace(base.plan, p1_primary=(*base.plan.p1_primary, *chosen), dropped_reasons={k: v for k, v in base.plan.dropped_reasons.items() if k not in ids})
        if l4._detect_self_contradictions(draft.p1_primary, view.query) != pairs:
            stats['rejected'] += 1
            chosen = chosen[:len(chosen) // 2]
            continue
        res = br._render(view, base, draft)
        denied = br._denied_ids(res)
        if denied:
            roots = {i.span.root_id for i in (*old, *chosen) if i.item_id in denied}
            checker = view.live_auth_checker

            def guard(root, path, version):
                return root not in roots and checker is not None and checker(root, path, version)
            stats['revoked'] = 1
            return br._render(replace(view, live_auth_checker=guard), base, base.plan)
        if res.commit_ok and (not res.commit_reject_reason) and (base.final_tokens < res.final_tokens <= cap) and (res.text.count('【作答契约】') == 1) and _is_superset(base, res, chosen):
            stats['added_items'] = len(chosen)
            stats['added_tokens'] = res.final_tokens - base.final_tokens
            stats['touched'] = 1
            ledger = replace(draft.ledger, final_tokens=res.final_tokens, p3_refill_tokens=draft.ledger.p3_refill_tokens + stats['added_tokens'], dry_run_calls=draft.ledger.dry_run_calls + trial)
            return replace(res, plan=replace(res.plan, ledger=ledger))
        stats['rejected'] += 1
        chosen = chosen[:-1] if trial <= 2 else chosen[:len(chosen) // 2]
    return br._render(view, base, base.plan) if view.live_auth_checker else base
