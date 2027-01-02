from __future__ import annotations
import math, re
from dataclasses import replace
from collections import Counter
from . import packet9 as p
from .packet9 import C, ctx, l4, br, _all, _check
from reme.twinwake.steno_v3 import l1_channels as l1, l0_auth as l0
from reme.twinwake.steno_v3.l2_adjudicator import latest_authorized_dialogue_id
_INACTIVE = {'cancelled', 'canceled', 'superseded', 'retracted', 'dropped', 'done', 'completed', 'revoked', 'withdrawn', 'expired'}

def _invalid(v, kw):
    deny = set(v.revoked_ids)
    deny.update(kw.get('invalidated_due_ids') or ())
    deny.update(getattr(kw.get('v4_idx'), 'retracted_ids', None) or ())
    for k, x in (kw.get('status_map') or {}).items():
        if str(x).strip().lower() in _INACTIVE:
            deny.add(k)
    for k, heads in (kw.get('head_map') or {}).items():
        if heads and k not in heads:
            deny.add(k)
    for i in kw.get('dialogue_items') or ():
        deny.update(i.supersedes_ids)
        if str(i.metadata.get('status_tag') or '').strip().lower() in _INACTIVE:
            deny.add(i.span.root_id)
    for rec in v.records:
        deny.update(rec.supersedes_ids)
        if str(rec.extra.get('status', '')).strip().lower() in _INACTIVE:
            deny.add(rec.record_id)
        if str(rec.extra.get('five4_op', '')).strip().lower() in {'retract', 'drop', 'cancel', 'replace', 'edit', 'update'}:
            for key in ('five4_target', 'target_record_id', 'related_target_id', 'related_target_path'):
                if rec.extra.get(key):
                    deny.add(str(rec.extra[key]).strip())
    deny.update((k for k, n in Counter((r.record_id for r in v.records)).items() if n > 1))
    return deny

def _valid(v, x):
    if x.record_id in v.revoked_ids or (v.allowed_paths is not None and x.path not in v.allowed_paths):
        return False
    if v.cutoff_turn is not None and (x.turn is None or x.turn > v.cutoff_turn):
        return False
    for t in (x.known_at, x.timestamp):
        if not t:
            continue
        dt = l0.parse_iso_timestamp(t, strict=x.path.lower().endswith('.md'))
        if dt is None and x.path.lower().endswith('.md') or (dt is not None and dt > v.now):
            return False
    return True

def _rank(kw):
    rows = kw.get('raw_scores10') or []
    if isinstance(rows, dict):
        rows = [rows]
    if not rows:
        eligible = set(kw.get('r4_ids') or ())
        rows = [{k: float(s) for k, s in (kw.get('external_rank_scores') or {}).items() if k in eligible}]
    keys = {}
    ranks = []
    for row in rows:
        if any((not math.isfinite(float(z)) for z in row.values())):
            raise ValueError('non-finite score')
        order = sorted(row, key=lambda k: -float(row[k]))
        for k in order:
            keys.setdefault(k, len(keys))
        ranks.append({k: j + 1 for j, k in enumerate(order)})
    arr = {k: [float(row[k]) if k in row else None for row in rows] for k in keys}
    scores = {k: arr[k][0] if len(rows) == 1 else sum((1.0 / (20 + r[k]) for r in ranks if k in r)) for k in keys}
    return (sorted(keys, key=lambda k: -scores[k]), scores, arr)
_STUDENT_KEYS = ('rank_logits', 'keep_prob', 'logit', 'cut', 'context_logit', 'context_cut')
_EMPTY_STUDENT = dict.fromkeys(_STUDENT_KEYS)

def _record11(entry):
    if entry is None:
        return None
    if not isinstance(entry, dict) or set(entry) - set(_STUDENT_KEYS):
        raise ValueError('unexpected student field')
    row = dict(_EMPTY_STUDENT)
    for k, val in entry.items():
        if val is None:
            continue
        if hasattr(val, 'item'):
            val = val.item()
        if k.endswith('cut'):
            if type(val) is not bool:
                raise ValueError('expected boolean cut flag')
            row[k] = val
        else:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or (not math.isfinite(val)):
                raise ValueError('expected finite student score')
            if k == 'keep_prob' and (not 0 <= val <= 1):
                raise ValueError('invalid keep probability')
            row[k] = float(val)
    return row

def _students11(kw):
    rows = kw.get('student_scores11')
    raw = kw.get('raw_scores10')
    if isinstance(rows, dict):
        rows = [rows]
    if isinstance(raw, dict):
        raw = [raw]
    if not rows or not raw or len(rows) != len(raw):
        raise ValueError('student and rank input count')
    packed = []
    for group, query in zip(rows, raw):
        if not isinstance(group, dict):
            raise ValueError('bad student batch')
        if 'ids' in group and isinstance(group['ids'], (tuple, list)):
            extra = set(group) - set(_STUDENT_KEYS) - {'ids', 'pool_id', 'pool_sha256'}
            if extra:
                raise ValueError('unknown student array')
            ids = group['ids']
            if len(set(ids)) != len(ids):
                raise ValueError('duplicate student id')
            arrays = {k: group[k] for k in _STUDENT_KEYS if group.get(k) is not None}
            if any((len(t) != len(ids) for t in arrays.values())):
                raise ValueError('student alignment')
            group = {k: {name: a[j] for name, a in arrays.items()} for j, k in enumerate(ids)}
        if not group.keys() & query.keys():
            raise ValueError('no matching candidate ids')
        packed.append({k: _record11(group[k]) for k in query if k in group})
    return packed

def _student_entries(rows, key):
    entries = [row.get(key) for row in rows]
    flat = {k: next((r[k] for r in entries if r and r[k] is not None), None) for k in _STUDENT_KEYS}
    return (flat, entries)

def _baseline11(r):
    by_item = {i.item_id: i for i in _all(r.plan)}
    positions = {}
    for n, s in enumerate(r.trace.delivered_spans, 1):
        i = by_item[s.item_id]
        positions.setdefault(s.root_id, []).append((n, i))
    return positions

def _retained11(r, i, old):
    for n, b in old.get(i.span.root_id, ()):
        if b.span == i.span and b.channel.value in ('dialogue', 'recent', 'neighbor') and (b.user_text == i.user_text) and (b.assistant_text == i.assistant_text) and (b.item_id not in r.plan.text_overrides) and (not b.metadata.get('_p9_omits')):
            return (n, True)
    return (old[i.span.root_id][0][0], False) if i.span.root_id in old else (0, False)

def _collect(r, v, kw):
    _check(r, v)
    scores11 = _students11(kw)
    old_positions = _baseline11(r)
    records = {x.record_id: x for x in v.records}
    rank, scores, arr = _rank(kw)
    slots = {k: j + 1 for j, k in enumerate(rank)}
    if not rank:
        raise ValueError('missing true candidate rank')
    deny = _invalid(v, kw)
    delivered = {s.root_id for s in r.trace.delivered_spans}
    latest = kw.get('latest10') or ()
    if isinstance(latest, str):
        latest = [latest]
    last = latest_authorized_dialogue_id(v.records)
    mandatory = {k for k in latest if k}
    if last in delivered:
        mandatory.add(last)
    due = set(kw.get('due_reserved_clues') or ()) & delivered
    due.update((i.span.root_id for i in _all(r.plan) if i.metadata.get('_due_reserved')))
    mandatory.update(due)
    index = {i.item_id: i for i in kw.get('dialogue_items') or () if i.channel == C.ChannelKind.DIALOGUE}
    limit = max(18, int(kw.get('limit11', 120)))
    out = []
    invalid = 0
    forbidden = set()
    for key in rank + sorted(mandatory - set(rank)):
        if len(out) >= limit and key not in mandatory:
            continue
        x = records.get(key)
        if x is None or key in deny or x.path in deny or (not _valid(v, x)):
            invalid += 1
            forbidden.add(key)
            continue
        note = bool(x.extra.get('_note_body'))
        native_note = note and key in mandatory and (key in delivered) and bool(x.raw_text) and (not x.user_text) and (not x.assistant_text)
        if x.is_daily_index or (not native_note and (note or not (x.user_text or x.assistant_text))):
            invalid += 1
            continue
        it = index.get(key)
        if it is None:
            it = C.EvidenceItem(item_id=key, span=l1._make_span(x), channel=C.ChannelKind.DIALOGUE, text=l1._format_dialogue_text(x, pair_enabled=v.profile.enable_dialogue_pairing), user_text=x.user_text, assistant_text=x.assistant_text, session_id=x.session_id, timestamp=x.timestamp, turn=x.turn, known_at=x.known_at, supersedes_ids=x.supersedes_ids, allow_assistant_compress=bool(x.assistant_text), metadata={'status_tag': (kw.get('status_map') or {}).get(key)})
        if native_note:
            if it.text != x.raw_text or it.user_text or it.assistant_text:
                invalid += 1
                continue
            it = replace(it, allow_assistant_compress=False, date_clue_text='', date_clue_sources=(), metadata=dict(it.metadata, _note_body=True))
        elif it.date_clue_text and it.date_clue_text != x.extra.get('date_clue_text'):
            it = replace(it, date_clue_text='', date_clue_sources=())
        if it.atomic_group_id or it.anchor_ids or (not br._authorized(it, x, v)):
            invalid += 1
            continue
        student, student_rows = _student_entries(scores11, key)
        position, whole = _retained11(r, it, old_positions)
        out.append(dict(item=it, student=student, student_rows=student_rows, base_position=position, base_whole=whole, score=scores.get(key, 0.0), rank=slots.get(key, 0), raw_query_scores=arr.get(key, []), protected=key in mandatory, in_base=key in delivered, due=key in due))
    roots = {c['item'].span.root_id for c in out}
    refs = {i.item_id: i.span.root_id for i in _all(r.plan)}
    clues = []
    for txt, cites in r.plan.p2_date_clues:
        tags = tuple((refs.get(k, k) for k in cites))
        if tags and set(tags) <= roots:
            clues.append((txt, tags))
    return dict(candidates=out, clues=tuple(clues), invalid=invalid, n_raw=len(rank), latest=len(mandatory & roots), n_query=len(next(iter(arr.values()))), forbidden_base=any((i.span.root_id in deny or i.span.path in deny for i in _all(r.plan))), forbidden_mandatory=len(mandatory & forbidden), missing=len(mandatory - roots - forbidden))

def _trimmable(c):
    i = c['item']
    a = i.assistant_text
    return bool(a and i.allow_assistant_compress and (not c['protected']) and (not i.supersedes_ids) and (not i.metadata.get('status_tag')) and (p.GAP not in a) and (not p._SCOPE.search(a)) and (not p._SCOPE.search(i.user_text)) and (not re.search('(?m)^\\s*(?:~~~|[#|]|(?:\\d+[.)]|[-+*])\\s)|\\[code block omitted\\]|<[/a-zA-Z]+>|\\x60{3}', a)))

def _describe(r, v, pool):
    rows = []
    for j, c in enumerate(pool['candidates']):
        i = c['item']
        ss = [i.assistant_text[a:b].strip() for a, b in p._split(i.assistant_text)]
        role = 'note' if i.metadata.get('_note_body') else i.channel.value
        rows.append(dict(id=j, role=role, channel=i.channel.value, user=i.user_text, assistant=i.assistant_text, sentences=ss, s_cost=list(map(l4.count_tokens, ss)), session_id=i.session_id or '', session=i.session_id or '', turn=i.turn, date=i.timestamp or '', rank=c['rank'], score=c['score'], raw_query_scores=list(c['raw_query_scores']), base_position=c['base_position'], base_whole=c['base_whole'], student=dict(c['student']), student_rows=[dict(x) if x else None for x in c['student_rows']], in_base=c['in_base'], protected=c['protected'], can_trim=_trimmable(c), gap_cost=l4.count_tokens(p.GAP), tokens=l4.count_tokens(l4._format_item_block(i, {}) + '\n\n')))
        rows[-1]['compact_tokens'] = rows[-1]['tokens']
    base = l4.count_tokens('【相关记忆】\n' + (l4.ANTI_FABRICATION_CONTRACT if v.profile.include_contract else ''))
    return dict(query=v.query, card_tokens=r.final_tokens, overhead=base, overhead_tokens=base, blocks=rows, gap_cost=l4.count_tokens(p.GAP), n_query=pool['n_query'])

def describe(receipt, view, **kw):
    return _describe(receipt, view, _collect(receipt, view, kw))

def _select(c, keep):
    i = c['item']
    if keep is None:
        return i
    if not _trimmable(c):
        return i
    cut = p._cut(i.assistant_text, i.user_text, keep)
    if cut is None:
        return i
    out, gaps, parts, n = cut
    return replace(i, assistant_text=out, metadata=dict(i.metadata, _p9_length=len(out), _p9_omits=gaps, _p9_parts=parts, _p9_removed=n))

def _plan(r, items, pool):
    present = {i.span.root_id for i in items}
    clues = tuple(((text, cites) for text, cites in pool['clues'] if set(cites) <= present))
    return C.PackingPlan(p1_primary=tuple(items), p1_anchored=(), p2_verbatim=(), p2_date_clues=clues, p2_events=(), p2_broad=(), p3_neighbors=(), p3_recent=(), text_overrides={}, dropped_reasons={}, ledger=r.plan.ledger)

def _measure(plan, v):
    options = {k: getattr(plan, k) for k in p.BAGS}
    pairs = l4._detect_self_contradictions(plan.p1_primary, v.query)

    def trial(cpairs):
        text, _ = l4.render_draft(**options, p2_date_clues=plan.p2_date_clues, text_overrides={}, include_contract=v.profile.include_contract, contradiction_pairs=cpairs)
        return l4.count_tokens(text)
    bill = trial(pairs)
    if pairs and bill > min(v.profile.total_budget, 4500):
        bill = trial(())
    return bill

def _ledger(result, diag):
    ledger = result.plan.ledger
    p0 = l4.count_tokens(l4.ANTI_FABRICATION_CONTRACT) if result.text.endswith(l4.ANTI_FABRICATION_CONTRACT) else 0
    p2 = l4.count_tokens('【今日事项线索】\n' + '\n'.join((s for s, _ in result.plan.p2_date_clues))) if result.plan.p2_date_clues else 0
    updated = replace(ledger, p0_tokens=p0, p1_tokens=max(0, result.final_tokens - p0 - p2), p2_floor_requested=0, p2_tokens_used=p2, p2_floor_returned=0, p3_refill_tokens=0, final_tokens=result.final_tokens, dry_run_calls=diag['trials'], reclaimed_items=0, eviction_refill_recovered=0, compressed_items=diag['trimmed_blocks'], saved_by_compression=diag['assistant_removed_cost'], dedup_skipped=0)
    return replace(result, plan=replace(result.plan, ledger=updated))

def _fallback(r, v, d, cause):
    d.update(fallback=1)
    d[cause] = 1
    records = {x.record_id: x for x in v.records}
    for i in _all(r.plan):
        x = records.get(i.span.root_id)
        if d.get('forbidden_base') or not x or (not _valid(v, x)) or (i.span.path != x.path) or (i.span.source_version != x.source_version):
            reason = 'compact_base_provenance_rejected'
            plan = _plan(r, [], {'clues': ()})
            trace = replace(r.trace, commit_ok=False, commit_reject_reason=reason, delivered_spans=())
            result = replace(r, plan=plan, text='', final_tokens=0, trace=trace, commit_ok=False, commit_reject_reason=reason)
            d.update(auth_reject=1, after_tokens=0, selected_blocks=0)
            return (_ledger(result, d), d)
    result = br._render(v, r, r.plan) if v.live_auth_checker is not None else r
    d.update(after_tokens=result.final_tokens, auth_reject=int(bool(result.commit_reject_reason)), selected_blocks=len(result.trace.delivered_spans), target_overflow=max(0, result.final_tokens - d['target_tokens']))
    return (result, d)

def _apply(r, v, pool, decision):
    rows = pool['candidates']
    required = [j for j, c in enumerate(rows) if c['protected']]
    d = dict.fromkeys(('fallback', 'bad_decision', 'budget_reject', 'render_mismatch', 'auth_reject', 'protected_veto', 'trim_veto', 'target_overflow', 'selected_blocks', 'added_blocks', 'request_drop', 'request_trim', 'budget_skipped', 'no_eligible', 'trials', 'dropped_blocks', 'trimmed_blocks', 'dropped_sentences', 'gap_markers', 'assistant_emptied', 'assistant_removed_cost', 'dropped_assistant_blocks', 'dropped_user_blocks', 'after_tokens', 'order_empty'), 0)
    d.update(before_tokens=r.final_tokens, target_tokens=700, mandatory_blocks=len(required), invalid_filter=pool['invalid'], n_candidates=len(rows), n_raw=pool['n_raw'], missing_mandatory=pool['missing'])
    d.update(forbidden_base=int(pool.get('forbidden_base', False)), forbidden_mandatory=pool.get('forbidden_mandatory', 0), unsupported_mandatory=0, policy_required=0, required_served=0, required_skipped=0, tail_after_18=0, tail_after_48=0, student_ranked=0, student_kept=0, student_context=0, base_whole_kept=0, base_whole_eligible=sum((int(c['base_whole']) for c in rows)), cap_tokens=4500, cap_overflow=0)
    if pool['missing']:
        return _fallback(r, v, d, 'unsupported_mandatory')
    if not rows:
        return _fallback(r, v, d, 'no_eligible')
    hard = min(4500, v.profile.total_budget)
    try:
        pinned_items = list(decision.get('required', []))
        ceiling = min(int(decision.get('cap', hard)), hard)
        if ceiling < 1 or len(set(pinned_items)) != len(pinned_items):
            raise ValueError('policy caps')
        order = list(decision.get('order', decision.get('select', [])))
        keep = decision.get('keep', {})
        target = min(int(decision.get('target', 700)), ceiling)
        if target <= 0 or not isinstance(keep, dict) or len(set(order)) != len(order) or any((type(j) is not int or not 0 <= j < len(rows) for j in [*order, *keep, *pinned_items])):
            raise ValueError('bad request')
        if not order:
            d['order_empty'] = 1
            order = [0]
        policy = set(pinned_items) - set(required)
        d.update(target_tokens=target, cap_tokens=ceiling, policy_required=len(policy), request_trim=len(keep), request_drop=max(0, len(rows) - len(set(order + required + pinned_items))))
        d['protected_veto'] = sum((j in keep for j in set(required) | policy))
        selected = []
        cost = 0
        used = set()
        leaders = [j for j in order if j == 0 or j == order[0]]
        trial_order = list(dict.fromkeys(required + leaders + pinned_items + order))
        for j in trial_order:
            c = rows[j]
            pinned = c['protected'] or j in policy or j in leaders
            if cost >= target and (not pinned):
                d['budget_skipped'] += 1
                continue
            item = c['item'] if j in policy else _select(c, keep.get(j))
            if j in keep and item is c['item'] and (not c['protected']) and (j not in policy):
                d['trim_veto'] += 1
            draft = _plan(r, selected + [item], pool)
            bill = _measure(draft, v)
            d['trials'] += 1
            if bill > hard:
                if c['protected']:
                    return _fallback(r, v, d, 'budget_reject')
                d['budget_skipped'] += 1
                continue
            if bill > ceiling and (not c['protected']) and selected:
                d['budget_skipped'] += 1
                continue
            if bill > target and (not pinned) and selected:
                d['budget_skipped'] += 1
                continue
            selected.append(item)
            used.add(j)
            cost = bill
        d.update(required_served=len(used & policy), required_skipped=len(policy - used), cap_overflow=max(0, cost - ceiling))
        if not selected:
            return _fallback(r, v, d, 'budget_reject')
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError):
        return _fallback(r, v, d, 'bad_decision')
    draft = _plan(r, selected, pool)
    result = l4.commit_and_render(v, draft, l1_counts=r.trace.l1_channel_counts, l2_primary_ids=tuple((i.item_id for i in selected)), l2_dropped={}, elapsed_ms=r.trace.elapsed_ms)
    if result.commit_reject_reason:
        d.update(auth_reject=1, after_tokens=result.final_tokens, selected_blocks=len(result.trace.delivered_spans))
        return (_ledger(result, d), d)
    if not result.commit_ok or cost != result.final_tokens or cost > hard or (not result.text) or (v.profile.include_contract and (not result.text.endswith(l4.ANTI_FABRICATION_CONTRACT))) or (br.delivered_items(result) is None):
        return _fallback(r, v, d, 'render_mismatch')
    _check(result, v)
    originals = {c['item'].item_id: c['item'] for c in rows}
    old = {i.span.root_id: i for i in _all(r.plan)}
    seen = set()
    for i in selected:
        orig = originals[i.item_id]
        if orig.span != i.span or i.user_text != orig.user_text or orig.span.root_id in seen:
            raise ValueError('not a subset of distinct authorized roots')
        seen.add(orig.span.root_id)
        m = i.metadata
        if m.get('_p9_omits'):
            if any((i.assistant_text[a:b] != orig.assistant_text[x:y] for a, b, x, y in m['_p9_parts'])):
                raise ValueError('non-source excerpt')
            d['trimmed_blocks'] += 1
            d['dropped_sentences'] += m['_p9_removed']
            d['gap_markers'] += len(m['_p9_omits'])
            d['assistant_emptied'] += int(not m['_p9_parts'])
            d['assistant_removed_cost'] += l4.count_tokens(orig.assistant_text) - l4.count_tokens(i.assistant_text)
        elif i.assistant_text != orig.assistant_text:
            raise ValueError('non-source assistant')
    for j in used:
        c = rows[j]
        z = c['student']
        d['tail_after_18'] += int(c['rank'] > 18)
        d['tail_after_48'] += int(c['rank'] > 48)
        d['student_ranked'] += int(z['rank_logits'] is not None)
        d['student_kept'] += int(z['keep_prob'] is not None)
        d['student_context'] += int(z['context_logit'] is not None)
        d['base_whole_kept'] += int(c['base_whole'] and any((i.item_id == c['item'].item_id and (not i.metadata.get('_p9_omits')) for i in selected)))
    dropped = set(old) - seen
    d.update(after_tokens=cost, target_overflow=max(0, cost - target), selected_blocks=len(selected), added_blocks=len(seen - set(old)), dropped_blocks=len(dropped), dropped_user_blocks=sum((bool(old[k].user_text) for k in dropped)), dropped_assistant_blocks=sum((bool(old[k].assistant_text) for k in dropped)))
    trace = replace(result.trace, l0_admitted=r.trace.l0_admitted, l0_rejected=r.trace.l0_rejected)
    return (_ledger(replace(result, trace=trace), d), d)

def apply(receipt, view, decision, **kw):
    return _apply(receipt, view, _collect(receipt, view, kw), decision)
