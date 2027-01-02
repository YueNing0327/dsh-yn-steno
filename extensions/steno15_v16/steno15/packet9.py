from __future__ import annotations
from dataclasses import fields, is_dataclass, replace
from datetime import datetime
import hashlib, json, re
from reme.twinwake.steno_v3 import contracts as C, p1_context as ctx, p1_display as p1, l4_renderer as l4, balanced_refill as br
BAGS = ('p1_primary', 'p1_anchored', 'p2_verbatim', 'p2_events', 'p2_broad', 'p3_neighbors', 'p3_recent')

def _all(p):
    return [i for bag in BAGS for i in getattr(p, bag)]

def _check(r, v):
    table = {i.item_id: i for i in _all(r.plan)}
    if not r.commit_ok or not r.trace.commit_ok or r.trace.request_id != v.request_id or (not r.final_tokens == l4.count_tokens(r.text) <= min(4500, v.profile.total_budget)) or (len(table) != len(r.trace.delivered_spans)) or (len(_all(r.plan)) != len(table)):
        raise ValueError('invalid commit or budget')
    end = 0
    for s in r.trace.delivered_spans:
        i = table.pop(s.item_id)
        if not end <= s.char_start < s.char_end <= len(r.text) or i.span.root_id != s.root_id or i.channel.value != s.channel or (i.span.source_version != s.source_version) or (s.root_id in v.revoked_ids) or (not s.user_verbatim_intact):
            raise ValueError('invalid provenance')
        end = s.char_end

def _blocked(r, v, kw):
    p = r.plan
    invalid = set(kw.get('invalidated_due_ids') or ())
    invalid.update(getattr(kw.get('v4_idx'), 'retracted_ids', None) or ())
    invalid.update(kw.get('due_reserved_clues') or ())
    for x in v.records:
        if x.supersedes_ids or x.extra.get('five4_op') in {'cancel', 'retract', 'drop', 'replace', 'edit', 'update'}:
            invalid.add(x.record_id)
            invalid.update(x.supersedes_ids)
            for k in ('five4_target', 'target_record_id', 'related_target_id', 'related_target_path'):
                if x.extra.get(k):
                    invalid.add(str(x.extra[k]).strip())
    for k, heads in (kw.get('head_map') or {}).items():
        if heads and set(heads) != {k}:
            invalid.update([k, *heads])
    for _, ids in p.p2_date_clues:
        invalid.update(ids)
    for a, b in l4._detect_self_contradictions(p.p1_primary, v.query):
        invalid.update([a.item_id, b.item_id])
    invalid.update((i.item_id for i in p.p1_anchored))
    for s in r.trace.delivered_spans:
        if getattr(s, 'dates', ()) or getattr(s, 'badge_length', 0):
            invalid.add(s.item_id)
    for i in _all(p):
        if i.channel.value not in ('dialogue', 'neighbor', 'recent') or i.atomic_group_id or i.supersedes_ids or i.anchor_ids or i.date_clue_text or i.date_clue_sources or any((i.metadata.get(k) for k in ('_note_body', '_due_reserved'))) or any((str(st or '').lower().strip() not in ('', 'active', 'current', 'live', 'normal') for st in (i.metadata.get('status_tag'), (kw.get('status_map') or {}).get(i.span.root_id)))):
            invalid.update([i.item_id, *i.anchor_ids, *i.supersedes_ids, *i.date_clue_sources])
    return sorted((i.item_id for i in _all(p) if invalid.intersection((i.item_id, i.span.root_id, i.span.path))))
DIALOGUE = ('dialogue', 'neighbor', 'recent')
GAP = '[...]'
_EDGES = re.compile('(?:[。！？!?]+|\\.(?=\\s|$))["”’』」）)\\]]*(?=\\s|$|[\\u3400-\\u9fff])|(?:\\r?\\n){2,}')
_ABBR = re.compile('\\b(?:[A-Za-z]|mr|ms|mrs|dr|prof|etc|e\\.g|i\\.e|vs|st|no|fig|vol|inc|jr|sr|[0-9]{1,3})\\.$', re.I)
_SCOPE = re.compile('(?i)\\b(?:withdraw|retract\\w*|forget (?:that|what|my|the)|supersed\\w*|correction|no longer|cancelled|canceled|disregard|replace (?:it|the|my))\\b|撤回|撤销|取消|作废|更正|纠正|改成|改为|不再|不要记|忘掉|别记|过期|已删除')
_CLAUSE = re.compile("(?i)\\b(?:never|not|no|but|except|unless|instead|although|however|if|otherwise|only|neither|without|provided|despite|until|prior|before|after|previously|whereas|rather|must|cannot)\\b|n['’]t\\b|[否没未勿]|不要|不能|但是|然而|仅当|除非|只有|如果|否则|不过|之前|之后|必须|而非|警告|注意|条件|例外|禁止")
_LINK = re.compile('(?i)^\\s*(?:\\b(?:it|this|that|these|those|they|he|she|then|so|such|also|therefore|and|or|yes|no|because|for example)\\b|[它他她这那且]|因此|所以|随后|然后|例如|还有|此外)')

def _split(a):
    bounds = []
    b = 0
    for m in _EDGES.finditer(a):
        chunk = a[b:m.end()]
        if _ABBR.search(chunk.rstrip()) or chunk.endswith('..'):
            continue
        if any((chunk.count(x) != chunk.count(y) for x, y in (('(', ')'), ('[', ']'), ('“', '”'), ('（', '）'), ('「', '」')))) or chunk.count('"') % 2:
            continue
        if chunk.strip():
            bounds.append((b, m.end()))
            b = m.end()
    if a[b:].strip():
        bounds.append((b, len(a)))
    elif bounds:
        bounds[-1] = (bounds[-1][0], len(a))
    return bounds

def _shown(i, block, ov):
    u = i.user_text or ''
    if i.channel.value not in DIALOGUE:
        return ('', '', False)
    if u and u not in block:
        return ('', '', False)
    if i.item_id in ov:
        prefix = ('用户：' + u + '\n' if u else '') + '助手：'
        body = ov[i.item_id]
        if block.endswith(body) and body.startswith(prefix):
            a = body[len(prefix):]
            return (u, a, bool(a and a == i.assistant_text and (GAP not in a)))
        return (u, '', False)
    a = i.assistant_text or ''
    if not block.endswith(a):
        return (u, '', False)
    return (u, a, bool(a and GAP not in a))

def _guards(r, blocked):
    from reme.twinwake.steno_v3.rc1_postpack import build_package_l1_context
    blocked = set(blocked)
    if getattr(r.plan.text_overrides, 'ts_overrides', None):
        context = build_package_l1_context(r.plan, r.trace.delivered_spans, 'bijective', is_atomic_stream=False)
        if context.l1b_anchor_item_id:
            blocked.add(context.l1b_anchor_item_id)
    ordered = [i for i in _all(r.plan) if i.channel.value in DIALOGUE]
    if ordered:
        blocked.add(max(ordered, key=lambda i: (i.turn or -1, i.timestamp or '', i.item_id)).item_id)
    for i in ordered:
        if i.is_daily_index or _SCOPE.search(i.user_text or ''):
            blocked.add(i.item_id)
            blocked.update((j.item_id for j in ordered if i.session_id == j.session_id and i.turn is not None and (j.turn is not None) and (abs(j.turn - i.turn) <= 1)))
    return blocked

def _rows(r, v, kw):
    if '_p9' in kw:
        blocked = kw['_p9']['blocked']
        ranks = kw['_p9']['rank']
    else:
        blocked = _blocked(r, v, kw)
        scores = kw.get('external_rank_scores') or {}
        ranks = {k: j for j, k in enumerate(sorted(scores, key=lambda k: -float(scores[k])), 1)}
    blocked = _guards(r, blocked)
    table = {i.item_id: i for i in _all(r.plan)}
    for j, s in enumerate(r.trace.delivered_spans):
        i = table[s.item_id]
        block = r.text[s.char_start:s.char_end]
        u, a, ok = _shown(i, block, r.plan.text_overrides)
        protect = i.item_id in blocked or not (u or a) or bool(_SCOPE.search(a))
        safe = ok and i.allow_assistant_compress and (not protect) and (not re.search('(?m)^\\s*(?:~~~|[#|]|(?:\\d+[.)]|[-+*])\\s)|\\[code block omitted\\]|<[/a-zA-Z]+>|\\x60{3}', a))
        yield (j, s, i, block, u, a, protect, bool(safe), ranks.get(i.span.root_id, 0))

def describe(receipt, view, **kw):
    _check(receipt, view)
    blocks = []
    for j, s, i, block, u, a, protect, safe, rank in _rows(receipt, view, kw):
        ss = [a[l:h].strip() for l, h in _split(a)]
        blocks.append(dict(id=j, role=i.channel.value, user=u, assistant=a, sentences=ss, rank=rank, tokens=l4.count_tokens(block), s_cost=list(map(l4.count_tokens, ss)), gap_cost=l4.count_tokens(GAP), protected=protect, can_trim=safe, date=i.timestamp or ''))
    return dict(query=view.query, card_tokens=receipt.final_tokens, gap_cost=l4.count_tokens(GAP), blocks=blocks)

def _cut(a, u, keep):
    spans = _split(a)
    if any((type(k) is not int or k < 0 or k >= len(spans) for k in keep)):
        raise ValueError('bad sentence index')
    req = set(keep)
    if not req and (not u or _CLAUSE.search(a)):
        return None
    ss = [a[b:e].strip() for b, e in spans]
    if req:
        for n, t in enumerate(ss):
            if _CLAUSE.search(t):
                req.update(range(max(0, n - 1), min(len(ss), n + 2)))
        for n in reversed(range(1, len(ss))):
            if n in req and _LINK.search(ss[n]):
                req.add(n - 1)
    if len(req) >= len(ss):
        return None
    out = ''
    gaps = []
    pieces = []
    j = 0
    while j < len(ss):
        k = j + 1
        while k < len(ss) and (k in req) == (j in req):
            k += 1
        b, e = (spans[j][0], spans[k - 1][1])
        if j in req:
            pieces.append((len(out), len(out) + e - b, b, e))
            out += a[b:e]
        else:
            token = (' ' if out and (not out[-1].isspace()) else '') + GAP
            if e < len(a) and (not a[e].isspace()):
                token += ' '
            gaps.append((len(out), len(out) + len(token)))
            out += token
        j = k
    if l4.count_tokens(out) >= l4.count_tokens(a):
        return None
    if any((out[x:y] != a[b:e] for x, y, b, e in pieces)):
        raise ValueError('nonverbatim')
    return (out, tuple(gaps), tuple(pieces), len(ss) - len(req))

def _non_dialogue(r):
    """Remove only native memory sections. All remaining prompt bytes must agree."""
    cuts = []
    for title, items in (('【相关记忆】\n', (*r.plan.p1_primary, *r.plan.p3_neighbors)), ('【最近对话】\n', r.plan.p3_recent)):
        keys = {i.item_id for i in items}
        if not keys:
            continue
        spans = [s for s in r.trace.delivered_spans if s.item_id in keys]
        if len(spans) != len(keys):
            return None
        start, stop = (spans[0].char_start - len(title), spans[-1].char_end)
        if start < 0 or r.text[start:spans[0].char_start] != title:
            return None
        if any((r.text[a.char_end:b.char_start] != '\n\n' for a, b in zip(spans, spans[1:]))):
            return None
        cuts.append((start, stop))
    text = r.text
    for start, stop in sorted(cuts, reverse=True):
        if text[stop:stop + 2] == '\n\n':
            stop += 2
        elif start >= 2 and text[start - 2:start] == '\n\n':
            start -= 2
        elif start or stop != len(text):
            return None
        text = text[:start] + text[stop:]
    return text

def _overrides(orig, folded, removed):
    out = {k: v for k, v in folded.items() if k not in removed}
    if not isinstance(orig, l4.DisplayOverrides):
        return out
    return l4.DisplayOverrides(out, frozenset(orig.compact_ids) - removed, {k: v for k, v in orig.ts_overrides.items() if k not in removed})

def _draft(r, v, decision, kw, d):
    if not isinstance(decision, dict) or set(decision) - {'drop', 'keep'}:
        raise ValueError('unknown operation')
    keep = decision.get('keep', {})
    drop = set(decision.get('drop', ()))
    if not isinstance(keep, dict) or drop.intersection(keep):
        raise ValueError('incompatible operations')
    if any((type(x) is not int or x < 0 or x >= len(r.trace.delivered_spans) for x in drop.union(keep))):
        raise ValueError('bad block id')
    d.update(request_drop=len(drop), request_trim=len(keep))
    p = r.plan
    ov = p.text_overrides
    folded = dict(ov)
    removed = set()
    edits = {}
    expect = []
    for j, s, i, block, u, a, protect, safe, rank in _rows(r, v, kw):
        key = i.item_id
        if protect and (j in drop or j in keep):
            d['protected_veto'] += 1
        elif j in drop:
            removed.add(key)
            d['dropped_assistant_blocks'] += int(bool(a))
            d['dropped_user_blocks'] += int(bool(u))
            continue
        elif j in keep:
            cut = _cut(a, u, keep[j]) if safe else None
            if cut is None:
                d['trim_veto'] += 1
            else:
                out, gaps, parts, n = cut
                if not block.endswith(a):
                    raise ValueError('source mismatch')
                block = block[:-len(a)] + out
                meta = dict(i.metadata, _p9_length=len(out), _p9_omits=gaps, _p9_parts=parts, _p9_removed=n)
                edit = replace(i, metadata=meta)
                if key in ov:
                    folded[key] = ov[key][:-len(a)] + out
                else:
                    edit = replace(edit, assistant_text=out)
                edits[key] = edit
                d['dropped_sentences'] += n
                d['gap_markers'] += len(gaps)
                d['assistant_emptied'] += int(not parts)
                d['assistant_removed_cost'] += l4.count_tokens(a) - l4.count_tokens(out)
        expect.append((s, block))
    d.update(dropped_blocks=len(removed), trimmed_blocks=len(edits))
    if not expect:
        raise ValueError('empty card')
    sections = {key: tuple((edits.get(i.item_id, i) for i in getattr(p, key) if i.item_id not in removed)) for key in BAGS}
    draft = replace(p, **sections, text_overrides=_overrides(ov, folded, removed), dropped_reasons={**p.dropped_reasons, **dict.fromkeys(removed, 'p9_pruned')})
    return (draft, expect)
_ACTUAL = ('dropped_assistant_blocks', 'dropped_user_blocks', 'dropped_blocks', 'trimmed_blocks', 'dropped_sentences', 'gap_markers', 'assistant_emptied', 'assistant_removed_cost')

def _restore(r, v, d):
    result = br._render(v, r, r.plan) if v.live_auth_checker is not None else r
    for k in _ACTUAL:
        d[k] = 0
    d.update(after_tokens=result.final_tokens, auth_reject=int(bool(result.commit_reject_reason)))
    return (result, d)

def apply(receipt, view, decision, **kw):
    r, v = (receipt, view)
    _check(r, v)
    d = dict.fromkeys(_ACTUAL, 0)
    d.update(before_tokens=r.final_tokens, after_tokens=r.final_tokens, request_drop=0, request_trim=0, auth_reject=0, protected_veto=0, trim_veto=0, fallback=0, bad_decision=0, render_mismatch=0, budget_reject=0)
    try:
        draft, expected = _draft(r, v, decision, kw, d)
    except (ValueError, KeyError, TypeError, IndexError):
        d.update(bad_decision=1, fallback=1)
        return _restore(r, v, d)
    if not (d['dropped_blocks'] or d['trimmed_blocks']):
        return _restore(r, v, d)
    result = br._render(v, r, draft)
    if br._denied_ids(result) or (result.commit_reject_reason or '').startswith('revoked'):
        d.update(auth_reject=1, after_tokens=result.final_tokens)
        return (result, d)
    if not result.commit_ok or result.final_tokens >= r.final_tokens:
        d.update(budget_reject=1, fallback=1)
        return _restore(r, v, d)
    _check(result, v)
    spans = result.trace.delivered_spans
    exact = len(spans) == len(expected) and all((now == replace(old, char_start=now.char_start, char_end=now.char_end) and result.text[now.char_start:now.char_end] == text for (old, text), now in zip(expected, spans)))
    frame = _non_dialogue(r)
    if not exact or result.commit_reject_reason or frame is None or (frame != _non_dialogue(result)) or (r.text.endswith(l4.ANTI_FABRICATION_CONTRACT) and (not result.text.endswith(l4.ANTI_FABRICATION_CONTRACT))):
        d.update(render_mismatch=1, fallback=1)
        return _restore(r, v, d)
    ledger = r.plan.ledger
    ledger = replace(ledger, final_tokens=result.final_tokens, dry_run_calls=ledger.dry_run_calls + 1, saved_by_compression=ledger.saved_by_compression + d['assistant_removed_cost'], compressed_items=sum((i.item_id in draft.text_overrides or bool(i.metadata.get('_p9_omits')) for i in _all(draft))))
    d['after_tokens'] = result.final_tokens
    trace = replace(result.trace, l0_admitted=r.trace.l0_admitted, l0_rejected=r.trace.l0_rejected)
    return (replace(result, trace=trace, plan=replace(result.plan, ledger=ledger)), d)
