"""Append on a single display budget. Draft layouts are not receipts."""
from __future__ import annotations
from dataclasses import dataclass,replace

import re,math,hashlib,json
from unicodedata import normalize
from collections import Counter
from . import packet11 as api, packet9 as p, policy11 as f, format11 as fmt, select6
from .packet9 import l4,ctx,br
from reme.twinwake.steno_v3 import l0_auth as l0

MODES=('augment14','wide14','direct14','native14')
CURVE=(4500,)

@dataclass(frozen=True)
class Layout:
    text:str
    plan:object
    spans:tuple

def _require(ok,reason):
    if not ok:raise ValueError(reason)

def _verify_sources(v,items,records,*,new=False):
    seen=set()
    for i in items:
        x=records.get(i.span.root_id)
        if (i.item_id in seen or not x or not api._valid(v,x) or i.span.path!=x.path or
            i.span.source_version!=x.source_version or (new and not br._authorized(i,x,v))):
            raise PermissionError('unauthorized or stale span')
        seen.add(i.item_id)

def _shown(layout):
    """Use the format11 visible-time writer before commit, not its
    post-commit wrapper. Refuse untrusted marker and scope boundaries."""
    text=layout.text
    spans=layout.spans
    originals=tuple((s.item_id,s.root_id,s.source_version,s.channel,s.char_start,s.char_end) for s in spans)
    plain=l4.count_tokens(text)

    if (any(t in text for t in ('同上时间','本轮同刻','@ 同日','[同日')) or
        fmt.prior._BOUNDARY.search(text) or
        re.search(r'\[\s*/\s*(?:time|user|assistant|date)\b|\[\s*(?:time|date)\s*:',normalize("NFKC",text),re.I)):
        return layout,plain,0
    items={i.item_id:i for i in p._all(layout.plan)}
    w=fmt._Writer(0)
    cursor=0;run=[];parsed=[]
    for j,s in enumerate(spans):
        row=fmt._row(layout,items,j,s)
        parsed.append(row)
        gap=text[cursor:s.char_start]
        if run and (not row or run[-1].scope!=row.scope or gap!='\n\n'):
            w.batch(run,originals,l4.count_tokens);run=[]
        if not run:w.add(gap)
        if row:run.append(row)
        else:
            pos=w.pos;w.add(text[s.char_start:s.char_end])
            w.spans.append((*originals[j][:4],pos,w.pos))
        cursor=s.char_end
    w.batch(run,originals,l4.count_tokens)
    w.add(text[cursor:])
    display=''.join(w.parts);bill=l4.count_tokens(display)
    if bill>=plain:return layout,plain,0
    witness=fmt.Card(display,tuple(w.spans),plain,bill,fmt.base._sha(text),0,0,0,plain,plain,0,
                    tuple(w.groups),sum(t.count for t in w.groups),tuple(w.refs),None,fmt.base._sha(display),w.paired)
    _require(fmt.restore(witness).encode()==text.encode(),'non-reversible visible time references')
    result=[]
    _require(len(w.spans)==len(spans),'dropped item')
    for j,(old,rec) in enumerate(zip(spans,w.spans)):
        _require(rec[:4]==originals[j][:4],'changed source')
        start,stop=rec[4:]
        row=parsed[j];block=display[start:stop];item=items[old.item_id]

        if row is None:
            _require(block==text[old.char_start:old.char_end],'nonstandard block changed')
        else:
            if row.pair>=0:
                body=item.user_text+'\n[assistant] '+item.assistant_text
            else:body=row.body
            _require(block.endswith(body),'role content changed')
        result.append(replace(old,char_start=start,char_end=stop))
    return Layout(display,layout.plan,tuple(result)),bill,len(w.groups)

def _inverse(r,d,add):
    """Excising each addition and its own separator must yield the original
    native card byte for byte, including all non-body prompt instructions."""
    known={i.item_id for i in (*r.plan.p1_primary,*r.plan.p3_neighbors)}
    extra={i.item_id:i for i in add}
    pos=cursor=offset=0;seen=False;parts=[]
    original=r.trace.delivered_spans
    for s in d.spans:
        key=s.item_id
        if key not in extra:
            if pos>=len(original):return False
            old=original[pos];pos+=1
            if old!=replace(s,char_start=s.char_start-offset,char_end=s.char_end-offset):return False
            if d.text[s.char_start:s.char_end]!=r.text[old.char_start:old.char_end]:return False
            if key in known:seen=True
            continue
        i=extra.pop(key)
        a,b=s.char_start,s.char_end
        if ((s.root_id,s.source_version,s.channel)!=(i.span.root_id,i.span.source_version,i.channel.value)
            or not s.user_verbatim_intact or d.text[a:b]!=l4._format_item_block(i,{})):return False
        if seen:
            if d.text[a-2:a]!='\n\n':return False
            a-=2
        else:
            if d.text[b:b+2]!='\n\n':return False
            b+=2
        if a<cursor:return False
        parts.append(d.text[cursor:a]);cursor=b;offset+=b-a
    parts.append(d.text[cursor:])
    return not extra and pos==len(original) and ''.join(parts)==r.text

def _retired_history14(i,key,x,scope):
    # Cancellation alters the event, not a speaker's right to retain the
    # historical quote. Require the independently request-bound L1 status
    # (a caller-edited status_map alone is not authority).
    history={'cancelled','canceled','dropped'}
    links=ctx.links()
    state=(links[2] or {}).get(key) if links and len(links)==3 else None
    official=str(state or '').strip().lower()
    eligible=scope['status'].get(key) in history and official==scope['status'].get(key)
    has_body=bool(x.user_text or x.assistant_text or (x.extra.get('_note_body') and x.raw_text))
    return (eligible and has_body
            and not i.date_clue_text and not i.metadata.get('_due_reserved')
            and not i.metadata.get('v4_due_active_today')
            and str(i.metadata.get('status_tag') or '') not in {'active','latest_update'})

def _bindings14(kw):
    native=set();prefixes={''}
    for i in kw.get('event_items') or ():
        if i.text.startswith('(') and '\n' in i.text:prefixes.add(i.text.split('\n',1)[0]+'\n')
    for bag in ('event_items','broad_items'):
        for i in kw.get(bag) or ():
            for t in prefixes if bag=='event_items' else ('',):
                native.add(_clue_key14(i.item_id,t+i.text))
    return sorted(native)

def _structured14(i,x,scope):
    strict='native14' in scope
    if strict:_require(_clue_key14(i.item_id,i.text) in scope['native14'],'unverified structured L1 text')
    body=(x.user_text or x.raw_text).strip()
    ts=x.timestamp[:10] if x.timestamp else f'Turn#{x.turn}'
    if i.channel.value=='broad':
        seg=i.metadata.get('segment')
        if not x.timestamp and x.turn is None:ts='历史记录'
        head=f'[{seg} | {ts}';tag=f' | Turn #{x.turn}' if x.turn is not None else ''
        legal=(head+'] ',head+tag+'] ')
        _require(i.text.startswith(legal) and i.item_id==f'broad:{seg}:{x.record_id}','invalid broad header')
        excerpt=i.text.split('] ',1)[1]
        _require(bool(excerpt) and (body==excerpt or (excerpt.endswith('…') and body.startswith(excerpt[:-1]))),
                 'invalid broad source')
    elif 'temporal_mode' in i.metadata:
        temporal=bool(i.metadata['temporal_mode'])
        label=i.metadata.get('event_type') or ''
        # Multi-query folding can carry temporal_mode from a different
        # contributing row; exact L1 receipts allow both native snippet sizes.
        tails=tuple(body[:cap]+('…' if len(body)>cap else '') for cap in (110,220))
        line=i.text
        if line.startswith('(') and ')\n' in line:line=line.split(')\n',1)[1]
        _require(line.startswith('['+ts+' | ') and any(line.endswith(' | '+label+'] '+tail) for tail in tails),
                 'invalid event chronology or excerpt')

    else:
        prefix=f'[{ts}] ' if x.timestamp else ''
        label=i.metadata.get('event_type')
        _require(i.text==prefix+f'({label}) '+(x.user_text or x.raw_text),'invalid event text')

def _clue_key14(root,text):
    return hashlib.sha256(json.dumps((root,text),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def _clue_hashes14(kw):
    values={_clue_key14(k,t) for k,t in (kw.get('due_reserved_clues') or {}).items() if t}
    for name in ('dialogue_items','verbatim_items','neighbor_items','recent_items'):
        values.update(_clue_key14(i.span.root_id,i.date_clue_text) for i in kw.get(name) or () if i.date_clue_text)
    return sorted(values)

def _check_display14(r,scope):
    from reme.twinwake.steno_v3 import rc1_postpack as native
    items={i.item_id:i for i in p._all(r.plan)}
    links={i.item_id:i.span.root_id for i in items.values()}
    active=set(links.values())
    visible={k for i in (*r.plan.p1_primary,*r.plan.p1_anchored,*r.plan.p2_verbatim) for k in (i.item_id,i.span.root_id)}
    ov=r.plan.text_overrides
    times=getattr(ov,'ts_overrides',{})
    if times:
        rules=native.build_package_l1_context(r.plan,r.trace.delivered_spans,'bijective',is_atomic_stream=False)
        for key,stamp in times.items():
            if key not in items:continue
            i=items[key]
            _require(stamp==i.timestamp or (stamp and stamp==native._shortened_ts(i,rules)),
                     'non-native timestamp override')
    for text,ids in r.plan.p2_date_clues:
        _require(bool(ids and text),'unbound date clue')
        if not set(ids)<=visible:continue
        for key in ids:
            root=links.get(key,key)
            valid=_clue_key14(root,text) in scope.get('clue_hashes',())
            if 'clue_hashes' not in scope:
                valid=any(i.span.root_id==root and i.date_clue_text==text for i in items.values())
            _require(root in active and valid,'date clue lacks authorized binding')

def _scope14(r,kw):
    live={s.root_id for s in r.trace.delivered_spans}
    statuses=kw.get('status_map') or {}
    due=set(kw.get('invalidated_due_ids') or ())
    due.update(getattr(kw.get('v4_idx'),'retracted_ids',None) or ())
    ix=kw.get('v4_idx')
    events={k for st in (getattr(ix,'states_by_ev',{}) or {}).values()
            if st.retracted_today and not st.active_today for k in st.all_ev_rids}
    return dict(v4=sorted(live&set(getattr(ix,'retracted_ids',None) or ())),
                v4_event=sorted(live&events),native14=_bindings14(kw),clue_hashes=_clue_hashes14(kw),status={k:str(statuses[k] or '').lower().strip() for k in live if k in statuses},
                due=sorted(live&due))

def _verify_baseline(r,v,scope):
    _require(not r.commit_reject_reason and not r.trace.commit_reject_reason,'rejected native source')
    _require(v.profile.include_contract and r.text.endswith(l4.ANTI_FABRICATION_CONTRACT),'native contract')
    _check_display14(r,scope)
    _require(br.delivered_items(r) is not None,'native display differs from plan')
    items=p._all(r.plan)
    counts=Counter(x.record_id for x in v.records)
    records={x.record_id:x for x in v.records}
    cited={key for _,keys in r.plan.p2_date_clues for key in keys}
    _verify_sources(v,items,records)
    for i in items:
        key=i.span.root_id;x=records[key]
        _require(counts[key]==1,'ambiguous native source')
        _require(i.span==api.l1._make_span(x) and
                 (i.turn,i.timestamp,i.known_at,i.session_id)==(x.turn,x.timestamp,x.known_at,x.session_id),
                 'native source coordinates changed')
        tag=str(i.metadata.get('status_tag') or '').strip().lower()
        marks={str(x.extra.get('status') or '').strip().lower(),scope['status'].get(key,''),tag}
        if marks&{'revoked','withdrawn','retracted','deleted','expired','removed'}:
            raise PermissionError('revoked native source')
        # V4 retracted_ids and invalidated_due_ids suppress *notifications*
        # (including moved and completed events), not L0 read permissions.
        retired=bool(key in scope['due'] or marks&{'cancelled','canceled','dropped','done','completed','superseded'})
        if tag in l4._STATUS_LABELS:
            _require(tag in (scope['status'].get(key),str(x.extra.get('status') or '').strip().lower()),'unbound status badge')
        if retired:
            if key in scope.get('v4',()) and key not in scope.get('v4_event',()):
                raise PermissionError('missing V4 causal event proof')
            if (i.metadata.get('_due_reserved') or key in cited or i.item_id in cited
                or i.date_clue_text and not (i.user_text or i.assistant_text)):
                raise PermissionError('inactive reminder resurfaced')
            if (marks&{'cancelled','canceled','dropped'} and tag not in {'cancelled','superseded'}
                and key not in scope['due'] and i.channel.value!='event' and not _retired_history14(i,key,x,scope)):
                raise PermissionError('unmarked cancelled item')
        body=r.plan.text_overrides.get(i.item_id)
        if body is not None:
            if (i.channel.value not in ('recent','dialogue') or not x.user_text
                or body!='用户：'+x.user_text):
                raise ValueError('non-native or forged role override')
        projected=(i.channel.value=='event' and 'temporal_mode' in i.metadata) or (i.channel.value=='broad' and not i.user_text)
        _require(i.user_text==('' if projected else x.user_text),'native user text differs from L0')
        kind=i.channel.value
        if kind in ('dialogue','neighbor','recent'):
            _require(i.assistant_text==x.assistant_text,'native assistant text differs from L0')
            if not x.user_text and not x.assistant_text:
                _require(i.text==x.raw_text,'native note text differs from L0')
        elif kind=='verbatim':
            if i.assistant_text:_require(i.assistant_text==x.assistant_text,'verbatim assistant drift')
            legit=(x.user_text or x.raw_text, '助手：'+x.assistant_text,
                   api.l1._format_dialogue_text(x,pair_enabled=v.profile.enable_dialogue_pairing))
            _require(i.text in legit,'verbatim text differs from L0')
        elif kind in ('event','broad'):
            _structured14(i,x,scope)
        else:raise ValueError('unknown original channel')
    pairs=l4._detect_self_contradictions(r.plan.p1_primary,v.query)
    native={k:getattr(r.plan,k) for k in p.BAGS}
    native.update(p2_date_clues=r.plan.p2_date_clues,text_overrides=r.plan.text_overrides,
                  include_contract=v.profile.include_contract)
    text,spans=l4.render_draft(**native,contradiction_pairs=pairs)
    if pairs and text!=r.text and l4.count_tokens(text)>min(v.profile.total_budget,4500):
        text,spans=l4.render_draft(**native,contradiction_pairs=())
    _require(text==r.text and spans==r.trace.delivered_spans,'native frame differs from admitted plan')

def _layout(r,v,items,pairs):
    if not items:return Layout(r.text,r.plan,r.trace.delivered_spans)
    if not select6._valid_ctx(r,items):return
    keys={i.item_id for i in items}
    plan=replace(r.plan,p1_primary=(*r.plan.p1_primary,*items),
                 dropped_reasons={k:reason for k,reason in r.plan.dropped_reasons.items() if k not in keys})
    if l4._detect_self_contradictions(plan.p1_primary,v.query)!=pairs:return
    options={k:getattr(plan,k) for k in p.BAGS}
    text,spans=l4.render_draft(**options,p2_date_clues=plan.p2_date_clues,
        text_overrides=plan.text_overrides,include_contract=v.profile.include_contract,
        contradiction_pairs=pairs if '[Potential Self-Contradiction Detected' in r.text else ())
    draft=Layout(text,plan,spans)
    if _inverse(r,draft,items):return draft

def fingerprints(receipt,per_block=False):
    sha=lambda s:hashlib.sha256(s.encode('utf8')).hexdigest()
    rows=[(s.char_start,s.char_end,sha(receipt.text[s.char_start:s.char_end])) for s in receipt.trace.delivered_spans]
    result=dict(text_sha256=sha(receipt.text),blocks_sha256=sha(json.dumps(rows,separators=(',',':'))),n_blocks=len(rows))
    if per_block:result['blocks']=rows
    return result

def _eligible(v,i,records):
    x=records.get(i.span.root_id)
    return (x is not None and api._valid(v,x) and br._authorized(i,x,v) and
        bool(i.user_text or i.assistant_text) and not i.is_daily_index and
        not (i.date_clue_text or i.supersedes_ids or i.atomic_group_id or i.anchor_ids or
             i.metadata.get('_note_body') or i.metadata.get('status_tag') or x.extra.get('_due_hit')))

def _prepare(r,v,pool,scope):
    p._check(r,v)
    _verify_baseline(r,v,scope)
    old=p._all(r.plan)
    records={x.record_id:x for x in v.records}

    _verify_sources(v,old,records)
    root_set={i.span.root_id for i in old}
    all_items=[c['item'] for c in pool['candidates']]
    packed=br._Packed(v,old,tuple(all_items))
    lex=f.lexical(v.query)
    topics=Counter(t for i in old for t in f.lexical(i.user_text+' '+i.assistant_text) if t in lex)
    rows=[]
    for j,c in enumerate(pool['candidates']):
        i=c['item']
        if i.span.root_id in root_set or not _eligible(v,i,records) or packed.blocked(i,r.plan):continue
        cols=f.columns(c)
        if not cols and not c['protected']:continue
        content=i.user_text+' '+i.assistant_text
        hit=lex&f.lexical(content)
        new=sum(1/(1+topics[t]) for t in sorted(hit))/max(1,len(lex))
        shared=len(hit)/max(1,len(lex))
        neigh=any(i.session_id and i.session_id==o.session_id and i.turn is not None and o.turn is not None
                  and abs(i.turn-o.turn)==1 for o in old)
        score=max((.45*k+.23*f.sigmoid(z)+.14*f.sigmoid(raw)+.18*f.sigmoid(ctxlog)
                   for _,z,k,raw,ctxlog,_ in cols),default=0.)
        body=l4._format_item_block(i,{})
        cost=l4.count_tokens(body+'\n\n')
        rows.append(dict(id=j,tokens=cost,rank=c['rank'] or 100000,signal=score,overlap=shared,
            protected=c['protected'],novel=new,neighbor=neigh,paired=bool(i.user_text and i.assistant_text),
            truncated=any(col[-1] for col in cols)))
    initial=_layout(r,v,[],())
    base=_shown(initial)
    return dict(offers=rows,card_tokens=r.final_tokens,shown_tokens=base[1]),(r,v,pool,records,base)

def decide(desc,mode='augment14',budget=4500):
    if mode not in MODES or budget!=4500:raise ValueError('unsupported bill')

    def key(x):
        h=18/(17+x['rank']);k=x['signal'];extra=.13*x['novel']+.10*x['overlap']+.04*x['neighbor']
        if mode=='wide14':
            quality=.09+.48*h+.43*k+extra
            quality/=max(26,x['tokens'])**.56
        else:
            quality=(.54*h+.46*k+extra)/max(50,x['tokens'])**.19
        return not x['protected'],-quality,x['rank'],x['id']
    offers=[x for x in desc['offers'] if (mode=='wide14' or x['protected'] or
           x['rank']<=32 or x['signal']>=.15 or x['overlap']>=.18 or (x['rank']<=64 and x['neighbor']))]
    if mode=='direct14':
        offers=[x for x in offers if (x['protected'] or x['rank']<=12 or x['signal']>=.50 or
            (x['rank']<=28 and (x['overlap']>=.19 or x['neighbor'] or x['signal']>=.20)) or
            (x['novel']>=.22 and x['signal']>=.18))]
    return dict(order=[x['id'] for x in sorted(offers,key=key)],mode=mode)

def curve(desc,budgets=CURVE,modes=MODES):
    return {b:{mode:decide(desc,mode,b) for mode in modes} for b in budgets}

def _run(desc,state,decision):
    r,v,pool,records,base=state
    use_format=decision['mode']!='native14'
    cap=min(4500,v.profile.total_budget)
    available={x['id']:x for x in desc['offers']}
    order=decision['order']
    _require(set(order)<=set(available) and len(set(order))==len(order),'unoffered item')
    candidates={j:pool['candidates'][j]['item'] for j in order}
    before=_layout(r,v,[],())
    result=base if use_format else (before,r.final_tokens,0)
    start_bill=result[1]
    old=p._all(r.plan)
    pairs=l4._detect_self_contradictions(r.plan.p1_primary,v.query)
    chosen=[];chosen_ids=set();bad=set();trials=0;clipped=0
    # Pack in batches with an approximate shortlist; accept solely on the
    # measured visible byte string and a bytewise inverse of old evidence.
    while cap-result[1]>=12 and trials<10 and r.plan.p1_primary:

        room=cap-result[1]
        batch=[]
        packed=br._Packed(v,(*old,*chosen),tuple(candidates.values()))
        for j in order:
            if j in chosen_ids or j in bad:continue
            x=available[j];i=candidates[j]
            discount=(21 if x['paired'] else 7) if use_format else 0
            guess=max(13,x['tokens']-discount)
            if guess>room+(10 if use_format else 1):continue
            if packed.blocked(i,r.plan):continue
            if not select6._valid_ctx(r,chosen+[candidates[t] for t in batch]+[i]):continue
            batch.append(j);packed.add(i);room-=guess
            if room<12:break
        if not batch:break
        while batch and trials<10:
            trials+=1
            proposal=chosen+[candidates[j] for j in batch]
            draft=_layout(r,v,proposal,pairs)
            if draft is not None:
                surface=_shown(draft) if use_format else (draft,l4.count_tokens(draft.text),0)
                if surface[1]<=cap:
                    chosen=proposal;chosen_ids.update(batch);result=surface;break
            clipped+=1
            if len(batch)==1:bad.add(batch[0])
            if draft is None:batch=batch[:len(batch)//2]
            else:batch=batch[:-1]
    layout,bill,groups=result
    _require(0<bill==l4.count_tokens(layout.text)<=cap,'invalid display bill')
    _require(layout.text.endswith(l4.ANTI_FABRICATION_CONTRACT),'contract lost')
    _verify_sources(v,chosen,records,new=True)
    all_now=p._all(layout.plan)
    _verify_sources(v,all_now,records)
    _require(len(layout.spans)==len(r.trace.delivered_spans)+len(chosen)==len(all_now),'not monotone')
    # Native live recheck happens once, right at the only new commit. No
    # speculative render above can send a card to the answer path.
    allowed,denied=l0.verify_commit_authorization(v,all_now)
    if not allowed or denied:raise PermissionError('live authorization changed')

    ledger=replace(layout.plan.ledger,final_tokens=bill,dry_run_calls=r.plan.ledger.dry_run_calls+trials,
                   p3_refill_tokens=r.plan.ledger.p3_refill_tokens+max(0,bill-start_bill))
    plan=replace(layout.plan,ledger=ledger)
    trace=replace(r.trace,delivered_spans=layout.spans,l3_dropped=plan.dropped_reasons)
    delivered=replace(r,text=layout.text,final_tokens=bill,plan=plan,trace=trace)
    p._check(delivered,v)
    diag=dict(display14=int(use_format),single_bill=1,reversible=1,sources_verified=1,original_preserved=1,
              added_blocks=len(chosen),original_blocks=len(r.trace.delivered_spans),after_tokens=bill,
              before_tokens=r.final_tokens,baseline_visible=start_bill,selected_blocks=len(layout.spans),
              net_added_tokens=bill-start_bill,groups=groups,trial_rejects=clipped,trials=trials,
              fallback=0,auth_reject=0,dropped_blocks=0,trimmed_blocks=0)
    return delivered,diag

def prepare(receipt,view,**kw):
    return prepare_pool(receipt,view,api._collect(receipt,view,kw),**kw)

def prepare_pool(receipt,view,pool,**kw):
    desc,state=_prepare(receipt,view,pool,_scope14(receipt,kw))
    return desc,lambda choice:_run(desc,state,choice)

