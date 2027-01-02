"""Subtractive single-card execution over the fully materialized s14_graph+rank14 choice.
Layout planning does not commit. Each invocation only commits the final displayed card.
"""
from __future__ import annotations
from dataclasses import replace
import math,re
from . import augmenter14 as a, graph14 as graph
from .augmenter14 import api,ctx,p,fmt,l4,l0,br,select6,fingerprints
from reme.twinwake.steno_v3 import rc1_postpack as rc1
_KEYS={k+'_'+s for k in ('main','memory','lora') for s in api._STUDENT_KEYS}|{'raw'}

def _view(record):
    if record is None:return None
    if set(record)-_KEYS:raise ValueError('unexpected downstream score input')
    out={}
    for k,z in record.items():
        if hasattr(z,'item'):z=z.item()
        if z is not None:
            if k.endswith('_cut'):
                if type(z) is not bool:raise ValueError('invalid truncation flag')
            elif type(z) not in (int,float) or not math.isfinite(z):
                raise ValueError('non-finite score')
            elif k.endswith('keep_prob') and not 0<=z<=1:raise ValueError('invalid keep probability')
        out[k]=z
    return out
def _before(desc,state):
    """Exact frozen rank14 batch selection, stopping before commit."""
    decision=graph.decide(desc,mode='rank14')

    r,v,pool,records,base=state
    use_format=decision['mode']!='native14'
    cap=min(4500,v.profile.total_budget)
    available={x['id']:x for x in desc['offers']}
    order=decision['order']
    a._require(set(order)<=set(available) and len(set(order))==len(order),'unoffered item')
    candidates={j:pool['candidates'][j]['item'] for j in order}
    before=a._layout(r,v,[],())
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
            draft=a._layout(r,v,proposal,pairs)
            if draft is not None:
                surface=a._shown(draft) if use_format else (draft,l4.count_tokens(draft.text),0)
                if surface[1]<=cap:
                    chosen=proposal;chosen_ids.update(batch);result=surface;break
            clipped+=1
            if len(batch)==1:bad.add(batch[0])
            if draft is None:batch=batch[:len(batch)//2]
            else:batch=batch[:-1]

    return chosen,chosen_ids,bad,trials,clipped,result,order

def _protected(native,pool,scope,pairs):
    plan=native.plan;items=p._all(plan)
    locked={c['item'].span.root_id for c in pool['candidates'] if c['protected']}
    locked.update(scope['due'])
    for _,refs in plan.p2_date_clues:locked.update(refs)
    for x,y in pairs:locked.update((x.item_id,y.item_id))
    for s in native.spans:
        if getattr(s,'dates',()) or getattr(s,'badge_length',0):locked.add(s.item_id)
    for i in items:
        if (i.atomic_group_id or i.supersedes_ids or i.anchor_ids or i.date_clue_sources or
            i.metadata.get('status_tag') or i.metadata.get('_due_reserved') or
            i.metadata.get('temporal_mode') or i.span.root_id in scope['status'] and
            scope['status'][i.span.root_id] not in ('','active','normal','current','live')):
            locked.update((i.item_id,i.span.root_id,*i.supersedes_ids,*i.anchor_ids,*i.date_clue_sources))
    if getattr(plan.text_overrides,'ts_overrides',None):
        context=rc1.build_package_l1_context(plan,native.spans,'bijective',is_atomic_stream=False)
        if context.l1b_anchor_item_id:locked.add(context.l1b_anchor_item_id)
    links=ctx.links()
    if links:
        for k,targets in (links[0] or {}).items():
            if targets:locked.update((k,*targets))
        for k,heads in (links[1] or {}).items():
            if heads and set(heads)!={k}:locked.update((k,*heads))
    return locked

def _body(i,block,overrides):
    u=i.user_text or '';ans=i.assistant_text or '';kind=i.channel.value
    if kind in ('event','broad'):
        found=re.match(r'^(?:\([^\n]*\)\n)?\[[^\n\]]*\] ',block)
        return '','',block[found.end():].removesuffix('…') if found else block
    if kind in p.DIALOGUE:
        if i.item_id in overrides:
            if overrides[i.item_id]=='用户：'+u:return u,'',''
            return '','',''

        if u or ans:return u,ans,''
    elif kind=='verbatim':
        if u or ans:return u,ans,''
    return '','',i.text or ''

def _describe(v,pool,native,shown,extra,scope,pairs,views15):
    layout,bill,_=shown
    locked=_protected(native,pool,scope,pairs)
    pos={x.item_id:x for x in p._all(native.plan)}
    view_by_root={c['item'].span.root_id:c for c in pool['candidates']}
    if views15 is None:views15=[]
    if views15 and len(views15)!=pool['n_query']:raise ValueError('query grouping drift')
    rows=[]
    for j,(src,sp) in enumerate(zip(native.spans,layout.spans,strict=True)):
        item=pos[src.item_id]
        rid=src.root_id;c=view_by_root.get(rid) or {}
        raw=native.text[src.char_start:src.char_end]
        user,assistant,other=_body(item,raw,native.plan.text_overrides)
        kind=item.channel.value;role='note' if item.metadata.get('_note_body') else kind
        displayed=layout.text[sp.char_start:sp.char_end]
        views=[_view(query.get(rid)) for query in views15]
        signals=next((z for z in views if z is not None),{})
        raw_scores=[z.get('raw') if z else None for z in views] if views else list(c.get('raw_query_scores',()))
        students=list(c.get('student_rows',()))
        if not students and views:
            students=[{k:z.get('main_'+k) for k in api._STUDENT_KEYS} if z else None for z in views]
        main=c.get('student') or next((z for z in students if z),api._EMPTY_STUDENT)
        user_cost=l4.count_tokens(user)
        assistant_cost=l4.count_tokens(assistant)
        protected=rid in locked or item.item_id in locked
        whole=bool((user or assistant) and kind in p.DIALOGUE and item.item_id not in native.plan.text_overrides)
        rows.append(dict(id=j,role=role,channel=kind,user=user,assistant=assistant,other=other,

            date=item.timestamp or '',session=item.session_id or '',session_id=item.session_id or '',turn=item.turn,
            rank=c.get('rank',0),score=c.get('score',0.),student=dict(main),
            student_rows=[dict(x) if x else None for x in students],views=signals,views15=views,
            raw_query_scores=raw_scores,protected=protected,added=item.item_id in extra,
            in_base=item.item_id not in extra,base_whole=whole,tokens=l4.count_tokens(displayed),
            user_tokens=user_cost,assistant_tokens=assistant_cost,other_tokens=l4.count_tokens(other)))
    if rows:
        head=min((b for b in rows if b['user']),key=lambda b:(b['rank'] or 10**7,b['id']),default=None)
        if head is None:head=min(rows,key=lambda b:b['rank'] or 10**7)
        head['protected']=True
    return dict(query=v.query,blocks=rows,card_tokens=bill,overhead_tokens=max(0,bill-sum(x['tokens'] for x in rows)),
                n_query=pool['n_query'])

def _trim(native,drop,v,pairs):
    ids={native.spans[j].item_id for j in drop}
    old=native.plan
    targets={k:tuple(i for i in getattr(old,k) if i.item_id not in ids) for k in p.BAGS}
    plan=replace(old,**targets,text_overrides=p._overrides(old.text_overrides,old.text_overrides,ids),
                 dropped_reasons={**old.dropped_reasons,**dict.fromkeys(ids,'subtractive_student15')})
    if l4._detect_self_contradictions(plan.p1_primary,v.query)!=pairs:return
    text,spans=l4.render_draft(**targets,p2_date_clues=old.p2_date_clues,text_overrides=plan.text_overrides,
         include_contract=v.profile.include_contract,
         contradiction_pairs=pairs if '[Potential Self-Contradiction Detected' in native.text else ())
    survivors=[s for s in native.spans if s.item_id not in ids]
    if not survivors or len(survivors)!=len(spans):return

    for sp,prior in zip(spans,survivors):
        if (replace(prior,char_start=sp.char_start,char_end=sp.char_end)!=sp or
            native.text[prior.char_start:prior.char_end]!=text[sp.char_start:sp.char_end]):return
    if not text.endswith(l4.ANTI_FABRICATION_CONTRACT):return
    return a.Layout(text,plan,spans)

def _prepare(r,v,pool,scope,views15,display15):
    desc,state=a._prepare(r,v,pool,scope)
    graph_desc=graph._enrich(desc,r,pool,v.query)
    extra,_,_,trials,_,shown,_=_before(graph_desc,state)
    pairs=l4._detect_self_contradictions(r.plan.p1_primary,v.query)
    native=a._layout(r,v,extra,pairs)
    a._require(native is not None,'nonreproducible rank14')
    records=state[3]
    a._verify_sources(v,extra,records,new=True)
    expected={i.item_id for i in extra}
    output=_describe(v,pool,native,shown,expected,scope,pairs,views15)
    n=len(output['blocks'])
    locked={b['id'] for b in output['blocks'] if b['protected']}
    info=[(b['added'],b['tokens'],b['user_tokens'],b['assistant_tokens'],b['other_tokens']) for b in output['blocks']]
    cache={}
    alt=display15(native,normal=shown) if display15 is not None else shown
    def run(decision):
        if not isinstance(decision,dict) or 'drop' not in decision or any(
                k in decision for k in ('keep','order','select','append','refill')):
            raise ValueError('remove whole blocks only')
        requested=list(decision['drop'])
        if any(type(j) is not int or not 0<=j<n for j in requested):raise ValueError('invalid deletion index')
        request=set(requested)
        drop=frozenset(request-locked)
        budget=drift=0
        current=alt if not drop else shown
        if drop:
            if drop not in cache:
                cut=_trim(native,drop,v,pairs)
                proposal=a._shown(cut) if cut is not None else None

                if proposal is not None and display15 is not None:
                    alternative=display15(cut,normal=proposal)
                    if alternative[1]<proposal[1]:proposal=alternative
                if len(cache)>=32:cache.clear()
                cache[drop]=proposal
            trial=cache[drop]
            if trial is None:drift=1
            elif trial[1]>shown[1]:budget=1
            else:current=trial
        if budget or drift:drop=frozenset()
        layout,bill,groups=current
        a._require(0<bill==l4.count_tokens(layout.text)<=min(4500,v.profile.total_budget),'incorrect bill')
        a._require(layout.text.endswith(l4.ANTI_FABRICATION_CONTRACT),'changed answer instructions')
        kept=[j for j in range(n) if j not in drop]
        a._require(len(kept)==len(layout.spans) and bool(kept),'empty delivery or unexpected additions')
        for j,sp in zip(kept,layout.spans):
            prior=native.spans[j]
            a._require(sp==replace(prior,char_start=sp.char_start,char_end=sp.char_end),'source drift')
        remaining=p._all(layout.plan)
        a._verify_sources(v,remaining,records)
        allowed,denied=l0.verify_commit_authorization(v,remaining)
        if not allowed or denied:raise PermissionError('live authorization changed')
        ledger=replace(layout.plan.ledger,final_tokens=bill,dry_run_calls=r.plan.ledger.dry_run_calls+trials+int(bool(drop)))
        plan=replace(layout.plan,ledger=ledger)
        trace=replace(r.trace,delivered_spans=layout.spans,l3_dropped=plan.dropped_reasons)
        receipt=replace(r,text=layout.text,final_tokens=bill,plan=plan,trace=trace)
        p._check(receipt,v)
        diag=dict(before_tokens=shown[1],after_tokens=bill,saved_tokens=shown[1]-bill,original_blocks=n,
           dropped_blocks=len(drop),selected_blocks=len(kept),mandatory_blocks=len(locked),request_drop=len(request),
           protected_veto=len(locked&request),added_origin_blocks=len(extra),
           added_origin_dropped=sum(info[j][0] for j in drop),added_blocks=0,trimmed_blocks=0,

           fallback=budget+drift,budget_reject=budget,render_mismatch=drift,auth_reject=0,
           display15=1,single_bill=1,reversible=1,sources_verified=1,original_preserved=1,
           initial_tokens=r.final_tokens,groups=groups,largest_before=max((t[1] for t in info),default=0),
           largest_drop=max((info[j][1] for j in drop),default=0),
           largest_kept=max(l4.count_tokens(layout.text[sp.char_start:sp.char_end]) for sp in layout.spans),
           source_user_removed=sum(info[j][2] for j in drop),source_assistant_removed=sum(info[j][3] for j in drop),
           source_other_removed=sum(info[j][4] for j in drop))
        return receipt,diag
    return output,run

def prepare(receipt,view,**kw):
    return prepare_pool(receipt,view,api._collect(receipt,view,kw),**kw)

def prepare_pool(receipt,view,pool,*,views15=None,display15=None,**kw):
    return _prepare(receipt,view,pool,a._scope14(receipt,kw),views15,display15)

