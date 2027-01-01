"""Authorized view to live receipt; no persisted scores or runtime patches."""
from os import getenv
from dataclasses import replace
from reme.twinwake.steno_v3.pipeline import StenoV3Pipeline
from reme.twinwake.steno_v3.l4_renderer import count_tokens
from . import require,packet11,prune15,format15,select6
from .scorer import Online

def run_view(online,view,subqueries,*,mode="s15_031",compact=True,refill_vectors=None,due_request=None):
    require(getenv('STENO_BALANCED_REFILL')=='1','set STENO_BALANCED_REFILL=1 in this worker')
    require(type(compact) is bool,'invalid display option')
    require(mode in MODES,'unsupported subtraction policy')
    require(type(online) is Online,'invalid model or budget')
    rows=list(subqueries)
    require(rows and all(q['query'].strip() for q in rows),'empty query')
    if len(rows)==1:require(rows[0]['query']==view.query,'query mismatch')
    view=replace(view,profile=replace(view.profile,enable_compression_proposals=False))
    records={x.record_id:x for x in view.records}
    require(len(records)==len(view.records),'ambiguous records')
    results=[];latest=[];diag={'rank':[]}
    for q in rows:
        require(q['now']==view.now and q.get('cutoff_turn')==view.cutoff_turn,'scope mismatch')
        snap,mp=q['pool']
        ids=[snap.tid_to_cid[int(c.turn_id)] for c in mp.candidates]
        require(set(ids)<=set(records),'out of scope candidate')
        if view.live_auth_checker:
            for key in ids:
                r=records[key]
                if not view.live_auth_checker(key,r.path,r.source_version):raise PermissionError('withdrawn source')
        trace={}
        result=online._run(**q,trace=trace,_records=records)
        require(set(ids)==set(result.raw),'raw score alignment')
        results.append(result);latest.append(q.get('preserve_last_id'))
        diag['rank'].append(trace)
    class Request(StenoV3Pipeline):
        def _finish(self,v,t0,**kw):
            kw['r4_ids']=tuple(kw.get('r4_ids') or ())
            r=super()._finish(v,t0,**kw)
            if not r.commit_ok or r.commit_reject_reason:return r
            for x in results:x.verify()
            stats=dict(calls=1,original_tokens=r.final_tokens,slack=max(0,min(4500,v.profile.total_budget)-r.final_tokens),
                       touched=0,added_items=0,added_tokens=0,considered=0,rejected=0,revoked=0)
            r=select6.extend(v,r,kw,stats)
            diag['fill']=stats
            if not r.commit_ok or r.commit_reject_reason:return r
            kw.update(raw_scores10=[x.raw for x in results],latest10=latest,student_scores11=[x.student for x in results])
            kw['views15']=[x.views for x in results]
            candidates=packet11._collect(r,v,kw)
            # Pass every live status/authorization argument unchanged, along with the request-bound signals.
            desc,execute=prune15.prepare_pool(r,v,candidates,display15=format15.shown if compact else None,**kw)
            for x in results:x.verify()
            decision=choose(desc,mode)
            require(isinstance(decision,dict) and set(decision)=={'drop'},'only whole-block erasures allowed')
            request=decision['drop']
            require(len(request)==len(set(request)),'duplicate erasure')
            final,bill=execute(decision)
            if not final.commit_ok or final.commit_reject_reason:raise PermissionError('uncommitted card')
            require(all(bill[k]==1 for k in ('display15','single_bill','reversible','sources_verified')),'invalid proof')
            require(not any(bill[k] for k in ('auth_reject','added_blocks','trimmed_blocks')),'unexpected write')
            require(not bill['fallback'],'pruning fallback refused')
            require(bill['after_tokens']==final.final_tokens==count_tokens(final.text)==final.plan.ledger.final_tokens,'visible bill mismatch')
            require(bill['before_tokens']==desc['card_tokens'] and final.final_tokens<=bill['before_tokens'],'grew card after erasure')
            require(bill['original_blocks']-bill['dropped_blocks']==len(final.trace.delivered_spans)==bill['selected_blocks'],'refill detected')
            diag['post']=dict(bill,mode=mode,compact=compact)
            return final
    scores=[x.handoff for x in results]
    receipt=Request(view.profile,due_request=due_request).run_multi_query_view(view,[q['query'] for q in rows],
        original_query=view.query,query_embeddings=[q['q_vec'] for q in rows],
        external_rank_scores_list=scores,r4_ids=tuple(dict.fromkeys(k for m in scores for k in m)),
        refill_vectors=refill_vectors)
    if not receipt.commit_ok or receipt.commit_reject_reason:raise PermissionError('delivery rejected')
    require('post' in diag and receipt.final_tokens<=min(4500,view.profile.total_budget),'single-card budget failure')
    return receipt,diag

from .selection import MODES,choose
