"""Local, synthetic, short end-to-end check. No request or evidence contents logged."""
import sys,os,json,hashlib,time,argparse
from pathlib import Path
from datetime import datetime,timedelta,timezone
from types import SimpleNamespace as NS

def check(ok,reason):
    if not ok:raise RuntimeError(reason)
def setup():
    p=argparse.ArgumentParser()
    p.add_argument('--backbone',required=True,type=Path)
    p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--host-site',type=Path)
    p.add_argument('--device',choices=('cuda','cpu'),required=True)
    p.add_argument('--timeout',type=int)
    a=p.parse_args()
    if a.timeout:
        import threading
        timer=threading.Timer(a.timeout,lambda:os._exit(97));timer.daemon=True;timer.start()
    if os.name=='nt':
        import ctypes
        win=ctypes.WinDLL('kernel32')
        me=ctypes.c_void_p(-1);mask=ctypes.c_size_t();system=ctypes.c_size_t()
        check(win.GetProcessAffinityMask(me,ctypes.byref(mask),ctypes.byref(system)),'affinity unavailable')
        core=4 if mask.value&4 else mask.value&-mask.value
        check(win.SetProcessAffinityMask(me,ctypes.c_size_t(core)) and win.SetPriorityClass(me,0x20),'resource cap failed')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[k]='1'
    os.environ.update(USE_TF='0',USE_FLAX='0',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        STENO_BALANCED_REFILL='1',TOKENIZERS_PARALLELISM='false',HF_ENABLE_PARALLEL_LOADING='false')
    if a.host_site:
        import site
        site.addsitedir(str(a.host_site.resolve(strict=True)))
    root=Path(__file__).resolve().parent
    sys.path[:0]=[str(root),str(a.repo.resolve(strict=True))]
    allowed={root/'steno15'/'joint.pt',root/'steno15'/'student11.pt',root/'steno15'/'student12.pt',(a.backbone/'model.safetensors').resolve()}
    def guard(event,args):
        if event in ('socket.connect','socket.getaddrinfo'):raise PermissionError('offline only')
        if event=='open' and isinstance(args[0],str):
            path=Path(args[0])
            if path.suffix in ('.pt','.safetensors','.bin','.npz','.parquet','.pkl') and path.resolve() not in allowed:
                raise PermissionError('unexpected weight or data access')
    sys.addaudithook(guard)
    return a
start=time.perf_counter()
args=setup()
import numpy as np,torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
from steno15 import verify,format11,LOCK
from steno15.scorer import Online
from steno15.bridge import run_view
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.contracts import PipelineProfile
from reme.twinwake.nextgen_v12 import v12_bridge as bridge
from reme.twinwake.nextgen_v12._p0b1_tracks import adaptive_pool_size
from reme.twinwake.nextgen_v12.unified_recall import UnifiedRecallConfig

def fixture(tied=False):
    now=datetime(2026,9,30,tzinfo=timezone.utc)
    query='Where will the orchestra rehearse for the concert?'
    rng=np.random.default_rng(42)
    def unit():
        vec=rng.normal(size=1024).astype('float32')
        return vec/np.linalg.norm(vec)
    q=unit()
    ev={};records=[];vecs={}
    for j in range(1,806):
        k='t'+str(j);sess='room' if tied else 'room'+str((j-1)//10)
        dt=now-timedelta(minutes=930-j) if not tied else now-timedelta(hours=5,seconds=23)
        u=f'Orchestra rehearsal plan, note {j}. The studio is near the park.'
        a='Thank you. '+('The violinists chose Cedar Hall.' if j==81 else 'We discussed schedule details.')+' A sunny afternoon made the walk along the river pleasant. Glad to help.'
        if j==81:
            u='Where will the orchestra rehearse for the concert?'
            a='The orchestra has booked Cedar Hall for Thursday at noon. Everyone rehearsing for the concert should meet there.'
        elif j%71:
            u=f'Trail map {j}: How should I clean a muddy boot?'
            a=f'Brush away the loose soil around the heel. Rinse it with fresh water, then dry it beside a window. Marker {j} is blue.'
        path=f'session/dialog/{sess}.jsonl'
        src=dict(path=path,session=sess,turn=j,start_line=j,end_line=j,
                 utterances=[dict(speaker='user',text=u),dict(speaker='assistant',text=a)])
        v=unit()+q*(.5 if j==81 else .08)
        v=v/np.linalg.norm(v);vecs[k]=v
        ev[k]=NS(source=src,chunk=NS(embedding=v),first_time=dt,last_time=dt,body=u)
        records.append(dict(id=k,tid=j,turn=j,session=sess,session_id=sess,start_line=j,
                    end_line=j,path=path,timestamp=dt.isoformat(),user=u,assistant=a,text=u))
    snapshot,_,_=bridge._build_unified_v12_snapshot(ev,now=now,q_vec=q,cutoff_turn=len(ev))
    options=UnifiedRecallConfig.for_pool(adaptive_pool_size(len(ev)))
    mp=snapshot.mp_index.retrieve(query,q.tolist(),bridge._format_utc_iso(now),cfg=options,cutoff_turn=len(ev))
    check(len(mp.candidates)==240,'wrong five-track candidate count')
    return dict(pool=(snapshot,mp),evidence_map=ev,now=now,query=query,q_vec=q,cutoff_turn=len(ev),top_k=18),records,vecs

def run():
    from dataclasses import replace
    from unittest.mock import patch
    from steno15 import augmenter14,packet9,graph14,prune15,scorer,student14_rank
    from reme.twinwake.steno_v3 import l3_arbiter as arb
    from reme.twinwake.rb_v10_distill_bala.json_tree import PureJsonStackedGBDT
    from reme.twinwake.steno_v3 import pipeline
    source_pack=pipeline.arbitrate_and_pack
    count=[]
    def audited(view,*a,**kw):
        check(not view.profile.enable_compression_proposals and os.getenv('STENO_BALANCED_REFILL')=='1','wrong profile')
        count.append(1)
        return source_pack(view,*a,**kw)
    check(not verify()['synthetic_only'],'release weights required')
    if args.device=='cuda':
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,4400000000/total))
    kw,rows,vectors=fixture()
    view=build_authorized_view(query=kw['query'],raw_records=rows,now=kw['now'],cutoff_turn=len(rows),
        profile=PipelineProfile(max_primary=18,dynamic_primary_k=True))
    t=time.perf_counter()
    net=Online(args.backbone,device=args.device)
    startup=time.perf_counter()-t
    calls=[];seen=[];states=[]
    check(net._memory is not net._encode,'missing second prompt')

    def observe(module,inp,out):
        check(len(out)==2 and out[0].shape==out[1].shape==(120,),'missing student head')
        calls.append(len(out[0]))
        states.append(hashlib.sha256(inp[0].detach().cpu().numpy().tobytes()).hexdigest())
    obs=net._head.register_forward_hook(observe)
    branches={};extra=[];negatives=[]
    views=3
    if net._switch:
        extra.append(net._switch.head.register_forward_hook(observe))
        for key,_,_,branch in net._switch.branches:
            def trace(module,inputs,out,key=key):
                branches[key]=branches.get(key,0)+1
            extra.append(branch.register_forward_hook(trace))
    revoke=[False];denied=[]
    def check_live(*args):
        if revoke[0]:denied.append(True)
        return not revoke[0]
    from reme.twinwake.steno_v3 import l4_renderer as l4
    from steno15 import bridge as runtime
    links=[];observed=[];before_cards=[]
    rank=student14_rank.rank
    def intercept(pool,scores,mode,*,memory,lora):
        check(mode=='graph','wrong graph mode')
        raw=rank(pool,scores,mode=mode,memory=memory,lora=lora)
        # Reconstruct each root's 19 values independently from the exact rank call.
        data={}
        for i,x in enumerate(pool['candidates']):
            row={'raw':float(raw[i])}
            for key,arr in [('main',scores),('memory',memory),('lora',lora)]:
                check(arr['ids'][i]==x['id'] and arr['pool_id']==pool['pool_id'],'alignment')
                for field in ['rank_logits','keep_prob','logit','cut','context_logit','context_cut']:
                    row[key+'_'+field]=arr[field][i]
            data[x['id']]=row
        links.append(data)
        return raw
    def reject(key,fn):
        try:fn()
        except (TypeError,ValueError,PermissionError,KeyError):negatives.append(key)
        else:raise RuntimeError('negative test accepted: '+key)
    reject('external_views',lambda:run_view(net,view,[dict(kw,views15=[{}])],mode=runtime.MODES[0]))
    reject('external_scores',lambda:run_view(net,view,[dict(kw,raw_scores10=[{}])],mode=runtime.MODES[0]))
    reject('wrong_mode',lambda:run_view(net,view,[kw],mode='unverified'))
    reject('forged_evidence',lambda:run_view(net,replace(view,records=tuple(replace(r,user_text='stale') for r in view.records)),[kw],mode=runtime.MODES[0]))
    reject('pre_revoked',lambda:run_view(net,replace(view,live_auth_checker=lambda *a:False),[kw],mode=runtime.MODES[0]))
    describe=prune15._describe
    plans=[];evidence=[];views_seen=[]
    def audited_desc(v,pool,native,shown,extra,scope,pairs,views15):
        check(views15==links and len(links)>0,'pruner did not get the exact live graph inputs')
        before_cards.append(shown[0].text)
        d=describe(v,pool,native,shown,extra,scope,pairs,views15)
        before=[];seen_counts=dict(base=0,added=0,base_complete=0,added_complete=0)
        refs={i.item_id:i for i in packet9._all(native.plan)}
        for row,sp in zip(d['blocks'],native.spans,strict=True):
            ref=refs[sp.item_id]
            origin='added' if sp.item_id in extra else 'base'
            check(row['added']==(origin=='added') and row['in_base']==(origin=='base'),'wrong origin')
            preds=[q.get(sp.root_id) for q in links]
            check(row['views15']==preds,'view attached to wrong source')
            check(row['raw_query_scores']==[x['raw'] if x else None for x in preds],'wrong graph scores')
            for k,pred in enumerate(preds):
                if pred is None:continue
                primary=row['student_rows'][k]
                if primary is not None:
                    check(all(primary[f]==pred['main_'+f] for f in scorer.COLUMNS),'wrong main head')
                check(len(pred)==19,'missing per-query signals')
            seen_counts[origin]+=1
            seen_counts[origin+'_complete']+=int(any(x and all(x[p+'_rank_logits'] is not None for p in ('main','memory','lora')) for x in preds))
            before.append((sp.item_id,ref.span,ref.user_text,ref.assistant_text))
        views_seen.append(seen_counts)
        evidence.append(before)
        links.clear()
        return d
    choose=runtime.choose
    def checked_choose(desc,mode):
        decision=choose(desc,mode)
        plans.append((list(decision['drop']),[b['id'] for b in desc['blocks'] if b['protected']]))
        return decision
    def revoke_after_choice(d,m):
        answer=checked_choose(d,m)
        revoke[0]=True
        return answer
    refuse=RuntimeError('unexpected secondary model')
    cases={}
    with (patch.object(arb,'_load_rb10_pruner',side_effect=refuse) as guard,
          patch.object(arb,'_compress_long_assistant',side_effect=refuse) as fold,
          patch.object(PureJsonStackedGBDT,'predict_block',side_effect=refuse) as tree,
          patch.object(pipeline,'arbitrate_and_pack',audited),
          patch.object(student14_rank,'rank',intercept),
          patch.object(prune15,'_describe',audited_desc),
          patch.object(runtime,'choose',checked_choose)):
        regular={}
        for mode,compact in [(m,fmt) for m in runtime.MODES for fmt in (False,True)]:
            out,stats=run_view(net,view,[kw],mode=mode,compact=compact,refill_vectors=vectors)
            check(0<out.final_tokens==l4.count_tokens(out.text)<=4500,'single-bill check')
            selected={i.item_id:i for i in packet9._all(out.plan)}
            after=[]
            for sp in out.trace.delivered_spans:
                current=selected[sp.item_id]
                after.append((sp.item_id,current.span,current.user_text,current.assistant_text))
            requested,protected=plans[-1]
            keep=[v for i,v in enumerate(evidence[-1]) if i not in set(requested)-set(protected)]
            check(after==keep and not stats['post']['fallback'],'non-subtractive operation or veto')
            check(not stats['post']['added_blocks'] and not stats['post']['trimmed_blocks'],'unsafe modification')
            if not compact:
                regular[mode]=(after,out.final_tokens)
                if mode=='rank14':check(before_cards[-1]==out.text,'baseline drift')
            else:
                check(regular[mode][0]==after and out.final_tokens<=regular[mode][1],'changed selection or inflated layout')
            cases[mode+('_fmt' if compact else '')]=stats
        with patch.object(runtime,'choose',revoke_after_choice):
            try:run_view(net,replace(view,live_auth_checker=check_live),[kw],mode=runtime.MODES[0],compact=True,refill_vectors=vectors)
            except PermissionError:pass
            else:raise RuntimeError('revocation failed')
        check(denied and len(count)==1+len(cases),'missing authorization')
        check(guard.call_count==tree.call_count==fold.call_count==0,'unexpected model')
    check(cases['s15_031_fmt']['post']['dropped_blocks']>0,'no actual subtraction')
    obs.remove()
    for h in extra:h.remove()
    net._switch.verify_off()
    check(len(branches)==16 and min(branches.values())>=len(count),'adapter did not run')
    check(all(len(set(states[i:i+3]))==3 for i in range(0,len(states),3)) and calls==[120]*(3*len(count)),'missing prompt')
    check(len(set(states[::3]))==1 and not links,'stale or mismatched inference')
    check(len(views_seen)==len(count) and all(t['base_complete'] and t['added_complete'] for t in views_seen),'missing signals on original/new material')
    print(json.dumps(dict(manifest_sha256=LOCK,smoke_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        synthetic_records=True,real_weights=True,distinct_prompt_states=True,variants=cases,heads=calls,
        revoked=True,secondary_calls=0,l3_calls=len(count),tree_loads=0,tree_calls=0,fold_calls=0,
        alignment_checks=dict(real_graph_join=True,retained_order_text=True,primary_matches=True,subtractive=True,zero_erase_roundtrip=True,layout_unchanged_ids=True),
        source_coverage=views_seen,branches=len(branches),negatives=negatives,
        load_seconds=startup,threads=torch.get_num_threads(),torch=str(torch.__version__),numpy=np.__version__,
        hardware=torch.cuda.get_device_name() if args.device=='cuda' else 'cpu',
        peak_allocated=torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
        elapsed=time.perf_counter()-start)))
if __name__=='__main__':run()
