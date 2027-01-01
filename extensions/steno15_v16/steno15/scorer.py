"""Request-owned inference. No score-file inputs."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
import json,math,time
from . import student14_rank,adapter12
from .switch14 import Switch
from threading import Lock
from . import ROOT,require,verified_backbone,verify_host
from . import native_v4,student13_rank,student11_head,student11_rank
from .core11 import blind,memory_blind,build_encoder
from .extract135 import extract_native135,SCHEMA_HASH
from reme.twinwake.steno_v3.r5_d2.models import top_cut
from reme.twinwake.steno_v3.r5_d2.features import protect_latest_authorized_in_handoff

COLUMNS=('rank_logits','keep_prob','logit','cut','context_logit','context_cut')
def _signature(obj):
    return sha256(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def _pool(po,base,evidence,query,now,q_vec):
    candidates=[]
    for key,item,v in zip(po.ids,po.candidates,base,strict=True):
        u,a=str(item.get('user') or ''),str(item.get('assistant') or '')
        if u and a:role,text='dialogue',f'User: {u}\nAssistant: {a}'
        elif u:role,text='user',u
        elif a:role,text='assistant',a
        else:raise ValueError('empty candidate')
        when=evidence[key].first_time
        candidates.append(dict(id=key,timestamp=when.isoformat() if hasattr(when,'isoformat') else str(when),
                               role=role,text=text,v4_raw=float(v),context=''))
    qhash=sha256(np.asarray(q_vec,dtype='<f4').tobytes()).hexdigest()
    return dict(pool_id=_signature([query,now.isoformat(),qhash,po.ids]),query=query,now=now.isoformat(),candidates=candidates)

@dataclass(frozen=True,repr=False)
class _Result:
    handoff:dict
    raw:dict
    student:dict
    views:dict
    binding:str
    def verify(self):
        require(_signature([self.handoff,self.raw,self.student,self.views])==self.binding,'changed student result')

class Online:
    def __init__(self,backbone,*,device):
        strategy='graph'
        import torch
        cert=verify_host()
        require(not cert["synthetic_only"],"real weights required")
        require(device in ('cuda','cpu'),'select cuda or cpu explicitly')
        root=verified_backbone(backbone)
        if device=='cuda':require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 CUDA unavailable')
        self._base=native_v4.load_model(ROOT/'joint.pt')
        require(self._base.joint,'requires native V4 joint')
        self._head=student11_head.load_model(ROOT/'student11.pt',device='cpu').requires_grad_(False)
        require(self._head.contract['backbone']==cert['backbone']['files']['model.safetensors']['sha256'] and self._head.contract['code']==cert['source']['q06core11/q06core11.py'],'head and backbone do not match')
        self._encode,self._memory,self._model=build_encoder(root,device)
        self._strategy=strategy
        self._lock=Lock()
        self._switch=Switch(self._model,device)
        self._device=device

    def _infer(self,pool,*,memory=False,adapted=None):
        items=list(memory_blind(pool) if memory else blind(pool))
        idx=[i for i,(_,_,_,ctx,_) in enumerate(items) if ctx is not None]
        count=len(items)
        pairs=[(q,d) for _,q,d,_,_ in items]+[(items[i][1],items[i][3]) for i in idx]
        h,logit,cut=(self._memory if memory else self._encode)(pairs)
        require(h.shape==(len(pairs),1024) and logit.shape==cut.shape==(len(pairs),),'encoding shape')
        rank,keep=(adapter12.predict if adapted is not None else student11_head.predict)(adapted if adapted is not None else self._head,h[:count],logit[:count],cut[:count])
        require(rank.shape==keep.shape==(count,) and np.isfinite(rank).all() and np.isfinite(keep).all() and
                (keep>=0).all() and (keep<=1).all(),'invalid student head')
        cs=pool['candidates'];n=len(cs)
        out=dict(pool_id=pool['pool_id'],ids=[r['id'] for r in cs])
        out.update({k:[None]*n for k in COLUMNS})
        require(count==min(n,120) and len({i[0] for i in items})==count and len(idx)<=64,'invalid coverage')
        for j,(k,*_) in enumerate(items):
            out['rank_logits'][k]=float(rank[j])
            out['keep_prob'][k]=float(keep[j])
            out['logit'][k]=float(logit[j])
            out['cut'][k]=bool(cut[j])
        for j,i in enumerate(idx,count):
            k=items[i][0]
            out['context_logit'][k]=float(logit[j])
            out['context_cut'][k]=bool(cut[j])
        return out,count,len(idx)

    def _run(self,*,pool,evidence_map,query,now,q_vec,cutoff_turn=None,top_k=18,
             preserve_last_id=None,trace=None,_records=None):
        start=time.perf_counter()
        require(top_k==18,'requires raw18')
        snap,mp=pool
        require(0<len(mp.candidates)<=240,'empty or oversized pool')
        po,ids,x,fp=extract_native135(snapshot=snap,mp=mp,evidence_map=evidence_map,
            query=query,q_vec=q_vec,now=now,cutoff_turn=cutoff_turn)
        require(len(ids)==len(set(ids))==len(mp.candidates),'candidate alignment')
        if _records is not None:
            for k,c in zip(ids,po.candidates,strict=True):
                r=_records[k]
                if str(c.get('user') or '')!=r.user_text or str(c.get('assistant') or '')!=r.assistant_text:
                    raise PermissionError('unauthorized candidate contents')
        base,_,_=native_v4.predict(self._base,x)
        row=_pool(po,base,evidence_map,query,now,q_vec)
        with self._lock:
            self._switch.verify_off()
            scores,n,ctx=self._infer(row)
            memory,n2,c2=self._infer(row,memory=True)
            require(n==n2 and ctx==c2 and scores['ids']==memory['ids'],'misaligned views')
            with self._switch.on() as head:
                lora,n3,c3=self._infer(row,adapted=head)
            self._switch.verify_off()
            require(n==n3 and ctx==c3 and lora['ids']==scores['ids'],'misaligned adapted view')
            inputs=[row,scores,memory,lora]
            start_hash=_signature(inputs)
            pred=student14_rank.rank(row,scores,mode='graph',memory=memory,lora=lora)
            ranked=np.asarray(pred,dtype=np.float64)
            require(_signature(inputs)==start_hash,'altered prompt signals')
        views=len(inputs)-1
        require(ranked.shape==(len(ids),) and np.isfinite(ranked).all() and ranked.max()<95,'bad rank output')
        raw=dict(zip(ids,map(float,ranked),strict=True))
        handoff=top_cut(po,ranked,top_k,query=query)
        if preserve_last_id is not None:
            handoff=protect_latest_authorized_in_handoff(handoff,pool_ids=ids,raw_scores=ranked,
                           authorized_last_id=preserve_last_id,head_k=top_k)
        require(set(handoff)<=set(ids),'handoff escaped pool')
        if trace is not None:
            trace.update(arm='C0',pool_hash=fp,executed_model='student14-'+self._strategy,views=views,emitted_count=len(handoff),
                         feature_schema_hash=SCHEMA_HASH,rank_count=n*views,keep_count=n*views,context_count=ctx*views,
                         raw_candidates=len(ids),fallback_reason=None,inference_ms=(time.perf_counter()-start)*1000)
        signals=_bind(row,raw,scores,memory,lora)
        return _Result(handoff,raw,scores,signals,_signature([handoff,raw,scores,signals]))
    def score_evidence_map(self,**kw):
        return self._run(**kw).handoff

def _bind(pool,raw,main,memory,lora):
    """Bridge exactly this forward pass; no positional joins to delivered rows."""
    ids=[c['id'] for c in pool['candidates']]
    require(len(ids)==len(set(ids)) and list(raw)==ids,'unaligned request')
    signals={k:{'raw':float(raw[k])} for k in ids}
    for prefix,table in (('main',main),('memory',memory),('lora',lora)):
        require(set(table)=={'pool_id','ids',*COLUMNS} and table['pool_id']==pool['pool_id'] and
                table['ids']==ids,'wrong view or pool')
        student11_rank._check_scores(pool,table)
        for i,k in enumerate(ids):
            for key in COLUMNS:signals[k][prefix+'_'+key]=table[key][i]
    require(all(len(v)==19 and math.isfinite(v['raw']) for v in signals.values()),'invalid request signals')
    return signals
