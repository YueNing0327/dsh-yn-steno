"""Response-aware dual-view retrieval over the same local 0.6B student."""
import math,re
import numpy as np
from . import student11_rank as r
MODES=('memory','alone','pair','speaker','bridge','front','guard','scale','scatter','evidence','session','reciprocal')
VERSION='student13.rank.1'
ASK=re.compile(r'\b(?:how|where|why|did you|have you|what|who|when|can you|could you)\b|[?？]|吗|什么|如何|为何|为什么|怎么|谁|哪里')
ANSWER=re.compile(r"\b(?:yes|yeah|no|nope|exactly|actually|definitely|started|went|got|decided|bought|saw|scheduled|took|worked|visited|have been|was|am|my|mine|our|we|i)\b|我|确实|没错|是的|后来|因为|当时|就是|其实|之前")
MULTI=re.compile(r'\b(?:things|ways|both|different|all|activities|examples|list|besides|types|other|places|events|over time|each|compare|how many)\b|都|哪些|分别|几个|那些|两人|次数|几次|一共|对比|还有')
def _rank(x,tie):
    a=np.lexsort((tie,-x))
    inv=np.empty(len(a),int)
    inv[a]=np.arange(len(a))
    return inv
def _view(row,ix,base,seen,ctx):
    head=ix[:48]
    rank=np.array(row['rank_logits'],float)
    logit=np.array(row['logit'],float)
    p=np.clip(np.array(row['keep_prob'],float),1e-4,1-1e-4)
    keep=np.log(p/(1-p))
    clipped=np.array(row['cut'],bool)
    valid=ctx&~np.asarray(row['context_cut'],bool)
    cx=np.asarray(row['context_logit'],float)
    difference=np.zeros_like(base)
    sub=ix[valid[ix]][:48]
    if len(sub)>3:
        difference[valid]=np.clip((r._z(cx,sub)-r._z(logit,sub))[valid],-1.7,2.2)
    z=.76*r._z(rank,head)+.12*r._z(logit,head)+.12*r._z(keep,head)
    z=np.where(seen,z*(1.-.10*clipped),-3.9+.12*base)
    absolute=np.where(seen,(rank-np.median(rank[head]))/3.,-4.+.10*base)
    return z,difference,np.clip(absolute,-4,5.5)
def _semantic(pool,keys,hit):
    cs=pool['candidates'];q=r._norm(pool['query'])
    terms=[];df=r.Counter();names=[];days=[];ask=[];ans=[];first=[]
    for c in cs:
        text=r._norm(c['text'])
        m=r.NAME.match(text);who=m[1].strip() if m else ''
        if who in ('assistant','user','human','助手','用户'):who=''
        line=text[m.end():] if who else text
        words=r._terms(line)
        terms.append(words);df.update(words)
        days.append(c['timestamp'][:10]);names.append(who)
        ask.append(float(bool(ASK.search(line[-85:]))))
        ans.append(float(bool(ANSWER.search(line[:120]))))
        first.append(float(bool(r.SELF.search(line))))
    named=np.array([float(bool(v and v in q)) for v in names])
    who=np.array([float(bool(v)) for v in names])
    ask=np.array(ask);ans=np.array(ans);first=np.array(first)
    owner=named*(.58+.53*first+.15*ans)-.52*ask*who+.15*first
    if named.max()>0:owner-=.22*(who-named)*(1.-.5*ask)
    order=dict(zip(keys,range(len(keys))))
    forward=[];topic=[]
    for i,(pref,tid) in enumerate(keys):
        for d in range(1,8):
            j=order.get((pref,tid+d))
            if j is None or days[i]!=days[j] or not days[i]:continue
            same=names[i]==names[j] and bool(names[i])
            contact=math.exp(-.5*(d-1))
            overlap=min(1.,math.fsum(1/math.sqrt(df[w]) for w in terms[i]&terms[j]))
            response=.65*ask[i]+.27*ans[j]+.18*first[j]+.18*named[j]-.20*ask[j]
            forward.append((j,i,contact*max(0.,.14+response)*(.75 if same else 1.)))
            forward.append((i,j,contact*(.20+.28*ask[i]+.2*named[i])))
            weight=contact*(.43+.63*overlap+.25*same+.25*min(hit[i],hit[j]))
            topic.extend([(i,j,weight),(j,i,weight)])
    return (owner,np.asarray(forward,float).reshape((-1,3)),np.asarray(topic,float).reshape((-1,3)),
            terms,np.array(days),float(bool(MULTI.search(q))))
def _scatter(score,tie,terms,days,multi):
    # Near-duplicates are penalized more strongly than other turns on the same date.
    work=score.copy()
    best=np.lexsort((tie,-score))[:48]
    picked=[]
    for _ in range(min(18,len(score))):
        i=best[np.argmax(work[best])];picked.append(i)
        work[i]=-np.inf
        for j in best:
            if work[j]==-np.inf: continue
            sim=len(terms[i]&terms[j])/max(1,len(terms[i]|terms[j]))
            work[j]-=1.8*max(0.,sim-.33)+float(days[i]==days[j])*(.035+.18*multi)
    return _prefix(picked,score,tie)
def _prefix(order,score,tie):
    result=-_rank(score,tie)
    result[list(order)]=np.arange(len(order),0,-1)
    return result
def rank_all(pool,scores,modes=MODES,*,memory):
    r._check(set(modes)<=set(MODES),'unknown fusion')
    raw,ix,seen,ctx=r._check_scores(pool,scores)
    _,_,_,ctx2=r._check_scores(pool,memory)
    r._check(np.array_equal(ctx,ctx2),'context coordinates')
    keys=[r._key(c['id']) for c in pool['candidates']]
    tie=np.array([t[1] for t in keys])
    base=r._z(raw,ix[:48],.38)
    a,da,aa=_view(scores,ix,base,seen,ctx)
    b,db,bb=_view(memory,ix,base,seen,ctx)
    hit,voice,graph,date,rare=r._lexical(pool,keys)
    owner,forward,topic,terms,days,multi=_semantic(pool,keys,hit)
    def original(row,delta):
        head=ix[:48]
        z0=r._z(np.array(row['rank_logits'],float),head)
        b0=r._z(np.array(row['logit'],float),head)
        keep=np.clip(np.array(row['keep_prob'],float),.001,.999)
        k0=r._z(np.log(keep/(1-keep)),head)
        cut=np.array(row['cut'],bool)
        linear=.78*z0+.12*k0+.10*b0
        score=np.where(seen,linear*(1-.09*cut)+.22*base,-3.9+.1*base)
        start=score+.30*delta+cues
        reach=r._spread(graph,start,tie,10)
        hop=r._spread(graph,start,tie,5.5)
        link=r._spread(graph,start+.94*hop,tie,8)
        safe=.40*(r._clip((np.where(seen,z0,-4.+.08*base)-.85)/1.6)*r._clip((base+.4)/1.9))
        return start+1.4*reach+.94*link+.5*cues+rare+safe
    z=.46*a+.54*b
    cues=.35*hit+.32*voice+date
    adjust=.16*da+.19*db
    avg=z+.22*base+adjust+cues
    support=r._spread(graph,avg,tie,10)
    link=r._spread(graph,avg+.94*r._spread(graph,avg,tie,5.5),tie,8)
    safe=.4*r._clip((z-.85)/1.6)*r._clip((base+.4)/1.9)
    pair=avg+1.4*support+.94*link+.5*cues+rare+safe
    ar=_rank(a,tie);br=_rank(b,tie);vr=_rank(base,tie)
    agree=np.exp(-.084*(ar+br+.65*vr))
    tail=.37*np.maximum(a,b)+.63*z
    direct=tail+.28*base+.42*owner+.38*hit+adjust+date+.43*agree
    qa=r._spread(forward,direct,tie,7)
    topical=r._spread(topic,direct,tie,7)
    walk=r._spread(graph,direct+qa+.7*topical,tie,10)
    bridge=direct+1.25*qa+.85*topical+1.25*walk+rare+safe
    speaker=pair+.72*owner+.3*qa
    evidence=direct+rare+safe+.84*qa+.58*topical+.82*walk+.56*owner+.65*agree
    session=direct+rare+safe+1.38*topical+1.0*qa+1.1*walk+.24*owner
    scale=pair+.52*(.5*(aa+bb)-z)+.48*owner+.32*base
    reciprocal=pair+.22*owner+.6*(np.exp(-ar/4)+np.exp(-br/4)+np.exp(-vr/4))
    mix=.37*pair+.33*bridge+.30*speaker
    front=evidence+.35*base+.26*owner+.14*topical
    def first_priority(anchor):
        h=np.lexsort((tie,-anchor))[:18]
        return _prefix(h[np.lexsort((tie[h],-front[h]))],anchor,tie)
    table=dict(pair=pair,speaker=speaker,bridge=bridge,evidence=evidence,session=session,
               scale=scale,reciprocal=reciprocal)
    if 'scatter' in modes:table['scatter']=_scatter(mix,tie,terms,days,multi)
    if 'front' in modes:table['front']=first_priority(mix)
    if 'guard' in modes:table['guard']=first_priority(original(scores,da))
    if 'memory' in modes:table['memory']=np.where(seen,np.asarray(memory['rank_logits'],float),-1e6+base)
    if 'alone' in modes:table['alone']=original(memory,db)
    return {k:r._project(table[k],raw,tie) for k in modes}
def rank(pool,scores,mode='pair',*,memory):
    return rank_all(pool,scores,(mode,),memory=memory)[mode]

