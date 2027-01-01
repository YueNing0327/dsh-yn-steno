"""Three-view, one-backbone long-tail document completion. Candidate order is never expanded."""
from __future__ import annotations
from collections import defaultdict, Counter
import math
import numpy as np
from . import student11_rank as r,student13_rank as v
VERSION='student14.rank.1'
MODES=('blend','graph','chain','topic','coverage','near','wide','recall','explore','trust','joint','context','event','reach','full')
def _effective(x,mask,fill):
    return np.where(mask,x,fill)
def _network(pool,keys,terms,hit,owner,days,tie):
    """Directed local sequence and sparse distant topical affinity networks."""
    n=len(keys);lookup=dict(zip(keys,range(n)))
    local=np.zeros((n,n));event=np.zeros_like(local)
    stamps=[r._time(c['timestamp']) for c in pool['candidates']]
    for i,(prefix,tid) in enumerate(keys):
        if stamps[i] is None:continue
        for d in range(1,12):
            j=lookup.get((prefix,tid+d))
            if j is None or days[i]!=days[j] or stamps[j] is None:continue
            dt=abs((stamps[i]-stamps[j]).total_seconds())
            if dt>7200:continue
            t=math.exp(-dt/1800)
            w=math.exp(-.53*(d-1))*t
            local[i,j]=w;local[j,i]=w*1.13
            event[i,j]=event[j,i]=math.exp(-.16*(d-1))*t
    words=defaultdict(list)
    for i,ws in enumerate(terms):
        for w in ws:words[w].append(i)
    q=r._terms(r._norm(pool['query']))
    edges=np.zeros((n,n))
    for w in sorted(words):
        ids=words[w];df=len(ids)
        if df<2 or df>max(5,n*.20):continue
        val=math.log((n+1)/(df+1))**1.4
        if w in q:val*=1.8
        elif len(w)<3 and w.isascii() and not w.isdigit():continue
        edges[np.ix_(ids,ids)]+=val
    sz=np.sqrt(4+np.array([len(ws) for ws in terms]))
    topical=np.tanh(1.3*edges/(sz[:,None]*sz[None,:]))
    np.fill_diagonal(topical,0.)
    event=event*(.6+.8*topical)
    local*=1+.33*topical
    return local,event,topical

def _signal(matrix,mass):
    weighted=matrix*mass[None,:]
    # Cap support from redundant seeds: peak + concave aggregate evidence.
    peak=weighted.max(1)
    return peak+.44*np.log1p(np.maximum(0.,weighted.sum(1)-peak))

def _mixpos(a,b,c):
    # Geometric rank fusion plus best-view credit; all three inputs are positions.
    x=np.stack([a,b,c])
    return np.exp(.8*np.mean(np.log(x+7),axis=0)+.2*np.log(x.min(axis=0)+7))-7
def _order_with_head(anchor,score,tie):
    first=np.lexsort((tie,-anchor))[:18]
    return v._prefix(first,score,tie)

def rank_all(pool,scores,modes=MODES,*,memory,lora):
    modes=tuple(modes)
    r._check(bool(modes) and set(modes)<=set(MODES),'mode')
    raw,ix,seen,ctx=r._check_scores(pool,scores)
    for aux in (memory,lora):
        _,_,_,mask=r._check_scores(pool,aux)
        r._check(np.array_equal(ctx,mask),'context positions')
    keys=[r._key(c['id']) for c in pool['candidates']]
    tie=np.array([key[1] for key in keys])
    n=len(raw)
    base=r._z(raw,ix[:48],.38)
    pos=lambda x:v._rank(x,tie)
    original=v.rank_all(pool,scores,('scale','session','bridge'),memory=memory)
    adapted=r.rank_all(pool,lora,('linked','contextual'))
    anchor=original['scale']
    ra,rs,rb=[pos(original[name]) for name in ('scale','session','bridge')]
    rl,rc=pos(adapted['linked']),pos(adapted['contextual'])
    blended=.5*_mixpos(ra,rs,rl)+.5*_mixpos(rb,rc,rs)
    prior=-np.log1p(blended/10)
    a,da,_=v._view(scores,ix,base,seen,ctx)
    b,db,_=v._view(memory,ix,base,seen,ctx)
    c,dc,_=v._view(lora,ix,base,seen,ctx)
    zs=np.stack([a,b,c])
    student=.72*zs.mean(axis=0)+.28*zs.max(axis=0)
    adjustment=np.mean([da,db,dc],axis=0)
    raw_pos=pos(raw)
    # Do not treat unobserved scores as confident negatives.
    residual=np.maximum(raw_pos-120,0)/max(1,n-120)
    student=_effective(student,seen,-1.75-.65*residual)
    base=_effective(base,seen,-2.8-.6*residual)
    hit,voice,graph,date,rare=r._lexical(pool,keys)
    owner,forward,top,terms,days,multi=v._semantic(pool,keys,hit)
    local,event,topic=_network(pool,keys,terms,hit,owner,days,tie)
    main=student+.28*base+.24*adjustment+.52*hit+.26*owner+date+.58*rare
    direct=pos(main)
    p0=.49*np.exp(-direct/13)+.32*np.exp(-blended/10)+.19*np.exp(-raw_pos/19)
    p1=.55*np.exp(-direct/29)+.45*np.exp(-blended/24)
    signal=_signal(local,p0)
    broader=_signal(event,p0)
    cluster=_signal(topic,p0)
    expansion=_signal(local,p1)
    aux=_signal(event,p1)
    subject=_signal(topic,p1)
    spread=r._spread(graph,main,tie,19)
    qa=r._spread(forward,main,tie,17)
    peak=main+1.2*spread+.76*qa+.68*cluster
    linked=r._spread(graph,peak,tie,27)
    twohop=_signal(event,np.exp(-pos(peak)/17))
    rank_base=3.*(prior+1.68)
    raw_rel=-np.log1p(raw_pos/20.)+1.15
    evidence=.45*hit+.23*owner+.18*voice+.20*date
    near=.72*expansion+.84*signal+.48*qa
    span=.39*aux+.81*broader+.63*twohop
    topical=.65*subject+1.35*cluster
    mix=.29*rank_base+.71*main+.68*near+.34*span+.29*topical+.48*linked
    lo=.4*evidence+.48*raw_rel+.46*np.clip(rare,-1,2)
    table={
        'blend':prior,
        'graph':mix+.37*lo,
        'chain':.22*rank_base+.78*main+.48*qa+1.3*spread+1.22*linked+.4*cluster,
        'topic':.54*rank_base+.46*main+1.29*topical+.72*near+evidence,
        'coverage':.18*rank_base+.82*main+.9*near+.8*span+.6*topical+.6*linked+.6*evidence,
        'near':.54*rank_base+.46*main+1.5*near+.68*linked,
        'wide':main+1.25*near+.93*span+linked+topical+lo,
        'recall':.45*rank_base+.55*main+1.25*linked+.91*expansion+.8*qa+1.25*lo,
        'explore':peak+1.47*linked+.83*span+.4*raw_rel+1.1*evidence,
        'trust':rank_base+.62*near+.46*topical+.37*raw_rel+.3*lo,
        'context':.28*rank_base+.72*main+.61*adjustment+1.31*near+.71*topical+.3*span,
        'event':.45*rank_base+.55*main+1.55*span+.6*near+.68*lo,
        'reach':.28*rank_base+.72*main+.60*qa+.66*near+1.5*linked+.33*topical+.43*lo+1.4*(~seen)*signal,
        'joint':mix+.48*lo,
        'full':.49*rank_base+.51*peak+.71*linked+.36*lo,
    }
    return {k:r._project(table[k] if k in ('joint','full') else _order_with_head(anchor,table[k],tie),raw,tie)
            for k in modes}

def rank(pool,scores,mode='graph',*,memory,lora):
    return rank_all(pool,scores,(mode,),memory=memory,lora=lora)[mode]

