"""Whole-block erasure on a completed V14 card. No IO or model execution.
Three prompt views share one backbone; disagreement protects weak witnesses.
"""
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from statistics import median
from . import policy11 as f

VERSION='three-view.prune.15.1'
CURVE=(800,)
MODES=AVAILABLE=('p15_safe','p15_guard','p15_light','p15_link','p15_focused','p15_trim','p15_dense','p15_fixed')
VIEWS=('main','memory','lora')
KEYS=('rank_logits','keep_prob','logit','cut','context_logit','context_cut')
COLUMNS={v+'_'+k for v in VIEWS for k in KEYS}|{'raw'}
_NAME=re.compile(r'^\s*([^:：\n]{1,32})\s*[:：]\s*')
_FIRST=re.compile(r"(?i)\b(?:we|i|our|my|mine|me|us|myself)\b|我")
_SUBJ=re.compile(r"(?i)\b(?:likely|probably|might|would|could|infer\w*|plans?|beliefs?|opinions?|interests?|hobbies|activities|usually|frequent\w*|describe|personality|goals?|often|preferences?|feel\w*|thoughts?|values?|character|traits?|what [a-z]{3,}s (?:did|does|are|were|has|do|have))\b|猜测|推断|看法|性格|习惯|可能|喜欢|偏好|感受|打算|经历")
_SHIFT=re.compile(r"(?i)^\W*(?:\b(?:speaking of|anyway|by the way|unrelated|on another note|incidentally|moving on|switching gears|oh btw|btw)\b|顺便|对了|另外|话说|换个话题|说起来)")
_ACK=re.compile(r"(?i)^\W*(?:\b(?:sure|right|absolutely|indeed|actually|yes|no|exactly|definitely|certainly|thanks|of course|well|true)\b|是的|没错|确实|好的|当然|对的)")
def _num(x):
    return type(x) in (int,float) and math.isfinite(x)

def _signals(rows):
    partitions=defaultdict(list)
    n=len(rows)
    cut=set()
    for i,b in enumerate(rows):
        for j,row in enumerate(b.get('views15') or ()):
            if row is None: continue
            if not isinstance(row,dict) or set(row)-COLUMNS or (row.get('raw') is not None and not _num(row['raw'])):
                raise ValueError('view schema')
            for v in VIEWS:
                r,p,z,t,c,tc=(row.get(v+'_'+k) for k in KEYS)
                if all(x is None for x in (r,p,z,t,c,tc)): continue
                if not (all(map(_num,(r,p,z))) and 0<=p<=1 and (c is None or _num(c))):
                    raise ValueError('invalid confidence')
                if t:cut.add(i)
                ctx=z if c is None or tc else c
                # A large context gain indicates a dependent answer;
                # cap it since the hit may belong to a nearby turn.
                delta=max(-3,min(4,ctx-z))
                merit=.74*r+.26*z+1.9*(p-.5)+.18*delta
                partitions[j,v].append((i,merit,p,z,delta,r))
    if not partitions and any(not b['protected'] for b in rows):
        raise ValueError('missing verified V14 views')
    records=[defaultdict(dict) for _ in rows]
    anchors=set();groups=defaultdict(set)
    confident=True;diffuse=False
    for (j,v),obs in partitions.items():
        obs.sort(key=lambda x:(-x[1],x[0]))
        leader,peak,p,z,_,_=obs[0]
        groups[j].add(leader)
        anchors.add(leader)
        separation=peak-obs[1][1] if len(obs)>1 else 0.
        crowd=sum(peak-a[1]<1.65 for a in obs)
        confident &= separation>=1.2 and (z>0 or p>.7) and leader not in cut
        diffuse |= crowd>=6 or (z<-1.5 and p<.5)
        # Calibrate distances inside each query and each view, not between
        # different prompt distributions. Restrict the effect of a flat tail.
        spread=min(5.,max(1.2,(peak-obs[min(len(obs)-1,12)][1])*.36))
        for pos,(i,x,p,z,delta,r) in enumerate(obs):
            closeness=math.exp((x-peak)/spread)
            position=1/(1+.22*pos)
            absolute=.44*p+.31*f.sigmoid(z)+.25*f.sigmoid(r)
            score=.46*position+.34*closeness+.20*absolute
            records[i][j][v]=(score,pos,closeness,absolute,f.clip(delta/4))
    disagreement=any(len(a)>1 for a in groups.values())
    split=len(groups)>1 and len(anchors)>1
    out=[]
    for i,byquery in enumerate(records):
        value=0.;best=10**6;peak=absolute=lift=0.;coverage=0
        for views in byquery.values():
            coverage=max(coverage,len(views))
            xs=[t[0] for t in views.values()]
            value=max(value,.45*median(xs)+.35*max(xs)+.20*min(xs))
            for _,rank,g,a,l in views.values():
                best=min(best,rank)
                peak=max(peak,g);absolute=max(absolute,a);lift=max(lift,l)
        out.append((value,best,peak,absolute,lift,coverage))
    return out,anchors,cut,confident,disagreement,split,diffuse

def _clock(b):
    raw=b.get('date')
    if not raw:return None
    try:return datetime.fromisoformat(raw.replace('Z','+00:00'))
    except (TypeError,ValueError):return None

def prepare(desc):
    b=desc['blocks'];n=len(b)
    if any(i!=x['id'] or x['tokens']<0 for i,x in enumerate(b)):raise ValueError('block layout')
    evidence,anchors,cut,confident,disagree,split,diffuse=_signals(b)
    q=desc['query'].casefold()
    query=f.lexical(q)
    many=bool(f._LIST.search(q))
    chain=bool(f._CHAIN.search(q))
    inference=bool(_SUBJ.search(q))
    timed=bool(f._TIME.search(q))
    rank=[x['rank'] or n+120 for x in b]
    texts=[' '.join(str(x.get(k) or '') for k in ('user','assistant','other')).strip().casefold() for x in b]
    speaker=[];own=[];asks=[];terms=[];target=[]
    times=[_clock(x) for x in b]
    positions=defaultdict(list)
    for i,t in enumerate(texts):
        m=_NAME.match(t)
        tag=m[1].strip() if m else ''
        if tag in ('user','human','assistant','用户','助手'):tag=''
        body=t[m.end():] if m else t
        terms.append(f.lexical(body))
        speaker.append(tag)
        own.append(bool(_FIRST.search(body)))
        asks.append(body.endswith(('?','？')))
        target.append(bool((tag and tag in q) or (not tag and own[-1] and _FIRST.search(q))))
        texts[i]=body
        sid=b[i].get('session_id') or b[i].get('session')
        turn=b[i].get('turn')
        if sid and type(turn) is int:positions[sid,turn].append(i)
    freq=Counter(w for s in terms for w in s)
    idf={w:math.log1p(n/freq[w]) for w in sorted(query) if freq[w]}
    denom=sum(idf.values()) or 1.
    lex=[sum(idf[w] for w in sorted(s&query))/denom for s in terms]
    changes=[bool(f._CHANGE.search(t)) for t in texts]
    refs=[bool(f._REF.search(t) or _ACK.search(t)) for t in texts]
    jumps=[bool(_SHIFT.search(t)) for t in texts]
    head={i for i in range(n) if rank[i]<=2 or evidence[i][0]>=.71}|anchors
    easy=bool(confident and not(disagree or split or diffuse or many or chain or inference)
              and any(lex[i]>=.45 or (target[i] and own[i]) for i in head))
    risk=f.clip(.12+.26*many+.17*chain+.18*inference+.17*disagree+.28*split+.27*diffuse-.20*easy)
    # Directed near-turn dependencies. Preserve a reply to a direct question,
    # a correction, or the antecedent referenced by a short reply. Wider
    # neighborhoods depend on continuity of topic, speaker and elapsed time.
    bridge=[0.]*n;topic=[0.]*n;local=[0.]*n
    for (sid,t),group in positions.items():
        for step in range(1,10):
            for j in positions.get((sid,t+step),()):
                for i in group:
                    if times[i] and times[j]:
                        try: seconds=abs((times[j]-times[i]).total_seconds())
                        except TypeError: seconds=0.
                        if seconds>14400 and step>1:continue
                    else:seconds=0.
                    common=terms[i]&terms[j]
                    overlap=len(common)/math.sqrt((len(terms[i])+2)*(len(terms[j])+2))
                    shared=bool(common & query)
                    continuity=f.clip(.32+.38*shared+.2*(speaker[i]!=speaker[j])+.5*overlap)
                    if jumps[j] and not shared:continuity*=.25
                    strength=continuity*math.exp(-.31*(step-1)-seconds/4800)
                    dep=(asks[i] and not asks[j]) or refs[j] or changes[j]
                    for x,y in ((i,j),(j,i)):
                        mass=max(evidence[x][0],1/(1+.12*(rank[x]-1)))
                        local[y]=max(local[y],mass*strength)
                        if x in head and step<=2 and dep and not jumps[j]:
                            bridge[y]=max(bridge[y],(1. if step==1 else .46)*(.75+.25*mass))
    # Distant thematic recurrences use rare non-query words shared with
    # a reliable turn. Never use a session identifier as a semantic feature.
    for i,ts in enumerate(terms):
        for h in head:
            if i==h:continue
            shared=(ts&terms[h])-query
            rare=sum(math.log1p(n/freq[w]) for w in sorted(shared) if freq[w]<=max(3,n*.22))
            topic[i]=max(topic[i],min(1.,rare/math.sqrt(5+len(ts)+len(terms[h]))))
    result=[]
    for i,x in enumerate(b):
        strength,pos,peak,absolute,lift,coverage=evidence[i]
        voice=float(target[i])*(.45+.55*own[i])*(.65 if asks[i] else 1.)
        support=max(bridge[i],local[i],.8*topic[i])
        relevance=(.44*strength+.26/(1+.13*max(0,rank[i]-1))+.105*lex[i]
                   +.053*voice+.086*local[i]+.093*bridge[i]+.055*topic[i]
                   +.036*lift+.021*(timed and changes[i]))
        # Unobserved rows are not confident negatives. For aggressive modes
        # their relative rank, local links and language remain available.
        if not coverage: relevance+=.075
        lock=bool(x['protected'] or i in anchors or rank[i]<=1 or bridge[i]>=.98)
        result.append((lock,i in cut,rank[i],pos,peak,absolute,coverage,lex[i],support,
                       relevance,voice,changes[i],jumps[i]))
    return result,risk

def _pick(desc,state,mode,budget):
    data,risk=state
    level=MODES.index(mode)
    if not _num(budget) or budget<=0:raise ValueError('budget')
    b=desc['blocks']
    # The first five levels progressively relax the safety floors.
    # Later levels optimize budget rather than a nested subset. Never test a new source or refill the space after erasure.
    primary=(23,17,11,7,5,3,2,1)[level]
    head=primary+round(risk*(13,10,7,5,3,2,1,0)[level])
    perview=(14,10,7,4,3,2,1,1)[level]
    cutoff=(.113,.163,.219,.282,.354,.45,.59,2.)[level]*(1-.24*risk)
    slack=(1.,1.,1.,1.,1.,1.10,.89,1.)[level]
    target=budget*slack
    if 4<=level<=6:target*=.65+1.05*risk
    unit=median([max(1,x['tokens']) for x in b]) if b else 1
    candidates=[]
    for i,(lock,clip,rank,pos,peak,absolute,coverage,lex,near,val,voice,change,jump) in enumerate(data):
        if lock or rank<=head or pos<perview:continue
        if level<5 and (clip or coverage<3):continue
        if level<3 and (change or (voice>.4 and lex>0)):continue
        if level==0 and (voice or (risk>.72 and not jump)):continue
        if level<6 and (peak>(.08,.145,.25,.39,.56,.78)[level]
                or absolute>(.16,.26,.39,.56,.75,.9)[level]
                or lex>(0.,0.,.12,.25,.45,.75)[level]
                or near>(.06,.14,.26,.44,.66,.90)[level]):continue
        if val>=cutoff:continue
        cost=max(.42,min(5.,b[i]['tokens']/unit))
        candidates.append((val/cost**(.04+.045*level),i))
    tokens=desc['card_tokens']
    drop=[]
    for _,i in sorted(candidates):
        if tokens<=target or len(drop)>=len(b)-1:break
        drop.append(i)
        tokens-=b[i]['tokens']
    return {'drop':sorted(drop)}

def curve(desc,budgets=CURVE,modes=MODES,*,neural=None):
    if neural is not None:raise ValueError('captured three views only')
    state=prepare(desc)
    modes=tuple(modes)
    return {v:{m:_pick(desc,state,m,v) for m in modes} for v in budgets}

def decide_many(desc,modes=MODES,*,budget=800):
    return curve(desc,(budget,),modes)[budget]

def decide(desc,mode='p15_guard',*,budget=800):
    return decide_many(desc,(mode,),budget=budget)[mode]

