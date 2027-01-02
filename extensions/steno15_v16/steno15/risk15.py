"""Conservative votes over frozen student decisions. Risk values are priorities, not OOD guarantees."""
import re, math
from collections import Counter,defaultdict
from . import fuse15 as F
load_model=F.load_model
VERSION='risk15.1'
MODES=('r15_proof','r15_seed','r15_bound','r15_quorum','r15_pool','r15_2164','r15_budget')
# Each calibration count is a *group* losing support, not a token or row.
# learn15 validation.json/calibration; context15 history_out.json/leave-history-out.
def _upper(k,n):
    p=k/n;z=1.645
    return (p+z*z/(2*n)+z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
LU=tuple(_upper(k,739) for k in (0,1,6,37,118))+(1.,)
CU=tuple(_upper(k,376) for k in (1,2,8,25,63))+(1.,)
FACT=re.compile(r'\b(?:[A-Z][a-z]{2,}|[A-Z]{2,}|\d+(?:[:/.-]\d+)*)\b|\d+[日月年点号次岁元]|[《“][^”》]{1,28}[”》]')
TURN=re.compile(r"\b(?:yes|no|actually|instead|that|this|him|her|those|she|he|they|it|them|did|mine|my|also|we|because)\b|我|他|她|它|而是|这个|那次|因为|也是|并非|后来",re.I)

def _coverage(desc):
    blocks=desc['blocks'];qn=desc.get('n_query') or max((len(b.get('views15') or ()) for b in blocks),default=0)
    sentinels=set()
    for q in range(qn):
        for k in ('raw','main_rank_logits','memory_rank_logits','lora_rank_logits'):
            one=[]
            for i,b in enumerate(blocks):
                rows=b.get('views15') or ()
                if q<len(rows) and rows[q] and rows[q].get(k) is not None:
                    one.append((-rows[q][k],i))
            sentinels.update(i for _,i in sorted(one)[:2])
    return qn,sentinels

def _records(desc,bundle):
    blocks=desc['blocks'];n=len(blocks)
    if not n:return []
    qn,head=_coverage(desc)
    if not qn:return []
    tiers=lambda key,names:F._tiers(n,bundle[key],names)
    l,c,p=tiers('learn',F.L.MODES),tiers('context',F.X.MODES),tiers('prior',F.P.MODES[:5])
    cert=tiers('consensus',F.C.MODES)
    q=F.X.terms(desc['query'])
    texts=[];bags=[];loc=defaultdict(list)
    for i,b in enumerate(blocks):
        txt=' '.join(str(b.get(k) or '') for k in ('user','assistant','other')).strip()
        texts.append(txt)
        bags.append(F.X.terms(txt))
        sid=b.get('session_id') or b.get('session')
        if sid and type(b.get('turn')) is int:loc[sid,b['turn']].append(i)
        if 0<b.get('rank',0)<=4:head.add(i)
    freq=Counter(w for words in bags for w in words)
    anchors=set().union(*(bags[i] for i in head))-q
    records=[]
    for i,b in enumerate(blocks):
        rank=b.get('rank') or 0
        if i in head or b.get('protected') or rank<=4 or not texts[i]:continue
        caps=F.C._certify(b,qn)
        if caps is None:continue
        if any(row.get('raw') is None or any(row.get(v+'_context_logit') is not None and row.get(v+'_context_cut') is not False for v in F.P.VIEWS) for row in b['views15']):continue
        peak,prob,lift=caps
        if peak>=3.5 or prob>.6:continue
        text=texts[i]
        if F.CORRECTION.search(text):continue
        common=q&bags[i]
        if any(freq[w]<=2 or w.isdigit() for w in common):continue
        scarce=any(freq[w]<=3 for w in bags[i]&anchors)
        facts=set().union(*(F.X.terms(t) for t in FACT.findall(text)))
        facts={w for w in facts if freq[w]<=2}
        special=any(w.isdigit() or w in common or w in anchors for w in facts)
        if scarce or special or len(facts)>=2:continue
        adjacent=False
        sid=b.get('session_id') or b.get('session')
        t=b.get('turn')
        if sid and type(t) is int:
            for j in loc.get((sid,t-1),[])+loc.get((sid,t+1),[]):
                if j in head or (0<blocks[j].get('rank',0)<=10 and (TURN.search(text) or '?' in texts[j] or '？' in texts[j])):
                    adjacent=True
        if adjacent:continue
        a,x,h=l[i],c[i],p[i]
        votes=(a,x,h)
        safe=sum(t==0 for t in votes)
        guard=sum(t<=1 for t in votes)
        mild=sum(t<=2 for t in votes)
        low=sum(t<=3 for t in votes)
        # Model vote reliability uses the worst participating learned model;
        # the rank prior is not an independently calibrated classifier.
        costs=[u for t,u in ((a,LU[a]),(x,CU[x])) if t<=2]
        bound=max(costs) if costs else 1.
        risk=bound*(1+int(bool(common))+.4*int(bool(facts))+.5*(qn>1)+.22*max(0.,lift))
        risk+=.025*prob+.012*F.X.sig(peak)+.003*(3-guard)+.001*max(votes)
        protect=bool(common or F.P.f._CHANGE.search(text))
        signal=peak<0 and prob<.2 and not protect
        negative=signal and lift<=3 and rank>18 and not facts
        core=negative and ((safe>=2 and mild==3) or (cert[i]<=2 and guard>=2))
        seed=core or (safe and (signal or (a==0 and peak<.5) or cert[i]<=4))
        bounded=seed or (negative and guard>=2 and bound<=CU[1] and risk<.036)
        quorum=bounded or (signal and guard>=2 and mild==3 and rank>12)
        pool=quorum or (guard>=2 and peak<1. and prob<.28 and rank>11) or (negative and mild==3)
        broad=pool or (rank>8 and peak<1.75 and prob<.4 and (guard>=1 or (mild>=2 and low==3)))
        budget=broad or (rank>5 and low>=2 and mild>=1)
        flags=(core,seed,bounded,quorum,pool,broad,budget)
        if not any(flags):continue
        records.append((flags.index(True),risk,i))
    return records

def decide_from_bundle(desc,choices,modes=MODES,*,budget=800):
    records=_records(desc,choices)
    blocks=desc['blocks']
    result={}
    for m in modes:
        j=MODES.index(m);remaining=desc['card_tokens']
        exponent=(.20,.22,.26,.30,.35,.48,.60)[j]
        priority=sorted((t,r/max(1,blocks[i]['tokens'])**exponent,i) for t,r,i in records if t<=j)
        ids=[]
        for _,risk,i in priority:
            if remaining<=budget or len(ids)>=len(blocks)-1:break
            ids.append(i);remaining-=blocks[i]['tokens']
        result[m]={'drop':sorted(ids)}
    return result

def bundle(model,desc,*,budget=800):
    old=F.bundle(model,desc,budget=budget)
    old['risk']=decide_from_bundle(desc,old,budget=budget)
    return old
def policies(model,desc,modes=MODES,*,budget=800):
    return decide_from_bundle(desc,F.bundle(model,desc,budget=budget),modes,budget=budget)
def policy(model,desc,mode='r15_seed',*,budget=800):
    return policies(model,desc,(mode,),budget=budget)[mode]

