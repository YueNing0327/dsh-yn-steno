"""Student-only subtractive voting on a materialized V14 card."""
from pathlib import Path
import math,re
from . import learn15 as L
from . import context15 as X
from . import prior15 as P
from . import consensus15 as C

VERSION='fuse15.1'
MODES=('f15_all','f15_pair','f15_union','f15_major','f15_dense')
CORRECTION=re.compile(r'\b(?:actually|amend\w*|cancel\w*|correct(?:ed|ion)?|reschedul\w*|mistaken|wrong|changed?|instead|replaced?|updated?|not anymore|no longer|rather than|retract\w*)\b|更正|改为|改成|变更|不是|作废|撤回|取消|延期|推迟|修正|纠正|弄错|记错|不再|取代|过期|更新|改期|重新安排',re.I)
def load_model(folder):
    folder=Path(folder)
    return L.load_model(folder/'learn15.json'),X.load_model(folder/'context15.json')

def _tiers(n,decisions,modes):
    out=[len(modes)]*n
    for j,m in enumerate(modes):
        for i in decisions[m]['drop']:out[i]=min(out[i],j)
    return out

def _nested(records,safe):
    out={}
    for j,m in enumerate(C.MODES):
        cap=(1,2,5,12,len(records))[j]
        ids=[i for k,_,__,i in records if k<=j and i in safe]
        out[m]={'drop':sorted(ids[:cap])}
    return out

def bundle(model,desc,*,budget=800):
    blocks=desc['blocks'];n=len(blocks)
    groups=dict(fuse=MODES,learn=L.MODES,context=X.MODES,prior=P.MODES,consensus=C.MODES)
    if not n or not any(any(z is not None and z.get('main_logit') is not None for z in b.get('views15',())) for b in blocks):
        return {k:{m:{'drop':[]} for m in names} for k,names in groups.items()}
    qn=desc.get('n_query') or max((len(b.get('views15') or []) for b in blocks),default=0)
    state,cert=C.prepare(desc)
    data,complexity=state
    certificates={rec[-1]:rec[0] for rec in cert}
    prior={m:P._pick(desc,state,m,budget) for m in P.MODES}
    consensus=_nested(cert,set(prior['p15_safe']['drop']))
    learned=L.assess(model[0],desc)
    learn=L.decisions(model[0],learned)
    features,signals=X.design(desc['query'],blocks)
    context=X._policy(model[1],blocks,features,signals,X.MODES)
    ptier=_tiers(n,prior,P.MODES[:5])
    ltier=_tiers(n,learn,L.MODES)
    ctier=_tiers(n,context,X.MODES)
    records=[]
    for i,b in enumerate(blocks):
        lock,clip,rank,pos,peak,absolute,coverage,lex,near,value,voice,change,jump=data[i]
        if lock or clip or rank<=4 or not b.get('rank') or coverage<3 or learned[i]['protected']:continue
        caps=C._certify(b,qn)
        if caps is None:continue
        # No ambiguous evidence deletions: missing row, clipped any view, unique
        # query clue, correction, source date or a strong independent witness.
        text=' '.join(str(b.get(k) or '') for k in ('user','assistant','other'))
        x=features[i]
        if not text.strip() or CORRECTION.search(text) or x[14] or x[2] or (x[5] and x[1]):continue
        if x[9] and (x[1]>.08 or x[4]):continue
        z,keep,lift=caps
        if pos<2 or z>=3.5 or keep>.66 or peak>.65 or near>.72:continue
        votes=(ltier[i],ctier[i],ptier[i])
        strict=sum(t==0 for t in votes)
        quiet=sum(t<=1 for t in votes)
        mid=sum(t<=2 for t in votes)
        liberal=sum(t<=3 for t in votes)
        cert=certificates.get(i,5)
        # Relative and absolute evidence are vetoes, not independent votes.
        dark=cert<=4 and ptier[i]==0
        rare=cert<=2 and ptier[i]==0
        cold=(z<=-1.8 and keep<.14 and lift<3.3 and pos>=12 and not change and near<=.12
              and lex==0 and peak<.12 and rank>22+round(complexity*9) and not voice)
        weak=(z<-.15 and keep<.22 and lift<4.4 and pos>=8 and near<=.22 and lex<=.07
              and peak<.22 and rank>15+round(complexity*8) and not change and not (voice and lex))
        moderate=(z<1. and keep<.32 and pos>=5 and near<.36 and rank>10+round(complexity*6)
                  and peak<.4 and lex<=.18 and not (voice and lex))
        level=5
        if dark and strict==3:level=0
        elif rare or (cold and strict>=2 and mid==3):level=1
        elif dark or (cold and strict and mid>=2) or (weak and strict>=2 and quiet==3):level=2
        elif (weak and (strict or quiet>=2) and mid>=2) or (moderate and strict>=2 and mid==3):level=3
        elif (liberal>=2 and mid and rank>7 and pos>=3) or (moderate and mid>=2):level=4
        if level==5:continue
        risk=(learned[i]['risk']+.48*value+.10*near+.19*peak+.05*lex+.09*keep+
              .036*ctier[i]+.023*ptier[i]+.016*ltier[i]+.02*max(0.,lift-2))
        records.append((level,risk,-rank,i))
    result={}
    for level,mode in enumerate(MODES):
        # Frozen card: never insert, promote, edit or replace a block.
        cost_power=(.0,.10,.20,.32,.53)[level]
        order=sorted((tier,risk/max(1.,blocks[i]['tokens'])**cost_power,neg,i)
                     for tier,risk,neg,i in records if tier<=level)
        cap=(max(1,n//15),max(2,n//7),max(4,n//3),max(6,n//2),max(0,n-1))[level]
        remaining=desc['card_tokens']
        ids=[]
        for tier,_,__,i in order:
            if len(ids)>=cap or remaining<=budget or len(ids)>=n-1:break
            ids.append(i);remaining-=blocks[i]['tokens']
        result[mode]={'drop':sorted(ids)}
    return dict(fuse=result,learn=learn,context=context,prior=prior,consensus=consensus)

def policies(model,desc,modes=MODES,*,budget=800):
    choices=bundle(model,desc,budget=budget)['fuse']
    return {mode:choices[mode] for mode in modes}
def policy(model,desc,mode='f15_all',*,budget=800):
    return policies(model,desc,(mode,),budget=budget)[mode]

