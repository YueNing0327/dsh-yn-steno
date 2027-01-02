"""Nested conservative evidence deletion, a strict filter on frozen p15_safe."""
import math
from . import prior15 as p

VERSION='consensus.15.1'
MODES=AVAILABLE=('c15_rare','c15_far','c15_dark','c15_tail','c15_clear')
CURVE=(800,)

def _certify(b,count):
    # Fail closed for absent queries, partial views, or clipped evidence.
    rows=b.get('views15') or ()
    if not b['rank'] or len(rows)!=count or not count:return None
    maxlogit=-math.inf; maxkeep=0.; delta=0.
    for r in rows:
        if not r:return None
        for v in p.VIEWS:
            a,pr,z,cut,c,cc=(r.get(v+'_'+k) for k in p.KEYS)
            if any(k is None for k in (a,pr,z)) or cut is not False or cc:return None
            if c is None:c=z
            maxlogit=max(maxlogit,z,a,c)
            maxkeep=max(maxkeep,pr)
            delta=max(delta,c-z)
    return maxlogit,maxkeep,delta

def prepare(desc):
    state=p.prepare(desc)
    data,risk=state
    blocks=desc['blocks']
    count=max((len(b.get('views15') or ()) for b in blocks),default=0)
    records=[]
    for i,b in enumerate(blocks):
        _,_,rank,pos,peak,absolute,_,lex,near,value,voice,change,_=data[i]
        if lex or voice or change or b['protected']:continue
        caps=_certify(b,count)
        if caps is None:continue
        a,pr,d=caps
        # Stop at the first tier where every test is negative. An individual
        # subquery or view has veto power, never averaged away by other views.
        for j in range(len(MODES)):
            if (rank<=(56,46,36,30,24)[j]+round(risk*(15,14,13,12,11)[j])
                   or pos<(26,22,19,16,14)[j] or risk>(.48,.57,.63,.69,.73)[j]
                   or a>(-5.,-4.,-3.,-2.,-1.)[j] or pr>(.04,.08,.13,.19,.31)[j]
                   or d>(1.,1.6,2.2,3.2,4.5)[j] or peak>(.016,.026,.042,.062,.08)[j]
                   or near>(.018,.028,.038,.048,.06)[j] or value>(.062,.072,.086,.10,.113)[j]):
                continue
            records.append((j,value+.25*peak+.20*absolute+.22*near+.05*pr,-rank,i))
            break
    return state,sorted(records)

def curve(desc,budgets=CURVE,modes=MODES,*,neural=None):
    if neural is not None:raise ValueError('only captured three-view scores')
    modes=tuple(modes)
    state,records=prepare(desc)
    result={}
    for budget in budgets:
        safe=set(p._pick(desc,state,'p15_safe',budget)['drop'])
        choices={}
        for m in modes:
            level=MODES.index(m)
            cap=(1,2,5,12,len(records))[level]
            ids=[i for tier,_,__,i in records if tier<=level and i in safe]
            choices[m]={'drop':sorted(ids[:cap])}
        result[budget]=choices
    return result

def decide_many(desc,modes=MODES,*,budget=800):
    return curve(desc,(budget,),modes)[budget]

def decide(desc,mode='c15_dark',*,budget=800):
    return decide_many(desc,(mode,),budget=budget)[mode]

