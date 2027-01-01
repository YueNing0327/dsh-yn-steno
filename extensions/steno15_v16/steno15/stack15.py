"""Additive operating points on the same observed student card. No restored content."""
from . import risk15 as R
from collections import defaultdict
F=R.F
X=F.X
load_model=R.load_model
VERSION='stack15.1'
MODES=('s15_union','s15_triple','s15_void','s15_020','s15_024','s15_031','s15_cover')
# See calibrate_stack.py. Marginal one-sided Wilson 95% cutpoints of the original
# support group calibration, not performance guarantees for the resulting unions.
T20=-3.5730681646809535
T24=-3.5336327683957482
T31=-3.1341458730339737

def decide_from_bundle(model,desc,choices,modes=MODES):
    blocks=desc['blocks'];n=len(blocks)
    def drop(k,m):return set(choices[k][m]['drop'])
    union=drop('context','ctx_guard')|drop('learn','safe')|drop('prior','p15_safe')|drop('fuse','f15_major')
    result={key:set(union) for key in modes}
    if set(modes)-set(MODES):raise ValueError('stack mode')
    if any(not 0<=i<n or blocks[i]['protected'] for i in union):
        raise ValueError('invalid deletion')
    gap=drop('context','ctx_mid')-union
    if gap and set(modes)!={'s15_union'}:
        qn,head=R._coverage(desc)
        learn=drop('learn','balanced');prior=drop('prior','p15_light')
        weak=drop('learn','strict')|drop('prior','p15_guard')
        loc=defaultdict(list)
        for i,b in enumerate(blocks):
            session=b.get('session_id') or b.get('session')
            if session and type(b.get('turn')) is int:loc[session,b['turn']].append(i)
        xs,signals=X.design(desc['query'],blocks)
        joint=model[1]['joint']
        if joint['thresholds'][1:3]!=[-3.6178678269801363,-2.7836431003457975]:
            raise ValueError('calibration mismatch')
        for i in sorted(gap):
            b=blocks[i];x=xs[i];s=signals[i]
            caps=F.C._certify(b,qn)
            if not s or s[3] or caps is None or i in head or b.get('protected') or (b.get('rank') or 0)<=8:continue
            if x[2] or x[5] or x[14]:continue
            text=' '.join(str(b.get(k) or '') for k in ('user','assistant','other'))
            if not text.strip() or F.CORRECTION.search(text):continue
            peak,p,lift=caps
            if peak>1.5 or p>.4:continue
            val=X.score(joint,x)+1e-8
            both=i in learn and i in prior
            either=i in learn or i in prior
            # Context projections only count actual physical neighbors;
            # an absent neighbor cannot act as a negative vote.
            session=b.get('session_id') or b.get('session')
            turn=b.get('turn')
            neighbors=[]
            if session and type(turn) is int:
                for delta in (-2,-1,1,2):neighbors.extend(loc.get((session,turn+delta),()))
            isolated=(len(neighbors)>=2 and not x[0] and peak<0 and p<.2 and lift<3 and
                      all(j not in head and signals[j] and not signals[j][3] and
                          signals[j][0]<0 and signals[j][1]<0 and signals[j][2]<.2 and not xs[j][0]
                          for j in neighbors))
            extra={'s15_triple':both,'s15_void':isolated,
                   's15_020':val<=T20,'s15_024':val<=T24,
                   's15_031':val<=T31 and (either or isolated or val<=T24),
                   's15_cover':val<=T31 or both or isolated or i in weak}
            for tag,ok in extra.items():
                if tag in result and ok:result[tag].add(i)
    if n and any(len(ids)>=n for ids in result.values()):raise ValueError('empty card')
    return {tag:{'drop':sorted(ids)} for tag,ids in result.items()}

def bundle(model,desc,*,budget=800):
    choices=R.bundle(model,desc,budget=budget)
    choices['stack']=decide_from_bundle(model,desc,choices)
    return choices
def policies(model,desc,modes=MODES,*,budget=800):
    choices=R.bundle(model,desc,budget=budget)
    return decide_from_bundle(model,desc,choices,modes)
def policy(model,desc,mode='s15_union',*,budget=800):
    return policies(model,desc,(mode,),budget=budget)[mode]

