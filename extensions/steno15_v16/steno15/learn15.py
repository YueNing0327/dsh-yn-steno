"""Whole-block risk model with separate calibration; only stdlib and NumPy."""
import json,math,re,unicodedata
from pathlib import Path
import numpy as np
VERSION='learn15.1'
MODES=('safe','strict','balanced','dense','compact')
WORD=re.compile(r"[a-z\u00c0-\u024f]+|\d+|[\u3400-\u9fff]+")
STAMP=re.compile(r'^\s*\[[0-9T:.+\- Z]+\]\s*')
ROLE=re.compile(r'^(?:user|assistant|human|dialogue)\s*[:：]\s*',re.I)
STOP=set('the is it are me on by at were when what she he they do did as with in why to from a has him her then and there for of would how that was you an'.split())
PRO=re.compile(r"\b(?:this|that|him|it|those|she|he|they|them|we|yes|no|yep)\b|[他她它这那]|当时|后来|没错|是的")
def norm(x):return STAMP.sub('',unicodedata.normalize('NFKC',x).casefold())
def terms(text):
    out=set()
    for w in WORD.findall(text):
        if '\u3400'<=w[0]<='\u9fff':
            out.update(w[j:j+2] for j in range(len(w)-1))
        elif w not in STOP:out.add(w)
    return out
def lexical(q,d):
    q=norm(q);d=ROLE.sub('',norm(d))
    a=terms(q);b=terms(d);hit=a&b
    return [len(hit)/max(1,len(a)),len(hit)/math.sqrt(max(1,len(a)*len(b))),math.log1p(len(d))*.3,
            int(any(w.isdigit() for w in hit)),int(bool(PRO.search(d[:80]))),int(len(hit)==0)]
def _check(ok,x):
    if not ok:raise ValueError(x)
def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))
def design(z,x):
    z=np.clip(z,-14,14)
    return np.column_stack([z/4,np.minimum(z+3,0)/4,np.maximum(z-1,0)/4,x])
def stack(u,raw,rank,p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.column_stack((np.clip(u,-10,10)/3,np.clip(raw,-14,14)/4,
                            np.clip(rank,-16,16)/4,np.log(p/(1-p))/4))
def lin(m,x):
    return x@np.array(m['w'])+m['b']
def predict(model,features,raw,rank,p):
    u=lin(model['level1'],design(raw,features))
    return sigmoid(lin(model['level2'],stack(u,raw,rank,p)))
def load_model(path):
    m=json.loads(Path(path).read_bytes())
    _check(m['version']==VERSION,'selector version')
    for key,n in (('level1',9),('level2',4)):
        co=np.array(m[key]['w'])
        _check(co.shape==(n,) and np.isfinite(co).all() and math.isfinite(m[key]['b']),'selector weights')
        _check((co[:3 if key=='level1' else n]>=0).all(),'nonmonotone model')
    values=[m['cutoffs'][k] for k in MODES]
    _check(all(0<=v<=1 for v in values) and values==sorted(values),'thresholds')
    return m

_KEYS=('rank_logits','keep_prob','logit','cut','context_logit','context_cut')
_PREFIX=('main_','memory_','lora_')
_ALLOWED={'raw'}|{prefix+k for prefix in _PREFIX for k in _KEYS}
def _read(row):
    if row is None:return None
    _check(set(row)<=_ALLOWED,'unknown scoring source')
    result=[]
    for prefix in _PREFIX:
        raw,rank,prob=[row.get(prefix+k) for k in ('logit','rank_logits','keep_prob')]
        if any(x is None for x in (raw,rank,prob)):return None
        _check(all(math.isfinite(x) for x in (raw,rank,prob)) and 0<=prob<=1,'invalid scores')
        if row.get(prefix+'cut') is not False:return None
        ctx=row.get(prefix+'context_logit')
        if ctx is not None:
            _check(math.isfinite(ctx),'invalid context')
            if row.get(prefix+'context_cut') is not False:return None
        result.append((raw,rank,prob,ctx))
    return result
def _group(block):
    return (block.get('session_id') or block.get('session') or block.get('date') or '')
def assess(model,desc):
    """Score actual blocks. Missing coverage never constitutes a negative vote."""
    blocks=desc['blocks'];n=len(blocks)
    if not n:return []
    q=desc['query']
    lexical_rows=[];scores=[];indices=[];ctx=[]
    valid=np.zeros(n,bool);locked=np.zeros(n,bool)
    ranks=np.zeros(n,int);token=np.zeros(n,float)
    for i,b in enumerate(blocks):
        _check(type(b['id']) is int and b['id']==i,'unknown visible ID')
        ranks[i]=int(b.get('rank') or 0);token[i]=max(1,float(b.get('tokens') or 1))
        locked[i]=bool(b.get('protected')) or ranks[i]<=0
        if locked[i]:continue
        rows=b.get('views15') or []
        substantive=[_read(row) for row in rows if row is not None]
        if not substantive or any(view is None for view in substantive):continue
        body=' '.join(str(b.get(k) or '') for k in ('user','assistant','other')).strip()
        if not body:continue
        f=lexical(q,body)
        valid[i]=True
        for row in substantive:
            for z,rank,keep,c in row:
                lexical_rows.append(f);scores.append((z,rank,keep));indices.append(i)
                ctx.append((c if c is not None else -50.))
    locked|=~valid
    p=np.zeros(n);veto=np.zeros(n);context=np.zeros(n)
    if indices:
        z,rank,keep=np.asarray(scores,float).T
        pred=predict(model,np.asarray(lexical_rows),z,rank,keep)
        ids=np.asarray(indices)
        # Only the original prompt is calibrated. Alternative views can
        # raise risk, never cancel it. Max over subqueries protects complements.
        np.maximum.at(p,ids[::3],pred[::3])
        np.maximum.at(veto,ids,pred)
        high=sigmoid((np.array(ctx)-2.)/1.6)
        np.maximum.at(context,ids,high)
    head=np.exp(-np.maximum(0.,ranks-1)/8.)
    neighbor=np.zeros(n)
    loc={}
    for i,b in enumerate(blocks):
        if _group(b) and type(b.get('turn')) is int:
            loc[(_group(b),b['turn'])]=i
    for (group,t),i in loc.items():
        for d in (-2,-1,1,2):
            j=loc.get((group,t+d))
            if j is not None and valid[j]:
                neighbor[i]=max(neighbor[i],max(veto[j],head[j])/abs(d))
    risk=np.maximum.reduce((veto,.15*context,.19*head,.12*neighbor))
    dense=np.maximum.reduce((p,.72*veto,.10*context,.21*head,.09*neighbor))
    for x in (risk,dense,p):x[locked]=1.
    return [dict(id=i,rank=int(ranks[i]),tokens=float(token[i]),probability=float(p[i]),risk=float(risk[i]),
                 dense_risk=float(dense[i]),protected=bool(locked[i])) for i in range(n)]

# rank floor, maximum deleted fraction of body tokens, cost exponent
_PARAMETERS={'safe':(18,.28,.28),'strict':(14,.48,.37),'balanced':(9,.67,.48),
             'dense':(5,.81,.58),'compact':(3,.91,.65)}
def decisions(model,assessed,modes=MODES):
    result={}
    for mode in modes:
        floor,fraction,exponent=_PARAMETERS[mode]
        threshold=model['cutoffs'][mode]
        key='risk' if mode in ('safe','strict','balanced') else 'dense_risk'
        eligible=[b for b in assessed if not b['protected'] and b['rank']>floor and b[key]<threshold]
        budget=sum(b['tokens'] for b in assessed)*fraction
        drop=[]
        for b in sorted(eligible,key=lambda b:(b[key]/b['tokens']**exponent,-b['rank'],b['id'])):
            if b['tokens']<=budget:
                drop.append(b['id']);budget-=b['tokens']
        result[mode]={'drop':sorted(drop)}
    return result
def policies(model,desc,modes=MODES):
    return decisions(model,assess(model,desc),modes)
def policy(model,desc,mode='safe'):
    return policies(model,desc,(mode,))[mode]

