"""V15 whole-block PU model. Stdlib inference; caller checks artifact hash."""
import json,math,re
from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
VERSION='context15.1'
MODES=('ctx_safe','ctx_guard','ctx_mid','ctx_light','ctx_tight')
WORD=re.compile(r"[a-zA-ZÀ-ÖØ-öø-ÿ]+|\d+|[\u3400-\u9fff]+")
PEER=re.compile(r"^\s*(?:\[[^\]\n]{1,48}\]\s*)?([^\W\d_][\w .'-]{0,30})\s*[:：]\s*")
NAMES_RX=re.compile(r"\b[A-Z][a-zA-ZÀ-ÖØ-öø-ÿ]{1,22}\b")
TIME=re.compile(r"\b(?:when|date|currently|today|tomorrow|yesterday|earlier|later|ago|before|after|last|first|week|recently|now|months?|years?|until|since|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|\d{1,4}[-/.年月:]\d|最近|昨天|之前|日期|什么时候|哪天|更早|现在|后来",re.I)
REL=re.compile(r"\b(?:but|because|so|instead|cancel\w*|chang\w*|not|never|still|except|only|if|actually|update\w*|wrong|no|correct\w*)\b|n['’]t\b|因为|所以|但是|并不|纠正|改为|取消|没有|不是|只有|除外",re.I)
LIST=re.compile(r"\b(?:all|each|every|many|list|multiple|several|both|different|which|who|what else|compare|how often|why|how did|relationship|between)\b|多少|全部|哪些|几次|对比|区别|关系|为何|为什么",re.I)
REF=re.compile(r"^\W*(?:\b(?:that|this|those|i|he|she|they|yes|yeah|no|it|exactly|right|maybe|of course|then|sure)\b|没错|是的|因为|他|她|它|这|那)",re.I)
STOP=set('a the i an to was is are were have had has having that it how his her where when many how did do does there most likely this much of for as he she they my our not and or in on about at by with these those your me their them its what which who why while whether can could would will from you been into if all any any other before after between person some than then also may tell us we has get got want say said ever user assistant human'.split())
CH=set('你我们他她它的了有是个这那和吗在哪什么')
def check(x,msg):
    if not x:raise ValueError(msg)
def terms(text):
    out=set()
    for w in WORD.findall(text.casefold()):
        if w in STOP:continue
        if '\u3400'<=w[0]<='\u9fff':
            if len(w)==1 and w not in CH:out.add(w)
            for j in range(len(w)-1):
                if w[j] not in CH or w[j+1] not in CH:out.add(w[j:j+2])
        else:
            if len(w)>4 and w.endswith('s') and not w.endswith(('ss','is','us')):w=w[:-1]
            out.add(w)
    return frozenset(out)
def parse(text):
    m=PEER.match(text)
    body=text[m.end():] if m else text
    speaker=terms(m.group(1)) if m else frozenset()
    return (terms(body),speaker,bool(TIME.search(body)),bool(REL.search(body)),
            bool(REF.search(body)),bool('?' in body or '？' in body))
def views(b):
    scores=[];cut=False
    for row in b.get('views15') or [b.get('views')]:
        if row is None:continue
        l,r,p=(row.get('main_'+f) for f in ('logit','rank_logits','keep_prob'))
        if l is None and r is None and p is None:continue
        check(all(type(x) in (int,float) and math.isfinite(x) for x in (l,r,p)) and 0<=p<=1,'invalid student view')
        cut=cut or bool(row.get('main_cut'))
        scores.append((l,r,p))
    if not scores:return None
    return (*map(max,zip(*scores)),cut)
def sig(x):return 1/(1+math.exp(-max(-40,min(40,x))))
NAMES=('query_fraction','rarity','unique','name','speaker','number','coverage_precision',
       'named_overlap','when','temporal_match','change','ref','question','multi',
       'own_day','day_overlap','neighbor_lex','adjacent_add','alt_similarity','speaker_switch',
       'raw','rank','keep','correction','distance','head','neighbor_sem','day_sem','topic_sem')
NS=20
def design(query,blocks):
    n=len(blocks)
    if not n:return [],[]
    q=terms(query);names=terms(' '.join(NAMES_RX.findall(query)))
    timed=bool(TIME.search(query));multi=bool(LIST.search(query))
    days=defaultdict(list);turns=defaultdict(list);features=[];signals=[];word_docs=defaultdict(list)
    for i,b in enumerate(blocks):
        date=(b.get('date') or '')[:10];sid=b.get('session_id') or b.get('session')
        t=b.get('turn')
        if date:days[date].append(i)
        if sid and type(t)==int:turns[(sid,t)].append(i)
        text='\n'.join(z for z in (b.get('user'),b.get('assistant'),b.get('other')) if z)
        bag,who,when,change,ref,ask=parse(text)
        h=(bag|who)&q
        for w in h:word_docs[w].append(i)
        features.append((bag,who,when,change,ref,ask,h,date,sid,t))
        signals.append(views(b))
    weights={w:math.log((n+1)/(len(v)+.5))+.1 for w,v in word_docs.items()}
    total=sum(weights[w] for w in sorted(weights)) or 1.
    overlap=[sum(weights[w] for w in sorted(v[6]))/total for v in features]
    sem=[.55*x[2]+.45*sig(x[1]) if x else 0. for x in signals]
    leaders=sorted((x[1],i) for i,x in enumerate(signals) if x)
    peak=leaders[-1][0] if leaders else 0.
    rank={i:bisect_left(neg,-s) for neg in [[-x for x,_ in reversed(leaders)]] for s,i in leaders}
    by_day={d:(sorted(ids,key=overlap.__getitem__,reverse=True)[:2],
               sorted(ids,key=sem.__getitem__,reverse=True)[:2]) for d,ids in days.items()}
    out=[]
    for i,(bag,who,when,change,ref,ask,h,date,sid,t) in enumerate(features):
        adj=[]
        if sid and type(t)==int:
            adj.extend(turns.get((sid,t-1),()))
            adj.extend(turns.get((sid,t+1),()))
        h2=adjlex=adjsem=switch=0
        for j in adj:
            adjlex=max(adjlex,overlap[j]);adjsem=max(adjsem,sem[j]);h2=max(h2,len(features[j][6]-h))
            if who and features[j][1] and who!=features[j][1]:switch=1
        do=ds=0.
        if date:
            ox,sx=by_day[date]
            do=next((overlap[j] for j in ox if i!=j),0.)
            ds=next((sem[j] for j in sx if i!=j),0.)
        best=sim=0.
        for w in sorted(h):
            others=word_docs[w]
            if len(others)>18:continue
            for j in others:
                if i==j:continue
                best=max(best,sem[j])
                b2=features[j][0]
                sim=max(sim,len(bag&b2)/max(1,len(bag|b2)))
        vals=[len(h)/max(1,len(q)),overlap[i],sum(len(word_docs[w])<=2 for w in h),len(names&h),
              bool(who&q),any(w.isdigit() for w in h),len(h)/max(1,len(bag)),bool(names&bag),
              when,timed and when,change,ref,ask,multi,bool(date and date in query),do,adjlex,h2,sim,switch]
        x=signals[i]
        if x:
            l,r,p,cut=x
            vals.extend((l,r,p,r-l,r-peak,1/(1+rank[i]),adjsem,ds,best))
        else:vals.extend([0.]*(len(NAMES)-NS))
        out.append(vals)
    return out,signals
def score(model,x):
    cuts=model['cuts'];z=[bisect_left(c,v) for c,v in zip(cuts,x)]
    return sum(w[z[i]*(len(cuts[j])+1)+z[j]] if j>=0 else w[z[i]] for i,j,w in model['terms'])
def load_model(path):
    m=json.loads(Path(path).read_bytes())
    check(m['version']==VERSION and m['names']==list(NAMES),'context model mismatch')
    for key,width in [('joint',len(NAMES)),('lex',NS)]:
        network=m[key];cuts=network['cuts']
        check(len(cuts)==width and all(sorted(set(c))==c and all(math.isfinite(v) for v in c) for c in cuts),'bad knots')
        for i,j,w in network['terms']:
            check(0<=i<width and -1<=j<width,'bad feature')
            check(len(w)==(len(cuts[i])+1)*(1 if j<0 else len(cuts[j])+1) and all(math.isfinite(v) for v in w),'bad term')
        t=network['thresholds']
        check(len(t)==len(MODES) and sorted(t)==t and all(math.isfinite(v) for v in t),'bad cutoffs')
    return m
def _policy(model,blocks,xs,signals,modes):
    levels=[]
    for b,x,s in zip(blocks,xs,signals):
        if b['protected'] or (s and s[3]):levels.append(len(MODES));continue
        r=b.get('rank') or 0
        net=model['joint' if s else 'lex']
        value=score(net,x)
        # Unscored candidates have only lexical evidence; avoid deleting them in conservative modes.
        level=bisect_left(net['thresholds'],value+1e-8)
        if not s:level=max(level,2)
        if r>0:
            level=max(level,sum(r<=t for t in (12,8,5,2,1)))
        if x[14] or (x[5] and x[2]):level=max(level,3)
        levels.append(level)
    if levels and max(levels)<len(MODES):
        top=max(range(len(blocks)),key=lambda i:score(model['joint' if signals[i] else 'lex'],xs[i]))
        levels[top]=len(MODES)
    return {m:{'drop':[i for i,u in enumerate(levels) if u<=MODES.index(m)]} for m in modes}
def decide_many(model,desc,modes=MODES):
    modes=tuple(modes)
    check(all(m in MODES for m in modes),'unknown context mode')
    b=desc['blocks'];check(all(z['id']==i for i,z in enumerate(b)),'visible index drift')
    x,s=design(desc['query'],b)
    return _policy(model,b,x,s,modes)
def decide(model,desc,mode='ctx_safe'):
    return decide_many(model,desc,(mode,))[mode]

