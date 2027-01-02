"""Blind card allocation using only the deployed student and visible source content.
No old prediction loader, no model calls. No sentence rewriting or assistant truncation.
"""
from __future__ import annotations
import math, re
from collections import Counter,defaultdict
from statistics import median
from dataclasses import dataclass

VERSION='student-card.11.1'
MODES=('topk','frontier')
AVAILABLE=MODES+('paced','recall')
CURVE=(500,650,750,820,1000,1400,2000,3000,4500)
_KEYS=frozenset(('rank_logits','keep_prob','logit','cut','context_logit','context_cut'))
_LIST=re.compile(r'(?i)\b(?:all|both|total|each|every|multiple|different|various|how many|how often|examples|events|timeline|list|several|hobbies|plans|places|activities|ways|throughout|changes|summari\w*)\b|多少|总共|每[天次个月]|所有|哪些|几次|列出|分别|经历|总结|汇总|变化')
_CHAIN=re.compile(r'(?i)\b(?:between|compare\w*|relationship|before|after|until|how long|how did|why|from .+ to |consequence\w*|cause\w*|reason\w*|and (?:where|why|what|how|who|when))\b|关系|之间|对比|相隔|多久|原由|为何|为什么|如何|导致|之前|之后|影响|从.+到')
_TIME=re.compile(r'(?i)\b(?:latest|recent\w*|currently|now|first|last|when|date|day|weeks?|months?|years?|previous\w*|changed?|updated?|originally)\b|\d{4}|最[近后早新]|现在|何时|日期|以前|后来|当时|原先|几点|什么时候|哪[周年月天]')
_CHANGE=re.compile(r"(?i)\b(?:no|not|never|instead|except|only|unless|previously|because|cause\w*|change\w*|updated?|cancel\w*|used to|now|before|after|reschedul\w*)\b|n['’]t\b|[不未没否]|因为|后来|原先|取消|改[成为]|更正|之后|之前|所以|导致")
_REF=re.compile(r'(?i)^\W*(?:\b(?:he|she|it|they|yes|no|this|that|those|these|but|also|why|then|there|instead|because)\b|它|他|她|这|那|然后|因为|所以|之前|之后|而且|没错)')
_WORD=re.compile(r"\d+(?:[-./]\d+)*|[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['’][sS])?|[\u3400-\u9fff]+")
_STOP=set('a an in of at it its the me are have how much many detail about question name i he she her him his or with now do did does is was were what who where when why on to for by this that their they we you my from and as tell your during there can could will would before after please which has any all had time be'.split())
_STOP2=set('我你他她它是的了有和在也与都去')
def lexical(text):
    bag=set()
    for w in _WORD.findall(text.casefold()):
        if w in _STOP:continue
        if '\u3400'<=w[0]<='\u9fff' and len(w)>=2:
            for j in range(len(w)-1):
                if w[j] not in _STOP2 or w[j+1] not in _STOP2:bag.add(w[j:j+2])
        else:
            w=w.removesuffix("'s").removesuffix('’s')
            if len(w)>4 and w.endswith('s') and not w.endswith(('ss','is','us')):w=w[:-1]
            bag.add(w)
    return bag
def sigmoid(x):
    return 1/(1+math.exp(-max(-40.,min(40.,x))))
def clip(x):
    return max(0.,min(1.,x))
def check(cond,why):
    if not cond:raise ValueError(why)

def columns(block):
    records=block.get('student_rows') or [block.get('student')]
    out=[]
    for j,s in enumerate(records):
        if s is None:continue
        check(not set(s).difference(_KEYS),'unknown student input')
        if all(s.get(k) is None for k in _KEYS):continue
        r,p,l,c=(s.get(k) for k in ('rank_logits','keep_prob','logit','context_logit'))
        check(all(isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x) for x in (r,p,l)) and 0<=p<=1,'invalid student input')
        check(c is None or math.isfinite(c),'bad context')
        # Context logit is an alternative view, not proof of a separate independent source.
        ctx=l if c is None or s.get('context_cut') else c
        out.append((j,float(r),float(p),float(l),float(ctx),bool(s.get('cut'))))
    return out
def primary(b):
    return int(b['rank'] or 1_000_000),b['id']
@dataclass
class State:
    order:list
    bought:list
    overhead:int
    factor:float
    floor:int
    prices:list
    clips:set
    anchors:list
    required:list
def prepare(desc):
    B=desc['blocks'];n=len(B)
    check(all(b['id']==i and b['tokens']>=0 for i,b in enumerate(B)),'invalid block layout')
    order=sorted(range(n),key=lambda i:primary(B[i]))
    overhead=int(desc.get('overhead_tokens',desc.get('overhead',0)))
    prices=[max(1,int(b['tokens'])) for b in B]
    if not n:return State([],[],overhead,1,0,[],set(),[],[])
    query=desc['query'];lex=lexical(query)
    many=bool(_LIST.search(query));chain=bool(_CHAIN.search(query));timed=bool(_TIME.search(query))
    texts=[(b['user']+' '+b['assistant']).strip() for b in B]
    hits=[lexical(t)&lex for t in texts];freq=Counter(k for h in hits for k in h)
    term_w={k:math.log1p(n/v) for k,v in sorted(freq.items())}
    total=sum(term_w.values()) or 1.
    mention=[sum(term_w[k] for k in sorted(h))/total for h in hits]
    changes=[bool(_CHANGE.search(t)) for t in texts]
    live=defaultdict(list);cut=set()
    for i,b in enumerate(B):
        for j,r,p,l,c,clipped in columns(b):
            live[j].append((i,r,p,l,c))
            if clipped:cut.add(i)
    if not live:check(all(b['protected'] for b in B),'student scores absent')
    mult=len(live)>1
    merit=[0.]*n;signal=[0.]*n;top=set();gaps=[];support=set()
    for rows in live.values():
        rows.sort(key=lambda r:(-r[1],r[0]))
        lead=rows[0][1];width=max(1.2,lead-rows[min(17,len(rows)-1)][1])
        if len(rows)>1:gaps.append(clip((lead-rows[1][1])/width)*sigmoid(lead))
        for idx,(i,r,p,l,c) in enumerate(rows):
            peak=clip(1-(lead-r)/width)
            confidence=.51*p+.30*sigmoid(r)+.19*sigmoid(c)
            signal[i]=max(signal[i],confidence)
            merit[i]=max(merit[i],.42*peak+.41*confidence+.17/(1+idx*.17))
            if idx==0:top.add(i)
            if idx<6 and confidence>=.7:support.add(i)
    rank={i:j+1 for j,i in enumerate(order)}
    protected={i for i,b in enumerate(B) if b['protected']}
    neighbors=defaultdict(list)
    for i,b in enumerate(B):
        s=b.get('session_id') or b.get('session')
        if s and isinstance(b.get('turn'),int):neighbors[s,b['turn']].append(i)
    context=[0.]*n
    for (sid,t),src in neighbors.items():
        for i in src:
            for j in neighbors.get((sid,t+1),()):
                if _REF.search(texts[j]) or changes[j] or chain or (hits[i]&hits[j]):
                    context[i]=max(context[i],merit[j])
                    context[j]=max(context[j],merit[i])
    evidence=defaultdict(list)
    for i,h in enumerate(hits):
        if rank[i]<=18 or signal[i]>=.42:
            for t in h:evidence[t].append(i)
    witnesses=set()
    for ids in evidence.values():
        if len(ids)<=3:witnesses.add(max(ids,key=lambda i:(merit[i]+mention[i]*.25,-rank[i])))
    score=[]
    for i in range(n):
        prior=1/(1+.095*(rank[i]-1))
        s=.55*prior+.34*merit[i]+.055*mention[i]+.045*context[i]
        s+=.035*bool(changes[i] and (timed or chain) and hits[i])+.040*(i in witnesses)
        s+=.065*(mult and i in top)+.015*(i in cut)
        score.append(s)
    bought=order[:3]+sorted(order[3:],key=lambda i:(-score[i],rank[i]))
    loans=[i for i in order[3:] if i not in protected and
           (i in support or (mult and i in top and signal[i]>.48) or
            (i in witnesses and signal[i]>.66 and merit[i]>.57))]
    loans.sort(key=lambda i:(-score[i],rank[i]))
    early=order[:12]
    typical=.65*median(prices[i] for i in early)+.35*median(prices[i] for i in early[:4])
    confident=sum(signal[i]>.68 for i in early)
    gap=sum(gaps)/max(1,len(gaps))
    breadth=clip(.4*many+.27*chain+.11*timed+.29*mult+.17*(len(witnesses)>=3)+.23*clip((confident-2)/5))
    scale=max(.76,min(1.75,(typical/62)**.46))
    factor=(.83+.45*breadth-.39*gap*(1-breadth))*(.34+.66*scale)
    if len(support)==1 and gap>.38 and not (chain or many or mult):factor*=.86
    if confident>=4:factor+=.09
    if not confident and not many:factor+=.045
    factor=max(.53,min(1.92,factor))
    core=protected|set(order[:2+int(many or mult)])
    floor=overhead+sum(prices[i] for i in core)
    return State(order,bought,overhead,factor,floor,prices,cut,loans,sorted(protected))

def _at(state,mode,budget):
    check(mode in AVAILABLE and type(budget)==int and 0<budget<=4500,'invalid mode/budget')
    if mode=='topk':
        return dict(order=state.order.copy(),target=budget,keep={},required=[])
    exposure=state.overhead+max(0,budget-state.overhead)*state.factor
    target=max(exposure,min(state.floor,budget*1.35),.54*budget)
    if mode=='recall':target=max(target,budget)
    target=min(4500,max(1,round(target)))
    if mode=='paced':
        return dict(order=state.order.copy(),target=target,keep={},required=[])
    order=state.bought.copy()
    # Ask for complete, confident, corroborated witnesses while reserving
    # head capacity. Never ask the renderer to cut a user or assistant in half.
    ceiling=min(4500,target+round(budget*(.40 if mode=='recall' else .14)))
    must=set(state.required)|set(order[:3])
    reserve=state.overhead+sum(state.prices[i] for i in must)
    extra=[]
    for i in state.anchors:
        if i in must:continue
        if reserve+state.prices[i]>ceiling:continue
        extra.append(i);reserve+=state.prices[i]
        if len(extra)>=(5 if mode=='recall' else 2):break
    required=[]
    if extra:
        required=[j for j in order[:3] if j not in state.required]+extra
    return dict(order=order,target=target,keep={},required=required,cap=ceiling if extra else 4500)
def curve(desc,budgets=CURVE,modes=MODES,*,neural=None):
    check(neural is None,'external scores forbidden')
    state=prepare(desc);modes=tuple(modes)
    return {b:{m:_at(state,m,b) for m in modes} for b in budgets}
def decide_many(desc,modes=MODES,*,budget=820,neural=None):
    return curve(desc,(budget,),modes,neural=neural)[budget]
def decide(desc,mode='frontier',*,budget=820,neural=None):
    return decide_many(desc,(mode,),budget=budget,neural=neural)[mode]


