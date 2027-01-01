"""Standalone V11. Uses original retrieval candidates and the local small student only."""
from __future__ import annotations
import numpy as np
import math,re,unicodedata
from datetime import datetime,timedelta
from collections import Counter
VERSION='student11.rank.1'
MODES=('student','plain','joint','focused','local','linked','contextual','expanded','cautious','direct')
FIELDS={'pool_id','ids','rank_logits','keep_prob','logit','cut','context_logit','context_cut'}
SPELL=re.compile(r'^([^\d]*)(\d+)$')
NAME=re.compile(r'^\s*([a-zA-Z\u00c0-\u024f\u3400-\u9fff][ a-zA-Z\u00c0-\u024f\u3400-\u9fff.\x27-]{0,30})\s*[:：]\s*')
TOK=re.compile(r'[a-z\u00c0-\u024f]+(?:[-\x27][a-z]+)*|[0-9]+(?:[./:-][0-9]+)*|[\u3400-\u9fff]+')
PARTS=re.compile(r'(?:^|\n)(?:user|human|assistant|用户|助手)\s*[:：]\s*',re.I)
SELF=re.compile(r"\b(?:i|i'm|me|my|we|our|mine|us)\b|我|自己")
BACKREF=re.compile(r"\b(?:she|he|his|her|that|those|these|they|it|their|them|there|yes|yeah|no|actually|also|mine)\b|[这那他她它]|当时|后来")
TIME=re.compile(r"\b(?:now|today|tomorrow|recently|this week|next|current|currently|night|latest)\b|今天|明天|今晚|现在|目前|最近|这周|下周|刚才|刚刚|最新")
PLAN=re.compile(r'\b(?:plan|remind|appointment|scheduled?|remember to|deadline|booked|due|next time|upcoming)\b|需要|预约|下次|安排|提醒|记得|我要|我打算|到时候|到期|截止|务必|跟进|应该|注意|请记|接下来|启动')
CHANGE=re.compile(r'\b(?:changed?|cancelled?|rescheduled?|moved|instead|actually|correction|updated?|no longer)\b|后来|改到|改为|取消|改期|调整|不再|变成|更正|延期|推迟|撤回|最新|提前|重新')
HIST=re.compile(r'\b(?:before|ago|previously|back then|last time|first time|when did|what was|used to|first|original)\b|过去|从前|原来|当时|哪天|提过|以前|之前|曾经|上次|最初|往年')
DATE=re.compile(r'(?:(20\d\d)[-./年])?(?<!\d)(0?[1-9]|1[012])[-./月]([0-2]?\d|3[01])(?:日|号|\b|(?=[^\d]))')
STOP=set('a an the at of for in by if so to too it its who what why do does did where is there this that are am we were was been will and my your mine you she he they their his her with me our after before how have has had when later next about from these which them also any some can would could just again then all between or by during into'.split())

def _check(ok,reason):
    if not ok: raise ValueError(reason)

def _norm(s):
    return unicodedata.normalize('NFKC',s).casefold().replace('’',"'")

def _terms(text):
    ws=set()
    for x in TOK.findall(text):
        if '\u3400'<=x[0]<='\u9fff':
            ws.update(x[j:j+2] for j in range(len(x)-1))
        elif x not in STOP and len(x)>1:
            x=x.removesuffix("'s")
            if len(x)>4 and x.endswith('s') and not x.endswith('ss'):x=x[:-1]
            ws.add(x)
    return ws

def _key(x):
    m=SPELL.match(x)
    return (m[1],int(m[2])) if m else (x,0)

def _time(x):
    try:return datetime.fromisoformat(x.replace('Z','+00:00'))
    except ValueError:return None

def _clip(x):return np.clip(x,0.,1.)

def _z(x,head,minimum=.75):
    a=x[head];a=a[np.isfinite(a)]
    if not len(a):return np.zeros(len(x))
    lo,cen,hi=np.percentile(a,[20,50,80])
    return np.clip((x-cen)/max((hi-lo)*.594,minimum),-3.5,4.)

def _check_scores(pool,s):
    _check(set(pool)=={'pool_id','query','now','candidates'},'blind pool fields')
    _check(set(s)==FIELDS and pool['pool_id']==s['pool_id'],'student fields')
    cs=pool['candidates'];ids=[c['id'] for c in cs];n=len(cs)
    _check(n>0 and len(set(ids))==n and ids==list(s['ids']),'alignment')
    _check(all(set(c)-{'context'}=={'id','timestamp','role','text','v4_raw'} for c in cs),'candidate fields')
    raw=np.array([c['v4_raw'] for c in cs],float)
    _check(np.isfinite(raw).all(),'V4')
    ix=np.argsort(-raw,kind='stable')
    observed=np.zeros(n,bool);observed[ix[:120]]=True
    ctx=np.array([v is not None for v in s['context_logit']])
    _check(len(ctx)==n and not ctx[ix[64:]].any(),'context coverage')
    for k in FIELDS-{'pool_id','ids'}:
        mask=ctx if k.startswith('context') else observed
        _check(len(s[k])==n and all((v is not None)==m for v,m in zip(s[k],mask)),k+' coverage')
        if k.endswith('cut'):_check(all(isinstance(v,(bool,np.bool_)) for v in s[k] if v is not None),k)
        else:_check(np.isfinite(np.array(s[k],float)[mask]).all(),k)
    p=np.asarray(s['keep_prob'],float)
    _check(np.all((p[observed]>=0)&(p[observed]<=1)),'keep probability')
    return raw,ix,observed,ctx

def _lexical(pool,keys):
    q=_norm(pool['query']);qt=_terms(q)
    now=_time(pool['now'])
    cs=pool['candidates'];n=len(cs)
    docs=[];times=[];speakers=[];terms=[];counts=Counter()
    marker=[];asks=[];selfs=[];refs=[]
    for c in cs:
        text=_norm(c['text'])
        t=_time(c['timestamp'])
        m=NAME.match(text)
        who=m[1].strip() if m and m[1].strip() not in ('user','assistant','用户','助手','human') else ''
        body=text[m.end():] if m else text
        body=PARTS.sub(' ',body)
        ws=_terms(body)
        counts.update(ws);terms.append(ws);docs.append(body);times.append(t)
        speakers.append(who or c['role'])
        marker.append(float(bool(who and who in q)))
        selfs.append(float(bool(SELF.search(body))))
        refs.append(float(bool(BACKREF.search(body[:80]))))
        asks.append(float('?' in body[-96:] or body.rstrip().endswith(('吗','呢'))))
    idf={w:math.log((n+1)/(counts[w]+1))+.2 for w in qt if counts[w]}
    denom=max(1.,sum(idf.values()))
    hit=np.array([sum(idf.get(w,0.) for w in sorted(ws & qt))/denom for ws in terms])
    inv={w:1/math.sqrt(v) for w,v in counts.items()}
    rarity=np.array([math.fsum(inv[w] for w in ws)/max(len(ws),1) for ws in terms])
    mark=np.array(marker);own=np.array(selfs);ask=np.array(asks)
    voice=mark*(.85+.4*own-.22*ask)+.16*own-.15*ask
    loc=dict(zip(keys,range(n)));edges=[]
    for i,(pref,idx) in enumerate(keys):
        ti=times[i]
        if ti is None:continue
        for d in range(1,6):
            j=loc.get((pref,idx+d))
            if j is None or times[j] is None:continue
            tj=times[j]
            if ti.date()!=tj.date() or abs((tj-ti).total_seconds())>1800:continue
            match=speakers[i]==speakers[j]
            topic=bool(terms[i]&terms[j]&qt)
            r=math.exp(-.53*(d-1))
            forward=r*(1.+.48*ask[i]+.21*refs[j]+.18*own[j]+.16*topic+.16*mark[j]-.12*match)
            backward=r*(.86+.18*topic+.16*mark[i]+.09*own[i]+.15*refs[j])
            edges.extend([(j,i,forward),(i,j,backward)])
    graph=np.asarray(edges,float).reshape((-1,3))
    action=np.array([float(bool(PLAN.search(d)))+.54*bool(CHANGE.search(d)) for d in docs])
    concrete=np.array([bool(DATE.search(d) or TIME.search(d)) for d in docs],float)
    dates={(m[2],m[3]) for m in DATE.finditer(q)}
    event=np.array([float(any((m[2],m[3]) in dates for m in DATE.finditer(d))) for d in docs])
    recent=np.array([math.exp(-abs((now-t).total_seconds())/864000) if now and t else 0. for t in times])
    temporal=.55*event+(.15+.36*bool(TIME.search(q)))*recent*(not HIST.search(q))
    # Strong shared boilerplate with a few unusually distinctive turns. Continuous
    # attenuation for specific, dated, or strongly related queries.
    med,top=np.percentile(rarity,[50,95])
    rep=_clip((.82-med)*2.3)*_clip((top-med-.035)*5.)
    specificity=5*np.median(hit)+1.6*np.mean(hit>.04)+1.7*concrete.mean()+2*bool(dates)
    local_density=len(edges)/n
    gate=math.sqrt(rep)/((1+specificity**3)*(1+(local_density/1.15)**3))
    novelty=gate*(14*(rarity-med)+3.15*action+1.6*recent+2.3*concrete)
    return hit,voice,graph,temporal,novelty


def _spread(graph,x,tie,decay):
    if not len(graph):return np.zeros(len(x))
    a,b=graph[:,:2].astype(int).T
    idx=np.lexsort((tie,-x))
    mass=np.empty(len(x))
    mass[idx]=np.exp(-np.arange(len(x))/decay)
    value=mass[b]*graph[:,2]
    peak=np.zeros(len(x));np.maximum.at(peak,a,value)
    return peak+.42*np.minimum(1.6,np.bincount(a,value,minlength=len(x))-peak)

def _project(scores,raw,tie):
    order=np.lexsort((tie,-scores))
    values=np.sort(raw)[::-1].copy()
    for i in np.flatnonzero(values[1:]==values[:-1])+1:
        values[i]=np.nextafter(values[i-1],-np.inf)
    out=np.empty(len(order));out[order]=values
    return out

def rank_all(pool,scores,modes=MODES):
    """Pure blind inference. Input arrays cover original score rows; absent entries are None."""
    modes=tuple(modes)
    _check(bool(modes) and set(modes)<=set(MODES),'unknown mode')
    raw,ix,seen,ctx=_check_scores(pool,scores)
    keys=[_key(c['id']) for c in pool['candidates']]
    tie=np.array([t[1] for t in keys])
    head=ix[:48]
    base=_z(raw,head,.38)
    student=np.array(scores['rank_logits'],float)
    keep=np.clip(np.array(scores['keep_prob'],float),.001,.999)
    backbone=np.array(scores['logit'],float)
    context=np.array(scores['context_logit'],float)
    z=_z(student,head);b=_z(backbone,head)
    k=_z(np.log(keep/(1-keep)),head)
    cut=np.array(scores['cut'],bool)
    valid=ctx & ~np.array(scores['context_cut'],bool)
    delta=np.zeros_like(base)
    if np.sum(valid)>=4:
        context_head=ix[valid[ix]][:48]
        delta[valid]=np.clip(_z(context,context_head)[valid]-_z(backbone,context_head)[valid],-1.7,2.2)
    zs=np.where(seen,z,-4.+.08*base)
    neural=.78*z+.12*k+.10*b
    # Unknown rows are not assigned positive evidence. They may supply local links.
    unary=np.where(seen,neural*(1-.09*cut)+.22*base,-3.9+.1*base)
    hit,voice,graph,date,rare=_lexical(pool,keys)
    cues=.35*hit+.32*voice+date
    seed=unary+.30*delta+cues
    hop=_spread(graph,seed,tie,5.5)
    pair=_spread(graph,seed,tie,10)
    link=_spread(graph,seed+.94*hop,tie,8)
    safety=_clip((zs-.85)/1.6)*_clip((base+.4)/1.9)
    # This preserves strong mutually supporting candidates without forcing
    # isolated lexical outliers or low-confidence distractors into the output.
    safe=.40*safety
    joint=seed+1.29*hop+.36*link+rare+safe
    table={
        'student':np.where(seen,student,-1e6+base),
        'plain':unary,
        'joint':joint,
        'focused':unary+.24*delta+1.85*cues+1.3*hop+.5*link+rare+safe,
        'local':unary+cues+1.7*hop+.32*link+rare+safe,
        'linked':seed+1.13*hop+1.25*link+rare+safe,
        'contextual':unary+.75*delta+cues+1.45*hop+rare+safe,
        'expanded':seed+1.4*pair+.94*link+.5*cues+rare+safe,
        'cautious':seed+.23*base+.93*hop+.25*link+1.4*safe+.86*rare,
        'direct':zs+.08*base+.4*delta+cues+1.6*hop+rare+safe,
    }
    return {m:_project(table[m],raw,tie) for m in modes}

def rank(pool,scores,mode='joint'):
    return rank_all(pool,scores,(mode,))[mode]

