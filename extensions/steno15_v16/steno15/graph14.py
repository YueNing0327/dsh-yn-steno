"""Alternative append orders. Uses the exact same source, writer and commit gate."""
from __future__ import annotations
import re,math
from collections import Counter,defaultdict
from . import augmenter14 as engine
from .augmenter14 import p,f,api,fingerprints
MODES=('rank14','neighbor14')
CURVE=(4500,)
_ASK=re.compile(r'[?？]\s*(?:["”\']\s*)?$')
_DATES=re.compile(r'(?<!\d)(?:\d{4}(?:[-/.年]\d{1,2})?(?:[-/.月]\d{1,2})?|\d{1,2}[:时]\d{2})(?!\d)')

def _enrich(desc,r,pool,query):
    """Find missing turns adjacent to an actual delivered anchor."""
    rows=pool['candidates'];tab={c['item'].span.root_id:c for c in rows}
    items={i.item_id:i for i in p._all(r.plan)}
    anchors=defaultdict(list);covered=Counter()
    words=f.lexical(query)
    broad=bool(f._LIST.search(query) or f._CHAIN.search(query))
    temporal=bool(f._TIME.search(query))
    for s in r.trace.delivered_spans:
        i=items[s.item_id]
        u,a,_=p._shown(i,r.text[s.char_start:s.char_end],r.plan.text_overrides)
        t=(u+' '+a).strip()
        if not t:continue
        doc=f.lexical(t)
        covered.update(doc)
        if i.session_id and isinstance(i.turn,int):
            match=tab.get(s.root_id)
            rank=match['rank'] if match else 0
            head=1/(1+max(0,(rank or 70)-1)/9)
            strength=.26+.56*head+.18*bool(words&doc)
            anchors[(i.session_id,i.turn)].append((doc,t,strength,i.timestamp or ''))
    docs={}
    freq=Counter()
    for x in desc['offers']:
        i=rows[x['id']]['item']
        content=(i.user_text+' '+i.assistant_text).strip()

        terms=f.lexical(content)
        docs[x['id']]=(terms,content)
        freq.update(terms)
    offers=[]
    for o in desc['offers']:
        j=o['id'];c=rows[j];i=c['item']
        terms,body=docs[j]
        relation=bridge=qa=0.
        if i.session_id and isinstance(i.turn,int):
            for delta in (-2,-1,1,2):
                impact=1. if abs(delta)==1 else .4
                for doc,t,strength,date in anchors.get((i.session_id,i.turn+delta),()):
                    earlier,later=(body,t) if delta>0 else (t,body)
                    pair=bool((_ASK.search(earlier) and not _ASK.search(later)) or f._REF.search(later))
                    common=sum(1/(1+covered[k]+freq[k]) for k in sorted((terms&doc)-words))
                    adjacent=strength*impact
                    relation=max(relation,adjacent)
                    qa=max(qa,float(pair)*adjacent)
                    bridge=max(bridge,adjacent*min(1.,2.5*common))
        fresh=len([w for w in terms if not covered[w] and freq[w]<=2])
        detail=min(1.,fresh/max(3,len(terms)**.5))*float(qa>0 or o['overlap']>0 or bridge>0)
        timing=float(temporal and bool(_DATES.search(body) or (i.timestamp or '')[:10] and i.timestamp[:10] in query))
        subset=f.columns(c)
        votes=sum(k>.45 or min(raw,ctxlog)>.5 for _,_,k,raw,ctxlog,_ in subset)
        support=min(1.,votes/2)
        offers.append(dict(o,edge=relation,bridge=bridge,qa=qa,fresh=detail,
                           timing=timing,support=support))
    return dict(desc,offers=offers,broad=broad)

def decide(desc,mode='rank14',budget=4500):
    if mode in engine.MODES:return engine.decide(desc,mode,budget)
    if mode not in MODES or budget!=4500:raise ValueError('mode or budget')

    offers=list(desc['offers'])
    def primary(b):
        graph=.34*b['bridge']+.27*b['edge']+.23*b['qa']+.16*b['novel']
        merit=-math.log(1.+b['rank'])-.034*math.log(max(25,b['tokens']))+.11*graph+.06*b['signal']
        return not b['protected'],-merit,b['rank'],b['id']
    def adjacency(b):
        prior=18/(17+b['rank'])
        evidence=.17*b['bridge']+.14*b['edge']+.16*b['qa']+.07*b['fresh']
        value=(.34*prior+.25*b['signal']+.07*b['support']+.15*b['novel']+.09*b['overlap']
               +.09*b['timing']+evidence*(.57+.43*max(b['signal'],prior)))
        return not b['protected'],-value/max(38,b['tokens'])**.11,b['rank'],b['id']
    return dict(order=[b['id'] for b in sorted(offers,key=primary if mode=='rank14' else adjacency)],mode=mode)
def curve(desc,budgets=CURVE,modes=MODES):
    return {b:{mode:decide(desc,mode,b) for mode in modes} for b in budgets}
def prepare_pool(receipt,view,pool,**kw):
    desc,run=engine.prepare_pool(receipt,view,pool,**kw)
    return _enrich(desc,receipt,pool,view.query),run
def prepare(receipt,view,**kw):
    return prepare_pool(receipt,view,api._collect(receipt,view,kw),**kw)

