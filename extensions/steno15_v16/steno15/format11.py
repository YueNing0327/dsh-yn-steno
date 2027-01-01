"""Independent read-only display transform. No tokenizer, model, labels or source access."""
from __future__ import annotations
from dataclasses import dataclass,replace
from itertools import groupby
import re
from unicodedata import normalize
from . import group9 as prior
base=prior.base

@dataclass(frozen=True)
class Edit:
    start:int
    stop:int
    pieces:tuple  # only constant wrapper syntax and slices of the displayed timestamps

@dataclass(frozen=True)
class Group:
    first:int
    count:int
    kind:str
    begin:int
    stop:int

@dataclass(frozen=True)
class Card:
    text:str
    spans:tuple
    before:int
    after:int
    digest:bytes
    unsafe:int
    skipped:int
    no_gain:int
    base_after:int
    group9_after:int
    blocked:int
    groups:tuple
    group_items:int
    refs:tuple
    fallback:object
    check:bytes
    paired:int=0

def restore(card):
    """All original clock values must come from visible card bytes."""
    if base._sha(card.text)!=card.check:raise ValueError("mutated display")
    if card.fallback is not None:
        return prior.restore(replace(card.fallback,text=card.text))
    cursor=0
    parts=[]
    for e in card.refs:
        if not cursor<=e.start<=e.stop<=len(card.text):raise ValueError("edit order")
        parts.append(card.text[cursor:e.start])
        for value in e.pieces:
            if isinstance(value,str):parts.append(value)
            else:
                l,r=value
                if not 0<=l<r<=e.stop:raise ValueError("clock reference")
                parts.append(card.text[l:r])
        cursor=e.stop
    parts.append(card.text[cursor:])
    original=''.join(parts)
    if base._sha(original)!=card.digest:raise ValueError("invalid restoration")
    return original

_SPOOF=re.compile(r'\[\s*/?\s*(?:time|date|user|assistant|system|developer|tool)\b|'
                  r'(?:^|\n)\s*(?:(?:user|assistant|system|developer|tool|用户|助手)\s*[:：]|[-*]\s|\[\d\d:)',re.I)
@dataclass(frozen=True)
class Row:
    ix:int
    scope:tuple
    raw:str
    stamp:str
    role:str
    body:str
    pair:int
    single:bool

def _row(receipt,items,ix,span):
    item=items[span.item_id]
    block=receipt.text[span.char_start:span.char_end]
    overrides=receipt.plan.text_overrides
    ent=base._entry(item,span,block,overrides)
    if ent is None:return
    scope,raw,stamp,start,pair=ent
    user=item.user_text or ''
    assistant=item.assistant_text or ''
    for t in (user,assistant):
        norm=normalize("NFKC",t)
        if prior._DANGER.search(norm) or _SPOOF.search(norm) or base._FAKE.search(norm):return
    role=scope[3]
    folded=role.startswith('fold-')
    body=block[start+len(stamp)+2:]
    if folded:
        if body.count('用户：')!=int(bool(user)) or body.count('助手：')>int(bool(assistant)):return
        if prior._DANGER.search(body) or re.search(r'\[\s*/?\s*(?:time|date)\b',normalize("NFKC",body),re.I):return
    # Full session, authorization channel and path must agree. Every mixed group
    # writes each speaker explicitly. Precision and visible zone must also agree.
    key=(scope[:3],scope[4:],len(raw)-len(scope[5]),raw[10])
    if not (scope[0] or scope[1]):key+=(ix,)
    if scope[4]!='full':key+=(raw,)
    return Row(ix,key,raw,stamp,role,body,len(user) if pair is not None else -1,
               role in ('user','assistant') and '\n' not in body and bool(body.strip()))

class _Writer:
    def __init__(self,offset):
        self.pos=offset
        self.parts=[];self.refs=[];self.spans=[];self.groups=[];self.paired=0
    def add(self,string):
        self.parts.append(string)
        self.pos+=len(string)
    def edit(self,string,*pieces):
        self.refs.append(Edit(self.pos,self.pos+len(string),pieces))
        self.add(string)
    def emit(self,rows,kind,spans):
        first=rows[0];begin=self.pos
        stamp=first.stamp
        if kind=='time':
            bullet=all(row.single and row.role==first.role for row in rows)
            label=first.role if bullet else 'time'
            head='['+label+(' @ ' if bullet else ': ')
            b=begin+len(head)
            clock=((b,b+len(stamp)),)
            self.edit(head+stamp+']\n')
        elif kind=='date':
            label='date'
            zone=first.scope[1][1]
            b=begin+len('[date: ')
            zz=b+11
            self.edit('[date: '+stamp[:10]+' '+zone+']\n')
        for i,row in enumerate(rows):
            if i:self.edit('\n','\n\n')
            start=self.pos
            folded=row.role.startswith('fold-')
            speaker='user' if row.role=='user+assistant' else row.role
            original='[' if folded else '['+speaker+' @ '
            if kind=='time':
                head='' if folded else ('- ' if bullet else speaker+': ')
            elif kind=='date':
                hh=row.stamp[11:-len(zone)]
                tmp='[' if folded else '['+speaker+' '
                here=start+len(tmp)
                head=tmp+hh+'] '
                clock=((b,b+10),row.stamp[10],(here,here+len(hh)),(zz,zz+len(zone)))
            else:
                tmp='[' if folded else '['+speaker+'@'
                here=start+len(tmp)
                head=tmp+row.stamp+'] '
                clock=((here,here+len(row.stamp)),)
            self.edit(head,original,*clock,'] ')
            if row.pair<0:self.add(row.body)
            else:
                self.add(row.body[:row.pair])
                self.edit('\n[assistant] ','\n[assistant @ ',*clock,'] ')
                self.add(row.body[row.pair+len('\n[assistant @ ')+len(row.stamp)+2:])
                self.paired+=1
            self.spans.append((*spans[row.ix][:4],start,self.pos))
        if kind:
            self.edit('\n[/'+label+']')
            self.groups.append(Group(first.ix,len(rows),kind,begin,self.pos))

    def batch(self,rows,spans,count):
        if not rows:return
        if len(rows)==1:self.emit(rows,'',spans);return
        choices=[]
        def option(batches):
            w=_Writer(self.pos)
            for j,(run,form) in enumerate(batches):
                if j:w.add('\n\n')
                w.emit(run,form,spans)
            choices.append(w)
        option([(rows,'')])
        if rows[0].raw==rows[-1].raw and all(row.raw==rows[0].raw for row in rows):
            option([(rows,'time')])
        else:
            option([(rows,'date')])
            groups=[list(g) for _,g in groupby(rows,key=lambda r:r.raw)]
            if any(len(g)>1 for g in groups):
                option([(g,'time' if len(g)>1 else '') for g in groups])
        w=min(choices,key=lambda w:count(''.join(w.parts)))
        self.pos=w.pos;self.paired+=w.paired
        for attr in ('spans','parts','refs','groups'):getattr(self,attr).extend(getattr(w,attr))

def compact(receipt,count_tokens_fn):
    old=prior.compact(receipt,count_tokens_fn)
    def same():
        # Keep only structural refs, not a duplicate of either card.
        return Card(old.text,old.spans,old.before,old.after,old.digest,old.unsafe,
                    old.skipped,old.no_gain,old.base_after,old.after,old.blocked,
                    old.groups,old.group_items,old.refs,replace(old,text=''),base._sha(old.text))
    if old.unsafe or old.blocked or not old.spans:return same()
    text=receipt.text
    if re.search(r'\[\s*/\s*(?:time|user|assistant|date)\b|\[\s*(?:time|date)\s*:',normalize("NFKC",text),re.I):return same()
    items={it.item_id:it for bag in base._BAGS for it in getattr(receipt.plan,bag)}
    w=_Writer(0)
    cursor=skipped=0;run=[]
    for i,s in enumerate(receipt.trace.delivered_spans):
        row=_row(receipt,items,i,s)
        gap=text[cursor:s.char_start]
        if run and (not row or run[-1].scope!=row.scope or gap!='\n\n'):
            w.batch(run,old.spans,count_tokens_fn);run=[]
        if not run:w.add(gap)
        if row:run.append(row)
        else:
            skipped+=1
            start=w.pos;w.add(text[s.char_start:s.char_end])
            w.spans.append((*old.spans[i][:4],start,w.pos))
        cursor=s.char_end
    w.batch(run,old.spans,count_tokens_fn)
    w.add(text[cursor:])
    new=''.join(w.parts)
    n=count_tokens_fn(new)
    if n>=old.after:return same()
    c=Card(new,tuple(w.spans),old.before,n,old.digest,0,skipped,0,old.base_after,old.after,0,
           tuple(w.groups),sum(g.count for g in w.groups),tuple(w.refs),None,base._sha(new),w.paired)
    if restore(c).encode()!=text.encode():raise ValueError("display roundtrip failed")
    return c

def measure_format(receipt,count_tokens_fn):
    c=compact(receipt,count_tokens_fn)
    old=c.fallback is not None
    return dict(fmt_cards=1,fmt_before=c.before,fmt_after=c.after,fmt_saved=c.before-c.after,
                fmt_base_after=c.base_after,fmt_extra_saved=c.base_after-c.after,
                fmt_group9_after=c.group9_after,fmt_vs9_saved=c.group9_after-c.after,fmt_v11_cards=int(not old),
                fmt_groups=len(c.groups),fmt_group_items=c.group_items,fmt_group_cards=int(bool(c.groups)),
                fmt_group_blocked=c.blocked,fmt_changed=int(c.before>c.after),
                fmt_time_repeats=sum(e.kind=='repeat' for e in c.refs) if old else sum(g.count-1 for g in c.groups if g.kind=='time'),
                fmt_pair_repeats=sum(e.kind=='pair' for e in c.refs) if old else c.paired,
                fmt_day_repeats=sum(e.kind in ('dayT','dayS','date') for e in c.refs) if old else sum(g.count-1 for g in c.groups if g.kind=='date'),
                fmt_unsafe_cards=c.unsafe,fmt_skip_spans=c.skipped,fmt_no_gain=c.no_gain,
                fmt_roundtrip=int(restore(c).encode()==receipt.text.encode()))

def compute_estimate(block):
    """Single-turn estimate only. No credit for unseen neighbors. Not a token bill."""
    tokens=int(block['tokens'])
    if not (block.get('paired_full') is True and block.get('user') and block.get('assistant')
            and base._STAMP.fullmatch(block.get('date') or '')):return tokens
    return max(1,tokens-10)

