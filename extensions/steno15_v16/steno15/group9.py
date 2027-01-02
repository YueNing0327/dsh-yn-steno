"""Independent group-header ablation. Consumes committed cards, never raw evaluation labels."""
from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace
import re
if __package__:
    from . import format9 as base
else:
    import format9 as base

_OPEN='[time: '
_CLOSE='\n[/time]'
_BOUNDARY=re.compile(r'[\[［]\s*/?\s*time\b',re.I)
_DANGER=re.compile(r'[\x00-\x08\x0b-\x1f\x7f\u200b-\u200f\u2060\ufeff]|[\[［]\s*(?:user|assistant|system|developer|tool)\b',re.I)

@dataclass(frozen=True)
class Group:
    begin:int
    stop:int
    size:int
    inserts:tuple  # (offset in compact text, original timestamp notation, folded)
    first:int
    count:int

@dataclass(frozen=True)
class GroupCard:
    text:str
    spans:tuple
    refs:tuple
    before:int
    after:int
    digest:bytes
    unsafe:int
    skipped:int
    no_gain:int
    base_after:int
    groups:tuple
    group_items:int
    base_digest:bytes
    blocked:int

def _value(stamp,kind):
    if kind=='full':return stamp
    if kind in ('dayT','dayS'):return base._MARK[kind]+stamp[11:]
    return base._MARK[kind]

def _unit(stamp,kind,folded):
    value=_value(stamp,kind)
    return '['+value+'] ' if folded else ' @ '+value

def restore(card):
    """Restore older compact view first, then canonical committed bytes, without a body copy."""
    txt=card.text
    parts=[]; cursor=0
    for g in card.groups:
        if not (cursor<=g.begin<g.stop<=len(txt) and txt.startswith(_OPEN,g.begin)
                and txt.startswith(_CLOSE,g.stop-len(_CLOSE))):raise ValueError('broken group boundary')
        parts.append(txt[cursor:g.begin])
        start=g.begin+len(_OPEN)
        stamp=txt[start:start+g.size]
        if not txt.startswith(']\n',start+g.size):raise ValueError('broken group time')
        cursor=start+g.size+2
        end=g.stop-len(_CLOSE)
        for offset,kind,folded in g.inserts:
            if not cursor<=offset<=end:raise ValueError('bad insertion offset')
            parts.extend((txt[cursor:offset],_unit(stamp,kind,folded)))
            cursor=offset
        parts.append(txt[cursor:end])
        cursor=g.stop
    old=''.join(parts)+txt[cursor:]
    if base._sha(old)!=card.base_digest:raise ValueError('invalid group restoration')
    return base.restore(SimpleNamespace(text=old,refs=card.refs,digest=card.digest))

def _find_runs(receipt,old):
    original=receipt.text
    plan=receipt.plan
    items={it.item_id:it for bag in base._BAGS for it in getattr(plan,bag)}
    # Convert each base edit position into the originating, unedited character position.
    styles={};shift=0
    for e in old.refs:
        styles[e.start+shift]=e.kind
        shift+=e.size+int(e.kind in ('dayT','dayS'))-len(base._MARK[e.kind])
    last=None;end=0;run=[]
    for ix,span in enumerate(receipt.trace.delivered_spans):
        item=items[span.item_id]
        block=original[span.char_start:span.char_end]
        entry=base._entry(item,span,block,plan.text_overrides)
        key=None
        if entry:
            scope,raw,stamp,start,pair=entry
            # Only a visible exact timestamp may govern a group; never reconstruct
            # hidden seconds/timezones for display. Folded, status and note bodies
            # are left alone when their boundaries/roles are not provably intact.
            folded=scope[3].startswith('fold-')
            ov=plan.text_overrides.get(item.item_id,'')
            u=item.user_text or '';a=item.assistant_text or ''
            compatible=bool(u or a) and bool(scope[0] or scope[1]) and scope[4]=='full'
            if folded:
                compatible=compatible and (not u or bool(a) or ov=='用户：'+u)
                compatible=compatible and ov.count('用户：')==int(bool(u)) and ov.count('助手：')<=int(bool(a))
            if compatible and not any(_DANGER.search(t) for t in (u,a,ov)):
                key=scope,raw,stamp,folded
        if not key or key!=last or original[end:span.char_start]!='\n\n':
            if len(run)>1:yield run
            run=[]
        if key:
            kind=styles.get(span.char_start+start,'full')
            # A primary role line and an optional second role line in the very same
            # source item. We never infer role breaks from strings inside a message.
            cuts=[(0 if folded else start-3,kind,folded)]
            if pair:
                offset=pair-3+len(_value(stamp,kind))-len(stamp)
                cuts.append((offset,styles.get(span.char_start+pair,'full'),False))
            run.append((ix,stamp,cuts))
        last=key; end=span.char_end
    if len(run)>1:yield run

def _render_group(old,run):
    stamp=run[0][1]
    before=old.spans[run[0][0]][4]
    header=_OPEN+stamp+']\n'
    parts=[header];cursor=before;length=len(header);spans=[];restores=[]
    for ix,_,cuts in run:
        key,rid,ver,ch,l,r=old.spans[ix]
        gap=old.text[cursor:l]
        if (spans and gap!='\n\n') or not l<r:raise ValueError('bad gap')
        parts.append(gap);length+=len(gap);cursor=l
        new_l=length
        for pos,kind,folded in cuts:
            token=_unit(stamp,kind,folded)
            at=l+pos
            if not (cursor<=at and at+len(token)<=r and old.text.startswith(token,at)):
                raise ValueError('header mismatch')
            if not folded and old.text[at+len(token):at+len(token)+2]!='] ':raise ValueError('invalid role header')
            parts.append(old.text[cursor:at]);length+=at-cursor
            restores.append((length,kind,folded))
            cursor=at+len(token)
        parts.append(old.text[cursor:r]);length+=r-cursor;cursor=r
        spans.append((key,rid,ver,ch,new_l,length))
    parts.append(_CLOSE)
    return ''.join(parts),spans,restores

def compact(receipt,count_tokens_fn):
    old=base.compact(receipt,count_tokens_fn)
    fingerprint=base._sha(old.text)
    def same(blocked=0):
        return GroupCard(old.text,old.spans,old.refs,old.before,old.after,old.digest,old.unsafe,
                         old.skipped,old.no_gain,old.after,(),0,fingerprint,blocked)
    if old.unsafe or not old.spans:return same()
    if _BOUNDARY.search(old.text):return same(1)
    parts=[];spans=[];groups=[]
    cursor=offset=i=0
    def ordinary(until):
        nonlocal i,offset,cursor
        while i<until:
            key,rid,ver,ch,l,r=old.spans[i]
            parts.append(old.text[cursor:r])
            spans.append((key,rid,ver,ch,offset+l-cursor,offset+r-cursor))
            offset+=r-cursor;cursor=r;i+=1
    for run in _find_runs(receipt,old):
        first,stamp,_=run[0]
        l=old.spans[first][4];r=old.spans[run[-1][0]][5]
        try: block,replaced,inserts=_render_group(old,run)
        except ValueError:return same(1)
        # Short groups sometimes cost more than simply repeating the time marker.
        if count_tokens_fn(block)>=count_tokens_fn(old.text[l:r]):continue
        ordinary(first)
        parts.extend((old.text[cursor:l],block));offset+=l-cursor
        groups.append(Group(offset,offset+len(block),len(stamp),
                            tuple((offset+p,k,f) for p,k,f in inserts),first,len(run)))
        spans.extend((key,rid,ver,ch,offset+a,offset+b) for key,rid,ver,ch,a,b in replaced)
        offset+=len(block);cursor=r;i=first+len(run)
    if not groups:return same()
    ordinary(len(old.spans));parts.append(old.text[cursor:])
    text=''.join(parts);after=count_tokens_fn(text)
    if after>=old.after:return same()
    card=GroupCard(text,tuple(spans),old.refs,old.before,after,old.digest,old.unsafe,
                   old.skipped,old.no_gain,old.after,tuple(groups),sum(g.count for g in groups),fingerprint,0)
    if restore(card).encode()!=receipt.text.encode():raise ValueError('non-reversible grouping')
    return card

def measure_format(receipt,count_tokens_fn):
    c=compact(receipt,count_tokens_fn)
    return dict(fmt_cards=1,fmt_before=c.before,fmt_after=c.after,fmt_saved=c.before-c.after,
                fmt_base_after=c.base_after,fmt_extra_saved=c.base_after-c.after,
                fmt_groups=len(c.groups),fmt_group_items=c.group_items,fmt_group_cards=int(bool(c.groups)),
                fmt_group_blocked=c.blocked,fmt_changed=int(bool(c.refs or c.groups)),
                fmt_time_repeats=sum(e.kind=='repeat' for e in c.refs),
                fmt_pair_repeats=sum(e.kind=='pair' for e in c.refs),
                fmt_day_repeats=sum(e.kind in ('dayT','dayS','date') for e in c.refs),
                fmt_unsafe_cards=c.unsafe,fmt_skip_spans=c.skipped,fmt_no_gain=c.no_gain,
                fmt_roundtrip=int(restore(c).encode()==receipt.text.encode()))

