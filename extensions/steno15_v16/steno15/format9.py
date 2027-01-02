"""Offline structural ablation for an already committed L4 receipt. No writes, no refill."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import re

_BAGS = ('p1_primary','p1_anchored','p2_verbatim','p2_events','p2_broad','p3_neighbors','p3_recent')
_STAMP = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])')
_FAKE = re.compile(r'\[\s*(?:assistant|user|system|developer|tool|[0-9]{4}-[0-9]{2}-[0-9]{2})|【[^】\n]{1,50}】|[\r\u0085\u2028\u2029\u202a-\u202e\u2066-\u2069]',re.I)
_MARK = {'repeat':'同上时间', 'pair':'本轮同刻', 'dayT':'同日 ', 'dayS':'同日 ', 'date':'同日'}
def _sha(s):
    return sha256(s.encode('utf-8')).digest()

@dataclass(frozen=True)
class Ref:
    start: int   # Offset in the compact text
    source: int  # Offset in previously restored text
    size: int
    kind: str

@dataclass(frozen=True)
class CompactCard:
    text: str
    spans: tuple  # (item_id, root_id, source_version, channel, compact_start, compact_end)
    refs: tuple[Ref,...]
    before: int
    after: int
    digest: bytes
    unsafe: int
    skipped: int
    no_gain: int

def restore(card):
    """No original receipt, raw text store or regex matching of the body is needed."""
    cursor=0
    decoded=''
    for e in card.refs:
        marker=_MARK[e.kind]
        if not (cursor<=e.start and card.text.startswith(marker,e.start)):
            raise ValueError('invalid structural edit')
        decoded+=card.text[cursor:e.start]
        cursor=e.start+len(marker)
        if not (0<=e.source<e.source+e.size<=len(decoded)):
            raise ValueError('invalid timestamp reference')
        decoded+=decoded[e.source:e.source+e.size]
        if e.kind in ('dayT','dayS'):
            decoded+='T' if e.kind=='dayT' else ' '
    decoded+=card.text[cursor:]
    if _sha(decoded)!=card.digest:
        raise ValueError('card digest mismatch')
    return decoded

def _entry(item,span,block,overrides):
    # Inspect only independently verified first-party dialogue headers. Header-like
    # content, legacy annotations and folded bodies with uncertain role are barriers.
    if (span.channel not in ('dialogue','neighbor','recent') or
        getattr(span,'dates',()) or getattr(span,'badge_length',0)
        or not span.user_verbatim_intact or (item.metadata or {}).get('status_tag')):
        return
    raw=item.timestamp or ''
    m=_STAMP.fullmatch(raw)
    if not m or m[1]=='-00:00':return
    try: dt=datetime.fromisoformat(raw.replace('Z','+00:00'))
    except ValueError:return
    if dt.tzinfo is None:return
    stamp=getattr(overrides,'ts_overrides',{}).get(item.item_id,raw)
    mode='full'
    if stamp!=raw:
        if stamp==raw[:10] and raw[10:] in ('T00:00:00Z','T00:00:00+00:00'):mode='date'
        elif stamp==raw[:10]+' '+raw[11:16] and raw[16:]==':00'+m[1]:mode='minute'
        else:return
    u,a=item.user_text or '',item.assistant_text or ''
    if not (u or a) or _FAKE.search(u) or _FAKE.search(a):return
    pair=None
    if item.item_id in overrides:
        body=overrides[item.item_id]
        if (not body or _FAKE.search(body)
            or (u and not (body=='用户：'+u or body.startswith('用户：'+u+'\n助手：')))
            or (not u and not body.startswith('助手：'))
            or block!='['+stamp+'] '+body):return
        roles='fold-user' if u else 'fold-assistant'
        if u and body!='用户：'+u:roles='fold-both'
        start=1
    elif u:
        start=len('[user @ ')
        head='[user @ '+stamp+'] '+u
        roles='user'
        if a:
            roles='user+assistant'
            if block==head+'\n[assistant] '+a:pass
            elif block==head+'\n[assistant @ '+stamp+'] '+a:
                pair=len(head)+len('\n[assistant @ ')
            else:return
        elif block!=head:return
    else:
        if block!='[assistant @ '+stamp+'] '+a:return
        start=len('[assistant @ ')
        roles='assistant'
    # No root IDs or provenance prefixes are removed. Do not share between
    # different sessions, channels, role layouts, date formats or UTC offsets.
    scope=(item.span.path,item.session_id,span.channel,roles,mode,m[1],raw[:10])
    return scope,raw,stamp,start,pair

def compact(receipt,count_tokens_fn):
    text=receipt.text
    before=count_tokens_fn(text)
    if not isinstance(before,int) or before!=receipt.final_tokens:
        raise ValueError('L4 token bill mismatch')
    spans=receipt.trace.delivered_spans
    original=tuple((s.item_id,s.root_id,s.source_version,s.channel,s.char_start,s.char_end) for s in spans)
    digest=_sha(text)
    def passthrough(unsafe=1,skipped=0,no_gain=0):
        return CompactCard(text,original,(),before,before,digest,unsafe,skipped,no_gain)
    if not receipt.commit_ok or receipt.commit_reject_reason or not receipt.trace.commit_ok:
        return passthrough()
    # Never interpret marker-like source text as a command. Even literal
    # collisions already present in old content are a conservative no-op.
    if any(x in text for x in ('同上时间','本轮同刻','@ 同日','[同日')):return passthrough()
    items={}
    for bag in _BAGS:
        for i in getattr(receipt.plan,bag):
            if i.item_id in items and items[i.item_id]!=i:return passthrough()
            items[i.item_id]=i
    cursor=0; shift=0; parts=[]; refs=[]; mapped=[]; prev=None; skips=0
    for s in spans:
        l,r=s.char_start,s.char_end
        it=items.get(s.item_id)
        if (not it or not 0<=cursor<=l<r<=len(text) or it.span.root_id!=s.root_id
            or it.channel.value!=s.channel or it.span.source_version!=s.source_version):
            return passthrough()
        gap=text[cursor:l]
        parts.append(gap)
        block=text[l:r]
        entry=_entry(it,s,block,receipt.plan.text_overrides)
        edits=[]
        if entry is None:prev=None;skips+=1
        else:
            scope,raw,stamp,start,pair=entry
            streak=0
            if (prev and gap=='\n\n' and prev[0]==scope and (scope[0] or scope[1])
                and prev[3]<4 and raw>=prev[1]):
                # Same displayed role and underlying timestamp required for
                # whole-time sharing. For different times only share the date.
                streak=prev[3]+1
                if raw==prev[1]:
                    edits.append((start,len(stamp),prev[2],len(stamp),'date' if scope[4]=='date' else 'repeat'))
                elif len(stamp)>10:
                    edits.append((start,11,prev[2],10,'dayT' if stamp[10]=='T' else 'dayS'))
            if pair is not None and len(stamp)>10:
                # Intra-turn only: two explicit role labels, one source span.
                edits.append((pair,len(stamp),l+start,len(stamp),'pair'))
            prev=scope,raw,l+start,streak
        begin=l-shift
        j=0
        for pos,length,source,size,kind in edits:
            if source+size>l+pos or block[pos:pos+size]!=text[source:source+size]:
                return passthrough()
            parts.extend((block[j:pos],_MARK[kind]))
            refs.append(Ref(l+pos-shift,source,size,kind))
            shift+=length-len(_MARK[kind]);j=pos+length
        parts.append(block[j:])
        mapped.append((s.item_id,s.root_id,s.source_version,s.channel,begin,r-shift))
        cursor=r
    if not refs:return passthrough(0,skips)
    parts.append(text[cursor:])
    new=''.join(parts)
    after=count_tokens_fn(new)
    if after>=before:return passthrough(0,skips,1)
    card=CompactCard(new,tuple(mapped),tuple(refs),before,after,digest,0,skips,0)
    if restore(card).encode('utf8')!=text.encode('utf8'):raise ValueError('non-reversible change')
    return card

def measure_format(receipt,count_tokens_fn):
    """Only scalar integers for aggregation; never persist compact text or the sidecar."""
    c=compact(receipt,count_tokens_fn)
    return dict(fmt_cards=1,fmt_before=c.before,fmt_after=c.after,fmt_saved=c.before-c.after,
                fmt_changed=int(bool(c.refs)),fmt_time_repeats=sum(e.kind=='repeat' for e in c.refs),
                fmt_pair_repeats=sum(e.kind=='pair' for e in c.refs),
                fmt_day_repeats=sum(e.kind in ('dayT','dayS','date') for e in c.refs),
                fmt_unsafe_cards=c.unsafe,fmt_skip_spans=c.skipped,fmt_no_gain=c.no_gain,
                fmt_roundtrip=int(restore(c).encode('utf8')==receipt.text.encode('utf8')))
