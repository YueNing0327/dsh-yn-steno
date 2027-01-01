"""Optional V15 format for *native* V14 Layout. Never edits receipts or source."""
from dataclasses import replace
from unicodedata import normalize
import re
from . import augmenter14 as a
fmt=a.fmt
count=a.l4.count_tokens
require=a._require

def _display(stamp):
    # ISO 8601 Z exactly denotes +00:00; do not reinterpret -00:00,
    # unspecified local time, an offset other than zero, or a hidden zone.
    if stamp.endswith('+00:00') and stamp[10]=='T':
        return stamp[:-6]+'Z'
    return stamp

def _clockref(full,stamp,start):
    """Inverse header references: no original dates or nonzero offsets stored."""
    if stamp==full:
        s=_display(full)
        if s==full:return ((start,start+len(s)),)
        return ((start,start+len(s)-1),'+00:00')
    if stamp==full[:10] and full[10:] in ('T00:00:00Z','T00:00:00+00:00'):
        return ((start,start+10),)
    if stamp==full[:10]+' '+full[11:16] and full[16:19]==':00':
        return ((start,start+10),' ',(start+11,start+16))
    raise ValueError('unbound native timestamp')

def _shownrow(row,clock):
    body=row.body
    if row.pair>=0 and row.stamp!=clock:
        head='\n[assistant @ '+row.stamp+'] '
        require(body.startswith(head,row.pair),'missing original second role')
        body=body[:row.pair]+'\n[assistant @ '+clock+'] '+body[row.pair+len(head):]
    return replace(row,stamp=clock,body=body)

def _group(w,run,originals):
    # Mixed full + minute/date aliases: only an ALREADY visible exact full
    # stamp may identify the common instant. No inferred UTC or precision.
    raw=run[0].raw
    full=raw if any(row.stamp==raw for row in run) else run[0].stamp
    require(all(row.raw==raw and (full==raw or row.stamp==full) for row in run),'mixed instants')
    clock=_display(full)
    at=w.pos
    ref0=len(w.refs)
    w.emit([_shownrow(row,clock) for row in run],'time',originals)
    marker=''.join(w.parts[-1:])  # end marker was emitted after the last span
    require(marker in ('\n[/user]','\n[/assistant]','\n[/time]'),'unclosed group')
    index=ref0
    for row,entry in zip(run,w.spans[-len(run):],strict=True):
        require(entry[:4]==originals[row.ix][:4],"bad scope origin")
        start,end=entry[-2:]
        while index<len(w.refs) and w.refs[index].start<end:
            e=w.refs[index]
            if e.start>=start:
                parts=[]
                for x in e.pieces:
                    if isinstance(x,str):parts.append(x);continue
                    lo,hi=x
                    require(at<=lo<hi<=start and hi-lo==len(clock),'unknown clock')
                    parts.extend(_clockref(full,row.stamp,lo))
                w.refs[index]=replace(e,pieces=tuple(parts))
            index+=1

def _single(w,row,originals):
    stamp=_display(row.stamp)
    i=len(w.refs)
    w.emit([_shownrow(row,stamp)],'',originals)
    if stamp==row.stamp:return
    for k in range(i,len(w.refs)):
        e=w.refs[k]
        parts=[]
        for x in e.pieces:
            if isinstance(x,str):parts.append(x);continue
            require(x[1]-x[0]==len(stamp),'clock length mismatch')
            parts.extend(_clockref(row.stamp,row.stamp,x[0]))
        w.refs[k]=replace(e,pieces=tuple(parts))

def _shared_clock(w,rows,origins):
    """A common HH:MM:SS with zone, explicit YYYY-MM-DD on every entry."""
    stamp=rows[0].raw
    clock=_display(stamp)[11:]
    first=w.pos
    offset=first+len('[time: ')
    w.edit('[time: '+clock+']\n')
    for j,row in enumerate(rows):
        require(row.stamp==row.raw and row.raw[10:]==stamp[10:], 'unsafe common clock')
        if j:w.edit('\n','\n\n')
        start=w.pos
        folded=row.role.startswith('fold-')
        speaker='user' if row.role=='user+assistant' else row.role
        original='[' if folded else '['+speaker+' @ '
        prefix='[' if folded else '['+speaker+'@'
        date_at=start+len(prefix)
        tail=(((offset,offset+len(clock)),) if _display(stamp)==stamp else
              ((offset,offset+len(clock)-1),'+00:00'))
        refs=((date_at,date_at+10),stamp[10],*tail)
        w.edit(prefix+row.stamp[:10]+'] ',original,*refs,'] ')
        if row.pair<0:w.add(row.body)
        else:
            w.add(row.body[:row.pair])
            w.edit('\n[assistant] ','\n[assistant @ ',*refs,'] ')
            w.add(row.body[row.pair+len('\n[assistant @ ')+len(row.stamp)+2:])
            w.paired+=1
        w.spans.append((*origins[row.ix][:4],start,w.pos))
    w.edit('\n[/time]')
    w.groups.append(fmt.Group(rows[0].ix,len(rows),'clock',first,w.pos))

def _batch(w,rows,originals):
    # Compare ordinary V14 grouping, contiguous exactly equal clocks,
    # and individual UTC short forms. The final gate re-bills all card bytes.
    if not rows:return
    if len(rows)==1:return _single(w,rows[0],originals)
    options=[]
    if (len({r.raw[:10] for r in rows})>1 and
            all(r.stamp==r.raw and r.raw[10:]==rows[0].raw[10:] for r in rows)):
        clock=fmt._Writer(w.pos)
        _shared_clock(clock,rows,originals)
        options.append(clock)
    for strategy in ('individual','equal','v14'):
        if strategy=='equal' and not any(x.raw==y.raw for x,y in zip(rows,rows[1:])):continue
        u=fmt._Writer(w.pos);i=0
        while i<len(rows):
            if i:u.add('\n\n')
            j=i+1
            if strategy=='v14':
                while j<len(rows) and rows[j].scope==rows[i].scope:j+=1
                u.batch(rows[i:j],originals,count)
            else:
                if strategy=='equal':
                    while j<len(rows) and rows[j].raw==rows[i].raw:j+=1
                    if len({x.stamp for x in rows[i:j]})>1 and not any(x.raw==x.stamp for x in rows[i:j]):j=i+1
                if j==i+1:_single(u,rows[i],originals)
                else:_group(u,rows[i:j],originals)
            i=j
        options.append(u)
    u=min(options,key=lambda q:count(''.join(q.parts)))
    for field in ('parts','refs','groups','spans'):getattr(w,field).extend(getattr(u,field))
    w.pos=u.pos;w.paired+=u.paired

def shown(layout,normal=None):
    """Return (Layout, billed tokens, n_groups). Inputs are native, never a second pass."""
    if normal is None:normal=a._shown(layout)
    raw=layout.text
    if (not layout.spans or any(tag in raw for tag in ('同上时间','本轮同刻','@ 同日','[同日'))
        or fmt.prior._BOUNDARY.search(raw) or
        re.search(r'\[\s*/\s*(?:time|user|assistant|date)\b|\[\s*(?:time|date)\s*:',normalize('NFKC',raw),re.I)):
        return normal
    items={i.item_id:i for i in a.p._all(layout.plan)}
    origins=tuple((s.item_id,s.root_id,s.source_version,s.channel,s.char_start,s.char_end) for s in layout.spans)
    rows=[fmt._row(layout,items,j,s) for j,s in enumerate(layout.spans)]
    w=fmt._Writer(0);end=0;run=[];prev=None
    for j,(span,row) in enumerate(zip(layout.spans,rows)):
        item=items[span.item_id]
        gap=raw[end:span.char_start]
        key=(item.span.path,item.session_id,span.channel) if row and item.span.path and item.session_id else None
        if run and (not key or key!=prev or gap!='\n\n'):
            _batch(w,run,origins);run=[]
        if not run:w.add(gap)
        if row:run.append(row)
        else:
            start=w.pos
            w.add(raw[span.char_start:span.char_end])
            w.spans.append((*origins[j][:4],start,w.pos))
        end=span.char_end;prev=key
    _batch(w,run,origins)
    w.add(raw[end:])
    text=''.join(w.parts)
    bill=count(text)
    if bill>=normal[1]:return normal
    proof=fmt.Card(text,tuple(w.spans),count(raw),bill,fmt.base._sha(raw),0,0,0,
            bill,bill,0,tuple(w.groups),sum(t.count for t in w.groups),tuple(w.refs),None,fmt.base._sha(text),w.paired)
    require(fmt.restore(proof).encode()==raw.encode(),'invalid reconstruction')
    require(len(w.spans)==len(layout.spans),'lost source')
    result=[]
    for j,(row,span,e) in enumerate(zip(rows,layout.spans,w.spans)):
        require(origins[j][:4]==e[:4],'changed identity or order')
        start,stop=e[4:]
        textpart=text[start:stop];item=items[span.item_id]
        if not row:require(textpart==raw[span.char_start:span.char_end],'changed unparsed record')
        else:
            body=row.body if row.pair<0 else item.user_text+'\n[assistant] '+item.assistant_text
            require(textpart.endswith(body),'changed role body')
        result.append(replace(span,char_start=start,char_end=stop))
    return replace(layout,text=text,spans=tuple(result)),bill,len(w.groups)

