from dataclasses import replace
import pytest
from reme.twinwake.steno_v3 import PipelineProfile,run_steno_v3,ChannelKind
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.l1_channels import build_dialogue_channel
from reme.twinwake.steno_v3.l3_arbiter import arbitrate_and_pack,_physical_neighbor
from reme.twinwake.steno_v3.contracts import AdjudicationPlan

HEAD='STENO_353_M02_HEAD_LAST1_GUARD'
NEIGHBOR='STENO_351_NEIGHBOR_GUARD'
ASSIST='STENO_351_ASSISTANT_GUARD'

def records(length):
    return [dict(id=str(i),turn=i,path='session/dialog/a.jsonl',session_id='a',start_line=i,
                 user=f'样例请求{i}',assistant='资料段'*length,timestamp='2026-01-01T01:00:00Z')
            for i in range(1,26)]

def read(length):
    rows=records(length)
    rows.append(dict(id='note',turn=25,path='note.md',text='样例记录',timestamp=rows[-1]['timestamp']))
    scores={str(i):-i for i in range(1,26)}
    rec=run_steno_v3(query='样例',raw_records=rows,now='2026-01-01T02:00:00Z',
                     profile=PipelineProfile(max_primary=8,total_budget=1400),
                     external_rank_scores=scores,r4_ids=list(scores))
    assert rec.commit_ok and rec.final_tokens<=1400
    return rec

def test_switches(monkeypatch):
    for k in (HEAD,NEIGHBOR,ASSIST):
        monkeypatch.delenv(k,raising=False)
    short,long=read(110),read(250)
    for k in (HEAD,NEIGHBOR,ASSIST):
        monkeypatch.setenv(k,'off' if k==ASSIST else '0')
    assert read(110).text.encode()==short.text.encode()
    assert not any(s.root_id=='25' for s in short.trace.delivered_spans)
    monkeypatch.setenv(HEAD,'1')
    active=read(110)
    assert any(s.root_id=='25' for s in active.trace.delivered_spans)
    assert len(active.plan.p1_primary)>len(short.plan.p1_primary)
    assert all(it.user_text in active.text for it in active.plan.p1_primary)
    monkeypatch.setenv(NEIGHBOR,'1')
    monkeypatch.setenv(ASSIST,'reserved')
    assert read(250).text.encode()==long.text.encode()

def neighbor_fixture():
    rows=records(1)
    rows[1]['assistant']='测试'*2000
    v=build_authorized_view(query='样例',raw_records=rows,now='2026-01-01T02:00:00Z',
                            profile=PipelineProfile(max_primary=6,total_budget=1000))
    scores={row['id']:1 for row in rows}
    items=build_dialogue_channel(v,precomputed_vec_scores=scores,include_record_ids=set(scores))[0]
    items=sorted(items,key=lambda x:x.turn)
    n=replace(items[1],item_id='nbr:2',channel=ChannelKind.NEIGHBOR,anchor_ids=('1',))
    adj=AdjudicationPlan((items[0],*items[2:9]),(),(),(n,),False,False,ranking_notes={'_guard_short':True})
    return v,adj,n

def test_neighbor_budget(monkeypatch):
    v,a,n=neighbor_fixture()
    monkeypatch.setenv(NEIGHBOR,'0')
    assert not arbitrate_and_pack(v,a).p3_neighbors
    monkeypatch.setenv(NEIGHBOR,'1')
    plan=arbitrate_and_pack(v,a)
    assert len(plan.p3_neighbors)==1 and 0<plan.p3_neighbors[0].metadata['_neighbor_cost']<=160
    assert plan.ledger.final_tokens<=1000 and n.user_text in plan.text_overrides[n.item_id]
    for bad in (replace(n,session_id='b'),replace(n,anchor_ids=()),replace(n,turn=4),
                replace(n,span=replace(n.span,path='b')),replace(n,anchor_ids=('404',))):
        assert not _physical_neighbor(v,bad,a.primary_items)
        assert not arbitrate_and_pack(v,replace(a,refill_candidates=(bad,))).p3_neighbors
    assert not _physical_neighbor(replace(v,revoked_ids={'2'}),n,a.primary_items)
    assert not _physical_neighbor(replace(v,scoped_filter_active=True),n,a.primary_items)
    assert not _physical_neighbor(v,n,())
def test_pressure_recovers_core_without_changing_users(monkeypatch):
    monkeypatch.setenv(HEAD,'1')
    packet=read(110)
    assert len(packet.plan.p1_primary)>=8
    assert all(it.user_text in packet.text for it in packet.plan.p1_primary)
    cheap=read(1)
    monkeypatch.setenv(HEAD,'0')
    assert cheap.text==read(1).text
