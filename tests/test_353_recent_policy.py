"""Synthetic records only. No snapshots, embeddings, or external services."""
from dataclasses import replace

import pytest

from reme.twinwake.steno_v3 import PipelineProfile, run_steno_v3
from reme.twinwake.steno_v3 import recent_policy as policy
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.l1_channels import build_dialogue_channel
from reme.twinwake.steno_v3.l2_adjudicator import latest_authorized_dialogue_id

MODE = "STENO_353_RECENT_POLICY"
FIX = "STENO_353_LAST1_UNSIGNED_FIX"
NOW = "2026-01-02T12:00:00Z"


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for key in (MODE, FIX, "STENO_353_M02_HEAD_LAST1_GUARD", "STENO_351_NEIGHBOR_GUARD",
                "STENO_351_ASSISTANT_GUARD"):
        monkeypatch.delenv(key, raising=False)


def row(i, **kwargs):
    return dict(id=str(i), turn=i, path="session/dialog/s.jsonl", start_line=i, session_id="s",
                user=f"采购零件编号{i}", assistant=f"库存还有{i}件", timestamp=NOW) | kwargs


def view(rows, **kwargs):
    return build_authorized_view(query="采购", raw_records=rows, now=NOW, **kwargs)


def packet(rows, **kwargs):
    return run_steno_v3(query="采购", raw_records=rows, now=NOW, **kwargs)


def test_tie_and_outside_pool(monkeypatch):
    note = dict(id="n", turn=2, path="note.md", text="临时索引", timestamp=NOW, extra={"_note_body": True})
    rows = [row(1), row(2, user=""), note]
    v = view(rows)
    assert latest_authorized_dialogue_id(v.records) == "n"
    assert policy.latest_speaker(v, ()).item_id == "2"
    monkeypatch.setenv(FIX, "1")
    result = packet([row(1), row(2, user="特殊命令", assistant="已记录"), note])
    assert "2" in [it.item_id for it in result.plan.p1_primary]


def test_24_hours_cutoff_and_revocation():
    rows = [row(1, timestamp="2026-01-01T12:00:00Z"), row(2, timestamp="2026-01-01T11:59:59Z"),
            row(3, timestamp="2026-01-02T12:00:01Z"), row(4), row(5, user="谢谢！", assistant="不客气。"),
            row(6, known_at="2026-01-02T12:00:01Z"), row(7, timestamp="invalid"), row(8),
            row(9, extra={"_note_body": True}), row(10)]
    v = view(rows, revoked_ids={"4"}, cutoff_turn=9)
    assert [v.records[i].turn for i in policy.select_recent(v)] == [8, 1]


def test_cap_and_normalized_duplicates():
    v = view([row(i) for i in range(20)] + [row(20, user="采购零件编号19！", assistant="库存还有19件")])
    assert [v.records[i].turn for i in policy.select_recent(v)] == [20, 18, 17, 16, 15, 14, 13, 12]


@pytest.mark.parametrize("mode", ["candidates", "display"])
def test_dual_route(monkeypatch, mode):
    v = view([row(1), row(2, is_recent=True), row(3, user="投递地点更改", assistant="")])
    old, _, recent, _ = build_dialogue_channel(v, max_pool=1, precomputed_bm25=[3, 1, 0])
    assert [it.turn for it in old] == [1] and [it.turn for it in recent] == [2]
    monkeypatch.setenv(MODE, mode)
    main, _, recent, _ = build_dialogue_channel(v, max_pool=1, precomputed_bm25=[3, 1, 0])
    assert {it.turn for it in main if it.metadata.get("recent_candidate")} == {1, 2, 3}
    assert not recent
    assert "2" in packet([row(1), row(2, is_recent=True)]).trace.l2_primary_ids


def test_off_bytes_and_long_bypass(monkeypatch):
    rows = [row(i, assistant="零件" * 320) for i in range(1, 15)] + [row(15, is_recent=True)]
    baseline = packet(rows)
    monkeypatch.setenv(MODE, "off")
    monkeypatch.setenv(FIX, "0")
    assert packet(rows).text.encode() == baseline.text.encode()
    monkeypatch.setenv(FIX, "1")
    monkeypatch.setenv(MODE, "display")
    assert packet(rows).text.encode() == baseline.text.encode()


def test_residual_transaction(monkeypatch):
    monkeypatch.setenv(MODE, "display")
    rows = [row(1), row(2)]
    v = view(rows)
    pool, *_ = build_dialogue_channel(v)
    base = packet(rows[:1])
    from reme.twinwake.steno_v3.contracts import AdjudicationPlan
    adj = AdjudicationPlan(tuple(pool), (), (), (), False, False)
    added = policy.supplement(v, adj, base, pool, 320)
    charge = added.final_tokens - base.final_tokens
    assert len(added.plan.p3_recent) == 1 and 0 < charge <= 320
    assert added.plan.p1_primary == base.plan.p1_primary
    assert added.plan.ledger.final_tokens == added.final_tokens <= 4500
    assert policy.supplement(v, adj, base, pool, charge - 1) is base
    assert policy.supplement(v, adj, base, pool, 0) is base
    tight = replace(v, profile=PipelineProfile(total_budget=added.final_tokens - 1))
    assert policy.supplement(tight, adj, base, pool, 320) is base
    assert policy.supplement(v, adj, added, pool, 320) is added
    denied = replace(v, live_auth_checker=lambda rid, *_: rid != "2")
    rejected = policy.supplement(denied, adj, base, pool, 320)
    assert rejected.commit_reject_reason and not rejected.plan.p3_recent


def test_real_shared_allowance(monkeypatch):
    from reme.twinwake.steno_v3 import assistant_guard
    monkeypatch.setenv(MODE, "display")
    monkeypatch.setenv("STENO_351_ASSISTANT_GUARD", "residual")
    monkeypatch.setenv("STENO_351_NEIGHBOR_GUARD", "1")
    observed = []
    monkeypatch.setattr(assistant_guard, "restore", lambda v, a, rec, limit: (rec, 192))
    monkeypatch.setattr(policy, "supplement", lambda v, a, rec, pool, n: observed.append(n) or rec)
    packet([row(1), row(2)])
    assert observed == [128]


def test_exact_long_boundary(monkeypatch):
    from reme.twinwake.steno_v3.l2_adjudicator import is_long_pool
    v = view([row(i) for i in range(12)])
    items = build_dialogue_channel(v)[0]
    assert len(items) == 12
    exact = [replace(it, text="x" * 600) for it in items]
    assert is_long_pool(v.profile, exact, None)
    exact[0] = replace(exact[0], text="x" * 599)
    assert not is_long_pool(v.profile, exact, None)


def test_last_cannot_displace_distinct_pairs_or_top_six():
    from reme.twinwake.steno_v3.contracts import AdjudicationPlan
    rows = [row(i) for i in range(1, 10)]
    base = packet(rows[:-1])
    assert len(base.plan.p1_primary) == 8
    v = view(rows)
    last = policy.latest_speaker(v, ())
    adj = AdjudicationPlan(base.plan.p1_primary, (), (), (), False, False, ranking_notes={"_speaker_last": last})
    tiny = replace(v, profile=PipelineProfile(total_budget=base.final_tokens))
    huge = replace(last, user_text="x" * 2000, text="用户：" + "x" * 2000 + "\n助手：" + last.assistant_text)
    tiny = replace(tiny, records=(*v.records[:-1], replace(v.records[-1], user_text=huge.user_text)))
    assert policy.supplement(tiny, replace(adj, ranking_notes={"_speaker_last": huge}), base, (), 320) is base
    out = policy.supplement(v, adj, base, (), 320)
    assert out.plan.p1_primary == (*base.plan.p1_primary, last)
    assert out.plan.p2_verbatim == base.plan.p2_verbatim
    assert all(it.assistant_text in out.text for it in base.plan.p1_primary)


def test_maximum_joint_charge(monkeypatch):
    from reme.twinwake.steno_v3.contracts import AdjudicationPlan
    monkeypatch.setenv(MODE, "display")
    rows = [row(1), row(2)]
    v = view(rows)
    pool = build_dialogue_channel(v)[0]
    base = packet(rows[:1])
    adj = AdjudicationPlan(tuple(pool), (), (), (), False, False)
    cost = policy.supplement(v, adj, base, pool, 320).final_tokens - base.final_tokens
    neighbor = 128
    restored = 320 - neighbor - cost
    assert 0 < restored <= 192
    assert policy.supplement(v, adj, base, pool, 320 - neighbor - restored).plan.p3_recent
    assert not policy.supplement(v, adj, base, pool, 320 - neighbor - restored - 1).plan.p3_recent
