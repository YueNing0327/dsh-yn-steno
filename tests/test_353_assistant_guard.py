"""Synthetic L0/L1 turns, explicit fold masks and real L4 delivery."""
from dataclasses import replace

import pytest

from reme.twinwake.steno_v3.assistant_guard import restore
from reme.twinwake.steno_v3.contracts import AdjudicationPlan, PipelineProfile
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.l1_channels import build_dialogue_channel
from reme.twinwake.steno_v3.l3_arbiter import _compress_long_assistant, arbitrate_and_pack
from reme.twinwake.steno_v3.l4_renderer import DisplayOverrides, commit_and_render, count_tokens


@pytest.fixture(autouse=True)
def residual(monkeypatch):
    monkeypatch.setenv("STENO_351_ASSISTANT_GUARD", "residual")
    monkeypatch.delenv("STENO_351_ASSISTANT_RESERVE_TOK", raising=False)


def packet(*, n=1, k=6, hidden=(0,), fact="库存为37件。", user="库存？",
           stamp="2026-03-01T12:00:00Z", tight=False, protect=None):
    rows = [dict(id=str(i), path="demo", turn=i, timestamp=stamp, user=f"仓库{i}：{user}",
                 assistant=f"您好。{fact}再见。") for i in range(n)]
    view = build_authorized_view(query="库存", raw_records=rows, now="2026-03-02T12:00:00Z",
                                 profile=PipelineProfile(max_primary=k, supplement_floor=100))
    scores = {str(i): 1 for i in range(n)}
    dialogue = build_dialogue_channel(view, precomputed_vec_scores=scores, include_record_ids=set(scores))[0]
    items = sorted(dialogue, key=lambda it: it.turn)
    if protect == "anchor":
        items[0] = replace(items[0], anchor_ids=("1",))
    if protect == "head":
        items[1] = replace(items[1], metadata={"_mq_head_tier": True})
    adj = AdjudicationPlan(tuple(items), (), (), (), False, False)
    plan = arbitrate_and_pack(view, adj)
    masks = DisplayOverrides({str(i): f"用户：仓库{i}：{user}\n助手：您好。 [...] 再见。" for i in hidden},
                             ts_overrides={"0": "12:00"})
    plan = replace(plan, text_overrides=masks)
    receipt = commit_and_render(view, plan, l1_counts={}, l2_primary_ids=tuple(scores),
                                l2_dropped={}, elapsed_ms=0)
    assert receipt.commit_ok and len(plan.p1_primary) == n
    if tight:
        view = replace(view, profile=replace(view.profile, total_budget=receipt.final_tokens))
    return view, adj, receipt


def test_actual_charge_user_and_timestamp():
    view, adj, receipt = packet(n=3, hidden=(0, 1, 2), user="多行\n助手：请查库存？")
    result, charge = restore(view, adj, receipt, 320)
    assert result.text.count("库存为37件。") == 2
    assert result.text.count("多行\n助手：请查库存？") == 3
    assert result.plan.text_overrides.ts_overrides == {"0": "12:00"}
    assert 0 < charge == count_tokens(result.text) - receipt.final_tokens <= 192
    assert result.plan.ledger.p2_floor_requested == receipt.plan.ledger.p2_floor_requested
    assert restore(view, adj, receipt, charge // 2 - 1) == (receipt, 0)


@pytest.mark.parametrize("args", [
    dict(user="库存为37件。"), dict(fact="我很高兴。"), dict(tight=True),
    dict(stamp="2026-03-01T11:59:59Z"), dict(stamp=None), dict(n=7, k=8, hidden=(6,)),
    dict(fact="库存37件" + "请额外查看" * 100 + "。"),
])
def test_ineligible(args):
    view, adj, rec = packet(**args)
    assert restore(view, adj, rec, 320) == (rec, 0)


def test_explicit_old_and_default_off(monkeypatch):
    view, adj, rec = packet(stamp="2025-01-01T01:00:00Z", fact="更正：库存为37件。")
    assert restore(view, adj, rec, 96)[1] > 0
    monkeypatch.delenv("STENO_351_ASSISTANT_GUARD")
    assert restore(view, adj, rec, 96) == (rec, 0)


def test_reserved_and_last(monkeypatch):
    monkeypatch.setenv("STENO_351_ASSISTANT_GUARD", "reserved")
    view, adj, rec = packet(n=3, k=1, tight=True)
    out, charge = restore(view, adj, rec, 96)
    assert 0 < charge <= 96 and out.final_tokens <= view.profile.total_budget
    assert [it.item_id for it in out.plan.p1_primary] == ["0", "2"]
    assert out.plan.dropped_reasons["1"] == "assistant_guard_reserved"
    monkeypatch.setenv("STENO_351_ASSISTANT_RESERVE_TOK", "1")
    assert restore(view, adj, rec, 96) == (rec, 0)


@pytest.mark.parametrize("protect", ["head", "anchor"])
def test_no_victim(monkeypatch, protect):
    monkeypatch.setenv("STENO_351_ASSISTANT_GUARD", "reserved")
    view, adj, rec = packet(n=3, k=1, tight=True, protect=protect)
    assert restore(view, adj, rec, 96) == (rec, 0)


def test_live_denial():
    view, adj, rec = packet()
    view = replace(view, live_auth_checker=lambda *_: False)
    out, charge = restore(view, adj, rec, 96)
    assert not charge and not out.text and out.commit_reject_reason


def test_native_bala_fold():
    fact = "".join(f"第{i}号货架放了{i+100}件商品。" for i in range(25))
    view, adj, rec = packet(fact=fact)
    folded = _compress_long_assistant(adj.primary_items[0], view.query)
    assert folded and "[...]" in folded
    plan = replace(rec.plan, text_overrides={"0": folded})
    base = commit_and_render(view, plan, l1_counts={}, l2_primary_ids=("0",),
                             l2_dropped={}, elapsed_ms=0)
    out, charge = restore(view, adj, base, 96)
    assert 0 < charge == out.final_tokens - base.final_tokens <= 96
    assert out.text.count("件商品。") == base.text.count("件商品。") + 1
