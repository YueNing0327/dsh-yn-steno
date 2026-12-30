"""Synthetic P1 display fixtures. No network, service or benchmark inputs."""
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from reme.twinwake.steno_v3 import l4_renderer as renderer
from reme.twinwake.steno_v3.contracts import (
    AuthorizedView, BudgetLedger, ChannelKind, EvidenceItem, PackingPlan, PipelineProfile, SpanRef,
)
from reme.twinwake.steno_v3.p1_display import inverse_receipt
from reme.twinwake.steno_v3.refill_checks import delivered_items, only_insertion

DATE = "STENO_351_INLINE_DATE"
UPDATE = "STENO_351_UPDATE_BADGE"
BADGE = "[后续更新·以此为准]"


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    for key in (DATE, UPDATE, DATE + "_MAX_HITS", DATE + "_MAX_TOK", UPDATE + "_MAX"):
        monkeypatch.delenv(key, raising=False)


def item(index, user, ts=None, **kwargs):
    key = str(index)
    return EvidenceItem(key, ChannelKind.DIALOGUE, SpanRef(key, "synthetic", source_version="test"),
                        user, user_text=user, timestamp=ts or f"2024-01-{index:02d}T10:00:00Z", **kwargs)


def draft(*items, overrides=None):
    return dict(p1_primary=items, p1_anchored=(), p2_verbatim=(), p2_date_clues=(),
                p2_events=(), p2_broad=(), p3_neighbors=(), p3_recent=(), text_overrides=overrides or {})


def commit(*items, overrides=None, revoked=(), budget=4500):
    view = AuthorizedView("synthetic", "test", "test", datetime(2026, 1, 1, tzinfo=timezone.utc),
                          None, "v1", None, frozenset(), (), PipelineProfile(total_budget=budget),
                          live_auth_checker=lambda key, *_: key not in revoked)
    plan = PackingPlan(**draft(*items, overrides=overrides), dropped_reasons={}, ledger=BudgetLedger(*([0]*14)))
    return renderer.commit_and_render(view, plan, l1_counts={}, l2_primary_ids=(), l2_dropped={})


def test_off_and_inverse(monkeypatch):
    items = [item(i, "昨天（2001-01-01）今天明天后天") for i in range(1, 4)]
    old = commit(*items)
    monkeypatch.setenv(DATE, "off")
    monkeypatch.setenv(UPDATE, "off")
    assert commit(*items) == old
    monkeypatch.setenv(DATE, "strict")
    result = commit(*items)
    assert result.commit_ok and commit(*items) == result
    assert renderer.dry_run_tokens(**draft(*items)) == result.final_tokens
    assert result.text.count("昨天（2001-01-01）") == 3
    assert all(s.user_verbatim_intact for s in result.trace.delivered_spans)
    stats = renderer.display_stats(result)
    assert stats["inline_date_hits"] == 4
    assert 0 < stats["inline_date_tokens"] == result.final_tokens - old.final_tokens <= 64
    assert inverse_receipt(result).text == old.text
    assert delivered_items(result) == tuple(items)
    assert only_insertion(commit(items[0], items[2]), result, items[1])
    monkeypatch.setenv(DATE + "_MAX_HITS", "1")
    assert renderer.display_stats(commit(*items))["inline_date_hits"] == 1
    monkeypatch.setenv(DATE + "_MAX_TOK", "1")
    assert commit(*items).text == old.text


@pytest.mark.parametrize("ts,phrase,expected", [
    ("2024-02-28T23:57:00-09:00", "明天", "2024-02-29"),
    ("2024-03-01T00:02:00+09:00", "昨天", "2024-02-29"),
    ("2024-12-31T21:02:00Z", "tomorrow", "2025-01-01"),
    ("2025-01-01T01:02:00Z", "昨天", "2024-12-31"),
])
def test_dates(monkeypatch, ts, phrase, expected):
    monkeypatch.setenv(DATE, "strict")
    assert phrase + "(" + expected in commit(item(1, phrase, ts)).text


@pytest.mark.parametrize("text", [
    "https://synthetic/明天", "\x60明天\x60", "date: 明天", '{"when":"明天"}', "她说“明天”", "> 明天",
    "昨天(2023-03-01 周三)", "明天（2023-03-01）", "下周三", "~~~\n明天\n~~~",
])
def test_protected(monkeypatch, text):
    monkeypatch.setenv(DATE, "strict")
    assert not renderer.display_stats(commit(item(1, text)))["inline_date_hits"]


def test_fold_and_time(monkeypatch):
    monkeypatch.setenv(DATE, "strict")
    for ts in (None, "bad", "2024-01-01", "2024-01-01T03:04:05"):
        assert not renderer.display_stats(commit(replace(item(1, "今天"), timestamp=ts)))["inline_date_hits"]
    row = item(1, "昨天（2021-11-11）", assistant_text="明天去。后天回来。")
    folded = {"1": "用户：昨天（2021-11-11）\n助手：后天回来。"}
    r = commit(row, overrides=folded)
    assert "后天(2024-01-03" in r.text and "明天" not in r.text
    assert renderer.dry_run_tokens(**draft(row, overrides=folded)) == r.final_tokens
    assert not commit(row, overrides={"1": "用户：昨(2022-01-01)天"}).trace.delivered_spans[0].user_verbatim_intact
    assert not commit(item(1, "今天" + "字"*6000), budget=10000).commit_ok


def test_explicit_and_revocation(monkeypatch):
    old = item(1, "我的会议定在周一")
    new = item(2, "我的会议改到周二", supersedes_ids=("1",))
    monkeypatch.setenv(UPDATE, "explicit")
    result = commit(old, new)
    assert result.text.count(BADGE) == renderer.display_stats(result)["update_badges"] == 1
    assert result.final_tokens == renderer.dry_run_tokens(**draft(old, new))
    assert BADGE not in commit(new).text
    assert BADGE not in commit(old, replace(new, supersedes_ids=())).text
    assert BADGE not in commit(old, new, overrides={"2": "用户：我的会议"}).text
    for key in ("1", "2"):
        assert BADGE not in commit(old, new, revoked=(key,)).text
    tagged = replace(new, metadata={"status_tag": "latest_update"})
    assert "最新生效" in commit(old, tagged).text and BADGE not in commit(old, tagged).text
    assert "最新生效" not in commit(old, tagged, revoked=("1",)).text
    recent = item(3, "我的会议改到周三", supersedes_ids=("2",))
    assert commit(old, new, recent).text.count(BADGE) == 1
    assert BADGE not in commit(old, new, replace(recent, user_text="会议已取消")).text


@pytest.mark.parametrize("unsafe", [
    "如果我的会议改到周二", "我的会议没改到周二", "她说我的会议改到周二", "他的会议改到周二",
    "我的行程改到周二", "我的会议改到周二吗？", "我的会议改到已取消", "我的会议改到cancelled", "我的会议改到revoked",
])
def test_unsafe(monkeypatch, unsafe):
    monkeypatch.setenv(UPDATE, "strict_lexical")
    assert BADGE not in commit(item(1, "我的会议定在周一"), item(2, unsafe, supersedes_ids=("1",))).text


def test_lexical(monkeypatch):
    monkeypatch.setenv(UPDATE, "strict_lexical")
    old = item(1, "我的预算是100元")
    new = item(2, "我的预算改为200元")
    assert BADGE in commit(old, new).text
    for metadata in ({"status_tag": "cancelled"}, {"status": "revoked"}, {"cancelled": True}, {"domain": "other"}):
        assert BADGE not in commit(old, replace(new, metadata=metadata)).text
    for other in (replace(new, timestamp=old.timestamp), replace(new, timestamp=None),
                  replace(new, supersedes_ids=("missing",)), replace(new, user_text="我的预算是200元")):
        assert BADGE not in commit(old, other).text


@pytest.mark.parametrize("status", ["active", "cancelled", "revoked", "已取消"])
def test_pipeline_status_chain(monkeypatch, status):
    from reme.twinwake.steno_v3 import run_steno_v3

    rows = [
        dict(id="1", turn=1, path="synthetic.jsonl", user="我的会议定在周一", timestamp="2024-01-01T12:00:00Z"),
        dict(id="2", turn=2, path="synthetic.jsonl", user="我的会议改到明天", timestamp="2024-01-02T12:00:00Z",
             supersedes_ids=["1"], status=status),
    ]

    def run():
        return run_steno_v3(query="我的会议", raw_records=rows, now="2025-02-01T12:00:00Z",
                            external_rank_scores={"1": 1, "2": 1}, r4_ids=["1", "2"])

    baseline = run()
    monkeypatch.setenv(UPDATE, "explicit")
    result = run()
    stats = renderer.display_stats(result)
    assert result.commit_ok and stats["update_badges"] == 0
    if status == "active":
        assert stats["existing_update_labels"] == 1
        assert result.text == baseline.text
    else:
        assert "最新生效" not in result.text and stats["existing_update_labels"] == 0
    monkeypatch.setenv(DATE, "strict")
    combined = run()
    assert renderer.display_stats(combined)["inline_date_hits"] == (status != "revoked")


def test_latest_revoked_does_not_promote_prior(monkeypatch):
    monkeypatch.setenv(UPDATE, "explicit")
    result = commit(item(1, "我的会议定在周一"), item(2, "我的会议改到周二", supersedes_ids=("1",)),
                    item(3, "我的会议改到周三", supersedes_ids=("2",)), revoked=("3",))
    assert BADGE not in result.text and "周三" not in result.text


def test_embedded_subject_and_object_are_not_a_match(monkeypatch):
    monkeypatch.setenv(UPDATE, "explicit")
    result = commit(item(1, "我们在北京的会议定在周一"), item(2, "我们在上海的会议改到周二", supersedes_ids=("1",)))
    assert BADGE not in result.text


def test_badge_cap_and_provenance(monkeypatch):
    monkeypatch.setenv(UPDATE, "strict_lexical")
    rows = [item(i, "我的" + name + "预算是100元") for i, name in enumerate("甲乙丙", 1)]
    rows += [item(i, "我的" + name + "预算改为200元") for i, name in enumerate("甲乙丙", 4)]
    assert renderer.display_stats(commit(*rows))["update_badges"] == 2
    monkeypatch.setenv(UPDATE + "_MAX", "1")
    assert renderer.display_stats(commit(*rows))["update_badges"] == 1
    assert renderer.display_stats(commit(item(1, BADGE)))["update_badges"] == 0


@pytest.mark.parametrize("changes", [
    {"domain": "elsewhere"},
    {"status": "active", "extra": {"status": "cancelled"}},
    {"cancelled": True},
])
def test_conflicting_authority_is_not_promoted(monkeypatch, changes):
    from reme.twinwake.steno_v3 import run_steno_v3

    monkeypatch.setenv(UPDATE, "explicit")
    rows = [
        dict(id="1", turn=1, user="我的会议定在周一", timestamp="2024-01-01T12:00:00Z"),
        dict(id="2", turn=2, user="我的会议改到明天", timestamp="2024-01-02T12:00:00Z",
             supersedes_ids=["1"], **changes),
    ]
    result = run_steno_v3(query="我的会议", raw_records=rows, now="2025-02-01T12:00:00Z",
                          external_rank_scores={"1": 1, "2": 1}, r4_ids=["1", "2"])
    assert result.commit_ok and len(result.trace.delivered_spans) == 2
    assert BADGE not in result.text and "最新生效" not in result.text


def test_request_reset_after_error(monkeypatch):
    from types import SimpleNamespace
    from reme.twinwake.steno_v3 import p1_context

    @p1_context.with_p1_context
    def attempt(self, view):
        monkeypatch.setenv(DATE, "off")
        assert p1_context.setting(DATE) == "strict"
        assert p1_context.records() == view.records
        raise RuntimeError

    monkeypatch.setenv(DATE, "strict")
    with pytest.raises(RuntimeError):
        attempt(None, SimpleNamespace(records=(SimpleNamespace(record_id="x"),)))
    assert p1_context.setting(DATE) == "off" and not p1_context.records()
