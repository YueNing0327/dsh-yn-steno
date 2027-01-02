"""Unit tests for Steno 3.5.3 Rush-58 Stage 1 switches (all synthetic, zero benchmark text).

Covers all 4 strictly independent opt-in switches (all default OFF = 0):
1. STENO_353_STAGE1_BUGFIX:
   - p2_events (temporal) & p2_broad write back packed_roots (no cross-phase duplication).
   - _note_body derived notes deduplicate against packed P1 source turns (by origin_root_id /
     (session_id, origin_turn|source_turn)) without suppressing update notes that supersede older turns.
   - Write-10 metadata passthrough (five4_op, five4_target, supersedes_ids, origin_turn,
     source_turn, origin_root_id, vec_score, bm25_score) via reme_adapter -> L0 -> L1.
2. STENO_353_M02_TIERED_PACK:
   - Long-turn pressure lowers p2_floor (600 -> 250) when P2 has no high-conf due/state-change
     and prioritizes skipped_primary_for_space ahead of low-priority P2 expansion.
   - High-conf P2 (due clue / supersedes / temporal_mode) preserves p2_floor=600.
   - Tiered rendering leaves Top-6 untouched; seats >= 7 preserve verbatim user text, fold/omit
     non-dependent long assistant text (retaining unique negation/time anchor), or keep compact
     factual assistant slice when user explicitly references/depends on assistant.
   - Dead rule: tokens freed by tiered rendering NEVER pull in non-L2 background candidates.
3. STENO_353_LONG_LAST1_GUARD:
   - Removes short=True blind spot for long-turn corpora, protecting immediately preceding
     real dialogue turn (excluding _note_body) at a soft-capped seat after Top-6.
4. STENO_353_NARROW_RECENT_DAILY (Arm B only, zero Arm A):
   - Hard long-distance interception (0 triggers when Top-6 > 24h and no near-time cue).
   - Strict 24h intraday trigger, post-Top-6 displacement only, zero Arm A module present.
Plus:
- Default-OFF 100% bit-exact parity across all 4 switches.
- Zero causal leakage (cutoff_turn, future timestamp, future known_at, revoked_ids).
- Hard 4,500-token budget invariant under all individual and combined switch settings.
"""
from __future__ import annotations

from datetime import datetime
import importlib
from types import SimpleNamespace

import pytest

from reme.twinwake.steno_v3 import PipelineProfile, StenoV3Pipeline, run_steno_v3
from reme.twinwake.steno_v3.contracts import (
    AdjudicationPlan,
    ChannelKind,
    EvidenceItem,
    SpanRef,
)
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.l1_channels import build_dialogue_channel, build_verbatim_channel
from reme.twinwake.steno_v3.l3_arbiter import arbitrate_and_pack
from reme.twinwake.steno_v3.l4_renderer import count_tokens
from reme.twinwake.steno_v3.narrow_recent_daily import (
    ENV_NARROW_RECENT_BUDGET,
    ENV_NARROW_RECENT_DAILY,
    ENV_NARROW_RECENT_PAIR_CAP,
)
from reme.twinwake.steno_v3.reme_adapter import evidence_map_to_records
from reme.twinwake.steno_v3.stage1_guards import (
    ENV_LONG_LAST1_GUARD,
    ENV_LONG_LAST1_MAX_TOK,
    ENV_LONG_LAST1_SEAT,
    ENV_M02_LOW_P2_FLOOR,
    ENV_M02_PROTECT_HEAD,
    ENV_M02_TIERED_PACK,
    ENV_STAGE1_BUGFIX,
    is_assistant_heavy_doc_qa,
    tiered_compact_body,
)

NOW = "2026-06-10T18:00:00+08:00"
NOW_DT = datetime.fromisoformat(NOW)

ALL_STAGE1_ENVS = (
    ENV_STAGE1_BUGFIX,
    ENV_M02_TIERED_PACK,
    ENV_M02_LOW_P2_FLOOR,
    ENV_M02_PROTECT_HEAD,
    ENV_LONG_LAST1_GUARD,
    ENV_LONG_LAST1_MAX_TOK,
    ENV_LONG_LAST1_SEAT,
    ENV_NARROW_RECENT_DAILY,
    ENV_NARROW_RECENT_BUDGET,
    ENV_NARROW_RECENT_PAIR_CAP,
)


@pytest.fixture(autouse=True)
def clean_stage1_env(monkeypatch):
    for key in (
        *ALL_STAGE1_ENVS,
        "STENO_353_RECENT_POLICY",
        "STENO_353_M02_HEAD_LAST1_GUARD",
        "STENO_351_NEIGHBOR_GUARD",
        "STENO_351_ASSISTANT_GUARD",
        "STENO_353_LAST1_UNSIGNED_FIX",
    ):
        monkeypatch.delenv(key, raising=False)


def _turn(
    i: int,
    *,
    session: str = "s1",
    user: str | None = None,
    assistant: str | None = None,
    ts: str = "2026-06-01T10:00:00+08:00",
    known_at: str | None = None,
    **extra_fields,
) -> dict:
    return {
        "id": f"t{i}",
        "turn": i,
        "path": f"session/dialog/{session}.jsonl",
        "start_line": i,
        "end_line": i,
        "session_id": session,
        "user": user if user is not None else f"第{i}轮记录，编号K{i:03d}，工作项目例行同步。",
        "assistant": assistant if assistant is not None else f"已记录编号K{i:03d}的例行工作状态。",
        "timestamp": ts,
        "known_at": known_at or ts,
        **extra_fields,
    }


def _long_asst(tag: str, n_sents: int = 24) -> str:
    return " ".join(
        f"这是关于主题{tag}的第{k}段详细背景说明与通用概念阐述，便于后续回顾参考。"
        for k in range(1, n_sents + 1)
    )


def _note(
    nid: str,
    *,
    origin_turn: int,
    publish_seq: int,
    item: str,
    text: str,
    ts: str = "2026-06-01T10:00:00+08:00",
    known_at: str | None = None,
    session: str = "s1",
    five4_op: str = "new",
    status: str = "active",
    supersedes_ids: tuple[str, ...] = (),
    five4_target: str = "",
    origin_root_id: str | None = None,
    date_clue_text: str = "",
) -> dict:
    extra = {
        "_note_body": True,
        "five4_op": five4_op,
        "five4_item": item,
        "source_turn": publish_seq,
        "publish_seq": publish_seq,
        "origin_turn": origin_turn,
    }
    if five4_target:
        extra["five4_target"] = five4_target
    if origin_root_id:
        extra["origin_root_id"] = origin_root_id
    if date_clue_text:
        extra["date_clue_text"] = date_clue_text
    return {
        "id": nid,
        "path": f"notes/{nid}.md",
        "start_line": 1,
        "end_line": 1,
        "session_id": session,
        "turn": publish_seq,
        "timestamp": ts,
        "known_at": known_at or ts,
        "user": "",
        "assistant": "",
        "text": f"{item}：{text}",
        "supersedes_ids": supersedes_ids,
        "five4_op": five4_op,
        "five4_item": item,
        "status": status,
        "extra": extra,
    }


# ---------------------------------------------------------------------------
# 0. Default-OFF bit-exact zero-diff parity + zero Arm A check
# ---------------------------------------------------------------------------


def test_default_off_bit_exact_zero_diff(monkeypatch):
    turns = [
        _turn(
            i,
            session="s1",
            ts=f"2026-06-01T10:{i:02d}:00+08:00",
            user=f"第{i}轮讨论了项目代号M{i:02d}的详细配置与里程碑。",
            assistant=_long_asst(f"M{i:02d}", 12),
        )
        for i in range(1, 16)
    ]
    turns.append(
        _turn(
            16,
            session="s2",
            ts="2026-06-10T17:15:00+08:00",
            user="刚才确认新仓地址改到北楼408，预算1200元。",
            assistant="已记录北楼408与1200元预算。",
        )
    )
    notes = [
        _note(
            "n_5",
            origin_turn=5,
            publish_seq=6,
            item="项目M05",
            text="项目代号M05里程碑配置摘要。",
            origin_root_id="t5",
            ts="2026-06-01T10:05:00+08:00",
        )
    ]
    ext = {f"t{i}": 100.0 - float(i) for i in range(1, 16)}
    ext["t16"] = -5.0
    vec = {f"t{i}": 0.55 for i in range(1, 17)}
    vec["n_5"] = 0.70
    prof = PipelineProfile(max_primary=12, total_budget=4500)

    r_unset = run_steno_v3(
        query="请梳理项目M05的配置以及刚才北楼地址是什么？",
        raw_records=turns + notes,
        now=NOW,
        cutoff_turn=16,
        profile=prof,
        precomputed_vec_scores=vec,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )

    for key in (
        ENV_STAGE1_BUGFIX,
        ENV_M02_TIERED_PACK,
        ENV_LONG_LAST1_GUARD,
        ENV_NARROW_RECENT_DAILY,
    ):
        monkeypatch.setenv(key, "0")

    r_zero = run_steno_v3(
        query="请梳理项目M05的配置以及刚才北楼地址是什么？",
        raw_records=turns + notes,
        now=NOW,
        cutoff_turn=16,
        profile=prof,
        precomputed_vec_scores=vec,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )

    assert r_unset.commit_ok and r_zero.commit_ok
    assert r_unset.text.encode("utf-8") == r_zero.text.encode("utf-8")
    assert r_unset.final_tokens == r_zero.final_tokens <= 4500
    assert r_unset.plan.p1_primary == r_zero.plan.p1_primary
    assert r_unset.plan.p2_events == r_zero.plan.p2_events
    assert r_unset.plan.p2_broad == r_zero.plan.p2_broad
    assert r_unset.plan.p3_recent == r_zero.plan.p3_recent


def test_arm_a_note_pointer_not_present():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("reme.twinwake.steno_v3.note_pointer")


# ---------------------------------------------------------------------------
# 1. Switch 1: STENO_353_STAGE1_BUGFIX
# ---------------------------------------------------------------------------


def test_switch1_p2_events_and_broad_register_packed_roots(monkeypatch):
    """p2_events (temporal) & p2_broad must write back packed_roots so Phase 3B / recovery
    cannot pack the exact same root_id a second time across sections.
    """
    records = [
        _turn(1, user="第一轮初始化背景记录。" + "详细描述。" * 80, assistant=_long_asst("A1", 22)),
        _turn(2, user="第二轮时间线核心事件Alpha。", assistant="确认Alpha节点。"),
        _turn(3, user="第三轮跨时段总结节点Beta。", assistant="确认Beta节点。"),
    ]
    prof = PipelineProfile(max_primary=1, total_budget=1800, supplement_floor=500, dynamic_primary_k=False)
    view = build_authorized_view(query="梳理Alpha与Beta时间顺序", raw_records=records, now=NOW, profile=prof)

    def _mk(rid: str, ch: ChannelKind, text: str, user: str = "", asst: str = "", meta: dict | None = None) -> EvidenceItem:
        return EvidenceItem(
            item_id=f"{ch.value}:{rid}" if ch != ChannelKind.DIALOGUE else rid,
            channel=ch,
            span=SpanRef(root_id=rid, path="session/dialog/s1.jsonl", start_line=1, end_line=1, source_version="v1"),
            text=text,
            user_text=user,
            assistant_text=asst,
            session_id="s1",
            turn=int(rid[1:]),
            timestamp="2026-06-01T10:00:00+08:00",
            score=1.0,
            allow_assistant_compress=bool(asst),
            metadata=meta or {},
        )

    p1_big = _mk("t1", ChannelKind.DIALOGUE, "用户：" + records[0]["user"] + "\n助手：" + records[0]["assistant"], records[0]["user"], records[0]["assistant"])
    p1_alpha = _mk("t2", ChannelKind.DIALOGUE, "用户：第二轮时间线核心事件Alpha。\n助手：确认Alpha节点。", "第二轮时间线核心事件Alpha。", "确认Alpha节点。")
    p1_beta = _mk("t3", ChannelKind.DIALOGUE, "用户：第三轮跨时段总结节点Beta。\n助手：确认Beta节点。", "第三轮跨时段总结节点Beta。", "确认Beta节点。")

    ev_alpha = _mk("t2", ChannelKind.EVENT, "[2026-06-01 | 时间节点] 第二轮时间线核心事件Alpha。", meta={"temporal_mode": True})
    broad_beta = _mk("t3", ChannelKind.BROAD, "[Early(1/5) | 2026-06-01] 第三轮跨时段总结节点Beta。", meta={"segment": "Early(1/5)"})

    # Force p1_alpha & p1_beta into skipped_primary_for_space (tight p1_cap=total-350)
    # while ev_alpha & broad_beta pack in Phase 2, then eviction recovery tries p1_alpha & p1_beta!
    prof_tight = PipelineProfile(max_primary=3, total_budget=1050, supplement_floor=350, dynamic_primary_k=False)
    view_tight = build_authorized_view(query="梳理Alpha与Beta时间顺序", raw_records=records, now=NOW, profile=prof_tight)
    big_u = "第一轮核心背景。" + "填充词 " * 40
    big_a = "回答背景。" * 85
    p1_big2 = _mk("t1", ChannelKind.DIALOGUE, f"用户：{big_u}\n助手：{big_a}", big_u, big_a)
    adj_rec = AdjudicationPlan(
        primary_items=(p1_big2, p1_alpha, p1_beta),
        anchored_dependencies=(),
        supplement_candidates=(ev_alpha, broad_beta),
        refill_candidates=(),
        broad_active=True,
        event_suppressed_by_broad=False,
    )

    plan_off = arbitrate_and_pack(view_tight, adj_rec)
    p2_roots_off = {it.span.root_id for it in (*plan_off.p2_events, *plan_off.p2_broad)}
    p1_roots_off = {it.span.root_id for it in plan_off.p1_primary}
    # Baseline bug: t2 / t3 get packed in BOTH p2_events/p2_broad AND recovered into p1_primary
    assert p2_roots_off & p1_roots_off

    monkeypatch.setenv(ENV_STAGE1_BUGFIX, "1")
    plan_on = arbitrate_and_pack(view_tight, adj_rec)
    p2_roots_on = {it.span.root_id for it in (*plan_on.p2_events, *plan_on.p2_broad)}
    p1_roots_on = {it.span.root_id for it in plan_on.p1_primary}
    assert p2_roots_on  # P2 packed
    assert not (p2_roots_on & p1_roots_on)  # ZERO duplicate root_id across P2 and recovered P1!
    assert plan_on.ledger.final_tokens <= 1050


def test_switch1_note_body_dedup_against_packed_p1_and_preserves_superseding_update(monkeypatch):
    """_note_body derived note sharing origin_turn with packed P1 turn is deduplicated across
    sections, while a newer update note superseding an older packed turn is NEVER suppressed.
    """
    t2 = _turn(2, session="s1", ts="2026-06-01T10:00:00+08:00", user="周三下午三点在会议室A开产品评审会。", assistant="好的，记下周三下午三点会议室A。")
    t5 = _turn(5, session="s1", ts="2026-06-02T10:00:00+08:00", user="设备型号已确认采购XR-900，预算4200元。", assistant="已记录XR-900采购与4200元预算。")
    # Derived note from t5 (duplicate of t5 already packed in P1)
    n5_dup = _note(
        "n_from_t5",
        origin_turn=5,
        publish_seq=5,
        item="设备采购",
        text="设备型号XR-900预算4200元（派生笔记副本DUP_TAG_555）。",
        origin_root_id="t5",
        ts="2026-06-02T10:00:00+08:00",
        date_clue_text="2026-06-10 今日事项：复核XR-900采购单",
    )
    # Newer update note derived from turn 9 (t9 NOT packed in P1) that supersedes t2!
    n9_update = _note(
        "n_from_t9",
        origin_turn=9,
        publish_seq=9,
        item="产品评审会",
        text="产品评审会改为周五上午十点会议室B（UPDATE_TAG_999）。",
        five4_op="update",
        supersedes_ids=("t2",),
        five4_target="t2",
        ts="2026-06-05T10:00:00+08:00",
    )

    records = [t2, t5, n5_dup, n9_update]
    ext = {"t2": 10.0, "t5": 9.0, "n_from_t5": 8.0, "n_from_t9": 7.0}
    prof = PipelineProfile(max_primary=12, total_budget=4500)

    r_off = run_steno_v3(
        query="XR-900采购和产品评审会现在怎么安排？",
        raw_records=records,
        now=NOW,
        cutoff_turn=10,
        profile=prof,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )
    assert "DUP_TAG_555" in r_off.text  # baseline packs both t5 and derived note n_from_t5

    monkeypatch.setenv(ENV_STAGE1_BUGFIX, "1")
    r_on = run_steno_v3(
        query="XR-900采购和产品评审会现在怎么安排？",
        raw_records=records,
        now=NOW,
        cutoff_turn=10,
        profile=prof,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )
    assert r_on.commit_ok and r_on.final_tokens <= 4500
    assert "XR-900" in r_on.text  # original turn t5 intact
    assert "DUP_TAG_555" not in r_on.text  # derived duplicate note deduplicated!
    assert "UPDATE_TAG_999" in r_on.text  # newer update note superseding t2 is PRESERVED!
    assert r_on.final_tokens < r_off.final_tokens


def test_switch1_write10_metadata_passthrough_adapter_l0_l1(monkeypatch):
    """STENO_353_STAGE1_BUGFIX=1 passes Write-10 fields + raw vec/bm25 scores into EvidenceItem.metadata;
    default OFF emits zero extra metadata keys.
    """
    chunk_note = SimpleNamespace(
        path="digest/update_01.md",
        start_line=1,
        end_line=6,
        embedding=None,
        metadata={
            "five4_op": "update",
            "five4_item": "牙科复诊",
            "five4_target": "digest/old_01.md",
            "supersedes_ids": ["digest/old_01.md"],
            "origin_turn": 4,
            "source_turn": 7,
            "publish_seq": 7,
            "src": [{"session_id": "s1", "turn_seq": 4, "msg_id": "t4"}],
            "timestamp": "2026-06-02T09:00:00+08:00",
            "known_at": "2026-06-02T09:00:00+08:00",
            "session_id": "s1",
        },
    )
    ev_note = SimpleNamespace(
        source={
            "source_id": "n_upd_1",
            "path": "digest/update_01.md",
            "start_line": 1,
            "end_line": 6,
            "session_id": "s1",
            "turn": 7,
            "utterances": [{"speaker": None, "text": "牙科复诊改到周四下午两点"}],
        },
        chunk=chunk_note,
        body="牙科复诊改到周四下午两点",
        first_time=None,
        last_time=None,
    )
    ev_map = {"n_upd_1": ev_note}

    # OFF: baseline metadata keys only
    recs_off = evidence_map_to_records(ev_map)
    view_off = build_authorized_view(query="牙科复诊", raw_records=recs_off, now=NOW)
    d_off, _, _, _ = build_dialogue_channel(view_off, precomputed_vec_scores={"n_upd_1": 0.83})
    assert len(d_off) == 1
    assert set(d_off[0].metadata.keys()) == {"two_hop_bonus", "status_tag", "_note_body"}

    # ON: full Write-10 provenance + raw vec/bm25 scores in metadata
    monkeypatch.setenv(ENV_STAGE1_BUGFIX, "1")
    recs_on = evidence_map_to_records(ev_map)
    view_on = build_authorized_view(query="牙科复诊", raw_records=recs_on, now=NOW)
    d_on, _, _, _ = build_dialogue_channel(view_on, precomputed_vec_scores={"n_upd_1": 0.83})
    v_on = build_verbatim_channel(view_on)

    assert len(d_on) == 1
    md = d_on[0].metadata
    assert md["five4_op"] == "update"
    assert md["five4_target"] == "digest/old_01.md"
    assert md["supersedes_ids"] == ("digest/old_01.md",)
    assert md["origin_turn"] == 4
    assert md["source_turn"] == 7
    assert md["origin_root_id"] == "t4"
    assert md["vec_score"] == pytest.approx(0.83)
    assert md["bm25_score"] > 0.0

    assert len(v_on) == 1
    vmd = v_on[0].metadata
    assert vmd["_note_body"] is True
    assert vmd["five4_target"] == "digest/old_01.md"
    assert vmd["origin_turn"] == 4
    assert vmd["source_turn"] == 7
    assert vmd["origin_root_id"] == "t4"


# ---------------------------------------------------------------------------
# 2. Switch 2: STENO_353_M02_TIERED_PACK
# ---------------------------------------------------------------------------


def test_switch2_elastic_p2_floor_and_skipped_primary_priority(monkeypatch):
    """Under M02-style long-turn pressure (rich user turns ~200 tok, assistant ~400-550 tok,
    asst/user ratio < 3.5x) with low-priority P2 (no due/supersedes/temporal),
    STENO_353_M02_TIERED_PACK=1 lowers p2_floor (600 -> 250) and rescues skipped L2 primaries
    ahead of low-priority P2 expansion; high-conf P2 keeps p2_floor=600.
    """
    def _m02_user(idx: int) -> str:
        return (
            f"第{idx}轮项目需求详细记录，关键代码SPEC{idx:02d}。"
            + f"本轮我同步了研发排期、接口联调节点、测试环境账号、灰度放量步骤与回滚预案等具体约束，"
            * 5
            + f"请务必记录编号SPEC{idx:02d}的完整要求。"
        )

    records = [
        _turn(
            i,
            session="s1",
            ts=f"2026-06-01T10:{i:02d}:00+08:00",
            user=_m02_user(i),
            assistant=_long_asst(f"SPEC{i:02d}", 14),
        )
        for i in range(1, 13)
    ]
    prof = PipelineProfile(max_primary=12, total_budget=3600, supplement_floor=600, dynamic_primary_k=False)
    view = build_authorized_view(query="汇总各轮SPEC需求", raw_records=records, now=NOW, profile=prof)

    primaries = tuple(
        EvidenceItem(
            item_id=r.record_id,
            channel=ChannelKind.DIALOGUE,
            span=SpanRef(root_id=r.record_id, path=r.path, start_line=r.start_line, end_line=r.end_line, source_version=r.source_version),
            text=f"用户：{r.user_text}\n助手：{r.assistant_text}",
            user_text=r.user_text,
            assistant_text=r.assistant_text,
            session_id=r.session_id,
            turn=r.turn,
            timestamp=r.timestamp,
            score=100.0 - idx,
            allow_assistant_compress=True,
        )
        for idx, r in enumerate(view.records)
    )
    assert not is_assistant_heavy_doc_qa(primaries)
    low_p2 = tuple(
        EvidenceItem(
            item_id=f"ev:low_{k}",
            channel=ChannelKind.EVENT,
            span=SpanRef(root_id=f"low_{k}", path="notes/low.md", start_line=k, end_line=k, source_version="v1"),
            text=f"[2026-06-01 | 偏好/指令演进] 低优背景事件摘要第{k}条，" + "补充背景说明。" * 18,
            score=0.50,
            metadata={"event_type": "偏好/指令演进", "temporal_mode": False},
        )
        for k in range(1, 5)
    )
    adj_low = AdjudicationPlan(
        primary_items=primaries,
        anchored_dependencies=(),
        supplement_candidates=low_p2,
        refill_candidates=(),
        broad_active=False,
        event_suppressed_by_broad=False,
    )

    plan_off = arbitrate_and_pack(view, adj_low)
    assert plan_off.ledger.p2_floor_requested == 600

    monkeypatch.setenv(ENV_M02_TIERED_PACK, "1")
    plan_on = arbitrate_and_pack(view, adj_low)
    assert plan_on.ledger.p2_floor_requested == 250
    assert plan_on.ledger.final_tokens <= 3600
    assert len(plan_on.p1_primary) > len(plan_off.p1_primary)
    # Top-6 seats must remain completely untouched by tiered folding
    assert [it.item_id for it in plan_on.p1_primary[:6]] == [it.item_id for it in primaries[:6]]

    # High-confidence P2 (explicit due clue) must keep full p2_floor=600
    high_p2 = (
        EvidenceItem(
            item_id="v54:due1",
            channel=ChannelKind.VERBATIM,
            span=SpanRef(root_id="due1", path="notes/due.md", start_line=1, end_line=1, source_version="v1"),
            text="今天下午三点截止提交合同",
            user_text="今天下午三点截止提交合同",
            date_clue_text="2026-06-10 今日事项：下午三点截止提交合同",
            score=0.95,
        ),
    )
    adj_high = AdjudicationPlan(
        primary_items=primaries,
        anchored_dependencies=(),
        supplement_candidates=high_p2,
        refill_candidates=(),
        broad_active=False,
        event_suppressed_by_broad=False,
    )
    plan_high = arbitrate_and_pack(view, adj_high)
    assert plan_high.ledger.p2_floor_requested == 600


def test_switch2_beam_doc_qa_bypass_zero_diff_vs_m02_active(monkeypatch):
    """BEAM-100K doc-QA shape (English user ~88 tok, assistant ~843 tok, ratio ~9.6x) must
    100% bypass STENO_353_M02_TIERED_PACK (0-diff vs baseline, p2_floor untouched, assistant
    long text untouched), while M02 shape (user ~212 tok, assistant ~350-600 tok, ratio < 3.5x)
    triggers 100% normally.
    """
    # 1. BEAM-100K English doc-QA shape (~88 tok user, ~843 tok assistant)
    beam_user_tpl = (
        "Can you summarize the architectural trade-offs and operational requirements for module "
        "Alpha-{i:02d} in our distributed telemetry pipeline, specifically focusing on ingestion "
        "latency, schema evolution rules, checkpoint recovery intervals, memory bounds, and how "
        "the downstream consumer handles out-of-order frames when a regional broker restarts "
        "during peak traffic windows? Please cover all edge cases clearly."
    )
    beam_asst_tpl = " ".join(
        f"For module Alpha-{{i:02d}}, section {k} specifies that regional brokers maintain a bounded "
        f"ring buffer with deterministic sequence numbering, schema registry compatibility checks, "
        f"and verifiable checkpoint manifests stored every {10 + k} seconds across replicated nodes."
        for k in range(1, 26)
    )
    beam_records = [
        _turn(
            i,
            session="beam_s1",
            ts=f"2026-06-01T10:{i:02d}:00+08:00",
            user=beam_user_tpl.format(i=i),
            assistant=beam_asst_tpl.format(i=i),
        )
        for i in range(1, 13)
    ]
    # Verify synthetic BEAM shape matches ~88 tok user / ~843 tok assistant (~9.6x)
    u_tok_beam = count_tokens(beam_records[0]["user"])
    a_tok_beam = count_tokens(beam_records[0]["assistant"])
    assert 65 <= u_tok_beam <= 115
    assert 700 <= a_tok_beam <= 1050
    assert (len(beam_records[0]["assistant"]) / len(beam_records[0]["user"])) > 8.0

    beam_ext = {f"t{i}": 100.0 - float(i) for i in range(1, 13)}
    prof_beam = PipelineProfile(max_primary=12, total_budget=4500, supplement_floor=600)

    r_beam_off = run_steno_v3(
        query="Summarize the checkpoint recovery rules for Alpha-07 and Alpha-08.",
        raw_records=beam_records,
        now=NOW,
        cutoff_turn=12,
        profile=prof_beam,
        external_rank_scores=beam_ext,
        r4_ids=list(beam_ext),
    )

    monkeypatch.setenv(ENV_M02_TIERED_PACK, "1")
    r_beam_on = run_steno_v3(
        query="Summarize the checkpoint recovery rules for Alpha-07 and Alpha-08.",
        raw_records=beam_records,
        now=NOW,
        cutoff_turn=12,
        profile=prof_beam,
        external_rank_scores=beam_ext,
        r4_ids=list(beam_ext),
    )
    assert r_beam_off.commit_ok and r_beam_on.commit_ok
    # 100% bit-exact zero diff on BEAM doc-QA shape!
    assert r_beam_on.text.encode("utf-8") == r_beam_off.text.encode("utf-8")
    assert r_beam_on.plan.p1_primary == r_beam_off.plan.p1_primary
    assert r_beam_on.plan.text_overrides == r_beam_off.plan.text_overrides
    assert r_beam_on.plan.ledger.p2_floor_requested == r_beam_off.plan.ledger.p2_floor_requested

    # Also verify directly with low-priority P2 candidates: p2_floor MUST stay 600 on BEAM shape
    beam_view = build_authorized_view(
        query="Summarize the checkpoint recovery rules for Alpha-07.",
        raw_records=beam_records,
        now=NOW,
        profile=prof_beam,
    )
    beam_primaries = tuple(
        EvidenceItem(
            item_id=r.record_id,
            channel=ChannelKind.DIALOGUE,
            span=SpanRef(root_id=r.record_id, path=r.path, start_line=r.start_line, end_line=r.end_line, source_version=r.source_version),
            text=f"用户：{r.user_text}\n助手：{r.assistant_text}",
            user_text=r.user_text,
            assistant_text=r.assistant_text,
            session_id=r.session_id,
            turn=r.turn,
            timestamp=r.timestamp,
            score=100.0 - idx,
            allow_assistant_compress=True,
        )
        for idx, r in enumerate(beam_view.records)
    )
    assert is_assistant_heavy_doc_qa(beam_primaries)
    low_p2 = (
        EvidenceItem(
            item_id="ev:beam_low",
            channel=ChannelKind.EVENT,
            span=SpanRef(root_id="beam_low", path="notes/low.md", start_line=1, end_line=1, source_version="v1"),
            text="[2026-06-01 | 偏好/指令演进] Low-priority background note.",
            score=0.40,
            metadata={"event_type": "偏好/指令演进", "temporal_mode": False},
        ),
    )
    beam_adj = AdjudicationPlan(
        primary_items=beam_primaries,
        anchored_dependencies=(),
        supplement_candidates=low_p2,
        refill_candidates=(),
        broad_active=False,
        event_suppressed_by_broad=False,
    )
    plan_beam_on = arbitrate_and_pack(beam_view, beam_adj)
    monkeypatch.setenv(ENV_M02_TIERED_PACK, "0")
    plan_beam_off = arbitrate_and_pack(beam_view, beam_adj)
    assert plan_beam_on.ledger.p2_floor_requested == 600
    assert plan_beam_on.p1_primary == plan_beam_off.p1_primary
    assert plan_beam_on.text_overrides == plan_beam_off.text_overrides

    # 2. Ornn M02 shape (~212 tok user, ~350-600 tok assistant, ratio < 3.5x) -> MUST trigger 100%!
    m02_user_tpl = (
        "关于第{i:02d}号客户工单的完整处理记录：客户今天上午反馈了四个核心问题，"
        "第一是订单配送地址已经从浦东张江园区B座302变更为徐汇漕河泾开发区C座805，"
        "第二是发票抬头需要改成上海明辰科技有限公司并附带统一社会信用代码91310000MA1K{i:02d}88，"
        "第三是设备安装时间必须避开周三下午因为机房正在做电力巡检，"
        "第四是售后联系人换成了工程部李工电话13800138{i:03d}，预算上限控制在6500元以内。"
    )
    m02_asst_tpl = _long_asst("M02_TICKET", 12)
    m02_records = [
        _turn(
            i,
            session="m02_s1",
            ts=f"2026-06-01T10:{i:02d}:00+08:00",
            user=m02_user_tpl.format(i=i),
            assistant=m02_asst_tpl,
        )
        for i in range(1, 13)
    ]
    u_tok_m02 = count_tokens(m02_records[0]["user"])
    a_tok_m02 = count_tokens(m02_records[0]["assistant"])
    assert 170 <= u_tok_m02 <= 270
    assert 300 <= a_tok_m02 <= 650
    assert (len(m02_records[0]["assistant"]) / len(m02_records[0]["user"])) < 3.5

    m02_view = build_authorized_view(
        query="汇总各号工单的配送地址和发票抬头",
        raw_records=m02_records,
        now=NOW,
        profile=PipelineProfile(max_primary=12, total_budget=3800, supplement_floor=600, dynamic_primary_k=False),
    )
    m02_primaries = tuple(
        EvidenceItem(
            item_id=r.record_id,
            channel=ChannelKind.DIALOGUE,
            span=SpanRef(root_id=r.record_id, path=r.path, start_line=r.start_line, end_line=r.end_line, source_version=r.source_version),
            text=f"用户：{r.user_text}\n助手：{r.assistant_text}",
            user_text=r.user_text,
            assistant_text=r.assistant_text,
            session_id=r.session_id,
            turn=r.turn,
            timestamp=r.timestamp,
            score=100.0 - idx,
            allow_assistant_compress=True,
        )
        for idx, r in enumerate(m02_view.records)
    )
    assert not is_assistant_heavy_doc_qa(m02_primaries)
    m02_adj = AdjudicationPlan(
        primary_items=m02_primaries,
        anchored_dependencies=(),
        supplement_candidates=low_p2,
        refill_candidates=(),
        broad_active=False,
        event_suppressed_by_broad=False,
    )
    plan_m02_off = arbitrate_and_pack(m02_view, m02_adj)
    monkeypatch.setenv(ENV_M02_TIERED_PACK, "1")
    plan_m02_on = arbitrate_and_pack(m02_view, m02_adj)
    assert plan_m02_off.ledger.p2_floor_requested == 600
    assert plan_m02_on.ledger.p2_floor_requested == 250
    assert len(plan_m02_on.p1_primary) > len(plan_m02_off.p1_primary)
    assert plan_m02_on.ledger.final_tokens <= 3800


def test_switch2_tiered_compact_body_rules():
    """Verify tiered rendering preserves user verbatim, drops fluff assistant when independent,
    retains unique negation/time anchor, and keeps factual slice when user depends on assistant.
    """
    # 1. Independent user, fluff assistant -> pure user verbatim
    it_plain = EvidenceItem(
        item_id="t7",
        channel=ChannelKind.DIALOGUE,
        span=SpanRef(root_id="t7", path="s1.jsonl", start_line=7, end_line=7, source_version="v1"),
        text="",
        user_text="我买了三箱苹果放在厨房储藏室里。",
        assistant_text="苹果是非常健康的水果，富含维生素和膳食纤维。" * 10,
        allow_assistant_compress=True,
    )
    it_plain = EvidenceItem(**{**it_plain.__dict__, "text": f"用户：{it_plain.user_text}\n助手：{it_plain.assistant_text}"})
    body_plain = tiered_compact_body(it_plain, "苹果放哪了")
    assert body_plain == f"用户：{it_plain.user_text}"

    # 2. Independent user, assistant adds unique negation/time anchor -> keeps that anchor sentence
    it_anchor = EvidenceItem(
        item_id="t8",
        channel=ChannelKind.DIALOGUE,
        span=SpanRef(root_id="t8", path="s1.jsonl", start_line=8, end_line=8, source_version="v1"),
        text="",
        user_text="我打算明天去领体检报告。",
        assistant_text="好的，体检非常重要，定期关注身体指标很有帮助。" * 6 + "注意2026-06-11周四医院门诊取消，请改期领取。",
        allow_assistant_compress=True,
    )
    it_anchor = EvidenceItem(**{**it_anchor.__dict__, "text": f"用户：{it_anchor.user_text}\n助手：{it_anchor.assistant_text}"})
    body_anchor = tiered_compact_body(it_anchor, "体检报告什么时候领")
    assert body_anchor is not None
    assert it_anchor.user_text in body_anchor
    assert "取消" in body_anchor or "2026-06-11" in body_anchor
    assert count_tokens(body_anchor) < count_tokens(it_anchor.text)

    # 3. User explicitly depends on assistant recommendation -> keeps compact factual assistant slice
    it_dep = EvidenceItem(
        item_id="t9",
        channel=ChannelKind.DIALOGUE,
        span=SpanRef(root_id="t9", path="s1.jsonl", start_line=9, end_line=9, source_version="v1"),
        text="",
        user_text="就按你推荐的第二个方案定吧，帮我确认一下价格。",
        assistant_text="方案二采用钛合金支架，总价2880元，保修3年。此外还有很多常见保养知识和日常注意事项。" + "保养细节说明。" * 25,
        allow_assistant_compress=True,
    )
    it_dep = EvidenceItem(**{**it_dep.__dict__, "text": f"用户：{it_dep.user_text}\n助手：{it_dep.assistant_text}"})
    body_dep = tiered_compact_body(it_dep, "第二个方案价格多少")
    assert body_dep is not None
    assert it_dep.user_text in body_dep
    assert "助手：" in body_dep
    assert "2880元" in body_dep
    assert count_tokens(body_dep) < count_tokens(it_dep.text)


def test_switch2_dead_rule_tiered_saved_tokens_never_admit_non_l2_background(monkeypatch):
    """Dead Rule: extra slack created by tiered-folding seat >= 7 to rescue an L2 primary MUST NOT
    be spent on non-L2 background candidates (p3_neighbors / p3_recent).
    """
    monkeypatch.setenv(ENV_M02_TIERED_PACK, "1")
    # 6 short head items + 1 seat#7 item with huge fluff assistant + 1 seat#8 item (L2 primary)
    records = [
        _turn(i, user=f"头席事实H{i}，保持原样。", assistant=f"确认H{i}。")
        for i in range(1, 7)
    ]
    records.append(
        _turn(
            7,
            session="s1",
            user="第七席核心事实U7。",
            # ~105-tok assistant (<= Stage 1B's 110-tok / 2-sentence floor, so Stage 1B leaves it intact
            # and ONLY tiered rendering omits the non-dependent assistant to rescue seat #8!)
            assistant="这是一段比较冗长的背景寒暄说明，属于常规补充内容，不含任何新的时间节点或否定约束，并且重复解释了大家已经知晓的常识背景，希望这些背景说明对你的日常工作有所帮助，也欢迎随时沟通交流。",
        )
    )
    records.append(
        _turn(
            8,
            session="s1",
            user="第八席必须救回的L2主证U8，关键码Z888。",
            assistant="确认U8。",
        )
    )
    # Non-L2 background neighbor & recent candidates (small enough to sneak into freed tokens if unshielded!)
    bg_nbr_rec = _turn(90, session="s1", user="非L2计划内邻接背景B90。", assistant="背景B90。")
    bg_rec_rec = _turn(91, session="s1", user="非L2计划内近期背景B91。", assistant="背景B91。")

    # Measure exact token cost of seats 1..7 + contract so seat 8 forces tiered-folding seat 7
    base_view = build_authorized_view(
        query="查询U8和U7",
        raw_records=records + [bg_nbr_rec, bg_rec_rec],
        now=NOW,
        profile=PipelineProfile(max_primary=12, total_budget=4500, dynamic_primary_k=False),
    )
    items_by_id = {
        r.record_id: EvidenceItem(
            item_id=r.record_id,
            channel=ChannelKind.DIALOGUE,
            span=SpanRef(root_id=r.record_id, path=r.path, start_line=r.start_line, end_line=r.end_line, source_version=r.source_version),
            text=f"用户：{r.user_text}\n助手：{r.assistant_text}",
            user_text=r.user_text,
            assistant_text=r.assistant_text,
            session_id=r.session_id,
            turn=r.turn,
            timestamp=r.timestamp,
            score=100.0 - (r.turn or 0),
            allow_assistant_compress=True,
        )
        for r in base_view.records
    }
    p1_7 = tuple(items_by_id[f"t{i}"] for i in range(1, 8))
    p1_8 = tuple(items_by_id[f"t{i}"] for i in range(1, 9))

    # Measure packed cost of 1..7 (full) so budget is just above 1..7 (say +20 tok), NOT enough for t8 (~45 tok),
    # forcing tiered-fold of t7 (which frees ~400+ tok, far more than t8 needs!).
    plan_7 = arbitrate_and_pack(
        base_view,
        AdjudicationPlan(
            primary_items=p1_7,
            anchored_dependencies=(),
            supplement_candidates=(),
            refill_candidates=(),
            broad_active=False,
            event_suppressed_by_broad=False,
        ),
    )
    tight_budget = plan_7.ledger.final_tokens + 15

    bg_nbr = EvidenceItem(
        item_id="nbr:t90",
        channel=ChannelKind.NEIGHBOR,
        span=items_by_id["t90"].span,
        text=items_by_id["t90"].text,
        user_text=items_by_id["t90"].user_text,
        assistant_text=items_by_id["t90"].assistant_text,
        session_id="s1",
        turn=90,
        timestamp="2026-06-01T10:00:00+08:00",
        anchor_ids=("t1",),
        score=0.5,
    )
    bg_rec = EvidenceItem(
        item_id="rec:t91",
        channel=ChannelKind.RECENT,
        span=items_by_id["t91"].span,
        text=items_by_id["t91"].text,
        user_text=items_by_id["t91"].user_text,
        assistant_text=items_by_id["t91"].assistant_text,
        session_id="s1",
        turn=91,
        timestamp="2026-06-01T10:00:00+08:00",
        score=0.5,
    )
    tight_view = build_authorized_view(
        query="查询U8和U7",
        raw_records=records + [bg_nbr_rec, bg_rec_rec],
        now=NOW,
        profile=PipelineProfile(max_primary=12, total_budget=tight_budget, dynamic_primary_k=False),
    )
    plan_tight = arbitrate_and_pack(
        tight_view,
        AdjudicationPlan(
            primary_items=p1_8,
            anchored_dependencies=(),
            supplement_candidates=(),
            refill_candidates=(bg_nbr, bg_rec),
            broad_active=False,
            event_suppressed_by_broad=False,
        ),
    )
    # L2 primary t8 MUST be rescued via tiered folding of seat #7 (pure user verbatim)
    assert "t8" in {it.item_id for it in plan_tight.p1_primary}
    assert plan_tight.text_overrides.get("t7") == "用户：第七席核心事实U7。"
    # Top-6 untouched
    for idx in range(6):
        assert plan_tight.p1_primary[idx].item_id not in plan_tight.text_overrides
    # Dead Rule: non-L2 background candidates MUST NOT sneak into tokens freed by tiered folding!
    assert len(plan_tight.p3_neighbors) == 0
    assert len(plan_tight.p3_recent) == 0
    assert plan_tight.ledger.final_tokens <= tight_budget


# ---------------------------------------------------------------------------
# 3. Switch 3: STENO_353_LONG_LAST1_GUARD
# ---------------------------------------------------------------------------


def test_switch3_long_last1_guard_removes_short_blind_spot_and_excludes_notes(monkeypatch):
    """On long-turn corpora (short=False), STENO_353_LONG_LAST1_GUARD=1 protects the immediately
    preceding real dialogue turn (excluding _note_body) at a soft-capped seat after Top-6,
    without perturbing Top-6 or grabbing a massive assistant budget block.
    """
    turns = [
        _turn(
            i,
            session="s1",
            ts=f"2026-06-01T10:{i:02d}:00+08:00",
            user=(
                f"第{i}轮长对话背景讨论项目P{i:02d}。"
                + f"今天我和团队同步了项目P{i:02d}的架构需求、测试计划、时间节点与协作分工，并记录了核心业务细节。" * 5
            ),
            assistant=_long_asst(f"P{i:02d}", 12),
        )
        for i in range(1, 15)
    ]
    # Latest real dialogue turn (t15) has a low external rank score AND a very long assistant reply
    turns.append(
        _turn(
            15,
            session="s2",
            ts="2026-06-10T17:40:00+08:00",
            user="上一轮我刚刚决定把演示文稿主题改成蓝色极简风格LAST1_VERBATIM。",
            assistant="明白，蓝色极简风格非常适合技术演示。" + _long_asst("STYLE", 35),
        )
    )
    # An even later _note_body note (turn 16) that MUST NOT hijack the last-1 real speaker slot
    note_after = _note(
        "n_16",
        origin_turn=3,
        publish_seq=16,
        item="普通笔记",
        text="这是一个派生的无说话人摘要笔记。",
        ts="2026-06-10T17:50:00+08:00",
        session="s2",
    )
    # Future turn > now & > cutoff_turn (must NEVER leak!)
    future_turn = _turn(
        17,
        session="s2",
        ts="2026-06-11T09:00:00+08:00",
        user="未来泄露口令FUTURE_SECRET_999。",
        assistant="未来回复。",
    )
    revoked_turn = _turn(
        16,
        session="s2",
        ts="2026-06-10T17:55:00+08:00",
        user="已撤销口令REVOKED_SECRET_888。",
        assistant="已撤销回复。",
    )

    ext = {f"t{i}": 100.0 - float(i) for i in range(1, 15)}
    ext["t15"] = -20.0
    prof = PipelineProfile(max_primary=12, total_budget=4500)

    # OFF: long-turn blind spot drops t15
    r_off = run_steno_v3(
        query="请回顾项目P01到P06的架构讨论",
        raw_records=turns + [note_after, revoked_turn, future_turn],
        now=NOW,
        cutoff_turn=16,
        revoked_ids=["t16"],
        profile=prof,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )
    assert r_off.commit_ok
    assert "t15" not in {it.item_id for it in r_off.plan.p1_primary}

    # ON: protects real dialogue turn t15 (NOT note n_16, NOT future t17, NOT revoked t16)
    monkeypatch.setenv(ENV_LONG_LAST1_GUARD, "1")
    r_on = run_steno_v3(
        query="请回顾项目P01到P06的架构讨论",
        raw_records=turns + [note_after, revoked_turn, future_turn],
        now=NOW,
        cutoff_turn=16,
        revoked_ids=["t16"],
        profile=prof,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )
    assert r_on.commit_ok and r_on.final_tokens <= 4500
    # Top-6 untouched!
    assert [it.item_id for it in r_on.plan.p1_primary[:6]] == [it.item_id for it in r_off.plan.p1_primary[:6]]
    # t15 protected with verbatim user text intact & assistant soft-capped (never hogs budget or drops t1..t12)
    assert "t15" in {it.item_id for it in r_on.plan.p1_primary}
    assert "LAST1_VERBATIM" in r_on.text
    assert "t15" in r_on.plan.text_overrides  # giant assistant reply (~1300 tok) was soft-folded
    assert count_tokens(r_on.plan.text_overrides["t15"]) < count_tokens(turns[-1]["assistant"]) // 2
    assert len(r_on.plan.p1_primary) >= len(r_off.plan.p1_primary)  # did NOT collapse primary seats
    # Also verify pure L3 soft cap (<= 320 tok) before post-pack balanced_refill surplus expansion
    monkeypatch.setenv("STENO_BALANCED_REFILL", "0")
    r_on_l3 = run_steno_v3(
        query="请回顾项目P01到P06的架构讨论",
        raw_records=turns + [note_after, revoked_turn, future_turn],
        now=NOW,
        cutoff_turn=16,
        revoked_ids=["t16"],
        profile=prof,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )
    assert "t15" in r_on_l3.plan.text_overrides
    assert count_tokens(r_on_l3.plan.text_overrides["t15"]) <= 320
    # Zero causal / revocation leakage
    assert "FUTURE_SECRET_999" not in r_on.text
    assert "REVOKED_SECRET_888" not in r_on.text
    assert "n_16" not in {it.item_id for it in r_on.plan.p1_primary}


# ---------------------------------------------------------------------------
# 4. Switch 4: STENO_353_NARROW_RECENT_DAILY (Arm B only)
# ---------------------------------------------------------------------------


def test_switch4_arm_b_long_distance_interception_and_intraday_trigger(monkeypatch):
    """Arm B triggers 0 times on long-distance queries (exact OFF parity), and activates
    strictly within 24h on explicit near-time / anaphora cues without displacing Top-6.
    """
    old_turns = [
        _turn(
            i,
            session="s_old",
            ts=f"2026-05-10T10:{i:02d}:00+08:00",
            user=f"五月份的历史归档主题Q{i:02d}，记录编号OLD{i:03d}。",
            assistant=f"确认归档OLD{i:03d}。",
        )
        for i in range(1, 15)
    ]
    recent_turn = _turn(
        20,
        session="s_today",
        ts="2026-06-10T16:30:00+08:00",
        user="刚才下午确认了快递单号SF998877，收货在东门驿站。",
        assistant="已记下SF998877和东门驿站。",
    )
    stale_30h_turn = _turn(
        19,
        session="s_30h",
        ts="2026-06-09T09:00:00+08:00",
        user="超过24小时的记录STALE30H_TOKEN。",
        assistant="确认STALE30H_TOKEN。",
    )
    future_turn = _turn(
        21,
        session="s_today",
        ts="2026-06-10T20:00:00+08:00",
        user="未来记录FUTURE_B_TOKEN。",
        assistant="未来。",
    )
    records = old_turns + [stale_30h_turn, recent_turn, future_turn]
    ext = {f"t{i}": 100.0 - float(i) for i in range(1, 15)}
    ext["t19"] = -5.0
    ext["t20"] = -6.0
    vec_long = {f"t{i}": 0.85 for i in range(1, 15)}
    vec_long["t19"] = 0.25
    vec_long["t20"] = 0.25
    prof = PipelineProfile(max_primary=12, total_budget=4500, dynamic_primary_k=False)

    # 4a. Long-distance query -> hard interception: Arm B must be 100% identical to OFF
    r_long_off = run_steno_v3(
        query="五月份的历史归档OLD003是什么内容？",
        raw_records=records,
        now=NOW,
        cutoff_turn=20,
        profile=prof,
        precomputed_vec_scores=vec_long,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )
    monkeypatch.setenv(ENV_NARROW_RECENT_DAILY, "1")
    r_long_on = run_steno_v3(
        query="五月份的历史归档OLD003是什么内容？",
        raw_records=records,
        now=NOW,
        cutoff_turn=20,
        profile=prof,
        precomputed_vec_scores=vec_long,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )
    assert r_long_on.text == r_long_off.text
    assert r_long_on.plan.p3_recent == r_long_off.plan.p3_recent

    # 4b. Explicit near-time / anaphora query -> Arm B admits <=24h turn t20 into p3_recent,
    # never admits >24h t19 or future t21, and never displaces Top-6!
    r_daily_on = run_steno_v3(
        query="刚才那个快递单号和收货地址是什么？",
        raw_records=records,
        now=NOW,
        cutoff_turn=20,
        profile=prof,
        precomputed_vec_scores=vec_long,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )
    assert r_daily_on.commit_ok and r_daily_on.final_tokens <= 4500
    assert any(it.span.root_id == "t20" for it in r_daily_on.plan.p3_recent)
    assert "SF998877" in r_daily_on.text
    assert "STALE30H_TOKEN" not in r_daily_on.text
    assert "FUTURE_B_TOKEN" not in r_daily_on.text
    assert [it.span.root_id for it in r_daily_on.plan.p1_primary[:6]] == [f"t{i}" for i in range(1, 7)]


# ---------------------------------------------------------------------------
# 5. All 4 Stage 1 switches enabled simultaneously: causality + budget invariants
# ---------------------------------------------------------------------------


def test_all_four_switches_combined_causality_and_budget_invariants(monkeypatch):
    for key in (
        ENV_STAGE1_BUGFIX,
        ENV_M02_TIERED_PACK,
        ENV_LONG_LAST1_GUARD,
        ENV_NARROW_RECENT_DAILY,
    ):
        monkeypatch.setenv(key, "1")

    turns = [
        _turn(
            i,
            session="s1",
            ts=f"2026-06-01T10:{i:02d}:00+08:00",
            user=f"第{i}轮项目设计评审，编码D{i:02d}。",
            assistant=_long_asst(f"D{i:02d}", 20),
        )
        for i in range(1, 14)
    ]
    turns.append(
        _turn(
            14,
            session="s2",
            ts="2026-06-10T17:20:00+08:00",
            user="刚才确认上线窗口改在20:00，负责人小陈。",
            assistant="已记录20:00上线窗口和负责人小陈。" + _long_asst("LAUNCH", 20),
        )
    )
    dup_note = _note(
        "n_dup_3",
        origin_turn=3,
        publish_seq=4,
        item="设计评审D03",
        text="设计评审D03重复副本NOTE_DUP_D03。",
        origin_root_id="t3",
        ts="2026-06-01T10:03:00+08:00",
    )
    future_known = _turn(
        15,
        session="s2",
        ts="2026-06-10T17:30:00+08:00",
        known_at="2026-06-12T00:00:00+08:00",
        user="未来知识泄露LEAK_KNOWN_AT。",
        assistant="不应可见。",
    )
    after_cutoff = _turn(
        18,
        session="s2",
        ts="2026-06-10T17:35:00+08:00",
        user="超cutoff泄露LEAK_CUTOFF。",
        assistant="不应可见。",
    )
    revoked = _turn(
        13,
        session="s1",
        ts="2026-06-01T10:13:00+08:00",
        user="已撤销泄露LEAK_REVOKED。",
        assistant="不应可见。",
    )

    ext = {f"t{i}": 100.0 - float(i) for i in range(1, 14)}
    ext["t14"] = -10.0
    ext["n_dup_3"] = 85.0
    vec = {f"t{i}": 0.60 for i in range(1, 15)}
    vec["n_dup_3"] = 0.70

    receipt = run_steno_v3(
        query="刚才上线窗口几点？顺便回顾D01到D06设计评审。",
        raw_records=turns[:-2] + [revoked, turns[-1], dup_note, future_known, after_cutoff],
        now=NOW,
        cutoff_turn=15,
        revoked_ids=["t13"],
        profile=PipelineProfile(max_primary=12, total_budget=4500),
        precomputed_vec_scores=vec,
        external_rank_scores=ext,
        r4_ids=list(ext),
    )

    assert receipt.commit_ok
    assert receipt.final_tokens <= 4500
    assert "NOTE_DUP_D03" not in receipt.text
    assert "20:00" in receipt.text and "小陈" in receipt.text
    assert "LEAK_KNOWN_AT" not in receipt.text
    assert "LEAK_CUTOFF" not in receipt.text
    assert "LEAK_REVOKED" not in receipt.text
    assert all(sp.user_verbatim_intact for sp in receipt.trace.delivered_spans)


def test_massive_assistant_doc_qa_bypasses_tiered_long_last1_and_narrow_recent(monkeypatch):
    """Long-passage doc-QA pools (ratio >= 2.5 and avg_asst >= 700 tok, even when avg_user >= 150)
    must trigger is_assistant_heavy_doc_qa and bypass M02_TIERED_PACK, LONG_LAST1_GUARD,
    and NARROW_RECENT_DAILY to preserve 100% doc-QA parity.
    """
    from reme.twinwake.steno_v3.l2_adjudicator import adjudicate
    from reme.twinwake.steno_v3.stage1_guards import is_assistant_heavy_doc_qa

    monkeypatch.setenv("STENO_353_M02_TIERED_PACK", "1")
    monkeypatch.setenv("STENO_353_LONG_LAST1_GUARD", "1")
    monkeypatch.setenv("STENO_353_NARROW_RECENT_DAILY", "1")

    user_long = "Please analyze this technical specification section in detail. " * 24  # ~240 tok
    asst_massive = (
        "Here is the exhaustive architecture breakdown covering every invariant, "
        "interface contract, failure boundary, and verification criterion across modules. "
    ) * 42  # ~840+ tok, ratio > 3.0x and >= 2.5x

    turns = [
        _turn(
            i,
            session="s1",
            ts=f"2026-06-10T10:{i:02d}:00+08:00",
            user=f"Topic {i}: {user_long}",
            assistant=f"Report {i}: {asst_massive}",
        )
        for i in range(1, 13)
    ]
    ext = {f"t{i}": 100.0 - float(i) for i in range(1, 13)}
    vec = {f"t{i}": 0.65 for i in range(1, 13)}

    profile = PipelineProfile(max_primary=12, total_budget=4500)
    view = build_authorized_view(query="Summarize topic 1 details.", raw_records=turns, now=NOW, cutoff_turn=15, profile=profile)
    d_items, _, _, _ = build_dialogue_channel(
        view,
        precomputed_vec_scores=vec,
        include_record_ids=set(ext.keys()),
        external_scores=ext,
    )
    assert is_assistant_heavy_doc_qa(d_items) is True

    adj = adjudicate(
        view,
        dialogue_items=d_items,
        verbatim_items=[],
        event_items=[],
        broad_items=[],
        neighbor_items=[],
        recent_items=[],
        external_rank_scores=ext,
    )
    assert "_long_last1" not in adj.ranking_notes
