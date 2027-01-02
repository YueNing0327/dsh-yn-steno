"""Synthetic 0-LLM unit tests for Write-10 v4 deterministic read-side engine.

Strictly zero benchmark plaintext (100% synthetic scenarios, zero LLM/network calls).
Covers:
1. Default-OFF 100% bit-exact zero diff (single-query & multi-query, with & without DueRequest).
2. v4 metadata zero-loss passthrough (`ev`, `due: {d, s, prev}`, `fc`, `ot`, `schema_version`)
   across `reme_adapter.py -> l0_auth.py -> l1_channels.py` + 100% v3 backward compatibility.
3. `STENO_353_V4_DUE_INDEX=1`:
   - Precise incremental activation on proactive zero-overlap greeting queries (Iron Rule b)
     using standard light clues without custom C-position banners (Iron Rule c).
   - Multi-turn `ot` resolution preferring non-note real user dialogue turns without clue duplication.
   - Never deletes/replaces valid native `apply_due_time_boost` hits (Iron Rule a), never double-stacks
     an `ev` already hit natively, and caps incremental additions at 3 distinct `ev`s/day.
   - Precise retraction on `rescheduled` (`prev == today_iso`, `d != today_iso`) + activation on new `d`.
   - Precise retraction on `cancelled` and `done` across both `DueTimeIndex` and `ClockGate`,
     in both single-query and multi-query pipeline entry points.
   - Strict causal zero-leakage (`known_at <= now` and `publish_seq <= cutoff_turn`).
4. `STENO_353_V4_EVENT_BRIDGE=1`:
   - Same-`ev` latest state closure (`op in ("edit", "replace", "cancel")`, strictly later `ot`)
     gently promotes up to 2 latest turns to `#7..#10`, leaving Top-6 100% untouched with zero
     global reshuffling and strict causal cutoff compliance.
   - Multi-turn `ot` anchoring + standardized GBDT v4 runtime features in `EvidenceItem.metadata`:
     `v4_ev`, `v4_fc`, `v4_due_active_today`, `v4_due_retracted`, `v4_is_latest_ev_state`,
     `v4_same_ev_as_top3`.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from reme.twinwake.steno_v3 import PipelineProfile, StenoV3Pipeline
from reme.twinwake.steno_v3.due_runtime import DueRequest, DueSnapshotCache
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.l1_channels import build_dialogue_channel, build_verbatim_channel
from reme.twinwake.steno_v3.l2_adjudicator import adjudicate
from reme.twinwake.steno_v3.reme_adapter import evidence_map_to_records
from reme.twinwake.steno_v3.stage1_guards import ENV_STAGE1_BUGFIX
from reme.twinwake.steno_v3.v4_index import (
    ENV_V4_DUE_INDEX,
    ENV_V4_EVENT_BRIDGE,
    build_v4_event_index,
)

TODAY_ISO = "2026-05-06"
NEXT_DAY_ISO = "2026-05-08"
NOW_TODAY = "2026-05-06T09:30:00+08:00"
NOW_TODAY_DT = datetime.fromisoformat(NOW_TODAY)
NOW_NEXT = "2026-05-08T09:30:00+08:00"
NOW_NEXT_DT = datetime.fromisoformat(NOW_NEXT)

V4_ENV_KEYS = (
    ENV_STAGE1_BUGFIX,
    ENV_V4_DUE_INDEX,
    ENV_V4_EVENT_BRIDGE,
    "STENO_351_CLOCK_GATE",
    "STENO_353_M02_TIERED_PACK",
    "STENO_353_LONG_LAST1_GUARD",
    "STENO_353_NARROW_RECENT_DAILY",
)


@pytest.fixture(autouse=True)
def clean_v4_env(monkeypatch):
    for key in V4_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _turn(
    seq: int,
    *,
    user: str,
    assistant: str = "好的，我记下来了。",
    ts: str = "2026-05-01T10:00:00+08:00",
    known_at: str | None = None,
    session: str = "s1",
    **extra_fields,
) -> dict:
    return {
        "id": f"t{seq}",
        "turn": seq,
        "path": f"session/dialog/{session}.jsonl",
        "start_line": seq,
        "end_line": seq,
        "session": session,
        "session_id": session,
        "timestamp": ts,
        "known_at": known_at or ts,
        "user": user,
        "assistant": assistant,
        "text": user,
        **extra_fields,
    }


def _v4_note(
    nid: str,
    *,
    ev: str,
    fc: str,
    ot: list[int],
    publish_seq: int,
    item: str,
    text: str,
    due: dict[str, str] | None = None,
    op: str = "new",
    status: str = "active",
    ts: str = "2026-05-01T10:00:00+08:00",
    known_at: str | None = None,
    session: str = "s1",
    supersedes_ids: tuple[str, ...] = (),
    five4_target: str | None = None,
) -> dict:
    five4_op = "retract" if op == "drop" else op
    extra = {
        "_note_body": True,
        "schema_version": "write10-v4",
        "ev": ev,
        "fc": fc,
        "due": due,
        "ot": list(ot),
        "origin_turn": ot[-1],
        "source_turn": publish_seq,
        "publish_seq": publish_seq,
        "five4_op": five4_op,
        "five4_item": item,
        "status": status,
    }
    if five4_target:
        extra["five4_target"] = five4_target
    rec = {
        "id": nid,
        "schema_version": "write10-v4",
        "path": f"digest/direct/2026-05-01/{nid}.md",
        "start_line": 1,
        "end_line": 1,
        "session": session,
        "session_id": session,
        "turn": publish_seq,
        "publish_seq": publish_seq,
        "origin_turn": ot[-1],
        "ot": list(ot),
        "ev": ev,
        "fc": fc,
        "due": due,
        "op": op,
        "five4_op": five4_op,
        "five4_item": item,
        "status": status,
        "timestamp": ts,
        "known_at": known_at or ts,
        "user": "",
        "assistant": "",
        "text": f"{item}：{text}",
        "supersedes_ids": supersedes_ids,
        "extra": extra,
    }
    if five4_target:
        rec["five4_target"] = five4_target
    return rec


def _v3_note(
    nid: str,
    *,
    origin_turn: int,
    publish_seq: int,
    item: str,
    text: str,
    op: str = "new",
    ts: str = "2026-05-01T10:00:00+08:00",
    session: str = "s1",
) -> dict:
    return {
        "id": nid,
        "path": f"digest/direct/2026-05-01/{nid}.md",
        "start_line": 1,
        "end_line": 1,
        "session": session,
        "session_id": session,
        "turn": publish_seq,
        "timestamp": ts,
        "known_at": ts,
        "user": "",
        "assistant": "",
        "text": f"{item}：{text}",
        "five4_op": op,
        "five4_item": item,
        "status": "active",
        "extra": {
            "_note_body": True,
            "five4_op": op,
            "five4_item": item,
            "source_turn": publish_seq,
            "publish_seq": publish_seq,
            "origin_turn": origin_turn,
        },
    }


# ---------------------------------------------------------------------------
# 1. Default-OFF 100% Bit-Exact Zero Diff
# ---------------------------------------------------------------------------

def test_default_off_bit_exact_zero_diff(monkeypatch):
    records = [
        _turn(1, user="平时喜欢无糖黑咖啡，不加奶。", ts="2026-05-01T08:00:00+08:00"),
        _turn(2, user="2026年5月6日记得提醒我交物业费。", ts="2026-05-01T09:00:00+08:00"),
        _turn(3, user="物业费不用交了，房东已经帮我垫付。", ts="2026-05-02T09:00:00+08:00"),
        _turn(4, user="咱们那次口腔检查定在下周三上午。", ts="2026-05-02T10:00:00+08:00"),
        _v4_note(
            "n_fee_1",
            ev="hoa_fee",
            fc="due",
            ot=[2],
            publish_seq=4,
            item="物业费",
            text="2026-05-06交物业费。",
            due={"d": TODAY_ISO, "s": "active"},
            ts="2026-05-01T09:00:00+08:00",
            known_at="2026-05-02T10:00:00+08:00",
        ),
        _v4_note(
            "n_fee_2",
            ev="hoa_fee",
            fc="due",
            ot=[3],
            publish_seq=4,
            item="物业费",
            text="物业费已取消，房东已垫付。",
            due={"d": TODAY_ISO, "s": "cancelled"},
            op="cancel",
            status="cancelled",
            ts="2026-05-02T09:00:00+08:00",
            known_at="2026-05-02T10:00:00+08:00",
        ),
        _v4_note(
            "n_dentist",
            ev="dental_visit",
            fc="due",
            ot=[4],
            publish_seq=4,
            item="口腔检查",
            text="2026-05-06上午口腔检查。",
            due={"d": TODAY_ISO, "s": "active"},
            ts="2026-05-02T10:00:00+08:00",
            known_at="2026-05-02T10:00:00+08:00",
        ),
    ]

    profile = PipelineProfile(max_primary=12, total_budget=4500)
    ext = {"t1": 0.85, "t2": 0.70, "t3": 0.40, "t4": 0.30}

    # Baseline with env unset
    r_unset = StenoV3Pipeline(
        profile=profile,
        due_request=DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily"),
    ).run(
        query="早上好，今天状态怎么样？",
        raw_records=records,
        now=NOW_TODAY_DT,
        cutoff_turn=10,
        external_rank_scores=ext,
    )
    r_unset_mq = StenoV3Pipeline(
        profile=profile,
        due_request=DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily"),
    ).run_multi_query(
        queries=["早上好，今天状态怎么样？", "物业费还用管吗？"],
        raw_records=records,
        now=NOW_TODAY_DT,
        cutoff_turn=10,
        external_rank_scores_list=[ext, ext],
    )

    # Explicitly set all switches to 0
    monkeypatch.setenv(ENV_STAGE1_BUGFIX, "0")
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "0")
    monkeypatch.setenv(ENV_V4_EVENT_BRIDGE, "0")

    r_zero = StenoV3Pipeline(
        profile=profile,
        due_request=DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily"),
    ).run(
        query="早上好，今天状态怎么样？",
        raw_records=records,
        now=NOW_TODAY_DT,
        cutoff_turn=10,
        external_rank_scores=ext,
    )
    r_zero_mq = StenoV3Pipeline(
        profile=profile,
        due_request=DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily"),
    ).run_multi_query(
        queries=["早上好，今天状态怎么样？", "物业费还用管吗？"],
        raw_records=records,
        now=NOW_TODAY_DT,
        cutoff_turn=10,
        external_rank_scores_list=[ext, ext],
    )

    assert r_unset.text == r_zero.text
    assert r_unset.final_tokens == r_zero.final_tokens
    assert r_unset.trace.l2_primary_ids == r_zero.trace.l2_primary_ids
    assert r_unset_mq.text == r_zero_mq.text
    assert r_unset_mq.trace.l2_primary_ids == r_zero_mq.trace.l2_primary_ids

    # Confirm v4 runtime metadata is NOT injected into L1 when all switches are 0
    view = build_authorized_view(query="早上好", raw_records=records, now=NOW_TODAY_DT, cutoff_turn=10)
    d_items, _, _, _ = build_dialogue_channel(view, include_record_ids={"t1", "t4", "n_dentist"})
    for it in d_items:
        assert "v4_ev" not in it.metadata
        assert "v4_due_active_today" not in it.metadata
        assert "v4_same_ev_as_top3" not in it.metadata


# ---------------------------------------------------------------------------
# 2. v4 Metadata Zero-Loss Passthrough & v3 Backward Compatibility
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "enable_env",
    [ENV_STAGE1_BUGFIX, ENV_V4_DUE_INDEX, ENV_V4_EVENT_BRIDGE],
)
def test_v4_metadata_passthrough_and_v3_compat(monkeypatch, enable_env):
    monkeypatch.setenv(enable_env, "1")

    chunk_v4 = SimpleNamespace(
        path="digest/direct/2026-05-01/n_v4.md",
        start_line=1,
        end_line=1,
        embedding=None,
        metadata={
            "known_at": "2026-05-01T12:00:00+08:00",
            "schema_version": "write10-v4",
            "ev": "Dentist_Appt",
            "fc": "due",
            "due": {"d": NEXT_DAY_ISO, "s": "rescheduled", "prev": TODAY_ISO},
            "ot": [14, 12],
            "publish_seq": 16,
            "source_turn": 16,
            "five4_op": "edit",
            "five4_item": "牙医复诊",
        },
    )
    ev_v4 = SimpleNamespace(
        source={
            "source_id": "n_v4",
            "path": "digest/direct/2026-05-01/n_v4.md",
            "session": "s1",
            "turn": 16,
            "time": "2026-05-01T10:00:00+08:00",
            "utterances": [{"speaker": None, "text": "牙医复诊：改到2026-05-08上午10点。"}],
        },
        chunk=chunk_v4,
        first_time=datetime.fromisoformat("2026-05-01T10:00:00+08:00"),
        last_time=datetime.fromisoformat("2026-05-01T12:00:00+08:00"),
        body="牙医复诊：改到2026-05-08上午10点。",
    )

    chunk_v3 = SimpleNamespace(
        path="digest/direct/2026-05-01/n_v3.md",
        start_line=1,
        end_line=1,
        embedding=None,
        metadata={
            "known_at": "2026-05-01T11:00:00+08:00",
            "five4_op": "new",
            "five4_item": "旧版笔记",
            "origin_turn": 5,
            "source_turn": 8,
        },
    )
    ev_v3 = SimpleNamespace(
        source={
            "source_id": "n_v3",
            "path": "digest/direct/2026-05-01/n_v3.md",
            "session": "s1",
            "turn": 8,
            "time": "2026-05-01T09:00:00+08:00",
            "utterances": [{"speaker": None, "text": "旧版笔记：测试兼容v3无结构化字段。"}],
        },
        chunk=chunk_v3,
        first_time=datetime.fromisoformat("2026-05-01T09:00:00+08:00"),
        last_time=datetime.fromisoformat("2026-05-01T11:00:00+08:00"),
        body="旧版笔记：测试兼容v3无结构化字段。",
    )

    five4_v4_row = {
        "id": "f4_v4",
        "path": "digest/direct/2026-05-01/f4_v4.md",
        "session_id": "s1",
        "turn": 18,
        "time": "2026-05-02T09:00:00+08:00",
        "known_at": "2026-05-02T10:00:00+08:00",
        "user": "以后开会都用简体中文纪要。",
        "op": "new",
        "item": "会议纪要规则",
        "ev": "meeting_notes_rule",
        "fc": "rule",
        "due": None,
        "ot": [18],
        "schema_version": "write10-v4",
    }

    raw = evidence_map_to_records(
        {"n_v4": ev_v4, "n_v3": ev_v3},
        five4_turns=[five4_v4_row],
    )
    raw_by_id = {r["id"]: r for r in raw}
    assert raw_by_id["n_v4"]["ev"] == "dentist_appt"
    assert raw_by_id["n_v4"]["due"] == {"d": NEXT_DAY_ISO, "s": "rescheduled", "prev": TODAY_ISO}
    assert raw_by_id["n_v4"]["fc"] == "due"
    assert raw_by_id["n_v4"]["ot"] == (12, 14)
    assert raw_by_id["n_v4"]["schema_version"] == "write10-v4"
    assert raw_by_id["f4_v4"]["ev"] == "meeting_notes_rule"
    assert raw_by_id["f4_v4"]["fc"] == "rule"
    assert raw_by_id["f4_v4"]["ot"] == (18,)
    # v3 graceful fallback
    assert raw_by_id["n_v3"].get("ev") is None
    assert raw_by_id["n_v3"].get("due") is None
    assert raw_by_id["n_v3"].get("fc") is None
    assert raw_by_id["n_v3"].get("ot") is None
    assert raw_by_id["n_v3"].get("schema_version") is None

    # L0 AuthorizedView passthrough
    view = build_authorized_view(query="牙医复诊 旧版笔记 会议纪要", raw_records=raw, now=NOW_TODAY_DT, cutoff_turn=20)
    l0_by_id = {r.record_id: r for r in view.records}
    assert l0_by_id["n_v4"].extra["ev"] == "dentist_appt"
    assert l0_by_id["n_v4"].extra["due"] == {"d": NEXT_DAY_ISO, "s": "rescheduled", "prev": TODAY_ISO}
    assert l0_by_id["n_v4"].extra["fc"] == "due"
    assert l0_by_id["n_v4"].extra["ot"] == (12, 14)
    assert l0_by_id["n_v4"].extra["schema_version"] == "write10-v4"
    assert l0_by_id["n_v3"].extra.get("ev") is None

    # L1 Dialogue & Verbatim passthrough
    d_items, _, _, _ = build_dialogue_channel(view, include_record_ids={"n_v4", "n_v3", "f4_v4"})
    d_by_id = {it.item_id: it for it in d_items}
    assert d_by_id["n_v4"].metadata["ev"] == "dentist_appt"
    assert d_by_id["n_v4"].metadata["due"] == {"d": NEXT_DAY_ISO, "s": "rescheduled", "prev": TODAY_ISO}
    assert d_by_id["n_v4"].metadata["fc"] == "due"
    assert d_by_id["n_v4"].metadata["ot"] == (12, 14)
    assert d_by_id["n_v4"].metadata["schema_version"] == "write10-v4"
    assert d_by_id["n_v3"].metadata.get("ev") is None

    v_items = build_verbatim_channel(view)
    v_by_root = {it.span.root_id: it for it in v_items}
    assert "n_v4" in v_by_root
    assert v_by_root["n_v4"].metadata["ev"] == "dentist_appt"
    assert v_by_root["n_v4"].metadata["fc"] == "due"
    assert v_by_root["n_v4"].metadata["ot"] == (12, 14)


# ---------------------------------------------------------------------------
# 3. STENO_353_V4_DUE_INDEX: Proactive Activation + ot Multi-Turn + Light Clue
# ---------------------------------------------------------------------------

def test_v4_due_precise_activation_proactive_greeting_and_multiturn_ot(monkeypatch):
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "1")

    # Colloquial multi-turn schedule split across turns 12 & 14 (no explicit date syntax
    # for native DueRowParser to parse, zero lexical overlap with greeting query).
    records = [
        _turn(1, user="平时喜欢喝乌龙茶。", ts="2026-05-01T08:00:00+08:00"),
        _turn(12, user="诊所那边给我排了个号，大概就在节后头一天。", ts="2026-05-01T10:00:00+08:00"),
        _turn(14, user="嗯对，就是复查矫正器那件事，早上十点半到就行。", ts="2026-05-01T10:05:00+08:00"),
        _turn(16, user="好，那今天先聊到这儿。", ts="2026-05-01T10:10:00+08:00"),
        _v4_note(
            "n_dental",
            ev="ortho_checkup",
            fc="due",
            ot=[12, 14],
            publish_seq=16,
            item="矫正器复查",
            text="定于2026-05-06上午10:30去诊所复查矫正器。",
            due={"d": TODAY_ISO, "s": "active"},
            ts="2026-05-01T10:05:00+08:00",
            known_at="2026-05-01T11:00:00+08:00",
        ),
    ]
    base_scores = {"t1": 1.20}

    # Test via DueRequest.apply directly
    view = build_authorized_view(
        query="早上好，今天聊点什么呢？",
        raw_records=records,
        now=NOW_TODAY_DT,
        cutoff_turn=20,
    )
    due_req = DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily")
    out_view, ranked = due_req.apply(view, view.query, base_scores, {})

    assert ranked is not None
    # Primary real user dialogue turn in ot=[12, 14] is boosted (ot[-1] = t14, never _note_body,
    # max 1 turn per ev to avoid flooding tight budgets).
    assert "t14" in ranked
    assert "t12" not in ranked
    assert "n_dental" not in ranked
    assert ranked["t14"] == pytest.approx(1.20 + 0.30, abs=1e-6)

    # Standard light clue uses real user turn verbatim (NEVER LLM-paraphrased note text!)
    out_by_id = {r.record_id: r for r in out_view.records}
    assert out_by_id["t14"].extra["_due_hit"] is True
    assert out_by_id["t14"].extra["date_clue_text"].startswith(f"[{TODAY_ISO} (今日事项)] ")
    assert "嗯对，就是复查矫正器那件事" in out_by_id["t14"].extra["date_clue_text"]
    assert "定于2026-05-06" not in out_by_id["t14"].extra["date_clue_text"]

    # End-to-end single-query pipeline (with and without DueRequest)
    for use_req in (True, False):
        pipe = StenoV3Pipeline(
            profile=PipelineProfile(max_primary=12, total_budget=4500),
            due_request=DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily") if use_req else None,
        )
        receipt = pipe.run(
            query="早上好，今天聊点什么呢？",
            raw_records=records,
            now=NOW_TODAY_DT,
            cutoff_turn=20,
            external_rank_scores=base_scores,
        )
        assert receipt.commit_ok
        assert "t14" in receipt.trace.l2_primary_ids
        assert "矫正器" in receipt.text

    # End-to-end multi-query pipeline
    mq_receipt = StenoV3Pipeline(
        profile=PipelineProfile(max_primary=12, total_budget=4500),
        due_request=DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily"),
    ).run_multi_query(
        queries=["早上好，今天聊点什么呢？", "今天天气挺好的。"],
        raw_records=records,
        now=NOW_TODAY_DT,
        cutoff_turn=20,
        external_rank_scores_list=[base_scores, base_scores],
    )
    assert mq_receipt.commit_ok
    assert "t14" in mq_receipt.trace.l2_primary_ids


# ---------------------------------------------------------------------------
# 4. Preserve Native Valid Hits + No Double-Stack + Cap 3 Distinct evs/day
# ---------------------------------------------------------------------------

def test_v4_due_preserves_native_hits_no_stack_and_cap_1_ev(monkeypatch):
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "1")

    records = [
        # t5: pure native valid due hit (NO v4 note!) -> MUST stay untouched at peak + 0.50
        _turn(5, user="2026年5月6日记得提醒我提交报销单。", ts="2026-05-01T08:00:00+08:00"),
        # t8: native valid due hit AND also has a v4 note -> MUST NOT double-stack or eat a v4 slot
        _turn(8, user="2026年5月6日提醒我申报季度个税。", ts="2026-05-01T09:00:00+08:00"),
        _v4_note(
            "n_tax",
            ev="tax_filing",
            fc="due",
            ot=[8],
            publish_seq=10,
            item="季度个税申报",
            text="2026-05-06申报季度个税。",
            due={"d": TODAY_ISO, "s": "active"},
            ts="2026-05-01T09:00:00+08:00",
        ),
        # Four colloquial strict-commitment turns missed by native parser, covered by 4 distinct v4 evs
        _turn(11, user="物业已确认节后第一天预约上门体检水表。", ts="2026-05-01T10:00:00+08:00"),
        _turn(12, user="快递驿站那件包裹节后第一天截止保管。", ts="2026-05-01T11:00:00+08:00"),
        _turn(13, user="图书馆借的参考书节后第一天到期归还。", ts="2026-05-01T12:00:00+08:00"),
        _turn(14, user="车库月卡续费也是节后第一天到期。", ts="2026-05-01T13:00:00+08:00"),
        _turn(16, user="收到，先忙其他事。", ts="2026-05-01T14:00:00+08:00"),
        _v4_note("n_ev1", ev="ev_water", fc="due", ot=[11], publish_seq=11, item="水表检修", text="2026-05-06检修水表。", due={"d": TODAY_ISO, "s": "active"}),
        _v4_note("n_ev2", ev="ev_parcel", fc="due", ot=[12], publish_seq=12, item="取快递", text="2026-05-06包裹截止。", due={"d": TODAY_ISO, "s": "active"}),
        _v4_note("n_ev3", ev="ev_book", fc="due", ot=[13], publish_seq=13, item="还图书馆书", text="2026-05-06还书。", due={"d": TODAY_ISO, "s": "active"}),
        _v4_note("n_ev4", ev="ev_parking", fc="due", ot=[14], publish_seq=14, item="车库续费", text="2026-05-06月卡到期。", due={"d": TODAY_ISO, "s": "active"}),
    ]
    base_scores = {"t1": 2.0}
    view = build_authorized_view(query="嗨，早上好", raw_records=records, now=NOW_TODAY_DT, cutoff_turn=25)
    due_req = DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily")
    _, ranked = due_req.apply(view, view.query, base_scores, {})

    assert ranked is not None
    # Native hits preserved untouched above v4 incremental hits
    assert ranked["t5"] >= 2.49
    assert ranked["t8"] >= 2.49
    # Tightened high-precision cap: at most 1 incremental v4 event added per query (newest publish_seq: t14)
    added_v4 = [rid for rid in ("t11", "t12", "t13", "t14") if rid in ranked]
    assert added_v4 == ["t14"]
    assert ranked["t14"] == pytest.approx(2.30, abs=1e-6)


def test_v4_due_precision_gates_suppress_same_day_next_day_non_due_and_paraphrase_leak(monkeypatch):
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "1")

    records = [
        _turn(1, user="平时喝乌龙茶。", ts="2026-05-01T08:00:00+08:00"),
        # Same-day delta=0 -> MUST NOT activate
        _turn(2, user="今天下午有个会议预约。", ts="2026-05-06T08:00:00+08:00"),
        # Casual next-day delta=1 -> MUST NOT activate
        _turn(3, user="明天上午预约去取一下东西。", ts="2026-05-05T16:00:00+08:00"),
        # Non-due facet fc="fact" -> MUST NOT activate
        _turn(4, user="节后头一天是公司周年纪念日预约参观。", ts="2026-05-01T09:00:00+08:00"),
        # Tentative hedge -> MUST NOT activate
        _turn(5, user="节后头一天说不定去复查，看情况再说。", ts="2026-05-01T09:30:00+08:00"),
        # Valid high-precision delta>=2 commitment whose note contains a synthetic token absent from user turn
        _turn(6, user="节后头一天上午十点预约去牙科复查。", ts="2026-05-01T10:00:00+08:00"),
        _v4_note("n_d0", ev="ev_d0", fc="due", ot=[2], publish_seq=2, item="今日会", text="2026-05-06开会。", due={"d": TODAY_ISO, "s": "active"}, ts="2026-05-06T08:00:00+08:00"),
        _v4_note("n_d1", ev="ev_d1", fc="due", ot=[3], publish_seq=3, item="明日取件", text="2026-05-06取件。", due={"d": TODAY_ISO, "s": "active"}, ts="2026-05-05T16:00:00+08:00"),
        _v4_note("n_fact", ev="ev_fact", fc="fact", ot=[4], publish_seq=4, item="周年日", text="2026-05-06周年日。", due={"d": TODAY_ISO, "s": "active"}, ts="2026-05-01T09:00:00+08:00"),
        _v4_note("n_hedge", ev="ev_hedge", fc="due", ot=[5], publish_seq=5, item="待定复查", text="2026-05-06复查。", due={"d": TODAY_ISO, "s": "active"}, ts="2026-05-01T09:30:00+08:00"),
        _v4_note("n_valid", ev="ev_valid", fc="due", ot=[6], publish_seq=6, item="牙科复查", text="PARAPHRASE_ONLY_TOKEN 2026-05-06牙科复查。", due={"d": TODAY_ISO, "s": "active"}, ts="2026-05-01T10:00:00+08:00"),
    ]
    view = build_authorized_view(query="早上好", raw_records=records, now=NOW_TODAY_DT, cutoff_turn=10)
    due_req = DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily")
    out_view, ranked = due_req.apply(view, view.query, {"t1": 1.0}, {})

    assert "t6" in ranked
    assert "t2" not in ranked
    assert "t3" not in ranked
    assert "t4" not in ranked
    assert "t5" not in ranked
    # Clue MUST use real user turn verbatim, never LLM-paraphrased note token!
    out_by_id = {r.record_id: r for r in out_view.records}
    assert "PARAPHRASE_ONLY_TOKEN" not in out_by_id["t6"].extra["date_clue_text"]
    assert "牙科复查" in out_by_id["t6"].extra["date_clue_text"]


# ---------------------------------------------------------------------------
# 5. Precise Retraction on Reschedule (`prev == today_iso`) + New Date Activation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("clock_gate_arm", ["", "full"])
def test_v4_due_reschedule_prev_retraction_and_new_date_activation(monkeypatch, clock_gate_arm):
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "1")
    if clock_gate_arm:
        monkeypatch.setenv("STENO_351_CLOCK_GATE", clock_gate_arm)

    records = [
        _turn(1, user="平时早起会去公园快走半小时。", ts="2026-05-01T07:00:00+08:00"),
        # Explicit native-parseable schedule on 2026-05-06
        _turn(10, user="2026年5月6日记得提醒我参加架构评审会。", ts="2026-05-01T09:00:00+08:00"),
        # Colloquial reschedule that native regex does NOT link to t10 (no shared words or explicit date)
        _turn(20, user="刚才主办方通知我顺延两天到周五早上再开。", ts="2026-05-03T11:00:00+08:00"),
        _v4_note(
            "n_rev_1",
            ev="arch_review",
            fc="due",
            ot=[10],
            publish_seq=12,
            item="架构评审会",
            text="原定2026-05-06参加架构评审会。",
            due={"d": TODAY_ISO, "s": "active"},
            ts="2026-05-01T09:00:00+08:00",
            known_at="2026-05-01T12:00:00+08:00",
        ),
        _v4_note(
            "n_rev_2",
            ev="arch_review",
            fc="due",
            ot=[20],
            publish_seq=22,
            item="架构评审会",
            text="架构评审会从2026-05-06改期到2026-05-08周五上午。",
            due={"d": NEXT_DAY_ISO, "s": "rescheduled", "prev": TODAY_ISO},
            op="edit",
            ts="2026-05-03T11:00:00+08:00",
            known_at="2026-05-03T12:00:00+08:00",
        ),
    ]
    base_scores = {"t1": 1.0, "t10": 0.1, "t20": 0.1}

    # --- A. On OLD date 2026-05-06 (no_due_control counterfactual!) ---
    view_old = build_authorized_view(query="早安，今天有空聊聊吗？", raw_records=records, now=NOW_TODAY_DT, cutoff_turn=30)
    due_old = DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily")
    out_view_old, ranked_old = due_old.apply(view_old, view_old.query, base_scores, {})

    assert "t10" in due_old.invalidated_ids
    assert "n_rev_1" in due_old.invalidated_ids
    # t10 must NOT receive a due boost on the retracted old date
    assert ranked_old["t10"] == pytest.approx(0.1)
    # Build verbatim channel with invalidated_due_ids -> ZERO 今日事项 clue emitted!
    v_old = build_verbatim_channel(out_view_old, invalidated_due_ids=due_old.invalidated_ids)
    assert all(not it.date_clue_text for it in v_old)

    # Full pipeline check on old date: zero 今日事项 banner/clue
    rec_old = StenoV3Pipeline(
        profile=PipelineProfile(max_primary=12, total_budget=4500),
        due_request=DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily"),
    ).run(
        query="早安，今天有空聊聊吗？",
        raw_records=records,
        now=NOW_TODAY_DT,
        cutoff_turn=30,
        external_rank_scores=base_scores,
    )
    assert not rec_old.plan.p2_date_clues
    assert "今日事项" not in rec_old.text

    # --- B. On NEW rescheduled date 2026-05-08 -> precisely activates t20! ---
    view_new = build_authorized_view(query="早安，今天有空聊聊吗？", raw_records=records, now=NOW_NEXT_DT, cutoff_turn=30)
    due_new = DueRequest(DueSnapshotCache(), NOW_NEXT_DT, "daily")
    _, ranked_new = due_new.apply(view_new, view_new.query, base_scores, {})

    assert "t20" not in due_new.invalidated_ids
    assert ranked_new["t20"] == pytest.approx(1.0 + 0.30, abs=1e-6)
    assert ranked_new["t10"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# 6. Precise Retraction on `cancelled` and `done` (Single & Multi-Query)
# ---------------------------------------------------------------------------

def test_v4_due_cancel_and_done_retraction_single_and_multiquery(monkeypatch):
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "1")

    records = [
        _turn(1, user="最近在学烘焙全麦面包。", ts="2026-05-01T08:00:00+08:00"),
        _turn(10, user="2026年5月6日记得提醒我去医院体检。", ts="2026-05-01T09:00:00+08:00"),
        _turn(11, user="2026年5月6日记得提醒我续签租房合同。", ts="2026-05-01T10:00:00+08:00"),
        _turn(20, user="体检名额被我退掉了。", ts="2026-05-02T11:00:00+08:00"),
        _turn(21, user="租房续签刚刚已经办妥签字了。", ts="2026-05-02T12:00:00+08:00"),
        _v4_note("n_ex1", ev="health_check", fc="due", ot=[10], publish_seq=12, item="体检", text="2026-05-06体检。", due={"d": TODAY_ISO, "s": "active"}),
        _v4_note("n_ex2", ev="health_check", fc="due", ot=[20], publish_seq=22, item="体检", text="体检已取消。", due={"d": TODAY_ISO, "s": "cancelled"}, op="cancel", status="cancelled"),
        _v4_note("n_rn1", ev="lease_renew", fc="due", ot=[11], publish_seq=12, item="续签租房", text="2026-05-06续签。", due={"d": TODAY_ISO, "s": "active"}),
        _v4_note("n_rn2", ev="lease_renew", fc="due", ot=[21], publish_seq=22, item="续签租房", text="续签已完成。", due={"d": TODAY_ISO, "s": "done"}, op="edit", status="active"),
    ]
    base_scores = {"t1": 1.0, "t10": 0.1, "t11": 0.1}

    # Single-query
    pipe_sq = StenoV3Pipeline(
        profile=PipelineProfile(max_primary=12, total_budget=4500),
        due_request=DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily"),
    )
    res_sq = pipe_sq.run(
        query="今天天气不错，想聊聊烘焙。",
        raw_records=records,
        now=NOW_TODAY_DT,
        cutoff_turn=30,
        external_rank_scores=base_scores,
    )
    assert not res_sq.plan.p2_date_clues
    assert "今日事项" not in res_sq.text

    # Multi-query (both with DueRequest and standalone without DueRequest)
    for with_req in (True, False):
        pipe_mq = StenoV3Pipeline(
            profile=PipelineProfile(max_primary=12, total_budget=4500),
            due_request=DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily") if with_req else None,
        )
        res_mq = pipe_mq.run_multi_query(
            queries=["今天天气不错，想聊聊烘焙。", "全麦面包发酵多久？"],
            raw_records=records,
            now=NOW_TODAY_DT,
            cutoff_turn=30,
            external_rank_scores_list=[base_scores, base_scores],
        )
        assert not res_mq.plan.p2_date_clues
        assert "今日事项" not in res_mq.text


# ---------------------------------------------------------------------------
# 7. Strict Causal Zero-Leakage (`known_at <= now` & `publish_seq <= cutoff_turn`)
# ---------------------------------------------------------------------------

def test_v4_due_and_bridge_strict_causal_zero_leakage(monkeypatch):
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "1")
    monkeypatch.setenv(ENV_V4_EVENT_BRIDGE, "1")

    records = [
        _turn(1, user="2026年5月6日记得提醒我交宽带费。", ts="2026-05-01T09:00:00+08:00"),
        _turn(5, user="宽带费其实后面再说，先不急。", ts="2026-05-02T09:00:00+08:00"),
        _turn(6, user="诊所那边说节后头一天过去就行。", ts="2026-05-02T10:00:00+08:00"),
        # Note A: published AFTER cutoff_turn=8 (publish_seq=12 > 8) -> MUST NOT retract t1!
        _v4_note(
            "n_future_pub",
            ev="broadband_fee",
            fc="due",
            ot=[5],
            publish_seq=12,
            item="宽带费",
            text="宽带费已取消。",
            due={"d": TODAY_ISO, "s": "cancelled"},
            op="cancel",
            status="cancelled",
            ts="2026-05-02T09:00:00+08:00",
            known_at="2026-05-05T10:00:00+08:00",
        ),
        # Note B: known_at AFTER now (2026-05-06T12:00:00 > 09:30:00) -> MUST NOT activate t6!
        _v4_note(
            "n_future_known",
            ev="secret_future_evt",
            fc="due",
            ot=[6],
            publish_seq=7,
            item="未来批封账事件",
            text="2026-05-06隐蔽口语提醒。",
            due={"d": TODAY_ISO, "s": "active"},
            ts="2026-05-02T10:00:00+08:00",
            known_at="2026-05-06T12:00:00+08:00",
        ),
    ]

    # 1) Full L0 + DueRequest path: L0 already rejects future records, v4 sees zero leakage
    view = build_authorized_view(query="早上好", raw_records=records, now=NOW_TODAY_DT, cutoff_turn=8)
    assert "n_future_pub" in view.rejected_by_l0
    assert "n_future_known" in view.rejected_by_l0

    due_req = DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily")
    _, ranked = due_req.apply(view, view.query, {"t1": 0.2, "t6": 0.2}, {})
    assert "t1" in ranked and ranked["t1"] > 0.5  # Native hit on t1 was NOT prematurely retracted!
    assert ranked["t6"] == pytest.approx(0.2)     # Future known_at note did NOT leak activation!

    # 2) Direct defense-in-depth check: even if a note bypassed L0 with turn<=cutoff but publish_seq>cutoff
    #    or known_at>now, build_v4_event_index itself strictly filters it out!
    bypass_records = [
        _turn(1, user="原话一", ts="2026-05-01T09:00:00+08:00"),
        _turn(6, user="原话六", ts="2026-05-02T10:00:00+08:00"),
        {
            **_v4_note(
                "n_sneaky_pub",
                ev="sneaky_pub",
                fc="due",
                ot=[6],
                publish_seq=15,  # > cutoff_turn=8
                item="越界发布",
                text="越界批次。",
                due={"d": TODAY_ISO, "s": "active"},
                ts="2026-05-02T10:00:00+08:00",
                known_at="2026-05-03T10:00:00+08:00",
            ),
            "turn": 6,  # spoofed turn <= cutoff to test v4_index's own publish_seq guard
        },
    ]
    view_bypass = build_authorized_view(query="早", raw_records=bypass_records, now=NOW_TODAY_DT, cutoff_turn=8)
    v4_idx = build_v4_event_index(view_bypass, now_dt=NOW_TODAY_DT)
    assert "sneaky_pub" not in v4_idx.states_by_ev
    assert not v4_idx.active_today_activations


# ---------------------------------------------------------------------------
# 8. STENO_353_V4_EVENT_BRIDGE: Same-ev Closure Preserves Top-6, Caps at 2
# ---------------------------------------------------------------------------

def test_v4_event_bridge_closure_preserves_top6_and_caps_at_2(monkeypatch):
    monkeypatch.setenv(ENV_V4_EVENT_BRIDGE, "1")

    records = [
        # Top-6 candidates (t1..t6)
        _turn(1, user="项目A预算初定10万元。", ts="2026-05-01T08:00:00+08:00"),
        _turn(2, user="项目B供应商初选甲公司。", ts="2026-05-01T08:10:00+08:00"),
        _turn(3, user="项目C周五举行发布会。", ts="2026-05-01T08:20:00+08:00"),
        _turn(4, user="项目D使用蓝色主题。", ts="2026-05-01T08:30:00+08:00"),
        _turn(5, user="项目E接口版本v1。", ts="2026-05-01T08:40:00+08:00"),
        _turn(6, user="普通背景记录六。", ts="2026-05-01T08:50:00+08:00"),
        # Ranks #7..#11 filler
        _turn(7, user="普通背景记录七。", ts="2026-05-01T09:00:00+08:00"),
        _turn(8, user="普通背景记录八。", ts="2026-05-01T09:10:00+08:00"),
        _turn(9, user="普通背景记录九。", ts="2026-05-01T09:20:00+08:00"),
        _turn(10, user="普通背景记录十。", ts="2026-05-01T09:30:00+08:00"),
        _turn(11, user="普通背景记录十一。", ts="2026-05-01T09:40:00+08:00"),
        # Later updates for ev_a (edit), ev_b (replace), ev_c (cancel), ev_d (confirm -> no bridge!), ev_e (future -> no leak!)
        _turn(21, user="最新决定改成了18万元。", ts="2026-05-04T09:00:00+08:00"),
        _turn(22, user="最终换成乙公司供货。", ts="2026-05-04T09:10:00+08:00"),
        _turn(23, user="发布会取消不办了。", ts="2026-05-04T09:20:00+08:00"),
        _turn(24, user="还是维持蓝色不变。", ts="2026-05-04T09:30:00+08:00"),
        _turn(25, user="接口升级到v2。", ts="2026-05-04T09:40:00+08:00"),
        # v4 notes
        _v4_note("na1", ev="ev_a", fc="fact", ot=[1], publish_seq=6, item="项目A预算", text="初定10万。"),
        _v4_note("na2", ev="ev_a", fc="fact", ot=[21], publish_seq=22, item="项目A预算", text="改为18万。", op="edit"),
        _v4_note("nb1", ev="ev_b", fc="fact", ot=[2], publish_seq=6, item="项目B供应商", text="初选甲公司。"),
        _v4_note("nb2", ev="ev_b", fc="fact", ot=[22], publish_seq=23, item="项目B供应商", text="换成乙公司。", op="replace"),
        _v4_note("nc1", ev="ev_c", fc="due", ot=[3], publish_seq=6, item="项目C发布会", text="周五发布。"),
        _v4_note("nc2", ev="ev_c", fc="due", ot=[23], publish_seq=24, item="项目C发布会", text="发布会取消。", op="cancel", status="cancelled"),
        _v4_note("nd1", ev="ev_d", fc="pref", ot=[4], publish_seq=6, item="项目D主题", text="蓝色主题。"),
        _v4_note("nd2", ev="ev_d", fc="pref", ot=[24], publish_seq=25, item="项目D主题", text="确认维持蓝色。", op="confirm"),
        _v4_note("ne1", ev="ev_e", fc="fact", ot=[5], publish_seq=6, item="项目E版本", text="v1。"),
        _v4_note("ne2", ev="ev_e", fc="fact", ot=[25], publish_seq=40, item="项目E版本", text="升级v2。", op="edit"),  # > cutoff=30!
    ]

    ext_scores = {
        "t1": 10.0, "t2": 9.5, "t3": 9.0, "t4": 8.5, "t5": 8.0, "t6": 7.5,
        "t7": 7.0, "t8": 6.5, "t9": 6.0, "t10": 5.5, "t11": 5.0,
        "t21": 0.5, "t22": 0.4, "t23": 0.3, "t24": 0.2, "t25": 0.1,
    }

    profile = PipelineProfile(max_primary=12, dynamic_primary_k=False, dedup_alpha=0.0)
    view = build_authorized_view(
        query="项目进展汇总",
        raw_records=records,
        now=NOW_TODAY_DT,
        cutoff_turn=30,
        profile=profile,
    )
    vec_scores = {rid: 0.5 for rid in ext_scores}
    d_items, n_items, r_items, _ = build_dialogue_channel(
        view,
        precomputed_vec_scores=vec_scores,
        include_record_ids=set(ext_scores.keys()),
        external_scores=ext_scores,
    )
    adj = adjudicate(
        view,
        dialogue_items=d_items,
        verbatim_items=[],
        event_items=[],
        broad_items=[],
        neighbor_items=n_items,
        recent_items=r_items,
        external_rank_scores=ext_scores,
    )

    pri_ids = [it.item_id for it in adj.primary_items]
    # Top-6 is 100% untouched in exact order!
    assert pri_ids[:6] == ["t1", "t2", "t3", "t4", "t5", "t6"]
    # Max 2 bridged items gently placed at #7..#8 (ev_a -> t21, ev_b -> t22); ev_c capped, confirm/future excluded
    assert pri_ids[6:8] == ["t21", "t22"]
    assert "t23" not in pri_ids[:10]
    assert "t24" not in pri_ids[:10]
    assert "t25" not in pri_ids[:10]
    # Remaining tail order preserved (zero global reshuffling)
    assert pri_ids[8:12] == ["t7", "t8", "t9", "t10"]
    assert adj.ranking_notes.get("v4_event_bridged_ids") == ("t21", "t22")


# ---------------------------------------------------------------------------
# 9. Standardized GBDT v4 Metadata Features & Multi-Turn `ot` Anchoring
# ---------------------------------------------------------------------------

def test_v4_gbdt_metadata_features_and_ot_multiturn_anchoring(monkeypatch):
    monkeypatch.setenv(ENV_V4_EVENT_BRIDGE, "1")

    records = [
        _turn(1, user="牙医复诊原定5月6日。", ts="2026-05-01T09:00:00+08:00"),
        _turn(2, user="今天主要讨论跑步配速。", ts="2026-05-01T09:10:00+08:00"),
        _turn(3, user="关于咖啡我只喝无糖美式。", ts="2026-05-01T09:20:00+08:00"),
        _turn(12, user="刚接到电话，体检预约挪到5月6日下午了。", ts="2026-05-02T10:00:00+08:00"),
        _turn(14, user="对，体检就在东院区三楼。", ts="2026-05-02T10:05:00+08:00"),
        _turn(20, user="牙医复诊取消不去了。", ts="2026-05-03T11:00:00+08:00"),
        # v4 notes
        _v4_note("n_den1", ev="dentist", fc="due", ot=[1], publish_seq=4, item="牙医复诊", text="5月6日复诊。", due={"d": TODAY_ISO, "s": "active"}),
        _v4_note("n_den2", ev="dentist", fc="due", ot=[20], publish_seq=22, item="牙医复诊", text="复诊取消。", due={"d": TODAY_ISO, "s": "cancelled"}, op="cancel", status="cancelled"),
        _v4_note("n_cof", ev="coffee_pref", fc="pref", ot=[3], publish_seq=4, item="咖啡偏好", text="只喝无糖美式。", due=None),
        _v4_note("n_chk", ev="clinic_exam", fc="due", ot=[12, 14], publish_seq=16, item="东院区体检", text="2026-05-06下午东院区三楼体检。", due={"d": TODAY_ISO, "s": "active"}),
    ]
    # Upstream Top-3: t1 (dentist), t2 (unanchored), t3 (coffee_pref)
    ext_scores = {"t1": 10.0, "t2": 9.0, "t3": 8.0, "t12": 3.0, "t14": 2.5, "t20": 1.0}

    view = build_authorized_view(query="牙医和体检安排", raw_records=records, now=NOW_TODAY_DT, cutoff_turn=30)
    vec_scores = {rid: 0.5 for rid in ext_scores}
    d_items, _, _, _ = build_dialogue_channel(
        view,
        precomputed_vec_scores=vec_scores,
        include_record_ids=set(ext_scores.keys()),
        external_scores=ext_scores,
    )

    scored_capture: list = []
    adj = adjudicate(
        view,
        dialogue_items=d_items,
        verbatim_items=[],
        event_items=[],
        broad_items=[],
        neighbor_items=[],
        recent_items=[],
        external_rank_scores=ext_scores,
        on_scored=lambda items, _scores: scored_capture.extend(items),
    )

    by_id = {it.item_id: it.metadata for it in scored_capture}
    expected_keys = {
        "v4_ev",
        "v4_fc",
        "v4_due_active_today",
        "v4_due_retracted",
        "v4_is_latest_ev_state",
        "v4_same_ev_as_top3",
    }
    for rid in ("t1", "t2", "t3", "t12", "t14", "t20"):
        assert expected_keys.issubset(by_id[rid].keys())

    # t1: older superseded turn of cancelled dentist ev (in Top-3, sole holder in Top-3)
    assert by_id["t1"]["v4_ev"] == "dentist"
    assert by_id["t1"]["v4_fc"] == "due"
    assert by_id["t1"]["v4_due_active_today"] is False
    assert by_id["t1"]["v4_due_retracted"] is True
    assert by_id["t1"]["v4_is_latest_ev_state"] is False
    assert by_id["t1"]["v4_same_ev_as_top3"] is False

    # t20: latest cancel turn of dentist ev -> shares ev with t1 in Top-3!
    assert by_id["t20"]["v4_ev"] == "dentist"
    assert by_id["t20"]["v4_due_active_today"] is False
    assert by_id["t20"]["v4_due_retracted"] is True
    assert by_id["t20"]["v4_is_latest_ev_state"] is True
    assert by_id["t20"]["v4_same_ev_as_top3"] is True

    # t12 & t14: BOTH anchored by multi-turn ot=[12, 14] of active-today clinic_exam!
    for rid in ("t12", "t14"):
        assert by_id[rid]["v4_ev"] == "clinic_exam"
        assert by_id[rid]["v4_fc"] == "due"
        assert by_id[rid]["v4_due_active_today"] is True
        assert by_id[rid]["v4_due_retracted"] is False
        assert by_id[rid]["v4_is_latest_ev_state"] is True
        assert by_id[rid]["v4_same_ev_as_top3"] is False

    # t3: pref facet, latest state, no due
    assert by_id["t3"]["v4_ev"] == "coffee_pref"
    assert by_id["t3"]["v4_fc"] == "pref"
    assert by_id["t3"]["v4_due_active_today"] is False
    assert by_id["t3"]["v4_due_retracted"] is False
    assert by_id["t3"]["v4_is_latest_ev_state"] is True

    # t2: unanchored / v3-like turn -> clean None / False defaults
    assert by_id["t2"]["v4_ev"] is None
    assert by_id["t2"]["v4_fc"] is None
    assert by_id["t2"]["v4_due_active_today"] is False
    assert by_id["t2"]["v4_due_retracted"] is False
    assert by_id["t2"]["v4_is_latest_ev_state"] is False
    assert by_id["t2"]["v4_same_ev_as_top3"] is False

    # Primary items also carry the standardized metadata (including bridged t20)
    pri_by_id = {it.item_id: it.metadata for it in adj.primary_items}
    assert pri_by_id["t20"]["v4_is_latest_ev_state"] is True
    assert pri_by_id["t20"]["v4_same_ev_as_top3"] is True


# ---------------------------------------------------------------------------
# 10. Combined Switches Budget & Commit Invariants
# ---------------------------------------------------------------------------

def test_combined_v4_and_stage1_switches_invariants(monkeypatch):
    monkeypatch.setenv(ENV_STAGE1_BUGFIX, "1")
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "1")
    monkeypatch.setenv(ENV_V4_EVENT_BRIDGE, "1")

    records = [
        _turn(1, user="预算初版定在10万。", ts="2026-05-01T08:00:00+08:00"),
        _turn(2, user="2026年5月6日记得提醒我开周会。", ts="2026-05-01T09:00:00+08:00"),
        _turn(3, user="诊所排期就在节后第一天上午。", ts="2026-05-01T10:00:00+08:00"),
        _turn(10, user="预算终版调整到15万。", ts="2026-05-03T09:00:00+08:00"),
        _v4_note("nb1", ev="budget_plan", fc="fact", ot=[1], publish_seq=4, item="预算方案", text="初版10万。"),
        _v4_note("nb2", ev="budget_plan", fc="fact", ot=[10], publish_seq=12, item="预算方案", text="终版15万。", op="edit"),
        _v4_note("nm1", ev="weekly_sync", fc="due", ot=[2], publish_seq=4, item="周会", text="2026-05-06开周会。", due={"d": TODAY_ISO, "s": "active"}),
        _v4_note("nc1", ev="clinic_slot", fc="due", ot=[3], publish_seq=4, item="诊所排期", text="2026-05-06上午诊所排期。", due={"d": TODAY_ISO, "s": "active"}),
        _v3_note("nv3", origin_turn=1, publish_seq=4, item="旧笔记", text="历史兼容v3记录。"),
    ]
    ext_scores = {"t1": 5.0, "t2": 1.0, "t3": 0.5, "t10": 0.2}

    receipt = StenoV3Pipeline(
        profile=PipelineProfile(max_primary=12, total_budget=4500),
        due_request=DueRequest(DueSnapshotCache(), NOW_TODAY_DT, "daily"),
    ).run(
        query="预算方案现在定成多少了？",
        raw_records=records,
        now=NOW_TODAY_DT,
        cutoff_turn=20,
        external_rank_scores=ext_scores,
    )
    assert receipt.commit_ok and not receipt.commit_reject_reason
    assert receipt.final_tokens <= 4500
    assert "t10" in receipt.trace.l2_primary_ids
    assert "t3" in receipt.trace.l2_primary_ids
    assert "t2" in receipt.trace.l2_primary_ids


# ---------------------------------------------------------------------------
# 11. Bridge Promotion from Authorized Store When Missing from L1 Pool
# ---------------------------------------------------------------------------

def test_v4_event_bridge_promotes_missing_l1_turn_from_authorized_view(monkeypatch):
    monkeypatch.setenv(ENV_V4_EVENT_BRIDGE, "1")

    records = [
        _turn(1, user="合同初稿金额定为50万。", ts="2026-05-01T08:00:00+08:00"),
        _turn(2, user="背景记录二。", ts="2026-05-01T08:10:00+08:00"),
        _turn(3, user="背景记录三。", ts="2026-05-01T08:20:00+08:00"),
        _turn(4, user="背景记录四。", ts="2026-05-01T08:30:00+08:00"),
        _turn(5, user="背景记录五。", ts="2026-05-01T08:40:00+08:00"),
        _turn(6, user="背景记录六。", ts="2026-05-01T08:50:00+08:00"),
        _turn(7, user="背景记录七。", ts="2026-05-01T09:00:00+08:00"),
        # t30 is in view.records, NOT in L1 dialogue_items passed to adjudicate
        _turn(30, user="法务刚复核完，最终改成了62万。", ts="2026-05-04T15:00:00+08:00"),
        _v4_note("nc1", ev="contract_amt", fc="fact", ot=[1], publish_seq=6, item="合同金额", text="初稿50万。"),
        _v4_note("nc2", ev="contract_amt", fc="fact", ot=[30], publish_seq=30, item="合同金额", text="终版改为62万。", op="edit"),
    ]
    ext = {"t1": 9.0, "t2": 8.0, "t3": 7.0, "t4": 6.0, "t5": 5.0, "t6": 4.0, "t7": 3.0}
    profile = PipelineProfile(max_primary=12, dynamic_primary_k=False, dedup_alpha=0.0)
    view = build_authorized_view(query="合同金额是多少？", raw_records=records, now=NOW_TODAY_DT, cutoff_turn=35, profile=profile)
    # Deliberately omit t30 from L1 dialogue_items (simulates L1 top-120 miss)
    d_items, _, _, _ = build_dialogue_channel(
        view,
        precomputed_vec_scores={rid: 0.5 for rid in ext},
        include_record_ids=set(ext.keys()),
        external_scores=ext,
    )
    d_items_without_t30 = [it for it in d_items if it.item_id != "t30"]
    assert all(it.item_id != "t30" for it in d_items_without_t30)

    scored_capture: list[tuple[tuple, dict]] = []
    adj = adjudicate(
        view,
        dialogue_items=d_items_without_t30,
        verbatim_items=[],
        event_items=[],
        broad_items=[],
        neighbor_items=[],
        recent_items=[],
        external_rank_scores=ext,
        on_scored=lambda base, scores: scored_capture.append((base, scores)),
    )
    pri_ids = [it.item_id for it in adj.primary_items]
    assert pri_ids[:6] == ["t1", "t2", "t3", "t4", "t5", "t6"]
    assert pri_ids[6] == "t30"
    assert len(scored_capture) == 1
    captured_base, captured_scores = scored_capture[0]
    assert any(it.item_id == "t30" for it in captured_base)
    assert "t30" in captured_scores
    bridged_it = adj.primary_items[6]
    assert bridged_it.metadata["v4_ev"] == "contract_amt"
    assert bridged_it.metadata["v4_fc"] == "fact"
    assert bridged_it.metadata["v4_is_latest_ev_state"] is True
    assert bridged_it.metadata["v4_same_ev_as_top3"] is True

