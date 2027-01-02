"""Comprehensive 0-LLM Unit Tests for Steno 3.5.4 Unified 5-Track Orthogonal Index & Single-Pool Prior Adapter.

Strictly 100% synthetic scenarios (zero benchmark plaintext, zero network/LLM calls).
Covers:
  1. Default-OFF (`0`) 100% byte-exact zero-diff parity (pipeline, recall, reranker, lazy torch).
  2. Deliverable 1 deterministic optimizations:
     - Single `build_v4_event_index` per request reused across `due_runtime`, `l1_channels`, `l2_adjudicator`
       (both single-query and multi-query).
     - Merged single session centroid calculation (`SessionBroadTrackClean` + `SessionAuxData`).
     - Non-overlapping dual assistant window (`<1500` full coverage, `>=1500` front 900 + back 600) +
       `asst_head_tf / asst_tail_tf / asst_tail_nums` + intact `TrustedTokCache` 6-tuple contract.
  3. Deliverable 2 `UnifiedRecallIndex` v2 (`STENO_354_UNIFIED_INDEX=1`):
     - Exact closed-form quota accounting (`@120/@180/@240`, explicit time, ordering cue, ablations,
       `drop_tracks` Equal-Seat Core-2 & single-track drop+refill).
     - T1 `sem_rsa` on fixed Stage-1 Top-64/80 pure dialogue (excludes notes, `@120/@180/@240` scale
       invariance, hub suppression lift, `<8 ms/q`).
     - T3 `entity_event_2hop` dual-track DF (colloquial verb filter, strong anchors up to 120,
       small-corpus `max(6,...)` floor, out-edge Top-24 truncation + `df^-0.85`), v4 `ev`/`ot`
       virtual edges with L0 causality, `publish_seq <= cutoff_turn`, `max(ot) <= cutoff_turn`,
       unique `(session_id, orig_turn)` mapping, zero unsigned note nodes in graph, and snapshot
       signature invalidation on v4/`cutoff_turn` changes.
     - T4B bypass reserved slot (`L0->L2->L3`) disabling BOTH `due_time_index.py` (`+0.50`) and
       `v4_index.py` (`+0.30`) global score overwrites while delivering due items cleanly.
     - T5 single `SessionAuxData`, high-entropy `>=0.92` / explicit broad `<=8`, independent sub-track
       accounting, and same-family `<=1` consensus vote (`channel_consensus <= 5`).
     - Three-layer safe cache `<1e-12` numerical parity across prefix append, revocation, edit/reschedule,
       out-of-order insertion, and DF threshold crossing.
  4. Deliverable 3 Single-Pool `prior.pt` Adapter (`STENO_354_SINGLE_POOL_PRIOR=1`):
     - Explicit anchor `b_i^{prior} == background_scores(relevance, strength, kind, f, base)`.
     - Arm B (single RC2 pool, zero dual-pool build) & Arm C (Unified 5-track single pool).
     - `ref_stat_k=120` reference slicing eliminates `@120 -> @240` distribution shift on top-120 slice.
     - Strict trace telemetry (`requested_model / executed_model / fallback_reason / feature_schema_hash /
       pool_hash`) and ZERO silent fallback to R4.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from reme.twinwake.nextgen_v12 import (
    ENV_DROP_TRACKS,
    ENV_FIX4_LEX_GRAPH,
    ENV_FRONTIER_ENABLED,
    ENV_FRONTIER_RECENCY_K,
    ENV_GA_ENABLED,
    ENV_P0B1_ENABLED,
    ENV_R5_D2_ENABLED,
    ENV_RC2_ENABLED,
    ENV_T5_QUOTA_240,
    ENV_TEMP_QUOTA_240,
    ENV_UNIFIED_INDEX,
    MultiPathConfig,
    MultiPathRecallIndex,
    SessionAuxData,
    SnapshotEpisodeAux,
    UnifiedEntityEventGraph2Hop,
    UnifiedRecallConfig,
    UnifiedRecallIndex,
    compute_sem_rsa,
    compute_unified_quotas,
    is_trusted_tok_cache,
    is_unified_index_enabled,
)
from reme.twinwake.nextgen_v12._recall_tracks import (
    FieldedBM25FClean,
    SessionBroadTrackClean,
    _asst_dual_window_stats_cached,
    _split_nonoverlap_asst_windows,
)
from reme.twinwake.steno_v3 import (
    PipelineProfile,
    StenoV3Pipeline,
    l1_channels,
    l2_adjudicator,
    pipeline as pipeline_mod,
    score_evidence_with_r4,
)
from reme.twinwake.steno_v3 import due_runtime as due_runtime_mod
from reme.twinwake.steno_v3 import v4_index as v4_mod
from reme.twinwake.steno_v3.due_runtime import DueRequest, DueSnapshotCache
from reme.twinwake.steno_v3.due_time_index import DueTimeIndex, apply_due_time_boost
from reme.twinwake.steno_v3.r5_d2 import (
    ENV_SINGLE_POOL_PRIOR,
    ENV_SINGLE_POOL_REF_K,
    SinglePoolPriorScorer,
    get_single_pool_ref_k,
    is_prior_available,
    is_single_pool_prior_enabled,
    reset_single_pool_prior_scorer_cache,
)
from reme.twinwake.nextgen_v12.unified_recall import get_unified_t5_quota_240
from reme.twinwake.steno_v3.r5_d2.models import background_scores
from reme.twinwake.steno_v3.r5_d2.sem_rsa import (
    ENV_SEM_RSA_COS_FLOOR_Q,
    ENV_SEM_RSA_PROTECT_HEAD,
    ENV_SEM_RSA_RERANK,
    ENV_SEM_RSA_TOP_N,
    ENV_SEM_RSA_WEIGHT,
    apply_sem_rsa_rerank,
    sem_rsa_rerank_enabled,
)
from reme.twinwake.steno_v3.v4_index import (
    ENV_V4_DUE_INDEX,
    ENV_V4_EVENT_BRIDGE,
    apply_v4_due_incremental,
    arbitrate_due_reserved_clues,
    build_v4_event_index,
)

ALL_354_ENV_KEYS = (
    ENV_UNIFIED_INDEX,
    ENV_DROP_TRACKS,
    ENV_TEMP_QUOTA_240,
    ENV_T5_QUOTA_240,
    ENV_SINGLE_POOL_PRIOR,
    ENV_SINGLE_POOL_REF_K,
    ENV_GA_ENABLED,
    ENV_R5_D2_ENABLED,
    ENV_RC2_ENABLED,
    ENV_FRONTIER_ENABLED,
    ENV_P0B1_ENABLED,
    ENV_FIX4_LEX_GRAPH,
    ENV_FRONTIER_RECENCY_K,
    ENV_V4_DUE_INDEX,
    ENV_V4_EVENT_BRIDGE,
    "STENO_353_STAGE1_BUGFIX",
    "STENO_351_CLOCK_GATE",
    ENV_SEM_RSA_RERANK,
    ENV_SEM_RSA_PROTECT_HEAD,
    ENV_SEM_RSA_WEIGHT,
    ENV_SEM_RSA_TOP_N,
    ENV_SEM_RSA_COS_FLOOR_Q,
    "STENO_354_ADAGRES_CROSS_DAY_EXEMPT",
    "STENO_354_ADAGRES_CROSS_DAY_UPSTREAM",
    "STENO_354_ADAGRES_CROSS_DAY_L2",
    "STENO_354_ADAGRES_CROSS_DAY_SCALE",
    "STENO_354_ADAGRES_AGG_ONLY",
)


@pytest.fixture(autouse=True)
def clean_354_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ALL_354_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    reset_single_pool_prior_scorer_cache()


def _unit_vec(seed: int, dim: int = 1024) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float64)
    return v / np.linalg.norm(v)


def _make_turn(
    tid: int,
    *,
    session: str = "s1",
    ts: str = "2026-05-01T10:00:00Z",
    known_at: str | None = None,
    user: str = "Synthetic topic update",
    assistant: str = "Noted and logged.",
    authorized: bool = True,
    orig_turn: int | None = None,
    **extra,
) -> dict:
    t = {
        "id": tid,
        "authorized": authorized,
        "session": session,
        "session_id": session,
        "date": ts[:10],
        "time": ts,
        "spoken_at": ts,
        "known_at": known_at or ts,
        "user": user,
        "assistant": assistant,
        "path": f"sessions/{session}.jsonl",
        "start_line": orig_turn if orig_turn is not None else tid,
        "end_line": orig_turn if orig_turn is not None else tid,
        "turn": orig_turn if orig_turn is not None else tid,
        "orig_turn": orig_turn if orig_turn is not None else tid,
    }
    t.update(extra)
    return t


def _make_synthetic_corpus(
    n: int,
    *,
    dim: int = 64,
    n_sessions: int = 10,
    base_dt: datetime | None = None,
) -> tuple[list[dict], np.ndarray, np.ndarray, str]:
    dt0 = base_dt or datetime(2026, 4, 1, 9, 0, 0, tzinfo=timezone.utc)
    q_vec = _unit_vec(777, dim)
    topics = [
        ("AtlasCluster AlphaNode latency budget reached 420ms in April.", "Logged AtlasCluster latency report."),
        ("OrionPipeline BetaKey deployment scheduled on 2026-04-15.", "Scheduled OrionPipeline deployment."),
        ("KestrelRouter GammaTag firmware patched with code KR902.", "Updated KestrelRouter firmware record."),
        ("VegaStorage DeltaPod migration moved to 2026-04-22.", "Recorded VegaStorage migration date."),
        ("PolarisCache EpsilonBox memory cap set to 64gb.", "Saved PolarisCache memory cap."),
        ("ZephyrQueue ZetaNode throughput reached 8500qps.", "Noted ZephyrQueue throughput metric."),
    ]
    turns: list[dict] = []
    vecs = np.zeros((n, dim), dtype=np.float64)
    for i in range(1, n + 1):
        dt = dt0 + timedelta(hours=i * 6)
        ts = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        sess = f"sess_{(i - 1) % n_sessions + 1}"
        u_base, a_base = topics[(i - 1) % len(topics)]
        turns.append(
            _make_turn(
                i,
                session=sess,
                ts=ts,
                user=f"Entry {i}: {u_base}",
                assistant=f"{a_base} Reference ID M{i:04d}.",
            )
        )
        v = _unit_vec(1000 + i, dim)
        if i % 6 == 1:
            v = 0.65 * q_vec + 0.35 * v
            v = v / np.linalg.norm(v)
        vecs[i - 1] = v
    now_str = (dt0 + timedelta(hours=(n + 4) * 6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return turns, vecs, q_vec, now_str


def _make_evidence_map(n: int = 24, dim: int = 1024) -> tuple[dict[str, SimpleNamespace], np.ndarray, datetime]:
    base_dt = datetime(2025, 3, 1, 9, 0, 0, tzinfo=timezone.utc)
    q_vec = _unit_vec(9001, dim).astype(np.float32)
    topics = [
        ("Atlas budget plan was updated to 4200 dollars for Q2.", "Noted, the Atlas Q2 budget is now 4200 dollars."),
        ("Orion migration deadline moved from April 3 to April 18.", "Updated Orion migration deadline to April 18."),
        ("Kestrel deployment cluster uses region east-2.", "Recorded Kestrel region east-2."),
        ("Vega storage archive rotates every 14 days.", "Logged Vega rotation schedule."),
        ("Polaris cache latency audit completed on March 10.", "Saved Polaris latency audit notes."),
        ("Zephyr queue worker pool expanded to 32 threads.", "Confirmed Zephyr worker count 32."),
    ]
    ev_map: dict[str, SimpleNamespace] = {}
    for i in range(1, n + 1):
        dt = base_dt + timedelta(hours=i * 3)
        u_txt, a_txt = topics[(i - 1) % len(topics)]
        u_full = f"[Turn {i}] {u_txt}"
        a_full = f"{a_txt} Ref code R{i:03d}."
        sess = f"sess_{(i - 1) // 4 + 1}"
        v = _unit_vec(100 + i, dim).astype(np.float32)
        if (i - 1) % len(topics) in (0, 1):
            v = (0.65 * q_vec + 0.35 * v).astype(np.float32)
            v = v / np.linalg.norm(v)
        src = {
            "source_id": f"c{i}",
            "path": f"sessions/{sess}.jsonl",
            "session": sess,
            "session_id": sess,
            "turn": i,
            "time": dt.isoformat(),
            "start_line": i,
            "end_line": i,
            "utterances": [
                {"speaker": "user", "text": u_full},
                {"speaker": "assistant", "text": a_full},
            ],
        }
        ev_map[f"c{i}"] = SimpleNamespace(
            source=src,
            body=u_full,
            chunk=SimpleNamespace(id=f"c{i}", path=src["path"], embedding=v, metadata={}),
            first_time=dt,
            last_time=dt,
        )
    now = base_dt + timedelta(hours=(n + 2) * 3)
    return ev_map, q_vec, now


# ---------------------------------------------------------------------------
# 1. Default-OFF (`0`) Zero-Diff Compatibility
# ---------------------------------------------------------------------------


def test_default_off_zero_diff(monkeypatch: pytest.MonkeyPatch):
    assert not is_unified_index_enabled()
    assert not is_single_pool_prior_enabled()

    turns, vecs, q_vec, now_str = _make_synthetic_corpus(40, dim=32, n_sessions=6)
    idx_unset = MultiPathRecallIndex(turns, vecs)
    res_unset = idx_unset.retrieve("AtlasCluster latency", q_vec, now_str, cfg=MultiPathConfig.for_pool(120))

    monkeypatch.setenv(ENV_UNIFIED_INDEX, "0")
    monkeypatch.setenv(ENV_SINGLE_POOL_PRIOR, "0")
    idx_zero = MultiPathRecallIndex(turns, vecs)
    res_zero = idx_zero.retrieve("AtlasCluster latency", q_vec, now_str, cfg=MultiPathConfig.for_pool(120))

    assert res_unset.turn_ids == res_zero.turn_ids
    assert dict(res_unset.track_counts) == dict(res_zero.track_counts)
    for c1, c2 in zip(res_unset.candidates, res_zero.candidates, strict=True):
        assert dict(c1.features) == dict(c2.features)

    # Pipeline zero-diff check (single-query and multi-query)
    raw_recs = [
        {
            "id": f"t{i}",
            "turn": i,
            "path": "sessions/s1.jsonl",
            "session_id": "s1",
            "start_line": i,
            "end_line": i,
            "timestamp": f"2026-05-01T{10 + i:02d}:00:00+08:00",
            "known_at": f"2026-05-01T{10 + i:02d}:00:00+08:00",
            "user": f"项目条目 {i}：AtlasCluster 第 {i} 次同步",
            "assistant": f"已记录项目条目 {i}。",
            "text": f"项目条目 {i}",
        }
        for i in range(1, 7)
    ]
    ext = {f"t{i}": 1.0 - 0.1 * i for i in range(1, 7)}
    now_dt = datetime.fromisoformat("2026-05-02T09:00:00+08:00")
    prof = PipelineProfile(max_primary=6, total_budget=2500)

    monkeypatch.delenv(ENV_UNIFIED_INDEX, raising=False)
    monkeypatch.delenv(ENV_SINGLE_POOL_PRIOR, raising=False)
    r1 = StenoV3Pipeline(profile=prof).run(
        query="AtlasCluster 同步情况",
        raw_records=raw_recs,
        now=now_dt,
        external_rank_scores=ext,
        request_id="req_fixed",
    )
    monkeypatch.setenv(ENV_UNIFIED_INDEX, "0")
    monkeypatch.setenv(ENV_SINGLE_POOL_PRIOR, "0")
    r2 = StenoV3Pipeline(profile=prof).run(
        query="AtlasCluster 同步情况",
        raw_records=raw_recs,
        now=now_dt,
        external_rank_scores=ext,
        request_id="req_fixed",
    )
    assert r1.text == r2.text
    assert r1.final_tokens == r2.final_tokens
    assert r1.trace.l2_primary_ids == r2.trace.l2_primary_ids


# ---------------------------------------------------------------------------
# 2. Deliverable 1: Single V4EventIndex Build, Merged Centroids, Non-Overlap Dual Window
# ---------------------------------------------------------------------------


def test_v4_event_index_built_once_per_request_single_and_multi(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "1")
    monkeypatch.setenv(ENV_V4_EVENT_BRIDGE, "1")

    today_iso = "2026-05-06"
    now_dt = datetime.fromisoformat("2026-05-06T09:30:00+08:00")
    records = [
        {
            "id": "t1",
            "turn": 1,
            "path": "sessions/s1.jsonl",
            "session_id": "s1",
            "start_line": 1,
            "end_line": 1,
            "timestamp": "2026-05-01T10:00:00+08:00",
            "known_at": "2026-05-01T10:00:00+08:00",
            "user": "2026年5月6日记得提醒我去口腔诊所复查。",
            "assistant": "好的，记下了。",
            "text": "2026年5月6日记得提醒我去口腔诊所复查。",
        },
        {
            "id": "t2",
            "turn": 2,
            "path": "sessions/s1.jsonl",
            "session_id": "s1",
            "start_line": 2,
            "end_line": 2,
            "timestamp": "2026-05-02T10:00:00+08:00",
            "known_at": "2026-05-02T10:00:00+08:00",
            "user": "把口腔诊所复查改成上午10点。",
            "assistant": "已更新。",
            "text": "把口腔诊所复查改成上午10点。",
        },
        {
            "id": "n1",
            "turn": 2,
            "path": "digest/direct/2026-05-02/n1.md",
            "session_id": "s1",
            "start_line": 1,
            "end_line": 1,
            "timestamp": "2026-05-02T10:00:00+08:00",
            "known_at": "2026-05-02T10:00:00+08:00",
            "user": "",
            "assistant": "",
            "text": "口腔复查：2026-05-06上午10点。",
            "ev": "dental_check",
            "fc": "due",
            "ot": [1, 2],
            "due": {"d": today_iso, "s": "active"},
            "publish_seq": 2,
            "five4_op": "edit",
            "extra": {
                "_note_body": True,
                "ev": "dental_check",
                "fc": "due",
                "ot": [1, 2],
                "due": {"d": today_iso, "s": "active"},
                "publish_seq": 2,
                "five4_op": "edit",
                "status": "active",
            },
        },
    ]

    call_count = 0
    orig_build = v4_mod.build_v4_event_index

    def spy_build(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(v4_mod, "build_v4_event_index", spy_build)

    # Single query with DueRequest (same clock -> exactly 1 build across due + L1 dialogue + L1 verbatim + L2!)
    call_count = 0
    pipe = StenoV3Pipeline(
        profile=PipelineProfile(max_primary=8, total_budget=3000),
        due_request=DueRequest(DueSnapshotCache(), now_dt, "daily"),
    )
    res_sq = pipe.run(
        query="口腔复查怎么安排的？",
        raw_records=records,
        now=now_dt,
        cutoff_turn=5,
        external_rank_scores={"t1": 0.9, "t2": 0.4},
    )
    assert res_sq.commit_ok
    assert call_count == 1, f"Expected 1 build_v4_event_index call per single-query request, got {call_count}"

    # Multi-query (2 queries) -> still exactly 1 build!
    call_count = 0
    res_mq = pipe.run_multi_query(
        queries=["口腔复查怎么安排的？", "今天有什么提醒？"],
        raw_records=records,
        now=now_dt,
        cutoff_turn=5,
        external_rank_scores_list=[{"t1": 0.9, "t2": 0.4}, {"t1": 0.8, "t2": 0.5}],
    )
    assert res_mq.commit_ok
    assert call_count == 1, f"Expected 1 build_v4_event_index call per multi-query request, got {call_count}"


def test_merged_session_centroids_and_nonoverlap_dual_asst_window():
    # 1. Non-overlapping dual assistant windows
    short_a = "A" * 500
    h0, t0 = _split_nonoverlap_asst_windows(short_a, 900, 600)
    assert h0 == short_a and t0 == ""

    mid_a = ("H" * 900) + ("M" * 400)  # len = 1300 < 1500 -> full coverage, ZERO overlap!
    h1, t1 = _split_nonoverlap_asst_windows(mid_a, 900, 600)
    assert len(h1) == 900 and len(t1) == 400
    assert h1 + t1 == mid_a

    long_a = ("H" * 900) + ("X" * 500) + ("T" * 590) + "9876543210"  # len = 2000 >= 1500 -> front 900 + back 600 disjoint!
    h2, t2 = _split_nonoverlap_asst_windows(long_a, 900, 600)
    assert len(h2) == 900 and len(t2) == 600
    assert "X" not in h2 and "X" not in t2
    assert t2.endswith("9876543210")

    _, _, n_h, n_t, head_tf, tail_tf, tail_nums = _asst_dual_window_stats_cached(
        "HeadAlpha " * 120 + "MiddleSkip " * 120 + "TailBeta 2026 4200", 900, 600, True
    )
    assert n_h > 0 and n_t > 0
    assert "headalpha" in head_tf and "tailbeta" not in head_tf
    assert "tailbeta" in tail_tf and "headalpha" not in tail_tf
    assert "2026" in tail_nums and "4200" in tail_nums

    # FieldedBM25FClean with nonoverlap_dual_asst=True exposes head/tail TFs and nums without breaking TrustedTokCache
    turns, vecs, q_vec, now_str = _make_synthetic_corpus(16, dim=32, n_sessions=4)
    turns[0]["assistant"] = "HeadMarker " * 100 + "MidIgnored " * 120 + "TailMarker 778899"
    bm = FieldedBM25FClean(turns, nonoverlap_dual_asst=True)
    assert "headmarker" in bm.asst_head_tfs[0]
    assert "tailmarker" in bm.asst_tail_tfs[0]
    assert "778899" in bm.asst_tail_nums[0]
    assert bm.score_all("TailMarker 778899")[0] > 0.0

    # TrustedTokCache remains strict 6-tuple contract
    u_idx = UnifiedRecallIndex(turns, vecs)
    res = u_idx.retrieve("HeadMarker", q_vec, now_str)
    assert is_trusted_tok_cache(res.visible_tok_cache)
    sample_row = res.visible_tok_cache[1]
    assert isinstance(sample_row, tuple) and len(sample_row) == 6

    # 2. Merged session centroids: SessionBroadTrackClean reuses SessionAuxData without recomputing
    aux = SnapshotEpisodeAux(turns, [t["session"] for t in turns], [t["id"] for t in turns], vecs)
    sc_aux = aux.get_session_aux()
    sb = SessionBroadTrackClean(turns, vecs, [t["session"] for t in turns], session_aux=sc_aux)
    sv = sb.sess_vecs
    assert sb._reused_shared_centroids is True
    assert sv.shape == (4, 32)
    # Check centroid numerical parity
    for s_id, s_name in enumerate(sb.sessions):
        np.testing.assert_allclose(sv[s_id], sc_aux.centroids[sc_aux.sess_to_sid[s_name]], atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Deliverable 2: Unified 5-Track Orthogonal Index v2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_pool", [120, 180, 240])
@pytest.mark.parametrize("has_explicit_time", [False, True])
@pytest.mark.parametrize("has_ordering", [False, True])
def test_unified_quota_exact_closure_and_core2_floor(
    target_pool: int, has_explicit_time: bool, has_ordering: bool
):
    q = compute_unified_quotas(
        target_pool,
        target_pool,
        has_explicit_q_time=has_explicit_time,
        has_ordering_cue=has_ordering,
        has_broad_eligible=True,
    )
    assert q["core_base_cap"] + q["t3"] + q["t4a"] + q["t5"] == target_pool
    assert q["core_base_cap"] >= math.ceil(0.55 * target_pool)
    assert q["recency_tail"] + q["ctx_episode"] + q["episode_spine"] + q["session_broad"] <= q["t5"]
    if not has_explicit_time and not has_ordering:
        assert q["t4a"] == 0
    if not has_explicit_time and has_ordering:
        assert q["t4a"] <= 10


def test_unified_quota_ablations_and_equal_seat_core2():
    # Equal-Seat Core-2 ablation (drop T3, T4, T5 -> 100% seats returned to Core-2)
    turns, vecs, q_vec, now_str = _make_synthetic_corpus(260, dim=32, n_sessions=12)
    u_idx = UnifiedRecallIndex(turns, vecs)

    cfg_core2 = UnifiedRecallConfig.for_pool(240, drop_tracks=frozenset({"T3", "T4", "T5"}))
    res_core2 = u_idx.retrieve("AtlasCluster latency 2026-04-15", q_vec, now_str, cfg=cfg_core2)
    assert res_core2.pool_size == 240
    assert sum(res_core2.track_counts.values()) == 240
    assert res_core2.track_counts["base_core"] + res_core2.track_counts["base_backfill"] == 240
    assert res_core2.track_counts["entity_event_2hop"] == 0
    assert res_core2.track_counts["temporal_due"] == 0
    assert res_core2.track_counts["recency_tail"] == 0
    assert res_core2.track_counts["episode_spine"] == 0

    # Explicit-time ablation levels 36 / 64 / 101 and T5 ablation levels 22 / 32 / 50
    for temp_q in (36, 64, 101):
        q_exp = compute_unified_quotas(
            240, 240, has_explicit_q_time=True, has_ordering_cue=False, has_broad_eligible=False,
            explicit_temp_quota_240=temp_q,
        )
        assert q_exp["t4a"] == temp_q
        assert q_exp["core_base_cap"] + q_exp["t3"] + q_exp["t4a"] + q_exp["t5"] == 240

    for t5_q in (22, 32, 50):
        q_noexp = compute_unified_quotas(
            240, 240, has_explicit_q_time=False, has_ordering_cue=False, has_broad_eligible=False,
            t5_quota_240=t5_q,
        )
        assert q_noexp["t5"] == t5_q
        assert q_noexp["core_base_cap"] + q_noexp["t3"] + q_noexp["t4a"] + q_noexp["t5"] == 240

    # Runtime exact closure: unused aux seats returned 100% to Core-2
    res_full = u_idx.retrieve("AtlasCluster latency", q_vec, now_str, cfg=UnifiedRecallConfig.for_pool(240))
    assert res_full.pool_size == 240
    assert sum(res_full.track_counts.values()) == 240
    # Same-family consensus strictly bounded in [0, 5]
    for c in res_full.candidates:
        assert 0.0 <= c.features["channel_consensus"] <= 5.0


def test_t1_sem_rsa_scale_invariance_note_exclusion_and_latency():
    dim = 1024
    n = 260
    turns, vecs, q_vec, now_str = _make_synthetic_corpus(n, dim=dim, n_sessions=12)

    # Inject 5 unsigned notes with very high dense cosine to q_vec: must be EXCLUDED from sem_rsa competition!
    for k in range(5):
        turns[k]["_note_body"] = True
        turns[k]["path"] = f"digest/direct/2026-04-01/n{k}.md"
        vecs[k] = q_vec

    # Construct a generic hub (aligned with centroid of 30 peers) vs specific match (aligned with q_vec)
    hub_dir = _unit_vec(5555, dim)
    spec_dir = _unit_vec(6666, dim)
    # Orthogonalize spec_dir against hub_dir
    spec_dir = spec_dir - np.dot(spec_dir, hub_dir) * hub_dir
    spec_dir /= np.linalg.norm(spec_dir)
    q_custom = 0.72 * spec_dir + 0.69397 * hub_dir
    q_custom /= np.linalg.norm(q_custom)

    # 30 peer turns cluster around hub_dir
    for i in range(10, 40):
        v = 0.90 * hub_dir + 0.10 * _unit_vec(8000 + i, dim)
        vecs[i] = v / np.linalg.norm(v)
    # Turn 6 is a generic hub with same cosine to q as Turn 7 (specific)
    vecs[6] = hub_dir.copy()
    vecs[7] = (0.69397 * spec_dir + 0.72 * _unit_vec(9999, dim))
    vecs[7] = vecs[7] / np.linalg.norm(vecs[7])
    # Ensure exact similar raw dense cosine for hub (idx 6) vs specific (idx 7)
    vecs[7] = (0.72 * q_custom + 0.69397 * _unit_vec(9123, dim))
    vecs[7] = vecs[7] / np.linalg.norm(vecs[7])
    vecs[6] = (0.72 * q_custom + 0.69397 * hub_dir)
    vecs[6] = vecs[6] / np.linalg.norm(vecs[6])

    u_idx = UnifiedRecallIndex(turns, vecs)

    # Verify scale invariance across @120 / @180 / @240 for candidates in RSA Top-80
    res_120 = u_idx.retrieve("AtlasCluster", q_custom, now_str, cfg=UnifiedRecallConfig.for_pool(120, rsa_top_k=80))
    res_180 = u_idx.retrieve("AtlasCluster", q_custom, now_str, cfg=UnifiedRecallConfig.for_pool(180, rsa_top_k=80))
    res_240 = u_idx.retrieve("AtlasCluster", q_custom, now_str, cfg=UnifiedRecallConfig.for_pool(240, rsa_top_k=80))

    map_120 = {c.turn_id: c.features for c in res_120.candidates}
    map_180 = {c.turn_id: c.features for c in res_180.candidates}
    map_240 = {c.turn_id: c.features for c in res_240.candidates}

    # Unsigned notes (tid 1..5) must NEVER be in_rsa_top80
    for note_tid in range(1, 6):
        if note_tid in map_240:
            assert map_240[note_tid]["in_rsa_top80"] == 0.0
            assert map_240[note_tid]["sem_rsa_score"] == 0.0

    # Any dialogue turn in RSA Top-80 has IDENTICAL sem_rsa_score / z / lift across @120, @180, @240!
    rsa_tids_120 = [tid for tid, f in map_120.items() if f["in_rsa_top80"] == 1.0]
    assert len(rsa_tids_120) == 80
    for tid in rsa_tids_120:
        assert abs(map_120[tid]["sem_rsa_score"] - map_180[tid]["sem_rsa_score"]) < 1e-12
        assert abs(map_120[tid]["sem_rsa_score"] - map_240[tid]["sem_rsa_score"]) < 1e-12
        assert abs(map_120[tid]["sem_rsa_lift"] - map_240[tid]["sem_rsa_lift"]) < 1e-12

    # Specific turn (tid=8, idx=7) gets higher RSA lift than generic hub (tid=7, idx=6)
    assert map_240[8]["sem_rsa_lift"] > map_240[7]["sem_rsa_lift"]

    # Latency check on 80 pure dialogue x 1024-d: must be < 8 ms/q (median of 5 warm runs)
    unit_v32 = vecs.astype(np.float32)
    is_note = [bool(t.get("_note_body")) for t in turns]
    is_daily = [False] * n
    order = list(range(n))
    # Warmup once
    compute_sem_rsa(q_custom, unit_v32, order, is_note, is_daily, top_k=80, tau=0.08, iters=2)
    lat_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        compute_sem_rsa(q_custom, unit_v32, order, is_note, is_daily, top_k=80, tau=0.08, iters=2)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    assert sorted(lat_ms)[2] < 8.0, f"sem_rsa too slow: {lat_ms}"


def test_t3_dual_df_small_corpus_out_edge_cap_and_v4_virtual_edges():
    # 1. Small corpus (N=12) MUST keep graph connectivity via max(6, ...) floor
    small_turns = []
    for i in range(1, 13):
        sess = f"s{(i - 1) % 4 + 1}"
        # Share proper entity "ProjectNimbus" across 4 turns in different sessions (df=4 <= floor 6)
        # Share colloquial Chinese verb "觉得" across all 12 turns -> must be filtered!
        body = "我觉得 ProjectNimbus 需要推进" if i <= 4 else "我觉得今天天气普通"
        small_turns.append(_make_turn(i, session=sess, user=body, ts=f"2026-04-{i:02d}T10:00:00Z"))
    g_small = UnifiedEntityEventGraph2Hop(
        small_turns, [t["session"] for t in small_turns], [False] * 12, [False] * 12
    )
    assert g_small.max_df_plain == 6
    assert g_small.max_df_strong == 6
    assert "projectnimbus" in g_small.e2p
    assert "觉得" not in g_small.e2p

    # 2. Out-edge Top-24 truncation + df^-0.85 damping (strong anchor df=40 survives, out-edges capped at 24)
    big_turns = []
    for i in range(1, 201):
        sess = f"s{(i - 1) % 10 + 1}"
        txt = "CoreSystemX99 checkpoint passed" if i <= 40 else f"Unrelated filler item {i}"
        big_turns.append(_make_turn(i, session=sess, user=txt, ts="2026-04-01T10:00:00Z"))
    g_big = UnifiedEntityEventGraph2Hop(
        big_turns, [t["session"] for t in big_turns], [False] * 200, [False] * 200, out_edge_cap=24, degree_gamma=0.85
    )
    assert "coresystemx99" in g_big.e2p
    assert len(g_big.e2p["coresystemx99"]) == 24
    assert abs(g_big.e_deg_penalty["coresystemx99"] - (40 ** -0.85)) < 1e-12

    # 3. V4 virtual edges: L0 causality, publish_seq/max(ot) <= cutoff_turn, unique (sess, orig_turn), ZERO note nodes!
    v4_turns = [
        _make_turn(1, session="s1", orig_turn=1, ts="2026-04-01T10:00:00Z", user="最初预约在周二体检。"),
        _make_turn(2, session="s1", orig_turn=2, ts="2026-04-02T10:00:00Z", user="后来改到了周五上午体检。"),
        _make_turn(3, session="s1", orig_turn=3, ts="2026-04-03T10:00:00Z", user="未来轮次：取消体检。"),
        # Ambiguous duplicate (session="s2", orig_turn=10) -> MUST NOT be linked!
        _make_turn(4, session="s2", orig_turn=10, ts="2026-04-01T11:00:00Z", user="重复编号轮次A"),
        _make_turn(5, session="s2", orig_turn=10, ts="2026-04-01T12:00:00Z", user="重复编号轮次B"),
        # Valid v4 note linking ot=[1, 2], publish_seq=2 (<= cutoff_turn=2)
        _make_turn(
            6,
            session="s1",
            orig_turn=2,
            ts="2026-04-02T10:00:00Z",
            user="",
            assistant="",
            path="digest/direct/2026-04-02/n_valid.md",
            _note_body=True,
            ev="medical_exam",
            ot=[1, 2],
            publish_seq=2,
        ),
        # Future-publish_seq v4 note (publish_seq=3 > cutoff_turn=2) -> MUST NOT leak!
        _make_turn(
            7,
            session="s1",
            orig_turn=3,
            ts="2026-04-02T10:00:00Z",
            user="",
            assistant="",
            path="digest/direct/2026-04-02/n_future_pub.md",
            _note_body=True,
            ev="future_secret_ev",
            ot=[1, 2],
            publish_seq=3,
        ),
        # Future-ot v4 note (max(ot)=3 > cutoff_turn=2) -> MUST NOT leak!
        _make_turn(
            8,
            session="s1",
            orig_turn=2,
            ts="2026-04-02T10:00:00Z",
            user="",
            assistant="",
            path="digest/direct/2026-04-02/n_future_ot.md",
            _note_body=True,
            ev="future_ot_ev",
            ot=[1, 3],
            publish_seq=2,
        ),
        # Note targeting ambiguous (s2, 10) -> must not resolve
        _make_turn(
            9,
            session="s2",
            orig_turn=10,
            ts="2026-04-02T10:00:00Z",
            user="",
            assistant="",
            path="digest/direct/2026-04-02/n_ambig.md",
            _note_body=True,
            ev="ambig_ev",
            ot=[10],
            publish_seq=2,
        ),
    ]
    note_flags = [bool(t.get("_note_body")) for t in v4_turns]
    g_v4 = UnifiedEntityEventGraph2Hop(
        v4_turns,
        [t["session"] for t in v4_turns],
        note_flags,
        [False] * len(v4_turns),
        cutoff_turn=2,
    )
    assert "__v4_ev__:medical_exam" in g_v4.e2p
    assert "__v4_ev__:future_secret_ev" not in g_v4.e2p
    assert "__v4_ev__:future_ot_ev" not in g_v4.e2p
    assert "__v4_ev__:ambig_ev" not in g_v4.e2p
    # Strictly ZERO unsigned note nodes in graph!
    for e_key, edges in g_v4.e2p.items():
        for local_i, _w in edges:
            assert not note_flags[local_i], f"Unsigned note index {local_i} leaked into graph edge {e_key}"
    # Linked turns for medical_exam are strictly dialogue turns 0 (tid=1) and 1 (tid=2)
    assert {idx for idx, _ in g_v4.e2p["__v4_ev__:medical_exam"]} == {0, 1}

    # Snapshot signature invalidates when v4 field or cutoff_turn changes
    u_idx = UnifiedRecallIndex(v4_turns, None)
    r_cut2 = u_idx.retrieve("体检", None, "2026-04-05T00:00:00Z", cutoff_turn=2)
    r_cut3 = u_idx.retrieve("体检", None, "2026-04-05T00:00:00Z", cutoff_turn=3)
    assert len(r_cut2.elig_global_indices) < len(r_cut3.elig_global_indices)
    # Mutate v4 ev field in place -> Layer 2 cache MUST miss and rebuild!
    stats_before = u_idx.get_cache_stats()
    v4_turns[5]["ev"] = "medical_exam_renamed"
    u_idx.retrieve("体检", None, "2026-04-05T00:00:00Z", cutoff_turn=2)
    assert u_idx.get_cache_stats()["layer2_misses"] == stats_before["layer2_misses"] + 1


def test_t4b_bypass_reserved_slot_disables_global_score_overwrites(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(ENV_UNIFIED_INDEX, "1")
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "1")

    today_iso = "2026-05-06"
    now_dt = datetime.fromisoformat("2026-05-06T09:30:00+08:00")

    # 1. Direct unit check on due_time_index.apply_due_time_boost(bypass_score_overwrite=True)
    dti = DueTimeIndex()
    dti.ingest_records(
        [
            {
                "id": "t_due_native",
                "path": "sessions/s1.jsonl",
                "session_id": "s1",
                "timestamp": "2026-05-01T10:00:00+08:00",
                "turn": 1,
                "start_line": 1,
                "user": "2026年5月6日记得提醒我交物业费。",
                "assistant": "好的。",
                "text": "2026年5月6日记得提醒我交物业费。",
            }
        ]
    )
    base_scores = {"t_top": 10.0, "t_due_native": 1.0}
    ranked_bypass, clues_bypass = apply_due_time_boost(
        dti, "早上好，聊点别的", now_dt, base_scores, bypass_score_overwrite=True
    )
    assert "t_due_native" in clues_bypass
    assert ranked_bypass["t_due_native"] == 1.0  # NO +0.50 overwrite!

    # 2. Direct unit check on v4_index.apply_v4_due_incremental(bypass_score_overwrite=True)
    records = [
        {
            "id": "t_top",
            "turn": 1,
            "path": "sessions/s1.jsonl",
            "session_id": "s1",
            "start_line": 1,
            "end_line": 1,
            "timestamp": "2026-05-01T08:00:00+08:00",
            "known_at": "2026-05-01T08:00:00+08:00",
            "user": "平时每天早上都会喝一杯无糖美式。",
            "assistant": "好的。",
            "text": "平时每天早上都会喝一杯无糖美式。",
        },
        {
            "id": "t_due_v4",
            "turn": 2,
            "path": "sessions/s1.jsonl",
            "session_id": "s1",
            "start_line": 2,
            "end_line": 2,
            "timestamp": "2026-05-01T09:00:00+08:00",
            "known_at": "2026-05-01T09:00:00+08:00",
            "user": "2026年5月6日记得提醒我去拿体检报告。",
            "assistant": "记下了。",
            "text": "2026年5月6日记得提醒我去拿体检报告。",
        },
        {
            "id": "n_due_v4",
            "turn": 2,
            "path": "digest/direct/2026-05-01/n_due_v4.md",
            "session_id": "s1",
            "start_line": 1,
            "end_line": 1,
            "timestamp": "2026-05-01T09:00:00+08:00",
            "known_at": "2026-05-01T09:00:00+08:00",
            "user": "",
            "assistant": "",
            "text": "体检报告：2026-05-06领取。",
            "ev": "health_report",
            "fc": "due",
            "ot": [2],
            "due": {"d": today_iso, "s": "active"},
            "publish_seq": 2,
            "extra": {
                "_note_body": True,
                "ev": "health_report",
                "fc": "due",
                "ot": [2],
                "due": {"d": today_iso, "s": "active"},
                "publish_seq": 2,
                "status": "active",
            },
        },
    ]

    # End-to-end pipeline test: external_rank_scores stays UNMODIFIED, primary top-1 stays t_top,
    # yet t_due_v4 is still delivered via L0->L2->L3 bypass reserved slot + date clue!
    ext = {"t_top": 10.0}
    due_req = DueRequest(DueSnapshotCache(), now_dt, "daily")
    res = StenoV3Pipeline(
        profile=PipelineProfile(max_primary=1, dynamic_primary_k=False, total_budget=3000),
        due_request=due_req,
    ).run(
        query="早上好，今天状态如何？",
        raw_records=records,
        now=now_dt,
        cutoff_turn=5,
        external_rank_scores=ext,
    )
    assert res.commit_ok
    assert res.trace.l2_primary_ids[0] == "t_top"  # Primary ranking NOT hijacked by +0.50/+0.30!
    assert "t_due_v4" in due_req.reserved_clues
    assert "体检报告" in res.text
    assert len(res.plan.p2_date_clues) >= 1


def test_t5_high_entropy_broad_and_same_family_consensus_cap():
    turns, vecs, q_vec, now_str = _make_synthetic_corpus(150, dim=32, n_sessions=15)
    u_idx = UnifiedRecallIndex(turns, vecs)

    # Explicit summary query triggers session_broad <= 6
    res_broad = u_idx.retrieve(
        "Please summarize our conversations over time",
        q_vec,
        now_str,
        cfg=UnifiedRecallConfig.for_pool(180),
    )
    assert res_broad.track_counts["session_broad"] <= 6
    assert res_broad.session_broad_triggered is True
    for c in res_broad.candidates:
        assert c.features["channel_consensus"] <= 5.0

    # Non-summary focused query with low entropy does NOT trigger session_broad
    focused_vec = vecs[0].copy()
    for i in range(1, 150):
        if turns[i]["session"] == turns[0]["session"]:
            vecs[i] = focused_vec
        else:
            vecs[i] = -focused_vec * 0.1 + _unit_vec(5000 + i, 32)
            vecs[i] /= np.linalg.norm(vecs[i])
    u_idx2 = UnifiedRecallIndex(turns, vecs)
    res_narrow = u_idx2.retrieve("AtlasCluster", focused_vec, now_str, cfg=UnifiedRecallConfig.for_pool(120))
    assert res_narrow.track_counts["session_broad"] == 0
    assert res_narrow.session_broad_triggered is False


def test_three_layer_cache_parity_under_1e12():
    turns, vecs, q_vec, now_str = _make_synthetic_corpus(50, dim=32, n_sessions=6)
    # Give tail turns 18..21 disjoint unique tokens so prefix 0..17 -> 0..21 keeps max_df=(6,6) and crosses no DF threshold
    for idx in range(18, 22):
        turns[idx]["user"] = f"UniqueAppendTopic{idx} solo{idx} probe{idx}"
        turns[idx]["assistant"] = f"Ack{idx} ok{idx}."
    u_idx = UnifiedRecallIndex(turns, vecs)

    # Step 1: initial prefix (0..17, N=18 -> max_df_plain=6, max_df_strong=6)
    elig_prefix = list(range(18))
    u_idx.retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_prefix)
    assert u_idx.get_cache_stats()["layer3_full_rebuilds"] == 1

    # Step 2: monotonic prefix append within stable DF thresholds (0..21, N=22) -> Layer 3 incremental reuse
    elig_append = list(range(22))
    r_inc = u_idx.retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_append)
    assert u_idx.get_cache_stats()["layer3_incremental_reuses"] >= 1

    # From-scratch reference on exact same visible turns -> strictly < 1e-12 parity
    fresh_idx = UnifiedRecallIndex(turns, vecs)
    r_fresh = fresh_idx.retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_append)
    assert r_inc.turn_ids == r_fresh.turn_ids
    for c_inc, c_fr in zip(r_inc.candidates, r_fresh.candidates, strict=True):
        assert c_inc.sources == c_fr.sources
        assert c_inc.entry_source == c_fr.entry_source
        for fk, fv in c_inc.features.items():
            assert abs(fv - c_fr.features[fk]) < 1e-12, f"Parity mismatch on {fk}: {fv} vs {c_fr.features[fk]}"

    # Step 2b: prefix append crossing DF threshold (0..40, N=41 -> max_df_strong shifts 6 -> 10) -> auto full rebuild
    rebuilds_before = u_idx.get_cache_stats()["layer3_full_rebuilds"]
    elig_wide = list(range(41))
    r_df_cross = u_idx.retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_wide)
    assert u_idx.get_cache_stats()["layer3_full_rebuilds"] == rebuilds_before + 1
    r_df_fresh = UnifiedRecallIndex(turns, vecs).retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_wide)
    assert r_df_cross.turn_ids == r_df_fresh.turn_ids
    for c1, c2 in zip(r_df_cross.candidates, r_df_fresh.candidates, strict=True):
        for fk in c1.features:
            assert abs(c1.features[fk] - c2.features[fk]) < 1e-12

    # Step 3: Revocation (remove index 5 from elig_wide) -> auto full rebuild & <1e-12 parity
    rebuilds_before = u_idx.get_cache_stats()["layer3_full_rebuilds"]
    elig_revoked = [i for i in elig_wide if i != 5]
    r_rev = u_idx.retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_revoked)
    assert u_idx.get_cache_stats()["layer3_full_rebuilds"] == rebuilds_before + 1
    r_rev_fresh = UnifiedRecallIndex(turns, vecs).retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_revoked)
    assert r_rev.turn_ids == r_rev_fresh.turn_ids
    for c1, c2 in zip(r_rev.candidates, r_rev_fresh.candidates, strict=True):
        for fk in c1.features:
            assert abs(c1.features[fk] - c2.features[fk]) < 1e-12

    # Step 4: Edit/reschedule in place -> auto full rebuild & <1e-12 parity
    rebuilds_before = u_idx.get_cache_stats()["layer3_full_rebuilds"]
    turns[10]["user"] = "Rescheduled AtlasCluster BetaKey to 2026-04-28"
    r_edit = u_idx.retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_wide)
    assert u_idx.get_cache_stats()["layer3_full_rebuilds"] == rebuilds_before + 1
    r_edit_fresh = UnifiedRecallIndex(turns, vecs).retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_wide)
    assert r_edit.turn_ids == r_edit_fresh.turn_ids
    for c1, c2 in zip(r_edit.candidates, r_edit_fresh.candidates, strict=True):
        for fk in c1.features:
            assert abs(c1.features[fk] - c2.features[fk]) < 1e-12

    # Step 5: Out-of-order timestamp append -> auto full rebuild & <1e-12 parity
    rebuilds_before = u_idx.get_cache_stats()["layer3_full_rebuilds"]
    turns[42]["spoken_at"] = "2026-04-01T00:00:00Z"
    turns[42]["time"] = "2026-04-01T00:00:00Z"
    elig_ooo = elig_wide + [42]
    r_ooo = u_idx.retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_ooo)
    assert u_idx.get_cache_stats()["layer3_full_rebuilds"] == rebuilds_before + 1
    r_ooo_fresh = UnifiedRecallIndex(turns, vecs).retrieve("AtlasCluster latency", q_vec, now_str, elig_indices=elig_ooo)
    assert r_ooo.turn_ids == r_ooo_fresh.turn_ids


# ---------------------------------------------------------------------------
# 4. Deliverable 3: Single-Pool `prior.pt` Adapter (NumPy + PyTorch)
# ---------------------------------------------------------------------------


def test_ref_stat_k_120_numpy_feature_invariance_and_no_silent_r4_fallback(monkeypatch: pytest.MonkeyPatch):
    """Verify ref_stat_k=120 invariance in pure NumPy (always runs even without torch) + fail-closed R4 check."""
    from reme.twinwake.nextgen_v12 import _reranker_features as rf
    from reme.twinwake.nextgen_v12 import v12_bridge
    from reme.twinwake.steno_v3.r5_d2.features import Pool, context_features, matching_features, term_features

    ev_map, q_vec, now = _make_evidence_map(n=160, dim=1024)
    snap, eff_q, now_str = v12_bridge._build_unified_v12_snapshot(ev_map, now=now, q_vec=q_vec)
    mp_160 = snap.mp_index.retrieve(
        "Atlas budget plan Q2", eff_q, now_str, cfg=UnifiedRecallConfig.for_pool(160)
    )
    mp_120 = replace(
        mp_160,
        candidates=mp_160.candidates[:120],
        turn_ids=mp_160.turn_ids[:120],
        pool_size=120,
    )

    rows_120 = rf.build_reranker_candidates(mp_120, None, mp_120.elig_global_indices)
    rows_160 = rf.build_reranker_candidates(mp_160, None, mp_160.elig_global_indices)
    keys_120 = [snap.tid_to_cid[int(c["tid"])] for c in rows_120]
    keys_160 = [snap.tid_to_cid[int(c["tid"])] for c in rows_160]
    vecs = np.asarray(snap.mp_index.turn_vecs)

    j120, _ = rf.extract_joint_pool_features(
        "Atlas budget plan Q2", rows_120, mp_120.visible_idfs, len(mp_120.elig_global_indices),
        feature_names=rf.FEATURE_NAMES_V3_FULL, ref_stat_k=120,
    )
    j160, _ = rf.extract_joint_pool_features(
        "Atlas budget plan Q2", rows_160, mp_160.visible_idfs, len(mp_160.elig_global_indices),
        feature_names=rf.FEATURE_NAMES_V3_FULL, ref_stat_k=120,
    )

    # Matching, context, and term features on top-120 prefix are strictly invariant under ref_stat_k=120
    m120 = matching_features("Atlas budget plan Q2", rows_120, keys=keys_120, ref_stat_k=120)
    m160 = matching_features("Atlas budget plan Q2", rows_160, keys=keys_160, ref_stat_k=120)
    np.testing.assert_allclose(m120, m160[:120], atol=1e-6)

    c120 = context_features("Atlas budget plan Q2", rows_120, vecs, keys=keys_120, ref_stat_k=120)
    c160 = context_features("Atlas budget plan Q2", rows_160, vecs, keys=keys_160, ref_stat_k=120)
    np.testing.assert_allclose(c120, c160[:120], atol=1e-5)

    p120 = Pool(rows_120, keys_120, vecs, j120)
    p160 = Pool(rows_160, keys_160, vecs, j160)
    t120 = term_features(p120, "Atlas budget plan Q2", ref_stat_k=120)
    t160 = term_features(p160, "Atlas budget plan Q2", ref_stat_k=120)
    np.testing.assert_allclose(t120, t160[:120], atol=1e-6)

    # Feature schema hash determinism & arm differentiation
    h_rc2 = SinglePoolPriorScorer.feature_schema_hash(ref_stat_k=120, pool_mode="rc2")
    h_u5 = SinglePoolPriorScorer.feature_schema_hash(ref_stat_k=120, pool_mode="unified5")
    assert len(h_rc2) == 64 and len(h_u5) == 64 and h_rc2 != h_u5

    # Zero silent fallback to R4: when STENO_354_SINGLE_POOL_PRIOR=1 and prior/torch unavailable or q_vec invalid,
    # MUST raise explicitly rather than silently falling back to R4 GBDT!
    monkeypatch.setenv(ENV_SINGLE_POOL_PRIOR, "1")
    monkeypatch.setenv(ENV_UNIFIED_INDEX, "1")
    with pytest.raises((RuntimeError, ValueError)):
        score_evidence_with_r4(
            evidence_map=ev_map,
            query="Atlas budget plan Q2",
            q_vec=None,
            now=now,
            top_k=12,
        )


@pytest.mark.skipif(not is_prior_available(), reason="torch or bundled prior.pt unavailable")
def test_single_pool_prior_arm_b_and_arm_c_and_trace(monkeypatch: pytest.MonkeyPatch):
    ev_map, q_vec, now = _make_evidence_map(n=24, dim=1024)
    scorer = SinglePoolPriorScorer(ref_stat_k=120)

    # Arm B: Single RC2 pool
    trace_b: dict = {}
    scores_b = scorer.score_evidence_map(
        evidence_map=ev_map,
        query="Atlas budget plan Q2",
        q_vec=q_vec,
        now=now,
        pool_mode="rc2",
        top_k=12,
        trace=trace_b,
    )
    assert len(scores_b) == 24
    assert trace_b["requested_model"] == "single-pool-prior-rc2"
    assert trace_b["executed_model"].startswith("single-pool-prior-rc2-")
    assert trace_b["fallback_reason"] is None
    assert len(trace_b["feature_schema_hash"]) == 64
    assert len(trace_b["pool_hash"]) == 64
    assert trace_b["ref_stat_k"] == 120

    # Arm C: Unified 5-Track single pool
    trace_c: dict = {}
    scores_c = scorer.score_evidence_map(
        evidence_map=ev_map,
        query="Atlas budget plan Q2",
        q_vec=q_vec,
        now=now,
        pool_mode="unified5",
        top_k=12,
        trace=trace_c,
    )
    assert len(scores_c) == 24
    assert trace_c["requested_model"] == "single-pool-prior-unified5"
    assert trace_c["executed_model"].startswith("single-pool-prior-unified5-")
    assert trace_c["fallback_reason"] is None
    assert len(trace_c["feature_schema_hash"]) == 64
    assert len(trace_c["pool_hash"]) == 64
    assert trace_c["feature_schema_hash"] != trace_b["feature_schema_hash"]

    # Via score_evidence_with_r4 env integration (Arm C with explicit ref_stat_k=120 matching trace_c)
    monkeypatch.setenv(ENV_SINGLE_POOL_PRIOR, "1")
    monkeypatch.setenv(ENV_UNIFIED_INDEX, "1")
    monkeypatch.setenv(ENV_SINGLE_POOL_REF_K, "120")
    scores_env, meta_env = score_evidence_with_r4(
        evidence_map=ev_map,
        query="Atlas budget plan Q2",
        q_vec=q_vec,
        now=now,
        top_k=12,
    )
    assert scores_env == scores_c
    assert meta_env["single_pool_prior_active"] is True
    assert meta_env["requested_model"] == "single-pool-prior-unified5"
    assert meta_env["executed_model"] == trace_c["executed_model"]
    assert meta_env["fallback_reason"] is None
    assert meta_env["feature_schema_hash"] == trace_c["feature_schema_hash"]
    assert meta_env["pool_hash"] == trace_c["pool_hash"]


@pytest.mark.skipif(not is_prior_available(), reason="torch or bundled prior.pt unavailable")
def test_single_pool_prior_ref_stat_k_120_eliminates_240_shift():
    # Construct 160-item corpus; compare exact @120 pool vs @160 pool with identical top-120 prefix!
    ev_map, q_vec, now = _make_evidence_map(n=160, dim=1024)
    scorer = SinglePoolPriorScorer(ref_stat_k=120)

    snap, mp_160 = scorer._build_single_pool(
        ev_map,
        "Atlas budget plan Q2",
        q_vec,
        now,
        pool_mode="unified5",
        unified_cfg=UnifiedRecallConfig.for_pool(160),
    )
    # Build exact 120-candidate prefix pool sharing identical candidate order for [:120]
    mp_120 = replace(
        mp_160,
        candidates=mp_160.candidates[:120],
        turn_ids=mp_160.turn_ids[:120],
        pool_size=120,
    )

    trace_120: dict = {}
    trace_160: dict = {}
    scorer.score_evidence_map(
        evidence_map=ev_map,
        query="Atlas budget plan Q2",
        q_vec=q_vec,
        now=now,
        pool=(snap, mp_120),
        pool_mode="unified5",
        ref_stat_k=120,
        trace=trace_120,
    )
    scorer.score_evidence_map(
        evidence_map=ev_map,
        query="Atlas budget plan Q2",
        q_vec=q_vec,
        now=now,
        pool=(snap, mp_160),
        pool_mode="unified5",
        ref_stat_k=120,
        trace=trace_160,
    )

    raw_120 = np.asarray(trace_120["raw"], dtype=np.float64)
    raw_160_head = np.asarray(trace_160["raw"][:120], dtype=np.float64)
    max_diff = float(np.max(np.abs(raw_120 - raw_160_head)))
    assert max_diff < 1e-4, f"ref_stat_k=120 failed to eliminate pool-widening shift: max_diff={max_diff}"


@pytest.mark.skipif(not is_prior_available(), reason="torch or bundled prior.pt unavailable")
def test_single_pool_prior_never_silently_falls_back_to_r4(monkeypatch: pytest.MonkeyPatch):
    ev_map, _q_vec, now = _make_evidence_map(n=12, dim=1024)
    monkeypatch.setenv(ENV_SINGLE_POOL_PRIOR, "1")
    monkeypatch.setenv(ENV_UNIFIED_INDEX, "1")

    # Missing q_vec -> MUST fail closed (raise ValueError), NEVER silently return R4 GBDT scores!
    with pytest.raises(ValueError):
        score_evidence_with_r4(
            evidence_map=ev_map,
            query="Atlas budget plan Q2",
            q_vec=None,
            now=now,
            top_k=12,
        )

    # Direct scorer call with invalid q_vec populates fail-closed trace before raising
    scorer = SinglePoolPriorScorer(ref_stat_k=120)
    bad_trace: dict = {}
    with pytest.raises(ValueError):
        scorer.score_evidence_map(
            evidence_map=ev_map,
            query="Atlas budget plan Q2",
            q_vec=np.zeros(16, dtype=np.float32),
            now=now,
            pool_mode="unified5",
            trace=bad_trace,
        )
    assert bad_trace["requested_model"] == "single-pool-prior-unified5"
    assert bad_trace["executed_model"] is None
    assert bad_trace["fallback_reason"] is not None
    assert bad_trace["fallback_reason"].startswith("fail_closed:")


# ---------------------------------------------------------------------------
# 5. Four-Party Review Patches: L0 Cross-Session No-Guess, Snapshot Key,
#    T4B Mute/Supersedes/Commutative Arbiter, T3 ev<=12 & Bilingual Filter,
#    Runtime Quota Conservation & Arm B0 vs B1
# ---------------------------------------------------------------------------


def test_patch1_v4_no_cross_session_ot_guess_and_v12_snapshot_key():
    from reme.twinwake.nextgen_v12.v12_bridge import _compute_evidence_snapshot_key
    from reme.twinwake.steno_v3.l0_auth import build_authorized_view

    now_dt = datetime.fromisoformat("2026-05-06T09:30:00+08:00")
    records = [
        {
            "id": "t_s1_1",
            "turn": 1,
            "path": "sessions/s1.jsonl",
            "session_id": "s1",
            "start_line": 1,
            "end_line": 1,
            "timestamp": "2026-05-01T10:00:00+08:00",
            "known_at": "2026-05-01T10:00:00+08:00",
            "user": "2026年5月6日记得提醒我去诊所复查。",
            "assistant": "好的。",
            "text": "2026年5月6日记得提醒我去诊所复查。",
        },
        # Note explicitly in session "s2" referencing ot=[1]: MUST NOT guess across to s1's turn 1!
        {
            "id": "n_s2_cross",
            "turn": 2,
            "path": "digest/direct/2026-05-01/n_s2_cross.md",
            "session_id": "s2",
            "start_line": 1,
            "end_line": 1,
            "timestamp": "2026-05-01T11:00:00+08:00",
            "known_at": "2026-05-01T11:00:00+08:00",
            "user": "",
            "assistant": "",
            "text": "复查事项",
            "ev": "cross_sess_test",
            "fc": "due",
            "ot": [1],
            "due": {"d": "2026-05-06", "s": "active"},
            "publish_seq": 2,
            "extra": {
                "_note_body": True,
                "ev": "cross_sess_test",
                "fc": "due",
                "ot": [1],
                "due": {"d": "2026-05-06", "s": "active"},
                "publish_seq": 2,
                "status": "active",
            },
        },
    ]
    view = build_authorized_view(query="复查", raw_records=records, now=now_dt, cutoff_turn=5)
    v4_idx = build_v4_event_index(view, now_dt=now_dt)
    st = v4_idx.states_by_ev["cross_sess_test"]
    # s1's t_s1_1 must NEVER be linked by s2's note!
    assert "t_s1_1" not in st.all_ev_rids
    assert st.bridge_target_rid is None

    # v12_bridge._compute_evidence_snapshot_key includes cutoff_turn, per-session tail, and v4 metadata
    ev_map, _q_vec, now = _make_evidence_map(n=6, dim=1024)
    k_c5 = _compute_evidence_snapshot_key(ev_map, now_utc=now, q_dim=1024, cutoff_turn=5)
    k_c6 = _compute_evidence_snapshot_key(ev_map, now_utc=now, q_dim=1024, cutoff_turn=6)
    assert k_c5 != k_c6

    # Mutating v4 metadata on a chunk must change snapshot key
    ev_map["c1"].chunk.metadata["ev"] = "ev_alpha"
    k_v4_a = _compute_evidence_snapshot_key(ev_map, now_utc=now, q_dim=1024, cutoff_turn=6)
    ev_map["c1"].chunk.metadata["ev"] = "ev_beta"
    k_v4_b = _compute_evidence_snapshot_key(ev_map, now_utc=now, q_dim=1024, cutoff_turn=6)
    assert k_v4_a != k_v4_b

    # Changing a session's last visible turn coordinate changes snapshot key
    ev_map_sub = {k: v for k, v in ev_map.items() if k != "c6"}
    k_sub = _compute_evidence_snapshot_key(ev_map_sub, now_utc=now, q_dim=1024, cutoff_turn=6)
    assert k_sub != k_v4_b


def test_patch2_t4b_mute_retraction_dedup_q0_only_and_commutative_arbiter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(ENV_UNIFIED_INDEX, "1")
    monkeypatch.setenv(ENV_V4_DUE_INDEX, "1")

    today_iso = "2026-05-06"
    now_dt = datetime.fromisoformat("2026-05-06T09:30:00+08:00")

    # 1. Order-independent arbiter: f(A, B) == f(B, A)
    clues_a = {"t2": "[2026-05-06 (今日事项)] 拿体检报告", "t3": "[2026-05-06 (今日事项)] 交物业费"}
    clues_b = {"t2": "[2026-05-06 (今日事项)] 拿体检报告", "t4": "[2026-05-06 (今日事项)] 取快递"}
    ab = arbitrate_due_reserved_clues(clues_a, clues_b, limit=3)
    ba = arbitrate_due_reserved_clues(clues_b, clues_a, limit=3)
    assert list(ab.items()) == list(ba.items())
    assert len(ab) == 3

    records = [
        {
            "id": "t1",
            "turn": 1,
            "path": "sessions/s1.jsonl",
            "session_id": "s1",
            "start_line": 1,
            "end_line": 1,
            "timestamp": "2026-05-01T08:00:00+08:00",
            "known_at": "2026-05-01T08:00:00+08:00",
            "user": "平时每天早上都会喝黑咖啡。",
            "assistant": "好的。",
            "text": "平时每天早上都会喝黑咖啡。",
        },
        {
            "id": "t2",
            "turn": 2,
            "path": "sessions/s1.jsonl",
            "session_id": "s1",
            "start_line": 2,
            "end_line": 2,
            "timestamp": "2026-05-01T09:00:00+08:00",
            "known_at": "2026-05-01T09:00:00+08:00",
            "user": "2026年5月6日记得提醒我去拿体检报告。",
            "assistant": "记下了。",
            "text": "2026年5月6日记得提醒我去拿体检报告。",
        },
        {
            "id": "n_due",
            "turn": 2,
            "path": "digest/direct/2026-05-01/n_due.md",
            "session_id": "s1",
            "start_line": 1,
            "end_line": 1,
            "timestamp": "2026-05-01T09:00:00+08:00",
            "known_at": "2026-05-01T09:00:00+08:00",
            "user": "",
            "assistant": "",
            "text": "体检报告：2026-05-06领取。",
            "ev": "health_report",
            "fc": "due",
            "ot": [2],
            "due": {"d": today_iso, "s": "active"},
            "publish_seq": 2,
            "extra": {
                "_note_body": True,
                "ev": "health_report",
                "fc": "due",
                "ot": [2],
                "due": {"d": today_iso, "s": "active"},
                "publish_seq": 2,
                "status": "active",
            },
        },
    ]

    # 2. Distress / venting query MUST mute 4B bypass reserved slot (single-query & multi-query q0)
    due_req_vent = DueRequest(DueSnapshotCache(), now_dt, "daily")
    res_vent = StenoV3Pipeline(
        profile=PipelineProfile(max_primary=1, dynamic_primary_k=False, total_budget=3000),
        due_request=due_req_vent,
    ).run(
        query="我今天真的崩溃了，好难受不想说话。",
        raw_records=records,
        now=now_dt,
        cutoff_turn=5,
        external_rank_scores={"t1": 10.0},
    )
    assert due_req_vent.reserved_clues == {}
    assert len(res_vent.plan.p2_date_clues) == 0

    # Multi-query where q0 is venting and q1 is neutral: 4B bypass is q0-only so stays muted!
    due_req_mq = DueRequest(DueSnapshotCache(), now_dt, "daily")
    res_mq_vent = StenoV3Pipeline(
        profile=PipelineProfile(
            max_primary=1, dynamic_primary_k=False, enable_verbatim_channel=False, total_budget=3000
        ),
        due_request=due_req_mq,
    ).run_multi_query(
        queries=["我今天真的崩溃了，好难受不想说话。", "早上好，黑咖啡怎么样？"],
        raw_records=records,
        now=now_dt,
        cutoff_turn=5,
        external_rank_scores_list=[{"t1": 10.0}, {"t1": 10.0}],
    )
    assert due_req_mq.reserved_clues == {}
    assert res_mq_vent.plan.p1_anchored == ()
    assert len(res_mq_vent.plan.p2_date_clues) == 0

    # 3. Retracted/superseded due item MUST be blocked in L2 before packing
    records_sup = list(records) + [
        {
            "id": "t3_cancel",
            "turn": 3,
            "path": "sessions/s1.jsonl",
            "session_id": "s1",
            "start_line": 3,
            "end_line": 3,
            "timestamp": "2026-05-02T09:00:00+08:00",
            "known_at": "2026-05-02T09:00:00+08:00",
            "user": "体检报告不用去拿了，医院寄过来了。",
            "assistant": "好的已取消。",
            "text": "体检报告不用去拿了。",
            "supersedes_ids": ("t2",),
        }
    ]
    from reme.twinwake.steno_v3.l0_auth import build_authorized_view
    from reme.twinwake.steno_v3.l2_adjudicator import adjudicate

    v_sup = build_authorized_view(query="早上好", raw_records=records_sup, now=now_dt, cutoff_turn=5)
    adj_sup = adjudicate(
        v_sup,
        dialogue_items=[],
        verbatim_items=[],
        event_items=[],
        broad_items=[],
        neighbor_items=[],
        recent_items=[],
        due_reserved_clues={"t2": "[2026-05-06 (今日事项)] 拿体检报告"},
    )
    assert "_due_reserved_items" not in adj_sup.ranking_notes
    assert adj_sup.dropped_reasons.get("due_res:t2") == "due_reserved_retracted_or_superseded"

    # 4. packed_roots mutual exclusion: when t2 is ALREADY in p1_primary, L3 must NOT duplicate it in p1_anchored
    due_req_dedup = DueRequest(DueSnapshotCache(), now_dt, "daily")
    res_dedup = StenoV3Pipeline(
        profile=PipelineProfile(max_primary=4, dynamic_primary_k=False, total_budget=4500),
        due_request=due_req_dedup,
    ).run(
        query="早上好",
        raw_records=records,
        now=now_dt,
        cutoff_turn=5,
        external_rank_scores={"t1": 10.0, "t2": 9.0},
    )
    assert res_dedup.final_tokens <= 4500
    assert any(it.span.root_id == "t2" for it in res_dedup.plan.p1_primary)
    assert not any(it.span.root_id == "t2" for it in res_dedup.plan.p1_anchored)
    assert len(res_dedup.plan.p2_date_clues) >= 1


def test_patch3_t3_ev_degree_cap_12_and_bilingual_generic_filter():
    # 1. Single `ev` spanning 20 real dialogue turns MUST be capped to <= 12 degree (latest 12 turns)
    turns = [
        _make_turn(
            i,
            session="s1",
            orig_turn=i,
            ts=f"2026-04-{min(28, i):02d}T10:00:00Z",
            user=f"My project week code thing time work update {i} for AtlasNode{i % 2}",
            assistant="Ok noted.",
        )
        for i in range(1, 21)
    ]
    # Add 100 filler dialogue turns so max_df_strong = int(0.25*120) = 30 (>= 20)
    for j in range(21, 121):
        turns.append(
            _make_turn(
                j,
                session=f"s{(j % 6) + 2}",
                orig_turn=j,
                ts="2026-04-28T10:00:00Z",
                user=f"Filler turn {j} without target token",
            )
        )
    # Add a generalized v4 note linking ALL 20 turns of s1 under one mega `ev`
    turns.append(
        _make_turn(
            121,
            session="s1",
            orig_turn=20,
            ts="2026-04-28T12:00:00Z",
            user="",
            assistant="",
            path="digest/direct/2026-04-28/n_mega.md",
            _note_body=True,
            ev="mega_general_ev",
            ot=list(range(1, 21)),
            publish_seq=20,
        )
    )

    note_flags = [bool(t.get("_note_body")) for t in turns]
    g = UnifiedEntityEventGraph2Hop(
        turns, [t["session"] for t in turns], note_flags, [False] * len(turns)
    )
    vkey = "__v4_ev__:mega_general_ev"
    assert vkey in g.e2p
    assert len(g.e2p[vkey]) == 12
    assert len(g.e_sorted_turns[vkey]) == 12
    # Kept the 12 most recent turns (indices 8..19 -> orig_turn 9..20)
    assert [idx for idx, _ in g.e2p[vkey]] == list(range(8, 20))
    assert abs(g.e_deg_penalty[vkey] - (20 ** -0.85)) < 1e-12

    # 2. English generic words (project, week, code, thing, time, work) MUST be filtered out of plain edges
    for eng_generic in ("project", "week", "code", "thing", "time", "work"):
        assert eng_generic not in g.e2p, f"English generic word leaked into T3 graph: {eng_generic}"


@pytest.mark.parametrize("target_pool", [120, 180, 240])
@pytest.mark.parametrize(
    "query_text",
    [
        "AtlasCluster latency budget",
        "What happened on 2026-04-15 with OrionPipeline?",
        "Which happened first: AtlasCluster or OrionPipeline? What was the order?",
        "On 2026-04-15 which happened first in chronological order?",
        "Please summarize our conversations over time",
    ],
)
def test_patch4_runtime_quota_conservation_all_triggers(target_pool: int, query_text: str):
    turns, vecs, q_vec, now_str = _make_synthetic_corpus(260, dim=32, n_sessions=12)
    u_idx = UnifiedRecallIndex(turns, vecs)
    res = u_idx.retrieve(query_text, q_vec, now_str, cfg=UnifiedRecallConfig.for_pool(target_pool))
    expected = min(target_pool, len(turns))
    assert res.pool_size == expected
    assert sum(res.track_counts.values()) == expected
    assert len(res.candidates) == expected


@pytest.mark.skipif(not is_prior_available(), reason="torch or bundled prior.pt unavailable")
def test_patch4_single_pool_prior_arm_b0_vs_b1(monkeypatch: pytest.MonkeyPatch):
    ev_map, q_vec, now = _make_evidence_map(n=150, dim=1024)
    monkeypatch.setenv(ENV_SINGLE_POOL_PRIOR, "1")
    monkeypatch.setenv(ENV_UNIFIED_INDEX, "0")

    # Arm B0: STENO_354_SINGLE_POOL_REF_K=0 (native full-pool stats)
    monkeypatch.setenv(ENV_SINGLE_POOL_REF_K, "0")
    assert get_single_pool_ref_k() == 0
    scores_b0, meta_b0 = score_evidence_with_r4(
        evidence_map=ev_map, query="Atlas budget plan Q2", q_vec=q_vec, now=now, top_k=12
    )
    assert len(scores_b0) == 120
    assert meta_b0["arm"] == "B0"
    assert meta_b0["ref_stat_k"] == 0
    assert meta_b0["fallback_reason"] is None

    # Arm B1: STENO_354_SINGLE_POOL_REF_K=120 (ref_stat_k=120 slice normalization)
    monkeypatch.setenv(ENV_SINGLE_POOL_REF_K, "120")
    assert get_single_pool_ref_k() == 120
    scores_b1, meta_b1 = score_evidence_with_r4(
        evidence_map=ev_map, query="Atlas budget plan Q2", q_vec=q_vec, now=now, top_k=12
    )
    assert len(scores_b1) == 120
    assert meta_b1["arm"] == "B1"
    assert meta_b1["ref_stat_k"] == 120
    assert meta_b1["fallback_reason"] is None
    assert meta_b0["feature_schema_hash"] != meta_b1["feature_schema_hash"]


# ---------------------------------------------------------------------------
# 6. Track 2 Convergence: Tightened T5/session_broad, Default B0, f011_xday_rsa
# ---------------------------------------------------------------------------


def test_track2_tightened_session_broad_and_t5_quota_240():
    # Default config tightened: broad_entropy_threshold=0.97, broad_max_seats=6, t5_quota_240=36
    cfg = UnifiedRecallConfig.for_pool(240)
    assert abs(cfg.broad_entropy_threshold - 0.97) < 1e-9
    assert cfg.broad_max_seats == 6
    assert get_unified_t5_quota_240() == 36
    assert get_single_pool_ref_k() == 0  # Default aligned to B0 native full-pool stats

    # At @240 without explicit time, T3=20, T5=36 -> Core-2 = 184 (76.7%)
    q240 = compute_unified_quotas(
        240,
        240,
        has_explicit_q_time=False,
        has_ordering_cue=False,
        has_broad_eligible=True,
    )
    assert q240["t5"] == 36
    assert q240["t3"] == 20
    assert q240["t4a"] == 0
    assert q240["core_base_cap"] == 184
    assert q240["session_broad"] <= 6
    assert q240["core_base_cap"] + q240["t3"] + q240["t4a"] + q240["t5"] == 240

    # Density-aware elastic temporal borrow at @240:
    # Sparse/standard explicit time keeps Core-2 >= 55% (132); dense (>=120 matches) elastically borrows to T4A=88, T5=46
    q_sparse = compute_unified_quotas(
        240, 240, has_explicit_q_time=True, has_ordering_cue=False, has_broad_eligible=False, dense_temporal_match=False
    )
    assert q_sparse["core_base_cap"] == 132
    assert q_sparse["t4a"] == 64
    assert q_sparse["core_base_cap"] + q_sparse["t3"] + q_sparse["t4a"] + q_sparse["t5"] == 240

    q_dense = compute_unified_quotas(
        240, 240, has_explicit_q_time=True, has_ordering_cue=False, has_broad_eligible=False, dense_temporal_match=True
    )
    assert q_dense["t4a"] == 88
    assert q_dense["t5"] == 46
    assert q_dense["t3"] == 10
    assert q_dense["core_base_cap"] == 96
    assert q_dense["core_base_cap"] + q_dense["t3"] + q_dense["t4a"] + q_dense["t5"] == 240

    # Moderate-entropy (~0.93-0.95) non-summary query MUST NOT trigger session_broad under >=0.97
    turns, vecs, q_vec, now_str = _make_synthetic_corpus(150, dim=32, n_sessions=15)
    # Give sessions 1..10 slightly unequal hit counts in Top-30 so normalized entropy is ~0.93 (<0.97)
    for i in range(150):
        s_num = int(turns[i]["session"].split("_")[1])
        if s_num <= 2:
            v = 0.88 * q_vec + 0.12 * _unit_vec(7100 + i, 32)
        elif s_num <= 10:
            v = 0.72 * q_vec + 0.28 * _unit_vec(7100 + i, 32)
        else:
            v = 0.10 * q_vec + 0.90 * _unit_vec(7100 + i, 32)
        vecs[i] = v / np.linalg.norm(v)
    u_idx = UnifiedRecallIndex(turns, vecs)
    res_mod = u_idx.retrieve("AtlasCluster latency update", q_vec, now_str, cfg=UnifiedRecallConfig.for_pool(240))
    assert res_mod.track_counts["session_broad"] == 0
    assert res_mod.session_broad_triggered is False


def test_track2_f011_cross_day_adagres_dual_sites_and_correction_protect(monkeypatch: pytest.MonkeyPatch):
    from reme.twinwake.nextgen_v12 import v12_bridge
    from reme.twinwake.steno_v3.contracts import ChannelKind, EvidenceItem, SpanRef

    # 1. Upstream v12_bridge._apply_adagres_dedup: cross-day exempt + correction_protect
    v_topic = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_xday = np.array([0.96, 0.28, 0.0, 0.0], dtype=np.float32)
    v_xday /= np.linalg.norm(v_xday)
    v_orth = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    v_bg = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    vecs = np.stack([v_topic, v_xday, v_orth, v_xday, v_bg], axis=0)
    cands = [
        {"tid": 1, "session": "s1", "date": "2026-04-01", "user": "Bought apples at market A"},
        {"tid": 2, "session": "s2", "date": "2026-04-10", "user": "Bought oranges at store B"},
        {"tid": 3, "session": "s3", "date": "2026-04-12", "user": "Checked weather forecast today"},
        {"tid": 4, "session": "s1", "date": "2026-04-01", "user": "Bought bananas at market A"},
        {"tid": 5, "session": "s4", "date": "2026-04-15", "user": "Unrelated low score note"},
    ]
    scores = [10.0, 9.6, 9.3, 9.5, 8.0]

    # Default OFF: strong cosine penalty pushes tid=2 below orthogonal tid=3
    monkeypatch.setenv("STENO_354_ADAGRES_CROSS_DAY_EXEMPT", "0")
    off_tids = v12_bridge._apply_adagres_dedup(
        cands, scores, vecs, top_k=2, alpha=0.5, correction_protect=True, query="list all purchases"
    )
    assert off_tids == [1, 3]

    # Enabled ON (scale=0.35): cross-session cross-day tid=2 beats orthogonal tid=3 while same-day tid=4 stays penalized
    monkeypatch.setenv("STENO_354_ADAGRES_CROSS_DAY_EXEMPT", "1")
    monkeypatch.setenv("STENO_354_ADAGRES_CROSS_DAY_SCALE", "0.35")
    on_tids = v12_bridge._apply_adagres_dedup(
        cands, scores, vecs, top_k=2, alpha=0.5, correction_protect=True, query="list all purchases"
    )
    assert on_tids == [1, 2]

    # Correction pair protection even when cross-day is OFF
    monkeypatch.setenv("STENO_354_ADAGRES_CROSS_DAY_EXEMPT", "0")
    cands_corr = [
        {"tid": 1, "id": "t1", "session": "s1", "date": "2026-04-01", "user": "Plan is Monday", "supersedes_ids": ("t4",)},
        {"tid": 2, "id": "t2", "session": "s1", "date": "2026-04-01", "user": "Other note"},
        {"tid": 3, "id": "t3", "session": "s3", "date": "2026-04-12", "user": "Weather forecast"},
        {"tid": 4, "id": "t4", "session": "s1", "date": "2026-04-01", "user": "Plan was Tuesday"},
        {"tid": 5, "id": "t5", "session": "s4", "date": "2026-04-15", "user": "Background note"},
    ]
    corr_tids = v12_bridge._apply_adagres_dedup(
        cands_corr, [10.0, 8.2, 9.3, 9.6, 8.0], vecs, top_k=2, alpha=0.5, correction_protect=True
    )
    assert corr_tids == [1, 4]

    # 2. Downstream l2_adjudicator._adagres_select: cross-day exempt vs default OFF
    def _mk_ev(eid: str, sess: str, ts: str, txt: str, emb: np.ndarray, sc: float) -> EvidenceItem:
        return EvidenceItem(
            item_id=eid,
            span=SpanRef(path=f"sessions/{sess}.jsonl", start_line=1, end_line=1, root_id=eid),
            channel=ChannelKind.DIALOGUE,
            text=txt,
            user_text=txt,
            score=sc,
            session_id=sess,
            timestamp=ts,
            embedding=tuple(float(x) for x in emb),
        )

    items = [
        _mk_ev("e1", "s1", "2026-04-01T10:00:00Z", "Gym run 5km morning", v_topic, 10.0),
        _mk_ev("e2", "s2", "2026-04-09T10:00:00Z", "Park jog 8km evening", v_xday, 9.6),
        _mk_ev("e3", "s3", "2026-04-12T10:00:00Z", "Bought ceramic mug", v_orth, 9.3),
        _mk_ev("e4", "s4", "2026-04-15T10:00:00Z", "Background entry", v_bg, 8.0),
    ]
    sc_map = {it.item_id: it.score for it in items}
    monkeypatch.setenv("STENO_354_ADAGRES_CROSS_DAY_EXEMPT", "0")
    sel_off, _ = l2_adjudicator._adagres_select(items, sc_map, top_k=2, alpha=0.5, correction_exempt=True)
    assert [it.item_id for it in sel_off] == ["e1", "e3"]

    monkeypatch.setenv("STENO_354_ADAGRES_CROSS_DAY_EXEMPT", "1")
    sel_on, _ = l2_adjudicator._adagres_select(items, sc_map, top_k=2, alpha=0.5, correction_exempt=True)
    assert [it.item_id for it in sel_on] == ["e1", "e2"]


@pytest.mark.skipif(not is_prior_available(), reason="torch or bundled prior.pt unavailable")
def test_track2_unified5_b0_plus_f011_xday_rsa_end_to_end(monkeypatch: pytest.MonkeyPatch):
    ev_map, q_vec, now = _make_evidence_map(n=150, dim=1024)
    monkeypatch.setenv(ENV_SINGLE_POOL_PRIOR, "1")
    monkeypatch.setenv(ENV_UNIFIED_INDEX, "1")
    # Leave STENO_354_SINGLE_POOL_REF_K unset -> MUST default to 0 (B0/C0 native full-pool stats)
    monkeypatch.delenv(ENV_SINGLE_POOL_REF_K, raising=False)
    assert get_single_pool_ref_k() == 0

    # Baseline Unified5 + B0 (f011 OFF)
    monkeypatch.setenv(ENV_SEM_RSA_RERANK, "0")
    monkeypatch.setenv("STENO_354_ADAGRES_CROSS_DAY_EXEMPT", "0")
    scores_base, meta_base = score_evidence_with_r4(
        evidence_map=ev_map, query="Atlas budget plan Q2", q_vec=q_vec, now=now, top_k=12
    )
    assert len(scores_base) == 120
    assert meta_base["arm"] == "C0"
    assert meta_base["ref_stat_k"] == 0
    assert meta_base["pool_mode"] == "unified5"
    assert meta_base["fallback_reason"] is None
    assert "sem_rsa" not in meta_base

    # Unified5 + B0 + f011_xday_rsa (sem_rsa pre-top_cut + cross-day AdaGReS)
    monkeypatch.setenv(ENV_SEM_RSA_RERANK, "1")
    monkeypatch.setenv("STENO_354_ADAGRES_CROSS_DAY_EXEMPT", "1")
    monkeypatch.setenv("STENO_354_ADAGRES_CROSS_DAY_SCALE", "0.35")
    scores_f011, meta_f011 = score_evidence_with_r4(
        evidence_map=ev_map, query="Atlas budget plan Q2", q_vec=q_vec, now=now, top_k=12
    )
    assert len(scores_f011) == 120
    assert meta_f011["arm"] == "C0"
    assert meta_f011["ref_stat_k"] == 0
    assert meta_f011["fallback_reason"] is None
    assert meta_f011.get("sem_rsa", {}).get("applied") is True
    assert all(math.isfinite(v) for v in scores_f011.values())

    # Also verify D2H2Scorer (RC2 + D2_H2 + f011_xday_rsa) pre-top_cut sem_rsa fires cleanly
    monkeypatch.setenv(ENV_SINGLE_POOL_PRIOR, "0")
    monkeypatch.setenv(ENV_UNIFIED_INDEX, "0")
    monkeypatch.setenv(ENV_GA_ENABLED, "1")
    scores_d2_f011, meta_d2_f011 = score_evidence_with_r4(
        evidence_map=ev_map, query="Atlas budget plan Q2", q_vec=q_vec, now=now, top_k=12
    )
    assert len(scores_d2_f011) == 120
    assert meta_d2_f011.get("r5_d2_active") is True
    assert meta_d2_f011.get("sem_rsa", {}).get("applied") is True
    assert all(math.isfinite(v) for v in scores_d2_f011.values())


def test_track2_episode_temporal_anchor_and_bracket_pair_recovery():
    """Verify (1) same-session dual-hit bracket-pair recovery outside Stage-1 Top-40, and
    (2) temporal_due / high-temporal-score anchors seed episode_cluster + dense elastic borrow."""
    dim = 32
    n = 360
    dt0 = datetime(2026, 1, 1, 9, 0, 0, tzinfo=timezone.utc)
    q_vec = _unit_vec(4242, dim)
    turns: list[dict] = []
    vecs = np.zeros((n, dim), dtype=np.float64)

    # First 55 turns sit in Stage-1 Top-40+ with high dense cosine in other sessions
    for i in range(1, n + 1):
        # Put 140 turns inside March 2026 so an explicit March 2026 query triggers dense_temporal_match (>=120)
        if i <= 140:
            dt = datetime(2026, 3, 1 + (i % 28), 10, 0, 0, tzinfo=timezone.utc)
        else:
            dt = dt0 + timedelta(days=(i % 40))
        ts = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        sess = f"s_{(i - 1) // 6 + 1}"
        u = f"Background log entry {i} general status"
        v = _unit_vec(2000 + i, dim)
        if i <= 55:
            v = 0.85 * q_vec + 0.15 * v
            v /= np.linalg.norm(v)
        turns.append(_make_turn(i, session=sess, ts=ts, user=u, assistant="Ack."))
        vecs[i - 1] = v

    # Place a same-session dual-hit bracket pair at turns 301 & 303 (outside Stage-1 Top-40!)
    # sandwiching turn 302 (which has low dense cosine and zero lexical overlap with query)
    for tid in (301, 302, 303):
        turns[tid - 1]["session"] = "s_bracket"
        turns[tid - 1]["session_id"] = "s_bracket"
    turns[300]["user"] = "QuartzBeacon bracket anchor start update"
    turns[301]["user"] = "Completely unrelated filler phrase with zero overlap"
    turns[302]["user"] = "QuartzBeacon bracket anchor end update"
    # Give 301 and 303 moderate dense cosine (rank ~60-90, inside base_core=184, outside stage1[:40])
    for tid in (301, 303):
        v = 0.62 * q_vec + 0.38 * _unit_vec(9000 + tid, dim)
        vecs[tid - 1] = v / np.linalg.norm(v)
    # Give sandwiched 302 near-orthogonal vector to q_vec so ONLY bracket gap-fill can rescue it
    v_orth = _unit_vec(9999, dim)
    v_orth = v_orth - np.dot(v_orth, q_vec) * q_vec
    vecs[301] = v_orth / np.linalg.norm(v_orth)

    now_str = "2026-04-05T12:00:00Z"
    u_idx = UnifiedRecallIndex(turns, vecs)

    # 1. Non-explicit-time query: bracket pair (301, 303) MUST rescue sandwiched turn 302 via episode_spine
    res_br = u_idx.retrieve("QuartzBeacon update", q_vec, now_str, cfg=UnifiedRecallConfig.for_pool(240))
    assert res_br.pool_size == 240
    assert sum(res_br.track_counts.values()) == 240
    assert 302 in set(res_br.turn_ids), "Same-session dual-hit bracket pair failed to rescue sandwiched turn 302"

    # 2. Dense explicit-time query (>=120 turns in March 2026): triggers elastic borrow (t4a <= 88, sum == 240)
    res_dense_t = u_idx.retrieve("What happened in March 2026?", q_vec, now_str, cfg=UnifiedRecallConfig.for_pool(240))
    assert res_dense_t.pool_size == 240
    assert sum(res_dense_t.track_counts.values()) == 240
    assert res_dense_t.track_counts["temporal_due"] > 64  # Elastic temporal borrow activated on dense window



