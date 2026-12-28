"""Steno 3.5.0-recall-rc1 Precision-Recall Frontier Native Unit & Security Tests (F1-F6).

Verifies:
  - F1: Default env (`FRONTIER=0, P0B1=0, FIX4=0`) matches exact v3.4.1 baseline parity.
  - F2: `STENO_35_FRONTIER_ENABLED=1` activates M1-M5 natively, preserves ALL 16 original R4
        feature keys untouched, and emits all 13 orthogonal provenance signals + `dense_rank` /
        `bm25f_rank` as finite floats.
  - F3: Strict L0 visibility zero-leakage: revoked (`authorized=False`) and future
        (`spoken_at > now_ns` or `known_at > now_ns`) turns NEVER enter `SnapshotEpisodeAux`,
        `ctx5/ctx9` smoothing, `episode_cluster`, or `recency_tail`!
  - F4: M3 bracketed gap-fill rescues interior turns between two same-session anchors, and M4
        working-memory recency tail obeys `STENO_35_FRONTIER_RECENCY_K=0` vs `2`.
  - F5: Snapshot cache isolation across `(P0B1, FIX4, FRONTIER)` env toggles in the same process
        without stale tracks or cross-mode bleed (including `STENO_35_FIX4_LEX_GRAPH=0` override).
  - F6: Lexical-only (`turn_vecs=None`) and `DebiasedV12Scorer` end-to-end compatibility with
        `STENO_35_FRONTIER_ENABLED=1` (zero NaN/Inf, top-120 emit cap preserved).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import os
from unittest.mock import patch

import numpy as np

from reme.twinwake.nextgen_v12 import (
    _recall_utils as ru_mod,
    multipath_recall as mp_mod,
)
from reme.twinwake.nextgen_v12.multipath_recall import (
    MultiPathConfig,
    MultiPathRecallIndex,
    get_frontier_recency_k,
    is_fix4_lex_graph_enabled,
    is_frontier_enabled,
    is_p0b1_enabled,
)
from reme.twinwake.steno_v3.debiased_reranker import DEFAULT_R4_PROD_PATH, DebiasedV12Scorer

ORIG_R4_KEYS = frozenset({
    "dense_cos",
    "dense_z",
    "dense_top1_gap",
    "dense_rank_pct",
    "bm25f_score",
    "bm25f_z",
    "bm25f_top1_gap",
    "bm25f_rank_pct",
    "graph_2hop_act",
    "bridge_entity_count",
    "temporal_kernel_score",
    "session_agg_score",
    "channel_hit_count",
    "entity_temporal_span",
    "is_entity_latest_mention",
    "seed_to_cand_time_contrast",
})

FRONTIER_PROVENANCE_KEYS = frozenset({
    "dense_rank",
    "bm25f_rank",
    "facet_match_score",
    "temporal_fwd_score",
    "ctx5_cos",
    "ctx9_cos",
    "ctx_lift",
    "temp_kernel",
    "ep_cluster_score",
    "recency_score",
    "channel_consensus",
    "fusion_score",
})

VALID_FRONTIER_ENTRY_SOURCES = frozenset({
    "base_core",
    "recency_tail",
    "facet_rescue",
    "ctx_episode",
    "graph_2hop",
    "temporal",
    "temporal_fwd",
    "episode_cluster",
    "session_broad",
    "base_backfill",
})


def _iso(base: datetime, hours: float) -> str:
    return (base + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


# ---------------------------------------------------------------------------
# F1 + F2: Full Frontier Provenance Contract & Original R4 Feature Preservation
# ---------------------------------------------------------------------------
def test_f1_f2_frontier_provenance_and_r4_preservation() -> None:
    base = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
    now_str = _iso(base, 24 * 45)
    rng = np.random.default_rng(202601)
    dim = 32
    v_q = _unit(rng.normal(size=dim))

    turns = []
    vecs = []
    for i in range(1, 351):
        ts = _iso(base, i * 2)
        turns.append({
            "id": i,
            "authorized": True,
            "session": f"sess_{i // 10}",
            "spoken_at": ts,
            "known_at": ts,
            "date": ts[:10],
            "time": ts,
            "user": f"第 {i} 条：2026年6月10日关于项目星河预算与东京行程讨论 alpha_{i % 9}",
            "assistant": f"已记录第 {i} 条关于项目星河的要点。",
        })
        vecs.append(_unit(0.45 * v_q + 0.55 * rng.normal(size=dim)))

    mat = np.vstack(vecs).astype(np.float64)
    idx = MultiPathRecallIndex(turns, mat)
    q = "2026年6月10日项目星河预算和东京行程分别是什么？"

    # Default mode: exact v3.4.1 parity (pool 120, only original 16 feature keys)
    with patch.dict(os.environ, {}, clear=False):
        for k in ("STENO_35_FRONTIER_ENABLED", "STENO_35_P0B1_ENABLED", "STENO_35_FIX4_LEX_GRAPH"):
            os.environ.pop(k, None)
        res_def = idx.retrieve(q, v_q, now_str)
    assert res_def.pool_size == 120
    assert set(res_def.candidates[0].features.keys()) == ORIG_R4_KEYS

    # Frontier ON: adaptive @180 (N=350 > 300), M1 Fix4 auto-ON, all 16 + 12 keys present & finite
    with patch.dict(os.environ, {"STENO_35_FRONTIER_ENABLED": "1"}):
        os.environ.pop("STENO_35_FIX4_LEX_GRAPH", None)
        assert is_frontier_enabled() is True
        assert is_p0b1_enabled() is True
        assert is_fix4_lex_graph_enabled() is True
        res_f = idx.retrieve(q, v_q, now_str)

    assert res_f.pool_size == 180
    expected_keys = ORIG_R4_KEYS | FRONTIER_PROVENANCE_KEYS
    for c in res_f.candidates:
        assert set(c.features.keys()) == expected_keys
        assert c.entry_source in VALID_FRONTIER_ENTRY_SOURCES
        for fk, fv in c.features.items():
            assert math.isfinite(fv), f"Non-finite feature {fk}={fv} on tid={c.turn_id}"
        assert c.features["dense_rank"] >= 1.0
        if c.features["bm25f_score"] > 0.0:
            assert c.features["bm25f_rank"] >= 1.0
        else:
            assert c.features["bm25f_rank"] == 0.0
        # Original temporal_kernel_score stays intact alongside temp_kernel
        assert c.features["temporal_kernel_score"] == c.features["temp_kernel"]

    # Verify M5 fusion_score is monotone non-increasing across returned pool
    f_scores = [c.features["fusion_score"] for c in res_f.candidates]
    assert all(f_scores[i] >= f_scores[i + 1] - 1e-12 for i in range(len(f_scores) - 1))


# ---------------------------------------------------------------------------
# F3: Strict L0 Visibility Zero-Leakage in SnapshotEpisodeAux, ctx5/9, M3, M4
# ---------------------------------------------------------------------------
def test_f3_frontier_strict_l0_zero_leakage() -> None:
    base = datetime(2026, 7, 1, 10, 0, tzinfo=timezone.utc)
    now_str = _iso(base, 24 * 10)  # Day 10 cutoff
    rng = np.random.default_rng(7777)
    dim = 16
    v_q = _unit(rng.normal(size=dim))
    v_orth = _unit(rng.normal(size=dim))
    v_orth = _unit(v_orth - np.dot(v_orth, v_q) * v_q)

    # Visible turns ONLY (days 1..9)
    vis_turns = [
        {
            "id": 10,
            "authorized": True,
            "session": "S_ep",
            "spoken_at": _iso(base, 24 * 2),
            "known_at": _iso(base, 24 * 2),
            "date": _iso(base, 24 * 2)[:10],
            "time": _iso(base, 24 * 2),
            "user": "Episode anchor one about SolarisGate.",
            "assistant": "Noted.",
        },
        {
            "id": 12,
            "authorized": True,
            "session": "S_ep",
            "spoken_at": _iso(base, 24 * 2 + 2),
            "known_at": _iso(base, 24 * 2 + 2),
            "date": _iso(base, 24 * 2 + 2)[:10],
            "time": _iso(base, 24 * 2 + 2),
            "user": "Episode anchor two about SolarisGate.",
            "assistant": "Noted.",
        },
        {
            "id": 15,
            "authorized": True,
            "session": "S_latest",
            "spoken_at": _iso(base, 24 * 9),
            "known_at": _iso(base, 24 * 9),
            "date": _iso(base, 24 * 9)[:10],
            "time": _iso(base, 24 * 9),
            "user": "Latest visible note on day 9.",
            "assistant": "Okay.",
        },
    ]
    vis_vecs = np.vstack([
        _unit(0.95 * v_q + 0.05 * v_orth),
        _unit(0.95 * v_q + 0.05 * v_orth),
        _unit(v_orth),
    ]).astype(np.float64)

    # Same corpus PLUS:
    # - id=11: REVOKED turn right between 10 and 12 in S_ep with huge negative/orthogonal vector
    # - id=16: FUTURE spoken_at (Day 11 > Day 10) right after latest visible
    # - id=17: FUTURE known_at (spoken Day 9, known Day 12 > Day 10)
    mixed_turns = list(vis_turns) + [
        {
            "id": 11,
            "authorized": False,
            "session": "S_ep",
            "spoken_at": _iso(base, 24 * 2 + 1),
            "known_at": _iso(base, 24 * 2 + 1),
            "date": _iso(base, 24 * 2 + 1)[:10],
            "time": _iso(base, 24 * 2 + 1),
            "user": "REVOKED SECRET between 10 and 12",
            "assistant": "SECRET",
        },
        {
            "id": 16,
            "authorized": True,
            "session": "S_latest",
            "spoken_at": _iso(base, 24 * 11),
            "known_at": _iso(base, 24 * 11),
            "date": _iso(base, 24 * 11)[:10],
            "time": _iso(base, 24 * 11),
            "user": "FUTURE turn day 11",
            "assistant": "FUTURE",
        },
        {
            "id": 17,
            "authorized": True,
            "session": "S_latest",
            "spoken_at": _iso(base, 24 * 9 + 1),
            "known_at": _iso(base, 24 * 12),
            "date": _iso(base, 24 * 9 + 1)[:10],
            "time": _iso(base, 24 * 9 + 1),
            "user": "FUTURE known_at turn",
            "assistant": "FUTURE",
        },
    ]
    mixed_vecs = np.vstack([
        vis_vecs,
        _unit(-1.0 * v_q),
        _unit(v_q),
        _unit(v_q),
    ]).astype(np.float64)

    idx_clean = MultiPathRecallIndex(vis_turns, vis_vecs)
    idx_mixed = MultiPathRecallIndex(mixed_turns, mixed_vecs)

    with patch.dict(os.environ, {"STENO_35_FRONTIER_ENABLED": "1", "STENO_35_FRONTIER_RECENCY_K": "2"}):
        r_clean = idx_clean.retrieve("SolarisGate", v_q, now_str)
        r_mixed = idx_mixed.retrieve("SolarisGate", v_q, now_str)

    # Zero leakage: 11, 16, 17 MUST NOT appear AND ctx5/ctx9/fusion scores of 10, 12, 15 must be 100% identical!
    assert set(r_mixed.turn_ids) == {10, 12, 15}
    assert r_clean.turn_ids == r_mixed.turn_ids
    for c1, c2 in zip(r_clean.candidates, r_mixed.candidates):
        assert c1.turn_id == c2.turn_id
        assert c1.entry_source == c2.entry_source
        assert abs(c1.features["ctx5_cos"] - c2.features["ctx5_cos"]) < 1e-12
        assert abs(c1.features["ctx9_cos"] - c2.features["ctx9_cos"]) < 1e-12
        assert abs(c1.features["ep_cluster_score"] - c2.features["ep_cluster_score"]) < 1e-12
        assert abs(c1.features["recency_score"] - c2.features["recency_score"]) < 1e-12
        assert abs(c1.features["fusion_score"] - c2.features["fusion_score"]) < 1e-12


# ---------------------------------------------------------------------------
# F4: M3 Bracketed Gap-Fill + M4 STENO_35_FRONTIER_RECENCY_K=0 Toggle
# ---------------------------------------------------------------------------
def test_f4_bracketed_gap_fill_and_recency_k_toggle() -> None:
    base = datetime(2026, 8, 1, 9, 0, tzinfo=timezone.utc)
    now_str = _iso(base, 24 * 60)
    rng = np.random.default_rng(555)
    dim = 32
    v_q = _unit(rng.normal(size=dim))
    v_orth = _unit(rng.normal(size=dim))
    v_orth = _unit(v_orth - np.dot(v_orth, v_q) * v_q)

    turns = []
    vecs = []
    # 150 distractors moderately aligned with v_q
    for i in range(1, 151):
        ts = _iso(base, i * 2)
        turns.append({
            "id": i,
            "authorized": True,
            "session": f"s_dist_{i % 20}",
            "spoken_at": ts,
            "known_at": ts,
            "date": ts[:10],
            "time": ts,
            "user": f"Distractor note about HarborBridge logistics {i}",
            "assistant": f"Ack {i}.",
        })
        vecs.append(_unit(0.75 * v_q + 0.35 * rng.normal(size=dim)))

    # Episode session S_target: anchor at pos 0 (id=200), bracketed terse gap at pos 1 (id=201), anchor at pos 2 (id=202)
    turns.append({
        "id": 200,
        "authorized": True,
        "session": "S_target",
        "spoken_at": _iso(base, 500),
        "known_at": _iso(base, 500),
        "date": _iso(base, 500)[:10],
        "time": _iso(base, 500),
        "user": "HarborBridge inspection anchor start details.",
        "assistant": "Noted start.",
    })
    vecs.append(_unit(0.99 * v_q + 0.02 * rng.normal(size=dim)))

    turns.append({
        "id": 201,
        "authorized": True,
        "session": "S_target",
        "spoken_at": _iso(base, 501),
        "known_at": _iso(base, 501),
        "date": _iso(base, 501)[:10],
        "time": _iso(base, 501),
        "user": "Yes, exactly that one.",
        "assistant": "Confirmed.",
    })
    vecs.append(_unit(-0.25 * v_q + 0.90 * v_orth))

    turns.append({
        "id": 202,
        "authorized": True,
        "session": "S_target",
        "spoken_at": _iso(base, 502),
        "known_at": _iso(base, 502),
        "date": _iso(base, 502)[:10],
        "time": _iso(base, 502),
        "user": "HarborBridge inspection anchor end conclusion.",
        "assistant": "Noted end.",
    })
    vecs.append(_unit(0.98 * v_q + 0.03 * rng.normal(size=dim)))

    # Latest recency tail turn (id=300, orthogonal vec, latest timestamp)
    turns.append({
        "id": 300,
        "authorized": True,
        "session": "S_latest",
        "spoken_at": _iso(base, 1200),
        "known_at": _iso(base, 1200),
        "date": _iso(base, 1200)[:10],
        "time": _iso(base, 1200),
        "user": "Just wrapped up dinner.",
        "assistant": "Sounds good.",
    })
    vecs.append(_unit(-0.35 * v_q + 0.90 * v_orth))

    mat = np.vstack(vecs).astype(np.float64)
    idx = MultiPathRecallIndex(turns, mat)
    cfg60 = MultiPathConfig.for_pool(60)

    # With FRONTIER=1 and RECENCY_K=2: both bracketed 201 and recency tail 300 are rescued
    with patch.dict(os.environ, {"STENO_35_FRONTIER_ENABLED": "1", "STENO_35_FRONTIER_RECENCY_K": "2"}):
        assert get_frontier_recency_k() == 2
        r_k2 = idx.retrieve("HarborBridge inspection details", v_q, now_str, cfg=cfg60)
    assert 201 in r_k2.turn_ids
    assert 300 in r_k2.turn_ids
    c201 = next(c for c in r_k2.candidates if c.turn_id == 201)
    c300 = next(c for c in r_k2.candidates if c.turn_id == 300)
    assert c201.features["ep_cluster_score"] > 0.0
    assert c300.entry_source == "recency_tail" and c300.features["recency_score"] == 1.0

    # With RECENCY_K=0 (A6_ALL_noM4 ablation): 300 is NOT admitted by recency_tail, while 201 still rescued
    with patch.dict(os.environ, {"STENO_35_FRONTIER_ENABLED": "1", "STENO_35_FRONTIER_RECENCY_K": "0"}):
        assert get_frontier_recency_k() == 0
        r_k0 = idx.retrieve("HarborBridge inspection details", v_q, now_str, cfg=cfg60)
    assert 201 in r_k0.turn_ids
    assert 300 not in r_k0.turn_ids
    assert r_k0.track_counts["recency_tail"] == 0


# ---------------------------------------------------------------------------
# F5: Snapshot Cache Isolation Across Env Mode Toggles
# ---------------------------------------------------------------------------
def test_f5_snapshot_cache_isolation_across_env_switches() -> None:
    base = datetime(2026, 9, 1, 9, 0, tzinfo=timezone.utc)
    now_str = _iso(base, 24 * 30)
    rng = np.random.default_rng(909)
    dim = 16
    v_q = _unit(rng.normal(size=dim))

    filler = "这是一段常规的背景铺垫说明文字内容。" * 65
    turns = [
        {
            "id": 1,
            "authorized": True,
            "session": "s1",
            "spoken_at": _iso(base, 1),
            "known_at": _iso(base, 1),
            "date": _iso(base, 1)[:10],
            "time": _iso(base, 1),
            "user": "请总结",
            "assistant": filler + " 最终确认采用方案Alpha9987并在成都天府机场汇合。",
        },
        {
            "id": 2,
            "authorized": True,
            "session": "s2",
            "spoken_at": _iso(base, 2),
            "known_at": _iso(base, 2),
            "date": _iso(base, 2)[:10],
            "time": _iso(base, 2),
            "user": "天气不错",
            "assistant": "是的",
        },
    ]
    mat = np.vstack([_unit(rng.normal(size=dim)), _unit(rng.normal(size=dim))]).astype(np.float64)
    idx = MultiPathRecallIndex(turns, mat)
    q = "Alpha9987 成都天府机场"

    # 1) Default v3.4.1 (FIX4=0): assistant tail beyond 800 chars not indexed -> bm25f_score == 0
    with patch.dict(os.environ, {"STENO_35_FRONTIER_ENABLED": "0", "STENO_35_P0B1_ENABLED": "0", "STENO_35_FIX4_LEX_GRAPH": "0"}):
        r_341 = idx.retrieve(q, v_q, now_str)
    c1_341 = next(c for c in r_341.candidates if c.turn_id == 1)
    assert c1_341.features["bm25f_score"] == 0.0

    # 2) Frontier ON (FIX4 auto-ON): dual-window assistant indexes tail -> bm25f_score > 0
    with patch.dict(os.environ, {"STENO_35_FRONTIER_ENABLED": "1"}):
        os.environ.pop("STENO_35_FIX4_LEX_GRAPH", None)
        r_fr = idx.retrieve(q, v_q, now_str)
    c1_fr = next(c for c in r_fr.candidates if c.turn_id == 1)
    assert c1_fr.features["bm25f_score"] > 0.0
    assert "fusion_score" in c1_fr.features

    # 3) Frontier ON with explicit FIX4=0 override: tail NOT indexed -> bm25f_score == 0, still frontier
    with patch.dict(os.environ, {"STENO_35_FRONTIER_ENABLED": "1", "STENO_35_FIX4_LEX_GRAPH": "0"}):
        r_fr_f0 = idx.retrieve(q, v_q, now_str)
    c1_fr_f0 = next(c for c in r_fr_f0.candidates if c.turn_id == 1)
    assert c1_fr_f0.features["bm25f_score"] == 0.0
    assert "fusion_score" in c1_fr_f0.features

    # 4) Back to v3.4.1 default: cache isolated, exact parity with step 1
    with patch.dict(os.environ, {"STENO_35_FRONTIER_ENABLED": "0", "STENO_35_P0B1_ENABLED": "0", "STENO_35_FIX4_LEX_GRAPH": "0"}):
        r_341_again = idx.retrieve(q, v_q, now_str)
    assert r_341.turn_ids == r_341_again.turn_ids
    assert set(r_341_again.candidates[0].features.keys()) == ORIG_R4_KEYS
    assert len(idx._snapshot_cache) == 3


# ---------------------------------------------------------------------------
# F6: Lexical-Only Fallback + DebiasedV12Scorer Compatibility
# ---------------------------------------------------------------------------
def test_f6_lexical_only_and_scorer_compatibility() -> None:
    base = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    now_str = _iso(base, 24 * 30)
    rng = np.random.default_rng(1010)
    dim = 16

    turns = []
    vecs = []
    for i in range(1, 321):
        ts = _iso(base, i)
        turns.append({
            "id": i,
            "tid": i,
            "authorized": True,
            "session": f"s_{i % 12}",
            "timestamp": ts,
            "spoken_at": ts,
            "known_at": ts,
            "date": ts[:10],
            "time": ts,
            "user": f"Note {i} regarding MercuryPlan milestones",
            "assistant": f"Ack {i}.",
        })
        vecs.append(_unit(rng.normal(size=dim)))

    # Lexical-only index (turn_vecs=None) under FRONTIER=1
    idx_lex = MultiPathRecallIndex(turns, None)
    with patch.dict(os.environ, {"STENO_35_FRONTIER_ENABLED": "1"}):
        r_lex = idx_lex.retrieve("MercuryPlan milestones", None, now_str)
    assert r_lex.pool_size == 180
    for c in r_lex.candidates:
        assert all(math.isfinite(v) for v in c.features.values())

    # Full DebiasedV12Scorer under FRONTIER=1 preserves <=120 emit cap
    mat = np.vstack(vecs).astype(np.float64)
    scorer = DebiasedV12Scorer(DEFAULT_R4_PROD_PATH)
    with patch.dict(os.environ, {"STENO_35_FRONTIER_ENABLED": "1"}):
        bundle = scorer.build_domain_index(turns, mat)
        scores = scorer.score_query(
            mp_index=bundle,
            query="MercuryPlan milestones",
            q_vec=_unit(rng.normal(size=dim)),
            now_str=now_str,
            top_k=18,
        )
    assert len(scores) == 120
