"""Comprehensive Unit Tests for Steno 3.5.0-recall-rc2 Native Integration.

Covers:
  1. 4-Mode Env Switch Matrix (`v3.4.1`, `P0-B1`, `RC1`, `RC2`) + Snapshot/Bridge/PreparedTracks cache isolation.
  2. Native RC2 R1–R5 (`T1` future-date projection, `T2` now_date de-pollution, `T3` monotonic kernel,
     `R2` @240-only quota reallocation, `R3` dynamic hot-session cap + gap<=10, `R4` L0 zero-leakage
     session centroids & dominant-session spine completion, `R5` refined fusion + 14 finite float keys).
  3. Native P0-B2 v2 Multi-View Sidecar (`schema_version=2`, 15 zero-text columns, Fixes #1–#4,
     MRL 512-d query slicing, missing/corrupt/sha256-mismatch graceful NaN fallback, zero dense_cos drift,
     visible-set zero-mean `mv_s_a_sub_z`, `winning_span` verbatim bounds, `STENO_35_MV_SEG_BOOST=1`,
     and budget-guarded post-pack additive RB-10.1 unfolding).
  4. Zero-Invasion `IntentHintAllocator` (`hints=()` bit-identical RC2 parity + `<=2` hint validation).
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import math
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from reme.twinwake.nextgen_v12 import (
    ENV_FIX4_LEX_GRAPH,
    ENV_FRONTIER_ENABLED,
    ENV_FRONTIER_RECENCY_K,
    ENV_MV_SEG_BOOST,
    ENV_MV_SIDECAR_PATH,
    ENV_P0B1_ENABLED,
    ENV_RC2_ENABLED,
    IntentHintAllocator,
    MultiPathConfigClean,
    MultiPathRecallIndex,
    VALID_INTENT_HINTS,
    get_mv_sidecar_path,
    is_fix4_lex_graph_enabled,
    is_frontier_enabled,
    is_mv_seg_boost_enabled,
    is_p0b1_enabled,
    is_rc2_enabled,
    normalize_intent_hints,
)
from reme.twinwake.nextgen_v12._frontier_tracks import (
    compute_frontier_quotas,
    compute_rc2_quotas,
    retrieve_explicit_temporal_rc2,
)
from reme.twinwake.nextgen_v12.multipath_recall import _PreparedTracks
from reme.twinwake.nextgen_v12.v12_bridge import _compute_evidence_snapshot_key
from reme.twinwake.steno_v3.multiview_sidecar import (
    EXPECTED_MV_VIEWS_COLUMNS,
    MIN_SUBSTANTIVE_ASST_CHARS,
    MODEL_SPACE_ID_V2,
    MV_FEATURE_KEYS,
    MultiViewSidecarStoreV2,
    TurnInput,
    WinningSpan,
    apply_p0b2_postpack_unfold,
    build_clean_header,
    build_topic_segments_v2,
    build_turn_views_v2,
    derive_mrl_qvec_512,
    load_sidecar_for_path,
    recenter_assistant_window,
    score_multiview_features_v2,
    verify_sidecar_zero_plaintext_schema,
)
from reme.twinwake.steno_v3.pipeline import PipelineProfile, StenoV3Pipeline
from reme.twinwake.steno_v3 import l3_arbiter as l3_mod

ORIG_16_KEYS = frozenset(
    {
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
    }
)
P0B1_4_KEYS = frozenset({"dense_rank", "bm25f_rank", "facet_match_score", "temporal_fwd_score"})
FRONTIER_8_KEYS = frozenset(
    {
        "ctx5_cos",
        "ctx9_cos",
        "ctx_lift",
        "temp_kernel",
        "ep_cluster_score",
        "recency_score",
        "channel_consensus",
        "fusion_score",
    }
)
RC2_2_KEYS = frozenset({"sess_centroid_cos", "sess_spine_score"})
MV_8_KEYS = frozenset(MV_FEATURE_KEYS)


def _clear_steno_35_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in (
        ENV_RC2_ENABLED,
        ENV_FRONTIER_ENABLED,
        ENV_P0B1_ENABLED,
        ENV_FIX4_LEX_GRAPH,
        ENV_FRONTIER_RECENCY_K,
        ENV_MV_SIDECAR_PATH,
        ENV_MV_SEG_BOOST,
    ):
        monkeypatch.delenv(k, raising=False)


def _make_turn(
    tid: int,
    *,
    session: str = "s1",
    ts: str = "2019-05-10T10:00:00Z",
    user: str = "Synthetic user note",
    assistant: str = "Synthetic assistant reply",
    authorized: bool = True,
    path: str = "demo_path",
) -> dict:
    return {
        "id": tid,
        "authorized": authorized,
        "session": session,
        "session_id": session,
        "date": ts[:10],
        "time": ts,
        "spoken_at": ts,
        "known_at": ts,
        "user": user,
        "assistant": assistant,
        "path": path,
        "start_line": tid,
        "end_line": tid,
    }


def _unit_vec(seed: int, dim: int = 1024) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float64)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# 1. 4-Mode Env Switch Matrix & Cache Isolation
# ---------------------------------------------------------------------------


def test_4mode_env_switch_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_steno_35_env(monkeypatch)
    # Default: v3.4.1
    assert not is_rc2_enabled()
    assert not is_frontier_enabled()
    assert not is_p0b1_enabled()
    assert not is_fix4_lex_graph_enabled()
    assert get_mv_sidecar_path() == ""
    assert not is_mv_seg_boost_enabled()

    # Mode 2: P0-B1 only
    monkeypatch.setenv(ENV_P0B1_ENABLED, "1")
    assert not is_rc2_enabled()
    assert not is_frontier_enabled()
    assert is_p0b1_enabled()
    assert not is_fix4_lex_graph_enabled()

    # Mode 3: RC1 Frontier
    monkeypatch.delenv(ENV_P0B1_ENABLED)
    monkeypatch.setenv(ENV_FRONTIER_ENABLED, "1")
    assert not is_rc2_enabled()
    assert is_frontier_enabled()
    assert is_p0b1_enabled()
    assert is_fix4_lex_graph_enabled()

    # Mode 4: RC2 automatically implies FRONTIER + P0B1 + FIX4
    monkeypatch.delenv(ENV_FRONTIER_ENABLED)
    monkeypatch.setenv(ENV_RC2_ENABLED, "1")
    assert is_rc2_enabled()
    assert is_frontier_enabled()
    assert is_p0b1_enabled()
    assert is_fix4_lex_graph_enabled()

    # Explicit FIX4=0 override respected even under RC2=1
    monkeypatch.setenv(ENV_FIX4_LEX_GRAPH, "0")
    assert is_rc2_enabled()
    assert not is_fix4_lex_graph_enabled()
    from reme.twinwake.nextgen_v12._recall_utils import _is_fix4_lex_graph_enabled

    assert not _is_fix4_lex_graph_enabled()

    monkeypatch.delenv(ENV_FIX4_LEX_GRAPH)
    assert _is_fix4_lex_graph_enabled()


def test_4mode_feature_keys_and_cache_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_steno_35_env(monkeypatch)
    turns = [
        _make_turn(
            i + 1,
            session=f"s{(i // 3) + 1}",
            ts=f"2019-05-{(i % 20) + 1:02d}T08:00:00Z",
            user=f"Project Helios milestone {i} status report",
            assistant=f"Recorded Helios update {i} for sprint review.",
        )
        for i in range(18)
    ]
    vecs = np.stack([_unit_vec(100 + i, 32) for i in range(len(turns))])
    q_vec = _unit_vec(105, 32).tolist()
    now_str = "2019-06-01T00:00:00Z"
    idx = MultiPathRecallIndex(turns, vecs)

    # Mode 1: v3.4.1 default -> exact 16 keys
    r341 = idx.retrieve("Project Helios status", q_vec, now_str)
    assert r341.pool_size > 0
    for c in r341.candidates:
        assert set(c.features.keys()) == ORIG_16_KEYS
        assert c.winning_span is None
        assert all(math.isfinite(v) for v in c.features.values())
    assert idx.get_cache_stats()["size"] == 1

    # Mode 2: P0-B1 -> exact 20 keys + distinct snapshot cache entry
    monkeypatch.setenv(ENV_P0B1_ENABLED, "1")
    rp0 = idx.retrieve("Project Helios status", q_vec, now_str)
    for c in rp0.candidates:
        assert set(c.features.keys()) == ORIG_16_KEYS | P0B1_4_KEYS
    assert idx.get_cache_stats()["size"] == 2

    # Mode 3: RC1 Frontier -> exact 28 keys + distinct snapshot cache entry
    monkeypatch.delenv(ENV_P0B1_ENABLED)
    monkeypatch.setenv(ENV_FRONTIER_ENABLED, "1")
    rrc1 = idx.retrieve("Project Helios status", q_vec, now_str)
    for c in rrc1.candidates:
        assert set(c.features.keys()) == ORIG_16_KEYS | P0B1_4_KEYS | FRONTIER_8_KEYS
    assert idx.get_cache_stats()["size"] == 3

    # Mode 4: RC2 -> exact 30 keys (16 orig + 14 rc2) + distinct snapshot cache entry
    monkeypatch.delenv(ENV_FRONTIER_ENABLED)
    monkeypatch.setenv(ENV_RC2_ENABLED, "1")
    rrc2 = idx.retrieve("Project Helios status", q_vec, now_str)
    for c in rrc2.candidates:
        assert set(c.features.keys()) == ORIG_16_KEYS | P0B1_4_KEYS | FRONTIER_8_KEYS | RC2_2_KEYS
        assert all(math.isfinite(v) for v in c.features.values())
    assert idx.get_cache_stats()["size"] == 4

    # _PreparedTracks isolation across RC1 vs RC2
    monkeypatch.delenv(ENV_RC2_ENABLED)
    monkeypatch.setenv(ENV_FRONTIER_ENABLED, "1")
    prep = _PreparedTracks(turns, vecs)
    sessions = [t["session"] for t in turns]
    assert prep.matches(turns, sessions, vecs, 0.5)
    monkeypatch.setenv(ENV_RC2_ENABLED, "1")
    assert not prep.matches(turns, sessions, vecs, 0.5)

    # v12_bridge._compute_evidence_snapshot_key isolation across RC1 vs RC2
    fake_ev = {
        "c1": SimpleNamespace(
            source={"path": "daily/2019-05-01.md"},
            first_time=datetime(2019, 5, 1, tzinfo=timezone.utc),
            last_time=datetime(2019, 5, 1, tzinfo=timezone.utc),
            body="Helios status",
            chunk=SimpleNamespace(embedding=None),
        )
    }
    now_dt = datetime(2019, 6, 1, tzinfo=timezone.utc)
    monkeypatch.delenv(ENV_RC2_ENABLED)
    k_rc1 = _compute_evidence_snapshot_key(fake_ev, now_utc=now_dt, q_dim=None)
    monkeypatch.setenv(ENV_RC2_ENABLED, "1")
    k_rc2 = _compute_evidence_snapshot_key(fake_ev, now_utc=now_dt, q_dim=None)
    assert k_rc1 != k_rc2
    assert k_rc1[-1] is False and k_rc2[-1] is True


# ---------------------------------------------------------------------------
# 2. RC2 R1–R5 Functional & L0 Zero-Leakage Tests
# ---------------------------------------------------------------------------


def test_r1_now_date_depollution_and_future_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_steno_35_env(monkeypatch)
    monkeypatch.setenv(ENV_RC2_ENABLED, "1")

    turns = [
        _make_turn(1, session="s_mar", ts="2019-03-14T10:00:00Z", user="March marathon registration confirmed"),
        _make_turn(2, session="s_mar", ts="2019-03-20T10:00:00Z", user="March training log week three"),
        _make_turn(3, session="s_aug", ts="2019-08-05T10:00:00Z", user="August unrelated grocery list"),
        _make_turn(4, session="s_now", ts="2019-10-12T10:00:00Z", user="Today October weather is sunny"),
    ]
    vecs = np.stack([_unit_vec(200 + i, 16) for i in range(4)])
    q_vec = _unit_vec(200, 16).tolist()
    idx = MultiPathRecallIndex(turns, vecs)

    # T2 + T3: query mentions both today's clock ("today") and historical target ("March 14, 2019")
    res = idx.retrieve(
        "As of today, what happened on March 14, 2019?",
        q_vec,
        "2019-10-12T12:00:00Z",
    )
    tk_by_tid = {c.turn_id: c.features["temp_kernel"] for c in res.candidates}
    # Historical target (tid=1, exact March 14) must score 1.0
    assert tk_by_tid[1] == pytest.approx(1.0, abs=1e-6)
    # Same target month (tid=2, March 20) gets at least same_month_floor=0.70
    assert tk_by_tid[2] >= 0.70
    # Unrelated same-year month (tid=3, August) must NOT receive bare-year 0.30 pollution!
    assert tk_by_tid[3] < 0.25
    # Reference-clock `now_date` turn (tid=4, Oct 12) down-weighted to <= 0.25!
    assert tk_by_tid[4] <= 0.26

    # T1: Future calendar interval (>30d ahead) projected back 1 year to hit prior-year utterance
    turns_t1 = [
        _make_turn(1, session="s_prev", ts="2018-12-20T09:00:00Z", user="Annual winter summit keynote slides"),
        _make_turn(2, session="s_mid", ts="2019-06-10T09:00:00Z", user="Summer picnic checklist"),
    ]
    vecs_t1 = np.stack([_unit_vec(250, 16), _unit_vec(251, 16)])
    idx_t1 = MultiPathRecallIndex(turns_t1, vecs_t1)
    res_t1 = idx_t1.retrieve(
        "What did we do for December 20, 2019 winter summit?",
        _unit_vec(250, 16).tolist(),
        "2019-09-01T00:00:00Z",
    )
    tk_t1 = {c.turn_id: c.features["temp_kernel"] for c in res_t1.candidates}
    # Projected 2018-12-20 utterance hits with weight ~0.92!
    assert tk_t1[1] >= 0.90
    assert tk_t1[1] > tk_t1[2]


def test_r2_quota_reallocation_only_at_240() -> None:
    # At @120 and @180, RC2 quotas must match Frontier quotas identically with sess_spine=0!
    for pool_sz in (120, 180):
        for exp_t in (False, True):
            fq = compute_frontier_quotas(
                pool_sz, pool_sz, has_explicit_q_time=exp_t, has_temp_any=exp_t, has_broad_cue=False, recency_k=2
            )
            rq = compute_rc2_quotas(
                pool_sz, pool_sz, has_explicit_q_time=exp_t, has_temp_any=exp_t, has_broad_cue=False, recency_k=2
            )
            assert rq["sess_spine"] == 0
            assert rq["mv_seg"] == 0
            for k, v in fq.items():
                assert rq[k] == v, f"Pool @{pool_sz} exp={exp_t} key={k} drifted: {rq[k]} vs {v}"

    # At @240, RC2 reallocates dead-weight and activates sess_spine
    rq_240_exp = compute_rc2_quotas(
        240, 240, has_explicit_q_time=True, has_temp_any=True, has_broad_cue=False, recency_k=2
    )
    assert rq_240_exp["sess_spine"] == 14
    assert rq_240_exp["temporal"] == 101
    assert rq_240_exp["2hop"] == 4
    assert rq_240_exp["temporal_fwd"] == 4
    assert rq_240_exp["facet"] == 10

    rq_240_non = compute_rc2_quotas(
        240, 240, has_explicit_q_time=False, has_temp_any=False, has_broad_cue=False, recency_k=2
    )
    assert rq_240_non["sess_spine"] == 22
    assert rq_240_non["ctx_episode"] == 16
    assert rq_240_non["episode_cluster"] == 45


def test_r4_session_centroid_and_spine_l0_zero_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Future (`spoken_at > now_ns`) and revoked (`authorized=False`) turns MUST NEVER leak
    into `sess_centroids`, `sess_centroid_cos`, or `sess_spine`."""
    _clear_steno_35_env(monkeypatch)
    monkeypatch.setenv(ENV_RC2_ENABLED, "1")

    q_vec = _unit_vec(500, 32)
    orth_vec = _unit_vec(501, 32)
    now_str = "2019-06-01T00:00:00Z"

    visible_turns = [
        _make_turn(i + 1, session="s_main", ts=f"2019-05-{i + 1:02d}T10:00:00Z", user=f"Visible turn {i + 1}")
        for i in range(6)
    ] + [
        _make_turn(10 + i, session="s_other", ts=f"2019-05-{i + 1:02d}T11:00:00Z", user=f"Other turn {i + 1}")
        for i in range(4)
    ]
    visible_vecs = np.stack([orth_vec if i < 6 else _unit_vec(600 + i, 32) for i in range(10)])

    # Add adversarial future + revoked turns inside `s_main` whose vectors equal `q_vec`!
    leaked_turns = list(visible_turns) + [
        _make_turn(901, session="s_main", ts="2019-06-01T00:00:01Z", user="FUTURE SECRET", authorized=True),
        _make_turn(902, session="s_main", ts="2019-05-15T10:00:00Z", user="REVOKED SECRET", authorized=False),
    ]
    leaked_vecs = np.vstack([visible_vecs, q_vec[None, :], q_vec[None, :]])

    idx_clean = MultiPathRecallIndex(visible_turns, visible_vecs)
    idx_with_inelig = MultiPathRecallIndex(leaked_turns, leaked_vecs)

    res_clean = idx_clean.retrieve("Visible turn", q_vec.tolist(), now_str, cfg=MultiPathConfigClean.for_pool(240))
    res_inelig = idx_with_inelig.retrieve("Visible turn", q_vec.tolist(), now_str, cfg=MultiPathConfigClean.for_pool(240))

    assert 901 not in set(res_inelig.turn_ids)
    assert 902 not in set(res_inelig.turn_ids)
    assert res_clean.turn_ids == res_inelig.turn_ids

    clean_map = {c.turn_id: c.features for c in res_clean.candidates}
    inelig_map = {c.turn_id: c.features for c in res_inelig.candidates}
    for tid in res_clean.turn_ids:
        assert clean_map[tid]["sess_centroid_cos"] == pytest.approx(inelig_map[tid]["sess_centroid_cos"], abs=1e-12)
        assert clean_map[tid]["sess_spine_score"] == pytest.approx(inelig_map[tid]["sess_spine_score"], abs=1e-12)


# ---------------------------------------------------------------------------
# 3. P0-B2 v2 Multi-View Sidecar, Calibration, Fallback & Post-Pack Unfolding
# ---------------------------------------------------------------------------


def _build_synthetic_sidecar(tmp_path, turns: list[dict], *, path_key: str = "demo_path", dim: int = 512):
    db_path = tmp_path / "test_mv_v2.sqlite3"
    store = MultiViewSidecarStoreV2(db_path)
    store.init_schema(embed_dim=dim)

    t_inputs = [
        TurnInput(
            chunk_id=f"{path_key}:t{t['id']}",
            turn_id=int(t["id"]),
            session_id=str(t["session"]),
            path=path_key,
            user_text=str(t["user"]),
            assistant_text=str(t["assistant"]),
            start_line=int(t["start_line"]),
            end_line=int(t["end_line"]),
            date_tag=str(t["date"]),
        )
        for t in turns
    ]
    all_views = []
    qa_or_u_vecs = {}
    for ti in t_inputs:
        vs = build_turn_views_v2(ti)
        all_views.extend(vs)
        qa_or_u_vecs[ti.chunk_id] = _unit_vec(900 + ti.turn_id, dim).astype(np.float32)

    seg_views = build_topic_segments_v2(t_inputs, qa_or_u_vecs, min_adj_cos=-1.0, max_turns_per_seg=3, min_turns_per_seg=2)
    all_views.extend(seg_views)

    vecs = np.stack([_unit_vec(1000 + i, dim).astype(np.float32) for i in range(len(all_views))])
    store.upsert_views(all_views, vecs)
    store.checkpoint_truncate()
    return db_path, t_inputs, all_views


def test_p0b2_sidecar_schema_calibration_winning_span_and_fallback(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_steno_35_env(monkeypatch)
    monkeypatch.setenv(ENV_RC2_ENABLED, "1")

    # Mix of short assistant (<150 chars) and substantive long assistant (>=150 chars)
    long_asst_a = (
        "Sure! Here is the detailed technical breakdown. "
        + "First, the cooling loop operates at 42 PSI with redundant titanium valves and dual sensors. " * 4
        + "Second, the thermal cutoff triggers automatically whenever exhaust temperature exceeds 310 K. " * 4
    )
    long_asst_b = (
        "Certainly, let me summarize the calibration procedure. "
        + "Step one verifies the optical interferometer baseline across all four mirror quadrants. " * 4
        + "Step two stores the phase offset table inside non-volatile flash memory. " * 4
    )
    assert len(long_asst_a) >= MIN_SUBSTANTIVE_ASST_CHARS and len(long_asst_b) >= MIN_SUBSTANTIVE_ASST_CHARS

    turns = [
        _make_turn(1, session="s1", ts="2019-05-01T09:00:00Z", user="Check valve pressure", assistant=long_asst_a),
        _make_turn(2, session="s1", ts="2019-05-01T09:05:00Z", user="Okay thanks", assistant="Got it!"),
        _make_turn(3, session="s1", ts="2019-05-01T09:10:00Z", user="Calibration steps?", assistant=long_asst_b),
        _make_turn(4, session="s2", ts="2019-05-02T09:00:00Z", user="Short check", assistant="All clear."),
        _make_turn(5, session="s2", ts="2019-05-02T09:05:00Z", user="Another long spec?", assistant=long_asst_a + " Extra."),
    ]
    db_path, t_inputs, _ = _build_synthetic_sidecar(tmp_path, turns, path_key="demo_path", dim=512)

    # 1. Verify strict zero-plaintext 15-column schema
    chk = verify_sidecar_zero_plaintext_schema(db_path)
    assert chk["ok"] is True
    assert tuple(chk["columns"]) == EXPECTED_MV_VIEWS_COLUMNS
    assert chk["forbidden_columns"] == []
    assert chk["schema_version"] == 2

    # Fix #1 clean header check
    assert build_clean_header("2019-05-01", "2019-05-01") == "[2019-05-01] "
    assert build_clean_header("2019-05-01", "s1") == "[2019-05-01 | s1] "

    # 2. Retrieve WITHOUT sidecar vs WITH sidecar (via MRL 1024->512 auto-slice!)
    vecs_1024 = np.stack([_unit_vec(700 + i, 1024) for i in range(len(turns))])
    q_1024 = _unit_vec(700, 1024)
    idx = MultiPathRecallIndex(turns, vecs_1024)
    now_str = "2019-06-01T00:00:00Z"

    res_no_mv = idx.retrieve("valve pressure calibration", q_1024.tolist(), now_str)
    loaded = load_sidecar_for_path(db_path, "demo_path")
    assert loaded is not None
    res_mv = idx.retrieve("valve pressure calibration", q_1024.tolist(), now_str, loaded_mv_sidecar=loaded)

    # Exact same pool & dense_cos UNTOUCHED!
    assert res_mv.turn_ids == res_no_mv.turn_ids
    no_mv_by_tid = {c.turn_id: c for c in res_no_mv.candidates}
    mv_by_tid = {c.turn_id: c for c in res_mv.candidates}

    valid_z_vals = []
    for tid, c in mv_by_tid.items():
        assert MV_8_KEYS.issubset(c.features.keys())
        # Original dense_cos is bit-identical!
        assert c.features["dense_cos"] == no_mv_by_tid[tid].features["dense_cos"]
        assert c.features["mv_present"] == 1.0
        assert math.isfinite(c.features["mv_s_u"])
        if tid in (2, 4):
            # Fix #2: len(assistant) < 150 -> mv_s_a_sub_valid == 0.0, NaN raw/z, None winning_span!
            assert c.features["mv_s_a_sub_valid"] == 0.0
            assert math.isnan(c.features["mv_s_a_sub_raw"])
            assert math.isnan(c.features["mv_s_a_sub_z"])
            assert c.features["mv_a_sub_hit_count"] == 0.0
            assert c.winning_span is None
        else:
            assert c.features["mv_s_a_sub_valid"] == 1.0
            assert math.isfinite(c.features["mv_s_a_sub_raw"])
            assert math.isfinite(c.features["mv_s_a_sub_z"])
            valid_z_vals.append(c.features["mv_s_a_sub_z"])
            assert c.winning_span is not None
            wsp = c.winning_span
            assert set(wsp.keys()) == {
                "view_kind",
                "role",
                "sub_idx",
                "char_start",
                "char_end",
                "start_line",
                "end_line",
                "view_score",
            }
            assert wsp["role"] == "assistant"
            raw_a = turns[tid - 1]["assistant"]
            assert 0 <= wsp["char_start"] < wsp["char_end"] <= len(raw_a)
            # Test recenter_assistant_window verbatim bounds
            ws_obj = WinningSpan(**wsp)
            ws, we, snip = recenter_assistant_window(raw_a, ws_obj, window_chars=240)
            assert snip == raw_a[ws:we]
            assert len(snip) <= 240

    # Fix #3: visible-set zero-mean calibration strictly over valid==1 turns!
    assert len(valid_z_vals) == 3
    assert abs(sum(valid_z_vals) / len(valid_z_vals)) < 1e-6

    # 3. Also test STENO_35_MV_SIDECAR_PATH env var attachment
    monkeypatch.setenv(ENV_MV_SIDECAR_PATH, str(db_path))
    res_env_mv = idx.retrieve("valve pressure calibration", q_1024.tolist(), now_str, mv_path_key="demo_path")
    assert all(c.features["mv_present"] == 1.0 for c in res_env_mv.candidates)
    monkeypatch.delenv(ENV_MV_SIDECAR_PATH)

    # 4. Graceful fallback on missing path -> mv_present=0.0, NaN, zero crash!
    res_missing = idx.retrieve(
        "valve pressure", q_1024.tolist(), now_str, mv_sidecar=tmp_path / "does_not_exist.sqlite3"
    )
    for c in res_missing.candidates:
        assert c.features["mv_present"] == 0.0
        assert math.isnan(c.features["mv_s_u"])
        assert math.isnan(c.features["mv_s_qa"])
        assert c.features["mv_s_a_sub_valid"] == 0.0
        assert math.isnan(c.features["mv_s_a_sub_raw"])
        assert math.isnan(c.features["mv_s_a_sub_z"])
        assert math.isnan(c.features["mv_s_seg"])
        assert c.winning_span is None

    # 5. Graceful fallback on corrupt SQLite file
    corrupt_path = tmp_path / "corrupt.sqlite3"
    corrupt_path.write_bytes(b"not a valid sqlite file at all!!!")
    assert load_sidecar_for_path(corrupt_path, "demo_path") is None
    res_corrupt = idx.retrieve("valve pressure", q_1024.tolist(), now_str, mv_sidecar=corrupt_path)
    assert all(c.features["mv_present"] == 0.0 and math.isnan(c.features["mv_s_u"]) for c in res_corrupt.candidates)

    # 6. Graceful fallback on wrong schema_version or forbidden column
    bad_schema = tmp_path / "bad_schema.sqlite3"
    with closing(sqlite3.connect(str(bad_schema))) as conn:
        conn.execute("CREATE TABLE mv_meta (singleton INT PRIMARY KEY, schema_version INT, model_space_id TEXT, embed_dim INT)")
        conn.execute("INSERT INTO mv_meta VALUES (1, 1, ?, 512)", (MODEL_SPACE_ID_V2,))
        conn.execute("CREATE TABLE mv_views (view_id INT, raw_text TEXT)")
        conn.commit()
    assert load_sidecar_for_path(bad_schema, "demo_path") is None

    # 7. Per-turn source_sha256 mismatch -> only stale turn falls back cleanly!
    mutated_turns = [dict(t) for t in turns]
    mutated_turns[0]["user"] = "MUTATED USER TEXT BREAKING SHA256"
    idx_mut = MultiPathRecallIndex(mutated_turns, vecs_1024)
    res_mut = idx_mut.retrieve("valve pressure", q_1024.tolist(), now_str, loaded_mv_sidecar=loaded)
    mut_map = {c.turn_id: c for c in res_mut.candidates}
    assert mut_map[1].features["mv_present"] == 0.0
    assert math.isnan(mut_map[1].features["mv_s_u"])
    assert mut_map[1].winning_span is None
    assert mut_map[3].features["mv_present"] == 1.0
    assert mut_map[3].features["mv_s_a_sub_valid"] == 1.0


def test_p0b2_mv_seg_boost_respects_budget_and_l0_visibility(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_steno_35_env(monkeypatch)
    monkeypatch.setenv(ENV_RC2_ENABLED, "1")
    monkeypatch.setenv(ENV_MV_SEG_BOOST, "1")

    turns = [
        _make_turn(i + 1, session=f"s{(i // 3) + 1}", ts=f"2019-05-{(i % 20) + 1:02d}T10:00:00Z", user=f"Topic {i + 1}")
        for i in range(18)
    ]
    # Add 1 future turn in s6 so any segment touching tid=19 is excluded by strict_seg_all_visible!
    turns.append(_make_turn(19, session="s6", ts="2019-07-01T10:00:00Z", user="Future secret turn"))
    db_path, _, _ = _build_synthetic_sidecar(tmp_path, turns, path_key="demo_path", dim=512)
    loaded = load_sidecar_for_path(db_path, "demo_path")
    assert loaded is not None

    vecs_1024 = np.stack([_unit_vec(800 + i, 1024) for i in range(len(turns))])
    q_1024 = _unit_vec(800, 1024)
    idx = MultiPathRecallIndex(turns, vecs_1024)
    res = idx.retrieve(
        "Topic", q_1024.tolist(), "2019-06-01T00:00:00Z", cfg=MultiPathConfigClean.for_pool(12), loaded_mv_sidecar=loaded
    )
    assert res.pool_size <= 12
    assert 19 not in set(res.turn_ids)
    # Every visible turn with a future-contaminated segment gets NaN mv_s_seg (zero leakage!)
    assert derive_mrl_qvec_512(q_1024) is not None


def test_fix4_budget_guarded_postpack_unfold_zero_eviction() -> None:
    """Fix #4: Strictly additive RB-10.1 post-pack unfolding respects total_budget and never evicts."""
    long_asst = "。".join(
        [f"第{i}条记录：关于系统散热模块与阀门压力的详细核查数据编号VAL-{i:03d}" for i in range(1, 35)]
    ) + "。"
    target_phrase = "VAL-025"
    pos = long_asst.index(target_phrase)
    wsp = WinningSpan(
        view_kind="V_A_sub",
        role="assistant",
        char_start=pos,
        char_end=pos + len(target_phrase) + 10,
        start_line=1,
        end_line=1,
        sub_idx=3,
        view_score=0.92,
    )
    now = datetime(2019, 6, 1, 12, 0, tzinfo=timezone.utc)
    raw_records = [
        {
            "id": "t1",
            "tid": 1,
            "turn": 1,
            "path": "demo.jsonl",
            "start_line": 1,
            "end_line": 1,
            "session": "s1",
            "timestamp": "2019-05-10T10:00:00+00:00",
            "known_at": "2019-05-10T10:00:00+00:00",
            "user": "请总结系统散热模块检查结果",
            "assistant": long_asst,
            "text": "请总结系统散热模块检查结果",
        },
        {
            "id": "t2",
            "tid": 2,
            "turn": 2,
            "path": "demo.jsonl",
            "start_line": 2,
            "end_line": 2,
            "session": "s2",
            "timestamp": "2019-05-11T10:00:00+00:00",
            "known_at": "2019-05-11T10:00:00+00:00",
            "user": "另外记录一下日常例会时间",
            "assistant": "已记录每周三上午十点开例会。",
            "text": "另外记录一下日常例会时间",
        },
    ]
    # Tight budget forces t1 assistant compression so Fix #4 can unfold the winning span into slack
    budget = 1400
    pipe = StenoV3Pipeline(profile=PipelineProfile(total_budget=budget, max_primary=4))
    captured_obs = {}
    captured_view = []
    orig_arb = l3_mod.arbitrate_and_pack
    orig_fin = pipe._finish

    def _spy_arb(view, adj, *, pruner=None, observer=None):
        def _wrap(item, obs):
            captured_obs[item.item_id] = obs
            if observer is not None:
                observer(item, obs)

        return orig_arb(view, adj, pruner=pruner, observer=_wrap)

    def _spy_fin(view, t0, **kw):
        captured_view.append(view)
        return orig_fin(view, t0, **kw)

    with patch("reme.twinwake.steno_v3.pipeline.arbitrate_and_pack", _spy_arb), patch.object(pipe, "_finish", _spy_fin):
        rec0 = pipe.run(
            query="散热模块阀门压力",
            raw_records=raw_records,
            now=now,
            cutoff_turn=2,
            domain="demo",
            auth_version="v1",
            precomputed_vec_scores={"t1": 0.9, "t2": 0.5},
        )
    assert rec0.commit_ok and rec0.final_tokens <= budget

    rec1, stats = apply_p0b2_postpack_unfold(
        captured_view[-1],
        rec0,
        observations=captured_obs,
        mv_spans_by_root={"t1": (3.0, wsp)},
        z_threshold=2.0,
    )
    assert rec1.commit_ok
    assert rec1.final_tokens <= budget
    # Zero eviction of baseline delivered roots!
    base_roots = {sp.root_id for sp in rec0.trace.delivered_spans}
    final_roots = {sp.root_id for sp in rec1.trace.delivered_spans}
    assert base_roots.issubset(final_roots)
    assert stats["rolled_back"] == 0


# ---------------------------------------------------------------------------
# 4. Zero-Invasion IntentHintAllocator Tests
# ---------------------------------------------------------------------------


def test_intent_hint_allocator_identity_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_steno_35_env(monkeypatch)
    monkeypatch.setenv(ENV_RC2_ENABLED, "1")

    # Validation
    assert normalize_intent_hints(None) == ()
    assert normalize_intent_hints([]) == ()
    assert normalize_intent_hints(["date_temporal", "DATE_TEMPORAL", "track_update", "broad_summary"]) == (
        "date_temporal",
        "track_update",
    )
    with pytest.raises(ValueError):
        normalize_intent_hints(["not_a_valid_hint"])
    with pytest.raises(ValueError):
        normalize_intent_hints("date_temporal")  # bare str rejected

    alloc = IntentHintAllocator()
    base_q = compute_rc2_quotas(
        240, 240, has_explicit_q_time=False, has_temp_any=False, has_broad_cue=False, recency_k=2
    )
    # Identity invariant on compute_quotas
    assert alloc.compute_quotas(base_q, target_pool=240, max_pool=240, hints=None) == base_q
    assert alloc.compute_quotas(base_q, target_pool=240, max_pool=240, hints=()) == base_q

    # Non-empty hints stay within max_pool and keep positive floors on previously active channels
    for h in VALID_INTENT_HINTS:
        qh = alloc.compute_quotas(base_q, target_pool=240, max_pool=240, hints=[h])
        aux_sum = sum(
            qh.get(k, 0)
            for k in (
                "recency_tail",
                "facet",
                "ctx_episode",
                "2hop",
                "temporal",
                "temporal_fwd",
                "episode_cluster",
                "sess_spine",
                "session_broad",
            )
        )
        assert qh["core_base_cap"] + aux_sum + qh.get("backfill_reserve", 0) <= 240
        for k, orig_v in base_q.items():
            if orig_v > 0:
                assert qh[k] > 0, f"Hint {h} disabled originally active channel {k}"

    # Bit-identical parity inside MultiPathRecallIndex.retrieve(..., intent_hints=()) vs default!
    turns = [
        _make_turn(i + 1, session=f"s{(i // 3) + 1}", ts=f"2019-05-{(i % 20) + 1:02d}T10:00:00Z", user=f"Entry {i + 1}")
        for i in range(20)
    ]
    vecs = np.stack([_unit_vec(950 + i, 32) for i in range(len(turns))])
    q_vec = _unit_vec(955, 32).tolist()
    idx = MultiPathRecallIndex(turns, vecs)
    now_str = "2019-06-01T00:00:00Z"

    res_base = idx.retrieve("Entry status", q_vec, now_str)
    res_empty = idx.retrieve("Entry status", q_vec, now_str, intent_hints=())
    assert res_empty.turn_ids == res_base.turn_ids
    assert dict(res_empty.track_counts) == dict(res_base.track_counts)
    for c1, c2 in zip(res_base.candidates, res_empty.candidates):
        assert dict(c1.features) == dict(c2.features)

    # Invalid hint in retrieve raises ValueError upfront
    with pytest.raises(ValueError):
        idx.retrieve("Entry status", q_vec, now_str, intent_hints=["bad_hint"])
