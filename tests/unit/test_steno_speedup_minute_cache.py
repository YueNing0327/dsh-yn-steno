"""Regression & parity tests for minute-scale timestamps, read-only token/entity caches,
and wall-clock-independent static snapshot reuse in Steno 3.5.3."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from reme.twinwake.nextgen_v12 import _recall_tracks as tracks
from reme.twinwake.nextgen_v12 import _recall_utils as utils
from reme.twinwake.nextgen_v12.multipath_recall import (
    ENV_RC2_ENABLED,
    NS_PER_MINUTE,
    MultiPathConfig,
    MultiPathRecallIndex,
    floor_utc_ns_to_minute,
    parse_exact_utc_ns,
    parse_utc_minute_ns,
    steno_35_mode_override,
    tokenize_lexical,
)
from reme.twinwake.steno_v3.l0_auth import floor_datetime_to_minute


def _turn(tid: int, ts: str, user: str, assistant: str = "", session: str = "s1", authorized: bool = True) -> dict:
    return {
        "id": tid,
        "session": session,
        "session_id": session,
        "date": ts[:10],
        "time": ts,
        "spoken_at": ts,
        "known_at": ts,
        "user": user,
        "assistant": assistant,
        "authorized": authorized,
    }


def test_minute_floor_helpers_discard_seconds_and_subseconds() -> None:
    exact = parse_exact_utc_ns("2026-06-15T10:23:47.987654321Z")
    assert exact is not None
    floored = floor_utc_ns_to_minute(exact)
    assert floored == parse_exact_utc_ns("2026-06-15T10:23:00Z")
    assert floored % NS_PER_MINUTE == 0
    assert parse_utc_minute_ns("2026-06-15T10:23:59.999999999Z") == floored
    assert parse_utc_minute_ns("2026-06-15T10:23:00Z") == floored
    assert parse_utc_minute_ns(None) is None

    dt = datetime(2026, 6, 15, 10, 23, 47, 123456, tzinfo=timezone.utc)
    assert floor_datetime_to_minute(dt) == datetime(2026, 6, 15, 10, 23, 0, 0, tzinfo=timezone.utc)


def test_static_snapshot_reused_across_clock_ticks_without_leaking_future() -> None:
    turns = [
        _turn(1, "2026-05-01T09:00:12Z", "Project Aurora turbine maintenance schedule", "Logged.", session="s1"),
        _turn(2, "2026-05-02T10:15:33Z", "Project Aurora changed to quarterly checks", "Updated.", session="s2"),
        _turn(3, "2026-05-03T12:00:30Z", "Same-minute past turn before 12:00:45", "Ok.", session="s3"),
        _turn(4, "2026-05-03T12:00:46Z", "FUTURE SECRET one second ahead", "Secret.", session="s3"),
        _turn(5, "2026-05-03T12:00:45.000000001Z", "FUTURE SECRET one nanosecond ahead", "Secret.", session="s3"),
    ]
    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    idx = MultiPathRecallIndex(turns, vecs)
    q_vec = [1.0, 0.0, 0.0, 0.0]

    with steno_35_mode_override({ENV_RC2_ENABLED: "1"}):
        # At 12:00:45Z: turns 1, 2, 3 are visible; turns 4 (+1s) and 5 (+1ns) are strictly blocked!
        r0 = idx.retrieve("Project Aurora schedule", q_vec, "2026-05-03T12:00:45Z", cfg=MultiPathConfig.for_pool(12))
        assert set(r0.turn_ids) == {1, 2, 3}
        assert 4 not in r0.turn_ids and 5 not in r0.turn_ids
        assert r0.from_cache_hit is False

        # Advance clock by +15s and +5m (while keeping only turns 1..3 visible via elig_indices or earlier clock):
        # First test advancing clock when NO new turn crosses eligibility (e.g. 12:00:45Z -> 12:00:45.000000000Z vs 12:05:00Z on visible subset):
        idx_vis = MultiPathRecallIndex(turns[:3], vecs[:3])
        a0 = idx_vis.retrieve("Project Aurora schedule", q_vec, "2026-05-03T12:00:45Z", cfg=MultiPathConfig.for_pool(12))
        a1 = idx_vis.retrieve("Project Aurora schedule", q_vec, "2026-05-03T12:01:00Z", cfg=MultiPathConfig.for_pool(12))
        a2 = idx_vis.retrieve("Project Aurora schedule", q_vec, "2026-05-03T12:05:37Z", cfg=MultiPathConfig.for_pool(12))

        assert a0.from_cache_hit is False
        assert a1.from_cache_hit is True
        assert a2.from_cache_hit is True
        assert a0.turn_ids == a1.turn_ids == a2.turn_ids
        assert a1.effective_now_ns == parse_exact_utc_ns("2026-05-03T12:01:00Z")
        assert a2.effective_now_ns == parse_exact_utc_ns("2026-05-03T12:05:37Z")
        stats = idx_vis.get_cache_stats()
        assert stats["size"] == 1
        assert stats["misses"] == 1
        assert stats["hits"] == 2

        # When clock advances past turn 4 & 5, eligibility changes -> cache MUST miss and include turns 4 & 5
        r1 = idx.retrieve("Project Aurora schedule", q_vec, "2026-05-03T12:01:00Z", cfg=MultiPathConfig.for_pool(12))
        assert r1.from_cache_hit is False
        assert set(r1.turn_ids) == {1, 2, 3, 4, 5}


def test_readonly_token_and_entity_caches_cannot_be_mutated() -> None:
    toks1 = tokenize_lexical("Project Helios 北京上海 2026")
    toks1.append("POLLUTED_TOKEN")
    toks2 = tokenize_lexical("Project Helios 北京上海 2026")
    assert "POLLUTED_TOKEN" not in toks2

    sample_turn = {"user": "Project Helios calibration", "assistant": "Verified on 2026-05-01"}
    ents1 = utils._extract_turn_entities(sample_turn)
    ents1["polluted_entity"] = 999.0
    ents2 = utils._extract_turn_entities(sample_turn)
    assert "polluted_entity" not in ents2


@pytest.mark.parametrize("use_np", [True, False])
def test_lazy_bm25f_and_session_broad_exact_parity(monkeypatch: pytest.MonkeyPatch, use_np: bool) -> None:
    monkeypatch.setattr(tracks, "_HAS_NUMPY", use_np)
    monkeypatch.setattr(utils, "_HAS_NUMPY", use_np)
    turns = [
        _turn(1, "2026-05-01T09:00:10Z", "alpha beta 火箭推进", "alpha 记录", session="s1"),
        _turn(2, "2026-05-02T10:00:20Z", "gamma 火箭推进", "delta", session="s2"),
        _turn(3, "2026-05-03T11:00:30Z", "alpha delta", "beta", session="s3"),
    ]
    bm = tracks.FieldedBM25FClean(turns)
    assert bool(bm.postings) is True
    assert "alpha" in bm.postings
    assert "nonexistent_term_xyz" not in bm.postings
    scores = list(bm.score_all("alpha 火箭推进"))
    assert scores[0] > scores[2] > 0.0 and scores[1] > 0.0

    vecs = np.eye(3, dtype=np.float64) if use_np else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    sb = tracks.SessionBroadTrackClean(turns, vecs, ["s1", "s2", "s3"])
    assert sb._sess_bm25_ready is False
    fast_scores = sb._score_session_bm25("alpha 火箭推进")
    assert sb._sess_bm25_ready is False
    _ = sb.sess_postings  # materialize full postings
    assert sb._sess_bm25_ready is True
    full_scores = sb._score_session_bm25("alpha 火箭推进")
    assert fast_scores == pytest.approx(full_scores, abs=1e-12)
