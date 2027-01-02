"""Unit tests for the Steno 3.5.4 low-score cliff-window fix and within-pool relative prominence gating."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from reme.twinwake.steno_v3 import production_354
from reme.twinwake.steno_v3.contracts import (
    ChannelKind,
    EvidenceItem,
    PipelineProfile,
    SpanRef,
)
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.l2_adjudicator import adjudicate
from reme.twinwake.steno_v3.l4_renderer import ANTI_FABRICATION_CONTRACT, count_tokens
from reme.twinwake.steno_v3.v16_complete import (
    StenoCompleteV16Engine,
    compute_lowscore_pool_prominence,
    is_lowscore_head_prominent,
)


@pytest.fixture(autouse=True)
def _clean_steno_env():
    with patch.dict(os.environ, {"STENO_354_ENABLED": "1"}):
        for name in tuple(os.environ):
            if name.startswith(("STENO_", "REME_STENO_")) and name != "STENO_354_ENABLED":
                del os.environ[name]
        assert production_354.configure_read_defaults()
        yield


def _unit_vec(seed: int, base: np.ndarray | None = None, mix: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=1024).astype(np.float32)
    v /= np.linalg.norm(v)
    if base is not None and mix > 0.0:
        v = mix * base + (1.0 - mix) * v
        v /= np.linalg.norm(v)
    return v


@dataclass(frozen=True)
class _StubPool:
    candidates: tuple[SimpleNamespace, ...]
    turn_ids: tuple[int, ...]


def _build_similar_head_fixture(n_turns: int = 36):
    """Build a synthetic corpus where Top-8 share high cosine similarity while ranks 11..18 are orthogonal.

    Under the pre-fix bug (`search_limit = 8 + 6 = 14`), AdaGReS fallback would evict Top-8 items
    in favor of orthogonal ranks 11..18 whenever `max_primary` was shrunk to 8.
    """
    dt0 = datetime(2026, 3, 1, tzinfo=timezone.utc)
    head_anchor = _unit_vec(101)
    q_vec = head_anchor.copy()

    raw_records = []
    evidence_map = {}
    tid_to_cid = {}
    cands_mp = []
    d2_scores = {}

    for i in range(1, n_turns + 1):
        rid = f"r{i}"
        when = dt0 + timedelta(days=i)
        if i <= 8:
            # Highly similar Top-8 turns (all close to head_anchor)
            vec = _unit_vec(1000 + i, base=head_anchor, mix=0.96)
            user_txt = f"Project Atlas milestone update {i}: budget review item ALPHA_{i} confirmed."
        else:
            # Orthogonal turns at ranks 9..n_turns
            vec = _unit_vec(2000 + i)
            user_txt = f"Unrelated side conversation {i}: weekend weather note BETA_{i}."
        asst_txt = f"Acknowledged note {i}."
        path = f"sessions/s{i}.jsonl"
        raw_records.append(
            {
                "id": rid,
                "tid": i,
                "turn": i,
                "session": f"s{i}",
                "session_id": f"s{i}",
                "path": path,
                "start_line": i,
                "end_line": i,
                "timestamp": when.isoformat(),
                "known_at": when.isoformat(),
                "user": user_txt,
                "assistant": asst_txt,
                "text": user_txt,
                "embedding": vec,
            }
        )
        src = {
            "source_id": rid,
            "path": path,
            "session": f"s{i}",
            "session_id": f"s{i}",
            "turn": i,
            "start_line": i,
            "end_line": i,
            "time": when.isoformat(),
            "utterances": [
                {"speaker": "user", "text": user_txt},
                {"speaker": "assistant", "text": asst_txt},
            ],
        }
        evidence_map[rid] = SimpleNamespace(
            source=src,
            body=user_txt,
            chunk=SimpleNamespace(id=rid, path=path, embedding=vec, metadata={}),
            first_time=when,
            last_time=when,
        )
        tid_to_cid[i] = rid
        cands_mp.append(SimpleNamespace(turn_id=i))
        # Strict descending D2 scores matching r1..rN
        d2_scores[rid] = (100.0 - 0.1 * (i - 1)) if i <= 18 else (0.5 - 0.2 * (i - 18))

    now_dt = dt0 + timedelta(days=n_turns + 1)
    view = build_authorized_view(
        query="What were all the Project Atlas milestone updates?",
        raw_records=raw_records,
        now=now_dt,
        cutoff_turn=n_turns,
        domain="unit_lowscore",
        auth_version="v1",
        profile=PipelineProfile(max_primary=18, dedup_alpha=0.45, dynamic_primary_k=True),
    )
    snap = SimpleNamespace(tid_to_cid=tid_to_cid)
    mp = _StubPool(candidates=tuple(cands_mp), turn_ids=tuple(range(1, n_turns + 1)))
    subquery = {
        "query": view.query,
        "q_vec": q_vec,
        "now": now_dt,
        "pool": (snap, mp),
        "evidence_map": evidence_map,
        "top_k": 18,
        "preserve_last_id": f"r{n_turns}",
    }
    return view, subquery, d2_scores


class _StubV17Reranker:
    def __init__(self, logits_by_rid: dict[str, float]):
        self._logits = dict(logits_by_rid)

    def score_and_prune_candidates(self, query, now, cands, **kwargs):
        out = []
        for it in cands:
            dl = float(self._logits.get(str(it["rid"]), -9.5))
            out.append(
                {
                    **it,
                    "doc_logit": dl,
                    "rank_score": dl,
                    "max_sent_prob": 0.05,
                    "sents": [{"role": "user", "text": str(it.get("user") or "")}],
                    "sent_probs": [0.05],
                    "scored_mask": [True],
                    "was_cut": False,
                }
            )
        out.sort(key=lambda x: (-x["doc_logit"], int(x.get("turn") or 0)))
        return out


# ---------------------------------------------------------------------------
# 1. Layer-2 Prominence Helper Unit Tests (Edge Cases & Guards)
# ---------------------------------------------------------------------------


def test_prominence_flat_floor_no_div_by_zero_and_fail_closed():
    flat = {f"r{i}": -5.0 for i in range(1, 50)}
    st = compute_lowscore_pool_prominence(flat)
    assert st["mad"] == 0.0
    assert st["scale"] == 1.0
    assert st["prom1"] == 0.0 and st["prom3"] == 0.0 and st["z1"] == 0.0
    assert not is_lowscore_head_prominent(flat)


def test_prominence_tiny_empty_and_nonfinite_pools():
    assert not is_lowscore_head_prominent({})
    assert not is_lowscore_head_prominent({"r1": -2.0, "r2": -9.0, "r3": -9.5})
    noisy = {"r1": float("nan"), "r2": float("inf"), "r3": -2.0, "r4": -2.5, "r5": -3.0, **{f"r{i}": -9.5 for i in range(6, 26)}}
    st = compute_lowscore_pool_prominence(noisy)
    assert math.isfinite(st["z1"]) and math.isfinite(st["prom3"])
    assert is_lowscore_head_prominent(noisy)


def test_prominence_short_history_init200_style_and_single_spike_rejection():
    # Short 20-turn flat/mildly-sloped pool (Init200 casual chitchat style)
    short_flat = {f"r{i}": -4.0 - 0.15 * (i - 1) for i in range(1, 21)}
    assert not is_lowscore_head_prominent(short_flat)

    # Single noisy spike at rank 1 with flat tail must NOT defeat 8-slot anti-fabrication cap
    single_spike = {"r1": -1.6, **{f"r{i}": -9.5 for i in range(2, 41)}}
    st = compute_lowscore_pool_prominence(single_spike)
    assert st["prom1"] > 7.0 and st["prom3"] < 3.0
    assert not is_lowscore_head_prominent(single_spike)

    # Genuine multi-item head cluster above deep-negative tail (LME-S style)
    prominent = {
        "r1": -2.2,
        "r2": -2.8,
        "r3": -3.3,
        **{f"r{i}": -9.8 - 0.05 * (i % 5) for i in range(4, 60)},
    }
    assert is_lowscore_head_prominent(prominent)


# ---------------------------------------------------------------------------
# 2. Layer-1 L2 Cliff-Window Unit Tests (Rank 18 and Supersedes-Shifted 19/20)
# ---------------------------------------------------------------------------


def test_l2_adjudicate_preserves_top8_when_cliff_at_18_and_20():
    view, _, _ = _build_similar_head_fixture(n_turns=30)
    shrunk_view = build_authorized_view(
        query=view.query,
        raw_records=[
            {
                "id": r.record_id,
                "turn": r.turn,
                "session": r.session_id,
                "path": r.path,
                "start_line": r.start_line,
                "end_line": r.end_line,
                "timestamp": r.timestamp,
                "known_at": r.known_at,
                "user": r.user_text,
                "assistant": r.assistant_text,
                "text": r.user_text,
                "embedding": r.embedding,
            }
            for r in view.records
        ],
        now=view.now,
        cutoff_turn=30,
        domain="unit_cliff",
        auth_version="v1",
        profile=PipelineProfile(max_primary=8, dedup_alpha=0.45, dynamic_primary_k=False),
    )

    items = [
        EvidenceItem(
            item_id=r.record_id,
            channel=ChannelKind.DIALOGUE,
            span=SpanRef(r.record_id, r.path, r.start_line, r.end_line, r.source_version),
            text=r.user_text,
            user_text=r.user_text,
            assistant_text=r.assistant_text,
            session_id=r.session_id,
            turn=r.turn,
            timestamp=r.timestamp,
            known_at=r.known_at,
            score=0.0,
            embedding=r.embedding,
            supersedes_ids=("r1",) if r.record_id in ("r19", "r20") else (),
        )
        for r in shrunk_view.records
    ]
    # Top-18 handoff cliff (100.0..98.3); r19 & r20 supersede r1 -> monotonicity pushes cliff to rank 20!
    ext_scores = {f"r{i}": (100.0 - 0.1 * (i - 1) if i <= 18 else -2.0 - 0.1 * i) for i in range(1, 31)}

    plan = adjudicate(
        shrunk_view,
        dialogue_items=items,
        verbatim_items=(),
        event_items=(),
        broad_items=(),
        neighbor_items=(),
        recent_items=(),
        external_rank_scores=ext_scores,
    )
    picked_ids = [it.item_id for it in plan.primary_items]
    assert len(picked_ids) == 8
    assert plan.ranking_notes.get("tail_mode") == "hc_mmr"
    assert plan.ranking_notes.get("head_cliff_k") == 20
    # Top-8 after supersedes monotonicity MUST NOT be evicted by orthogonal ranks 11..18!
    assert set(picked_ids) == {"r19", "r20", "r1", "r2", "r3", "r4", "r5", "r6"}


# ---------------------------------------------------------------------------
# 3. End-to-End Engine Tests: Flat 8-Slot, Prominent 18-Slot, Event Restore, L0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("event_restore", ["0", "1"])
def test_e2e_flat_lowscore_keeps_8_slots_and_never_evicts_top8(event_restore):
    os.environ["STENO_EVENT_RESTORE"] = event_restore
    view, subq, d2_scores = _build_similar_head_fixture(n_turns=36)
    flat_logits = {f"r{i}": -3.5 - 0.03 * i for i in range(1, 37)}

    engine = StenoCompleteV16Engine(device="cpu_fallback")
    engine._v17 = _StubV17Reranker(flat_logits)

    with patch("reme.twinwake.steno_v3.v16_complete.get_default_d2_h2_scorer") as d2_mock:
        d2_mock.return_value.score_evidence_map.return_value = d2_scores
        receipt, stats = engine.run_authorized_view(view, [subq], mode="v17_single_view")

    assert receipt.commit_ok
    assert stats["lowscore_regime"] == "lowscore_flat_8"
    assert receipt.final_tokens == count_tokens(receipt.text) <= 4500
    assert receipt.text.endswith(ANTI_FABRICATION_CONTRACT)
    # Lean 8-slot anti-fabrication cap maintained, AND all 8 original Top-8 turns delivered (zero eviction!)
    assert len(receipt.trace.l2_primary_ids) == 8
    assert set(receipt.trace.l2_primary_ids) == {f"r{i}" for i in range(1, 9)}
    delivered_roots = {sp.root_id for sp in receipt.trace.delivered_spans}
    assert {f"r{i}" for i in range(1, 9)} <= delivered_roots
    for i in range(1, 9):
        assert f"ALPHA_{i}" in receipt.text


@pytest.mark.parametrize("event_restore", ["0", "1"])
def test_e2e_prominent_lowscore_keeps_18_slots_without_dynamic_k_bloat(event_restore):
    os.environ["STENO_EVENT_RESTORE"] = event_restore
    view, subq, d2_scores = _build_similar_head_fixture(n_turns=36)
    prom_logits = {
        f"r{i}": (-2.1 - 0.25 * (i - 1) if i <= 6 else -9.8 - 0.05 * (i % 5))
        for i in range(1, 37)
    }

    engine = StenoCompleteV16Engine(device="cpu_fallback")
    engine._v17 = _StubV17Reranker(prom_logits)

    with patch("reme.twinwake.steno_v3.v16_complete.get_default_d2_h2_scorer") as d2_mock:
        d2_mock.return_value.score_evidence_map.return_value = d2_scores
        receipt, stats = engine.run_authorized_view(view, [subq], mode="v17_single_view")

    assert receipt.commit_ok
    assert stats["lowscore_regime"] == "lowscore_prominent_18"
    assert receipt.final_tokens == count_tokens(receipt.text) <= 4500
    assert receipt.text.endswith(ANTI_FABRICATION_CONTRACT)
    # Preserves full Top-18 primary slots (recovers ranks 9..18) while dynamic_primary_k stays OFF (== 18, not 36!)
    assert len(receipt.trace.l2_primary_ids) == 18
    assert set(receipt.trace.l2_primary_ids) == {f"r{i}" for i in range(1, 19)}
    delivered_roots = {sp.root_id for sp in receipt.trace.delivered_spans}
    assert {f"r{i}" for i in range(1, 19)} <= delivered_roots


def test_e2e_lowscore_fail_closed_on_l0_revocation():
    view, subq, d2_scores = _build_similar_head_fixture(n_turns=24)
    flat_logits = {f"r{i}": -4.0 - 0.02 * i for i in range(1, 25)}
    revoked_view = build_authorized_view(
        query=view.query,
        raw_records=[
            {
                "id": r.record_id,
                "turn": r.turn,
                "session": r.session_id,
                "path": r.path,
                "start_line": r.start_line,
                "end_line": r.end_line,
                "timestamp": r.timestamp,
                "known_at": r.known_at,
                "user": r.user_text,
                "assistant": r.assistant_text,
                "text": r.user_text,
                "embedding": r.embedding,
            }
            for r in view.records
        ],
        now=view.now,
        cutoff_turn=24,
        domain="unit_rev",
        auth_version="v1",
        revoked_ids=frozenset({"r4"}),
        profile=view.profile,
    )
    engine = StenoCompleteV16Engine(device="cpu_fallback")
    engine._v17 = _StubV17Reranker(flat_logits)
    with patch("reme.twinwake.steno_v3.v16_complete.get_default_d2_h2_scorer") as d2_mock:
        d2_mock.return_value.score_evidence_map.return_value = d2_scores
        with pytest.raises(PermissionError):
            engine.run_authorized_view(revoked_view, [subq], mode="v17_single_view")
