"""Unit tests for Steno 3.5.4 Non-Reranker 3-Track Wave 1 + Frozen RSA Dual-Slot."""
from __future__ import annotations

from datetime import datetime, timezone
import os
import unittest
from unittest.mock import patch

import numpy as np

from reme.twinwake.nextgen_v12 import _frontier_tracks as ft
from reme.twinwake.nextgen_v12.unified_recall import UnifiedRecallConfig, UnifiedRecallIndex
from reme.twinwake.steno_v3.bilingual_temporal import needs_temporal_score_enhance
from reme.twinwake.steno_v3.contracts import (
    AuthorizedRecord,
    AuthorizedView,
    PipelineProfile,
    PruningDecision,
    RsaSlotConfig,
)
from reme.twinwake.steno_v3.due_runtime import DueRequest, DueSnapshotCache
from reme.twinwake.steno_v3.l4_renderer import _count_tokens_cl100k_cached, count_tokens
from reme.twinwake.steno_v3.pipeline import StenoV3Pipeline, build_authorized_view
from reme.twinwake.steno_v3.rsa_slot import apply_rsa_slot
from reme.twinwake.steno_v3.v4_index import build_v4_event_index


def _make_sample_records(n: int = 10) -> list[dict]:
    recs = []
    for i in range(1, n + 1):
        recs.append(
            {
                "id": f"t{i}",
                "path": f"chat/s{(i - 1) // 3 + 1}.md",
                "session": f"s{(i - 1) // 3 + 1}",
                "turn": i,
                "timestamp": f"2026-06-{i:02d}T09:00:00Z",
                "known_at": f"2026-06-{i:02d}T09:00:00Z",
                "authorized": True,
                "user": f"User query turn {i} about project alpha milestone {i}.",
                "assistant": (
                    f"Assistant detailed response for turn {i}. "
                    + " ".join(f"Detail sentence {j} for turn {i}." for j in range(1, 25))
                ),
            }
        )
    return recs


class TestSteno354NonRerankWave1(unittest.TestCase):
    # -------------------------------------------------------------------
    # 1. PruningDecision Hard Choke-Point Contract Tests
    # -------------------------------------------------------------------

    def test_pruning_decision_legacy_zero_diff(self) -> None:
        recs = _make_sample_records(8)
        scores = {f"t{i}": float(10 - i) for i in range(1, 9)}
        pipe = StenoV3Pipeline()
        r_base = pipe.run(
            query="project alpha milestone",
            raw_records=recs,
            now="2026-06-15T10:00:00Z",
            external_rank_scores=scores,
            request_id="req-legacy-check",
        )
        r_leg = pipe.run(
            query="project alpha milestone",
            raw_records=recs,
            now="2026-06-15T10:00:00Z",
            external_rank_scores=scores,
            request_id="req-legacy-check",
            pruning_decision=PruningDecision(mode="legacy"),
        )
        self.assertEqual(r_base.text, r_leg.text)
        self.assertEqual(r_base.final_tokens, r_leg.final_tokens)
        self.assertEqual(r_base.trace.delivered_spans, r_leg.trace.delivered_spans)

    def test_pruning_decision_hard_empty_zero_leak(self) -> None:
        env = {
            "STENO_BALANCED_REFILL": "1",
            "STENO_351_ASSISTANT_GUARD": "residual",
            "STENO_353_RECENT_POLICY": "display",
        }
        with patch.dict(os.environ, env, clear=False):
            recs = _make_sample_records(8)
            scores = {f"t{i}": float(10 - i) for i in range(1, 9)}
            due_req = DueRequest(DueSnapshotCache(), datetime(2026, 6, 15, 10, 0, tzinfo=timezone.utc), "daily")
            due_req.reserved_clues = {"t2": "due today reminder"}
            pipe = StenoV3Pipeline(due_request=due_req)
            rec = pipe.run(
                query="completely unrelated chitchat",
                raw_records=recs,
                now="2026-06-15T10:00:00Z",
                external_rank_scores=scores,
                pruning_decision=PruningDecision(
                    mode="empty",
                    allow_due=False,
                    allow_recent_fallback=False,
                    authority="hard",
                    model_version="vernier-test-v1",
                ),
            )
            self.assertTrue(rec.commit_ok)
            self.assertEqual(rec.final_tokens, 0)
            self.assertEqual(rec.text, "")
            self.assertEqual(rec.trace.delivered_spans, ())
            self.assertTrue(rec.trace.pruning_trace["zero_memory_enforced"])

    def test_pruning_decision_hard_keep_turn_and_span_and_budget(self) -> None:
        env = {
            "STENO_BALANCED_REFILL": "1",
            "STENO_351_ASSISTANT_GUARD": "residual",
            "STENO_353_RECENT_POLICY": "display",
        }
        with patch.dict(os.environ, env, clear=False):
            recs = _make_sample_records(8)
            scores = {f"t{i}": float(10 - i) for i in range(1, 9)}
            pipe = StenoV3Pipeline()

            # Turn-level keep allowlist: only t3 and t5 allowed; no refill/recent backfill
            rec_turn = pipe.run(
                query="milestone 3 and 5",
                raw_records=recs,
                now="2026-06-15T10:00:00Z",
                external_rank_scores=scores,
                pruning_decision=PruningDecision(
                    mode="keep",
                    keep={"t3": None, "t5": None},
                    max_tokens=900,
                    allow_due=False,
                    allow_recent_fallback=False,
                    authority="hard",
                ),
            )
            delivered_ids = {sp.item_id for sp in rec_turn.trace.delivered_spans}
            self.assertEqual(delivered_ids, {"t3", "t5"})
            self.assertLessEqual(rec_turn.final_tokens, 900)

            # Span-level keep allowlist (Provence): lock exact slice of t2, forbid re-expansion
            rec_span = pipe.run(
                query="milestone 2",
                raw_records=recs,
                now="2026-06-15T10:00:00Z",
                external_rank_scores=scores,
                pruning_decision=PruningDecision(
                    mode="keep",
                    keep={"t2": ((0, 28),)},
                    allow_due=False,
                    allow_recent_fallback=False,
                    authority="hard",
                ),
            )
            self.assertEqual({sp.item_id for sp in rec_span.trace.delivered_spans}, {"t2"})
            self.assertNotIn("Detail sentence 20", rec_span.text)
            self.assertEqual(rec_span.trace.pruning_trace["span_locked_items"], 1)

    def test_pruning_decision_error_state_and_version_mismatch(self) -> None:
        recs = _make_sample_records(6)
        scores = {f"t{i}": float(10 - i) for i in range(1, 7)}
        pipe = StenoV3Pipeline()

        # error_state must NOT silently collapse into empty
        rec_err = pipe.run(
            query="project alpha",
            raw_records=recs,
            now="2026-06-15T10:00:00Z",
            external_rank_scores=scores,
            pruning_decision=PruningDecision(mode="empty", error_state="model_timeout"),
        )
        self.assertGreater(rec_err.final_tokens, 0)
        self.assertTrue(rec_err.trace.pruning_trace.get("fallback_to_legacy_on_error"))

        # candidate_version mismatch must fail closed with ValueError
        with self.assertRaisesRegex(ValueError, "candidate_version mismatch"):
            pipe.run(
                query="project alpha",
                raw_records=recs,
                now="2026-06-15T10:00:00Z",
                external_rank_scores=scores,
                pruning_decision=PruningDecision(mode="empty", candidate_version="snap-v1"),
                expected_candidate_version="snap-v2",
            )

    # -------------------------------------------------------------------
    # 2. RSA Dual-Slot (Slot 1 Dedup + Slot 2 Pre-Shortlist & Post-Score)
    # -------------------------------------------------------------------

    def test_rsa_slot_pre_shortlist_dehubbing_and_head_lock(self) -> None:
        rng = np.random.default_rng(42)
        dim = 64
        q = np.zeros(dim, dtype=np.float32)
        q[0] = 1.0
        q[1] = 0.6
        q /= np.linalg.norm(q)

        # 40 candidates: top 6 head, 18 identical hub clones (#7..#24), 16 orthogonal rare docs (#25..#40)
        ids = [f"d{i}" for i in range(40)]
        vecs: dict[str, np.ndarray] = {}
        base_scores: dict[str, float] = {}
        hub_dir = np.zeros(dim, dtype=np.float32)
        hub_dir[0] = 1.0
        for i, rid in enumerate(ids):
            if i < 6:
                v = q + 0.05 * rng.normal(size=dim).astype(np.float32)
            elif i < 24:
                v = hub_dir + 0.01 * rng.normal(size=dim).astype(np.float32)
            else:
                v = np.zeros(dim, dtype=np.float32)
                v[0] = 0.45
                v[1] = 0.70
                v[2 + (i - 24)] = 0.55
            v /= np.linalg.norm(v)
            vecs[rid] = v
            base_scores[rid] = 1.0 - 0.01 * i

        # Disabled = exact no-op
        ord_off, _sc_off, tr_off = apply_rsa_slot(
            ids, base_scores, q_vec=q, vectors_by_id=vecs, cfg=RsaSlotConfig(enabled=False)
        )
        self.assertEqual(ord_off, ids)
        self.assertFalse(tr_off["triggered"])

        # Enabled pre_shortlist locks Top-6 and elevates non-hub distinct facets in tail
        cfg_on = RsaSlotConfig(enabled=True, stage="pre_shortlist", shortlist_k=16, lock_head_k=6, rsa_weight=0.8)
        ord_on, sc_on, tr_on = apply_rsa_slot(ids, base_scores, q_vec=q, vectors_by_id=vecs, cfg=cfg_on)
        self.assertTrue(tr_on["triggered"])
        self.assertEqual(tr_on["head_retained_rate"], 1.0)
        self.assertEqual(ord_on[:6], ids[:6])
        self.assertGreater(tr_on["shortlist_churn_cnt"], 0)
        self.assertGreater(min(sc_on[r] for r in ord_on[:6]), max(sc_on[r] for r in ord_on[6:]))

    def test_unified_recall_dedup_l1_rsa_weight_preserves_slot1_features(self) -> None:
        rng = np.random.default_rng(7)
        n = 30
        dim = 32
        turns = [
            {
                "id": i + 1,
                "session": f"s{i // 5}",
                "time": f"2026-06-{(i % 20) + 1:02d}T10:00:00Z",
                "spoken_at": f"2026-06-{(i % 20) + 1:02d}T10:00:00Z",
                "known_at": f"2026-06-{(i % 20) + 1:02d}T10:00:00Z",
                "authorized": True,
                "user": f"Topic item {i} discussion about alpha{i % 4} beta{i % 3}",
                "assistant": f"Detailed reply {i} covering alpha{i % 4} implementation details.",
            }
            for i in range(n)
        ]
        vecs = rng.normal(size=(n, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        qv = vecs[3] + 0.1 * vecs[8]
        qv /= np.linalg.norm(qv)

        idx = UnifiedRecallIndex(turns, vecs)
        res_base = idx.retrieve("alpha3 beta0", qv, "2026-06-25T10:00:00Z", cfg=UnifiedRecallConfig(max_pool=20))
        res_dedup = idx.retrieve(
            "alpha3 beta0",
            qv,
            "2026-06-25T10:00:00Z",
            cfg=UnifiedRecallConfig(max_pool=20, dedup_l1_rsa_weight=True),
        )
        # Slot 1 features MUST remain identical on every common turn
        f_base = {c.turn_id: c.features for c in res_base.candidates}
        f_dedup = {c.turn_id: c.features for c in res_dedup.candidates}
        self.assertEqual(set(f_base.keys()), set(f_dedup.keys()))
        for tid in f_base:
            self.assertEqual(f_base[tid]["sem_rsa_z"], f_dedup[tid]["sem_rsa_z"])
            self.assertEqual(f_base[tid]["sem_rsa_score"], f_dedup[tid]["sem_rsa_score"])
            self.assertEqual(f_base[tid]["sem_rsa_lift"], f_dedup[tid]["sem_rsa_lift"])
            self.assertEqual(f_base[tid]["in_rsa_top80"], f_dedup[tid]["in_rsa_top80"])
        diffs = [abs(f_base[tid]["fusion_score"] - f_dedup[tid]["fusion_score"]) for tid in f_base]
        self.assertGreater(max(diffs), 0.0)

        with patch.dict(os.environ, {"STENO_354_RSA_SLOT": "1", "STENO_354_RSA_SLOT_DEDUP_L1": "1"}, clear=False):
            res_env = idx.retrieve("alpha3 beta0", qv, "2026-06-25T10:00:00Z", cfg=UnifiedRecallConfig(max_pool=20))
            self.assertEqual(res_env.turn_ids, res_dedup.turn_ids)

    # -------------------------------------------------------------------
    # 3. Track 1 Zero-Diff Speedups (SnapshotEpisodeAux Cache, count_tokens, temporal precheck)
    # -------------------------------------------------------------------

    def test_snapshot_episode_aux_cache_exact_zero_drift(self) -> None:
        rng = np.random.default_rng(123)
        n = 48
        dim = 32
        turns = [
            {"id": i + 1, "session": f"s{i // 8}", "time": f"2026-06-{(i % 20) + 1:02d}T10:00:00Z"}
            for i in range(n)
        ]
        sessions = [t["session"] for t in turns]
        tids = [t["id"] for t in turns]
        vecs = rng.normal(size=(n, dim)).astype(np.float32)

        with ft._SESS_EPISODE_CACHE_LOCK:
            ft._SESS_EPISODE_CACHE.clear()
        aux_cold = ft.SnapshotEpisodeAux(turns, sessions, tids, vecs, has_dense_vecs=True)
        aux_warm = ft.SnapshotEpisodeAux(turns, sessions, tids, vecs, has_dense_vecs=True)

        self.assertTrue(np.array_equal(aux_cold.ctx5_w, aux_warm.ctx5_w))
        self.assertTrue(np.array_equal(aux_cold.ctx9_w, aux_warm.ctx9_w))
        for d in ft._ADJ_DS:
            self.assertTrue(np.array_equal(aux_cold.adj_cos[d], aux_warm.adj_cos[d]))
        self.assertTrue(np.array_equal(aux_cold.get_session_aux().centroids, aux_warm.get_session_aux().centroids))

    def test_count_tokens_lru_and_temporal_precheck(self) -> None:
        _count_tokens_cl100k_cached.cache_clear()
        s = "Hello Steno 3.5.4 token counter test 测试文本 12345"
        c1 = count_tokens(s)
        c2 = count_tokens(s)
        self.assertEqual(c1, c2)
        self.assertGreater(c1, 0)
        self.assertGreaterEqual(_count_tokens_cl100k_cached.cache_info().hits, 1)
        long_s = "abc " * 3000
        self.assertGreater(count_tokens(long_s), 2000)

        now = datetime(2026, 6, 15, 10, 0, tzinfo=timezone.utc)
        self.assertFalse(needs_temporal_score_enhance("what is my favorite color?", now))
        self.assertTrue(needs_temporal_score_enhance("what did we plan 3 days ago?", now))
        self.assertTrue(needs_temporal_score_enhance("put these trips in chronological order", now))
        self.assertTrue(needs_temporal_score_enhance("3周前说的计划进展如何", now))

    # -------------------------------------------------------------------
    # 4. Track 2 STENO_354_DUE_V4_SHIELD Precision Cleanup Tests
    # -------------------------------------------------------------------

    def test_due_v4_shield_blocks_contradicted_legacy_and_pairs_latest_earliest(self) -> None:
        raw_recs = [
            {
                "id": "d1",
                "path": "chat/s1.md",
                "turn": 1,
                "session": "s1",
                "timestamp": "2026-06-01T09:00:00Z",
                "known_at": "2026-06-01T09:00:00Z",
                "authorized": True,
                "user": "We need to submit the quarterly tax report on 2026-06-15.",
                "assistant": "Noted: tax report due 2026-06-15.",
            },
            {
                "id": "d2",
                "path": "chat/s1.md",
                "turn": 2,
                "session": "s1",
                "timestamp": "2026-06-05T09:00:00Z",
                "known_at": "2026-06-05T09:00:00Z",
                "authorized": True,
                "user": "Confirmed: tax report deadline is still 2026-06-15.",
                "assistant": "Got it.",
            },
            {
                "id": "d3",
                "path": "chat/s1.md",
                "turn": 3,
                "session": "s1",
                "timestamp": "2026-06-02T09:00:00Z",
                "known_at": "2026-06-02T09:00:00Z",
                "authorized": True,
                "user": "Doctor appointment on 2026-06-15? Actually let us move it to 2026-06-20.",
                "assistant": "Booked for 2026-06-20.",
            },
            {
                "id": "n_tax_1",
                "path": "notes/v4.md",
                "turn": 1,
                "session": "s1",
                "timestamp": "2026-06-01T09:01:00Z",
                "known_at": "2026-06-01T09:01:00Z",
                "authorized": True,
                "text": '{"ev":"tax_report","op":"new","due":{"d":"2026-06-15","s":"active"},"ot":[1],"publish_seq":1}',
                "extra": {
                    "ev": "tax_report",
                    "op": "new",
                    "due": {"d": "2026-06-15", "s": "active"},
                    "ot": [1],
                    "publish_seq": 1,
                    "_note_body": True,
                },
            },
            {
                "id": "n_tax_2",
                "path": "notes/v4.md",
                "turn": 2,
                "session": "s1",
                "timestamp": "2026-06-05T09:01:00Z",
                "known_at": "2026-06-05T09:01:00Z",
                "authorized": True,
                "text": '{"ev":"tax_report","op":"confirm","due":{"d":"2026-06-15","s":"active"},"ot":[2],"publish_seq":2}',
                "extra": {
                    "ev": "tax_report",
                    "op": "confirm",
                    "due": {"d": "2026-06-15", "s": "active"},
                    "ot": [2],
                    "publish_seq": 2,
                    "_note_body": True,
                },
            },
            {
                "id": "n_doc_1",
                "path": "notes/v4.md",
                "turn": 3,
                "session": "s1",
                "timestamp": "2026-06-02T09:01:00Z",
                "known_at": "2026-06-02T09:01:00Z",
                "authorized": True,
                "text": '{"ev":"doctor_appt","op":"new","due":{"d":"2026-06-20","s":"active"},"ot":[3],"publish_seq":3}',
                "extra": {
                    "ev": "doctor_appt",
                    "op": "new",
                    "due": {"d": "2026-06-20", "s": "active"},
                    "ot": [3],
                    "publish_seq": 3,
                    "_note_body": True,
                },
            },
        ]
        now_dt = datetime(2026, 6, 15, 8, 0, tzinfo=timezone.utc)
        env = {
            "STENO_354_UNIFIED_INDEX": "1",
            "STENO_353_V4_DUE_INDEX": "1",
            "STENO_354_DUE_V4_SHIELD": "1",
        }
        with patch.dict(os.environ, env, clear=False):
            view = build_authorized_view(
                query="What is due today?",
                raw_records=raw_recs,
                now=now_dt,
                cutoff_turn=10,
                profile=PipelineProfile(),
                request_id="req-due-shield",
            )
            v4_idx = build_v4_event_index(view, now_dt=now_dt)
            self.assertIn("d3", v4_idx.other_day_due_ids)
            due_req = DueRequest(DueSnapshotCache(), now_dt, "daily")
            _v2, _s2 = due_req.apply(view, "What is due today?", {"d1": 0.5, "d2": 0.4, "d3": 0.6}, {}, v4_idx=v4_idx)
            clues = due_req.reserved_clues
            self.assertNotIn("d3", clues)
            self.assertIn("d2", clues)
            self.assertIn("d1", clues)
            self.assertNotIn("n_tax_1", clues)
            self.assertNotIn("n_tax_2", clues)

    # -------------------------------------------------------------------
    # 5. Track 1 STENO_354_P2_SLIM Opt-In Test
    # -------------------------------------------------------------------

    def test_p2_slim_env_default_off_and_optin_runs(self) -> None:
        recs = _make_sample_records(12)
        scores = {f"t{i}": float(20 - i) for i in range(1, 13)}
        pipe = StenoV3Pipeline()
        with patch.dict(os.environ, {"STENO_354_P2_SLIM": "0"}, clear=False):
            r_off = pipe.run(
                query="project alpha milestone",
                raw_records=recs,
                now="2026-06-20T10:00:00Z",
                external_rank_scores=scores,
                request_id="req-p2-slim",
            )
        with patch.dict(os.environ, {"STENO_354_P2_SLIM": "1"}, clear=False):
            r_on = pipe.run(
                query="project alpha milestone",
                raw_records=recs,
                now="2026-06-20T10:00:00Z",
                external_rank_scores=scores,
                request_id="req-p2-slim",
            )
        self.assertTrue(r_off.commit_ok)
        self.assertTrue(r_on.commit_ok)
        self.assertLessEqual(r_on.final_tokens, 4500)


if __name__ == "__main__":
    unittest.main()
