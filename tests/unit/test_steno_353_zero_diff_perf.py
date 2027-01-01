"""Unit tests verifying 0-diff parity for Steno 3.5.3 read-path CPU optimizations."""
from __future__ import annotations

from datetime import datetime, timezone
import os
import unittest
from unittest.mock import patch

import numpy as np

from reme.twinwake.nextgen_v12 import _frontier_tracks as ft
from reme.twinwake.steno_v3.bilingual_temporal import (
    enhance_external_scores,
    needs_temporal_score_enhance,
)
from reme.twinwake.steno_v3.l4_renderer import _count_tokens_cl100k_cached, count_tokens
from reme.twinwake.steno_v3.pipeline import StenoV3Pipeline


class TestSteno353ZeroDiffPerf(unittest.TestCase):
    def test_count_tokens_lru_exact_and_long_bypass(self) -> None:
        _count_tokens_cl100k_cached.cache_clear()
        sample = "Steno 3.5.3 token cache check 测试内容 2027-01-01"
        c1 = count_tokens(sample)
        c2 = count_tokens(sample)
        self.assertEqual(c1, c2)
        self.assertGreater(c1, 0)
        self.assertGreaterEqual(_count_tokens_cl100k_cached.cache_info().hits, 1)
        long_text = "token " * 3000
        self.assertGreater(count_tokens(long_text), 2000)

    def test_needs_temporal_score_enhance_matches_noop_behavior(self) -> None:
        now = datetime(2026, 6, 15, 10, 0, tzinfo=timezone.utc)
        recs = [
            {
                "id": "t1",
                "timestamp": "2026-06-10T09:00:00Z",
                "session": "s1",
                "user": "We discussed color preferences.",
                "assistant": "Noted blue.",
                "text": "We discussed color preferences.",
            }
        ]
        base_scores = {"t1": 0.9}
        for q in ("what is my favorite color?", "how does nginx reload work?", "我的咖啡偏好是什么"):
            self.assertFalse(needs_temporal_score_enhance(q, now))
            out_scores, meta = enhance_external_scores(
                query=q, records=recs, vec_scores=base_scores, base_ext_scores=base_scores, now_dt=now
            )
            self.assertEqual(out_scores, base_scores)
            self.assertIsNone(meta.get("date_window_note"))
        self.assertTrue(needs_temporal_score_enhance("what did we plan 3 days ago?", now))
        self.assertTrue(needs_temporal_score_enhance("put these trips in chronological order", now))
        self.assertTrue(needs_temporal_score_enhance("3周前说的计划进展如何", now))

    def test_snapshot_episode_aux_per_session_cache_bit_exact(self) -> None:
        rng = np.random.default_rng(2027)
        n = 48
        dim = 32
        turns = [
            {"id": i + 1, "session": f"s{i // 8}", "spoken_at": f"2026-06-{(i % 20) + 1:02d}T10:00:00Z"}
            for i in range(n)
        ]
        sessions = [t["session"] for t in turns]
        tids = [t["id"] for t in turns]
        vecs = rng.normal(size=(n, dim)).astype(np.float32)

        with ft._SESS_EPISODE_CACHE_LOCK:
            ft._SESS_EPISODE_CACHE.clear()
        aux_cold = ft.SnapshotEpisodeAux(turns, sessions, tids, vecs, has_dense_vecs=True)
        aux_warm = ft.SnapshotEpisodeAux(turns, sessions, tids, vecs, has_dense_vecs=True)

        self.assertTrue(np.array_equal(aux_cold.ctx5_idx, aux_warm.ctx5_idx))
        self.assertTrue(np.array_equal(aux_cold.ctx5_w, aux_warm.ctx5_w))
        self.assertTrue(np.array_equal(aux_cold.ctx9_idx, aux_warm.ctx9_idx))
        self.assertTrue(np.array_equal(aux_cold.ctx9_w, aux_warm.ctx9_w))
        for d in ft._ADJ_DS:
            self.assertTrue(np.array_equal(aux_cold.adj_cos[d], aux_warm.adj_cos[d]))
        # Cross-check cached gather weights against uncached reference helper
        ref_idx5, ref_w5 = aux_warm._build_ctx_gather(radius=2, sigma=1.4)
        ref_idx9, ref_w9 = aux_warm._build_ctx_gather(radius=4, sigma=2.5)
        self.assertTrue(np.array_equal(ref_idx5, aux_warm.ctx5_idx))
        self.assertTrue(np.allclose(ref_w5, aux_warm.ctx5_w, atol=1e-6, rtol=0.0))
        self.assertTrue(np.array_equal(ref_idx9, aux_warm.ctx9_idx))
        self.assertTrue(np.allclose(ref_w9, aux_warm.ctx9_w, atol=1e-6, rtol=0.0))

    def test_draft_bpe_default_on_zero_diff_vs_off(self) -> None:
        recs = [
            {
                "id": f"t{i}",
                "path": f"chat/s{i // 3}.md",
                "session": f"s{i // 3}",
                "turn": i,
                "timestamp": f"2026-06-{i:02d}T09:00:00Z",
                "known_at": f"2026-06-{i:02d}T09:00:00Z",
                "authorized": True,
                "user": f"Turn {i} milestone check.",
                "assistant": f"Detailed reply {i}. " + ("Extra context sentence. " * 20),
            }
            for i in range(1, 10)
        ]
        scores = {f"t{i}": float(10 - i) for i in range(1, 10)}
        pipe = StenoV3Pipeline()
        with patch.dict(os.environ, {"STENO_353_DRAFT_BPE": "0"}, clear=False):
            r_off = pipe.run(
                query="milestone check",
                raw_records=recs,
                now="2026-06-20T10:00:00Z",
                external_rank_scores=scores,
                request_id="req-draft-bpe",
            )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STENO_353_DRAFT_BPE", None)
            r_default = pipe.run(
                query="milestone check",
                raw_records=recs,
                now="2026-06-20T10:00:00Z",
                external_rank_scores=scores,
                request_id="req-draft-bpe",
            )
        self.assertEqual(r_off.text, r_default.text)
        self.assertEqual(r_off.final_tokens, r_default.final_tokens)
        self.assertEqual(r_off.trace.delivered_spans, r_default.trace.delivered_spans)


if __name__ == "__main__":
    unittest.main()
