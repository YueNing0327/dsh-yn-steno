"""Unit tests for Track 3A Quota-Isolated MultiView Sidecar v2 in UnifiedRecallIndex."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from reme.twinwake.nextgen_v12._mv_sidecar_fast import load_sidecar_v2_db
from reme.twinwake.nextgen_v12.unified_recall import UnifiedRecallConfig, UnifiedRecallIndex
from reme.twinwake.steno_v3.multiview_sidecar import (
    MODEL_SPACE_ID_V2,
    MultiViewSidecarStoreV2,
    TurnInput,
    build_turn_views_v2,
)


class TestTrack3UnifiedMVSidecar(unittest.TestCase):
    def test_mv_sidecar_default_off_zero_diff_and_optin_quota_isolation(self) -> None:
        rng = np.random.default_rng(99)
        n = 60
        dim = 1024
        turns = []
        t_inputs = []
        for i in range(n):
            u = f"Short user turn {i} topic_{i % 10}"
            a = (
                f"Assistant response {i}. " + ("Detailed engineering notes about subsystem X. " * 8)
                if i == 55
                else f"Short reply {i}."
            )
            turns.append(
                {
                    "id": i + 1,
                    "session": f"s{i // 10}",
                    "time": f"2026-06-{(i % 20) + 1:02d}T10:00:00Z",
                    "spoken_at": f"2026-06-{(i % 20) + 1:02d}T10:00:00Z",
                    "known_at": f"2026-06-{(i % 20) + 1:02d}T10:00:00Z",
                    "authorized": True,
                    "user": u,
                    "assistant": a,
                }
            )
            t_inputs.append(
                TurnInput(
                    chunk_id=f"t{i+1}",
                    turn_id=i + 1,
                    session_id=f"s{i // 10}",
                    path=f"chat/s{i // 10}.jsonl",
                    user_text=u,
                    assistant_text=a,
                    start_line=i + 1,
                    end_line=i + 1,
                    date_tag="2026-06-01",
                    spoken_at_s=float(i + 1),
                )
            )

        vecs = rng.normal(size=(n, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        qv = rng.normal(size=dim).astype(np.float32)
        qv /= np.linalg.norm(qv)
        q512 = qv[:512].copy()
        q512 /= np.linalg.norm(q512)

        # Build zero-plaintext v2 sidecar where turn 56 (index 55) has a strong assistant sub-chunk match!
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "test_mv_v2.sqlite3"
            store = MultiViewSidecarStoreV2(db_path)
            store.init_schema(model_space_id=MODEL_SPACE_ID_V2, embed_dim=512)
            all_views = []
            all_v_vecs = []
            for ti in t_inputs:
                vs = build_turn_views_v2(ti)
                for v in vs:
                    if ti.turn_id == 56 and v.view_kind in ("V_A", "V_A_sub"):
                        vv = q512.copy()
                    else:
                        vv = rng.normal(size=512).astype(np.float32)
                        vv /= np.linalg.norm(vv)
                    all_views.append(v)
                    all_v_vecs.append(vv)
            store.upsert_views(all_views, np.stack(all_v_vecs, axis=0))

            # Mismatched model_space_id must be rejected cleanly
            bad = load_sidecar_v2_db(db_path, path_key=None, expected_model_space_id="wrong:space:v1")
            self.assertIsNone(bad)

            loaded = load_sidecar_v2_db(db_path, path_key=None, expected_model_space_id=MODEL_SPACE_ID_V2)
            self.assertIsNotNone(loaded)

            idx = UnifiedRecallIndex(turns, vecs)
            cfg = UnifiedRecallConfig(max_pool=30)

            # Default OFF: passing loaded_mv_sidecar is 100% bit-exact zero-diff!
            with patch.dict(os.environ, {"STENO_354_UNIFIED_MV_SIDECAR": "0"}, clear=False):
                r_none = idx.retrieve("subsystem query", qv, "2026-06-25T10:00:00Z", cfg=cfg)
                r_off = idx.retrieve(
                    "subsystem query", qv, "2026-06-25T10:00:00Z", cfg=cfg, loaded_mv_sidecar=loaded
                )
            self.assertEqual(r_none.turn_ids, r_off.turn_ids)
            self.assertEqual(r_none.track_counts, r_off.track_counts)

            # Opt-in ON: quota strictly <= 10% (<= 3 seats for pool=30), exact closure == 30, turn 56 rescued!
            with patch.dict(os.environ, {"STENO_354_UNIFIED_MV_SIDECAR": "1"}, clear=False):
                r_on = idx.retrieve(
                    "subsystem query", qv, "2026-06-25T10:00:00Z", cfg=cfg, loaded_mv_sidecar=loaded
                )
            self.assertEqual(sum(r_on.track_counts.values()), 30)
            self.assertEqual(len(r_on.candidates), 30)
            self.assertLessEqual(r_on.track_counts.get("mv_sidecar", 0), 3)
            self.assertIn(56, r_on.turn_ids)

            # dense_cos MUST remain untouched for shared turns
            d_base = {c.turn_id: c.features["dense_cos"] for c in r_none.candidates}
            d_on = {c.turn_id: c.features["dense_cos"] for c in r_on.candidates}
            for tid in set(d_base) & set(d_on):
                self.assertEqual(d_base[tid], d_on[tid])
            cand56 = next(c for c in r_on.candidates if c.turn_id == 56)
            self.assertEqual(cand56.features["mv_present"], 1.0)
            self.assertIsNotNone(cand56.winning_span)


if __name__ == "__main__":
    unittest.main()
