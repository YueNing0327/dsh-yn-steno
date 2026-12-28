"""Minimal regression tests for 3.5.1 write-side audit fixes: F7, F5, F1."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from reme.core.context import RuntimeContext
from reme.direct.steps import DirectAutoMemoryStep
from reme.direct.store import (
    LockedDirectWorkQueue,
    RemeDirectIngestEngine,
    RemeDirectMemoryStore,
)


def _new_receipt(item: str, text: str) -> str:
    return json.dumps(
        [
            {
                "item": item,
                "text": text,
                "target": [None],
                "op": ["new"],
                "src": [["u"]],
            }
        ],
        ensure_ascii=False,
    )


class TestDirectAuditF7F5F1(unittest.TestCase):
    def _new_env(self, tmp: str):
        ws = Path(tmp)
        store = RemeDirectMemoryStore(ws, space_id="audit-test")
        queue = LockedDirectWorkQueue(store)
        engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=True)
        return ws, store, queue, engine

    def test_f7_cross_session_first_turn_receives_prior_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, queue, engine = self._new_env(tmp)
            # Session 1, turn 1 commits a record with publish_seq=1
            res1 = engine.ingest_messages(
                session_id="sess_a",
                messages=[
                    {
                        "id": "m1",
                        "role": "user",
                        "content": "Orchid launch code is AZURE817",
                        "created_at": "2026-05-01T09:00:00+00:00",
                    }
                ],
                mode="synthetic",
                receipts={"m1": _new_receipt("Orchid launch code", "Orchid launch code is AZURE817.")},
            )
            self.assertTrue(res1["ok"], res1)
            self.assertEqual(len(res1["committed_records"]), 1)

            # Session 2, turn 1 (local turn_seq == 1) must still receive prior candidate from sess_a
            res2 = engine.ingest_messages(
                session_id="sess_b",
                messages=[
                    {
                        "id": "m2",
                        "role": "user",
                        "content": "Update Orchid launch code to RUBY932",
                        "created_at": "2026-05-02T09:00:00+00:00",
                    }
                ],
                mode="queue_only",
            )
            self.assertTrue(res2["ok"], res2)
            order_id = res2["enqueued_orders"][0]["order_id"]
            order = queue.get_order(order_id)
            self.assertIsNotNone(order)
            history = order["payload"]["history"]
            self.assertEqual(len(history), 1)
            self.assertIn("AZURE817", history[0][3])

    def test_f1_inline_revoked_propagates_and_blocks_pending_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, store, queue, engine = self._new_env(tmp)
            # 1) Queue an order and verify pending commit gets blocked after inline revoked=True
            q_res = engine.ingest_messages(
                session_id="audit",
                messages=[
                    {
                        "id": "m_pending",
                        "role": "user",
                        "content": "Temporary token TEMP111",
                        "created_at": "2026-05-01T09:00:00+00:00",
                    }
                ],
                mode="queue_only",
            )
            order_id = q_res["enqueued_orders"][0]["order_id"]

            # Re-submit same message with inline revoked=True
            engine.ingest_messages(
                session_id="audit",
                messages=[
                    {
                        "id": "m_pending",
                        "role": "user",
                        "content": "Temporary token TEMP111",
                        "created_at": "2026-05-01T09:00:00+00:00",
                        "revoked": True,
                    }
                ],
                mode="queue_only",
            )
            submit = queue.submit_receipt(
                order_id,
                _new_receipt("Temporary token", "Temporary token TEMP111."),
            )
            self.assertFalse(submit["ok"])

            # 2) Already committed record must be revoked when same msg_id is re-submitted with revoked=True
            c_res = engine.ingest_messages(
                session_id="audit2",
                messages=[
                    {
                        "id": "m_live",
                        "role": "user",
                        "content": "Orchid launch code AZURE817",
                        "created_at": "2026-05-01T10:00:00+00:00",
                    }
                ],
                mode="synthetic",
                receipts={"m_live": _new_receipt("Orchid launch code", "Orchid launch code AZURE817.")},
            )
            self.assertTrue(c_res["ok"], c_res)
            rec_id = c_res["committed_records"][0]["record_id"]

            rev_res = engine.ingest_messages(
                session_id="audit2",
                messages=[
                    {
                        "id": "m_live",
                        "role": "user",
                        "content": "Orchid launch code AZURE817",
                        "created_at": "2026-05-01T10:00:00+00:00",
                        "revoked": True,
                    }
                ],
                mode="queue_only",
            )
            self.assertIn(rec_id, rev_res["revoked_records"])
            recs = {r.record_id: r for r in store.load_records()}
            self.assertTrue(recs[rec_id].revoked)
            self.assertEqual(recs[rec_id].status, "revoked")

    def test_f5_revoke_only_auto_memory_triggers_index_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws, _, _, engine = self._new_env(tmp)
            res = engine.ingest_messages(
                session_id="audit",
                messages=[
                    {
                        "id": "m1",
                        "role": "user",
                        "content": "Orchid launch code AZURE817",
                        "created_at": "2026-05-01T09:00:00+00:00",
                    }
                ],
                mode="synthetic",
                receipts={"m1": _new_receipt("Orchid launch code", "Orchid launch code AZURE817.")},
            )
            self.assertTrue(res["ok"], res)

            app_cfg = SimpleNamespace(
                workspace_dir=str(ws),
                language="",
                timezone="UTC",
                session_dir="session",
                daily_dir="daily",
                digest_dir="digest",
                metadata_dir="metadata",
            )
            step = DirectAutoMemoryStep(app_context=SimpleNamespace(app_config=app_cfg, metadata={}))
            step.context = RuntimeContext(
                session_id="audit",
                messages=[],
                revoked_ids=["m1"],
                mode="queue_only",
            )
            with patch("reme.direct.steps._refresh_reme_index", new=AsyncMock()) as mock_refresh:
                resp = asyncio.run(step.execute())
                self.assertTrue(resp.success, resp.answer)
                self.assertTrue(resp.metadata.get("revoked_records"))
                mock_refresh.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
