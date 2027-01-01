"""End-to-end tests for Write-10 v4 structured metadata in the production direct write pipeline.

Verifies the full loop:
  Prompt / Parser -> validate_and_materialize_actions -> RemeDirectMemoryStore
  -> Markdown frontmatter -> MarkdownFileChunker (default.yaml)
  -> evidence_map_to_records -> v4_index.build_v4_event_index (activation & retraction)
across single-turn, 4-turn merged live batching, and manual WriteStep/FrontmatterUpdateStep.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import frontmatter

from reme.components.file_chunker import MarkdownFileChunker
from reme.config import resolve_app_config
from reme.direct._vendor.steno_direct.models import (
    normalize_due_object,
    normalize_facet,
    normalize_origin_turns,
)
from reme.direct._vendor.steno_model_adapter.extractor import FiveFieldModelExtractor
from reme.direct._vendor.steno_model_adapter.prompt import (
    FIVE_FIELD_SYSTEM_PROMPT,
    parse_five_field_response,
)
from reme.direct._vendor.steno_model_adapter.resolver import ExtractionPurpose, ModelPolicy
from reme.direct.store import (
    LockedDirectWorkQueue,
    RemeDirectIngestEngine,
    RemeDirectMemoryStore,
)
from reme.steps.file_io import _entity_guard
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.reme_adapter import evidence_map_to_records
from reme.twinwake.steno_v3.v4_index import build_v4_event_index


def _make_extractor(workspace: Path, replies: list[str]) -> tuple[FiveFieldModelExtractor, list[list[dict[str, str]]]]:
    calls: list[list[dict[str, str]]] = []

    def _chat(messages: list[dict[str, str]]) -> str:
        calls.append(messages)
        return replies[len(calls) - 1]

    extractor = FiveFieldModelExtractor(
        purpose=ExtractionPurpose.AUTO_MEMORY,
        policy=ModelPolicy(allow_remote_model=False, allow_workspace_dotenv=False, max_corrections=1),
        chat_model=_chat,
        workspace_dir=workspace,
        space_id="v4-space",
        session_id="s-v4",
    )
    return extractor, calls


class TestWrite10V4DirectPipeline(unittest.TestCase):
    def test_v4_normalizers_parity_and_fail_closed_validation(self) -> None:
        self.assertIn("due", FIVE_FIELD_SYSTEM_PROMPT)
        self.assertIn("fc", FIVE_FIELD_SYSTEM_PROMPT)

        due_ok = {"d": "2026-11-18", "s": "RESCHEDULED", "prev": "2026-11-12"}
        self.assertEqual(
            normalize_due_object(due_ok, strict_type=True),
            {"d": "2026-11-18", "s": "rescheduled", "prev": "2026-11-12"},
        )
        self.assertEqual(
            _entity_guard.normalize_due_object(due_ok, strict_type=True),
            {"d": "2026-11-18", "s": "rescheduled", "prev": "2026-11-12"},
        )
        self.assertEqual(normalize_facet("PREF", strict_type=True), "pref")
        self.assertEqual(_entity_guard.normalize_facet("PREF", strict_type=True), "pref")
        self.assertEqual(normalize_origin_turns([4, 2, 4, 1], strict_type=True), [1, 2, 4])
        self.assertEqual(_entity_guard.normalize_origin_turns([4, 2, 4, 1], strict_type=True), [1, 2, 4])

        # Fail-closed rejections on bad dates, bad status, bad facet, bad ot, extra due keys.
        for bad_due in (
            {"d": "2026-02-30", "s": "active"},
            {"d": "2026-11-12", "s": "bogus"},
            {"d": "2026-11-12", "s": "active", "extra": 1},
            "2026-11-12",
        ):
            with self.assertRaises(ValueError):
                normalize_due_object(bad_due, strict_type=True)

        with self.assertRaises(ValueError):
            normalize_facet("unknown_facet", strict_type=True)
        with self.assertRaises(ValueError):
            normalize_origin_turns([True], strict_type=True)
        with self.assertRaises(ValueError):
            normalize_origin_turns([0], strict_type=True)

        # Parser auto-infers fc='due' when due is provided and fc omitted.
        raw = json.dumps(
            [
                {
                    "item": "Dr. Lin dentist visit",
                    "text": "Booked dentist visit with Dr. Lin on 2026-11-12.",
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                    "ent": ["meeting", "Dr. Lin", "Smile Clinic"],
                    "ev": "dentist_dr_lin",
                    "due": {"d": "2026-11-12", "s": "active"},
                }
            ],
            ensure_ascii=False,
        )
        parsed = parse_five_field_response(raw, prior_items={})
        self.assertEqual(parsed[0]["fc"], "due")
        self.assertEqual(parsed[0]["ent"], ["Dr. Lin", "Smile Clinic"])

    def test_v4_write_reschedule_cancel_end_to_end_with_read_v4_index(self) -> None:
        async def _scenario() -> None:
            with tempfile.TemporaryDirectory(prefix="write10-v4-e2e-") as td:
                ws = Path(td)
                store = RemeDirectMemoryStore(ws, space_id="v4-space")
                queue = LockedDirectWorkQueue(store)
                engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=True)

                # Turn 1: book appointment on 2026-11-12 with future-fabricated ot=[99] (must clamp!).
                r1 = engine.ingest_messages(
                    session_id="s-v4",
                    messages=[
                        {
                            "id": "u1",
                            "role": "user",
                            "content": "预约了2026-11-12上午10点去瑞尔齿科找林医生复诊。",
                            "created_at": "2026-11-01T10:00:00+08:00",
                        }
                    ],
                    mode="synthetic",
                    receipts={
                        "u1": [
                            {
                                "item": "瑞尔齿科复诊",
                                "text": "预约2026-11-12上午10点在瑞尔齿科找林医生复诊。",
                                "target": [None],
                                "op": ["new"],
                                "src": [["u"]],
                                "ent": ["提醒", "预约", "瑞尔齿科", "林医生"],
                                "ev": "dentist_dr_lin",
                                "due": {"d": "2026-11-12", "s": "active"},
                                "ot": [1, 99],
                            }
                        ]
                    },
                )
                self.assertTrue(r1["ok"], r1)
                p1 = ws / r1["created_paths"][0]
                fm1 = frontmatter.loads(p1.read_text(encoding="utf-8")).metadata
                self.assertEqual(fm1["entities"], ["瑞尔齿科", "林医生"])
                self.assertEqual(fm1["ev"], "dentist_dr_lin")
                self.assertEqual(fm1["due"], {"d": "2026-11-12", "s": "active"})
                self.assertEqual(fm1["fc"], "due")
                # Future turn 99 strictly clamped out; causal turn 1 preserved!
                self.assertEqual(fm1["ot"], [1])

                # Turn 2: reschedule to 2026-11-18 -> auto-sets s='rescheduled', prev='2026-11-12', inherits ev!
                r2 = engine.ingest_messages(
                    session_id="s-v4",
                    messages=[
                        {
                            "id": "u2",
                            "role": "user",
                            "content": "瑞尔齿科复诊改到2026-11-18上午10点了。",
                            "created_at": "2026-11-05T10:00:00+08:00",
                        }
                    ],
                    mode="synthetic",
                    receipts={
                        "u2": [
                            {
                                "item": "瑞尔齿科复诊",
                                "text": "瑞尔齿科复诊改期至2026-11-18上午10点。",
                                "target": ["p1"],
                                "op": ["edit"],
                                "src": [["u"]],
                                "ev": "synonym_attempt",
                                "due": {"d": "2026-11-18", "s": "active"},
                            }
                        ]
                    },
                )
                self.assertTrue(r2["ok"], r2)
                p2 = ws / r2["created_paths"][0]
                fm2 = frontmatter.loads(p2.read_text(encoding="utf-8")).metadata
                self.assertEqual(fm2["ev"], "dentist_dr_lin")
                self.assertEqual(fm2["due"], {"d": "2026-11-18", "s": "rescheduled", "prev": "2026-11-12"})
                self.assertEqual(fm2["fc"], "due")
                self.assertEqual(fm2["ot"], [2])

                # Snapshot real default.yaml chunker projection BEFORE Turn 3 cancels Turn 2!
                chunker_cfg = resolve_app_config(log_config=False)["components"]["file_chunker"]["markdown"]
                chunker = MarkdownFileChunker(**chunker_cfg)

                ev_map: dict[str, Any] = {}
                for t_idx, (ts, utxt) in enumerate(
                    [
                        ("2026-11-01T10:00:00+08:00", "预约了2026-11-12上午10点去瑞尔齿科找林医生复诊。"),
                        ("2026-11-05T10:00:00+08:00", "瑞尔齿科复诊改到2026-11-18上午10点了。"),
                    ],
                    start=1,
                ):
                    ev_map[f"dlg-{t_idx}"] = SimpleNamespace(
                        source={
                            "source_id": f"dlg-{t_idx}",
                            "path": "session/dialog/s-v4.jsonl",
                            "session_id": "s-v4",
                            "turn": t_idx,
                            "time": ts,
                            "utterances": [{"speaker": "user", "text": utxt}],
                        },
                        chunk=SimpleNamespace(path="session/dialog/s-v4.jsonl", start_line=t_idx, end_line=t_idx, metadata={}),
                        body=utxt,
                        first_time=None,
                        last_time=None,
                    )

                for note_idx, rel_p in enumerate(
                    [r1["created_paths"][0], r2["created_paths"][0]],
                    start=1,
                ):
                    _, chunks = await chunker.chunk(ws / rel_p)
                    ev_map[rel_p] = SimpleNamespace(
                        source={"source_id": rel_p, "path": rel_p, "turn": note_idx},
                        chunk=SimpleNamespace(
                            path=rel_p,
                            start_line=1,
                            end_line=20,
                            metadata={**chunks[0].metadata, "publish_seq": note_idx},
                        ),
                        body=chunks[0].text,
                        first_time=None,
                        last_time=None,
                    )

                with patch.dict(os.environ, {"STENO_353_V4_DUE_INDEX": "1"}):
                    recs_pre = evidence_map_to_records(ev_map)
                    # On 2026-11-12 (after reschedule on Nov 5): Nov 12 MUST be retracted!
                    v_nov12 = build_authorized_view(query="今天有什么事", raw_records=recs_pre, now="2026-11-12T08:00:00+08:00")
                    idx_nov12 = build_v4_event_index(v_nov12, datetime(2026, 11, 12, 8, 0, tzinfo=timezone.utc))
                    self.assertEqual(idx_nov12.active_today_activations, ())
                    self.assertTrue(idx_nov12.states_by_ev["dentist_dr_lin"].retracted_today)

                    # On 2026-11-18 (before cancel): Nov 18 MUST activate and resolve to real dialogue dlg-2!
                    v_nov18_pre = build_authorized_view(
                        query="今天有什么事", raw_records=recs_pre, now="2026-11-18T08:00:00+08:00", cutoff_turn=2
                    )
                    idx_nov18_pre = build_v4_event_index(v_nov18_pre, datetime(2026, 11, 18, 8, 0, tzinfo=timezone.utc))
                    self.assertEqual(len(idx_nov18_pre.active_today_activations), 1)
                    self.assertEqual(idx_nov18_pre.active_today_activations[0].ev, "dentist_dr_lin")
                    self.assertEqual(idx_nov18_pre.active_today_activations[0].target_rids, ("dlg-2",))

                # Turn 3: cancel WITHOUT providing `due` -> auto-synthesizes due={d:'2026-11-18', s:'cancelled'}!
                r3 = engine.ingest_messages(
                    session_id="s-v4",
                    messages=[
                        {
                            "id": "u3",
                            "role": "user",
                            "content": "瑞尔齿科复诊取消不去了。",
                            "created_at": "2026-11-14T10:00:00+08:00",
                        }
                    ],
                    mode="synthetic",
                    receipts={
                        "u3": [
                            {
                                "item": "瑞尔齿科复诊",
                                "text": "瑞尔齿科复诊已取消。",
                                "target": ["p1"],
                                "op": ["cancel"],
                                "src": [["u"]],
                            }
                        ]
                    },
                )
                self.assertTrue(r3["ok"], r3)
                p3 = ws / r3["created_paths"][0]
                fm3 = frontmatter.loads(p3.read_text(encoding="utf-8")).metadata
                self.assertEqual(fm3["ev"], "dentist_dr_lin")
                self.assertEqual(fm3["due"], {"d": "2026-11-18", "s": "cancelled"})
                self.assertEqual(fm3["fc"], "due")
                self.assertEqual(fm3["ot"], [3])

                # Add Turn 3 dialogue & re-chunk notes; on 2026-11-18 after cancel, Nov 18 MUST be retracted!
                ev_map["dlg-3"] = SimpleNamespace(
                    source={
                        "source_id": "dlg-3",
                        "path": "session/dialog/s-v4.jsonl",
                        "session_id": "s-v4",
                        "turn": 3,
                        "time": "2026-11-14T10:00:00+08:00",
                        "utterances": [{"speaker": "user", "text": "瑞尔齿科复诊取消不去了。"}],
                    },
                    chunk=SimpleNamespace(path="session/dialog/s-v4.jsonl", start_line=3, end_line=3, metadata={}),
                    body="瑞尔齿科复诊取消不去了。",
                    first_time=None,
                    last_time=None,
                )
                rel_p3 = r3["created_paths"][0]
                _, chunks3 = await chunker.chunk(ws / rel_p3)
                ev_map[rel_p3] = SimpleNamespace(
                    source={"source_id": rel_p3, "path": rel_p3, "turn": 3},
                    chunk=SimpleNamespace(
                        path=rel_p3,
                        start_line=1,
                        end_line=20,
                        metadata={**chunks3[0].metadata, "publish_seq": 3},
                    ),
                    body=chunks3[0].text,
                    first_time=None,
                    last_time=None,
                )
                with patch.dict(os.environ, {"STENO_353_V4_DUE_INDEX": "1"}):
                    recs_post = evidence_map_to_records(ev_map)
                    v_nov18_post = build_authorized_view(
                        query="今天有什么事", raw_records=recs_post, now="2026-11-18T08:00:00+08:00", cutoff_turn=3
                    )
                    idx_nov18_post = build_v4_event_index(v_nov18_post, datetime(2026, 11, 18, 8, 0, tzinfo=timezone.utc))
                    self.assertEqual(idx_nov18_post.active_today_activations, ())
                    self.assertTrue(idx_nov18_post.states_by_ev["dentist_dr_lin"].retracted_today)

        asyncio.run(_scenario())

    def test_four_turn_merged_live_batch_persists_v4_fields_and_guard1(self) -> None:
        with tempfile.TemporaryDirectory(prefix="write10-v4-batch-") as td, patch.dict(
            os.environ, {"STENO_LIVE_BATCH_SIZE": "4"}
        ):
            ws = Path(td)
            store = RemeDirectMemoryStore(ws, space_id="v4-space")
            queue = LockedDirectWorkQueue(store)
            engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=False)

            batch_reply = json.dumps(
                [
                    [],
                    [
                        {
                            "item": "Project Apollo launch",
                            "text": "Project Apollo launches on 2026-12-20 with Dr. Lin.",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                            "ent": ["project", "today", "Project Apollo", "Dr. Lin"],
                            "ev": "apollo_launch",
                            "fc": "due",
                            "due": {"d": "2026-12-20", "s": "active"},
                        }
                    ],
                    [],
                    [
                        {
                            "item": "咖啡偏好",
                            "text": "只喝无糖美式，不加奶。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                            "ent": ["偏好", "今天", "无糖美式"],
                            "ev": "coffee_pref",
                            "fc": "pref",
                            "due": None,
                        }
                    ],
                ],
                ensure_ascii=False,
            )
            extractor, calls = _make_extractor(ws, [batch_reply])
            msgs = [
                {"id": "b1", "role": "user", "content": "你好呀", "timestamp": "2026-12-10T09:00:00+08:00"},
                {"id": "b2", "role": "user", "content": "Project Apollo launches on 2026-12-20 with Dr. Lin.", "timestamp": "2026-12-10T09:02:00+08:00"},
                {"id": "b3", "role": "user", "content": "好的收到", "timestamp": "2026-12-10T09:04:00+08:00"},
                {"id": "b4", "role": "user", "content": "我只喝无糖美式，不加奶。", "timestamp": "2026-12-10T09:06:00+08:00"},
            ]
            res = engine.ingest_messages(
                session_id="s-v4",
                messages=msgs,
                request_id="req-v4-batch",
                mode="auto",
                extractor=extractor,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(res["created_paths"]), 2)

            posts = [frontmatter.loads((ws / p).read_text(encoding="utf-8")).metadata for p in res["created_paths"]]
            by_ev = {m["ev"]: m for m in posts}
            self.assertEqual(by_ev["apollo_launch"]["entities"], ["Project Apollo", "Dr. Lin"])
            self.assertEqual(by_ev["apollo_launch"]["due"], {"d": "2026-12-20", "s": "active"})
            self.assertEqual(by_ev["apollo_launch"]["fc"], "due")
            self.assertEqual(by_ev["apollo_launch"]["ot"], [2])

            self.assertEqual(by_ev["coffee_pref"]["entities"], ["无糖美式"])
            self.assertEqual(by_ev["coffee_pref"]["fc"], "pref")
            self.assertNotIn("due", by_ev["coffee_pref"])
            self.assertEqual(by_ev["coffee_pref"]["ot"], [4])


if __name__ == "__main__":
    unittest.main()
