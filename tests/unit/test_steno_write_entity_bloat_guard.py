"""Unit & integration tests for Guard #1: write-side entity/event bloat control.

Covers every source-control invariant across BOTH automatic direct extraction
(`reme/direct/`) and manual/tool writes (`WriteStep`, `FrontmatterUpdateStep`):
1. Hard per-note entity cap (<= 5) and empty-by-default ([] allowed & clean).
2. Deterministic bilingual generic/filler word ban (Chinese & English generic
   nouns/verbs/compounds, bare dates, short numbers, single chars, control chars).
3. Case-insensitive deduplication preserving original language & casing verbatim.
4. Canonical `item` + `ev` + entity anchor inheritance on updates (prevents
   synonym alias drift across edit/add/confirm/cancel/replace/drop chains).
5. Fail-closed unknown-key rejection preserved (only FIVE_FIELDS + optional ent/ev).
6. Clean frontmatter persistence + `default.yaml` metadata projection + 100%
   backward compatibility with legacy 5-field records.
7. Cross-module parity between vendored `models.py`, `prompt.py`, and
   `reme/steps/file_io/_entity_guard.py`.
"""

from __future__ import annotations

import asyncio
from contextlib import chdir as temp_chdir
import json
from pathlib import Path
import tempfile
import unittest

import frontmatter

from reme.components.file_chunker import MarkdownFileChunker
from reme.components.file_store import LocalFileStore
from reme.config import resolve_app_config
from reme.direct._vendor.steno_direct.ingest import (
    build_five_field_order_payload,
    validate_and_materialize_actions,
)
from reme.direct._vendor.steno_direct.models import (
    MAX_ENTITIES_PER_NOTE,
    WRITE_GENERIC_ENTITY_BLOCKLIST,
    AuthorizedTurn,
    DirectRecord,
    normalize_and_filter_entities,
    normalize_event_key,
)
from reme.direct._vendor.steno_model_adapter.prompt import (
    FIVE_FIELD_SYSTEM_PROMPT,
    build_extraction_messages,
    parse_five_field_response,
    validate_five_field_actions,
)
from reme.direct.store import (
    LockedDirectWorkQueue,
    RemeDirectIngestEngine,
    RemeDirectMemoryStore,
)
from reme.steps.file_io import _entity_guard
from reme.steps.file_io.frontmatter_update import FrontmatterUpdateStep
from reme.steps.file_io.write import WriteStep


def _sample_turn(
    *,
    seq: int = 1,
    msg_id: str = "m1",
    user: str = "Project Apollo kickoff with Dr. Lin at Starlight Hall",
    ts: str = "2026-11-10T10:00:00+08:00",
) -> AuthorizedTurn:
    return AuthorizedTurn(
        turn_seq=seq,
        session_id="s-guard1",
        msg_id=msg_id,
        path="session/dialog/s-guard1.jsonl",
        line=seq,
        time=ts,
        known_at=ts,
        user=user,
        sha256=f"sha-{seq:04d}",
    )


class TestWriteEntityBloatGuard(unittest.TestCase):
    def test_cross_module_blocklist_and_helper_parity(self) -> None:
        self.assertEqual(WRITE_GENERIC_ENTITY_BLOCKLIST, _entity_guard.WRITE_GENERIC_ENTITY_BLOCKLIST)
        self.assertEqual(MAX_ENTITIES_PER_NOTE, 5)
        self.assertEqual(_entity_guard.MAX_ENTITIES_PER_NOTE, 5)

        mixed = [
            "工作", "项目", "会议", "计划", "文件", "提醒", "今天", "问题",
            "项目计划", "工作会议", "project", "meeting", "work plan", "daily task",
            "2026", "2026-11-10", "11月5日", "42", "我", "a",
            "Project Apollo", "project apollo", "Dr. Lin", "Starlight Hall",
            "Qwen3-0.6B", "灯塔阅读会", "三体", "CA1832",
        ]
        got_vendor = normalize_and_filter_entities(mixed, strict_type=False)
        got_fileio = _entity_guard.normalize_and_filter_entities(mixed, strict_type=False)
        self.assertEqual(got_vendor, got_fileio)
        self.assertEqual(
            got_vendor,
            ["Project Apollo", "Dr. Lin", "Starlight Hall", "Qwen3-0.6B", "灯塔阅读会"],
        )
        self.assertLessEqual(len(got_vendor), MAX_ENTITIES_PER_NOTE)

    def test_generic_and_empty_entities_scrubbed_deterministically(self) -> None:
        # All generic words -> empty list [] (never force-fills!)
        all_generic = [
            "工作", "项目", "会议", "计划", "文件", "提醒", "今天", "问题",
            "project", "meeting", "plan", "work", "task", "file", "today",
            "team meeting", "project plan", "日常工作", "待办事项",
        ]
        self.assertEqual(normalize_and_filter_entities(all_generic, strict_type=True), [])
        self.assertEqual(normalize_and_filter_entities([], strict_type=True), [])
        self.assertEqual(normalize_and_filter_entities(None, strict_type=False), [])

        # Generic standalone event keys are also rejected so unrelated items never collapse.
        for bad_ev in ("meeting", "work_plan", "project_update", "工作", "项目计划", "2026-11-10", "1234", "a"):
            self.assertIsNone(normalize_event_key(bad_ev, strict_type=True), f"must reject generic ev {bad_ev!r}")

        # Specific event keys are canonicalized cleanly.
        self.assertEqual(normalize_event_key("Lighthouse Reading Club", strict_type=True), "lighthouse_reading_club")
        self.assertEqual(normalize_event_key("Apollo-Launch", strict_type=True), "apollo_launch")

        # Strict type checks fail closed on malformed LLM types.
        with self.assertRaises(ValueError):
            normalize_and_filter_entities("not-a-list", strict_type=True)
        with self.assertRaises(ValueError):
            normalize_and_filter_entities(["Valid", 123], strict_type=True)
        with self.assertRaises(ValueError):
            normalize_and_filter_entities(["bad\nnewline"], strict_type=True)
        with self.assertRaises(ValueError):
            normalize_event_key(123, strict_type=True)

    def test_prompt_and_parser_enforce_guard1_and_reject_unknown_keys(self) -> None:
        # Prompt explicitly states <=5 entities, generic ban, verbatim language, canonical ev inheritance.
        self.assertIn("最多 5 个", FIVE_FIELD_SYSTEM_PROMPT)
        self.assertIn("严禁填泛词", FIVE_FIELD_SYSTEM_PROMPT)
        self.assertIn("不要强行把英文专名翻译成中文", FIVE_FIELD_SYSTEM_PROMPT)

        # Valid action with bloated/generic ent gets deterministically scrubbed & capped <= 5.
        raw_json = json.dumps(
            [
                {
                    "item": "Project Apollo launch",
                    "text": "Project Apollo launches with Dr. Lin at Starlight Hall on Nov 12.",
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                    "ent": [
                        "project", "meeting", "工作", "今天",
                        "Project Apollo", "project apollo", "Dr. Lin",
                        "Starlight Hall", "CA1832", "Qwen3-0.6B", "ExtraSixthEntity",
                    ],
                    "ev": "Apollo Launch",
                }
            ],
            ensure_ascii=False,
        )
        parsed = parse_five_field_response(raw_json, prior_items={})
        self.assertEqual(len(parsed), 1)
        self.assertEqual(
            parsed[0]["ent"],
            ["Project Apollo", "Dr. Lin", "Starlight Hall", "CA1832", "Qwen3-0.6B"],
        )
        self.assertEqual(parsed[0]["ev"], "apollo_launch")

        # When all ent are generic, ent is cleanly omitted (not written as junk).
        generic_only = json.dumps(
            [
                {
                    "item": "周会纪要",
                    "text": "记录本周例会结论。",
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                    "ent": ["工作", "会议", "今天", "meeting"],
                    "ev": "meeting",
                }
            ],
            ensure_ascii=False,
        )
        parsed_clean = parse_five_field_response(generic_only, prior_items={})
        self.assertNotIn("ent", parsed_clean[0])
        self.assertNotIn("ev", parsed_clean[0])

        # op == "none" strips any leaked ent/ev.
        none_action = validate_five_field_actions(
            [
                {
                    "item": "闲聊",
                    "text": "无新增记忆。",
                    "target": [None],
                    "op": ["none"],
                    "src": [["u"]],
                    "ent": ["Project Apollo"],
                    "ev": "apollo_launch",
                }
            ],
            prior_items={},
        )
        self.assertNotIn("ent", none_action[0])
        self.assertNotIn("ev", none_action[0])

        # Fail-closed unknown-key rejection is 100% preserved!
        for bad_entry in (
            {
                "item": "x",
                "text": "y",
                "target": [None],
                "op": ["new"],
                "src": [["u"]],
                "unknown_field": "injected",
            },
            {
                "item": "x",
                "text": "y",
                "target": [None],
                "op": ["new"],
                "src": [["u"]],
                "supersedes_ids": ["forged.md"],
            },
            {
                "item": "x",
                "text": "y",
                "target": [None],
                "op": ["new"],
                "src": [["u"]],
                "ent": ["Alpha"],
                "entities": ["Beta"],
            },
        ):
            with self.assertRaises(ValueError):
                validate_five_field_actions([bad_entry], prior_items={})

    def test_legacy_5field_payload_zero_diff_and_canonical_inheritance_on_updates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="guard1-direct-") as tmp:
            ws = Path(tmp)
            store = RemeDirectMemoryStore(ws, space_id="guard1-space")
            queue = LockedDirectWorkQueue(store)
            engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=True)

            # 1. Legacy 5-field turn (no ent, no ev) produces zero ent/ev keys in frontmatter or prior_anchors.
            r_legacy = engine.ingest_messages(
                session_id="s-legacy",
                messages=[
                    {
                        "id": "l1",
                        "role": "user",
                        "content": "买一盒蓝莓。",
                        "created_at": "2026-11-01T09:00:00+08:00",
                    }
                ],
                mode="synthetic",
                receipts={
                    "l1": [
                        {
                            "item": "买蓝莓",
                            "text": "需要买一盒蓝莓。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                        }
                    ]
                },
            )
            self.assertTrue(r_legacy["ok"], r_legacy)
            legacy_note = ws / r_legacy["created_paths"][0]
            legacy_post = frontmatter.loads(legacy_note.read_text(encoding="utf-8"))
            self.assertNotIn("entities", legacy_post.metadata)
            self.assertNotIn("ev", legacy_post.metadata)
            legacy_rec = DirectRecord.from_dict(r_legacy["committed_records"][0])
            legacy_payload = build_five_field_order_payload(_sample_turn(seq=2), {"p1": legacy_rec})
            self.assertNotIn("prior_anchors", legacy_payload["payload"])

            # 2. New guarded turn with entities + ev -> filtered & persisted to frontmatter.
            r1 = engine.ingest_messages(
                session_id="s-guarded",
                messages=[
                    {
                        "id": "g1",
                        "role": "user",
                        "content": "灯塔阅读会定在11月5日在书店二楼办。",
                        "created_at": "2026-11-02T10:00:00+08:00",
                    }
                ],
                mode="synthetic",
                receipts={
                    "g1": [
                        {
                            "item": "灯塔阅读会",
                            "text": "灯塔阅读会定在11月5日在书店二楼。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                            "ent": ["项目", "会议", "灯塔阅读会", "书店二楼", "灯塔阅读会"],
                            "ev": "Lighthouse Reading Club",
                        }
                    ]
                },
            )
            self.assertTrue(r1["ok"], r1)
            p1_path = ws / r1["created_paths"][0]
            p1_post = frontmatter.loads(p1_path.read_text(encoding="utf-8"))
            self.assertEqual(p1_post.metadata["entities"], ["灯塔阅读会", "书店二楼"])
            self.assertEqual(p1_post.metadata["ev"], "lighthouse_reading_club")

            # Verify next turn's order payload carries prior_anchors cleanly while preserving 4-element history!
            bank = store.build_candidate_bank()
            t2 = _sample_turn(
                seq=2,
                msg_id="g2",
                user="灯塔阅读会补充带《三体》平装本。",
                ts="2026-11-03T10:00:00+08:00",
            )
            prior_map = bank.prior(t2, store.scan_authorized_turns()[0][0].known_at and __import__("datetime").datetime.fromisoformat(t2.known_at))
            built = build_five_field_order_payload(t2, prior_map)
            self.assertIn("prior_anchors", built["payload"])
            self.assertTrue(all(len(row) == 4 for row in built["payload"]["history"]))
            # Verify prompt builder passes prior_anchors cleanly.
            msgs, _ = build_extraction_messages({"payload": built["payload"], "prior": {k: v.to_dict() for k, v in prior_map.items()}})
            sent_payload = json.loads(msgs[1]["content"])
            self.assertIn("prior_anchors", sent_payload)

            # 3. Update (`add`) tries to coin a synonym `ev` + mixes generic words -> MUST inherit parent `ev`
            #    verbatim and merge parent + new filtered entities under <= 5 cap!
            r2 = engine.ingest_messages(
                session_id="s-guarded",
                messages=[
                    {
                        "id": "g2",
                        "role": "user",
                        "content": "灯塔阅读会补充带《三体》平装本，联系人张明。",
                        "created_at": "2026-11-03T10:00:00+08:00",
                    }
                ],
                mode="synthetic",
                receipts={
                    "g2": [
                        {
                            "item": "灯塔阅读会",
                            "text": "灯塔阅读会需带《三体》平装本，联系人张明。",
                            "target": ["p1"],
                            "op": ["add"],
                            "src": [["u"]],
                            "ent": ["提醒", "三体", "张明", "书店二楼"],
                            "ev": "reading_club_synonym_drift",
                        }
                    ]
                },
            )
            self.assertTrue(r2["ok"], r2)
            p2_post = frontmatter.loads((ws / r2["created_paths"][0]).read_text(encoding="utf-8"))
            self.assertEqual(p2_post.metadata["ev"], "lighthouse_reading_club")
            self.assertEqual(p2_post.metadata["entities"], ["灯塔阅读会", "书店二楼", "三体", "张明"])

            # 4. Superseding update (`edit`) omitting `ent`/`ev` inherits parent's canonical `ev` & `entities`.
            r3 = engine.ingest_messages(
                session_id="s-guarded",
                messages=[
                    {
                        "id": "g3",
                        "role": "user",
                        "content": "灯塔阅读会改到11月12日晚上8点。",
                        "created_at": "2026-11-04T10:00:00+08:00",
                    }
                ],
                mode="synthetic",
                receipts={
                    "g3": [
                        {
                            "item": "灯塔阅读会",
                            "text": "灯塔阅读会改到11月12日晚上8点。",
                            "target": ["p1"],
                            "op": ["edit"],
                            "src": [["u"]],
                        }
                    ]
                },
            )
            self.assertTrue(r3["ok"], r3)
            p3_post = frontmatter.loads((ws / r3["created_paths"][0]).read_text(encoding="utf-8"))
            self.assertEqual(p3_post.metadata["ev"], "lighthouse_reading_club")
            self.assertTrue(len(p3_post.metadata["entities"]) >= 2)
            self.assertLessEqual(len(p3_post.metadata["entities"]), MAX_ENTITIES_PER_NOTE)

            # 5. Update mutating `item` title to a synonym is STILL hard-rejected!
            with self.assertRaises(ValueError):
                validate_and_materialize_actions(
                    turn=t2,
                    prior=prior_map,
                    request_sha256="req-bad",
                    raw_items=[
                        {
                            "item": "灯塔读书俱乐部",
                            "text": "试图改标题造别名。",
                            "target": ["p1"],
                            "op": ["edit"],
                            "src": [["u"]],
                        }
                    ],
                )

    def test_manual_write_and_frontmatter_update_and_chunker_projection(self) -> None:
        async def _scenario() -> None:
            with tempfile.TemporaryDirectory(prefix="guard1-fileio-") as tmp, temp_chdir(tmp):
                ws = Path(tmp)
                store = LocalFileStore(name="t_guard1", embedding_store="")
                await store.start()
                try:
                    # 1. WriteStep scrubs generic entities, deduplicates, caps <= 5, and normalizes ev.
                    step = WriteStep(file_store=store, force_create_only=True)
                    resp = await step(
                        path="digest/apollo.md",
                        name="Apollo",
                        description="Apollo kickoff",
                        content="Project Apollo kickoff at Starlight Hall.",
                        metadata={
                            "entities": [
                                "工作", "项目", "meeting", "Project Apollo", "project apollo",
                                "Dr. Lin", "Starlight Hall", "Qwen3-0.6B", "CA1832", "Overflow6",
                            ],
                            "ev": "Apollo Kickoff",
                            "due": {"d": "2026-11-12", "s": "active"},
                            "fc": "due",
                            "ot": [1, 3],
                        },
                    )
                    self.assertTrue(resp.success, resp.answer)
                    post = frontmatter.loads((ws / "digest/apollo.md").read_text(encoding="utf-8"))
                    self.assertEqual(
                        post.metadata["entities"],
                        ["Project Apollo", "Dr. Lin", "Starlight Hall", "Qwen3-0.6B", "CA1832"],
                    )
                    self.assertEqual(post.metadata["ev"], "apollo_kickoff")

                    # 2. WriteStep omits entities/ev cleanly when caller supplies ONLY generic filler words.
                    step2 = WriteStep(file_store=store, force_create_only=True)
                    resp2 = await step2(
                        path="digest/generic-only.md",
                        name="Generic",
                        description="Generic note",
                        content="Routine check.",
                        metadata={
                            "entities": ["工作", "会议", "计划", "project", "today"],
                            "entity_keys": ["项目计划", "daily task"],
                            "ev": "work_plan",
                        },
                    )
                    self.assertTrue(resp2.success, resp2.answer)
                    post2 = frontmatter.loads((ws / "digest/generic-only.md").read_text(encoding="utf-8"))
                    self.assertNotIn("entities", post2.metadata)
                    self.assertNotIn("entity_keys", post2.metadata)
                    self.assertNotIn("ev", post2.metadata)

                    # 3. FrontmatterUpdateStep scrubs bloated updates and drops generic ev cleanly.
                    fm_step = FrontmatterUpdateStep(file_store=store)
                    await fm_step(
                        path="digest/apollo.md",
                        metadata={
                            "entities": ["工作", "会议", "Project Apollo", "RTX 4090"],
                            "ev": "meeting",
                        },
                    )
                    fm_resp = fm_step.context.response
                    self.assertTrue(fm_resp.success, fm_resp.answer)
                    post_after = frontmatter.loads((ws / "digest/apollo.md").read_text(encoding="utf-8"))
                    self.assertEqual(post_after.metadata["entities"], ["Project Apollo", "RTX 4090"])
                    self.assertNotIn("ev", post_after.metadata)

                    # 4. default.yaml MarkdownFileChunker projects entities + v4 fields (ev/due/fc/ot/schema_version).
                    chunker_cfg = resolve_app_config(log_config=False)["components"]["file_chunker"]["markdown"]
                    fm_restore = FrontmatterUpdateStep(file_store=store)
                    await fm_restore(
                        path="digest/apollo.md",
                        metadata={"ev": "apollo_kickoff", "schema_version": "steno-direct-v1"},
                    )
                    _, chunks = await MarkdownFileChunker(**chunker_cfg).chunk(ws / "digest/apollo.md")
                    cmeta = chunks[0].metadata
                    self.assertEqual(cmeta["entities"], ["Project Apollo", "RTX 4090"])
                    self.assertEqual(cmeta["ev"], "apollo_kickoff")
                    self.assertEqual(cmeta["due"], {"d": "2026-11-12", "s": "active"})
                    self.assertEqual(cmeta["fc"], "due")
                    self.assertEqual(cmeta["ot"], [1, 3])
                    self.assertEqual(cmeta["schema_version"], "steno-direct-v1")
                finally:
                    await store.close()

        asyncio.run(_scenario())


if __name__ == "__main__":
    unittest.main()
