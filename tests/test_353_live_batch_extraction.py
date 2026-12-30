"""Unit tests for merged 4-turn live auto-memory extraction in Steno 3.5.3."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reme.direct._vendor.steno_model_adapter.extractor import FiveFieldModelExtractor
from reme.direct._vendor.steno_model_adapter.prompt import (
    LIVE_MEMORY_LIMIT,
    build_extraction_messages,
    parse_five_field_response,
)
from reme.direct._vendor.steno_model_adapter.resolver import (
    ExtractionPurpose,
    ModelPolicy,
)
from reme.direct.store import (
    LockedDirectWorkQueue,
    RemeDirectIngestEngine,
    RemeDirectMemoryStore,
)


def _make_fake_extractor(
    workspace: Path,
    replies: list[str],
    *,
    purpose: ExtractionPurpose = ExtractionPurpose.AUTO_MEMORY,
) -> tuple[FiveFieldModelExtractor, list[list[dict[str, str]]]]:
    calls: list[list[dict[str, str]]] = []

    def _chat(messages: list[dict[str, str]]) -> str:
        calls.append(messages)
        idx = len(calls) - 1
        if idx >= len(replies):
            raise RuntimeError(f"unexpected extra model call #{idx + 1}")
        return replies[idx]

    policy = ModelPolicy(
        allow_remote_model=False,
        allow_workspace_dotenv=False,
        max_corrections=1,
    )
    extractor = FiveFieldModelExtractor(
        purpose=purpose,
        policy=policy,
        chat_model=_chat,
        workspace_dir=workspace,
        space_id="default",
        session_id="s-batch",
    )
    return extractor, calls


def _turn_msgs(texts: list[str], base_minute: int = 10) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for idx, text in enumerate(texts):
        t_u = f"2026-12-29T09:{base_minute + idx * 2:02d}:00+08:00"
        t_a = f"2026-12-29T09:{base_minute + idx * 2 + 1:02d}:00+08:00"
        out.append({"id": f"u-{base_minute}-{idx}", "role": "user", "content": text, "timestamp": t_u})
        out.append({"id": f"a-{base_minute}-{idx}", "role": "assistant", "content": "好的。", "timestamp": t_a})
    return out


class TestLiveBatchExtraction(unittest.TestCase):
    def test_four_turns_merged_into_single_llm_call_with_exact_src_pointers(self) -> None:
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"STENO_LIVE_BATCH_SIZE": "4"}):
            ws = Path(td)
            store = RemeDirectMemoryStore(ws)
            queue = LockedDirectWorkQueue(store)
            engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=False)

            batch_reply = json.dumps(
                [
                    [],
                    [
                        {
                            "item": "日志目录",
                            "text": "日志统一存到 D:\\logs。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                        }
                    ],
                    [],
                    [
                        {
                            "item": "部署窗口",
                            "text": "每周四晚上八点进行发布。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                        }
                    ],
                ],
                ensure_ascii=False,
            )
            extractor, calls = _make_fake_extractor(ws, [batch_reply])

            msgs = _turn_msgs(
                [
                    "先帮我看看这个报错。",
                    "以后日志统一存到 D:\\logs。",
                    "好的，继续吧。",
                    "每周四晚上八点进行发布。",
                ]
            )
            res = engine.ingest_messages(
                session_id="s-batch",
                messages=msgs,
                request_id="req-4turn-1",
                mode="auto",
                extractor=extractor,
            )

            self.assertTrue(res["ok"], res)
            self.assertTrue(res["completed_extraction"])
            # CRITICAL: 4 turns MUST be merged into 1 single LLM call!
            self.assertEqual(len(calls), 1)
            payload = json.loads(calls[0][1]["content"])
            self.assertIn("turns", payload)
            self.assertNotIn("turn", payload)
            self.assertEqual(len(payload["turns"]), 4)
            # Only 2 substantive .md notes created (turns 1 and 3); turns 0 and 2 got native none receipts.
            self.assertEqual(len(res["created_paths"]), 2)
            self.assertEqual(len(res["committed_records"]), 4)
            records_by_item = {r["item"]: r for r in res["committed_records"]}
            self.assertEqual(records_by_item["日志目录"]["src"][0]["msg_id"], "u-10-1")
            self.assertEqual(records_by_item["部署窗口"]["src"][0]["msg_id"], "u-10-3")

            # Re-sending the same 4 turns must produce 0 LLM calls and 0 duplicate notes.
            res2 = engine.ingest_messages(
                session_id="s-batch",
                messages=msgs,
                request_id="req-4turn-1",
                mode="auto",
                extractor=extractor,
            )
            self.assertTrue(res2["ok"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(res2["skipped_already_accepted"], 4)
            self.assertEqual(res2["created_paths"], [])

    def test_all_empty_array_commits_none_for_all_four_turns_and_never_reextracts(self) -> None:
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"STENO_LIVE_BATCH_SIZE": "4"}):
            ws = Path(td)
            store = RemeDirectMemoryStore(ws)
            queue = LockedDirectWorkQueue(store)
            engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=False)
            extractor, calls = _make_fake_extractor(ws, ["[]"])

            msgs = _turn_msgs(["你好", "帮我看下状态", "收到", "谢谢"])
            res = engine.ingest_messages(
                session_id="s-batch",
                messages=msgs,
                request_id="req-empty-4",
                mode="auto",
                extractor=extractor,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(len(calls), 1)
            self.assertEqual(res["created_paths"], [])
            self.assertEqual(len(res["committed_records"]), 4)
            self.assertTrue(all(r["op"] == ["none"] for r in res["committed_records"]))

            # Retry must skip all 4 turns without calling the model again.
            res2 = engine.ingest_messages(
                session_id="s-batch",
                messages=msgs,
                request_id="req-empty-4",
                mode="auto",
                extractor=extractor,
            )
            self.assertTrue(res2["ok"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(res2["skipped_already_accepted"], 4)

    def test_batch_prior_selects_candidates_for_later_turns_and_supports_edit(self) -> None:
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"STENO_LIVE_BATCH_SIZE": "4"}):
            ws = Path(td)
            store = RemeDirectMemoryStore(ws)
            queue = LockedDirectWorkQueue(store)
            engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=False)

            first_reply = json.dumps(
                [
                    {
                        "item": "周会时间",
                        "text": "周会定在每周三上午十点。",
                        "target": [None],
                        "op": ["new"],
                        "src": [["u"]],
                    }
                ],
                ensure_ascii=False,
            )
            edit_batch_reply = json.dumps(
                [
                    [],
                    [],
                    [],
                    [
                        {
                            "item": "周会时间",
                            "text": "周会已改到每周五下午两点。",
                            "target": ["p1"],
                            "op": ["edit"],
                            "src": [["u"]],
                        }
                    ],
                ],
                ensure_ascii=False,
            )
            extractor, calls = _make_fake_extractor(ws, [first_reply, edit_batch_reply])

            # Seed 1 initial turn -> 1 single-turn call.
            r1 = engine.ingest_messages(
                session_id="s-batch",
                messages=_turn_msgs(["周会定在每周三上午十点。"], base_minute=0),
                request_id="req-seed",
                mode="auto",
                extractor=extractor,
            )
            self.assertTrue(r1["ok"], r1)
            self.assertEqual(len(calls), 1)

            # Now send 4 turns where only turn #4 mentions "周会时间".
            r2 = engine.ingest_messages(
                session_id="s-batch",
                messages=_turn_msgs(
                    ["早上好", "帮我跑下测试", "没问题", "周会时间改到每周五下午两点吧"],
                    base_minute=10,
                ),
                request_id="req-edit-4",
                mode="auto",
                extractor=extractor,
            )
            self.assertTrue(r2["ok"], r2)
            self.assertEqual(len(calls), 2)
            payload = json.loads(calls[1][1]["content"])
            self.assertEqual(payload["history"][0][1], "周会时间")
            edits = [r for r in r2["committed_records"] if r["op"] == ["edit"]]
            self.assertEqual(len(edits), 1)
            self.assertEqual(edits[0]["src"][0]["msg_id"], "u-10-3")

    def test_correction_turn_recovers_bad_batch_shape_and_over_limit_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"STENO_LIVE_BATCH_SIZE": "4"}):
            ws = Path(td)
            store = RemeDirectMemoryStore(ws)
            queue = LockedDirectWorkQueue(store)
            engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=False)

            bad_flat = json.dumps(
                [{"item": "A", "text": "B", "target": [None], "op": ["new"], "src": [["u"]]}]
            )
            fixed_2d = json.dumps(
                [[], [{"item": "A", "text": "B", "target": [None], "op": ["new"], "src": [["u"]]}], [], []]
            )
            extractor, calls = _make_fake_extractor(ws, [bad_flat, fixed_2d])
            res = engine.ingest_messages(
                session_id="s-batch",
                messages=_turn_msgs(["一", "二", "三", "四"]),
                request_id="req-corr",
                mode="auto",
                extractor=extractor,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(res["created_paths"]), 1)

        prior_items = {"p1": "事项甲"}
        dup_close = json.dumps(
            [
                [{"item": "事项甲", "text": "改1", "target": ["p1"], "op": ["edit"], "src": [["u"]]}],
                [{"item": "事项甲", "text": "改2", "target": ["p1"], "op": ["cancel"], "src": [["u"]]}],
            ],
            ensure_ascii=False,
        )
        with self.assertRaisesRegex(ValueError, "重复关闭"):
            parse_five_field_response(dup_close, prior_items, live_history=[], batch_size=2)

        six_items = json.dumps(
            [
                [
                    {"item": f"项{i}", "text": f"值{i}", "target": [None], "op": ["new"], "src": [["u"]]}
                    for i in range(LIVE_MEMORY_LIMIT + 1)
                ],
                [],
            ],
            ensure_ascii=False,
        )
        with self.assertRaisesRegex(ValueError, f"最多 {LIVE_MEMORY_LIMIT} 条"):
            parse_five_field_response(six_items, {}, live_history=[], batch_size=2)

    def test_failed_batch_falls_back_to_durable_pending_and_recovers_on_retry(self) -> None:
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"STENO_LIVE_BATCH_SIZE": "4"}):
            ws = Path(td)
            store = RemeDirectMemoryStore(ws)
            queue = LockedDirectWorkQueue(store)
            engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=False)

            bad_extractor, _ = _make_fake_extractor(ws, ["not-json", "still-not-json"])
            msgs = _turn_msgs(["第一句", "第二句", "第三句", "第四句"])
            res_fail = engine.ingest_messages(
                session_id="s-batch",
                messages=msgs,
                request_id="req-fail-4",
                mode="auto",
                extractor=bad_extractor,
            )
            self.assertFalse(res_fail["ok"])
            self.assertFalse(res_fail["completed_extraction"])
            self.assertTrue(res_fail["recoverable"])
            self.assertEqual(len(res_fail["pending_orders"]), 4)

            ok_extractor, calls = _make_fake_extractor(ws, ["[]"])
            res_ok = engine.ingest_messages(
                session_id="s-batch",
                messages=msgs,
                request_id="req-fail-4",
                mode="auto",
                extractor=ok_extractor,
            )
            self.assertTrue(res_ok["ok"], res_ok)
            self.assertEqual(len(calls), 1)
            self.assertEqual(res_ok["queue_stats"]["pending"], 0)

    def test_unset_or_one_preserves_legacy_per_turn_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            store = RemeDirectMemoryStore(ws)
            queue = LockedDirectWorkQueue(store)
            engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=False)
            extractor, calls = _make_fake_extractor(ws, ["[]", "[]"])

            with patch.dict(os.environ, {"STENO_LIVE_BATCH_SIZE": "1"}):
                res = engine.ingest_messages(
                    session_id="s-batch",
                    messages=_turn_msgs(["轮一", "轮二"]),
                    request_id="req-k1",
                    mode="auto",
                    extractor=extractor,
                )
            self.assertTrue(res["ok"], res)
            self.assertEqual(len(calls), 2)

    def test_non_live_prompt_format_unchanged(self) -> None:
        order = {
            "payload": {
                "policy": "d12p-five-field-direct",
                "instruction": "inst",
                "turn": ["u", "2026-12-30T09:00:00+08:00", "hello"],
                "history": [],
            }
        }
        msgs, _ = build_extraction_messages(order, live=False)
        self.assertNotIn("实时记忆筛选", msgs[0]["content"])
        self.assertNotIn("批量合并抽取", msgs[0]["content"])


if __name__ == "__main__":
    unittest.main()
