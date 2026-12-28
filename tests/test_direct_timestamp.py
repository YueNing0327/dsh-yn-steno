"""Regression tests for sub-second current timestamps and future-turn authorization."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

from reme.config import resolve_app_config
from reme.core.application import Application
from reme.direct import (
    META_SPACE_ID_KEY,
    RemeDirectMemoryStore,
    RemeDirectReextractService,
)
from reme.direct._vendor.steno_direct import models as vendor_models
from reme.direct.store import now_iso as store_now_iso
from reme.enumeration import ComponentEnum


@contextmanager
def _freeze_models_time(frozen_dt: datetime):
    """Freeze ``datetime.now`` inside ``reme.direct._vendor.steno_direct.models``."""
    if frozen_dt.tzinfo is None or frozen_dt.utcoffset() is None:
        raise ValueError("frozen_dt must be timezone-aware")

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is not None:
                return frozen_dt.astimezone(tz)
            return frozen_dt

    with patch.object(vendor_models, "datetime", _FrozenDateTime):
        yield


class _FakeChatModel:
    """Deterministic zero-network local chat model stub for five-field extraction tests."""

    model_name = "fake-local-five-field"
    is_remote = False
    is_host_model = False

    def __init__(self, handler):
        self._handler = handler
        self.calls: list[list[dict[str, str]]] = []

    async def __call__(self, messages):
        self.calls.append(messages)
        order_payload = json.loads(messages[1]["content"])
        reply = self._handler(order_payload, messages)
        if isinstance(reply, str):
            return {"content": reply}
        return {"content": json.dumps(reply, ensure_ascii=False)}


def _build_default_http_app(
    workspace: Path,
    *,
    space_id: str = "timestamp-space",
    port: int = 3496,
    api_token: str = "isolated-ts-token",
):
    """Build a real ReMe 3.4.1 Application + HttpService using default.yaml."""
    config = resolve_app_config(
        log_config=False,
        enable_logo=False,
        log_to_file=False,
        log_to_console=False,
        workspace_dir=str(workspace.resolve()),
        components={"file_store": {"default": {"embedding_store": ""}}},
        service={
            "backend": "http",
            "host": "127.0.0.1",
            "port": port,
            "mcp_enabled": False,
        },
        jobs={
            "index_update_loop": {"enabled": False},
            "digest_watch_loop": {"enabled": False},
            "resource_watch_loop": {"enabled": False},
            "proactive_refresh_cron": {"enabled": False},
            "dream_cron": {"enabled": False},
        },
    )
    app = Application(**config)
    app.context.metadata[META_SPACE_ID_KEY] = space_id
    service = app.context.service
    service.build_service(app, api_token=api_token)
    service.add_jobs(app)
    service.finalize_service(app)
    return app, service.service


class TestDirectTimestampRegression(unittest.TestCase):
    """Verify microsecond preservation in now_iso() without relaxing future authorization."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="reme-direct-ts-")
        self.ws = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_now_iso_preserves_microseconds_timezone_and_second_format_compat(self) -> None:
        self.assertIs(store_now_iso, vendor_models.now_iso)

        tz_plus8 = timezone(timedelta(hours=8))
        frozen_subsec = datetime(2026, 12, 27, 15, 9, 43, 891000, tzinfo=timezone.utc)
        with _freeze_models_time(frozen_subsec):
            self.assertEqual(vendor_models.now_iso(timezone.utc), "2026-12-27T15:09:43.891000+00:00")
            self.assertEqual(vendor_models.now_iso(tz_plus8), "2026-12-27T23:09:43.891000+08:00")

            local_iso = vendor_models.now_iso()
            parsed_local = vendor_models.parse_aware_time(local_iso)
            self.assertIsNotNone(parsed_local.tzinfo)
            self.assertIsNotNone(parsed_local.utcoffset())
            self.assertEqual(parsed_local.microsecond, 891000)
            self.assertEqual(parsed_local, frozen_subsec)

        frozen_exact_sec = datetime(2026, 12, 27, 15, 9, 43, 0, tzinfo=timezone.utc)
        with _freeze_models_time(frozen_exact_sec):
            self.assertEqual(vendor_models.now_iso(timezone.utc), "2026-12-27T15:09:43+00:00")
            self.assertEqual(vendor_models.now_iso(tz_plus8), "2026-12-27T23:09:43+08:00")

            local_sec_iso = vendor_models.now_iso()
            parsed_sec = vendor_models.parse_aware_time(local_sec_iso)
            self.assertIsNotNone(parsed_sec.tzinfo)
            self.assertEqual(parsed_sec.microsecond, 0)
            self.assertEqual(parsed_sec, frozen_exact_sec)

        live_parsed = vendor_models.parse_aware_time(vendor_models.now_iso())
        self.assertIsNotNone(live_parsed.tzinfo)
        self.assertIsNotNone(live_parsed.utcoffset())

    def test_same_second_valid_future_and_legacy_second_timestamps_in_scan(self) -> None:
        store = RemeDirectMemoryStore(self.ws, space_id="ts-scan-space")
        store.save_verbatim_messages(
            "ts-scan",
            [
                {
                    "id": "m_legacy_prev_sec",
                    "role": "user",
                    "content": "旧秒级消息（上一秒）。",
                    "created_at": "2026-12-27T15:09:42Z",
                },
                {
                    "id": "m_legacy_same_sec",
                    "role": "user",
                    "content": "旧秒级消息（同秒整点 UTC）。",
                    "created_at": "2026-12-27T15:09:43+00:00",
                },
                {
                    "id": "m_legacy_tz8",
                    "role": "user",
                    "content": "旧秒级消息（同秒整点 +08:00）。",
                    "created_at": "2026-12-27T23:09:43+08:00",
                },
                {
                    "id": "m_prod_valid",
                    "role": "user",
                    "content": "生产回归：同秒 .782Z 合法消息。",
                    "created_at": "2026-12-27T15:09:43.782Z",
                },
                {
                    "id": "m_same_instant",
                    "role": "user",
                    "content": "边界：与当前 .891Z 同一时刻。",
                    "created_at": "2026-12-27T15:09:43.891Z",
                },
                {
                    "id": "m_same_sec_future_1ms",
                    "role": "user",
                    "content": "同秒未来 1ms，必须拦截。",
                    "created_at": "2026-12-27T15:09:43.892Z",
                },
                {
                    "id": "m_same_sec_future_tz8",
                    "role": "user",
                    "content": "同秒未来 +08:00，必须拦截。",
                    "created_at": "2026-12-27T23:09:43.950+08:00",
                },
                {
                    "id": "m_next_sec_future",
                    "role": "user",
                    "content": "下一秒未来旧格式，必须拦截。",
                    "created_at": "2026-12-27T15:09:44Z",
                },
            ],
        )

        frozen_now = datetime(2026, 12, 27, 15, 9, 43, 891000, tzinfo=timezone.utc)
        with _freeze_models_time(frozen_now):
            turns, stats = store.scan_authorized_turns(include_sessions=["ts-scan"])
            self.assertEqual(
                [t.msg_id for t in turns],
                [
                    "m_legacy_prev_sec",
                    "m_legacy_same_sec",
                    "m_legacy_tz8",
                    "m_prod_valid",
                    "m_same_instant",
                ],
            )
            self.assertEqual(stats["authorizedTurns"], 5)
            self.assertEqual(stats["futureTurns"], 3)

            # Explicit same-second future cutoff_time MUST still be rejected fail-closed.
            with self.assertRaisesRegex(ValueError, "future"):
                store.scan_authorized_turns(
                    include_sessions=["ts-scan"],
                    cutoff_time="2026-12-27T15:09:43.892Z",
                )

            # Explicit same-second valid cutoff_time (.800Z <= .891Z) enforces exact sub-second boundary.
            turns_800, stats_800 = store.scan_authorized_turns(
                include_sessions=["ts-scan"],
                cutoff_time="2026-12-27T15:09:43.800Z",
            )
            self.assertEqual(
                [t.msg_id for t in turns_800],
                [
                    "m_legacy_prev_sec",
                    "m_legacy_same_sec",
                    "m_legacy_tz8",
                    "m_prod_valid",
                ],
            )
            self.assertEqual(stats_800["authorizedTurns"], 4)
            self.assertEqual(stats_800["futureTurns"], 4)

            # Legacy second-level cutoff_time remains compatible and excludes .782Z > .000Z.
            turns_sec, stats_sec = store.scan_authorized_turns(
                include_sessions=["ts-scan"],
                cutoff_time="2026-12-27T15:09:43Z",
            )
            self.assertEqual(
                [t.msg_id for t in turns_sec],
                ["m_legacy_prev_sec", "m_legacy_same_sec", "m_legacy_tz8"],
            )
            self.assertEqual(stats_sec["authorizedTurns"], 3)
            self.assertEqual(stats_sec["futureTurns"], 5)

            # Reextract preview uses now_iso() as default cutoff and sees the same 5 valid / 3 future split.
            preview_res = RemeDirectReextractService(store).preview(mode="queue_only")
            self.assertTrue(preview_res["success"], preview_res)
            self.assertEqual(preview_res["metadata"]["sources"]["authorizedTurns"], 5)
            self.assertEqual(preview_res["metadata"]["sources"]["futureTurns"], 3)

    def test_known_at_same_second_future_is_still_blocked(self) -> None:
        store = RemeDirectMemoryStore(self.ws, space_id="ts-known-space")
        store.save_verbatim_messages(
            "ts-known",
            [
                {
                    "id": "k_valid",
                    "role": "user",
                    "content": "同秒合法 known_at 消息。",
                    "created_at": "2026-12-27T15:09:43.782Z",
                    "known_at": "2026-12-27T15:09:43.850Z",
                },
                {
                    "id": "k_future",
                    "role": "user",
                    "content": "spoken 合法但 known_at 在同秒未来。",
                    "created_at": "2026-12-27T15:09:43.782Z",
                    "known_at": "2026-12-27T15:09:43.950Z",
                },
            ],
        )

        frozen_now = datetime(2026, 12, 27, 15, 9, 43, 891000, tzinfo=timezone.utc)
        with _freeze_models_time(frozen_now):
            turns, stats = store.scan_authorized_turns(include_sessions=["ts-known"])
            self.assertEqual([t.msg_id for t in turns], ["k_valid"])
            self.assertEqual(stats["authorizedTurns"], 1)
            self.assertEqual(stats["futureTurns"], 1)

    def test_exact_second_frozen_now_accepts_legacy_second_and_blocks_subsecond_future(self) -> None:
        store = RemeDirectMemoryStore(self.ws, space_id="ts-exact-space")
        store.save_verbatim_messages(
            "ts-exact",
            [
                {
                    "id": "m_past_ms",
                    "role": "user",
                    "content": "上一秒末尾 .999Z 消息。",
                    "created_at": "2026-12-27T15:09:42.999Z",
                },
                {
                    "id": "m_exact_sec",
                    "role": "user",
                    "content": "整秒边界 43Z 消息。",
                    "created_at": "2026-12-27T15:09:43Z",
                },
                {
                    "id": "m_future_1us",
                    "role": "user",
                    "content": "未来 1 微秒必须拦截。",
                    "created_at": "2026-12-27T15:09:43.000001Z",
                },
            ],
        )

        frozen_exact = datetime(2026, 12, 27, 15, 9, 43, 0, tzinfo=timezone.utc)
        with _freeze_models_time(frozen_exact):
            turns, stats = store.scan_authorized_turns(include_sessions=["ts-exact"])
            self.assertEqual([t.msg_id for t in turns], ["m_past_ms", "m_exact_sec"])
            self.assertEqual(stats["authorizedTurns"], 2)
            self.assertEqual(stats["futureTurns"], 1)

    def test_auto_memory_e2e_same_second_782z_writes_summary_and_blocks_future(self) -> None:
        async def _scenario() -> None:
            app, api = _build_default_http_app(self.ws, space_id="prod-ts-space")
            seen_turns: list[str] = []

            def _handler(payload: dict[str, Any], _msgs: list[dict[str, str]]):
                turn_text = payload["turn"][2]
                seen_turns.append(turn_text)
                self.assertNotIn("未来毫秒消息", turn_text)
                if "项目评审会" in turn_text:
                    return [
                        {
                            "item": "项目评审会",
                            "text": "明天下午三点在星河厅开项目评审会。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                        }
                    ]
                return [
                    {
                        "item": "周报提交",
                        "text": "每周二提交周报。",
                        "target": [None],
                        "op": ["new"],
                        "src": [["u"]],
                    }
                ]

            fake_model = _FakeChatModel(_handler)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=fake_model)

            frozen_now = datetime(2026, 12, 27, 15, 9, 43, 891000, tzinfo=timezone.utc)
            async with api.router.lifespan_context(api):
                with _freeze_models_time(frozen_now):
                    resp = await app.run_job(
                        "auto_memory",
                        session_id="prod-same-sec",
                        messages=[
                            {
                                "id": "u-legacy",
                                "role": "user",
                                "content": "旧秒级时间戳记录：每周二提交周报。",
                                "created_at": "2026-12-27T15:09:42Z",
                            },
                            {
                                "id": "u-782",
                                "role": "user",
                                "content": "明天下午三点在星河厅开项目评审会。",
                                "created_at": "2026-12-27T15:09:43.782Z",
                            },
                            {
                                "id": "u-future",
                                "role": "user",
                                "content": "未来毫秒消息绝对不能被提取。",
                                "created_at": "2026-12-27T15:09:43.950Z",
                            },
                        ],
                    )
                    self.assertTrue(resp.success, resp.answer)
                    meta = resp.metadata
                    self.assertTrue(meta["transcript_saved"])
                    self.assertEqual(meta["total_messages"], 3)
                    self.assertEqual(meta["scan_stats"]["authorizedTurns"], 2)
                    self.assertEqual(meta["scan_stats"]["futureTurns"], 1)
                    self.assertEqual(len(meta["committed_records"]), 2)
                    self.assertEqual(len(meta["created_paths"]), 2)
                    self.assertEqual(len(fake_model.calls), 2)
                    self.assertEqual(len(seen_turns), 2)
                    self.assertTrue(any("项目评审会" in text for text in seen_turns))
                    self.assertTrue(any("每周二提交周报" in text for text in seen_turns))

                    for rel_path in meta["created_paths"]:
                        self.assertTrue((self.ws / rel_path).is_file(), f"missing summary: {rel_path}")

                    # Explicit same-second future cutoff_time on auto_memory must fail closed.
                    bad_cutoff = await app.run_job(
                        "auto_memory",
                        session_id="prod-same-sec-future-cutoff",
                        cutoff_time="2026-12-27T15:09:43.892Z",
                        messages=[
                            {
                                "id": "u-blocked",
                                "role": "user",
                                "content": "带未来截止时间的请求。",
                                "created_at": "2026-12-27T15:09:43.782Z",
                            }
                        ],
                    )
                    self.assertFalse(bad_cutoff.success)
                    self.assertEqual(bad_cutoff.metadata["errorCode"], "INVALID_REQUEST")
                    self.assertIn("future", bad_cutoff.answer.lower())

        asyncio.run(_scenario())


if __name__ == "__main__":
    unittest.main()
