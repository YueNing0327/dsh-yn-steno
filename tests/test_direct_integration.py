"""Isolated integration tests for ReMe 3.4.1 direct long-term memory default chain.

Covers:
1. Built-in step registration & ReMe 3.4.1 default.yaml startup chain (legacy rollback removed).
2. Updatable source-sync verification (sync_sources --check).
3. Missing model -> fail-closed error, verbatim transcript preserved, pending queue recoverable once model is added.
4. Real reading engine (twinwake.steno_v3.five4_engine + reme_adapter) target resolution via relative path,
   and proving `add` / `confirm` are NEVER mistaken for `supersedes`.
5. One-click reextract (`POST /direct_reextract`): honest completion (`queue_only` NEVER claims `completed`),
   missing/remote model fail-closed, model-driven shadow build -> validation -> swap -> rollback,
   and byte-for-byte protection of manual / unsourced / legacy notes.
6. Dream & daily_reindex: legacy dream disabled, zero LLM calls, daily index lists ONLY long-term summaries,
   handwritten blocks preserved, and unreadable index fails closed.
7. DSH HostTransport isolation: allowed for active live auto_memory, blocked (BINDING_MISMATCH) for historical reextract.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

import frontmatter
import httpx

from reme.config import resolve_app_config
from reme.constants import REME_API_TOKEN_HEADER
from reme.core.application import Application
from reme.core.registry import R
from reme.direct import (
    ENV_STENO_DIRECT,
    META_SPACE_ID_KEY,
    RemeDirectMemoryStore,
    is_steno_direct_enabled,
)
from reme.direct.sync_sources import sync_sources
from reme.enumeration import ComponentEnum
from reme.twinwake.search import _project_chunks_cached
from reme.twinwake.steno_v3.five4_engine import build_links_and_status
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.reme_adapter import evidence_map_to_records, run_reme_with_steno_v3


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
        user_content = messages[-1]["content"]
        # Correction prompts pass validation error in the last user message; original payload is messages[1].
        order_payload = json.loads(messages[1]["content"])
        reply = self._handler(order_payload, messages)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return {"content": reply}
        return {"content": json.dumps(reply, ensure_ascii=False)}


def _build_default_http_app(
    workspace: Path,
    *,
    space_id: str = "isolated-space",
    port: int = 3497,
    api_token: str = "isolated-test-token",
    extra_components: dict[str, Any] | None = None,
    extra_jobs: dict[str, Any] | None = None,
):
    """Build a real ReMe 3.4.1 Application + HttpService using default.yaml directly."""
    components: dict[str, Any] = {
        "file_store": {"default": {"embedding_store": ""}},
    }
    if extra_components:
        for k, v in extra_components.items():
            components[k] = v

    jobs: dict[str, Any] = {
        "index_update_loop": {"enabled": False},
        "digest_watch_loop": {"enabled": False},
        "resource_watch_loop": {"enabled": False},
        "proactive_refresh_cron": {"enabled": False},
        "dream_cron": {"enabled": False},
    }
    if extra_jobs:
        jobs.update(extra_jobs)

    config = resolve_app_config(
        log_config=False,
        enable_logo=False,
        log_to_file=False,
        log_to_console=False,
        workspace_dir=str(workspace.resolve()),
        components=components,
        service={
            "backend": "http",
            "host": "127.0.0.1",
            "port": port,
            "mcp_enabled": False,
        },
        jobs=jobs,
    )
    app = Application(**config)
    app.context.metadata[META_SPACE_ID_KEY] = space_id
    service = app.context.service
    service.build_service(app, api_token=api_token)
    service.add_jobs(app)
    service.finalize_service(app)
    return app, service.service


class TestDirectDefaultIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="reme-direct-int-")
        self.ws = Path(self._tmp.name)
        self.token = "isolated-direct-token"
        self.headers = {REME_API_TOKEN_HEADER: self.token}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_default_startup_chain_registration_rollback_and_sync_check(self) -> None:
        for step_name in (
            "direct_auto_memory_step",
            "direct_dream_step",
            "direct_daily_reindex_step",
            "direct_reextract_step",
            "direct_queue_step",
        ):
            self.assertIsNotNone(R.get(ComponentEnum.STEP, step_name), f"unregistered step: {step_name}")

        cfg_default = resolve_app_config(log_config=False, workspace_dir=str(self.ws))
        self.assertEqual([s["backend"] for s in cfg_default["jobs"]["auto_memory"]["steps"]], ["direct_auto_memory_step"])
        self.assertEqual([s["backend"] for s in cfg_default["jobs"]["auto_dream"]["steps"]], ["direct_dream_step"])
        self.assertEqual([s["backend"] for s in cfg_default["jobs"]["dream_cron"]["steps"]], ["direct_dream_step"])
        self.assertEqual([s["backend"] for s in cfg_default["jobs"]["daily_reindex"]["steps"]], ["direct_daily_reindex_step"])
        self.assertEqual([s["backend"] for s in cfg_default["jobs"]["direct_reextract"]["steps"]], ["direct_reextract_step"])
        self.assertEqual([s["backend"] for s in cfg_default["jobs"]["direct_queue"]["steps"]], ["direct_queue_step"])

        # Legacy ReMe memory/dream steps are retired and no longer registered.
        for retired_step in (
            "auto_memory_step",
            "auto_memory_cc_step",
            "dream_extract_step",
            "dream_integrate_step",
            "dream_finish_step",
        ):
            self.assertIsNone(R.get(ComponentEnum.STEP, retired_step), f"retired step still registered: {retired_step}")

        # REME_STENO_DIRECT=0 is a safe no-op now that direct long-term memory is the sole pipeline.
        self.assertTrue(is_steno_direct_enabled({ENV_STENO_DIRECT: "0"}))
        cfg_env_zero = resolve_app_config(
            log_config=False,
            workspace_dir=str(self.ws),
            _environment={ENV_STENO_DIRECT: "0"},
        )
        self.assertEqual([s["backend"] for s in cfg_env_zero["jobs"]["auto_memory"]["steps"]], ["direct_auto_memory_step"])
        self.assertEqual([s["backend"] for s in cfg_env_zero["jobs"]["auto_dream"]["steps"]], ["direct_dream_step"])
        self.assertEqual([s["backend"] for s in cfg_env_zero["jobs"]["dream_cron"]["steps"]], ["direct_dream_step"])
        self.assertEqual([s["backend"] for s in cfg_env_zero["jobs"]["daily_reindex"]["steps"]], ["direct_daily_reindex_step"])
        self.assertNotIn("auto_memory_cc", cfg_default["jobs"])
        self.assertNotIn("dream", cfg_default["components"]["file_catalog"])

        # Verify vendored manifest integrity and sync_sources --check on an isolated copy
        # (hermetic against concurrent upstream edits outside repo/).
        vendor_root = Path(__file__).resolve().parents[1] / "reme" / "direct" / "_vendor"
        manifest = json.loads((vendor_root / "SYNC_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "steno-direct-vendor-manifest-v1")
        for rel_path, entry in manifest["files"].items():
            fp = vendor_root / rel_path
            self.assertTrue(fp.is_file(), f"missing vendored file: {rel_path}")
        sync_res = sync_sources(
            vendor_root=vendor_root,
            backend_src=vendor_root / "steno_direct",
            adapter_src=vendor_root / "steno_model_adapter",
            check_only=True,
        )
        self.assertTrue(sync_res["ok"], sync_res)
        self.assertEqual(sync_res["drifted"], [])

    def test_missing_model_fails_closed_retains_transcript_and_recovers(self) -> None:
        async def _scenario() -> None:
            app, api = _build_default_http_app(self.ws, space_id="rec-space", api_token=self.token)

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3497") as client:
                    # 1. Capability reports no model configured by default.
                    cap = await client.post(
                        "/direct_queue",
                        headers=self.headers,
                        json={"action": "capability", "spaceId": "rec-space"},
                    )
                    self.assertEqual(cap.status_code, 200)
                    cap_meta = cap.json()["metadata"]
                    self.assertFalse(cap_meta["autoMemory"]["available"])
                    self.assertEqual(cap_meta["autoMemory"]["errorCode"], "MODEL_UNCONFIGURED")
                    self.assertFalse(cap_meta["reextract"]["available"])

                    # 2. Default POST /auto_memory without model fails safely, preserves verbatim transcript
                    #    and retains pending orders for recovery (also tests naive timestamp coercion).
                    res = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "sess-recover-1",
                            "messages": [
                                {
                                    "id": "r1",
                                    "role": "user",
                                    "content": "灯塔阅读会定在11月5日晚上7点。",
                                    "created_at": "2026-11-01T10:00:00",
                                },
                                {
                                    "id": "r2",
                                    "role": "assistant",
                                    "content": "记下了。",
                                    "created_at": "2026-11-01T10:00:05+08:00",
                                },
                                {
                                    "id": "r3",
                                    "role": "user",
                                    "content": "灯塔阅读会改到11月12日晚上8点。",
                                    "created_at": "2026-11-02T11:00:00+08:00",
                                },
                            ],
                        },
                    )
                    self.assertEqual(res.status_code, 200)
                    body = res.json()
                    self.assertFalse(body["success"], body)
                    self.assertEqual(body["metadata"]["errorCode"], "MODEL_UNCONFIGURED")
                    self.assertTrue(body["metadata"]["transcript_saved"])
                    self.assertTrue(body["metadata"]["recoverable"])
                    self.assertFalse(body["metadata"]["standalone_session_summary_created"])
                    self.assertEqual(len(body["metadata"]["pending_orders"]), 2)

                    # Raw transcript exists verbatim; zero standalone session summaries written.
                    transcript = self.ws / "session" / "dialog" / "sess-recover-1.jsonl"
                    self.assertTrue(transcript.is_file())
                    self.assertIn("灯塔阅读会改到11月12日晚上8点", transcript.read_text(encoding="utf-8"))
                    self.assertFalse((self.ws / "daily" / "2026-11-01").exists())
                    self.assertFalse((self.ws / "daily" / "2026-11-02").exists())

                    # 3. Configure an authorized local model via ReMe's standard update_component API.
                    def _handler(payload, _msgs):
                        turn_text = payload["turn"][2]
                        history = payload["history"]
                        if "11月5日" in turn_text:
                            return [
                                {
                                    "item": "灯塔阅读会",
                                    "text": "灯塔阅读会定在11月5日晚上7点。",
                                    "target": [None],
                                    "op": ["new"],
                                    "src": [["u"]],
                                }
                            ]
                        # Recovery MUST refresh candidate bank so turn 2 sees turn 1 as p1!
                        self.assertEqual(len(history), 1, f"expected refreshed p1 candidate, got {history}")
                        self.assertEqual(history[0][0], "p1")
                        self.assertEqual(history[0][1], "灯塔阅读会")
                        return [
                            {
                                "item": "灯塔阅读会",
                                "text": "灯塔阅读会改到11月12日晚上8点。",
                                "target": ["p1"],
                                "op": ["edit"],
                                "src": [["u"]],
                            }
                        ]

                    fake_model = _FakeChatModel(_handler)
                    await app.update_component(ComponentEnum.AS_LLM, "default", model=fake_model)

                    # 4. Recover all pending orders via POST /direct_queue action=retry_pending.
                    rec = await client.post(
                        "/direct_queue",
                        headers=self.headers,
                        json={"action": "retry_pending", "spaceId": "rec-space"},
                    )
                    self.assertEqual(rec.status_code, 200)
                    rec_body = rec.json()
                    self.assertTrue(rec_body["success"], rec_body)
                    self.assertEqual(rec_body["metadata"]["processed"], 2)
                    self.assertEqual(rec_body["metadata"]["remaining_pending"], 0)
                    self.assertEqual(len(rec_body["metadata"]["created_paths"]), 2)

                    # 5. Native ReMe 3.4.1 /search immediately finds the recovered long-term summary.
                    sr = await client.post(
                        "/search",
                        headers=self.headers,
                        json={"query": "灯塔阅读会 11月12日", "limit": 5},
                    )
                    self.assertEqual(sr.status_code, 200)
                    self.assertIn("11月12日", sr.json()["answer"])

        asyncio.run(_scenario())

    def test_real_reading_engine_target_resolution_and_add_not_supersedes(self) -> None:
        """Prove through real ReMe chunking + twinwake.steno_v3.five4_engine that:
        1. `add` and `confirm` NEVER supersede their parent note.
        2. `edit` emits workspace-relative path in `supersedes_ids` resolved by `five4_engine`.
        3. `drop` marks target superseded and drop record cancelled.
        """

        async def _scenario() -> None:
            app, api = _build_default_http_app(self.ws, space_id="read-space", api_token=self.token)

            def _handler(payload, _msgs):
                text = payload["turn"][2]
                history = payload["history"]
                alias_by_item = {row[1]: row[0] for row in history}
                primary_lighthouse = next(
                    (row[0] for row in history if row[1] == "灯塔阅读会" and "11月5日" in row[3]),
                    alias_by_item.get("灯塔阅读会"),
                )
                if "书店二楼" in text and "确认" not in text:
                    return [
                        {
                            "item": "灯塔阅读会",
                            "text": "灯塔阅读会定在11月5日晚上7点，在书店二楼。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                        }
                    ]
                if "带《三体》" in text:
                    return [
                        {
                            "item": "灯塔阅读会",
                            "text": "灯塔阅读会需要携带《三体》平装本。",
                            "target": [primary_lighthouse],
                            "op": ["add"],
                            "src": [["u"]],
                        }
                    ]
                if "确认灯塔阅读会" in text:
                    return [
                        {
                            "item": "灯塔阅读会",
                            "text": "确认灯塔阅读会仍在书店二楼举办。",
                            "target": [primary_lighthouse],
                            "op": ["confirm"],
                            "src": [["u"]],
                        }
                    ]
                if "改到11月12日" in text:
                    return [
                        {
                            "item": "灯塔阅读会",
                            "text": "灯塔阅读会改到11月12日晚上8点。",
                            "target": [primary_lighthouse],
                            "op": ["edit"],
                            "src": [["u"]],
                        }
                    ]
                if "周末露营定在周六" in text:
                    return [
                        {
                            "item": "周末露营",
                            "text": "周末露营定在周六去东山。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                        }
                    ]
                return [
                    {
                        "item": "周末露营",
                        "text": "周末露营计划放弃不再安排。",
                        "target": [alias_by_item["周末露营"]],
                        "op": ["drop"],
                        "src": [["u"]],
                    }
                ]

            await app.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_handler))

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3497") as client:
                    # Step A: new + add + confirm -> verify parent is NOT superseded!
                    r1 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "s-chain",
                            "messages": [
                                {
                                    "id": "c1",
                                    "role": "user",
                                    "content": "灯塔阅读会定在11月5日晚上7点，在书店二楼。",
                                    "created_at": "2026-11-01T10:00:00+08:00",
                                },
                                {
                                    "id": "c2",
                                    "role": "user",
                                    "content": "补充一下，灯塔阅读会要带《三体》平装本。",
                                    "created_at": "2026-11-02T10:00:00+08:00",
                                },
                                {
                                    "id": "c3",
                                    "role": "user",
                                    "content": "确认灯塔阅读会按原计划在书店二楼办。",
                                    "created_at": "2026-11-03T10:00:00+08:00",
                                },
                            ],
                        },
                    )
                    self.assertEqual(r1.status_code, 200)
                    r1_body = r1.json()
                    self.assertTrue(r1_body["success"], r1_body)
                    p_new, p_add, p_confirm = r1_body["metadata"]["created_paths"]

                    # Inspect frontmatter of add & confirm notes: must NOT carry supersedes_ids / target / five4_target!
                    for rel_path in (p_add, p_confirm):
                        post = frontmatter.loads((self.ws / rel_path).read_text(encoding="utf-8"))
                        self.assertNotIn("supersedes_ids", post.metadata)
                        self.assertNotIn("five4_target", post.metadata)
                        self.assertNotIn("target", post.metadata)
                        self.assertEqual(post.metadata.get("related_target_path"), p_new)

                    file_store = app.context.components["file_store"]["default"]
                    now_dt = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
                    ev_map, _ = _project_chunks_cached(
                        file_store.file_chunks.values(),
                        session_dir="session",
                        visibility=None,
                        now=now_dt,
                    )
                    view_before_edit = build_authorized_view(
                        query="灯塔阅读会",
                        raw_records=evidence_map_to_records(ev_map),
                        now=now_dt,
                    )
                    sup_map_1, head_map_1, status_map_1 = build_links_and_status(view_before_edit.records)
                    self.assertEqual(sup_map_1, {}, f"add/confirm must NOT create supersedes edges: {sup_map_1}")
                    self.assertEqual(head_map_1, {})
                    self.assertNotIn("superseded", status_map_1.values())

                    # Step B: edit + new/drop -> verify real reading engine resolves relative-path targets!
                    r2 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "s-chain",
                            "messages": [
                                {
                                    "id": "c4",
                                    "role": "user",
                                    "content": "灯塔阅读会改到11月12日晚上8点。",
                                    "created_at": "2026-11-04T10:00:00+08:00",
                                },
                                {
                                    "id": "c5",
                                    "role": "user",
                                    "content": "周末露营定在周六去东山。",
                                    "created_at": "2026-11-05T10:00:00+08:00",
                                },
                                {
                                    "id": "c6",
                                    "role": "user",
                                    "content": "周末露营计划放弃不去了。",
                                    "created_at": "2026-11-06T10:00:00+08:00",
                                },
                            ],
                        },
                    )
                    self.assertEqual(r2.status_code, 200)
                    r2_body = r2.json()
                    self.assertTrue(r2_body["success"], r2_body)
                    p_edit, p_camp_new, p_camp_drop = r2_body["metadata"]["created_paths"]

                    edit_post = frontmatter.loads((self.ws / p_edit).read_text(encoding="utf-8"))
                    self.assertEqual(edit_post.metadata.get("supersedes_ids"), [p_new])
                    self.assertEqual(edit_post.metadata.get("five4_target"), p_new)

                    drop_post = frontmatter.loads((self.ws / p_camp_drop).read_text(encoding="utf-8"))
                    self.assertEqual(drop_post.metadata.get("op"), "drop")
                    self.assertEqual(drop_post.metadata.get("five4_op"), "retract")
                    self.assertEqual(drop_post.metadata.get("supersedes_ids"), [p_camp_new])

                    ev_map_2, _ = _project_chunks_cached(
                        file_store.file_chunks.values(),
                        session_dir="session",
                        visibility=None,
                        now=now_dt,
                    )
                    view_after = build_authorized_view(
                        query="灯塔阅读会",
                        raw_records=evidence_map_to_records(ev_map_2),
                        now=now_dt,
                    )
                    chunks_by_path: dict[str, set[str]] = {}
                    for rec in view_after.records:
                        chunks_by_path.setdefault(rec.path, set()).add(rec.record_id)
                    sup_map_2, head_map_2, status_map_2 = build_links_and_status(view_after.records)

                    # Edit resolves p_new via workspace-relative path (across all chunks of the note)!
                    for edit_cid in chunks_by_path[p_edit]:
                        self.assertTrue(chunks_by_path[p_new].issubset(set(sup_map_2[edit_cid])))
                        self.assertEqual(status_map_2[edit_cid], "latest_update")
                    for old_cid in chunks_by_path[p_new]:
                        self.assertEqual(set(head_map_2[old_cid]), chunks_by_path[p_edit])
                        self.assertEqual(status_map_2[old_cid], "superseded")

                    # Add and confirm remain untouched (NOT superseded)!
                    for add_cid in chunks_by_path[p_add]:
                        self.assertNotEqual(status_map_2.get(add_cid), "superseded")
                    for conf_cid in chunks_by_path[p_confirm]:
                        self.assertNotEqual(status_map_2.get(conf_cid), "superseded")

                    # Drop resolves p_camp_new via relative path and marks drop as cancelled!
                    for drop_cid in chunks_by_path[p_camp_drop]:
                        self.assertTrue(chunks_by_path[p_camp_new].issubset(set(sup_map_2[drop_cid])))
                        self.assertEqual(status_map_2[drop_cid], "cancelled")
                    for camp_cid in chunks_by_path[p_camp_new]:
                        self.assertEqual(status_map_2[camp_cid], "superseded")

                    # Full real Steno v3 pipeline renders old->new status labels accurately!
                    receipt = run_reme_with_steno_v3(query="灯塔阅读会什么时候", evidence_map=ev_map_2, now=now_dt)
                    self.assertTrue(receipt.commit_ok)
                    self.assertIn("历史旧值→已被更新", receipt.text)
                    self.assertIn("最新生效", receipt.text)
                    self.assertIn("11月12日", receipt.text)

        asyncio.run(_scenario())

    def test_reextract_honest_completion_model_driven_protection_and_rollback(self) -> None:
        """Verify reextract:
        - missing model fails closed on preview & start
        - queue_only NEVER claims completed (returns pending_model + QUEUE_ONLY_INCOMPLETE)
        - remote model blocked by default with secret redaction
        - authorized model executes shadow build -> swap -> rollback
        - manual / unsourced / legacy notes & handwritten daily blocks remain byte-identical
        """

        async def _scenario() -> None:
            app, api = _build_default_http_app(self.ws, space_id="reex-space", api_token=self.token)

            # Seed protected manual, unsourced, legacy session summary, and handwritten daily index!
            manual_note = self.ws / "digest" / "manual-guide.md"
            manual_note.parent.mkdir(parents=True, exist_ok=True)
            manual_content = "---\nname: manual-guide\ndescription: 手工笔记\n---\n\n绝不能丢失的手工笔记。\n"
            manual_note.write_text(manual_content, encoding="utf-8")

            unsourced_in_direct = self.ws / "digest" / "direct" / "unsourced-handwritten.md"
            unsourced_in_direct.parent.mkdir(parents=True, exist_ok=True)
            unsourced_content = "---\nname: unsourced\ndescription: 无源手写\n---\n\n放在direct里的手写笔记。\n"
            unsourced_in_direct.write_text(unsourced_content, encoding="utf-8")

            legacy_session = self.ws / "daily" / "2026-11-10" / "old-session.md"
            legacy_session.parent.mkdir(parents=True, exist_ok=True)
            legacy_content = "---\nname: old-session\ndescription: 历史会话摘要\nsession_id: legacy-0\n---\n\n旧会话摘要。\n"
            legacy_session.write_text(legacy_content, encoding="utf-8")

            daily_idx = self.ws / "daily" / "2026-11-10.md"
            daily_idx.write_text(
                "---\nname: 2026-11-10\ndescription: custom\n---\n\n## 我的手写备忘\n保留这段手写文字。\n",
                encoding="utf-8",
            )

            # Save an authorized verbatim transcript directly via store.
            store = RemeDirectMemoryStore(self.ws, space_id="reex-space")
            store.save_verbatim_messages(
                "reex-s1",
                [
                    {
                        "id": "m1",
                        "role": "user",
                        "content": "周五例会地点改在三楼蓝鲸会议室。",
                        "created_at": "2026-11-10T09:30:00+08:00",
                    },
                    {
                        "id": "m2",
                        "role": "assistant",
                        "content": "好的。",
                        "created_at": "2026-11-10T09:30:05+08:00",
                    },
                ],
            )

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3497") as client:
                    # Case A: No model configured -> preview blocks & start fails closed with MODEL_UNCONFIGURED.
                    p_nomodel = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "reex-space"},
                    )
                    self.assertEqual(p_nomodel.status_code, 200)
                    pm = p_nomodel.json()["metadata"]
                    self.assertEqual(pm["mode"], "model")
                    self.assertFalse(pm["canStart"])
                    self.assertEqual(pm["modelErrorCode"], "MODEL_UNCONFIGURED")
                    self.assertEqual(pm["protection"]["protectedCount"], 3)

                    s_nomodel = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "start", "spaceId": "reex-space", "previewId": pm["previewId"], "wait": True},
                    )
                    self.assertEqual(s_nomodel.status_code, 200)
                    sm = s_nomodel.json()
                    self.assertFalse(sm["success"])
                    self.assertEqual(sm["metadata"]["errorCode"], "MODEL_UNCONFIGURED")
                    self.assertFalse(sm["metadata"]["completedRebuild"])
                    self.assertTrue(sm["metadata"]["recoverable"])
                    self.assertTrue(sm["metadata"]["liveStoreUntouched"])

                    # Case B: Explicit queue_only MUST NOT claim status="completed"!
                    p_q = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "reex-space", "mode": "queue_only"},
                    )
                    pq_meta = p_q.json()["metadata"]
                    self.assertFalse(pq_meta["impact"]["willRebuildManagedDirect"])

                    s_q = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "reex-space",
                            "previewId": pq_meta["previewId"],
                            "wait": False,
                        },
                    )
                    sq_body = s_q.json()
                    self.assertFalse(sq_body["success"], sq_body)
                    self.assertNotEqual(sq_body["metadata"]["status"], "completed")
                    self.assertEqual(sq_body["metadata"]["status"], "pending_model")
                    self.assertEqual(sq_body["metadata"]["errorCode"], "QUEUE_ONLY_INCOMPLETE")
                    self.assertFalse(sq_body["metadata"]["completedRebuild"])
                    self.assertTrue(sq_body["metadata"]["recoverable"])

                    # Case C: Remote model configured without opt-in -> blocked with REMOTE_MODEL_DISABLED, zero secret leak!
                    as_llm = app.context.components["as_llm"]["default"]
                    orig_cred = dict(as_llm.kwargs.get("credential") or {})
                    as_llm.kwargs["credential"] = {
                        "api_key": "sk-super-secret-leak-check-123456",
                        "base_url": "https://api.example.invalid/v1",
                    }
                    p_remote = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "reex-space", "mode": "model"},
                    )
                    pr_text = p_remote.text
                    self.assertNotIn("sk-super-secret-leak-check-123456", pr_text)
                    self.assertFalse(p_remote.json()["metadata"]["canStart"])
                    self.assertEqual(p_remote.json()["metadata"]["modelErrorCode"], "REMOTE_MODEL_DISABLED")
                    as_llm.kwargs["credential"] = orig_cred

                    # Case D: Failing model during shadow build -> typed error, live workspace untouched!
                    bad_model = _FakeChatModel(lambda _p, _m: "not valid json at all")
                    await app.update_component(ComponentEnum.AS_LLM, "default", model=bad_model)
                    p_bad = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "reex-space", "mode": "model"},
                    )
                    self.assertTrue(p_bad.json()["metadata"]["canStart"])
                    s_bad = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "reex-space",
                            "previewId": p_bad.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertFalse(s_bad.json()["success"])
                    self.assertEqual(s_bad.json()["metadata"]["errorCode"], "INVALID_MODEL_OUTPUT")
                    self.assertEqual(manual_note.read_text(encoding="utf-8"), manual_content)

                    # Case E: Authorized model completes shadow build -> swap -> reindex -> rollback!
                    # Exercise the exact wire shape sent by direct-rebuild-connector.mjs (`mode="llm"` + `confirmRealModel=True`).
                    good_model = _FakeChatModel(
                        lambda _p, _m: [
                            {
                                "item": "周五例会地点",
                                "text": "周五例会地点在三楼蓝鲸会议室。",
                                "target": [None],
                                "op": ["new"],
                                "src": [["u"]],
                            }
                        ]
                    )
                    await app.update_component(ComponentEnum.AS_LLM, "default", model=good_model)
                    p_ok = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "reex-space", "mode": "llm", "updateDailyIndex": True},
                    )
                    pok_meta = p_ok.json()["metadata"]
                    self.assertTrue(pok_meta["canStart"])
                    self.assertTrue(pok_meta["realModelAllowed"])
                    self.assertTrue(pok_meta["willInvokeRealModel"])

                    s_ok = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "reex-space",
                            "previewId": pok_meta["previewId"],
                            "confirmRealModel": True,
                            "wait": True,
                        },
                    )
                    sok_body = s_ok.json()
                    self.assertTrue(sok_body["success"], sok_body)
                    self.assertEqual(sok_body["metadata"]["status"], "completed")
                    self.assertTrue(sok_body["metadata"]["completedRebuild"])
                    self.assertTrue(sok_body["metadata"]["rollbackAvailable"])
                    self.assertEqual(sok_body["metadata"]["counts"]["createdSummaryFiles"], 1)
                    job_id = sok_body["metadata"]["jobId"]

                    # Verify protected notes + handwritten daily block intact, daily index links ONLY digest/direct/!
                    self.assertEqual(manual_note.read_text(encoding="utf-8"), manual_content)
                    self.assertEqual(unsourced_in_direct.read_text(encoding="utf-8"), unsourced_content)
                    self.assertEqual(legacy_session.read_text(encoding="utf-8"), legacy_content)
                    idx_after = daily_idx.read_text(encoding="utf-8")
                    self.assertIn("保留这段手写文字。", idx_after)
                    self.assertIn("digest/direct/2026-11-10/", idx_after)
                    self.assertNotIn("old-session.md", idx_after)

                    # Search finds rebuilt summary!
                    sr = await client.post("/search", headers=self.headers, json={"query": "蓝鲸会议室", "limit": 5})
                    self.assertIn("蓝鲸会议室", sr.json()["answer"])

                    # Rollback restores pre-rebuild state while keeping all 3 protected notes intact!
                    rb = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "rollback", "spaceId": "reex-space", "jobId": job_id},
                    )
                    self.assertTrue(rb.json()["success"], rb.json())
                    self.assertEqual(rb.json()["metadata"]["status"], "rolled_back")
                    self.assertEqual(rb.json()["metadata"]["protectedFilesVerified"], 3)
                    self.assertEqual(manual_note.read_text(encoding="utf-8"), manual_content)
                    self.assertEqual(unsourced_in_direct.read_text(encoding="utf-8"), unsourced_content)
                    self.assertEqual(legacy_session.read_text(encoding="utf-8"), legacy_content)

        asyncio.run(_scenario())

    def test_dream_disabled_and_daily_reindex_long_term_only_and_fail_closed(self) -> None:
        async def _scenario() -> None:
            app, api = _build_default_http_app(self.ws, space_id="dream-space", api_token=self.token)
            await app.update_component(
                ComponentEnum.AS_LLM,
                "default",
                model=_FakeChatModel(
                    lambda _p, _m: [
                        {
                            "item": "体检预约",
                            "text": "预约了11月15日上午九点体检。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                        }
                    ]
                ),
            )

            # Plant a legacy session summary under daily/2026-11-10/old-sess.md.
            legacy_note = self.ws / "daily" / "2026-11-10" / "old-sess.md"
            legacy_note.parent.mkdir(parents=True, exist_ok=True)
            legacy_note.write_text(
                "---\nname: old-sess\ndescription: 旧会话摘要\nsession_id: old-1\n---\n\nLEGACY_SHOULD_NOT_BE_LISTED\n",
                encoding="utf-8",
            )

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3497") as client:
                    am = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "s-dream",
                            "messages": [
                                {
                                    "id": "d1",
                                    "role": "user",
                                    "content": "预约了11月15日上午九点体检。",
                                    "created_at": "2026-11-10T08:00:00+08:00",
                                }
                            ],
                        },
                    )
                    self.assertTrue(am.json()["success"], am.json())
                    summary_path = am.json()["metadata"]["created_paths"][0]

                    # POST /auto_dream runs direct_dream_step (legacy dream disabled, zero LLM calls).
                    dr = await client.post("/auto_dream", headers=self.headers, json={})
                    self.assertTrue(dr.json()["success"])
                    self.assertTrue(dr.json()["metadata"]["legacyDreamDisabled"])
                    self.assertTrue(dr.json()["metadata"]["secondaryDistillationBlocked"])
                    self.assertFalse(dr.json()["metadata"]["invokedLLM"])

                    # POST /daily_reindex runs direct_daily_reindex_step: lists ONLY digest/direct/ summaries!
                    ri = await client.post("/daily_reindex", headers=self.headers, json={"date": "2026-11-10"})
                    self.assertTrue(ri.json()["success"], ri.json())
                    self.assertEqual(ri.json()["metadata"]["daily_index_mode"], "long_term_pointers_only")
                    self.assertEqual(ri.json()["metadata"]["targets"], [summary_path])
                    day_text = (self.ws / "daily" / "2026-11-10.md").read_text(encoding="utf-8")
                    self.assertIn(summary_path, day_text)
                    self.assertNotIn("old-sess.md", day_text)

                    # Corrupt daily index file -> fail-closed without destroying original bytes!
                    damaged = self.ws / "daily" / "2026-11-11.md"
                    damaged_bytes = b"---\ntags: [\n---\nhandwritten\n"
                    damaged.write_bytes(damaged_bytes)
                    ri_bad = await client.post("/daily_reindex", headers=self.headers, json={"date": "2026-11-11"})
                    self.assertFalse(ri_bad.json()["success"])
                    self.assertIn("unreadable", ri_bad.json()["answer"])
                    self.assertEqual(damaged.read_bytes(), damaged_bytes)

        asyncio.run(_scenario())

    def test_dsh_host_transport_scoped_to_auto_memory_blocked_for_reextract(self) -> None:
        """DSH HostTransport (`steno_exchange`) works for live auto_memory, never misapplied to reextract."""

        class _FakeHostTransport(httpx.AsyncBaseTransport):
            def __init__(self) -> None:
                self.current: ContextVar[Any] = ContextVar("steno_exchange")
                self.requests = 0

            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                _ = self.current.get()  # Requires active per-request ContextVar
                self.requests += 1
                reply = [
                    {
                        "item": "宿主模型测试",
                        "text": "通过宿主绑定提取的长期摘要。",
                        "target": [None],
                        "op": ["new"],
                        "src": [["u"]],
                    }
                ]
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-host-1",
                        "object": "chat.completion",
                        "created": 1762740000,
                        "model": "steno-host",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )

        async def _scenario() -> None:
            host_transport = _FakeHostTransport()
            async with httpx.AsyncClient(transport=host_transport, trust_env=False) as http_client:
                app, api = _build_default_http_app(
                    self.ws,
                    space_id="host-space",
                    api_token=self.token,
                    extra_components={
                        "as_llm": {
                            "default": {
                                "backend": "openai",
                                "model": "steno-host",
                                "stream": False,
                                "max_retries": 0,
                                "credential": {
                                    "api_key": "in-process",
                                    "base_url": "http://steno.invalid/v1",
                                },
                                "client_kwargs": {"http_client": http_client, "max_retries": 0},
                            }
                        }
                    },
                )

                async with api.router.lifespan_context(api):
                    # 1. With active steno_exchange ContextVar: auto_memory succeeds via HostTransport!
                    tok = host_transport.current.set("active-exchange")
                    try:
                        am_resp = await app.run_job(
                            "auto_memory",
                            session_id="host-sess-1",
                            messages=[
                                {
                                    "id": "h1",
                                    "role": "user",
                                    "content": "这是通过宿主模型写入的测试记忆。",
                                    "created_at": "2026-11-10T10:00:00+08:00",
                                }
                            ],
                        )
                        self.assertTrue(am_resp.success, am_resp.answer)
                        self.assertEqual(host_transport.requests, 1)
                        self.assertEqual(len(am_resp.metadata["created_paths"]), 1)

                        # 2. Even while steno_exchange is active, direct_reextract MUST refuse live host binding!
                        re_prev = await app.run_job(
                            "direct_reextract",
                            action="preview",
                            spaceId="host-space",
                            mode="model",
                        )
                        self.assertTrue(re_prev.success)
                        self.assertFalse(re_prev.metadata["canStart"])
                        self.assertEqual(re_prev.metadata["modelErrorCode"], "BINDING_MISMATCH")
                    finally:
                        host_transport.current.reset(tok)

                    # 3. Outside active steno_exchange ContextVar: auto_memory fails closed (HOST_MODEL_UNBOUND)!
                    am_unbound = await app.run_job(
                        "auto_memory",
                        session_id="host-sess-1",
                        messages=[
                            {
                                "id": "h2",
                                "role": "user",
                                "content": "第二条消息在宿主会话失效后到达。",
                                "created_at": "2026-11-10T10:05:00+08:00",
                            }
                        ],
                    )
                    self.assertFalse(am_unbound.success)
                    self.assertEqual(am_unbound.metadata["errorCode"], "HOST_MODEL_UNBOUND")
                    self.assertTrue(am_unbound.metadata["transcript_saved"])
                    self.assertTrue(am_unbound.metadata["recoverable"])

        asyncio.run(_scenario())


if __name__ == "__main__":
    unittest.main()
