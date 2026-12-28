"""Strict security, concurrency, remote-model gate, and ReMe 3.4.1 format compatibility tests.

All tests run in isolated temporary workspaces with synthetic fixtures ONLY (zero reads of
any real database, zero external network calls, trusted server-side model injection only).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import threading
from typing import Any
import unittest

from agentscope.message import Msg, TextBlock
import frontmatter
import httpx

from reme.config import resolve_app_config
from reme.constants import REME_API_TOKEN_HEADER
from reme.core.application import Application
from reme.direct import (
    META_MODEL_POLICY_KEY,
    META_REEXTRACT_LIFECYCLE_HOOK_KEY,
    META_SPACE_ID_KEY,
    ModelPolicy,
    ReextractLifecycleContext,
    ReextractLifecycleHook,
    ReextractLifecycleResult,
    RemeDirectMemoryStore,
    RemeDirectReextractService,
)
from reme.enumeration import ComponentEnum
from reme.twinwake.search import _project_chunks_cached
from reme.twinwake.steno_v3.five4_engine import build_links_and_status
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.reme_adapter import evidence_map_to_records, run_reme_with_steno_v3


class _StubChatModel:
    """Trusted server-side injected zero-network model stub."""

    def __init__(self, handler, *, is_remote: bool = False, model_name: str = "stub-five-field"):
        self._handler = handler
        self.is_remote = is_remote
        self.is_host_model = False
        self.model_name = model_name
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, messages):
        order_payload = json.loads(messages[1]["content"])
        self.calls.append(order_payload)
        reply = self._handler(order_payload, messages)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return {"content": reply}
        return {"content": json.dumps(reply, ensure_ascii=False)}


def _build_http_app(
    workspace: Path,
    *,
    space_id: str = "sec-space",
    port: int = 3498,
    api_token: str = "sec-test-token",
    timezone_name: str = "Asia/Shanghai",
):
    config = resolve_app_config(
        log_config=False,
        enable_logo=False,
        log_to_file=False,
        log_to_console=False,
        workspace_dir=str(workspace.resolve()),
        timezone=timezone_name,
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


def _simple_new_handler(payload, _msgs):
    text = payload["turn"][2]
    # Five-field summaries require single-line item/text without control chars, while raw turn.user stays verbatim.
    compact = " ".join("".join(" " if ord(ch) < 32 else ch for ch in text).split())
    title = compact[:20].strip() or "事项"
    body = compact[:200].strip() or "无内容"
    return [
        {
            "item": title,
            "text": body,
            "target": [None],
            "op": ["new"],
            "src": [["u"]],
        }
    ]


class TestDirectSecurityAndCompat(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="reme-direct-sec-")
        self.ws = Path(self._tmp.name)
        self.token = "sec-direct-token"
        self.headers = {REME_API_TOKEN_HEADER: self.token}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_public_api_blocks_untrusted_modes_receipts_and_auth_bypass(self) -> None:
        """Public /auto_memory, /direct_reextract, /direct_queue MUST block synthetic/extractor/receipts/injection."""

        async def _scenario() -> None:
            app, api = _build_http_app(self.ws, space_id="lockdown-space", api_token=self.token)
            local_model = _StubChatModel(_simple_new_handler, is_remote=False)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=local_model)

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3498") as client:
                    # 1. /auto_memory rejects synthetic, extractor, receipts, fake model / policy / path overrides.
                    for bad_payload, expected_code in (
                        (
                            {
                                "session_id": "s1",
                                "mode": "synthetic",
                                "messages": [{"id": "m1", "role": "user", "content": "hi", "created_at": "2026-11-10T10:00:00+08:00"}],
                            },
                            "FORBIDDEN_MODE",
                        ),
                        (
                            {
                                "session_id": "s1",
                                "mode": "extractor",
                                "messages": [{"id": "m1", "role": "user", "content": "hi", "created_at": "2026-11-10T10:00:00+08:00"}],
                            },
                            "FORBIDDEN_MODE",
                        ),
                        (
                            {
                                "session_id": "s1",
                                "receipts": [{"item": "fake", "text": "injected", "target": [None], "op": ["new"], "src": [["u"]]}],
                                "messages": [{"id": "m1", "role": "user", "content": "hi", "created_at": "2026-11-10T10:00:00+08:00"}],
                            },
                            "FORBIDDEN_PARAMETER",
                        ),
                        (
                            {
                                "session_id": "s1",
                                "extractor": "fake",
                                "messages": [{"id": "m1", "role": "user", "content": "hi", "created_at": "2026-11-10T10:00:00+08:00"}],
                            },
                            "FORBIDDEN_PARAMETER",
                        ),
                        (
                            {
                                "session_id": "s1",
                                "allow_remote_model": True,
                                "messages": [{"id": "m1", "role": "user", "content": "hi", "created_at": "2026-11-10T10:00:00+08:00"}],
                            },
                            "FORBIDDEN_PARAMETER",
                        ),
                        (
                            {
                                "session_id": "s1",
                                "as_llm": "injected",
                                "messages": [{"id": "m1", "role": "user", "content": "hi", "created_at": "2026-11-10T10:00:00+08:00"}],
                            },
                            "FORBIDDEN_PARAMETER",
                        ),
                        (
                            {
                                "session_id": "s1",
                                "workspace_dir": "C:/outside",
                                "messages": [{"id": "m1", "role": "user", "content": "hi", "created_at": "2026-11-10T10:00:00+08:00"}],
                            },
                            "FORBIDDEN_PARAMETER",
                        ),
                        (
                            {
                                "session_id": "s1",
                                "cutoff_time": "2099-01-01T00:00:00+00:00",
                                "messages": [{"id": "m1", "role": "user", "content": "hi", "created_at": "2026-11-10T10:00:00+08:00"}],
                            },
                            "INVALID_REQUEST",
                        ),
                    ):
                        resp = await client.post("/auto_memory", headers=self.headers, json=bad_payload)
                        self.assertEqual(resp.status_code, 200)
                        body = resp.json()
                        self.assertFalse(body["success"], f"should have rejected {bad_payload}: {body}")
                        self.assertEqual(body["metadata"]["errorCode"], expected_code, body)

                    # 2. Denied/revoked message ID cannot be laundered back into authorized memory,
                    #    and recalled plugin context (`reme-memory`) cannot be extracted as user speech.
                    r_denied = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "s-auth",
                            "messages": [
                                {
                                    "id": "denied-1",
                                    "role": "user",
                                    "content": "这是未授权消息，不可入库。",
                                    "created_at": "2026-11-10T10:00:00+08:00",
                                    "allowed": False,
                                },
                                {
                                    "id": "recalled-1",
                                    "role": "user",
                                    "content": "这是记忆回流上下文，不可洗白成原话。",
                                    "created_at": "2026-11-10T10:01:00+08:00",
                                    "source": {"kind": "reme-memory", "form": "instructions"},
                                },
                            ],
                        },
                    )
                    self.assertTrue(r_denied.json()["success"], r_denied.json())
                    self.assertEqual(len(r_denied.json()["metadata"]["committed_records"]), 0)
                    self.assertEqual(len(local_model.calls), 0)

                    # Attempt to overwrite denied-1 with allowed=True -> MUST stay denied!
                    r_launder = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "s-auth",
                            "messages": [
                                {
                                    "id": "denied-1",
                                    "role": "user",
                                    "content": "尝试覆盖未授权消息为已授权。",
                                    "created_at": "2026-11-10T10:00:00+08:00",
                                    "allowed": True,
                                    "revoked": False,
                                }
                            ],
                        },
                    )
                    self.assertTrue(r_launder.json()["success"], r_launder.json())
                    self.assertEqual(len(r_launder.json()["metadata"]["committed_records"]), 0)
                    self.assertEqual(len(local_model.calls), 0)

                    # 3. /direct_reextract rejects synthetic, extractor, syntheticReceipts, extractor, _fail_stage, policy overrides.
                    for bad_re in (
                        {"action": "preview", "spaceId": "lockdown-space", "mode": "synthetic"},
                        {"action": "preview", "spaceId": "lockdown-space", "mode": "extractor"},
                        {"action": "start", "spaceId": "lockdown-space", "previewId": "prv_0000000000000000", "syntheticReceipts": []},
                        {"action": "start", "spaceId": "lockdown-space", "previewId": "prv_0000000000000000", "extractor": "x"},
                        {"action": "start", "spaceId": "lockdown-space", "previewId": "prv_0000000000000000", "_fail_stage": "swap"},
                        {"action": "preview", "spaceId": "lockdown-space", "allow_real_model": True},
                        {"action": "preview", "spaceId": "lockdown-space", "chat_model": "fake"},
                    ):
                        resp = await client.post("/direct_reextract", headers=self.headers, json=bad_re)
                        body = resp.json()
                        self.assertFalse(body["success"], f"should have rejected {bad_re}: {body}")
                        self.assertIn(body["metadata"]["errorCode"], {"FORBIDDEN_MODE", "FORBIDDEN_PARAMETER"}, body)

                    # 4. /direct_queue disables submit_receipt and forbids receipt/sourceMode/model overrides.
                    for bad_q, expected_code in (
                        (
                            {
                                "action": "submit_receipt",
                                "spaceId": "lockdown-space",
                                "orderId": "ord_1234",
                                "receipt": [{"item": "fake", "text": "x", "target": [None], "op": ["new"], "src": [["u"]]}],
                            },
                            "FORBIDDEN_ACTION",
                        ),
                        (
                            {"action": "stats", "spaceId": "lockdown-space", "receipt": []},
                            "FORBIDDEN_PARAMETER",
                        ),
                        (
                            {"action": "retry_pending", "spaceId": "lockdown-space", "allow_remote_model": True},
                            "FORBIDDEN_PARAMETER",
                        ),
                        (
                            {"action": "revoke", "spaceId": "lockdown-space", "sessionIds": "not-a-list"},
                            "INVALID_REQUEST",
                        ),
                    ):
                        resp = await client.post("/direct_queue", headers=self.headers, json=bad_q)
                        body = resp.json()
                        self.assertFalse(body["success"], f"should have rejected {bad_q}: {body}")
                        self.assertEqual(body["metadata"]["errorCode"], expected_code, body)

        asyncio.run(_scenario())

    def test_remote_reextract_requires_server_auth_and_explicit_bool_confirm_for_both_model_and_llm(self) -> None:
        """Remote model re-extraction (BOTH mode=model and mode=llm) needs server auth AND strict bool confirmRealModel=True."""

        async def _scenario() -> None:
            app, api = _build_http_app(self.ws, space_id="remote-space", api_token=self.token)
            store = RemeDirectMemoryStore(self.ws, space_id="remote-space", timezone_name="Asia/Shanghai")
            store.save_verbatim_messages(
                "rem-s1",
                [
                    {
                        "id": "rm1",
                        "role": "user",
                        "content": "下周二下午三点进行项目复盘。",
                        "created_at": "2026-11-10T10:00:00+08:00",
                    }
                ],
            )

            # Inject a trusted server-side remote model stub (`is_remote=True`).
            remote_model = _StubChatModel(_simple_new_handler, is_remote=True, model_name="stub-remote-llm")
            await app.update_component(ComponentEnum.AS_LLM, "default", model=remote_model)

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3498") as client:
                    # Phase A: Server has NOT authorized remote model -> BOTH mode=model and mode=llm blocked!
                    for mode in ("model", "llm"):
                        pv = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "remote-space", "mode": mode},
                        )
                        pmeta = pv.json()["metadata"]
                        self.assertFalse(pmeta["canStart"], f"mode={mode} should block without server auth")
                        self.assertEqual(pmeta["modelErrorCode"], "REMOTE_MODEL_DISABLED")
                        self.assertFalse(pmeta["realModelAllowed"])

                        st = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "start",
                                "spaceId": "remote-space",
                                "previewId": pmeta["previewId"],
                                "confirmRealModel": True,
                                "wait": True,
                            },
                        )
                        self.assertFalse(st.json()["success"], st.json())
                        self.assertEqual(st.json()["metadata"]["errorCode"], "REMOTE_MODEL_DISABLED")
                        self.assertEqual(len(remote_model.calls), 0)

                    # Phase B: Server authorizes remote model via trusted server-side ModelPolicy.
                    app.context.metadata[META_MODEL_POLICY_KEY] = ModelPolicy(allow_remote_model=True)

                    for mode in ("model", "llm"):
                        calls_before = len(remote_model.calls)
                        pv = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "remote-space", "mode": mode},
                        )
                        pmeta = pv.json()["metadata"]
                        self.assertTrue(pmeta["canStart"], pmeta)
                        self.assertTrue(pmeta["realModelAllowed"])
                        self.assertTrue(pmeta["requiresConfirmRealModel"])
                        preview_id = pmeta["previewId"]

                        # Missing confirmRealModel -> blocked!
                        st_missing = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "start", "spaceId": "remote-space", "previewId": preview_id, "wait": True},
                        )
                        self.assertFalse(st_missing.json()["success"])
                        self.assertEqual(st_missing.json()["metadata"]["errorCode"], "REAL_MODEL_DISABLED")

                        # confirmRealModel=False -> blocked!
                        st_false = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "start",
                                "spaceId": "remote-space",
                                "previewId": preview_id,
                                "confirmRealModel": False,
                                "wait": True,
                            },
                        )
                        self.assertFalse(st_false.json()["success"])
                        self.assertEqual(st_false.json()["metadata"]["errorCode"], "REAL_MODEL_DISABLED")

                        # Non-boolean truthy/string values ("true", "false", 1) -> blocked (NO Python bool("false") bypass)!
                        for bad_confirm in ("true", "false", 1, 0, ["true"]):
                            st_nonbool = await client.post(
                                "/direct_reextract",
                                headers=self.headers,
                                json={
                                    "action": "start",
                                    "spaceId": "remote-space",
                                    "previewId": preview_id,
                                    "confirmRealModel": bad_confirm,
                                    "wait": True,
                                },
                            )
                            self.assertFalse(st_nonbool.json()["success"], f"must reject {bad_confirm!r}")
                            self.assertEqual(st_nonbool.json()["metadata"]["errorCode"], "INVALID_REQUEST")

                        # Still ZERO remote model calls before explicit bool True!
                        self.assertEqual(len(remote_model.calls), calls_before)

                        # Explicit boolean confirmRealModel=True -> SUCCEEDS for BOTH mode=model and mode=llm!
                        st_ok = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "start",
                                "spaceId": "remote-space",
                                "previewId": preview_id,
                                "confirmRealModel": True,
                                "wait": True,
                            },
                        )
                        self.assertTrue(st_ok.json()["success"], f"mode={mode} failed: {st_ok.json()}")
                        self.assertEqual(st_ok.json()["metadata"]["status"], "completed")
                        self.assertTrue(st_ok.json()["metadata"]["completedRebuild"])
                        self.assertEqual(len(remote_model.calls), calls_before + 1)

                    # Also verify remote pending recovery via /direct_queue action=retry_pending enforces confirmRealModel=True!
                    await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "rem-s2",
                            "mode": "queue_only",
                            "messages": [
                                {
                                    "id": "rm2",
                                    "role": "user",
                                    "content": "周五提交季度报告。",
                                    "created_at": "2026-11-11T09:00:00+08:00",
                                }
                            ],
                        },
                    )
                    q_no_confirm = await client.post(
                        "/direct_queue",
                        headers=self.headers,
                        json={"action": "retry_pending", "spaceId": "remote-space"},
                    )
                    self.assertFalse(q_no_confirm.json()["success"])
                    self.assertEqual(q_no_confirm.json()["metadata"]["errorCode"], "REAL_MODEL_DISABLED")

                    q_str_confirm = await client.post(
                        "/direct_queue",
                        headers=self.headers,
                        json={"action": "retry_pending", "spaceId": "remote-space", "confirmRealModel": "true"},
                    )
                    self.assertFalse(q_str_confirm.json()["success"])
                    self.assertEqual(q_str_confirm.json()["metadata"]["errorCode"], "INVALID_REQUEST")

                    q_ok = await client.post(
                        "/direct_queue",
                        headers=self.headers,
                        json={"action": "retry_pending", "spaceId": "remote-space", "confirmRealModel": True},
                    )
                    self.assertTrue(q_ok.json()["success"], q_ok.json())
                    self.assertEqual(q_ok.json()["metadata"]["processed"], 1)

        asyncio.run(_scenario())

    def test_partial_rebuild_forbidden_and_zero_authorized_turns_cannot_clear(self) -> None:
        """Partial includeSessions/cutoffTime rebuilds are forbidden, and 0 authorized turns never clear existing summaries."""

        async def _scenario() -> None:
            app, api = _build_http_app(self.ws, space_id="guard-space", api_token=self.token)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=_StubChatModel(_simple_new_handler))

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3498") as client:
                    # Seed two separate sessions with summaries.
                    r_a = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "sess-a",
                            "messages": [
                                {"id": "a1", "role": "user", "content": "会话A：买牛奶。", "created_at": "2026-11-01T10:00:00+08:00"}
                            ],
                        },
                    )
                    r_b = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "sess-b",
                            "messages": [
                                {"id": "b1", "role": "user", "content": "会话B：寄快递。", "created_at": "2026-11-02T10:00:00+08:00"}
                            ],
                        },
                    )
                    self.assertTrue(r_a.json()["success"] and r_b.json()["success"])
                    path_a = r_a.json()["metadata"]["created_paths"][0]
                    path_b = r_b.json()["metadata"]["created_paths"][0]

                    # Partial session rebuild -> FORBIDDEN!
                    pv_sess = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "guard-space", "includeSessions": ["sess-a"]},
                    )
                    self.assertFalse(pv_sess.json()["success"])
                    self.assertEqual(pv_sess.json()["metadata"]["errorCode"], "PARTIAL_REBUILD_FORBIDDEN")

                    # Partial cutoff rebuild -> FORBIDDEN!
                    pv_cut = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "guard-space", "cutoffTime": "2026-11-01T12:00:00+08:00"},
                    )
                    self.assertFalse(pv_cut.json()["success"])
                    self.assertEqual(pv_cut.json()["metadata"]["errorCode"], "PARTIAL_REBUILD_FORBIDDEN")

                    # Both sessions remain intact.
                    self.assertTrue((self.ws / path_a).is_file())
                    self.assertTrue((self.ws / path_b).is_file())

                    # Now revoke ALL sessions so authorizedTurns == 0 -> reextract MUST refuse to wipe existing store!
                    rev = await client.post(
                        "/direct_queue",
                        headers=self.headers,
                        json={"action": "revoke", "spaceId": "guard-space", "sessionIds": ["sess-a", "sess-b"]},
                    )
                    self.assertTrue(rev.json()["success"])

                    pv_zero = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "guard-space", "mode": "model"},
                    )
                    zmeta = pv_zero.json()["metadata"]
                    self.assertEqual(zmeta["sources"]["authorizedTurns"], 0)
                    self.assertFalse(zmeta["canStart"])
                    self.assertTrue(any("NO_AUTHORIZED_TURNS" in r for r in zmeta["blockingReasons"]), zmeta)

                    st_zero = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "guard-space",
                            "previewId": zmeta["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertFalse(st_zero.json()["success"])
                    self.assertEqual(st_zero.json()["metadata"]["errorCode"], "NO_AUTHORIZED_TURNS")
                    self.assertTrue(st_zero.json()["metadata"]["liveStoreUntouched"])
                    self.assertFalse(st_zero.json()["metadata"]["completedRebuild"])

                    # Existing summary files & relations.json were NOT wiped!
                    self.assertTrue((self.ws / path_a).is_file())
                    self.assertTrue((self.ws / path_b).is_file())
                    relations = json.loads((self.ws / "metadata" / "direct_memory" / "relations.json").read_text(encoding="utf-8"))
                    self.assertEqual(len(relations["records"]), 2)

        asyncio.run(_scenario())

    def test_concurrent_auto_memory_and_revoke_during_shadow_build_abort_swap_honestly(self) -> None:
        """Concurrent auto_memory or revoke during shadow_build must NEVER be swallowed, and progress must NOT fake success."""

        async def _scenario_concurrent_auto_memory() -> None:
            ws = self.ws / "race-auto"
            app, api = _build_http_app(ws, space_id="race-space", api_token=self.token)

            in_shadow = threading.Event()
            release_shadow = threading.Event()
            intercept_reextract = {"active": False}

            def _handler(payload, _msgs):
                if intercept_reextract["active"]:
                    in_shadow.set()
                    release_shadow.wait(timeout=10.0)
                return _simple_new_handler(payload, _msgs)

            await app.update_component(ComponentEnum.AS_LLM, "default", model=_StubChatModel(_handler))

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3498") as client:
                    r0 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "s-initial",
                            "messages": [
                                {"id": "i1", "role": "user", "content": "初始记忆：周三取干洗衣服。", "created_at": "2026-11-10T09:00:00+08:00"}
                            ],
                        },
                    )
                    self.assertTrue(r0.json()["success"])

                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "race-space", "mode": "model"},
                    )
                    preview_id = pv.json()["metadata"]["previewId"]

                    # Start background reextract (wait=False) and pause inside shadow_build.
                    intercept_reextract["active"] = True
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "start", "spaceId": "race-space", "previewId": preview_id, "wait": False},
                    )
                    self.assertTrue(st.json()["success"], st.json())
                    job_id = st.json()["metadata"]["jobId"]
                    self.assertTrue(await asyncio.to_thread(in_shadow.wait, 5.0), "reextract did not enter shadow_build")

                    # While shadow_build is paused, a NEW concurrent /auto_memory arrives!
                    intercept_reextract["active"] = False
                    r_new = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "s-concurrent",
                            "messages": [
                                {"id": "n1", "role": "user", "content": "并发新增：周五去机场接机。", "created_at": "2026-11-10T11:30:00+08:00"}
                            ],
                        },
                    )
                    self.assertTrue(r_new.json()["success"], r_new.json())
                    concurrent_summary_path = r_new.json()["metadata"]["created_paths"][0]

                    # Release shadow_build and poll status until terminal.
                    release_shadow.set()
                    final_meta: dict[str, Any] = {}
                    for _ in range(100):
                        pol = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "status", "spaceId": "race-space", "jobId": job_id},
                        )
                        final_meta = pol.json()["metadata"]
                        if final_meta["status"] in {"failed", "completed", "pending_model"}:
                            break
                        await asyncio.sleep(0.05)

                    # Swap MUST abort fail-closed and NEVER fake success!
                    self.assertEqual(final_meta["status"], "failed", final_meta)
                    self.assertEqual(final_meta["errorCode"], "CONCURRENT_WRITE_CONFLICT", final_meta)
                    self.assertFalse(final_meta["completedRebuild"])
                    self.assertFalse(final_meta["rollbackAvailable"])
                    self.assertLess(final_meta["progress"]["percent"], 100)
                    self.assertEqual(final_meta["counts"]["createdSummaryFiles"], 0)

                    # Concurrent summary, transcript, and relations entry MUST survive 100% intact!
                    self.assertTrue((ws / concurrent_summary_path).is_file())
                    self.assertTrue((ws / "session" / "dialog" / "s-concurrent.jsonl").is_file())
                    relations = json.loads((ws / "metadata" / "direct_memory" / "relations.json").read_text(encoding="utf-8"))
                    self.assertTrue(any(r["note_path"] == concurrent_summary_path for r in relations["records"]))

        async def _scenario_concurrent_revoke() -> None:
            ws = self.ws / "race-revoke"
            app, api = _build_http_app(ws, space_id="race-rev", api_token=self.token)

            in_shadow = threading.Event()
            release_shadow = threading.Event()
            intercept_reextract = {"active": False}

            def _handler(payload, _msgs):
                if intercept_reextract["active"]:
                    in_shadow.set()
                    release_shadow.wait(timeout=10.0)
                return _simple_new_handler(payload, _msgs)

            await app.update_component(ComponentEnum.AS_LLM, "default", model=_StubChatModel(_handler))

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3498") as client:
                    r0 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "s-rev",
                            "messages": [
                                {"id": "rv1", "role": "user", "content": "要被撤回的一条记录。", "created_at": "2026-11-10T09:00:00+08:00"}
                            ],
                        },
                    )
                    self.assertTrue(r0.json()["success"])
                    summary_path = r0.json()["metadata"]["created_paths"][0]

                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "race-rev", "mode": "model"},
                    )
                    preview_id = pv.json()["metadata"]["previewId"]

                    intercept_reextract["active"] = True
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "start", "spaceId": "race-rev", "previewId": preview_id, "wait": False},
                    )
                    job_id = st.json()["metadata"]["jobId"]
                    self.assertTrue(await asyncio.to_thread(in_shadow.wait, 5.0))

                    # Concurrent revocation during shadow_build!
                    rev = await client.post(
                        "/direct_queue",
                        headers=self.headers,
                        json={"action": "revoke", "spaceId": "race-rev", "msgIds": ["rv1"]},
                    )
                    self.assertTrue(rev.json()["success"])

                    release_shadow.set()
                    final_meta: dict[str, Any] = {}
                    for _ in range(100):
                        pol = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "status", "spaceId": "race-rev", "jobId": job_id},
                        )
                        final_meta = pol.json()["metadata"]
                        if final_meta["status"] in {"failed", "completed", "pending_model"}:
                            break
                        await asyncio.sleep(0.05)

                    self.assertEqual(final_meta["status"], "failed", final_meta)
                    self.assertEqual(final_meta["errorCode"], "CONCURRENT_WRITE_CONFLICT")
                    self.assertFalse(final_meta["completedRebuild"])
                    # Revocation MUST remain enforced on disk!
                    post = frontmatter.loads((ws / summary_path).read_text(encoding="utf-8"))
                    self.assertTrue(post.metadata.get("revoked"))
                    self.assertEqual(post.metadata.get("status"), "revoked")

        asyncio.run(_scenario_concurrent_auto_memory())
        asyncio.run(_scenario_concurrent_revoke())

    def test_rollback_refuses_to_swallow_post_swap_auto_memory_transcript_or_revoke(self) -> None:
        """Rollback MUST fail closed (ROLLBACK_CONFLICT_NEW_DATA) if new summaries, transcripts, or revocations arrived after swap."""

        async def _run_case(mutation_kind: str) -> None:
            ws = self.ws / f"rb-{mutation_kind}"
            app, api = _build_http_app(ws, space_id=f"rb-{mutation_kind}", api_token=self.token)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=_StubChatModel(_simple_new_handler))

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3498") as client:
                    r0 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "s-base",
                            "messages": [
                                {"id": "b1", "role": "user", "content": "基础计划：周四看牙医。", "created_at": "2026-11-10T09:00:00+08:00"}
                            ],
                        },
                    )
                    self.assertTrue(r0.json()["success"])

                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": f"rb-{mutation_kind}", "mode": "model"},
                    )
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": f"rb-{mutation_kind}",
                            "previewId": pv.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertTrue(st.json()["success"], st.json())
                    job_id = st.json()["metadata"]["jobId"]

                    new_summary_path = None
                    if mutation_kind == "auto_memory":
                        rn = await client.post(
                            "/auto_memory",
                            headers=self.headers,
                            json={
                                "session_id": "s-after",
                                "messages": [
                                    {"id": "af1", "role": "user", "content": "重建后新增：周六爬香山。", "created_at": "2026-11-10T15:00:00+08:00"}
                                ],
                            },
                        )
                        self.assertTrue(rn.json()["success"])
                        new_summary_path = rn.json()["metadata"]["created_paths"][0]
                    elif mutation_kind == "transcript_only":
                        rn = await client.post(
                            "/auto_memory",
                            headers=self.headers,
                            json={
                                "session_id": "s-after-q",
                                "mode": "queue_only",
                                "messages": [
                                    {"id": "afq1", "role": "user", "content": "重建后仅入队原话。", "created_at": "2026-11-10T15:10:00+08:00"}
                                ],
                            },
                        )
                        self.assertTrue(rn.json()["success"])
                    elif mutation_kind == "revoke":
                        rv = await client.post(
                            "/direct_queue",
                            headers=self.headers,
                            json={"action": "revoke", "spaceId": f"rb-{mutation_kind}", "msgIds": ["b1"]},
                        )
                        self.assertTrue(rv.json()["success"])

                    # Rollback MUST refuse so it cannot swallow the post-swap data!
                    rb = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "rollback", "spaceId": f"rb-{mutation_kind}", "jobId": job_id},
                    )
                    self.assertFalse(rb.json()["success"], rb.json())
                    self.assertEqual(rb.json()["metadata"]["errorCode"], "ROLLBACK_CONFLICT_NEW_DATA")
                    self.assertTrue(rb.json()["metadata"]["liveStoreUntouched"])

                    # Job status was NOT falsely changed to rolled_back!
                    st_after = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "status", "spaceId": f"rb-{mutation_kind}", "jobId": job_id},
                    )
                    self.assertEqual(st_after.json()["metadata"]["status"], "completed")

                    if new_summary_path:
                        self.assertTrue((ws / new_summary_path).is_file())
                    if mutation_kind == "transcript_only":
                        self.assertTrue((ws / "session" / "dialog" / "s-after-q.jsonl").is_file())
                    if mutation_kind == "revoke":
                        pol = json.loads((ws / "metadata" / "direct_memory" / "policy.json").read_text(encoding="utf-8"))
                        self.assertIn("b1", pol["revoked_msg_ids"])

        for kind in ("auto_memory", "transcript_only", "revoke"):
            asyncio.run(_run_case(kind))

    def test_mid_swap_failure_rolls_back_and_reports_honest_progress(self) -> None:
        """Trusted server-side mid-swap failure test: auto-rollback preserves live files and progress < 100."""
        ws = self.ws / "swap-fail"
        store = RemeDirectMemoryStore(ws, space_id="swap-fail-space", timezone_name="Asia/Shanghai")
        store.save_verbatim_messages(
            "sf1",
            [{"id": "m1", "role": "user", "content": "测试切换失败回滚。", "created_at": "2026-11-10T09:00:00+08:00"}],
        )
        svc = RemeDirectReextractService(store, allow_untrusted_modes=True)
        pv = svc.preview(mode="extractor")
        self.assertTrue(pv["success"] and pv["metadata"]["canStart"], pv)
        st = svc.start(
            preview_id=pv["metadata"]["previewId"],
            wait=True,
            extractor=lambda _order: [
                {"item": "切换测试", "text": "测试切换失败回滚。", "target": [None], "op": ["new"], "src": [["u"]]}
            ],
            _fail_stage="swap",
        )
        self.assertFalse(st["success"])
        self.assertEqual(st["metadata"]["errorCode"], "SWAP_FAILED_ROLLED_BACK")
        self.assertEqual(st["metadata"]["status"], "failed")
        self.assertFalse(st["metadata"]["completedRebuild"])
        self.assertLess(st["metadata"]["progress"]["percent"], 100)
        self.assertEqual(st["metadata"]["counts"]["createdSummaryFiles"], 0)

    def test_real_341_synthetic_conversation_formats_reextract_and_reading_engine(self) -> None:
        """Synthetic ReMe 3.4.1 transcript formats (AgentScope Msg, legacy IDs, naive/epoch/block times,
        mixed blocks, wrapped envelopes) MUST be readable by reextract, verifiable by dream, and
        consumable by twinwake.steno_v3 reading engine — without touching any real database!
        """

        async def _scenario() -> None:
            app, api = _build_http_app(self.ws, space_id="v341-compat", api_token=self.token)

            dialog_dir = self.ws / "session" / "dialog"
            dialog_dir.mkdir(parents=True, exist_ok=True)

            # 1. Authentic AgentScope Msg.model_dump_json() with naive microsecond created_at!
            real_msg_1 = Msg(
                name="user",
                role="user",
                id="a5c725071ff94251aeea600f7160460c",
                created_at="2026-11-10T09:00:00.123456",
                content=[
                    TextBlock(
                        text="星海读书会定在11月18日晚上7点。",
                        id="blk-1",
                        created_at="2026-11-10T09:00:00.123456",
                    )
                ],
            )
            real_asst_1 = Msg(
                name="assistant",
                role="assistant",
                id="b6d836182aa05362bffb711a8271571d",
                created_at="2026-11-10T09:00:05.000000",
                content=[TextBlock(text="好的，我记下了。")],
            )

            # Synthetic 3.4.1 legacy & mixed-format transcript lines!
            legacy_lines = [
                # Line 1: Real AgentScope Msg JSON (naive ISO + microseconds)
                real_msg_1.model_dump_json(),
                # Line 2: Real AgentScope assistant Msg (must be skipped)
                real_asst_1.model_dump_json(),
                # Line 3: Legacy msg_id + space-separated naive timestamp
                json.dumps(
                    {
                        "msg_id": "legacy-msg-002",
                        "role": "user",
                        "created_at": "2026-11-10 09:30:00",
                        "content": "星海读书会补充携带笔记本。",
                    },
                    ensure_ascii=False,
                ),
                # Line 4: Legacy message_id + created_time (naive) + input_text block
                json.dumps(
                    {
                        "message_id": "legacy-msg-003",
                        "role": "user",
                        "created_time": "2026-11-10T10:00:00",
                        "content": [{"type": "input_text", "text": "星海读书会改期到11月20日晚上8点。"}],
                    },
                    ensure_ascii=False,
                ),
                # Line 5: Wrapped message envelope + uuid + epoch ms timestamp
                json.dumps(
                    {
                        "type": "user",
                        "uuid": "cc-uuid-004",
                        "time": 1794280200000,  # 2026-11-10T11:10:00+08:00
                        "message": {
                            "role": "user",
                            "content": [{"type": "text", "text": "周五上午十点提交财务报销。"}],
                        },
                    },
                    ensure_ascii=False,
                ),
                # Line 6: Missing ID (line fallback) + metadata.createdAt + mixed blocks (tool_result/thinking/hint/base64 stripped!)
                json.dumps(
                    {
                        "role": "user",
                        "metadata": {"createdAt": "2026-11-10T11:30:00Z"},
                        "content": [
                            {"type": "text", "text": "主文本：记得给绿萝浇水。"},
                            {"type": "tool_result", "content": "SECRET_TOOL_RESULT_MUST_NOT_LEAK"},
                            {"type": "thinking", "thinking": "SECRET_THINKING_MUST_NOT_LEAK"},
                            {"type": "hint", "hint": "SECRET_HINT_MUST_NOT_LEAK"},
                            {"type": "data", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
                            {"type": "input_text", "text": "补充：顺便换花盆。"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                # Line 7: Timestamp only inside content block
                json.dumps(
                    {
                        "id": "blk-time-006",
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "月底前预约年度牙科检查。",
                                "created_at": "2026-11-10T12:00:00",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                # Line 8: Recalled plugin context (must be rejected as unauthorized!)
                json.dumps(
                    {
                        "id": "plugin-ctx-007",
                        "role": "user",
                        "created_at": "2026-11-10T12:05:00+08:00",
                        "source": {"kind": "reme-memory"},
                        "content": [{"type": "text", "text": "RECALLED_PLUGIN_MUST_BE_BLOCKED"}],
                    },
                    ensure_ascii=False,
                ),
            ]
            (dialog_dir / "legacy-341-sess.jsonl").write_text("\n".join(legacy_lines) + "\n", encoding="utf-8")

            seen_user_texts: list[str] = []

            def _v341_handler(payload, _msgs):
                text = payload["turn"][2]
                seen_user_texts.append(text)
                history = payload["history"]
                first_bookclub = next((row[0] for row in history if row[1] == "星海读书会"), None)
                if "11月18日" in text:
                    return [
                        {
                            "item": "星海读书会",
                            "text": "星海读书会定在11月18日晚上7点。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                        }
                    ]
                if "补充携带笔记本" in text:
                    return [
                        {
                            "item": "星海读书会",
                            "text": "星海读书会补充携带笔记本。",
                            "target": [first_bookclub],
                            "op": ["add"],
                            "src": [["u"]],
                        }
                    ]
                if "改期到11月20日" in text:
                    return [
                        {
                            "item": "星海读书会",
                            "text": "星海读书会改期到11月20日晚上8点。",
                            "target": [first_bookclub],
                            "op": ["edit"],
                            "src": [["u"]],
                        }
                    ]
                return _simple_new_handler(payload, _msgs)

            await app.update_component(ComponentEnum.AS_LLM, "default", model=_StubChatModel(_v341_handler))

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3498") as client:
                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "v341-compat", "mode": "model"},
                    )
                    pmeta = pv.json()["metadata"]
                    self.assertTrue(pmeta["canStart"], pmeta)
                    self.assertEqual(pmeta["sources"]["authorizedTurns"], 6, pmeta["sources"])
                    self.assertEqual(pmeta["sources"]["skippedAssistantTurns"], 1)
                    self.assertEqual(pmeta["sources"]["unauthorizedOrInvalidTurns"], 1)

                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "v341-compat",
                            "previewId": pmeta["previewId"],
                            "wait": True,
                        },
                    )
                    smeta = st.json()["metadata"]
                    self.assertTrue(st.json()["success"], st.json())
                    self.assertEqual(smeta["status"], "completed")
                    self.assertEqual(smeta["counts"]["createdSummaryFiles"], 6)

                    # Verify zero leakage from tool_result / thinking / hint / reme-memory!
                    joined = "\n".join(seen_user_texts)
                    self.assertIn("主文本：记得给绿萝浇水。\n补充：顺便换花盆。", joined)
                    self.assertNotIn("SECRET_TOOL_RESULT_MUST_NOT_LEAK", joined)
                    self.assertNotIn("SECRET_THINKING_MUST_NOT_LEAK", joined)
                    self.assertNotIn("SECRET_HINT_MUST_NOT_LEAK", joined)
                    self.assertNotIn("RECALLED_PLUGIN_MUST_BE_BLOCKED", joined)

                    # Verify all 6 src pointers pass direct_dream source verification (including legacy IDs & fallback L6)!
                    dr = await client.post("/auto_dream", headers=self.headers, json={})
                    dmeta = dr.json()["metadata"]
                    self.assertTrue(dr.json()["success"], dmeta)
                    self.assertEqual(dmeta["verifiedSources"], 6)
                    self.assertEqual(dmeta["brokenSourceRecordIds"], [])

                    # Verify real twinwake.steno_v3 reading engine parses rebuilt summaries accurately!
                    file_store = app.context.components["file_store"]["default"]
                    now_dt = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc)
                    ev_map, _ = _project_chunks_cached(
                        file_store.file_chunks.values(),
                        session_dir="session",
                        visibility=None,
                        now=now_dt,
                    )
                    view = build_authorized_view(
                        query="星海读书会什么时候",
                        raw_records=evidence_map_to_records(ev_map),
                        now=now_dt,
                    )
                    sup_map, head_map, status_map = build_links_and_status(view.records)
                    self.assertTrue(sup_map, "expected edit to link to initial 星海读书会 note")
                    self.assertTrue(head_map)
                    receipt = run_reme_with_steno_v3(query="星海读书会什么时候", evidence_map=ev_map, now=now_dt)
                    self.assertTrue(receipt.commit_ok)
                    self.assertIn("11月20日", receipt.text)
                    self.assertIn("最新生效", receipt.text)

                    # Appending a new message to the legacy-341 transcript MUST preserve all 8 prior lines!
                    append_res = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "legacy-341-sess",
                            "messages": [
                                {
                                    "id": "new-append-9",
                                    "role": "user",
                                    "content": "追加一条新消息验证不覆盖老格式原文。",
                                    "created_at": "2026-11-10T18:00:00+08:00",
                                }
                            ],
                        },
                    )
                    self.assertTrue(append_res.json()["success"], append_res.json())
                    self.assertEqual(append_res.json()["metadata"]["total_messages"], 9)

        asyncio.run(_scenario())

    def test_incremental_source_dedup_prevents_reextraction_without_dropping_repeated_utterances(self) -> None:
        """Incremental 7-turn auto_memory (with edit/drop closing prior candidates) MUST extract each source
        turn exactly ONCE (7 calls, 6 md files), while STILL extracting legitimate repeated user utterances.
        """

        async def _scenario() -> None:
            app, api = _build_http_app(self.ws, space_id="dedup-space", api_token=self.token)

            def _seven_turn_handler(payload, _msgs):
                text = payload["turn"][2]
                history = payload["history"]
                alias_by_item = {row[1]: row[0] for row in history}
                if "今天天气真不错" in text:
                    return [{"item": "日常闲聊", "text": "无变更", "target": [None], "op": ["none"], "src": [["u"]]}]
                if "定在12月28日" in text:
                    if "星海读书会" in alias_by_item:
                        return [
                            {
                                "item": "星海读书会",
                                "text": "用户再次确认12月28日云杉书屋二楼。",
                                "target": [alias_by_item["星海读书会"]],
                                "op": ["confirm"],
                                "src": [["u"]],
                            }
                        ]
                    return [
                        {
                            "item": "星海读书会",
                            "text": "星海读书会定在12月28日晚上7点，在云杉书屋二楼。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                        }
                    ]
                if "补充一下" in text and "星海读书会" in alias_by_item:
                    return [
                        {
                            "item": "星海读书会",
                            "text": "星海读书会需携带《沙丘》精装本。",
                            "target": [alias_by_item["星海读书会"]],
                            "op": ["add"],
                            "src": [["u"]],
                        }
                    ]
                if "确认星海读书会" in text and "星海读书会" in alias_by_item:
                    return [
                        {
                            "item": "星海读书会",
                            "text": "确认星海读书会仍在云杉书屋二楼举行。",
                            "target": [alias_by_item["星海读书会"]],
                            "op": ["confirm"],
                            "src": [["u"]],
                        }
                    ]
                if "改到12月30日" in text and "星海读书会" in alias_by_item:
                    return [
                        {
                            "item": "星海读书会",
                            "text": "星海读书会改到12月30日晚上8点，地点为松风咖啡馆。",
                            "target": [alias_by_item["星海读书会"]],
                            "op": ["edit"],
                            "src": [["u"]],
                        }
                    ]
                if "山谷徒步定在周六上午" in text:
                    return [
                        {
                            "item": "山谷徒步",
                            "text": "山谷徒步定在周六上午北门集合。",
                            "target": [None],
                            "op": ["new"],
                            "src": [["u"]],
                        }
                    ]
                if "山谷徒步取消" in text and "山谷徒步" in alias_by_item:
                    return [
                        {
                            "item": "山谷徒步",
                            "text": "山谷徒步取消不再安排。",
                            "target": [alias_by_item["山谷徒步"]],
                            "op": ["drop"],
                            "src": [["u"]],
                        }
                    ]
                return _simple_new_handler(payload, _msgs)

            model = _StubChatModel(_seven_turn_handler)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=model)

            turns = [
                (1, "星海读书会定在12月28日晚上7点，在云杉书屋二楼。", "好的。", "2026-11-10T09:00:00+08:00"),
                (2, "补充一下，星海读书会要带《沙丘》精装本。", "明白。", "2026-11-10T10:00:00+08:00"),
                (3, "确认星海读书会按原计划在云杉书屋二楼办。", "收到。", "2026-11-10T11:00:00+08:00"),
                (4, "星海读书会改到12月30日晚上8点，去松风咖啡馆。", "已更新。", "2026-11-10T12:00:00+08:00"),
                (5, "山谷徒步定在周六上午北门集合。", "好的。", "2026-11-10T13:00:00+08:00"),
                (6, "山谷徒步取消不去了。", "好的。", "2026-11-10T14:00:00+08:00"),
                (7, "今天天气真不错，随便聊聊。", "确实。", "2026-11-10T15:00:00+08:00"),
            ]

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3498") as client:
                    for n, u_text, a_text, ts in turns:
                        resp = await client.post(
                            "/auto_memory",
                            headers=self.headers,
                            json={
                                "session_id": "dsh-dedup-sess",
                                "messages": [
                                    {"id": f"u-{n}", "role": "user", "content": u_text, "created_at": ts},
                                    {"id": f"a-{n}", "role": "assistant", "content": a_text, "created_at": ts},
                                ],
                            },
                        )
                        body = resp.json()
                        self.assertTrue(body["success"], f"turn {n} failed: {body}")
                        self.assertEqual(len(body["metadata"]["enqueued_orders"]), 1, f"turn {n} enqueued wrong count")

                    # Exactly 7 model calls for 7 turns and 6 managed direct summary files (turn 7 is noop)!
                    self.assertEqual(len(model.calls), 7, f"expected 7 model calls, got {len(model.calls)}")
                    direct_mds = sorted((self.ws / "digest" / "direct").rglob("*.md"))
                    self.assertEqual(len(direct_mds), 6, f"expected 6 direct md files, got {len(direct_mds)}")

                    # Replay of exact same turn (same session_id + msg_id) -> 0 extra calls!
                    replay = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "dsh-dedup-sess",
                            "messages": [
                                {
                                    "id": "u-4",
                                    "role": "user",
                                    "content": "星海读书会改到12月30日晚上8点，去松风咖啡馆。",
                                    "created_at": "2026-11-10T12:00:00+08:00",
                                }
                            ],
                        },
                    )
                    self.assertTrue(replay.json()["success"])
                    self.assertEqual(len(model.calls), 7, "replaying accepted turn must not re-invoke model")

                    # Legitimate repeated utterance (exact same text as turn 1, new turn msg_id & timestamp) -> MUST be extracted!
                    repeat_turn = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "dsh-dedup-sess",
                            "messages": [
                                {
                                    "id": "u-8-repeat",
                                    "role": "user",
                                    "content": "星海读书会定在12月28日晚上7点，在云杉书屋二楼。",
                                    "created_at": "2026-11-10T16:00:00+08:00",
                                }
                            ],
                        },
                    )
                    self.assertTrue(repeat_turn.json()["success"], repeat_turn.json())
                    self.assertEqual(len(model.calls), 8, "legitimate repeated user utterance MUST NOT be dropped")
                    self.assertEqual(len(list((self.ws / "digest" / "direct").rglob("*.md"))), 7)

        asyncio.run(_scenario())

    def test_trusted_reextract_vector_lifecycle_hook_blocks_cutover_and_coordinates_rollback(self) -> None:
        """Trusted server-side reextract lifecycle extension point:
        - Cannot be injected/overridden via public HTTP parameters
        - prepare_shadow failure blocks cutover (live markdown & vector untouched, abort_shadow called)
        - commit_swap failure atomically rolls back BOTH markdown and vector
        - Successful cutover persists lifecycle state; explicit rollback restores BOTH markdown and vector
        - Concurrent write during prepare_shadow aborts cutover and triggers abort_shadow cleanup
        """

        class _MockVectorLifecycleHook(ReextractLifecycleHook):
            hook_name = "mock_vector_migration"

            def __init__(self) -> None:
                self.live_vector_version = "vec-v0-initial"
                self.staged_vectors: dict[str, str] = {}
                self.events: list[str] = []
                self.fail_stage: str | None = None
                self.pause_in_prepare: threading.Event | None = None
                self.release_prepare: threading.Event | None = None

            def on_preview(self, ctx: ReextractLifecycleContext):
                self.events.append(f"on_preview:{ctx.space_id}:{ctx.authorized_turns}")
                return ReextractLifecycleResult(
                    ok=True,
                    metadata={"currentVectorVersion": self.live_vector_version},
                )

            def prepare_shadow(self, ctx: ReextractLifecycleContext):
                self.events.append(f"prepare_shadow:{ctx.job_id}")
                assert ctx.shadow_workspace_dir is not None and ctx.shadow_workspace_dir.is_dir()
                if self.pause_in_prepare is not None:
                    self.pause_in_prepare.set()
                if self.release_prepare is not None:
                    self.release_prepare.wait(timeout=10.0)
                if self.fail_stage == "prepare_shadow":
                    self.staged_vectors[str(ctx.job_id)] = "partial-corrupt"
                    return ReextractLifecycleResult(
                        ok=False,
                        error_code="VECTOR_BUILD_FAILED",
                        error="simulated shadow vector embedding build failure",
                    )
                staged_ver = f"vec-shadow-{ctx.job_id}"
                self.staged_vectors[str(ctx.job_id)] = staged_ver
                return ReextractLifecycleResult(
                    ok=True,
                    state={"stagedVectorVersion": staged_ver, "summaryCount": len(ctx.created_summary_paths)},
                )

            def prepare_backup(self, ctx: ReextractLifecycleContext):
                self.events.append(f"prepare_backup:{ctx.backup_id}")
                return ReextractLifecycleResult(
                    ok=True,
                    state={"previousVectorVersion": self.live_vector_version},
                )

            def commit_swap(self, ctx: ReextractLifecycleContext):
                self.events.append(f"commit_swap:{ctx.job_id}")
                if self.fail_stage == "commit_swap":
                    self.live_vector_version = "vec-partial-broken"
                    return ReextractLifecycleResult(
                        ok=False,
                        error_code="VECTOR_SWAP_FAILED",
                        error="simulated vector pointer switch failure",
                    )
                self.live_vector_version = str(ctx.prepared_state["stagedVectorVersion"])
                self.staged_vectors.pop(str(ctx.job_id), None)
                return ReextractLifecycleResult(
                    ok=True,
                    state={"activeVectorVersion": self.live_vector_version},
                )

            def abort_shadow(self, ctx: ReextractLifecycleContext) -> None:
                self.events.append(f"abort_shadow:{ctx.job_id}:{ctx.reason}")
                self.staged_vectors.pop(str(ctx.job_id), None)

            def pre_rollback(self, ctx: ReextractLifecycleContext):
                self.events.append(f"pre_rollback:{ctx.backup_id}")
                if self.fail_stage == "pre_rollback":
                    return ReextractLifecycleResult(
                        ok=False,
                        error_code="VECTOR_BACKUP_CORRUPTED",
                        error="simulated missing vector backup",
                    )
                return ReextractLifecycleResult(ok=True)

            def on_rollback(self, ctx: ReextractLifecycleContext):
                self.events.append(f"on_rollback:{ctx.backup_id}:{ctx.reason}")
                prev = ctx.backup_state.get("previousVectorVersion")
                if prev:
                    self.live_vector_version = str(prev)
                return ReextractLifecycleResult(
                    ok=True,
                    state={"restoredVectorVersion": self.live_vector_version},
                )

        async def _scenario() -> None:
            app, api = _build_http_app(self.ws, space_id="vec-space", api_token=self.token)
            version_tag = {"v": "初版"}

            def _versioned_handler(payload, _msgs):
                text = payload["turn"][2]
                return [
                    {
                        "item": "向量联动事项",
                        "text": f"{text}（{version_tag['v']}）",
                        "target": [None],
                        "op": ["new"],
                        "src": [["u"]],
                    }
                ]

            await app.update_component(ComponentEnum.AS_LLM, "default", model=_StubChatModel(_versioned_handler))

            hook = _MockVectorLifecycleHook()
            app.context.metadata[META_REEXTRACT_LIFECYCLE_HOOK_KEY] = hook

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3498") as client:
                    # Public API must reject any attempt to inject lifecycle_hook / vectorHook!
                    for bad_key in ("lifecycle_hook", "vectorHook", "lifecycleHook"):
                        bad = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "vec-space", bad_key: "untrusted"},
                        )
                        self.assertFalse(bad.json()["success"])
                        self.assertEqual(bad.json()["metadata"]["errorCode"], "FORBIDDEN_PARAMETER")

                    # Seed initial live memory summary.
                    am = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "vec-s1",
                            "messages": [
                                {
                                    "id": "vm1",
                                    "role": "user",
                                    "content": "周五提交向量迁移评审材料。",
                                    "created_at": "2026-11-10T09:00:00+08:00",
                                }
                            ],
                        },
                    )
                    self.assertTrue(am.json()["success"], am.json())
                    initial_md_path = self.ws / am.json()["metadata"]["created_paths"][0]
                    initial_md_text = initial_md_path.read_text(encoding="utf-8")
                    self.assertIn("初版", initial_md_text)

                    # Case 1: prepare_shadow build failure MUST block switching (live markdown & vector untouched)!
                    version_tag["v"] = "重整版A"
                    hook.fail_stage = "prepare_shadow"
                    pv1 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "vec-space", "mode": "model"},
                    )
                    self.assertTrue(pv1.json()["metadata"]["canStart"])
                    self.assertEqual(
                        pv1.json()["metadata"]["lifecycle"]["currentVectorVersion"],
                        "vec-v0-initial",
                    )
                    st1 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "vec-space",
                            "previewId": pv1.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertFalse(st1.json()["success"])
                    self.assertEqual(st1.json()["metadata"]["errorCode"], "VECTOR_BUILD_FAILED")
                    self.assertFalse(st1.json()["metadata"]["completedRebuild"])
                    self.assertEqual(hook.live_vector_version, "vec-v0-initial")
                    self.assertEqual(hook.staged_vectors, {})
                    self.assertTrue(initial_md_path.is_file())
                    self.assertEqual(initial_md_path.read_text(encoding="utf-8"), initial_md_text)

                    # Case 2: commit_swap failure MUST atomically roll back BOTH markdown AND vector!
                    hook.fail_stage = "commit_swap"
                    pv2 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "vec-space", "mode": "model"},
                    )
                    st2 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "vec-space",
                            "previewId": pv2.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertFalse(st2.json()["success"])
                    self.assertEqual(st2.json()["metadata"]["errorCode"], "VECTOR_SWAP_FAILED")
                    self.assertFalse(st2.json()["metadata"]["completedRebuild"])
                    self.assertEqual(hook.live_vector_version, "vec-v0-initial")
                    self.assertTrue(initial_md_path.is_file())
                    self.assertEqual(initial_md_path.read_text(encoding="utf-8"), initial_md_text)

                    # Case 3: Successful rebuild switches BOTH markdown & vector; explicit rollback restores BOTH!
                    hook.fail_stage = None
                    hook.events.clear()
                    version_tag["v"] = "重整版B"
                    pv3 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "vec-space", "mode": "model"},
                    )
                    st3 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "vec-space",
                            "previewId": pv3.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    s3_meta = st3.json()["metadata"]
                    self.assertTrue(st3.json()["success"], st3.json())
                    self.assertTrue(s3_meta["completedRebuild"])
                    job_id = s3_meta["jobId"]
                    self.assertEqual(hook.live_vector_version, f"vec-shadow-{job_id}")
                    self.assertEqual(s3_meta["lifecycle"]["committed"]["activeVectorVersion"], f"vec-shadow-{job_id}")
                    rebuilt_mds = list((self.ws / "digest" / "direct").rglob("*.md"))
                    self.assertEqual(len(rebuilt_mds), 1)
                    self.assertIn("重整版B", rebuilt_mds[0].read_text(encoding="utf-8"))

                    # Explicit rollback coordinates vector restoration!
                    rb = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "rollback", "spaceId": "vec-space", "jobId": job_id},
                    )
                    self.assertTrue(rb.json()["success"], rb.json())
                    self.assertEqual(rb.json()["metadata"]["status"], "rolled_back")
                    self.assertEqual(
                        rb.json()["metadata"]["lifecycleRollback"]["state"]["restoredVectorVersion"],
                        "vec-v0-initial",
                    )
                    self.assertEqual(hook.live_vector_version, "vec-v0-initial")
                    self.assertTrue(initial_md_path.is_file())
                    self.assertEqual(initial_md_path.read_text(encoding="utf-8"), initial_md_text)
                    self.assertEqual(
                        [e.split(":", 1)[0] for e in hook.events],
                        ["on_preview", "prepare_shadow", "prepare_backup", "commit_swap", "pre_rollback", "on_rollback"],
                    )

                    # Case 4: Concurrent live write during prepare_shadow aborts cutover & calls abort_shadow!
                    hook.events.clear()
                    hook.pause_in_prepare = threading.Event()
                    hook.release_prepare = threading.Event()
                    pv4 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "vec-space", "mode": "model"},
                    )
                    st4 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "vec-space",
                            "previewId": pv4.json()["metadata"]["previewId"],
                            "wait": False,
                        },
                    )
                    self.assertTrue(st4.json()["success"], st4.json())
                    job4_id = st4.json()["metadata"]["jobId"]
                    self.assertTrue(await asyncio.to_thread(hook.pause_in_prepare.wait, 5.0))

                    # Concurrent auto_memory arrives while vector shadow build is running!
                    r_conc = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "vec-s2",
                            "messages": [
                                {
                                    "id": "vm2",
                                    "role": "user",
                                    "content": "并发新增：下周一同步索引进度。",
                                    "created_at": "2026-11-10T11:00:00+08:00",
                                }
                            ],
                        },
                    )
                    self.assertTrue(r_conc.json()["success"], r_conc.json())
                    hook.release_prepare.set()

                    final4: dict[str, Any] = {}
                    for _ in range(100):
                        pol = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "status", "spaceId": "vec-space", "jobId": job4_id},
                        )
                        final4 = pol.json()["metadata"]
                        if final4["status"] in {"failed", "completed"}:
                            break
                        await asyncio.sleep(0.05)

                    self.assertEqual(final4["status"], "failed", final4)
                    self.assertEqual(final4["errorCode"], "CONCURRENT_WRITE_CONFLICT")
                    self.assertEqual(hook.live_vector_version, "vec-v0-initial")
                    self.assertEqual(hook.staged_vectors, {})
                    self.assertTrue(
                        any(e.startswith(f"abort_shadow:{job4_id}:CONCURRENT_WRITE_CONFLICT") for e in hook.events),
                        hook.events,
                    )

        asyncio.run(_scenario())


if __name__ == "__main__":
    unittest.main()
