"""Isolated acceptance tests for managed_backend.py host-model bridge & direct model authorization.

Exercises the real `managed_backend.py` entry point (`build_managed_app`, `HostTransport`,
`model_settings`) against `repo/reme/` in isolated temporary workspaces with zero remote
network calls and zero writes to real spaces.
"""

from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any
import unittest
from unittest import mock

import httpx

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MANAGED_BACKEND_PATH = (
    REPO_ROOT / "integrations/dsh/plugins/dsh-steno-plugin/package/lib/managed_backend.py"
)
_SPEC = importlib.util.spec_from_file_location("steno_managed_backend_test_mod", MANAGED_BACKEND_PATH)
assert _SPEC is not None and _SPEC.loader is not None
mb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mb)

from reme.direct.lifecycle import META_REEXTRACT_LIFECYCLE_HOOK_KEY, ReextractLifecycleHook
from reme.direct.model_bridge import (
    META_HOST_SCOPE_KEY,
    META_MODEL_POLICY_KEY,
    META_REEXTRACT_GRANT_KEY,
    META_SPACE_ID_KEY,
    create_auto_memory_extractor,
    inspect_direct_model_capability,
    resolve_host_scope,
)
from reme.direct._vendor.steno_model_adapter.errors import ModelBindingError


def _chat_completion(content: Any, *, model: str = "steno-host") -> dict[str, Any]:
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return {
        "id": "chatcmpl-isolated-test",
        "object": "chat.completion",
        "created": 1766800000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 18, "total_tokens": 30},
    }


def _clean_env(overrides: dict[str, str]) -> dict[str, str]:
    base = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLM_", "OLLAMA_", "OPENAI_", "REME_STENO_DIRECT", "STENO_LLM_"))
    }
    base.update(
        {
            "EMBEDDING_BACKEND": "openai",
            "EMBEDDING_MODEL_NAME": "local-emb",
            "EMBEDDING_BASE_URL": "http://127.0.0.1:1/v1",
            "EMBEDDING_API_KEY": "local-test",
        }
    )
    base.update(overrides)
    return base


def _build_app(
    ws: Path,
    *,
    settings: dict[str, Any],
    env_overrides: dict[str, str],
    api_token: str = "t" * 64,
    reextract_lifecycle_hook: Any = None,
):
    merged_settings = {
        "workspace": str(ws),
        "port": 39200,
        "autoDreamEnabled": False,
        "dreamCron": "0 23 * * *",
        "llmConfigured": False,
        **settings,
    }
    env = _clean_env(env_overrides)
    with mock.patch.dict(os.environ, env, clear=True):
        return mb.build_managed_app(
            merged_settings,
            api_token=api_token,
            extra_components={"file_store": {"default": {"embedding_store": ""}}},
            extra_jobs={
                "index_update_loop": {"enabled": False},
                "digest_watch_loop": {"enabled": False},
                "resource_watch_loop": {"enabled": False},
                "proactive_refresh_cron": {"enabled": False},
                "dream_cron": {"enabled": False},
            },
            reextract_lifecycle_hook=reextract_lifecycle_hook,
        )


def _extract_msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text")
    return ""


class _LoopbackOpenAIServer:
    """Deterministic loopback-only OpenAI chat/completions stub for normal-model tests."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw)
                outer.calls.append(body)
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                order_payload = json.loads(_extract_msg_text(body["messages"][1]["content"]))
                actions = outer._handler(order_payload, body)
                resp = json.dumps(_chat_completion(actions, model=body.get("model", "local")), ensure_ascii=False).encode(
                    "utf-8"
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3)


class TestHostDirectManagedBackend(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="host-direct-mb-")
        self.root = Path(self._tmp.name)
        self.token = "a" * 64
        self.headers = {"X-ReMe-API-Token": self.token}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_host_model_scope_multi_turn_extraction_and_fail_closed_outside_turn(self) -> None:
        """HostTransport installs trusted host_scope, forces stream=False, handles multi-turn batch, and fails closed outside turns."""
        ws = self.root / "host-multi"
        ws.mkdir()

        # Deliberately omit STENO_LLM_STREAM to verify hostModel forces non-streaming.
        app, service, ht = _build_app(
            ws,
            settings={"hostModel": True, "llmConfigured": False, "spaceId": "default"},
            env_overrides={
                "LLM_BACKEND": "openai",
                "LLM_MODEL_NAME": "steno-host",
                "LLM_API_KEY": "in-process",
                "LLM_BASE_URL": "http://steno.invalid/v1",
            },
            api_token=self.token,
        )
        assert ht is not None
        self.assertEqual(app.context.metadata.get(META_SPACE_ID_KEY), "default")
        self.assertEqual(app.context.metadata.get(META_HOST_SCOPE_KEY), ht.resolve_scope)
        self.assertIsNone(app.context.metadata.get(META_REEXTRACT_GRANT_KEY))
        policy = app.context.metadata.get(META_MODEL_POLICY_KEY)
        self.assertIsNotNone(policy)
        self.assertFalse(policy.allow_remote_model)
        self.assertTrue(policy.allow_host_model_for_auto_memory)
        self.assertFalse(policy.allow_host_model_for_reextract)
        self.assertIs(app.context.components["as_llm"]["default"].kwargs.get("stream"), False)
        self.assertEqual(app.context.components["as_llm"]["default"].kwargs.get("max_retries"), 0)

        # Outside an active request, host_scope resolves to None and capability is unbound.
        self.assertIsNone(resolve_host_scope(app.context, space_id="default", session_id="dsh-s1"))

        async def _scenario() -> None:
            api = service.service
            async with api.router.lifespan_context(api):
                # Calling handle_async_request outside an active turn fails closed immediately.
                with self.assertRaises(RuntimeError):
                    await ht.handle_async_request(httpx.Request("POST", "http://steno.invalid/v1/chat/completions", json={}))

                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                    # Send 2 turns in one auto_memory batch so 2 sequential orders require 2 distinct continuations.
                    r1 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "req-batch-1",
                            "session_id": "dsh-sess-alpha",
                            "date": "2026-12-27",
                            "messages": [
                                {
                                    "id": "m1",
                                    "role": "user",
                                    "content": [{"type": "text", "text": "下周二上午10点在301会议室做架构评审。"}],
                                    "created_at": "2026-12-27T09:00:00+08:00",
                                },
                                {
                                    "id": "m2",
                                    "role": "assistant",
                                    "content": [{"type": "text", "text": "收到。"}],
                                    "created_at": "2026-12-27T09:00:05+08:00",
                                },
                                {
                                    "id": "m3",
                                    "role": "user",
                                    "content": [{"type": "text", "text": "架构评审改到下周二下午2点，还在301会议室。"}],
                                    "created_at": "2026-12-27T09:10:00+08:00",
                                },
                            ],
                        },
                    )
                    self.assertEqual(r1.status_code, 200)
                    p1 = r1.json()["metadata"]["stenoPrompt"]
                    self.assertEqual(p1["request_id"], "req-batch-1")
                    self.assertEqual(p1["session_id"], "dsh-sess-alpha")
                    self.assertFalse(p1["body"].get("stream", False))
                    order1_payload = json.loads(_extract_msg_text(p1["body"]["messages"][1]["content"]))
                    self.assertIn("上午10点", order1_payload["turn"][2])
                    self.assertEqual(order1_payload["history"], [])

                    # Resume order 1 -> must advance to order 2 with order 1 in candidate bank `p1`!
                    r2 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "req-batch-1",
                            "stenoResume": p1["resume"],
                            "completion": _chat_completion(
                                [
                                    {
                                        "item": "架构评审",
                                        "text": "下周二上午10点在301会议室做架构评审。",
                                        "target": [None],
                                        "op": ["new"],
                                        "src": [["u"]],
                                    }
                                ]
                            ),
                        },
                    )
                    self.assertEqual(r2.status_code, 200)
                    p2 = r2.json()["metadata"]["stenoPrompt"]
                    self.assertEqual(p2["request_id"], "req-batch-1")
                    self.assertEqual(p2["session_id"], "dsh-sess-alpha")
                    self.assertNotEqual(p2["resume"], p1["resume"])
                    order2_payload = json.loads(_extract_msg_text(p2["body"]["messages"][1]["content"]))
                    self.assertIn("下午2点", order2_payload["turn"][2])
                    self.assertEqual(len(order2_payload["history"]), 1)
                    self.assertEqual(order2_payload["history"][0][0], "p1")
                    self.assertEqual(order2_payload["history"][0][1], "架构评审")

                    # Replaying already-consumed resume token 1 fails with 409 without disturbing token 2.
                    replay1 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "req-batch-1",
                            "stenoResume": p1["resume"],
                            "completion": _chat_completion([]),
                        },
                    )
                    self.assertEqual(replay1.status_code, 409)

                    # Resume order 2 -> commits both records and completes request.
                    r3 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "req-batch-1",
                            "stenoResume": p2["resume"],
                            "completion": _chat_completion(
                                [
                                    {
                                        "item": "架构评审",
                                        "text": "架构评审改到下周二下午2点，在301会议室。",
                                        "target": ["p1"],
                                        "op": ["edit"],
                                        "src": [["u"]],
                                    }
                                ]
                            ),
                        },
                    )
                    self.assertEqual(r3.status_code, 200)
                    body3 = r3.json()
                    self.assertTrue(body3["success"], body3)
                    self.assertEqual(len(body3["metadata"]["committed_records"]), 2)
                    self.assertFalse(body3["metadata"]["standalone_session_summary_created"])
                    self.assertFalse((ws / "daily" / "2026-12-27").exists())
                    self.assertTrue((ws / "daily" / "2026-12-27.md").is_file())
                    self.assertEqual(ht.waiting, {})
                    self.assertEqual(ht.active_requests, {})

                    # Replaying token 2 after completion is also rejected.
                    replay2 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "req-batch-1",
                            "stenoResume": p2["resume"],
                            "completion": _chat_completion([]),
                        },
                    )
                    self.assertEqual(replay2.status_code, 409)

        asyncio.run(_scenario())

    def test_concurrent_turn_order_isolation_cancellation_and_forged_session_rejection(self) -> None:
        """Two concurrent auto_memory turns remain strictly isolated; forged session orders are rejected."""
        ws = self.root / "host-concurrent"
        ws.mkdir()

        app, service, ht = _build_app(
            ws,
            settings={"hostModel": True, "llmConfigured": False, "spaceId": "default"},
            env_overrides={
                "LLM_BACKEND": "openai",
                "LLM_MODEL_NAME": "steno-host",
                "LLM_API_KEY": "in-process",
                "LLM_BASE_URL": "http://steno.invalid/v1",
                "STENO_LLM_STREAM": "0",
            },
            api_token=self.token,
        )
        assert ht is not None

        async def _scenario() -> None:
            api = service.service
            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                    # Missing request_id or session_id -> HTTP 400.
                    bad_req = await client.post("/auto_memory", headers=self.headers, json={"session_id": "s1", "messages": []})
                    self.assertEqual(bad_req.status_code, 400)
                    bad_sess = await client.post("/auto_memory", headers=self.headers, json={"request_id": "r0", "messages": []})
                    self.assertEqual(bad_sess.status_code, 400)

                    # Start Turn A (session A) and Turn B (session B) concurrently.
                    ra = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "req-A",
                            "session_id": "dsh-sessA",
                            "date": "2026-12-27",
                            "messages": [
                                {
                                    "id": "a1",
                                    "role": "user",
                                    "content": "项目A周五发布。",
                                    "created_at": "2026-12-27T10:00:00+08:00",
                                }
                            ],
                        },
                    )
                    rb = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "req-B",
                            "session_id": "dsh-sessB",
                            "date": "2026-12-27",
                            "messages": [
                                {
                                    "id": "b1",
                                    "role": "user",
                                    "content": "项目B下周一联调。",
                                    "created_at": "2026-12-27T10:01:00+08:00",
                                }
                            ],
                        },
                    )
                    pa = ra.json()["metadata"]["stenoPrompt"]
                    pb = rb.json()["metadata"]["stenoPrompt"]
                    self.assertEqual(pa["session_id"], "dsh-sessA")
                    self.assertEqual(pb["session_id"], "dsh-sessB")
                    self.assertNotEqual(pa["resume"], pb["resume"])

                    # Duplicate active request_id rejected with 409.
                    dup = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={"request_id": "req-A", "session_id": "dsh-sessA", "messages": []},
                    )
                    self.assertEqual(dup.status_code, 409)

                    # Cross-request and cross-session continuation tokens rejected with 409 without consuming tokens.
                    cross1 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={"request_id": "req-A", "stenoResume": pb["resume"], "completion": _chat_completion([])},
                    )
                    self.assertEqual(cross1.status_code, 409)
                    cross2 = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "req-A",
                            "session_id": "dsh-sessB",
                            "stenoResume": pa["resume"],
                            "completion": _chat_completion([]),
                        },
                    )
                    self.assertEqual(cross2.status_code, 409)

                    # Cancel Turn A explicitly -> 409 cancelled, Turn B remains unaffected!
                    cancel_a = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={"request_id": "req-A", "stenoResume": pa["resume"], "completion": None},
                    )
                    self.assertEqual(cancel_a.status_code, 409)
                    self.assertIn("cancelled", cancel_a.json()["detail"].lower())

                    # Complete Turn B cleanly!
                    done_b = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "req-B",
                            "stenoResume": pb["resume"],
                            "completion": _chat_completion(
                                [
                                    {
                                        "item": "项目B联调",
                                        "text": "项目B下周一联调。",
                                        "target": [None],
                                        "op": ["new"],
                                        "src": [["u"]],
                                    }
                                ]
                            ),
                        },
                    )
                    self.assertEqual(done_b.status_code, 200)
                    self.assertTrue(done_b.json()["success"], done_b.json())
                    self.assertEqual(len(done_b.json()["metadata"]["created_paths"]), 1)

                # Direct scope verification: an active host turn for sessA MUST reject a forged order for sessB!
                exchange = asyncio.Queue()
                scope = mb._TurnScope(space_id="default", session_id="dsh-sessA", request_id="req-forged")
                t_ex = ht.current.set(exchange)
                t_sc = ht.current_scope.set(scope)
                try:
                    ext = create_auto_memory_extractor(
                        app_context=app.context,
                        workspace_dir=ws,
                        space_id="default",
                        session_id="dsh-sessA",
                    )
                    forged_order = {
                        "order_id": "ord-forged",
                        "request_sha256": "0" * 64,
                        "turn": {
                            "session_id": "dsh-sessB",
                            "time": "2026-12-27T10:00:00+08:00",
                            "user": "伪造会话测试",
                        },
                        "payload": {
                            "turn": ["u", "2026-12-27T10:00:00+08:00", "伪造会话测试"],
                            "history": [],
                        },
                    }
                    with self.assertRaises(ModelBindingError) as ctx_err:
                        await ext.extract_async(forged_order)
                    self.assertEqual(ctx_err.exception.error_code, "BINDING_MISMATCH")
                    self.assertTrue(exchange.empty())
                finally:
                    ht.current_scope.reset(t_sc)
                    ht.current.reset(t_ex)

        asyncio.run(_scenario())

    def test_direct_reextract_whitelisted_and_never_reuses_host_session_even_with_remote_env(self) -> None:
        """POST /direct_reextract is exposed on HTTP whitelist and ALWAYS blocks host-session reuse."""
        ws = self.root / "host-reextract"
        ws.mkdir()

        # Even if REME_STENO_DIRECT_ALLOW_REMOTE_MODEL=1 is set in env, hostModel mode MUST block reextract!
        app, service, ht = _build_app(
            ws,
            settings={"hostModel": True, "llmConfigured": False, "spaceId": "default"},
            env_overrides={
                "LLM_BACKEND": "openai",
                "LLM_MODEL_NAME": "steno-host",
                "LLM_API_KEY": "in-process",
                "LLM_BASE_URL": "http://steno.invalid/v1",
                "STENO_LLM_STREAM": "0",
                "REME_STENO_DIRECT_ALLOW_REMOTE_MODEL": "1",
            },
            api_token=self.token,
        )
        assert ht is not None
        route_paths = {getattr(r, "path", "") for r in service.service.routes}
        self.assertIn("/direct_reextract", route_paths)
        self.assertIn("/direct_queue", route_paths)
        self.assertIn("/auto_memory", route_paths)

        async def _scenario() -> None:
            api = service.service
            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                    # Pause a live host auto_memory turn so a real host session exchange is actively waiting!
                    r_am = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "req-live-1",
                            "session_id": "dsh-live",
                            "date": "2026-12-27",
                            "messages": [
                                {
                                    "id": "l1",
                                    "role": "user",
                                    "content": "下周四提交季报。",
                                    "created_at": "2026-12-27T11:00:00+08:00",
                                }
                            ],
                        },
                    )
                    self.assertEqual(r_am.status_code, 200)
                    prompt = r_am.json()["metadata"]["stenoPrompt"]

                    # While live host exchange is waiting, call POST /direct_reextract preview & start.
                    for mode in ("model", "llm"):
                        prev = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "default", "mode": mode},
                        )
                        self.assertEqual(prev.status_code, 200)
                        pm = prev.json()["metadata"]
                        self.assertTrue(pm["ok"])
                        self.assertFalse(pm["canStart"])
                        self.assertFalse(pm["modelAvailable"])
                        self.assertEqual(pm["modelErrorCode"], "BINDING_MISMATCH")

                        start = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "start",
                                "spaceId": "default",
                                "previewId": pm["previewId"],
                                "confirmRealModel": True,
                                "wait": True,
                            },
                        )
                        self.assertEqual(start.status_code, 200)
                        sm = start.json()
                        self.assertFalse(sm["success"])
                        self.assertEqual(sm["metadata"]["errorCode"], "BINDING_MISMATCH")
                        self.assertTrue(sm["metadata"]["liveStoreUntouched"])

                    # Clean up the paused live exchange.
                    await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={"request_id": "req-live-1", "stenoResume": prompt["resume"], "completion": None},
                    )

        asyncio.run(_scenario())

    def test_independent_local_loopback_model_auto_memory_and_direct_reextract_e2e(self) -> None:
        """Independently configured keyless loopback OpenAI model works for both auto_memory and direct_reextract."""
        ws = self.root / "local-normal"
        ws.mkdir()
        # Plant a handwritten manual note that reextract MUST preserve byte-for-byte.
        manual_note = ws / "digest" / "manual-keep.md"
        manual_note.parent.mkdir(parents=True, exist_ok=True)
        manual_bytes = "---\nname: manual-keep\ndescription: 手写笔记\n---\n\n请原样保留。\n".encode("utf-8")
        manual_note.write_bytes(manual_bytes)

        def _llm_handler(order_payload, _body):
            text = order_payload["turn"][2]
            return [
                {
                    "item": "本地模型同步",
                    "text": f"已记录：{text}",
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                }
            ]

        with _LoopbackOpenAIServer(_llm_handler) as srv:
            app, service, ht = _build_app(
                ws,
                settings={"llmConfigured": True, "hostModel": False, "spaceId": "work-space"},
                env_overrides={
                    "LLM_BACKEND": "openai",
                    "LLM_MODEL_NAME": "local-mock-model",
                    "LLM_API_KEY": "",
                    "LLM_BASE_URL": srv.base_url,
                    "STENO_LLM_STREAM": "0",
                },
                api_token=self.token,
            )
            self.assertIsNone(ht)
            self.assertEqual(app.context.metadata.get(META_SPACE_ID_KEY), "work-space")

            cap = inspect_direct_model_capability(app_context=app.context, workspace_dir=ws, space_id="work-space")
            self.assertTrue(cap["autoMemory"]["available"])
            self.assertFalse(cap["autoMemory"]["isRemote"])
            self.assertFalse(cap["autoMemory"]["isHostModel"])
            self.assertTrue(cap["reextract"]["available"])
            self.assertFalse(cap["reextract"]["isRemote"])

            async def _scenario() -> None:
                api = service.service
                async with api.router.lifespan_context(api):
                    transport = httpx.ASGITransport(app=api)
                    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                        # 1. Live auto_memory via local loopback model.
                        am = await client.post(
                            "/auto_memory",
                            headers=self.headers,
                            json={
                                "request_id": "local-req-1",
                                "session_id": "dsh-local-1",
                                "date": "2026-12-27",
                                "messages": [
                                    {
                                        "id": "loc1",
                                        "role": "user",
                                        "content": "每周五下午五点备份文档。",
                                        "created_at": "2026-12-27T14:00:00+08:00",
                                    }
                                ],
                            },
                        )
                        self.assertEqual(am.status_code, 200)
                        self.assertTrue(am.json()["success"], am.json())
                        self.assertEqual(len(srv.calls), 1)

                        # 2. Space mismatch check on direct_reextract.
                        bad_space = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "default", "mode": "model"},
                        )
                        self.assertFalse(bad_space.json()["success"])
                        self.assertEqual(bad_space.json()["metadata"]["errorCode"], "SPACE_MISMATCH")

                        # 3. Real direct_reextract preview -> start -> status -> rollback on managed HTTP whitelist!
                        prev = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "work-space", "mode": "llm"},
                        )
                        pm = prev.json()["metadata"]
                        self.assertTrue(pm["ok"], pm)
                        self.assertTrue(pm["canStart"], pm)
                        self.assertTrue(pm["modelAvailable"])
                        self.assertEqual(pm["protection"]["manualNotesCount"], 1)

                        started = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "start",
                                "spaceId": "work-space",
                                "previewId": pm["previewId"],
                                "confirmRealModel": True,
                                "wait": True,
                            },
                        )
                        sm = started.json()
                        self.assertTrue(sm["success"], sm)
                        self.assertEqual(sm["metadata"]["status"], "completed")
                        self.assertTrue(sm["metadata"]["completedRebuild"])
                        self.assertTrue(sm["metadata"]["rollbackAvailable"])
                        self.assertEqual(manual_note.read_bytes(), manual_bytes)
                        self.assertEqual(len(srv.calls), 2)

                        # Rollback works cleanly too.
                        rb = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "rollback",
                                "spaceId": "work-space",
                                "jobId": sm["metadata"]["jobId"],
                            },
                        )
                        self.assertTrue(rb.json()["success"], rb.json())
                        self.assertEqual(manual_note.read_bytes(), manual_bytes)

            asyncio.run(_scenario())

    def test_independent_remote_ollama_and_unconfigured_authorization_policies(self) -> None:
        """Remote models fail closed without authorization, honor explicit auth + confirmRealModel, and classify Ollama hosts accurately."""
        # 1. Remote OpenAI WITHOUT REME_STENO_DIRECT_ALLOW_REMOTE_MODEL -> REMOTE_MODEL_DISABLED (zero network!)
        ws_denied = self.root / "remote-denied"
        ws_denied.mkdir()
        app_d, svc_d, _ = _build_app(
            ws_denied,
            settings={"llmConfigured": True, "hostModel": False},
            env_overrides={
                "LLM_BACKEND": "openai",
                "LLM_MODEL_NAME": "remote-gpt",
                "LLM_API_KEY": "sk-never-sent",
                "LLM_BASE_URL": "https://remote.invalid/v1",
            },
            api_token=self.token,
        )
        cap_d = inspect_direct_model_capability(app_context=app_d.context, workspace_dir=ws_denied)
        self.assertFalse(cap_d["autoMemory"]["available"])
        self.assertTrue(cap_d["autoMemory"]["isRemote"])
        self.assertEqual(cap_d["autoMemory"]["errorCode"], "REMOTE_MODEL_DISABLED")
        self.assertFalse(cap_d["reextract"]["available"])
        self.assertEqual(cap_d["reextract"]["errorCode"], "REMOTE_MODEL_DISABLED")

        async def _check_remote_denied() -> None:
            api = svc_d.service
            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                    am = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "rem-1",
                            "session_id": "dsh-rem",
                            "messages": [
                                {
                                    "id": "rm1",
                                    "role": "user",
                                    "content": "测试远程拦截。",
                                    "created_at": "2026-12-27T15:00:00+08:00",
                                }
                            ],
                        },
                    )
                    self.assertEqual(am.status_code, 200)
                    self.assertFalse(am.json()["success"])
                    self.assertEqual(am.json()["metadata"]["errorCode"], "REMOTE_MODEL_DISABLED")
                    self.assertTrue(am.json()["metadata"]["transcript_saved"])
                    self.assertTrue(am.json()["metadata"]["recoverable"])

                    prev = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "default", "mode": "llm"},
                    )
                    self.assertFalse(prev.json()["metadata"]["canStart"])
                    self.assertEqual(prev.json()["metadata"]["modelErrorCode"], "REMOTE_MODEL_DISABLED")

                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "default",
                            "previewId": prev.json()["metadata"]["previewId"],
                            "confirmRealModel": True,
                            "wait": True,
                        },
                    )
                    self.assertFalse(st.json()["success"])
                    self.assertEqual(st.json()["metadata"]["errorCode"], "REMOTE_MODEL_DISABLED")

        asyncio.run(_check_remote_denied())

        # 2. Remote OpenAI WITH REME_STENO_DIRECT_ALLOW_REMOTE_MODEL=1 -> authorized in policy & step kwargs,
        #    while mode="llm" start WITHOUT confirmRealModel=True still fails closed (ZERO network calls!).
        ws_allowed = self.root / "remote-allowed"
        ws_allowed.mkdir()
        dialog_dir = ws_allowed / "session" / "dialog"
        dialog_dir.mkdir(parents=True, exist_ok=True)
        (dialog_dir / "dsh-rem-seed.jsonl").write_text(
            json.dumps(
                {
                    "id": "seed-1",
                    "role": "user",
                    "content": [{"type": "text", "text": "下周四上午十点客户回访。"}],
                    "created_at": "2026-12-27T12:00:00+08:00",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        app_a, svc_a, _ = _build_app(
            ws_allowed,
            settings={"llmConfigured": True, "hostModel": False},
            env_overrides={
                "LLM_BACKEND": "openai",
                "LLM_MODEL_NAME": "remote-gpt",
                "LLM_API_KEY": "sk-never-sent",
                "LLM_BASE_URL": "https://remote.invalid/v1",
                "REME_STENO_DIRECT_ALLOW_REMOTE_MODEL": "1",
            },
            api_token=self.token,
        )
        cap_a = inspect_direct_model_capability(app_context=app_a.context, workspace_dir=ws_allowed)
        self.assertTrue(cap_a["autoMemory"]["available"])
        self.assertTrue(cap_a["autoMemory"]["isRemote"])
        self.assertTrue(cap_a["reextract"]["available"])
        am_step_cfg = app_a.config.jobs["auto_memory"].steps[0]
        am_step_dump = am_step_cfg.model_dump() if hasattr(am_step_cfg, "model_dump") else dict(am_step_cfg)
        self.assertTrue(am_step_dump.get("allow_remote_model"))
        self.assertTrue(am_step_dump.get("allow_real_model"))

        async def _check_remote_confirm_gate() -> None:
            api = svc_a.service
            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                    prev = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "default", "mode": "llm"},
                    )
                    pm = prev.json()["metadata"]
                    self.assertTrue(pm["canStart"], pm)
                    self.assertTrue(pm["realModelAllowed"])
                    self.assertTrue(pm["willInvokeRealModel"])
                    # Without confirmRealModel=True, start MUST fail closed before any network call!
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "default",
                            "previewId": pm["previewId"],
                            "confirmRealModel": False,
                            "wait": True,
                        },
                    )
                    self.assertFalse(st.json()["success"])
                    self.assertEqual(st.json()["metadata"]["errorCode"], "REAL_MODEL_DISABLED")

        asyncio.run(_check_remote_confirm_gate())

        # 3. Ollama local vs remote host classification!
        ws_ol_loc = self.root / "ollama-local"
        ws_ol_loc.mkdir()
        app_ol_loc, _, _ = _build_app(
            ws_ol_loc,
            settings={"llmConfigured": True, "hostModel": False},
            env_overrides={
                "LLM_BACKEND": "ollama",
                "LLM_MODEL_NAME": "qwen2.5:7b",
                "OLLAMA_HOST": "http://127.0.0.1:11434",
            },
            api_token=self.token,
        )
        cap_ol_loc = inspect_direct_model_capability(app_context=app_ol_loc.context, workspace_dir=ws_ol_loc)
        self.assertTrue(cap_ol_loc["autoMemory"]["available"])
        self.assertFalse(cap_ol_loc["autoMemory"]["isRemote"])

        ws_ol_rem = self.root / "ollama-remote"
        ws_ol_rem.mkdir()
        app_ol_rem, _, _ = _build_app(
            ws_ol_rem,
            settings={"llmConfigured": True, "hostModel": False},
            env_overrides={
                "LLM_BACKEND": "ollama",
                "LLM_MODEL_NAME": "qwen2.5:7b",
                "OLLAMA_HOST": "http://10.0.0.5:11434",
            },
            api_token=self.token,
        )
        cap_ol_rem = inspect_direct_model_capability(app_context=app_ol_rem.context, workspace_dir=ws_ol_rem)
        self.assertFalse(cap_ol_rem["autoMemory"]["available"])
        self.assertTrue(cap_ol_rem["autoMemory"]["isRemote"])
        self.assertEqual(cap_ol_rem["autoMemory"]["errorCode"], "REMOTE_MODEL_DISABLED")

        # 4. Unconfigured model (neither hostModel nor llmConfigured) preserves 503 auto_memory + fail-closed direct_reextract.
        ws_none = self.root / "unconfigured"
        ws_none.mkdir()
        _, svc_none, _ = _build_app(
            ws_none,
            settings={"llmConfigured": False, "hostModel": False},
            env_overrides={},
            api_token=self.token,
        )

        async def _check_unconfigured() -> None:
            api = svc_none.service
            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                    am = await client.post("/auto_memory", headers=self.headers, json={})
                    self.assertEqual(am.status_code, 503)
                    self.assertEqual(
                        am.json()["detail"],
                        "Steno auto memory requires LLM_BASE_URL or LLM_API_KEY",
                    )
                    prev = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "default", "mode": "model"},
                    )
                    self.assertEqual(prev.status_code, 200)
                    self.assertFalse(prev.json()["metadata"]["canStart"])
                    self.assertEqual(prev.json()["metadata"]["modelErrorCode"], "MODEL_UNCONFIGURED")

        asyncio.run(_check_unconfigured())

    def test_managed_direct_queue_safe_stats_recovery_and_security_lockdown(self) -> None:
        """Managed /direct_queue serves safe stats & authorized recovery, blocks submit_receipt/bypass, and enforces spaceId."""
        ws = self.root / "managed-queue"
        ws.mkdir()

        def _llm_handler(order_payload, _body):
            text = order_payload["turn"][2]
            return [
                {
                    "item": "队列恢复验证",
                    "text": f"已恢复：{text}",
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                }
            ]

        with _LoopbackOpenAIServer(_llm_handler) as srv:
            app, service, _ = _build_app(
                ws,
                settings={"llmConfigured": True, "hostModel": False, "spaceId": "queue-space"},
                env_overrides={
                    "LLM_BACKEND": "openai",
                    "LLM_MODEL_NAME": "local-queue-model",
                    "LLM_API_KEY": "",
                    "LLM_BASE_URL": srv.base_url,
                    "STENO_LLM_STREAM": "0",
                },
                api_token=self.token,
            )
            route_paths = {getattr(r, "path", "") for r in service.service.routes}
            self.assertIn("/direct_queue", route_paths)

            async def _scenario_local() -> None:
                api = service.service
                async with api.router.lifespan_context(api):
                    transport = httpx.ASGITransport(app=api)
                    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                        # 1. Missing/wrong API token is rejected with 401.
                        unauth = await client.post("/direct_queue", json={"action": "stats", "spaceId": "queue-space"})
                        self.assertEqual(unauth.status_code, 401)
                        bad_tok = await client.post(
                            "/direct_queue",
                            headers={"X-ReMe-API-Token": "wrong-token"},
                            json={"action": "stats", "spaceId": "queue-space"},
                        )
                        self.assertEqual(bad_tok.status_code, 401)

                        # 2. Enqueue one real pending order via queue_only auto_memory (no fake commit).
                        am_q = await client.post(
                            "/auto_memory",
                            headers=self.headers,
                            json={
                                "request_id": "q-seed-1",
                                "session_id": "dsh-q-sess",
                                "mode": "queue_only",
                                "messages": [
                                    {
                                        "id": "qm1",
                                        "role": "user",
                                        "content": "下周五下午四点提交安全审计报告。",
                                        "created_at": "2026-12-27T16:00:00+08:00",
                                    }
                                ],
                            },
                        )
                        self.assertEqual(am_q.status_code, 200)
                        self.assertEqual(len(srv.calls), 0)

                        # 3. Safe stats, list, inspect, capability return HTTP 200 with trusted spaceId.
                        st = await client.post(
                            "/direct_queue",
                            headers=self.headers,
                            json={"action": "stats", "spaceId": "queue-space"},
                        )
                        self.assertEqual(st.status_code, 200)
                        stb = st.json()
                        self.assertTrue(stb["success"], stb)
                        self.assertEqual(stb["metadata"]["spaceId"], "queue-space")
                        self.assertEqual(stb["metadata"]["queueStats"]["pending"], 1)

                        lst = await client.post(
                            "/direct_queue",
                            headers=self.headers,
                            json={"action": "list", "spaceId": "queue-space", "status": "pending"},
                        )
                        self.assertTrue(lst.json()["success"])
                        orders = lst.json()["metadata"]["orders"]
                        self.assertEqual(len(orders), 1)
                        order_id = orders[0]["order_id"]

                        insp = await client.post(
                            "/direct_queue",
                            headers=self.headers,
                            json={"action": "inspect", "spaceId": "queue-space", "orderId": order_id},
                        )
                        self.assertTrue(insp.json()["success"])
                        self.assertEqual(insp.json()["metadata"]["order"]["order_id"], order_id)

                        cap = await client.post(
                            "/direct_queue",
                            headers=self.headers,
                            json={"action": "capability", "spaceId": "queue-space"},
                        )
                        self.assertTrue(cap.json()["success"])
                        self.assertTrue(cap.json()["metadata"]["reextract"]["available"])

                        # 4. Security lockdown: submit_receipt, forbidden params, and cross-space MUST be rejected.
                        for bad_payload, want_code in (
                            (
                                {
                                    "action": "submit_receipt",
                                    "spaceId": "queue-space",
                                    "orderId": order_id,
                                    "receipt": [{"item": "fake", "text": "x", "target": [None], "op": ["new"], "src": [["u"]]}],
                                },
                                "FORBIDDEN_ACTION",
                            ),
                            ({"action": "stats", "spaceId": "queue-space", "receipt": []}, "FORBIDDEN_PARAMETER"),
                            (
                                {"action": "retry_pending", "spaceId": "queue-space", "syntheticReceipts": []},
                                "FORBIDDEN_PARAMETER",
                            ),
                            (
                                {"action": "retry_pending", "spaceId": "queue-space", "allow_remote_model": True},
                                "FORBIDDEN_PARAMETER",
                            ),
                            ({"action": "stats", "spaceId": "default"}, "SPACE_MISMATCH"),
                        ):
                            bad_r = await client.post("/direct_queue", headers=self.headers, json=bad_payload)
                            self.assertEqual(bad_r.status_code, 200)
                            self.assertFalse(bad_r.json()["success"], bad_r.json())
                            self.assertEqual(bad_r.json()["metadata"]["errorCode"], want_code, bad_r.json())

                        # 5. Authorized local recovery via retry_pending succeeds and empties pending queue.
                        rec = await client.post(
                            "/direct_queue",
                            headers=self.headers,
                            json={"action": "retry_pending", "spaceId": "queue-space"},
                        )
                        self.assertEqual(rec.status_code, 200)
                        recb = rec.json()
                        self.assertTrue(recb["success"], recb)
                        self.assertEqual(recb["metadata"]["processed"], 1)
                        self.assertEqual(len(recb["metadata"]["committed_records"]), 1)
                        self.assertEqual(len(srv.calls), 1)

                        st_after = await client.post(
                            "/direct_queue",
                            headers=self.headers,
                            json={"action": "stats", "spaceId": "queue-space"},
                        )
                        self.assertEqual(st_after.json()["metadata"]["queueStats"]["pending"], 0)

            asyncio.run(_scenario_local())

        # 6. Host-model mode: /direct_queue stats works, submit_receipt blocked, retry_pending refuses host-session hijack!
        ws_host = self.root / "managed-queue-host"
        ws_host.mkdir()
        _, svc_host, _ = _build_app(
            ws_host,
            settings={"hostModel": True, "llmConfigured": False, "spaceId": "host-q-space"},
            env_overrides={
                "LLM_BACKEND": "openai",
                "LLM_MODEL_NAME": "steno-host",
                "LLM_API_KEY": "in-process",
                "LLM_BASE_URL": "http://steno.invalid/v1",
                "STENO_LLM_STREAM": "0",
                "REME_STENO_DIRECT_ALLOW_REMOTE_MODEL": "1",
            },
            api_token=self.token,
        )

        async def _scenario_host_queue() -> None:
            api = svc_host.service
            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                    # Seed pending order cleanly via queue_only.
                    q_seed = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "hq-seed-1",
                            "session_id": "dsh-hq",
                            "mode": "queue_only",
                            "messages": [
                                {
                                    "id": "hq1",
                                    "role": "user",
                                    "content": "宿主模式待恢复记录。",
                                    "created_at": "2026-12-27T16:10:00+08:00",
                                }
                            ],
                        },
                    )
                    self.assertTrue(q_seed.json()["success"], q_seed.json())

                    # Retry pending in hostModel mode MUST fail closed with BINDING_MISMATCH!
                    rec = await client.post(
                        "/direct_queue",
                        headers=self.headers,
                        json={"action": "retry_pending", "spaceId": "host-q-space"},
                    )
                    self.assertFalse(rec.json()["success"], rec.json())
                    self.assertEqual(rec.json()["metadata"]["errorCode"], "BINDING_MISMATCH")

        asyncio.run(_scenario_host_queue())

        # 7. Remote-blocked & remote-unconfirmed managed workers MUST fail closed on retry_pending!
        ws_rem = self.root / "managed-queue-remote"
        ws_rem.mkdir()
        _, svc_rem_off, _ = _build_app(
            ws_rem,
            settings={"llmConfigured": True, "hostModel": False, "spaceId": "rem-q-space"},
            env_overrides={
                "LLM_BACKEND": "openai",
                "LLM_MODEL_NAME": "remote-q-model",
                "LLM_API_KEY": "sk-never-sent",
                "LLM_BASE_URL": "https://remote.invalid/v1",
            },
            api_token=self.token,
        )

        async def _scenario_remote_queue_denied() -> None:
            api = svc_rem_off.service
            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                    await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "request_id": "rq-seed-1",
                            "session_id": "dsh-rq",
                            "mode": "queue_only",
                            "messages": [
                                {
                                    "id": "rq1",
                                    "role": "user",
                                    "content": "远端待恢复记录。",
                                    "created_at": "2026-12-27T16:20:00+08:00",
                                }
                            ],
                        },
                    )
                    rec = await client.post(
                        "/direct_queue",
                        headers=self.headers,
                        json={"action": "retry_pending", "spaceId": "rem-q-space", "confirmRealModel": True},
                    )
                    self.assertFalse(rec.json()["success"], rec.json())
                    self.assertEqual(rec.json()["metadata"]["errorCode"], "REMOTE_MODEL_DISABLED")

        asyncio.run(_scenario_remote_queue_denied())

        _, svc_rem_on, _ = _build_app(
            ws_rem,
            settings={"llmConfigured": True, "hostModel": False, "spaceId": "rem-q-space"},
            env_overrides={
                "LLM_BACKEND": "openai",
                "LLM_MODEL_NAME": "remote-q-model",
                "LLM_API_KEY": "sk-never-sent",
                "LLM_BASE_URL": "https://remote.invalid/v1",
                "REME_STENO_DIRECT_ALLOW_REMOTE_MODEL": "1",
            },
            api_token=self.token,
        )

        async def _scenario_remote_queue_unconfirmed() -> None:
            api = svc_rem_on.service
            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                    rec = await client.post(
                        "/direct_queue",
                        headers=self.headers,
                        json={"action": "retry_pending", "spaceId": "rem-q-space", "confirmRealModel": False},
                    )
                    self.assertFalse(rec.json()["success"], rec.json())
                    self.assertEqual(rec.json()["metadata"]["errorCode"], "REAL_MODEL_DISABLED")

        asyncio.run(_scenario_remote_queue_unconfirmed())

    def test_trusted_reextract_lifecycle_hook_and_joint_06b_entry(self) -> None:
        """Trusted server-side lifecycle hook & STENO_REEXTRACT_JOINT_06B entry wire cleanly and fail closed when absent."""
        import types

        # 1. Default: no hook registered, zero overhead.
        ws_def = self.root / "hook-default"
        ws_def.mkdir()
        app_def, _, _ = _build_app(
            ws_def,
            settings={"llmConfigured": False, "hostModel": False, "spaceId": "default"},
            env_overrides={},
            api_token=self.token,
        )
        self.assertIsNone(app_def.context.metadata.get(META_REEXTRACT_LIFECYCLE_HOOK_KEY))
        with self.assertRaises(TypeError):
            mb.register_reextract_lifecycle_hook(app_def, object())

        # 2. Trusted Python registration runs through POST /direct_reextract preview -> start -> rollback!
        ws_hook = self.root / "hook-trusted"
        ws_hook.mkdir()
        dialog_dir = ws_hook / "session" / "dialog"
        dialog_dir.mkdir(parents=True, exist_ok=True)
        (dialog_dir / "dsh-hk.jsonl").write_text(
            json.dumps(
                {
                    "id": "hk1",
                    "role": "user",
                    "content": [{"type": "text", "text": "周三下午两点做0.6B向量联动评审。"}],
                    "created_at": "2026-12-27T17:00:00+08:00",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        stages_called: list[str] = []

        class _RecordingHook(ReextractLifecycleHook):
            hook_name = "test_joint_06b_hook"

            def on_preview(self, ctx):
                stages_called.append(f"preview:{ctx.space_id}")
                return {"ok": True, "metadata": {"vectorTarget": "qwen3-0.6b-v2-mt-mrl"}}

            def prepare_shadow(self, ctx):
                stages_called.append(f"prepare_shadow:{ctx.space_id}")
                return {"ok": True, "state": {"shadowBuilt": True}}

            def prepare_backup(self, ctx):
                stages_called.append(f"prepare_backup:{ctx.space_id}")
                return {"ok": True, "state": {"backupReady": True}}

            def commit_swap(self, ctx):
                stages_called.append(f"commit_swap:{ctx.space_id}")
                return {"ok": True, "state": {"swapped": True}}

            def pre_rollback(self, ctx):
                stages_called.append(f"pre_rollback:{ctx.space_id}")
                return {"ok": True}

            def on_rollback(self, ctx):
                stages_called.append(f"on_rollback:{ctx.space_id}")
                return {"ok": True}

        def _llm_handler(order_payload, _body):
            return [
                {
                    "item": "联动评审",
                    "text": order_payload["turn"][2],
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                }
            ]

        with _LoopbackOpenAIServer(_llm_handler) as srv:
            app_hk, svc_hk, _ = _build_app(
                ws_hook,
                settings={"llmConfigured": True, "hostModel": False, "spaceId": "joint-space"},
                env_overrides={
                    "LLM_BACKEND": "openai",
                    "LLM_MODEL_NAME": "local-joint-model",
                    "LLM_API_KEY": "",
                    "LLM_BASE_URL": srv.base_url,
                    "STENO_LLM_STREAM": "0",
                },
                api_token=self.token,
                reextract_lifecycle_hook=_RecordingHook(),
            )
            self.assertIsNotNone(app_hk.context.metadata.get(META_REEXTRACT_LIFECYCLE_HOOK_KEY))

            async def _run_hook_e2e() -> None:
                api = svc_hk.service
                async with api.router.lifespan_context(api):
                    transport = httpx.ASGITransport(app=api)
                    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                        pv = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "joint-space", "mode": "llm"},
                        )
                        pmeta = pv.json()["metadata"]
                        self.assertTrue(pmeta["canStart"], pmeta)
                        self.assertEqual(pmeta["lifecycle"]["hookName"], "test_joint_06b_hook")
                        self.assertEqual(pmeta["lifecycle"]["vectorTarget"], "qwen3-0.6b-v2-mt-mrl")

                        st = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "start",
                                "spaceId": "joint-space",
                                "previewId": pmeta["previewId"],
                                "confirmRealModel": True,
                                "wait": True,
                            },
                        )
                        self.assertTrue(st.json()["success"], st.json())
                        job_id = st.json()["metadata"]["jobId"]

                        rb = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "rollback", "spaceId": "joint-space", "jobId": job_id},
                        )
                        self.assertTrue(rb.json()["success"], rb.json())

            asyncio.run(_run_hook_e2e())
            self.assertEqual(
                stages_called,
                [
                    "preview:joint-space",
                    "prepare_shadow:joint-space",
                    "prepare_backup:joint-space",
                    "commit_swap:joint-space",
                    "pre_rollback:joint-space",
                    "on_rollback:joint-space",
                ],
            )

        # 3. STENO_REEXTRACT_JOINT_06B=1 when reme.direct.joint is missing -> fail-closed blocker!
        ws_missing = self.root / "hook-missing-joint"
        ws_missing.mkdir()
        dialog_m = ws_missing / "session" / "dialog"
        dialog_m.mkdir(parents=True, exist_ok=True)
        (dialog_m / "dsh-m.jsonl").write_text(
            json.dumps(
                {
                    "id": "m1",
                    "role": "user",
                    "content": [{"type": "text", "text": "缺失joint模块时必须fail-closed。"}],
                    "created_at": "2026-12-27T17:10:00+08:00",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        with _LoopbackOpenAIServer(_llm_handler) as srv:
            with mock.patch.object(mb.importlib, "import_module", side_effect=ModuleNotFoundError("reme.direct.joint")):
                app_ms, svc_ms, _ = _build_app(
                    ws_missing,
                    settings={"llmConfigured": True, "hostModel": False, "spaceId": "missing-joint"},
                    env_overrides={
                        "LLM_BACKEND": "openai",
                        "LLM_MODEL_NAME": "local-joint-model",
                        "LLM_API_KEY": "",
                        "LLM_BASE_URL": srv.base_url,
                        "STENO_LLM_STREAM": "0",
                        "STENO_REEXTRACT_JOINT_06B": "1",
                    },
                    api_token=self.token,
                )
            hook_ms = app_ms.context.metadata.get(META_REEXTRACT_LIFECYCLE_HOOK_KEY)
            self.assertEqual(getattr(hook_ms, "hook_name", None), "joint_06b_unavailable")

            async def _check_fail_closed() -> None:
                api = svc_ms.service
                async with api.router.lifespan_context(api):
                    transport = httpx.ASGITransport(app=api)
                    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:39200") as client:
                        pv = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "missing-joint", "mode": "llm"},
                        )
                        pmeta = pv.json()["metadata"]
                        self.assertFalse(pmeta["canStart"])
                        self.assertTrue(
                            any("JOINT_06B_HOOK_UNAVAILABLE" in r for r in pmeta.get("blockingReasons", [])),
                            pmeta,
                        )
                        st = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "start",
                                "spaceId": "missing-joint",
                                "previewId": pmeta["previewId"],
                                "confirmRealModel": True,
                                "wait": True,
                            },
                        )
                        self.assertFalse(st.json()["success"], st.json())
                        self.assertEqual(st.json()["metadata"]["errorCode"], "JOINT_06B_HOOK_UNAVAILABLE")

            asyncio.run(_check_fail_closed())

        # 4. STENO_REEXTRACT_JOINT_06B=1 with mock reme.direct.joint module -> auto-discovers create_joint_reextract_hook!
        ws_mod = self.root / "hook-mock-joint"
        ws_mod.mkdir()
        fake_joint = types.ModuleType("reme.direct.joint")
        created_args: list[dict[str, Any]] = []

        def _fake_create_hook(*, app_context=None, workspace_dir=None, space_id="default", settings=None):
            created_args.append({"space_id": space_id, "workspace_dir": str(workspace_dir), "has_ctx": app_context is not None})
            return _RecordingHook()

        fake_joint.create_joint_reextract_hook = _fake_create_hook  # type: ignore[attr-defined]
        with mock.patch.object(mb.importlib, "import_module", return_value=fake_joint) as imp_mock:
            app_mod, _, _ = _build_app(
                ws_mod,
                settings={"llmConfigured": False, "hostModel": False, "spaceId": "mod-joint"},
                env_overrides={"STENO_REEXTRACT_JOINT_06B": "1"},
                api_token=self.token,
            )
            imp_mock.assert_called_once_with("reme.direct.joint")
        self.assertEqual(len(created_args), 1)
        self.assertEqual(created_args[0]["space_id"], "mod-joint")
        self.assertTrue(created_args[0]["has_ctx"])
        self.assertIsInstance(app_mod.context.metadata.get(META_REEXTRACT_LIFECYCLE_HOOK_KEY), _RecordingHook)

    def test_legacy_rollback_switch_remains_compatible(self) -> None:
        """REME_STENO_DIRECT=0 continues to wire legacy auto_memory_step under managed_backend."""
        ws = self.root / "legacy-mode"
        ws.mkdir()
        app, _, ht = _build_app(
            ws,
            settings={"hostModel": True, "llmConfigured": False},
            env_overrides={
                "REME_STENO_DIRECT": "0",
                "LLM_BACKEND": "openai",
                "LLM_MODEL_NAME": "steno-host",
                "LLM_API_KEY": "in-process",
                "LLM_BASE_URL": "http://steno.invalid/v1",
                "STENO_LLM_STREAM": "0",
            },
            api_token=self.token,
        )
        self.assertIsNotNone(ht)
        step_backends = [s.backend for s in app.config.jobs["auto_memory"].steps]
        self.assertEqual(step_backends, ["auto_memory_step", "auto_tag_step"])

    def test_managed_backend_native_shared_embedding_binding(self) -> None:
        """EMBEDDING_BACKEND=shared_embedding binds SharedEmbeddingAsEmbedding before app.start() and fails closed."""
        from reme.direct.shared_embedding import (
            SharedEmbeddingAsEmbedding,
            SharedEmbeddingConfigError,
        )
        from reme.enumeration import ComponentEnum

        ws = self.root / "shared-emb-space"
        ws.mkdir()
        tok_file = self.root / "shared-embedding.token"
        tok_file.write_text("s" * 64 + "\n", encoding="utf-8")

        app, _, _ = _build_app(
            ws,
            settings={"hostModel": False, "llmConfigured": False, "spaceId": "alpha"},
            env_overrides={
                "EMBEDDING_BACKEND": "shared_embedding",
                "EMBEDDING_BASE_URL": "http://127.0.0.1:18883/v1",
                "STENO_SHARED_EMBEDDING_URL": "http://127.0.0.1:18906",
                "STENO_SHARED_EMBEDDING_TOKEN_FILE": str(tok_file),
            },
            api_token=self.token,
        )
        emb = app.context.components[ComponentEnum.AS_EMBEDDING.value]["default"]
        self.assertIsInstance(emb, SharedEmbeddingAsEmbedding)
        self.assertEqual(emb.space_id, "alpha")
        self.assertEqual(emb.dimensions, 1024)
        self.assertEqual(app.config.components[ComponentEnum.AS_EMBEDDING.value]["default"].backend, "shared_embedding")

        # Forbidden legacy 4B port 18883 fails closed
        with self.assertRaises(SharedEmbeddingConfigError):
            _build_app(
                ws,
                settings={"hostModel": False, "llmConfigured": False, "spaceId": "alpha"},
                env_overrides={
                    "EMBEDDING_BACKEND": "shared_embedding",
                    "STENO_SHARED_EMBEDDING_URL": "http://127.0.0.1:18883",
                    "STENO_SHARED_EMBEDDING_TOKEN_FILE": str(tok_file),
                },
                api_token=self.token,
            )


if __name__ == "__main__":
    unittest.main()
