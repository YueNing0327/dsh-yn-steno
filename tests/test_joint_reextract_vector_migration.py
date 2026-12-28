"""Isolated joint integration tests for reextract + vector_migration + shared_embedding + live ReMe.

Uses ONLY isolated temp workspaces, a deterministic mock 0.6B engine (DeterministicStubEngine)
behind a real loopback SharedEmbeddingServer, a fake legacy 4B BaseAsEmbedding, and a
deterministic local chat stub. Zero GPU, zero real production DBs, zero real weight downloads.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from reme.components.as_embedding.base_as_embedding import BaseAsEmbedding
from reme.components.file_store.local_file_store import LocalFileStore
from reme.config import resolve_app_config
from reme.constants import REME_API_TOKEN_HEADER
from reme.core.application import Application
from reme.direct import (
    META_REEXTRACT_LIFECYCLE_HOOK_KEY,
    META_SPACE_ID_KEY,
    RemeDirectMemoryStore,
    resolve_reextract_lifecycle_hook,
)
from reme.direct.joint import (
    ENV_JOINT_VECTOR_ALLOW_WATCHER_PAUSE,
    ENV_JOINT_VECTOR_DEVICE,
    ENV_JOINT_VECTOR_DIMENSIONS,
    ENV_JOINT_VECTOR_DTYPE,
    ENV_JOINT_VECTOR_MIGRATION,
    ENV_REEXTRACT_JOINT_06B,
    ERR_FORBIDDEN_DIMENSION_BYPASS,
    ERR_GPU_FORBIDDEN,
    ERR_JOINT_CONFIG_INVALID,
    ERR_LIVE_INDEX_UNSAFE,
    ERR_LIVE_QUERY_SIDE_UNSAFE,
    ERR_LIVE_WATCHER_UNSAFE,
    ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION,
    ERR_SHARED_EMBEDDING_UNAVAILABLE,
    ERR_UNSUPPORTED_DTYPE,
    META_JOINT_MIGRATION_CONFIG_KEY,
    FailClosedJointLifecycleHook,
    JointMigrationConfig,
    JointReextractVectorLifecycleHook,
    SharedEmbeddingShadowEmbedder,
    attach_joint_runtime_loop,
    build_shared_verified_identity,
    configure_joint_migration,
    inspect_live_runtime_safety,
    inspect_live_vector_index_readonly,
    install_joint_migration_on_app,
    install_joint_reextract_hook,
)
from reme.direct.shared_embedding import (
    ENV_SHARED_EMBEDDING_TOKEN,
    ENV_SHARED_EMBEDDING_URL,
    EXPECTED_WEIGHTS_SHA256,
    QUERY_INSTRUCT,
    REQUIRED_DIMENSIONS,
    DeterministicStubEngine,
    SharedEmbeddingAsEmbedding,
    SharedEmbeddingClientConfig,
    SharedEmbeddingServer,
    SharedEmbeddingServerConfig,
)
from reme.direct.vector_migration import (
    ERR_MANIFEST_MISSING_LEGACY_INDEX,
    VectorIndexQuerier,
    VectorMigrationError,
    inspect_live_vector_index,
    verify_vector_index,
)
from reme.enumeration import ComponentEnum

_TEST_TOKEN = "steno-joint-test-token-0123456789abcdef0123456789"


class _FakeChatModel:
    """Deterministic zero-network local chat model for five-field extraction."""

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
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return {"content": reply}
        return {"content": json.dumps(reply, ensure_ascii=False)}


class _FakeLegacy4BAsEmbedding(BaseAsEmbedding):
    """Simulates a pre-migration legacy 4B 1024-d embedding provider (distinct vector_space_id)."""

    credential_cls = object  # type: ignore[assignment]
    default_endpoint = "http://127.0.0.1:18883/v1"
    supports_query_prefix: bool = False

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("dimensions", 1024)
        kwargs.setdefault("backend", "openai")
        kwargs.setdefault("model", "Qwen3-Embedding-4B")
        super().__init__(**kwargs)
        self.call_log: list[dict[str, Any]] = []

    @property
    def vector_space(self) -> tuple[str, ...]:
        return ("openai", "Qwen3-Embedding-4B", "1024", "http://127.0.0.1:18883/v1")

    def initialize_model(self) -> None:
        return None

    async def __call__(self, inputs: list[Any], **kwargs: Any) -> list[list[float]]:
        self.call_log.append({"inputs": [str(x) for x in inputs], "kwargs": dict(kwargs)})
        out: list[list[float]] = []
        for item in inputs:
            seed = hashlib.sha256(f"legacy-4b|{item}".encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
            vec = rng.standard_normal(1024).astype(np.float32)
            vec /= float(np.linalg.norm(vec))
            out.append(vec.tolist())
        return out


async def _preview_after_watcher_start(client, headers):
    """Wait only for the initial index maintenance pass. Never retry a start request."""
    deadline = asyncio.get_running_loop().time() + 5.0
    while True:
        response = await client.post(
            "/direct_reextract",
            headers=headers,
            json={"action": "preview", "spaceId": "space-1", "mode": "model"},
        )
        if response.status_code != 200:
            return response
        reasons = response.json()["metadata"].get("blockingReasons", [])
        if not reasons or not all(reason.startswith("LIVE_INDEX_BUSY:") for reason in reasons):
            return response
        if asyncio.get_running_loop().time() >= deadline:
            return response
        await asyncio.sleep(0.05)


def _seed_workspace_with_transcripts_and_protected_notes(
    ws: Path,
    *,
    space_id: str,
    topic: str = "灯塔阅读会",
    manual_secret_phrase: str = "手写私密笔记 琥珀灯塔咖啡馆",
) -> dict[str, Path]:
    """Create authorized verbatim dialog, old direct note, protected handwritten note, and legacy daily note."""
    store = RemeDirectMemoryStore(ws, space_id=space_id)
    store.ensure_dirs()
    store.save_verbatim_messages(
        "sess-joint-1",
        [
            {
                "id": "m1",
                "role": "user",
                "content": f"{topic} 定在 11月5日 晚上7点。",
                "created_at": "2026-11-01T10:00:00+08:00",
            },
            {
                "id": "m2",
                "role": "assistant",
                "content": "好的，记下了。",
                "created_at": "2026-11-01T10:00:05+08:00",
            },
            {
                "id": "m3",
                "role": "user",
                "content": f"{topic} 改到 11月19日 晚上8点，地点在 北岸书屋 。",
                "created_at": "2026-11-02T11:00:00+08:00",
            },
        ],
    )
    authorized_turns, _scan_stats = store.scan_authorized_turns()
    first_turn = authorized_turns[0]

    # Protected handwritten note (no managed_by: steno-direct-v1)
    manual_note = ws / "digest" / "manual-handwritten.md"
    manual_note.parent.mkdir(parents=True, exist_ok=True)
    manual_note.write_text(
        f"---\nname: manual-handwritten\ndescription: {manual_secret_phrase}\n---\n\n"
        f"# 手写备忘\n\n{manual_secret_phrase} 每周五供应 耶加雪菲 手冲。\n",
        encoding="utf-8",
    )

    # Protected legacy session summary under daily/YYYY-MM-DD/*.md
    legacy_daily = ws / "daily" / "2026-10-15" / "legacy-session.md"
    legacy_daily.parent.mkdir(parents=True, exist_ok=True)
    legacy_daily.write_text(
        "---\nname: legacy-session\ndescription: 历史会话笔记\n---\n\n# 旧日志\n\n旧版手写日志必须保留并入索引。\n",
        encoding="utf-8",
    )

    # Pre-existing managed direct summary with verifiable src pointer (stale version that reextract will replace)
    old_managed = ws / "digest" / "direct" / "2026-11-01" / "old-stale-direct.md"
    old_managed.parent.mkdir(parents=True, exist_ok=True)
    old_managed.write_text(
        "---\n"
        "name: old-stale-direct\n"
        "description: 旧版陈旧直写摘要\n"
        "managed_by: steno-direct-v1\n"
        "source_origin: authorized_transcript\n"
        "item: 旧事项\n"
        "op: new\n"
        "status: active\n"
        "known_at: '2026-11-01T10:00:00+08:00'\n"
        "timestamp: '2026-11-01T10:00:00+08:00'\n"
        "src:\n"
        f"  - session_id: '{first_turn.session_id}'\n"
        f"    path: '{first_turn.path}'\n"
        f"    line: {first_turn.line}\n"
        f"    msg_id: '{first_turn.msg_id}'\n"
        f"    sha256: '{first_turn.sha256}'\n"
        "---\n\n# 旧事项\n\n旧版陈旧直写摘要，重整后会被新摘要替代。\n",
        encoding="utf-8",
    )
    return {
        "manual_note": manual_note,
        "legacy_daily": legacy_daily,
        "old_managed": old_managed,
    }


def _make_five_field_handler(topic: str = "灯塔阅读会"):
    def _handler(payload, _msgs):
        turn_text = payload["turn"][2]
        history = payload["history"]
        if "11月5日" in turn_text:
            return [
                {
                    "item": topic,
                    "text": f"{topic} 定在 11月5日 晚上7点。",
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                },
            ]
        if "11月19日" in turn_text:
            target = history[0][0] if history else None
            op = "edit" if target else "new"
            return [
                {
                    "item": topic,
                    "text": f"{topic} 改到 11月19日 晚上8点，地点在 北岸书屋 。",
                    "target": [target],
                    "op": [op],
                    "src": [["u"]],
                },
            ]
        if "新写入" in turn_text or "极光露营" in turn_text:
            return [
                {
                    "item": "极光露营计划",
                    "text": turn_text,
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                },
            ]
        return [
            {
                "item": "一般记录",
                "text": turn_text,
                "target": [None],
                "op": ["new"],
                "src": [["u"]],
            },
        ]

    return _handler


def _build_legacy_4b_http_app(
    ws: Path,
    *,
    space_id: str = "space-1",
    api_token: str = "api-test-token",
    port: int = 3511,
    enable_index_watcher: bool = False,
    disable_embedding_store: bool = False,
) -> tuple[Application, Any, _FakeLegacy4BAsEmbedding]:
    """Build a real ReMe 3.4.1 Application starting on a fake legacy 4B 1024-d provider."""
    components: dict[str, Any] = {
        "as_embedding": {
            "default": {
                "backend": "openai",
                "model": "Qwen3-Embedding-4B",
                "dimensions": 1024,
                "credential": {
                    "base_url": "http://127.0.0.1:18883/v1",
                    "api_key": "legacy-4b-placeholder",
                },
            },
        },
        "embedding_store": {
            "default": {
                "backend": "local",
                "as_embedding": "default",
                "enable_cache": True,
            },
        },
        "file_store": {
            "default": {
                "backend": "local",
                "embedding_store": "" if disable_embedding_store else "default",
                "keyword_index": "default",
                "file_graph": "default",
                "tag_index": "",
            },
        },
    }
    jobs: dict[str, Any] = {
        "index_update_loop": {"enabled": bool(enable_index_watcher)},
        "digest_watch_loop": {"enabled": False},
        "resource_watch_loop": {"enabled": False},
        "proactive_refresh_cron": {"enabled": False},
        "dream_cron": {"enabled": False},
    }
    env_clean = {
        "EMBEDDING_BACKEND": "openai",
        "STENO_EMBEDDING_ENABLED": "1",
    }
    config = resolve_app_config(
        log_config=False,
        enable_logo=False,
        log_to_file=False,
        log_to_console=False,
        workspace_dir=str(ws.resolve()),
        components=components,
        service={
            "backend": "http",
            "host": "127.0.0.1",
            "port": port,
            "mcp_enabled": False,
        },
        jobs=jobs,
        _environment=env_clean,
    )
    app = Application(**config)
    app.context.metadata[META_SPACE_ID_KEY] = space_id

    # Replace pre-start placeholder with fake legacy 4B provider BEFORE app.start().
    fake_4b = _FakeLegacy4BAsEmbedding(name="default", app_context=app.context)
    app.context.components[ComponentEnum.AS_EMBEDDING.value]["default"] = fake_4b

    service = app.context.service
    service.build_service(app, api_token=api_token)
    service.add_jobs(app)
    service.finalize_service(app)
    return app, service.service, fake_4b


class TestJointReextractVectorMigration(unittest.TestCase):
    """End-to-end isolated verification of joint reextract + 0.6B vector migration + shared embedding."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="reme-joint-test-")
        self.root = Path(self._tmp.name)
        self.api_token = "isolated-joint-api-token"
        self.headers = {REME_API_TOKEN_HEADER: self.api_token}

        # Start ONE shared loopback 0.6B server backed by DeterministicStubEngine (zero GPU/weights I/O).
        self.stub_engine = DeterministicStubEngine(record_calls=True)
        srv_cfg = SharedEmbeddingServerConfig(
            token=_TEST_TOKEN,
            host="127.0.0.1",
            port=0,  # ephemeral loopback port (never 18883)
            allowed_spaces=frozenset({"default", "space-1", "space-2", "space-3", "space-4", "space-5"}),
        )
        self.shared_server = SharedEmbeddingServer(srv_cfg, engine=self.stub_engine)
        self.shared_endpoint = self.shared_server.start_in_thread(ready_timeout=10.0)

    def tearDown(self) -> None:
        try:
            self.shared_server.stop()
        finally:
            self._tmp.cleanup()

    def _shared_client_cfg(self, space_id: str = "space-1") -> SharedEmbeddingClientConfig:
        return SharedEmbeddingClientConfig(
            token=_TEST_TOKEN,
            endpoint=self.shared_endpoint,
            space_id=space_id,
            expected_weights_sha256=EXPECTED_WEIGHTS_SHA256,
            dimensions=REQUIRED_DIMENSIONS,
        )

    # ------------------------------------------------------------------
    # Test 1: Explicit toggle, 512 bypass rejection, GPU/bf16 rejection,
    #         and fail-closed prevention of markdown-only degradation.
    # ------------------------------------------------------------------
    def test_toggle_off_vs_misconfigured_fail_closed_blocks_markdown_only_rebuild(self) -> None:
        ws = self.root / "ws-config"
        _seed_workspace_with_transcripts_and_protected_notes(ws, space_id="space-1")

        # 1. Default disabled -> resolve_reextract_lifecycle_hook returns None.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_JOINT_VECTOR_MIGRATION, None)
            os.environ.pop(ENV_REEXTRACT_JOINT_06B, None)
            self.assertIsNone(resolve_reextract_lifecycle_hook(None, space_id="space-1", workspace_dir=ws))

        # 2. Explicitly disabled (both toggle names) -> None.
        with patch.dict(
            os.environ,
            {ENV_JOINT_VECTOR_MIGRATION: "0", ENV_REEXTRACT_JOINT_06B: "0"},
            clear=False,
        ):
            self.assertIsNone(resolve_reextract_lifecycle_hook(None, space_id="space-1", workspace_dir=ws))

        # 3. Malformed toggle or conflicting toggles -> FailClosedJointLifecycleHook (NEVER None!).
        with patch.dict(os.environ, {ENV_JOINT_VECTOR_MIGRATION: "maybe"}, clear=False):
            os.environ.pop(ENV_REEXTRACT_JOINT_06B, None)
            hook = resolve_reextract_lifecycle_hook(None, space_id="space-1", workspace_dir=ws)
            self.assertIsInstance(hook, FailClosedJointLifecycleHook)
            self.assertEqual(hook.error_code, ERR_JOINT_CONFIG_INVALID)

        with patch.dict(os.environ, {ENV_REEXTRACT_JOINT_06B: "maybe"}, clear=False):
            os.environ.pop(ENV_JOINT_VECTOR_MIGRATION, None)
            hook_m = resolve_reextract_lifecycle_hook(None, space_id="space-1", workspace_dir=ws)
            self.assertIsInstance(hook_m, FailClosedJointLifecycleHook)
            self.assertEqual(hook_m.error_code, ERR_JOINT_CONFIG_INVALID)

        with patch.dict(
            os.environ,
            {
                ENV_REEXTRACT_JOINT_06B: "1",
                ENV_JOINT_VECTOR_MIGRATION: "0",
                ENV_SHARED_EMBEDDING_URL: self.shared_endpoint,
                ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
            },
            clear=False,
        ):
            hook_conflict = resolve_reextract_lifecycle_hook(None, space_id="space-1", workspace_dir=ws)
            self.assertIsInstance(hook_conflict, FailClosedJointLifecycleHook)
            self.assertEqual(hook_conflict.error_code, ERR_JOINT_CONFIG_INVALID)

        # 3b. STENO_REEXTRACT_JOINT_06B=1 alone resolves a valid JointReextractVectorLifecycleHook!
        with patch.dict(
            os.environ,
            {
                ENV_REEXTRACT_JOINT_06B: "1",
                ENV_SHARED_EMBEDDING_URL: self.shared_endpoint,
                ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
            },
            clear=False,
        ):
            os.environ.pop(ENV_JOINT_VECTOR_MIGRATION, None)
            hook_ok = resolve_reextract_lifecycle_hook(None, space_id="space-1", workspace_dir=ws)
            self.assertIsInstance(hook_ok, JointReextractVectorLifecycleHook)

        # 4. Enabled with forbidden 512 bypass -> FailClosedJointLifecycleHook(FORBIDDEN_DIMENSION_BYPASS).
        bad_512_env = {
            ENV_JOINT_VECTOR_MIGRATION: "1",
            ENV_JOINT_VECTOR_DIMENSIONS: "512",
            ENV_SHARED_EMBEDDING_URL: self.shared_endpoint,
            ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
        }
        with patch.dict(os.environ, bad_512_env, clear=False):
            hook_512 = resolve_reextract_lifecycle_hook(None, space_id="space-1", workspace_dir=ws)
            self.assertIsInstance(hook_512, FailClosedJointLifecycleHook)
            self.assertEqual(hook_512.error_code, ERR_FORBIDDEN_DIMENSION_BYPASS)

        # 5. Enabled with GPU device or bf16 dtype or legacy port 18883 -> FailClosed!
        with patch.dict(
            os.environ,
            {
                ENV_JOINT_VECTOR_MIGRATION: "1",
                ENV_JOINT_VECTOR_DEVICE: "cuda",
                ENV_SHARED_EMBEDDING_URL: self.shared_endpoint,
                ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
            },
            clear=False,
        ):
            hook_gpu = resolve_reextract_lifecycle_hook(None, space_id="space-1", workspace_dir=ws)
            self.assertIsInstance(hook_gpu, FailClosedJointLifecycleHook)
            self.assertEqual(hook_gpu.error_code, ERR_GPU_FORBIDDEN)

        with patch.dict(
            os.environ,
            {
                ENV_JOINT_VECTOR_MIGRATION: "1",
                ENV_JOINT_VECTOR_DTYPE: "bfloat16",
                ENV_SHARED_EMBEDDING_URL: self.shared_endpoint,
                ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
            },
            clear=False,
        ):
            hook_bf16 = resolve_reextract_lifecycle_hook(None, space_id="space-1", workspace_dir=ws)
            self.assertIsInstance(hook_bf16, FailClosedJointLifecycleHook)
            self.assertEqual(hook_bf16.error_code, ERR_UNSUPPORTED_DTYPE)

        with patch.dict(
            os.environ,
            {
                ENV_JOINT_VECTOR_MIGRATION: "1",
                ENV_SHARED_EMBEDDING_URL: "http://127.0.0.1:18883",
                ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
            },
            clear=False,
        ):
            hook_18883 = resolve_reextract_lifecycle_hook(None, space_id="space-1", workspace_dir=ws)
            self.assertIsInstance(hook_18883, FailClosedJointLifecycleHook)
            self.assertEqual(hook_18883.error_code, ERR_JOINT_CONFIG_INVALID)

        # 6. Prove that when enabled with 512 bypass on a REAL HTTP Application,
        #    reextract preview blocks AND start refuses (NEVER performs markdown-only rebuild!).
        async def _scenario() -> None:
            app, api, _fake_4b = _build_legacy_4b_http_app(ws, space_id="space-1", api_token=self.api_token)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler()))

            with patch.dict(os.environ, bad_512_env, clear=False):
                async with api.router.lifespan_context(api):
                    transport = httpx.ASGITransport(app=api)
                    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3511") as client:
                        pv = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "space-1", "mode": "model"},
                        )
                        self.assertEqual(pv.status_code, 200)
                        pv_meta = pv.json()["metadata"]
                        self.assertFalse(pv_meta["canStart"])
                        self.assertTrue(
                            any(ERR_FORBIDDEN_DIMENSION_BYPASS in r for r in pv_meta["blockingReasons"]),
                            pv_meta["blockingReasons"],
                        )

                        # Even if caller forces start with that previewId, prepare_shadow blocks BEFORE touching files!
                        st = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "start",
                                "spaceId": "space-1",
                                "previewId": pv_meta["previewId"],
                                "wait": True,
                            },
                        )
                        self.assertEqual(st.status_code, 200)
                        st_body = st.json()
                        self.assertFalse(st_body["success"])
                        self.assertEqual(st_body["metadata"]["errorCode"], ERR_FORBIDDEN_DIMENSION_BYPASS)
                        self.assertFalse(st_body["metadata"]["completedRebuild"])
                        # Old stale managed file is still untouched (no markdown-only rebuild happened!).
                        self.assertTrue((ws / "digest" / "direct" / "2026-11-01" / "old-stale-direct.md").is_file())

        asyncio.run(_scenario())

    # ------------------------------------------------------------------
    # Test 2: Full live cutover (raw -> summaries -> merge protected +
    #         new summaries -> 0.6B index -> live ReMe switch ->
    #         post-switch queries & new writes route to 0.6B -> old 4B kept).
    # ------------------------------------------------------------------
    def test_full_joint_cutover_live_reme_queries_writes_and_4b_preserved(self) -> None:
        ws = self.root / "ws-full-cutover"
        seeded = _seed_workspace_with_transcripts_and_protected_notes(ws, space_id="space-1")
        manual_before_bytes = seeded["manual_note"].read_bytes()
        legacy_before_bytes = seeded["legacy_daily"].read_bytes()

        async def _scenario() -> None:
            app, api, fake_4b = _build_legacy_4b_http_app(ws, space_id="space-1", api_token=self.api_token)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler()))

            # Install via hosted entrypoint helper (captures uvicorn/ASGI event loop automatically).
            joint_cfg = JointMigrationConfig(
                enabled=True,
                mode="shared_embedding",
                shared_client_config=self._shared_client_cfg("space-1"),
            )
            install_joint_migration_on_app(app, api=api, config=joint_cfg, space_id="space-1")

            async with api.router.lifespan_context(api):
                # Populate initial legacy 4B index using ReMe's real InitChangesStep (simulating pre-migration live state).
                from reme.steps.index.init_changes import InitChangesStep

                await InitChangesStep(
                    app_context=app.context,
                    monitor_type="file_store",
                    monitor_name="default",
                    dispatch_steps=[{"backend": "update_index_step", "persist": True}],
                    require_success=True,
                )(file_store="default", watch_dirs=["daily_dir", "digest_dir"], watch_suffixes=["md"])

                file_store: LocalFileStore = app.context.components[ComponentEnum.FILE_STORE.value]["default"]
                emb_store = file_store.embedding_store
                assert emb_store is not None
                await emb_store.dump()

                legacy_4b_vs_id = fake_4b.vector_space_id
                legacy_4b_cache_file = ws / "metadata" / "embedding_store" / f"default_v1_{legacy_4b_vs_id}.npz"
                self.assertTrue(legacy_4b_cache_file.is_file(), "Expected pre-migration 4B .npz cache")
                legacy_4b_cache_bytes = legacy_4b_cache_file.read_bytes()
                self.assertGreater(len(fake_4b.call_log), 0)

                # Before cutover, 0.6B verifier MUST reject the legacy 4B index (even though both are 1024-d!).
                expected_ident = build_shared_verified_identity(self._shared_client_cfg("space-1"))
                with self.assertRaises(VectorMigrationError) as cm:
                    verify_vector_index(ws / "metadata", expected_ident)
                self.assertEqual(cm.exception.error_code, ERR_MANIFEST_MISSING_LEGACY_INDEX)

                # Run full joint preview -> start through real HTTP API.
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3511") as client:
                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "space-1", "mode": "model"},
                    )
                    self.assertEqual(pv.status_code, 200)
                    pv_meta = pv.json()["metadata"]
                    self.assertTrue(pv_meta["canStart"], pv_meta)
                    self.assertEqual(pv_meta["lifecycle"]["hookName"], "joint_reextract_vector_migration_06b")
                    self.assertEqual(pv_meta["lifecycle"]["target"]["dimensions"], 1024)

                    calls_4b_before_cutover = len(fake_4b.call_log)
                    self.stub_engine.call_history.clear()

                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "space-1",
                            "previewId": pv_meta["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertEqual(st.status_code, 200)
                    st_body = st.json()
                    self.assertTrue(st_body["success"], st_body)
                    st_meta = st_body["metadata"]
                    self.assertTrue(st_meta["completedRebuild"])
                    self.assertEqual(st_meta["status"], "completed")

                    lc = st_meta["lifecycle"]
                    self.assertTrue(lc["hasCommittedSwap"])
                    self.assertEqual(lc["committed"]["dimensions"], 1024)
                    self.assertTrue(lc["committed"]["liveRuntime"]["liveRuntimeSwitched"])
                    self.assertEqual(lc["committed"]["corpusCounts"]["protectedFilesIndexed"], 2)
                    self.assertEqual(lc["committed"]["corpusCounts"]["newSummaryFilesIndexed"], 2)

                    # Protected handwritten notes are byte-for-byte intact; stale old direct summary is removed.
                    self.assertEqual(seeded["manual_note"].read_bytes(), manual_before_bytes)
                    self.assertEqual(seeded["legacy_daily"].read_bytes(), legacy_before_bytes)
                    self.assertFalse(seeded["old_managed"].exists())

                    # Read-only live disk check while LocalFileStore is running (no WAL lock conflict).
                    live_ro = inspect_live_vector_index_readonly(ws)
                    self.assertTrue(live_ro["has_vector_space_manifest"])
                    self.assertEqual(
                        live_ro["manifest"]["model_identity"]["vector_space_id"],
                        expected_ident.vector_space_id,
                    )
                    indexed_paths = {node.path for node in await file_store.get_nodes()}
                    self.assertIn("digest/manual-handwritten.md", indexed_paths)
                    self.assertIn("daily/2026-10-15/legacy-session.md", indexed_paths)
                    self.assertTrue(any(p.startswith("digest/direct/") for p in indexed_paths), indexed_paths)

                    # Live ReMe components switched atomically to 0.6B SharedEmbeddingAsEmbedding!
                    live_as_emb = app.context.components[ComponentEnum.AS_EMBEDDING.value]["default"]
                    self.assertIsInstance(live_as_emb, SharedEmbeddingAsEmbedding)
                    self.assertIs(emb_store.as_embedding, live_as_emb)
                    self.assertEqual(emb_store.vector_space_id, expected_ident.vector_space_id)
                    self.assertEqual(file_store.embedding_dimensions, 1024)

                    # Old 4B .npz cache is STILL preserved byte-for-byte alongside the new 0.6B cache!
                    self.assertEqual(legacy_4b_cache_file.read_bytes(), legacy_4b_cache_bytes)
                    new_06b_cache_file = (
                        ws / "metadata" / "embedding_store" / f"default_v1_{expected_ident.vector_space_id}.npz"
                    )
                    self.assertTrue(new_06b_cache_file.is_file())

                    # Verify shadow indexing calls were document-only (NO QUERY_INSTRUCT prefix!).
                    self.assertGreater(len(self.stub_engine.call_history), 0)
                    for entry in self.stub_engine.call_history:
                        self.assertFalse(entry["is_query"])
                        for text in entry["formatted_inputs"]:
                            self.assertFalse(text.startswith(QUERY_INSTRUCT))

                    # --- Post-switch LIVE QUERY checks (both protected note & new summary!) ---
                    self.stub_engine.call_history.clear()
                    vec_hits_new = await file_store.vector_search("灯塔阅读会 北岸书屋 11月19日", limit=5, search_filter={})
                    self.assertTrue(
                        any("北岸书屋" in h.text for h in vec_hits_new),
                        [h.text for h in vec_hits_new],
                    )
                    vec_hits_manual = await file_store.vector_search("琥珀灯塔咖啡馆 耶加雪菲", limit=5, search_filter={})
                    self.assertTrue(
                        any("琥珀灯塔咖啡馆" in h.text for h in vec_hits_manual),
                        [h.text for h in vec_hits_manual],
                    )
                    # Every query call went to 0.6B with is_query=True and QUERY_INSTRUCT applied ONCE!
                    self.assertGreaterEqual(len(self.stub_engine.call_history), 2)
                    for entry in self.stub_engine.call_history:
                        self.assertTrue(entry["is_query"])
                        for text in entry["formatted_inputs"]:
                            self.assertTrue(text.startswith(QUERY_INSTRUCT))
                            self.assertEqual(text.count(QUERY_INSTRUCT), 1)

                    # Also verify real HTTP /search endpoint works cleanly after cutover.
                    sr = await client.post(
                        "/search",
                        headers=self.headers,
                        json={"query": "北岸书屋 11月19日", "limit": 5},
                    )
                    self.assertEqual(sr.status_code, 200)
                    self.assertIn("北岸书屋", sr.json()["answer"])

                    # --- Post-switch NEW WRITE checks (must route through 0.6B with is_query=False!) ---
                    self.stub_engine.call_history.clear()
                    am = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "sess-post-switch-2",
                            "messages": [
                                {
                                    "id": "p1",
                                    "role": "user",
                                    "content": "新写入：极光露营计划定在12月20日出发。",
                                    "created_at": "2026-11-05T09:00:00+08:00",
                                },
                            ],
                        },
                    )
                    self.assertEqual(am.status_code, 200)
                    self.assertTrue(am.json()["success"], am.json())
                    # Verify document embed calls happened on 0.6B (is_query=False, NO prefix!).
                    doc_calls = [e for e in self.stub_engine.call_history if not e["is_query"]]
                    self.assertGreater(len(doc_calls), 0, self.stub_engine.call_history)
                    for entry in doc_calls:
                        for text in entry["formatted_inputs"]:
                            self.assertFalse(text.startswith(QUERY_INSTRUCT))

                    # New write is immediately retrievable via live 0.6B vector_search!
                    vec_hits_post = await file_store.vector_search("极光露营计划 12月20日", limit=5, search_filter={})
                    self.assertTrue(
                        any("极光露营计划" in h.text for h in vec_hits_post),
                        [h.text for h in vec_hits_post],
                    )

                    # ZERO calls went to legacy 4B during or after cutover!
                    self.assertEqual(len(fake_4b.call_log), calls_4b_before_cutover)

        asyncio.run(_scenario())

    # ------------------------------------------------------------------
    # Test 3: Live watcher / index / query-side unsafe -> REFUSE cutover!
    #         Also verify allow_watcher_pause=True safely pauses & resumes.
    # ------------------------------------------------------------------
    def test_live_watcher_index_and_query_side_safety_gates(self) -> None:
        # Sub-case A: Live index_update_loop active & allow_watcher_pause=False -> REFUSE!
        ws_a = self.root / "ws-watcher-block"
        _seed_workspace_with_transcripts_and_protected_notes(ws_a, space_id="space-1")

        async def _case_watcher_blocked() -> None:
            app, api, _fake_4b = _build_legacy_4b_http_app(
                ws_a,
                space_id="space-1",
                api_token=self.api_token,
                enable_index_watcher=True,
            )
            await app.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler()))
            cfg = JointMigrationConfig(
                enabled=True,
                mode="shared_embedding",
                shared_client_config=self._shared_client_cfg("space-1"),
                allow_watcher_pause=False,
            )
            install_joint_migration_on_app(app, api=api, config=cfg, space_id="space-1")

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3511") as client:
                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "space-1", "mode": "model"},
                    )
                    pv_meta = pv.json()["metadata"]
                    self.assertFalse(pv_meta["canStart"])
                    self.assertTrue(
                        any(ERR_LIVE_WATCHER_UNSAFE in r for r in pv_meta["blockingReasons"]),
                        pv_meta["blockingReasons"],
                    )
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "space-1",
                            "previewId": pv_meta["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertFalse(st.json()["success"])
                    self.assertEqual(st.json()["metadata"]["errorCode"], ERR_LIVE_WATCHER_UNSAFE)
                    self.assertFalse(st.json()["metadata"]["completedRebuild"])

        asyncio.run(_case_watcher_blocked())

        # Sub-case B: Live index_update_loop active & allow_watcher_pause=True -> pause -> swap -> restart!
        ws_b = self.root / "ws-watcher-pause"
        _seed_workspace_with_transcripts_and_protected_notes(ws_b, space_id="space-1")

        async def _case_watcher_paused_and_resumed() -> None:
            app, api, _fake_4b = _build_legacy_4b_http_app(
                ws_b,
                space_id="space-1",
                api_token=self.api_token,
                enable_index_watcher=True,
            )
            await app.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler()))
            cfg = JointMigrationConfig(
                enabled=True,
                mode="shared_embedding",
                shared_client_config=self._shared_client_cfg("space-1"),
                allow_watcher_pause=True,
            )
            install_joint_migration_on_app(app, api=api, config=cfg, space_id="space-1")

            async with api.router.lifespan_context(api):
                watcher = app.context.jobs["index_update_loop"]
                self.assertTrue(watcher.is_started)
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3511") as client:
                    pv = await _preview_after_watcher_start(client, self.headers)
                    self.assertTrue(pv.json()["metadata"]["canStart"], pv.json())
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "space-1",
                            "previewId": pv.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertTrue(st.json()["success"], st.json())
                    # Watcher cleanly restarted after cutover!
                    self.assertTrue(watcher.is_started)

        asyncio.run(_case_watcher_paused_and_resumed())

        # Sub-case C: Missing embedding_store, _index_failed=True, and unsafe query_side_safety_checker -> REFUSE!
        ws_c = self.root / "ws-index-unsafe"
        _seed_workspace_with_transcripts_and_protected_notes(ws_c, space_id="space-1")

        async def _case_index_and_query_unsafe() -> None:
            # Missing embedding_store on live file_store
            app1, api1, _ = _build_legacy_4b_http_app(
                ws_c,
                space_id="space-1",
                api_token=self.api_token,
                disable_embedding_store=True,
            )
            cfg1 = JointMigrationConfig(
                enabled=True,
                mode="shared_embedding",
                shared_client_config=self._shared_client_cfg("space-1"),
            )
            install_joint_migration_on_app(app1, api=api1, config=cfg1, space_id="space-1")
            async with api1.router.lifespan_context(api1):
                rep1 = inspect_live_runtime_safety(app1.context, cfg1, space_id="space-1")
                self.assertFalse(rep1.safe)
                self.assertEqual(rep1.blocking_code, ERR_LIVE_INDEX_UNSAFE)

            # Query-side safety checker returning unsafe + _index_failed=True
            ws_d = self.root / "ws-query-unsafe"
            _seed_workspace_with_transcripts_and_protected_notes(ws_d, space_id="space-1")
            app2, api2, _ = _build_legacy_4b_http_app(ws_d, space_id="space-1", api_token=self.api_token)
            cfg2 = JointMigrationConfig(
                enabled=True,
                mode="shared_embedding",
                shared_client_config=self._shared_client_cfg("space-1"),
                query_side_safety_checker=lambda _ctx, _sp: (False, "reader still pinned to 4B"),
            )
            install_joint_migration_on_app(app2, api=api2, config=cfg2, space_id="space-1")
            async with api2.router.lifespan_context(api2):
                rep2 = inspect_live_runtime_safety(app2.context, cfg2, space_id="space-1")
                self.assertFalse(rep2.safe)
                self.assertEqual(rep2.blocking_code, ERR_LIVE_QUERY_SIDE_UNSAFE)

                # Now clear query checker and mark _index_failed=True
                cfg3 = JointMigrationConfig(
                    enabled=True,
                    mode="shared_embedding",
                    shared_client_config=self._shared_client_cfg("space-1"),
                )
                fs = app2.context.components[ComponentEnum.FILE_STORE.value]["default"]
                fs._index_failed = True  # pylint: disable=protected-access
                rep3 = inspect_live_runtime_safety(app2.context, cfg3, space_id="space-1")
                self.assertFalse(rep3.safe)
                self.assertEqual(rep3.blocking_code, ERR_LIVE_INDEX_UNSAFE)
                fs._index_failed = False  # pylint: disable=protected-access

        asyncio.run(_case_index_and_query_unsafe())

    # ------------------------------------------------------------------
    # Test 4: Paired rollback on failure (mid-swap + live runtime switch)
    #         AND explicit operator rollback + post-swap new data guard.
    # ------------------------------------------------------------------
    def test_paired_rollback_on_failure_and_explicit_rollback(self) -> None:
        # Sub-case A: Failure injected during live runtime switch -> BOTH Markdown & vector index & runtime roll back!
        ws_fail = self.root / "ws-paired-fail"
        seeded_fail = _seed_workspace_with_transcripts_and_protected_notes(ws_fail, space_id="space-1")
        old_managed_bytes = seeded_fail["old_managed"].read_bytes()

        async def _case_failure_paired_rollback() -> None:
            app, api, fake_4b = _build_legacy_4b_http_app(ws_fail, space_id="space-1", api_token=self.api_token)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler()))
            cfg = JointMigrationConfig(
                enabled=True,
                mode="shared_embedding",
                shared_client_config=self._shared_client_cfg("space-1"),
                _fail_stage="live_runtime_switch",
            )
            install_joint_migration_on_app(app, api=api, config=cfg, space_id="space-1")

            async with api.router.lifespan_context(api):
                from reme.steps.index.init_changes import InitChangesStep

                await InitChangesStep(
                    app_context=app.context,
                    monitor_type="file_store",
                    monitor_name="default",
                    dispatch_steps=[{"backend": "update_index_step", "persist": True}],
                    require_success=True,
                )(file_store="default", watch_dirs=["daily_dir", "digest_dir"], watch_suffixes=["md"])

                before_vec = inspect_live_vector_index_readonly(ws_fail)

                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3511") as client:
                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "space-1", "mode": "model"},
                    )
                    self.assertTrue(pv.json()["metadata"]["canStart"], pv.json())
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "space-1",
                            "previewId": pv.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    body = st.json()
                    self.assertFalse(body["success"])
                    self.assertFalse(body["metadata"]["completedRebuild"])

                # Markdown rolled back: old managed direct note restored!
                self.assertTrue(seeded_fail["old_managed"].is_file())
                self.assertEqual(seeded_fail["old_managed"].read_bytes(), old_managed_bytes)
                # Vector index rolled back: no 0.6B vector_space_manifest left behind!
                after_vec = inspect_live_vector_index_readonly(ws_fail)
                self.assertFalse(after_vec["has_vector_space_manifest"])
                self.assertEqual(after_vec["live_authoritative_digest"], before_vec["live_authoritative_digest"])
                # Live ReMe runtime restored to original 4B provider & readable journal!
                file_store: LocalFileStore = app.context.components[ComponentEnum.FILE_STORE.value]["default"]
                self.assertIs(file_store.embedding_store.as_embedding, fake_4b)
                self.assertTrue(file_store.transactional_index_enabled)
                hits = await file_store.vector_search("陈旧直写摘要", limit=5, search_filter={})
                self.assertGreater(len(hits), 0)

            # After lifespan close, strict disk inspection confirms legacy 4B state intact.
            closed_vec = inspect_live_vector_index(ws_fail)
            self.assertFalse(closed_vec["has_vector_space_manifest"])

        asyncio.run(_case_failure_paired_rollback())

        # Sub-case B: Clean cutover -> live query -> explicit rollback restores Markdown + 4B index + live 4B runtime!
        ws_rb = self.root / "ws-explicit-rb"
        seeded_rb = _seed_workspace_with_transcripts_and_protected_notes(ws_rb, space_id="space-1")
        old_managed_rb_bytes = seeded_rb["old_managed"].read_bytes()

        async def _case_explicit_rollback() -> None:
            app, api, fake_4b = _build_legacy_4b_http_app(ws_rb, space_id="space-1", api_token=self.api_token)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler()))
            cfg = JointMigrationConfig(
                enabled=True,
                mode="shared_embedding",
                shared_client_config=self._shared_client_cfg("space-1"),
            )
            install_joint_migration_on_app(app, api=api, config=cfg, space_id="space-1")

            async with api.router.lifespan_context(api):
                from reme.steps.index.init_changes import InitChangesStep

                await InitChangesStep(
                    app_context=app.context,
                    monitor_type="file_store",
                    monitor_name="default",
                    dispatch_steps=[{"backend": "update_index_step", "persist": True}],
                    require_success=True,
                )(file_store="default", watch_dirs=["daily_dir", "digest_dir"], watch_suffixes=["md"])

                file_store: LocalFileStore = app.context.components[ComponentEnum.FILE_STORE.value]["default"]
                before_chunks_digest = file_store._chunks_embedding_digest()  # pylint: disable=protected-access

                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3511") as client:
                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "space-1", "mode": "model"},
                    )
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "space-1",
                            "previewId": pv.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertTrue(st.json()["success"], st.json())
                    job_id = st.json()["metadata"]["jobId"]
                    self.assertIsInstance(file_store.embedding_store.as_embedding, SharedEmbeddingAsEmbedding)
                    self.assertTrue(inspect_live_vector_index_readonly(ws_rb)["has_vector_space_manifest"])

                    # Benign post-swap read-only query MUST NOT false-block explicit rollback!
                    q_hits = await file_store.vector_search("北岸书屋 11月19日", limit=5, search_filter={})
                    self.assertTrue(any("北岸书屋" in h.text for h in q_hits), [h.text for h in q_hits])

                    # Explicit rollback!
                    rb = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "rollback", "spaceId": "space-1", "jobId": job_id},
                    )
                    self.assertEqual(rb.status_code, 200)
                    rb_body = rb.json()
                    self.assertTrue(rb_body["success"], rb_body)
                    self.assertEqual(rb_body["metadata"]["status"], "rolled_back")
                    self.assertTrue(rb_body["metadata"]["lifecycleRollback"]["vectorRolledBack"])
                    self.assertTrue(rb_body["metadata"]["lifecycleRollback"]["liveRuntimeRestored"])

                # Both Markdown AND 4B index AND live 4B runtime restored identically!
                self.assertTrue(seeded_rb["old_managed"].is_file())
                self.assertEqual(seeded_rb["old_managed"].read_bytes(), old_managed_rb_bytes)
                after_rb_vec = inspect_live_vector_index_readonly(ws_rb)
                self.assertFalse(after_rb_vec["has_vector_space_manifest"])
                self.assertIs(file_store.embedding_store.as_embedding, fake_4b)
                self.assertEqual(file_store.embedding_store.vector_space_id, fake_4b.vector_space_id)
                self.assertEqual(
                    file_store._chunks_embedding_digest(),  # pylint: disable=protected-access
                    before_chunks_digest,
                )

                # Subsequent query uses restored 4B provider cleanly!
                calls_before = len(fake_4b.call_log)
                hits = await file_store.vector_search("陈旧直写摘要", limit=5, search_filter={})
                self.assertGreater(len(hits), 0)
                self.assertGreater(len(fake_4b.call_log), calls_before)

            # After close, 0.6B verifier strictly rejects rolled-back 4B index!
            expected_06b = build_shared_verified_identity(self._shared_client_cfg("space-1"))
            with self.assertRaises(VectorMigrationError) as cm:
                verify_vector_index(ws_rb / "metadata", expected_06b)
            self.assertEqual(cm.exception.error_code, ERR_MANIFEST_MISSING_LEGACY_INDEX)

        asyncio.run(_case_explicit_rollback())

    # ------------------------------------------------------------------
    # Test 5: Pre-swap source drift refusal & post-swap rollback conflict
    # ------------------------------------------------------------------
    def test_concurrent_source_drift_refuses_swap_and_post_swap_write_blocks_rollback(self) -> None:
        ws = self.root / "ws-drift"
        _seed_workspace_with_transcripts_and_protected_notes(ws, space_id="space-1")

        async def _scenario() -> None:
            app, api, fake_4b = _build_legacy_4b_http_app(ws, space_id="space-1", api_token=self.api_token)
            mutated_once = {"done": False}
            base_handler = _make_five_field_handler()

            def _drifting_handler(payload, msgs):
                if not mutated_once["done"]:
                    mutated_once["done"] = True
                    # Simulate a concurrent user edit arriving during shadow extraction!
                    (ws / "digest" / "concurrent-live-write.md").write_text(
                        "---\nname: concurrent\n---\n\n并发新写入内容\n",
                        encoding="utf-8",
                    )
                return base_handler(payload, msgs)

            await app.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_drifting_handler))
            cfg = JointMigrationConfig(
                enabled=True,
                mode="shared_embedding",
                shared_client_config=self._shared_client_cfg("space-1"),
            )
            install_joint_migration_on_app(app, api=api, config=cfg, space_id="space-1")

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3511") as client:
                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "space-1", "mode": "model"},
                    )
                    self.assertTrue(pv.json()["metadata"]["canStart"])
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "space-1",
                            "previewId": pv.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    body = st.json()
                    self.assertFalse(body["success"])
                    self.assertIn(
                        body["metadata"]["errorCode"],
                        {"CONCURRENT_WRITE_CONFLICT", "CONCURRENT_SOURCE_CHANGE"},
                    )
                    # Live workspace still on 4B & concurrent file preserved!
                    self.assertTrue((ws / "digest" / "concurrent-live-write.md").is_file())
                    self.assertFalse(inspect_live_vector_index_readonly(ws)["has_vector_space_manifest"])
                    fs: LocalFileStore = app.context.components[ComponentEnum.FILE_STORE.value]["default"]
                    self.assertIs(fs.embedding_store.as_embedding, fake_4b)

        asyncio.run(_scenario())

        # Sub-case B: Post-swap new write (Markdown + vector index) MUST block explicit rollback!
        ws_post = self.root / "ws-post-swap-block"
        _seed_workspace_with_transcripts_and_protected_notes(ws_post, space_id="space-1")

        async def _scenario_post_swap_write_blocks_rollback() -> None:
            app, api, _fake_4b = _build_legacy_4b_http_app(ws_post, space_id="space-1", api_token=self.api_token)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler()))
            cfg = JointMigrationConfig(
                enabled=True,
                mode="shared_embedding",
                shared_client_config=self._shared_client_cfg("space-1"),
            )
            install_joint_migration_on_app(app, api=api, config=cfg, space_id="space-1")

            async with api.router.lifespan_context(api):
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3511") as client:
                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "space-1", "mode": "model"},
                    )
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "space-1",
                            "previewId": pv.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertTrue(st.json()["success"], st.json())
                    job_id = st.json()["metadata"]["jobId"]

                    # Write new data AFTER cutover!
                    am = await client.post(
                        "/auto_memory",
                        headers=self.headers,
                        json={
                            "session_id": "sess-after-cutover",
                            "messages": [
                                {
                                    "id": "m-new-1",
                                    "role": "user",
                                    "content": "新写入：极光露营计划12月22日集合。",
                                    "created_at": "2026-11-06T10:00:00+08:00",
                                },
                            ],
                        },
                    )
                    self.assertTrue(am.json()["success"], am.json())

                    # Explicit rollback MUST be refused to preserve newer data!
                    rb = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "rollback", "spaceId": "space-1", "jobId": job_id},
                    )
                    rb_body = rb.json()
                    self.assertFalse(rb_body["success"], rb_body)
                    self.assertIn(
                        rb_body["metadata"]["errorCode"],
                        {"ROLLBACK_CONFLICT_NEW_DATA", ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION},
                    )
                    # Workspace remains cleanly on 0.6B with new write still searchable!
                    fs: LocalFileStore = app.context.components[ComponentEnum.FILE_STORE.value]["default"]
                    self.assertIsInstance(fs.embedding_store.as_embedding, SharedEmbeddingAsEmbedding)
                    self.assertTrue(inspect_live_vector_index_readonly(ws_post)["has_vector_space_manifest"])
                    hits = await fs.vector_search("极光露营计划 12月22日", limit=5, search_filter={})
                    self.assertTrue(any("极光露营计划" in h.text for h in hits), [h.text for h in hits])

        asyncio.run(_scenario_post_swap_write_blocks_rollback())

    # ------------------------------------------------------------------
    # Test 6: Five-space single shared 0.6B process + strict data isolation
    # ------------------------------------------------------------------
    def test_multi_space_single_shared_process_strict_data_isolation(self) -> None:
        ws1 = self.root / "ws-space-1"
        ws2 = self.root / "ws-space-2"
        ws3 = self.root / "ws-space-3"
        _seed_workspace_with_transcripts_and_protected_notes(
            ws1,
            space_id="space-1",
            topic="星辰天文社",
            manual_secret_phrase="空间一专属手写秘密-ALPHA99",
        )
        _seed_workspace_with_transcripts_and_protected_notes(
            ws2,
            space_id="space-2",
            topic="深海潜水队",
            manual_secret_phrase="空间二专属手写秘密-BETA77",
        )
        _seed_workspace_with_transcripts_and_protected_notes(
            ws3,
            space_id="space-3",
            topic="legacy-only",
            manual_secret_phrase="空间三保留4B秘密-GAMMA55",
        )

        async def _scenario() -> None:
            app1, api1, _4b1 = _build_legacy_4b_http_app(ws1, space_id="space-1", api_token=self.api_token, port=3521)
            app2, api2, _4b2 = _build_legacy_4b_http_app(ws2, space_id="space-2", api_token=self.api_token, port=3522)
            app3, api3, fake_4b3 = _build_legacy_4b_http_app(ws3, space_id="space-3", api_token=self.api_token, port=3523)

            await app1.update_component(
                ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler("星辰天文社"))
            )
            await app2.update_component(
                ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler("深海潜水队"))
            )

            # space-1 and space-2 share the EXACT SAME SharedEmbeddingServer process!
            install_joint_migration_on_app(
                app1,
                api=api1,
                config=JointMigrationConfig(enabled=True, shared_client_config=self._shared_client_cfg("space-1")),
                space_id="space-1",
            )
            install_joint_migration_on_app(
                app2,
                api=api2,
                config=JointMigrationConfig(enabled=True, shared_client_config=self._shared_client_cfg("space-2")),
                space_id="space-2",
            )
            # space-3 stays unmigrated on legacy 4B!

            async with (
                api1.router.lifespan_context(api1),
                api2.router.lifespan_context(api2),
                api3.router.lifespan_context(api3),
            ):
                t1 = httpx.ASGITransport(app=api1)
                t2 = httpx.ASGITransport(app=api2)
                async with (
                    httpx.AsyncClient(transport=t1, base_url="http://127.0.0.1:3521") as c1,
                    httpx.AsyncClient(transport=t2, base_url="http://127.0.0.1:3522") as c2,
                ):
                    pv1 = await c1.post("/direct_reextract", headers=self.headers, json={"action": "preview", "spaceId": "space-1", "mode": "model"})
                    st1 = await c1.post("/direct_reextract", headers=self.headers, json={"action": "start", "spaceId": "space-1", "previewId": pv1.json()["metadata"]["previewId"], "wait": True})
                    self.assertTrue(st1.json()["success"], st1.json())
                    job1_id = st1.json()["metadata"]["jobId"]

                    pv2 = await c2.post("/direct_reextract", headers=self.headers, json={"action": "preview", "spaceId": "space-2", "mode": "model"})
                    st2 = await c2.post("/direct_reextract", headers=self.headers, json={"action": "start", "spaceId": "space-2", "previewId": pv2.json()["metadata"]["previewId"], "wait": True})
                    self.assertTrue(st2.json()["success"], st2.json())

                    fs1: LocalFileStore = app1.context.components[ComponentEnum.FILE_STORE.value]["default"]
                    fs2: LocalFileStore = app2.context.components[ComponentEnum.FILE_STORE.value]["default"]
                    fs3: LocalFileStore = app3.context.components[ComponentEnum.FILE_STORE.value]["default"]

                    # Cross-space strict isolation: space-1 sees ONLY ALPHA99/星辰天文社, never BETA77/深海潜水队!
                    h1 = await fs1.vector_search("ALPHA99 星辰天文社", limit=10, search_filter={})
                    h2 = await fs2.vector_search("BETA77 深海潜水队", limit=10, search_filter={})
                    self.assertTrue(any("ALPHA99" in c.text for c in h1))
                    self.assertFalse(any("BETA77" in c.text or "深海潜水队" in c.text for c in h1))
                    self.assertTrue(any("BETA77" in c.text for c in h2))
                    self.assertFalse(any("ALPHA99" in c.text or "星辰天文社" in c.text for c in h2))

                    # space-3 remains untouched on legacy 4B!
                    self.assertIs(fs3.embedding_store.as_embedding, fake_4b3)
                    self.assertFalse(inspect_live_vector_index_readonly(ws3)["has_vector_space_manifest"])

                    # Shared server recorded separate per-space stats for BOTH space-1 and space-2!
                    emb_probe = SharedEmbeddingShadowEmbedder(self._shared_client_cfg("space-1"))
                    try:
                        health = emb_probe.verify_server_sync()
                    finally:
                        emb_probe.close_sync()
                    space_stats = health["space_stats"]
                    self.assertIn("space-1", space_stats)
                    self.assertIn("space-2", space_stats)
                    self.assertGreater(space_stats["space-1"]["document_requests"], 0)
                    self.assertGreater(space_stats["space-2"]["document_requests"], 0)
                    self.assertGreater(space_stats["space-1"]["query_requests"], 0)
                    self.assertGreater(space_stats["space-2"]["query_requests"], 0)

                    # Rolling back space-1 leaves space-2 on 0.6B and space-3 on 4B!
                    rb1 = await c1.post("/direct_reextract", headers=self.headers, json={"action": "rollback", "spaceId": "space-1", "jobId": job1_id})
                    self.assertTrue(rb1.json()["success"], rb1.json())
                    self.assertFalse(inspect_live_vector_index_readonly(ws1)["has_vector_space_manifest"])
                    self.assertTrue(inspect_live_vector_index_readonly(ws2)["has_vector_space_manifest"])
                    self.assertIsInstance(fs2.embedding_store.as_embedding, SharedEmbeddingAsEmbedding)
                    self.assertIs(fs3.embedding_store.as_embedding, fake_4b3)

        asyncio.run(_scenario())

    # ------------------------------------------------------------------
    # Test 7: Standalone VectorIndexQuerier compatibility & server-down fail-closed
    # ------------------------------------------------------------------
    def test_env_auto_binding_and_shared_server_down_fail_closed(self) -> None:
        ws = self.root / "ws-env-auto"
        _seed_workspace_with_transcripts_and_protected_notes(ws, space_id="space-1")

        # Stop a dedicated temporary server to prove unreachable 0.6B fails closed (never falls back to 4B!).
        down_engine = DeterministicStubEngine()
        down_srv = SharedEmbeddingServer(
            SharedEmbeddingServerConfig(token=_TEST_TOKEN, host="127.0.0.1", port=0),
            engine=down_engine,
        )
        dead_endpoint = down_srv.start_in_thread(ready_timeout=10.0)
        down_srv.stop()

        async def _scenario() -> None:
            app, api, fake_4b = _build_legacy_4b_http_app(ws, space_id="space-1", api_token=self.api_token)
            await app.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler()))

            # Env auto-binding WITHOUT calling configure_joint_migration for config (only attach loop on lifespan)!
            env_vars = {
                ENV_JOINT_VECTOR_MIGRATION: "1",
                ENV_SHARED_EMBEDDING_URL: dead_endpoint,
                ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
            }
            with patch.dict(os.environ, env_vars, clear=False):
                async with api.router.lifespan_context(api):
                    attach_joint_runtime_loop(app, loop=asyncio.get_running_loop(), app=app)
                    transport = httpx.ASGITransport(app=api)
                    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3511") as client:
                        pv = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "space-1", "mode": "model"},
                        )
                        pv_meta = pv.json()["metadata"]
                        self.assertFalse(pv_meta["canStart"])
                        self.assertTrue(
                            any(ERR_SHARED_EMBEDDING_UNAVAILABLE in r for r in pv_meta["blockingReasons"]),
                            pv_meta["blockingReasons"],
                        )

            # Now point env to LIVE shared server -> auto-bound via resolve_reextract_lifecycle_hook!
            live_env = {
                ENV_JOINT_VECTOR_MIGRATION: "1",
                ENV_SHARED_EMBEDDING_URL: self.shared_endpoint,
                ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
            }
            app2, api2, _ = _build_legacy_4b_http_app(ws, space_id="space-1", api_token=self.api_token, port=3531)
            await app2.update_component(ComponentEnum.AS_LLM, "default", model=_FakeChatModel(_make_five_field_handler()))
            with patch.dict(os.environ, live_env, clear=False):
                async with api2.router.lifespan_context(api2):
                    attach_joint_runtime_loop(app2, loop=asyncio.get_running_loop(), app=app2)
                    transport = httpx.ASGITransport(app=api2)
                    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3531") as client:
                        pv2 = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={"action": "preview", "spaceId": "space-1", "mode": "model"},
                        )
                        self.assertTrue(pv2.json()["metadata"]["canStart"], pv2.json())
                        st2 = await client.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "start",
                                "spaceId": "space-1",
                                "previewId": pv2.json()["metadata"]["previewId"],
                                "wait": True,
                            },
                        )
                        self.assertTrue(st2.json()["success"], st2.json())

            # Verify standalone vector_migration.VectorIndexQuerier can also query the swapped 0.6B index directly!
            shadow_emb = SharedEmbeddingShadowEmbedder(self._shared_client_cfg("space-1"))
            try:
                querier = VectorIndexQuerier(ws / "metadata", shadow_emb)
                qres = querier.query("琥珀灯塔咖啡馆 耶加雪菲", limit=5)
                self.assertTrue(qres.ok)
                self.assertEqual(qres.dimensions, 1024)
                self.assertTrue(any("琥珀灯塔咖啡馆" in h.text for h in qres.hits), qres.hits)
            finally:
                shadow_emb.close_sync()

        asyncio.run(_scenario())

    # ------------------------------------------------------------------
    # Test 8: Real managed_backend.py integration (STENO_REEXTRACT_JOINT_06B
    #         + install_joint_reextract_hook + live watcher pause/resume +
    #         restart persistence across both legacy-4B env and torchless local_hf env
    #         + fail-closed restart when shared 0.6B server is down).
    # ------------------------------------------------------------------
    def test_managed_backend_steno_reextract_joint_06b_cutover_and_restart_persistence(self) -> None:
        managed_path = (
            Path(__file__).resolve().parents[1]
            / "integrations"
            / "dsh"
            / "plugins"
            / "dsh-steno-plugin"
            / "package"
            / "lib"
            / "managed_backend.py"
        )
        self.assertTrue(managed_path.is_file(), f"managed_backend.py not found at {managed_path}")
        spec = importlib.util.spec_from_file_location("steno_managed_backend_test_mod", managed_path)
        assert spec is not None and spec.loader is not None
        managed_backend = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(managed_backend)

        ws = self.root / "ws-managed-restart"
        _seed_workspace_with_transcripts_and_protected_notes(
            ws,
            space_id="space-1",
            topic="云端观星会",
            manual_secret_phrase="托管手写笔记 松林天文台",
        )
        settings = {
            "workspace": str(ws.resolve()),
            "port": 3541,
            "spaceId": "space-1",
            "hostModel": False,
            "llmConfigured": True,
            "autoDreamEnabled": False,
            "dreamCron": "0 4 * * *",
        }

        managed_env_4b = {
            ENV_REEXTRACT_JOINT_06B: "1",
            ENV_SHARED_EMBEDDING_URL: self.shared_endpoint,
            ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
            "EMBEDDING_BACKEND": "openai",
            "EMBEDDING_MODEL_NAME": "Qwen3-Embedding-4B",
            "EMBEDDING_BASE_URL": "http://127.0.0.1:18883/v1",
            "EMBEDDING_API_KEY": "legacy-4b-placeholder",
            "LLM_BACKEND": "openai",
            "LLM_BASE_URL": "http://127.0.0.1:19999/v1",
            "LLM_API_KEY": "local",
            "LLM_MODEL_NAME": "fake-local-five-field",
        }

        async def _scenario() -> None:
            # --- Session 1: Start managed_backend on legacy 4B with STENO_REEXTRACT_JOINT_06B=1 ---
            with patch.dict(os.environ, managed_env_4b, clear=False):
                os.environ.pop(ENV_JOINT_VECTOR_MIGRATION, None)
                os.environ.pop(ENV_JOINT_VECTOR_ALLOW_WATCHER_PAUSE, None)

                app1, service1, _ = managed_backend.build_managed_app(settings, api_token=self.api_token)
                # managed_backend.attach_joint_reextract_hook auto-installed our real hook!
                installed_hook = app1.context.metadata.get(META_REEXTRACT_LIFECYCLE_HOOK_KEY)
                self.assertIsInstance(installed_hook, JointReextractVectorLifecycleHook)
                self.assertTrue(installed_hook.config.allow_watcher_pause)

                # Replace pre-start 4B openai component with in-process fake 4B so Session 1 never touches 18883.
                fake_4b = _FakeLegacy4BAsEmbedding(name="default", app_context=app1.context)
                app1.context.components[ComponentEnum.AS_EMBEDDING.value]["default"] = fake_4b
                await app1.update_component(
                    ComponentEnum.AS_LLM,
                    "default",
                    model=_FakeChatModel(_make_five_field_handler("云端观星会")),
                )

                api1 = service1.service
                async with api1.router.lifespan_context(api1):
                    # Managed mode runs index_update_loop by default!
                    watcher1 = app1.context.jobs["index_update_loop"]
                    self.assertTrue(watcher1.is_started)

                    transport1 = httpx.ASGITransport(app=api1)
                    async with httpx.AsyncClient(transport=transport1, base_url="http://127.0.0.1:3541") as c1:
                        pv = await _preview_after_watcher_start(c1, self.headers)
                        self.assertEqual(pv.status_code, 200)
                        pv_meta = pv.json()["metadata"]
                        self.assertTrue(pv_meta["canStart"], pv_meta)

                        calls_4b_before = len(fake_4b.call_log)
                        self.stub_engine.call_history.clear()

                        st = await c1.post(
                            "/direct_reextract",
                            headers=self.headers,
                            json={
                                "action": "start",
                                "spaceId": "space-1",
                                "previewId": pv_meta["previewId"],
                                "wait": True,
                            },
                        )
                        self.assertEqual(st.status_code, 200)
                        st_body = st.json()
                        self.assertTrue(st_body["success"], st_body)
                        self.assertTrue(st_body["metadata"]["completedRebuild"])
                        self.assertTrue(watcher1.is_started)

                        # Post-cutover live write before restart!
                        am1 = await c1.post(
                            "/auto_memory",
                            headers=self.headers,
                            json={
                                "session_id": "sess-managed-post-1",
                                "messages": [
                                    {
                                        "id": "mg-1",
                                        "role": "user",
                                        "content": "新写入： 极光露营计划 改在 松林天文台 集合。",
                                        "created_at": "2026-11-07T09:00:00+08:00",
                                    },
                                ],
                            },
                        )
                        self.assertTrue(am1.json()["success"], am1.json())
                        self.assertEqual(len(fake_4b.call_log), calls_4b_before)

            # --- Session 2: RESTART managed_backend with legacy 4B env STILL present! ---
            # Persisted 0.6B migration MUST be detected and bound BEFORE app.start() -> ZERO 18883/4B calls!
            with patch.dict(os.environ, managed_env_4b, clear=False):
                os.environ.pop(ENV_JOINT_VECTOR_MIGRATION, None)
                self.stub_engine.call_history.clear()

                app2, service2, _ = managed_backend.build_managed_app(settings, api_token=self.api_token)
                self.assertIsInstance(
                    app2.context.components[ComponentEnum.AS_EMBEDDING.value]["default"],
                    SharedEmbeddingAsEmbedding,
                )
                await app2.update_component(
                    ComponentEnum.AS_LLM,
                    "default",
                    model=_FakeChatModel(_make_five_field_handler("云端观星会")),
                )

                api2 = service2.service
                async with api2.router.lifespan_context(api2):
                    fs2: LocalFileStore = app2.context.components[ComponentEnum.FILE_STORE.value]["default"]
                    self.assertIsInstance(fs2.embedding_store.as_embedding, SharedEmbeddingAsEmbedding)
                    self.assertEqual(fs2.embedding_dimensions, 1024)

                    # Post-restart queries route 100% to 0.6B (is_query=True, QUERY_INSTRUCT once)!
                    self.stub_engine.call_history.clear()
                    hits_migrated = await fs2.vector_search("云端观星会 北岸书屋", limit=5, search_filter={})
                    self.assertTrue(any("北岸书屋" in h.text for h in hits_migrated), [h.text for h in hits_migrated])
                    hits_manual = await fs2.vector_search("松林天文台 耶加雪菲", limit=5, search_filter={})
                    self.assertTrue(any("松林天文台" in h.text for h in hits_manual), [h.text for h in hits_manual])
                    hits_post = await fs2.vector_search("极光露营计划 松林天文台", limit=5, search_filter={})
                    self.assertTrue(any("极光露营计划" in h.text for h in hits_post), [h.text for h in hits_post])

                    self.assertGreaterEqual(len(self.stub_engine.call_history), 3)
                    for entry in self.stub_engine.call_history:
                        self.assertTrue(entry["is_query"])
                        for text in entry["formatted_inputs"]:
                            self.assertTrue(text.startswith(QUERY_INSTRUCT))
                            self.assertEqual(text.count(QUERY_INSTRUCT), 1)

                    # Post-restart write routes 100% to 0.6B (is_query=False, NO prefix)!
                    transport2 = httpx.ASGITransport(app=api2)
                    async with httpx.AsyncClient(transport=transport2, base_url="http://127.0.0.1:3541") as c2:
                        self.stub_engine.call_history.clear()
                        am2 = await c2.post(
                            "/auto_memory",
                            headers=self.headers,
                            json={
                                "session_id": "sess-managed-post-2",
                                "messages": [
                                    {
                                        "id": "mg-2",
                                        "role": "user",
                                        "content": "重启后新写入： 冬季温泉之旅 定在 1月8日 。",
                                        "created_at": "2026-11-08T10:00:00+08:00",
                                    },
                                ],
                            },
                        )
                        self.assertTrue(am2.json()["success"], am2.json())
                        doc_calls = [e for e in self.stub_engine.call_history if not e["is_query"]]
                        self.assertGreater(len(doc_calls), 0)
                        for entry in doc_calls:
                            for text in entry["formatted_inputs"]:
                                self.assertFalse(text.startswith(QUERY_INSTRUCT))

                        sr2 = await c2.post(
                            "/search",
                            headers=self.headers,
                            json={"query": "冬季温泉之旅 1月8日", "limit": 5},
                        )
                        self.assertEqual(sr2.status_code, 200)
                        self.assertIn("冬季温泉之旅", sr2.json()["answer"])

            # --- Session 3: RESTART managed_backend with default EMBEDDING_BACKEND=local_hf (no torch in 3.4.1 venv!) ---
            # Persisted 0.6B binding MUST restore LocalEmbeddingStore + SharedEmbeddingAsEmbedding before start()!
            managed_env_local_hf = {
                ENV_REEXTRACT_JOINT_06B: "1",
                ENV_SHARED_EMBEDDING_URL: self.shared_endpoint,
                ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
                "EMBEDDING_BACKEND": "local_hf",
                "LLM_BACKEND": "openai",
                "LLM_BASE_URL": "http://127.0.0.1:19999/v1",
                "LLM_API_KEY": "local",
                "LLM_MODEL_NAME": "fake-local-five-field",
            }
            with patch.dict(os.environ, managed_env_local_hf, clear=False):
                os.environ.pop(ENV_JOINT_VECTOR_MIGRATION, None)
                app3, service3, _ = managed_backend.build_managed_app(settings, api_token=self.api_token)
                api3 = service3.service
                async with api3.router.lifespan_context(api3):
                    fs3: LocalFileStore = app3.context.components[ComponentEnum.FILE_STORE.value]["default"]
                    self.assertIsNotNone(fs3.embedding_store)
                    self.assertIsInstance(fs3.embedding_store.as_embedding, SharedEmbeddingAsEmbedding)
                    self.assertEqual(fs3.embedding_dimensions, 1024)
                    hits3 = await fs3.vector_search("冬季温泉之旅 1月8日", limit=5, search_filter={})
                    self.assertTrue(any("冬季温泉之旅" in h.text for h in hits3), [h.text for h in hits3])

            # --- Session 4: RESTART fail-closed when shared 0.6B server is unreachable (NEVER falls back to 4B!) ---
            down_srv = SharedEmbeddingServer(
                SharedEmbeddingServerConfig(token=_TEST_TOKEN, host="127.0.0.1", port=0),
                engine=DeterministicStubEngine(),
            )
            dead_ep = down_srv.start_in_thread(ready_timeout=10.0)
            down_srv.stop()

            down_env = dict(managed_env_4b)
            down_env[ENV_SHARED_EMBEDDING_URL] = dead_ep
            with patch.dict(os.environ, down_env, clear=False):
                os.environ.pop(ENV_JOINT_VECTOR_MIGRATION, None)
                app4, service4, _ = managed_backend.build_managed_app(settings, api_token=self.api_token)
                self.assertIsInstance(
                    app4.context.components[ComponentEnum.AS_EMBEDDING.value]["default"],
                    SharedEmbeddingAsEmbedding,
                )
                api4 = service4.service
                with self.assertRaises(Exception):
                    async with api4.router.lifespan_context(api4):
                        pass

        asyncio.run(_scenario())


if __name__ == "__main__":
    unittest.main()
