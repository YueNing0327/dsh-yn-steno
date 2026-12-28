"""Isolated tests for cjk_bigram / store-following tokenizer strategy in shadow & joint migration.

Covers ENTRY.md item 5 without touching production workspaces, live installs, or GPU:
- Real external-service style ``cjk_bigram`` tokenizer: shadow build, live cutover with zero
  ``journal_generation`` drift, fresh-process reopen, BM25 + 0.6B vector + hybrid search,
  and explicit paired rollback verified strictly against ``postSwapAuthoritativeDigest``.
- Real post-swap mutation (genuine ``journal_generation`` bump) MUST still reject rollback
  with ``ROLLBACK_CONFLICT_POST_SWAP_MUTATION`` (proving no ``journal_generation`` bypass).
- Store/disk policy following for ``cjk_bigram``, ``filter_stopwords=False``, disabled
  ``keyword_index``, offline existing ``cjk_bigram`` journals, and default ``RegexTokenizer``.
- Fail-closed rejection on conflicting explicit tokenizer vs live store or unrecognized
  offline custom-stopwords journals.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

import httpx
import numpy as np

from reme.components.as_embedding.base_as_embedding import BaseAsEmbedding
from reme.components.file_store.local_file_store import LocalFileStore
from reme.components.tokenizer import CjkBigramTokenizer, RegexTokenizer
from reme.config import resolve_app_config
from reme.constants import REME_API_TOKEN_HEADER
from reme.core.application import Application
from reme.direct import (
    META_SPACE_ID_KEY,
    RemeDirectMemoryStore,
)
from reme.direct.joint import (
    ENV_JOINT_VECTOR_MIGRATION,
    ENV_JOINT_VECTOR_TOKENIZER,
    ERR_JOINT_CONFIG_INVALID,
    ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION,
    JointMigrationConfig,
    JointReextractVectorLifecycleHook,
    SharedEmbeddingShadowEmbedder,
    install_joint_reextract_hook,
)
from reme.direct.lifecycle import ReextractLifecycleContext
from reme.direct.shared_embedding import (
    ENV_SHARED_EMBEDDING_TOKEN,
    ENV_SHARED_EMBEDDING_URL,
    QUERY_INSTRUCT,
    DeterministicStubEngine,
    SharedEmbeddingAsEmbedding,
    SharedEmbeddingClientConfig,
    SharedEmbeddingServer,
    SharedEmbeddingServerConfig,
)
from reme.direct.vector_migration import (
    ERR_SHADOW_BUILD_FAILED,
    VectorIndexQuerier,
    VectorMigrationError,
    build_shadow_vector_index,
    build_shadow_vector_index_async,
    verify_vector_index,
)
from reme.direct.vector_migration.shadow_index import (
    ShadowTokenizerStrategy,
    compute_expected_keyword_config,
    load_journal_snapshot,
    resolve_tokenizer_strategy_from_metadata,
)
from reme.enumeration import ComponentEnum

_TEST_TOKEN = "steno-cjk-joint-test-token-0123456789abcdef0123456789"


class _FakeChatModel:
    """Deterministic zero-network local five-field chat model."""

    model_name = "fake-local-five-field"
    is_remote = False
    is_host_model = False

    def __init__(self, topic: str = "灯塔阅读会") -> None:
        self.topic = topic

    async def __call__(self, messages: list[dict[str, str]]) -> dict[str, str]:
        payload = json.loads(messages[1]["content"])
        turn_text = payload["turn"][2]
        history = payload["history"]
        if "11月5日" in turn_text:
            items = [
                {
                    "item": self.topic,
                    "text": f"{self.topic} 定在 11月5日 晚上7点。",
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                },
            ]
        elif "11月19日" in turn_text:
            target = history[0][0] if history else None
            items = [
                {
                    "item": self.topic,
                    "text": f"{self.topic} 改到 11月19日 晚上8点，地点在北岸书屋。",
                    "target": [target],
                    "op": ["edit" if target else "new"],
                    "src": [["u"]],
                },
            ]
        else:
            items = [
                {
                    "item": "新写入事项",
                    "text": turn_text,
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                },
            ]
        return {"content": json.dumps(items, ensure_ascii=False)}


class _FakeLegacy4BAsEmbedding(BaseAsEmbedding):
    """In-process legacy 4B 1024-d provider (never contacts real port 18883)."""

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


def _seed_workspace(
    ws: Path,
    *,
    space_id: str,
    topic: str = "灯塔阅读会",
    manual_phrase: str = "琥珀灯塔咖啡馆 耶加雪菲手冲",
) -> dict[str, Path]:
    store = RemeDirectMemoryStore(ws, space_id=space_id)
    store.ensure_dirs()
    store.save_verbatim_messages(
        "sess-cjk-1",
        [
            {
                "id": "m1",
                "role": "user",
                "content": f"{topic}定在11月5日晚上7点。",
                "created_at": "2026-11-01T10:00:00+08:00",
            },
            {
                "id": "m2",
                "role": "assistant",
                "content": "好的，已经记录。",
                "created_at": "2026-11-01T10:00:05+08:00",
            },
            {
                "id": "m3",
                "role": "user",
                "content": f"{topic}改到11月19日晚上8点，地点在北岸书屋。",
                "created_at": "2026-11-02T11:00:00+08:00",
            },
        ],
    )
    authorized_turns, _ = store.scan_authorized_turns()
    first_turn = authorized_turns[0]

    manual_note = ws / "digest" / "manual-handwritten.md"
    manual_note.parent.mkdir(parents=True, exist_ok=True)
    manual_note.write_text(
        f"---\nname: manual-handwritten\ndescription: {manual_phrase}\n---\n\n"
        f"# 手写备忘\n\n{manual_phrase} 每周五 营业。\n",
        encoding="utf-8",
    )

    old_managed = ws / "digest" / "direct" / "2026-11-01" / "old-stale-direct.md"
    old_managed.parent.mkdir(parents=True, exist_ok=True)
    old_managed.write_text(
        "---\n"
        "name: old-stale-direct\n"
        "description: 旧版陈旧摘要\n"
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
        "---\n\n# 旧事项\n\n旧版陈旧直写摘要，重整后会被替代。\n",
        encoding="utf-8",
    )
    return {"manual_note": manual_note, "old_managed": old_managed}


def _build_external_style_app(
    ws: Path,
    *,
    space_id: str,
    api_token: str,
    port: int,
    tokenizer_cfg: dict[str, Any] | None = None,
    disable_keyword_index: bool = False,
    enable_index_watcher: bool = True,
    topic: str = "灯塔阅读会",
) -> tuple[Application, Any, _FakeLegacy4BAsEmbedding]:
    """Build a ReMe 3.4.1 Application matching external five-space service.py config."""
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
                "cache_version": "v1",
                "enable_cache": True,
            },
        },
        "as_llm": {
            "default": {
                "backend": "openai",
                "model": "fake-local-five-field",
                "credential": {
                    "base_url": "http://127.0.0.1:19999/v1",
                    "api_key": "local",
                },
            },
        },
    }
    if tokenizer_cfg is not None:
        components["tokenizer"] = {"default": dict(tokenizer_cfg)}
    if disable_keyword_index:
        components["file_store"] = {
            "default": {
                "backend": "local",
                "embedding_store": "default",
                "keyword_index": "",
                "file_graph": "default",
                "tag_index": "",
            },
        }

    cfg = resolve_app_config(
        log_config=False,
        enable_logo=False,
        log_to_file=False,
        log_to_console=False,
        workspace_dir=str(ws.resolve()),
        service={
            "backend": "http",
            "host": "127.0.0.1",
            "port": port,
            "mcp_enabled": False,
        },
        jobs={
            "index_update_loop": {"enabled": enable_index_watcher},
            "resource_watch_loop": {"enabled": False},
            "digest_watch_loop": {"enabled": False},
            "dream_cron": {"enabled": False},
            "optimize_index_cron": {"enabled": False},
            "proactive_refresh_cron": {"enabled": False},
        },
        components=components,
        _environment={
            "EMBEDDING_BACKEND": "openai",
            "STENO_EMBEDDING_ENABLED": "1",
        },
    )
    app = Application(**cfg)
    app.context.metadata[META_SPACE_ID_KEY] = space_id
    fake_4b = _FakeLegacy4BAsEmbedding(name="default", app_context=app.context)
    app.context.components[ComponentEnum.AS_EMBEDDING.value]["default"] = fake_4b
    app.context.components[ComponentEnum.AS_LLM.value]["default"].model = _FakeChatModel(topic)
    service = app.context.service
    return app, service, fake_4b


def _finalize_http_api(app: Application, service: Any, *, api_token: str) -> Any:
    service.build_service(app, api_token=api_token)
    service.add_jobs(app)
    service.finalize_service(app)
    return service.service


async def _ensure_initial_files_indexed(app: Application, ws: Path) -> None:
    """Index existing watched markdown files into live LocalFileStore when watcher is disabled."""
    from reme.components.file_chunker import MarkdownFileChunker
    from reme.direct.vector_migration.shadow_index import (
        DEFAULT_341_FRONTMATTER_KEYS,
        collect_workspace_markdown_manifest,
    )
    from reme.utils.files.file_version import stat_version

    fs: LocalFileStore = app.context.components[ComponentEnum.FILE_STORE.value]["default"]
    if fs.file_chunks:
        return
    files, _, _ = collect_workspace_markdown_manifest(ws)
    chunker = MarkdownFileChunker(
        name="markdown",
        app_context=app.context,
        embed_toc=True,
        max_ast_sections=100,
        include_frontmatter_in_metadata=True,
        include_frontmatter_keys_in_metadata=list(DEFAULT_341_FRONTMATTER_KEYS),
    )
    items = []
    for _rel, abs_path in files:
        st = abs_path.stat()
        node, chunks = await chunker.chunk(abs_path)
        node.source_version = stat_version(st)
        items.append((node, chunks))
    if items:
        await fs.upsert(items)
        if fs.embedding_store is not None:
            await fs.embedding_store.dump()


class TestCjkBigramJointVectorMigration(unittest.TestCase):
    """Isolated end-to-end verification of cjk_bigram + store-following tokenizer strategy."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="steno-cjk-joint-")
        self.root = Path(self._tmp.name)
        self.stub_engine = DeterministicStubEngine(record_calls=True)
        self.shared_server = SharedEmbeddingServer(
            SharedEmbeddingServerConfig(
                token=_TEST_TOKEN,
                host="127.0.0.1",
                port=0,
                allowed_spaces=("dragon", "fish", "claude", "gemini", "interlink", "default"),
            ),
            engine=self.stub_engine,
        )
        self.shared_endpoint = self.shared_server.start_in_thread(ready_timeout=10.0)
        self.api_token = "api-cjk-joint-token"
        self.headers = {REME_API_TOKEN_HEADER: self.api_token}

    def tearDown(self) -> None:
        self.shared_server.stop()
        self._tmp.cleanup()

    def _client_cfg(self, space_id: str = "dragon") -> SharedEmbeddingClientConfig:
        return SharedEmbeddingClientConfig(
            endpoint=self.shared_endpoint,
            token=_TEST_TOKEN,
            space_id=space_id,
        )

    def _joint_cfg(
        self,
        *,
        space_id: str = "dragon",
        allow_watcher_pause: bool = True,
        require_live_runtime: bool | None = None,
        tokenizer_backend: str | None = None,
        tokenizer_filter_stopwords: bool | None = None,
        tokenizer_stopwords_path: str | None = None,
    ) -> JointMigrationConfig:
        return JointMigrationConfig(
            enabled=True,
            mode="shared_embedding",
            shared_client_config=self._client_cfg(space_id),
            allow_watcher_pause=allow_watcher_pause,
            require_live_runtime=require_live_runtime,
            tokenizer_backend=tokenizer_backend,
            tokenizer_filter_stopwords=tokenizer_filter_stopwords,
            tokenizer_stopwords_path=tokenizer_stopwords_path,
        )

    # ------------------------------------------------------------------
    # Test 1: Real external-style cjk_bigram full lifecycle:
    #         shadow build -> cutover (zero generation drift) ->
    #         fresh reopen -> BM25/0.6B/HTTP search -> explicit rollback
    # ------------------------------------------------------------------
    def test_cjk_bigram_shadow_cutover_reopen_search_and_rollback(self) -> None:
        ws = self.root / "ws-cjk-full"
        seeded = _seed_workspace(ws, space_id="dragon")
        expected_cjk_kw = compute_expected_keyword_config(ShadowTokenizerStrategy(backend="cjk_bigram"))
        expected_regex_kw = compute_expected_keyword_config(ShadowTokenizerStrategy(backend="regex"))
        self.assertNotEqual(expected_cjk_kw, expected_regex_kw)

        async def _scenario() -> None:
            # === Session 1: Legacy 4B + cjk_bigram + index_update_loop ===
            app1, service1, fake_4b_1 = _build_external_style_app(
                ws,
                space_id="dragon",
                api_token=self.api_token,
                port=3611,
                tokenizer_cfg={"backend": "cjk_bigram"},
                enable_index_watcher=True,
            )
            install_joint_reextract_hook(
                app1,
                space_id="dragon",
                config=self._joint_cfg(space_id="dragon", allow_watcher_pause=True),
            )
            api1 = _finalize_http_api(app1, service1, api_token=self.api_token)
            async with api1.router.lifespan_context(api1):
                fs1: LocalFileStore = app1.context.components[ComponentEnum.FILE_STORE.value]["default"]
                self.assertIsInstance(fs1.keyword_index.tokenizer, CjkBigramTokenizer)
                self.assertEqual(fs1._journal_keyword_config, expected_cjk_kw)
                for _ in range(30):
                    if fs1.file_chunks:
                        break
                    await asyncio.sleep(0.05)
                self.assertGreater(len(fs1.file_chunks), 0)

                transport1 = httpx.ASGITransport(app=api1)
                async with httpx.AsyncClient(transport=transport1, base_url="http://127.0.0.1:3611") as c1:
                    pv = await c1.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "dragon", "mode": "model"},
                    )
                    self.assertEqual(pv.status_code, 200)
                    pv_meta = pv.json()["metadata"]
                    self.assertTrue(pv_meta["canStart"], pv_meta)
                    self.assertEqual(pv_meta["lifecycle"]["target"]["tokenizerBackend"], "cjk_bigram")
                    self.assertEqual(pv_meta["lifecycle"]["target"]["keywordConfig"], expected_cjk_kw)

                    calls_4b_before = len(fake_4b_1.call_log)
                    self.stub_engine.call_history.clear()

                    st = await c1.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "dragon",
                            "previewId": pv_meta["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertEqual(st.status_code, 200)
                    st_body = st.json()
                    self.assertTrue(st_body["success"], st_body)
                    st_meta = st_body["metadata"]
                    self.assertTrue(st_meta["completedRebuild"])
                    backup_id = st_meta["backupId"]
                    lc_commit = st_meta["lifecycle"]["committed"]
                    swapped_gen = int(lc_commit["journalGeneration"])

                    # Critical anti-bypass assertions:
                    # 1) Live _restore_journal did NOT rebuild BM25 or increment journal_generation!
                    self.assertEqual(int(fs1._journal_generation), swapped_gen)
                    self.assertEqual(lc_commit["liveRuntime"]["liveJournalGeneration"], swapped_gen)
                    self.assertEqual(lc_commit["liveRuntime"]["liveKeywordConfig"], expected_cjk_kw)
                    self.assertEqual(len(fake_4b_1.call_log), calls_4b_before)

                    # 2) On-disk manifest + IndexJournal verify cleanly right after cutover.
                    manifest_data = json.loads(
                        (ws / "metadata" / "file_store" / "vector_space_manifest.json").read_text(encoding="utf-8"),
                    )
                    self.assertEqual(int(manifest_data["journal_generation"]), swapped_gen)
                    self.assertEqual(manifest_data["keyword_config"], expected_cjk_kw)
                    self.assertEqual(manifest_data["tokenizer_backend"], "cjk_bigram")

                    # 3) BM25 vocabulary truly contains CJK bigrams (impossible under RegexTokenizer).
                    vocab = fs1.keyword_index.vocab
                    self.assertIn("北岸", vocab)
                    self.assertIn("书屋", vocab)
                    self.assertIn("咖啡", vocab)
                    self.assertTrue(app1.context.jobs["index_update_loop"].is_started)

            # Verify on-disk index after Session 1 clean shutdown.
            shadow_emb = SharedEmbeddingShadowEmbedder(self._client_cfg("dragon"))
            try:
                report_after_s1, snap_after_s1 = verify_vector_index(
                    ws / "metadata",
                    shadow_emb.identity,
                    expected_keyword_config=expected_cjk_kw,
                )
                self.assertEqual(report_after_s1.journal_generation, swapped_gen)
                self.assertEqual(snap_after_s1.keyword_config, expected_cjk_kw)
            finally:
                shadow_emb.close_sync()

            # === Session 2: Fresh reopen with external cjk_bigram + legacy 4B config ===
            app2, service2, fake_4b_2 = _build_external_style_app(
                ws,
                space_id="dragon",
                api_token=self.api_token,
                port=3612,
                tokenizer_cfg={"backend": "cjk_bigram"},
                enable_index_watcher=True,
            )
            install_joint_reextract_hook(
                app2,
                space_id="dragon",
                config=self._joint_cfg(space_id="dragon", allow_watcher_pause=True),
            )
            # Persisted 0.6B must bind before app2.start() -> ZERO 4B requests.
            self.assertIsInstance(
                app2.context.components[ComponentEnum.AS_EMBEDDING.value]["default"],
                SharedEmbeddingAsEmbedding,
            )
            api2 = _finalize_http_api(app2, service2, api_token=self.api_token)
            async with api2.router.lifespan_context(api2):
                fs2: LocalFileStore = app2.context.components[ComponentEnum.FILE_STORE.value]["default"]
                self.assertIsInstance(fs2.keyword_index.tokenizer, CjkBigramTokenizer)
                self.assertIsInstance(fs2.embedding_store.as_embedding, SharedEmbeddingAsEmbedding)
                self.assertEqual(fs2.embedding_dimensions, 1024)
                self.assertEqual(len(fake_4b_2.call_log), 0)

                # Reopen MUST NOT bump journal_generation!
                self.assertEqual(int(fs2._journal_generation), swapped_gen)
                self.assertEqual(fs2._journal_keyword_config, expected_cjk_kw)
                self.assertIn("北岸", fs2.keyword_index.vocab)
                self.assertIn("书屋", fs2.keyword_index.vocab)

                # Search 1: BM25 cjk_bigram keyword search.
                kw_hits = await fs2.keyword_search("北岸书屋", limit=5, search_filter={})
                self.assertTrue(any("北岸书屋" in h.text for h in kw_hits), [h.text for h in kw_hits])

                # Search 2: 0.6B vector search (is_query=True, QUERY_INSTRUCT once).
                self.stub_engine.call_history.clear()
                vec_hits = await fs2.vector_search("灯塔阅读会 北岸书屋", limit=5, search_filter={})
                self.assertTrue(any("北岸书屋" in h.text for h in vec_hits), [h.text for h in vec_hits])
                manual_hits = await fs2.vector_search("琥珀灯塔咖啡馆 耶加雪菲手冲", limit=5, search_filter={})
                self.assertTrue(any("琥珀灯塔咖啡馆" in h.text for h in manual_hits), [h.text for h in manual_hits])
                self.assertGreaterEqual(len(self.stub_engine.call_history), 2)
                for call in self.stub_engine.call_history:
                    self.assertTrue(call["is_query"])
                    for formatted in call["formatted_inputs"]:
                        self.assertTrue(formatted.startswith(QUERY_INSTRUCT))
                        self.assertEqual(formatted.count(QUERY_INSTRUCT), 1)

                # Search 3: HTTP /search hybrid endpoint.
                transport2 = httpx.ASGITransport(app=api2)
                async with httpx.AsyncClient(transport=transport2, base_url="http://127.0.0.1:3612") as c2:
                    sr = await c2.post(
                        "/search",
                        headers=self.headers,
                        json={"query": "北岸书屋 灯塔阅读会", "limit": 5},
                    )
                    self.assertEqual(sr.status_code, 200)
                    self.assertIn("北岸书屋", sr.json()["answer"])

                    # Still zero generation drift after search!
                    self.assertEqual(int(fs2._journal_generation), swapped_gen)

                    # === Explicit rollback AFTER reopen + search ===
                    # Must pass strict postSwapAuthoritativeDigest (including journal_generation)!
                    rb = await c2.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "rollback",
                            "spaceId": "dragon",
                            "backupId": backup_id,
                        },
                    )
                    self.assertEqual(rb.status_code, 200)
                    rb_body = rb.json()
                    self.assertTrue(rb_body["success"], rb_body)
                    self.assertTrue(seeded["old_managed"].is_file())
                    self.assertTrue(seeded["manual_note"].is_file())
                    self.assertFalse(
                        (ws / "metadata" / "file_store" / "vector_space_manifest.json").exists(),
                    )
                    # Restored disk journal still carries cjk_bigram keyword_config.
                    self.assertEqual(fs2._journal_keyword_config, expected_cjk_kw)

            # Re-verify restored on-disk journal snapshot still has cjk_bigram keyword_config.
            restored_snap = load_journal_snapshot(ws / "metadata")
            self.assertEqual(restored_snap.keyword_config, expected_cjk_kw)
            self.assertIsNone(restored_snap.manifest)

        asyncio.run(_scenario())

    # ------------------------------------------------------------------
    # Test 2: Same-process cjk_bigram rollback AND real post-swap write
    #         strictly blocks rollback (no journal_generation bypass!)
    # ------------------------------------------------------------------
    def test_cjk_bigram_same_process_rollback_and_real_post_swap_write_blocks_rollback(self) -> None:
        ws = self.root / "ws-cjk-rb-guard"
        seeded = _seed_workspace(ws, space_id="fish")
        expected_cjk_kw = compute_expected_keyword_config(ShadowTokenizerStrategy(backend="cjk_bigram"))

        async def _scenario() -> None:
            app, service, fake_4b = _build_external_style_app(
                ws,
                space_id="fish",
                api_token=self.api_token,
                port=3613,
                tokenizer_cfg={"backend": "cjk_bigram"},
                enable_index_watcher=True,
            )
            install_joint_reextract_hook(
                app,
                space_id="fish",
                config=self._joint_cfg(space_id="fish", allow_watcher_pause=True),
            )
            api = _finalize_http_api(app, service, api_token=self.api_token)
            async with api.router.lifespan_context(api):
                fs: LocalFileStore = app.context.components[ComponentEnum.FILE_STORE.value]["default"]
                for _ in range(30):
                    if fs.file_chunks:
                        break
                    await asyncio.sleep(0.05)
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3613") as client:
                    # --- Part A: Cutover -> search -> same-process explicit rollback succeeds ---
                    pv1 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "fish", "mode": "model"},
                    )
                    self.assertTrue(pv1.json()["metadata"]["canStart"], pv1.json())
                    st1 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "fish",
                            "previewId": pv1.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertTrue(st1.json()["success"], st1.json())
                    backup_id_1 = st1.json()["metadata"]["backupId"]
                    swapped_gen_1 = int(st1.json()["metadata"]["lifecycle"]["committed"]["journalGeneration"])
                    self.assertEqual(int(fs._journal_generation), swapped_gen_1)
                    self.assertIsInstance(fs.embedding_store.as_embedding, SharedEmbeddingAsEmbedding)

                    # Read-only vector + keyword search before rollback.
                    hits = await fs.vector_search("北岸书屋", limit=3, search_filter={})
                    self.assertTrue(any("北岸书屋" in h.text for h in hits))
                    kw_hits = await fs.keyword_search("北岸书屋", limit=3, search_filter={})
                    self.assertTrue(any("北岸书屋" in h.text for h in kw_hits))

                    rb1 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "rollback", "spaceId": "fish", "backupId": backup_id_1},
                    )
                    self.assertTrue(rb1.json()["success"], rb1.json())
                    # Same-process rollback restores BOTH disk and live 4B runtime!
                    self.assertIs(fs.embedding_store.as_embedding, fake_4b)
                    self.assertTrue(seeded["old_managed"].is_file())
                    self.assertEqual(fs._journal_keyword_config, expected_cjk_kw)

                    # --- Part B: Cutover again -> genuine post-swap write -> rollback MUST fail ---
                    pv2 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "fish", "mode": "model"},
                    )
                    self.assertTrue(pv2.json()["metadata"]["canStart"], pv2.json())
                    st2 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "fish",
                            "previewId": pv2.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertTrue(st2.json()["success"], st2.json())
                    backup_id_2 = st2.json()["metadata"]["backupId"]
                    swapped_gen_2 = int(st2.json()["metadata"]["lifecycle"]["committed"]["journalGeneration"])
                    self.assertEqual(int(fs._journal_generation), swapped_gen_2)

                    # Real post-swap index mutation directly in LocalFileStore advances journal_generation
                    # WITHOUT touching markdown files -> proves pre_rollback checks journal_generation strictly!
                    existing_nodes = await fs.file_graph.get_nodes()
                    self.assertGreater(len(existing_nodes), 0)
                    target_node = existing_nodes[0]
                    target_chunks = [fs.file_chunks[cid] for cid in target_node.chunk_ids]
                    mutated_chunks = [
                        target_chunks[0].model_copy(
                            update={"text": target_chunks[0].text + "\n\n切换后索引变更验证。"},
                        ),
                        *target_chunks[1:],
                    ]
                    await fs.upsert([(target_node, mutated_chunks)])
                    self.assertGreater(int(fs._journal_generation), swapped_gen_2)

                    # Explicit rollback MUST be refused with ROLLBACK_CONFLICT_POST_SWAP_MUTATION!
                    rb2 = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "rollback", "spaceId": "fish", "backupId": backup_id_2},
                    )
                    rb2_body = rb2.json()
                    self.assertFalse(rb2_body["success"], rb2_body)
                    self.assertEqual(
                        rb2_body["metadata"].get("errorCode"),
                        ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION,
                        rb2_body,
                    )
                    # Runtime remains safely on 0.6B with newer data preserved.
                    self.assertIsInstance(fs.embedding_store.as_embedding, SharedEmbeddingAsEmbedding)
                    self.assertTrue((ws / "metadata" / "file_store" / "vector_space_manifest.json").is_file())

        asyncio.run(_scenario())

    # ------------------------------------------------------------------
    # Test 3: Offline disk-journal auto-follow (cjk_bigram), custom
    #         filter_stopwords=False, disabled keyword_index, and
    #         fail-closed conflict / unknown-stopwords rejection
    # ------------------------------------------------------------------
    def test_store_and_disk_policy_following_plus_fail_closed_conflicts(self) -> None:
        # --- 3A: Offline auto-follow existing on-disk cjk_bigram journal ---
        ws_offline = self.root / "ws-offline-cjk"
        _seed_workspace(ws_offline, space_id="claude")
        expected_cjk_kw = compute_expected_keyword_config(ShadowTokenizerStrategy(backend="cjk_bigram"))

        async def _seed_cjk_disk_journal() -> None:
            app, service, _ = _build_external_style_app(
                ws_offline,
                space_id="claude",
                api_token=self.api_token,
                port=3614,
                tokenizer_cfg={"backend": "cjk_bigram"},
                enable_index_watcher=False,
            )
            api = _finalize_http_api(app, service, api_token=self.api_token)
            async with api.router.lifespan_context(api):
                await _ensure_initial_files_indexed(app, ws_offline)
                fs: LocalFileStore = app.context.components[ComponentEnum.FILE_STORE.value]["default"]
                self.assertEqual(fs._journal_keyword_config, expected_cjk_kw)
                self.assertGreater(int(fs._journal_generation), 0)

        asyncio.run(_seed_cjk_disk_journal())

        inferred, raw_kw = resolve_tokenizer_strategy_from_metadata(ws_offline / "metadata")
        self.assertIsNotNone(inferred)
        assert inferred is not None
        self.assertEqual(inferred.backend, "cjk_bigram")
        self.assertEqual(raw_kw, expected_cjk_kw)

        shadow_meta = self.root / "shadow-offline-follow"
        shadow_emb = SharedEmbeddingShadowEmbedder(self._client_cfg("claude"))
        try:
            res = build_shadow_vector_index(
                ws_offline,
                shadow_meta,
                shadow_emb,
                source_metadata_dir=ws_offline / "metadata",
            )
            self.assertTrue(res.ok)
            self.assertEqual(res.tokenizer_backend, "cjk_bigram")
            self.assertEqual(res.keyword_config, expected_cjk_kw)

            # Standalone VectorIndexQuerier works on the cjk_bigram shadow index too.
            querier = VectorIndexQuerier(shadow_meta, shadow_emb)
            qres = querier.query("琥珀灯塔咖啡馆 耶加雪菲", limit=5)
            self.assertTrue(qres.ok)
            self.assertEqual(qres.dimensions, 1024)
            self.assertTrue(any("琥珀灯塔咖啡馆" in h.text for h in qres.hits), qres.hits)
        finally:
            shadow_emb.close_sync()

        # Offline JointReextractVectorLifecycleHook (app_context=None) also follows disk cjk_bigram!
        offline_hook = JointReextractVectorLifecycleHook(
            self._joint_cfg(space_id="claude", require_live_runtime=False),
            app_context=None,
            space_id="claude",
            workspace_dir=ws_offline,
        )
        pv_res = offline_hook.on_preview(
            ReextractLifecycleContext(
                workspace_dir=ws_offline,
                space_id="claude",
                mode="model",
            ),
        )
        self.assertTrue(pv_res.ok, pv_res)
        self.assertEqual(pv_res.state["targetTokenizerBackend"], "cjk_bigram")
        self.assertEqual(pv_res.state["targetKeywordConfig"], expected_cjk_kw)

        # --- 3B: Explicit conflicting tokenizer vs live cjk_bigram store MUST fail-closed ---
        ws_conflict = self.root / "ws-cjk-conflict"
        _seed_workspace(ws_conflict, space_id="gemini")

        async def _scenario_conflict_and_variants() -> None:
            app_c, service_c, _ = _build_external_style_app(
                ws_conflict,
                space_id="gemini",
                api_token=self.api_token,
                port=3615,
                tokenizer_cfg={"backend": "cjk_bigram"},
                enable_index_watcher=False,
            )
            install_joint_reextract_hook(
                app_c,
                space_id="gemini",
                config=self._joint_cfg(space_id="gemini", tokenizer_backend="regex"),
            )
            api_c = _finalize_http_api(app_c, service_c, api_token=self.api_token)
            async with api_c.router.lifespan_context(api_c):
                transport_c = httpx.ASGITransport(app=api_c)
                async with httpx.AsyncClient(transport=transport_c, base_url="http://127.0.0.1:3615") as cc:
                    pv_c = await cc.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "gemini", "mode": "model"},
                    )
                    pv_c_meta = pv_c.json()["metadata"]
                    self.assertFalse(pv_c_meta["canStart"], pv_c_meta)
                    self.assertTrue(
                        any(ERR_JOINT_CONFIG_INVALID in r for r in pv_c_meta.get("blockingReasons", [])),
                        pv_c_meta,
                    )

            # --- 3C: cjk_bigram with filter_stopwords=False follows cleanly with zero drift ---
            ws_nosw = self.root / "ws-cjk-nosw"
            _seed_workspace(ws_nosw, space_id="gemini")
            expected_nosw_kw = compute_expected_keyword_config(
                ShadowTokenizerStrategy(backend="cjk_bigram", filter_stopwords=False),
            )
            app_ns, service_ns, _ = _build_external_style_app(
                ws_nosw,
                space_id="gemini",
                api_token=self.api_token,
                port=3616,
                tokenizer_cfg={"backend": "cjk_bigram", "filter_stopwords": False},
                enable_index_watcher=False,
            )
            install_joint_reextract_hook(
                app_ns,
                space_id="gemini",
                config=self._joint_cfg(space_id="gemini"),
            )
            api_ns = _finalize_http_api(app_ns, service_ns, api_token=self.api_token)
            async with api_ns.router.lifespan_context(api_ns):
                await _ensure_initial_files_indexed(app_ns, ws_nosw)
                fs_ns: LocalFileStore = app_ns.context.components[ComponentEnum.FILE_STORE.value]["default"]
                self.assertEqual(fs_ns._journal_keyword_config, expected_nosw_kw)
                transport_ns = httpx.ASGITransport(app=api_ns)
                async with httpx.AsyncClient(transport=transport_ns, base_url="http://127.0.0.1:3616") as cns:
                    pv_ns = await cns.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "gemini", "mode": "model"},
                    )
                    self.assertTrue(pv_ns.json()["metadata"]["canStart"], pv_ns.json())
                    st_ns = await cns.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "gemini",
                            "previewId": pv_ns.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertTrue(st_ns.json()["success"], st_ns.json())
                    swapped_gen_ns = int(st_ns.json()["metadata"]["lifecycle"]["committed"]["journalGeneration"])
                    self.assertEqual(int(fs_ns._journal_generation), swapped_gen_ns)
                    self.assertEqual(fs_ns._journal_keyword_config, expected_nosw_kw)

            # --- 3D: Disabled keyword_index (keyword_config == "") follows cleanly with zero drift ---
            ws_nokw = self.root / "ws-nokw"
            _seed_workspace(ws_nokw, space_id="interlink")
            app_nk, service_nk, _ = _build_external_style_app(
                ws_nokw,
                space_id="interlink",
                api_token=self.api_token,
                port=3617,
                disable_keyword_index=True,
                enable_index_watcher=False,
            )
            install_joint_reextract_hook(
                app_nk,
                space_id="interlink",
                config=self._joint_cfg(space_id="interlink"),
            )
            api_nk = _finalize_http_api(app_nk, service_nk, api_token=self.api_token)
            async with api_nk.router.lifespan_context(api_nk):
                await _ensure_initial_files_indexed(app_nk, ws_nokw)
                fs_nk: LocalFileStore = app_nk.context.components[ComponentEnum.FILE_STORE.value]["default"]
                self.assertIsNone(fs_nk.keyword_index)
                self.assertEqual(fs_nk._journal_keyword_config, "")
                transport_nk = httpx.ASGITransport(app=api_nk)
                async with httpx.AsyncClient(transport=transport_nk, base_url="http://127.0.0.1:3617") as cnk:
                    pv_nk = await cnk.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "interlink", "mode": "model"},
                    )
                    self.assertTrue(pv_nk.json()["metadata"]["canStart"], pv_nk.json())
                    st_nk = await cnk.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "interlink",
                            "previewId": pv_nk.json()["metadata"]["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertTrue(st_nk.json()["success"], st_nk.json())
                    swapped_gen_nk = int(st_nk.json()["metadata"]["lifecycle"]["committed"]["journalGeneration"])
                    self.assertEqual(int(fs_nk._journal_generation), swapped_gen_nk)
                    self.assertEqual(fs_nk._journal_keyword_config, "")

            # --- 3E: Offline unrecognized custom-stopwords journal MUST fail-closed ---
            ws_custom = self.root / "ws-custom-sw"
            _seed_workspace(ws_custom, space_id="claude")
            custom_sw = self.root / "custom-stopwords.txt"
            custom_sw.write_text("测试自定义停用词\n", encoding="utf-8")
            app_cs, service_cs, _ = _build_external_style_app(
                ws_custom,
                space_id="claude",
                api_token=self.api_token,
                port=3618,
                tokenizer_cfg={"backend": "cjk_bigram", "stopwords_path": str(custom_sw)},
                enable_index_watcher=False,
            )
            api_cs = _finalize_http_api(app_cs, service_cs, api_token=self.api_token)
            async with api_cs.router.lifespan_context(api_cs):
                await _ensure_initial_files_indexed(app_cs, ws_custom)
                fs_cs: LocalFileStore = app_cs.context.components[ComponentEnum.FILE_STORE.value]["default"]
                self.assertGreater(int(fs_cs._journal_generation), 0)

            emb_cs = SharedEmbeddingShadowEmbedder(self._client_cfg("claude"))
            try:
                with self.assertRaises(VectorMigrationError) as cm:
                    await build_shadow_vector_index_async(
                        ws_custom,
                        self.root / "shadow-custom-sw-fail",
                        emb_cs,
                        source_metadata_dir=ws_custom / "metadata",
                    )
                self.assertEqual(cm.exception.error_code, ERR_SHADOW_BUILD_FAILED)
            finally:
                await emb_cs._close()

        asyncio.run(_scenario_conflict_and_variants())

        # Env parsing check for STENO_JOINT_VECTOR_TOKENIZER
        env_cfg = JointMigrationConfig.from_env(
            env={
                ENV_JOINT_VECTOR_MIGRATION: "1",
                ENV_SHARED_EMBEDDING_URL: self.shared_endpoint,
                ENV_SHARED_EMBEDDING_TOKEN: _TEST_TOKEN,
                ENV_JOINT_VECTOR_TOKENIZER: "cjk_bigram",
            },
            space_id="dragon",
        )
        self.assertIsNotNone(env_cfg)
        assert env_cfg is not None
        self.assertEqual(env_cfg.tokenizer_backend, "cjk_bigram")

    # ------------------------------------------------------------------
    # Test 4: Default RegexTokenizer remains intact and passes full flow
    # ------------------------------------------------------------------
    def test_default_regex_strategy_remains_intact(self) -> None:
        ws = self.root / "ws-default-regex"
        _seed_workspace(ws, space_id="default")
        expected_regex_kw = compute_expected_keyword_config(ShadowTokenizerStrategy(backend="regex"))

        # Standalone build_shadow_vector_index without tokenizer args defaults to RegexTokenizer.
        shadow_meta = self.root / "shadow-default-regex"
        shadow_emb = SharedEmbeddingShadowEmbedder(self._client_cfg("default"))
        try:
            res = build_shadow_vector_index(ws, shadow_meta, shadow_emb)
            self.assertEqual(res.tokenizer_backend, "regex")
            self.assertEqual(res.keyword_config, expected_regex_kw)
        finally:
            shadow_emb.close_sync()

        async def _scenario_regex() -> None:
            app, service, _ = _build_external_style_app(
                ws,
                space_id="default",
                api_token=self.api_token,
                port=3619,
                tokenizer_cfg=None,  # ReMe default -> regex
                enable_index_watcher=False,
            )
            install_joint_reextract_hook(
                app,
                space_id="default",
                config=self._joint_cfg(space_id="default"),
            )
            api = _finalize_http_api(app, service, api_token=self.api_token)
            async with api.router.lifespan_context(api):
                await _ensure_initial_files_indexed(app, ws)
                fs: LocalFileStore = app.context.components[ComponentEnum.FILE_STORE.value]["default"]
                self.assertIsInstance(fs.keyword_index.tokenizer, RegexTokenizer)
                self.assertEqual(fs._journal_keyword_config, expected_regex_kw)
                transport = httpx.ASGITransport(app=api)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:3619") as client:
                    pv = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={"action": "preview", "spaceId": "default", "mode": "model"},
                    )
                    pv_meta = pv.json()["metadata"]
                    self.assertTrue(pv_meta["canStart"], pv_meta)
                    self.assertEqual(pv_meta["lifecycle"]["target"]["tokenizerBackend"], "regex")
                    st = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "start",
                            "spaceId": "default",
                            "previewId": pv_meta["previewId"],
                            "wait": True,
                        },
                    )
                    self.assertTrue(st.json()["success"], st.json())
                    swapped_gen = int(st.json()["metadata"]["lifecycle"]["committed"]["journalGeneration"])
                    self.assertEqual(int(fs._journal_generation), swapped_gen)

                    rb = await client.post(
                        "/direct_reextract",
                        headers=self.headers,
                        json={
                            "action": "rollback",
                            "spaceId": "default",
                            "backupId": st.json()["metadata"]["backupId"],
                        },
                    )
                    self.assertTrue(rb.json()["success"], rb.json())

        asyncio.run(_scenario_regex())


if __name__ == "__main__":
    unittest.main()
