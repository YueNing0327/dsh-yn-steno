"""ReMe 3.4.1 routing adapter and reusable production entrypoints for shared local 0.6B embeddings.

Routes ALL actual 3.4.1 query and document embedding paths through one loopback-only
shared 0.6B CPU fp32 process BEFORE ``Application.start()`` can issue any startup
health check, backfill, or initial index scan toward legacy port ``18883`` (4B):

- Query paths (``is_query=True`` -> ``input_type="query"``, ``QUERY_INSTRUCT`` applied once):
  - ``SearchStep`` / ``twinwake.search.run_search`` -> ``LocalFileStore.vector_search``
  - ``twinwake.search._run_steno_v3_branch`` -> ``LocalFileStore._get_query_embedding``
  - ``LocalFileStore.score_search_candidates``
  - ``VectorSearchStep`` / ``NodeSearchStep`` / ``FaissLocalFileStore`` / ``ZvecLocalFileStore``
- Document paths (``is_query=False`` -> ``input_type="document"``, NO query prefix):
  - ``UpdateIndexStep`` -> ``LocalFileStore.upsert`` -> ``_embed_pending``
  - ``LocalFileStore._backfill_missing_embeddings_inner`` & ``ReindexStep``
  - ``LocalEmbeddingStore.health_check``
  - ``ProactiveTopicsStep._semantic_verdict``
- Offline shadow batch builds (``reme.direct.vector_migration``):
  - ``create_shared_embedding_client`` / ``create_sync_shared_embedding_client``
  - ``SpaceIsolatedSharedEmbeddingPool``
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import os
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any

import httpx

from ...components.as_embedding.base_as_embedding import BaseAsEmbedding
from ...config import resolve_app_config
from ...enumeration import ComponentEnum
from ...schema import ComponentConfig
from .client import (
    SharedEmbeddingClient,
    SharedEmbeddingClientConfig,
    SyncSharedEmbeddingClient,
)
from .contract import (
    DEFAULT_MODEL_ID,
    ENCODING_SPEC_VERSION,
    EXPECTED_WEIGHTS_SHA256,
    REQUIRED_DIMENSIONS,
    SharedEmbeddingConfigError,
    compute_model_fingerprint,
    validate_dimensions,
    validate_model_id,
    validate_sha256,
    validate_space_id,
)

if TYPE_CHECKING:
    from ...core.application import Application

SHARED_EMBEDDING_BACKEND: str = "shared_embedding"

_LEGACY_EMBEDDING_ENV_KEYS: frozenset[str] = frozenset(
    {
        "EMBEDDING_BACKEND",
        "EMBEDDING_BASE_URL",
        "EMBEDDING_MODEL_NAME",
        "EMBEDDING_API_KEY",
    },
)


class SharedEmbeddingAsEmbedding(BaseAsEmbedding):
    """ReMe 3.4.1 ``BaseAsEmbedding`` adapter backed by the shared local 0.6B loopback service.

    Crucially sets ``supports_query_prefix = True`` so ``LocalEmbeddingStore``:
    1. Passes ``is_query=True`` on all search/query calls and omits it on document writes/backfills.
    2. Separates query cache keys (``__query__\\x1f...``) from document cache keys.
    3. Isolates the persisted ``.npz`` cache file under a dedicated ``vector_space_id`` that
       can never collide with legacy 4B (``openai``/18883) or 512-d vectors.
    """

    credential_cls = object  # type: ignore[assignment]
    default_endpoint = ""
    supports_query_prefix: bool = True

    def __init__(
        self,
        *,
        client: SharedEmbeddingClient | None = None,
        client_config: SharedEmbeddingClientConfig | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        verify_on_start: bool = False,
        **kwargs: Any,
    ) -> None:
        raw_dims = kwargs.setdefault("dimensions", REQUIRED_DIMENSIONS)
        validate_dimensions(raw_dims)

        # Never keep secret tokens in self.kwargs (which may be inspected by config diagnostics).
        raw_token = kwargs.pop("token", None)
        raw_token_file = kwargs.pop("token_file", None)
        raw_endpoint = kwargs.get("endpoint")
        raw_port = kwargs.get("port")
        raw_host = kwargs.get("host")
        raw_space_id = kwargs.get("space_id", "default")
        raw_model_id = kwargs.get("model") or kwargs.get("model_id") or (
            client_config.model_id if client_config is not None else DEFAULT_MODEL_ID
        )
        raw_sha = kwargs.get("weights_sha256") or kwargs.get("expected_weights_sha256") or (
            client_config.expected_weights_sha256 if client_config is not None else EXPECTED_WEIGHTS_SHA256
        )

        validate_model_id(raw_model_id)
        validate_sha256(raw_sha, field_name="weights_sha256")
        validate_space_id(raw_space_id, default="default")

        super().__init__(**kwargs)
        self._client: SharedEmbeddingClient | None = client
        self._client_config: SharedEmbeddingClientConfig | None = client_config
        self._transport: httpx.AsyncBaseTransport | None = transport
        self._verify_on_start: bool = bool(verify_on_start)

        if self._client is not None and self._client_config is None:
            self._client_config = self._client.config
        elif self._client_config is None and (raw_token is not None or raw_token_file is not None):
            self._client_config = SharedEmbeddingClientConfig.from_env(
                space_id=str(raw_space_id),
                token=raw_token,
                token_file=raw_token_file,
                endpoint=raw_endpoint,
                host=raw_host,
                port=int(raw_port) if raw_port is not None else None,
                model_id=str(raw_model_id),
                expected_weights_sha256=str(raw_sha),
                dimensions=REQUIRED_DIMENSIONS,
            )

        self._model_id = self._client_config.model_id if self._client_config is not None else str(raw_model_id)
        self._weights_sha256 = (
            self._client_config.expected_weights_sha256 if self._client_config is not None else str(raw_sha).lower()
        )
        self._space_id = self._client_config.space_id if self._client_config is not None else validate_space_id(raw_space_id)

    @property
    def dimensions(self) -> int:
        return REQUIRED_DIMENSIONS

    @property
    def model_name(self) -> str:
        """Reported in ReMe health_check and Steno v3 runtime_trace."""
        return self._model_id

    @property
    def weights_sha256(self) -> str:
        return self._weights_sha256

    @property
    def model_fingerprint(self) -> str:
        if self._client_config is not None:
            return self._client_config.fingerprint.digest
        return compute_model_fingerprint(
            model_id=self._model_id,
            weights_sha256=self._weights_sha256,
            dimensions=REQUIRED_DIMENSIONS,
        ).digest

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def vector_space(self) -> tuple[str, ...]:
        """Dedicated vector space identity completely isolated from legacy 4B / local_hf caches."""
        return (
            SHARED_EMBEDDING_BACKEND,
            self._model_id,
            self._weights_sha256,
            str(REQUIRED_DIMENSIONS),
            ENCODING_SPEC_VERSION,
        )

    def _ensure_model(self) -> None:
        if self._client is not None:
            return
        if self._client_config is None:
            raise SharedEmbeddingConfigError(
                "SharedEmbeddingAsEmbedding has no bound SharedEmbeddingClientConfig; refusing fallback to 4B.",
            )
        self._client = SharedEmbeddingClient(self._client_config, transport=self._transport)

    async def _start(self) -> None:
        self._ensure_model()
        if self._verify_on_start:
            assert self._client is not None
            await self._client.verify_server()

    async def _close(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def verify_server(self) -> dict[str, Any]:
        """Explicitly verify shared 0.6B server reachability and model fingerprint."""
        self._ensure_model()
        assert self._client is not None
        return await self._client.verify_server()

    async def __call__(
        self,
        inputs: list[Any],
        *,
        is_query: bool = False,
        **kwargs: Any,
    ) -> list[list[float]]:
        if "dimensions" in kwargs and kwargs["dimensions"] is not None:
            validate_dimensions(kwargs["dimensions"])
        if not inputs:
            return []
        self._ensure_model()
        assert self._client is not None
        return await self._client.embed_texts(
            inputs,
            is_query=bool(is_query),
            space_id=self._space_id,
        )

    async def embed_query(self, query: str, **kwargs: Any) -> list[float]:
        """Encode a single search query with QUERY_INSTRUCT applied once."""
        if "dimensions" in kwargs and kwargs["dimensions"] is not None:
            validate_dimensions(kwargs["dimensions"])
        self._ensure_model()
        assert self._client is not None
        return await self._client.embed_query(query, space_id=self._space_id)

    async def embed_queries(self, queries: Sequence[str], **kwargs: Any) -> list[list[float]]:
        """Encode multiple search queries with QUERY_INSTRUCT applied once each."""
        if "dimensions" in kwargs and kwargs["dimensions"] is not None:
            validate_dimensions(kwargs["dimensions"])
        if not queries:
            return []
        self._ensure_model()
        assert self._client is not None
        return await self._client.embed_queries(queries, space_id=self._space_id)

    async def embed_documents(self, documents: Sequence[str], **kwargs: Any) -> list[list[float]]:
        """Encode document chunks with NO query prefix."""
        if "dimensions" in kwargs and kwargs["dimensions"] is not None:
            validate_dimensions(kwargs["dimensions"])
        if not documents:
            return []
        self._ensure_model()
        assert self._client is not None
        return await self._client.embed_documents(documents, space_id=self._space_id)


# ---------------------------------------------------------------------------
# Reusable Production Entrypoints (Query + Incremental Write + Shadow Build)
# ---------------------------------------------------------------------------


def create_shared_embedding_client(
    config: SharedEmbeddingClientConfig | None = None,
    *,
    space_id: str | None = None,
    env: Mapping[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    **overrides: Any,
) -> SharedEmbeddingClient:
    """Create an async shared 0.6B client usable for queries, incremental writes, or shadow builds."""
    if config is not None:
        eff_cfg = config.with_space(space_id) if space_id is not None else config
    else:
        eff_cfg = SharedEmbeddingClientConfig.from_env(
            env=env,
            space_id=space_id or "default",
            **overrides,
        )
    return SharedEmbeddingClient(eff_cfg, transport=transport)


def create_sync_shared_embedding_client(
    config: SharedEmbeddingClientConfig | None = None,
    *,
    space_id: str | None = None,
    env: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
    **overrides: Any,
) -> SyncSharedEmbeddingClient:
    """Create a sync shared 0.6B client ideal for offline shadow batch index builders."""
    if config is not None:
        eff_cfg = config.with_space(space_id) if space_id is not None else config
    else:
        eff_cfg = SharedEmbeddingClientConfig.from_env(
            env=env,
            space_id=space_id or "default",
            **overrides,
        )
    return SyncSharedEmbeddingClient(eff_cfg, transport=transport)


def create_shared_embedding_component(
    client_config: SharedEmbeddingClientConfig,
    *,
    name: str = "default",
    app_context: Any = None,
    transport: httpx.AsyncBaseTransport | None = None,
    verify_on_start: bool = False,
) -> SharedEmbeddingAsEmbedding:
    """Create a ReMe 3.4.1 ``SharedEmbeddingAsEmbedding`` component bound to the shared 0.6B server."""
    return SharedEmbeddingAsEmbedding(
        name=name,
        backend=SHARED_EMBEDDING_BACKEND,
        app_context=app_context,
        client_config=client_config,
        transport=transport,
        verify_on_start=verify_on_start,
        model=client_config.model_id,
        dimensions=REQUIRED_DIMENSIONS,
        endpoint=client_config.endpoint,
        space_id=client_config.space_id,
        weights_sha256=client_config.expected_weights_sha256,
        model_fingerprint=client_config.fingerprint.digest,
    )


def _declarative_component_config(client_config: SharedEmbeddingClientConfig) -> dict[str, Any]:
    """Build non-secret declarative ComponentConfig metadata (NEVER includes access token)."""
    return {
        "backend": SHARED_EMBEDDING_BACKEND,
        "model": client_config.model_id,
        "dimensions": REQUIRED_DIMENSIONS,
        "endpoint": client_config.endpoint,
        "space_id": client_config.space_id,
        "weights_sha256": client_config.expected_weights_sha256,
        "model_fingerprint": client_config.fingerprint.digest,
    }


def sanitize_app_config_for_shared_embedding(
    raw_config: Mapping[str, Any],
    *,
    client_config: SharedEmbeddingClientConfig,
    as_embedding_name: str = "default",
    embedding_store_name: str = "default",
    file_store_name: str = "default",
) -> dict[str, Any]:
    """Strip any legacy 18883/openai/4B embedding config and preserve embedding_store wiring.

    Uses a zero-I/O ``local_hf`` placeholder only during ``Application.__init__`` (so frozen
    global registry ``R`` is never mutated and zero network calls happen), which is immediately
    replaced by ``bind_shared_embedding_to_app`` BEFORE ``Application.start()``.
    """
    cfg = copy.deepcopy(dict(raw_config))
    components = cfg.setdefault("components", {})
    if not isinstance(components, dict):
        raise SharedEmbeddingConfigError("Application config 'components' must be a dict.")

    as_embeddings = components.setdefault("as_embedding", {})
    if not isinstance(as_embeddings, dict):
        as_embeddings = {}
        components["as_embedding"] = as_embeddings

    # Remove any legacy openai/18883/4B credentials and place a zero-I/O pre-start placeholder.
    as_embeddings[as_embedding_name] = {
        "backend": "local_hf",
        "model": client_config.model_id,
        "dimensions": REQUIRED_DIMENSIONS,
        "local_files_only": True,
    }

    emb_stores = components.setdefault("embedding_store", {})
    if not isinstance(emb_stores, dict):
        emb_stores = {}
        components["embedding_store"] = emb_stores
    store_cfg = dict(emb_stores.get(embedding_store_name) or {})
    store_cfg.setdefault("backend", "local")
    store_cfg["as_embedding"] = as_embedding_name
    emb_stores[embedding_store_name] = store_cfg

    file_stores = components.setdefault("file_store", {})
    if isinstance(file_stores, dict) and file_store_name in file_stores and isinstance(file_stores[file_store_name], dict):
        file_stores[file_store_name]["embedding_store"] = embedding_store_name

    return cfg


def resolve_shared_embedding_app_config(
    *,
    client_config: SharedEmbeddingClientConfig,
    as_embedding_name: str = "default",
    embedding_store_name: str = "default",
    file_store_name: str = "default",
    _environment: Mapping[str, str] | None = None,
    **resolve_kwargs: Any,
) -> dict[str, Any]:
    """Resolve ReMe 3.4.1 app config safely without leaking EMBEDDING_BACKEND=openai / port 18883.

    Even if the host environment has ``EMBEDDING_BACKEND=openai`` and
    ``EMBEDDING_BASE_URL=http://127.0.0.1:18883/v1``, or lacks ``torch``/``transformers``,
    the resolved config keeps ``embedding_store`` wired and contains zero references to 18883.
    """
    base_env = dict(os.environ if _environment is None else _environment)
    for key in _LEGACY_EMBEDDING_ENV_KEYS:
        base_env.pop(key, None)
    base_env["EMBEDDING_BACKEND"] = "local_hf"
    base_env["STENO_EMBEDDING_ENABLED"] = "1"

    resolved = resolve_app_config(_environment=base_env, **resolve_kwargs)
    return sanitize_app_config_for_shared_embedding(
        resolved,
        client_config=client_config,
        as_embedding_name=as_embedding_name,
        embedding_store_name=embedding_store_name,
        file_store_name=file_store_name,
    )


def register_shared_embedding_backend(app: "Application") -> None:
    """Register ``SharedEmbeddingAsEmbedding`` into an application's local mutable registry."""
    existing = app.context.registry.get(ComponentEnum.AS_EMBEDDING, SHARED_EMBEDDING_BACKEND)
    if existing is None:
        app.context.registry.add(
            SHARED_EMBEDDING_BACKEND,
            SharedEmbeddingAsEmbedding,
            owner="reme.direct.shared_embedding",
        )


def bind_shared_embedding_to_app(
    app: "Application",
    client_config: SharedEmbeddingClientConfig,
    *,
    component_name: str = "default",
    embedding_store_name: str = "default",
    transport: httpx.AsyncBaseTransport | None = None,
    verify_on_start: bool = False,
) -> SharedEmbeddingAsEmbedding:
    """Bind ``SharedEmbeddingAsEmbedding`` onto an unstarted ReMe 3.4.1 ``Application``.

    MUST be called BEFORE ``await app.start()`` so startup ``LocalFileStore`` backfill,
    ``LocalEmbeddingStore.health_check``, and ``recover_watched_index`` route 100% to the
    shared 0.6B service and ZERO requests ever reach legacy port 18883.
    """
    if app.is_started:
        raise RuntimeError(
            "bind_shared_embedding_to_app() must be called before app.start(); "
            "use await switch_app_to_shared_embedding() for an already-started Application.",
        )

    register_shared_embedding_backend(app)
    replacement = create_shared_embedding_component(
        client_config,
        name=component_name,
        app_context=app.context,
        transport=transport,
        verify_on_start=verify_on_start,
    )

    as_emb_group = app.context.components.setdefault(ComponentEnum.AS_EMBEDDING.value, {})
    as_emb_group[component_name] = replacement

    config_group = app.config.components.setdefault(ComponentEnum.AS_EMBEDDING.value, {})
    config_group[component_name] = ComponentConfig.model_validate(_declarative_component_config(client_config))

    # Ensure embedding_store is bound to this component name if present.
    emb_store_group = app.context.components.get(ComponentEnum.EMBEDDING_STORE.value, {})
    emb_store = emb_store_group.get(embedding_store_name)
    if emb_store is not None and not emb_store.is_started:
        # Leave unresolved Dependency intact so BaseComponent.start() resolves it from app.context.
        # If someone already resolved it manually, update directly.
        if getattr(emb_store, "as_embedding", None) is not None and not hasattr(emb_store.as_embedding, "ctype"):
            emb_store.as_embedding = replacement

    return replacement


async def switch_app_to_shared_embedding(
    app: "Application",
    client_config: SharedEmbeddingClientConfig,
    *,
    component_name: str = "default",
    file_store_name: str = "default",
    transport: httpx.AsyncBaseTransport | None = None,
    verify_on_start: bool = True,
    require_embedding_rebuild: bool = True,
) -> SharedEmbeddingAsEmbedding:
    """Atomically replace ``as_embedding`` on a live quiesced ReMe 3.4.1 ``Application``.

    Uses ``Application.replace_component`` so ``LocalEmbeddingStore`` immediately switches
    to the new 0.6B ``vector_space_id``. Optionally marks ``file_store`` as requiring an
    embedding rebuild so old 4B vectors are never queried alongside 0.6B queries.
    """
    if not app.is_started:
        return bind_shared_embedding_to_app(
            app,
            client_config,
            component_name=component_name,
            transport=transport,
            verify_on_start=verify_on_start,
        )

    register_shared_embedding_backend(app)
    client = SharedEmbeddingClient(client_config, transport=transport)
    replaced = await app.replace_component(
        ComponentEnum.AS_EMBEDDING,
        component_name,
        config=_declarative_component_config(client_config),
        runtime_updates={
            "_client": client,
            "_client_config": client_config,
            "_transport": transport,
            "_verify_on_start": bool(verify_on_start),
        },
    )
    if require_embedding_rebuild:
        file_store = app.context.components.get(ComponentEnum.FILE_STORE.value, {}).get(file_store_name)
        if file_store is not None and hasattr(file_store, "require_embedding_rebuild"):
            await file_store.require_embedding_rebuild()
    assert isinstance(replaced, SharedEmbeddingAsEmbedding)
    return replaced


def create_shared_embedding_application(
    client_config: SharedEmbeddingClientConfig,
    *,
    app_config: Mapping[str, Any] | None = None,
    resolve_kwargs: Mapping[str, Any] | None = None,
    as_embedding_name: str = "default",
    embedding_store_name: str = "default",
    file_store_name: str = "default",
    transport: httpx.AsyncBaseTransport | None = None,
    verify_on_start: bool = False,
    _environment: Mapping[str, str] | None = None,
) -> "Application":
    """Production factory: build a ReMe 3.4.1 ``Application`` pre-wired to the shared 0.6B server.

    Guarantees ZERO network requests to legacy port 18883 before, during, or after ``await app.start()``.
    """
    from ...core.application import Application

    if app_config is not None:
        prepared = sanitize_app_config_for_shared_embedding(
            app_config,
            client_config=client_config,
            as_embedding_name=as_embedding_name,
            embedding_store_name=embedding_store_name,
            file_store_name=file_store_name,
        )
    else:
        prepared = resolve_shared_embedding_app_config(
            client_config=client_config,
            as_embedding_name=as_embedding_name,
            embedding_store_name=embedding_store_name,
            file_store_name=file_store_name,
            _environment=_environment,
            **dict(resolve_kwargs or {}),
        )

    app = Application(**prepared)
    bind_shared_embedding_to_app(
        app,
        client_config,
        component_name=as_embedding_name,
        embedding_store_name=embedding_store_name,
        transport=transport,
        verify_on_start=verify_on_start,
    )
    return app


class SpaceIsolatedSharedEmbeddingPool:
    """Multi-space client factory sharing ONE local 0.6B process while isolating space state.

    Each of the 5 spaces receives its own dedicated client/adapter bound to its own
    ``space_id`` with zero shared text/vector caches across spaces.
    """

    def __init__(
        self,
        base_config: SharedEmbeddingClientConfig,
        *,
        allowed_spaces: Sequence[str] | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_config = base_config
        self._allowed_spaces: frozenset[str] | None = (
            frozenset(validate_space_id(s) for s in allowed_spaces) if allowed_spaces is not None else None
        )
        self._async_transport = async_transport
        self._sync_transport = sync_transport
        self._lock = threading.Lock()
        self._async_clients: dict[str, SharedEmbeddingClient] = {}
        self._sync_clients: dict[str, SyncSharedEmbeddingClient] = {}

    def _check_space(self, space_id: str) -> str:
        clean = validate_space_id(space_id)
        if self._allowed_spaces is not None and clean not in self._allowed_spaces:
            raise SharedEmbeddingConfigError(f"space_id {clean!r} is not in allowed_spaces.")
        return clean

    def config_for_space(self, space_id: str) -> SharedEmbeddingClientConfig:
        clean = self._check_space(space_id)
        return self._base_config.with_space(clean)

    def get_async_client(self, space_id: str) -> SharedEmbeddingClient:
        clean = self._check_space(space_id)
        with self._lock:
            client = self._async_clients.get(clean)
            if client is None:
                client = SharedEmbeddingClient(
                    self._base_config.with_space(clean),
                    transport=self._async_transport,
                )
                self._async_clients[clean] = client
            return client

    def get_sync_client(self, space_id: str) -> SyncSharedEmbeddingClient:
        clean = self._check_space(space_id)
        with self._lock:
            client = self._sync_clients.get(clean)
            if client is None:
                client = SyncSharedEmbeddingClient(
                    self._base_config.with_space(clean),
                    transport=self._sync_transport,
                )
                self._sync_clients[clean] = client
            return client

    def build_as_embedding(
        self,
        space_id: str,
        *,
        name: str = "default",
        app_context: Any = None,
        verify_on_start: bool = False,
    ) -> SharedEmbeddingAsEmbedding:
        cfg = self.config_for_space(space_id)
        return create_shared_embedding_component(
            cfg,
            name=name,
            app_context=app_context,
            transport=self._async_transport,
            verify_on_start=verify_on_start,
        )

    async def aclose_all(self) -> None:
        with self._lock:
            clients = list(self._async_clients.values())
            self._async_clients.clear()
        for client in clients:
            await client.aclose()

    def close_all(self) -> None:
        with self._lock:
            clients = list(self._sync_clients.values())
            self._sync_clients.clear()
        for client in clients:
            client.close()
