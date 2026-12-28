"""Async and sync loopback clients for the shared local 0.6B embedding service.

Reusable across:
1. 3.4.1 live queries (``embed_query`` / ``embed_queries``, explicit ``input_type="query"``).
2. 3.4.1 incremental document writes & backfill (``embed_documents``, explicit ``input_type="document"``).
3. Offline shadow batch index building in ``reme.direct.vector_migration`` (``embed_documents`` /
   ``embed_documents_numpy`` with automatic batch/char splitting).

Guarantees:
- Loopback-only HTTP with ``trust_env=False`` and ``follow_redirects=False`` (immune to
  ``HTTP_PROXY`` / ``OPENAI_BASE_URL`` / ``EMBEDDING_BASE_URL`` / legacy port ``18883``).
- Strong model fingerprint + weights SHA-256 + 1024-d contract verification on handshake
  AND on every ``/v1/embed`` response.
- Fail-closed on disconnect, timeout, auth error, or fingerprint mismatch — NEVER silently
  falls back to 4B or legacy port 18883.
- NEVER logs input texts or access tokens.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import secrets
import time
from typing import Any

import httpx
import numpy as np

from .contract import (
    DEFAULT_FORBIDDEN_PORTS,
    DEFAULT_MAX_BATCH_SIZE,
    DEFAULT_MAX_TEXT_CHARS,
    DEFAULT_MAX_TOTAL_CHARS,
    DEFAULT_MODEL_ID,
    DEFAULT_SHARED_EMBEDDING_HOST,
    DEFAULT_SHARED_EMBEDDING_PORT,
    ENV_SHARED_EMBEDDING_HOST,
    ENV_SHARED_EMBEDDING_MODEL_ID,
    ENV_SHARED_EMBEDDING_PORT,
    ENV_SHARED_EMBEDDING_TIMEOUT,
    ENV_SHARED_EMBEDDING_URL,
    ENV_SHARED_EMBEDDING_WEIGHTS_SHA256,
    EXPECTED_FINGERPRINT_HEADER,
    EXPECTED_WEIGHTS_SHA256,
    FINGERPRINT_HEADER,
    HARD_MAX_BATCH_SIZE,
    HARD_MAX_TEXT_CHARS,
    HARD_MAX_TOTAL_CHARS,
    REQUEST_ID_HEADER,
    REQUIRED_DIMENSIONS,
    SPACE_ID_HEADER,
    TOKEN_HEADER,
    WEIGHTS_SHA256_HEADER,
    InputType,
    ModelFingerprint,
    SharedEmbeddingAuthError,
    SharedEmbeddingBusyError,
    SharedEmbeddingConfigError,
    SharedEmbeddingError,
    SharedEmbeddingFingerprintError,
    SharedEmbeddingLimitError,
    SharedEmbeddingUnavailableError,
    SharedEmbeddingValidationError,
    compute_model_fingerprint,
    resolve_token_from_options,
    validate_dimensions,
    validate_loopback_endpoint,
    validate_model_id,
    validate_port,
    validate_request_id,
    validate_sha256,
    validate_space_id,
    validate_token,
    validate_vector_values,
    verify_remote_fingerprint,
)


def _client_logger() -> logging.Logger:
    return logging.getLogger("reme.direct.shared_embedding.client")


def _build_endpoint(endpoint: str | None, host: str, port: int, forbidden_ports: frozenset[int]) -> str:
    if endpoint is not None and str(endpoint).strip():
        normalized, _, _ = validate_loopback_endpoint(endpoint, forbidden_ports=forbidden_ports)
        return normalized
    checked_port = validate_port(port, allow_ephemeral=False, forbidden_ports=forbidden_ports)
    host_clean = str(host or DEFAULT_SHARED_EMBEDDING_HOST).strip().lower()
    host_fmt = f"[{host_clean}]" if ":" in host_clean else host_clean
    normalized, _, _ = validate_loopback_endpoint(f"http://{host_fmt}:{checked_port}", forbidden_ports=forbidden_ports)
    return normalized


@dataclass(frozen=True)
class SharedEmbeddingClientConfig:
    """Validated client configuration bound strictly to the local 0.6B contract."""

    token: str = field(repr=False)
    endpoint: str = f"http://{DEFAULT_SHARED_EMBEDDING_HOST}:{DEFAULT_SHARED_EMBEDDING_PORT}"
    space_id: str = "default"
    model_id: str = DEFAULT_MODEL_ID
    expected_weights_sha256: str = EXPECTED_WEIGHTS_SHA256
    expected_fingerprint: str | None = None
    dimensions: int = REQUIRED_DIMENSIONS
    forbidden_ports: frozenset[int] = DEFAULT_FORBIDDEN_PORTS
    timeout_seconds: float = 30.0
    connect_timeout_seconds: float = 5.0
    max_batch_size: int = 32
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS
    verify_on_first_call: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "token", validate_token(self.token))
        normalized_ep, _, _ = validate_loopback_endpoint(self.endpoint, forbidden_ports=self.forbidden_ports)
        object.__setattr__(self, "endpoint", normalized_ep)
        object.__setattr__(self, "space_id", validate_space_id(self.space_id, default="default"))
        object.__setattr__(self, "model_id", validate_model_id(self.model_id))
        object.__setattr__(
            self,
            "expected_weights_sha256",
            validate_sha256(self.expected_weights_sha256, field_name="expected_weights_sha256"),
        )
        object.__setattr__(self, "dimensions", validate_dimensions(self.dimensions))
        fp = compute_model_fingerprint(
            model_id=self.model_id,
            weights_sha256=self.expected_weights_sha256,
            dimensions=self.dimensions,
        )
        if self.expected_fingerprint is not None:
            pinned = validate_sha256(self.expected_fingerprint, field_name="expected_fingerprint")
            if pinned != fp.digest:
                raise SharedEmbeddingConfigError(
                    "Explicit expected_fingerprint does not match canonical model_id + weights_sha256 contract.",
                )
            object.__setattr__(self, "expected_fingerprint", pinned)
        else:
            object.__setattr__(self, "expected_fingerprint", fp.digest)

        if isinstance(self.timeout_seconds, bool) or float(self.timeout_seconds) <= 0:
            raise SharedEmbeddingConfigError("timeout_seconds must be > 0.")
        if isinstance(self.connect_timeout_seconds, bool) or float(self.connect_timeout_seconds) <= 0:
            raise SharedEmbeddingConfigError("connect_timeout_seconds must be > 0.")
        if isinstance(self.max_batch_size, bool) or not 1 <= int(self.max_batch_size) <= HARD_MAX_BATCH_SIZE:
            raise SharedEmbeddingConfigError(f"max_batch_size must be in [1, {HARD_MAX_BATCH_SIZE}].")
        if isinstance(self.max_text_chars, bool) or not 1 <= int(self.max_text_chars) <= HARD_MAX_TEXT_CHARS:
            raise SharedEmbeddingConfigError(f"max_text_chars must be in [1, {HARD_MAX_TEXT_CHARS}].")
        if isinstance(self.max_total_chars, bool) or not 1 <= int(self.max_total_chars) <= HARD_MAX_TOTAL_CHARS:
            raise SharedEmbeddingConfigError(f"max_total_chars must be in [1, {HARD_MAX_TOTAL_CHARS}].")

    @property
    def fingerprint(self) -> ModelFingerprint:
        return compute_model_fingerprint(
            model_id=self.model_id,
            weights_sha256=self.expected_weights_sha256,
            dimensions=self.dimensions,
        )

    def with_space(self, space_id: str) -> "SharedEmbeddingClientConfig":
        """Return an isolated config copy bound to a different logical space_id."""
        return SharedEmbeddingClientConfig(
            token=self.token,
            endpoint=self.endpoint,
            space_id=validate_space_id(space_id),
            model_id=self.model_id,
            expected_weights_sha256=self.expected_weights_sha256,
            expected_fingerprint=self.expected_fingerprint,
            dimensions=self.dimensions,
            forbidden_ports=self.forbidden_ports,
            timeout_seconds=self.timeout_seconds,
            connect_timeout_seconds=self.connect_timeout_seconds,
            max_batch_size=self.max_batch_size,
            max_text_chars=self.max_text_chars,
            max_total_chars=self.max_total_chars,
            verify_on_first_call=self.verify_on_first_call,
        )

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        space_id: str = "default",
        token: str | None = None,
        token_file: str | Path | None = None,
        endpoint: str | None = None,
        host: str | None = None,
        port: int | None = None,
        **overrides: Any,
    ) -> "SharedEmbeddingClientConfig":
        """Build config strictly from dedicated STENO_SHARED_EMBEDDING_* env vars.

        Intentionally ignores OPENAI_BASE_URL, EMBEDDING_BASE_URL, EMBEDDING_BACKEND,
        and legacy 18883 settings so requests can NEVER silently drift to old 4B.
        """
        src: Mapping[str, str] = os.environ if env is None else env
        resolved_token = resolve_token_from_options(token=token, token_file=token_file, env=dict(src))
        forbidden = frozenset(overrides.pop("forbidden_ports", DEFAULT_FORBIDDEN_PORTS))
        env_url = str(src.get(ENV_SHARED_EMBEDDING_URL, "") or "").strip() or None
        env_host = str(src.get(ENV_SHARED_EMBEDDING_HOST, "") or DEFAULT_SHARED_EMBEDDING_HOST).strip()
        env_port_raw = str(src.get(ENV_SHARED_EMBEDDING_PORT, "") or "").strip()
        resolved_port = port if port is not None else (int(env_port_raw) if env_port_raw else DEFAULT_SHARED_EMBEDDING_PORT)
        resolved_ep = _build_endpoint(
            endpoint if endpoint is not None else env_url,
            host if host is not None else env_host,
            resolved_port,
            forbidden,
        )
        timeout_raw = str(src.get(ENV_SHARED_EMBEDDING_TIMEOUT, "") or "").strip()
        timeout_val = overrides.pop("timeout_seconds", float(timeout_raw) if timeout_raw else 30.0)
        return cls(
            token=resolved_token,
            endpoint=resolved_ep,
            space_id=space_id,
            model_id=overrides.pop("model_id", str(src.get(ENV_SHARED_EMBEDDING_MODEL_ID, "") or DEFAULT_MODEL_ID)),
            expected_weights_sha256=overrides.pop(
                "expected_weights_sha256",
                str(src.get(ENV_SHARED_EMBEDDING_WEIGHTS_SHA256, "") or EXPECTED_WEIGHTS_SHA256),
            ),
            forbidden_ports=forbidden,
            timeout_seconds=timeout_val,
            **overrides,
        )


def _prepare_and_chunk_texts(
    texts: Sequence[Any],
    *,
    max_batch_size: int,
    max_text_chars: int,
    max_total_chars: int,
) -> list[list[str]]:
    """Validate texts and partition into sub-batches honoring batch and total-char caps."""
    if not texts:
        return []
    str_texts: list[str] = []
    for idx, item in enumerate(texts):
        if item is None:
            s = ""
        elif isinstance(item, str):
            s = item
        else:
            s = str(item)
        if len(s) > max_text_chars:
            raise SharedEmbeddingLimitError(
                f"Input text[{idx}] length {len(s)} exceeds client max_text_chars={max_text_chars}.",
                status_code=413,
                error_code="text_too_long",
            )
        str_texts.append(s)

    batches: list[list[str]] = []
    current: list[str] = []
    current_chars = 0
    for text in str_texts:
        tlen = len(text)
        if current and (len(current) >= max_batch_size or current_chars + tlen > max_total_chars):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(text)
        current_chars += tlen
    if current:
        batches.append(current)
    return batches


def _raise_for_http_error(response: httpx.Response, *, context: str) -> None:
    """Translate HTTP error statuses into typed fail-closed errors without leaking input text."""
    status = response.status_code
    err_code = "http_error"
    detail = f"Shared embedding server returned HTTP {status} during {context}."
    try:
        body = response.json()
        if isinstance(body, dict):
            if isinstance(body.get("error_code"), str):
                err_code = body["error_code"]
            if isinstance(body.get("detail"), str):
                detail = body["detail"][:300]
    except Exception:  # noqa: BLE001
        pass

    if status in (401, 403):
        raise SharedEmbeddingAuthError(detail, status_code=status, error_code=err_code)
    if status == 409:
        raise SharedEmbeddingFingerprintError(detail, status_code=status, error_code=err_code)
    if status == 413:
        raise SharedEmbeddingLimitError(detail, status_code=status, error_code=err_code)
    if status == 503 and err_code == "server_busy":
        raise SharedEmbeddingBusyError(detail, status_code=status, error_code=err_code)
    if status >= 500:
        raise SharedEmbeddingUnavailableError(detail, status_code=status, error_code=err_code)
    raise SharedEmbeddingValidationError(detail, status_code=status, error_code=err_code)


def _validate_embed_response(
    response: httpx.Response,
    *,
    expected_fp: ModelFingerprint,
    expected_count: int,
    expected_input_type: InputType,
    expected_space_id: str,
    expected_request_id: str,
) -> list[list[float]]:
    if response.status_code != 200:
        _raise_for_http_error(response, context="embed")
    try:
        payload = response.json()
    except Exception as exc:
        raise SharedEmbeddingValidationError("Shared embedding server returned invalid JSON.") from exc
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        raise SharedEmbeddingValidationError("Shared embedding response missing ok=true.")

    verify_remote_fingerprint(
        payload,
        expected_fp,
        header_fingerprint=response.headers.get(FINGERPRINT_HEADER),
        header_weights_sha256=response.headers.get(WEIGHTS_SHA256_HEADER),
    )

    if payload.get("input_type") != expected_input_type:
        raise SharedEmbeddingValidationError(
            f"Response input_type mismatch: got {payload.get('input_type')!r}, expected {expected_input_type!r}.",
        )
    if payload.get("space_id") != expected_space_id:
        raise SharedEmbeddingValidationError(
            f"Response space_id mismatch: got {payload.get('space_id')!r}, expected {expected_space_id!r}.",
        )
    if payload.get("request_id") != expected_request_id:
        raise SharedEmbeddingValidationError(
            f"Response request_id mismatch: got {payload.get('request_id')!r}, expected {expected_request_id!r}.",
        )

    return validate_vector_values(
        payload.get("embeddings"),
        expected_count=expected_count,
        expected_dimensions=REQUIRED_DIMENSIONS,
    )


def _validate_health_response(response: httpx.Response, *, expected_fp: ModelFingerprint) -> dict[str, Any]:
    if response.status_code != 200:
        _raise_for_http_error(response, context="health")
    try:
        payload = response.json()
    except Exception as exc:
        raise SharedEmbeddingValidationError("Shared embedding /health returned invalid JSON.") from exc
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        raise SharedEmbeddingUnavailableError("Shared embedding server reported unhealthy status.")
    verify_remote_fingerprint(
        payload,
        expected_fp,
        header_fingerprint=response.headers.get(FINGERPRINT_HEADER),
        header_weights_sha256=response.headers.get(WEIGHTS_SHA256_HEADER),
    )
    return payload


class SharedEmbeddingClient:
    """Async loopback client for the shared local 0.6B embedding service."""

    def __init__(
        self,
        config: SharedEmbeddingClientConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self._expected_fp = config.fingerprint
        self._logger = logger or _client_logger()
        self._transport = transport
        self._http: httpx.AsyncClient | None = None
        self._verified = False

    @property
    def fingerprint(self) -> ModelFingerprint:
        return self._expected_fp

    @property
    def space_id(self) -> str:
        return self.config.space_id

    @property
    def is_verified(self) -> bool:
        return self._verified

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            timeout = httpx.Timeout(
                timeout=self.config.timeout_seconds,
                connect=self.config.connect_timeout_seconds,
            )
            self._http = httpx.AsyncClient(
                base_url=self.config.endpoint,
                timeout=timeout,
                trust_env=False,
                follow_redirects=False,
                transport=self._transport,
            )
        return self._http

    def _headers(self, *, space_id: str, request_id: str | None = None) -> dict[str, str]:
        headers = {
            TOKEN_HEADER: self.config.token,
            EXPECTED_FINGERPRINT_HEADER: self._expected_fp.digest,
            SPACE_ID_HEADER: space_id,
        }
        if request_id:
            headers[REQUEST_ID_HEADER] = request_id
        return headers

    async def verify_server(self) -> dict[str, Any]:
        """Verify reachability, auth, and exact 0.6B model fingerprint via GET /health."""
        http = self._get_http()
        try:
            response = await http.get("/health", headers=self._headers(space_id=self.config.space_id))
        except (httpx.TransportError, OSError, TimeoutError) as exc:
            self._verified = False
            raise SharedEmbeddingUnavailableError(
                f"Shared local 0.6B embedding service unreachable at {self.config.endpoint} "
                f"({type(exc).__name__}); refusing silent fallback to 4B.",
            ) from exc
        payload = _validate_health_response(response, expected_fp=self._expected_fp)
        self._verified = True
        return payload

    async def embed_texts(
        self,
        texts: Sequence[Any],
        *,
        is_query: bool = False,
        batch_size: int | None = None,
        space_id: str | None = None,
        request_id: str | None = None,
        dimensions: int = REQUIRED_DIMENSIONS,
    ) -> list[list[float]]:
        """Encode texts in sub-batches against the shared 0.6B server (fail-closed)."""
        validate_dimensions(dimensions)
        eff_space = validate_space_id(space_id, default=self.config.space_id)
        base_req_id = validate_request_id(request_id)
        eff_batch = self.config.max_batch_size if batch_size is None else int(batch_size)
        if eff_batch <= 0 or eff_batch > DEFAULT_MAX_BATCH_SIZE:
            eff_batch = min(max(1, eff_batch), self.config.max_batch_size)
        if not texts:
            return []

        if self.config.verify_on_first_call and not self._verified:
            await self.verify_server()

        input_type: InputType = "query" if is_query else "document"
        batches = _prepare_and_chunk_texts(
            texts,
            max_batch_size=min(eff_batch, self.config.max_batch_size),
            max_text_chars=self.config.max_text_chars,
            max_total_chars=self.config.max_total_chars,
        )
        http = self._get_http()
        all_vectors: list[list[float]] = []

        for part_idx, batch in enumerate(batches):
            req_id = (
                f"{base_req_id}-b{part_idx}"
                if (base_req_id and len(batches) > 1)
                else (base_req_id or f"req_{secrets.token_hex(6)}")
            )
            body = {
                "texts": batch,
                "input_type": input_type,
                "dimensions": REQUIRED_DIMENSIONS,
                "space_id": eff_space,
                "request_id": req_id,
                "expected_fingerprint": self._expected_fp.digest,
                "expected_weights_sha256": self._expected_fp.weights_sha256,
            }
            started = time.monotonic()
            try:
                response = await http.post(
                    "/v1/embed",
                    json=body,
                    headers=self._headers(space_id=eff_space, request_id=req_id),
                )
            except (httpx.TransportError, OSError, TimeoutError) as exc:
                self._verified = False
                self._logger.error(
                    "shared_embedding_client_unavailable request_id=%s space_id=%s input_type=%s "
                    "batch_size=%d error_type=%s",
                    req_id,
                    eff_space,
                    input_type,
                    len(batch),
                    type(exc).__name__,
                )
                raise SharedEmbeddingUnavailableError(
                    f"Shared local 0.6B embedding service unreachable at {self.config.endpoint} "
                    f"({type(exc).__name__}); refusing silent fallback to 4B.",
                ) from exc

            vectors = _validate_embed_response(
                response,
                expected_fp=self._expected_fp,
                expected_count=len(batch),
                expected_input_type=input_type,
                expected_space_id=eff_space,
                expected_request_id=req_id,
            )
            self._verified = True
            elapsed_ms = round((time.monotonic() - started) * 1000.0, 2)
            self._logger.debug(
                "shared_embedding_client_ok request_id=%s space_id=%s input_type=%s batch_size=%d elapsed_ms=%.2f",
                req_id,
                eff_space,
                input_type,
                len(batch),
                elapsed_ms,
            )
            all_vectors.extend(vectors)
        return all_vectors

    async def embed_query(
        self,
        query: str,
        *,
        space_id: str | None = None,
        request_id: str | None = None,
    ) -> list[float]:
        """Encode a single query with QUERY_INSTRUCT applied once on the server."""
        vectors = await self.embed_texts([query], is_query=True, space_id=space_id, request_id=request_id)
        return vectors[0]

    async def embed_queries(
        self,
        queries: Sequence[str],
        *,
        batch_size: int | None = None,
        space_id: str | None = None,
        request_id: str | None = None,
    ) -> list[list[float]]:
        """Encode multiple queries with QUERY_INSTRUCT applied once each."""
        return await self.embed_texts(
            queries,
            is_query=True,
            batch_size=batch_size,
            space_id=space_id,
            request_id=request_id,
        )

    async def embed_documents(
        self,
        documents: Sequence[str],
        *,
        batch_size: int | None = None,
        space_id: str | None = None,
        request_id: str | None = None,
    ) -> list[list[float]]:
        """Encode documents with NO query prefix (incremental writes & shadow index builds)."""
        return await self.embed_texts(
            documents,
            is_query=False,
            batch_size=batch_size,
            space_id=space_id,
            request_id=request_id,
        )

    async def embed_documents_numpy(
        self,
        documents: Sequence[str],
        *,
        batch_size: int | None = None,
        space_id: str | None = None,
        request_id: str | None = None,
    ) -> np.ndarray:
        """Encode documents directly into a contiguous float32 array of shape (N, 1024)."""
        if not documents:
            return np.empty((0, REQUIRED_DIMENSIONS), dtype=np.float32)
        vectors = await self.embed_documents(
            documents,
            batch_size=batch_size,
            space_id=space_id,
            request_id=request_id,
        )
        return np.asarray(vectors, dtype=np.float32)

    async def embed_query_numpy(
        self,
        query: str,
        *,
        space_id: str | None = None,
        request_id: str | None = None,
    ) -> np.ndarray:
        """Encode one query into a float32 array of shape (1024,)."""
        vec = await self.embed_query(query, space_id=space_id, request_id=request_id)
        return np.asarray(vec, dtype=np.float32)

    async def aclose(self) -> None:
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
        self._http = None

    async def __aenter__(self) -> "SharedEmbeddingClient":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.aclose()


class SyncSharedEmbeddingClient:
    """Synchronous loopback client ideal for offline shadow batch index builders (vector_migration)."""

    def __init__(
        self,
        config: SharedEmbeddingClientConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self._expected_fp = config.fingerprint
        self._logger = logger or _client_logger()
        self._transport = transport
        self._http: httpx.Client | None = None
        self._verified = False

    @property
    def fingerprint(self) -> ModelFingerprint:
        return self._expected_fp

    @property
    def space_id(self) -> str:
        return self.config.space_id

    @property
    def is_verified(self) -> bool:
        return self._verified

    def _get_http(self) -> httpx.Client:
        if self._http is None or self._http.is_closed:
            timeout = httpx.Timeout(
                timeout=self.config.timeout_seconds,
                connect=self.config.connect_timeout_seconds,
            )
            self._http = httpx.Client(
                base_url=self.config.endpoint,
                timeout=timeout,
                trust_env=False,
                follow_redirects=False,
                transport=self._transport,
            )
        return self._http

    def _headers(self, *, space_id: str, request_id: str | None = None) -> dict[str, str]:
        headers = {
            TOKEN_HEADER: self.config.token,
            EXPECTED_FINGERPRINT_HEADER: self._expected_fp.digest,
            SPACE_ID_HEADER: space_id,
        }
        if request_id:
            headers[REQUEST_ID_HEADER] = request_id
        return headers

    def verify_server(self) -> dict[str, Any]:
        """Verify reachability, auth, and exact 0.6B model fingerprint via GET /health."""
        http = self._get_http()
        try:
            response = http.get("/health", headers=self._headers(space_id=self.config.space_id))
        except (httpx.TransportError, OSError, TimeoutError) as exc:
            self._verified = False
            raise SharedEmbeddingUnavailableError(
                f"Shared local 0.6B embedding service unreachable at {self.config.endpoint} "
                f"({type(exc).__name__}); refusing silent fallback to 4B.",
            ) from exc
        payload = _validate_health_response(response, expected_fp=self._expected_fp)
        self._verified = True
        return payload

    def embed_texts(
        self,
        texts: Sequence[Any],
        *,
        is_query: bool = False,
        batch_size: int | None = None,
        space_id: str | None = None,
        request_id: str | None = None,
        dimensions: int = REQUIRED_DIMENSIONS,
    ) -> list[list[float]]:
        """Synchronously encode texts in sub-batches against the shared 0.6B server."""
        validate_dimensions(dimensions)
        eff_space = validate_space_id(space_id, default=self.config.space_id)
        base_req_id = validate_request_id(request_id)
        eff_batch = self.config.max_batch_size if batch_size is None else int(batch_size)
        if eff_batch <= 0 or eff_batch > DEFAULT_MAX_BATCH_SIZE:
            eff_batch = min(max(1, eff_batch), self.config.max_batch_size)
        if not texts:
            return []

        if self.config.verify_on_first_call and not self._verified:
            self.verify_server()

        input_type: InputType = "query" if is_query else "document"
        batches = _prepare_and_chunk_texts(
            texts,
            max_batch_size=min(eff_batch, self.config.max_batch_size),
            max_text_chars=self.config.max_text_chars,
            max_total_chars=self.config.max_total_chars,
        )
        http = self._get_http()
        all_vectors: list[list[float]] = []

        for part_idx, batch in enumerate(batches):
            req_id = (
                f"{base_req_id}-b{part_idx}"
                if (base_req_id and len(batches) > 1)
                else (base_req_id or f"req_{secrets.token_hex(6)}")
            )
            body = {
                "texts": batch,
                "input_type": input_type,
                "dimensions": REQUIRED_DIMENSIONS,
                "space_id": eff_space,
                "request_id": req_id,
                "expected_fingerprint": self._expected_fp.digest,
                "expected_weights_sha256": self._expected_fp.weights_sha256,
            }
            try:
                response = http.post(
                    "/v1/embed",
                    json=body,
                    headers=self._headers(space_id=eff_space, request_id=req_id),
                )
            except (httpx.TransportError, OSError, TimeoutError) as exc:
                self._verified = False
                self._logger.error(
                    "shared_embedding_sync_client_unavailable request_id=%s space_id=%s input_type=%s "
                    "batch_size=%d error_type=%s",
                    req_id,
                    eff_space,
                    input_type,
                    len(batch),
                    type(exc).__name__,
                )
                raise SharedEmbeddingUnavailableError(
                    f"Shared local 0.6B embedding service unreachable at {self.config.endpoint} "
                    f"({type(exc).__name__}); refusing silent fallback to 4B.",
                ) from exc

            vectors = _validate_embed_response(
                response,
                expected_fp=self._expected_fp,
                expected_count=len(batch),
                expected_input_type=input_type,
                expected_space_id=eff_space,
                expected_request_id=req_id,
            )
            self._verified = True
            all_vectors.extend(vectors)
        return all_vectors

    def embed_query(
        self,
        query: str,
        *,
        space_id: str | None = None,
        request_id: str | None = None,
    ) -> list[float]:
        return self.embed_texts([query], is_query=True, space_id=space_id, request_id=request_id)[0]

    def embed_queries(
        self,
        queries: Sequence[str],
        *,
        batch_size: int | None = None,
        space_id: str | None = None,
        request_id: str | None = None,
    ) -> list[list[float]]:
        return self.embed_texts(
            queries,
            is_query=True,
            batch_size=batch_size,
            space_id=space_id,
            request_id=request_id,
        )

    def embed_documents(
        self,
        documents: Sequence[str],
        *,
        batch_size: int | None = None,
        space_id: str | None = None,
        request_id: str | None = None,
    ) -> list[list[float]]:
        return self.embed_texts(
            documents,
            is_query=False,
            batch_size=batch_size,
            space_id=space_id,
            request_id=request_id,
        )

    def embed_documents_numpy(
        self,
        documents: Sequence[str],
        *,
        batch_size: int | None = None,
        space_id: str | None = None,
        request_id: str | None = None,
    ) -> np.ndarray:
        if not documents:
            return np.empty((0, REQUIRED_DIMENSIONS), dtype=np.float32)
        vectors = self.embed_documents(
            documents,
            batch_size=batch_size,
            space_id=space_id,
            request_id=request_id,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query_numpy(
        self,
        query: str,
        *,
        space_id: str | None = None,
        request_id: str | None = None,
    ) -> np.ndarray:
        return np.asarray(self.embed_query(query, space_id=space_id, request_id=request_id), dtype=np.float32)

    def close(self) -> None:
        if self._http is not None and not self._http.is_closed:
            self._http.close()
        self._http = None

    def __enter__(self) -> "SyncSharedEmbeddingClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
