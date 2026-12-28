"""Loopback-only shared 0.6B embedding HTTP server for multi-space Steno 3.4.1 deployments.

Security & isolation invariants:
- Binds ONLY to loopback (``127.0.0.1`` or ``::1``) on a configurable independent port
  (legacy 4B port 18883 is rejected).
- Validates client peer address, ``Host`` header (DNS-rebinding defense), absence of
  browser ``Origin`` header, and constant-time shared access token on every endpoint.
- Strictly enforces HTTP body byte limits (including streaming/chunked bodies), batch size,
  per-text char limits, total char limits, concurrency cap, and fixed 1024 dimensions
  (512 bypass is rejected with HTTP 400).
- Completely stateless across the 5 spaces: NEVER caches texts or vectors across requests;
  tracks ONLY numeric per-space counters.
- NEVER logs input texts, embeddings, or access tokens.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

from .contract import (
    DEFAULT_FORBIDDEN_PORTS,
    DEFAULT_MAX_BATCH_SIZE,
    DEFAULT_MAX_CONCURRENT_REQUESTS,
    DEFAULT_MAX_REQUEST_BYTES,
    DEFAULT_MAX_TEXT_CHARS,
    DEFAULT_MAX_TOTAL_CHARS,
    DEFAULT_MODEL_DIR,
    DEFAULT_MODEL_ID,
    DEFAULT_SHARED_EMBEDDING_HOST,
    DEFAULT_SHARED_EMBEDDING_PORT,
    ENV_SHARED_EMBEDDING_HOST,
    ENV_SHARED_EMBEDDING_MODEL_DIR,
    ENV_SHARED_EMBEDDING_MODEL_ID,
    ENV_SHARED_EMBEDDING_PORT,
    ENV_SHARED_EMBEDDING_WEIGHTS_SHA256,
    EXPECTED_FINGERPRINT_HEADER,
    EXPECTED_WEIGHTS_SHA256,
    FINGERPRINT_HEADER,
    HARD_MAX_BATCH_SIZE,
    HARD_MAX_REQUEST_BYTES,
    HARD_MAX_TEXT_CHARS,
    HARD_MAX_TOTAL_CHARS,
    LOOPBACK_CLIENT_HOSTS,
    REQUIRED_DIMENSIONS,
    TOKEN_HEADER,
    WEIGHTS_SHA256_HEADER,
    SharedEmbeddingConfigError,
    SharedEmbeddingError,
    SharedEmbeddingLimitError,
    resolve_model_dir,
    resolve_token_from_options,
    validate_bind_host,
    validate_dimensions,
    validate_input_type,
    validate_model_id,
    validate_port,
    validate_request_id,
    validate_sha256,
    validate_space_id,
    validate_token,
    validate_vector_values,
)
from .engine import EmbeddingEngine, LocalHFCPUFP32Engine

_ALLOWED_EMBED_BODY_KEYS: frozenset[str] = frozenset(
    {
        "texts",
        "input_type",
        "dimensions",
        "space_id",
        "request_id",
        "expected_fingerprint",
        "expected_weights_sha256",
    },
)
_LOOPBACK_PEER_IPS: frozenset[str] = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})


def _default_logger() -> logging.Logger:
    logger = logging.getLogger("reme.direct.shared_embedding.server")
    return logger


def _parse_host_header(raw_host: str | None) -> str | None:
    if not raw_host:
        return None
    cleaned = raw_host.strip()
    if not cleaned or any(ch in cleaned for ch in (" ", "\t", "\r", "\n", "/", "\\", "@")):
        return None
    try:
        parsed = urlsplit(f"http://{cleaned}")
    except ValueError:
        return None
    return (parsed.hostname or "").lower() or None


def _extract_presented_token(request: Request) -> str | None:
    header_token = request.headers.get(TOKEN_HEADER)
    if header_token:
        return header_token.strip()
    auth = request.headers.get("authorization")
    if auth:
        parts = auth.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    return None


@dataclass(frozen=True)
class SharedEmbeddingServerConfig:
    """Validated configuration for the single-process local shared 0.6B inference server."""

    token: str = field(repr=False)
    host: str = DEFAULT_SHARED_EMBEDDING_HOST
    port: int = DEFAULT_SHARED_EMBEDDING_PORT
    model_dir: str = DEFAULT_MODEL_DIR
    model_id: str = DEFAULT_MODEL_ID
    expected_weights_sha256: str = EXPECTED_WEIGHTS_SHA256
    dimensions: int = REQUIRED_DIMENSIONS
    forbidden_ports: frozenset[int] = DEFAULT_FORBIDDEN_PORTS
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS
    max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS
    allowed_spaces: frozenset[str] | None = None
    cpu_threads: int | None = None
    preload_model: bool = True
    allow_asgi_test_client: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "token", validate_token(self.token))
        object.__setattr__(self, "host", validate_bind_host(self.host))
        object.__setattr__(
            self,
            "port",
            validate_port(self.port, allow_ephemeral=True, forbidden_ports=self.forbidden_ports),
        )
        object.__setattr__(self, "model_id", validate_model_id(self.model_id))
        object.__setattr__(
            self,
            "expected_weights_sha256",
            validate_sha256(self.expected_weights_sha256, field_name="expected_weights_sha256"),
        )
        object.__setattr__(self, "dimensions", validate_dimensions(self.dimensions))
        self._validate_positive_bound("max_request_bytes", self.max_request_bytes, HARD_MAX_REQUEST_BYTES)
        self._validate_positive_bound("max_batch_size", self.max_batch_size, HARD_MAX_BATCH_SIZE)
        self._validate_positive_bound("max_text_chars", self.max_text_chars, HARD_MAX_TEXT_CHARS)
        self._validate_positive_bound("max_total_chars", self.max_total_chars, HARD_MAX_TOTAL_CHARS)
        self._validate_positive_bound("max_concurrent_requests", self.max_concurrent_requests, 128)
        if self.allowed_spaces is not None:
            normalized_spaces = frozenset(validate_space_id(s) for s in self.allowed_spaces)
            if not normalized_spaces:
                raise SharedEmbeddingConfigError("allowed_spaces cannot be empty when specified.")
            object.__setattr__(self, "allowed_spaces", normalized_spaces)
        if self.cpu_threads is not None and (isinstance(self.cpu_threads, bool) or int(self.cpu_threads) <= 0):
            raise SharedEmbeddingConfigError("cpu_threads must be a positive integer when set.")

    @staticmethod
    def _validate_positive_bound(name: str, value: Any, hard_max: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value > hard_max:
            raise SharedEmbeddingConfigError(f"{name} must be an integer in [1, {hard_max}], got {value!r}.")

    @classmethod
    def from_env(
        cls,
        env: dict[str, str] | os._Environ[str] | None = None,
        *,
        token: str | None = None,
        token_file: str | Path | None = None,
        **overrides: Any,
    ) -> "SharedEmbeddingServerConfig":
        src = os.environ if env is None else env
        resolved_token = resolve_token_from_options(token=token, token_file=token_file, env=src)
        raw_port = overrides.pop("port", None)
        if raw_port is None:
            env_port = str(src.get(ENV_SHARED_EMBEDDING_PORT, "") or "").strip()
            raw_port = int(env_port) if env_port else DEFAULT_SHARED_EMBEDDING_PORT
        return cls(
            token=resolved_token,
            host=overrides.pop("host", str(src.get(ENV_SHARED_EMBEDDING_HOST, "") or DEFAULT_SHARED_EMBEDDING_HOST)),
            port=int(raw_port),
            model_dir=resolve_model_dir(overrides.pop("model_dir", None), env=src),
            model_id=overrides.pop("model_id", str(src.get(ENV_SHARED_EMBEDDING_MODEL_ID, "") or DEFAULT_MODEL_ID)),
            expected_weights_sha256=overrides.pop(
                "expected_weights_sha256",
                str(src.get(ENV_SHARED_EMBEDDING_WEIGHTS_SHA256, "") or EXPECTED_WEIGHTS_SHA256),
            ),
            **overrides,
        )


class SpaceStatsTracker:
    """Thread-safe numeric-only per-space observability counters (NEVER stores text or vectors)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spaces: dict[str, dict[str, int]] = {}

    def record_success(self, space_id: str, input_type: str, vector_count: int) -> None:
        with self._lock:
            entry = self._spaces.setdefault(
                space_id,
                {"requests": 0, "query_requests": 0, "document_requests": 0, "vectors": 0, "errors": 0},
            )
            entry["requests"] += 1
            if input_type == "query":
                entry["query_requests"] += 1
            else:
                entry["document_requests"] += 1
            entry["vectors"] += int(vector_count)

    def record_error(self, space_id: str) -> None:
        with self._lock:
            entry = self._spaces.setdefault(
                space_id,
                {"requests": 0, "query_requests": 0, "document_requests": 0, "vectors": 0, "errors": 0},
            )
            entry["errors"] += 1

    def snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {k: dict(v) for k, v in sorted(self._spaces.items())}


def _error_response(
    *,
    status_code: int,
    error_code: str,
    detail: str,
    fingerprint_digest: str,
    weights_sha256: str,
    request_id: str | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {
        "ok": False,
        "error_code": error_code,
        "detail": detail,
    }
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(
        status_code=status_code,
        content=body,
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            FINGERPRINT_HEADER: fingerprint_digest,
            WEIGHTS_SHA256_HEADER: weights_sha256,
        },
    )


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Read HTTP request body while enforcing a hard byte limit (defends chunked requests too)."""
    raw_len = request.headers.get("content-length")
    if raw_len is not None:
        try:
            declared = int(raw_len.strip())
        except ValueError as exc:
            raise SharedEmbeddingError("Invalid Content-Length header.", status_code=400, error_code="bad_request") from exc
        if declared < 0:
            raise SharedEmbeddingError("Negative Content-Length header.", status_code=400, error_code="bad_request")
        if declared > max_bytes:
            raise SharedEmbeddingLimitError(
                f"Request body exceeds limit of {max_bytes} bytes.",
                status_code=413,
                error_code="payload_too_large",
            )

    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            raise SharedEmbeddingLimitError(
                f"Request body exceeds limit of {max_bytes} bytes.",
                status_code=413,
                error_code="payload_too_large",
            )
        buf.extend(chunk)
    return bytes(buf)


def create_shared_embedding_asgi_app(
    config: SharedEmbeddingServerConfig,
    *,
    engine: EmbeddingEngine | None = None,
    logger: logging.Logger | None = None,
) -> FastAPI:
    """Build the FastAPI/ASGI application for the loopback shared 0.6B embedding server."""
    log = logger or _default_logger()
    active_engine: EmbeddingEngine = engine or LocalHFCPUFP32Engine(
        model_dir=config.model_dir,
        model_id=config.model_id,
        expected_weights_sha256=config.expected_weights_sha256,
        dimensions=config.dimensions,
        cpu_threads=config.cpu_threads,
    )
    fp = active_engine.fingerprint
    stats = SpaceStatsTracker()
    concurrency_lock = asyncio.Lock()
    active_counter = {"inflight": 0}
    started_at = time.monotonic()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if config.preload_model:
            await asyncio.to_thread(active_engine.load)
            log.info(
                "shared_embedding_ready model_id=%s dimensions=%d device=%s dtype=%s fingerprint=%s",
                fp.model_id,
                fp.dimensions,
                fp.device,
                fp.dtype,
                fp.digest[:16],
            )
        try:
            yield
        finally:
            await asyncio.to_thread(active_engine.close)
            log.info("shared_embedding_closed model_id=%s", fp.model_id)

    app = FastAPI(
        title="Steno Shared 0.6B Local Embedding Service",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    def _check_access(request: Request) -> JSONResponse | None:
        # 1. Loopback peer IP check
        client_host = (request.client.host if request.client else "") or ""
        allowed_peers = set(_LOOPBACK_PEER_IPS)
        if config.allow_asgi_test_client:
            allowed_peers.add("testclient")
        if client_host.lower() not in allowed_peers:
            log.warning("shared_embedding_reject reason=non_loopback_peer")
            return _error_response(
                status_code=403,
                error_code="forbidden_peer",
                detail="Loopback peer address required.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
            )

        # 2. Host header check (DNS rebinding protection)
        host_name = _parse_host_header(request.headers.get("host"))
        allowed_hosts = set(LOOPBACK_CLIENT_HOSTS)
        if config.allow_asgi_test_client:
            allowed_hosts.add("testserver")
        if host_name not in allowed_hosts:
            log.warning("shared_embedding_reject reason=invalid_host_header")
            return _error_response(
                status_code=403,
                error_code="forbidden_host",
                detail="Loopback Host header required.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
            )

        # 3. Reject browser cross-origin requests
        if request.headers.get("origin") is not None:
            log.warning("shared_embedding_reject reason=browser_origin_blocked")
            return _error_response(
                status_code=403,
                error_code="forbidden_origin",
                detail="Browser Origin header is not permitted.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
            )

        # 4. Constant-time shared secret token auth
        presented = _extract_presented_token(request)
        if not presented or not hmac.compare_digest(presented, config.token):
            log.warning("shared_embedding_reject reason=unauthorized")
            return _error_response(
                status_code=401,
                error_code="unauthorized",
                detail="Valid local access token required.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
            )
        return None

    def _base_headers() -> dict[str, str]:
        return {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            FINGERPRINT_HEADER: fp.digest,
            WEIGHTS_SHA256_HEADER: fp.weights_sha256,
        }

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        denied = _check_access(request)
        if denied is not None:
            return denied
        payload = {
            "ok": True,
            "engine_loaded": bool(active_engine.is_loaded),
            "uptime_seconds": round(max(0.0, time.monotonic() - started_at), 3),
            **fp.to_metadata(),
            "limits": {
                "max_request_bytes": config.max_request_bytes,
                "max_batch_size": config.max_batch_size,
                "max_text_chars": config.max_text_chars,
                "max_total_chars": config.max_total_chars,
                "max_concurrent_requests": config.max_concurrent_requests,
            },
            "space_stats": stats.snapshot(),
        }
        return JSONResponse(status_code=200, content=payload, headers=_base_headers())

    @app.post("/v1/embed")
    async def embed(request: Request) -> JSONResponse:
        denied = _check_access(request)
        if denied is not None:
            return denied

        req_started = time.monotonic()
        space_id = "default"
        request_id: str | None = None

        content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            return _error_response(
                status_code=415,
                error_code="unsupported_media_type",
                detail="Content-Type must be application/json.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
            )

        try:
            raw_body = await _read_bounded_body(request, config.max_request_bytes)
        except SharedEmbeddingError as exc:
            log.warning(
                "shared_embedding_reject reason=%s status=%d",
                exc.error_code,
                exc.status_code or 413,
            )
            return _error_response(
                status_code=exc.status_code or 413,
                error_code=exc.error_code,
                detail=str(exc),
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
            )

        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            log.warning("shared_embedding_reject reason=invalid_json body_bytes=%d", len(raw_body))
            return _error_response(
                status_code=400,
                error_code="invalid_json",
                detail="Request body must be valid UTF-8 JSON.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
            )

        if not isinstance(data, dict):
            return _error_response(
                status_code=400,
                error_code="invalid_payload",
                detail="Request JSON root must be an object.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
            )

        unknown_keys = sorted(set(data.keys()) - _ALLOWED_EMBED_BODY_KEYS)
        if unknown_keys:
            return _error_response(
                status_code=400,
                error_code="unknown_fields",
                detail=f"Unsupported request fields: {', '.join(unknown_keys[:8])}.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
            )

        # Validate space_id and request_id (strict allowlist regex; safe to log).
        try:
            space_id = validate_space_id(data.get("space_id"), default="default")
            request_id = validate_request_id(data.get("request_id")) or f"req_{secrets.token_hex(6)}"
        except SharedEmbeddingError as exc:
            log.warning("shared_embedding_reject reason=invalid_metadata error_code=%s", exc.error_code)
            return _error_response(
                status_code=400,
                error_code=exc.error_code,
                detail=str(exc),
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
            )

        if config.allowed_spaces is not None and space_id not in config.allowed_spaces:
            stats.record_error(space_id)
            log.warning(
                "shared_embedding_reject reason=space_not_allowed request_id=%s space_id=%s",
                request_id,
                space_id,
            )
            return _error_response(
                status_code=403,
                error_code="space_not_allowed",
                detail="Requested space_id is not authorized for this shared service.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
                request_id=request_id,
            )

        # Enforce 1024-d contract (512 bypass strictly forbidden).
        req_dims = data.get("dimensions", REQUIRED_DIMENSIONS)
        try:
            validate_dimensions(req_dims)
        except SharedEmbeddingError as exc:
            stats.record_error(space_id)
            log.warning(
                "shared_embedding_reject reason=invalid_dimensions request_id=%s space_id=%s",
                request_id,
                space_id,
            )
            return _error_response(
                status_code=400,
                error_code="invalid_dimensions",
                detail=str(exc),
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
                request_id=request_id,
            )

        # Enforce explicit query vs document role.
        try:
            input_type = validate_input_type(data.get("input_type"))
        except SharedEmbeddingError as exc:
            stats.record_error(space_id)
            log.warning(
                "shared_embedding_reject reason=invalid_input_type request_id=%s space_id=%s",
                request_id,
                space_id,
            )
            return _error_response(
                status_code=400,
                error_code="invalid_input_type",
                detail=str(exc),
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
                request_id=request_id,
            )

        # Enforce client-asserted model fingerprint & weights SHA-256 (defense-in-depth).
        expected_fp = data.get("expected_fingerprint") or request.headers.get(EXPECTED_FINGERPRINT_HEADER)
        if expected_fp is not None:
            if not isinstance(expected_fp, str) or expected_fp.strip().lower() != fp.digest:
                stats.record_error(space_id)
                log.warning(
                    "shared_embedding_reject reason=fingerprint_mismatch request_id=%s space_id=%s",
                    request_id,
                    space_id,
                )
                return _error_response(
                    status_code=409,
                    error_code="fingerprint_mismatch",
                    detail="Client expected_fingerprint does not match active 0.6B model fingerprint.",
                    fingerprint_digest=fp.digest,
                    weights_sha256=fp.weights_sha256,
                    request_id=request_id,
                )

        expected_sha = data.get("expected_weights_sha256")
        if expected_sha is not None:
            if not isinstance(expected_sha, str) or expected_sha.strip().lower() != fp.weights_sha256:
                stats.record_error(space_id)
                log.warning(
                    "shared_embedding_reject reason=weights_sha256_mismatch request_id=%s space_id=%s",
                    request_id,
                    space_id,
                )
                return _error_response(
                    status_code=409,
                    error_code="weights_sha256_mismatch",
                    detail="Client expected_weights_sha256 does not match active 0.6B weights.",
                    fingerprint_digest=fp.digest,
                    weights_sha256=fp.weights_sha256,
                    request_id=request_id,
                )

        # Validate texts without ever including text content in logs or error messages!
        texts = data.get("texts")
        if not isinstance(texts, list) or len(texts) == 0:
            stats.record_error(space_id)
            return _error_response(
                status_code=400,
                error_code="invalid_texts",
                detail="Field 'texts' must be a non-empty list of strings.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
                request_id=request_id,
            )
        if len(texts) > config.max_batch_size:
            stats.record_error(space_id)
            log.warning(
                "shared_embedding_reject reason=batch_too_large request_id=%s space_id=%s batch_size=%d limit=%d",
                request_id,
                space_id,
                len(texts),
                config.max_batch_size,
            )
            return _error_response(
                status_code=413,
                error_code="batch_too_large",
                detail=f"Batch size {len(texts)} exceeds maximum allowed {config.max_batch_size}.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
                request_id=request_id,
            )

        total_chars = 0
        for idx, item in enumerate(texts):
            if not isinstance(item, str):
                stats.record_error(space_id)
                return _error_response(
                    status_code=400,
                    error_code="invalid_text_item",
                    detail=f"texts[{idx}] must be a string.",
                    fingerprint_digest=fp.digest,
                    weights_sha256=fp.weights_sha256,
                    request_id=request_id,
                )
            item_len = len(item)
            if item_len > config.max_text_chars:
                stats.record_error(space_id)
                log.warning(
                    "shared_embedding_reject reason=text_too_long request_id=%s space_id=%s index=%d chars=%d limit=%d",
                    request_id,
                    space_id,
                    idx,
                    item_len,
                    config.max_text_chars,
                )
                return _error_response(
                    status_code=413,
                    error_code="text_too_long",
                    detail=f"texts[{idx}] length {item_len} exceeds maximum allowed {config.max_text_chars} chars.",
                    fingerprint_digest=fp.digest,
                    weights_sha256=fp.weights_sha256,
                    request_id=request_id,
                )
            total_chars += item_len

        if total_chars > config.max_total_chars:
            stats.record_error(space_id)
            log.warning(
                "shared_embedding_reject reason=total_chars_exceeded request_id=%s space_id=%s total_chars=%d limit=%d",
                request_id,
                space_id,
                total_chars,
                config.max_total_chars,
            )
            return _error_response(
                status_code=413,
                error_code="total_chars_exceeded",
                detail=f"Total character count {total_chars} exceeds maximum allowed {config.max_total_chars}.",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
                request_id=request_id,
            )

        # Bounded concurrency admission (fail fast 503 rather than queuing unbounded texts in RAM).
        async with concurrency_lock:
            if active_counter["inflight"] >= config.max_concurrent_requests:
                stats.record_error(space_id)
                log.warning(
                    "shared_embedding_reject reason=server_busy request_id=%s space_id=%s inflight=%d",
                    request_id,
                    space_id,
                    active_counter["inflight"],
                )
                return _error_response(
                    status_code=503,
                    error_code="server_busy",
                    detail="Shared embedding server concurrency limit reached; retry later.",
                    fingerprint_digest=fp.digest,
                    weights_sha256=fp.weights_sha256,
                    request_id=request_id,
                )
            active_counter["inflight"] += 1

        try:
            vectors = await asyncio.to_thread(active_engine.encode, texts, is_query=(input_type == "query"))
            validated = validate_vector_values(
                vectors,
                expected_count=len(texts),
                expected_dimensions=REQUIRED_DIMENSIONS,
            )
        except Exception as exc:  # noqa: BLE001
            stats.record_error(space_id)
            elapsed_ms = round((time.monotonic() - req_started) * 1000.0, 2)
            # NEVER log exception string if it could contain text; log only type + safe metadata!
            log.error(
                "shared_embedding_encode_error request_id=%s space_id=%s input_type=%s "
                "batch_size=%d total_chars=%d elapsed_ms=%.2f error_type=%s",
                request_id,
                space_id,
                input_type,
                len(texts),
                total_chars,
                elapsed_ms,
                type(exc).__name__,
            )
            return _error_response(
                status_code=500,
                error_code="inference_error",
                detail=f"Embedding inference failed ({type(exc).__name__}).",
                fingerprint_digest=fp.digest,
                weights_sha256=fp.weights_sha256,
                request_id=request_id,
            )
        finally:
            async with concurrency_lock:
                active_counter["inflight"] = max(0, active_counter["inflight"] - 1)

        elapsed_ms = round((time.monotonic() - req_started) * 1000.0, 2)
        stats.record_success(space_id, input_type, len(validated))
        log.info(
            "shared_embedding_ok request_id=%s space_id=%s input_type=%s "
            "batch_size=%d total_chars=%d dimensions=%d elapsed_ms=%.2f",
            request_id,
            space_id,
            input_type,
            len(validated),
            total_chars,
            REQUIRED_DIMENSIONS,
            elapsed_ms,
        )

        return JSONResponse(
            status_code=200,
            content={
                "ok": True,
                "request_id": request_id,
                "space_id": space_id,
                "input_type": input_type,
                "count": len(validated),
                "embeddings": validated,
                **fp.to_metadata(),
            },
            headers=_base_headers(),
        )

    return app


def _bind_loopback_socket(host: str, port: int) -> socket.socket:
    """Bind an exclusive loopback TCP socket before starting uvicorn (supports port=0)."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.listen(128)
        sock.setblocking(False)
        return sock
    except BaseException:
        sock.close()
        raise


class SharedEmbeddingServer:
    """Lifecycle wrapper running the local shared 0.6B ASGI server on a loopback socket."""

    def __init__(
        self,
        config: SharedEmbeddingServerConfig,
        *,
        engine: EmbeddingEngine | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or _default_logger()
        self.engine: EmbeddingEngine = engine or LocalHFCPUFP32Engine(
            model_dir=config.model_dir,
            model_id=config.model_id,
            expected_weights_sha256=config.expected_weights_sha256,
            dimensions=config.dimensions,
            cpu_threads=config.cpu_threads,
        )
        self.app = create_shared_embedding_asgi_app(config, engine=self.engine, logger=self.logger)
        self._socket: socket.socket | None = None
        self._uvicorn_server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._bound_port: int | None = None
        self._startup_error: BaseException | None = None

    @property
    def bound_port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("SharedEmbeddingServer is not bound yet.")
        return self._bound_port

    @property
    def endpoint(self) -> str:
        host_fmt = f"[{self.config.host}]" if ":" in self.config.host else self.config.host
        return f"http://{host_fmt}:{self.bound_port}"

    def _build_uvicorn(self, bound_port: int) -> uvicorn.Server:
        uv_cfg = uvicorn.Config(
            self.app,
            host=self.config.host,
            port=bound_port,
            lifespan="on",
            access_log=False,
            log_level="warning",
            timeout_graceful_shutdown=3,
            ws="none",
        )
        server = uvicorn.Server(uv_cfg)
        # Prevent uvicorn from installing global signal handlers when embedded in a worker thread.
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        return server

    def start_in_thread(self, *, ready_timeout: float = 15.0) -> str:
        """Bind loopback socket and serve in a background daemon thread; return bound endpoint URL."""
        if self._thread is not None and self._thread.is_alive():
            return self.endpoint

        self._startup_error = None
        sock = _bind_loopback_socket(self.config.host, self.config.port)
        bound_port = int(sock.getsockname()[1])
        # Guard even against OS ephemeral assignment picking forbidden port 18883.
        if bound_port in (set(self.config.forbidden_ports) | set(DEFAULT_FORBIDDEN_PORTS)):
            sock.close()
            raise SharedEmbeddingConfigError(f"Refusing bound forbidden port {bound_port}.")

        self._socket = sock
        self._bound_port = bound_port
        uv_server = self._build_uvicorn(bound_port)
        self._uvicorn_server = uv_server

        def _runner() -> None:
            try:
                asyncio.run(uv_server.serve(sockets=[sock]))
            except BaseException as exc:  # noqa: BLE001
                self._startup_error = exc
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

        thread = threading.Thread(target=_runner, name=f"steno-shared-emb-{bound_port}", daemon=True)
        self._thread = thread
        thread.start()

        deadline = time.monotonic() + max(1.0, float(ready_timeout))
        while time.monotonic() < deadline:
            if self._startup_error is not None:
                self.stop()
                raise RuntimeError(f"SharedEmbeddingServer failed to start: {self._startup_error}") from self._startup_error
            if uv_server.started:
                return self.endpoint
            if not thread.is_alive():
                self.stop()
                raise RuntimeError("SharedEmbeddingServer exited before becoming ready.")
            time.sleep(0.02)

        self.stop()
        raise TimeoutError(f"SharedEmbeddingServer did not become ready within {ready_timeout}s.")

    def stop(self, *, join_timeout: float = 5.0) -> None:
        """Gracefully stop the background server thread and release its socket."""
        uv_server = self._uvicorn_server
        if uv_server is not None:
            uv_server.should_exit = True
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=join_timeout)
        sock = self._socket
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        self._socket = None
        self._uvicorn_server = None
        self._thread = None

    def serve_forever(
        self,
        *,
        exit_on_stdin_eof: bool = False,
        announce_listening: bool = False,
    ) -> None:
        """Run the loopback shared 0.6B server synchronously until interrupted."""
        sock = _bind_loopback_socket(self.config.host, self.config.port)
        bound_port = int(sock.getsockname()[1])
        if bound_port in (set(self.config.forbidden_ports) | set(DEFAULT_FORBIDDEN_PORTS)):
            sock.close()
            raise SharedEmbeddingConfigError(f"Refusing bound forbidden port {bound_port}.")
        self._socket = sock
        self._bound_port = bound_port
        uv_cfg = uvicorn.Config(
            self.app,
            host=self.config.host,
            port=bound_port,
            lifespan="on",
            access_log=False,
            log_level="warning",
            timeout_graceful_shutdown=3,
            ws="none",
        )
        uv_server = uvicorn.Server(uv_cfg)
        self._uvicorn_server = uv_server
        if exit_on_stdin_eof:
            def _stop_with_owner() -> None:
                try:
                    _wait_for_owner_stdin()
                finally:
                    uv_server.should_exit = True

            threading.Thread(target=_stop_with_owner, name="steno-shared-emb-owner", daemon=True).start()
        if announce_listening:
            print(f"STENO_SHARED_EMBEDDING_LISTENING {bound_port}", flush=True)
        try:
            asyncio.run(uv_server.serve(sockets=[sock]))
        finally:
            try:
                sock.close()
            except OSError:
                pass

    def __enter__(self) -> "SharedEmbeddingServer":
        self.start_in_thread()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def _wait_for_owner_stdin() -> None:
    """Exit cleanly when a parent host closes the stdin pipe (mirrors managed_backend.py)."""
    if os.name != "nt":
        while os.read(sys.stdin.fileno(), 4096):
            pass
        return
    import ctypes
    import msvcrt

    handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
    while ctypes.windll.kernel32.PeekNamedPipe(handle, None, 0, None, None, None):
        time.sleep(0.25)


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Steno local shared 0.6B CPU fp32 embedding service (loopback-only).",
    )
    parser.add_argument("--host", default=os.getenv(ENV_SHARED_EMBEDDING_HOST, DEFAULT_SHARED_EMBEDDING_HOST))
    parser.add_argument("--port", type=int, default=int(os.getenv(ENV_SHARED_EMBEDDING_PORT, DEFAULT_SHARED_EMBEDDING_PORT)))
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--model-id", default=os.getenv(ENV_SHARED_EMBEDDING_MODEL_ID, DEFAULT_MODEL_ID))
    parser.add_argument(
        "--weights-sha256",
        default=os.getenv(ENV_SHARED_EMBEDDING_WEIGHTS_SHA256, EXPECTED_WEIGHTS_SHA256),
    )
    parser.add_argument("--token-file", default=None, help="Path to private file containing >=32-char local token.")
    parser.add_argument("--cpu-threads", type=int, default=None, help="Optional torch CPU thread count.")
    parser.add_argument("--max-batch-size", type=int, default=DEFAULT_MAX_BATCH_SIZE)
    parser.add_argument("--max-request-bytes", type=int, default=DEFAULT_MAX_REQUEST_BYTES)
    parser.add_argument("--allowed-spaces", default="", help="Optional comma-separated space_id allowlist.")
    parser.add_argument(
        "--exit-on-stdin-eof",
        action="store_true",
        help="Shutdown cleanly when stdin reaches EOF (for host-managed subprocess lifecycle).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_cli_args(argv)
    token = resolve_token_from_options(token_file=args.token_file)
    resolved_model_dir = resolve_model_dir(args.model_dir)
    allowed = (
        frozenset(s.strip() for s in args.allowed_spaces.split(",") if s.strip())
        if args.allowed_spaces.strip()
        else None
    )
    cfg = SharedEmbeddingServerConfig(
        token=token,
        host=args.host,
        port=args.port,
        model_dir=resolved_model_dir,
        model_id=args.model_id,
        expected_weights_sha256=args.weights_sha256,
        cpu_threads=args.cpu_threads,
        max_batch_size=args.max_batch_size,
        max_request_bytes=args.max_request_bytes,
        allowed_spaces=allowed,
    )
    server = SharedEmbeddingServer(cfg)
    # Print ONLY safe non-secret startup metadata to stderr.
    print(
        json.dumps(
            {
                "event": "steno_shared_embedding_starting",
                "host": cfg.host,
                "port": cfg.port,
                "model_id": cfg.model_id,
                "dimensions": cfg.dimensions,
                "weights_sha256": cfg.expected_weights_sha256,
                "model_fingerprint": server.engine.fingerprint.digest,
            },
            ensure_ascii=True,
        ),
        file=sys.stderr,
        flush=True,
    )
    server.serve_forever(
        exit_on_stdin_eof=bool(args.exit_on_stdin_eof),
        announce_listening=bool(args.exit_on_stdin_eof),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
