"""Formal contract, validation, fingerprinting, and fail-closed errors for shared local 0.6B embeddings.

This module encodes the immutable Steno 3.4.1 / 0.6B shared-embedding contract:
- Fixed 1024 dimensions (512 bypass is strictly forbidden).
- Local distilled weights SHA-256 binding.
- Exact ``QUERY_INSTRUCT`` prefix applied at most once ONLY to queries; documents receive NO prefix.
- Strip + single-space fallback for empty/whitespace-only inputs.
- Left padding, truncation at 1024 tokens, no extra EOS token, last-token pooling, float32 L2 norm.
- Strictly CPU float32 inference (GPU is forbidden so training/host GPU workloads are untouched).
- Loopback-only transport on an independent configurable port (legacy 4B port 18883 is rejected).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Literal
from urllib.parse import urlsplit

# ---------------------------------------------------------------------------
# Formal Contract Constants
# ---------------------------------------------------------------------------

REQUIRED_DIMENSIONS: int = 1024
FORBIDDEN_BYPASS_DIMENSIONS: frozenset[int] = frozenset({512})
MAX_LENGTH: int = 1024
REQUIRED_DEVICE: str = "cpu"
REQUIRED_DTYPE: str = "float32"
REQUIRED_PADDING_SIDE: str = "left"
REQUIRED_ADD_EOS: bool = False
REQUIRED_POOLING: str = "last_token"
REQUIRED_NORMALIZE: str = "l2"

DEFAULT_MODEL_ID: str = "YueNing0327/steno-qwen3-embedding-0.6b-v2-mrl"
DEFAULT_MODEL_CACHE_SUBDIR: str = "steno-qwen3-embedding-0.6b-v2-mrl"
LEGACY_MODEL_DIR: str = str(Path.home() / ".steno" / "models" / "qwen3-0.6b-v2-mt-mrl")
DEFAULT_MODEL_DIR: str = str(Path.home() / ".cache" / "steno" / "models" / DEFAULT_MODEL_CACHE_SUBDIR)
EXPECTED_WEIGHTS_FILENAME: str = "model.safetensors"
EXPECTED_WEIGHTS_SHA256: str = "3322a67a21d9d3b6e91b27367a149b8b49b0e4e876e33953dab4b4854a70bdac"

# Exact query instruction prefix matching local_hf_as_embedding.py (newline + trailing space).
QUERY_INSTRUCT: str = (
    "Instruct: Given a user question about past conversations, retrieve relevant "
    "conversation turns that answer or provide evidence for the question.\nQuery: "
)
QUERY_INSTRUCT_SHA256: str = hashlib.sha256(QUERY_INSTRUCT.encode("utf-8")).hexdigest()
ENCODING_SPEC_VERSION: str = "qwen3-0.6b-v2-mrl-1024-cpu-fp32-leftpad-trunc1024-noeos-lasttok-l2-v1"

# Network & security defaults
DEFAULT_SHARED_EMBEDDING_HOST: str = "127.0.0.1"
DEFAULT_SHARED_EMBEDDING_PORT: int = 18906
LEGACY_4B_FORBIDDEN_PORT: int = 18883
DEFAULT_FORBIDDEN_PORTS: frozenset[int] = frozenset({LEGACY_4B_FORBIDDEN_PORT})
LOOPBACK_BIND_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1"})
LOOPBACK_CLIENT_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})

# HTTP protocol headers
TOKEN_HEADER: str = "X-Steno-Embedding-Token"
FINGERPRINT_HEADER: str = "X-Steno-Model-Fingerprint"
EXPECTED_FINGERPRINT_HEADER: str = "X-Steno-Expected-Fingerprint"
WEIGHTS_SHA256_HEADER: str = "X-Steno-Weights-SHA256"
SPACE_ID_HEADER: str = "X-Steno-Space-Id"
REQUEST_ID_HEADER: str = "X-Steno-Request-Id"

# Dedicated environment variables (NEVER reads OPENAI_BASE_URL / EMBEDDING_BASE_URL / 18883)
ENV_SHARED_EMBEDDING_URL: str = "STENO_SHARED_EMBEDDING_URL"
ENV_SHARED_EMBEDDING_HOST: str = "STENO_SHARED_EMBEDDING_HOST"
ENV_SHARED_EMBEDDING_PORT: str = "STENO_SHARED_EMBEDDING_PORT"
ENV_SHARED_EMBEDDING_TOKEN: str = "STENO_SHARED_EMBEDDING_TOKEN"
ENV_SHARED_EMBEDDING_TOKEN_FILE: str = "STENO_SHARED_EMBEDDING_TOKEN_FILE"
ENV_SHARED_EMBEDDING_MODEL_DIR: str = "STENO_SHARED_EMBEDDING_MODEL_DIR"
ENV_SHARED_EMBEDDING_WEIGHTS_SHA256: str = "STENO_SHARED_EMBEDDING_WEIGHTS_SHA256"
ENV_SHARED_EMBEDDING_MODEL_ID: str = "STENO_SHARED_EMBEDDING_MODEL_ID"
ENV_SHARED_EMBEDDING_TIMEOUT: str = "STENO_SHARED_EMBEDDING_TIMEOUT"

# Validation bounds
MIN_TOKEN_LENGTH: int = 32
MAX_TOKEN_LENGTH: int = 512
DEFAULT_MAX_REQUEST_BYTES: int = 2 * 1024 * 1024  # 2 MiB
HARD_MAX_REQUEST_BYTES: int = 8 * 1024 * 1024  # 8 MiB hard cap
DEFAULT_MAX_BATCH_SIZE: int = 64
HARD_MAX_BATCH_SIZE: int = 256
DEFAULT_MAX_TEXT_CHARS: int = 32768
HARD_MAX_TEXT_CHARS: int = 65536
DEFAULT_MAX_TOTAL_CHARS: int = 262144
HARD_MAX_TOTAL_CHARS: int = 1048576
DEFAULT_MAX_CONCURRENT_REQUESTS: int = 16

_SPACE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LEGACY_4B_NAME_RE = re.compile(r"(?:^|[^0-9])4b(?:$|[^0-9a-z])", re.IGNORECASE)

InputType = Literal["query", "document"]


# ---------------------------------------------------------------------------
# Fail-closed Typed Errors
# ---------------------------------------------------------------------------


class SharedEmbeddingError(RuntimeError):
    """Base fail-closed error for the local shared 0.6B embedding stack."""

    status_code: int | None = None
    error_code: str = "shared_embedding_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class SharedEmbeddingConfigError(SharedEmbeddingError, ValueError):
    """Invalid configuration (e.g. non-1024 dims, 512 bypass, non-loopback host, port 18883)."""

    status_code = 400
    error_code = "invalid_config"


class SharedEmbeddingUnavailableError(SharedEmbeddingError, ConnectionError):
    """Shared 0.6B inference server is unreachable or timed out (NEVER falls back to 4B)."""

    status_code = 503
    error_code = "service_unavailable"


class SharedEmbeddingAuthError(SharedEmbeddingError):
    """Authentication or access control failure (401/403)."""

    status_code = 401
    error_code = "unauthorized"


class SharedEmbeddingFingerprintError(SharedEmbeddingError):
    """Model/weights/encoding-spec fingerprint mismatch (fail closed, NEVER mix vector spaces)."""

    status_code = 409
    error_code = "fingerprint_mismatch"


class SharedEmbeddingValidationError(SharedEmbeddingError, ValueError):
    """Request or response schema/dimension/value validation error."""

    status_code = 400
    error_code = "validation_error"


class SharedEmbeddingLimitError(SharedEmbeddingError):
    """Request size, batch size, or character budget exceeded (413)."""

    status_code = 413
    error_code = "limit_exceeded"


class SharedEmbeddingBusyError(SharedEmbeddingError):
    """Shared server concurrency queue is saturated (503)."""

    status_code = 503
    error_code = "server_busy"


# ---------------------------------------------------------------------------
# Input Formatting & Contract Validators
# ---------------------------------------------------------------------------


def format_embedding_input(text: Any, *, is_query: bool = False) -> str:
    """Format a query or document input according to the exact Steno v3 0.6B contract.

    - Queries receive ``QUERY_INSTRUCT`` at most once (idempotent if already prefixed).
    - Documents NEVER receive ``QUERY_INSTRUCT``.
    - Empty or whitespace-only inputs fall back to a single space ``" "`` (and ``QUERY_INSTRUCT + " "`` for queries).
    """
    body = (str(text) if text is not None else "").strip()
    if is_query:
        if body.startswith(QUERY_INSTRUCT):
            return body
        # Guard against an empty already-prefixed query whose trailing space was trimmed by strip().
        if body == QUERY_INSTRUCT.rstrip():
            return QUERY_INSTRUCT + " "
        return QUERY_INSTRUCT + (body if body else " ")
    return body if body else " "


def validate_dimensions(dimensions: Any) -> int:
    """Enforce fixed 1024-d main index dimension; explicitly forbid 512 bypass."""
    if isinstance(dimensions, bool) or not isinstance(dimensions, int):
        raise SharedEmbeddingConfigError(
            f"Embedding dimensions must be integer {REQUIRED_DIMENSIONS}, got {type(dimensions).__name__}.",
        )
    if dimensions in FORBIDDEN_BYPASS_DIMENSIONS:
        raise SharedEmbeddingConfigError(
            f"Dimensions={dimensions} bypass is strictly forbidden; main index must be {REQUIRED_DIMENSIONS}.",
        )
    if dimensions != REQUIRED_DIMENSIONS:
        raise SharedEmbeddingConfigError(
            f"Unsupported embedding dimensions={dimensions}; contract requires exactly {REQUIRED_DIMENSIONS}.",
        )
    return dimensions


def validate_input_type(input_type: Any) -> InputType:
    """Validate explicit query/document input role."""
    if not isinstance(input_type, str):
        raise SharedEmbeddingValidationError("input_type must be 'query' or 'document'.")
    normalized = input_type.strip().lower()
    if normalized == "query":
        return "query"
    if normalized == "document":
        return "document"
    raise SharedEmbeddingValidationError("input_type must be exactly 'query' or 'document'.")


def validate_sha256(value: Any, *, field_name: str = "weights_sha256") -> str:
    """Validate lowercase 64-hex SHA-256 digest."""
    if not isinstance(value, str):
        raise SharedEmbeddingConfigError(f"{field_name} must be a 64-character hex string.")
    normalized = value.strip().lower()
    if not _SHA256_RE.match(normalized):
        raise SharedEmbeddingConfigError(f"{field_name} must be a valid 64-character lowercase hex SHA-256 digest.")
    return normalized


def validate_model_id(model_id: Any) -> str:
    """Validate model identifier and reject accidental legacy 4B model bindings."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise SharedEmbeddingConfigError("model_id must be a non-empty string.")
    cleaned = model_id.strip()
    if len(cleaned) > 256 or any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise SharedEmbeddingConfigError("model_id contains invalid characters or exceeds 256 chars.")
    if _LEGACY_4B_NAME_RE.search(cleaned):
        raise SharedEmbeddingConfigError(
            f"Refusing legacy 4B model identifier {cleaned!r}; shared service is strictly bound to 0.6B.",
        )
    return cleaned


def validate_bind_host(host: Any) -> str:
    """Allow ONLY loopback bind addresses (127.0.0.1 or ::1)."""
    if not isinstance(host, str) or not host.strip():
        raise SharedEmbeddingConfigError("Server host must be '127.0.0.1' or '::1'.")
    cleaned = host.strip().lower()
    if cleaned not in LOOPBACK_BIND_HOSTS:
        raise SharedEmbeddingConfigError(
            f"Refusing non-loopback bind host {cleaned!r}; only {sorted(LOOPBACK_BIND_HOSTS)} are permitted.",
        )
    return cleaned


def validate_port(
    port: Any,
    *,
    allow_ephemeral: bool = False,
    forbidden_ports: frozenset[int] = DEFAULT_FORBIDDEN_PORTS,
) -> int:
    """Validate independent port and strictly reject legacy 4B port 18883."""
    if isinstance(port, bool) or not isinstance(port, int):
        raise SharedEmbeddingConfigError(f"Port must be an integer, got {type(port).__name__}.")
    min_port = 0 if allow_ephemeral else 1
    if port < min_port or port > 65535:
        raise SharedEmbeddingConfigError(f"Port {port} out of range [{min_port}, 65535].")
    blocked = frozenset(forbidden_ports) | DEFAULT_FORBIDDEN_PORTS
    if port in blocked:
        raise SharedEmbeddingConfigError(
            f"Port {port} is forbidden (legacy 4B port {LEGACY_4B_FORBIDDEN_PORT} must never be used).",
        )
    return port


def validate_loopback_endpoint(
    endpoint: Any,
    *,
    forbidden_ports: frozenset[int] = DEFAULT_FORBIDDEN_PORTS,
) -> tuple[str, str, int]:
    """Validate and normalize a loopback HTTP endpoint, rejecting non-loopback and legacy port 18883."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise SharedEmbeddingConfigError("endpoint must be a non-empty loopback HTTP URL.")
    raw = endpoint.strip()
    if any(ch in raw for ch in ("\r", "\n", "\x00", " ")):
        raise SharedEmbeddingConfigError("endpoint contains invalid whitespace or control characters.")
    parsed = urlsplit(raw)
    if parsed.scheme != "http":
        raise SharedEmbeddingConfigError(f"endpoint must use 'http' loopback scheme, got {parsed.scheme!r}.")
    if parsed.username is not None or parsed.password is not None:
        raise SharedEmbeddingConfigError("endpoint must not embed credentials in URL.")
    if parsed.query or parsed.fragment:
        raise SharedEmbeddingConfigError("endpoint must not contain query parameters or fragments.")
    if parsed.path not in ("", "/"):
        raise SharedEmbeddingConfigError(f"endpoint must be an origin without path suffix, got {parsed.path!r}.")
    hostname = (parsed.hostname or "").lower()
    if hostname not in LOOPBACK_CLIENT_HOSTS:
        raise SharedEmbeddingConfigError(
            f"Refusing non-loopback endpoint host {hostname!r}; only loopback hosts are permitted.",
        )
    if parsed.port is None:
        raise SharedEmbeddingConfigError("endpoint must specify an explicit port.")
    port = validate_port(parsed.port, allow_ephemeral=False, forbidden_ports=forbidden_ports)
    host_fmt = f"[{hostname}]" if ":" in hostname else hostname
    normalized = f"http://{host_fmt}:{port}"
    return normalized, hostname, port


def validate_token(token: Any) -> str:
    """Validate local access token (minimum 32 printable non-whitespace ASCII chars)."""
    if not isinstance(token, str):
        raise SharedEmbeddingConfigError("Access token must be a string.")
    if len(token) < MIN_TOKEN_LENGTH or len(token) > MAX_TOKEN_LENGTH:
        raise SharedEmbeddingConfigError(
            f"Access token length must be between {MIN_TOKEN_LENGTH} and {MAX_TOKEN_LENGTH} characters.",
        )
    if any(ord(ch) <= 32 or ord(ch) >= 127 for ch in token):
        raise SharedEmbeddingConfigError("Access token must contain only printable non-whitespace ASCII characters.")
    return token


def load_token_from_file(path: str | Path) -> str:
    """Read and validate an access token from a local file without following unsafe symlinks."""
    token_path = Path(path)
    if not token_path.exists():
        raise SharedEmbeddingConfigError("Token file does not exist.")
    if token_path.is_symlink() or not token_path.is_file():
        raise SharedEmbeddingConfigError("Token path must be a regular non-symlink file.")
    stat = token_path.stat()
    if stat.st_size > 4096:
        raise SharedEmbeddingConfigError("Token file exceeds maximum allowed size (4096 bytes).")
    raw = token_path.read_text(encoding="utf-8").strip()
    return validate_token(raw)


def validate_space_id(space_id: Any, *, default: str = "default") -> str:
    """Validate logical space identifier used for 5-space isolation and metrics."""
    if space_id is None:
        return default
    if not isinstance(space_id, str):
        raise SharedEmbeddingValidationError("space_id must be a string.")
    cleaned = space_id.strip()
    if not cleaned:
        return default
    if not _SPACE_ID_RE.match(cleaned):
        raise SharedEmbeddingValidationError(
            "space_id must match ^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$.",
        )
    return cleaned


def validate_request_id(request_id: Any) -> str | None:
    """Validate optional client request_id for log correlation."""
    if request_id is None:
        return None
    if not isinstance(request_id, str):
        raise SharedEmbeddingValidationError("request_id must be a string.")
    cleaned = request_id.strip()
    if not cleaned:
        return None
    if not _REQUEST_ID_RE.match(cleaned):
        raise SharedEmbeddingValidationError(
            "request_id must match ^[A-Za-z0-9._:-]{1,128}$.",
        )
    return cleaned


def compute_file_sha256(path: str | Path) -> str:
    """Compute streaming SHA-256 hex digest of a local file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise SharedEmbeddingConfigError(f"Expected file does not exist: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def validate_vector_values(
    vectors: Any,
    *,
    expected_count: int,
    expected_dimensions: int = REQUIRED_DIMENSIONS,
) -> list[list[float]]:
    """Validate shape, dimensionality (1024), finiteness, and float type of returned vectors."""
    validate_dimensions(expected_dimensions)
    if not isinstance(vectors, list) or len(vectors) != expected_count:
        raise SharedEmbeddingValidationError(
            f"Expected {expected_count} embedding vector(s), got {len(vectors) if isinstance(vectors, list) else type(vectors).__name__}.",
        )
    out: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if not isinstance(vec, (list, tuple)) or len(vec) != expected_dimensions:
            got_len = len(vec) if isinstance(vec, (list, tuple)) else type(vec).__name__
            raise SharedEmbeddingValidationError(
                f"Embedding vector[{idx}] dimension mismatch: got {got_len}, expected {expected_dimensions}.",
            )
        cleaned: list[float] = []
        for value in vec:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SharedEmbeddingValidationError(f"Embedding vector[{idx}] contains non-numeric entry.")
            fval = float(value)
            if not math.isfinite(fval):
                raise SharedEmbeddingValidationError(f"Embedding vector[{idx}] contains non-finite value.")
            cleaned.append(fval)
        out.append(cleaned)
    return out


# ---------------------------------------------------------------------------
# Strong Model Fingerprint Binding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelFingerprint:
    """Canonical immutable identity binding model weights and exact encoding contract."""

    model_id: str = DEFAULT_MODEL_ID
    weights_sha256: str = EXPECTED_WEIGHTS_SHA256
    dimensions: int = REQUIRED_DIMENSIONS
    max_length: int = MAX_LENGTH
    device: str = REQUIRED_DEVICE
    dtype: str = REQUIRED_DTYPE
    padding_side: str = REQUIRED_PADDING_SIDE
    add_eos: bool = REQUIRED_ADD_EOS
    pooling: str = REQUIRED_POOLING
    normalize: str = REQUIRED_NORMALIZE
    query_instruct_sha256: str = QUERY_INSTRUCT_SHA256
    encoding_spec: str = ENCODING_SPEC_VERSION

    def __post_init__(self) -> None:
        validate_model_id(self.model_id)
        validate_sha256(self.weights_sha256, field_name="weights_sha256")
        validate_dimensions(self.dimensions)
        if self.max_length != MAX_LENGTH:
            raise SharedEmbeddingConfigError(f"max_length must be {MAX_LENGTH}, got {self.max_length}.")
        if self.device != REQUIRED_DEVICE:
            raise SharedEmbeddingConfigError(f"device must be {REQUIRED_DEVICE!r}, got {self.device!r}.")
        if self.dtype != REQUIRED_DTYPE:
            raise SharedEmbeddingConfigError(f"dtype must be {REQUIRED_DTYPE!r}, got {self.dtype!r}.")
        if self.padding_side != REQUIRED_PADDING_SIDE:
            raise SharedEmbeddingConfigError(
                f"padding_side must be {REQUIRED_PADDING_SIDE!r}, got {self.padding_side!r}.",
            )
        if self.add_eos is not REQUIRED_ADD_EOS:
            raise SharedEmbeddingConfigError("add_eos must be False (do not append extra EOS).")
        if self.pooling != REQUIRED_POOLING:
            raise SharedEmbeddingConfigError(f"pooling must be {REQUIRED_POOLING!r}, got {self.pooling!r}.")
        if self.normalize != REQUIRED_NORMALIZE:
            raise SharedEmbeddingConfigError(f"normalize must be {REQUIRED_NORMALIZE!r}, got {self.normalize!r}.")
        if self.query_instruct_sha256 != QUERY_INSTRUCT_SHA256:
            raise SharedEmbeddingConfigError("query_instruct_sha256 does not match formal QUERY_INSTRUCT contract.")
        if self.encoding_spec != ENCODING_SPEC_VERSION:
            raise SharedEmbeddingConfigError(f"encoding_spec must be {ENCODING_SPEC_VERSION!r}.")

    @property
    def digest(self) -> str:
        """Return deterministic SHA-256 fingerprint over all canonical contract fields."""
        payload = {
            "model_id": self.model_id,
            "weights_sha256": self.weights_sha256,
            "dimensions": self.dimensions,
            "max_length": self.max_length,
            "device": self.device,
            "dtype": self.dtype,
            "padding_side": self.padding_side,
            "add_eos": self.add_eos,
            "pooling": self.pooling,
            "normalize": self.normalize,
            "query_instruct_sha256": self.query_instruct_sha256,
            "encoding_spec": self.encoding_spec,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_metadata(self) -> dict[str, Any]:
        """Serialize public fingerprint fields for /health and /v1/embed responses."""
        return {
            "model_id": self.model_id,
            "weights_sha256": self.weights_sha256,
            "model_fingerprint": self.digest,
            "dimensions": self.dimensions,
            "max_length": self.max_length,
            "device": self.device,
            "dtype": self.dtype,
            "padding_side": self.padding_side,
            "add_eos": self.add_eos,
            "pooling": self.pooling,
            "normalize": self.normalize,
            "query_instruct_sha256": self.query_instruct_sha256,
            "encoding_spec": self.encoding_spec,
        }


def compute_model_fingerprint(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    weights_sha256: str = EXPECTED_WEIGHTS_SHA256,
    dimensions: int = REQUIRED_DIMENSIONS,
) -> ModelFingerprint:
    """Build a strictly validated ModelFingerprint."""
    return ModelFingerprint(
        model_id=validate_model_id(model_id),
        weights_sha256=validate_sha256(weights_sha256),
        dimensions=validate_dimensions(dimensions),
    )


def verify_remote_fingerprint(
    payload: dict[str, Any],
    expected: ModelFingerprint,
    *,
    header_fingerprint: str | None = None,
    header_weights_sha256: str | None = None,
) -> None:
    """Strictly verify server response metadata & headers against expected 0.6B contract."""
    if not isinstance(payload, dict):
        raise SharedEmbeddingFingerprintError("Server metadata payload is not a JSON object.")

    checks: tuple[tuple[str, Any], ...] = (
        ("model_id", expected.model_id),
        ("weights_sha256", expected.weights_sha256),
        ("model_fingerprint", expected.digest),
        ("dimensions", expected.dimensions),
        ("device", expected.device),
        ("dtype", expected.dtype),
        ("encoding_spec", expected.encoding_spec),
    )
    for key, want in checks:
        got = payload.get(key)
        if got != want:
            raise SharedEmbeddingFingerprintError(
                f"Model contract mismatch on {key}: server reported {got!r}, expected {want!r}.",
            )

    optional_contract_checks: tuple[tuple[str, Any], ...] = (
        ("max_length", expected.max_length),
        ("padding_side", expected.padding_side),
        ("add_eos", expected.add_eos),
        ("pooling", expected.pooling),
        ("normalize", expected.normalize),
        ("query_instruct_sha256", expected.query_instruct_sha256),
    )
    for key, want in optional_contract_checks:
        if key in payload and payload.get(key) != want:
            raise SharedEmbeddingFingerprintError(
                f"Model encoding contract mismatch on {key}: server reported {payload.get(key)!r}, expected {want!r}.",
            )

    if header_fingerprint is not None and header_fingerprint.strip().lower() != expected.digest:
        raise SharedEmbeddingFingerprintError(
            f"Response header {FINGERPRINT_HEADER} mismatch: got {header_fingerprint!r}, expected {expected.digest!r}.",
        )
    if header_weights_sha256 is not None and header_weights_sha256.strip().lower() != expected.weights_sha256:
        raise SharedEmbeddingFingerprintError(
            f"Response header {WEIGHTS_SHA256_HEADER} mismatch: got {header_weights_sha256!r}, "
            f"expected {expected.weights_sha256!r}.",
        )


def _is_valid_model_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "config.json").is_file()
        and (path / EXPECTED_WEIGHTS_FILENAME).is_file()
    )


def resolve_model_dir(
    model_dir: str | Path | None = None,
    *,
    env: Mapping[str, str] | os._Environ[str] | None = None,
) -> str:
    """Resolve the local 0.6B model directory, unifying STENO_MODEL_CACHE_DIR with legacy paths."""
    if model_dir is not None and str(model_dir).strip():
        return str(model_dir).strip()
    src = os.environ if env is None else env
    explicit = str(src.get(ENV_SHARED_EMBEDDING_MODEL_DIR, "") or "").strip()
    if explicit:
        return explicit

    candidates: list[Path] = []
    cache_dir = str(src.get("STENO_MODEL_CACHE_DIR", "") or "").strip()
    if cache_dir:
        cpath = Path(cache_dir)
        candidates.append(cpath / DEFAULT_MODEL_CACHE_SUBDIR)
        candidates.append(cpath)
    hf_home = str(src.get("HF_HOME", "") or "").strip()
    if hf_home:
        hf_path = Path(hf_home)
        candidates.append(hf_path / DEFAULT_MODEL_CACHE_SUBDIR)
        candidates.append(hf_path)
    candidates.append(Path(DEFAULT_MODEL_DIR))
    candidates.append(Path(LEGACY_MODEL_DIR))

    for cand in candidates:
        if _is_valid_model_dir(cand):
            return str(cand)
    if cache_dir:
        return str(Path(cache_dir) / DEFAULT_MODEL_CACHE_SUBDIR)
    return DEFAULT_MODEL_DIR


def resolve_token_from_options(
    *,
    token: str | None = None,
    token_file: str | Path | None = None,
    env: dict[str, str] | os._Environ[str] | None = None,
) -> str:
    """Resolve and validate the shared embedding access token from explicit value, file, or dedicated env."""
    if token is not None and str(token).strip():
        return validate_token(str(token).strip())
    if token_file is not None and str(token_file).strip():
        return load_token_from_file(token_file)
    src = os.environ if env is None else env
    env_file = str(src.get(ENV_SHARED_EMBEDDING_TOKEN_FILE, "") or "").strip()
    if env_file:
        return load_token_from_file(env_file)
    env_token = str(src.get(ENV_SHARED_EMBEDDING_TOKEN, "") or "").strip()
    if env_token:
        return validate_token(env_token)
    raise SharedEmbeddingConfigError(
        f"Missing shared embedding access token. Provide token, token_file, "
        f"{ENV_SHARED_EMBEDDING_TOKEN_FILE}, or {ENV_SHARED_EMBEDDING_TOKEN}.",
    )