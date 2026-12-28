"""Joint orchestration linking reextract lifecycle, 0.6B vector migration, and shared embedding.

Connects three subsystems into one fail-closed, auditable, atomically rollbackable pipeline
without modifying ``reextract.py``, ``vector_migration/``, or ``shared_embedding/``:

1. **Trusted config & auto-binding**:
   - Reads strictly server-side config from ``app_context.metadata`` or dedicated
     ``STENO_JOINT_VECTOR_*`` / ``STENO_SHARED_EMBEDDING_*`` environment variables.
   - Public HTTP/RPC callers can NEVER inject, override, or disable vector migration.
   - When disabled (default), returns ``None`` with zero impact on existing reextract flows.
   - When enabled (or toggle is malformed), ANY invalid/incomplete config returns a
     ``FailClosedJointLifecycleHook`` so reextract NEVER silently completes markdown-only
     rebuild without switching vectors.
2. **Formal 0.6B CPU fp32 1024-d contract**:
   - Enforces ``dimensions == 1024`` (explicitly forbids ``512`` bypass).
   - Enforces ``device == "cpu"`` and ``dtype == "float32"`` (GPU / bf16 / fp16 forbidden).
   - Binds local weights SHA-256 ``3322a67a21d9d3b6e91b27367a149b8b49b0e4e876e33953dab4b4854a70bdac``
     and exact ``QUERY_INSTRUCT`` (query-only once; doc no prefix; strip/space fallback;
     left pad; truncation 1024; no extra EOS; last-token pooling; float32 L2).
   - Preserves old 4B caches and backups untouched; rejects legacy port ``18883``.
3. **Merged corpus + pre-cutover safety gates**:
   - After raw transcripts generate new five-field long-term summaries in shadow workspace,
     merges protected/handwritten notes + new summaries + updated daily indexes into a
     shadow corpus and builds a verified 0.6B 1024-d index.
   - Confirms live markdown sources and live vector index have not drifted before cutover.
   - Inspects live watcher (``index_update_loop``), live ``LocalFileStore``, live
     ``LocalEmbeddingStore``, and optional query-side checker; refuses cutover if unsafe.
4. **Live ReMe runtime switch & paired rollback**:
   - Atomically swaps the on-disk 3.4.1 ``IndexJournal`` + ``vector_space_manifest.json`` +
     0.6B ``embedding_store`` cache, then switches the running ``as_embedding``,
     ``LocalEmbeddingStore``, and ``LocalFileStore`` to 0.6B so both live queries
     (``is_query=True``) and subsequent writes (``is_query=False``) route to 0.6B.
   - Rolls back Markdown + disk vector index + live ReMe runtime as a pair on ANY failure
     or explicit operator rollback.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any
from uuid import uuid4

import httpx
import numpy as np

from ..components.as_embedding.base_as_embedding import BaseAsEmbedding
from ..components.embedding_store.base_embedding_store import BaseEmbeddingStore
from ..components.embedding_store.local_embedding_store import LocalEmbeddingStore
from ..components.file_graph import LocalFileGraph
from ..components.file_store.index_journal import IndexJournal
from ..components.file_store.local_file_store import LocalFileStore
from ..components.keyword_index import BM25Index
from ..enumeration import ComponentEnum
from ..schema import ComponentConfig, FileNode
from ..utils.files.file_version import stat_version
from ..utils.files.paths import canonical_index_path
from ._vendor.steno_direct.models import normalize_rel_path, safe_resolve_under, sha_file
from ._vendor.steno_model_adapter.errors import redact_secrets
from .lifecycle import (
    META_REEXTRACT_LIFECYCLE_HOOK_KEY,
    ReextractLifecycleContext,
    ReextractLifecycleHook,
    ReextractLifecycleResult,
)
from .shared_embedding import (
    DEFAULT_FORBIDDEN_PORTS,
    DEFAULT_MODEL_DIR,
    DEFAULT_MODEL_ID,
    DEFAULT_SHARED_EMBEDDING_HOST,
    DEFAULT_SHARED_EMBEDDING_PORT,
    ENCODING_SPEC_VERSION,
    EXPECTED_WEIGHTS_SHA256,
    FORBIDDEN_BYPASS_DIMENSIONS,
    LEGACY_4B_FORBIDDEN_PORT,
    MAX_LENGTH,
    QUERY_INSTRUCT,
    REQUIRED_DEVICE,
    REQUIRED_DIMENSIONS,
    REQUIRED_DTYPE,
    SHARED_EMBEDDING_BACKEND,
    SharedEmbeddingAsEmbedding,
    SharedEmbeddingClient,
    SharedEmbeddingClientConfig,
    SharedEmbeddingError,
    SyncSharedEmbeddingClient,
    create_shared_embedding_component,
    format_embedding_input,
    register_shared_embedding_backend,
    validate_dimensions,
    validate_model_id,
    validate_sha256,
    validate_space_id,
)
from .vector_migration import (
    CANONICAL_MODEL_ID,
    DEFAULT_WATCH_DIRS,
    DEFAULT_WATCH_SUFFIXES,
    DOCUMENT_PREFIX,
    EXPECTED_EOS_TOKEN_ID,
    EXPECTED_WEIGHTS_SIZE_BYTES,
    MANIFEST_FILENAME,
    NATIVE_HIDDEN_SIZE,
    POOLING_MODE,
    Qwen3Mrl06BEmbedder,
    VectorMigrationError,
    VerifiedModelIdentity,
    atomic_swap_vector_index,
    build_shadow_vector_index,
    collect_workspace_markdown_manifest,
    compute_model_fingerprint as compute_vm_model_fingerprint,
    inspect_live_vector_index,
    journal_root_for_metadata,
    manifest_path_for_metadata,
    rollback_vector_index,
    verify_vector_index,
)
from .vector_migration.identity import sha256_text, verify_manifest_against_identity
from .vector_migration.shadow_index import (
    ShadowTokenizerStrategy,
    checkpoint_journal_sqlite,
    coerce_shadow_tokenizer_strategy,
    compute_expected_keyword_config,
    embedding_cache_path_for_metadata,
    normalize_tokenizer_backend,
    resolve_tokenizer_strategy_from_metadata,
    resolve_tokenizer_strategy_from_store,
)
from .vector_migration.swap import _snapshot_authoritative_index_state

# ---------------------------------------------------------------------------
# Trusted Server-Side Metadata Keys & Environment Switches
# ---------------------------------------------------------------------------

META_JOINT_MIGRATION_CONFIG_KEY = "__steno_direct_joint_migration_config"
META_JOINT_RUNTIME_KEY = "__steno_direct_joint_runtime"
META_JOINT_HOOK_CACHE_KEY = "__steno_direct_joint_hook_cache"
META_JOINT_TX_STATE_KEY = "__steno_direct_joint_tx_state"

ENV_JOINT_VECTOR_MIGRATION = "STENO_JOINT_VECTOR_MIGRATION"
ENV_REEXTRACT_JOINT_06B = "STENO_REEXTRACT_JOINT_06B"
ENV_JOINT_VECTOR_MODE = "STENO_JOINT_VECTOR_MODE"
ENV_JOINT_VECTOR_DIMENSIONS = "STENO_JOINT_VECTOR_DIMENSIONS"
ENV_JOINT_VECTOR_DEVICE = "STENO_JOINT_VECTOR_DEVICE"
ENV_JOINT_VECTOR_DTYPE = "STENO_JOINT_VECTOR_DTYPE"
ENV_JOINT_VECTOR_STORE_NAME = "STENO_JOINT_VECTOR_STORE_NAME"
ENV_JOINT_VECTOR_STORE_VERSION = "STENO_JOINT_VECTOR_STORE_VERSION"
ENV_JOINT_VECTOR_CACHE_VERSION = "STENO_JOINT_VECTOR_CACHE_VERSION"
ENV_JOINT_VECTOR_EMBEDDING_STORE_NAME = "STENO_JOINT_VECTOR_EMBEDDING_STORE_NAME"
ENV_JOINT_VECTOR_AS_EMBEDDING_NAME = "STENO_JOINT_VECTOR_AS_EMBEDDING_NAME"
ENV_JOINT_VECTOR_TOKENIZER = "STENO_JOINT_VECTOR_TOKENIZER"
ENV_JOINT_VECTOR_ALLOW_WATCHER_PAUSE = "STENO_JOINT_VECTOR_ALLOW_WATCHER_PAUSE"
ENV_JOINT_VECTOR_ALLOW_BACKFILL_CANCEL = "STENO_JOINT_VECTOR_ALLOW_BACKFILL_CANCEL"
ENV_JOINT_VECTOR_REQUIRE_LIVE_RUNTIME = "STENO_JOINT_VECTOR_REQUIRE_LIVE_RUNTIME"

_TRUTHY_VALUES = frozenset({"1", "true", "on", "yes"})
_FALSEY_VALUES = frozenset({"0", "false", "off", "no"})

# ---------------------------------------------------------------------------
# Canonical Fail-Closed Error Codes
# ---------------------------------------------------------------------------

ERR_JOINT_CONFIG_INVALID = "JOINT_CONFIG_INVALID"
ERR_FORBIDDEN_DIMENSION_BYPASS = "FORBIDDEN_DIMENSION_BYPASS"
ERR_UNSUPPORTED_DIMENSION = "UNSUPPORTED_DIMENSION"
ERR_GPU_FORBIDDEN = "GPU_FORBIDDEN"
ERR_UNSUPPORTED_DTYPE = "UNSUPPORTED_DTYPE"
ERR_SHARED_EMBEDDING_UNAVAILABLE = "SHARED_EMBEDDING_UNAVAILABLE"
ERR_MODEL_FINGERPRINT_MISMATCH = "MODEL_FINGERPRINT_MISMATCH"
ERR_LIVE_WATCHER_UNSAFE = "LIVE_WATCHER_UNSAFE"
ERR_LIVE_INDEX_UNSAFE = "LIVE_INDEX_UNSAFE"
ERR_LIVE_INDEX_BUSY = "LIVE_INDEX_BUSY"
ERR_LIVE_BACKFILL_ACTIVE = "LIVE_BACKFILL_ACTIVE"
ERR_LIVE_QUERY_SIDE_UNSAFE = "LIVE_QUERY_SIDE_UNSAFE"
ERR_LIVE_RUNTIME_UNREACHABLE = "LIVE_RUNTIME_UNREACHABLE"
ERR_LIVE_RUNTIME_SWITCH_FAILED = "LIVE_RUNTIME_SWITCH_FAILED"
ERR_MERGED_CORPUS_FAILED = "MERGED_CORPUS_FAILED"
ERR_PROTECTED_FILE_CONFLICT = "PROTECTED_FILE_CONFLICT"
ERR_CONCURRENT_SOURCE_CHANGE = "CONCURRENT_SOURCE_CHANGE"
ERR_CONCURRENT_INDEX_CHANGE = "CONCURRENT_INDEX_CHANGE"
ERR_ROLLBACK_STATE_MISSING = "ROLLBACK_STATE_MISSING"
ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION = "ROLLBACK_CONFLICT_POST_SWAP_MUTATION"


class JointMigrationError(RuntimeError):
    """Typed fail-closed error raised by joint reextract + vector migration orchestration."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        clean_msg = redact_secrets(str(message))
        super().__init__(f"[{error_code}] {clean_msg}")
        self.error_code = str(error_code)
        self.message = clean_msg
        self.details: dict[str, Any] = dict(details or {})


# ---------------------------------------------------------------------------
# Strict Validation Helpers
# ---------------------------------------------------------------------------


def _parse_optional_strict_bool_env(
    env: Mapping[str, str],
    key: str,
) -> bool | None:
    raw = env.get(key)
    if raw is None:
        return None
    cleaned = str(raw).strip().lower()
    if not cleaned:
        return None
    if cleaned in _TRUTHY_VALUES:
        return True
    if cleaned in _FALSEY_VALUES:
        return False
    raise JointMigrationError(
        ERR_JOINT_CONFIG_INVALID,
        f"Invalid boolean value for {key}: {raw!r}; expected one of 1/0/true/false/on/off/yes/no",
    )


def _parse_strict_bool_env(
    env: Mapping[str, str],
    key: str,
    *,
    default: bool,
) -> bool:
    parsed = _parse_optional_strict_bool_env(env, key)
    return default if parsed is None else parsed


def _resolve_joint_toggle_env(env: Mapping[str, str]) -> bool:
    """Resolve unified joint-migration toggle across STENO_JOINT_VECTOR_MIGRATION and STENO_REEXTRACT_JOINT_06B."""
    v_joint = _parse_optional_strict_bool_env(env, ENV_JOINT_VECTOR_MIGRATION)
    v_managed = _parse_optional_strict_bool_env(env, ENV_REEXTRACT_JOINT_06B)
    if v_joint is not None and v_managed is not None and v_joint != v_managed:
        raise JointMigrationError(
            ERR_JOINT_CONFIG_INVALID,
            f"Conflicting joint vector migration toggles: {ENV_JOINT_VECTOR_MIGRATION}={env.get(ENV_JOINT_VECTOR_MIGRATION)!r} "
            f"vs {ENV_REEXTRACT_JOINT_06B}={env.get(ENV_REEXTRACT_JOINT_06B)!r}",
        )
    if v_joint is not None:
        return v_joint
    if v_managed is not None:
        return v_managed
    return False


def _validate_contract_dimensions(dimensions: Any) -> int:
    if isinstance(dimensions, bool) or not isinstance(dimensions, int):
        raise JointMigrationError(
            ERR_UNSUPPORTED_DIMENSION,
            f"Primary index dimensions must be integer {REQUIRED_DIMENSIONS}, got {dimensions!r}",
        )
    if dimensions in FORBIDDEN_BYPASS_DIMENSIONS:
        raise JointMigrationError(
            ERR_FORBIDDEN_DIMENSION_BYPASS,
            f"Dimensions={dimensions} bypass is strictly forbidden; primary 0.6B index must be {REQUIRED_DIMENSIONS}",
        )
    if dimensions != REQUIRED_DIMENSIONS:
        raise JointMigrationError(
            ERR_UNSUPPORTED_DIMENSION,
            f"Unsupported primary index dimensions={dimensions}; formal contract requires {REQUIRED_DIMENSIONS}",
        )
    return dimensions


def _validate_contract_device(device: Any) -> str:
    dev = str(device or REQUIRED_DEVICE).strip().lower()
    if dev != REQUIRED_DEVICE:
        raise JointMigrationError(
            ERR_GPU_FORBIDDEN,
            f"Device {device!r} is forbidden; formal 0.6B contract requires CPU-only ({REQUIRED_DEVICE!r})",
        )
    return REQUIRED_DEVICE


def _validate_contract_dtype(dtype: Any) -> str:
    raw = str(dtype or REQUIRED_DTYPE).strip().lower()
    if raw in ("float32", "fp32"):
        return REQUIRED_DTYPE
    raise JointMigrationError(
        ERR_UNSUPPORTED_DTYPE,
        f"Inference dtype {dtype!r} is forbidden; formal 0.6B contract requires CPU float32 ({REQUIRED_DTYPE!r})",
    )


def _normalize_watch_dirs(watch_dirs: Sequence[str] | None) -> tuple[str, ...]:
    if not watch_dirs:
        return DEFAULT_WATCH_DIRS
    out: list[str] = []
    for item in watch_dirs:
        clean = normalize_rel_path(str(item)).strip("/")
        if clean and clean not in out:
            out.append(clean)
    return tuple(out) if out else DEFAULT_WATCH_DIRS


def _normalize_watch_suffixes(watch_suffixes: Sequence[str] | None) -> tuple[str, ...]:
    if not watch_suffixes:
        return DEFAULT_WATCH_SUFFIXES
    out: list[str] = []
    for item in watch_suffixes:
        s = str(item).strip().lower()
        if not s:
            continue
        if not s.startswith("."):
            s = "." + s
        if s not in out:
            out.append(s)
    return tuple(out) if out else DEFAULT_WATCH_SUFFIXES


def _is_under_watch_dirs(rel_path: str, watch_dirs: Sequence[str], watch_suffixes: Sequence[str]) -> bool:
    norm = canonical_index_path(rel_path)
    if not any(norm.lower().endswith(sfx) for sfx in watch_suffixes):
        return False
    parts = norm.split("/")
    if not parts:
        return False
    for wd in watch_dirs:
        wd_clean = canonical_index_path(wd).rstrip("/")
        if norm == wd_clean or norm.startswith(wd_clean + "/"):
            return True
    return False


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid4().hex}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _error_code_from_exception(exc: BaseException, default: str) -> str:
    if isinstance(exc, JointMigrationError):
        return exc.error_code
    if isinstance(exc, VectorMigrationError):
        return exc.error_code
    if isinstance(exc, SharedEmbeddingError):
        code = str(exc.error_code or "").upper()
        if "FINGERPRINT" in code or "WEIGHTS_SHA256" in code:
            return ERR_MODEL_FINGERPRINT_MISMATCH
        if "UNAVAILABLE" in code or "BUSY" in code:
            return ERR_SHARED_EMBEDDING_UNAVAILABLE
        if "CONFIG" in code or "DIMENSION" in code:
            return ERR_JOINT_CONFIG_INVALID
        return code or default
    return default


# ---------------------------------------------------------------------------
# Trusted Joint Migration Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JointMigrationConfig:
    """Strictly validated server-side configuration for reextract + 0.6B vector migration."""

    enabled: bool = True
    mode: str = "shared_embedding"  # "shared_embedding" | "local_embedder"
    dimensions: int = REQUIRED_DIMENSIONS
    device: str = REQUIRED_DEVICE
    dtype: str = REQUIRED_DTYPE
    model_id: str = DEFAULT_MODEL_ID
    model_dir: str = DEFAULT_MODEL_DIR
    weights_sha256: str = EXPECTED_WEIGHTS_SHA256

    # Shared embedding loopback service binding (mode == "shared_embedding")
    shared_client_config: SharedEmbeddingClientConfig | None = None
    endpoint: str | None = None
    host: str = DEFAULT_SHARED_EMBEDDING_HOST
    port: int = DEFAULT_SHARED_EMBEDDING_PORT
    token: str | None = field(default=None, repr=False)
    token_file: str | None = None
    timeout_seconds: float = 30.0
    max_batch_size: int = 32

    # Local embedder option (mode == "local_embedder")
    worker_python: str | None = None
    prefer_subprocess: bool = False
    cpu_threads: int | None = None

    # ReMe 3.4.1 store layout & watch scope
    metadata_dir: str = "metadata"
    store_name: str = "default"
    store_version: str = "v1"
    cache_version: str = "v1"
    embedding_store_name: str = "default"
    as_embedding_name: str = "default"
    watch_dirs: tuple[str, ...] = DEFAULT_WATCH_DIRS
    watch_suffixes: tuple[str, ...] = DEFAULT_WATCH_SUFFIXES
    # Optional explicit tokenizer override (None -> follow live store / existing journal policy)
    tokenizer_backend: str | None = None
    tokenizer_filter_stopwords: bool | None = None
    tokenizer_stopwords_path: str | None = None

    # Live runtime cutover safety policy
    require_live_runtime: bool | None = None  # None -> True when app_context is present, False offline
    allow_watcher_pause: bool = False
    allow_backfill_cancel: bool = True
    live_op_timeout_seconds: float = 30.0

    # Trusted in-process injection hooks (for hosted wiring or deterministic offline tests)
    async_transport: httpx.AsyncBaseTransport | None = field(default=None, repr=False, compare=False)
    sync_transport: httpx.BaseTransport | None = field(default=None, repr=False, compare=False)
    embedder_factory: Callable[[str], Any] | None = field(default=None, repr=False, compare=False)
    query_side_safety_checker: Callable[[Any, str], tuple[bool, str | None]] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    # Internal test-only fault injection (never exposed on public HTTP/RPC API)
    _fail_stage: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, "enabled must be an explicit boolean")
        norm_mode = str(self.mode or "").strip().lower()
        if norm_mode not in {"shared_embedding", "local_embedder"}:
            raise JointMigrationError(
                ERR_JOINT_CONFIG_INVALID,
                f"Unsupported joint migration mode {self.mode!r}; expected 'shared_embedding' or 'local_embedder'",
            )
        object.__setattr__(self, "mode", norm_mode)
        object.__setattr__(self, "dimensions", _validate_contract_dimensions(self.dimensions))
        object.__setattr__(self, "device", _validate_contract_device(self.device))
        object.__setattr__(self, "dtype", _validate_contract_dtype(self.dtype))
        try:
            object.__setattr__(self, "model_id", validate_model_id(self.model_id))
            object.__setattr__(self, "weights_sha256", validate_sha256(self.weights_sha256, field_name="weights_sha256"))
        except SharedEmbeddingError as exc:
            raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, str(exc)) from exc

        object.__setattr__(self, "watch_dirs", _normalize_watch_dirs(self.watch_dirs))
        object.__setattr__(self, "watch_suffixes", _normalize_watch_suffixes(self.watch_suffixes))

        if self.tokenizer_backend is not None:
            raw_tok = str(self.tokenizer_backend).strip()
            if not raw_tok:
                object.__setattr__(self, "tokenizer_backend", None)
            else:
                try:
                    object.__setattr__(self, "tokenizer_backend", normalize_tokenizer_backend(raw_tok))
                except VectorMigrationError as exc:
                    raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, str(exc)) from exc
        if self.tokenizer_filter_stopwords is not None and type(self.tokenizer_filter_stopwords) is not bool:
            raise JointMigrationError(
                ERR_JOINT_CONFIG_INVALID,
                "tokenizer_filter_stopwords must be an explicit boolean when provided",
            )
        if self.tokenizer_stopwords_path is not None:
            cleaned_sw = str(self.tokenizer_stopwords_path).strip()
            object.__setattr__(self, "tokenizer_stopwords_path", cleaned_sw or None)

        if not self.enabled:
            return

        if norm_mode == "shared_embedding":
            if self.shared_client_config is not None:
                cfg = self.shared_client_config
                _validate_contract_dimensions(cfg.dimensions)
                if cfg.expected_weights_sha256 != self.weights_sha256:
                    raise JointMigrationError(
                        ERR_MODEL_FINGERPRINT_MISMATCH,
                        "shared_client_config.expected_weights_sha256 does not match JointMigrationConfig.weights_sha256",
                    )
                if cfg.model_id != self.model_id:
                    raise JointMigrationError(
                        ERR_MODEL_FINGERPRINT_MISMATCH,
                        "shared_client_config.model_id does not match JointMigrationConfig.model_id",
                    )
            else:
                # Validate endpoint/port/token strictly fail-closed via SharedEmbeddingClientConfig.
                try:
                    resolved_cfg = SharedEmbeddingClientConfig.from_env(
                        env={},  # explicit values only here; from_env() populates env explicitly
                        space_id="default",
                        token=self.token,
                        token_file=self.token_file,
                        endpoint=self.endpoint,
                        host=self.host,
                        port=self.port,
                        model_id=self.model_id,
                        expected_weights_sha256=self.weights_sha256,
                        dimensions=self.dimensions,
                        timeout_seconds=self.timeout_seconds,
                        max_batch_size=self.max_batch_size,
                    )
                except SharedEmbeddingError as exc:
                    raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, str(exc)) from exc
                object.__setattr__(self, "shared_client_config", resolved_cfg)

    def client_config_for_space(self, space_id: str) -> SharedEmbeddingClientConfig:
        if self.shared_client_config is None:
            raise JointMigrationError(
                ERR_JOINT_CONFIG_INVALID,
                "shared_client_config is unavailable for current joint migration mode",
            )
        return self.shared_client_config.with_space(validate_space_id(space_id, default="default"))

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        space_id: str = "default",
        default_allow_watcher_pause: bool = False,
        **overrides: Any,
    ) -> "JointMigrationConfig | None":
        """Resolve joint migration config from trusted env vars.

        Supports both ``STENO_JOINT_VECTOR_MIGRATION`` and ``STENO_REEXTRACT_JOINT_06B``
        (used by ``managed_backend.py``). Returns ``None`` ONLY when both are unset or
        explicitly falsey. When enabled (or malformed/conflicting), validates strictly and
        raises ``JointMigrationError`` on error.
        """
        src = os.environ if env is None else env
        if "enabled" in overrides:
            enabled = overrides.pop("enabled")
            if type(enabled) is not bool:
                raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, "enabled must be an explicit boolean")
        else:
            enabled = _resolve_joint_toggle_env(src)
        if not enabled:
            return None

        mode = str(overrides.pop("mode", src.get(ENV_JOINT_VECTOR_MODE) or "shared_embedding")).strip().lower()

        raw_dims = overrides.pop("dimensions", None)
        if raw_dims is None:
            env_dims = str(src.get(ENV_JOINT_VECTOR_DIMENSIONS) or "").strip()
            if env_dims:
                try:
                    raw_dims = int(env_dims)
                except ValueError as exc:
                    raise JointMigrationError(
                        ERR_UNSUPPORTED_DIMENSION,
                        f"Invalid {ENV_JOINT_VECTOR_DIMENSIONS}: {env_dims!r}",
                    ) from exc
            else:
                raw_dims = REQUIRED_DIMENSIONS
        dims = _validate_contract_dimensions(raw_dims)

        device = _validate_contract_device(overrides.pop("device", src.get(ENV_JOINT_VECTOR_DEVICE) or REQUIRED_DEVICE))
        dtype = _validate_contract_dtype(overrides.pop("dtype", src.get(ENV_JOINT_VECTOR_DTYPE) or REQUIRED_DTYPE))

        allow_watcher_pause = overrides.pop(
            "allow_watcher_pause",
            _parse_strict_bool_env(src, ENV_JOINT_VECTOR_ALLOW_WATCHER_PAUSE, default=default_allow_watcher_pause),
        )
        allow_backfill_cancel = overrides.pop(
            "allow_backfill_cancel",
            _parse_strict_bool_env(src, ENV_JOINT_VECTOR_ALLOW_BACKFILL_CANCEL, default=True),
        )
        req_live = overrides.pop("require_live_runtime", None)
        if req_live is None and ENV_JOINT_VECTOR_REQUIRE_LIVE_RUNTIME in src:
            req_live = _parse_strict_bool_env(src, ENV_JOINT_VECTOR_REQUIRE_LIVE_RUNTIME, default=True)

        store_name = str(overrides.pop("store_name", src.get(ENV_JOINT_VECTOR_STORE_NAME) or "default")).strip() or "default"
        store_version = str(overrides.pop("store_version", src.get(ENV_JOINT_VECTOR_STORE_VERSION) or "v1")).strip() or "v1"
        cache_version = str(overrides.pop("cache_version", src.get(ENV_JOINT_VECTOR_CACHE_VERSION) or "v1")).strip() or "v1"
        emb_store_name = (
            str(overrides.pop("embedding_store_name", src.get(ENV_JOINT_VECTOR_EMBEDDING_STORE_NAME) or "default")).strip()
            or "default"
        )
        as_emb_name = (
            str(overrides.pop("as_embedding_name", src.get(ENV_JOINT_VECTOR_AS_EMBEDDING_NAME) or "default")).strip()
            or "default"
        )
        raw_tok_backend = overrides.pop("tokenizer_backend", src.get(ENV_JOINT_VECTOR_TOKENIZER))
        tok_backend = str(raw_tok_backend).strip() if raw_tok_backend is not None else None
        tok_backend = tok_backend or None

        shared_cfg = overrides.pop("shared_client_config", None)
        if mode == "shared_embedding" and shared_cfg is None:
            try:
                shared_cfg = SharedEmbeddingClientConfig.from_env(
                    env=src,
                    space_id=validate_space_id(space_id, default="default"),
                    token=overrides.pop("token", None),
                    token_file=overrides.pop("token_file", None),
                    endpoint=overrides.pop("endpoint", None),
                    host=overrides.pop("host", None),
                    port=overrides.pop("port", None),
                    dimensions=dims,
                )
            except SharedEmbeddingError as exc:
                raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, str(exc)) from exc

        model_id = overrides.pop(
            "model_id",
            shared_cfg.model_id if shared_cfg is not None else DEFAULT_MODEL_ID,
        )
        weights_sha = overrides.pop(
            "weights_sha256",
            shared_cfg.expected_weights_sha256 if shared_cfg is not None else EXPECTED_WEIGHTS_SHA256,
        )

        return cls(
            enabled=True,
            mode=mode,
            dimensions=dims,
            device=device,
            dtype=dtype,
            model_id=model_id,
            weights_sha256=weights_sha,
            shared_client_config=shared_cfg,
            store_name=store_name,
            store_version=store_version,
            cache_version=cache_version,
            embedding_store_name=emb_store_name,
            as_embedding_name=as_emb_name,
            tokenizer_backend=tok_backend,
            allow_watcher_pause=allow_watcher_pause,
            allow_backfill_cancel=allow_backfill_cancel,
            require_live_runtime=req_live,
            **overrides,
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "JointMigrationConfig | None":
        """Build a validated ``JointMigrationConfig`` from a trusted server-side dict."""
        if not isinstance(raw, Mapping):
            raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, f"Expected mapping config, got {type(raw).__name__}")
        enabled = raw.get("enabled", True)
        if type(enabled) is not bool:
            raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, "config['enabled'] must be an explicit boolean")
        if not enabled:
            return None
        allowed_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(raw.keys()) - allowed_fields)
        if unknown:
            raise JointMigrationError(
                ERR_JOINT_CONFIG_INVALID,
                f"Unknown joint migration config field(s): {', '.join(unknown)}",
            )
        return cls(**dict(raw))


# ---------------------------------------------------------------------------
# Bridge: shared_embedding <-> vector_migration VerifiedModelIdentity
# ---------------------------------------------------------------------------


def build_shared_verified_identity(
    client_config: SharedEmbeddingClientConfig,
    *,
    model_dir: str = DEFAULT_MODEL_DIR,
) -> VerifiedModelIdentity:
    """Build a ``vector_migration.VerifiedModelIdentity`` aligned with ``SharedEmbeddingAsEmbedding``.

    Crucially uses the EXACT same ``vector_space`` and ``vector_space_id`` as
    ``SharedEmbeddingAsEmbedding`` so shadow ``LocalEmbeddingStore`` caches,
    ``atomic_swap_vector_index``, ``verify_vector_index``, ``VectorIndexQuerier``, and
    the live ``LocalEmbeddingStore`` share one unified, 4B-isolated 0.6B vector space!
    """
    _validate_contract_dimensions(client_config.dimensions)
    shared_fp = client_config.fingerprint
    q_sha = sha256_text(QUERY_INSTRUCT)
    d_sha = sha256_text(DOCUMENT_PREFIX)

    # Bind BOTH exact safetensors SHA-256 and full shared_embedding contract digest.
    file_sha_map = {
        "model.safetensors": shared_fp.weights_sha256,
        "shared_embedding_fingerprint": shared_fp.digest,
    }
    vm_fp = compute_vm_model_fingerprint(
        model_id=CANONICAL_MODEL_ID,
        file_sha256=file_sha_map,
        dimensions=REQUIRED_DIMENSIONS,
        max_length=MAX_LENGTH,
        query_template_sha256=q_sha,
        document_template_sha256=d_sha,
        pooling_mode=POOLING_MODE,
        eos_token_id=EXPECTED_EOS_TOKEN_ID,
        mrl_slice_before_l2=True,
        l2_normalized=True,
    )

    # Match SharedEmbeddingAsEmbedding.vector_space & BaseAsEmbedding.vector_space_id exactly.
    as_emb_probe = create_shared_embedding_component(client_config)
    vector_space = as_emb_probe.vector_space
    vector_space_id = as_emb_probe.vector_space_id

    return VerifiedModelIdentity(
        model_id=CANONICAL_MODEL_ID,
        shared_model_id=client_config.model_id,
        model_dir=str(model_dir),
        weights_file=str(Path(model_dir) / "model.safetensors"),
        weights_size_bytes=EXPECTED_WEIGHTS_SIZE_BYTES,
        weights_sha256=shared_fp.weights_sha256,
        file_sha256=file_sha_map,
        dimensions=REQUIRED_DIMENSIONS,
        native_hidden_size=NATIVE_HIDDEN_SIZE,
        mrl_slice_before_l2=True,
        l2_normalized=True,
        pooling_mode=POOLING_MODE,
        eos_token_id=EXPECTED_EOS_TOKEN_ID,
        max_length=MAX_LENGTH,
        query_prefix=QUERY_INSTRUCT,
        query_template_sha256=q_sha,
        document_prefix=DOCUMENT_PREFIX,
        document_template_sha256=d_sha,
        inference_dtype=REQUIRED_DTYPE,
        model_fingerprint=vm_fp,
        vector_space=vector_space,
        vector_space_id=vector_space_id,
    )


class SharedEmbeddingShadowEmbedder(BaseAsEmbedding):
    """Unified adapter usable by ``vector_migration`` shadow builder/querier AND ``LocalEmbeddingStore``.

    Delegates every document/query encode call to the shared local 0.6B loopback service
    (NEVER falling back to 4B or port 18883) while exposing ``VerifiedModelIdentity`` aligned
    with ``SharedEmbeddingAsEmbedding.vector_space_id``.
    """

    credential_cls = object  # type: ignore[assignment]
    default_endpoint = ""
    supports_query_prefix: bool = True

    def __init__(
        self,
        client_config: SharedEmbeddingClientConfig,
        *,
        model_dir: str = DEFAULT_MODEL_DIR,
        async_transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
        **kwargs: Any,
    ) -> None:
        validate_dimensions(client_config.dimensions)
        kwargs.setdefault("dimensions", REQUIRED_DIMENSIONS)
        kwargs.setdefault("backend", SHARED_EMBEDDING_BACKEND)
        super().__init__(**kwargs)
        self._client_config = client_config
        self._identity = build_shared_verified_identity(client_config, model_dir=model_dir)
        self._async_transport = async_transport
        self._sync_transport = sync_transport
        self._async_client: SharedEmbeddingClient | None = None
        self._sync_client: SyncSharedEmbeddingClient | None = None

    @property
    def client_config(self) -> SharedEmbeddingClientConfig:
        return self._client_config

    @property
    def identity(self) -> VerifiedModelIdentity:
        return self._identity

    @property
    def dimensions(self) -> int:
        return REQUIRED_DIMENSIONS

    @property
    def vector_space(self) -> tuple[str, ...]:
        return self._identity.vector_space

    @property
    def vector_space_id(self) -> str:
        return self._identity.vector_space_id

    @property
    def model_fingerprint(self) -> str:
        return self._identity.model_fingerprint

    @staticmethod
    def format_input(text: str, *, is_query: bool = False) -> str:
        return format_embedding_input(text, is_query=is_query)

    def _get_sync_client(self) -> SyncSharedEmbeddingClient:
        if self._sync_client is None:
            self._sync_client = SyncSharedEmbeddingClient(
                self._client_config,
                transport=self._sync_transport,
            )
        return self._sync_client

    def _get_async_client(self) -> SharedEmbeddingClient:
        if self._async_client is None:
            self._async_client = SharedEmbeddingClient(
                self._client_config,
                transport=self._async_transport,
            )
        return self._async_client

    def verify_server_sync(self) -> dict[str, Any]:
        return self._get_sync_client().verify_server()

    def initialize_model(self) -> None:
        if self._async_transport is not None and self._sync_transport is None:
            # Async-only injected transport cannot be probed synchronously; verify on first async call.
            return
        self.verify_server_sync()

    def encode_sync(self, inputs: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not inputs:
            return np.empty((0, REQUIRED_DIMENSIONS), dtype=np.float32)
        vectors = self._get_sync_client().embed_texts(
            [str(x) for x in inputs],
            is_query=bool(is_query),
            space_id=self._client_config.space_id,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_documents_sync(self, texts: Sequence[str]) -> np.ndarray:
        return self.encode_sync(texts, is_query=False)

    def encode_queries_sync(self, queries: Sequence[str]) -> np.ndarray:
        return self.encode_sync(queries, is_query=True)

    async def __call__(
        self,
        inputs: list[Any],
        *,
        is_query: bool = False,
        **kwargs: Any,
    ) -> list[list[float]]:
        del kwargs
        if not inputs:
            return []
        return await self._get_async_client().embed_texts(
            [str(x) for x in inputs],
            is_query=bool(is_query),
            space_id=self._client_config.space_id,
        )

    async def embed_query(self, query: str, **kwargs: Any) -> list[float]:
        del kwargs
        return await self._get_async_client().embed_query(query, space_id=self._client_config.space_id)

    async def embed_queries(self, queries: list[str], **kwargs: Any) -> list[list[float]]:
        del kwargs
        if not queries:
            return []
        return await self._get_async_client().embed_queries(queries, space_id=self._client_config.space_id)

    async def _close(self) -> None:
        if self._async_client is not None:
            await self._async_client.aclose()
            self._async_client = None
        if self._sync_client is not None:
            self._sync_client.close()
            self._sync_client = None

    def close_sync(self) -> None:
        if self._sync_client is not None:
            self._sync_client.close()
            self._sync_client = None
        if self._async_client is not None:
            client = self._async_client
            self._async_client = None
            try:
                asyncio.run(client.aclose())
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Live ReMe Runtime Discovery & Safety Inspection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveRuntimeSafetyReport:
    """Explicit assessment of whether a live ReMe runtime can cut over safely."""

    safe: bool
    has_live_app: bool
    live_file_store_started: bool
    blocking_code: str | None = None
    blocking_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    active_watchers: tuple[str, ...] = ()
    has_active_backfill: bool = False
    store_name: str = "default"
    embedding_store_name: str = "default"
    as_embedding_name: str = "default"
    current_vector_space_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "safe": self.safe,
            "hasLiveApp": self.has_live_app,
            "liveFileStoreStarted": self.live_file_store_started,
            "blockingCode": self.blocking_code,
            "blockingReasons": list(self.blocking_reasons),
            "warnings": list(self.warnings),
            "activeWatchers": list(self.active_watchers),
            "hasActiveBackfill": self.has_active_backfill,
            "storeName": self.store_name,
            "embeddingStoreName": self.embedding_store_name,
            "asEmbeddingName": self.as_embedding_name,
            "currentVectorSpaceId": self.current_vector_space_id,
        }


def _get_runtime_slot(app_context: Any) -> dict[str, Any]:
    if app_context is None:
        return {}
    meta = getattr(app_context, "metadata", None)
    if not isinstance(meta, dict):
        return {}
    raw = meta.get(META_JOINT_RUNTIME_KEY)
    return raw if isinstance(raw, dict) else {}


def _resolve_live_event_loop(app_context: Any) -> asyncio.AbstractEventLoop | None:
    """Discover the running asyncio event loop that owns ``app_context``."""
    slot = _get_runtime_slot(app_context)
    candidate = slot.get("loop")
    if isinstance(candidate, asyncio.AbstractEventLoop) and candidate.is_running() and not candidate.is_closed():
        return candidate

    # Check any active BackgroundJob task or LocalFileStore backfill task.
    if app_context is not None:
        jobs = getattr(app_context, "jobs", None)
        if isinstance(jobs, dict):
            for job in jobs.values():
                task = getattr(job, "_task", None)
                if task is not None and hasattr(task, "get_loop"):
                    try:
                        loop = task.get_loop()
                        if loop.is_running() and not loop.is_closed():
                            return loop
                    except Exception:
                        pass
        components = getattr(app_context, "components", None)
        if isinstance(components, dict):
            for store in (components.get(ComponentEnum.FILE_STORE.value) or {}).values():
                for candidate_task in (
                    getattr(store, "_embedding_backfill_task", None),
                    getattr(getattr(store, "__steno_warmup", None), "task", None),
                ):
                    if candidate_task is not None and hasattr(candidate_task, "get_loop"):
                        try:
                            loop = candidate_task.get_loop()
                            if loop.is_running() and not loop.is_closed():
                                return loop
                        except Exception:
                            pass

    try:
        running = asyncio.get_running_loop()
        if running.is_running() and not running.is_closed():
            return running
    except RuntimeError:
        pass
    return None


def _run_on_live_loop(
    loop: asyncio.AbstractEventLoop,
    coro: Any,
    *,
    timeout: float = 30.0,
) -> Any:
    """Execute a coroutine safely on ``loop`` from a worker thread (fail-closed on same-thread deadlock)."""
    try:
        current = asyncio.get_running_loop()
    except RuntimeError:
        current = None
    if current is loop:
        coro.close()
        raise JointMigrationError(
            ERR_LIVE_RUNTIME_UNREACHABLE,
            "Cannot blockingly coordinate live ReMe runtime from inside its own running event loop thread",
        )
    if not loop.is_running() or loop.is_closed():
        coro.close()
        raise JointMigrationError(
            ERR_LIVE_RUNTIME_UNREACHABLE,
            "Live ReMe application event loop is not running; refusing unsafe cross-thread index mutation",
        )
    fut = asyncio.run_coroutine_threadsafe(coro, loop)
    try:
        return fut.result(timeout=max(1.0, float(timeout)))
    except TimeoutError as exc:
        fut.cancel()
        raise JointMigrationError(
            ERR_LIVE_RUNTIME_UNREACHABLE,
            f"Timed out coordinating live ReMe runtime operation after {timeout:.1f}s",
        ) from exc


def _run_async_helper(coro: Any) -> Any:
    """Run a standalone async coroutine safely whether or not the caller thread has a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    result_box: dict[str, Any] = {}
    err_box: dict[str, BaseException] = {}

    def _runner() -> None:
        try:
            result_box["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            err_box["error"] = exc

    t = threading.Thread(target=_runner, name="steno-joint-async-helper", daemon=True)
    t.start()
    t.join()
    if "error" in err_box:
        raise err_box["error"]
    return result_box.get("value")


def _find_file_store_watcher_jobs(app_context: Any, *, store_name: str) -> list[tuple[str, Any]]:
    """Return all background jobs on ``app_context`` that watch/write ``file_store:<store_name>``."""
    if app_context is None:
        return []
    jobs = getattr(app_context, "jobs", None)
    if not isinstance(jobs, dict):
        return []
    matched: list[tuple[str, Any]] = []
    for jname, job in jobs.items():
        if jname == "index_update_loop":
            matched.append((jname, job))
            continue
        cfg_jobs = getattr(getattr(app_context, "app_config", None), "jobs", None)
        job_cfg = cfg_jobs.get(jname) if isinstance(cfg_jobs, dict) else None
        steps = getattr(job_cfg, "steps", None) or []
        for st in steps:
            st_dump = st.model_dump() if hasattr(st, "model_dump") else (dict(st) if isinstance(st, Mapping) else {})
            if st_dump.get("monitor_type") == "file_store" and st_dump.get("monitor_name", "default") == store_name:
                matched.append((jname, job))
                break
    return matched


def _is_background_job_active(job: Any) -> bool:
    if job is None:
        return False
    if not getattr(job, "is_started", False):
        return False
    task = getattr(job, "_task", None)
    stop_evt = getattr(job, "_stop_event", None)
    if task is not None and not task.done():
        if stop_evt is None or not stop_evt.is_set():
            return True
    return False


def inspect_live_vector_index_readonly(
    workspace_dir: str | Path,
    *,
    metadata_dir: str = "metadata",
    store_name: str = "default",
    store_version: str = "v1",
) -> dict[str, Any]:
    """Read-only live 3.4.1 index inspection safe while ``LocalFileStore`` holds SQLite WAL open.

    Unlike ``vector_migration.inspect_live_vector_index`` (which switches SQLite to DELETE mode
    via ``checkpoint_journal_sqlite`` and fails with ``database is locked`` while a live
    ``IndexJournal`` connection is open), this helper uses read-only SQLite queries and never
    mutates journal mode or acquires an exclusive write lock.
    """
    ws = Path(workspace_dir).resolve()
    meta = (ws / metadata_dir).resolve()
    manifest_file = manifest_path_for_metadata(meta)
    manifest: dict[str, Any] | None = None
    if manifest_file.is_file():
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            manifest = {"_corrupted": True}

    jroot = journal_root_for_metadata(meta, store_name=store_name, store_version=store_version)
    legacy_chunks = meta / "file_store" / f"file_chunks_{store_name}_{store_version}.jsonl.zst"
    auth_state, auth_digest = _snapshot_authoritative_index_state(
        meta,
        store_name=store_name,
        store_version=store_version,
    )
    emb_dir = meta / "embedding_store"
    emb_caches = sorted(p.name for p in emb_dir.glob("*.npz")) if emb_dir.is_dir() else []

    return {
        "workspace_dir": str(ws),
        "metadata_dir": str(meta),
        "has_journal": (jroot / "index.sqlite3").is_file(),
        "has_legacy_chunks": legacy_chunks.is_file(),
        "has_vector_space_manifest": manifest_file.is_file(),
        "manifest": manifest,
        "live_authoritative_digest": auth_digest,
        "authoritative_state": auth_state,
        "embedding_store_caches": emb_caches,
    }


def _invalidate_live_store_derived_caches(file_store: LocalFileStore) -> None:
    """Clear in-memory vector matrix and Twinwake derived caches on a live LocalFileStore."""
    file_store._invalidate_vector_matrix_cache()  # pylint: disable=protected-access
    if hasattr(file_store, "__steno_due_cache"):
        try:
            delattr(file_store, "__steno_due_cache")
        except Exception:
            pass
    warm = getattr(file_store, "__steno_warmup", None)
    if warm is not None and hasattr(warm, "tracks"):
        try:
            warm.tracks = None
        except Exception:
            pass


def _get_live_components(
    app_context: Any,
    config: JointMigrationConfig,
) -> tuple[Any | None, Any | None, Any | None]:
    if app_context is None:
        return None, None, None
    comps = getattr(app_context, "components", None)
    if not isinstance(comps, dict):
        return None, None, None
    file_store = (comps.get(ComponentEnum.FILE_STORE.value) or {}).get(config.store_name)
    emb_store = (comps.get(ComponentEnum.EMBEDDING_STORE.value) or {}).get(config.embedding_store_name)
    if emb_store is None and file_store is not None:
        emb_store = getattr(file_store, "embedding_store", None)
    as_emb = (comps.get(ComponentEnum.AS_EMBEDDING.value) or {}).get(config.as_embedding_name)
    if as_emb is None and emb_store is not None:
        as_emb = getattr(emb_store, "as_embedding", None)
    return file_store, emb_store, as_emb


def inspect_live_runtime_safety(
    app_context: Any,
    config: JointMigrationConfig,
    *,
    space_id: str = "default",
    check_maintenance_lock: bool = True,
) -> LiveRuntimeSafetyReport:
    """Inspect live watcher, LocalFileStore, LocalEmbeddingStore, and query-side safety.

    Strictly fail-closed: any active unpausable watcher, corrupted/non-transactional store,
    missing embedding_store, unreachable event loop, busy lock, or unsafe query side blocks
    migration rather than faking a successful cutover.
    """
    require_live = config.require_live_runtime
    if require_live is None:
        require_live = app_context is not None

    blocking_reasons: list[str] = []
    warnings: list[str] = []
    blocking_code: str | None = None

    def _block(code: str, msg: str) -> None:
        nonlocal blocking_code
        if blocking_code is None:
            blocking_code = code
        blocking_reasons.append(f"{code}: {msg}")

    if app_context is None:
        if require_live:
            _block(
                ERR_LIVE_RUNTIME_UNREACHABLE,
                "require_live_runtime=True but no ReMe ApplicationContext is attached",
            )
            return LiveRuntimeSafetyReport(
                safe=False,
                has_live_app=False,
                live_file_store_started=False,
                blocking_code=blocking_code,
                blocking_reasons=tuple(blocking_reasons),
                store_name=config.store_name,
                embedding_store_name=config.embedding_store_name,
                as_embedding_name=config.as_embedding_name,
            )
        warnings.append("Running in offline disk-only mode without a live ReMe ApplicationContext")
        return LiveRuntimeSafetyReport(
            safe=True,
            has_live_app=False,
            live_file_store_started=False,
            warnings=tuple(warnings),
            store_name=config.store_name,
            embedding_store_name=config.embedding_store_name,
            as_embedding_name=config.as_embedding_name,
        )

    file_store, emb_store, as_emb = _get_live_components(app_context, config)
    watcher_jobs = _find_file_store_watcher_jobs(app_context, store_name=config.store_name)
    active_watchers = tuple(jname for jname, job in watcher_jobs if _is_background_job_active(job))

    # 1. Watcher safety gate
    if active_watchers and not config.allow_watcher_pause:
        _block(
            ERR_LIVE_WATCHER_UNSAFE,
            f"Live file_store watcher(s) active: {', '.join(active_watchers)}; "
            "stop watcher or enable explicit allow_watcher_pause=True before vector migration",
        )

    # 2. LocalFileStore & LocalEmbeddingStore safety gate
    fs_started = bool(file_store is not None and getattr(file_store, "is_started", False))
    current_vs_id: str | None = None
    has_active_backfill = False

    if file_store is None:
        _block(
            ERR_LIVE_INDEX_UNSAFE,
            f"Live file_store '{config.store_name}' not found on ApplicationContext",
        )
    elif type(file_store) is not LocalFileStore:
        _block(
            ERR_LIVE_INDEX_UNSAFE,
            f"Live file_store '{config.store_name}' has unsupported backend {type(file_store).__name__}; "
            "atomic journal cutover requires LocalFileStore",
        )
    else:
        if getattr(file_store, "_index_failed", False):
            _block(
                ERR_LIVE_INDEX_UNSAFE,
                f"Live file_store '{config.store_name}' is in _index_failed state; recover before migrating",
            )
        if getattr(file_store, "_closing", False):
            _block(
                ERR_LIVE_INDEX_UNSAFE,
                f"Live file_store '{config.store_name}' is closing; refusing cutover",
            )
        if getattr(file_store, "store_version", "v1") != config.store_version:
            _block(
                ERR_LIVE_INDEX_UNSAFE,
                f"Live file_store store_version={getattr(file_store, 'store_version', None)!r} "
                f"does not match configured store_version={config.store_version!r}",
            )
        if fs_started and not file_store.transactional_index_enabled:
            _block(
                ERR_LIVE_INDEX_UNSAFE,
                f"Live file_store '{config.store_name}' does not have transactional IndexJournal enabled",
            )
        if type(file_store.file_graph) is not LocalFileGraph:
            _block(
                ERR_LIVE_INDEX_UNSAFE,
                f"Live file_store file_graph {type(file_store.file_graph).__name__} is not LocalFileGraph",
            )
        if file_store.keyword_index is not None and type(file_store.keyword_index) is not BM25Index:
            _block(
                ERR_LIVE_INDEX_UNSAFE,
                f"Live file_store keyword_index {type(file_store.keyword_index).__name__} is not BM25Index",
            )
        if file_store.embedding_store is None or not isinstance(file_store.embedding_store, LocalEmbeddingStore):
            _block(
                ERR_LIVE_INDEX_UNSAFE,
                f"Live file_store '{config.store_name}' has no LocalEmbeddingStore attached; "
                "refusing cutover because post-switch queries/writes would not use 0.6B vectors",
            )
        else:
            try:
                current_vs_id = file_store.embedding_store.vector_space_id
            except Exception:
                current_vs_id = None

        backfill_task = getattr(file_store, "_embedding_backfill_task", None)
        has_active_backfill = bool(backfill_task is not None and not backfill_task.done())
        if has_active_backfill and not config.allow_backfill_cancel:
            _block(
                ERR_LIVE_BACKFILL_ACTIVE,
                f"Live file_store '{config.store_name}' has an active embedding backfill task; "
                "wait for backfill completion or set allow_backfill_cancel=True",
            )

        if check_maintenance_lock and fs_started:
            mlock = getattr(file_store, "_maintenance_lock", None)
            if mlock is not None and mlock.locked():
                _block(
                    ERR_LIVE_INDEX_BUSY,
                    f"Live file_store '{config.store_name}' maintenance lock is currently held by another operation",
                )

    if emb_store is None and file_store is not None and getattr(file_store, "embedding_store", None) is None:
        # Already recorded above.
        pass
    elif emb_store is not None and not isinstance(emb_store, LocalEmbeddingStore):
        _block(
            ERR_LIVE_INDEX_UNSAFE,
            f"Live embedding_store '{config.embedding_store_name}' is {type(emb_store).__name__}, expected LocalEmbeddingStore",
        )

    # 3. Live event-loop reachability gate (mandatory when file_store is started or watchers are active)
    if fs_started or active_watchers:
        loop = _resolve_live_event_loop(app_context)
        if loop is None:
            _block(
                ERR_LIVE_RUNTIME_UNREACHABLE,
                "Live LocalFileStore/watcher is started, but its owning asyncio event loop is not registered/discoverable; "
                "call configure_joint_migration(app) or install_joint_migration_on_app(app) on the host runtime",
            )

    # 4. External/custom query-side readiness checker (if configured on config or app_context runtime)
    checker = config.query_side_safety_checker or _get_runtime_slot(app_context).get("query_side_safety_checker")
    if callable(checker):
        try:
            q_ok, q_reason = checker(app_context, space_id)
        except Exception as exc:  # noqa: BLE001
            _block(
                ERR_LIVE_QUERY_SIDE_UNSAFE,
                f"Query-side safety checker raised {type(exc).__name__}: {exc}",
            )
        else:
            if not q_ok:
                _block(
                    ERR_LIVE_QUERY_SIDE_UNSAFE,
                    str(q_reason or "Query side reported unsafe for 0.6B cutover"),
                )

    del as_emb  # inspected via emb_store
    return LiveRuntimeSafetyReport(
        safe=len(blocking_reasons) == 0,
        has_live_app=True,
        live_file_store_started=fs_started,
        blocking_code=blocking_code,
        blocking_reasons=tuple(blocking_reasons),
        warnings=tuple(warnings),
        active_watchers=active_watchers,
        has_active_backfill=has_active_backfill,
        store_name=config.store_name,
        embedding_store_name=config.embedding_store_name,
        as_embedding_name=config.as_embedding_name,
        current_vector_space_id=current_vs_id,
    )


# ---------------------------------------------------------------------------
# Shadow Corpus Merge & Source-Version Sync Helpers
# ---------------------------------------------------------------------------


def _build_merged_shadow_corpus(
    ctx: ReextractLifecycleContext,
    merged_dir: Path,
    *,
    watch_dirs: Sequence[str],
    watch_suffixes: Sequence[str],
) -> tuple[dict[str, str], str, dict[str, int]]:
    """Merge live protected/handwritten notes + shadow new summaries + daily indexes.

    Verifies:
    - Every watched protected file still matches ``ctx.protected_manifest[rel]`` byte-for-byte.
    - Zero collision between shadow outputs and protected files.
    - Every ``ctx.created_summary_paths`` exists in shadow workspace and is copied into merged corpus.
    """
    if ctx.shadow_workspace_dir is None or not Path(ctx.shadow_workspace_dir).is_dir():
        raise JointMigrationError(
            ERR_MERGED_CORPUS_FAILED,
            "shadow_workspace_dir is missing during prepare_shadow",
        )
    live_root = Path(ctx.workspace_dir).resolve()
    shadow_root = Path(ctx.shadow_workspace_dir).resolve()

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    protected_copied = 0
    new_summary_copied = 0
    daily_index_copied = 0

    # 1. Copy all watched protected/handwritten files from live workspace, verifying SHA-256.
    watched_protected: set[str] = set()
    for raw_rel, expected_sha in sorted(ctx.protected_manifest.items()):
        rel = normalize_rel_path(raw_rel)
        if not _is_under_watch_dirs(rel, watch_dirs, watch_suffixes):
            continue
        live_file = safe_resolve_under(live_root, rel)
        if not live_file.is_file():
            raise JointMigrationError(
                ERR_PROTECTED_FILE_CONFLICT,
                f"Protected file disappeared before shadow vector build: {rel}",
            )
        actual_sha = sha_file(live_file)
        if actual_sha != expected_sha:
            raise JointMigrationError(
                ERR_PROTECTED_FILE_CONFLICT,
                f"Protected file changed before shadow vector build: {rel}",
            )
        _atomic_copy_file(live_file, safe_resolve_under(merged_dir, rel))
        watched_protected.add(rel)
        protected_copied += 1

    # 2. Copy all shadow-generated markdown files (new managed direct summaries + updated daily indexes).
    shadow_md_files, _shadow_manifest, _ = collect_workspace_markdown_manifest(
        shadow_root,
        watch_dirs=watch_dirs,
        watch_suffixes=watch_suffixes,
    )
    created_set = {normalize_rel_path(p) for p in ctx.created_summary_paths}
    shadow_copied_paths: set[str] = set()

    for rel, abs_src in shadow_md_files:
        norm_rel = normalize_rel_path(rel)
        if norm_rel in watched_protected or norm_rel in ctx.protected_manifest:
            raise JointMigrationError(
                ERR_PROTECTED_FILE_CONFLICT,
                f"Shadow markdown output collides with protected file: {norm_rel}",
            )
        _atomic_copy_file(abs_src, safe_resolve_under(merged_dir, norm_rel))
        shadow_copied_paths.add(norm_rel)
        if norm_rel in created_set:
            new_summary_copied += 1
        elif norm_rel.startswith("daily/"):
            daily_index_copied += 1

    # 3. Preserve any daily index file that existed before and was NOT regenerated in shadow
    #    (e.g. when updateDailyIndex=False).
    for raw_rel, expected_sha in sorted(ctx.daily_index_before.items()):
        rel = normalize_rel_path(raw_rel)
        if rel in shadow_copied_paths or not _is_under_watch_dirs(rel, watch_dirs, watch_suffixes):
            continue
        live_file = safe_resolve_under(live_root, rel)
        if not live_file.is_file() or sha_file(live_file) != expected_sha:
            raise JointMigrationError(
                ERR_CONCURRENT_SOURCE_CHANGE,
                f"Daily index file changed concurrently before shadow vector build: {rel}",
            )
        _atomic_copy_file(live_file, safe_resolve_under(merged_dir, rel))
        daily_index_copied += 1

    # 4. Verify every newly created summary file is present in merged_dir.
    missing_created = [rel for rel in sorted(created_set) if not safe_resolve_under(merged_dir, rel).is_file()]
    if missing_created:
        raise JointMigrationError(
            ERR_MERGED_CORPUS_FAILED,
            f"Shadow corpus is missing newly generated summary file(s): {missing_created[:5]}",
        )

    _files, merged_manifest, merged_digest = collect_workspace_markdown_manifest(
        merged_dir,
        watch_dirs=watch_dirs,
        watch_suffixes=watch_suffixes,
    )
    counts = {
        "protectedFilesIndexed": protected_copied,
        "newSummaryFilesIndexed": new_summary_copied,
        "dailyIndexFilesIndexed": daily_index_copied,
        "totalMarkdownFilesIndexed": len(merged_manifest),
    }
    return merged_manifest, merged_digest, counts


def _sync_shadow_journal_source_versions(
    live_workspace_dir: Path,
    shadow_meta_dir: Path,
    expected_identity: VerifiedModelIdentity,
    *,
    store_name: str,
    store_version: str,
    expected_source_manifest_digest: str,
) -> int:
    """Align ``FileNode.st_mtime`` & ``source_version`` in shadow journal to post-swap live files.

    Reuses the exact compressed chunk/embedding and BM25 shards byte-for-byte without
    re-embedding, so ReMe's subsequent ``InitChangesStep`` sees 0 spurious mtime diffs and
    the swapped ``journal_generation`` stays aligned with ``vector_space_manifest.json`` and
    ``postSwapIndexDigest``.
    """
    ws = live_workspace_dir.resolve()
    jroot = journal_root_for_metadata(shadow_meta_dir, store_name=store_name, store_version=store_version)
    journal = IndexJournal(jroot)
    try:
        updated_rows: list[tuple[str, tuple[bytes, bytes, bytes]]] = []
        with journal.read() as (generation, slots, keyword_config, rows):
            for path, chunk_data, graph_data, keyword_data in rows:
                node = FileNode.model_validate_json(graph_data)
                live_fp = safe_resolve_under(ws, path)
                if not live_fp.is_file():
                    raise JointMigrationError(
                        ERR_CONCURRENT_SOURCE_CHANGE,
                        f"Expected post-swap live markdown file missing before vector cutover: {path}",
                    )
                st = live_fp.stat()
                node.st_mtime = st.st_mtime
                node.source_version = stat_version(st)
                updated_rows.append(
                    (
                        path,
                        (chunk_data, node.model_dump_json().encode("utf-8"), keyword_data),
                    ),
                )
        new_gen = journal.commit(generation, slots, keyword_config, updated_rows)
    finally:
        journal.close()
        checkpoint_journal_sqlite(jroot)

    manifest_file = manifest_path_for_metadata(shadow_meta_dir)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest["journal_generation"] = int(new_gen)
    _atomic_write_json(manifest_file, manifest)

    # Strictly re-verify shadow index after metadata-only version sync.
    verify_vector_index(
        shadow_meta_dir,
        expected_identity,
        store_name=store_name,
        store_version=store_version,
        expected_source_manifest_digest=expected_source_manifest_digest,
    )
    return int(new_gen)


# ---------------------------------------------------------------------------
# Fail-Closed Hook (Prevents Silent Degradation to Markdown-Only Rebuild)
# ---------------------------------------------------------------------------


class FailClosedJointLifecycleHook(ReextractLifecycleHook):
    """Returned whenever joint vector migration is enabled/misconfigured so reextract cannot bypass it."""

    hook_name = "joint_vector_migration_fail_closed"

    def __init__(self, *, error_code: str, error: str) -> None:
        self.error_code = str(error_code or ERR_JOINT_CONFIG_INVALID)
        self.error = redact_secrets(str(error or "joint vector migration configuration error"))

    def _reject(self) -> ReextractLifecycleResult:
        return ReextractLifecycleResult(
            ok=False,
            error_code=self.error_code,
            error=self.error,
            blocking_reasons=(f"{self.error_code}: {self.error}",),
            metadata={"jointVectorMigrationEnabled": True, "failClosed": True},
        )

    def on_preview(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        del ctx
        return self._reject()

    def prepare_shadow(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        del ctx
        return self._reject()

    def prepare_backup(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        del ctx
        return self._reject()

    def commit_swap(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        del ctx
        return self._reject()

    def pre_rollback(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        del ctx
        return self._reject()


# ---------------------------------------------------------------------------
# Live Runtime Transaction State (for Quiesce / Cutover / Paired Rollback)
# ---------------------------------------------------------------------------


@dataclass
class _QuiescedLiveState:
    loop: asyncio.AbstractEventLoop
    file_store: LocalFileStore
    embedding_store: LocalEmbeddingStore
    old_as_embedding: BaseAsEmbedding
    old_as_embedding_config: Any
    paused_watchers: list[tuple[str, Any]] = field(default_factory=list)
    journal_closed: bool = False
    switched_to_06b: bool = False
    new_as_embedding: BaseAsEmbedding | None = None
    vector_backup_id: str | None = None


# ---------------------------------------------------------------------------
# Main Joint Lifecycle Hook
# ---------------------------------------------------------------------------


class JointReextractVectorLifecycleHook(ReextractLifecycleHook):
    """Trusted lifecycle hook wiring reextract + vector_migration + shared_embedding + live ReMe."""

    hook_name = "joint_reextract_vector_migration_06b"

    def __init__(
        self,
        config: JointMigrationConfig,
        *,
        app_context: Any = None,
        space_id: str = "default",
        workspace_dir: str | Path | None = None,
    ) -> None:
        if not config.enabled:
            raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, "JointReextractVectorLifecycleHook requires enabled=True")
        self.config = config
        self.app_context = app_context
        self.space_id = validate_space_id(space_id, default="default")
        self.workspace_dir = Path(workspace_dir).resolve() if workspace_dir is not None else None
        self._lock = threading.Lock()
        self._quiesced_by_job: dict[str, _QuiescedLiveState] = {}
        self._committed_by_backup: dict[str, _QuiescedLiveState] = {}
        self._deferred_watchers_by_job: dict[str, list[tuple[str, Any]]] = {}

    def _resolve_shadow_tokenizer_strategy(self, workspace_dir: str | Path) -> ShadowTokenizerStrategy:
        """Resolve the tokenizer / BM25 policy for shadow builds from the active store or on-disk journal.

        Priority:
        1. Active live store (``LocalFileStore`` / ``app_context``) strategy.
        2. Explicit ``JointMigrationConfig`` tokenizer override — rejected fail-closed if it
           conflicts with the active live store's ``keyword_config`` (which would cause
           ``_restore_journal()`` to rebuild BM25 and bump ``journal_generation``).
        3. On-disk committed ``IndexJournal`` strategy (offline mode without live ``app_context``);
           fails closed if an existing committed journal has an unrecognized ``keyword_config``.
        4. Default ReMe ``RegexTokenizer`` when building a fresh offline index with no live store
           and no committed journal on disk.
        """
        file_store, _, _ = _get_live_components(self.app_context, self.config)
        store_strategy = resolve_tokenizer_strategy_from_store(
            file_store,
            app_context=self.app_context,
            store_name=self.config.store_name,
        )

        has_explicit = (
            self.config.tokenizer_backend is not None
            or self.config.tokenizer_filter_stopwords is not None
            or self.config.tokenizer_stopwords_path is not None
        )
        if has_explicit:
            base: ShadowTokenizerStrategy | None = store_strategy
            if base is None and self.config.tokenizer_backend is None:
                meta_dir = (Path(workspace_dir).resolve() / self.config.metadata_dir).resolve()
                disk_strategy, raw_kw_cfg = resolve_tokenizer_strategy_from_metadata(
                    meta_dir,
                    store_name=self.config.store_name,
                    store_version=self.config.store_version,
                )
                if disk_strategy is not None:
                    base = disk_strategy
                elif raw_kw_cfg is not None:
                    raise JointMigrationError(
                        ERR_JOINT_CONFIG_INVALID,
                        (
                            f"Existing IndexJournal uses unrecognized keyword_config {raw_kw_cfg!r}; "
                            "specify tokenizer_backend explicitly."
                        ),
                    )
            try:
                explicit_strategy = coerce_shadow_tokenizer_strategy(
                    base if self.config.tokenizer_backend is None else None,
                    tokenizer_backend=self.config.tokenizer_backend,
                    filter_stopwords=self.config.tokenizer_filter_stopwords,
                    stopwords_path=self.config.tokenizer_stopwords_path,
                    keyword_index_version=(
                        store_strategy.keyword_index_version if store_strategy is not None else "v1"
                    ),
                )
            except VectorMigrationError as exc:
                raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, str(exc)) from exc

            if store_strategy is not None:
                expected_store_kw = compute_expected_keyword_config(store_strategy)
                expected_explicit_kw = compute_expected_keyword_config(explicit_strategy)
                if expected_explicit_kw != expected_store_kw:
                    raise JointMigrationError(
                        ERR_JOINT_CONFIG_INVALID,
                        (
                            f"Configured shadow tokenizer ({explicit_strategy.backend!r}, "
                            f"keyword_config={expected_explicit_kw!r}) conflicts with active live store "
                            f"({store_strategy.backend if store_strategy.keyword_index_enabled else 'disabled'!r}, "
                            f"keyword_config={expected_store_kw!r}); refusing mismatched shadow build."
                        ),
                    )
            return explicit_strategy

        if store_strategy is not None:
            return store_strategy

        meta_dir = (Path(workspace_dir).resolve() / self.config.metadata_dir).resolve()
        disk_strategy, raw_kw_cfg = resolve_tokenizer_strategy_from_metadata(
            meta_dir,
            store_name=self.config.store_name,
            store_version=self.config.store_version,
        )
        if disk_strategy is not None:
            return disk_strategy
        if raw_kw_cfg is not None:
            raise JointMigrationError(
                ERR_JOINT_CONFIG_INVALID,
                (
                    f"Existing IndexJournal under {meta_dir} uses unrecognized keyword_config {raw_kw_cfg!r}; "
                    "pass explicit tokenizer_backend/stopwords settings to avoid journal_generation drift."
                ),
            )
        return ShadowTokenizerStrategy()

    # -- Embedder construction & verification ------------------------------

    def _build_shadow_embedder(self, space_id: str) -> Any:
        eff_space = validate_space_id(space_id, default=self.space_id)
        if callable(self.config.embedder_factory):
            embedder = self.config.embedder_factory(eff_space)
            _validate_contract_dimensions(getattr(embedder, "dimensions", None))
            return embedder

        if self.config.mode == "shared_embedding":
            client_cfg = self.config.client_config_for_space(eff_space)
            return SharedEmbeddingShadowEmbedder(
                client_cfg,
                model_dir=self.config.model_dir,
                async_transport=self.config.async_transport,
                sync_transport=self.config.sync_transport,
            )

        # mode == "local_embedder": strictly locked to CPU fp32 1024-d
        return Qwen3Mrl06BEmbedder(
            model_path=self.config.model_dir,
            dimensions=REQUIRED_DIMENSIONS,
            max_length=MAX_LENGTH,
            device=REQUIRED_DEVICE,
            allow_gpu=False,
            dtype=REQUIRED_DTYPE,
            batch_size=self.config.max_batch_size,
            cpu_threads=self.config.cpu_threads,
            worker_python=self.config.worker_python,
            prefer_subprocess=self.config.prefer_subprocess,
        )

    def _build_live_as_embedding(self, space_id: str) -> BaseAsEmbedding:
        eff_space = validate_space_id(space_id, default=self.space_id)
        if self.config.mode == "shared_embedding":
            client_cfg = self.config.client_config_for_space(eff_space)
            return create_shared_embedding_component(
                client_cfg,
                name=self.config.as_embedding_name,
                app_context=self.app_context,
                transport=self.config.async_transport,
                verify_on_start=False,
            )
        embedder = self._build_shadow_embedder(eff_space)
        if not isinstance(embedder, BaseAsEmbedding):
            raise JointMigrationError(
                ERR_LIVE_RUNTIME_SWITCH_FAILED,
                f"Configured local embedder {type(embedder).__name__} is not a BaseAsEmbedding component",
            )
        return embedder

    def _verify_embedder_ready(self, embedder: Any) -> dict[str, Any]:
        """Verify 0.6B embedder/shared service health, 1024-d contract, and fingerprint."""
        _validate_contract_dimensions(getattr(embedder, "dimensions", None))
        if isinstance(embedder, SharedEmbeddingShadowEmbedder):
            if self.config.async_transport is not None and self.config.sync_transport is None:
                health = _run_async_helper(embedder._get_async_client().verify_server())
            else:
                health = embedder.verify_server_sync()
            return {
                "backend": SHARED_EMBEDDING_BACKEND,
                "endpoint": embedder.client_config.endpoint,
                "modelId": embedder.identity.model_id,
                "sharedModelId": embedder.client_config.model_id,
                "weightsSha256": embedder.identity.weights_sha256,
                "modelFingerprint": embedder.identity.model_fingerprint,
                "sharedFingerprint": embedder.client_config.fingerprint.digest,
                "vectorSpaceId": embedder.identity.vector_space_id,
                "dimensions": embedder.identity.dimensions,
                "device": REQUIRED_DEVICE,
                "dtype": REQUIRED_DTYPE,
                "engineLoaded": bool(health.get("engine_loaded", True)),
            }

        embedder.initialize_model()
        ident = embedder.identity
        _validate_contract_dimensions(ident.dimensions)
        if ident.weights_sha256 != self.config.weights_sha256:
            raise JointMigrationError(
                ERR_MODEL_FINGERPRINT_MISMATCH,
                f"Local embedder weights_sha256 {ident.weights_sha256} != expected {self.config.weights_sha256}",
            )
        return {
            "backend": "local_embedder",
            "modelId": ident.model_id,
            "weightsSha256": ident.weights_sha256,
            "modelFingerprint": ident.model_fingerprint,
            "vectorSpaceId": ident.vector_space_id,
            "dimensions": ident.dimensions,
            "device": REQUIRED_DEVICE,
            "dtype": REQUIRED_DTYPE,
        }

    # -- Live ReMe runtime coordination helpers ----------------------------

    def _store_tx_map(self) -> dict[str, _QuiescedLiveState]:
        if self.app_context is not None and isinstance(getattr(self.app_context, "metadata", None), dict):
            return self.app_context.metadata.setdefault(META_JOINT_TX_STATE_KEY, {})
        return self._committed_by_backup

    def _quiesce_live_runtime(self, *, job_key: str, space_id: str) -> _QuiescedLiveState | None:
        safety = inspect_live_runtime_safety(
            self.app_context,
            self.config,
            space_id=space_id,
            check_maintenance_lock=True,
        )
        if not safety.safe:
            raise JointMigrationError(
                safety.blocking_code or ERR_LIVE_INDEX_UNSAFE,
                "; ".join(safety.blocking_reasons) or "Live runtime is unsafe for vector migration",
            )
        if not safety.has_live_app or not safety.live_file_store_started:
            return None

        loop = _resolve_live_event_loop(self.app_context)
        if loop is None:
            raise JointMigrationError(
                ERR_LIVE_RUNTIME_UNREACHABLE,
                "Live LocalFileStore is started but no running event loop is available",
            )

        file_store, emb_store, as_emb = _get_live_components(self.app_context, self.config)
        assert isinstance(file_store, LocalFileStore)
        assert isinstance(emb_store, LocalEmbeddingStore)
        assert as_emb is not None

        old_cfg = None
        app_cfg = getattr(self.app_context, "app_config", None)
        if app_cfg is not None:
            old_cfg = (app_cfg.components.get(ComponentEnum.AS_EMBEDDING.value) or {}).get(
                self.config.as_embedding_name
            )

        watcher_jobs = _find_file_store_watcher_jobs(self.app_context, store_name=self.config.store_name)
        paused_watchers: list[tuple[str, Any]] = []

        async def _quiesce_async() -> None:
            # 1. Pause active watchers ONLY when explicitly authorized by allow_watcher_pause.
            for jname, job in watcher_jobs:
                if _is_background_job_active(job):
                    if not self.config.allow_watcher_pause:
                        raise JointMigrationError(
                            ERR_LIVE_WATCHER_UNSAFE,
                            f"Live watcher '{jname}' became active before cutover",
                        )
                    await job.close()
                    if _is_background_job_active(job):
                        raise JointMigrationError(
                            ERR_LIVE_WATCHER_UNSAFE,
                            f"Failed to stop live watcher '{jname}' cleanly before cutover",
                        )
                    paused_watchers.append((jname, job))

            # 2. Cancel any running embedding backfill.
            backfill_task = getattr(file_store, "_embedding_backfill_task", None)
            if backfill_task is not None and not backfill_task.done():
                if not self.config.allow_backfill_cancel:
                    raise JointMigrationError(
                        ERR_LIVE_BACKFILL_ACTIVE,
                        "Embedding backfill task is active and allow_backfill_cancel=False",
                    )
                await file_store._cancel_embedding_backfill()  # pylint: disable=protected-access

            # 3. Ensure maintenance lock is free, persist old 4B cache, and release SQLite handles for Windows swap.
            if file_store._maintenance_lock.locked():  # pylint: disable=protected-access
                raise JointMigrationError(
                    ERR_LIVE_INDEX_BUSY,
                    "Live file_store maintenance lock is held by another operation",
                )
            async with file_store._maintenance_guard():  # pylint: disable=protected-access
                await emb_store.dump()
                if file_store._journal is not None:  # pylint: disable=protected-access
                    file_store._journal.close()  # pylint: disable=protected-access
                    file_store._journal = None  # pylint: disable=protected-access
                    jroot = file_store.chunks_path.with_suffix(".shards")
                    checkpoint_journal_sqlite(jroot)

        _run_on_live_loop(loop, _quiesce_async(), timeout=self.config.live_op_timeout_seconds)

        state = _QuiescedLiveState(
            loop=loop,
            file_store=file_store,
            embedding_store=emb_store,
            old_as_embedding=as_emb,
            old_as_embedding_config=old_cfg,
            paused_watchers=paused_watchers,
            journal_closed=True,
        )
        with self._lock:
            self._quiesced_by_job[job_key] = state
        return state

    def _update_app_started_components(self, old_comp: BaseAsEmbedding, new_comp: BaseAsEmbedding) -> None:
        app = _get_runtime_slot(self.app_context).get("app")
        if app is None:
            return
        started = getattr(app, "_started_components", None)
        if not isinstance(started, list):
            return
        replaced = False
        for idx, item in enumerate(started):
            if item is old_comp:
                started[idx] = new_comp
                replaced = True
                break
        if not replaced and new_comp not in started:
            started.insert(0, new_comp)

    def _switch_live_runtime_to_06b(
        self,
        qstate: _QuiescedLiveState,
        *,
        space_id: str,
        expected_identity: VerifiedModelIdentity,
        expected_chunks_digest: str,
        expected_journal_generation: int | None = None,
        expected_keyword_config: str | None = None,
    ) -> dict[str, Any]:
        new_as_emb = self._build_live_as_embedding(space_id)
        file_store = qstate.file_store
        emb_store = qstate.embedding_store

        async def _switch_async() -> dict[str, Any]:
            if self.config._fail_stage == "live_runtime_switch":
                raise RuntimeError("injected live_runtime_switch failure")

            if self.app_context is not None and self.config.mode == "shared_embedding":
                app_obj = _get_runtime_slot(self.app_context).get("app")
                if app_obj is not None:
                    register_shared_embedding_backend(app_obj)

            await new_as_emb.start()
            if isinstance(new_as_emb, SharedEmbeddingAsEmbedding):
                await new_as_emb.verify_server()

            async with file_store._maintenance_guard():  # pylint: disable=protected-access
                # 1. Bind new 0.6B as_embedding into ApplicationContext and LocalEmbeddingStore.
                if self.app_context is not None:
                    as_emb_group = self.app_context.components.setdefault(ComponentEnum.AS_EMBEDDING.value, {})
                    as_emb_group[self.config.as_embedding_name] = new_as_emb
                    app_cfg = getattr(self.app_context, "app_config", None)
                    if app_cfg is not None and self.config.mode == "shared_embedding":
                        client_cfg = self.config.client_config_for_space(space_id)
                        app_cfg.components.setdefault(ComponentEnum.AS_EMBEDDING.value, {})[
                            self.config.as_embedding_name
                        ] = ComponentConfig.model_validate(
                            {
                                "backend": SHARED_EMBEDDING_BACKEND,
                                "model": client_cfg.model_id,
                                "dimensions": REQUIRED_DIMENSIONS,
                                "endpoint": client_cfg.endpoint,
                                "space_id": client_cfg.space_id,
                                "weights_sha256": client_cfg.expected_weights_sha256,
                                "model_fingerprint": client_cfg.fingerprint.digest,
                            },
                        )

                self._update_app_started_components(qstate.old_as_embedding, new_as_emb)
                emb_store.as_embedding = new_as_emb
                await emb_store.load()
                emb_store.is_healthy = True

                # 2. Reopen swapped 0.6B IndexJournal and atomically reload in-memory chunks/graph/BM25.
                jroot = file_store.chunks_path.with_suffix(".shards")
                file_store._journal = IndexJournal(jroot)  # pylint: disable=protected-access
                qstate.journal_closed = False
                file_store._embedding_rebuild_pending = False  # pylint: disable=protected-access
                file_store._embedding_space_generation += 1  # pylint: disable=protected-access
                file_store._mutation_generation += 1  # pylint: disable=protected-access
                _invalidate_live_store_derived_caches(file_store)

                restored = await file_store._restore_journal()  # pylint: disable=protected-access
                if not restored:
                    raise JointMigrationError(
                        ERR_LIVE_RUNTIME_SWITCH_FAILED,
                        "Failed to restore swapped 0.6B IndexJournal into live LocalFileStore",
                    )

                actual_live_gen = int(file_store._journal_generation)  # pylint: disable=protected-access
                if expected_journal_generation is not None and actual_live_gen != int(expected_journal_generation):
                    raise JointMigrationError(
                        ERR_LIVE_RUNTIME_SWITCH_FAILED,
                        (
                            f"Live LocalFileStore journal_generation drifted during 0.6B reload: "
                            f"expected={expected_journal_generation}, actual={actual_live_gen} "
                            f"(live_keyword_config={file_store._journal_keyword_config!r}, "  # pylint: disable=protected-access
                            f"expected_keyword_config={expected_keyword_config!r})"
                        ),
                    )
                if (
                    expected_keyword_config is not None
                    and str(file_store._journal_keyword_config) != expected_keyword_config  # pylint: disable=protected-access
                ):
                    raise JointMigrationError(
                        ERR_LIVE_RUNTIME_SWITCH_FAILED,
                        (
                            f"Live LocalFileStore keyword_config mismatch after 0.6B reload: "
                            f"expected={expected_keyword_config!r}, "
                            f"actual={file_store._journal_keyword_config!r}"  # pylint: disable=protected-access
                        ),
                    )

                if file_store.embedding_dimensions != REQUIRED_DIMENSIONS:
                    raise JointMigrationError(
                        ERR_LIVE_RUNTIME_SWITCH_FAILED,
                        f"Live LocalFileStore dimensions={file_store.embedding_dimensions}, expected {REQUIRED_DIMENSIONS}",
                    )
                if emb_store.vector_space_id != expected_identity.vector_space_id:
                    raise JointMigrationError(
                        ERR_LIVE_RUNTIME_SWITCH_FAILED,
                        f"Live LocalEmbeddingStore vector_space_id={emb_store.vector_space_id!r} != "
                        f"expected {expected_identity.vector_space_id!r}",
                    )
                live_digest = file_store._chunks_embedding_digest()  # pylint: disable=protected-access
                if live_digest != expected_chunks_digest:
                    raise JointMigrationError(
                        ERR_LIVE_RUNTIME_SWITCH_FAILED,
                        "Live LocalFileStore chunks_embedding_digest mismatch after 0.6B reload",
                    )
                if file_store.tag_index_enabled:
                    await file_store._rebuild_tag_index("joint 0.6B cutover")  # pylint: disable=protected-access
                file_store._index_failed = False  # pylint: disable=protected-access

            # 3. Restart any watchers paused explicitly during cutover.
            for _jname, job in list(qstate.paused_watchers):
                await job.start()
            qstate.paused_watchers.clear()
            qstate.switched_to_06b = True
            qstate.new_as_embedding = new_as_emb
            return {
                "liveRuntimeSwitched": True,
                "liveVectorSpaceId": emb_store.vector_space_id,
                "liveEmbeddingDimensions": file_store.embedding_dimensions,
                "liveChunkCount": len(file_store.file_chunks),
                "liveJournalGeneration": int(file_store._journal_generation),  # pylint: disable=protected-access
                "liveKeywordConfig": str(file_store._journal_keyword_config),  # pylint: disable=protected-access
                "liveChunksEmbeddingDigest": live_digest,
            }

        return _run_on_live_loop(qstate.loop, _switch_async(), timeout=self.config.live_op_timeout_seconds)

    def _restore_live_runtime_to_previous(
        self,
        qstate: _QuiescedLiveState,
        *,
        restart_watchers: bool = True,
    ) -> dict[str, Any]:
        """Restore live ReMe runtime (as_embedding, LocalEmbeddingStore, LocalFileStore, watchers) to pre-swap state."""
        file_store = qstate.file_store
        emb_store = qstate.embedding_store
        old_as_emb = qstate.old_as_embedding
        new_as_emb = qstate.new_as_embedding

        async def _restore_async() -> dict[str, Any]:
            async with file_store._maintenance_guard():  # pylint: disable=protected-access
                if file_store._journal is not None:  # pylint: disable=protected-access
                    file_store._journal.close()  # pylint: disable=protected-access
                    file_store._journal = None  # pylint: disable=protected-access

                if self.app_context is not None:
                    as_emb_group = self.app_context.components.setdefault(ComponentEnum.AS_EMBEDDING.value, {})
                    as_emb_group[self.config.as_embedding_name] = old_as_emb
                    app_cfg = getattr(self.app_context, "app_config", None)
                    if app_cfg is not None and qstate.old_as_embedding_config is not None:
                        app_cfg.components.setdefault(ComponentEnum.AS_EMBEDDING.value, {})[
                            self.config.as_embedding_name
                        ] = qstate.old_as_embedding_config

                if new_as_emb is not None:
                    self._update_app_started_components(new_as_emb, old_as_emb)
                emb_store.as_embedding = old_as_emb
                await emb_store.load()

                jroot = file_store.chunks_path.with_suffix(".shards")
                file_store._journal = IndexJournal(jroot)  # pylint: disable=protected-access
                qstate.journal_closed = False
                file_store._embedding_rebuild_pending = False  # pylint: disable=protected-access
                file_store._embedding_space_generation += 1  # pylint: disable=protected-access
                file_store._mutation_generation += 1  # pylint: disable=protected-access
                _invalidate_live_store_derived_caches(file_store)

                restored = await file_store._restore_journal()  # pylint: disable=protected-access
                if not restored:
                    await file_store._clear_memory()  # pylint: disable=protected-access
                    await file_store.load()
                if file_store.tag_index_enabled:
                    await file_store._rebuild_tag_index("joint rollback restore")  # pylint: disable=protected-access
                file_store._index_failed = False  # pylint: disable=protected-access

            if new_as_emb is not None and new_as_emb is not old_as_emb:
                try:
                    await new_as_emb.close()
                except Exception:
                    pass

            if restart_watchers:
                for _jname, job in list(qstate.paused_watchers):
                    try:
                        await job.start()
                    except Exception:
                        pass
                qstate.paused_watchers.clear()
            qstate.switched_to_06b = False
            qstate.new_as_embedding = None
            return {
                "liveRuntimeRestored": True,
                "restoredVectorSpaceId": emb_store.vector_space_id,
                "restoredChunkCount": len(file_store.file_chunks),
            }

        return _run_on_live_loop(qstate.loop, _restore_async(), timeout=self.config.live_op_timeout_seconds)

    def _restart_deferred_watchers(self, job_key: str) -> None:
        with self._lock:
            watchers = self._deferred_watchers_by_job.pop(job_key, None)
        if not watchers:
            return
        loop = _resolve_live_event_loop(self.app_context)
        if loop is None:
            return

        async def _restart() -> None:
            for _jname, job in watchers:
                try:
                    await job.start()
                except Exception:
                    pass

        try:
            _run_on_live_loop(loop, _restart(), timeout=self.config.live_op_timeout_seconds)
        except Exception:
            pass

    def _close_live_journal_only(self, qstate: _QuiescedLiveState) -> None:
        file_store = qstate.file_store

        async def _close_j() -> None:
            async with file_store._maintenance_guard():  # pylint: disable=protected-access
                if file_store._journal is not None:  # pylint: disable=protected-access
                    file_store._journal.close()  # pylint: disable=protected-access
                    file_store._journal = None  # pylint: disable=protected-access
                    jroot = file_store.chunks_path.with_suffix(".shards")
                    checkpoint_journal_sqlite(jroot)
            qstate.journal_closed = True

        _run_on_live_loop(qstate.loop, _close_j(), timeout=self.config.live_op_timeout_seconds)

    # -- Lifecycle Stages --------------------------------------------------

    def on_preview(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        warnings: list[str] = []
        if ctx.mode == "queue_only":
            warnings.append("queue_only mode does not execute summary rebuild or 0.6B vector migration")

        embedder = None
        stage_default_err = ERR_LIVE_INDEX_UNSAFE
        try:
            safety = inspect_live_runtime_safety(
                self.app_context,
                self.config,
                space_id=ctx.space_id,
                check_maintenance_lock=True,
            )
            warnings.extend(safety.warnings)
            stage_default_err = ERR_JOINT_CONFIG_INVALID
            tok_strategy = self._resolve_shadow_tokenizer_strategy(ctx.workspace_dir)
            expected_kw_cfg = compute_expected_keyword_config(tok_strategy)
            stage_default_err = ERR_SHARED_EMBEDDING_UNAVAILABLE
            embedder = self._build_shadow_embedder(ctx.space_id)
            emb_info = self._verify_embedder_ready(embedder)
            emb_info["tokenizerBackend"] = tok_strategy.backend if tok_strategy.keyword_index_enabled else None
            emb_info["keywordConfig"] = expected_kw_cfg
            stage_default_err = ERR_LIVE_INDEX_UNSAFE
            live_vec = inspect_live_vector_index_readonly(
                ctx.workspace_dir,
                metadata_dir=self.config.metadata_dir,
                store_name=self.config.store_name,
                store_version=self.config.store_version,
            )
            if isinstance(live_vec.get("manifest"), dict) and live_vec["manifest"].get("_corrupted"):
                return ReextractLifecycleResult(
                    ok=False,
                    error_code=ERR_LIVE_INDEX_UNSAFE,
                    error="Live vector_space_manifest.json is corrupted; repair before migrating",
                    blocking_reasons=(
                        f"{ERR_LIVE_INDEX_UNSAFE}: Live vector_space_manifest.json is corrupted",
                    ),
                )
            if not safety.safe:
                return ReextractLifecycleResult(
                    ok=False,
                    error_code=safety.blocking_code or ERR_LIVE_INDEX_UNSAFE,
                    error="; ".join(safety.blocking_reasons),
                    blocking_reasons=safety.blocking_reasons,
                    warnings=tuple(warnings),
                    metadata={
                        "jointVectorMigrationEnabled": True,
                        "target": emb_info,
                        "runtimeSafety": safety.to_dict(),
                    },
                )
            return ReextractLifecycleResult(
                ok=True,
                warnings=tuple(warnings),
                state={
                    "targetModelId": emb_info["modelId"],
                    "targetWeightsSha256": emb_info["weightsSha256"],
                    "targetVectorSpaceId": emb_info["vectorSpaceId"],
                    "targetDimensions": REQUIRED_DIMENSIONS,
                    "targetTokenizerBackend": emb_info["tokenizerBackend"],
                    "targetKeywordConfig": expected_kw_cfg,
                },
                metadata={
                    "jointVectorMigrationEnabled": True,
                    "mode": self.config.mode,
                    "target": emb_info,
                    "runtimeSafety": safety.to_dict(),
                    "liveVectorIndexBefore": {
                        "hasJournal": live_vec["has_journal"],
                        "hasVectorSpaceManifest": live_vec["has_vector_space_manifest"],
                        "liveAuthoritativeDigest": live_vec["live_authoritative_digest"],
                        "embeddingStoreCaches": live_vec["embedding_store_caches"],
                    },
                },
            )
        except Exception as exc:  # noqa: BLE001
            err_code = _error_code_from_exception(exc, stage_default_err)
            return ReextractLifecycleResult(
                ok=False,
                error_code=err_code,
                error=redact_secrets(str(exc)),
                blocking_reasons=(f"{err_code}: {redact_secrets(str(exc))}",),
                warnings=tuple(warnings),
            )
        finally:
            if embedder is not None and hasattr(embedder, "close_sync"):
                try:
                    embedder.close_sync()
                except Exception:
                    pass

    def prepare_shadow(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        embedder = None
        try:
            safety = inspect_live_runtime_safety(
                self.app_context,
                self.config,
                space_id=ctx.space_id,
                check_maintenance_lock=True,
            )
            if not safety.safe:
                return ReextractLifecycleResult(
                    ok=False,
                    error_code=safety.blocking_code or ERR_LIVE_INDEX_UNSAFE,
                    error="; ".join(safety.blocking_reasons),
                )

            if self.config._fail_stage == "prepare_shadow":
                raise JointMigrationError("SHADOW_BUILD_FAILED", "injected prepare_shadow failure")

            if ctx.shadow_workspace_dir is None:
                raise JointMigrationError(ERR_MERGED_CORPUS_FAILED, "shadow_workspace_dir missing")
            shadow_parent = Path(ctx.shadow_workspace_dir).resolve().parent
            merged_corpus_dir = shadow_parent / "vector_merged_corpus"
            shadow_meta_dir = shadow_parent / "vector_shadow_metadata"

            # Capture pre-swap live workspace markdown & authoritative vector index digests read-only.
            _live_files, _live_src_manifest, pre_swap_live_source_digest = collect_workspace_markdown_manifest(
                ctx.workspace_dir,
                watch_dirs=self.config.watch_dirs,
                watch_suffixes=self.config.watch_suffixes,
            )
            live_vec_before = inspect_live_vector_index_readonly(
                ctx.workspace_dir,
                metadata_dir=self.config.metadata_dir,
                store_name=self.config.store_name,
                store_version=self.config.store_version,
            )

            # Merge live protected/handwritten notes + shadow new summaries + daily indexes.
            _merged_manifest, expected_post_swap_digest, corpus_counts = _build_merged_shadow_corpus(
                ctx,
                merged_corpus_dir,
                watch_dirs=self.config.watch_dirs,
                watch_suffixes=self.config.watch_suffixes,
            )

            # Resolve active store / on-disk journal tokenizer policy before building shadow index.
            tok_strategy = self._resolve_shadow_tokenizer_strategy(ctx.workspace_dir)
            expected_kw_cfg = compute_expected_keyword_config(tok_strategy)

            # Verify 0.6B embedder and build verified 1024-d shadow index.
            embedder = self._build_shadow_embedder(ctx.space_id)
            emb_info = self._verify_embedder_ready(embedder)

            build_res = _run_async_helper(
                self._build_shadow_async(
                    merged_corpus_dir=merged_corpus_dir,
                    shadow_meta_dir=shadow_meta_dir,
                    embedder=embedder,
                    tokenizer_strategy=tok_strategy,
                ),
            )
            _validate_contract_dimensions(build_res.model_identity.get("dimensions"))
            if build_res.embedded_chunk_count <= 0:
                raise JointMigrationError(
                    "SHADOW_VALIDATION_FAILED",
                    "0.6B shadow index produced 0 embedded chunks; refusing cutover",
                )

            # Verify shadow cache file exists under expected 0.6B vector_space_id.
            cache_path = embedding_cache_path_for_metadata(
                shadow_meta_dir,
                embedder.identity.vector_space_id,
                cache_version=self.config.cache_version,
            )
            if not cache_path.is_file():
                raise JointMigrationError(
                    "SHADOW_VALIDATION_FAILED",
                    f"Shadow 0.6B embedding cache missing: {cache_path.name}",
                )

            return ReextractLifecycleResult(
                ok=True,
                state={
                    "mergedCorpusDir": str(merged_corpus_dir),
                    "shadowMetadataDir": str(shadow_meta_dir),
                    "buildId": build_res.build_id,
                    "expectedPostSwapSourceDigest": expected_post_swap_digest,
                    "preSwapLiveSourceDigest": pre_swap_live_source_digest,
                    "preSwapLiveAuthoritativeDigest": live_vec_before["live_authoritative_digest"],
                    "shadowChunksEmbeddingDigest": build_res.chunks_embedding_digest,
                    "shadowJournalGeneration": build_res.journal_generation,
                    "tokenizerBackend": build_res.tokenizer_backend,
                    "expectedKeywordConfig": expected_kw_cfg,
                    "fileCount": build_res.file_count,
                    "chunkCount": build_res.chunk_count,
                    "embeddedChunkCount": build_res.embedded_chunk_count,
                    "corpusCounts": corpus_counts,
                    "modelId": emb_info["modelId"],
                    "weightsSha256": emb_info["weightsSha256"],
                    "modelFingerprint": emb_info["modelFingerprint"],
                    "vectorSpaceId": emb_info["vectorSpaceId"],
                    "dimensions": REQUIRED_DIMENSIONS,
                    "device": REQUIRED_DEVICE,
                    "dtype": REQUIRED_DTYPE,
                },
            )
        except Exception as exc:  # noqa: BLE001
            err_code = _error_code_from_exception(exc, "SHADOW_BUILD_FAILED")
            return ReextractLifecycleResult(
                ok=False,
                error_code=err_code,
                error=redact_secrets(str(exc)),
            )
        finally:
            if embedder is not None and hasattr(embedder, "close_sync"):
                try:
                    embedder.close_sync()
                except Exception:
                    pass

    async def _build_shadow_async(
        self,
        *,
        merged_corpus_dir: Path,
        shadow_meta_dir: Path,
        embedder: Any,
        tokenizer_strategy: ShadowTokenizerStrategy,
    ):
        from .vector_migration.shadow_index import build_shadow_vector_index_async

        try:
            return await build_shadow_vector_index_async(
                merged_corpus_dir,
                shadow_meta_dir,
                embedder,
                watch_dirs=self.config.watch_dirs,
                watch_suffixes=self.config.watch_suffixes,
                store_name=self.config.store_name,
                store_version=self.config.store_version,
                cache_version=self.config.cache_version,
                max_batch_size=self.config.max_batch_size,
                allow_empty=False,
                tokenizer=tokenizer_strategy,
            )
        finally:
            if hasattr(embedder, "_close") and callable(embedder._close):
                try:
                    await embedder._close()  # pylint: disable=protected-access
                except Exception:
                    pass

    def prepare_backup(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        """Final fail-closed gate under ``workspace_mutation_lock`` BEFORE touching live Markdown."""
        embedder = None
        job_key = str(ctx.job_id or ctx.backup_id or "default")
        qstate: _QuiescedLiveState | None = None
        try:
            prep = dict(ctx.prepared_state or {})
            shadow_meta_dir = Path(str(prep.get("shadowMetadataDir") or "")).resolve()
            expected_live_src = str(prep.get("preSwapLiveSourceDigest") or "")
            expected_live_auth_idx = str(prep.get("preSwapLiveAuthoritativeDigest") or "")
            expected_post_src = str(prep.get("expectedPostSwapSourceDigest") or "")

            if not shadow_meta_dir.is_dir():
                raise JointMigrationError("SHADOW_VALIDATION_FAILED", "Shadow vector metadata directory disappeared")

            # 1. Confirm live markdown sources did NOT change since prepare_shadow.
            _files, _manifest, cur_live_src = collect_workspace_markdown_manifest(
                ctx.workspace_dir,
                watch_dirs=self.config.watch_dirs,
                watch_suffixes=self.config.watch_suffixes,
            )
            if expected_live_src and cur_live_src != expected_live_src:
                raise JointMigrationError(
                    ERR_CONCURRENT_SOURCE_CHANGE,
                    "Live workspace markdown changed concurrently before cutover; aborting swap",
                )

            # 2. Confirm live authoritative vector index did NOT mutate concurrently (read-only while WAL open).
            live_vec_now = inspect_live_vector_index_readonly(
                ctx.workspace_dir,
                metadata_dir=self.config.metadata_dir,
                store_name=self.config.store_name,
                store_version=self.config.store_version,
            )
            if expected_live_auth_idx and live_vec_now["live_authoritative_digest"] != expected_live_auth_idx:
                raise JointMigrationError(
                    ERR_CONCURRENT_INDEX_CHANGE,
                    "Live vector index mutated concurrently before cutover; aborting swap",
                )

            # 3. Re-verify 0.6B embedder & shadow index integrity (including tokenizer keyword_config).
            expected_kw_cfg = prep.get("expectedKeywordConfig")
            current_tok_strategy = self._resolve_shadow_tokenizer_strategy(ctx.workspace_dir)
            current_kw_cfg = compute_expected_keyword_config(current_tok_strategy)
            if expected_kw_cfg is not None and str(expected_kw_cfg) != current_kw_cfg:
                raise JointMigrationError(
                    ERR_LIVE_INDEX_UNSAFE,
                    (
                        f"Active store tokenizer policy changed before cutover: "
                        f"shadow={expected_kw_cfg!r}, current={current_kw_cfg!r}"
                    ),
                )
            embedder = self._build_shadow_embedder(ctx.space_id)
            self._verify_embedder_ready(embedder)
            verify_vector_index(
                shadow_meta_dir,
                embedder.identity,
                store_name=self.config.store_name,
                store_version=self.config.store_version,
                expected_source_manifest_digest=expected_post_src or None,
                expected_keyword_config=str(expected_kw_cfg) if expected_kw_cfg is not None else None,
            )

            # 4. Inspect & quiesce live ReMe runtime (watcher, backfill, SQLite handles).
            qstate = self._quiesce_live_runtime(job_key=job_key, space_id=ctx.space_id)

            # 5. Re-snapshot live index digest AFTER closing live SQLite WAL (checkpointed to DELETE mode).
            live_vec_after_quiesce = inspect_live_vector_index(
                ctx.workspace_dir,
                metadata_dir=self.config.metadata_dir,
                store_name=self.config.store_name,
                store_version=self.config.store_version,
                cache_version=self.config.cache_version,
            )
            if (
                expected_live_auth_idx
                and live_vec_after_quiesce["live_authoritative_digest"] != expected_live_auth_idx
            ):
                raise JointMigrationError(
                    ERR_CONCURRENT_INDEX_CHANGE,
                    "Live vector index mutated concurrently during runtime quiesce; aborting swap",
                )

            return ReextractLifecycleResult(
                ok=True,
                state={
                    "quiescedLiveRuntime": qstate is not None,
                    "preSwapLiveIndexDigestAfterQuiesce": live_vec_after_quiesce["live_index_digest"],
                    "preSwapLiveAuthoritativeDigest": live_vec_after_quiesce["live_authoritative_digest"],
                    "previousVectorSpaceId": (
                        qstate.embedding_store.vector_space_id if qstate is not None else None
                    ),
                    "previousAsEmbeddingBackend": (
                        getattr(qstate.old_as_embedding, "backend", type(qstate.old_as_embedding).__name__)
                        if qstate is not None
                        else None
                    ),
                },
            )
        except Exception as exc:  # noqa: BLE001
            if qstate is not None:
                with self._lock:
                    self._quiesced_by_job.pop(job_key, None)
                try:
                    self._restore_live_runtime_to_previous(qstate)
                except Exception:
                    pass
            err_code = _error_code_from_exception(exc, ERR_LIVE_INDEX_UNSAFE)
            return ReextractLifecycleResult(
                ok=False,
                error_code=err_code,
                error=redact_secrets(str(exc)),
            )
        finally:
            if embedder is not None and hasattr(embedder, "close_sync"):
                try:
                    embedder.close_sync()
                except Exception:
                    pass

    def commit_swap(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        """Atomically swap 0.6B vector index on disk AND cut over the running ReMe runtime."""
        embedder = None
        job_key = str(ctx.job_id or ctx.backup_id or "default")
        with self._lock:
            qstate = self._quiesced_by_job.get(job_key)
        swapped_vec_backup_id: str | None = None

        try:
            prep = dict(ctx.prepared_state or {})
            bak = dict(ctx.backup_state or {})
            shadow_meta_dir = Path(str(prep.get("shadowMetadataDir") or "")).resolve()
            expected_post_src = str(prep.get("expectedPostSwapSourceDigest") or "")
            expected_chunks_digest = str(prep.get("shadowChunksEmbeddingDigest") or "")
            expected_live_idx = str(
                bak.get("preSwapLiveIndexDigestAfterQuiesce") or prep.get("preSwapLiveIndexDigest") or ""
            )

            # 1. Verify post-swap live markdown matches the merged shadow corpus byte-for-byte!
            _files, _live_manifest, actual_post_src = collect_workspace_markdown_manifest(
                ctx.workspace_dir,
                watch_dirs=self.config.watch_dirs,
                watch_suffixes=self.config.watch_suffixes,
            )
            if expected_post_src and actual_post_src != expected_post_src:
                raise JointMigrationError(
                    ERR_CONCURRENT_SOURCE_CHANGE,
                    "Post-swap live markdown does not match merged shadow corpus; rolling back cutover",
                )

            # 2. Verify 0.6B identity and align shadow journal FileNode source_version to live files.
            embedder = self._build_shadow_embedder(ctx.space_id)
            self._verify_embedder_ready(embedder)

            _sync_shadow_journal_source_versions(
                ctx.workspace_dir,
                shadow_meta_dir,
                embedder.identity,
                store_name=self.config.store_name,
                store_version=self.config.store_version,
                expected_source_manifest_digest=expected_post_src,
            )

            # 3. Atomically swap disk 3.4.1 IndexJournal + vector_space_manifest + 0.6B .npz cache.
            swap_fail_stage = (
                self.config._fail_stage
                if self.config._fail_stage in {"before_swap", "mid_swap", "after_swap_before_verify"}
                else None
            )
            swap_res = atomic_swap_vector_index(
                ctx.workspace_dir,
                shadow_meta_dir,
                embedder.identity,
                metadata_dir=self.config.metadata_dir,
                store_name=self.config.store_name,
                store_version=self.config.store_version,
                cache_version=self.config.cache_version,
                watch_dirs=self.config.watch_dirs,
                watch_suffixes=self.config.watch_suffixes,
                verify_live_sources_match_shadow=True,
                expected_live_index_digest=expected_live_idx or None,
                _fail_stage=swap_fail_stage,
            )
            swapped_vec_backup_id = str(swap_res["backupId"])

            # 4. Switch real running ReMe as_embedding + LocalEmbeddingStore + LocalFileStore to 0.6B!
            live_runtime_info: dict[str, Any] = {
                "liveRuntimeSwitched": False,
                "mode": "offline_disk_only",
            }
            if qstate is not None:
                qstate.vector_backup_id = swapped_vec_backup_id
                live_runtime_info = self._switch_live_runtime_to_06b(
                    qstate,
                    space_id=ctx.space_id,
                    expected_identity=embedder.identity,
                    expected_chunks_digest=expected_chunks_digest,
                    expected_journal_generation=int(swap_res["journalGeneration"]),
                    expected_keyword_config=(
                        str(prep["expectedKeywordConfig"]) if "expectedKeywordConfig" in prep else None
                    ),
                )
                with self._lock:
                    self._quiesced_by_job.pop(job_key, None)
                    tx_map = self._store_tx_map()
                    tx_map[swapped_vec_backup_id] = qstate
                    if ctx.backup_id:
                        tx_map[str(ctx.backup_id)] = qstate

            return ReextractLifecycleResult(
                ok=True,
                state={
                    "vectorBackupId": swapped_vec_backup_id,
                    "modelId": swap_res["modelId"],
                    "modelFingerprint": swap_res["modelFingerprint"],
                    "vectorSpaceId": swap_res["vectorSpaceId"],
                    "dimensions": int(swap_res["dimensions"]),
                    "fileCount": int(swap_res["fileCount"]),
                    "chunkCount": int(swap_res["chunkCount"]),
                    "embeddedChunkCount": int(swap_res["embeddedChunkCount"]),
                    "journalGeneration": int(swap_res["journalGeneration"]),
                    "chunksEmbeddingDigest": swap_res["chunksEmbeddingDigest"],
                    "beforeIndexDigest": swap_res["beforeIndexDigest"],
                    "postSwapIndexDigest": swap_res["postSwapIndexDigest"],
                    "corpusCounts": prep.get("corpusCounts") or {},
                    "liveRuntime": live_runtime_info,
                    "swappedAtUtc": _utc_now_iso(),
                },
            )
        except Exception as exc:  # noqa: BLE001
            # Paired rollback: undo disk vector swap (if already swapped) and restore live runtime!
            if swapped_vec_backup_id is not None:
                if qstate is not None and not qstate.journal_closed:
                    try:
                        self._close_live_journal_only(qstate)
                    except Exception:
                        pass
                try:
                    rollback_vector_index(
                        ctx.workspace_dir,
                        backup_id=swapped_vec_backup_id,
                        metadata_dir=self.config.metadata_dir,
                        force=True,
                    )
                except Exception:
                    pass
                swapped_vec_backup_id = None
            if qstate is not None:
                deferred_watchers = list(qstate.paused_watchers)
                qstate.paused_watchers.clear()
                try:
                    # Defer watcher restart until reextract finishes restoring Markdown in on_rollback/abort_shadow.
                    self._restore_live_runtime_to_previous(qstate, restart_watchers=False)
                except Exception:
                    pass
                with self._lock:
                    self._quiesced_by_job.pop(job_key, None)
                    if deferred_watchers:
                        self._deferred_watchers_by_job[job_key] = deferred_watchers

            err_code = _error_code_from_exception(exc, ERR_LIVE_RUNTIME_SWITCH_FAILED)
            return ReextractLifecycleResult(
                ok=False,
                error_code=err_code,
                error=redact_secrets(str(exc)),
                state={"vectorRolledBackOnFailure": True},
            )
        finally:
            if embedder is not None and hasattr(embedder, "close_sync"):
                try:
                    embedder.close_sync()
                except Exception:
                    pass

    def abort_shadow(self, ctx: ReextractLifecycleContext) -> None:
        """Clean up staging dirs and restore live runtime if prepare_backup quiesced it."""
        job_key = str(ctx.job_id or ctx.backup_id or "default")
        with self._lock:
            qstate = self._quiesced_by_job.pop(job_key, None)
        if qstate is not None:
            try:
                self._restore_live_runtime_to_previous(qstate)
            except Exception:
                pass
        self._restart_deferred_watchers(job_key)

        for key in ("mergedCorpusDir", "shadowMetadataDir"):
            raw = (ctx.prepared_state or {}).get(key)
            if isinstance(raw, str) and raw:
                p = Path(raw)
                if p.exists():
                    shutil.rmtree(p, ignore_errors=True)

    def pre_rollback(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        """Fail-closed pre-check before explicit rollback touches any live Markdown or vector file."""
        committed = dict(ctx.committed_state or {})
        vec_backup_id = str(committed.get("vectorBackupId") or "").strip()
        if not vec_backup_id:
            return ReextractLifecycleResult(
                ok=False,
                error_code=ERR_ROLLBACK_STATE_MISSING,
                error="Committed lifecycle state is missing vectorBackupId; refusing partial rollback",
            )

        rollback_key = f"rb:{vec_backup_id}"
        qstate: _QuiescedLiveState | None = None
        try:
            # 1. Verify vector backup manifest exists and check post-swap mutation conflict BEFORE touching files.
            meta_root = (Path(ctx.workspace_dir).resolve() / self.config.metadata_dir).resolve()
            bak_dir = meta_root / "direct_memory" / "vector_backups" / vec_backup_id
            bak_manifest_file = bak_dir / "manifest.json"
            if not bak_manifest_file.is_file():
                raise JointMigrationError(
                    "BACKUP_NOT_FOUND",
                    f"Vector backup manifest not found: {vec_backup_id}",
                )
            bak_manifest = json.loads(bak_manifest_file.read_text(encoding="utf-8"))
            expected_auth_post = bak_manifest.get("postSwapAuthoritativeDigest")
            expected_raw_post = bak_manifest.get("postSwapIndexDigest")

            # 2. Check live runtime safety and quiesce (watcher + backfill + close live SQLite handle).
            safety = inspect_live_runtime_safety(
                self.app_context,
                self.config,
                space_id=ctx.space_id,
                check_maintenance_lock=True,
            )
            if not safety.safe:
                return ReextractLifecycleResult(
                    ok=False,
                    error_code=safety.blocking_code or ERR_LIVE_INDEX_UNSAFE,
                    error="; ".join(safety.blocking_reasons),
                )

            qstate = self._quiesce_live_runtime(job_key=rollback_key, space_id=ctx.space_id)

            # 3. Verify authoritative live index did not mutate after swap (ignoring benign query cache/WAL headers).
            if expected_auth_post or expected_raw_post:
                live_vec = inspect_live_vector_index(
                    ctx.workspace_dir,
                    metadata_dir=self.config.metadata_dir,
                    store_name=self.config.store_name,
                    store_version=self.config.store_version,
                    cache_version=self.config.cache_version,
                )
                mutated = (
                    live_vec["live_authoritative_digest"] != expected_auth_post
                    if expected_auth_post
                    else live_vec["live_index_digest"] != expected_raw_post
                )
                if mutated:
                    raise JointMigrationError(
                        ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION,
                        "Live vector index mutated after swap; refusing rollback to preserve newer index data",
                    )

            return ReextractLifecycleResult(
                ok=True,
                state={"vectorBackupId": vec_backup_id, "quiesced": qstate is not None},
            )
        except Exception as exc:  # noqa: BLE001
            if qstate is not None:
                with self._lock:
                    self._quiesced_by_job.pop(rollback_key, None)
                try:
                    self._restore_live_runtime_to_previous(qstate)
                except Exception:
                    pass
            err_code = _error_code_from_exception(exc, ERR_LIVE_INDEX_UNSAFE)
            return ReextractLifecycleResult(
                ok=False,
                error_code=err_code,
                error=redact_secrets(str(exc)),
            )

    def on_rollback(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult:
        """Restore pre-swap disk vector index and live ReMe runtime as a pair with Markdown restore."""
        committed = dict(ctx.committed_state or {})
        job_key = str(ctx.job_id or ctx.backup_id or "default")
        if committed.get("vectorRolledBackOnFailure"):
            # commit_swap already rolled back disk & live runtime; now restart any deferred watchers
            # AFTER reextract has restored Markdown files.
            self._restart_deferred_watchers(job_key)
            return ReextractLifecycleResult(
                ok=True,
                state={"alreadyRolledBack": True},
                metadata={"vectorRolledBack": True, "liveRuntimeRestored": True},
            )

        vec_backup_id = str(committed.get("vectorBackupId") or "").strip()
        if not vec_backup_id:
            return ReextractLifecycleResult(
                ok=True,
                state={"noVectorSwapCommitted": True},
            )

        rollback_key = f"rb:{vec_backup_id}"
        with self._lock:
            rb_qstate = self._quiesced_by_job.pop(rollback_key, None)
            tx_map = self._store_tx_map()
            orig_tx = tx_map.pop(vec_backup_id, None)
            if ctx.backup_id:
                orig_tx = tx_map.pop(str(ctx.backup_id), orig_tx)

        try:
            # Ensure live SQLite handle is closed before restoring vector files on Windows.
            active_qstate = rb_qstate or orig_tx
            if active_qstate is not None and not active_qstate.journal_closed:
                self._close_live_journal_only(active_qstate)

            force_rb = ctx.reason != "explicit_rollback"
            rb_res = rollback_vector_index(
                ctx.workspace_dir,
                backup_id=vec_backup_id,
                metadata_dir=self.config.metadata_dir,
                force=force_rb,
            )

            live_restore_info: dict[str, Any] = {"liveRuntimeRestored": False}
            if orig_tx is not None:
                if rb_qstate is not None and rb_qstate.paused_watchers:
                    orig_tx.paused_watchers.extend(rb_qstate.paused_watchers)
                    rb_qstate.paused_watchers.clear()
                live_restore_info = self._restore_live_runtime_to_previous(orig_tx)
            elif rb_qstate is not None:
                # Fresh process without cached pre-swap as_embedding instance: reload restored disk index
                # and mark embedding rebuild required if active runtime is still on 0.6B while disk rolled back.
                live_restore_info = self._reload_after_cross_process_rollback(rb_qstate)

            return ReextractLifecycleResult(
                ok=True,
                state={
                    "vectorBackupId": vec_backup_id,
                    "restoredFiles": rb_res["restoredFiles"],
                    "removedNewFiles": rb_res["removedNewFiles"],
                    "restoredIndexDigest": rb_res.get("restoredIndexDigest"),
                    **live_restore_info,
                },
                metadata={
                    "vectorBackupId": vec_backup_id,
                    "vectorRolledBack": True,
                    **live_restore_info,
                },
            )
        except Exception as exc:  # noqa: BLE001
            err_code = _error_code_from_exception(exc, "LIFECYCLE_ROLLBACK_FAILED")
            return ReextractLifecycleResult(
                ok=False,
                error_code=err_code,
                error=redact_secrets(str(exc)),
            )

    def _reload_after_cross_process_rollback(self, rb_qstate: _QuiescedLiveState) -> dict[str, Any]:
        file_store = rb_qstate.file_store

        async def _reload_async() -> dict[str, Any]:
            async with file_store._maintenance_guard():  # pylint: disable=protected-access
                jroot = file_store.chunks_path.with_suffix(".shards")
                file_store._journal = IndexJournal(jroot)  # pylint: disable=protected-access
                rb_qstate.journal_closed = False
                file_store._invalidate_vector_matrix_cache()  # pylint: disable=protected-access
                _invalidate_live_store_derived_caches(file_store)
                restored = await file_store._restore_journal()  # pylint: disable=protected-access
                if not restored:
                    await file_store._clear_memory()  # pylint: disable=protected-access
                    await file_store.load()
                # Prevent mixing 0.6B live queries with restored legacy disk index across restart.
                await file_store.require_embedding_rebuild()
            for _jname, job in list(rb_qstate.paused_watchers):
                try:
                    await job.start()
                except Exception:
                    pass
            rb_qstate.paused_watchers.clear()
            return {
                "liveRuntimeRestored": False,
                "runtimeRequiresRestart": True,
                "vectorQueriesPausedUntilRestart": True,
            }

        return _run_on_live_loop(rb_qstate.loop, _reload_async(), timeout=self.config.live_op_timeout_seconds)


# ---------------------------------------------------------------------------
# Auto-Binding Resolver & Hosted Entrypoint Helpers
# ---------------------------------------------------------------------------


def resolve_trusted_joint_config(
    app_context: Any,
    *,
    space_id: str | None = None,
    env: Mapping[str, str] | None = None,
) -> JointMigrationConfig | None:
    """Resolve trusted joint migration config from ``app_context.metadata`` or environment.

    Returns ``None`` ONLY when joint migration is explicitly disabled or unconfigured.
    Raises ``JointMigrationError`` when enabled/malformed with invalid settings.
    """
    if app_context is not None:
        meta = getattr(app_context, "metadata", None)
        if isinstance(meta, dict) and META_JOINT_MIGRATION_CONFIG_KEY in meta:
            raw = meta.get(META_JOINT_MIGRATION_CONFIG_KEY)
            if raw is None:
                return None
            if isinstance(raw, JointMigrationConfig):
                return raw if raw.enabled else None
            if isinstance(raw, Mapping):
                return JointMigrationConfig.from_mapping(raw)
            raise JointMigrationError(
                ERR_JOINT_CONFIG_INVALID,
                f"Invalid trusted metadata config type: {type(raw).__name__}",
            )

    eff_space = validate_space_id(space_id, default="default")
    return JointMigrationConfig.from_env(env=env, space_id=eff_space)


def resolve_joint_lifecycle_hook(
    app_context: Any,
    *,
    space_id: str | None = None,
    workspace_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> ReextractLifecycleHook | None:
    """Auto-resolve a joint reextract+vector lifecycle hook from trusted server config.

    Called by ``reme.direct.lifecycle.resolve_reextract_lifecycle_hook`` whenever no explicit
    custom hook is installed under ``META_REEXTRACT_LIFECYCLE_HOOK_KEY``.
    - Disabled/unconfigured -> returns ``None`` (zero impact).
    - Enabled & valid -> returns cached ``JointReextractVectorLifecycleHook``.
    - Enabled & invalid (or malformed toggle) -> returns ``FailClosedJointLifecycleHook``
      so reextract NEVER degrades silently to markdown-only rebuild!
    """
    eff_space = str(space_id or "default").strip() or "default"
    try:
        cfg = resolve_trusted_joint_config(app_context, space_id=eff_space, env=env)
    except Exception as exc:  # noqa: BLE001
        return FailClosedJointLifecycleHook(
            error_code=_error_code_from_exception(exc, ERR_JOINT_CONFIG_INVALID),
            error=str(exc),
        )

    if cfg is None or not cfg.enabled:
        return None

    ws_resolved = Path(workspace_dir).resolve() if workspace_dir is not None else None
    if app_context is not None and isinstance(getattr(app_context, "metadata", None), dict):
        cache = app_context.metadata.setdefault(META_JOINT_HOOK_CACHE_KEY, {})
        cache_key = (str(ws_resolved or ""), eff_space, id(cfg))
        cached = cache.get(cache_key)
        if isinstance(cached, JointReextractVectorLifecycleHook):
            return cached
        hook = JointReextractVectorLifecycleHook(
            cfg,
            app_context=app_context,
            space_id=eff_space,
            workspace_dir=ws_resolved,
        )
        cache[cache_key] = hook
        return hook

    return JointReextractVectorLifecycleHook(
        cfg,
        app_context=app_context,
        space_id=eff_space,
        workspace_dir=ws_resolved,
    )


def attach_joint_runtime_loop(
    app_or_context: Any,
    loop: asyncio.AbstractEventLoop | None = None,
    *,
    app: Any = None,
    query_side_safety_checker: Callable[[Any, str], tuple[bool, str | None]] | None = None,
) -> None:
    """Attach the owning asyncio event loop (and optional Application/query checker) onto ``app_context``."""
    app_context = getattr(app_or_context, "context", app_or_context)
    if app_context is None or not isinstance(getattr(app_context, "metadata", None), dict):
        raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, "Valid Application or ApplicationContext is required")
    slot = app_context.metadata.setdefault(META_JOINT_RUNTIME_KEY, {})
    if app is not None:
        slot["app"] = app
    elif hasattr(app_or_context, "context"):
        slot["app"] = app_or_context
    if loop is None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
    if loop is not None:
        slot["loop"] = loop
    if query_side_safety_checker is not None:
        slot["query_side_safety_checker"] = query_side_safety_checker


def configure_joint_migration(
    app_or_context: Any,
    config: JointMigrationConfig | Mapping[str, Any] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    space_id: str | None = None,
    event_loop: asyncio.AbstractEventLoop | None = None,
    query_side_safety_checker: Callable[[Any, str], tuple[bool, str | None]] | None = None,
) -> JointMigrationConfig | None:
    """Trusted server-side entrypoint to bind joint reextract + 0.6B vector migration on an Application.

    - Stores validated ``JointMigrationConfig`` in ``app_context.metadata`` (never writable by clients).
    - Captures the owning ``Application`` reference and running event loop when available.
    - Returns ``None`` if disabled; raises ``JointMigrationError`` immediately on invalid config.
    """
    app_context = getattr(app_or_context, "context", app_or_context)
    if app_context is None or not isinstance(getattr(app_context, "metadata", None), dict):
        raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, "Valid Application or ApplicationContext is required")

    resolved_space = str(space_id or app_context.metadata.get("__steno_direct_space_id") or "default").strip() or "default"
    if isinstance(config, JointMigrationConfig):
        resolved_cfg: JointMigrationConfig | None = config if config.enabled else None
    elif isinstance(config, Mapping):
        resolved_cfg = JointMigrationConfig.from_mapping(config)
    elif config is None:
        resolved_cfg = JointMigrationConfig.from_env(env=env, space_id=resolved_space)
    else:
        raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, f"Unsupported config type: {type(config).__name__}")

    attach_joint_runtime_loop(
        app_or_context,
        loop=event_loop,
        app=app_or_context if hasattr(app_or_context, "context") else None,
        query_side_safety_checker=query_side_safety_checker,
    )

    if resolved_cfg is None:
        app_context.metadata.pop(META_JOINT_MIGRATION_CONFIG_KEY, None)
        return None

    app_context.metadata[META_JOINT_MIGRATION_CONFIG_KEY] = resolved_cfg
    return resolved_cfg


# ---------------------------------------------------------------------------
# Persisted 0.6B Restart Restoration & Hosted Entrypoints
# ---------------------------------------------------------------------------


def _expected_identity_for_config(config: JointMigrationConfig, *, space_id: str) -> VerifiedModelIdentity:
    if config.mode == "shared_embedding":
        return build_shared_verified_identity(
            config.client_config_for_space(space_id),
            model_dir=config.model_dir,
        )
    if callable(config.embedder_factory):
        embedder = config.embedder_factory(validate_space_id(space_id, default="default"))
        try:
            if hasattr(embedder, "identity") and isinstance(embedder.identity, VerifiedModelIdentity):
                return embedder.identity
        finally:
            if hasattr(embedder, "close_sync"):
                try:
                    embedder.close_sync()
                except Exception:
                    pass
    from .vector_migration.identity import verify_local_model_bundle

    return verify_local_model_bundle(
        config.model_dir,
        dimensions=config.dimensions,
        max_length=MAX_LENGTH,
        inference_dtype=config.dtype,
    )


def _inspect_persisted_06b_migration_state(
    workspace_dir: str | Path,
    config: JointMigrationConfig,
    *,
    space_id: str,
) -> tuple[str, VerifiedModelIdentity | None]:
    """Check whether ``workspace_dir`` has a persisted active 0.6B migration on disk.

    Returns ``("not_migrated", None)`` if no ``vector_space_manifest.json`` is present,
    or ``("active_06b", expected_identity)`` if the manifest matches the configured 0.6B contract.
    Raises ``JointMigrationError`` (fail-closed) if the manifest is corrupted or mismatched.
    """
    ws = Path(workspace_dir).resolve()
    meta = (ws / config.metadata_dir).resolve()
    manifest_file = manifest_path_for_metadata(meta)
    if not manifest_file.is_file():
        return "not_migrated", None

    try:
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise JointMigrationError(
            ERR_LIVE_INDEX_UNSAFE,
            f"Corrupted {MANIFEST_FILENAME} at {manifest_file}: {exc}",
        ) from exc

    expected_identity = _expected_identity_for_config(config, space_id=space_id)
    try:
        verify_manifest_against_identity(manifest_data, expected_identity, index_location=str(meta))
    except VectorMigrationError as exc:
        raise JointMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"Persisted {MANIFEST_FILENAME} does not match configured 0.6B contract: {exc}",
        ) from exc

    return "active_06b", expected_identity


def _bind_persisted_06b_runtime_before_start(
    app: Any,
    config: JointMigrationConfig,
    *,
    space_id: str,
) -> bool:
    """Bind persisted 0.6B runtime onto an unstarted ReMe 3.4.1 ``Application`` before ``start()``.

    Guarantees restart persistence with ZERO requests ever sent to legacy 4B / port 18883:
    - Replaces ``as_embedding`` with ``SharedEmbeddingAsEmbedding(verify_on_start=True)`` (or local 0.6B).
    - Restores ``LocalEmbeddingStore`` and ``LocalFileStore.embedding_store`` wiring even when
      ``config_parser`` degraded ``local_hf`` to BM25-only (e.g. ``.venv-steno-341`` without torch).
    - Fails closed on startup if the shared 0.6B server is unreachable or fingerprint-mismatched.
    """
    if getattr(app, "is_started", False):
        return False

    eff_space = validate_space_id(space_id, default="default")
    if config.mode == "shared_embedding":
        register_shared_embedding_backend(app)
        client_cfg = config.client_config_for_space(eff_space)
        new_as_emb: BaseAsEmbedding = create_shared_embedding_component(
            client_cfg,
            name=config.as_embedding_name,
            app_context=app.context,
            transport=config.async_transport,
            verify_on_start=True,
        )
        decl_cfg = ComponentConfig.model_validate(
            {
                "backend": SHARED_EMBEDDING_BACKEND,
                "model": client_cfg.model_id,
                "dimensions": REQUIRED_DIMENSIONS,
                "endpoint": client_cfg.endpoint,
                "space_id": client_cfg.space_id,
                "weights_sha256": client_cfg.expected_weights_sha256,
                "model_fingerprint": client_cfg.fingerprint.digest,
            },
        )
    else:
        if callable(config.embedder_factory):
            candidate = config.embedder_factory(eff_space)
        else:
            candidate = Qwen3Mrl06BEmbedder(
                model_path=config.model_dir,
                dimensions=REQUIRED_DIMENSIONS,
                max_length=MAX_LENGTH,
                device=REQUIRED_DEVICE,
                allow_gpu=False,
                dtype=REQUIRED_DTYPE,
                batch_size=config.max_batch_size,
                cpu_threads=config.cpu_threads,
                worker_python=config.worker_python,
                prefer_subprocess=config.prefer_subprocess,
            )
        if not isinstance(candidate, BaseAsEmbedding):
            raise JointMigrationError(
                ERR_LIVE_RUNTIME_SWITCH_FAILED,
                f"Configured local embedder {type(candidate).__name__} is not a BaseAsEmbedding component",
            )
        new_as_emb = candidate
        decl_cfg = None

    as_emb_group = app.context.components.setdefault(ComponentEnum.AS_EMBEDDING.value, {})
    as_emb_group[config.as_embedding_name] = new_as_emb
    if decl_cfg is not None and getattr(app, "config", None) is not None:
        app.config.components.setdefault(ComponentEnum.AS_EMBEDDING.value, {})[config.as_embedding_name] = decl_cfg

    emb_store_group = app.context.components.setdefault(ComponentEnum.EMBEDDING_STORE.value, {})
    emb_store = emb_store_group.get(config.embedding_store_name)
    if emb_store is None:
        emb_store = LocalEmbeddingStore(
            name=config.embedding_store_name,
            backend="local",
            app_context=app.context,
            as_embedding=config.as_embedding_name,
            cache_version=config.cache_version,
            enable_cache=True,
        )
        emb_store_group[config.embedding_store_name] = emb_store
        if getattr(app, "config", None) is not None:
            app.config.components.setdefault(ComponentEnum.EMBEDDING_STORE.value, {})[
                config.embedding_store_name
            ] = ComponentConfig.model_validate(
                {
                    "backend": "local",
                    "as_embedding": config.as_embedding_name,
                    "cache_version": config.cache_version,
                    "enable_cache": True,
                },
            )
    elif getattr(emb_store, "as_embedding", None) is not None and not hasattr(emb_store.as_embedding, "ctype"):
        emb_store.as_embedding = new_as_emb

    file_store_group = app.context.components.get(ComponentEnum.FILE_STORE.value, {})
    file_store = file_store_group.get(config.store_name)
    if isinstance(file_store, LocalFileStore) and file_store.embedding_store is None:
        file_store.embedding_store = file_store.bind(
            config.embedding_store_name,
            BaseEmbeddingStore,
            default_factory=LocalEmbeddingStore,
        )

    slot = app.context.metadata.setdefault(META_JOINT_RUNTIME_KEY, {})
    slot["persisted06bRestored"] = True
    return True


def _install_app_start_hook(
    app: Any,
    *,
    query_side_safety_checker: Callable[[Any, str], tuple[bool, str | None]] | None = None,
    startup_error: BaseException | None = None,
) -> None:
    """Idempotently wrap ``app.start`` so the live event loop is captured even before ``build_service()``."""
    app_context = getattr(app, "context", None)
    if app_context is None or not isinstance(getattr(app_context, "metadata", None), dict):
        return
    slot = app_context.metadata.setdefault(META_JOINT_RUNTIME_KEY, {})
    slot["app"] = app
    if query_side_safety_checker is not None:
        slot["query_side_safety_checker"] = query_side_safety_checker
    if startup_error is not None:
        slot["startup_error"] = startup_error
    else:
        slot.pop("startup_error", None)

    if getattr(app, "_steno_joint_start_wrapped", False):
        return
    orig_start = getattr(app, "start", None)
    if not callable(orig_start):
        return

    async def _joint_wrapped_start(*args: Any, **kwargs: Any) -> Any:
        err = slot.get("startup_error")
        if err is not None:
            raise err
        attach_joint_runtime_loop(
            app,
            loop=asyncio.get_running_loop(),
            app=app,
            query_side_safety_checker=slot.get("query_side_safety_checker"),
        )
        return await orig_start(*args, **kwargs)

    setattr(app, "start", _joint_wrapped_start)
    setattr(app, "_steno_joint_start_wrapped", True)


def _restore_persisted_06b_if_needed(
    app: Any,
    config: JointMigrationConfig,
    *,
    space_id: str,
) -> tuple[bool, BaseException | None]:
    """Check disk for a persisted 0.6B migration and bind it before ``app.start()`` if active."""
    if getattr(app, "is_started", False):
        return False, None
    app_cfg = getattr(app, "config", None) or getattr(getattr(app, "context", None), "app_config", None)
    ws_dir = getattr(app_cfg, "workspace_dir", None)
    if not ws_dir:
        return False, None
    try:
        state, _ident = _inspect_persisted_06b_migration_state(ws_dir, config, space_id=space_id)
        if state == "active_06b":
            bound = _bind_persisted_06b_runtime_before_start(app, config, space_id=space_id)
            return bound, None
        return False, None
    except Exception as exc:  # noqa: BLE001
        return False, exc


def install_joint_migration_on_app(
    app: Any,
    *,
    api: Any = None,
    config: JointMigrationConfig | Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    space_id: str | None = None,
    query_side_safety_checker: Callable[[Any, str], tuple[bool, str | None]] | None = None,
) -> JointMigrationConfig | None:
    """Hosted HTTP entrypoint helper (e.g. for ``managed_backend.py`` ``build_managed_app``).

    1. Binds trusted ``JointMigrationConfig`` onto ``app.context.metadata``.
    2. Restores persisted 0.6B vector binding BEFORE ``app.start()`` if the workspace was
       already migrated (preventing post-restart fallback to legacy 4B).
    3. Wraps ``app.start`` and FastAPI ``api.router.lifespan_context`` (when present) so the
       live event loop is captured automatically before any ``/direct_reextract`` request runs.
    """
    resolved = configure_joint_migration(
        app,
        config=config,
        env=env,
        space_id=space_id,
        event_loop=None,
        query_side_safety_checker=query_side_safety_checker,
    )
    eff_space = str(space_id or app.context.metadata.get("__steno_direct_space_id") or "default").strip() or "default"

    startup_error: BaseException | None = None
    if resolved is not None:
        _bound, startup_error = _restore_persisted_06b_if_needed(app, resolved, space_id=eff_space)
        _install_app_start_hook(
            app,
            query_side_safety_checker=query_side_safety_checker,
            startup_error=startup_error,
        )

    target_api = api
    if target_api is None and getattr(app.context, "service", None) is not None:
        target_api = getattr(app.context.service, "service", None)

    if target_api is not None and hasattr(target_api, "router"):
        prev_lifespan = target_api.router.lifespan_context

        @asynccontextmanager
        async def _joint_lifespan(fastapi_app: Any):
            attach_joint_runtime_loop(
                app,
                loop=asyncio.get_running_loop(),
                app=app,
                query_side_safety_checker=query_side_safety_checker,
            )
            async with prev_lifespan(fastapi_app) as state:
                yield state

        target_api.router.lifespan_context = _joint_lifespan

    return resolved


def install_joint_reextract_hook(
    app: Any,
    *,
    space_id: str | None = None,
    settings: Mapping[str, Any] | None = None,
    config: JointMigrationConfig | Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    api: Any = None,
    query_side_safety_checker: Callable[[Any, str], tuple[bool, str | None]] | None = None,
) -> ReextractLifecycleHook | None:
    """Canonical entrypoint probed by ``managed_backend.py`` ``attach_joint_reextract_hook``.

    Compatible with both ``STENO_REEXTRACT_JOINT_06B`` and ``STENO_JOINT_VECTOR_MIGRATION``:
    - Called BEFORE ``service.build_service(app)`` and ``app.start()``.
    - Defaults ``allow_watcher_pause=True`` unless ``STENO_JOINT_VECTOR_ALLOW_WATCHER_PAUSE``
      is explicitly set, so real managed-mode workspaces with ``index_update_loop`` enabled
      can cleanly pause, switch to 0.6B, and resume the watcher during reextract.
    - Detects persisted 0.6B migration state on disk and binds 0.6B BEFORE ``app.start()`` so
      migrated workspaces stay on 0.6B across restarts with zero leakage to legacy 4B.
    - Installs ``FailClosedJointLifecycleHook`` on invalid/malformed config or corrupted manifest.
    """
    app_context = getattr(app, "context", None)
    if app_context is None or not isinstance(getattr(app_context, "metadata", None), dict):
        raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, "Valid Application with ApplicationContext is required")

    settings_space = str((settings or {}).get("spaceId") or "").strip() if isinstance(settings, Mapping) else ""
    eff_space = (
        str(space_id or "").strip()
        or settings_space
        or str(app_context.metadata.get("__steno_direct_space_id") or "").strip()
        or "default"
    )
    app_cfg = getattr(app, "config", None) or getattr(app_context, "app_config", None)
    ws_dir = Path(str(getattr(app_cfg, "workspace_dir", ""))).resolve() if getattr(app_cfg, "workspace_dir", None) else None

    try:
        if isinstance(config, JointMigrationConfig):
            resolved_cfg: JointMigrationConfig | None = config if config.enabled else None
        elif isinstance(config, Mapping):
            resolved_cfg = JointMigrationConfig.from_mapping(config)
        elif config is None:
            resolved_cfg = JointMigrationConfig.from_env(
                env=env,
                space_id=eff_space,
                default_allow_watcher_pause=True,
            )
        else:
            raise JointMigrationError(ERR_JOINT_CONFIG_INVALID, f"Unsupported config type: {type(config).__name__}")
    except Exception as exc:  # noqa: BLE001
        fail_hook = FailClosedJointLifecycleHook(
            error_code=_error_code_from_exception(exc, ERR_JOINT_CONFIG_INVALID),
            error=str(exc),
        )
        app_context.metadata[META_REEXTRACT_LIFECYCLE_HOOK_KEY] = fail_hook
        return fail_hook

    if resolved_cfg is None or not resolved_cfg.enabled:
        app_context.metadata.pop(META_JOINT_MIGRATION_CONFIG_KEY, None)
        return None

    configure_joint_migration(
        app,
        config=resolved_cfg,
        space_id=eff_space,
        event_loop=None,
        query_side_safety_checker=query_side_safety_checker,
    )

    _bound, startup_error = _restore_persisted_06b_if_needed(app, resolved_cfg, space_id=eff_space)
    _install_app_start_hook(
        app,
        query_side_safety_checker=query_side_safety_checker,
        startup_error=startup_error,
    )

    target_api = api
    if target_api is None and getattr(app_context, "service", None) is not None:
        target_api = getattr(app_context.service, "service", None)
    if target_api is not None and hasattr(target_api, "router"):
        prev_lifespan = target_api.router.lifespan_context

        @asynccontextmanager
        async def _joint_lifespan(fastapi_app: Any):
            attach_joint_runtime_loop(
                app,
                loop=asyncio.get_running_loop(),
                app=app,
                query_side_safety_checker=query_side_safety_checker,
            )
            async with prev_lifespan(fastapi_app) as state:
                yield state

        target_api.router.lifespan_context = _joint_lifespan

    if startup_error is not None:
        fail_hook = FailClosedJointLifecycleHook(
            error_code=_error_code_from_exception(startup_error, ERR_LIVE_INDEX_UNSAFE),
            error=str(startup_error),
        )
        app_context.metadata[META_REEXTRACT_LIFECYCLE_HOOK_KEY] = fail_hook
        return fail_hook

    hook = resolve_joint_lifecycle_hook(
        app_context,
        space_id=eff_space,
        workspace_dir=ws_dir,
    )
    if hook is None:
        fail_hook = FailClosedJointLifecycleHook(
            error_code=ERR_JOINT_CONFIG_INVALID,
            error="Joint migration hook unexpectedly resolved to None",
        )
        app_context.metadata[META_REEXTRACT_LIFECYCLE_HOOK_KEY] = fail_hook
        return fail_hook

    app_context.metadata[META_REEXTRACT_LIFECYCLE_HOOK_KEY] = hook
    return hook


def create_joint_reextract_hook(
    *,
    app_context: Any = None,
    workspace_dir: str | Path | None = None,
    space_id: str = "default",
    settings: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> ReextractLifecycleHook | None:
    """Factory fallback compatible with ``managed_backend.py`` hook discovery."""
    del settings
    eff_space = str(space_id or "default").strip() or "default"
    try:
        cfg = JointMigrationConfig.from_env(
            env=env,
            space_id=eff_space,
            default_allow_watcher_pause=True,
        )
    except Exception as exc:  # noqa: BLE001
        return FailClosedJointLifecycleHook(
            error_code=_error_code_from_exception(exc, ERR_JOINT_CONFIG_INVALID),
            error=str(exc),
        )
    if cfg is None or not cfg.enabled:
        return None
    return JointReextractVectorLifecycleHook(
        cfg,
        app_context=app_context,
        space_id=eff_space,
        workspace_dir=workspace_dir,
    )


build_joint_reextract_hook = create_joint_reextract_hook
JointReextractLifecycleHook = JointReextractVectorLifecycleHook


__all__ = [
    "ENV_JOINT_VECTOR_ALLOW_BACKFILL_CANCEL",
    "ENV_JOINT_VECTOR_ALLOW_WATCHER_PAUSE",
    "ENV_JOINT_VECTOR_AS_EMBEDDING_NAME",
    "ENV_JOINT_VECTOR_CACHE_VERSION",
    "ENV_JOINT_VECTOR_DEVICE",
    "ENV_JOINT_VECTOR_DIMENSIONS",
    "ENV_JOINT_VECTOR_DTYPE",
    "ENV_JOINT_VECTOR_EMBEDDING_STORE_NAME",
    "ENV_JOINT_VECTOR_MIGRATION",
    "ENV_JOINT_VECTOR_MODE",
    "ENV_JOINT_VECTOR_REQUIRE_LIVE_RUNTIME",
    "ENV_JOINT_VECTOR_STORE_NAME",
    "ENV_JOINT_VECTOR_STORE_VERSION",
    "ENV_JOINT_VECTOR_TOKENIZER",
    "ENV_REEXTRACT_JOINT_06B",
    "ERR_CONCURRENT_INDEX_CHANGE",
    "ERR_CONCURRENT_SOURCE_CHANGE",
    "ERR_FORBIDDEN_DIMENSION_BYPASS",
    "ERR_GPU_FORBIDDEN",
    "ERR_JOINT_CONFIG_INVALID",
    "ERR_LIVE_BACKFILL_ACTIVE",
    "ERR_LIVE_INDEX_BUSY",
    "ERR_LIVE_INDEX_UNSAFE",
    "ERR_LIVE_QUERY_SIDE_UNSAFE",
    "ERR_LIVE_RUNTIME_SWITCH_FAILED",
    "ERR_LIVE_RUNTIME_UNREACHABLE",
    "ERR_LIVE_WATCHER_UNSAFE",
    "ERR_MERGED_CORPUS_FAILED",
    "ERR_MODEL_FINGERPRINT_MISMATCH",
    "ERR_PROTECTED_FILE_CONFLICT",
    "ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION",
    "ERR_ROLLBACK_STATE_MISSING",
    "ERR_SHARED_EMBEDDING_UNAVAILABLE",
    "ERR_UNSUPPORTED_DIMENSION",
    "ERR_UNSUPPORTED_DTYPE",
    "FailClosedJointLifecycleHook",
    "JointMigrationConfig",
    "JointMigrationError",
    "JointReextractLifecycleHook",
    "JointReextractVectorLifecycleHook",
    "LiveRuntimeSafetyReport",
    "META_JOINT_HOOK_CACHE_KEY",
    "META_JOINT_MIGRATION_CONFIG_KEY",
    "META_JOINT_RUNTIME_KEY",
    "META_JOINT_TX_STATE_KEY",
    "SharedEmbeddingShadowEmbedder",
    "attach_joint_runtime_loop",
    "build_joint_reextract_hook",
    "build_shared_verified_identity",
    "configure_joint_migration",
    "create_joint_reextract_hook",
    "inspect_live_runtime_safety",
    "inspect_live_vector_index_readonly",
    "install_joint_migration_on_app",
    "install_joint_reextract_hook",
    "resolve_joint_lifecycle_hook",
    "resolve_trusted_joint_config",
]
