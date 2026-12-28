"""Shadow index builder and strict 3.4.1 vector-space integrity verifier.

Builds a 100% ReMe 3.4.1-compatible ``LocalFileStore`` + ``IndexJournal`` +
``BM25Index`` + ``LocalFileGraph`` + ``LocalEmbeddingStore`` shadow index
directly with the verified 1024-d CPU fp32 ``qwen3-0.6b-v2-mt-mrl`` adapter
(local, subprocess worker, or shared loopback 0.6B service) — NEVER computing
legacy 4B embeddings and NEVER touching live workspace metadata during build.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np
import zstandard as zstd

from ...components.base import Dependency
from ...components.embedding_store import LocalEmbeddingStore
from ...components.file_chunker import MarkdownFileChunker
from ...components.file_graph import LocalFileGraph
from ...components.file_store.index_journal import IndexJournal
from ...components.file_store.local_file_store import LocalFileStore
from ...components.keyword_index import BM25Index
from ...components.tokenizer import (
    BaseTokenizer,
    CjkBigramTokenizer,
    JiebaTokenizer,
    RegexTokenizer,
)
from ...schema import FileChunk, FileNode
from ...utils.files.file_version import stat_version
from ...utils.files.paths import canonical_index_path
from .errors import (
    ERR_INDEX_DIGEST_MISMATCH,
    ERR_MANIFEST_MISSING_LEGACY_INDEX,
    ERR_SHADOW_BUILD_FAILED,
    ERR_SHADOW_VALIDATION_FAILED,
    VectorMigrationError,
)
from .identity import (
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    STORE_FORMAT_341,
    VerifiedModelIdentity,
    canonical_json_sha256,
    coerce_verified_identity,
    identity_from_shared_embedding,
    sha256_file,
    validate_cpu_device,
    validate_cpu_fp32_dtype,
    validate_mrl_dimensions,
    verify_manifest_against_identity,
)

# Exact frontmatter projection keys from reme/config/default.yaml (file_chunker.markdown).
DEFAULT_341_FRONTMATTER_KEYS: tuple[str, ...] = (
    "supersedes_ids",
    "supersedes",
    "five4_op",
    "five4_item",
    "five4_target",
    "op",
    "item",
    "target",
    "event_type",
    "date_clue_text",
    "status",
    "known_at",
    "timestamp",
    "entities",
    "entity_keys",
    "revoked",
    "_REVOKED",
    "secret",
    "_SECRET",
    "session_id",
    "session",
)

DEFAULT_WATCH_DIRS: tuple[str, ...] = ("daily", "digest")
DEFAULT_WATCH_SUFFIXES: tuple[str, ...] = (".md",)
DEFAULT_TOKENIZER_BACKEND: str = "regex"
DEFAULT_KEYWORD_INDEX_VERSION: str = "v1"

_BUILTIN_TOKENIZER_ALIASES: dict[str, str] = {
    "regex": "regex",
    "regextokenizer": "regex",
    "cjk_bigram": "cjk_bigram",
    "cjkbigram": "cjk_bigram",
    "cjkbigramtokenizer": "cjk_bigram",
    "jieba": "jieba",
    "jiebatokenizer": "jieba",
}

_BUILTIN_TOKENIZER_CLASSES: dict[str, type[BaseTokenizer]] = {
    "regex": RegexTokenizer,
    "cjk_bigram": CjkBigramTokenizer,
    "jieba": JiebaTokenizer,
}


def _normalize_stopwords_path(path: str | Path | None) -> str | None:
    if path is None:
        return None
    raw = str(path).strip()
    if not raw:
        return None
    resolved = Path(raw).resolve()
    try:
        if resolved == BaseTokenizer.DEFAULT_STOPWORDS_PATH.resolve():
            return None
    except Exception:
        pass
    return str(resolved)


def normalize_tokenizer_backend(backend: str) -> str:
    """Normalize a tokenizer backend name, raising fail-closed on unsupported names."""
    key = str(backend or "").strip().lower()
    canonical = _BUILTIN_TOKENIZER_ALIASES.get(key)
    if canonical is None:
        raise VectorMigrationError(
            ERR_SHADOW_BUILD_FAILED,
            f"Unsupported tokenizer backend {backend!r}; expected one of {sorted(_BUILTIN_TOKENIZER_CLASSES)}",
        )
    return canonical


@dataclass(frozen=True)
class ShadowTokenizerStrategy:
    """Explicit tokenizer and BM25 keyword-index strategy for shadow IndexJournal builds."""

    backend: str = DEFAULT_TOKENIZER_BACKEND
    filter_stopwords: bool = True
    stopwords_path: str | None = None
    jieba_backend: str = "rjieba"
    tokenizer_cls: type[BaseTokenizer] | None = None
    keyword_index_enabled: bool = True
    keyword_index_version: str = DEFAULT_KEYWORD_INDEX_VERSION
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    def __post_init__(self) -> None:
        if type(self.keyword_index_enabled) is not bool:
            raise VectorMigrationError(
                ERR_SHADOW_BUILD_FAILED,
                "keyword_index_enabled must be an explicit boolean",
            )
        if type(self.filter_stopwords) is not bool:
            raise VectorMigrationError(
                ERR_SHADOW_BUILD_FAILED,
                "filter_stopwords must be an explicit boolean",
            )
        object.__setattr__(self, "stopwords_path", _normalize_stopwords_path(self.stopwords_path))
        kw_ver = str(self.keyword_index_version or DEFAULT_KEYWORD_INDEX_VERSION).strip() or DEFAULT_KEYWORD_INDEX_VERSION
        object.__setattr__(self, "keyword_index_version", kw_ver)
        if self.keyword_index_enabled:
            if self.tokenizer_cls is not None:
                if not (isinstance(self.tokenizer_cls, type) and issubclass(self.tokenizer_cls, BaseTokenizer)):
                    raise VectorMigrationError(
                        ERR_SHADOW_BUILD_FAILED,
                        f"tokenizer_cls must be a BaseTokenizer subclass, got {self.tokenizer_cls!r}",
                    )
                if self.tokenizer_cls is RegexTokenizer:
                    object.__setattr__(self, "backend", "regex")
                elif self.tokenizer_cls is CjkBigramTokenizer:
                    object.__setattr__(self, "backend", "cjk_bigram")
                elif self.tokenizer_cls is JiebaTokenizer:
                    object.__setattr__(self, "backend", "jieba")
                else:
                    object.__setattr__(self, "backend", str(self.backend or self.tokenizer_cls.__qualname__))
            else:
                object.__setattr__(self, "backend", normalize_tokenizer_backend(self.backend))
            if self.backend == "jieba":
                jb = str(self.jieba_backend or "rjieba").strip().lower()
                if jb not in JiebaTokenizer.SUPPORTED_BACKENDS:
                    raise VectorMigrationError(
                        ERR_SHADOW_BUILD_FAILED,
                        f"Unsupported jieba backend {self.jieba_backend!r}; expected one of {JiebaTokenizer.SUPPORTED_BACKENDS}",
                    )
                object.__setattr__(self, "jieba_backend", jb)

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "keyword_index_enabled": self.keyword_index_enabled,
            "backend": self.backend if self.keyword_index_enabled else None,
            "tokenizer_class": (
                self.tokenizer_cls.__qualname__
                if self.tokenizer_cls is not None
                else (_BUILTIN_TOKENIZER_CLASSES[self.backend].__qualname__ if self.keyword_index_enabled else None)
            ),
            "filter_stopwords": self.filter_stopwords if self.keyword_index_enabled else None,
            "has_custom_stopwords_path": bool(self.stopwords_path) if self.keyword_index_enabled else False,
            "keyword_index_version": self.keyword_index_version if self.keyword_index_enabled else None,
        }


def build_shadow_tokenizer(
    strategy: ShadowTokenizerStrategy,
    *,
    app_context: Any = None,
    name: str = "default",
) -> BaseTokenizer:
    """Instantiate a fresh shadow ``BaseTokenizer`` matching ``strategy``."""
    if not strategy.keyword_index_enabled:
        raise VectorMigrationError(
            ERR_SHADOW_BUILD_FAILED,
            "Cannot build shadow tokenizer when keyword_index_enabled=False",
        )
    cls = strategy.tokenizer_cls or _BUILTIN_TOKENIZER_CLASSES.get(strategy.backend)
    if cls is None:
        raise VectorMigrationError(
            ERR_SHADOW_BUILD_FAILED,
            f"Unsupported tokenizer backend {strategy.backend!r}",
        )
    common_kwargs: dict[str, Any] = {
        "name": name,
        "app_context": app_context,
        "stopwords_path": strategy.stopwords_path,
        "filter_stopwords": strategy.filter_stopwords,
    }
    if cls is JiebaTokenizer or issubclass(cls, JiebaTokenizer):
        return cls(backend=strategy.jieba_backend, **common_kwargs)
    return cls(**common_kwargs)


def compute_expected_keyword_config(strategy: ShadowTokenizerStrategy) -> str:
    """Compute the exact ``LocalFileStore._keyword_config()`` string for ``strategy``."""
    if not strategy.keyword_index_enabled:
        return ""
    tok = build_shadow_tokenizer(strategy, app_context=None, name="default")
    bm25 = BM25Index(
        name="default",
        app_context=None,
        tokenizer="",
        k1=strategy.bm25_k1,
        b=strategy.bm25_b,
        index_version=strategy.keyword_index_version,
    )
    bm25.tokenizer = tok
    return json.dumps([bm25._tokenizer_fingerprint(), bm25.index_version], separators=(",", ":"))  # pylint: disable=protected-access


def strategy_from_tokenizer_instance(
    tokenizer: BaseTokenizer,
    *,
    keyword_index_version: str = DEFAULT_KEYWORD_INDEX_VERSION,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
) -> ShadowTokenizerStrategy:
    """Extract a ``ShadowTokenizerStrategy`` from an existing ``BaseTokenizer`` instance."""
    tok_cls = type(tokenizer)
    if tok_cls is RegexTokenizer:
        backend = "regex"
    elif tok_cls is CjkBigramTokenizer:
        backend = "cjk_bigram"
    elif tok_cls is JiebaTokenizer:
        backend = "jieba"
    else:
        backend = str(getattr(tokenizer, "backend", "") or tok_cls.__qualname__)
    jieba_backend = getattr(tokenizer, "backend", "rjieba") if isinstance(tokenizer, JiebaTokenizer) else "rjieba"
    if jieba_backend not in JiebaTokenizer.SUPPORTED_BACKENDS:
        jieba_backend = "rjieba"
    return ShadowTokenizerStrategy(
        backend=backend,
        filter_stopwords=bool(getattr(tokenizer, "filter_stopwords", True)),
        stopwords_path=_normalize_stopwords_path(getattr(tokenizer, "stopwords_path", None)),
        jieba_backend=jieba_backend,
        tokenizer_cls=tok_cls,
        keyword_index_enabled=True,
        keyword_index_version=keyword_index_version,
        bm25_k1=float(bm25_k1),
        bm25_b=float(bm25_b),
    )


def _strategy_from_config_mapping(
    raw: Mapping[str, Any],
    *,
    keyword_index_version: str = DEFAULT_KEYWORD_INDEX_VERSION,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
) -> ShadowTokenizerStrategy:
    if raw.get("keyword_index_enabled") is False:
        return ShadowTokenizerStrategy(keyword_index_enabled=False)
    raw_backend = raw.get("backend") or raw.get("tokenizer_backend") or DEFAULT_TOKENIZER_BACKEND
    norm_backend = normalize_tokenizer_backend(str(raw_backend))
    filter_stopwords = raw.get("filter_stopwords", True)
    if type(filter_stopwords) is not bool:
        raise VectorMigrationError(
            ERR_SHADOW_BUILD_FAILED,
            f"tokenizer filter_stopwords must be bool, got {filter_stopwords!r}",
        )
    jieba_backend = str(raw.get("jieba_backend") or ("jieba" if raw.get("backend") == "jieba" else "rjieba"))
    return ShadowTokenizerStrategy(
        backend=norm_backend,
        filter_stopwords=filter_stopwords,
        stopwords_path=_normalize_stopwords_path(raw.get("stopwords_path")),
        jieba_backend=jieba_backend,
        keyword_index_enabled=True,
        keyword_index_version=str(raw.get("keyword_index_version") or keyword_index_version),
        bm25_k1=float(raw.get("bm25_k1", bm25_k1)),
        bm25_b=float(raw.get("bm25_b", bm25_b)),
    )


def _dump_component_config(cfg: Any) -> dict[str, Any] | None:
    if cfg is None:
        return None
    if isinstance(cfg, Mapping):
        return dict(cfg)
    if hasattr(cfg, "model_dump"):
        return dict(cfg.model_dump())
    return None


def _lookup_component_or_config(app_context: Any, ctype: str, name: str) -> tuple[Any | None, dict[str, Any] | None]:
    comp = None
    cfg_dict = None
    if app_context is None:
        return None, None
    comps = getattr(app_context, "components", None)
    if isinstance(comps, dict):
        comp = (comps.get(ctype) or {}).get(name)
    app_cfg = getattr(app_context, "app_config", None)
    cfg_comps = getattr(app_cfg, "components", None) if app_cfg is not None else None
    if isinstance(cfg_comps, dict):
        cfg_dict = _dump_component_config((cfg_comps.get(ctype) or {}).get(name))
    return comp, cfg_dict


def resolve_tokenizer_strategy_from_store(
    file_store: Any = None,
    *,
    app_context: Any = None,
    store_name: str = "default",
) -> ShadowTokenizerStrategy | None:
    """Resolve the active tokenizer / BM25 strategy of a live or unstarted ReMe store.

    Handles both started components (resolved bindings) and pre-start components
    (``Dependency`` placeholders), as well as disabled ``keyword_index``.
    Returns ``None`` if neither ``file_store`` nor ``app_context`` provides store/tokenizer info.
    """
    if file_store is None and app_context is not None:
        file_store, _ = _lookup_component_or_config(app_context, "file_store", store_name)

    if app_context is None and file_store is not None:
        app_context = getattr(file_store, "app_context", None)

    kw_index: Any = None
    kw_cfg: dict[str, Any] | None = None
    kw_name: str | None = None

    if file_store is not None:
        raw_kw = getattr(file_store, "__dict__", {}).get("keyword_index")
        if raw_kw is None:
            # Explicit keyword_index="" disables lexical indexing -> keyword_config == "".
            return ShadowTokenizerStrategy(keyword_index_enabled=False)
        if isinstance(raw_kw, Dependency):
            kw_name = raw_kw.name
            kw_index, kw_cfg = _lookup_component_or_config(app_context, raw_kw.ctype, raw_kw.name)
        else:
            kw_index = raw_kw
            kw_name = getattr(raw_kw, "name", "default")
            if app_context is not None and kw_name:
                _, kw_cfg = _lookup_component_or_config(app_context, "keyword_index", kw_name)
    elif app_context is not None:
        _, fs_cfg = _lookup_component_or_config(app_context, "file_store", store_name)
        if fs_cfg is not None:
            raw_kw_name = fs_cfg.get("keyword_index", "default")
            if not raw_kw_name:
                return ShadowTokenizerStrategy(keyword_index_enabled=False)
            kw_name = str(raw_kw_name)
            kw_index, kw_cfg = _lookup_component_or_config(app_context, "keyword_index", kw_name)
        else:
            kw_index, kw_cfg = _lookup_component_or_config(app_context, "keyword_index", "default")
    else:
        return None

    kw_ver = str(
        getattr(kw_index, "index_version", None)
        or (kw_cfg or {}).get("index_version")
        or DEFAULT_KEYWORD_INDEX_VERSION,
    )
    bm25_k1 = float(getattr(kw_index, "k1", None) if kw_index is not None else (kw_cfg or {}).get("k1", 1.5))
    bm25_b = float(getattr(kw_index, "b", None) if kw_index is not None else (kw_cfg or {}).get("b", 0.75))

    tok_comp: Any = None
    tok_cfg: dict[str, Any] | None = None
    tok_name = "default"

    if kw_index is not None:
        raw_tok = getattr(kw_index, "__dict__", {}).get("tokenizer")
        if isinstance(raw_tok, Dependency):
            tok_name = raw_tok.name
            tok_comp, tok_cfg = _lookup_component_or_config(app_context, raw_tok.ctype, raw_tok.name)
            if tok_comp is None and tok_cfg is None and raw_tok.default_factory is not None:
                tok_comp = raw_tok.default_factory()
        elif isinstance(raw_tok, BaseTokenizer):
            tok_comp = raw_tok
        elif raw_tok is None:
            tok_comp, tok_cfg = _lookup_component_or_config(app_context, "tokenizer", tok_name)
    else:
        if kw_cfg and kw_cfg.get("tokenizer"):
            tok_name = str(kw_cfg["tokenizer"])
        tok_comp, tok_cfg = _lookup_component_or_config(app_context, "tokenizer", tok_name)

    if isinstance(tok_comp, BaseTokenizer):
        return strategy_from_tokenizer_instance(
            tok_comp,
            keyword_index_version=kw_ver,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
        )
    if tok_cfg is not None:
        return _strategy_from_config_mapping(
            tok_cfg,
            keyword_index_version=kw_ver,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
        )
    if file_store is not None or kw_index is not None or kw_cfg is not None:
        # Store/keyword_index exists without an explicit tokenizer config -> ReMe default RegexTokenizer.
        return ShadowTokenizerStrategy(
            backend=DEFAULT_TOKENIZER_BACKEND,
            keyword_index_enabled=True,
            keyword_index_version=kw_ver,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
        )
    return None


def infer_tokenizer_strategy_from_keyword_config(keyword_config: str) -> ShadowTokenizerStrategy | None:
    """Infer a built-in ``ShadowTokenizerStrategy`` from an ``IndexJournal`` ``keyword_config`` string."""
    if keyword_config == "":
        return ShadowTokenizerStrategy(keyword_index_enabled=False)
    try:
        parsed = json.loads(keyword_config)
    except Exception:
        return None
    if not isinstance(parsed, list) or len(parsed) != 2:
        return None
    target_fp, index_version = parsed[0], parsed[1]
    if not isinstance(target_fp, str) or not isinstance(index_version, str) or not target_fp:
        return None

    for backend in ("regex", "cjk_bigram", "jieba"):
        for filter_stopwords in (True, False):
            candidate = ShadowTokenizerStrategy(
                backend=backend,
                filter_stopwords=filter_stopwords,
                keyword_index_enabled=True,
                keyword_index_version=index_version,
            )
            if compute_expected_keyword_config(candidate) == keyword_config:
                return candidate
    return None


def resolve_tokenizer_strategy_from_metadata(
    metadata_dir: str | Path,
    *,
    store_name: str = "default",
    store_version: str = "v1",
) -> tuple[ShadowTokenizerStrategy | None, str | None]:
    """Read-only inspect an existing 3.4.1 ``IndexJournal`` on disk to infer its tokenizer strategy.

    Returns ``(None, None)`` when no committed journal exists on disk yet,
    ``(strategy, raw_keyword_config)`` when a committed journal matches a known strategy,
    or ``(None, raw_keyword_config)`` when a committed journal uses an unrecognized custom
    tokenizer/stopwords configuration. Never mutates SQLite WAL/DELETE mode.
    """
    meta = Path(metadata_dir).resolve()
    jroot = journal_root_for_metadata(meta, store_name=store_name, store_version=store_version)
    db_path = jroot / "index.sqlite3"
    if not db_path.is_file():
        return None, None

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(db_path)
        row = conn.execute("SELECT generation, keyword_config FROM state WHERE singleton = 1").fetchone()
    except sqlite3.Error:
        return None, None
    finally:
        if conn is not None:
            conn.close()

    if row is None or int(row[0] or 0) <= 0:
        return None, None
    raw_kw_config = str(row[1] if row[1] is not None else "")
    return infer_tokenizer_strategy_from_keyword_config(raw_kw_config), raw_kw_config


def coerce_shadow_tokenizer_strategy(
    tokenizer: ShadowTokenizerStrategy | BaseTokenizer | Mapping[str, Any] | str | None = None,
    *,
    tokenizer_backend: str | None = None,
    filter_stopwords: bool | None = None,
    stopwords_path: str | Path | None = None,
    keyword_index_enabled: bool = True,
    keyword_index_version: str = DEFAULT_KEYWORD_INDEX_VERSION,
) -> ShadowTokenizerStrategy:
    """Coerce flexible caller arguments into a validated ``ShadowTokenizerStrategy``."""
    if not keyword_index_enabled:
        return ShadowTokenizerStrategy(keyword_index_enabled=False)

    if isinstance(tokenizer, ShadowTokenizerStrategy):
        base = tokenizer
    elif isinstance(tokenizer, BaseTokenizer):
        base = strategy_from_tokenizer_instance(tokenizer, keyword_index_version=keyword_index_version)
    elif isinstance(tokenizer, Mapping):
        base = _strategy_from_config_mapping(tokenizer, keyword_index_version=keyword_index_version)
    elif isinstance(tokenizer, str):
        base = ShadowTokenizerStrategy(
            backend=normalize_tokenizer_backend(tokenizer),
            keyword_index_version=keyword_index_version,
        )
    elif tokenizer is None:
        base = ShadowTokenizerStrategy(
            backend=normalize_tokenizer_backend(tokenizer_backend) if tokenizer_backend else DEFAULT_TOKENIZER_BACKEND,
            keyword_index_version=keyword_index_version,
        )
    else:
        raise VectorMigrationError(
            ERR_SHADOW_BUILD_FAILED,
            f"Unsupported tokenizer specification type: {type(tokenizer).__name__}",
        )

    if tokenizer_backend is not None and tokenizer is not None:
        norm_be = normalize_tokenizer_backend(tokenizer_backend)
        if base.keyword_index_enabled and base.backend != norm_be:
            raise VectorMigrationError(
                ERR_SHADOW_BUILD_FAILED,
                f"Conflicting tokenizer specifications: tokenizer={base.backend!r} vs tokenizer_backend={norm_be!r}",
            )

    if filter_stopwords is not None or stopwords_path is not None:
        return ShadowTokenizerStrategy(
            backend=base.backend,
            filter_stopwords=base.filter_stopwords if filter_stopwords is None else bool(filter_stopwords),
            stopwords_path=base.stopwords_path if stopwords_path is None else _normalize_stopwords_path(stopwords_path),
            jieba_backend=base.jieba_backend,
            tokenizer_cls=base.tokenizer_cls,
            keyword_index_enabled=base.keyword_index_enabled,
            keyword_index_version=base.keyword_index_version,
            bm25_k1=base.bm25_k1,
            bm25_b=base.bm25_b,
        )
    return base


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def journal_root_for_metadata(
    metadata_dir: Path,
    *,
    store_name: str = "default",
    store_version: str = "v1",
) -> Path:
    """Exact 3.4.1 ``LocalFileStore`` journal path: ``file_chunks_<name>_<ver>.jsonl.shards``."""
    chunks_path = metadata_dir / "file_store" / f"file_chunks_{store_name}_{store_version}.jsonl.zst"
    return chunks_path.with_suffix(".shards")


def manifest_path_for_metadata(metadata_dir: Path) -> Path:
    return metadata_dir / "file_store" / MANIFEST_FILENAME


def embedding_cache_path_for_metadata(
    metadata_dir: Path,
    vector_space_id: str,
    *,
    embedding_store_name: str = "default",
    cache_version: str = "v1",
) -> Path:
    return metadata_dir / "embedding_store" / f"{embedding_store_name}_{cache_version}_{vector_space_id}.npz"


def checkpoint_journal_sqlite(journal_root: Path) -> None:
    """Flush WAL frames into ``index.sqlite3`` and switch to DELETE mode if needed.

    Strictly a no-op when ``index.sqlite3`` is already in ``delete`` mode without
    ``-wal``/``-shm`` sidecars, so read-only inspection never bumps the SQLite header.
    """
    db_path = journal_root / "index.sqlite3"
    if not db_path.is_file():
        return
    wal_path = journal_root / "index.sqlite3-wal"
    shm_path = journal_root / "index.sqlite3-shm"
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("PRAGMA journal_mode").fetchone()
        mode = str(row[0] if row else "").strip().lower()
        if mode == "delete" and not wal_path.exists() and not shm_path.exists():
            return
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.commit()
    finally:
        conn.close()


def collect_workspace_markdown_manifest(
    workspace_dir: Path,
    *,
    watch_dirs: Sequence[str] = DEFAULT_WATCH_DIRS,
    watch_suffixes: Sequence[str] = DEFAULT_WATCH_SUFFIXES,
) -> tuple[list[tuple[str, Path]], dict[str, str], str]:
    """Deterministically enumerate watched markdown files and compute their SHA-256 manifest."""
    root = Path(workspace_dir).resolve()
    suffix_set = {s.lower() if s.startswith(".") else f".{s.lower()}" for s in watch_suffixes}
    discovered: list[tuple[str, Path]] = []
    manifest: dict[str, str] = {}

    for rel_dir in watch_dirs:
        base = root / rel_dir
        if not base.is_dir() or base.is_symlink():
            continue
        for fp in sorted(base.rglob("*")):
            if fp.is_symlink() or not fp.is_file():
                continue
            if fp.suffix.lower() not in suffix_set:
                continue
            resolved = fp.resolve()
            try:
                rel_posix = canonical_index_path(resolved.relative_to(root).as_posix())
            except ValueError as exc:
                raise VectorMigrationError(
                    ERR_SHADOW_BUILD_FAILED,
                    f"Refusing path outside workspace root: {fp}",
                ) from exc
            discovered.append((rel_posix, resolved))
            manifest[rel_posix] = sha256_file(resolved)

    discovered.sort(key=lambda item: item[0])
    manifest_digest = canonical_json_sha256(manifest)
    return discovered, manifest, manifest_digest


def compute_chunks_embedding_digest(
    chunks: Iterable[FileChunk],
    *,
    expected_dimensions: int,
) -> str:
    """Match ``LocalFileStore._chunks_embedding_digest()`` byte-for-byte."""
    eligible = sorted(
        (chunk for chunk in chunks if chunk.embedding is not None and len(chunk.embedding) == expected_dimensions),
        key=lambda c: c.id,
    )
    digest = hashlib.sha256()
    for chunk in eligible:
        digest.update(chunk.id.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(np.asarray(chunk.embedding, dtype=np.float16).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class LoadedJournalSnapshot:
    """In-memory snapshot read strictly from a 3.4.1 ``IndexJournal``."""

    generation: int
    slots: int
    keyword_config: str
    nodes: dict[str, FileNode]
    chunks: dict[str, FileChunk]
    keyword_rows: list[Any]
    manifest: dict[str, Any] | None


def load_journal_snapshot(
    metadata_dir: Path,
    *,
    store_name: str = "default",
    store_version: str = "v1",
) -> LoadedJournalSnapshot:
    """Read a 3.4.1 ``IndexJournal`` + optional ``vector_space_manifest.json`` cleanly."""
    jroot = journal_root_for_metadata(metadata_dir, store_name=store_name, store_version=store_version)
    db_path = jroot / "index.sqlite3"
    if not jroot.is_dir() or not db_path.is_file():
        raise VectorMigrationError(
            ERR_SHADOW_VALIDATION_FAILED,
            f"3.4.1 IndexJournal not found at {jroot}",
            details={"journal_root": str(jroot)},
        )

    manifest_file = manifest_path_for_metadata(metadata_dir)
    manifest_data: dict[str, Any] | None = None
    if manifest_file.is_file():
        try:
            manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise VectorMigrationError(
                ERR_SHADOW_VALIDATION_FAILED,
                f"Corrupted {MANIFEST_FILENAME} at {manifest_file}: {exc}",
            ) from exc

    decompressor = zstd.ZstdDecompressor()
    journal = IndexJournal(jroot)
    nodes: dict[str, FileNode] = {}
    chunks: dict[str, FileChunk] = {}
    keyword_rows: list[Any] = []
    try:
        with journal.read() as (generation, slots, config, rows):
            for path, chunk_data, graph_data, keyword_data in rows:
                node = FileNode.model_validate_json(graph_data)
                lines = decompressor.decompress(chunk_data).split(b"\n")
                file_chunks = [LocalFileStore._deserialize_chunk(line) for line in lines if line]
                ids = [c.id for c in file_chunks]
                if node.path != path or ids != node.chunk_ids or len(set(ids)) != len(ids):
                    raise VectorMigrationError(
                        ERR_SHADOW_VALIDATION_FAILED,
                        f"Graph/chunk shard inconsistency for {path!r}",
                    )
                terms = json.loads(decompressor.decompress(keyword_data))
                nodes[path] = node
                for c in file_chunks:
                    chunks[c.id] = c
                keyword_rows.extend(terms)
    finally:
        journal.close()
        checkpoint_journal_sqlite(jroot)

    return LoadedJournalSnapshot(
        generation=int(generation),
        slots=int(slots),
        keyword_config=str(config),
        nodes=nodes,
        chunks=chunks,
        keyword_rows=keyword_rows,
        manifest=manifest_data,
    )


@dataclass(frozen=True)
class IndexVerificationReport:
    ok: bool
    metadata_dir: str
    journal_generation: int
    file_count: int
    chunk_count: int
    embedded_chunk_count: int
    chunks_embedding_digest: str
    model_fingerprint: str
    vector_space_id: str
    dimensions: int
    source_manifest_digest: str | None
    keyword_config: str = ""


def verify_vector_index(
    metadata_dir: str | Path,
    expected_identity: Any,
    *,
    store_name: str = "default",
    store_version: str = "v1",
    expected_source_manifest_digest: str | None = None,
    expected_keyword_config: str | None = None,
) -> tuple[IndexVerificationReport, LoadedJournalSnapshot]:
    """Strictly verify a shadow or live 3.4.1 index against ``expected_identity``."""
    expected = coerce_verified_identity(expected_identity)
    meta = Path(metadata_dir).resolve()
    manifest_file = manifest_path_for_metadata(meta)
    if not manifest_file.is_file():
        raise VectorMigrationError(
            ERR_MANIFEST_MISSING_LEGACY_INDEX,
            (
                f"Vector index under {meta} lacks {MANIFEST_FILENAME}; "
                "refusing to mix or serve unverified/legacy (e.g. 4B) vectors."
            ),
            details={"metadata_dir": str(meta)},
        )

    snapshot = load_journal_snapshot(meta, store_name=store_name, store_version=store_version)
    verify_manifest_against_identity(snapshot.manifest, expected, index_location=str(meta))
    assert snapshot.manifest is not None

    manifest = snapshot.manifest
    if int(manifest.get("journal_generation", -1)) != snapshot.generation:
        raise VectorMigrationError(
            ERR_INDEX_DIGEST_MISMATCH,
            (
                f"IndexJournal generation mismatch: manifest={manifest.get('journal_generation')}, "
                f"actual={snapshot.generation}"
            ),
            details={"metadata_dir": str(meta)},
        )

    if "keyword_config" in manifest and str(manifest.get("keyword_config")) != snapshot.keyword_config:
        raise VectorMigrationError(
            ERR_INDEX_DIGEST_MISMATCH,
            (
                f"IndexJournal keyword_config mismatch: manifest={manifest.get('keyword_config')!r}, "
                f"actual={snapshot.keyword_config!r}"
            ),
            details={"metadata_dir": str(meta)},
        )

    if expected_keyword_config is not None and snapshot.keyword_config != expected_keyword_config:
        raise VectorMigrationError(
            ERR_INDEX_DIGEST_MISMATCH,
            (
                f"IndexJournal keyword_config mismatch against expected tokenizer policy: "
                f"expected={expected_keyword_config!r}, actual={snapshot.keyword_config!r}"
            ),
            details={"metadata_dir": str(meta)},
        )

    dim = expected.dimensions
    missing_or_bad = [
        c.id
        for c in snapshot.chunks.values()
        if c.text and (c.embedding is None or len(c.embedding) != dim or not np.isfinite(c.embedding).all())
    ]
    if missing_or_bad:
        raise VectorMigrationError(
            ERR_SHADOW_VALIDATION_FAILED,
            f"Index has {len(missing_or_bad)} chunk(s) with missing/invalid/wrong-dim embeddings",
            details={"sample_chunk_ids": missing_or_bad[:5], "expected_dimensions": dim},
        )

    actual_digest = compute_chunks_embedding_digest(snapshot.chunks.values(), expected_dimensions=dim)
    expected_digest = str(manifest.get("chunks_embedding_digest") or "")
    if actual_digest != expected_digest:
        raise VectorMigrationError(
            ERR_INDEX_DIGEST_MISMATCH,
            "chunks_embedding_digest mismatch: index vectors were altered or belong to another build",
            details={"expected": expected_digest, "actual": actual_digest},
        )

    if int(manifest.get("chunk_count", -1)) != len(snapshot.chunks):
        raise VectorMigrationError(
            ERR_INDEX_DIGEST_MISMATCH,
            f"chunk_count mismatch: manifest={manifest.get('chunk_count')}, actual={len(snapshot.chunks)}",
        )

    if expected_source_manifest_digest is not None:
        actual_src_digest = str(manifest.get("source_manifest_digest") or "")
        if actual_src_digest != expected_source_manifest_digest:
            raise VectorMigrationError(
                ERR_INDEX_DIGEST_MISMATCH,
                "source_manifest_digest mismatch between built shadow index and expected markdown sources",
                details={"expected": expected_source_manifest_digest, "actual": actual_src_digest},
            )

    embedded_count = sum(1 for c in snapshot.chunks.values() if c.embedding is not None and len(c.embedding) == dim)
    report = IndexVerificationReport(
        ok=True,
        metadata_dir=str(meta),
        journal_generation=snapshot.generation,
        file_count=len(snapshot.nodes),
        chunk_count=len(snapshot.chunks),
        embedded_chunk_count=embedded_count,
        chunks_embedding_digest=actual_digest,
        model_fingerprint=expected.model_fingerprint,
        vector_space_id=expected.vector_space_id,
        dimensions=dim,
        source_manifest_digest=manifest.get("source_manifest_digest"),
        keyword_config=snapshot.keyword_config,
    )
    return report, snapshot


class _ShadowAppContext:
    """Minimal ReMe ``ApplicationContext`` shim targeting an isolated shadow metadata directory."""

    def __init__(self, workspace_dir: Path, shadow_metadata_dir: Path) -> None:
        self.app_config = SimpleNamespace(
            workspace_dir=str(workspace_dir.resolve()),
            metadata_dir=str(shadow_metadata_dir.resolve()),
        )
        self.components: dict[str, dict[str, Any]] = {}
        self.metadata: dict[str, Any] = {}

    def register(self, ctype: str, name: str, component: Any) -> None:
        self.components.setdefault(ctype, {})[name] = component


@dataclass(frozen=True)
class ShadowBuildResult:
    ok: bool
    build_id: str
    source_workspace_dir: str
    shadow_metadata_dir: str
    manifest_path: str
    journal_root: str
    embedding_cache_path: str
    file_count: int
    chunk_count: int
    embedded_chunk_count: int
    journal_generation: int
    chunks_embedding_digest: str
    source_manifest_digest: str
    model_identity: dict[str, Any]
    manifest: dict[str, Any]
    keyword_config: str = ""
    tokenizer_backend: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "build_id": self.build_id,
            "source_workspace_dir": self.source_workspace_dir,
            "shadow_metadata_dir": self.shadow_metadata_dir,
            "manifest_path": self.manifest_path,
            "journal_root": self.journal_root,
            "embedding_cache_path": self.embedding_cache_path,
            "file_count": self.file_count,
            "chunk_count": self.chunk_count,
            "embedded_chunk_count": self.embedded_chunk_count,
            "journal_generation": self.journal_generation,
            "chunks_embedding_digest": self.chunks_embedding_digest,
            "source_manifest_digest": self.source_manifest_digest,
            "keyword_config": self.keyword_config,
            "tokenizer_backend": self.tokenizer_backend,
            "model_identity": dict(self.model_identity),
        }


def _resolve_embedder_identity(embedder: Any) -> VerifiedModelIdentity:
    if hasattr(embedder, "identity") and isinstance(embedder.identity, VerifiedModelIdentity):
        identity = embedder.identity
    else:
        identity = identity_from_shared_embedding(embedder, require_canonical_weights=True)
    validate_mrl_dimensions(identity.dimensions)
    validate_cpu_device(identity.device)
    validate_cpu_fp32_dtype(identity.inference_dtype)
    return identity


async def _build_shadow_index_async(
    source_workspace_dir: Path,
    shadow_metadata_dir: Path,
    embedder: Any,
    *,
    watch_dirs: Sequence[str],
    watch_suffixes: Sequence[str],
    store_name: str,
    store_version: str,
    cache_version: str,
    max_batch_size: int,
    allow_empty: bool,
    tokenizer: ShadowTokenizerStrategy | BaseTokenizer | Mapping[str, Any] | str | None = None,
    tokenizer_backend: str | None = None,
    source_metadata_dir: Path | None = None,
) -> ShadowBuildResult:
    source_root = source_workspace_dir.resolve()
    shadow_meta = shadow_metadata_dir.resolve()
    live_meta = (source_root / "metadata").resolve()
    if shadow_meta == live_meta:
        raise VectorMigrationError(
            ERR_SHADOW_BUILD_FAILED,
            "shadow_metadata_dir must be strictly isolated from live <workspace>/metadata",
        )

    if tokenizer is not None or tokenizer_backend is not None:
        resolved_strategy = coerce_shadow_tokenizer_strategy(
            tokenizer,
            tokenizer_backend=tokenizer_backend,
        )
    elif source_metadata_dir is not None:
        inferred, raw_kw_cfg = resolve_tokenizer_strategy_from_metadata(
            source_metadata_dir,
            store_name=store_name,
            store_version=store_version,
        )
        if inferred is not None:
            resolved_strategy = inferred
        elif raw_kw_cfg is not None:
            raise VectorMigrationError(
                ERR_SHADOW_BUILD_FAILED,
                (
                    f"Existing IndexJournal under {Path(source_metadata_dir).resolve()} uses unrecognized "
                    f"keyword_config {raw_kw_cfg!r}; pass explicit tokenizer strategy to build shadow index."
                ),
            )
        else:
            resolved_strategy = ShadowTokenizerStrategy()
    else:
        resolved_strategy = ShadowTokenizerStrategy()

    files, source_manifest, source_manifest_digest = collect_workspace_markdown_manifest(
        source_root,
        watch_dirs=watch_dirs,
        watch_suffixes=watch_suffixes,
    )
    if not files and not allow_empty:
        raise VectorMigrationError(
            ERR_SHADOW_BUILD_FAILED,
            f"No markdown files found under {list(watch_dirs)} in {source_root}; refusing empty shadow index",
        )

    if shadow_meta.exists():
        shutil.rmtree(shadow_meta)
    shadow_meta.mkdir(parents=True, exist_ok=True)

    # Eagerly initialize & verify the real 0.6B embedder before creating index artifacts.
    if hasattr(embedder, "initialize_model") and callable(embedder.initialize_model):
        await asyncio.to_thread(embedder.initialize_model)
    identity = _resolve_embedder_identity(embedder)

    ctx = _ShadowAppContext(source_root, shadow_meta)
    shadow_tokenizer: BaseTokenizer | None = None
    keyword_index: BM25Index | None = None
    if resolved_strategy.keyword_index_enabled:
        shadow_tokenizer = build_shadow_tokenizer(resolved_strategy, app_context=ctx, name="default")
        ctx.register("tokenizer", "default", shadow_tokenizer)
    ctx.register("as_embedding", "default", embedder)
    embedding_store = LocalEmbeddingStore(
        name="default",
        app_context=ctx,
        as_embedding="default",
        cache_version=cache_version,
        max_batch_size=max(1, int(max_batch_size)),
        enable_cache=True,
    )
    ctx.register("embedding_store", "default", embedding_store)
    file_graph = LocalFileGraph(name=store_name, app_context=ctx)
    ctx.register("file_graph", store_name, file_graph)
    if resolved_strategy.keyword_index_enabled:
        keyword_index = BM25Index(
            name="default",
            app_context=ctx,
            tokenizer="default",
            k1=resolved_strategy.bm25_k1,
            b=resolved_strategy.bm25_b,
            index_version=resolved_strategy.keyword_index_version,
        )
        ctx.register("keyword_index", "default", keyword_index)
    file_store = LocalFileStore(
        name=store_name,
        app_context=ctx,
        embedding_store="default",
        keyword_index="default" if resolved_strategy.keyword_index_enabled else "",
        file_graph=store_name,
        tag_index="",
        store_version=store_version,
    )
    ctx.register("file_store", store_name, file_store)

    chunker = MarkdownFileChunker(
        name="markdown",
        app_context=ctx,
        embed_toc=True,
        max_ast_sections=100,
        include_frontmatter_in_metadata=True,
        include_frontmatter_keys_in_metadata=list(DEFAULT_341_FRONTMATTER_KEYS),
    )

    components_to_start: list[Any] = []
    if shadow_tokenizer is not None:
        components_to_start.append(shadow_tokenizer)
    components_to_start.extend((embedding_store, file_graph))
    if keyword_index is not None:
        components_to_start.append(keyword_index)
    components_to_start.append(file_store)

    started_components = []
    try:
        for comp in components_to_start:
            await comp.start()
            started_components.append(comp)

        upsert_items: list[tuple[FileNode, list[FileChunk]]] = []
        for _rel_path, abs_path in files:
            st = abs_path.stat()
            node, chunks = await chunker.chunk(abs_path)
            node.source_version = stat_version(st)
            upsert_items.append((node, chunks))

        if upsert_items:
            await file_store.upsert(upsert_items)

        # Ensure every non-empty chunk has a valid 0.6B embedding of exact dimension.
        missing_chunks = [
            c.id
            for c in file_store.file_chunks.values()
            if c.text and (c.embedding is None or len(c.embedding) != identity.dimensions)
        ]
        if missing_chunks:
            raise VectorMigrationError(
                ERR_SHADOW_BUILD_FAILED,
                f"Shadow build left {len(missing_chunks)} chunk(s) without valid {identity.dimensions}-d embeddings",
                details={"missing_chunk_ids": missing_chunks[:10]},
            )

        # Persist embedding_store cache explicitly (LocalFileStore journal commits during upsert).
        await embedding_store.dump()
        journal_gen = int(file_store._journal_generation)  # pylint: disable=protected-access
        journal_keyword_config = str(file_store._journal_keyword_config)  # pylint: disable=protected-access
        chunks_digest = file_store._chunks_embedding_digest()  # pylint: disable=protected-access
        chunk_count = len(file_store.file_chunks)
        embedded_count = sum(
            1
            for c in file_store.file_chunks.values()
            if c.embedding is not None and len(c.embedding) == identity.dimensions
        )
    finally:
        for comp in reversed(started_components):
            try:
                await comp.close()
            except Exception:
                pass

    jroot = journal_root_for_metadata(shadow_meta, store_name=store_name, store_version=store_version)
    checkpoint_journal_sqlite(jroot)

    build_id = f"vecshadow-{uuid4().hex[:12]}"
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "format": STORE_FORMAT_341,
        "build_id": build_id,
        "built_at_utc": _utc_now_iso(),
        "store_name": store_name,
        "store_version": store_version,
        "cache_version": cache_version,
        "watch_dirs": list(watch_dirs),
        "watch_suffixes": list(watch_suffixes),
        "journal_generation": journal_gen,
        "keyword_config": journal_keyword_config,
        "tokenizer_backend": resolved_strategy.backend if resolved_strategy.keyword_index_enabled else None,
        "tokenizer_strategy": resolved_strategy.to_manifest_dict(),
        "file_count": len(files),
        "chunk_count": chunk_count,
        "embedded_chunk_count": embedded_count,
        "chunks_embedding_digest": chunks_digest,
        "source_manifest_digest": source_manifest_digest,
        "source_files_manifest": source_manifest,
        "model_identity": identity.to_manifest_dict(),
    }
    manifest_file = manifest_path_for_metadata(shadow_meta)
    _atomic_write_json(manifest_file, manifest)

    # Re-open and strictly verify the built shadow index before returning.
    report, _snapshot = verify_vector_index(
        shadow_meta,
        identity,
        store_name=store_name,
        store_version=store_version,
        expected_source_manifest_digest=source_manifest_digest,
        expected_keyword_config=journal_keyword_config,
    )

    cache_file = embedding_cache_path_for_metadata(
        shadow_meta,
        identity.vector_space_id,
        cache_version=cache_version,
    )
    return ShadowBuildResult(
        ok=True,
        build_id=build_id,
        source_workspace_dir=str(source_root),
        shadow_metadata_dir=str(shadow_meta),
        manifest_path=str(manifest_file),
        journal_root=str(jroot),
        embedding_cache_path=str(cache_file),
        file_count=report.file_count,
        chunk_count=report.chunk_count,
        embedded_chunk_count=report.embedded_chunk_count,
        journal_generation=report.journal_generation,
        chunks_embedding_digest=report.chunks_embedding_digest,
        source_manifest_digest=source_manifest_digest,
        model_identity=identity.to_manifest_dict(),
        manifest=manifest,
        keyword_config=report.keyword_config,
        tokenizer_backend=resolved_strategy.backend if resolved_strategy.keyword_index_enabled else None,
    )


def build_shadow_vector_index(
    source_workspace_dir: str | Path,
    shadow_metadata_dir: str | Path,
    embedder: Any,
    *,
    watch_dirs: Sequence[str] = DEFAULT_WATCH_DIRS,
    watch_suffixes: Sequence[str] = DEFAULT_WATCH_SUFFIXES,
    store_name: str = "default",
    store_version: str = "v1",
    cache_version: str = "v1",
    max_batch_size: int = 16,
    allow_empty: bool = False,
    tokenizer: ShadowTokenizerStrategy | BaseTokenizer | Mapping[str, Any] | str | None = None,
    tokenizer_backend: str | None = None,
    source_metadata_dir: str | Path | None = None,
) -> ShadowBuildResult:
    """Synchronous entry point to build and verify a 3.4.1-compatible 0.6B shadow index."""
    return asyncio.run(
        _build_shadow_index_async(
            Path(source_workspace_dir),
            Path(shadow_metadata_dir),
            embedder,
            watch_dirs=watch_dirs,
            watch_suffixes=watch_suffixes,
            store_name=store_name,
            store_version=store_version,
            cache_version=cache_version,
            max_batch_size=max_batch_size,
            allow_empty=allow_empty,
            tokenizer=tokenizer,
            tokenizer_backend=tokenizer_backend,
            source_metadata_dir=Path(source_metadata_dir) if source_metadata_dir is not None else None,
        ),
    )


async def build_shadow_vector_index_async(
    source_workspace_dir: str | Path,
    shadow_metadata_dir: str | Path,
    embedder: Any,
    *,
    watch_dirs: Sequence[str] = DEFAULT_WATCH_DIRS,
    watch_suffixes: Sequence[str] = DEFAULT_WATCH_SUFFIXES,
    store_name: str = "default",
    store_version: str = "v1",
    cache_version: str = "v1",
    max_batch_size: int = 16,
    allow_empty: bool = False,
    tokenizer: ShadowTokenizerStrategy | BaseTokenizer | Mapping[str, Any] | str | None = None,
    tokenizer_backend: str | None = None,
    source_metadata_dir: str | Path | None = None,
) -> ShadowBuildResult:
    """Async entry point for callers already running inside an event loop."""
    return await _build_shadow_index_async(
        Path(source_workspace_dir),
        Path(shadow_metadata_dir),
        embedder,
        watch_dirs=watch_dirs,
        watch_suffixes=watch_suffixes,
        store_name=store_name,
        store_version=store_version,
        cache_version=cache_version,
        max_batch_size=max_batch_size,
        allow_empty=allow_empty,
        tokenizer=tokenizer,
        tokenizer_backend=tokenizer_backend,
        source_metadata_dir=Path(source_metadata_dir) if source_metadata_dir is not None else None,
    )
