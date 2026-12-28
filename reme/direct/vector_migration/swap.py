"""Atomic index swap and rollback coordinator for 3.4.1 LocalFileStore vector migration.

Designed to integrate cleanly alongside ``RemeDirectReextractService`` without
modifying ``reme/direct/reextract.py``.

Key safety guarantees:
- Exclusive file lock + in-process lock prevents concurrent swap/rollback races.
- Pre-swap verifies shadow index model identity (1024-d CPU fp32 0.6B),
  ``chunks_embedding_digest``, optional live markdown source manifest digest
  (``CONCURRENT_SOURCE_CHANGE``), and optional live index state digest
  (``CONCURRENT_INDEX_CHANGE``).
- Full SHA-256 backup of all live 3.4.1 index artifacts (``IndexJournal`` shards,
  legacy ``file_chunks_*.jsonl.zst``, ``vector_space_manifest.json``, legacy
  ``file_graph/*.jsonl.zst``, legacy ``keyword_index/bm25_*.pkl``, and target
  ``embedding_store/*.npz``). Legacy 4B ``embedding_store`` cache files with a
  different ``vector_space_id`` are preserved untouched.
- Automatic rollback on ANY mid-swap failure (including test-injected failures).
- Explicit ``rollback_vector_index`` verifies backup SHA-256 integrity AND
  distinguishes benign post-swap reopen/query derived cache mutations from real
  post-swap writes:
  - Benign reopen/query mutations (strictly limited to SQLite WAL<->DELETE header
    change-counter bytes when logical ``IndexJournal`` tables/``objects.pack``/
    ``CURRENT`` are 100% identical, plus derived ``embedding_store/*.npz`` LRU
    query-cache updates) are explicitly audited in ``benignDerivedChanges`` and
    do NOT false-block rollback.
  - ANY real post-swap write or tamper (new/updated/deleted chunks via ``upsert``/
    ``delete``/``reindex``/``clear``/backfill, SQLite row/generation/pack changes,
    manifest edits, legacy index edits, or journal corruption) ALWAYS refuses
    rollback with ``ROLLBACK_CONFLICT_POST_SWAP_MUTATION`` (unless ``force=True``).
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any
from uuid import uuid4

from .errors import (
    ERR_BACKUP_CORRUPTED,
    ERR_BACKUP_NOT_FOUND,
    ERR_CONCURRENT_INDEX_CHANGE,
    ERR_CONCURRENT_SOURCE_CHANGE,
    ERR_LOCK_BUSY,
    ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION,
    ERR_SWAP_FAILED_ROLLED_BACK,
    VectorMigrationError,
)
from .identity import (
    canonical_json_sha256,
    coerce_verified_identity,
    sha256_file,
)
from .shadow_index import (
    DEFAULT_WATCH_DIRS,
    DEFAULT_WATCH_SUFFIXES,
    checkpoint_journal_sqlite,
    collect_workspace_markdown_manifest,
    embedding_cache_path_for_metadata,
    journal_root_for_metadata,
    manifest_path_for_metadata,
    verify_vector_index,
)

_PROC_LOCK = threading.Lock()
_STANDARD_JOURNAL_FILES = frozenset(
    {
        "CURRENT",
        "index.sqlite3",
        "index.sqlite3-wal",
        "index.sqlite3-shm",
        "objects.pack",
    },
)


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


@contextmanager
def _exclusive_migration_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _PROC_LOCK:
        fh = lock_path.open("a+b")
        try:
            fh.seek(0)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise VectorMigrationError(
                        ERR_LOCK_BUSY,
                        f"Vector migration lock is held by another process: {lock_path}",
                    ) from exc
            else:  # pragma: no cover - non-Windows
                import fcntl

                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise VectorMigrationError(
                        ERR_LOCK_BUSY,
                        f"Vector migration lock is held by another process: {lock_path}",
                    ) from exc
            try:
                yield
            finally:
                fh.seek(0)
                if os.name == "nt":
                    import msvcrt

                    try:
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                else:  # pragma: no cover
                    import fcntl

                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
        finally:
            fh.close()


def _managed_live_artifacts(
    metadata_dir: Path,
    *,
    store_name: str = "default",
    store_version: str = "v1",
    cache_version: str = "v1",
    target_vector_space_id: str | None = None,
    checkpoint_sqlite: bool = True,
) -> list[str]:
    """Return metadata-relative POSIX paths of 3.4.1 index artifacts governed by swap/rollback."""
    rels: list[str] = []

    jroot = journal_root_for_metadata(metadata_dir, store_name=store_name, store_version=store_version)
    if jroot.is_dir():
        if checkpoint_sqlite:
            checkpoint_journal_sqlite(jroot)
        for fp in sorted(jroot.rglob("*")):
            if fp.is_file():
                rels.append(fp.relative_to(metadata_dir).as_posix())

    legacy_chunks = metadata_dir / "file_store" / f"file_chunks_{store_name}_{store_version}.jsonl.zst"
    if legacy_chunks.is_file():
        rels.append(legacy_chunks.relative_to(metadata_dir).as_posix())

    manifest_file = manifest_path_for_metadata(metadata_dir)
    if manifest_file.is_file():
        rels.append(manifest_file.relative_to(metadata_dir).as_posix())

    legacy_graph = metadata_dir / "file_graph" / f"{store_name}.jsonl.zst"
    if legacy_graph.is_file():
        rels.append(legacy_graph.relative_to(metadata_dir).as_posix())

    kw_dir = metadata_dir / "keyword_index"
    if kw_dir.is_dir():
        for fp in sorted(kw_dir.glob(f"bm25_{store_name}_*.pkl")):
            if fp.is_file():
                rels.append(fp.relative_to(metadata_dir).as_posix())

    if target_vector_space_id:
        cache_file = embedding_cache_path_for_metadata(
            metadata_dir,
            target_vector_space_id,
            cache_version=cache_version,
        )
        if cache_file.is_file():
            rels.append(cache_file.relative_to(metadata_dir).as_posix())

    return sorted(set(rels))


def _snapshot_metadata_files(
    metadata_dir: Path,
    *,
    store_name: str = "default",
    store_version: str = "v1",
    cache_version: str = "v1",
    target_vector_space_id: str | None = None,
    checkpoint_sqlite: bool = True,
) -> tuple[dict[str, str], str]:
    rels = _managed_live_artifacts(
        metadata_dir,
        store_name=store_name,
        store_version=store_version,
        cache_version=cache_version,
        target_vector_space_id=target_vector_space_id,
        checkpoint_sqlite=checkpoint_sqlite,
    )
    file_hashes = {rel: sha256_file(metadata_dir / rel) for rel in rels}
    return file_hashes, canonical_json_sha256(file_hashes)


def _compute_journal_logical_state(jroot: Path) -> dict[str, Any]:
    """Capture the authoritative logical state of a 3.4.1 ``IndexJournal``.

    Invariant across benign read-only SQLite reopens (which toggle WAL<->DELETE and
    increment the SQLite file change-counter header bytes), while strictly detecting
    ANY real write, delete, reindex, backfill commit, pack modification, pointer
    tampering, row edit, schema mutation, or corruption.
    """
    if not jroot.is_dir():
        return {"present": False}

    extra_files: dict[str, str] = {}
    for fp in sorted(jroot.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(jroot).as_posix()
        if rel not in _STANDARD_JOURNAL_FILES:
            extra_files[rel] = sha256_file(fp)

    current_path = jroot / "CURRENT"
    pack_path = jroot / "objects.pack"
    db_path = jroot / "index.sqlite3"

    current_sha = sha256_file(current_path) if current_path.is_file() else None
    pack_size = int(pack_path.stat().st_size) if pack_path.is_file() else None
    pack_sha = sha256_file(pack_path) if pack_path.is_file() else None

    if not db_path.is_file():
        return {
            "present": True,
            "missing_sqlite": True,
            "corrupted": False,
            "current_pointer_sha256": current_sha,
            "objects_pack_size": pack_size,
            "objects_pack_sha256": pack_sha,
            "extra_files_sha256": extra_files,
        }

    conn: sqlite3.Connection | None = None
    try:
        # Normal connection with read-only SELECTs transparently reads any committed
        # WAL frames without modifying DELETE-mode databases.
        conn = sqlite3.connect(db_path)
        tables = [
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
            ).fetchall()
        ]
        state_row = conn.execute(
            "SELECT generation, slots, keyword_config, pack_end FROM state WHERE singleton = 1",
        ).fetchone()
        if state_row is None:
            return {
                "present": True,
                "missing_sqlite": False,
                "corrupted": True,
                "error": "state singleton row missing",
                "current_pointer_sha256": current_sha,
                "objects_pack_size": pack_size,
                "objects_pack_sha256": pack_sha,
                "extra_files_sha256": extra_files,
            }

        obj_hasher = hashlib.sha256()
        obj_count = 0
        for pack_offset, byte_count, hex_digest in conn.execute(
            "SELECT pack_offset, byte_count, hex(digest) FROM objects ORDER BY pack_offset",
        ):
            obj_count += 1
            obj_hasher.update(f"{int(pack_offset)}|{int(byte_count)}|{str(hex_digest).lower()}\n".encode("utf-8"))

        files_hasher = hashlib.sha256()
        files_count = 0
        for path, chunks_off, graph_off, kw_off in conn.execute(
            "SELECT path, chunks, graph, keyword FROM files ORDER BY path",
        ):
            files_count += 1
            files_hasher.update(
                f"{str(path)}\x1f{int(chunks_off)}|{int(graph_off)}|{int(kw_off)}\n".encode("utf-8"),
            )

        return {
            "present": True,
            "missing_sqlite": False,
            "corrupted": False,
            "current_pointer_sha256": current_sha,
            "objects_pack_size": pack_size,
            "objects_pack_sha256": pack_sha,
            "sqlite_tables": tables,
            "sqlite_state": [int(state_row[0]), int(state_row[1]), str(state_row[2]), int(state_row[3])],
            "sqlite_objects_count": obj_count,
            "sqlite_objects_sha256": obj_hasher.hexdigest(),
            "sqlite_files_count": files_count,
            "sqlite_files_sha256": files_hasher.hexdigest(),
            "extra_files_sha256": extra_files,
        }
    except sqlite3.Error as exc:
        return {
            "present": True,
            "missing_sqlite": False,
            "corrupted": True,
            "error": f"{type(exc).__name__}: {exc}",
            "current_pointer_sha256": current_sha,
            "objects_pack_size": pack_size,
            "objects_pack_sha256": pack_sha,
            "extra_files_sha256": extra_files,
        }
    finally:
        if conn is not None:
            conn.close()


def _snapshot_authoritative_index_state(
    metadata_dir: Path,
    *,
    store_name: str = "default",
    store_version: str = "v1",
) -> tuple[dict[str, Any], str]:
    """Snapshot authoritative live index state excluding derived embedding LRU caches and SQLite headers."""
    jroot = journal_root_for_metadata(metadata_dir, store_name=store_name, store_version=store_version)
    journal_state = _compute_journal_logical_state(jroot)

    manifest_file = manifest_path_for_metadata(metadata_dir)
    manifest_sha = sha256_file(manifest_file) if manifest_file.is_file() else None

    legacy_files: dict[str, str] = {}
    legacy_chunks = metadata_dir / "file_store" / f"file_chunks_{store_name}_{store_version}.jsonl.zst"
    if legacy_chunks.is_file():
        legacy_files[legacy_chunks.relative_to(metadata_dir).as_posix()] = sha256_file(legacy_chunks)

    legacy_graph = metadata_dir / "file_graph" / f"{store_name}.jsonl.zst"
    if legacy_graph.is_file():
        legacy_files[legacy_graph.relative_to(metadata_dir).as_posix()] = sha256_file(legacy_graph)

    kw_dir = metadata_dir / "keyword_index"
    if kw_dir.is_dir():
        for fp in sorted(kw_dir.glob(f"bm25_{store_name}_*.pkl")):
            if fp.is_file():
                legacy_files[fp.relative_to(metadata_dir).as_posix()] = sha256_file(fp)

    state: dict[str, Any] = {
        "schema_version": 1,
        "store_name": store_name,
        "store_version": store_version,
        "journal": journal_state,
        "manifest_sha256": manifest_sha,
        "legacy_files_sha256": legacy_files,
    }
    return state, canonical_json_sha256(state)


def _diff_authoritative_states(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Identify which authoritative index categories mutated after swap."""
    changed: list[str] = []
    if expected.get("manifest_sha256") != actual.get("manifest_sha256"):
        changed.append("manifest_changed")
    if expected.get("legacy_files_sha256") != actual.get("legacy_files_sha256"):
        changed.append("legacy_index_files_changed")

    ej = expected.get("journal") or {}
    aj = actual.get("journal") or {}
    if ej != aj:
        if ej.get("present") != aj.get("present"):
            changed.append("journal_presence_changed")
        if aj.get("corrupted") or aj.get("missing_sqlite"):
            changed.append("journal_corrupted_or_missing")
        if ej.get("sqlite_state") != aj.get("sqlite_state"):
            changed.append("journal_state_or_generation_changed")
        if (
            ej.get("sqlite_files_sha256") != aj.get("sqlite_files_sha256")
            or ej.get("sqlite_files_count") != aj.get("sqlite_files_count")
        ):
            changed.append("journal_files_table_changed")
        if (
            ej.get("sqlite_objects_sha256") != aj.get("sqlite_objects_sha256")
            or ej.get("sqlite_objects_count") != aj.get("sqlite_objects_count")
        ):
            changed.append("journal_objects_table_changed")
        if (
            ej.get("objects_pack_sha256") != aj.get("objects_pack_sha256")
            or ej.get("objects_pack_size") != aj.get("objects_pack_size")
        ):
            changed.append("journal_objects_pack_changed")
        if ej.get("current_pointer_sha256") != aj.get("current_pointer_sha256"):
            changed.append("journal_current_pointer_changed")
        if ej.get("sqlite_tables") != aj.get("sqlite_tables"):
            changed.append("journal_schema_changed")
        if ej.get("extra_files_sha256") != aj.get("extra_files_sha256"):
            changed.append("journal_extra_files_changed")
        if not any(c.startswith("journal_") for c in changed):
            changed.append("journal_changed")

    if not changed and expected != actual:
        changed.append("authoritative_state_changed")
    return changed


def _collect_benign_derived_changes(
    meta: Path,
    bak: dict[str, Any],
    *,
    store_name: str,
    store_version: str,
    cache_version: str,
    target_vs_id: str | None,
) -> list[str]:
    """Audit derived cache or SQLite header-only differences observed when authoritative state is unchanged."""
    benign: list[str] = []
    post_raw: dict[str, str] = dict(bak.get("postSwapFilesSha256") or {})

    jroot = journal_root_for_metadata(meta, store_name=store_name, store_version=store_version)
    db_path = jroot / "index.sqlite3"
    if db_path.is_file():
        db_rel = db_path.relative_to(meta).as_posix()
        cur_db_sha = sha256_file(db_path)
        had_wal = (jroot / "index.sqlite3-wal").exists() or (jroot / "index.sqlite3-shm").exists()
        if post_raw.get(db_rel) != cur_db_sha or had_wal:
            benign.append(f"{db_rel} (sqlite_header_or_wal_only)")

    if target_vs_id:
        cache_path = embedding_cache_path_for_metadata(meta, target_vs_id, cache_version=cache_version)
        cache_rel = cache_path.relative_to(meta).as_posix()
        expected_cache_sha = bak.get("postSwapDerivedCacheSha256")
        if expected_cache_sha is None:
            expected_cache_sha = post_raw.get(cache_rel)
        actual_cache_sha = sha256_file(cache_path) if cache_path.is_file() else None
        if actual_cache_sha != expected_cache_sha:
            benign.append(f"{cache_rel} (derived_embedding_cache)")

    return benign


def inspect_live_vector_index(
    workspace_dir: str | Path,
    *,
    metadata_dir: str = "metadata",
    store_name: str = "default",
    store_version: str = "v1",
    cache_version: str = "v1",
) -> dict[str, Any]:
    """Inspect current live 3.4.1 index state without mutating it."""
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
    target_vs = None
    if isinstance(manifest, dict) and isinstance(manifest.get("model_identity"), dict):
        target_vs = manifest["model_identity"].get("vector_space_id")

    file_hashes, index_digest = _snapshot_metadata_files(
        meta,
        store_name=store_name,
        store_version=store_version,
        cache_version=cache_version,
        target_vector_space_id=target_vs,
        checkpoint_sqlite=False,
    )
    _auth_state, auth_digest = _snapshot_authoritative_index_state(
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
        "live_index_digest": index_digest,
        "live_authoritative_digest": auth_digest,
        "managed_files": file_hashes,
        "embedding_store_caches": emb_caches,
    }


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid4().hex}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _restore_files_from_backup(
    meta: Path,
    before_dir: Path,
    before_hashes: dict[str, str],
    installed_rels: Sequence[str],
    *,
    store_name: str,
    store_version: str,
    cache_version: str = "v1",
    target_vector_space_id: str | None = None,
) -> dict[str, int]:
    """Restore exact pre-swap files and remove any newly installed files that did not exist before."""
    before_set = set(before_hashes.keys())
    removed_count = 0
    restored_count = 0

    # 1. Remove files that were added by the swap and did not exist in backup.
    jroot = journal_root_for_metadata(meta, store_name=store_name, store_version=store_version)
    if jroot.is_dir():
        checkpoint_journal_sqlite(jroot)

    to_remove = set(installed_rels) - before_set
    # Also sweep any current journal files not in before_set (e.g. sqlite WAL/SHM).
    if jroot.is_dir():
        for fp in list(jroot.rglob("*")):
            if fp.is_file():
                rel = fp.relative_to(meta).as_posix()
                if rel not in before_set:
                    to_remove.add(rel)

    # Also remove post-swap target-vector-space derived .npz cache if it did not exist pre-swap
    # (never touches legacy 4B .npz caches belonging to other vector_space_ids).
    if target_vector_space_id:
        cache_path = embedding_cache_path_for_metadata(meta, target_vector_space_id, cache_version=cache_version)
        if cache_path.is_file():
            cache_rel = cache_path.relative_to(meta).as_posix()
            if cache_rel not in before_set:
                to_remove.add(cache_rel)

    for rel in sorted(to_remove):
        target = meta / rel
        if target.is_file():
            target.unlink()
            removed_count += 1

    # If the pre-swap state had NO journal dir, remove the empty journal dir.
    had_journal_before = any(
        rel.startswith(f"file_store/file_chunks_{store_name}_{store_version}.jsonl.shards/") for rel in before_set
    )
    if not had_journal_before and jroot.is_dir():
        shutil.rmtree(jroot, ignore_errors=True)

    # 2. Restore every file from before_dir atomically.
    for rel in sorted(before_set):
        src = before_dir / rel
        dst = meta / rel
        _copy_file_atomic(src, dst)
        restored_count += 1

    # 3. Verify every restored file matches backed-up SHA-256.
    for rel, expected_sha in sorted(before_hashes.items()):
        actual = sha256_file(meta / rel)
        if actual != expected_sha:
            raise VectorMigrationError(
                ERR_BACKUP_CORRUPTED,
                f"Restored file checksum mismatch for {rel}: expected={expected_sha}, actual={actual}",
            )

    return {"restored_files": restored_count, "removed_new_files": removed_count}


def atomic_swap_vector_index(
    workspace_dir: str | Path,
    shadow_metadata_dir: str | Path,
    expected_identity: Any,
    *,
    metadata_dir: str = "metadata",
    store_name: str = "default",
    store_version: str = "v1",
    cache_version: str = "v1",
    watch_dirs: Sequence[str] = DEFAULT_WATCH_DIRS,
    watch_suffixes: Sequence[str] = DEFAULT_WATCH_SUFFIXES,
    verify_live_sources_match_shadow: bool = True,
    expected_live_index_digest: str | None = None,
    _fail_stage: str | None = None,
) -> dict[str, Any]:
    """Atomically swap a verified 0.6B shadow index into a live 3.4.1 workspace.

    Creates a checksummed backup of the previous live index (whether legacy 4B or
    prior 0.6B) before modifying live files, and automatically rolls back on any
    error during the swap.
    """
    expected = coerce_verified_identity(expected_identity)
    ws = Path(workspace_dir).resolve()
    meta = (ws / metadata_dir).resolve()
    shadow_meta = Path(shadow_metadata_dir).resolve()
    if shadow_meta == meta:
        raise VectorMigrationError(
            ERR_SWAP_FAILED_ROLLED_BACK,
            "shadow_metadata_dir must not equal live metadata_dir",
        )

    lock_path = meta / "direct_memory" / "locks" / "vector_migration.lock"
    backups_root = meta / "direct_memory" / "vector_backups"
    state_root = meta / "direct_memory" / "vector_migrations"

    with _exclusive_migration_lock(lock_path):
        # 1. Strictly verify shadow index before touching live state.
        shadow_report, shadow_snap = verify_vector_index(
            shadow_meta,
            expected,
            store_name=store_name,
            store_version=store_version,
        )
        assert shadow_snap.manifest is not None

        # 2. Verify live markdown sources have not changed since shadow build.
        if verify_live_sources_match_shadow:
            _files, _live_src_manifest, live_src_digest = collect_workspace_markdown_manifest(
                ws,
                watch_dirs=watch_dirs,
                watch_suffixes=watch_suffixes,
            )
            shadow_src_digest = str(shadow_snap.manifest.get("source_manifest_digest") or "")
            if shadow_src_digest and live_src_digest != shadow_src_digest:
                raise VectorMigrationError(
                    ERR_CONCURRENT_SOURCE_CHANGE,
                    (
                        "Live workspace markdown summaries changed since shadow vector build; "
                        "aborting swap to prevent serving stale vectors."
                    ),
                    details={
                        "shadow_source_manifest_digest": shadow_src_digest,
                        "live_source_manifest_digest": live_src_digest,
                    },
                )

        # 3. Capture exact pre-swap live index state & check optimistic digest if supplied.
        target_vs_id = expected.vector_space_id
        before_hashes, before_digest = _snapshot_metadata_files(
            meta,
            store_name=store_name,
            store_version=store_version,
            cache_version=cache_version,
            target_vector_space_id=target_vs_id,
        )
        if expected_live_index_digest is not None and before_digest != expected_live_index_digest:
            raise VectorMigrationError(
                ERR_CONCURRENT_INDEX_CHANGE,
                "Live vector index changed concurrently before swap; aborting.",
                details={"expected": expected_live_index_digest, "actual": before_digest},
            )

        # 4. Enumerate shadow files to install.
        shadow_files, shadow_files_digest = _snapshot_metadata_files(
            shadow_meta,
            store_name=store_name,
            store_version=store_version,
            cache_version=cache_version,
            target_vector_space_id=target_vs_id,
        )

        # 5. Create full checksummed backup of pre-swap live state.
        backup_id = f"vecbak-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
        backup_dir = backups_root / backup_id
        before_dir = backup_dir / "before"
        before_dir.mkdir(parents=True, exist_ok=True)
        for rel in sorted(before_hashes.keys()):
            _copy_file_atomic(meta / rel, before_dir / rel)

        prev_manifest_data: dict[str, Any] | None = None
        prev_manifest_file = manifest_path_for_metadata(meta)
        if prev_manifest_file.is_file():
            try:
                prev_manifest_data = json.loads(prev_manifest_file.read_text(encoding="utf-8"))
            except Exception:
                prev_manifest_data = None

        backup_manifest: dict[str, Any] = {
            "schema_version": 2,
            "backup_id": backup_id,
            "created_at_utc": _utc_now_iso(),
            "status": "prepared",
            "workspace_dir": str(ws),
            "metadata_dir": str(meta),
            "store_name": store_name,
            "store_version": store_version,
            "cache_version": cache_version,
            "target_vector_space_id": target_vs_id,
            "target_model_fingerprint": expected.model_fingerprint,
            "had_previous_manifest": prev_manifest_data is not None,
            "previous_manifest": prev_manifest_data,
            "before_files_sha256": before_hashes,
            "before_index_digest": before_digest,
            "installed_files_sha256": shadow_files,
            "installed_index_digest": shadow_files_digest,
            "postSwapIndexDigest": None,
            "postSwapAuthoritativeDigest": None,
            "postSwapAuthoritativeState": None,
            "postSwapDerivedCacheSha256": None,
        }
        backup_manifest_path = backup_dir / "manifest.json"
        _atomic_write_json(backup_manifest_path, backup_manifest)

        # 6. Staged swap with guaranteed automatic rollback on any error.
        staging_dir = meta / "direct_memory" / "vector_migrations" / f".stage-{backup_id}"
        try:
            if _fail_stage == "before_swap":
                raise RuntimeError("injected before_swap failure")

            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            staging_dir.mkdir(parents=True, exist_ok=True)
            for rel in sorted(shadow_files.keys()):
                _copy_file_atomic(shadow_meta / rel, staging_dir / rel)

            # Remove obsolete legacy non-journal files & old journal files not in new set.
            live_jroot = journal_root_for_metadata(meta, store_name=store_name, store_version=store_version)
            if live_jroot.is_dir():
                checkpoint_journal_sqlite(live_jroot)

            obsolete_rels = set(before_hashes.keys()) - set(shadow_files.keys())
            for rel in sorted(obsolete_rels):
                p = meta / rel
                if p.is_file():
                    p.unlink()

            if _fail_stage == "mid_swap":
                raise RuntimeError("injected mid_swap failure")

            # Replace live paths atomically from sibling same-filesystem staging dir.
            for rel in sorted(shadow_files.keys()):
                src = staging_dir / rel
                dst = meta / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)

            if _fail_stage == "after_swap_before_verify":
                raise RuntimeError("injected after_swap_before_verify failure")

            # Verify newly swapped live index immediately.
            live_report, _live_snap = verify_vector_index(
                meta,
                expected,
                store_name=store_name,
                store_version=store_version,
            )

            post_hashes, post_digest = _snapshot_metadata_files(
                meta,
                store_name=store_name,
                store_version=store_version,
                cache_version=cache_version,
                target_vector_space_id=target_vs_id,
            )
            post_auth_state, post_auth_digest = _snapshot_authoritative_index_state(
                meta,
                store_name=store_name,
                store_version=store_version,
            )
            cache_path = embedding_cache_path_for_metadata(meta, target_vs_id, cache_version=cache_version)
            post_derived_cache_sha = sha256_file(cache_path) if cache_path.is_file() else None

            backup_manifest["status"] = "swapped"
            backup_manifest["swapped_at_utc"] = _utc_now_iso()
            backup_manifest["postSwapFilesSha256"] = post_hashes
            backup_manifest["postSwapIndexDigest"] = post_digest
            backup_manifest["postSwapAuthoritativeState"] = post_auth_state
            backup_manifest["postSwapAuthoritativeDigest"] = post_auth_digest
            backup_manifest["postSwapDerivedCacheSha256"] = post_derived_cache_sha
            _atomic_write_json(backup_manifest_path, backup_manifest)

            active_state = {
                "schema_version": 2,
                "active_backup_id": backup_id,
                "swapped_at_utc": backup_manifest["swapped_at_utc"],
                "model_id": expected.model_id,
                "shared_model_id": expected.shared_model_id,
                "model_fingerprint": expected.model_fingerprint,
                "vector_space_id": target_vs_id,
                "dimensions": expected.dimensions,
                "chunks_embedding_digest": live_report.chunks_embedding_digest,
                "postSwapIndexDigest": post_digest,
                "postSwapAuthoritativeDigest": post_auth_digest,
                "rollback_available": True,
            }
            _atomic_write_json(state_root / "active_state.json", active_state)

            return {
                "ok": True,
                "action": "swap",
                "backupId": backup_id,
                "workspaceDir": str(ws),
                "metadataDir": str(meta),
                "modelId": expected.model_id,
                "sharedModelId": expected.shared_model_id,
                "modelFingerprint": expected.model_fingerprint,
                "vectorSpaceId": target_vs_id,
                "dimensions": expected.dimensions,
                "fileCount": live_report.file_count,
                "chunkCount": live_report.chunk_count,
                "embeddedChunkCount": live_report.embedded_chunk_count,
                "journalGeneration": live_report.journal_generation,
                "chunksEmbeddingDigest": live_report.chunks_embedding_digest,
                "beforeIndexDigest": before_digest,
                "postSwapIndexDigest": post_digest,
                "postSwapAuthoritativeDigest": post_auth_digest,
                "rollbackAvailable": True,
            }
        except Exception as exc:
            # Automatically restore exact pre-swap state!
            _restore_files_from_backup(
                meta,
                before_dir,
                before_hashes,
                sorted(shadow_files.keys()),
                store_name=store_name,
                store_version=store_version,
                cache_version=cache_version,
                target_vector_space_id=target_vs_id,
            )
            backup_manifest["status"] = "swap_failed_auto_rolled_back"
            backup_manifest["error"] = f"{type(exc).__name__}: {exc}"
            _atomic_write_json(backup_manifest_path, backup_manifest)
            raise VectorMigrationError(
                ERR_SWAP_FAILED_ROLLED_BACK,
                f"Vector index swap failed and live index was automatically rolled back: {exc}",
                details={"backupId": backup_id, "cause": str(exc)},
            ) from exc
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)


def rollback_vector_index(
    workspace_dir: str | Path,
    *,
    backup_id: str | None = None,
    metadata_dir: str = "metadata",
    force: bool = False,
) -> dict[str, Any]:
    """Atomically roll back a swapped 3.4.1 vector index to its checksummed pre-swap backup.

    Distinguishes benign post-swap reopen/query derived cache updates (``embedding_store/*.npz``
    query cache and SQLite WAL<->DELETE header bytes with identical logical journal tables/pack)
    from real post-swap writes/mutations (which ALWAYS fail closed with
    ``ROLLBACK_CONFLICT_POST_SWAP_MUTATION`` unless ``force=True``).
    """
    ws = Path(workspace_dir).resolve()
    meta = (ws / metadata_dir).resolve()
    lock_path = meta / "direct_memory" / "locks" / "vector_migration.lock"
    backups_root = meta / "direct_memory" / "vector_backups"
    state_root = meta / "direct_memory" / "vector_migrations"

    with _exclusive_migration_lock(lock_path):
        resolved_backup_id = str(backup_id or "").strip()
        if not resolved_backup_id:
            active_file = state_root / "active_state.json"
            if active_file.is_file():
                active = json.loads(active_file.read_text(encoding="utf-8"))
                resolved_backup_id = str(active.get("active_backup_id") or "").strip()
        if not resolved_backup_id:
            raise VectorMigrationError(
                ERR_BACKUP_NOT_FOUND,
                "backup_id is required when no active vector migration state exists",
            )

        backup_dir = backups_root / resolved_backup_id
        manifest_file = backup_dir / "manifest.json"
        before_dir = backup_dir / "before"
        if not manifest_file.is_file() or not before_dir.is_dir():
            raise VectorMigrationError(
                ERR_BACKUP_NOT_FOUND,
                f"Vector backup not found: {resolved_backup_id}",
                details={"backupId": resolved_backup_id},
            )

        bak = json.loads(manifest_file.read_text(encoding="utf-8"))
        store_name = str(bak.get("store_name") or "default")
        store_version = str(bak.get("store_version") or "v1")
        cache_version = str(bak.get("cache_version") or "v1")
        target_vs_id = bak.get("target_vector_space_id")
        before_hashes: dict[str, str] = dict(bak.get("before_files_sha256") or {})
        installed_hashes: dict[str, str] = dict(bak.get("installed_files_sha256") or {})

        # Verify backup integrity before modifying live workspace.
        for rel, expected_sha in sorted(before_hashes.items()):
            src = before_dir / rel
            if not src.is_file():
                raise VectorMigrationError(
                    ERR_BACKUP_CORRUPTED,
                    f"Backup {resolved_backup_id} is missing backed-up file: {rel}",
                )
            actual = sha256_file(src)
            if actual != expected_sha:
                raise VectorMigrationError(
                    ERR_BACKUP_CORRUPTED,
                    f"Backup {resolved_backup_id} checksum mismatch for {rel}",
                    details={"file": rel, "expected": expected_sha, "actual": actual},
                )

        benign_derived_changes: list[str] = []
        expected_auth_post = bak.get("postSwapAuthoritativeDigest")
        expected_raw_post = bak.get("postSwapIndexDigest")

        # Refuse rollback if authoritative live index mutated after swap unless force=True.
        if not force:
            if expected_auth_post:
                cur_auth_state, cur_auth_digest = _snapshot_authoritative_index_state(
                    meta,
                    store_name=store_name,
                    store_version=store_version,
                )
                if cur_auth_digest != expected_auth_post:
                    changed_categories = _diff_authoritative_states(
                        bak.get("postSwapAuthoritativeState") or {},
                        cur_auth_state,
                    )
                    raise VectorMigrationError(
                        ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION,
                        (
                            "Live vector index received authoritative mutations after swap "
                            f"({', '.join(changed_categories)}); refusing rollback to avoid discarding "
                            "newer index data (pass force=True only after explicit operator confirmation)."
                        ),
                        details={
                            "expectedPostSwapAuthoritativeDigest": expected_auth_post,
                            "currentAuthoritativeDigest": cur_auth_digest,
                            "changedCategories": changed_categories,
                        },
                    )
                benign_derived_changes = _collect_benign_derived_changes(
                    meta,
                    bak,
                    store_name=store_name,
                    store_version=store_version,
                    cache_version=cache_version,
                    target_vs_id=target_vs_id,
                )
            elif expected_raw_post:
                # Backward compatibility for v1 backup manifests lacking authoritative digest (fail-closed).
                _cur_hashes, cur_digest = _snapshot_metadata_files(
                    meta,
                    store_name=store_name,
                    store_version=store_version,
                    cache_version=cache_version,
                    target_vector_space_id=target_vs_id,
                )
                if cur_digest != expected_raw_post:
                    raise VectorMigrationError(
                        ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION,
                        (
                            "Live vector index changed after swap; refusing rollback to avoid discarding newer index data "
                            "(pass force=True only after explicit operator confirmation)."
                        ),
                        details={"expectedPostSwapDigest": expected_raw_post, "currentDigest": cur_digest},
                    )

        counts = _restore_files_from_backup(
            meta,
            before_dir,
            before_hashes,
            sorted(installed_hashes.keys()),
            store_name=store_name,
            store_version=store_version,
            cache_version=cache_version,
            target_vector_space_id=target_vs_id,
        )

        rolled_at = _utc_now_iso()
        bak["status"] = "rolled_back"
        bak["rolled_back_at_utc"] = rolled_at
        bak["rollback_forced"] = bool(force)
        bak["rollback_benign_derived_changes"] = list(benign_derived_changes)
        _atomic_write_json(manifest_file, bak)

        _atomic_write_json(
            state_root / "active_state.json",
            {
                "schema_version": 2,
                "active_backup_id": None,
                "last_rolled_back_backup_id": resolved_backup_id,
                "rolled_back_at_utc": rolled_at,
                "rollback_available": False,
            },
        )

        return {
            "ok": True,
            "action": "rollback",
            "backupId": resolved_backup_id,
            "status": "rolled_back",
            "forced": bool(force),
            "benignDerivedChanges": benign_derived_changes,
            "restoredFiles": counts["restored_files"],
            "removedNewFiles": counts["removed_new_files"],
            "restoredIndexDigest": bak.get("before_index_digest"),
            "rolledBackAt": rolled_at,
        }
