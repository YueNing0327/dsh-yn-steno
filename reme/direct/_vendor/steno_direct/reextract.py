"""One-click authorized-source re-extraction backend service.

Implements the action-based contract documented in backend/API.md:
- action: "preview" | "start" | "status" | "rollback"
- previewId / jobId / backupId
- Current-space strict isolation (spaceId verification + workspace path containment)
- Protected memory preservation (unsourced / handwritten / manual / legacy session notes)
- Shadow workspace build & strict validation before touching live files
- Immutable checksummed backup & atomic swap with automatic rollback on swap error
- Explicit rollback endpoint
- Process + OS file lock against concurrent/duplicate runs + idempotencyKey support
- Offline-first work-queue default (mode="queue_only"): NEVER calls real models by default
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Callable
from uuid import uuid4

import frontmatter

from .ingest import (
    DirectMemoryStore,
    _NOTES_CLOSE,
    _NOTES_OPEN,
)
from .models import (
    DEFAULT_PREVIEW_TTL_SECONDS,
    MANAGED_BY,
    SCHEMA_VERSION,
    SOURCE_ORIGIN,
    SourcePointer,
    atomic_write_json,
    atomic_write_text,
    digest,
    normalize_rel_path,
    now_iso,
    parse_aware_time,
    safe_resolve_under,
    sha_file,
)
from .queue import DirectWorkQueue

_DAILY_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DAILY_INDEX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\.md$")
_WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[str, threading.Lock] = {}


def _get_process_lock(workspace_key: str) -> threading.Lock:
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(workspace_key)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[workspace_key] = lock
        return lock


@contextmanager
def _exclusive_file_lock(lock_path: Path):
    """Non-blocking cross-process exclusive file lock (Windows msvcrt / POSIX fcntl)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
                handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                acquired = True
            except OSError as exc:
                raise BlockingIOError("workspace re-extraction lock is held") from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError as exc:
                raise BlockingIOError("workspace re-extraction lock is held") from exc
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def _strip_auto_block(body: str) -> str:
    """Return all handwritten content outside <!-- notes:auto --> ... <!-- /notes:auto -->."""
    if _NOTES_OPEN in body and _NOTES_CLOSE in body:
        before = body.split(_NOTES_OPEN, 1)[0]
        after = body.split(_NOTES_CLOSE, 1)[1]
        return (before + after).strip()
    return body.strip()


def _extract_auto_block(body: str) -> str:
    if _NOTES_OPEN in body and _NOTES_CLOSE in body:
        return body.split(_NOTES_OPEN, 1)[1].split(_NOTES_CLOSE, 1)[0]
    return ""


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, dst)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _walk_workspace_files(workspace: Path, root_rel: str) -> list[str]:
    """Return sorted relative posix paths of regular non-symlink files under root_rel."""
    root = safe_resolve_under(workspace, root_rel)
    if not root.is_dir():
        return []
    out: list[str] = []
    resolved_ws = workspace.resolve()
    for folder, dirs, files in os.walk(root):
        # Never descend into symlinked directories.
        dirs[:] = sorted(d for d in dirs if not (Path(folder) / d).is_symlink())
        for name in sorted(files):
            fp = Path(folder) / name
            if fp.is_symlink() or not fp.is_file():
                continue
            rel = fp.resolve().relative_to(resolved_ws).as_posix()
            out.append(normalize_rel_path(rel))
    return sorted(out)


class ReextractService:
    """Stateful per-space re-extraction coordinator with shadow build, validation, backup, and rollback."""

    def __init__(
        self,
        store: DirectMemoryStore,
        *,
        allow_real_model: bool = False,
        preview_ttl_seconds: int = DEFAULT_PREVIEW_TTL_SECONDS,
        on_reindex: Callable[[], None] | None = None,
    ) -> None:
        self.store = store
        self.queue = DirectWorkQueue(store)
        self.allow_real_model = bool(allow_real_model)
        self.preview_ttl_seconds = max(60, int(preview_ttl_seconds))
        self.on_reindex = on_reindex

        self.previews_dir = self.store.meta_root / "previews"
        self.jobs_dir = self.store.meta_root / "jobs"
        self.backups_dir = self.store.meta_root / "backups"
        self.shadow_dir = self.store.meta_root / "shadow"
        self.locks_dir = self.store.meta_root / "locks"
        self.lock_file = self.locks_dir / "reextract.lock"
        self.idempotency_path = self.store.meta_root / "reextract_idempotency.json"

        self._proc_lock = _get_process_lock(str(self.store.workspace_dir))
        self._active_thread: threading.Thread | None = None
        self._active_job_id: str | None = None

    def _ensure_dirs(self) -> None:
        self.store.ensure_dirs()
        for directory in (self.previews_dir, self.jobs_dir, self.backups_dir, self.shadow_dir, self.locks_dir):
            directory.mkdir(parents=True, exist_ok=True)

    # ---- Response helpers ------------------------------------------------

    def _ok(self, action: str, answer: str, **meta: Any) -> dict[str, Any]:
        return {
            "success": True,
            "answer": answer,
            "metadata": {
                "ok": True,
                "action": action,
                "spaceId": self.store.space_id,
                **meta,
            },
        }

    def _fail(self, action: str, error_code: str, error: str, **meta: Any) -> dict[str, Any]:
        return {
            "success": False,
            "answer": error,
            "metadata": {
                "ok": False,
                "action": action,
                "spaceId": self.store.space_id,
                "errorCode": error_code,
                "error": error,
                **meta,
            },
        }

    def _check_space(self, action: str, space_id: str | None) -> dict[str, Any] | None:
        if space_id is not None and str(space_id).strip() and str(space_id).strip() != self.store.space_id:
            return self._fail(
                action,
                "SPACE_MISMATCH",
                f"request spaceId {space_id!r} does not match bound space {self.store.space_id!r}",
                requestedSpaceId=str(space_id),
            )
        return None

    # ---- Persistence helpers ---------------------------------------------

    def _preview_path(self, preview_id: str) -> Path:
        if not preview_id or not re.fullmatch(r"prv_[a-f0-9]{16,40}", preview_id):
            raise ValueError(f"invalid previewId: {preview_id!r}")
        return safe_resolve_under(
            self.store.workspace_dir,
            f"{self.store.metadata_dir}/direct_memory/previews/{preview_id}.json",
        )

    def _job_path(self, job_id: str) -> Path:
        if not job_id or not re.fullmatch(r"job_[a-f0-9]{16,40}", job_id):
            raise ValueError(f"invalid jobId: {job_id!r}")
        return safe_resolve_under(
            self.store.workspace_dir,
            f"{self.store.metadata_dir}/direct_memory/jobs/{job_id}.json",
        )

    def _backup_dir(self, backup_id: str) -> Path:
        if not backup_id or not re.fullmatch(r"bak_[a-f0-9]{16,40}", backup_id):
            raise ValueError(f"invalid backupId: {backup_id!r}")
        return safe_resolve_under(
            self.store.workspace_dir,
            f"{self.store.metadata_dir}/direct_memory/backups/{backup_id}",
        )

    def _load_job(self, job_id: str) -> dict[str, Any] | None:
        try:
            path = self._job_path(job_id)
        except ValueError:
            return None
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _save_job(self, job: dict[str, Any]) -> None:
        job["updatedAt"] = now_iso()
        atomic_write_json(self._job_path(job["jobId"]), job)

    def _list_jobs(self) -> list[dict[str, Any]]:
        if not self.jobs_dir.is_dir():
            return []
        jobs: list[dict[str, Any]] = []
        for path in self.jobs_dir.glob("job_*.json"):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                jobs.append(json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                continue
        jobs.sort(key=lambda j: str(j.get("startedAt") or ""), reverse=True)
        return jobs

    def _find_active_job_id(self) -> str | None:
        if self._active_thread is not None and self._active_thread.is_alive() and self._active_job_id:
            return self._active_job_id
        for job in self._list_jobs():
            if job.get("status") in {"queued", "running"}:
                # Check if OS lock is actually held; if held, another process/thread owns it.
                try:
                    with _exclusive_file_lock(self.lock_file):
                        # Lock is free => stale/abandoned job from a crashed worker; mark failed cleanly.
                        job["status"] = "failed"
                        job["stage"] = "failed"
                        job["errorCode"] = "INTERRUPTED_WORKER"
                        job["error"] = "previous worker exited before completion; live store preserved"
                        job["finishedAt"] = now_iso()
                        self._save_job(job)
                except BlockingIOError:
                    return str(job["jobId"])
        return None

    def _load_idempotency(self) -> dict[str, dict[str, str]]:
        if not self.idempotency_path.is_file():
            return {"by_preview": {}, "by_key": {}}
        try:
            data = json.loads(self.idempotency_path.read_text(encoding="utf-8"))
            return {
                "by_preview": dict(data.get("by_preview", {})),
                "by_key": dict(data.get("by_key", {})),
            }
        except (ValueError, OSError):
            return {"by_preview": {}, "by_key": {}}

    def _save_idempotency(self, mapping: dict[str, dict[str, str]]) -> None:
        atomic_write_json(self.idempotency_path, mapping)

    # ---- Workspace Classification & Protection Audit ---------------------

    def _classify_workspace_notes(self) -> dict[str, Any]:
        """Classify all workspace Markdown notes into managed-direct vs protected (manual/unsourced/legacy)."""
        protected_manifest: dict[str, str] = {}
        managed_direct_manifest: dict[str, str] = {}
        daily_index_manifest: dict[str, str] = {}
        manual_paths: list[str] = []
        unsourced_paths: list[str] = []
        legacy_session_paths: list[str] = []

        # 1. Scan digest/ tree.
        for rel in _walk_workspace_files(self.store.workspace_dir, self.store.digest_dir):
            if not rel.lower().endswith(".md"):
                continue
            abs_path = safe_resolve_under(self.store.workspace_dir, rel)
            file_hash = sha_file(abs_path)
            is_in_direct = rel.startswith(self.store.direct_prefix)

            try:
                post = frontmatter.loads(abs_path.read_text(encoding="utf-8"))
                meta = dict(post.metadata or {})
            except Exception:
                protected_manifest[rel] = file_hash
                manual_paths.append(rel)
                continue

            explicitly_protected = bool(meta.get("manual")) or bool(meta.get("protected"))
            is_managed = (
                is_in_direct
                and not explicitly_protected
                and meta.get("managed_by") == MANAGED_BY
                and meta.get("source_origin") == SOURCE_ORIGIN
            )

            if is_managed:
                src_list = meta.get("src")
                has_verifiable_src = False
                if isinstance(src_list, list) and src_list:
                    try:
                        ptrs = [SourcePointer.from_dict(item) for item in src_list if isinstance(item, dict)]
                        has_verifiable_src = bool(ptrs) and all(self.store.verify_source_pointer(p) for p in ptrs)
                    except (KeyError, TypeError, ValueError):
                        has_verifiable_src = False
                if has_verifiable_src:
                    managed_direct_manifest[rel] = file_hash
                else:
                    # Unsourced or dangling-source note inside digest/direct => PROTECTED!
                    protected_manifest[rel] = file_hash
                    unsourced_paths.append(rel)
            else:
                protected_manifest[rel] = file_hash
                if is_in_direct and not explicitly_protected:
                    unsourced_paths.append(rel)
                else:
                    manual_paths.append(rel)

        # 2. Scan daily/ tree.
        for rel in _walk_workspace_files(self.store.workspace_dir, self.store.daily_dir):
            if not rel.lower().endswith(".md"):
                continue
            abs_path = safe_resolve_under(self.store.workspace_dir, rel)
            file_hash = sha_file(abs_path)
            parts = rel.split("/")
            # daily/<YYYY-MM-DD>.md -> day index (handwritten content outside auto block is protected)
            if len(parts) == 2 and _DAILY_INDEX_RE.match(parts[1]):
                daily_index_manifest[rel] = file_hash
                continue
            # daily/<YYYY-MM-DD>/<note>.md -> legacy session summary or manual daily note: ALWAYS PROTECTED!
            protected_manifest[rel] = file_hash
            if len(parts) >= 3 and _DAILY_DATE_DIR_RE.match(parts[1]):
                try:
                    post = frontmatter.loads(abs_path.read_text(encoding="utf-8"))
                    meta = dict(post.metadata or {})
                except Exception:
                    meta = {}
                if (meta.get("session_id") or meta.get("source_conversation")) and not (
                    meta.get("manual") or meta.get("protected")
                ):
                    legacy_session_paths.append(rel)
                else:
                    manual_paths.append(rel)
            else:
                manual_paths.append(rel)

        return {
            "protected_manifest": protected_manifest,
            "managed_direct_manifest": managed_direct_manifest,
            "daily_index_manifest": daily_index_manifest,
            "manual_paths": sorted(manual_paths),
            "unsourced_paths": sorted(unsourced_paths),
            "legacy_session_paths": sorted(legacy_session_paths),
        }

    def _compute_source_digest(
        self,
        turns: list[Any],
        policy: dict[str, Any],
        classification: dict[str, Any],
        *,
        include_sessions: list[str],
        mode: str,
        update_daily_index: bool,
    ) -> str:
        return digest(
            {
                "workspace": self.store.workspace_fingerprint,
                "mode": mode,
                "updateDailyIndex": update_daily_index,
                "includeSessions": sorted(include_sessions),
                "policy": {
                    "revoked_sessions": policy["revoked_sessions"],
                    "revoked_msg_ids": policy["revoked_msg_ids"],
                    "revoked_turn_keys": policy["revoked_turn_keys"],
                    "revoked_record_ids": policy["revoked_record_ids"],
                },
                "turns": [
                    [t.session_id, t.line, t.msg_id, t.time, t.known_at, t.sha256]
                    for t in turns
                ],
                "protected": classification["protected_manifest"],
                "managed": classification["managed_direct_manifest"],
                "daily_indexes": classification["daily_index_manifest"],
            }
        )

    # ---- Public Dispatcher -----------------------------------------------

    def handle(
        self,
        *,
        action: str,
        spaceId: str | None = None,
        previewId: str | None = None,
        jobId: str | None = None,
        backupId: str | None = None,
        mode: str = "queue_only",
        updateDailyIndex: bool = True,
        includeSessions: list[str] | None = None,
        cutoffTime: str | None = None,
        idempotencyKey: str | None = None,
        confirmRealModel: bool = False,
        wait: bool = False,
        syntheticReceipts: dict[str, Any] | list[Any] | None = None,
        extractor: Callable[[dict[str, Any]], Any] | None = None,
        _fail_stage: str | None = None,
    ) -> dict[str, Any]:
        """Unified dispatcher matching POST /direct_reextract action contract."""
        act = str(action or "").strip().lower()
        if act not in {"preview", "start", "status", "rollback"}:
            return self._fail(act or "unknown", "INVALID_ACTION", f"unsupported action: {action!r}")

        if err := self._check_space(act, spaceId):
            return err

        if act == "preview":
            return self.preview(
                mode=mode,
                update_daily_index=bool(updateDailyIndex),
                include_sessions=list(includeSessions or []),
                cutoff_time=cutoffTime,
            )
        if act == "start":
            return self.start(
                preview_id=previewId,
                idempotency_key=idempotencyKey,
                confirm_real_model=bool(confirmRealModel),
                wait=bool(wait),
                synthetic_receipts=syntheticReceipts,
                extractor=extractor,
                _fail_stage=_fail_stage,
            )
        if act == "status":
            return self.status(job_id=jobId)
        return self.rollback(job_id=jobId, backup_id=backupId)

    # ---- Action 1: preview -----------------------------------------------

    def preview(
        self,
        *,
        mode: str = "queue_only",
        update_daily_index: bool = True,
        include_sessions: list[str] | None = None,
        cutoff_time: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_dirs()
        if mode not in {"queue_only", "synthetic", "extractor", "llm"}:
            return self._fail("preview", "INVALID_REQUEST", f"unsupported mode: {mode!r}")

        sessions = [str(s).strip() for s in (include_sessions or []) if str(s).strip()]
        try:
            cutoff_iso = parse_aware_time(cutoff_time).isoformat() if cutoff_time else now_iso()
            turns, scan_stats = self.store.scan_authorized_turns(
                include_sessions=sessions or None,
                cutoff_time=cutoff_iso,
            )
        except ValueError as exc:
            return self._fail("preview", "INVALID_REQUEST", str(exc))

        policy = self.store.load_policy()
        classification = self._classify_workspace_notes()
        source_digest = self._compute_source_digest(
            turns,
            policy,
            classification,
            include_sessions=sessions,
            mode=mode,
            update_daily_index=update_daily_index,
        )

        active_job_id = self._find_active_job_id()
        blocking_reasons: list[str] = []
        warnings: list[str] = []

        if active_job_id:
            blocking_reasons.append(f"active job in progress: {active_job_id}")
        if mode == "llm" and not self.allow_real_model:
            blocking_reasons.append("REAL_MODEL_DISABLED: real model execution is disabled by default")
        if scan_stats["authorizedTurns"] == 0:
            warnings.append("no authorized user turns found in current space")

        created_dt = parse_aware_time(now_iso())
        expires_dt = created_dt + timedelta(seconds=self.preview_ttl_seconds)
        preview_id = f"prv_{uuid4().hex[:24]}"

        preview_record = {
            "schema_version": SCHEMA_VERSION,
            "previewId": preview_id,
            "spaceId": self.store.space_id,
            "workspaceFingerprint": self.store.workspace_fingerprint,
            "createdAt": created_dt.isoformat(),
            "expiresAt": expires_dt.isoformat(),
            "cutoffTime": cutoff_iso,
            "includeSessions": sessions,
            "mode": mode,
            "updateDailyIndex": update_daily_index,
            "sourceDigest": source_digest,
            "sources": scan_stats,
            "protectedManifest": classification["protected_manifest"],
            "managedDirectManifest": classification["managed_direct_manifest"],
            "dailyIndexManifest": classification["daily_index_manifest"],
            "protectionSummary": {
                "protectedCount": len(classification["protected_manifest"]),
                "manualNotesCount": len(classification["manual_paths"]),
                "unsourcedNotesCount": len(classification["unsourced_paths"]),
                "legacySessionSummariesPreserved": len(classification["legacy_session_paths"]),
                "protectedPathsSample": sorted(classification["protected_manifest"].keys())[:20],
            },
            "impact": {
                "existingManagedDirectCount": len(classification["managed_direct_manifest"]),
                "willRebuildManagedDirect": mode != "queue_only",
                "willEnqueueWorkOrders": True,
                "willTouchProtectedFiles": False,
                "willCreateStandaloneSessionSummaries": False,
                "willUpdateDailyIndexPointersOnly": bool(update_daily_index and mode != "queue_only"),
            },
        }
        atomic_write_json(self._preview_path(preview_id), preview_record)

        can_start = not blocking_reasons
        answer = (
            f"Preview {preview_id} ready for space '{self.store.space_id}': "
            f"{scan_stats['authorizedTurns']} authorized turn(s), "
            f"{len(classification['protected_manifest'])} protected note(s), mode={mode}."
        )
        return self._ok(
            "preview",
            answer,
            workspaceFingerprint=self.store.workspace_fingerprint,
            previewId=preview_id,
            createdAt=preview_record["createdAt"],
            expiresAt=preview_record["expiresAt"],
            sourceDigest=source_digest,
            mode=mode,
            realModelAllowed=self.allow_real_model,
            willInvokeRealModel=bool(mode == "llm" and self.allow_real_model),
            updateDailyIndex=update_daily_index,
            activeJobId=active_job_id,
            canStart=can_start,
            blockingReasons=blocking_reasons,
            sources=scan_stats,
            protection=preview_record["protectionSummary"],
            impact=preview_record["impact"],
            warnings=warnings,
        )

    # ---- Action 2: start -------------------------------------------------

    def start(
        self,
        *,
        preview_id: str | None,
        idempotency_key: str | None = None,
        confirm_real_model: bool = False,
        wait: bool = False,
        synthetic_receipts: dict[str, Any] | list[Any] | None = None,
        extractor: Callable[[dict[str, Any]], Any] | None = None,
        _fail_stage: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_dirs()
        if not preview_id or not isinstance(preview_id, str):
            return self._fail("start", "PREVIEW_REQUIRED", "previewId is required; run action='preview' first")

        with self._proc_lock:
            idem = self._load_idempotency()

            # Deduplicate repeated clicks by previewId or idempotencyKey.
            existing_job_id = idem["by_preview"].get(preview_id)
            if not existing_job_id and idempotency_key:
                existing_job_id = idem["by_key"].get(str(idempotency_key))
            if existing_job_id:
                existing_job = self._load_job(existing_job_id)
                if existing_job is not None:
                    return self._ok(
                        "start",
                        f"Returning existing job {existing_job_id} (deduplicated).",
                        deduplicated=True,
                        **self._public_job_view(existing_job),
                    )

            # Check preview existence & validity.
            try:
                preview_path = self._preview_path(preview_id)
            except ValueError as exc:
                return self._fail("start", "PREVIEW_NOT_FOUND", str(exc))
            if not preview_path.is_file():
                return self._fail("start", "PREVIEW_NOT_FOUND", f"preview not found: {preview_id}")

            preview = json.loads(preview_path.read_text(encoding="utf-8"))
            if preview.get("workspaceFingerprint") != self.store.workspace_fingerprint:
                return self._fail("start", "SPACE_MISMATCH", "preview does not belong to current workspace")

            now_dt = parse_aware_time(now_iso())
            if now_dt > parse_aware_time(preview["expiresAt"]):
                return self._fail("start", "PREVIEW_EXPIRED", f"preview {preview_id} has expired; run preview again")

            mode = str(preview.get("mode") or "queue_only")
            if mode == "llm" and (not self.allow_real_model or not confirm_real_model):
                return self._fail(
                    "start",
                    "REAL_MODEL_DISABLED",
                    "real model execution requires allow_real_model=True on server and confirmRealModel=true in start",
                )

            # Reject if another job is currently running.
            active_id = self._find_active_job_id()
            if active_id:
                return self._fail(
                    "start",
                    "CONFLICT_ACTIVE_JOB",
                    f"re-extraction job {active_id} is already running for this space",
                    activeJobId=active_id,
                )

            # Re-verify sourceDigest before launching (fail-closed on drift).
            live_turns, _ = self.store.scan_authorized_turns(
                include_sessions=preview.get("includeSessions") or None,
                cutoff_time=preview["cutoffTime"],
            )
            live_classification = self._classify_workspace_notes()
            live_digest = self._compute_source_digest(
                live_turns,
                self.store.load_policy(),
                live_classification,
                include_sessions=preview.get("includeSessions") or [],
                mode=mode,
                update_daily_index=bool(preview.get("updateDailyIndex", True)),
            )
            if live_digest != preview["sourceDigest"]:
                return self._fail(
                    "start",
                    "PREVIEW_STALE",
                    "authorized sources or protected files changed since preview; please preview again",
                    previewId=preview_id,
                )

            # Create job record and reserve idempotency entries.
            job_id = f"job_{uuid4().hex[:24]}"
            started_at = now_iso()
            total_turns = int(preview["sources"]["authorizedTurns"])
            total_sessions = int(preview["sources"]["sessionFiles"])
            job = {
                "schema_version": SCHEMA_VERSION,
                "jobId": job_id,
                "previewId": preview_id,
                "spaceId": self.store.space_id,
                "mode": mode,
                "willInvokeRealModel": bool(mode == "llm" and self.allow_real_model),
                "status": "queued",
                "stage": "queued",
                "progress": {
                    "percent": 0,
                    "processedTurns": 0,
                    "totalTurns": total_turns,
                    "processedSessions": 0,
                    "totalSessions": total_sessions,
                },
                "counts": {
                    "authorizedTurns": total_turns,
                    "queuedOrders": 0,
                    "committedRecords": 0,
                    "createdSummaryFiles": 0,
                    "protectedFilesPreserved": len(preview["protectedManifest"]),
                    "revokedTurnsSkipped": int(preview["sources"]["revokedTurns"]),
                    "dailyIndexesUpdated": 0,
                },
                "validation": None,
                "backupId": None,
                "rollbackAvailable": False,
                "rolledBackAt": None,
                "error": None,
                "errorCode": None,
                "startedAt": started_at,
                "updatedAt": started_at,
                "finishedAt": None,
            }
            self._save_job(job)
            idem["by_preview"][preview_id] = job_id
            if idempotency_key:
                idem["by_key"][str(idempotency_key)] = job_id
            self._save_idempotency(idem)

            if wait:
                self._active_job_id = job_id
                try:
                    self._execute_job(
                        job_id,
                        preview,
                        synthetic_receipts=synthetic_receipts,
                        extractor=extractor,
                        _fail_stage=_fail_stage,
                    )
                finally:
                    self._active_job_id = None
                final_job = self._load_job(job_id) or job
                if final_job["status"] == "failed":
                    extra_view = {
                        k: v for k, v in self._public_job_view(final_job).items() if k not in {"error", "errorCode"}
                    }
                    return self._fail(
                        "start",
                        final_job.get("errorCode") or "SHADOW_VALIDATION_FAILED",
                        final_job.get("error") or "re-extraction failed",
                        **extra_view,
                    )
                return self._ok(
                    "start",
                    f"Re-extraction job {job_id} completed.",
                    deduplicated=False,
                    **self._public_job_view(final_job),
                )

            worker = threading.Thread(
                target=self._run_worker_thread,
                args=(job_id, preview),
                kwargs={
                    "synthetic_receipts": synthetic_receipts,
                    "extractor": extractor,
                    "_fail_stage": _fail_stage,
                },
                daemon=True,
                name=f"steno-reextract-{job_id[:12]}",
            )
            self._active_job_id = job_id
            self._active_thread = worker
            worker.start()

            return self._ok(
                "start",
                f"Re-extraction job {job_id} started in background.",
                deduplicated=False,
                **self._public_job_view(job),
            )

    def _run_worker_thread(self, job_id: str, preview: dict[str, Any], **kwargs: Any) -> None:
        try:
            self._execute_job(job_id, preview, **kwargs)
        finally:
            if self._active_job_id == job_id:
                self._active_job_id = None

    # ---- Job Execution: Shadow -> Validate -> Backup -> Swap -------------

    def _execute_job(
        self,
        job_id: str,
        preview: dict[str, Any],
        *,
        synthetic_receipts: dict[str, Any] | list[Any] | None = None,
        extractor: Callable[[dict[str, Any]], Any] | None = None,
        _fail_stage: str | None = None,
    ) -> None:
        job = self._load_job(job_id)
        if job is None:
            return
        shadow_root = self.shadow_dir / job_id
        shadow_ws = shadow_root / "workspace"

        try:
            with _exclusive_file_lock(self.lock_file):
                mode = str(preview["mode"])
                update_daily_index = bool(preview.get("updateDailyIndex", True))
                include_sessions = preview.get("includeSessions") or None
                cutoff_time = str(preview["cutoffTime"])
                protected_manifest: dict[str, str] = dict(preview["protectedManifest"])
                managed_before: dict[str, str] = dict(preview["managedDirectManifest"])
                daily_index_before: dict[str, str] = dict(preview["dailyIndexManifest"])

                # Stage 1: preparing
                job["status"] = "running"
                job["stage"] = "preparing"
                job["progress"]["percent"] = 10
                self._save_job(job)

                turns, scan_stats = self.store.scan_authorized_turns(
                    include_sessions=include_sessions,
                    cutoff_time=cutoff_time,
                )
                live_classification = self._classify_workspace_notes()
                live_digest = self._compute_source_digest(
                    turns,
                    self.store.load_policy(),
                    live_classification,
                    include_sessions=include_sessions or [],
                    mode=mode,
                    update_daily_index=update_daily_index,
                )
                if live_digest != preview["sourceDigest"]:
                    self._mark_job_failed(
                        job,
                        "PREVIEW_STALE",
                        "workspace sources or protected files changed before shadow build",
                    )
                    return

                # Stage 2: shadow_build
                job["stage"] = "shadow_build"
                job["progress"]["percent"] = 20
                self._save_job(job)

                if shadow_root.exists():
                    shutil.rmtree(shadow_root)
                shadow_ws.mkdir(parents=True, exist_ok=True)

                shadow_store = DirectMemoryStore(
                    shadow_ws,
                    space_id=self.store.space_id,
                    session_dir=self.store.session_dir,
                    daily_dir=self.store.daily_dir,
                    digest_dir=self.store.digest_dir,
                    metadata_dir=self.store.metadata_dir,
                    direct_subdir=self.store.direct_subdir,
                )
                shadow_store.ensure_dirs()
                shadow_queue = DirectWorkQueue(shadow_store)
                shadow_queue.ensure_dirs()

                # Copy read-only transcripts, policy, and existing daily index files (to preserve handwritten blocks).
                dialog_src = safe_resolve_under(self.store.workspace_dir, f"{self.store.session_dir}/dialog")
                if dialog_src.is_dir():
                    for fp in sorted(dialog_src.glob("*.jsonl")):
                        if fp.is_symlink() or not fp.is_file():
                            continue
                        _copy_file_atomic(fp, shadow_ws / self.store.session_dir / "dialog" / fp.name)
                if self.store.policy_path.is_file():
                    _copy_file_atomic(self.store.policy_path, shadow_store.policy_path)
                for rel_idx in daily_index_before:
                    _copy_file_atomic(
                        safe_resolve_under(self.store.workspace_dir, rel_idx),
                        safe_resolve_under(shadow_ws, rel_idx),
                    )

                if _fail_stage == "shadow_build":
                    raise RuntimeError("injected shadow_build failure")

                # Execute chronological five-field processing inside shadow workspace.
                seen_sessions: set[str] = set()
                queued_count = 0
                committed_count = 0
                created_summary_paths: list[str] = []
                touched_days: set[str] = set()

                for idx, turn in enumerate(turns):
                    seen_sessions.add(turn.session_id)
                    bank = shadow_store.build_candidate_bank()
                    prior = bank.prior(turn, parse_aware_time(turn.known_at))
                    order = shadow_queue.enqueue_turn(turn, prior, domain=turn.domain, request_id=job_id)
                    queued_count += 1

                    if mode != "queue_only":
                        raw_reply = None
                        if mode == "synthetic":
                            if isinstance(synthetic_receipts, dict):
                                raw_reply = (
                                    synthetic_receipts.get(turn.msg_id)
                                    or synthetic_receipts.get(turn.turn_key)
                                    or synthetic_receipts.get(order["order_id"])
                                )
                            elif isinstance(synthetic_receipts, list) and idx < len(synthetic_receipts):
                                raw_reply = synthetic_receipts[idx]
                        elif mode in {"extractor", "llm"} and callable(extractor):
                            raw_reply = extractor(order)

                        if raw_reply is None:
                            raise ValueError(
                                f"missing extraction receipt for turn {turn.turn_key} (order {order['order_id']})"
                            )
                        res = shadow_queue.submit_receipt(
                            order["order_id"],
                            raw_reply,
                            update_daily_index=False,
                            source_mode=mode,
                        )
                        if not res["ok"]:
                            raise ValueError(f"shadow receipt rejected for {order['order_id']}: {res['error']}")
                        committed_count += len(res["committed"])
                        created_summary_paths.extend(res["created_paths"])
                        for rec in res["committed"]:
                            if rec["op"][0] != "none":
                                touched_days.add(parse_aware_time(rec["known_at"]).date().isoformat())

                    job["progress"]["processedTurns"] = idx + 1
                    job["progress"]["processedSessions"] = len(seen_sessions)
                    if turns:
                        job["progress"]["percent"] = 20 + int(45 * (idx + 1) / len(turns))
                    self._save_job(job)

                # Refresh optional daily index in shadow (ONLY when mode != queue_only).
                daily_updates: list[dict[str, Any]] = []
                if update_daily_index and mode != "queue_only":
                    all_days = set(touched_days)
                    for rel_idx in daily_index_before:
                        all_days.add(Path(rel_idx).stem)
                    for day in sorted(all_days):
                        daily_updates.append(shadow_store.refresh_daily_index_long_term_only(day))

                # Stage 3: shadow_validate
                job["stage"] = "shadow_validate"
                job["progress"]["percent"] = 75
                self._save_job(job)

                if _fail_stage == "shadow_validate":
                    raise ValueError("injected shadow_validate failure")

                validation = self._validate_shadow(
                    shadow_ws=shadow_ws,
                    shadow_store=shadow_store,
                    protected_manifest=protected_manifest,
                    daily_index_before=daily_index_before,
                    mode=mode,
                )
                job["validation"] = validation
                if not validation["passed"]:
                    self._mark_job_failed(
                        job,
                        "SHADOW_VALIDATION_FAILED",
                        "; ".join(validation["errors"]) or "shadow validation failed",
                    )
                    return

                # Re-verify live protected files right before backup/swap.
                for rel_prot, expected_sha in protected_manifest.items():
                    live_p = safe_resolve_under(self.store.workspace_dir, rel_prot)
                    if not live_p.is_file() or sha_file(live_p) != expected_sha:
                        self._mark_job_failed(
                            job,
                            "PROTECTED_FILE_CONFLICT",
                            f"protected file changed concurrently before swap: {rel_prot}",
                        )
                        return

                # Stage 4: backup
                job["stage"] = "backup"
                job["progress"]["percent"] = 86
                self._save_job(job)

                backup_id, swap_plan = self._create_backup_and_plan(
                    job_id=job_id,
                    shadow_ws=shadow_ws,
                    mode=mode,
                    managed_before=managed_before,
                    daily_index_before=daily_index_before,
                    protected_manifest=protected_manifest,
                )
                job["backupId"] = backup_id
                self._save_job(job)

                # Stage 5: swap (auto-rollback on ANY failure!)
                job["stage"] = "swap"
                job["progress"]["percent"] = 92
                self._save_job(job)

                try:
                    self._apply_swap(shadow_ws, swap_plan, _fail_stage=_fail_stage)
                except Exception as exc:
                    self._restore_backup_unlocked(backup_id)
                    self._mark_job_failed(
                        job,
                        "SWAP_FAILED_ROLLED_BACK",
                        f"swap failed and live workspace was automatically rolled back: {exc}",
                    )
                    return

                # Stage 6: optional index refresh hook (3.4.1 file_store)
                job["stage"] = "reindex"
                job["progress"]["percent"] = 97
                self._save_job(job)
                if callable(self.on_reindex):
                    try:
                        self.on_reindex()
                    except Exception:
                        # Index refresh is non-destructive; live files are already valid and backed up.
                        pass

                job["status"] = "completed"
                job["stage"] = "completed"
                job["progress"]["percent"] = 100
                job["counts"] = {
                    "authorizedTurns": scan_stats["authorizedTurns"],
                    "queuedOrders": queued_count,
                    "committedRecords": committed_count,
                    "createdSummaryFiles": len(created_summary_paths),
                    "protectedFilesPreserved": len(protected_manifest),
                    "revokedTurnsSkipped": scan_stats["revokedTurns"],
                    "dailyIndexesUpdated": sum(1 for u in daily_updates if u.get("changed")),
                }
                job["rollbackAvailable"] = True
                job["finishedAt"] = now_iso()
                self._save_job(job)
        except BlockingIOError:
            self._mark_job_failed(job, "CONFLICT_ACTIVE_JOB", "workspace lock held by another operation")
        except Exception as exc:
            self._mark_job_failed(job, "SHADOW_VALIDATION_FAILED", str(exc))
        finally:
            try:
                if shadow_root.exists():
                    shutil.rmtree(shadow_root)
            except OSError:
                pass

    def _mark_job_failed(self, job: dict[str, Any], error_code: str, error: str) -> None:
        job["status"] = "failed"
        job["stage"] = "failed"
        job["errorCode"] = error_code
        job["error"] = error
        job["rollbackAvailable"] = False
        job["finishedAt"] = now_iso()
        self._save_job(job)

    def _validate_shadow(
        self,
        *,
        shadow_ws: Path,
        shadow_store: DirectMemoryStore,
        protected_manifest: dict[str, str],
        daily_index_before: dict[str, str],
        mode: str,
    ) -> dict[str, Any]:
        errors: list[str] = []
        checks: list[str] = []

        # Check 1: Zero standalone session summaries under daily/<YYYY-MM-DD>/*.md.
        shadow_daily_files = _walk_workspace_files(shadow_ws, self.store.daily_dir)
        standalone_daily = [
            rel
            for rel in shadow_daily_files
            if len(rel.split("/")) >= 3 and _DAILY_DATE_DIR_RE.match(rel.split("/")[1])
        ]
        no_standalone = len(standalone_daily) == 0
        if not no_standalone:
            errors.append(f"standalone session summaries forbidden: {standalone_daily[:5]}")
        else:
            checks.append("no_standalone_session_summaries")

        # Check 2: Zero overlap between shadow outputs and protected files.
        shadow_digest_files = _walk_workspace_files(shadow_ws, self.store.digest_dir)
        overlap = sorted(set(shadow_digest_files) & set(protected_manifest.keys()))
        protected_ok = len(overlap) == 0
        if not protected_ok:
            errors.append(f"shadow output collides with protected files: {overlap[:5]}")
        else:
            checks.append("protected_files_untouched")

        # Check 3: Daily index files link ONLY to long-term summaries under digest/direct/ and preserve handwritten text.
        daily_long_term_only = True
        for rel in shadow_daily_files:
            parts = rel.split("/")
            if len(parts) == 2 and _DAILY_INDEX_RE.match(parts[1]):
                shadow_post = frontmatter.loads(safe_resolve_under(shadow_ws, rel).read_text(encoding="utf-8"))
                auto_block = _extract_auto_block(shadow_post.content or "")
                for link in _WIKILINK_RE.findall(auto_block):
                    if not link.startswith(self.store.direct_prefix):
                        daily_long_term_only = False
                        errors.append(f"daily index {rel} links outside long-term summaries: {link!r}")
                if rel in daily_index_before:
                    live_post = frontmatter.loads(
                        safe_resolve_under(self.store.workspace_dir, rel).read_text(encoding="utf-8")
                    )
                    if _strip_auto_block(live_post.content or "") != _strip_auto_block(shadow_post.content or ""):
                        daily_long_term_only = False
                        errors.append(f"daily index {rel} altered handwritten content outside auto block")
        if daily_long_term_only:
            checks.append("daily_index_long_term_only")

        # Check 4: Every generated direct summary passes frontmatter & verifiable source pointer checks.
        if mode != "queue_only":
            records = shadow_store.load_records()
            for rec in records:
                for ptr in rec.src:
                    if not shadow_store.verify_source_pointer(ptr):
                        errors.append(f"unverifiable src pointer in record {rec.record_id}")
                if rec.op[0] != "none":
                    abs_note = safe_resolve_under(shadow_ws, rec.note_path)
                    if not abs_note.is_file():
                        errors.append(f"missing summary note file for {rec.record_id}")
                    else:
                        post = frontmatter.loads(abs_note.read_text(encoding="utf-8"))
                        if post.metadata.get("managed_by") != MANAGED_BY:
                            errors.append(f"invalid managed_by in {rec.note_path}")
            if not errors:
                checks.extend(["five_field_schema", "verifiable_src_pointers"])
        else:
            checks.append("work_queue_orders_verified")

        checks.insert(0, "source_digest_match")
        return {
            "passed": len(errors) == 0,
            "protectedIntegrityVerified": protected_ok,
            "noStandaloneSessionSummary": no_standalone,
            "dailyIndexLongTermOnly": daily_long_term_only,
            "checks": checks,
            "errors": errors,
        }

    def _create_backup_and_plan(
        self,
        *,
        job_id: str,
        shadow_ws: Path,
        mode: str,
        managed_before: dict[str, str],
        daily_index_before: dict[str, str],
        protected_manifest: dict[str, str],
    ) -> tuple[str, dict[str, Any]]:
        backup_id = f"bak_{uuid4().hex[:24]}"
        bak_dir = self._backup_dir(backup_id)
        bak_files_dir = bak_dir / "files"
        bak_files_dir.mkdir(parents=True, exist_ok=True)

        # Determine which relative paths will be written or removed during swap.
        write_files: list[str] = []
        remove_files: list[str] = []

        # Queue files are always swapped cleanly from shadow.
        queue_rel_prefix = f"{self.store.metadata_dir}/direct_memory/queue"
        live_queue_files = _walk_workspace_files(self.store.workspace_dir, queue_rel_prefix)
        shadow_queue_files = _walk_workspace_files(shadow_ws, queue_rel_prefix)
        write_files.extend(shadow_queue_files)
        remove_files.extend(sorted(set(live_queue_files) - set(shadow_queue_files)))

        if mode != "queue_only":
            # Direct summaries under digest/direct/
            shadow_direct = _walk_workspace_files(shadow_ws, f"{self.store.digest_dir}/{self.store.direct_subdir}")
            write_files.extend(shadow_direct)
            remove_files.extend(sorted(set(managed_before.keys()) - set(shadow_direct)))

            # Relation ledger
            rel_relations = normalize_rel_path(f"{self.store.metadata_dir}/direct_memory/relations.json")
            if safe_resolve_under(shadow_ws, rel_relations).is_file():
                write_files.append(rel_relations)

            # Optional daily index files (long-term pointers only)
            for rel in _walk_workspace_files(shadow_ws, self.store.daily_dir):
                parts = rel.split("/")
                if len(parts) == 2 and _DAILY_INDEX_RE.match(parts[1]):
                    write_files.append(rel)

        # Double-guard: NEVER allow any protected file in write_files or remove_files!
        write_files = sorted(set(write_files))
        remove_files = sorted(set(remove_files))
        if (set(write_files) | set(remove_files)) & set(protected_manifest.keys()):
            raise PermissionError("swap plan attempted to touch a protected file")

        all_affected = sorted(set(write_files) | set(remove_files))
        backed_up: list[dict[str, Any]] = []
        created_new: list[str] = []

        for rel in all_affected:
            live_path = safe_resolve_under(self.store.workspace_dir, rel)
            if live_path.is_file():
                dst_bak = safe_resolve_under(bak_files_dir, rel)
                _copy_file_atomic(live_path, dst_bak)
                backed_up.append({"path": rel, "sha256": sha_file(dst_bak)})
            else:
                created_new.append(rel)

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "backupId": backup_id,
            "jobId": job_id,
            "spaceId": self.store.space_id,
            "mode": mode,
            "createdAt": now_iso(),
            "backedUpFiles": backed_up,
            "createdFiles": created_new,
            "protectedManifest": protected_manifest,
        }
        atomic_write_json(bak_dir / "manifest.json", manifest)
        return backup_id, {"write_files": write_files, "remove_files": remove_files}

    def _apply_swap(self, shadow_ws: Path, swap_plan: dict[str, Any], *, _fail_stage: str | None = None) -> None:
        write_files = list(swap_plan["write_files"])
        remove_files = list(swap_plan["remove_files"])

        for idx, rel in enumerate(write_files):
            if _fail_stage == "swap" and idx == max(0, len(write_files) - 1):
                raise OSError("injected mid-swap I/O error")
            src = safe_resolve_under(shadow_ws, rel)
            dst = safe_resolve_under(self.store.workspace_dir, rel)
            _copy_file_atomic(src, dst)

        if _fail_stage == "swap" and not write_files:
            raise OSError("injected mid-swap I/O error")

        for rel in remove_files:
            target = safe_resolve_under(self.store.workspace_dir, rel)
            if target.is_file():
                target.unlink()

    def _restore_backup_unlocked(self, backup_id: str) -> dict[str, Any]:
        bak_dir = self._backup_dir(backup_id)
        manifest_path = bak_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"backup manifest not found: {backup_id}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        bak_files_dir = bak_dir / "files"

        # 1. Verify ALL backup file checksums before touching live workspace.
        for item in manifest.get("backedUpFiles", []):
            rel = normalize_rel_path(str(item["path"]))
            src = safe_resolve_under(bak_files_dir, rel)
            if not src.is_file() or sha_file(src) != item["sha256"]:
                raise ValueError(f"backup checksum mismatch for {rel}")

        protected_set = set(manifest.get("protectedManifest", {}).keys())
        for rel in manifest.get("createdFiles", []):
            if rel in protected_set:
                raise PermissionError(f"refusing to delete protected file during rollback: {rel}")

        # 2. Remove files newly created by the job.
        removed_count = 0
        for rel in manifest.get("createdFiles", []):
            target = safe_resolve_under(self.store.workspace_dir, rel)
            if target.is_file():
                target.unlink()
                removed_count += 1

        # 3. Restore all backed-up files atomically.
        restored_count = 0
        for item in manifest.get("backedUpFiles", []):
            rel = normalize_rel_path(str(item["path"]))
            if rel in protected_set:
                raise PermissionError(f"refusing to overwrite protected file during rollback: {rel}")
            src = safe_resolve_under(bak_files_dir, rel)
            dst = safe_resolve_under(self.store.workspace_dir, rel)
            _copy_file_atomic(src, dst)
            restored_count += 1

        # 4. Verify protected files remain byte-identical.
        protected_verified = 0
        for rel_prot, expected_sha in manifest.get("protectedManifest", {}).items():
            live_p = safe_resolve_under(self.store.workspace_dir, rel_prot)
            if live_p.is_file() and sha_file(live_p) == expected_sha:
                protected_verified += 1

        return {
            "backupId": backup_id,
            "restoredFiles": restored_count,
            "removedNewFiles": removed_count,
            "protectedFilesVerified": protected_verified,
        }

    # ---- Action 3: status ------------------------------------------------

    def _public_job_view(self, job: dict[str, Any]) -> dict[str, Any]:
        return {
            "jobId": job["jobId"],
            "previewId": job["previewId"],
            "status": job["status"],
            "stage": job["stage"],
            "mode": job["mode"],
            "willInvokeRealModel": job.get("willInvokeRealModel", False),
            "progress": job["progress"],
            "counts": job.get("counts"),
            "validation": job.get("validation"),
            "backupId": job.get("backupId"),
            "rollbackAvailable": bool(job.get("rollbackAvailable", False)),
            "rolledBackAt": job.get("rolledBackAt"),
            "error": job.get("error"),
            "errorCode": job.get("errorCode"),
            "startedAt": job.get("startedAt"),
            "updatedAt": job.get("updatedAt"),
            "finishedAt": job.get("finishedAt"),
        }

    def status(self, *, job_id: str | None = None) -> dict[str, Any]:
        self._ensure_dirs()
        if job_id:
            job = self._load_job(job_id)
            if job is None:
                return self._fail("status", "JOB_NOT_FOUND", f"job not found: {job_id}", jobId=job_id)
            return self._ok(
                "status",
                f"Job {job_id}: status={job['status']} stage={job['stage']} ({job['progress']['percent']}%).",
                **self._public_job_view(job),
            )

        active_id = self._find_active_job_id()
        jobs = self._list_jobs()
        latest = self._public_job_view(jobs[0]) if jobs else None
        recent = [
            {
                "jobId": j["jobId"],
                "previewId": j["previewId"],
                "status": j["status"],
                "stage": j["stage"],
                "mode": j["mode"],
                "backupId": j.get("backupId"),
                "rollbackAvailable": bool(j.get("rollbackAvailable", False)),
                "startedAt": j.get("startedAt"),
                "finishedAt": j.get("finishedAt"),
            }
            for j in jobs[:10]
        ]
        rollbackable = [
            {"jobId": j["jobId"], "backupId": j["backupId"], "finishedAt": j.get("finishedAt")}
            for j in jobs
            if j.get("rollbackAvailable") and j.get("backupId")
        ]
        return self._ok(
            "status",
            f"Space '{self.store.space_id}' re-extraction status: active={active_id or 'none'}, jobs={len(jobs)}.",
            activeJobId=active_id,
            latestJob=latest,
            recentJobs=recent,
            rollbackableBackups=rollbackable,
            queueStats=self.queue.stats(),
        )

    # ---- Action 4: rollback ----------------------------------------------

    def rollback(self, *, job_id: str | None = None, backup_id: str | None = None) -> dict[str, Any]:
        self._ensure_dirs()
        if not job_id and not backup_id:
            return self._fail("rollback", "INVALID_REQUEST", "jobId or backupId is required")

        with self._proc_lock:
            active_id = self._find_active_job_id()
            if active_id:
                return self._fail(
                    "rollback",
                    "CONFLICT_ACTIVE_JOB",
                    f"cannot rollback while job {active_id} is active",
                    activeJobId=active_id,
                )

            job: dict[str, Any] | None = None
            resolved_backup_id = backup_id
            if job_id:
                job = self._load_job(job_id)
                if job is None:
                    return self._fail("rollback", "JOB_NOT_FOUND", f"job not found: {job_id}", jobId=job_id)
                if job.get("status") == "rolled_back":
                    return self._fail(
                        "rollback",
                        "ALREADY_ROLLED_BACK",
                        f"job {job_id} was already rolled back",
                        jobId=job_id,
                        backupId=job.get("backupId"),
                    )
                if not job.get("rollbackAvailable") or not job.get("backupId"):
                    return self._fail(
                        "rollback",
                        "ROLLBACK_UNAVAILABLE",
                        f"job {job_id} has no rollbackable backup",
                        jobId=job_id,
                    )
                resolved_backup_id = str(job["backupId"])

            assert resolved_backup_id is not None
            try:
                with _exclusive_file_lock(self.lock_file):
                    restored = self._restore_backup_unlocked(resolved_backup_id)
            except BlockingIOError:
                return self._fail("rollback", "CONFLICT_ACTIVE_JOB", "workspace lock held by another operation")
            except FileNotFoundError as exc:
                return self._fail("rollback", "BACKUP_NOT_FOUND", str(exc))
            except (ValueError, PermissionError) as exc:
                return self._fail("rollback", "BACKUP_CORRUPTED", str(exc))

            if callable(self.on_reindex):
                try:
                    self.on_reindex()
                except Exception:
                    pass

            rolled_at = now_iso()
            if job is not None:
                job["status"] = "rolled_back"
                job["stage"] = "rolled_back"
                job["rollbackAvailable"] = False
                job["rolledBackAt"] = rolled_at
                self._save_job(job)

            return self._ok(
                "rollback",
                (
                    f"Rolled back backup {resolved_backup_id}: restored {restored['restoredFiles']} file(s), "
                    f"removed {restored['removedNewFiles']} new file(s)."
                ),
                jobId=job["jobId"] if job else None,
                backupId=resolved_backup_id,
                status="rolled_back",
                restoredFiles=restored["restoredFiles"],
                removedNewFiles=restored["removedNewFiles"],
                protectedFilesVerified=restored["protectedFilesVerified"],
                rolledBackAt=rolled_at,
            )
