"""ReMe 3.4.1 model-driven re-extraction coordinator.

Extends vendored ``steno_direct.reextract.ReextractService`` with:
1. Public API lockdown: untrusted ``synthetic``/``extractor`` modes, client ``syntheticReceipts``,
   caller ``extractor``, and ``_fail_stage`` are disabled by default (trusted server-side model
   injection via ReMe ``as_llm`` / ``app.update_component`` is used instead).
2. Strict remote-model double gate: BOTH ``mode="model"`` and ``mode="llm"`` require server-side
   remote authorization AND explicit Python boolean ``confirmRealModel=True`` before starting.
3. No partial rebuilds & no 0-turn wipes: rejects non-empty ``includeSessions`` or ``cutoffTime``
   (``PARTIAL_REBUILD_FORBIDDEN``) and refuses empty 0-turn rebuilds (``NO_AUTHORIZED_TURNS``).
4. Concurrent write/revocation protection without swallowing new data:
   - Captures a complete live workspace state fingerprint (all dialogs, policy, relations, queue,
     managed direct summaries, protected notes, and daily indexes).
   - Releases ``workspace_mutation_lock`` during slow shadow model extraction so live writes do
     not deadlock, then re-checks the live state atomically under ``workspace_mutation_lock``
     before backup/swap (aborting with ``CONCURRENT_WRITE_CONFLICT`` if anything changed).
   - Records ``postSwapStateDigest`` in the backup manifest and refuses ``rollback`` with
     ``ROLLBACK_CONFLICT_NEW_DATA`` if any newer transcripts, summaries, or revocations arrived
     after the rebuild completed.
5. Honest progress & completion semantics: ``queue_only`` and failed/rolled-back jobs never report
   ``completedRebuild=True`` or ``progress.percent == 100``.
"""

from __future__ import annotations

from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any, Callable
from uuid import uuid4
import zlib

from ._vendor.steno_direct.models import (
    DEFAULT_PREVIEW_TTL_SECONDS,
    SCHEMA_VERSION,
    atomic_write_json,
    digest,
    normalize_rel_path,
    now_iso,
    parse_aware_time,
    safe_resolve_under,
    sha_file,
)
from ._vendor.steno_direct.queue import DirectWorkQueue
from ._vendor.steno_direct.reextract import (
    ReextractService as _VendorReextractService,
    _DAILY_INDEX_RE,
    _copy_file_atomic,
    _exclusive_file_lock,
    _walk_workspace_files,
)
from ._vendor.steno_model_adapter.errors import ModelAdapterError, redact_secrets
from ._vendor.steno_model_adapter.resolver import ModelResolution
from .lifecycle import (
    ReextractLifecycleContext,
    ReextractLifecycleResult,
    get_hook_name,
    normalize_lifecycle_result,
)
from .store import LockedDirectWorkQueue, RemeDirectMemoryStore

_PUBLIC_REEXTRACT_MODES = frozenset({"model", "llm", "queue_only"})
_ALL_REEXTRACT_MODES = frozenset({"model", "llm", "queue_only", "synthetic", "extractor"})

BACKUP_FORMAT_INTERNAL_BLOB_V2 = "internal_blob_v2"
BACKUP_BLOB_ENCODING_ZLIB = "zlib"
BACKUP_BLOB_SUFFIX = ".bakblob"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_bytes_atomic(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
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


class RemeDirectReextractService(_VendorReextractService):
    """Shadow-build re-extraction service wired to authorized model extraction with strict safety guards."""

    def __init__(
        self,
        store: RemeDirectMemoryStore,
        *,
        allow_real_model: bool = False,
        allow_untrusted_modes: bool = False,
        preview_ttl_seconds: int = DEFAULT_PREVIEW_TTL_SECONDS,
        on_reindex: Callable[[], None] | None = None,
        model_resolver: Callable[[str | None], ModelResolution] | None = None,
        extractor_factory: Callable[[str | None], Any] | None = None,
        remote_auth_checker: Callable[[], bool] | None = None,
        lifecycle_hook: Any = None,
        lifecycle_hook_resolver: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(
            store,
            allow_real_model=allow_real_model,
            preview_ttl_seconds=preview_ttl_seconds,
            on_reindex=on_reindex,
        )
        self.store: RemeDirectMemoryStore = store
        self.queue = LockedDirectWorkQueue(store)
        self.allow_untrusted_modes = bool(allow_untrusted_modes)
        self.model_resolver = model_resolver
        self.extractor_factory = extractor_factory
        self.remote_auth_checker = remote_auth_checker
        self.lifecycle_hook = lifecycle_hook
        self.lifecycle_hook_resolver = lifecycle_hook_resolver

    def _resolve_lifecycle_hook(self) -> Any | None:
        if callable(self.lifecycle_hook_resolver):
            hook = self.lifecycle_hook_resolver()
            if hook is not None:
                return hook
        return self.lifecycle_hook

    def _invoke_lifecycle_stage(
        self,
        hook: Any | None,
        method_name: str,
        ctx: ReextractLifecycleContext,
        *,
        default_error_code: str,
    ) -> ReextractLifecycleResult:
        if hook is None:
            return ReextractLifecycleResult(ok=True)
        fn = getattr(hook, method_name, None)
        if not callable(fn):
            return ReextractLifecycleResult(ok=True)
        try:
            raw = fn(ctx)
        except ModelAdapterError as exc:
            return ReextractLifecycleResult(
                ok=False,
                error_code=exc.error_code or default_error_code,
                error=redact_secrets(str(exc)),
            )
        except Exception as exc:
            return ReextractLifecycleResult(
                ok=False,
                error_code=default_error_code,
                error=redact_secrets(f"{type(exc).__name__}: {exc}"),
            )
        return normalize_lifecycle_result(raw, default_error_code=default_error_code)

    def _invoke_lifecycle_abort(
        self,
        hook: Any | None,
        ctx: ReextractLifecycleContext,
    ) -> None:
        if hook is None:
            return
        fn = getattr(hook, "abort_shadow", None)
        if not callable(fn):
            return
        try:
            fn(ctx)
        except Exception:
            pass

    def _is_remote_model_authorized(self) -> bool:
        if callable(self.remote_auth_checker):
            return bool(self.remote_auth_checker())
        return bool(self.allow_real_model)

    def _inspect_model(self, job_id: str | None = None) -> ModelResolution | None:
        if callable(self.model_resolver):
            return self.model_resolver(job_id)
        return None

    def _capture_live_workspace_state(self) -> dict[str, Any]:
        """Snapshot hashes of all live transcripts, policy, relations, queue, summaries, and daily indexes."""
        dialog_manifest: dict[str, str] = {}
        dialog_root = safe_resolve_under(self.store.workspace_dir, f"{self.store.session_dir}/dialog")
        if dialog_root.is_dir():
            for fp in sorted(dialog_root.iterdir()):
                if fp.is_symlink() or not fp.is_file() or fp.suffix != ".jsonl":
                    continue
                rel = normalize_rel_path(f"{self.store.session_dir}/dialog/{fp.name}")
                dialog_manifest[rel] = sha_file(fp)

        policy_sha = sha_file(self.store.policy_path) if self.store.policy_path.is_file() else None
        relations_sha = sha_file(self.store.relations_path) if self.store.relations_path.is_file() else None

        queue_rel_prefix = f"{self.store.metadata_dir}/direct_memory/queue"
        queue_manifest: dict[str, str] = {}
        for rel in _walk_workspace_files(self.store.workspace_dir, queue_rel_prefix):
            queue_manifest[rel] = sha_file(safe_resolve_under(self.store.workspace_dir, rel))

        classification = self._classify_workspace_notes()
        state_digest = digest(
            {
                "workspace": self.store.workspace_fingerprint,
                "dialogs": dialog_manifest,
                "policy_sha": policy_sha,
                "relations_sha": relations_sha,
                "queue": queue_manifest,
                "protected": classification["protected_manifest"],
                "managed": classification["managed_direct_manifest"],
                "daily_indexes": classification["daily_index_manifest"],
            }
        )
        return {
            "dialog_manifest": dialog_manifest,
            "policy_sha": policy_sha,
            "relations_sha": relations_sha,
            "queue_manifest": queue_manifest,
            "classification": classification,
            "stateDigest": state_digest,
        }

    def _compute_full_source_digest(
        self,
        turns: list[Any],
        live_state: dict[str, Any],
        *,
        mode: str,
        update_daily_index: bool,
    ) -> str:
        return digest(
            {
                "workspace": self.store.workspace_fingerprint,
                "mode": mode,
                "updateDailyIndex": update_daily_index,
                "liveStateDigest": live_state["stateDigest"],
                "turns": [
                    [t.session_id, t.line, t.msg_id, t.time, t.known_at, t.sha256]
                    for t in turns
                ],
            }
        )

    def _enqueue_recoverable_orders(
        self,
        turns: list[Any],
        *,
        request_id: str,
    ) -> list[dict[str, Any]]:
        """Persist durable pending queue orders on live queue without modifying any summary notes."""
        enqueued: list[dict[str, Any]] = []
        with self.store.mutation_lock():
            bank = self.store.build_candidate_bank()
            for turn in turns:
                prior = bank.prior(turn, parse_aware_time(turn.known_at))
                order = self.queue.enqueue_turn(turn, prior, domain=turn.domain, request_id=request_id)
                if not order["already_accepted"]:
                    enqueued.append(
                        {
                            "order_id": order["order_id"],
                            "request_sha256": order["request_sha256"],
                            "turn_key": turn.turn_key,
                            "status": order["status"],
                        }
                    )
        return enqueued

    # ---- Public Dispatcher -----------------------------------------------

    def handle(
        self,
        *,
        action: str,
        spaceId: str | None = None,
        previewId: str | None = None,
        jobId: str | None = None,
        backupId: str | None = None,
        mode: str = "model",
        updateDailyIndex: bool = True,
        includeSessions: list[str] | None = None,
        cutoffTime: str | None = None,
        idempotencyKey: str | None = None,
        confirmRealModel: bool = False,
        wait: bool = False,
        syntheticReceipts: dict[str, Any] | list[Any] | None = None,
        extractor: Callable[[dict[str, Any]], Any] | None = None,
        retainPendingOnMissingModel: bool = True,
        _fail_stage: str | None = None,
    ) -> dict[str, Any]:
        act = str(action or "").strip().lower()
        if act not in {"preview", "start", "status", "rollback"}:
            return self._fail(act or "unknown", "INVALID_ACTION", f"unsupported action: {action!r}")

        if err := self._check_space(act, spaceId):
            return err

        if not self.allow_untrusted_modes:
            if syntheticReceipts is not None:
                return self._fail(act, "FORBIDDEN_PARAMETER", "syntheticReceipts is not allowed on public API")
            if extractor is not None:
                return self._fail(act, "FORBIDDEN_PARAMETER", "client-supplied extractor is not allowed on public API")
            if _fail_stage is not None:
                return self._fail(act, "FORBIDDEN_PARAMETER", "_fail_stage is not allowed on public API")

        if act == "preview":
            if type(updateDailyIndex) is not bool:
                return self._fail("preview", "INVALID_REQUEST", "updateDailyIndex must be an explicit boolean")
            return self.preview(
                mode=mode,
                update_daily_index=updateDailyIndex,
                include_sessions=includeSessions,
                cutoff_time=cutoffTime,
            )
        if act == "start":
            if type(confirmRealModel) is not bool:
                return self._fail("start", "INVALID_REQUEST", "confirmRealModel must be an explicit boolean")
            if type(wait) is not bool:
                return self._fail("start", "INVALID_REQUEST", "wait must be an explicit boolean")
            if type(retainPendingOnMissingModel) is not bool:
                return self._fail(
                    "start",
                    "INVALID_REQUEST",
                    "retainPendingOnMissingModel must be an explicit boolean",
                )
            return self.start(
                preview_id=previewId,
                idempotency_key=idempotencyKey,
                confirm_real_model=confirmRealModel,
                wait=wait,
                synthetic_receipts=syntheticReceipts,
                extractor=extractor,
                retain_pending_on_missing_model=retainPendingOnMissingModel,
                _fail_stage=_fail_stage,
            )
        if act == "status":
            return self.status(job_id=jobId)
        return self.rollback(job_id=jobId, backup_id=backupId)

    # ---- Action 1: preview -----------------------------------------------

    def preview(
        self,
        *,
        mode: str = "model",
        update_daily_index: bool = True,
        include_sessions: list[str] | None = None,
        cutoff_time: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_dirs()
        norm_mode = str(mode or "").strip().lower()
        if norm_mode in {"synthetic", "extractor"} and not self.allow_untrusted_modes:
            return self._fail("preview", "FORBIDDEN_MODE", f"mode {norm_mode!r} is disabled on public API")
        if norm_mode not in _ALL_REEXTRACT_MODES:
            return self._fail("preview", "INVALID_REQUEST", f"unsupported mode: {mode!r}")

        # Partial session or cutoff rebuilds can wipe summaries belonging to other sessions or newer turns.
        if include_sessions is not None:
            if not isinstance(include_sessions, list):
                return self._fail("preview", "INVALID_REQUEST", "includeSessions must be a list")
            cleaned_sessions = [str(s).strip() for s in include_sessions if str(s).strip()]
            if cleaned_sessions:
                return self._fail(
                    "preview",
                    "PARTIAL_REBUILD_FORBIDDEN",
                    "partial session rebuild (includeSessions) is disabled to prevent overwriting other sessions",
                )
        if cutoff_time is not None:
            if not isinstance(cutoff_time, str):
                return self._fail("preview", "INVALID_REQUEST", "cutoffTime must be a string")
            if cutoff_time.strip():
                return self._fail(
                    "preview",
                    "PARTIAL_REBUILD_FORBIDDEN",
                    "partial cutoff rebuild (cutoffTime) is disabled to prevent overwriting newer summaries",
                )

        with self.store.mutation_lock():
            cutoff_iso = now_iso()
            try:
                turns, scan_stats = self.store.scan_authorized_turns(
                    include_sessions=None,
                    cutoff_time=cutoff_iso,
                )
            except ValueError as exc:
                return self._fail("preview", "INVALID_REQUEST", str(exc))
            live_state = self._capture_live_workspace_state()
            classification = live_state["classification"]
            source_digest = self._compute_full_source_digest(
                turns,
                live_state,
                mode=norm_mode,
                update_daily_index=update_daily_index,
            )

        active_job_id = self._find_active_job_id()
        blocking_reasons: list[str] = []
        warnings: list[str] = []

        if active_job_id:
            blocking_reasons.append(f"active job in progress: {active_job_id}")

        if scan_stats["authorizedTurns"] == 0:
            blocking_reasons.append(
                "NO_AUTHORIZED_TURNS: no authorized user turns found in current space; "
                "refusing empty rebuild to protect existing summaries"
            )

        model_resolution = self._inspect_model()
        model_public = model_resolution.to_public_dict() if model_resolution is not None else None
        server_remote_authorized = self._is_remote_model_authorized()
        model_available = bool(
            model_resolution
            and model_resolution.available
            and (not model_resolution.is_remote or server_remote_authorized)
        )
        if model_available:
            model_error_code = None
        elif (
            model_resolution is not None
            and model_resolution.available
            and model_resolution.is_remote
            and not server_remote_authorized
        ):
            model_error_code = "REMOTE_MODEL_DISABLED"
        else:
            model_error_code = (
                model_resolution.error_code if model_resolution is not None else "MODEL_UNCONFIGURED"
            ) or "MODEL_UNCONFIGURED"

        if norm_mode in {"model", "llm"}:
            if not model_available:
                reason = (
                    "remote model re-extraction is not authorized on server"
                    if model_error_code == "REMOTE_MODEL_DISABLED"
                    else (
                        model_resolution.reason
                        if model_resolution is not None
                        else "no authorized model configured for re-extraction"
                    )
                )
                blocking_reasons.append(f"{model_error_code}: {reason}")
        elif norm_mode == "queue_only":
            warnings.append(
                "queue_only mode only enqueues pending work orders and does NOT complete summary rebuild"
            )

        created_dt = parse_aware_time(now_iso())
        expires_dt = created_dt + timedelta(seconds=self.preview_ttl_seconds)
        preview_id = f"prv_{uuid4().hex[:24]}"

        lifecycle_hook = self._resolve_lifecycle_hook()
        lifecycle_preview_meta: dict[str, Any] | None = None
        if lifecycle_hook is not None:
            pv_ctx = ReextractLifecycleContext(
                space_id=self.store.space_id,
                workspace_dir=self.store.workspace_dir,
                mode=norm_mode,
                preview_id=preview_id,
                source_digest=source_digest,
                live_state_digest=live_state["stateDigest"],
                authorized_turns=int(scan_stats["authorizedTurns"]),
                managed_before=dict(classification["managed_direct_manifest"]),
                protected_manifest=dict(classification["protected_manifest"]),
                daily_index_before=dict(classification["daily_index_manifest"]),
            )
            pv_res = self._invoke_lifecycle_stage(
                lifecycle_hook,
                "on_preview",
                pv_ctx,
                default_error_code="LIFECYCLE_PREVIEW_FAILED",
            )
            if not pv_res.ok:
                blocking_reasons.append(f"{pv_res.error_code}: {pv_res.error}")
            for reason_item in pv_res.blocking_reasons:
                if reason_item not in blocking_reasons:
                    blocking_reasons.append(reason_item)
            for warn_item in pv_res.warnings:
                if warn_item not in warnings:
                    warnings.append(warn_item)
            if pv_res.metadata or pv_res.state:
                lifecycle_preview_meta = {
                    "hookName": get_hook_name(lifecycle_hook),
                    **pv_res.metadata,
                    **({"state": pv_res.state} if pv_res.state else {}),
                }

        will_invoke_model = bool(norm_mode in {"model", "llm"} and model_available)
        effective_real_model_allowed = bool(
            model_available
            and (not model_resolution.is_remote or server_remote_authorized)  # type: ignore[union-attr]
        )
        requires_confirm_real_model = bool(
            norm_mode in {"model", "llm"}
            and model_resolution is not None
            and model_resolution.is_remote
            and (model_resolution.available or model_error_code == "REMOTE_MODEL_DISABLED")
        )
        will_rebuild = norm_mode != "queue_only"

        preview_record = {
            "schema_version": SCHEMA_VERSION,
            "previewId": preview_id,
            "spaceId": self.store.space_id,
            "workspaceFingerprint": self.store.workspace_fingerprint,
            "createdAt": created_dt.isoformat(),
            "expiresAt": expires_dt.isoformat(),
            "cutoffTime": cutoff_iso,
            "includeSessions": [],
            "partialScope": False,
            "mode": norm_mode,
            "updateDailyIndex": update_daily_index,
            "sourceDigest": source_digest,
            "liveStateDigest": live_state["stateDigest"],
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
                "willRebuildManagedDirect": will_rebuild,
                "willCompleteRebuild": will_rebuild and not blocking_reasons,
                "willEnqueueWorkOrders": True,
                "willTouchProtectedFiles": False,
                "willCreateStandaloneSessionSummaries": False,
                "willUpdateDailyIndexPointersOnly": bool(update_daily_index and will_rebuild),
            },
        }
        atomic_write_json(self._preview_path(preview_id), preview_record)

        can_start = not blocking_reasons
        answer = (
            f"Preview {preview_id} ready for space '{self.store.space_id}': "
            f"{scan_stats['authorizedTurns']} authorized turn(s), "
            f"{len(classification['protected_manifest'])} protected note(s), mode={norm_mode}."
            if can_start
            else f"Preview {preview_id} blocked for space '{self.store.space_id}': {'; '.join(blocking_reasons)}"
        )
        extra_preview_meta: dict[str, Any] = {}
        if lifecycle_preview_meta is not None:
            extra_preview_meta["lifecycle"] = lifecycle_preview_meta
        return self._ok(
            "preview",
            answer,
            workspaceFingerprint=self.store.workspace_fingerprint,
            previewId=preview_id,
            createdAt=preview_record["createdAt"],
            expiresAt=preview_record["expiresAt"],
            sourceDigest=source_digest,
            mode=norm_mode,
            realModelAllowed=effective_real_model_allowed,
            willInvokeRealModel=will_invoke_model,
            requiresConfirmRealModel=requires_confirm_real_model,
            modelAvailable=model_available,
            modelErrorCode=model_error_code,
            model=model_public,
            updateDailyIndex=update_daily_index,
            activeJobId=active_job_id,
            canStart=can_start,
            blockingReasons=blocking_reasons,
            sources=scan_stats,
            protection=preview_record["protectionSummary"],
            impact=preview_record["impact"],
            warnings=warnings,
            **extra_preview_meta,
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
        retain_pending_on_missing_model: bool = True,
        _fail_stage: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_dirs()
        if not preview_id or not isinstance(preview_id, str):
            return self._fail("start", "PREVIEW_REQUIRED", "previewId is required; run action='preview' first")
        if type(confirm_real_model) is not bool:
            return self._fail("start", "INVALID_REQUEST", "confirmRealModel must be an explicit boolean")
        if type(wait) is not bool:
            return self._fail("start", "INVALID_REQUEST", "wait must be an explicit boolean")
        if type(retain_pending_on_missing_model) is not bool:
            return self._fail("start", "INVALID_REQUEST", "retainPendingOnMissingModel must be an explicit boolean")
        if not self.allow_untrusted_modes:
            if synthetic_receipts is not None:
                return self._fail("start", "FORBIDDEN_PARAMETER", "syntheticReceipts is not allowed on public API")
            if extractor is not None:
                return self._fail("start", "FORBIDDEN_PARAMETER", "client-supplied extractor is not allowed on public API")
            if _fail_stage is not None:
                return self._fail("start", "FORBIDDEN_PARAMETER", "_fail_stage is not allowed on public API")

        with self._proc_lock:
            idem = self._load_idempotency()
            existing_job_id = idem["by_preview"].get(preview_id)
            if not existing_job_id and idempotency_key:
                existing_job_id = idem["by_key"].get(str(idempotency_key))
            if existing_job_id:
                existing_job = self._load_job(existing_job_id)
                if existing_job is not None:
                    if existing_job.get("status") in {"failed", "pending_model"}:
                        view = self._public_job_view(existing_job)
                        err_code = view.pop("errorCode", None) or "SHADOW_VALIDATION_FAILED"
                        err_msg = view.pop("error", None) or "re-extraction did not complete"
                        return self._fail(
                            "start",
                            err_code,
                            err_msg,
                            deduplicated=True,
                            **view,
                        )
                    return self._ok(
                        "start",
                        f"Returning existing job {existing_job_id} (deduplicated).",
                        deduplicated=True,
                        **self._public_job_view(existing_job),
                    )

            try:
                preview_path = self._preview_path(preview_id)
            except ValueError as exc:
                return self._fail("start", "PREVIEW_NOT_FOUND", str(exc))
            if not preview_path.is_file():
                return self._fail("start", "PREVIEW_NOT_FOUND", f"preview not found: {preview_id}")

            preview = json.loads(preview_path.read_text(encoding="utf-8"))
            if preview.get("workspaceFingerprint") != self.store.workspace_fingerprint:
                return self._fail("start", "SPACE_MISMATCH", "preview does not belong to current workspace")

            if preview.get("includeSessions") or preview.get("partialScope"):
                return self._fail(
                    "start",
                    "PARTIAL_REBUILD_FORBIDDEN",
                    "partial rebuild previews are forbidden; run a full-space preview",
                    previewId=preview_id,
                    completedRebuild=False,
                    liveStoreUntouched=True,
                )

            now_dt = parse_aware_time(now_iso())
            if now_dt > parse_aware_time(preview["expiresAt"]):
                return self._fail("start", "PREVIEW_EXPIRED", f"preview {preview_id} has expired; run preview again")

            active_id = self._find_active_job_id()
            if active_id:
                return self._fail(
                    "start",
                    "CONFLICT_ACTIVE_JOB",
                    f"re-extraction job {active_id} is already running for this space",
                    activeJobId=active_id,
                )

            mode = str(preview.get("mode") or "model").strip().lower()
            if mode in {"synthetic", "extractor"} and not self.allow_untrusted_modes:
                return self._fail("start", "FORBIDDEN_MODE", f"mode {mode!r} is disabled on public API")

            with self.store.mutation_lock():
                live_turns, live_scan_stats = self.store.scan_authorized_turns(
                    include_sessions=None,
                    cutoff_time=preview["cutoffTime"],
                )
                live_state = self._capture_live_workspace_state()
                live_digest = self._compute_full_source_digest(
                    live_turns,
                    live_state,
                    mode=mode,
                    update_daily_index=bool(preview.get("updateDailyIndex", True)),
                )

            if len(live_turns) == 0 or int(preview.get("sources", {}).get("authorizedTurns", 0)) == 0:
                return self._fail(
                    "start",
                    "NO_AUTHORIZED_TURNS",
                    "0 authorized turns in current space; refusing empty rebuild to protect existing summaries",
                    previewId=preview_id,
                    mode=mode,
                    completedRebuild=False,
                    liveStoreUntouched=True,
                    sources=live_scan_stats,
                )

            if live_digest != preview["sourceDigest"]:
                return self._fail(
                    "start",
                    "PREVIEW_STALE",
                    "authorized sources, summaries, or protected files changed since preview; please preview again",
                    previewId=preview_id,
                    completedRebuild=False,
                    liveStoreUntouched=True,
                )

            # Fail-closed model & remote-confirmation check BEFORE launching job!
            effective_extractor = extractor
            if mode in {"model", "llm"} and effective_extractor is None:
                resolution = self._inspect_model()
                server_remote_authorized = self._is_remote_model_authorized()
                if resolution is None or not resolution.available:
                    err_code = (resolution.error_code if resolution is not None else None) or "MODEL_UNCONFIGURED"
                    err_msg = (
                        resolution.reason
                        if resolution is not None
                        else "no authorized model configured for re-extraction"
                    )
                    should_retain_pending = bool(
                        retain_pending_on_missing_model and err_code in {"MODEL_UNCONFIGURED", "HOST_MODEL_UNBOUND"}
                    )
                    pending = (
                        self._enqueue_recoverable_orders(live_turns, request_id=preview_id)
                        if should_retain_pending
                        else []
                    )
                    return self._fail(
                        "start",
                        err_code,
                        err_msg,
                        previewId=preview_id,
                        mode=mode,
                        status="pending_model" if pending else "failed",
                        completedRebuild=False,
                        recoverable=True,
                        liveStoreUntouched=True,
                        pendingOrdersCount=len(pending),
                        model=resolution.to_public_dict() if resolution is not None else None,
                    )
                if resolution.is_remote:
                    if not server_remote_authorized:
                        return self._fail(
                            "start",
                            "REMOTE_MODEL_DISABLED",
                            "remote model re-extraction is not authorized on server",
                            previewId=preview_id,
                            mode=mode,
                            completedRebuild=False,
                            liveStoreUntouched=True,
                            model=resolution.to_public_dict(),
                        )
                    if confirm_real_model is not True:
                        return self._fail(
                            "start",
                            "REAL_MODEL_DISABLED",
                            "remote model re-extraction requires explicit boolean confirmRealModel=true in start",
                            previewId=preview_id,
                            mode=mode,
                            completedRebuild=False,
                            liveStoreUntouched=True,
                            model=resolution.to_public_dict(),
                        )

            job_id = f"job_{uuid4().hex[:24]}"
            if mode in {"model", "llm"} and effective_extractor is None and callable(self.extractor_factory):
                effective_extractor = self.extractor_factory(job_id)

            started_at = now_iso()
            total_turns = int(preview["sources"]["authorizedTurns"])
            total_sessions = int(preview["sources"]["sessionFiles"])
            job = {
                "schema_version": SCHEMA_VERSION,
                "jobId": job_id,
                "previewId": preview_id,
                "spaceId": self.store.space_id,
                "mode": mode,
                "willInvokeRealModel": bool(mode in {"model", "llm"}),
                "status": "queued",
                "stage": "queued",
                "completedRebuild": False,
                "recoverable": False,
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
                "postSwapStateDigest": None,
                "indexRefreshed": None,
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

            if wait or mode == "queue_only":
                self._active_job_id = job_id
                try:
                    self._execute_job(
                        job_id,
                        preview,
                        synthetic_receipts=synthetic_receipts,
                        extractor=effective_extractor,
                        _fail_stage=_fail_stage,
                    )
                finally:
                    self._active_job_id = None
                final_job = self._load_job(job_id) or job
                if final_job["status"] != "completed":
                    view = self._public_job_view(final_job)
                    err_code = view.pop("errorCode", None) or "SHADOW_VALIDATION_FAILED"
                    err_msg = view.pop("error", None) or "re-extraction did not complete"
                    return self._fail(
                        "start",
                        err_code,
                        err_msg,
                        deduplicated=False,
                        **view,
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
                    "extractor": effective_extractor,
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

    def _public_job_view(self, job: dict[str, Any]) -> dict[str, Any]:
        base = super()._public_job_view(job)
        status = str(job.get("status") or "")
        base["completedRebuild"] = bool(job.get("completedRebuild", False) and status == "completed")
        base["recoverable"] = bool(job.get("recoverable", False))
        if job.get("indexRefreshed") is not None:
            base["indexRefreshed"] = bool(job["indexRefreshed"])
        if job.get("lifecycle") is not None:
            base["lifecycle"] = job["lifecycle"]
        if job.get("lifecycleRollback") is not None:
            base["lifecycleRollback"] = job["lifecycleRollback"]
        progress = dict(base.get("progress") or {})
        if status != "completed" and int(progress.get("percent", 0)) >= 100:
            progress["percent"] = 99
        base["progress"] = progress
        return base

    def _mark_job_failed(self, job: dict[str, Any], error_code: str, error: str) -> None:
        job["status"] = "failed"
        job["stage"] = "failed"
        job["completedRebuild"] = False
        job["errorCode"] = error_code
        job["error"] = error
        job["rollbackAvailable"] = False
        progress = job.get("progress")
        if isinstance(progress, dict) and int(progress.get("percent", 0)) >= 100:
            progress["percent"] = 99
        counts = job.get("counts")
        if isinstance(counts, dict):
            counts["committedRecords"] = 0
            counts["createdSummaryFiles"] = 0
            counts["dailyIndexesUpdated"] = 0
        job["finishedAt"] = now_iso()
        self._save_job(job)

    # ---- Job Execution: Shadow -> Validate -> Re-check -> Backup -> Swap --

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
        lifecycle_hook = self._resolve_lifecycle_hook()
        lifecycle_prepared = False
        lifecycle_committed = False
        lifecycle_aborted = False
        lifecycle_prepared_state: dict[str, Any] = {}
        lifecycle_backup_state: dict[str, Any] = {}
        lifecycle_abort_ctx: ReextractLifecycleContext | None = None

        def _abort_lifecycle_once(reason: str, *, ctx: ReextractLifecycleContext | None = None) -> None:
            nonlocal lifecycle_aborted
            if lifecycle_hook is None or lifecycle_aborted or lifecycle_committed or not lifecycle_prepared:
                return
            lifecycle_aborted = True
            base_ctx = ctx or lifecycle_abort_ctx
            if base_ctx is None:
                return
            abort_ctx = ReextractLifecycleContext(
                space_id=base_ctx.space_id,
                workspace_dir=base_ctx.workspace_dir,
                mode=base_ctx.mode,
                preview_id=base_ctx.preview_id,
                job_id=base_ctx.job_id,
                backup_id=base_ctx.backup_id,
                shadow_workspace_dir=base_ctx.shadow_workspace_dir,
                backup_dir=base_ctx.backup_dir,
                source_digest=base_ctx.source_digest,
                live_state_digest=base_ctx.live_state_digest,
                authorized_turns=base_ctx.authorized_turns,
                managed_before=base_ctx.managed_before,
                protected_manifest=base_ctx.protected_manifest,
                daily_index_before=base_ctx.daily_index_before,
                created_summary_paths=base_ctx.created_summary_paths,
                swap_plan=base_ctx.swap_plan,
                prepared_state=lifecycle_prepared_state,
                backup_state=lifecycle_backup_state,
                committed_state=base_ctx.committed_state,
                reason=reason,
            )
            self._invoke_lifecycle_abort(lifecycle_hook, abort_ctx)

        try:
            with _exclusive_file_lock(self.lock_file):
                mode = str(preview["mode"])
                update_daily_index = bool(preview.get("updateDailyIndex", True))
                cutoff_time = str(preview["cutoffTime"])
                protected_manifest: dict[str, str] = dict(preview["protectedManifest"])
                managed_before: dict[str, str] = dict(preview["managedDirectManifest"])
                daily_index_before: dict[str, str] = dict(preview["dailyIndexManifest"])
                expected_live_state_digest = str(preview.get("liveStateDigest") or "")

                if preview.get("includeSessions") or preview.get("partialScope"):
                    self._mark_job_failed(
                        job,
                        "PARTIAL_REBUILD_FORBIDDEN",
                        "partial session or cutoff rebuild is forbidden",
                    )
                    return

                job["status"] = "running"
                job["stage"] = "preparing"
                job["progress"]["percent"] = 10
                self._save_job(job)

                # Critical section #1: verify snapshot & copy read-only inputs under workspace_mutation_lock.
                with self.store.mutation_lock():
                    turns, scan_stats = self.store.scan_authorized_turns(
                        include_sessions=None,
                        cutoff_time=cutoff_time,
                    )
                    if len(turns) == 0:
                        self._mark_job_failed(
                            job,
                            "NO_AUTHORIZED_TURNS",
                            "0 authorized turns in current space; refusing empty rebuild",
                        )
                        return

                    live_state = self._capture_live_workspace_state()
                    live_digest = self._compute_full_source_digest(
                        turns,
                        live_state,
                        mode=mode,
                        update_daily_index=update_daily_index,
                    )
                    if live_digest != preview["sourceDigest"]:
                        self._mark_job_failed(
                            job,
                            "PREVIEW_STALE",
                            "workspace sources, summaries, or protected files changed before shadow build",
                        )
                        return

                    if not expected_live_state_digest:
                        expected_live_state_digest = live_state["stateDigest"]

                    # Special honest handling for queue_only: NEVER claim completed!
                    if mode == "queue_only":
                        enqueued = self._enqueue_recoverable_orders(turns, request_id=job_id)
                        job["status"] = "pending_model"
                        job["stage"] = "awaiting_model"
                        job["completedRebuild"] = False
                        job["recoverable"] = True
                        job["rollbackAvailable"] = False
                        job["errorCode"] = "QUEUE_ONLY_INCOMPLETE"
                        job["error"] = (
                            f"Enqueued {len(enqueued)} pending work order(s), but summary rebuild did NOT run; "
                            "an authorized model is required to complete re-extraction."
                        )
                        job["progress"]["processedTurns"] = 0
                        job["progress"]["percent"] = 0
                        job["counts"] = {
                            "authorizedTurns": scan_stats["authorizedTurns"],
                            "queuedOrders": len(enqueued),
                            "committedRecords": 0,
                            "createdSummaryFiles": 0,
                            "protectedFilesPreserved": len(protected_manifest),
                            "revokedTurnsSkipped": scan_stats["revokedTurns"],
                            "dailyIndexesUpdated": 0,
                        }
                        job["finishedAt"] = now_iso()
                        self._save_job(job)
                        return

                    if shadow_root.exists():
                        shutil.rmtree(shadow_root)
                    shadow_ws.mkdir(parents=True, exist_ok=True)

                    shadow_store = RemeDirectMemoryStore(
                        shadow_ws,
                        space_id=self.store.space_id,
                        session_dir=self.store.session_dir,
                        daily_dir=self.store.daily_dir,
                        digest_dir=self.store.digest_dir,
                        metadata_dir=self.store.metadata_dir,
                        direct_subdir=self.store.direct_subdir,
                        timezone_name=self.store.timezone_name,
                    )
                    shadow_store.ensure_dirs()
                    shadow_queue = DirectWorkQueue(shadow_store)
                    shadow_queue.ensure_dirs()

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

                # Stage 2: shadow_build runs OUTSIDE workspace_mutation_lock so concurrent auto_memory / revoke
                # are never blocked or deadlocked; any concurrent mutation is caught atomically before swap!
                job["stage"] = "shadow_build"
                job["progress"]["percent"] = 20
                self._save_job(job)

                if _fail_stage == "shadow_build":
                    raise RuntimeError("injected shadow_build failure")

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
                    elif mode in {"model", "extractor", "llm"} and callable(extractor):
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

                daily_updates: list[dict[str, Any]] = []
                if update_daily_index:
                    all_days = set(touched_days)
                    for rel_idx in daily_index_before:
                        all_days.add(Path(rel_idx).stem)
                    for day in sorted(all_days):
                        upd = shadow_store.refresh_daily_index_long_term_only(day)
                        if "error" in upd:
                            raise ValueError(f"shadow daily index refresh failed for {day}: {upd['error']}")
                        daily_updates.append(upd)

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

                # Optional trusted server-side lifecycle shadow build (e.g. shadow vector migration/index).
                # Runs OUTSIDE workspace_mutation_lock so concurrent live writes are not deadlocked;
                # any build failure blocks switching BEFORE touching live files!
                if lifecycle_hook is not None:
                    job["stage"] = "shadow_lifecycle_prepare"
                    job["progress"]["percent"] = 80
                    self._save_job(job)

                    prep_ctx = ReextractLifecycleContext(
                        space_id=self.store.space_id,
                        workspace_dir=self.store.workspace_dir,
                        mode=mode,
                        preview_id=str(preview.get("previewId") or ""),
                        job_id=job_id,
                        shadow_workspace_dir=shadow_ws,
                        source_digest=str(preview.get("sourceDigest") or ""),
                        live_state_digest=expected_live_state_digest,
                        authorized_turns=int(scan_stats["authorizedTurns"]),
                        managed_before=dict(managed_before),
                        protected_manifest=dict(protected_manifest),
                        daily_index_before=dict(daily_index_before),
                        created_summary_paths=tuple(created_summary_paths),
                    )
                    lifecycle_abort_ctx = prep_ctx
                    lifecycle_prepared = True
                    prep_res = self._invoke_lifecycle_stage(
                        lifecycle_hook,
                        "prepare_shadow",
                        prep_ctx,
                        default_error_code="LIFECYCLE_BUILD_FAILED",
                    )
                    if not prep_res.ok:
                        _abort_lifecycle_once(prep_res.error_code or "LIFECYCLE_BUILD_FAILED", ctx=prep_ctx)
                        self._mark_job_failed(
                            job,
                            prep_res.error_code or "LIFECYCLE_BUILD_FAILED",
                            prep_res.error or "reextract lifecycle shadow build failed; swap blocked",
                        )
                        return
                    lifecycle_prepared_state = dict(prep_res.state)

                # Critical section #2: atomically re-verify live workspace state -> backup -> swap -> record post-swap state!
                with self.store.mutation_lock():
                    for rel_prot, expected_sha in protected_manifest.items():
                        live_p = safe_resolve_under(self.store.workspace_dir, rel_prot)
                        if not live_p.is_file() or sha_file(live_p) != expected_sha:
                            _abort_lifecycle_once("PROTECTED_FILE_CONFLICT")
                            self._mark_job_failed(
                                job,
                                "PROTECTED_FILE_CONFLICT",
                                f"protected file changed concurrently before swap: {rel_prot}",
                            )
                            return

                    pre_swap_state = self._capture_live_workspace_state()
                    if pre_swap_state["stateDigest"] != expected_live_state_digest:
                        _abort_lifecycle_once("CONCURRENT_WRITE_CONFLICT")
                        self._mark_job_failed(
                            job,
                            "CONCURRENT_WRITE_CONFLICT",
                            "workspace changed concurrently during shadow build (new transcript, summary, or revocation detected); "
                            "swap aborted to preserve new data",
                        )
                        return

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

                    backup_dir = self._backup_dir(backup_id)
                    if lifecycle_hook is not None:
                        bak_ctx = ReextractLifecycleContext(
                            space_id=self.store.space_id,
                            workspace_dir=self.store.workspace_dir,
                            mode=mode,
                            preview_id=str(preview.get("previewId") or ""),
                            job_id=job_id,
                            backup_id=backup_id,
                            shadow_workspace_dir=shadow_ws,
                            backup_dir=backup_dir,
                            source_digest=str(preview.get("sourceDigest") or ""),
                            live_state_digest=expected_live_state_digest,
                            authorized_turns=int(scan_stats["authorizedTurns"]),
                            managed_before=dict(managed_before),
                            protected_manifest=dict(protected_manifest),
                            daily_index_before=dict(daily_index_before),
                            created_summary_paths=tuple(created_summary_paths),
                            swap_plan=dict(swap_plan),
                            prepared_state=dict(lifecycle_prepared_state),
                        )
                        lifecycle_abort_ctx = bak_ctx
                        bak_res = self._invoke_lifecycle_stage(
                            lifecycle_hook,
                            "prepare_backup",
                            bak_ctx,
                            default_error_code="LIFECYCLE_BACKUP_FAILED",
                        )
                        if not bak_res.ok:
                            _abort_lifecycle_once(bak_res.error_code or "LIFECYCLE_BACKUP_FAILED", ctx=bak_ctx)
                            self._mark_job_failed(
                                job,
                                bak_res.error_code or "LIFECYCLE_BACKUP_FAILED",
                                bak_res.error or "reextract lifecycle backup failed; swap blocked",
                            )
                            return
                        lifecycle_backup_state = dict(bak_res.state)

                    job["stage"] = "swap"
                    job["progress"]["percent"] = 92
                    self._save_job(job)

                    try:
                        self._apply_swap(shadow_ws, swap_plan, _fail_stage=_fail_stage)
                    except Exception as exc:
                        self._restore_backup_unlocked(backup_id)
                        _abort_lifecycle_once("SWAP_FAILED_ROLLED_BACK")
                        self._mark_job_failed(
                            job,
                            "SWAP_FAILED_ROLLED_BACK",
                            f"swap failed and live workspace was automatically rolled back: {exc}",
                        )
                        return

                    lifecycle_record: dict[str, Any] | None = None
                    if lifecycle_hook is not None:
                        commit_ctx = ReextractLifecycleContext(
                            space_id=self.store.space_id,
                            workspace_dir=self.store.workspace_dir,
                            mode=mode,
                            preview_id=str(preview.get("previewId") or ""),
                            job_id=job_id,
                            backup_id=backup_id,
                            shadow_workspace_dir=shadow_ws,
                            backup_dir=backup_dir,
                            source_digest=str(preview.get("sourceDigest") or ""),
                            live_state_digest=expected_live_state_digest,
                            authorized_turns=int(scan_stats["authorizedTurns"]),
                            managed_before=dict(managed_before),
                            protected_manifest=dict(protected_manifest),
                            daily_index_before=dict(daily_index_before),
                            created_summary_paths=tuple(created_summary_paths),
                            swap_plan=dict(swap_plan),
                            prepared_state=dict(lifecycle_prepared_state),
                            backup_state=dict(lifecycle_backup_state),
                        )
                        lifecycle_abort_ctx = commit_ctx
                        commit_res = self._invoke_lifecycle_stage(
                            lifecycle_hook,
                            "commit_swap",
                            commit_ctx,
                            default_error_code="LIFECYCLE_SWAP_FAILED",
                        )
                        if not commit_res.ok:
                            # Atomically roll back BOTH Markdown swap and any partial vector swap!
                            self._restore_backup_unlocked(backup_id)
                            rb_ctx = ReextractLifecycleContext(
                                space_id=commit_ctx.space_id,
                                workspace_dir=commit_ctx.workspace_dir,
                                mode=commit_ctx.mode,
                                preview_id=commit_ctx.preview_id,
                                job_id=commit_ctx.job_id,
                                backup_id=commit_ctx.backup_id,
                                shadow_workspace_dir=commit_ctx.shadow_workspace_dir,
                                backup_dir=commit_ctx.backup_dir,
                                source_digest=commit_ctx.source_digest,
                                live_state_digest=commit_ctx.live_state_digest,
                                authorized_turns=commit_ctx.authorized_turns,
                                managed_before=commit_ctx.managed_before,
                                protected_manifest=commit_ctx.protected_manifest,
                                daily_index_before=commit_ctx.daily_index_before,
                                created_summary_paths=commit_ctx.created_summary_paths,
                                swap_plan=commit_ctx.swap_plan,
                                prepared_state=dict(lifecycle_prepared_state),
                                backup_state=dict(lifecycle_backup_state),
                                committed_state=dict(commit_res.state),
                                reason=commit_res.error_code or "LIFECYCLE_SWAP_FAILED",
                            )
                            self._invoke_lifecycle_stage(
                                lifecycle_hook,
                                "on_rollback",
                                rb_ctx,
                                default_error_code="LIFECYCLE_ROLLBACK_FAILED",
                            )
                            _abort_lifecycle_once(commit_res.error_code or "LIFECYCLE_SWAP_FAILED", ctx=rb_ctx)
                            self._mark_job_failed(
                                job,
                                commit_res.error_code or "SWAP_FAILED_ROLLED_BACK",
                                f"lifecycle cutover failed and live workspace was automatically rolled back: {commit_res.error}",
                            )
                            return
                        lifecycle_committed = True
                        lifecycle_record = {
                            "hookName": get_hook_name(lifecycle_hook),
                            "hasCommittedSwap": True,
                            "prepared": dict(lifecycle_prepared_state),
                            "backup": dict(lifecycle_backup_state),
                            "committed": dict(commit_res.state),
                        }

                    # Snapshot exact post-swap state while STILL holding workspace_mutation_lock so
                    # rollback can detect any later auto_memory / transcript / revocation writes!
                    post_swap_state = self._capture_live_workspace_state()
                    bak_manifest_path = backup_dir / "manifest.json"
                    bak_manifest = json.loads(bak_manifest_path.read_text(encoding="utf-8"))
                    bak_manifest["postSwapStateDigest"] = post_swap_state["stateDigest"]
                    if lifecycle_record is not None:
                        bak_manifest["lifecycle"] = lifecycle_record
                        job["lifecycle"] = lifecycle_record
                    atomic_write_json(bak_manifest_path, bak_manifest)
                    job["postSwapStateDigest"] = post_swap_state["stateDigest"]

                job["stage"] = "reindex"
                job["progress"]["percent"] = 97
                self._save_job(job)
                index_refreshed = True
                if callable(self.on_reindex):
                    try:
                        self.on_reindex()
                    except Exception:
                        index_refreshed = False

                job["status"] = "completed"
                job["stage"] = "completed"
                job["completedRebuild"] = True
                job["recoverable"] = False
                job["indexRefreshed"] = index_refreshed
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
        except ModelAdapterError as exc:
            self._mark_job_failed(job, exc.error_code, str(exc))
        except Exception as exc:
            self._mark_job_failed(job, "SHADOW_VALIDATION_FAILED", str(exc))
        finally:
            _abort_lifecycle_once(str(job.get("errorCode") or "EXECUTION_ABORTED"))
            try:
                if shadow_root.exists():
                    shutil.rmtree(shadow_root)
            except OSError:
                pass

    # ---- Internal Non-Exposed Backup Storage & Dual-Format Rollback ------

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
        """Persist pre-swap backup using opaque zlib-compressed ``.bakblob`` files.

        Never writes raw ``.md`` / ``.txt`` / ``.yaml`` user-note copies under
        ``backups/<backupId>/files/``, preventing panels, directory scanners, or
        external file tools from misidentifying backup snapshots as live user notes.
        """
        del daily_index_before
        backup_id = f"bak_{uuid4().hex[:24]}"
        bak_dir = self._backup_dir(backup_id)
        bak_blobs_dir = bak_dir / "blobs"
        bak_blobs_dir.mkdir(parents=True, exist_ok=True)

        write_files: list[str] = []
        remove_files: list[str] = []

        # Queue files are always swapped cleanly from shadow.
        queue_rel_prefix = f"{self.store.metadata_dir}/direct_memory/queue"
        live_queue_files = _walk_workspace_files(self.store.workspace_dir, queue_rel_prefix)
        shadow_queue_files = _walk_workspace_files(shadow_ws, queue_rel_prefix)
        write_files.extend(shadow_queue_files)
        remove_files.extend(sorted(set(live_queue_files) - set(shadow_queue_files)))

        if mode != "queue_only":
            shadow_direct = _walk_workspace_files(shadow_ws, f"{self.store.digest_dir}/{self.store.direct_subdir}")
            write_files.extend(shadow_direct)
            remove_files.extend(sorted(set(managed_before.keys()) - set(shadow_direct)))

            rel_relations = normalize_rel_path(f"{self.store.metadata_dir}/direct_memory/relations.json")
            if safe_resolve_under(shadow_ws, rel_relations).is_file():
                write_files.append(rel_relations)

            for rel in _walk_workspace_files(shadow_ws, self.store.daily_dir):
                parts = rel.split("/")
                if len(parts) == 2 and _DAILY_INDEX_RE.match(parts[1]):
                    write_files.append(rel)

        # Double-guard: NEVER allow any protected/handwritten file in write_files or remove_files!
        write_files = sorted(set(write_files))
        remove_files = sorted(set(remove_files))
        if (set(write_files) | set(remove_files)) & set(protected_manifest.keys()):
            raise PermissionError("swap plan attempted to touch a protected file")

        all_affected = sorted(set(write_files) | set(remove_files))
        backed_up: list[dict[str, Any]] = []
        created_new: list[str] = []

        for rel in all_affected:
            live_path = safe_resolve_under(self.store.workspace_dir, rel)
            if live_path.is_symlink():
                raise PermissionError(f"refusing to back up symlinked workspace file: {rel}")
            if live_path.is_file():
                raw_bytes = live_path.read_bytes()
                raw_sha = _sha256_bytes(raw_bytes)
                blob_bytes = zlib.compress(raw_bytes, level=6)
                blob_sha = _sha256_bytes(blob_bytes)
                blob_rel = f"blobs/{raw_sha}{BACKUP_BLOB_SUFFIX}"
                blob_dst = safe_resolve_under(bak_dir, blob_rel)
                if not blob_dst.is_file():
                    _write_bytes_atomic(blob_dst, blob_bytes)
                backed_up.append(
                    {
                        "path": rel,
                        "sha256": raw_sha,
                        "size": len(raw_bytes),
                        "blob": blob_rel,
                        "blobSha256": blob_sha,
                        "encoding": BACKUP_BLOB_ENCODING_ZLIB,
                    }
                )
            else:
                created_new.append(rel)

        swap_plan = {"write_files": write_files, "remove_files": remove_files}
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "backupFormat": BACKUP_FORMAT_INTERNAL_BLOB_V2,
            "blobCompression": BACKUP_BLOB_ENCODING_ZLIB,
            "backupId": backup_id,
            "jobId": job_id,
            "spaceId": self.store.space_id,
            "mode": mode,
            "createdAt": now_iso(),
            "backedUpFiles": backed_up,
            "createdFiles": created_new,
            "protectedManifest": protected_manifest,
            "swapPlan": swap_plan,
        }
        atomic_write_json(bak_dir / "manifest.json", manifest)
        return backup_id, swap_plan

    def _restore_backup_unlocked(self, backup_id: str) -> dict[str, Any]:
        """Verify and restore either ``internal_blob_v2`` or legacy ``files/`` backups atomically."""
        bak_dir = self._backup_dir(backup_id)
        manifest_path = bak_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"backup manifest not found: {backup_id}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"invalid backup manifest format: {backup_id}")

        backup_format = str(manifest.get("backupFormat") or "").strip()
        bak_files_dir = bak_dir / "files"
        protected_manifest = manifest.get("protectedManifest")
        if not isinstance(protected_manifest, dict):
            protected_manifest = {}
        protected_set = {normalize_rel_path(str(k)) for k in protected_manifest.keys()}

        # 1. Verify ALL createdFiles and backedUpFiles BEFORE mutating any live workspace file.
        created_targets: list[Path] = []
        for raw_rel in manifest.get("createdFiles", []):
            rel = normalize_rel_path(str(raw_rel))
            if rel in protected_set:
                raise PermissionError(f"refusing to delete protected file during rollback: {rel}")
            target = safe_resolve_under(self.store.workspace_dir, rel)
            if target.is_symlink():
                raise PermissionError(f"refusing to remove symlinked workspace file during rollback: {rel}")
            created_targets.append(target)

        verified_restores: list[tuple[Path, bytes]] = []
        for item in manifest.get("backedUpFiles", []):
            if not isinstance(item, dict) or "path" not in item or "sha256" not in item:
                raise ValueError(f"malformed backup entry in {backup_id}")
            rel = normalize_rel_path(str(item["path"]))
            if rel in protected_set:
                raise PermissionError(f"refusing to overwrite protected file during rollback: {rel}")
            dst = safe_resolve_under(self.store.workspace_dir, rel)
            if dst.is_symlink():
                raise PermissionError(f"refusing to overwrite symlinked workspace file during rollback: {rel}")

            expected_sha = str(item["sha256"])
            use_blob = ("blob" in item) or (backup_format == BACKUP_FORMAT_INTERNAL_BLOB_V2)
            if use_blob:
                raw_blob = item.get("blob")
                if not isinstance(raw_blob, str) or not raw_blob.strip():
                    raise ValueError(f"missing backup blob reference for {rel}")
                blob_rel = normalize_rel_path(raw_blob)
                if not blob_rel.startswith("blobs/"):
                    raise ValueError(f"invalid backup blob path for {rel}: {blob_rel}")
                blob_path = safe_resolve_under(bak_dir, blob_rel)
                if blob_path.is_symlink() or not blob_path.is_file():
                    raise ValueError(f"missing or invalid backup blob for {rel}")
                blob_bytes = blob_path.read_bytes()
                expected_blob_sha = item.get("blobSha256")
                if expected_blob_sha is not None and _sha256_bytes(blob_bytes) != str(expected_blob_sha):
                    raise ValueError(f"backup blob checksum mismatch for {rel}")
                encoding = str(item.get("encoding") or manifest.get("blobCompression") or BACKUP_BLOB_ENCODING_ZLIB)
                if encoding == BACKUP_BLOB_ENCODING_ZLIB:
                    try:
                        raw_bytes = zlib.decompress(blob_bytes)
                    except zlib.error as exc:
                        raise ValueError(f"corrupted compressed backup blob for {rel}: {exc}") from exc
                elif encoding == "raw":
                    raw_bytes = blob_bytes
                else:
                    raise ValueError(f"unsupported backup blob encoding {encoding!r} for {rel}")
            else:
                # Backward compatibility for pre-v2 backups stored under backups/<backupId>/files/<rel>.
                src = safe_resolve_under(bak_files_dir, rel)
                if src.is_symlink() or not src.is_file():
                    raise ValueError(f"backup checksum mismatch for {rel}")
                raw_bytes = src.read_bytes()

            if _sha256_bytes(raw_bytes) != expected_sha:
                raise ValueError(f"backup checksum mismatch for {rel}")
            if "size" in item and len(raw_bytes) != int(item["size"]):
                raise ValueError(f"backup size mismatch for {rel}")
            verified_restores.append((dst, raw_bytes))

        # 2. Remove files newly created by the job.
        removed_count = 0
        for target in created_targets:
            if target.is_file():
                target.unlink()
                removed_count += 1

        # 3. Restore all backed-up files atomically, byte-for-byte.
        restored_count = 0
        for dst, raw_bytes in verified_restores:
            _write_bytes_atomic(dst, raw_bytes)
            restored_count += 1

        # 4. Verify protected/handwritten files remain byte-identical.
        protected_verified = 0
        for rel_prot, expected_sha in protected_manifest.items():
            live_p = safe_resolve_under(self.store.workspace_dir, normalize_rel_path(str(rel_prot)))
            if live_p.is_file() and not live_p.is_symlink() and sha_file(live_p) == expected_sha:
                protected_verified += 1

        return {
            "backupId": backup_id,
            "restoredFiles": restored_count,
            "removedNewFiles": removed_count,
            "protectedFilesVerified": protected_verified,
        }

    # ---- Action 4: rollback (with post-swap mutation conflict protection) -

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
            lifecycle_hook = self._resolve_lifecycle_hook()
            lifecycle_rb_meta: dict[str, Any] | None = None
            try:
                with _exclusive_file_lock(self.lock_file):
                    with self.store.mutation_lock():
                        backup_dir = self._backup_dir(resolved_backup_id)
                        bak_manifest_path = backup_dir / "manifest.json"
                        if not bak_manifest_path.is_file():
                            raise FileNotFoundError(f"backup manifest not found: {resolved_backup_id}")
                        bak_manifest = json.loads(bak_manifest_path.read_text(encoding="utf-8"))
                        expected_post_swap = bak_manifest.get("postSwapStateDigest") or (
                            job.get("postSwapStateDigest") if job is not None else None
                        )
                        if expected_post_swap:
                            current_state = self._capture_live_workspace_state()
                            if current_state["stateDigest"] != expected_post_swap:
                                return self._fail(
                                    "rollback",
                                    "ROLLBACK_CONFLICT_NEW_DATA",
                                    "cannot rollback because newer transcripts, summaries, or revocations were written "
                                    "after this rebuild completed; rollback aborted to preserve new data",
                                    jobId=job["jobId"] if job else None,
                                    backupId=resolved_backup_id,
                                    liveStoreUntouched=True,
                                )

                        lifecycle_manifest = (
                            bak_manifest.get("lifecycle")
                            if isinstance(bak_manifest.get("lifecycle"), dict)
                            else None
                        )
                        if (
                            lifecycle_manifest is not None
                            and lifecycle_manifest.get("hasCommittedSwap")
                            and lifecycle_hook is None
                        ):
                            return self._fail(
                                "rollback",
                                "LIFECYCLE_HOOK_MISSING",
                                "cannot rollback because this rebuild committed linked lifecycle state "
                                f"({lifecycle_manifest.get('hookName') or 'unknown'}) and no lifecycle hook is registered",
                                jobId=job["jobId"] if job else None,
                                backupId=resolved_backup_id,
                                liveStoreUntouched=True,
                            )

                        rb_ctx: ReextractLifecycleContext | None = None
                        if lifecycle_hook is not None and (
                            lifecycle_manifest is not None
                            or callable(getattr(lifecycle_hook, "pre_rollback", None))
                            or callable(getattr(lifecycle_hook, "on_rollback", None))
                        ):
                            rb_ctx = ReextractLifecycleContext(
                                space_id=self.store.space_id,
                                workspace_dir=self.store.workspace_dir,
                                mode=str((job or {}).get("mode") or bak_manifest.get("mode") or "model"),
                                preview_id=str((job or {}).get("previewId") or "") or None,
                                job_id=str((job or {}).get("jobId") or bak_manifest.get("jobId") or "") or None,
                                backup_id=resolved_backup_id,
                                backup_dir=backup_dir,
                                swap_plan=dict(bak_manifest.get("swapPlan") or {}),
                                prepared_state=dict((lifecycle_manifest or {}).get("prepared") or {}),
                                backup_state=dict((lifecycle_manifest or {}).get("backup") or {}),
                                committed_state=dict((lifecycle_manifest or {}).get("committed") or {}),
                                reason="explicit_rollback",
                            )
                            pre_rb = self._invoke_lifecycle_stage(
                                lifecycle_hook,
                                "pre_rollback",
                                rb_ctx,
                                default_error_code="LIFECYCLE_ROLLBACK_BLOCKED",
                            )
                            if not pre_rb.ok:
                                return self._fail(
                                    "rollback",
                                    pre_rb.error_code or "LIFECYCLE_ROLLBACK_BLOCKED",
                                    pre_rb.error or "rollback blocked by lifecycle hook pre_rollback",
                                    jobId=job["jobId"] if job else None,
                                    backupId=resolved_backup_id,
                                    liveStoreUntouched=True,
                                )

                        restored = self._restore_backup_unlocked(resolved_backup_id)

                        if lifecycle_hook is not None and rb_ctx is not None:
                            rb_res = self._invoke_lifecycle_stage(
                                lifecycle_hook,
                                "on_rollback",
                                rb_ctx,
                                default_error_code="LIFECYCLE_ROLLBACK_FAILED",
                            )
                            if not rb_res.ok:
                                return self._fail(
                                    "rollback",
                                    rb_res.error_code or "LIFECYCLE_ROLLBACK_FAILED",
                                    rb_res.error or "linked lifecycle rollback failed after markdown restore",
                                    jobId=job["jobId"] if job else None,
                                    backupId=resolved_backup_id,
                                    restoredFiles=restored["restoredFiles"],
                                    removedNewFiles=restored["removedNewFiles"],
                                )
                            if lifecycle_manifest is not None or rb_res.state or rb_res.metadata:
                                lifecycle_rb_meta = {
                                    "hookName": get_hook_name(lifecycle_hook),
                                    "rolledBack": True,
                                    **rb_res.metadata,
                                    **({"state": rb_res.state} if rb_res.state else {}),
                                }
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
                job["completedRebuild"] = False
                job["rollbackAvailable"] = False
                job["rolledBackAt"] = rolled_at
                if lifecycle_rb_meta is not None:
                    job["lifecycleRollback"] = lifecycle_rb_meta
                self._save_job(job)

            extra_rb_meta: dict[str, Any] = {}
            if lifecycle_rb_meta is not None:
                extra_rb_meta["lifecycleRollback"] = lifecycle_rb_meta
            return self._ok(
                "rollback",
                (
                    f"Rolled back backup {resolved_backup_id}: restored {restored['restoredFiles']} file(s), "
                    f"removed {restored['removedNewFiles']} new file(s)."
                ),
                jobId=job["jobId"] if job else None,
                backupId=resolved_backup_id,
                status="rolled_back",
                completedRebuild=False,
                restoredFiles=restored["restoredFiles"],
                removedNewFiles=restored["removedNewFiles"],
                protectedFilesVerified=restored["protectedFilesVerified"],
                rolledBackAt=rolled_at,
                **extra_rb_meta,
            )
