"""Native ReMe 3.4.1 BaseStep implementations wired into the default startup chain.

Registered automatically when ``reme`` is imported (via ``reme.steps.evolve``):
- ``direct_auto_memory_step``: default ``auto_memory`` / ``direct_auto_memory`` step
- ``direct_dream_step``: default ``auto_dream`` / ``dream_cron`` step (legacy dream disabled)
- ``direct_daily_reindex_step``: default ``daily_reindex`` step (long-term pointers only)
- ``direct_reextract_step``: ``direct_reextract`` (preview / start / status / rollback)
- ``direct_queue_step``: ``direct_queue`` (stats / list / inspect / revoke / retry_pending / capability)

Public API security guardrails:
- Strict request-key allowlists on every step reject client-supplied ``synthetic``,
  ``extractor``, ``receipts``, ``syntheticReceipts``, ``submit_receipt``, fake models,
  workspace/path overrides, or server-policy overrides.
- Remote model execution requires server-side authorization plus explicit boolean
  ``confirmRealModel=True`` on re-extraction (both ``mode="model"`` and ``mode="llm"``)
  and pending recovery.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from ..core.registry import R
from ..steps.base_step import BaseStep
from ..steps.evolve._evolve import now as evolve_now
from ._vendor.steno_direct.models import parse_aware_time
from ._vendor.steno_model_adapter import FiveFieldModelExtractor
from .lifecycle import resolve_reextract_lifecycle_hook
from .model_bridge import (
    META_SPACE_ID_KEY,
    create_auto_memory_extractor,
    create_reextract_extractor,
    inspect_direct_model_capability,
    is_server_remote_model_authorized,
    resolve_reextract_model,
)
from .reextract import RemeDirectReextractService
from .store import LockedDirectWorkQueue, RemeDirectIngestEngine, RemeDirectMemoryStore

_AUTO_MEMORY_ALLOWED_KEYS = frozenset(
    {
        "session_id",
        "messages",
        "request_id",
        "memory_hint",
        "include_images",
        "date",
        "mode",
        "update_daily_index",
        "domain",
        "revoked_ids",
        "cutoff_time",
    }
)
_AUTO_MEMORY_PUBLIC_MODES = frozenset({"auto", "model", "llm", "queue_only"})

_REEXTRACT_ALLOWED_KEYS = frozenset(
    {
        "action",
        "spaceId",
        "previewId",
        "jobId",
        "backupId",
        "mode",
        "updateDailyIndex",
        "includeSessions",
        "cutoffTime",
        "idempotencyKey",
        "confirmRealModel",
        "wait",
        "retainPendingOnMissingModel",
    }
)
_REEXTRACT_PUBLIC_MODES = frozenset({"model", "llm", "queue_only"})

_QUEUE_ALLOWED_KEYS = frozenset(
    {
        "action",
        "spaceId",
        "sessionId",
        "orderId",
        "status",
        "limit",
        "updateDailyIndex",
        "sessionIds",
        "msgIds",
        "turnKeys",
        "recordIds",
        "confirmRealModel",
    }
)

_DREAM_ALLOWED_KEYS = frozenset({"date", "update_daily_index"})
_DAILY_REINDEX_ALLOWED_KEYS = frozenset({"date"})


def _find_disallowed_keys(context: Any, allowed_keys: frozenset[str]) -> list[str]:
    data = getattr(context, "data", None)
    if not isinstance(data, dict):
        return []
    return sorted(k for k in data.keys() if k not in allowed_keys)


def _strict_optional_bool(context: Any, key: str, *, default: bool) -> tuple[bool | None, str | None]:
    data = getattr(context, "data", None)
    if not isinstance(data, dict) or key not in data or data[key] is None:
        return default, None
    val = data[key]
    if type(val) is not bool:
        return None, f"{key} must be an explicit boolean"
    return val, None


def _strict_optional_int(context: Any, key: str, *, default: int, minimum: int = 1, maximum: int = 500) -> tuple[int | None, str | None]:
    data = getattr(context, "data", None)
    if not isinstance(data, dict) or key not in data or data[key] is None:
        return default, None
    val = data[key]
    if type(val) is not int or val < minimum or val > maximum:
        return None, f"{key} must be an integer between {minimum} and {maximum}"
    return val, None


def _strict_optional_str_list(context: Any, key: str) -> tuple[list[str] | None, str | None]:
    data = getattr(context, "data", None)
    if not isinstance(data, dict) or key not in data or data[key] is None:
        return None, None
    val = data[key]
    if not isinstance(val, list):
        return None, f"{key} must be a list of non-empty strings"
    cleaned: list[str] = []
    for item in val:
        if not isinstance(item, str) or not item.strip():
            return None, f"{key} must contain only non-empty strings"
        cleaned.append(item.strip())
    return cleaned, None


def _fail_step_response(step: BaseStep, error_code: str, message: str, **extra: Any):
    assert step.context is not None
    step.context.response.success = False
    step.context.response.answer = message
    step.context.response.metadata.update(ok=False, errorCode=error_code, error=message, **extra)
    return step.context.response


def _step_timezone(step: BaseStep) -> str | None:
    if step.app_context is not None:
        return step.app_context.app_config.timezone
    return None


def _build_store_from_step(step: BaseStep) -> RemeDirectMemoryStore:
    space_id = str(step.kwargs.get("space_id") or "").strip()
    if not space_id and step.app_context is not None:
        space_id = str(step.app_context.metadata.get(META_SPACE_ID_KEY) or "default").strip()
    if not space_id:
        space_id = "default"
    workspace = Path(str(step.config_value("workspace_dir"))).resolve()
    return RemeDirectMemoryStore(
        workspace,
        space_id=space_id,
        session_dir=str(step.config_value("session_dir")),
        daily_dir=str(step.config_value("daily_dir")),
        digest_dir=str(step.config_value("digest_dir")),
        metadata_dir=str(step.config_value("metadata_dir")),
        direct_subdir=str(step.kwargs.get("direct_subdir") or "direct"),
        timezone_name=_step_timezone(step),
    )


async def _refresh_reme_index(step: BaseStep) -> None:
    """Reconcile added/updated/removed .md files in ReMe 3.4.1's default file_store."""
    if step.app_context is None:
        return
    try:
        from ..steps.index.init_changes import InitChangesStep, recover_watched_index

        res = await recover_watched_index(step.app_context)
        if res is None:
            # When index_update_loop is disabled (e.g. one-shot or isolated test runs),
            # run a direct one-shot diff so search reflects newly committed summaries immediately.
            await InitChangesStep(
                app_context=step.app_context,
                monitor_type="file_store",
                monitor_name="default",
                dispatch_steps=[{"backend": "update_index_step", "persist": True}],
                require_success=False,
            )(
                file_store="default",
                watch_dirs=["daily_dir", "digest_dir"],
                watch_suffixes=["md"],
            )
    except Exception:
        # Index reconciliation is best-effort; files on disk remain authoritative.
        pass


def _get_or_create_reextract_service(
    step: BaseStep,
    *,
    loop: asyncio.AbstractEventLoop | None = None,
) -> RemeDirectReextractService:
    store = _build_store_from_step(step)
    preview_ttl = int(step.kwargs.get("preview_ttl_seconds", 1800))

    def _remote_auth_checker() -> bool:
        return is_server_remote_model_authorized(
            app_context=step.app_context,
            step_kwargs=step.kwargs,
        )

    def _resolve_model(job_id: str | None = None):
        return resolve_reextract_model(
            app_context=step.app_context,
            step_kwargs=step.kwargs,
            workspace_dir=store.workspace_dir,
            space_id=store.space_id,
            job_id=job_id,
        )

    def _build_extractor(job_id: str | None = None) -> FiveFieldModelExtractor:
        ext = create_reextract_extractor(
            app_context=step.app_context,
            step_kwargs=step.kwargs,
            workspace_dir=store.workspace_dir,
            space_id=store.space_id,
            job_id=job_id,
        )
        if loop is not None and ext._loop is None:  # pylint: disable=protected-access
            ext._loop = loop  # pylint: disable=protected-access
        return ext

    def _resolve_lifecycle_hook():
        return resolve_reextract_lifecycle_hook(
            step.app_context,
            space_id=store.space_id,
            workspace_dir=store.workspace_dir,
        )

    if step.app_context is None:
        return RemeDirectReextractService(
            store,
            allow_real_model=_remote_auth_checker(),
            allow_untrusted_modes=False,
            preview_ttl_seconds=preview_ttl,
            model_resolver=_resolve_model,
            extractor_factory=_build_extractor,
            remote_auth_checker=_remote_auth_checker,
            lifecycle_hook_resolver=_resolve_lifecycle_hook,
        )

    cache = step.app_context.metadata.setdefault("__steno_direct_reextract_services", {})
    key = (str(store.workspace_dir), store.space_id)
    service = cache.get(key)
    if service is None:
        active_loop = loop or asyncio.get_running_loop()

        def _schedule_reindex() -> None:
            try:
                fut = asyncio.run_coroutine_threadsafe(_refresh_reme_index(step), active_loop)
                fut.result(timeout=15)
            except Exception:
                pass

        service = RemeDirectReextractService(
            store,
            allow_real_model=_remote_auth_checker(),
            allow_untrusted_modes=False,
            preview_ttl_seconds=preview_ttl,
            on_reindex=_schedule_reindex,
            model_resolver=_resolve_model,
            extractor_factory=_build_extractor,
            remote_auth_checker=_remote_auth_checker,
            lifecycle_hook_resolver=_resolve_lifecycle_hook,
        )
        cache[key] = service
    else:
        # Refresh dynamic hooks so updated server policies/models on app_context take effect immediately.
        service.allow_untrusted_modes = False
        service.store.timezone_name = store.timezone_name
        service.model_resolver = _resolve_model
        service.extractor_factory = _build_extractor
        service.remote_auth_checker = _remote_auth_checker
        service.lifecycle_hook_resolver = _resolve_lifecycle_hook
    return service


@R.register("direct_auto_memory_step")
class DirectAutoMemoryStep(BaseStep):
    """Default ReMe 3.4.1 auto_memory step: verbatim transcript + direct five-field long-term summaries.

    - Preserves original conversation verbatim under ``session/dialog/<session_id>.jsonl``.
    - NEVER creates standalone session summaries under ``daily/<YYYY-MM-DD>/<session>.md``.
    - Rejects client-supplied ``synthetic``/``extractor`` modes, ``receipts``, fake models,
      or server-policy overrides.
    - On missing/unavailable model, keeps the verbatim transcript and enqueues durable
      recoverable pending orders, returning a fail-closed error (never pretending completion).
    """

    async def execute(self):
        assert self.context is not None
        if bad_keys := _find_disallowed_keys(self.context, _AUTO_MEMORY_ALLOWED_KEYS):
            return _fail_step_response(
                self,
                "FORBIDDEN_PARAMETER",
                f"forbidden or unsupported parameter(s): {', '.join(bad_keys)}",
                forbiddenKeys=bad_keys,
            )

        store = _build_store_from_step(self)
        queue = LockedDirectWorkQueue(store)
        engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=False)

        session_id = str(self.context.get("session_id") or "").strip()
        raw_messages = self.context.get("messages")
        if not session_id:
            return _fail_step_response(self, "INVALID_REQUEST", "Error: session_id is required")
        if not isinstance(raw_messages, list):
            return _fail_step_response(self, "INVALID_REQUEST", "Error: messages must be a list")

        mode = str(self.context.get("mode") or self.kwargs.get("default_mode") or "auto").strip().lower()
        if mode in {"synthetic", "extractor"}:
            return _fail_step_response(self, "FORBIDDEN_MODE", f"mode {mode!r} is disabled on public API")
        if mode not in _AUTO_MEMORY_PUBLIC_MODES:
            return _fail_step_response(self, "INVALID_REQUEST", f"unsupported ingest mode: {mode!r}")

        update_daily_index, err = _strict_optional_bool(self.context, "update_daily_index", default=True)
        if err is not None:
            return _fail_step_response(self, "INVALID_REQUEST", err)

        revoked_ids, err = _strict_optional_str_list(self.context, "revoked_ids")
        if err is not None:
            return _fail_step_response(self, "INVALID_REQUEST", err)

        request_id = self.context.get("request_id")
        if request_id is not None and (not isinstance(request_id, str) or not 1 <= len(request_id.strip()) <= 128):
            return _fail_step_response(self, "INVALID_REQUEST", "request_id must be a string of 1 to 128 characters")

        domain = str(self.context.get("domain") or "default").strip() or "default"
        cutoff_time = self.context.get("cutoff_time")
        if cutoff_time is not None and not isinstance(cutoff_time, str):
            return _fail_step_response(self, "INVALID_REQUEST", "cutoff_time must be an ISO-8601 string")

        allow_real_model = is_server_remote_model_authorized(
            app_context=self.app_context,
            step_kwargs=self.kwargs,
        )

        # Build the session-scoped extractor on the main event loop BEFORE entering to_thread
        # so both the running loop and DSH HostTransport's per-request ContextVar are captured.
        extractor = None
        if mode in {"auto", "model", "llm"}:
            extractor = create_auto_memory_extractor(
                app_context=self.app_context,
                step_kwargs=self.kwargs,
                workspace_dir=store.workspace_dir,
                space_id=store.space_id,
                session_id=session_id,
            )

        try:
            result = await asyncio.to_thread(
                engine.ingest_messages,
                session_id=session_id,
                messages=raw_messages,
                request_id=request_id.strip() if isinstance(request_id, str) else None,
                mode=mode,
                receipts=None,
                extractor=extractor,
                update_daily_index=bool(update_daily_index),
                domain=domain,
                revoked_ids=revoked_ids,
                cutoff_time=cutoff_time.strip() if isinstance(cutoff_time, str) and cutoff_time.strip() else None,
                allow_real_model=allow_real_model,
                timezone_name=_step_timezone(self),
            )
        except PermissionError as exc:
            err_code = "FORBIDDEN_MODE" if "FORBIDDEN_MODE" in str(exc) else "REAL_MODEL_DISABLED"
            return _fail_step_response(self, err_code, str(exc))
        except ValueError as exc:
            return _fail_step_response(self, "INVALID_REQUEST", f"Error: {exc}")

        created_paths = list(result.get("created_paths") or [])
        revoked_records = list(result.get("revoked_records") or [])
        revocation_daily_updates = list(result.get("revocation_daily_updates") or [])
        if created_paths or revoked_records or revocation_daily_updates:
            if created_paths:
                self.context["changes"] = [{"change": "added", "path": p} for p in created_paths]
            await _refresh_reme_index(self)

        ok = bool(result.get("ok"))
        self.context.response.success = ok
        if ok:
            self.context.response.answer = (
                f"Saved {result['total_messages']} verbatim message(s) for session '{session_id}'; "
                f"enqueued {len(result['enqueued_orders'])} five-field order(s), "
                f"committed {len(result['committed_records'])} long-term record(s) (mode={mode})."
            )
        else:
            self.context.response.answer = (
                f"Saved {result['total_messages']} verbatim message(s) for session '{session_id}' and "
                f"retained {len(result.get('pending_orders') or [])} pending order(s) for recovery, "
                f"but extraction failed ({result.get('errorCode')}): {result.get('error')}"
            )
        self.context.response.metadata.update(result)
        return self.context.response


@R.register("direct_dream_step")
class DirectDreamStep(BaseStep):
    """Default replacement for legacy auto_dream / dream_cron.

    Completely disables legacy secondary distillation from standalone session summaries.
    Performs model-free relation verification, revocation propagation, and optional
    long-term-only daily index maintenance.
    """

    async def execute(self):
        assert self.context is not None
        if bad_keys := _find_disallowed_keys(self.context, _DREAM_ALLOWED_KEYS):
            return _fail_step_response(
                self,
                "FORBIDDEN_PARAMETER",
                f"forbidden or unsupported parameter(s): {', '.join(bad_keys)}",
                forbiddenKeys=bad_keys,
            )

        update_daily_index, err = _strict_optional_bool(self.context, "update_daily_index", default=True)
        if err is not None:
            return _fail_step_response(self, "INVALID_REQUEST", err)

        store = _build_store_from_step(self)
        queue = LockedDirectWorkQueue(store)
        requested_date = str(self.context.get("date") or "").strip()

        def _maintain() -> dict[str, Any]:
            with store.mutation_lock():
                store.ensure_dirs()
                rev_res = store.propagate_revocations(update_daily_index=bool(update_daily_index))
                revoked_orders = queue.mark_revoked_orders()
                records = store.load_records()

                verified_sources = 0
                broken_sources: list[str] = []
                days_to_refresh: set[str] = set()
                if requested_date:
                    days_to_refresh.add(requested_date)

                for rec in records:
                    if rec.revoked or rec.status == "revoked":
                        continue
                    if all(store.verify_source_pointer(ptr) for ptr in rec.src):
                        verified_sources += 1
                    else:
                        broken_sources.append(rec.record_id)
                    if update_daily_index and rec.op[0] != "none":
                        try:
                            days_to_refresh.add(parse_aware_time(rec.known_at).date().isoformat())
                        except ValueError:
                            pass

                daily_updates: list[dict[str, Any]] = []
                if update_daily_index:
                    for day in sorted(days_to_refresh):
                        try:
                            daily_updates.append(store.refresh_daily_index_long_term_only(day))
                        except ValueError:
                            pass

                return {
                    "ok": True,
                    "legacyDreamDisabled": True,
                    "secondaryDistillationBlocked": True,
                    "mode": "direct_maintenance_only",
                    "invokedLLM": False,
                    "totalRecords": len(records),
                    "verifiedSources": verified_sources,
                    "brokenSourceRecordIds": broken_sources,
                    "newlyRevokedRecords": rev_res["revoked_records"],
                    "revokedOrders": revoked_orders,
                    "dailyIndexUpdates": daily_updates,
                    "queueStats": queue.stats(),
                }

        summary = await asyncio.to_thread(_maintain)
        if any(u.get("changed") for u in summary["dailyIndexUpdates"]) or summary["newlyRevokedRecords"]:
            await _refresh_reme_index(self)

        self.context.response.success = True
        self.context.response.answer = (
            "Legacy dream secondary distillation is disabled. "
            f"Direct maintenance verified {summary['verifiedSources']}/{summary['totalRecords']} record(s), "
            f"propagated {len(summary['newlyRevokedRecords'])} revocation(s), "
            f"updated {sum(1 for u in summary['dailyIndexUpdates'] if u.get('changed'))} long-term daily index(es)."
        )
        self.context.response.metadata.update(summary)
        return self.context.response


@R.register("direct_daily_reindex_step")
class DirectDailyReindexStep(BaseStep):
    """Rebuild ``daily/<date>.md`` pointing ONLY to long-term summaries under ``digest/direct/``.

    Preserves all handwritten text outside ``<!-- notes:auto --> ... <!-- /notes:auto -->``
    and never indexes standalone session summaries under ``daily/<date>/*.md``.
    """

    async def execute(self):
        assert self.context is not None
        if bad_keys := _find_disallowed_keys(self.context, _DAILY_REINDEX_ALLOWED_KEYS):
            return _fail_step_response(
                self,
                "FORBIDDEN_PARAMETER",
                f"forbidden or unsupported parameter(s): {', '.join(bad_keys)}",
                forbiddenKeys=bad_keys,
            )

        store = _build_store_from_step(self)
        tz = _step_timezone(self)
        day = str(self.context.get("date") or "").strip() or evolve_now(tz).strftime("%Y-%m-%d")

        try:
            refreshed = await asyncio.to_thread(store.refresh_daily_index_long_term_only, day)
        except ValueError as exc:
            return _fail_step_response(self, "INVALID_REQUEST", f"Error: date must be YYYY-MM-DD ({exc})", date=day)

        if "error" in refreshed:
            self.context.response.success = False
            self.context.response.answer = f"Error: {refreshed['error']}"
            self.context.response.metadata.update(ok=False, **refreshed)
            return self.context.response

        if refreshed.get("changed"):
            await _refresh_reme_index(self)

        notes_count = int(refreshed.get("count", 0))
        self.context.response.success = True
        self.context.response.answer = (
            f"Reindexed {refreshed['path']} ({notes_count} long-term summary pointer(s))"
        )
        self.context.response.metadata.update(
            ok=True,
            date=refreshed["date"],
            path=refreshed["path"],
            created=bool(refreshed["created"]),
            changed=bool(refreshed["changed"]),
            notes_count=notes_count,
            targets=list(refreshed.get("targets") or []),
            daily_index_mode="long_term_pointers_only",
        )
        return self.context.response


@R.register("direct_reextract_step")
class DirectReextractStep(BaseStep):
    """Exposes POST /direct_reextract (action: preview / start / status / rollback)."""

    async def execute(self):
        assert self.context is not None
        if bad_keys := _find_disallowed_keys(self.context, _REEXTRACT_ALLOWED_KEYS):
            return _fail_step_response(
                self,
                "FORBIDDEN_PARAMETER",
                f"forbidden or unsupported parameter(s): {', '.join(bad_keys)}",
                forbiddenKeys=bad_keys,
            )

        loop = asyncio.get_running_loop()
        service = _get_or_create_reextract_service(self, loop=loop)

        action = str(self.context.get("action") or "").strip().lower()
        space_id = self.context.get("spaceId")
        preview_id = self.context.get("previewId")
        job_id = self.context.get("jobId")
        backup_id = self.context.get("backupId")
        mode = str(self.context.get("mode") or self.kwargs.get("default_mode") or "model").strip().lower()
        if mode in {"synthetic", "extractor"}:
            return _fail_step_response(
                self,
                "FORBIDDEN_MODE",
                f"mode {mode!r} is disabled on public API",
                action=action or "unknown",
            )
        if mode not in _REEXTRACT_PUBLIC_MODES:
            return _fail_step_response(
                self,
                "INVALID_REQUEST",
                f"unsupported mode: {mode!r}",
                action=action or "unknown",
            )

        update_daily_index, err = _strict_optional_bool(self.context, "updateDailyIndex", default=True)
        if err is not None:
            return _fail_step_response(self, "INVALID_REQUEST", err, action=action or "unknown")

        confirm_real_model, err = _strict_optional_bool(self.context, "confirmRealModel", default=False)
        if err is not None:
            return _fail_step_response(self, "INVALID_REQUEST", err, action=action or "unknown")

        wait, err = _strict_optional_bool(self.context, "wait", default=False)
        if err is not None:
            return _fail_step_response(self, "INVALID_REQUEST", err, action=action or "unknown")

        retain_pending, err = _strict_optional_bool(self.context, "retainPendingOnMissingModel", default=True)
        if err is not None:
            return _fail_step_response(self, "INVALID_REQUEST", err, action=action or "unknown")

        include_sessions = self.context.get("includeSessions")
        cutoff_time = self.context.get("cutoffTime")
        idempotency_key = self.context.get("idempotencyKey")

        # Partial session / cutoff rebuilds are forbidden on public API to prevent wiping other sessions.
        if include_sessions is not None:
            if not isinstance(include_sessions, list):
                return _fail_step_response(self, "INVALID_REQUEST", "includeSessions must be a list", action=action or "unknown")
            if any(str(s).strip() for s in include_sessions):
                return _fail_step_response(
                    self,
                    "PARTIAL_REBUILD_FORBIDDEN",
                    "partial session rebuild (includeSessions) is disabled to prevent overwriting other sessions",
                    action=action or "unknown",
                )
        if cutoff_time is not None:
            if not isinstance(cutoff_time, str):
                return _fail_step_response(self, "INVALID_REQUEST", "cutoffTime must be a string", action=action or "unknown")
            if cutoff_time.strip():
                return _fail_step_response(
                    self,
                    "PARTIAL_REBUILD_FORBIDDEN",
                    "partial cutoff rebuild (cutoffTime) is disabled to prevent overwriting newer summaries",
                    action=action or "unknown",
                )

        result = await asyncio.to_thread(
            service.handle,
            action=action,
            spaceId=str(space_id) if space_id is not None else None,
            previewId=str(preview_id) if preview_id is not None else None,
            jobId=str(job_id) if job_id is not None else None,
            backupId=str(backup_id) if backup_id is not None else None,
            mode=mode,
            updateDailyIndex=bool(update_daily_index),
            includeSessions=None,
            cutoffTime=None,
            idempotencyKey=str(idempotency_key) if idempotency_key is not None else None,
            confirmRealModel=bool(confirm_real_model),
            wait=bool(wait),
            syntheticReceipts=None,
            extractor=None,
            retainPendingOnMissingModel=bool(retain_pending),
            _fail_stage=None,
        )

        self.context.response.success = bool(result["success"])
        self.context.response.answer = str(result["answer"])
        self.context.response.metadata.update(result["metadata"])
        return self.context.response


@R.register("direct_queue_step")
class DirectQueueStep(BaseStep):
    """Exposes POST /direct_queue for queue inspection, revocation, model capability, and authorized recovery.

    Security invariant: ``submit_receipt`` is DISABLED on the public API so untrusted clients
    can never inject synthetic/fabricated summaries into the workspace.
    """

    async def execute(self):  # pylint: disable=too-many-return-statements
        assert self.context is not None
        action = str(self.context.get("action") or "stats").strip().lower()
        if action == "submit_receipt":
            return _fail_step_response(
                self,
                "FORBIDDEN_ACTION",
                "submit_receipt is disabled on public API; use authorized model recovery via retry_pending",
                action="submit_receipt",
            )

        if bad_keys := _find_disallowed_keys(self.context, _QUEUE_ALLOWED_KEYS):
            return _fail_step_response(
                self,
                "FORBIDDEN_PARAMETER",
                f"forbidden or unsupported parameter(s): {', '.join(bad_keys)}",
                action=action,
                forbiddenKeys=bad_keys,
            )

        store = _build_store_from_step(self)
        queue = LockedDirectWorkQueue(store)

        space_id = self.context.get("spaceId")
        if space_id is not None and str(space_id).strip() and str(space_id).strip() != store.space_id:
            return _fail_step_response(self, "SPACE_MISMATCH", "spaceId mismatch", spaceId=store.space_id)

        if action == "capability":
            cap = inspect_direct_model_capability(
                app_context=self.app_context,
                step_kwargs=self.kwargs,
                workspace_dir=store.workspace_dir,
                space_id=store.space_id,
                session_id=str(self.context.get("sessionId") or "") or None,
            )
            self.context.response.success = True
            self.context.response.answer = (
                f"Model capability for '{store.space_id}': "
                f"autoMemory={cap['autoMemory']['available']}, reextract={cap['reextract']['available']}."
            )
            self.context.response.metadata.update(ok=True, action="capability", **cap)
            return self.context.response

        if action == "stats":
            stats = await asyncio.to_thread(queue.stats)
            records = await asyncio.to_thread(store.load_records)
            self.context.response.success = True
            self.context.response.answer = (
                f"Queue stats for '{store.space_id}': pending={stats['pending']}, "
                f"accepted={stats['accepted']}, rejected={stats['rejected']}, revoked={stats['revoked']}."
            )
            self.context.response.metadata.update(
                ok=True,
                action="stats",
                spaceId=store.space_id,
                queueStats=stats,
                totalRecords=len(records),
            )
            return self.context.response

        if action == "list":
            status_filter = str(self.context.get("status") or "all")
            limit, err = _strict_optional_int(self.context, "limit", default=50, minimum=1, maximum=500)
            if err is not None:
                return _fail_step_response(self, "INVALID_REQUEST", err, action="list")
            items = await asyncio.to_thread(queue.list_orders, status=status_filter, limit=int(limit))
            self.context.response.success = True
            self.context.response.answer = f"Listed {len(items)} queue order(s)."
            self.context.response.metadata.update(
                ok=True,
                action="list",
                spaceId=store.space_id,
                orders=items,
            )
            return self.context.response

        if action == "inspect":
            order_id = str(self.context.get("orderId") or "").strip()
            if not order_id:
                return _fail_step_response(self, "INVALID_REQUEST", "orderId is required", action="inspect")
            try:
                order = await asyncio.to_thread(queue.get_order, order_id)
            except ValueError as exc:
                return _fail_step_response(self, "INVALID_REQUEST", str(exc), action="inspect")
            if order is None:
                return _fail_step_response(self, "ORDER_NOT_FOUND", f"order not found: {order_id}", action="inspect")
            self.context.response.success = True
            self.context.response.answer = f"Order {order_id}: status={order['status']} revision={order['revision']}."
            self.context.response.metadata.update(ok=True, action="inspect", spaceId=store.space_id, order=order)
            return self.context.response

        if action in {"retry_pending", "process_pending"}:
            update_daily_index, err = _strict_optional_bool(self.context, "updateDailyIndex", default=True)
            if err is not None:
                return _fail_step_response(self, "INVALID_REQUEST", err, action="retry_pending")
            confirm_real_model, err = _strict_optional_bool(self.context, "confirmRealModel", default=False)
            if err is not None:
                return _fail_step_response(self, "INVALID_REQUEST", err, action="retry_pending")
            limit, err = _strict_optional_int(self.context, "limit", default=100, minimum=1, maximum=500)
            if err is not None:
                return _fail_step_response(self, "INVALID_REQUEST", err, action="retry_pending")

            allow_remote = is_server_remote_model_authorized(
                app_context=self.app_context,
                step_kwargs=self.kwargs,
            )
            extractor = create_reextract_extractor(
                app_context=self.app_context,
                step_kwargs=self.kwargs,
                workspace_dir=store.workspace_dir,
                space_id=store.space_id,
            )
            engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=False)
            res = await asyncio.to_thread(
                engine.process_pending_orders,
                extractor=extractor,
                update_daily_index=bool(update_daily_index),
                limit=int(limit),
                confirm_real_model=bool(confirm_real_model),
                allow_remote_model=allow_remote,
            )
            if res.get("created_paths"):
                await _refresh_reme_index(self)
            self.context.response.success = bool(res.get("ok"))
            self.context.response.answer = (
                f"Recovered {res['processed']} pending order(s), committed {len(res['committed_records'])} record(s)."
                if res.get("ok")
                else f"Pending order recovery stopped ({res.get('errorCode')}): {res.get('error')}"
            )
            self.context.response.metadata.update(action="retry_pending", spaceId=store.space_id, **res)
            return self.context.response

        if action == "revoke":
            session_ids, err = _strict_optional_str_list(self.context, "sessionIds")
            if err is not None:
                return _fail_step_response(self, "INVALID_REQUEST", err, action="revoke")
            msg_ids, err = _strict_optional_str_list(self.context, "msgIds")
            if err is not None:
                return _fail_step_response(self, "INVALID_REQUEST", err, action="revoke")
            turn_keys, err = _strict_optional_str_list(self.context, "turnKeys")
            if err is not None:
                return _fail_step_response(self, "INVALID_REQUEST", err, action="revoke")
            record_ids, err = _strict_optional_str_list(self.context, "recordIds")
            if err is not None:
                return _fail_step_response(self, "INVALID_REQUEST", err, action="revoke")
            update_daily_index, err = _strict_optional_bool(self.context, "updateDailyIndex", default=True)
            if err is not None:
                return _fail_step_response(self, "INVALID_REQUEST", err, action="revoke")

            def _apply_revoke() -> dict[str, Any]:
                with store.mutation_lock():
                    pol = store.load_policy()
                    pol["revoked_sessions"].extend(session_ids or [])
                    pol["revoked_msg_ids"].extend(msg_ids or [])
                    pol["revoked_turn_keys"].extend(turn_keys or [])
                    pol["revoked_record_ids"].extend(record_ids or [])
                    store.save_policy(pol)
                    prop = store.propagate_revocations(update_daily_index=bool(update_daily_index))
                    rev_orders = queue.mark_revoked_orders()
                    return {
                        "ok": True,
                        "revokedRecords": prop["revoked_records"],
                        "revokedOrders": rev_orders,
                        "dailyUpdates": prop["daily_updates"],
                        "transcriptModified": False,
                    }

            res = await asyncio.to_thread(_apply_revoke)
            if res["revokedRecords"] or res["dailyUpdates"]:
                await _refresh_reme_index(self)
            self.context.response.success = True
            self.context.response.answer = (
                f"Revocation applied: {len(res['revokedRecords'])} summary record(s) revoked, "
                f"{len(res['revokedOrders'])} pending order(s) revoked; original transcripts untouched."
            )
            self.context.response.metadata.update(action="revoke", spaceId=store.space_id, **res)
            return self.context.response

        return _fail_step_response(self, "INVALID_ACTION", f"unsupported queue action: {action!r}")
