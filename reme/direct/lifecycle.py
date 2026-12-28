"""Trusted server-side lifecycle extension point for reextract-linked vector migration/indexing.

Allows a trusted server-side component (e.g. a vector migration / shadow index builder)
to participate atomically in ``RemeDirectReextractService`` without modifying core
reextract logic or exposing any untrusted client knobs:

1. Registration is strictly server-side:
   - ``app.context.metadata[META_REEXTRACT_LIFECYCLE_HOOK_KEY] = hook_or_factory``
   - or ``RemeDirectReextractService(..., lifecycle_hook=hook)`` in trusted Python code.
   Public HTTP/RPC requests can NEVER inject, override, or disable the hook.
2. Zero impact by default: when no hook is registered, reextract behavior and payloads
   remain 100% unchanged.
3. Build failure blocks switching: if ``prepare_shadow`` or ``prepare_backup`` returns
   ``ok=False`` or raises, cutover is aborted before touching live files and
   ``abort_shadow`` runs for cleanup.
4. Atomic swap & rollback coordination:
   - If ``commit_swap`` fails inside the mutation lock, live Markdown files are
     automatically restored from backup and ``on_rollback`` / ``abort_shadow`` run.
   - Explicit ``rollback`` runs ``pre_rollback`` (fail-closed before touching files),
     restores Markdown files, and runs ``on_rollback`` with the persisted swap state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._vendor.steno_model_adapter.errors import redact_secrets

META_REEXTRACT_LIFECYCLE_HOOK_KEY = "__steno_direct_reextract_lifecycle_hook"


@dataclass(frozen=True)
class ReextractLifecycleContext:
    """Immutable context passed to trusted reextract lifecycle hook callbacks."""

    space_id: str
    workspace_dir: Path
    mode: str = "model"
    preview_id: str | None = None
    job_id: str | None = None
    backup_id: str | None = None
    shadow_workspace_dir: Path | None = None
    backup_dir: Path | None = None
    source_digest: str | None = None
    live_state_digest: str | None = None
    authorized_turns: int = 0
    managed_before: dict[str, str] = field(default_factory=dict)
    protected_manifest: dict[str, str] = field(default_factory=dict)
    daily_index_before: dict[str, str] = field(default_factory=dict)
    created_summary_paths: tuple[str, ...] = ()
    swap_plan: dict[str, Any] = field(default_factory=dict)
    prepared_state: dict[str, Any] = field(default_factory=dict)
    backup_state: dict[str, Any] = field(default_factory=dict)
    committed_state: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None


@dataclass(frozen=True)
class ReextractLifecycleResult:
    """Normalized outcome returned by a lifecycle hook stage."""

    ok: bool = True
    error_code: str | None = None
    error: str | None = None
    state: dict[str, Any] = field(default_factory=dict)
    blocking_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class ReextractLifecycleHook:
    """Base class for trusted server-side reextract-linked vector/index lifecycle hooks.

    Subclasses may override only the stages they need; all default implementations are no-ops.
    """

    hook_name: str = "reextract_lifecycle_hook"

    def on_preview(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult | dict[str, Any] | None:
        return None

    def prepare_shadow(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult | dict[str, Any] | None:
        return None

    def prepare_backup(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult | dict[str, Any] | None:
        return None

    def commit_swap(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult | dict[str, Any] | None:
        return None

    def abort_shadow(self, ctx: ReextractLifecycleContext) -> None:
        return None

    def pre_rollback(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult | dict[str, Any] | None:
        return None

    def on_rollback(self, ctx: ReextractLifecycleContext) -> ReextractLifecycleResult | dict[str, Any] | None:
        return None


def _safe_str_tuple(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(redact_secrets(str(item)) for item in raw if str(item).strip())
    text = str(raw).strip()
    return (redact_secrets(text),) if text else ()


def normalize_lifecycle_result(
    raw: Any,
    *,
    default_error_code: str,
) -> ReextractLifecycleResult:
    """Normalize None / dict / ReextractLifecycleResult into a safe, redacted ReextractLifecycleResult."""
    if raw is None:
        return ReextractLifecycleResult(ok=True)
    if isinstance(raw, ReextractLifecycleResult):
        ok = bool(raw.ok)
        err_code = None if ok else (str(raw.error_code or default_error_code).strip() or default_error_code)
        err_msg = None if ok else redact_secrets(str(raw.error or f"lifecycle stage failed ({err_code})"))
        return ReextractLifecycleResult(
            ok=ok,
            error_code=err_code,
            error=err_msg,
            state=dict(raw.state) if isinstance(raw.state, dict) else {},
            blocking_reasons=_safe_str_tuple(raw.blocking_reasons),
            warnings=_safe_str_tuple(raw.warnings),
            metadata=dict(raw.metadata) if isinstance(raw.metadata, dict) else {},
        )
    if isinstance(raw, dict):
        ok = bool(raw.get("ok", True))
        if raw.get("canStart") is False and "ok" not in raw:
            # Preview hooks may signal blocking via canStart=False without marking the preview call an error.
            ok = True
        err_code = None if ok else (
            str(raw.get("errorCode") or raw.get("error_code") or default_error_code).strip() or default_error_code
        )
        err_msg = None if ok else redact_secrets(str(raw.get("error") or f"lifecycle stage failed ({err_code})"))
        raw_state = raw.get("state")
        raw_meta = raw.get("metadata")
        blocking = _safe_str_tuple(raw.get("blockingReasons") or raw.get("blocking_reasons"))
        if raw.get("canStart") is False and not blocking:
            blocking = (redact_secrets(str(raw.get("error") or f"{default_error_code}: blocked by lifecycle hook")),)
        return ReextractLifecycleResult(
            ok=ok,
            error_code=err_code,
            error=err_msg,
            state=dict(raw_state) if isinstance(raw_state, dict) else {},
            blocking_reasons=blocking,
            warnings=_safe_str_tuple(raw.get("warnings")),
            metadata=dict(raw_meta) if isinstance(raw_meta, dict) else {},
        )
    return ReextractLifecycleResult(
        ok=False,
        error_code=default_error_code,
        error=f"invalid lifecycle hook return type: {type(raw).__name__}",
    )


def get_hook_name(hook: Any) -> str:
    name = getattr(hook, "hook_name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    return type(hook).__name__


def resolve_reextract_lifecycle_hook(
    app_context: Any,
    *,
    space_id: str | None = None,
    workspace_dir: str | Path | None = None,
) -> Any | None:
    """Resolve a trusted server-side lifecycle hook from app_context.metadata or trusted joint config."""
    if app_context is not None:
        meta = getattr(app_context, "metadata", None)
        if isinstance(meta, dict) and META_REEXTRACT_LIFECYCLE_HOOK_KEY in meta:
            raw = meta.get(META_REEXTRACT_LIFECYCLE_HOOK_KEY)
            if raw is not None:
                if isinstance(raw, ReextractLifecycleHook) or any(
                    callable(getattr(raw, attr, None))
                    for attr in (
                        "on_preview",
                        "prepare_shadow",
                        "prepare_backup",
                        "commit_swap",
                        "abort_shadow",
                        "pre_rollback",
                        "on_rollback",
                    )
                ):
                    return raw
                if callable(raw):
                    try:
                        resolved = raw(
                            space_id=space_id,
                            workspace_dir=Path(workspace_dir).resolve() if workspace_dir else None,
                        )
                    except TypeError:
                        resolved = raw()
                    if resolved is not None:
                        return resolved

    # Fallback: auto-bind joint reextract + 0.6B vector migration hook from trusted server config/env.
    # Returns None when disabled; returns FailClosedJointLifecycleHook if enabled with invalid config.
    from .joint import resolve_joint_lifecycle_hook

    return resolve_joint_lifecycle_hook(
        app_context,
        space_id=space_id,
        workspace_dir=workspace_dir,
    )
