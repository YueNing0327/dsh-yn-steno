"""Model-adapter bridge connecting ReMe 3.4.1 ApplicationContext/as_llm to FiveFieldModelExtractor.

Bridges two important ReMe 3.4.1 runtime details cleanly on top of vendored
``steno_model_adapter``:
1. Detects non-owned chat models explicitly injected via
   ``app.update_component(ComponentEnum.AS_LLM, "default", model=...)`` (where
   ``default.yaml`` credentials may remain empty) and forwards them as ``chat_model``.
2. Resolves ``ModelPolicy``, ``HostContinuationScope``, and ``ReextractHostGrant``
   from step kwargs / ``app_context.metadata`` / ``REME_STENO_DIRECT_ALLOW_REMOTE_MODEL``
   while keeping live ``auto_memory`` host bindings strictly isolated from historical
   ``reextract``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._vendor.steno_model_adapter import (
    CancelToken,
    ExtractionPurpose,
    FiveFieldModelExtractor,
    HostContinuationScope,
    ModelPolicy,
    ModelResolution,
    ReextractHostGrant,
    build_auto_memory_extractor,
    build_reextract_extractor,
    inspect_app_model_capability,
    resolve_model_binding,
)
from .config import is_remote_model_env_allowed

META_SPACE_ID_KEY = "__steno_direct_space_id"
META_MODEL_POLICY_KEY = "__steno_direct_model_policy"
META_CHAT_MODEL_KEY = "__steno_direct_chat_model"
META_HOST_SCOPE_KEY = "__steno_direct_host_scope"
META_REEXTRACT_GRANT_KEY = "__steno_direct_reextract_grant"


def _lookup_as_llm_component(app_context: Any, name: str = "default") -> Any | None:
    if app_context is None:
        return None
    components = getattr(app_context, "components", None)
    if not isinstance(components, dict):
        return None
    bucket = components.get("as_llm")
    if bucket is None:
        for k, v in components.items():
            if getattr(k, "value", k) == "as_llm":
                bucket = v
                break
    if isinstance(bucket, dict):
        return bucket.get(name)
    return None


def _extract_injected_chat_model(app_context: Any, *, as_llm_name: str = "default") -> Any | None:
    """Return an explicitly injected live model from app_context metadata or BaseAsLLM.model."""
    if app_context is None:
        return None
    meta = getattr(app_context, "metadata", None)
    if isinstance(meta, dict) and meta.get(META_CHAT_MODEL_KEY) is not None:
        return meta[META_CHAT_MODEL_KEY]
    comp = _lookup_as_llm_component(app_context, name=as_llm_name)
    if comp is not None:
        # BaseAsLLM sets _owns_model=False when a caller explicitly injects a live model via
        # `comp.model = ...` or `app.update_component(ComponentEnum.AS_LLM, "default", model=...)`.
        injected = getattr(comp, "_model", None)
        owns = getattr(comp, "_owns_model", True)
        if injected is not None and not owns:
            return injected
    return None


def _resolve_maybe_callable(value: Any, **kwargs: Any) -> Any:
    if callable(value):
        try:
            return value(**kwargs)
        except TypeError:
            return value()
    return value


def resolve_model_policy(
    *,
    app_context: Any = None,
    step_kwargs: dict[str, Any] | None = None,
    allow_remote_override: bool | None = None,
) -> ModelPolicy:
    """Build effective ModelPolicy from app_context metadata, step kwargs, and env switch."""
    meta = getattr(app_context, "metadata", None) if app_context is not None else None
    if isinstance(meta, dict) and isinstance(meta.get(META_MODEL_POLICY_KEY), ModelPolicy):
        base = meta[META_MODEL_POLICY_KEY]
        if allow_remote_override is None:
            return base
        return ModelPolicy(
            allow_remote_model=bool(allow_remote_override),
            allow_host_model_for_auto_memory=base.allow_host_model_for_auto_memory,
            allow_host_model_for_reextract=base.allow_host_model_for_reextract,
            default_timeout_seconds=base.default_timeout_seconds,
            max_corrections=base.max_corrections,
            allow_workspace_dotenv=base.allow_workspace_dotenv,
        )

    skw = step_kwargs or {}
    if allow_remote_override is not None:
        allow_remote = bool(allow_remote_override)
    elif "allow_remote_model" in skw:
        allow_remote = bool(skw["allow_remote_model"])
    elif "allow_real_model" in skw:
        allow_remote = bool(skw["allow_real_model"])
    else:
        allow_remote = is_remote_model_env_allowed()

    allow_host_reextract = bool(skw.get("allow_host_model_for_reextract", False))
    timeout = float(skw.get("model_timeout_seconds", 45.0))
    return ModelPolicy(
        allow_remote_model=allow_remote,
        allow_host_model_for_auto_memory=bool(skw.get("allow_host_model_for_auto_memory", True)),
        allow_host_model_for_reextract=allow_host_reextract,
        default_timeout_seconds=timeout,
        max_corrections=1,
        allow_workspace_dotenv=False,
    )


def is_server_remote_model_authorized(
    *,
    app_context: Any = None,
    step_kwargs: dict[str, Any] | None = None,
) -> bool:
    """Return True only when trusted server-side policy/config/env authorizes remote model calls."""
    return bool(resolve_model_policy(app_context=app_context, step_kwargs=step_kwargs).allow_remote_model)


def resolve_host_scope(
    app_context: Any,
    *,
    space_id: str | None = None,
    session_id: str | None = None,
) -> HostContinuationScope | None:
    if app_context is None:
        return None
    meta = getattr(app_context, "metadata", None)
    if not isinstance(meta, dict) or META_HOST_SCOPE_KEY not in meta:
        return None
    val = _resolve_maybe_callable(meta[META_HOST_SCOPE_KEY], space_id=space_id, session_id=session_id)
    return val if isinstance(val, HostContinuationScope) else None


def resolve_reextract_grant(
    app_context: Any,
    *,
    space_id: str | None = None,
    job_id: str | None = None,
) -> ReextractHostGrant | None:
    if app_context is None:
        return None
    meta = getattr(app_context, "metadata", None)
    if not isinstance(meta, dict) or META_REEXTRACT_GRANT_KEY not in meta:
        return None
    val = _resolve_maybe_callable(meta[META_REEXTRACT_GRANT_KEY], space_id=space_id, job_id=job_id)
    return val if isinstance(val, ReextractHostGrant) else None


def inspect_direct_model_capability(
    *,
    app_context: Any = None,
    step_kwargs: dict[str, Any] | None = None,
    workspace_dir: str | Path | None = None,
    space_id: str = "default",
    session_id: str | None = None,
    job_id: str | None = None,
    allow_remote_override: bool | None = None,
) -> dict[str, Any]:
    """Return redacted model readiness for both auto_memory and reextract."""
    policy = resolve_model_policy(
        app_context=app_context,
        step_kwargs=step_kwargs,
        allow_remote_override=allow_remote_override,
    )
    chat_model = _extract_injected_chat_model(app_context)
    host_scope = resolve_host_scope(app_context, space_id=space_id, session_id=session_id)
    reextract_grant = resolve_reextract_grant(app_context, space_id=space_id, job_id=job_id)
    return inspect_app_model_capability(
        app_context=app_context,
        chat_model=chat_model,
        workspace_dir=workspace_dir,
        policy=policy,
        space_id=space_id,
        session_id=session_id,
        host_scope=host_scope,
        reextract_grant=reextract_grant,
        job_id=job_id,
    )


def resolve_reextract_model(
    *,
    app_context: Any = None,
    step_kwargs: dict[str, Any] | None = None,
    workspace_dir: str | Path | None = None,
    space_id: str = "default",
    job_id: str | None = None,
    allow_remote_override: bool | None = None,
) -> ModelResolution:
    """Inspect whether an authorized model is available for historical re-extraction."""
    policy = resolve_model_policy(
        app_context=app_context,
        step_kwargs=step_kwargs,
        allow_remote_override=allow_remote_override,
    )
    chat_model = _extract_injected_chat_model(app_context)
    reextract_grant = resolve_reextract_grant(app_context, space_id=space_id, job_id=job_id)
    return resolve_model_binding(
        purpose=ExtractionPurpose.REEXTRACT,
        policy=policy,
        app_context=app_context,
        chat_model=chat_model,
        workspace_dir=workspace_dir,
        reextract_grant=reextract_grant,
        space_id=space_id,
        job_id=job_id,
    )


def _ensure_host_non_streaming(app_context: Any, *, as_llm_name: str = "default") -> None:
    """Ensure lazy ReMe as_llm uses stream=False when routed through DSH HostTransport."""
    comp = _lookup_as_llm_component(app_context, name=as_llm_name)
    if comp is None or getattr(comp, "_model", None) is not None:
        return
    kwargs = getattr(comp, "kwargs", None)
    if isinstance(kwargs, dict):
        kwargs["stream"] = False
        kwargs.setdefault("max_retries", 0)


def create_auto_memory_extractor(
    *,
    app_context: Any = None,
    step_kwargs: dict[str, Any] | None = None,
    workspace_dir: str | Path | None = None,
    space_id: str = "default",
    session_id: str | None = None,
    cancel_token: CancelToken | None = None,
    allow_remote_override: bool | None = None,
) -> FiveFieldModelExtractor:
    """Create a session-scoped five-field extractor for live auto_memory."""
    policy = resolve_model_policy(
        app_context=app_context,
        step_kwargs=step_kwargs,
        allow_remote_override=allow_remote_override,
    )
    chat_model = _extract_injected_chat_model(app_context)
    host_scope = resolve_host_scope(app_context, space_id=space_id, session_id=session_id)
    if host_scope is not None and chat_model is None:
        _ensure_host_non_streaming(app_context)
    return build_auto_memory_extractor(
        app_context=app_context,
        chat_model=chat_model,
        workspace_dir=workspace_dir,
        policy=policy,
        space_id=space_id,
        session_id=session_id,
        host_scope=host_scope,
        cancel_token=cancel_token,
    )


def create_reextract_extractor(
    *,
    app_context: Any = None,
    step_kwargs: dict[str, Any] | None = None,
    workspace_dir: str | Path | None = None,
    space_id: str = "default",
    job_id: str | None = None,
    cancel_token: CancelToken | None = None,
    allow_remote_override: bool | None = None,
) -> FiveFieldModelExtractor:
    """Create a history-scoped five-field extractor for direct_reextract (never inherits live host context)."""
    policy = resolve_model_policy(
        app_context=app_context,
        step_kwargs=step_kwargs,
        allow_remote_override=allow_remote_override,
    )
    chat_model = _extract_injected_chat_model(app_context)
    reextract_grant = resolve_reextract_grant(app_context, space_id=space_id, job_id=job_id)
    return build_reextract_extractor(
        app_context=app_context,
        chat_model=chat_model,
        workspace_dir=workspace_dir,
        policy=policy,
        space_id=space_id,
        job_id=job_id,
        reextract_grant=reextract_grant,
        cancel_token=cancel_token,
    )
