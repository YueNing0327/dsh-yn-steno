"""Thin reusable integration helpers connecting `steno_model_adapter` to `backend/steno_direct`
and ReMe 3.4.1 / DSH `managed_backend.py` without duplicating backend storage/queue logic.

Designed to be dropped into `backend/steno_direct/steps.py` (or called from tests/plugins):
- `inspect_app_model_capability(...)`: reports who supplies the model (DSH host vs ReMe as_llm
  vs env vs none) and whether `auto_memory` and `reextract` can each execute safely.
- `build_auto_memory_extractor(...)`: captures the running asyncio loop and the current
  request's `contextvars.Context` (so DSH `HostTransport`'s `steno_exchange` ContextVar
  propagates cleanly across `asyncio.to_thread` for THAT exact request only).
- `build_reextract_extractor(...)`: builds the shared extractor for historical re-extraction
  in `ExtractionPurpose.REEXTRACT` mode with a clean `contextvars.Context` (NEVER inheriting
  any live session's `steno_exchange` binding!).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import contextvars
from pathlib import Path
from typing import Any

from .extractor import CancelToken, FiveFieldModelExtractor
from .resolver import (
    ExtractionPurpose,
    HOST_EXCHANGE_CONTEXTVAR_NAME,
    HostContinuationScope,
    ModelPolicy,
    ModelResolution,
    ReextractHostGrant,
    resolve_model_binding,
)


def _current_running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def inspect_app_model_capability(
    app_context: Any = None,
    *,
    as_llm_component: Any = None,
    chat_model: Any = None,
    env: Mapping[str, str] | None = None,
    workspace_dir: str | Path | None = None,
    policy: ModelPolicy | None = None,
    space_id: str | None = None,
    session_id: str | None = None,
    host_scope: HostContinuationScope | None = None,
    reextract_grant: ReextractHostGrant | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Return redacted model capability snapshot for both auto_memory and reextract."""
    auto_res = resolve_model_binding(
        purpose=ExtractionPurpose.AUTO_MEMORY,
        policy=policy,
        app_context=app_context,
        as_llm_component=as_llm_component,
        chat_model=chat_model,
        env=env,
        workspace_dir=workspace_dir,
        host_scope=host_scope,
        space_id=space_id,
        session_id=session_id,
    )
    reextract_res = resolve_model_binding(
        purpose=ExtractionPurpose.REEXTRACT,
        policy=policy,
        app_context=app_context,
        as_llm_component=as_llm_component,
        chat_model=chat_model,
        env=env,
        workspace_dir=workspace_dir,
        reextract_grant=reextract_grant,
        space_id=space_id,
        job_id=job_id,
    )
    return {
        "spaceId": space_id or "default",
        "autoMemory": auto_res.to_public_dict(),
        "reextract": reextract_res.to_public_dict(),
    }


def build_auto_memory_extractor(
    *,
    app_context: Any = None,
    as_llm_component: Any = None,
    chat_model: Any = None,
    env: Mapping[str, str] | None = None,
    workspace_dir: str | Path | None = None,
    policy: ModelPolicy | None = None,
    space_id: str | None = None,
    session_id: str | None = None,
    host_scope: HostContinuationScope | None = None,
    cancel_token: CancelToken | None = None,
    timeout_seconds: float | None = None,
    capture_host_context: bool = True,
) -> FiveFieldModelExtractor:
    """Create a session-scoped five-field extractor for background `auto_memory`."""
    loop = _current_running_loop()
    ctx = contextvars.copy_context() if (capture_host_context and loop is not None) else None
    return FiveFieldModelExtractor(
        purpose=ExtractionPurpose.AUTO_MEMORY,
        policy=policy,
        app_context=app_context,
        as_llm_component=as_llm_component,
        chat_model=chat_model,
        env=env,
        workspace_dir=workspace_dir,
        host_scope=host_scope,
        space_id=space_id,
        session_id=session_id,
        loop=loop,
        host_context=ctx,
        cancel_token=cancel_token,
        timeout_seconds=timeout_seconds,
    )


def build_reextract_extractor(
    *,
    app_context: Any = None,
    as_llm_component: Any = None,
    chat_model: Any = None,
    env: Mapping[str, str] | None = None,
    workspace_dir: str | Path | None = None,
    policy: ModelPolicy | None = None,
    space_id: str | None = None,
    job_id: str | None = None,
    reextract_grant: ReextractHostGrant | None = None,
    cancel_token: CancelToken | None = None,
    timeout_seconds: float | None = None,
) -> FiveFieldModelExtractor:
    """Create a historical re-extraction five-field extractor.

    Security guarantee: NEVER captures or inherits a live chat session's
    `steno_exchange` ContextVar. Historical re-extraction refuses DSH main-session
    HostTransport bindings unless an explicit `reextract_grant` is authorized.
    """
    loop = _current_running_loop()
    return FiveFieldModelExtractor(
        purpose=ExtractionPurpose.REEXTRACT,
        policy=policy,
        app_context=app_context,
        as_llm_component=as_llm_component,
        chat_model=chat_model,
        env=env,
        workspace_dir=workspace_dir,
        reextract_grant=reextract_grant,
        space_id=space_id,
        job_id=job_id,
        loop=loop,
        host_context=None,  # Explicitly never capture live session context for history!
        cancel_token=cancel_token,
        timeout_seconds=timeout_seconds,
    )


def create_direct_extractors_for_app(
    app_or_context: Any,
    *,
    space_id: str | None = None,
    policy: ModelPolicy | None = None,
    session_id: str | None = None,
    host_scope: HostContinuationScope | None = None,
    reextract_grant: ReextractHostGrant | None = None,
    job_id: str | None = None,
    cancel_token: CancelToken | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, FiveFieldModelExtractor]:
    """Convenience factory returning shared-core extractors for both `auto_memory` and `reextract`."""
    app_context = getattr(app_or_context, "context", app_or_context)
    resolved_space = space_id
    if not resolved_space and hasattr(app_context, "metadata") and isinstance(app_context.metadata, dict):
        resolved_space = str(app_context.metadata.get("__steno_direct_space_id") or "default")
    return {
        "auto_memory": build_auto_memory_extractor(
            app_context=app_context,
            policy=policy,
            space_id=resolved_space,
            session_id=session_id,
            host_scope=host_scope,
            cancel_token=cancel_token,
            timeout_seconds=timeout_seconds,
        ),
        "reextract": build_reextract_extractor(
            app_context=app_context,
            policy=policy,
            space_id=resolved_space,
            job_id=job_id,
            reextract_grant=reextract_grant,
            cancel_token=cancel_token,
            timeout_seconds=timeout_seconds,
        ),
    }


def resolve_step_resolution(
    step: Any,
    *,
    purpose: ExtractionPurpose,
    policy: ModelPolicy | None = None,
    space_id: str | None = None,
    session_id: str | None = None,
    host_scope: HostContinuationScope | None = None,
    reextract_grant: ReextractHostGrant | None = None,
    job_id: str | None = None,
) -> ModelResolution:
    """Resolve model availability directly from a ReMe 3.4.1 `BaseStep` instance."""
    app_context = getattr(step, "app_context", None)
    return resolve_model_binding(
        purpose=purpose,
        policy=policy,
        app_context=app_context,
        space_id=space_id,
        session_id=session_id,
        host_scope=host_scope,
        reextract_grant=reextract_grant,
        job_id=job_id,
    )


__all__ = [
    "HOST_EXCHANGE_CONTEXTVAR_NAME",
    "build_auto_memory_extractor",
    "build_reextract_extractor",
    "create_direct_extractors_for_app",
    "inspect_app_model_capability",
    "resolve_step_resolution",
]
