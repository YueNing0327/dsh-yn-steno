"""Model provider resolution and safety policy for ReMe 3.4.1 and DSH host bindings.

Answers "who provides the available model?" deterministically and fail-closed:
1. DSH Host Model Bridge (`host-model-bridge.mjs` + `managed_backend.py` `HostTransport`):
   - Active in DSH managed mode when `LLM_API_KEY` / `LLM_BASE_URL` / `ollama` are unset.
   - Worker env has dummy placeholder (`LLM_MODEL_NAME=steno-host`, `LLM_API_KEY=in-process`,
     `LLM_BASE_URL=http://steno.invalid/v1`) and installs `HostTransport` (`steno_exchange`
     ContextVar) onto `app.context.components["as_llm"]["default"]`.
   - Scoped STRICTLY to live `auto_memory` turns matching their captured `modelBinding`.
   - NEVER misapplied to historical `reextract` unless an explicit owner-authorized
     `ReextractHostGrant` was minted for that exact job and space.
2. ReMe 3.4.1 `as_llm` component (`app.context.components["as_llm"]["default"]`) or explicit
   ReMe `LLM_*` configuration (`LLM_BACKEND`, `LLM_MODEL_NAME`, `LLM_API_KEY`, `LLM_BASE_URL`,
   optional workspace `.env` when explicitly opted in).
   - Supports loopback local servers (e.g. local Ollama / loopback OpenAI-compatible server)
     without requiring remote authorization.
   - Blocks remote endpoints by default (`allow_remote_model=False`) with
     `REMOTE_MODEL_DISABLED`.
   - Detects ReMe `default.yaml` unconfigured placeholders (`LLM_API_KEY=""`, `LLM_BASE_URL=""`)
     and fails closed with `MODEL_UNCONFIGURED` (never fakes success, never lets SDK scrape
     ambient desktop environment variables).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from .errors import redact_url

HOST_EXCHANGE_CONTEXTVAR_NAME = "steno_exchange"
_HOST_PLACEHOLDER_HOSTS = frozenset({"steno.invalid"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# ReMe 3.4.1 registered as_llm backends (reme/components/as_llm/__init__.py)
SUPPORTED_REME_BACKENDS = frozenset(
    {
        "openai",
        "openai_response",
        "deepseek",
        "dashscope",
        "moonshot",
        "anthropic",
        "gemini",
        "ollama",
        "xai",
    }
)
# Backends whose credential accepts base_url / host override
_BASE_URL_BACKENDS = frozenset({"openai", "openai_response", "deepseek", "dashscope", "moonshot", "anthropic"})
_KEYLESS_LOOPBACK_BACKENDS = frozenset({"openai", "openai_response", "ollama"})


class ExtractionPurpose(str, Enum):
    """Execution context distinguishing live turn auto-write vs historical re-extraction."""

    AUTO_MEMORY = "auto_memory"
    REEXTRACT = "reextract"


@dataclass(frozen=True)
class ModelPolicy:
    """Safety and runtime guardrails for model resolution and invocation."""

    allow_remote_model: bool = False
    allow_host_model_for_auto_memory: bool = True
    allow_host_model_for_reextract: bool = False
    default_timeout_seconds: float = 45.0
    max_corrections: int = 1
    allow_workspace_dotenv: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_remote_model": self.allow_remote_model,
            "allow_host_model_for_auto_memory": self.allow_host_model_for_auto_memory,
            "allow_host_model_for_reextract": self.allow_host_model_for_reextract,
            "default_timeout_seconds": self.default_timeout_seconds,
            "max_corrections": self.max_corrections,
            "allow_workspace_dotenv": self.allow_workspace_dotenv,
        }


@dataclass(frozen=True)
class HostContinuationScope:
    """Verified live-session binding metadata for one DSH HostTransport auto_memory turn."""

    space_id: str
    session_id: str
    request_id: str
    model_binding: str | None = None
    expected_binding: str | None = None
    transport: Any = None
    active: bool = True

    def verify_for_turn(self, *, space_id: str | None, session_id: str | None) -> tuple[bool, str | None]:
        if not self.active:
            return False, "host continuation scope is no longer active"
        if space_id and self.space_id != space_id:
            return False, f"host scope space mismatch ({self.space_id!r} != {space_id!r})"
        if session_id and self.session_id != session_id:
            return False, f"host scope session mismatch ({self.session_id!r} != {session_id!r})"
        if self.model_binding and self.model_binding == "0" * 64:
            return False, "turn captured with unboundModel sentinel"
        if self.expected_binding and self.model_binding and self.expected_binding != self.model_binding:
            return False, "model binding hash mismatch"
        return True, None


@dataclass(frozen=True)
class ReextractHostGrant:
    """Explicit owner-issued grant required if host model is ever authorized for re-extraction."""

    space_id: str
    job_id: str
    owner_authorized: bool = False
    grant_scope: str = "reextract"

    def is_valid_for(self, *, space_id: str | None, job_id: str | None) -> bool:
        if not self.owner_authorized or self.grant_scope != "reextract":
            return False
        if not self.space_id or not self.job_id:
            return False
        if space_id and self.space_id != space_id:
            return False
        if job_id and self.job_id != job_id:
            return False
        return True


def compute_dsh_model_binding(
    *,
    space_id: str,
    raw_session_id: str,
    cwd: str,
    account_identity: str,
    provider: str,
    model: str,
) -> str:
    """Match DSH `host-model-bridge.mjs` binding() digest formula exactly."""
    payload = json.dumps(
        [space_id, raw_session_id, cwd, account_identity, provider, model],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dsh_session_id_for_raw(raw_session_id: str) -> str:
    """Match DSH `auto-memory.mjs` / `host-model-bridge.mjs` hashed session_id."""
    return "dsh-" + hashlib.sha256(raw_session_id.encode("utf-8")).hexdigest()[:24]


def _extract_host_transport_from_as_llm(as_llm_component: Any) -> Any | None:
    """Detect DSH `managed_backend.py` HostTransport attached to a ReMe BaseAsLLM component."""
    if as_llm_component is None:
        return None
    kwargs = getattr(as_llm_component, "kwargs", None)
    if not isinstance(kwargs, dict):
        return None
    client_kwargs = kwargs.get("client_kwargs")
    if not isinstance(client_kwargs, dict):
        return None
    http_client = client_kwargs.get("http_client")
    if http_client is None:
        return None
    transport = getattr(http_client, "_transport", None)
    if transport is None:
        return None
    # managed_backend.py HostTransport exposes `current = ContextVar("steno_exchange")` and `advance`
    current_var = getattr(transport, "current", None)
    if current_var is not None and getattr(current_var, "name", None) == HOST_EXCHANGE_CONTEXTVAR_NAME:
        return transport
    if getattr(transport, "is_steno_host_transport", False):
        return transport
    return None


def _is_host_transport_active(transport: Any) -> bool:
    """Check whether HostTransport's per-request `steno_exchange` ContextVar is currently bound."""
    if transport is None:
        return False
    current_var = getattr(transport, "current", None)
    if current_var is not None and hasattr(current_var, "get"):
        try:
            return current_var.get(None) is not None
        except LookupError:
            return False
    checker = getattr(transport, "is_active", None)
    if callable(checker):
        return bool(checker())
    return False


def _is_loopback_url(raw_url: str | None) -> tuple[bool, str | None]:
    """Return (is_loopback, hostname) for a URL string."""
    if not raw_url or not isinstance(raw_url, str) or not raw_url.strip():
        return False, None
    try:
        parsed = urlsplit(raw_url.strip())
    except ValueError:
        return False, None
    if parsed.scheme not in {"http", "https"}:
        return False, None
    host = (parsed.hostname or "").lower()
    if not host:
        return False, None
    return host in _LOOPBACK_HOSTS, host


def _is_host_placeholder(
    *,
    model_name: str,
    base_url: str,
    has_in_process_sentinel: bool,
) -> bool:
    """Detect DSH managed_backend placeholder env (`steno-host` / `http://steno.invalid/v1`)."""
    _, host = _is_loopback_url(base_url)
    if host in _HOST_PLACEHOLDER_HOSTS:
        return True
    if model_name.strip() == "steno-host" and has_in_process_sentinel:
        return True
    return False


def _read_workspace_dotenv(workspace_dir: Path) -> dict[str, str]:
    """Safely parse KEY=VALUE lines from workspace `.env` without modifying os.environ."""
    env_file = workspace_dir / ".env"
    if not env_file.is_file() or env_file.is_symlink():
        return {}
    out: dict[str, str] = {}
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key:
            out[key] = val
    return out


@dataclass(frozen=True)
class ModelResolution:
    """Redacted, auditable outcome of resolving who supplies the extraction model.

    Security invariant: NEVER stores raw API keys, tokens, or unredacted URLs.
    """

    available: bool
    purpose: ExtractionPurpose
    provider_source: str  # "dsh_host_model" | "reme_as_llm" | "env_config" | "direct_model" | "none"
    backend: str = ""
    model_name: str = ""
    endpoint_redacted: str = ""
    is_remote: bool = False
    is_host_model: bool = False
    has_credential: bool = False
    error_code: str | None = None
    reason: str = ""
    # Runtime handles (excluded from repr / public dict so internal objects & credentials never leak)
    as_llm_component: Any = field(default=None, repr=False)
    chat_model: Any = field(default=None, repr=False)
    host_transport: Any = field(default=None, repr=False)
    host_scope: HostContinuationScope | None = field(default=None, repr=False)

    def to_public_dict(self) -> dict[str, Any]:
        """Return safe, redacted metadata suitable for diagnostics, API responses, and logs."""
        return {
            "available": self.available,
            "purpose": self.purpose.value,
            "providerSource": self.provider_source,
            "backend": self.backend,
            "modelName": self.model_name,
            "endpoint": redact_url(self.endpoint_redacted) if self.endpoint_redacted else "",
            "isRemote": self.is_remote,
            "isHostModel": self.is_host_model,
            "hasCredential": self.has_credential,
            "errorCode": self.error_code,
            "reason": self.reason,
        }


def _evaluate_backend_config(
    *,
    purpose: ExtractionPurpose,
    provider_source: str,
    backend: str,
    model_name: str,
    base_url: str,
    host_url: str,
    has_api_key: bool,
    has_in_process_sentinel: bool,
    policy: ModelPolicy,
    as_llm_component: Any = None,
    host_transport: Any = None,
    host_scope: HostContinuationScope | None = None,
    reextract_grant: ReextractHostGrant | None = None,
    space_id: str | None = None,
    session_id: str | None = None,
    job_id: str | None = None,
) -> ModelResolution:
    norm_backend = (backend or "").strip()
    norm_model = (model_name or "").strip()
    raw_endpoint = (host_url if norm_backend == "ollama" else base_url).strip()
    redacted_endpoint = redact_url(raw_endpoint) if raw_endpoint else ""

    # 1. Check DSH Host Model path first (HostTransport or steno.invalid/steno-host placeholder).
    is_host_candidate = (
        host_transport is not None
        or host_scope is not None
        or _is_host_placeholder(
            model_name=norm_model,
            base_url=base_url,
            has_in_process_sentinel=has_in_process_sentinel,
        )
    )
    if is_host_candidate:
        if purpose == ExtractionPurpose.REEXTRACT:
            grant_ok = (
                policy.allow_host_model_for_reextract
                and reextract_grant is not None
                and reextract_grant.is_valid_for(space_id=space_id, job_id=job_id)
                and (host_transport is not None and _is_host_transport_active(host_transport))
            )
            if not grant_ok:
                return ModelResolution(
                    available=False,
                    purpose=purpose,
                    provider_source="dsh_host_model",
                    backend=norm_backend or "openai",
                    model_name=norm_model or "steno-host",
                    endpoint_redacted="host://in-process-continuation",
                    is_remote=False,
                    is_host_model=True,
                    has_credential=False,
                    error_code="BINDING_MISMATCH",
                    reason=(
                        "DSH host session model binding is scoped to live auto_memory turns and "
                        "cannot be misapplied to historical re-extraction without an explicit reextract grant"
                    ),
                )
        else:
            if not policy.allow_host_model_for_auto_memory:
                return ModelResolution(
                    available=False,
                    purpose=purpose,
                    provider_source="dsh_host_model",
                    backend=norm_backend or "openai",
                    model_name=norm_model or "steno-host",
                    endpoint_redacted="host://in-process-continuation",
                    is_remote=False,
                    is_host_model=True,
                    has_credential=False,
                    error_code="HOST_MODEL_DISABLED",
                    reason="DSH host model is disabled by adapter policy",
                )

        if host_scope is not None:
            ok, err = host_scope.verify_for_turn(space_id=space_id, session_id=session_id)
            if not ok:
                return ModelResolution(
                    available=False,
                    purpose=purpose,
                    provider_source="dsh_host_model",
                    backend=norm_backend or "openai",
                    model_name=norm_model or "steno-host",
                    endpoint_redacted="host://in-process-continuation",
                    is_remote=False,
                    is_host_model=True,
                    has_credential=False,
                    error_code="BINDING_MISMATCH",
                    reason=f"DSH host model binding rejected: {err}",
                )

        effective_transport = host_transport or (host_scope.transport if host_scope is not None else None)
        if effective_transport is None or not _is_host_transport_active(effective_transport):
            return ModelResolution(
                available=False,
                purpose=purpose,
                provider_source="dsh_host_model",
                backend=norm_backend or "openai",
                model_name=norm_model or "steno-host",
                endpoint_redacted="host://in-process-continuation",
                is_remote=False,
                is_host_model=True,
                has_credential=False,
                error_code="HOST_MODEL_UNBOUND",
                reason=(
                    "DSH host model placeholder detected without an active in-process "
                    "HostTransport continuation context; refusing to call steno.invalid"
                ),
            )

        return ModelResolution(
            available=True,
            purpose=purpose,
            provider_source="dsh_host_model",
            backend=norm_backend or "openai",
            model_name=norm_model or "steno-host",
            endpoint_redacted="host://in-process-continuation",
            is_remote=False,
            is_host_model=True,
            has_credential=True,
            reason="Using active DSH HostTransport session-bound continuation",
            as_llm_component=as_llm_component,
            host_transport=effective_transport,
            host_scope=host_scope,
        )

    # 2. Validate ReMe / env backend name and model presence.
    if not norm_backend:
        return ModelResolution(
            available=False,
            purpose=purpose,
            provider_source="none",
            error_code="MODEL_UNCONFIGURED",
            reason="LLM_BACKEND is empty; no model backend is configured",
        )
    if norm_backend not in SUPPORTED_REME_BACKENDS:
        return ModelResolution(
            available=False,
            purpose=purpose,
            provider_source=provider_source,
            backend=norm_backend,
            model_name=norm_model,
            endpoint_redacted=redacted_endpoint,
            error_code="MODEL_UNCONFIGURED",
            reason=f"Unsupported ReMe LLM backend: {norm_backend!r}",
        )
    if not norm_model:
        return ModelResolution(
            available=False,
            purpose=purpose,
            provider_source=provider_source,
            backend=norm_backend,
            endpoint_redacted=redacted_endpoint,
            error_code="MODEL_UNCONFIGURED",
            reason="LLM_MODEL_NAME is empty; no extraction model is configured",
        )

    # 3. Determine loopback vs remote and credential sufficiency per ReMe backend rules.
    if norm_backend == "ollama":
        effective_url = raw_endpoint or "http://127.0.0.1:11434"
        is_loopback, host = _is_loopback_url(effective_url)
        if host is None:
            return ModelResolution(
                available=False,
                purpose=purpose,
                provider_source=provider_source,
                backend=norm_backend,
                model_name=norm_model,
                endpoint_redacted=redact_url(effective_url),
                error_code="MODEL_UNCONFIGURED",
                reason="Invalid Ollama host URL",
            )
        is_remote = not is_loopback
        if is_remote and not policy.allow_remote_model:
            return ModelResolution(
                available=False,
                purpose=purpose,
                provider_source=provider_source,
                backend=norm_backend,
                model_name=norm_model,
                endpoint_redacted=redact_url(effective_url),
                is_remote=True,
                has_credential=False,
                error_code="REMOTE_MODEL_DISABLED",
                reason="Remote Ollama endpoint is blocked by default (allow_remote_model=False)",
            )
        return ModelResolution(
            available=True,
            purpose=purpose,
            provider_source=provider_source,
            backend=norm_backend,
            model_name=norm_model,
            endpoint_redacted=redact_url(effective_url),
            is_remote=is_remote,
            has_credential=True,
            reason=f"Using {'remote' if is_remote else 'local loopback'} Ollama model via {provider_source}",
            as_llm_component=as_llm_component,
        )

    # Non-ollama backends
    is_loopback, host = _is_loopback_url(raw_endpoint) if norm_backend in _BASE_URL_BACKENDS else (False, None)
    if norm_backend == "xai" and raw_endpoint:
        is_loopback, host = _is_loopback_url(raw_endpoint)

    # Check if genuinely configured (detect ReMe default.yaml empty-key / empty-url trap!).
    keyless_loopback_ok = is_loopback and norm_backend in _KEYLESS_LOOPBACK_BACKENDS
    if not has_api_key and not keyless_loopback_ok:
        return ModelResolution(
            available=False,
            purpose=purpose,
            provider_source="none",
            backend=norm_backend,
            model_name=norm_model,
            endpoint_redacted=redacted_endpoint,
            is_remote=not is_loopback,
            has_credential=False,
            error_code="MODEL_UNCONFIGURED",
            reason=(
                f"No model credentials or local loopback endpoint configured for backend {norm_backend!r} "
                "(configure DSH host model, local loopback LLM_BASE_URL, Ollama, or authorized LLM_API_KEY)"
            ),
        )

    # If base_url was supplied for a base_url backend, ensure it parses cleanly.
    if raw_endpoint and norm_backend in _BASE_URL_BACKENDS and host is None:
        return ModelResolution(
            available=False,
            purpose=purpose,
            provider_source=provider_source,
            backend=norm_backend,
            model_name=norm_model,
            endpoint_redacted=redacted_endpoint,
            has_credential=has_api_key,
            error_code="MODEL_UNCONFIGURED",
            reason="LLM_BASE_URL must be a valid http:// or https:// URL",
        )

    is_remote = not is_loopback
    if is_remote and not policy.allow_remote_model:
        return ModelResolution(
            available=False,
            purpose=purpose,
            provider_source=provider_source,
            backend=norm_backend,
            model_name=norm_model,
            endpoint_redacted=redacted_endpoint or f"provider://{norm_backend}",
            is_remote=True,
            has_credential=has_api_key,
            error_code="REMOTE_MODEL_DISABLED",
            reason=(
                f"Remote model target ({norm_backend}) is blocked by default "
                "(set allow_remote_model=True only with explicit user authorization)"
            ),
        )

    return ModelResolution(
        available=True,
        purpose=purpose,
        provider_source=provider_source,
        backend=norm_backend,
        model_name=norm_model,
        endpoint_redacted=redacted_endpoint or f"provider://{norm_backend}",
        is_remote=is_remote,
        has_credential=has_api_key or keyless_loopback_ok,
        reason=(
            f"Using {'authorized remote' if is_remote else 'local loopback'} "
            f"ReMe {norm_backend} model via {provider_source}"
        ),
        as_llm_component=as_llm_component,
    )


def resolve_model_binding(
    *,
    purpose: ExtractionPurpose,
    policy: ModelPolicy | None = None,
    app_context: Any = None,
    as_llm_component: Any = None,
    chat_model: Any = None,
    env: Mapping[str, str] | None = None,
    workspace_dir: str | Path | None = None,
    host_scope: HostContinuationScope | None = None,
    reextract_grant: ReextractHostGrant | None = None,
    space_id: str | None = None,
    session_id: str | None = None,
    job_id: str | None = None,
    as_llm_name: str = "default",
) -> ModelResolution:
    """Resolve who provides the available model for ``purpose`` without leaking secrets or making I/O calls."""
    pol = policy or ModelPolicy()

    # Path 0: Explicitly injected ChatModelBase / synthetic model (e.g. unit/E2E tests or direct embedding).
    if chat_model is not None:
        is_remote = bool(getattr(chat_model, "is_remote", False))
        is_host_model = bool(getattr(chat_model, "is_host_model", False))
        model_name = str(getattr(chat_model, "model", None) or getattr(chat_model, "model_name", "injected-model"))
        if is_host_model and purpose == ExtractionPurpose.REEXTRACT:
            if not (
                pol.allow_host_model_for_reextract
                and reextract_grant is not None
                and reextract_grant.is_valid_for(space_id=space_id, job_id=job_id)
            ):
                return ModelResolution(
                    available=False,
                    purpose=purpose,
                    provider_source="dsh_host_model",
                    backend="injected",
                    model_name=model_name,
                    is_remote=False,
                    is_host_model=True,
                    error_code="BINDING_MISMATCH",
                    reason="Injected host-session model cannot be used for historical re-extraction without a reextract grant",
                )
        if is_remote and not pol.allow_remote_model:
            return ModelResolution(
                available=False,
                purpose=purpose,
                provider_source="direct_model",
                backend="injected",
                model_name=model_name,
                is_remote=True,
                error_code="REMOTE_MODEL_DISABLED",
                reason="Injected remote model is blocked by default (allow_remote_model=False)",
            )
        return ModelResolution(
            available=True,
            purpose=purpose,
            provider_source="dsh_host_model" if is_host_model else "direct_model",
            backend="injected",
            model_name=model_name,
            endpoint_redacted="in-process://direct-model",
            is_remote=is_remote,
            is_host_model=is_host_model,
            has_credential=True,
            reason="Using directly injected local/host chat model",
            chat_model=chat_model,
            host_scope=host_scope,
        )

    # Path 1: Resolve ReMe 3.4.1 `as_llm` component from app_context or direct parameter.
    comp = as_llm_component
    if comp is None and app_context is not None:
        components = getattr(app_context, "components", None)
        if isinstance(components, dict):
            # ReMe indexes by ComponentEnum.AS_LLM ("as_llm") or string "as_llm"
            bucket = components.get("as_llm")
            if bucket is None:
                for k, v in components.items():
                    if getattr(k, "value", k) == "as_llm":
                        bucket = v
                        break
            if isinstance(bucket, dict):
                comp = bucket.get(as_llm_name)

    if comp is not None:
        kwargs = getattr(comp, "kwargs", {}) or {}
        cred = kwargs.get("credential") if isinstance(kwargs.get("credential"), dict) else {}
        backend = str(getattr(comp, "backend", None) or kwargs.get("backend") or "")
        model_name = str(kwargs.get("model") or getattr(comp, "model_name", "") or "")
        raw_api_key = str(cred.get("api_key") or "").strip()
        base_url = str(cred.get("base_url") or cred.get("api_host") or "").strip()
        host_url = str(cred.get("host") or "").strip()
        host_transport = _extract_host_transport_from_as_llm(comp)

        return _evaluate_backend_config(
            purpose=purpose,
            provider_source="reme_as_llm",
            backend=backend,
            model_name=model_name,
            base_url=base_url,
            host_url=host_url,
            has_api_key=bool(raw_api_key and raw_api_key != "in-process"),
            has_in_process_sentinel=(raw_api_key == "in-process"),
            policy=pol,
            as_llm_component=comp,
            host_transport=host_transport,
            host_scope=host_scope,
            reextract_grant=reextract_grant,
            space_id=space_id,
            session_id=session_id,
            job_id=job_id,
        )

    # Path 2: Explicit ReMe/DSH env dict (never scrapes unrelated OPENAI_API_KEY/etc.)
    merged_env: dict[str, str] = {}
    if pol.allow_workspace_dotenv and workspace_dir is not None:
        merged_env.update(_read_workspace_dotenv(Path(workspace_dir).resolve()))
    if env is not None:
        for k in ("LLM_BACKEND", "LLM_MODEL_NAME", "LLM_API_KEY", "LLM_BASE_URL", "OLLAMA_HOST"):
            if k in env and env[k] is not None:
                merged_env[k] = str(env[k])

    has_any_llm_env = any(
        merged_env.get(k, "").strip()
        for k in ("LLM_BACKEND", "LLM_MODEL_NAME", "LLM_API_KEY", "LLM_BASE_URL", "OLLAMA_HOST")
    )
    if not has_any_llm_env and host_scope is None:
        return ModelResolution(
            available=False,
            purpose=purpose,
            provider_source="none",
            error_code="MODEL_UNCONFIGURED",
            reason="No ReMe as_llm component, DSH host model, or LLM_* configuration is present",
        )

    backend = merged_env.get("LLM_BACKEND", "openai")
    model_name = merged_env.get("LLM_MODEL_NAME", "")
    raw_api_key = merged_env.get("LLM_API_KEY", "").strip()
    base_url = merged_env.get("LLM_BASE_URL", "").strip()
    host_url = merged_env.get("OLLAMA_HOST", "").strip() or base_url

    return _evaluate_backend_config(
        purpose=purpose,
        provider_source="env_config",
        backend=backend,
        model_name=model_name,
        base_url=base_url,
        host_url=host_url,
        has_api_key=bool(raw_api_key and raw_api_key != "in-process"),
        has_in_process_sentinel=(raw_api_key == "in-process"),
        policy=pol,
        host_scope=host_scope,
        reextract_grant=reextract_grant,
        space_id=space_id,
        session_id=session_id,
        job_id=job_id,
    )
