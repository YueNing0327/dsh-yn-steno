"""Shared five-field extraction adapter for both background auto-write and re-extraction.

Supports:
- Real DSH HostTransport (`stenoPrompt`/`stenoResume` continuation via ReMe `as_llm`)
- Real ReMe 3.4.1 `BaseAsLLM` / AgentScope `ChatModelBase` (streaming & non-streaming)
- Explicit ReMe `LLM_*` / local loopback / Ollama configurations
- Cancellation (`CancelToken` / `asyncio.CancelledError` / host abort), strict timeouts,
  single bounded schema correction retry, and fail-closed error handling with zero
  credential leakage.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping
import contextvars
from dataclasses import dataclass, field
import inspect
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from .errors import (
    ModelAdapterError,
    ModelBindingError,
    ModelCallError,
    ModelCancelledError,
    ModelOutputError,
    ModelTimeoutError,
    ModelUnavailableError,
    RemoteModelDisabledError,
    redact_secrets,
)
from .prompt import (
    build_correction_messages,
    build_extraction_messages,
    parse_five_field_response,
)
from .resolver import (
    ExtractionPurpose,
    HOST_EXCHANGE_CONTEXTVAR_NAME,
    HostContinuationScope,
    ModelPolicy,
    ModelResolution,
    ReextractHostGrant,
    _is_host_transport_active,
    _is_loopback_url,
    resolve_model_binding,
)


class CancelToken:
    """Thread-safe and asyncio-aware cancellation token bridging DSH AbortSignal / UI cancel."""

    def __init__(self, *, check_fn: Callable[[], bool] | None = None) -> None:
        self._thread_event = threading.Event()
        self._reason: str = ""
        self._check_fn = check_fn
        self._lock = threading.Lock()
        self._async_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    @property
    def is_cancelled(self) -> bool:
        if self._thread_event.is_set():
            return True
        if self._check_fn is not None:
            try:
                if self._check_fn():
                    self.cancel("external signal aborted")
                    return True
            except Exception:
                return True
        return False

    @property
    def reason(self) -> str:
        return self._reason or "cancelled"

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            if not self._reason:
                self._reason = redact_secrets(str(reason or "cancelled"))
            self._thread_event.set()
            waiters = list(self._async_waiters)
        for loop, ev in waiters:
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(ev.set)
                except RuntimeError:
                    pass

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled:
            raise ModelCancelledError(f"Model extraction cancelled: {self.reason}")

    async def wait_async(self, *, poll_interval: float = 0.05) -> None:
        if self.is_cancelled:
            return
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        with self._lock:
            if self._thread_event.is_set():
                return
            self._async_waiters.append((loop, ev))
        try:
            if self._check_fn is None:
                await ev.wait()
            else:
                while not self.is_cancelled:
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=poll_interval)
                        return
                    except asyncio.TimeoutError:
                        continue
        finally:
            with self._lock:
                self._async_waiters = [(l, e) for (l, e) in self._async_waiters if e is not ev]


@dataclass(frozen=True)
class ExtractionResult:
    """Validated five-field extraction result with redacted provenance metadata."""

    actions: list[dict[str, Any]]
    resolution: ModelResolution
    attempts: int
    used_correction: bool
    elapsed_ms: int
    order_id: str = ""
    request_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "orderId": self.order_id,
            "requestSha256": self.request_sha256,
            "actionsCount": len(self.actions),
            "attempts": self.attempts,
            "usedCorrection": self.used_correction,
            "elapsedMs": self.elapsed_ms,
            "model": self.resolution.to_public_dict(),
        }


def _to_agentscope_messages(messages: list[dict[str, str]]) -> list[Any]:
    """Convert plain role/content dicts into AgentScope Msg objects when available."""
    try:
        from agentscope.message import Msg, TextBlock
    except ImportError:
        return [dict(m) for m in messages]

    converted: list[Any] = []
    for msg in messages:
        role = msg["role"]
        name = "system" if role == "system" else ("assistant" if role == "assistant" else "user")
        converted.append(Msg(name=name, role=role, content=[TextBlock(text=msg["content"])]))
    return converted


def _extract_text_from_response(response: Any) -> str:
    """Extract visible text from a ChatResponse, OpenAI dict, or plain string (ignoring thinking blocks)."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        # OpenAI ChatCompletion dict shape
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"]
        if isinstance(response.get("content"), str):
            return response["content"]

    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
            if btype == "tool_call":
                raise ModelOutputError(
                    "Model attempted an unexpected tool call during JSON five-field extraction",
                    error_code="UNEXPECTED_TOOL_CALL",
                )
            if btype == "thinking":
                continue
            if btype == "text":
                text = getattr(block, "text", None) if not isinstance(block, dict) else block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


async def _consume_chat_response(result: Any, cancel_token: CancelToken | None) -> str:
    """Consume either a single ChatResponse or an AsyncGenerator[ChatResponse, None]."""
    if inspect.isasyncgen(result) or isinstance(result, AsyncIterator):
        last_text = ""
        accumulated: list[str] = []
        try:
            async for chunk in result:
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                finished_reason = getattr(chunk, "finished_reason", None)
                if finished_reason is not None and str(getattr(finished_reason, "value", finished_reason)).lower() == "interrupted":
                    raise ModelCancelledError("Model stream interrupted")
                piece = _extract_text_from_response(chunk)
                # AgentScope streaming yields cumulative ChatResponse snapshots by default;
                # detect cumulative prefix vs delta cleanly.
                if piece:
                    if last_text and piece.startswith(last_text):
                        last_text = piece
                    else:
                        accumulated.append(piece)
                        last_text = "".join(accumulated)
        finally:
            aclose = getattr(result, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    pass
        return last_text

    finished_reason = getattr(result, "finished_reason", None)
    if finished_reason is not None and str(getattr(finished_reason, "value", finished_reason)).lower() == "interrupted":
        raise ModelCancelledError("Model call interrupted")
    return _extract_text_from_response(result)


def _raise_for_unavailable_resolution(res: ModelResolution) -> None:
    code = res.error_code or "MODEL_UNCONFIGURED"
    if code == "REMOTE_MODEL_DISABLED":
        raise RemoteModelDisabledError(res.reason, details=res.to_public_dict())
    if code in {"BINDING_MISMATCH", "HOST_MODEL_UNBOUND", "HOST_MODEL_DISABLED"}:
        raise ModelBindingError(res.reason, error_code=code, details=res.to_public_dict())
    raise ModelUnavailableError(res.reason, error_code=code, details=res.to_public_dict())


def _is_timeout_exception(exc: BaseException) -> bool:
    """Return True if ``exc`` (or its direct cause) represents a transport/SDK timeout."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, TimeoutError):
            return True
        if type(cur).__name__.endswith(("TimeoutError", "TimeoutException")):
            return True
        try:
            import httpx

            if isinstance(cur, httpx.TimeoutException):
                return True
        except ImportError:
            pass
        try:
            import openai

            if isinstance(cur, openai.APITimeoutError):
                return True
        except ImportError:
            pass
        cur = cur.__cause__ or cur.__context__
    return False


async def _materialize_as_llm_model(comp: Any, resolution: ModelResolution) -> Any:
    """Initialize a ReMe `BaseAsLLM` model safely, protecting loopback endpoints from ambient HTTP_PROXY."""
    if (
        getattr(comp, "_model", None) is None
        and not resolution.is_remote
        and not resolution.is_host_model
        and resolution.backend in {"openai", "openai_response"}
    ):
        comp_kwargs = getattr(comp, "kwargs", None)
        if isinstance(comp_kwargs, dict):
            orig_client_kwargs = comp_kwargs.get("client_kwargs")
            has_http_client = isinstance(orig_client_kwargs, dict) and orig_client_kwargs.get("http_client") is not None
            orig_credential = comp_kwargs.get("credential")
            needs_local_key = (
                isinstance(orig_credential, dict)
                and not str(orig_credential.get("api_key") or "").strip()
            )
            if not has_http_client or needs_local_key:
                import httpx

                loopback_client = None if has_http_client else httpx.AsyncClient(trust_env=False)
                had_client_kwargs = "client_kwargs" in comp_kwargs
                had_credential = "credential" in comp_kwargs
                try:
                    if loopback_client is not None:
                        merged_ck = dict(orig_client_kwargs) if isinstance(orig_client_kwargs, dict) else {}
                        merged_ck["http_client"] = loopback_client
                        merged_ck.setdefault("max_retries", 0)
                        comp_kwargs["client_kwargs"] = merged_ck
                    if needs_local_key:
                        merged_cred = dict(orig_credential)
                        merged_cred["api_key"] = "local"
                        comp_kwargs["credential"] = merged_cred
                    return comp.model
                except Exception:
                    if loopback_client is not None and getattr(comp, "_model", None) is None:
                        try:
                            await loopback_client.aclose()
                        except Exception:
                            pass
                    raise
                finally:
                    if had_client_kwargs:
                        comp_kwargs["client_kwargs"] = orig_client_kwargs
                    else:
                        comp_kwargs.pop("client_kwargs", None)
                    if had_credential:
                        comp_kwargs["credential"] = orig_credential
                    else:
                        comp_kwargs.pop("credential", None)
    return comp.model


def _build_reme_as_llm_from_env(
    resolution: ModelResolution,
    env: Mapping[str, str],
) -> tuple[Any, Callable[[], Any] | None]:
    """Construct a scoped ReMe BaseAsLLM from explicit env config (never scraping ambient env).

    Returns (as_llm_component, optional_async_cleanup).
    """
    import httpx
    from reme.components import as_llm as as_llm_mod  # noqa: F401
    from reme.core.registry import R
    from reme.enumeration import ComponentEnum

    backend = resolution.backend
    comp_cls = R.get(ComponentEnum.AS_LLM, backend)
    if comp_cls is None:
        raise ModelUnavailableError(
            f"ReMe as_llm backend {backend!r} is not registered in this runtime",
            error_code="MODEL_UNCONFIGURED",
        )

    credential: dict[str, Any] = {}
    raw_api_key = str(env.get("LLM_API_KEY") or "").strip()
    raw_base_url = str(env.get("LLM_BASE_URL") or "").strip()
    raw_ollama_host = str(env.get("OLLAMA_HOST") or raw_base_url).strip()

    kwargs: dict[str, Any] = {
        "backend": backend,
        "model": resolution.model_name,
        "stream": False,
        "max_retries": 0,
    }
    owned_client: httpx.AsyncClient | None = None

    if backend == "ollama":
        if raw_ollama_host:
            credential["host"] = raw_ollama_host
    else:
        if raw_api_key:
            credential["api_key"] = raw_api_key
        elif backend in {"openai", "openai_response"} and _is_loopback_url(raw_base_url)[0]:
            # Match managed_backend.py: OpenAI SDK requires a non-empty placeholder key for keyless local servers.
            credential["api_key"] = "local"
        if raw_base_url:
            if backend == "xai":
                credential["api_host"] = raw_base_url
            else:
                credential["base_url"] = raw_base_url
        if backend in {"openai", "openai_response"}:
            # Explicit trust_env=False prevents proxy/ambient-env hijacking on loopback requests.
            owned_client = httpx.AsyncClient(trust_env=False)
            kwargs["client_kwargs"] = {"http_client": owned_client, "max_retries": 0}

    kwargs["credential"] = credential
    comp = comp_cls(**kwargs)

    async def _cleanup() -> None:
        try:
            await comp.close()
        finally:
            if owned_client is not None:
                await owned_client.aclose()

    return comp, _cleanup


class FiveFieldModelExtractor:
    """Shared five-field extraction adapter for both auto_memory and direct_reextract.

    Callable synchronously (`extractor(order) -> list[dict]`) for direct plug-in into
    `backend/steno_direct`'s `DirectIngestEngine` and `ReextractService`, and natively
    awaitable via `await extractor.extract_async(order)`.
    """

    def __init__(
        self,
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
        loop: asyncio.AbstractEventLoop | None = None,
        host_context: contextvars.Context | None = None,
        cancel_token: CancelToken | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.purpose = purpose
        self.policy = policy or ModelPolicy()
        self.app_context = app_context
        self.as_llm_component = as_llm_component
        self.chat_model = chat_model
        self._env = dict(env) if env is not None else None
        self.workspace_dir = Path(workspace_dir).resolve() if workspace_dir is not None else None
        self.host_scope = host_scope
        self.reextract_grant = reextract_grant
        self.space_id = space_id
        self.session_id = session_id
        self.job_id = job_id
        self.as_llm_name = as_llm_name
        self._loop = loop
        # NEVER carry a live auto_memory contextvars.Context (which may hold HostTransport's
        # `steno_exchange` ContextVar) into historical REEXTRACT!
        self._host_context = host_context if purpose == ExtractionPurpose.AUTO_MEMORY else None
        self.cancel_token = cancel_token
        self.timeout_seconds = (
            float(timeout_seconds) if timeout_seconds is not None else float(self.policy.default_timeout_seconds)
        )

    def resolve(self, *, session_id: str | None = None) -> ModelResolution:
        """Inspect and validate the currently configured model binding without making network calls."""
        return resolve_model_binding(
            purpose=self.purpose,
            policy=self.policy,
            app_context=self.app_context,
            as_llm_component=self.as_llm_component,
            chat_model=self.chat_model,
            env=self._env,
            workspace_dir=self.workspace_dir,
            host_scope=self.host_scope,
            reextract_grant=self.reextract_grant,
            space_id=self.space_id,
            session_id=session_id or self.session_id,
            job_id=self.job_id,
            as_llm_name=self.as_llm_name,
        )

    def _verify_runtime_binding(
        self,
        resolution: ModelResolution,
        *,
        order_session_id: str | None,
    ) -> None:
        """Re-check host/session binding invariants immediately before and after every model call."""
        if not resolution.available:
            _raise_for_unavailable_resolution(resolution)
        if resolution.is_host_model:
            if self.purpose == ExtractionPurpose.REEXTRACT:
                if not (
                    self.policy.allow_host_model_for_reextract
                    and self.reextract_grant is not None
                    and self.reextract_grant.is_valid_for(space_id=self.space_id, job_id=self.job_id)
                ):
                    raise ModelBindingError(
                        "Refusing to apply DSH live-session host binding to historical re-extraction",
                        error_code="BINDING_MISMATCH",
                        details=resolution.to_public_dict(),
                    )
            if resolution.host_scope is not None:
                ok, err = resolution.host_scope.verify_for_turn(
                    space_id=self.space_id,
                    session_id=order_session_id or self.session_id,
                )
                if not ok:
                    raise ModelBindingError(
                        f"DSH host binding check failed: {err}",
                        error_code="BINDING_MISMATCH",
                        details=resolution.to_public_dict(),
                    )
            if resolution.host_transport is not None and not _is_host_transport_active(resolution.host_transport):
                raise ModelBindingError(
                    "DSH HostTransport continuation context expired or became inactive",
                    error_code="HOST_MODEL_UNBOUND",
                    details=resolution.to_public_dict(),
                )

    async def _invoke_model_once(
        self,
        model_callable: Any,
        messages: list[dict[str, str]],
        *,
        remaining_timeout: float,
        cancel_token: CancelToken | None,
    ) -> str:
        if remaining_timeout <= 0:
            raise ModelTimeoutError("Model extraction timed out before dispatch")
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        # Pass AgentScope Msg objects when target looks like AgentScope ChatModelBase, else plain dicts.
        use_as_msgs = False
        try:
            from agentscope.model import ChatModelBase

            use_as_msgs = isinstance(model_callable, ChatModelBase)
        except ImportError:
            use_as_msgs = False
        if not use_as_msgs and getattr(model_callable, "expects_agentscope_messages", False):
            use_as_msgs = True

        wire_messages = _to_agentscope_messages(messages) if use_as_msgs else [dict(m) for m in messages]

        async def _call() -> str:
            raw_res = model_callable(wire_messages)
            if inspect.isawaitable(raw_res):
                raw_res = await raw_res
            return await _consume_chat_response(raw_res, cancel_token)

        call_task = asyncio.create_task(_call())
        cancel_task: asyncio.Task[None] | None = None
        if cancel_token is not None:
            cancel_task = asyncio.create_task(cancel_token.wait_async())

        wait_tasks: set[asyncio.Task[Any]] = {call_task}
        if cancel_task is not None:
            wait_tasks.add(cancel_task)

        try:
            done, _ = await asyncio.wait(
                wait_tasks,
                timeout=remaining_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                # Cancel call_task AFTER observing timeout so ChatModelBase converting
                # CancelledError into FinishedReason.INTERRUPTED never masks ModelTimeoutError.
                call_task.cancel()
                await asyncio.gather(call_task, return_exceptions=True)
                raise ModelTimeoutError(f"Model call exceeded timeout ({remaining_timeout:.2f}s)")
            if cancel_task is not None and cancel_task in done:
                if not call_task.done():
                    call_task.cancel()
                await asyncio.gather(call_task, return_exceptions=True)
                raise ModelCancelledError(f"Model call cancelled: {cancel_token.reason}")
            return await call_task
        except asyncio.TimeoutError as exc:
            if not call_task.done():
                call_task.cancel()
            await asyncio.gather(call_task, return_exceptions=True)
            raise ModelTimeoutError(f"Model call exceeded timeout ({remaining_timeout:.2f}s)") from exc
        except asyncio.CancelledError as exc:
            if not call_task.done():
                call_task.cancel()
            await asyncio.gather(call_task, return_exceptions=True)
            raise ModelCancelledError("Model call cancelled by runtime") from exc
        except ModelAdapterError:
            raise
        except Exception as exc:
            if _is_timeout_exception(exc):
                raise ModelTimeoutError(
                    f"Model call timed out ({type(exc).__name__}): {redact_secrets(str(exc))}",
                ) from None
            raise ModelCallError(
                f"Model call failed ({type(exc).__name__}): {redact_secrets(str(exc))}",
                retryable=False,
            ) from None
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)

    async def extract_async(
        self,
        order: dict[str, Any],
        *,
        cancel_token: CancelToken | None = None,
        timeout_seconds: float | None = None,
    ) -> ExtractionResult:
        """Execute strict five-field extraction for one work-queue order."""
        token = cancel_token or self.cancel_token
        if token is not None:
            token.raise_if_cancelled()

        effective_timeout = float(timeout_seconds) if timeout_seconds is not None else self.timeout_seconds
        deadline = time.monotonic() + max(0.05, effective_timeout)
        started = time.monotonic()

        # Extract turn session_id for binding verification.
        turn_meta = order.get("turn") if isinstance(order, dict) and isinstance(order.get("turn"), dict) else {}
        order_session_id = str(turn_meta.get("session_id") or "") or None
        order_id = str(order.get("order_id") or "") if isinstance(order, dict) else ""
        request_sha256 = str(order.get("request_sha256") or "") if isinstance(order, dict) else ""

        # Step 1: Resolve and verify model binding BEFORE constructing any client.
        resolution = self.resolve(session_id=order_session_id)
        self._verify_runtime_binding(resolution, order_session_id=order_session_id)

        # Step 2: Build strict minimal messages (ONLY verbatim user turn(s) + prior long-term candidates).
        live = self.purpose == ExtractionPurpose.AUTO_MEMORY
        raw_batch = order.get("batch_turns") if isinstance(order, dict) else None
        batch_size = len(raw_batch) if isinstance(raw_batch, list) and len(raw_batch) > 1 else 0
        messages, prior_items = build_extraction_messages(order, live=live)
        live_history = json.loads(messages[1]["content"])["history"] if live else None

        # Step 3: Materialize model callable cleanly (lazy init only after policy passed).
        cleanup_fn: Callable[[], Any] | None = None
        model_callable: Any
        if resolution.chat_model is not None:
            model_callable = resolution.chat_model
        elif resolution.as_llm_component is not None:
            try:
                model_callable = await _materialize_as_llm_model(resolution.as_llm_component, resolution)
            except Exception as exc:
                raise ModelCallError(
                    f"Failed to initialize ReMe as_llm model: {redact_secrets(str(exc))}",
                ) from None
        elif resolution.provider_source == "env_config":
            merged_env: dict[str, str] = {}
            if self.policy.allow_workspace_dotenv and self.workspace_dir is not None:
                from .resolver import _read_workspace_dotenv

                merged_env.update(_read_workspace_dotenv(self.workspace_dir))
            if self._env is not None:
                merged_env.update(self._env)
            comp, cleanup_fn = _build_reme_as_llm_from_env(resolution, merged_env)
            model_callable = comp.model
        else:
            raise ModelUnavailableError("Resolved model has no executable handle", details=resolution.to_public_dict())

        # Step 4: Execute initial attempt + at most `policy.max_corrections` explicit correction turn.
        max_corrections = max(0, min(int(self.policy.max_corrections), 1))
        attempts = 0
        used_correction = False
        current_messages = messages
        last_validation_error = ""

        try:
            for attempt_idx in range(max_corrections + 1):
                attempts += 1
                if token is not None:
                    token.raise_if_cancelled()
                self._verify_runtime_binding(resolution, order_session_id=order_session_id)

                remaining = deadline - time.monotonic()
                raw_text = await self._invoke_model_once(
                    model_callable,
                    current_messages,
                    remaining_timeout=remaining,
                    cancel_token=token,
                )

                # Re-verify binding & cancellation AFTER receiving output (prevent stale-route commit!).
                if token is not None:
                    token.raise_if_cancelled()
                self._verify_runtime_binding(resolution, order_session_id=order_session_id)

                try:
                    actions = parse_five_field_response(
                        raw_text,
                        prior_items,
                        live_history=live_history,
                        batch_size=batch_size,
                    )
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    return ExtractionResult(
                        actions=actions,
                        resolution=resolution,
                        attempts=attempts,
                        used_correction=used_correction,
                        elapsed_ms=elapsed_ms,
                        order_id=order_id,
                        request_sha256=request_sha256,
                    )
                except ValueError as val_exc:
                    last_validation_error = redact_secrets(str(val_exc))
                    if attempt_idx < max_corrections:
                        used_correction = True
                        current_messages = build_correction_messages(
                            messages,
                            bad_assistant_text=raw_text,
                            validation_error=last_validation_error,
                            live=live,
                            batch_size=batch_size,
                        )
                        continue
                    raise ModelOutputError(
                        f"Five-field validation failed after {attempts} attempt(s): {last_validation_error}",
                        details={
                            "orderId": order_id,
                            "attempts": attempts,
                            "model": resolution.to_public_dict(),
                        },
                    ) from None
        finally:
            if cleanup_fn is not None:
                try:
                    res_cleanup = cleanup_fn()
                    if inspect.isawaitable(res_cleanup):
                        await res_cleanup
                except Exception:
                    pass

        raise ModelOutputError(f"Five-field extraction failed: {last_validation_error}")

    def extract(
        self,
        order: dict[str, Any],
        *,
        cancel_token: CancelToken | None = None,
        timeout_seconds: float | None = None,
    ) -> ExtractionResult:
        """Thread-safe synchronous entry point for worker threads (`DirectIngestEngine` / `ReextractService`).

        When a bound event loop (`self._loop`) is provided and running on another thread:
        - For AUTO_MEMORY: dispatches inside `self._host_context` (if captured) so DSH
          `HostTransport`'s `steno_exchange` ContextVar remains bound to the exact caller request.
        - For REEXTRACT: dispatches on `self._loop` inside a FRESH clean `contextvars.Context()`
          so no live session's `steno_exchange` ContextVar can ever leak into historical re-extraction.
        """
        effective_timeout = float(timeout_seconds) if timeout_seconds is not None else self.timeout_seconds
        coro = self.extract_async(order, cancel_token=cancel_token, timeout_seconds=effective_timeout)

        # If bound to a live event loop running in another thread (e.g. FastAPI/Uvicorn loop):
        if self._loop is not None and self._loop.is_running():
            try:
                running_here = asyncio.get_running_loop()
            except RuntimeError:
                running_here = None
            if running_here is self._loop:
                coro.close()
                raise RuntimeError("Cannot call synchronous extract() directly from its own running event loop; use await extract_async()")

            future: asyncio.Future[ExtractionResult] | Any
            if self.purpose == ExtractionPurpose.AUTO_MEMORY and self._host_context is not None:
                # Preserve the exact per-request ContextVar (HostTransport.current) on the target loop!
                from concurrent.futures import Future as ThreadFuture

                tfut: ThreadFuture[ExtractionResult] = ThreadFuture()
                scheduled_task: list[asyncio.Task[ExtractionResult]] = []

                def _schedule_in_ctx() -> None:
                    try:
                        task = self._host_context.run(asyncio.ensure_future, coro, loop=self._loop)  # type: ignore[union-attr]
                        scheduled_task.append(task)
                    except BaseException as exc:
                        tfut.set_exception(exc)
                        return

                    def _done(done_task: asyncio.Task[ExtractionResult]) -> None:
                        if tfut.done():
                            return
                        if done_task.cancelled():
                            tfut.set_exception(ModelCancelledError("Model extraction task cancelled"))
                        elif (err := done_task.exception()) is not None:
                            tfut.set_exception(err)
                        else:
                            tfut.set_result(done_task.result())

                    task.add_done_callback(_done)

                self._loop.call_soon_threadsafe(_schedule_in_ctx)
                try:
                    return tfut.result(timeout=effective_timeout + 5.0)
                except TimeoutError as exc:
                    if scheduled_task:
                        self._loop.call_soon_threadsafe(scheduled_task[0].cancel)
                    raise ModelTimeoutError(f"Model extraction exceeded timeout ({effective_timeout:.2f}s)") from exc

            # For REEXTRACT (or when no host_context exists): run in a strictly clean Context!
            from concurrent.futures import Future as ThreadFuture

            tfut = ThreadFuture()
            clean_ctx = contextvars.Context()
            scheduled_clean_task: list[asyncio.Task[ExtractionResult]] = []

            def _schedule_clean() -> None:
                try:
                    task = clean_ctx.run(asyncio.ensure_future, coro, loop=self._loop)
                    scheduled_clean_task.append(task)
                except BaseException as exc:
                    tfut.set_exception(exc)
                    return

                def _done(done_task: asyncio.Task[ExtractionResult]) -> None:
                    if tfut.done():
                        return
                    if done_task.cancelled():
                        tfut.set_exception(ModelCancelledError("Model extraction task cancelled"))
                    elif (err := done_task.exception()) is not None:
                        tfut.set_exception(err)
                    else:
                        tfut.set_result(done_task.result())

                task.add_done_callback(_done)

            self._loop.call_soon_threadsafe(_schedule_clean)
            try:
                return tfut.result(timeout=effective_timeout + 5.0)
            except TimeoutError as exc:
                if scheduled_clean_task:
                    self._loop.call_soon_threadsafe(scheduled_clean_task[0].cancel)
                raise ModelTimeoutError(f"Model extraction exceeded timeout ({effective_timeout:.2f}s)") from exc

        # Standalone synchronous invocation (no external running loop).
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        coro.close()
        raise RuntimeError("Running inside an active event loop without a separate worker thread; use await extract_async()")

    def __call__(self, order: dict[str, Any]) -> list[dict[str, Any]]:
        """Drop-in extractor callable for `backend/steno_direct` (`DirectIngestEngine` & `ReextractService`)."""
        return self.extract(order).actions

    def __repr__(self) -> str:
        return (
            f"FiveFieldModelExtractor(purpose={self.purpose.value!r}, "
            f"space_id={self.space_id!r}, allow_remote={self.policy.allow_remote_model})"
        )
