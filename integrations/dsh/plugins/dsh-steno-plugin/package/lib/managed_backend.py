"""Run one desktop-owned Steno HTTP application. stdin EOF releases the instance."""

import asyncio
import importlib
import json
import os
import socket
import sys
import threading
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from secrets import token_hex
from urllib.parse import urlsplit

import httpx
import uvicorn
from fastapi import HTTPException

os.environ.setdefault("STENO_LIVE_BATCH_SIZE", "4")

from reme.config import resolve_app_config
from reme.core.application import Application
from reme.schema import Request

try:
    from reme.direct.config import is_remote_model_env_allowed
    from reme.direct.lifecycle import META_REEXTRACT_LIFECYCLE_HOOK_KEY
    from reme.direct.model_bridge import (
        META_HOST_SCOPE_KEY,
        META_MODEL_POLICY_KEY,
        META_REEXTRACT_GRANT_KEY,
        META_SPACE_ID_KEY,
    )
    from reme.direct._vendor.steno_model_adapter import HostContinuationScope, ModelPolicy
except ImportError:  # pragma: no cover - compatibility with ReMe builds lacking reme.direct
    is_remote_model_env_allowed = None
    META_REEXTRACT_LIFECYCLE_HOOK_KEY = "__steno_direct_reextract_lifecycle_hook"
    META_HOST_SCOPE_KEY = "__steno_direct_host_scope"
    META_MODEL_POLICY_KEY = "__steno_direct_model_policy"
    META_REEXTRACT_GRANT_KEY = "__steno_direct_reextract_grant"
    META_SPACE_ID_KEY = "__steno_direct_space_id"
    HostContinuationScope = None
    ModelPolicy = None

try:
    from reme.direct.shared_embedding import (
        SharedEmbeddingClientConfig,
        bind_shared_embedding_to_app,
        register_shared_embedding_backend,
    )
except ImportError:  # pragma: no cover - compatibility with ReMe builds lacking shared_embedding
    SharedEmbeddingClientConfig = None
    bind_shared_embedding_to_app = None
    register_shared_embedding_backend = None

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "on", "yes"})
ENV_REEXTRACT_JOINT_06B = "STENO_REEXTRACT_JOINT_06B"
_JOINT_MODULE_NAME = "reme.direct.joint"
_LIFECYCLE_HOOK_METHODS = (
    "on_preview",
    "prepare_shadow",
    "prepare_backup",
    "commit_swap",
    "abort_shadow",
    "pre_rollback",
    "on_rollback",
)
_MANAGED_DIRECT_JOBS = (
    ("direct_reextract", "direct_reextract_step"),
    ("direct_queue", "direct_queue_step"),
)


def _remote_model_env_authorized() -> bool:
    if is_remote_model_env_allowed is not None:
        return bool(is_remote_model_env_allowed())
    raw = os.getenv("REME_STENO_DIRECT_ALLOW_REMOTE_MODEL")
    return raw is not None and raw.strip().lower() in _TRUTHY_ENV_VALUES


def _joint_06b_env_enabled() -> bool:
    raw = os.getenv(ENV_REEXTRACT_JOINT_06B)
    return raw is not None and raw.strip().lower() in _TRUTHY_ENV_VALUES


def _is_valid_lifecycle_hook(obj) -> bool:
    if callable(obj):
        return True
    return any(callable(getattr(obj, attr, None)) for attr in _LIFECYCLE_HOOK_METHODS)


class _UnavailableJointReextractHook:
    """Fail-closed placeholder installed when STENO_REEXTRACT_JOINT_06B=1 but reme.direct.joint is unavailable."""

    hook_name = "joint_06b_unavailable"

    def __init__(self, reason: str) -> None:
        self._reason = str(reason or "reme.direct.joint hook is unavailable")

    def _blocked(self) -> dict:
        return {
            "ok": False,
            "errorCode": "JOINT_06B_HOOK_UNAVAILABLE",
            "error": self._reason,
        }

    def on_preview(self, _ctx):
        return self._blocked()

    def prepare_shadow(self, _ctx):
        return self._blocked()

    def pre_rollback(self, _ctx):
        return self._blocked()


def register_reextract_lifecycle_hook(app, hook_or_factory):
    """Trusted server-side registration for reextract lifecycle hooks (never exposed to HTTP clients)."""
    if hook_or_factory is None:
        app.context.metadata.pop(META_REEXTRACT_LIFECYCLE_HOOK_KEY, None)
        return None
    if not _is_valid_lifecycle_hook(hook_or_factory):
        raise TypeError("reextract lifecycle hook must be a callable factory or expose lifecycle hook methods")
    app.context.metadata[META_REEXTRACT_LIFECYCLE_HOOK_KEY] = hook_or_factory
    return hook_or_factory


def _invoke_joint_entry(entry, kwargs_candidates):
    last_type_error = None
    for args, kwargs in kwargs_candidates:
        try:
            return entry(*args, **kwargs)
        except TypeError as exc:
            last_type_error = exc
    if last_type_error is not None:
        raise last_type_error
    return None


def attach_joint_reextract_hook(app, *, settings=None, space_id: str = "default", hook=None):
    """Wire a trusted server-side reextract lifecycle hook or opt-in 0.6B joint entry from reme.direct.joint."""
    if hook is not None:
        return register_reextract_lifecycle_hook(app, hook)
    if not _joint_06b_env_enabled():
        return None

    workspace_dir = Path(app.config.workspace_dir).resolve()
    try:
        joint_mod = importlib.import_module(_JOINT_MODULE_NAME)
    except Exception as exc:
        return register_reextract_lifecycle_hook(
            app,
            _UnavailableJointReextractHook(
                f"STENO_REEXTRACT_JOINT_06B enabled but {_JOINT_MODULE_NAME} could not be imported: {exc}"
            ),
        )

    try:
        installer = getattr(joint_mod, "install_joint_reextract_hook", None)
        if callable(installer):
            installed = _invoke_joint_entry(
                installer,
                (
                    ((app,), {"space_id": space_id, "settings": settings}),
                    ((app,), {"space_id": space_id}),
                    ((app,), {}),
                ),
            )
            existing = app.context.metadata.get(META_REEXTRACT_LIFECYCLE_HOOK_KEY)
            if existing is not None:
                return existing
            if installed is not None:
                return register_reextract_lifecycle_hook(app, installed)
            raise RuntimeError(f"{_JOINT_MODULE_NAME}.install_joint_reextract_hook did not register a hook")

        for factory_name in (
            "create_joint_reextract_hook",
            "build_joint_reextract_hook",
            "JointReextractLifecycleHook",
        ):
            factory = getattr(joint_mod, factory_name, None)
            if callable(factory):
                resolved = _invoke_joint_entry(
                    factory,
                    (
                        (
                            (),
                            {
                                "app_context": app.context,
                                "workspace_dir": workspace_dir,
                                "space_id": space_id,
                                "settings": settings,
                            },
                        ),
                        ((), {"app_context": app.context, "workspace_dir": workspace_dir, "space_id": space_id}),
                        ((), {"workspace_dir": workspace_dir, "space_id": space_id}),
                        ((), {"space_id": space_id}),
                        ((), {}),
                    ),
                )
                if resolved is None:
                    raise RuntimeError(f"{_JOINT_MODULE_NAME}.{factory_name} returned None")
                return register_reextract_lifecycle_hook(app, resolved)

        raise RuntimeError(
            f"{_JOINT_MODULE_NAME} does not expose install_joint_reextract_hook, "
            "create_joint_reextract_hook, build_joint_reextract_hook, or JointReextractLifecycleHook"
        )
    except Exception as exc:
        return register_reextract_lifecycle_hook(
            app,
            _UnavailableJointReextractHook(
                f"STENO_REEXTRACT_JOINT_06B initialization failed in {_JOINT_MODULE_NAME}: {exc}"
            ),
        )


class _TurnScope:
    """Trusted per-request host continuation context for a single auto_memory turn."""

    __slots__ = ("space_id", "session_id", "request_id", "active", "call_seq")

    def __init__(self, *, space_id: str, session_id: str, request_id: str) -> None:
        self.space_id = space_id
        self.session_id = session_id
        self.request_id = request_id
        self.active = True
        self.call_seq = 0

    def deactivate(self) -> None:
        self.active = False


class HostTransport(httpx.AsyncBaseTransport):
    """An in-process OpenAI transport, not a network client.

    Each model call suspends exactly its own auto_memory task. Its authenticated
    caller receives a one-shot continuation and returns only that call's answer.
    No extra port, host credentials, or global "current session" is involved.
    """

    is_steno_host_transport = True

    def __init__(self, *, space_id: str = "default"):
        self.space_id = str(space_id or "default").strip() or "default"
        self.current = ContextVar("steno_exchange")
        self.current_scope = ContextVar("steno_host_scope", default=None)
        self.waiting = {}
        self.active_requests = {}
        self._task_scopes = {}
        self.tasks = set()

    def is_active(self) -> bool:
        scope = self.current_scope.get(None)
        return self.current.get(None) is not None and scope is not None and scope.active

    def resolve_scope(self, *, space_id=None, session_id=None):
        """Resolve the trusted per-request HostContinuationScope for the active auto_memory turn."""
        del space_id, session_id
        scope = self.current_scope.get(None)
        if scope is None or self.current.get(None) is None or HostContinuationScope is None:
            return None
        return HostContinuationScope(
            space_id=scope.space_id,
            session_id=scope.session_id,
            request_id=scope.request_id,
            transport=self,
            active=scope.active,
        )

    def _deactivate_task(self, task) -> None:
        info = self._task_scopes.pop(task, None)
        if info is not None:
            request_id, scope = info
            scope.deactivate()
            if self.active_requests.get(request_id) is task:
                self.active_requests.pop(request_id, None)
        for key, entry in list(self.waiting.items()):
            if entry[2] is task:
                self.waiting.pop(key, None)
                answer = entry[4]
                if not answer.done():
                    answer.cancel()

    def finished(self, task):
        self.tasks.discard(task)
        self._deactivate_task(task)
        if not task.cancelled():
            task.exception()  # An abandoned request may no longer have an awaiter.

    async def handle_async_request(self, request):
        exchange = self.current.get(None)
        scope = self.current_scope.get(None)
        if exchange is None or scope is None or not scope.active:
            raise RuntimeError("Host model continuation is only available inside an active auto_memory turn")
        answer = asyncio.get_running_loop().create_future()
        scope.call_seq += 1
        key = token_hex(32)
        try:
            raw_body = await request.aread()
            body = json.loads(raw_body)
            if body.get("stream"):
                raise RuntimeError("Host model continuation requires stream=False")
            exchange.put_nowait((key, body, answer))
            reply = await asyncio.wait_for(answer, 130)
            if not scope.active:
                raise asyncio.CancelledError("Host turn scope deactivated")
            return httpx.Response(200, json=reply)
        except TimeoutError as exc:
            # The original caller is gone; do not invoke the SDK retry path.
            scope.deactivate()
            raise asyncio.CancelledError from exc
        finally:
            self.waiting.pop(key, None)

    async def advance(self, job, data):
        request_id = data["request_id"]
        if "stenoResume" in data:
            key = data["stenoResume"]
            pending = self.waiting.get(key) if isinstance(key, str) else None
            if not pending or pending[0] != request_id:
                raise HTTPException(409, "Invalid model continuation")
            if "session_id" in data and data["session_id"] is not None and pending[1] != data["session_id"]:
                raise HTTPException(409, "Invalid model continuation")
            del self.waiting[key]
            _, _, task, exchange, answer, scope = pending
            if not scope.active or task.done():
                raise HTTPException(409, "Invalid model continuation")
            if not data.get("completion"):
                scope.deactivate()
                if not answer.done():
                    answer.cancel()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise HTTPException(409, "Model exchange cancelled")
            answer.set_result(data["completion"])
        else:
            session_id = data.get("session_id")
            if not isinstance(session_id, str) or not session_id.strip():
                raise HTTPException(400, "Missing session ID")
            existing = self.active_requests.get(request_id)
            if existing is not None and not existing.done():
                raise HTTPException(409, "Duplicate active request ID")
            exchange = asyncio.Queue()
            scope = _TurnScope(
                space_id=self.space_id,
                session_id=session_id.strip(),
                request_id=request_id,
            )
            token = self.current.set(exchange)
            scope_token = self.current_scope.set(scope)
            try:
                task = asyncio.create_task(job(**data))
                self.tasks.add(task)
                self.active_requests[request_id] = task
                self._task_scopes[task] = (request_id, scope)
                task.add_done_callback(self.finished)
            finally:
                self.current_scope.reset(scope_token)
                self.current.reset(token)
        prompt = asyncio.create_task(exchange.get())
        try:
            await asyncio.wait([task, prompt], return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                scope.deactivate()
                return await task
            key, body, answer = prompt.result()
            self.waiting[key] = (request_id, scope.session_id, task, exchange, answer, scope)
            return {
                "success": True,
                "metadata": {
                    "stenoPrompt": {
                        "request_id": request_id,
                        "session_id": scope.session_id,
                        "resume": key,
                        "body": body,
                    },
                },
            }
        except BaseException:
            scope.deactivate()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        finally:
            prompt.cancel()
            await asyncio.gather(prompt, return_exceptions=True)

    def install(self, app, api):
        model = app.context.components["as_llm"]["default"]
        app.context.metadata[META_SPACE_ID_KEY] = self.space_id
        app.context.metadata[META_HOST_SCOPE_KEY] = self.resolve_scope
        # Historical re-extraction must NEVER inherit or reuse the live host session context.
        app.context.metadata[META_REEXTRACT_GRANT_KEY] = None
        if ModelPolicy is not None:
            app.context.metadata[META_MODEL_POLICY_KEY] = ModelPolicy(
                allow_remote_model=False,
                allow_host_model_for_auto_memory=True,
                allow_host_model_for_reextract=False,
            )
        lifespan = api.router.lifespan_context

        @asynccontextmanager
        async def managed_exchange(application):
            # Close waiting tasks before ReMe tears down the job, its stores
            # and model. The client closes even if no model was constructed.
            async with httpx.AsyncClient(transport=self, trust_env=False) as client:
                model.kwargs.update(
                    stream=False,
                    max_retries=0,
                    client_kwargs={"http_client": client, "max_retries": 0},
                )
                async with lifespan(application) as state:
                    try:
                        yield state
                    finally:
                        active = list(self.tasks)
                        for entry in list(self.waiting.values()):
                            if not entry[4].done():
                                entry[4].cancel()
                        for task in active:
                            info = self._task_scopes.get(task)
                            if info is not None:
                                info[1].deactivate()
                            task.cancel()
                        await asyncio.gather(*active, return_exceptions=True)
                        self.waiting.clear()
                        self.active_requests.clear()
                        self._task_scopes.clear()

        api.router.lifespan_context = managed_exchange

        @api.post("/auto_memory")
        async def host_auto_memory(request: Request):
            data = request.model_dump(exclude_unset=True)
            if not isinstance(data.get("request_id"), str) or not data["request_id"].strip():
                raise HTTPException(400, "Missing request ID")
            return await self.advance(app.context.jobs["auto_memory"], data)


def lock_instance(handle):
    """One managed writer per space, including hosts with different profiles/ports."""
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def model_settings(settings=None):
    # Only bootstrap writes the shared model cache; workers read local weights.
    components = {}
    host_model = bool((settings or {}).get("hostModel"))
    tokenizer_backend = os.getenv("STENO_TOKENIZER_BACKEND", "").strip()
    if tokenizer_backend:
        components["tokenizer"] = {"default": {"backend": tokenizer_backend}}
    backend = os.getenv("EMBEDDING_BACKEND", "local_hf").strip() or "local_hf"
    if backend in {"local_hf", "shared_embedding"}:
        # For shared_embedding, local_hf acts as a zero-I/O pre-start placeholder until
        # bind_shared_embedding_to_app() binds SharedEmbeddingAsEmbedding before app.start().
        components["as_embedding"] = {"default": {"backend": "local_hf", "local_files_only": True}}
    elif backend == "openai":
        components["as_embedding"] = {
            "default": {
                "model": os.environ["EMBEDDING_MODEL_NAME"],
                "credential": {
                    "base_url": os.environ["EMBEDDING_BASE_URL"],
                    "api_key": os.environ["EMBEDDING_API_KEY"],
                },
            },
        }
    if host_model or os.getenv("STENO_LLM_STREAM") == "0":
        components.setdefault("as_llm", {}).setdefault("default", {})["stream"] = False
    if host_model:
        components.setdefault("as_llm", {}).setdefault("default", {})["max_retries"] = 0
        return components
    llm_backend = os.getenv("LLM_BACKEND", "openai").strip()
    if llm_backend == "ollama":
        ollama_host = (os.getenv("OLLAMA_HOST") or os.getenv("LLM_BASE_URL") or "").strip()
        if ollama_host:
            components.setdefault("as_llm", {}).setdefault("default", {}).setdefault("credential", {})[
                "host"
            ] = ollama_host
    elif (
        llm_backend in {"openai", "openai_response"}
        and not os.getenv("LLM_API_KEY", "").strip()
        and urlsplit(os.getenv("LLM_BASE_URL", "")).hostname in {"127.0.0.1", "::1", "localhost"}
    ):
        # The OpenAI SDK requires a non-empty key even for a keyless local server.
        components.setdefault("as_llm", {}).setdefault("default", {}).setdefault("credential", {})[
            "api_key"
        ] = "local"
    return components


def _job_uses_step_backend(job_cfg, expected_backend: str) -> bool:
    if not isinstance(job_cfg, dict):
        return False
    steps = job_cfg.get("steps")
    if not isinstance(steps, list) or len(steps) != 1:
        return False
    step_cfg = steps[0]
    return isinstance(step_cfg, dict) and step_cfg.get("backend") == expected_backend


def _apply_direct_step_policy(config, *, allow_remote: bool) -> None:
    if not allow_remote:
        return
    jobs_cfg = config.get("jobs")
    if not isinstance(jobs_cfg, dict):
        return
    for job_name in ("auto_memory", "direct_auto_memory", "direct_reextract", "direct_queue"):
        job_cfg = jobs_cfg.get(job_name)
        if not isinstance(job_cfg, dict) or not isinstance(job_cfg.get("steps"), list):
            continue
        for step_cfg in job_cfg["steps"]:
            if isinstance(step_cfg, dict) and step_cfg.get("backend") in {
                "direct_auto_memory_step",
                "direct_reextract_step",
                "direct_queue_step",
            }:
                step_cfg["allow_remote_model"] = True
                step_cfg["allow_real_model"] = True


def build_managed_app(
    settings,
    *,
    api_token: str,
    extra_components=None,
    extra_jobs=None,
    reextract_lifecycle_hook=None,
):
    host_model = bool(settings.get("hostModel"))
    llm_configured = bool(settings.get("llmConfigured"))
    space_id = str(settings.get("spaceId") or "").strip() or "default"
    allow_remote = (not host_model) and llm_configured and _remote_model_env_authorized()

    jobs = ["health_check", "status", "list", "load", "search", "write_create_only"]
    if llm_configured and not host_model:
        jobs.append("auto_memory")

    components = model_settings(settings)
    if extra_components:
        for key, value in extra_components.items():
            components[key] = value

    job_overrides = {
        "dream_cron": {
            "enabled": bool(settings.get("autoDreamEnabled")) and llm_configured and not host_model,
            "cron": settings["dreamCron"],
        },
        "resource_watch_loop": {"enabled": llm_configured and not host_model},
        "proactive_refresh_cron": {"enabled": False},
    }
    if extra_jobs:
        job_overrides.update(extra_jobs)

    resolve_env = None
    shared_emb_cfg = None
    if os.getenv("EMBEDDING_BACKEND", "local_hf").strip() == "shared_embedding":
        if (
            SharedEmbeddingClientConfig is None
            or bind_shared_embedding_to_app is None
            or register_shared_embedding_backend is None
        ):
            raise RuntimeError(
                "EMBEDDING_BACKEND=shared_embedding requested, but reme.direct.shared_embedding is unavailable",
            )
        shared_emb_cfg = SharedEmbeddingClientConfig.from_env(space_id=space_id)
        resolve_env = dict(os.environ)
        for _legacy_key in ("EMBEDDING_BACKEND", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL_NAME", "EMBEDDING_API_KEY"):
            resolve_env.pop(_legacy_key, None)
        resolve_env["EMBEDDING_BACKEND"] = "local_hf"
        resolve_env["STENO_EMBEDDING_ENABLED"] = "1"

    resolve_kwargs = dict(
        log_config=False,
        enable_logo=False,
        log_to_file=False,
        log_to_console=False,
        workspace_dir=settings["workspace"],
        components=components,
        service={
            "host": "127.0.0.1",
            "port": settings["port"],
            "mcp_enabled": False,
            "jobs": jobs,
        },
        jobs=job_overrides,
    )
    if resolve_env is not None:
        resolve_kwargs["_environment"] = resolve_env

    config = resolve_app_config(**resolve_kwargs)
    # Steno's own lifespan recovers the watched Markdown index before serving jobs.
    # Expose hardened direct_reextract and direct_queue (safe stats + authorized recovery;
    # submit_receipt and untrusted parameters remain locked down in DirectQueueStep).
    jobs_cfg = config.get("jobs", {})
    for direct_job, expected_backend in _MANAGED_DIRECT_JOBS:
        if (
            direct_job not in config["service"]["jobs"]
            and _job_uses_step_backend(jobs_cfg.get(direct_job), expected_backend)
        ):
            config["service"]["jobs"].append(direct_job)
    _apply_direct_step_policy(config, allow_remote=allow_remote)

    app = Application(**config)
    if shared_emb_cfg is not None:
        register_shared_embedding_backend(app)
        bind_shared_embedding_to_app(
            app,
            shared_emb_cfg,
            component_name="default",
            embedding_store_name="default",
            verify_on_start=False,
        )
    app.context.metadata[META_SPACE_ID_KEY] = space_id
    app.context.metadata[META_REEXTRACT_GRANT_KEY] = None
    attach_joint_reextract_hook(app, settings=settings, space_id=space_id, hook=reextract_lifecycle_hook)
    if ModelPolicy is not None:
        app.context.metadata[META_MODEL_POLICY_KEY] = ModelPolicy(
            allow_remote_model=allow_remote,
            allow_host_model_for_auto_memory=host_model,
            allow_host_model_for_reextract=False,
        )

    service = app.context.service
    service.build_service(app, api_token=api_token)
    service.add_jobs(app)
    host_transport = None
    if host_model:
        host_transport = HostTransport(space_id=space_id)
        host_transport.install(app, service.service)
    elif not llm_configured:
        # Do not persist raw dialogue or let a model SDK infer an unrelated
        # provider from the desktop process's own environment.
        @service.service.post("/auto_memory")
        async def no_memory_model():
            raise HTTPException(status_code=503, detail="Steno auto memory requires LLM_BASE_URL or LLM_API_KEY")

    service.finalize_service(app)
    return app, service, host_transport


def wait_for_owner():
    if os.name != "nt":
        while os.read(sys.stdin.fileno(), 4096):
            pass
        return
    # A blocking stdin read can stall lazy native imports on Windows
    # (notably SciPy/OpenBLAS) until EOF. Observe closure without blocking.
    import ctypes
    import msvcrt
    import time

    handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
    while ctypes.windll.kernel32.PeekNamedPipe(handle, None, 0, None, None, None):
        time.sleep(0.25)


def run(settings, listener):
    app, service, _ = build_managed_app(settings, api_token=os.environ.pop("REME_API_TOKEN"))
    print(
        json.dumps(
            {
                "pid": os.getpid(),
                "python": sys.executable,
                "port": service.port,
                "workspace": app.config.workspace_dir,
                "dream": app.config.jobs["dream_cron"].enabled,
                "cron": app.config.jobs["dream_cron"].cron,
                "index": app.config.jobs["index_update_loop"].enabled,
            },
        ),
        file=sys.stderr,
        flush=True,
    )
    server = uvicorn.Server(
        uvicorn.Config(
            service.service,
            host=service.host,
            port=service.port,
            lifespan="on",
            timeout_graceful_shutdown=3,
            access_log=False,
            ws="none",
        ),
    )

    def stop_with_owner():
        try:
            wait_for_owner()
        finally:
            server.should_exit = True

    threading.Thread(target=stop_with_owner, daemon=True).start()
    # The port belongs to this worker before the parent sends credentials.
    print("STENO_LISTENING", flush=True)
    asyncio.run(server.serve(sockets=[listener]))
    if not server.started:
        raise SystemExit(1)


if __name__ == "__main__":
    options = json.loads(sys.argv[1])
    with Path("control/managed.lock").open("a+b") as lock, socket.socket() as sock:
        lock_instance(lock)
        if os.name == "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", options["port"]))
        run(options, sock)
