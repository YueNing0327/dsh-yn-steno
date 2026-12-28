"""Reusable real qwen3-0.6b-v2-mt-mrl CPU fp32 embedding adapters (local, worker, shared-service).

Design constraints:
- Zero modifications to ``reme/components/as_embedding/local_hf_as_embedding.py``.
- Strictly local weights only (``local_files_only=True``, ``HF_HUB_OFFLINE=1``);
  NEVER downloads from public HuggingFace/GitHub and NEVER falls back to 4B.
- Formal contract strictly enforced:
  - Main index 1024-d ONLY (512 bypass forbidden).
  - Strictly CPU + ``torch.float32`` (GPU, bf16, and fp16 are strictly forbidden).
  - Exact ``QUERY_INSTRUCT`` applied at most once ONLY to queries; NO prefix for documents;
    strip + single-space fallback; left padding; truncation=1024; no extra EOS;
    last-token pooling; float32 L2 normalization.
- Supports THREE execution modes under one verified ``VerifiedModelIdentity``:
  1. Direct in-process PyTorch/Transformers CPU fp32 execution.
  2. Isolated local subprocess CPU fp32 worker (for ReMe 3.4.1 ``.venv-steno-341``).
  3. Shared loopback 0.6B service adapter (``SharedEmbeddingMigrationEmbedder``) bridging
     ``reme.direct.shared_embedding`` so 5 spaces share ONE CPU fp32 model process with
     strict data isolation and identical ``vector_space_id`` / ``model_fingerprint``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

import numpy as np

from .errors import (
    ERR_INVALID_EMBEDDING_OUTPUT,
    ERR_RUNTIME_DEPENDENCY_MISSING,
    ERR_WORKER_PROTOCOL_ERROR,
    VectorMigrationError,
)
from .identity import (
    DEFAULT_DIMENSIONS,
    DEFAULT_MAX_LENGTH,
    DOCUMENT_PREFIX,
    ENV_VECTOR_WORKER_PYTHON,
    QUERY_INSTRUCT,
    REQUIRED_DEVICE,
    REQUIRED_DIMENSIONS,
    REQUIRED_DTYPE,
    VerifiedModelIdentity,
    identity_from_shared_embedding,
    validate_cpu_device,
    validate_cpu_fp32_dtype,
    validate_mrl_dimensions,
    verify_local_model_bundle,
)

try:
    from ...components.as_embedding.base_as_embedding import BaseAsEmbedding as _BaseAsEmbedding
except Exception:  # pragma: no cover - e.g. lightweight torch venv without agentscope
    _BaseAsEmbedding = object  # type: ignore[misc,assignment]


def format_qwen3_06b_input(text: str, *, is_query: bool = False) -> str:
    """Apply exact qwen3-0.6b-v2-mt-mrl query/document formatting.

    Matches ``local_hf_as_embedding.py`` and ``shared_embedding/contract.py`` identically:
    - Queries receive ``QUERY_INSTRUCT`` verbatim (including newline and trailing space) at most once.
    - Documents receive raw trimmed text with NO prefix.
    - Empty/whitespace text falls back to a single space ``" "`` (and ``QUERY_INSTRUCT + " "`` for queries).
    """
    body = (str(text) if text is not None else "").strip()
    if is_query:
        if body.startswith(QUERY_INSTRUCT):
            return body
        if body == QUERY_INSTRUCT.rstrip():
            return QUERY_INSTRUCT + " "
        return QUERY_INSTRUCT + (body if body else " ")
    return body if body else " "


def _validate_vectors(arr: np.ndarray, *, expected_count: int, expected_dim: int = REQUIRED_DIMENSIONS) -> np.ndarray:
    validate_mrl_dimensions(expected_dim)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape != (expected_count, expected_dim):
        raise VectorMigrationError(
            ERR_INVALID_EMBEDDING_OUTPUT,
            f"Unexpected embedding shape {arr.shape}; expected ({expected_count}, {expected_dim})",
        )
    if not np.isfinite(arr).all():
        raise VectorMigrationError(
            ERR_INVALID_EMBEDDING_OUTPUT,
            "Embedding output contains NaN or Inf values",
        )
    norms = np.linalg.norm(arr.astype(np.float64), axis=1)
    max_dev = float(np.max(np.abs(norms - 1.0))) if expected_count > 0 else 0.0
    if max_dev > 5e-3:
        raise VectorMigrationError(
            ERR_INVALID_EMBEDDING_OUTPUT,
            f"Embedding L2 norm deviation too large: max_dev={max_dev:.6f}",
            details={"max_norm_deviation": max_dev},
        )
    return arr


def slice_and_l2_normalize(vectors: np.ndarray, dim: int = REQUIRED_DIMENSIONS) -> np.ndarray:
    """Enforce 1024-d contract (512 bypass forbidden) and apply float32 L2 normalization."""
    checked_dim = validate_mrl_dimensions(dim)
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] < checked_dim:
            raise VectorMigrationError(
                ERR_INVALID_EMBEDDING_OUTPUT,
                f"Cannot normalize shape {arr.shape} to dim={checked_dim}",
            )
        sliced = arr[:checked_dim].astype(np.float32, copy=False)
        norm = float(np.linalg.norm(sliced.astype(np.float64)))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise VectorMigrationError(ERR_INVALID_EMBEDDING_OUTPUT, "Cannot L2-normalize zero/non-finite vector")
        return (sliced / norm).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] < checked_dim:
        raise VectorMigrationError(
            ERR_INVALID_EMBEDDING_OUTPUT,
            f"Cannot normalize shape {arr.shape} to dim={checked_dim}",
        )
    sliced = arr[:, :checked_dim].astype(np.float32, copy=False)
    norms = np.linalg.norm(sliced.astype(np.float64), axis=1, keepdims=True)
    if not np.isfinite(norms).all() or float(np.min(norms)) <= 1e-12:
        raise VectorMigrationError(ERR_INVALID_EMBEDDING_OUTPUT, "Cannot L2-normalize zero/non-finite batch")
    return (sliced / norms).astype(np.float32)


class Qwen3Mrl06BLocalBackend:
    """In-process PyTorch/Transformers CPU float32 backend for verified qwen3-0.6b-v2-mt-mrl."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        dimensions: int = DEFAULT_DIMENSIONS,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: str = REQUIRED_DEVICE,
        allow_gpu: bool = False,
        dtype: str = REQUIRED_DTYPE,
        batch_size: int = 16,
        cpu_threads: int | None = None,
        expected_file_sha256: Mapping[str, str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._requested_device = validate_cpu_device(device, allow_gpu=allow_gpu)
        self._requested_dtype = validate_cpu_fp32_dtype(dtype)
        self.batch_size = max(1, int(batch_size))
        self.cpu_threads = cpu_threads
        self.identity: VerifiedModelIdentity = verify_local_model_bundle(
            model_path=model_path,
            dimensions=dimensions,
            max_length=max_length,
            query_prefix=QUERY_INSTRUCT,
            document_prefix=DOCUMENT_PREFIX,
            inference_dtype=self._requested_dtype,
            expected_file_sha256=expected_file_sha256,
            env=env,
        )
        self._model_lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._tokenizer: Any = None
        self._hf_model: Any = None
        self._active_dtype: str = REQUIRED_DTYPE

    def initialize(self) -> VerifiedModelIdentity:
        if self._hf_model is not None and self._tokenizer is not None:
            return self.identity
        with self._model_lock:
            if self._hf_model is not None and self._tokenizer is not None:
                return self.identity
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
                raise VectorMigrationError(
                    ERR_RUNTIME_DEPENDENCY_MISSING,
                    (
                        "In-process qwen3-0.6b-v2-mt-mrl inference requires `torch` and `transformers`. "
                        "Use worker_python / STENO_VECTOR_06B_WORKER_PYTHON or SharedEmbeddingMigrationEmbedder "
                        "when running from .venv-steno-341."
                    ),
                    details={"python": sys.executable},
                ) from exc

            if self.cpu_threads is not None and int(self.cpu_threads) > 0:
                torch.set_num_threads(int(self.cpu_threads))

            # Strictly CPU float32 — NEVER touch CUDA/GPU or bf16/fp16.
            torch_dtype = torch.float32

            tok = AutoTokenizer.from_pretrained(
                self.identity.model_dir,
                local_files_only=True,
                padding_side="left",
            )
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token

            try:
                model = AutoModel.from_pretrained(
                    self.identity.model_dir,
                    local_files_only=True,
                    dtype=torch_dtype,
                )
            except TypeError:
                model = AutoModel.from_pretrained(
                    self.identity.model_dir,
                    local_files_only=True,
                    torch_dtype=torch_dtype,
                )
            model = model.to(REQUIRED_DEVICE)
            model.eval()

            self._tokenizer = tok
            self._hf_model = model
            self._active_dtype = REQUIRED_DTYPE
            return self.identity

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.empty((0, self.identity.dimensions), dtype=np.float32)
        self.initialize()
        import torch
        import torch.nn.functional as F

        formatted = [format_qwen3_06b_input(t, is_query=is_query) for t in texts]
        dim = self.identity.dimensions
        max_len = self.identity.max_length
        chunks_out: list[np.ndarray] = []

        with self._encode_lock:
            for start in range(0, len(formatted), self.batch_size):
                batch_texts = formatted[start : start + self.batch_size]
                batch = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                batch = {k: v.to(REQUIRED_DEVICE) for k, v in batch.items()}
                with torch.inference_mode():
                    hidden = self._hf_model(**batch).last_hidden_state
                    left_padding = bool(batch["attention_mask"][:, -1].sum() == batch["attention_mask"].shape[0])
                    if left_padding:
                        pooled = hidden[:, -1, :]
                    else:
                        seq_lens = batch["attention_mask"].sum(dim=1) - 1
                        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), seq_lens]
                    if pooled.shape[-1] > dim:
                        pooled = pooled[:, :dim]
                    pooled = F.normalize(pooled.float(), p=2, dim=-1)
                    chunks_out.append(pooled.cpu().numpy().astype(np.float32))

        merged = np.vstack(chunks_out) if len(chunks_out) > 1 else chunks_out[0]
        return _validate_vectors(merged, expected_count=len(texts), expected_dim=dim)

    def close(self) -> None:
        with self._model_lock:
            self._hf_model = None
            self._tokenizer = None


class SubprocessQwen3Mrl06BBackend:
    """Isolated local CPU fp32 subprocess worker backend for environments without torch/transformers.

    Keeps the real 3.4.1 ``.venv-steno-341`` clean (no torch install required) while
    executing strictly verified local CPU float32 ``qwen3-0.6b-v2-mt-mrl`` inference
    in a child Python process with ``CUDA_VISIBLE_DEVICES=-1`` and ``HF_HUB_OFFLINE=1``.
    """

    def __init__(
        self,
        *,
        worker_python: str | Path,
        model_path: str | Path | None = None,
        dimensions: int = DEFAULT_DIMENSIONS,
        max_length: int = DEFAULT_MAX_LENGTH,
        dtype: str = REQUIRED_DTYPE,
        batch_size: int = 16,
        cpu_threads: int | None = None,
        timeout_seconds: float = 300.0,
        expected_file_sha256: Mapping[str, str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        py_path = Path(worker_python)
        if not py_path.is_file():
            raise VectorMigrationError(
                ERR_RUNTIME_DEPENDENCY_MISSING,
                f"Configured worker_python executable not found: {py_path}",
                details={"worker_python": str(py_path)},
            )
        self.worker_python = str(py_path.resolve())
        self._requested_dtype = validate_cpu_fp32_dtype(dtype)
        self.batch_size = max(1, int(batch_size))
        self.cpu_threads = cpu_threads
        self.timeout_seconds = float(timeout_seconds)
        self._expected_file_sha256 = dict(expected_file_sha256) if expected_file_sha256 is not None else None
        self.identity: VerifiedModelIdentity = verify_local_model_bundle(
            model_path=model_path,
            dimensions=dimensions,
            max_length=max_length,
            query_prefix=QUERY_INSTRUCT,
            document_prefix=DOCUMENT_PREFIX,
            inference_dtype=self._requested_dtype,
            expected_file_sha256=expected_file_sha256,
            env=env,
        )
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def _repo_root(self) -> str:
        # repo/reme/direct/vector_migration/embedder.py -> repo/
        return str(Path(__file__).resolve().parents[3])

    def _start_proc_unlocked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        worker_script = str(Path(__file__).resolve().with_name("worker.py"))
        child_env = dict(os.environ)
        child_env["CUDA_VISIBLE_DEVICES"] = "-1"
        child_env["HF_HUB_OFFLINE"] = "1"
        child_env["TRANSFORMERS_OFFLINE"] = "1"
        child_env["PYTHONUNBUFFERED"] = "1"
        child_env["PYTHONIOENCODING"] = "utf-8"
        existing_pp = child_env.get("PYTHONPATH", "")
        repo_root = self._repo_root()
        child_env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root

        proc = subprocess.Popen(
            [self.worker_python, worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=child_env,
        )
        self._proc = proc
        init_req: dict[str, Any] = {
            "cmd": "init",
            "model_path": self.identity.model_dir,
            "dimensions": self.identity.dimensions,
            "max_length": self.identity.max_length,
            "dtype": REQUIRED_DTYPE,
            "batch_size": self.batch_size,
            "cpu_threads": self.cpu_threads,
            "expected_model_fingerprint": self.identity.model_fingerprint,
        }
        if self._expected_file_sha256 is not None:
            init_req["expected_file_sha256"] = self._expected_file_sha256
        resp = self._rpc_unlocked(init_req)
        worker_fp = str(resp.get("model_fingerprint") or "")
        worker_sha = str(resp.get("weights_sha256") or "")
        worker_dtype = str(resp.get("inference_dtype") or "")
        if (
            worker_fp != self.identity.model_fingerprint
            or worker_sha != self.identity.weights_sha256
            or worker_dtype != REQUIRED_DTYPE
        ):
            self._terminate_unlocked()
            raise VectorMigrationError(
                ERR_WORKER_PROTOCOL_ERROR,
                "Worker reported model identity/dtype that does not match parent verification",
                details={
                    "expected_fingerprint": self.identity.model_fingerprint,
                    "worker_fingerprint": worker_fp,
                    "expected_dtype": REQUIRED_DTYPE,
                    "worker_dtype": worker_dtype,
                },
            )
        return proc

    def _rpc_unlocked(self, payload: dict[str, Any]) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise VectorMigrationError(ERR_WORKER_PROTOCOL_ERROR, "Embedding worker process is not running")
        try:
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except Exception as exc:
            self._terminate_unlocked()
            raise VectorMigrationError(
                ERR_WORKER_PROTOCOL_ERROR,
                f"Failed communicating with local CPU embedding worker: {exc}",
            ) from exc

        if not line:
            stderr_tail = ""
            if proc.stderr is not None:
                try:
                    stderr_tail = proc.stderr.read(4096)
                except Exception:
                    pass
            code = proc.poll()
            self._terminate_unlocked()
            raise VectorMigrationError(
                ERR_WORKER_PROTOCOL_ERROR,
                f"Local CPU embedding worker exited unexpectedly (rc={code}): {stderr_tail.strip()}",
            )
        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            self._terminate_unlocked()
            raise VectorMigrationError(
                ERR_WORKER_PROTOCOL_ERROR,
                f"Invalid JSON from local CPU embedding worker: {exc}",
            ) from exc

        if not resp.get("ok"):
            err_code = str(resp.get("errorCode") or ERR_WORKER_PROTOCOL_ERROR)
            err_msg = str(resp.get("error") or "unknown worker error")
            raise VectorMigrationError(err_code, err_msg, details=resp.get("details"))
        return resp

    def initialize(self) -> VerifiedModelIdentity:
        with self._lock:
            self._start_proc_unlocked()
            return self.identity

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.empty((0, self.identity.dimensions), dtype=np.float32)
        with self._lock:
            self._start_proc_unlocked()
            resp = self._rpc_unlocked(
                {
                    "cmd": "encode",
                    "texts": [str(t) for t in texts],
                    "is_query": bool(is_query),
                },
            )
            raw = resp.get("embeddings")
            if not isinstance(raw, list):
                raise VectorMigrationError(ERR_WORKER_PROTOCOL_ERROR, "Worker response missing embeddings list")
            arr = np.asarray(raw, dtype=np.float32)
            return _validate_vectors(arr, expected_count=len(texts), expected_dim=self.identity.dimensions)

    def _terminate_unlocked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def close(self) -> None:
        with self._lock:
            self._terminate_unlocked()

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass


class Qwen3Mrl06BEmbedder(_BaseAsEmbedding):
    """3.4.1 ``BaseAsEmbedding``-compatible verified ``qwen3-0.6b-v2-mt-mrl`` CPU fp32 adapter.

    Selects in-process CPU PyTorch when ``torch`` + ``transformers`` are available,
    or isolated local subprocess CPU worker when ``worker_python`` (or
    ``STENO_VECTOR_06B_WORKER_PYTHON``) is supplied.
    """

    credential_cls = object  # type: ignore[assignment]
    default_endpoint = "shared_embedding"
    supports_query_prefix: bool = True

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        dimensions: int = DEFAULT_DIMENSIONS,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: str = REQUIRED_DEVICE,
        allow_gpu: bool = False,
        dtype: str = REQUIRED_DTYPE,
        batch_size: int = 16,
        cpu_threads: int | None = None,
        worker_python: str | Path | None = None,
        prefer_subprocess: bool = False,
        expected_file_sha256: Mapping[str, str] | None = None,
        env: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        validate_mrl_dimensions(dimensions)
        validate_cpu_device(device, allow_gpu=allow_gpu)
        eff_dtype = validate_cpu_fp32_dtype(dtype)

        if _BaseAsEmbedding is not object:
            kwargs.setdefault("dimensions", int(dimensions))
            kwargs.setdefault("backend", "shared_embedding")
            super().__init__(**kwargs)

        src_env = os.environ if env is None else env
        resolved_worker_py = (
            str(worker_python).strip()
            if worker_python is not None
            else str(src_env.get(ENV_VECTOR_WORKER_PYTHON) or "").strip()
        )
        has_inprocess_deps = self._has_inprocess_torch_transformers()

        if prefer_subprocess or (not has_inprocess_deps and resolved_worker_py):
            if not resolved_worker_py:
                raise VectorMigrationError(
                    ERR_RUNTIME_DEPENDENCY_MISSING,
                    "prefer_subprocess=True requires worker_python or STENO_VECTOR_06B_WORKER_PYTHON",
                )
            self._backend: Qwen3Mrl06BLocalBackend | SubprocessQwen3Mrl06BBackend = SubprocessQwen3Mrl06BBackend(
                worker_python=resolved_worker_py,
                model_path=model_path,
                dimensions=dimensions,
                max_length=max_length,
                dtype=eff_dtype,
                batch_size=batch_size,
                cpu_threads=cpu_threads,
                expected_file_sha256=expected_file_sha256,
                env=env,
            )
            self.execution_mode = "subprocess_cpu"
        else:
            self._backend = Qwen3Mrl06BLocalBackend(
                model_path=model_path,
                dimensions=dimensions,
                max_length=max_length,
                device=REQUIRED_DEVICE,
                allow_gpu=False,
                dtype=eff_dtype,
                batch_size=batch_size,
                cpu_threads=cpu_threads,
                expected_file_sha256=expected_file_sha256,
                env=env,
            )
            self.execution_mode = "inprocess_cpu"

    @staticmethod
    def _has_inprocess_torch_transformers() -> bool:
        try:
            import importlib.util

            return (
                importlib.util.find_spec("torch") is not None
                and importlib.util.find_spec("transformers") is not None
            )
        except Exception:
            return False

    @property
    def identity(self) -> VerifiedModelIdentity:
        return self._backend.identity

    @property
    def dimensions(self) -> int:
        return self.identity.dimensions

    @property
    def model_name(self) -> str:
        return self.identity.shared_model_id

    @property
    def weights_sha256(self) -> str:
        return self.identity.weights_sha256

    @property
    def vector_space(self) -> tuple[str, ...]:
        return self.identity.vector_space

    @property
    def vector_space_id(self) -> str:
        return self.identity.vector_space_id

    @property
    def model_fingerprint(self) -> str:
        return self.identity.model_fingerprint

    @staticmethod
    def format_input(text: str, *, is_query: bool = False) -> str:
        return format_qwen3_06b_input(text, is_query=is_query)

    def initialize_model(self) -> None:
        backend = getattr(self, "_backend", None)
        if backend is not None:
            backend.initialize()

    def encode_sync(self, inputs: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        return self._backend.encode(inputs, is_query=is_query)

    def encode_documents_sync(self, texts: Sequence[str]) -> np.ndarray:
        return self.encode_sync(texts, is_query=False)

    def encode_queries_sync(self, queries: Sequence[str]) -> np.ndarray:
        return self.encode_sync(queries, is_query=True)

    async def __call__(
        self,
        inputs: list[Any],
        *,
        is_query: bool = False,
        **kwargs: Any,
    ) -> list[list[float]]:
        del kwargs
        if not inputs:
            return []
        str_inputs = [str(x) for x in inputs]
        arr = await asyncio.to_thread(self.encode_sync, str_inputs, is_query=bool(is_query))
        return arr.tolist()

    async def embed_query(self, query: str, **kwargs: Any) -> list[float]:
        vectors = await self([query], is_query=True, **kwargs)
        return vectors[0] if vectors else []

    async def embed_queries(self, queries: list[str], **kwargs: Any) -> list[list[float]]:
        if not queries:
            return []
        return await self(queries, is_query=True, **kwargs)

    async def _close(self) -> None:
        self.close_sync()

    def close_sync(self) -> None:
        backend = getattr(self, "_backend", None)
        if backend is not None:
            backend.close()

    def __enter__(self) -> "Qwen3Mrl06BEmbedder":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close_sync()


class SharedEmbeddingMigrationEmbedder(Qwen3Mrl06BEmbedder):
    """Bridge ``reme.direct.shared_embedding`` sync client into ``vector_migration``.

    Allows ``build_shadow_vector_index``, ``VectorIndexQuerier``, and 3.4.1 ``LocalFileStore``
    to share the single local 0.6B CPU fp32 process across 5 isolated spaces with identical
    ``model_fingerprint`` and ``vector_space_id``.
    """

    def __init__(
        self,
        sync_client: Any,
        *,
        space_id: str | None = None,
        batch_size: int | None = None,
        owns_client: bool = False,
        verify_on_init: bool = True,
        **kwargs: Any,
    ) -> None:
        identity = identity_from_shared_embedding(sync_client, require_canonical_weights=True)
        if _BaseAsEmbedding is not object:
            kwargs.setdefault("dimensions", identity.dimensions)
            kwargs.setdefault("backend", "shared_embedding")
            _BaseAsEmbedding.__init__(self, **kwargs)
        self._sync_client = sync_client
        self._identity = identity
        self._space_id = space_id
        self._batch_size = batch_size
        self._owns_client = bool(owns_client)
        self._verify_on_init = bool(verify_on_init)
        self.execution_mode = "shared_embedding_service"

    @property
    def identity(self) -> VerifiedModelIdentity:
        return self._identity

    @property
    def space_id(self) -> str:
        if self._space_id is not None:
            return self._space_id
        return str(getattr(self._sync_client, "space_id", "default"))

    def initialize_model(self) -> None:
        if self._verify_on_init and hasattr(self._sync_client, "verify_server"):
            health = self._sync_client.verify_server()
            if isinstance(health, Mapping):
                # Re-verify health payload strictly against our identity contract.
                verified = identity_from_shared_embedding(health, require_canonical_weights=True)
                if verified.model_fingerprint != self._identity.model_fingerprint:
                    raise VectorMigrationError(
                        ERR_WORKER_PROTOCOL_ERROR,
                        "Shared embedding server /health fingerprint does not match configured client identity",
                    )

    def encode_sync(self, inputs: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not inputs:
            return np.empty((0, self._identity.dimensions), dtype=np.float32)
        str_inputs = [str(x) for x in inputs]
        raw = self._sync_client.embed_texts(
            str_inputs,
            is_query=bool(is_query),
            batch_size=self._batch_size,
            space_id=self._space_id,
            dimensions=self._identity.dimensions,
        )
        arr = np.asarray(raw, dtype=np.float32)
        return _validate_vectors(arr, expected_count=len(str_inputs), expected_dim=self._identity.dimensions)

    def close_sync(self) -> None:
        if self._owns_client and hasattr(self._sync_client, "close"):
            self._sync_client.close()
