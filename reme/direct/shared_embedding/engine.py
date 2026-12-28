"""Local CPU float32 inference engine and deterministic offline stub engine.

``LocalHFCPUFP32Engine`` strictly enforces the Steno 0.6B contract:
- Local directory only (``local_files_only=True``), zero remote downloads.
- Pre-load SHA-256 verification of ``model.safetensors``.
- Strictly CPU + ``torch.float32`` (GPU / CUDA / bf16 / fp16 are forbidden).
- Exact ``QUERY_INSTRUCT`` applied once for queries only; no prefix for documents.
- ``padding_side="left"``, ``truncation=True``, ``max_length=1024``, no extra EOS.
- Last-token pooling + float32 L2 normalization + exact 1024 dimensions.

``DeterministicStubEngine`` implements the exact same interface and formatting rules
with zero torch/transformers imports and zero weight file I/O for fast offline tests.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
from pathlib import Path
import threading
from typing import Any

import numpy as np

from .contract import (
    DEFAULT_MODEL_DIR,
    DEFAULT_MODEL_ID,
    EXPECTED_WEIGHTS_FILENAME,
    EXPECTED_WEIGHTS_SHA256,
    MAX_LENGTH,
    REQUIRED_DEVICE,
    REQUIRED_DIMENSIONS,
    REQUIRED_DTYPE,
    ModelFingerprint,
    SharedEmbeddingConfigError,
    SharedEmbeddingFingerprintError,
    SharedEmbeddingValidationError,
    compute_file_sha256,
    compute_model_fingerprint,
    format_embedding_input,
    resolve_model_dir,
    validate_dimensions,
)


class EmbeddingEngine(ABC):
    """Abstract single-process embedding engine backing the shared loopback server."""

    @property
    @abstractmethod
    def fingerprint(self) -> ModelFingerprint:
        """Return the strongly bound model + encoding contract fingerprint."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the underlying model is ready in memory."""

    @abstractmethod
    def load(self) -> None:
        """Verify weights/contract and initialize the engine in memory."""

    @abstractmethod
    def encode(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        """Encode texts into 1024-d float32 L2-normalized vectors."""

    def close(self) -> None:
        """Release resources on shutdown."""


class LocalHFCPUFP32Engine(EmbeddingEngine):
    """Real local HuggingFace CPU float32 engine for Qwen3-0.6B-v2-MT-MRL (1024-d).

    Imports ``torch`` and ``transformers`` lazily only inside ``load()`` so client
    processes and offline stub tests never load PyTorch or allocate model memory.
    """

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        model_id: str = DEFAULT_MODEL_ID,
        expected_weights_sha256: str = EXPECTED_WEIGHTS_SHA256,
        dimensions: int = REQUIRED_DIMENSIONS,
        cpu_threads: int | None = None,
        verify_weights_sha256: bool = True,
        torch_module: Any = None,
        transformers_module: Any = None,
    ) -> None:
        validate_dimensions(dimensions)
        self._model_dir = Path(resolve_model_dir(model_dir))
        self._verify_weights_sha256 = bool(verify_weights_sha256)
        self._cpu_threads = int(cpu_threads) if cpu_threads is not None else None
        if self._cpu_threads is not None and self._cpu_threads <= 0:
            raise SharedEmbeddingConfigError("cpu_threads must be a positive integer when set.")
        self._fingerprint = compute_model_fingerprint(
            model_id=model_id,
            weights_sha256=expected_weights_sha256,
            dimensions=dimensions,
        )
        self._injected_torch = torch_module
        self._injected_transformers = transformers_module
        self._torch: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._encode_lock = threading.Lock()

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    @property
    def fingerprint(self) -> ModelFingerprint:
        return self._fingerprint

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def verify_local_weights(self) -> str:
        """Verify local directory layout and model.safetensors SHA-256 BEFORE loading weights."""
        if not self._model_dir.is_dir():
            raise SharedEmbeddingConfigError(f"Local model directory does not exist: {self._model_dir}")
        config_path = self._model_dir / "config.json"
        weights_path = self._model_dir / EXPECTED_WEIGHTS_FILENAME
        if not config_path.is_file():
            raise SharedEmbeddingConfigError(f"Missing config.json in model directory: {self._model_dir}")
        if not weights_path.is_file():
            raise SharedEmbeddingConfigError(
                f"Missing {EXPECTED_WEIGHTS_FILENAME} in model directory: {self._model_dir}",
            )
        actual_sha = compute_file_sha256(weights_path)
        if self._verify_weights_sha256 and actual_sha != self._fingerprint.weights_sha256:
            raise SharedEmbeddingFingerprintError(
                f"Weights SHA-256 mismatch for {weights_path.name}: "
                f"got {actual_sha}, expected {self._fingerprint.weights_sha256}.",
            )
        return actual_sha

    def _import_runtime(self) -> tuple[Any, Any]:
        if self._injected_torch is not None and self._injected_transformers is not None:
            return self._injected_torch, self._injected_transformers
        try:
            import torch
            import transformers
        except ImportError as exc:
            raise SharedEmbeddingConfigError(
                "LocalHFCPUFP32Engine requires `torch` and `transformers` in the server environment.",
            ) from exc
        return torch, transformers

    def load(self) -> None:
        """Verify weights SHA-256 and load tokenizer + model strictly on CPU float32."""
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return
            self.verify_local_weights()
            torch_mod, transformers_mod = self._import_runtime()

            if self._cpu_threads is not None and hasattr(torch_mod, "set_num_threads"):
                torch_mod.set_num_threads(self._cpu_threads)

            # Strictly CPU float32 — NEVER touch CUDA/GPU or bf16/fp16.
            device = REQUIRED_DEVICE
            dtype = torch_mod.float32
            model_path_str = str(self._model_dir)

            tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
                model_path_str,
                local_files_only=True,
                padding_side="left",
            )
            tokenizer.padding_side = "left"
            if getattr(tokenizer, "pad_token", None) is None:
                tokenizer.pad_token = tokenizer.eos_token

            try:
                hf_model = transformers_mod.AutoModel.from_pretrained(
                    model_path_str,
                    local_files_only=True,
                    dtype=dtype,
                )
            except TypeError:
                hf_model = transformers_mod.AutoModel.from_pretrained(
                    model_path_str,
                    local_files_only=True,
                    torch_dtype=dtype,
                )
            hf_model = hf_model.to(device)
            hf_model.eval()

            self._torch = torch_mod
            self._tokenizer = tokenizer
            self._model = hf_model

    def encode(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        """Encode inputs on CPU fp32 using left padding, trunc 1024, no extra EOS, last-token L2."""
        if not texts:
            return []
        if not self.is_loaded:
            self.load()
        assert self._torch is not None and self._tokenizer is not None and self._model is not None

        torch_mod = self._torch
        formatted = [format_embedding_input(t, is_query=is_query) for t in texts]
        with self._encode_lock:
            batch = self._tokenizer(
                formatted,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            batch = {k: v.to(REQUIRED_DEVICE) for k, v in batch.items()}
            with torch_mod.inference_mode():
                outputs = self._model(**batch)
                hidden = outputs.last_hidden_state
                attention_mask = batch["attention_mask"]
                left_padding = bool(attention_mask[:, -1].sum() == attention_mask.shape[0])
                if left_padding:
                    pooled = hidden[:, -1]
                else:
                    seq_lens = attention_mask.sum(dim=1) - 1
                    pooled = hidden[torch_mod.arange(hidden.shape[0], device=hidden.device), seq_lens]
                if pooled.shape[-1] < REQUIRED_DIMENSIONS:
                    raise SharedEmbeddingValidationError(
                        f"Model hidden size {pooled.shape[-1]} is smaller than required {REQUIRED_DIMENSIONS}.",
                    )
                if pooled.shape[-1] > REQUIRED_DIMENSIONS:
                    pooled = pooled[:, :REQUIRED_DIMENSIONS]
                pooled = torch_mod.nn.functional.normalize(pooled.float(), p=2, dim=-1)
                arr = np.asarray(pooled.cpu().tolist(), dtype=np.float32)

        if arr.ndim != 2 or arr.shape != (len(texts), REQUIRED_DIMENSIONS):
            raise SharedEmbeddingValidationError(
                f"Unexpected output embedding shape {arr.shape}, expected {(len(texts), REQUIRED_DIMENSIONS)}.",
            )
        if not np.all(np.isfinite(arr)):
            raise SharedEmbeddingValidationError("Model produced non-finite embedding values.")
        return arr.tolist()

    def close(self) -> None:
        with self._load_lock:
            self._model = None
            self._tokenizer = None
            self._torch = None


class DeterministicStubEngine(EmbeddingEngine):
    """Fast, pure-Python/NumPy deterministic 1024-d L2 stub engine for offline tests.

    Never imports torch/transformers and never touches real weight files or GPUs.
    Applies the exact formal ``format_embedding_input`` contract (including ``QUERY_INSTRUCT``
    only for queries and strip/space fallback) and produces stable unit-norm float32 vectors.
    """

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        weights_sha256: str = EXPECTED_WEIGHTS_SHA256,
        dimensions: int = REQUIRED_DIMENSIONS,
        record_calls: bool = False,
        fail_with: Exception | None = None,
    ) -> None:
        validate_dimensions(dimensions)
        self._fingerprint = compute_model_fingerprint(
            model_id=model_id,
            weights_sha256=weights_sha256,
            dimensions=dimensions,
        )
        self._loaded = False
        self._record_calls = bool(record_calls)
        self._fail_with = fail_with
        self._lock = threading.Lock()
        self.call_history: list[dict[str, Any]] = []

    @property
    def fingerprint(self) -> ModelFingerprint:
        return self._fingerprint

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def _encode_single(self, formatted_text: str) -> np.ndarray:
        # Simulate deterministic token-budget truncation at 1024 units (approx chars/tokens).
        truncated = formatted_text[: MAX_LENGTH * 4]
        vec = np.zeros(REQUIRED_DIMENSIONS, dtype=np.float32)
        # Blend whole-string digest + character n-gram features so semantically overlapping
        # synthetic queries/docs in unit tests have meaningful positive cosine similarity.
        seed_bytes = hashlib.sha256(
            f"{self._fingerprint.digest}|{REQUIRED_DTYPE}|{truncated}".encode("utf-8"),
        ).digest()
        rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
        vec += rng.standard_normal(REQUIRED_DIMENSIONS).astype(np.float32) * np.float32(0.15)

        tokens = [tok for tok in truncated.lower().split() if tok]
        if not tokens:
            tokens = ["_blank_"]
        for tok in tokens[:MAX_LENGTH]:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx1 = int.from_bytes(digest[:4], "little") % REQUIRED_DIMENSIONS
            idx2 = int.from_bytes(digest[4:8], "little") % REQUIRED_DIMENSIONS
            sign1 = 1.0 if (digest[0] & 1) == 0 else -1.0
            sign2 = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx1] += np.float32(sign1 * 1.0)
            vec[idx2] += np.float32(sign2 * 0.5)

        norm = float(np.linalg.norm(vec))
        if norm <= 0.0 or not np.isfinite(norm):
            vec[0] = np.float32(1.0)
            norm = 1.0
        return (vec / np.float32(norm)).astype(np.float32)

    def encode(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        if not self._loaded:
            self.load()
        if self._fail_with is not None:
            raise self._fail_with
        formatted = [format_embedding_input(t, is_query=is_query) for t in texts]
        with self._lock:
            if self._record_calls:
                self.call_history.append(
                    {
                        "is_query": bool(is_query),
                        "count": len(formatted),
                        "formatted_inputs": list(formatted),
                    },
                )
            vectors = [self._encode_single(item).tolist() for item in formatted]
        return vectors

    def close(self) -> None:
        self._loaded = False
