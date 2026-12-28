"""Strict model identity verification and 3.4.1 vector-space manifest contracts.

The six verified model, tokenizer and configuration files match across both release layouts.

Formal contract (calibrated 100% with ``reme.direct.shared_embedding.contract``):
- Main index MUST be 1024-d; 512 bypass and all non-1024 dimensions are strictly forbidden.
- CPU ``float32`` ONLY; GPU and bf16/fp16 are forbidden.
- Exact ``QUERY_INSTRUCT`` (matching ``local_hf_as_embedding.py``, including newline and trailing space)
  applied at most once ONLY to queries; documents receive NO prefix; empty/whitespace falls back to ``" "``.
- Left padding, truncation at 1024, no extra EOS appended in Python, last-token pooling, float32 L2 norm.
- ``model_fingerprint``, ``vector_space``, and ``vector_space_id`` are byte-for-byte compatible with
  ``reme.direct.shared_embedding`` so shadow builds and live shared-service 3.4.1 stores share the exact
  same verified vector-space identity and ``.npz`` cache while staying completely isolated from legacy 4B.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

from .errors import (
    ERR_FORBIDDEN_MODEL_OR_NETWORK,
    ERR_GPU_FORBIDDEN,
    ERR_MANIFEST_MISSING_LEGACY_INDEX,
    ERR_MODEL_FINGERPRINT_MISMATCH,
    ERR_MODEL_NOT_FOUND,
    ERR_UNSUPPORTED_DIMENSION,
    ERR_VECTOR_SPACE_MISMATCH,
    VectorMigrationError,
)

# Canonical model & shared-contract constants verified from local disk on 2026-12-27.
CANONICAL_MODEL_ID = "qwen3-0.6b-v2-mt-mrl"
CANONICAL_RELEASE_ALIAS = "steno-qwen3-embedding-0.6b-v2-mrl"
SHARED_CONTRACT_MODEL_ID = "YueNing0327/steno-qwen3-embedding-0.6b-v2-mrl"
SHARED_EMBEDDING_BACKEND = "shared_embedding"
CANONICAL_BASE_MODEL = "Qwen/Qwen3-Embedding-0.6B"

ACCEPTED_CANONICAL_06B_MODEL_IDS: frozenset[str] = frozenset(
    {
        CANONICAL_MODEL_ID,
        CANONICAL_RELEASE_ALIAS,
        SHARED_CONTRACT_MODEL_ID,
    },
)

NATIVE_HIDDEN_SIZE = 1024
REQUIRED_DIMENSIONS = 1024
DEFAULT_DIMENSIONS = 1024
FORBIDDEN_BYPASS_DIMENSIONS: frozenset[int] = frozenset({512})
VALID_MRL_DIMENSIONS: tuple[int, ...] = (1024,)
DEFAULT_MAX_LENGTH = 1024
EXPECTED_EOS_TOKEN_ID = 151643  # <|endoftext|>, handled by tokenizer.json TemplateProcessing (no extra EOS in Python)
POOLING_MODE = "last_token_left_pad"

REQUIRED_DEVICE = "cpu"
REQUIRED_DTYPE = "float32"
REQUIRED_PADDING_SIDE = "left"
REQUIRED_ADD_EOS = False
REQUIRED_POOLING = "last_token"
REQUIRED_NORMALIZE = "l2"
ENCODING_SPEC_VERSION = "qwen3-0.6b-v2-mrl-1024-cpu-fp32-leftpad-trunc1024-noeos-lasttok-l2-v1"

# Exact query instruction prefix matching local_hf_as_embedding.py and shared_embedding/contract.py.
# Applied ONLY to queries (is_query=True); documents receive NO prefix.
QUERY_INSTRUCT = (
    "Instruct: Given a user question about past conversations, retrieve relevant "
    "conversation turns that answer or provide evidence for the question.\nQuery: "
)
DOCUMENT_PREFIX = ""

# Verified SHA-256 checksums for qwen3-0.6b-v2-mt-mrl (identical across training output and release mirror).
EXPECTED_FILE_SHA256: dict[str, str] = {
    "model.safetensors": "3322a67a21d9d3b6e91b27367a149b8b49b0e4e876e33953dab4b4854a70bdac",
    "config.json": "1e47f459950c51596eb0dfde31d5838fdc0f008a89de1a950d53cad0174e82a9",
    "tokenizer.json": "93623af029cdc69b87f2864d3b2cc2424fdf16684f15e139b5b9d08ec34ced91",
    "tokenizer_config.json": "1f18fb516a5b9ec1286b09ef8df6cbe736ad8298c77d99953d85f182572b273e",
    "1_Pooling/config.json": "37bf193fa101f19101bfad9c31d3eb0f786e247b7b1e5cb7f007d730eed1ddbd",
    "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
}
EXPECTED_WEIGHTS_SHA256 = EXPECTED_FILE_SHA256["model.safetensors"]
EXPECTED_WEIGHTS_SIZE_BYTES = 1_191_586_416

DEFAULT_LOCAL_MODEL_CANDIDATES: tuple[str, ...] = (
    str(Path.home() / ".cache" / "steno" / "models" / "steno-qwen3-embedding-0.6b-v2-mrl"),
    str(Path.home() / ".steno" / "models" / "qwen3-0.6b-v2-mt-mrl"),
    str(Path.home() / ".steno" / "models" / "steno-qwen3-embedding-0.6b-v2-mrl"),
)

ENV_VECTOR_MODEL_PATH = "STENO_VECTOR_06B_MODEL_PATH"
ENV_VECTOR_WORKER_PYTHON = "STENO_VECTOR_06B_WORKER_PYTHON"

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "vector_space_manifest.json"
STORE_FORMAT_341 = "reme-3.4.1-local-file-store"

_FORBIDDEN_MODEL_RE = re.compile(
    r"(?:^https?://|huggingface\.co|github\.com|18883|18975|embedding-4b|qwen3[-_/]4b|\b4b\b|openai|dashscope|ollama)",
    re.IGNORECASE,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


QUERY_INSTRUCT_SHA256 = sha256_text(QUERY_INSTRUCT)
DOCUMENT_PREFIX_SHA256 = sha256_text(DOCUMENT_PREFIX)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def validate_mrl_dimensions(dimensions: int) -> int:
    """Enforce formal main-index dimension contract: strictly 1024, 512 bypass forbidden."""
    if isinstance(dimensions, bool) or not isinstance(dimensions, int):
        raise VectorMigrationError(
            ERR_UNSUPPORTED_DIMENSION,
            f"dimensions must be integer {REQUIRED_DIMENSIONS}, got {dimensions!r}",
            details={"requested": dimensions, "required": REQUIRED_DIMENSIONS},
        )
    if dimensions in FORBIDDEN_BYPASS_DIMENSIONS:
        raise VectorMigrationError(
            ERR_UNSUPPORTED_DIMENSION,
            f"Dimension {dimensions} bypass is strictly forbidden; main index must be {REQUIRED_DIMENSIONS}.",
            details={"requested": dimensions, "required": REQUIRED_DIMENSIONS, "forbidden_bypass": True},
        )
    if dimensions != REQUIRED_DIMENSIONS:
        raise VectorMigrationError(
            ERR_UNSUPPORTED_DIMENSION,
            f"Unsupported dimension {dimensions}; formal contract requires exactly {REQUIRED_DIMENSIONS}.",
            details={"requested": dimensions, "allowed": list(VALID_MRL_DIMENSIONS)},
        )
    return dimensions


def validate_cpu_fp32_dtype(dtype: str | None) -> str:
    """Enforce CPU float32 inference only (forbid bf16/fp16/auto_cpu)."""
    raw = str(REQUIRED_DTYPE if dtype is None else dtype).strip().lower()
    if raw in ("fp32", "float32"):
        return REQUIRED_DTYPE
    raise VectorMigrationError(
        ERR_FORBIDDEN_MODEL_OR_NETWORK,
        f"Unsupported inference dtype {dtype!r}; formal 0.6B contract strictly requires CPU 'float32'.",
        details={"requested_dtype": dtype, "required_dtype": REQUIRED_DTYPE},
    )


def validate_cpu_device(device: str | None, *, allow_gpu: bool = False) -> str:
    """Enforce CPU-only execution; GPU is strictly forbidden."""
    dev = str(REQUIRED_DEVICE if device is None else device).strip().lower()
    if allow_gpu or dev != REQUIRED_DEVICE:
        raise VectorMigrationError(
            ERR_GPU_FORBIDDEN,
            f"GPU/non-CPU execution is strictly forbidden (device={device!r}, allow_gpu={allow_gpu!r}); use device='cpu'.",
            details={"requested_device": device, "allow_gpu": bool(allow_gpu)},
        )
    return REQUIRED_DEVICE


def canonical_shared_model_id(model_id: str, weights_sha256: str) -> str:
    """Map canonical 0.6B local/release aliases to the shared_embedding model_id ONLY when weights match."""
    cleaned = str(model_id or "").strip()
    if cleaned in ACCEPTED_CANONICAL_06B_MODEL_IDS and str(weights_sha256 or "").strip().lower() == EXPECTED_WEIGHTS_SHA256:
        return SHARED_CONTRACT_MODEL_ID
    return cleaned


def resolve_local_model_dir(
    model_path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve and validate a local model directory path without ever touching the network."""
    src_env = os.environ if env is None else env
    raw = str(model_path).strip() if model_path is not None else ""
    if not raw:
        raw = str(src_env.get(ENV_VECTOR_MODEL_PATH) or "").strip()

    if raw:
        if _FORBIDDEN_MODEL_RE.search(raw):
            raise VectorMigrationError(
                ERR_FORBIDDEN_MODEL_OR_NETWORK,
                f"Refusing forbidden remote/4B/non-local model reference: {raw!r}",
                details={"model_path": raw},
            )
        candidate = Path(raw)
        if not candidate.is_absolute() and "/" in raw and not candidate.exists():
            # Looks like an HF repo ID (e.g. "YueNing0327/..." or "Qwen/...")
            raise VectorMigrationError(
                ERR_FORBIDDEN_MODEL_OR_NETWORK,
                f"Remote HuggingFace repo IDs are forbidden; supply a verified local directory: {raw!r}",
                details={"model_path": raw},
            )
        if not candidate.is_dir():
            raise VectorMigrationError(
                ERR_MODEL_NOT_FOUND,
                f"Local model directory does not exist: {candidate}",
                details={"model_path": str(candidate)},
            )
        return candidate.resolve()

    candidates: list[Path] = []
    cache_dir = str(src_env.get("STENO_MODEL_CACHE_DIR") or "").strip()
    if cache_dir:
        cpath = Path(cache_dir)
        candidates.append(cpath / "steno-qwen3-embedding-0.6b-v2-mrl")
        candidates.append(cpath)
    hf_home = str(src_env.get("HF_HOME") or "").strip()
    if hf_home:
        hf_path = Path(hf_home)
        candidates.append(hf_path / "steno-qwen3-embedding-0.6b-v2-mrl")
        candidates.append(hf_path)
    for default_candidate in DEFAULT_LOCAL_MODEL_CANDIDATES:
        candidates.append(Path(default_candidate))

    for p in candidates:
        if p.is_dir() and (p / "model.safetensors").is_file():
            return p.resolve()

    raise VectorMigrationError(
        ERR_MODEL_NOT_FOUND,
        (
            f"Verified local {CANONICAL_MODEL_ID} directory not found. "
            f"Checked {ENV_VECTOR_MODEL_PATH} and default local paths: {list(DEFAULT_LOCAL_MODEL_CANDIDATES)}"
        ),
        details={"checked": list(DEFAULT_LOCAL_MODEL_CANDIDATES)},
    )


@dataclass(frozen=True)
class VerifiedModelIdentity:
    """Cryptographically verified identity of a local or shared-service 0.6B embedding setup."""

    model_id: str
    model_dir: str
    weights_file: str
    weights_size_bytes: int
    weights_sha256: str
    file_sha256: dict[str, str]
    dimensions: int
    native_hidden_size: int
    mrl_slice_before_l2: bool
    l2_normalized: bool
    pooling_mode: str
    eos_token_id: int
    max_length: int
    query_prefix: str
    query_template_sha256: str
    document_prefix: str
    document_template_sha256: str
    inference_dtype: str
    model_fingerprint: str
    vector_space: tuple[str, ...]
    vector_space_id: str
    shared_model_id: str = SHARED_CONTRACT_MODEL_ID
    device: str = REQUIRED_DEVICE
    padding_side: str = REQUIRED_PADDING_SIDE
    add_eos: bool = REQUIRED_ADD_EOS
    pooling: str = REQUIRED_POOLING
    normalize: str = REQUIRED_NORMALIZE
    encoding_spec: str = ENCODING_SPEC_VERSION
    bundle_fingerprint: str | None = None

    def to_manifest_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_id": self.model_id,
            "shared_model_id": self.shared_model_id,
            "model_dir": self.model_dir,
            "weights_file": self.weights_file,
            "weights_size_bytes": self.weights_size_bytes,
            "weights_sha256": self.weights_sha256,
            "file_sha256": dict(self.file_sha256),
            "dimensions": self.dimensions,
            "native_hidden_size": self.native_hidden_size,
            "mrl_slice_before_l2": self.mrl_slice_before_l2,
            "l2_normalized": self.l2_normalized,
            "pooling_mode": self.pooling_mode,
            "pooling": self.pooling,
            "padding_side": self.padding_side,
            "add_eos": self.add_eos,
            "normalize": self.normalize,
            "eos_token_id": self.eos_token_id,
            "max_length": self.max_length,
            "query_template_sha256": self.query_template_sha256,
            "query_instruct_sha256": self.query_template_sha256,
            "document_template_sha256": self.document_template_sha256,
            "device": self.device,
            "inference_dtype": self.inference_dtype,
            "dtype": self.inference_dtype,
            "encoding_spec": self.encoding_spec,
            "model_fingerprint": self.model_fingerprint,
            "vector_space": list(self.vector_space),
            "vector_space_id": self.vector_space_id,
        }
        if self.bundle_fingerprint is not None:
            payload["bundle_fingerprint"] = self.bundle_fingerprint
        return payload


def compute_bundle_fingerprint(
    *,
    model_id: str,
    file_sha256: Mapping[str, str],
    dimensions: int = REQUIRED_DIMENSIONS,
    max_length: int = DEFAULT_MAX_LENGTH,
    query_template_sha256: str = QUERY_INSTRUCT_SHA256,
    document_template_sha256: str = DOCUMENT_PREFIX_SHA256,
    pooling_mode: str = POOLING_MODE,
    eos_token_id: int = EXPECTED_EOS_TOKEN_ID,
    mrl_slice_before_l2: bool = True,
    l2_normalized: bool = True,
    device: str = REQUIRED_DEVICE,
    inference_dtype: str = REQUIRED_DTYPE,
    encoding_spec: str = ENCODING_SPEC_VERSION,
) -> str:
    """Deterministic SHA-256 across all local bundle files plus formal encoding parameters."""
    payload = {
        "schema": "steno-vector-local-bundle-identity-v2",
        "model_id": model_id,
        "file_sha256": {k: str(v).lower() for k, v in sorted(file_sha256.items())},
        "dimensions": int(dimensions),
        "max_length": int(max_length),
        "pooling_mode": pooling_mode,
        "eos_token_id": int(eos_token_id),
        "mrl_slice_before_l2": bool(mrl_slice_before_l2),
        "l2_normalized": bool(l2_normalized),
        "query_template_sha256": query_template_sha256,
        "document_template_sha256": document_template_sha256,
        "device": device,
        "inference_dtype": inference_dtype,
        "encoding_spec": encoding_spec,
    }
    return canonical_json_sha256(payload)


def compute_model_fingerprint(
    *,
    model_id: str = SHARED_CONTRACT_MODEL_ID,
    file_sha256: Mapping[str, str] | None = None,
    weights_sha256: str | None = None,
    dimensions: int = DEFAULT_DIMENSIONS,
    max_length: int = DEFAULT_MAX_LENGTH,
    query_template_sha256: str = QUERY_INSTRUCT_SHA256,
    document_template_sha256: str = DOCUMENT_PREFIX_SHA256,
    pooling_mode: str = POOLING_MODE,
    eos_token_id: int = EXPECTED_EOS_TOKEN_ID,
    mrl_slice_before_l2: bool = True,
    l2_normalized: bool = True,
    device: str = REQUIRED_DEVICE,
    dtype: str = REQUIRED_DTYPE,
    padding_side: str = REQUIRED_PADDING_SIDE,
    add_eos: bool = REQUIRED_ADD_EOS,
    pooling: str = REQUIRED_POOLING,
    normalize: str = REQUIRED_NORMALIZE,
    encoding_spec: str = ENCODING_SPEC_VERSION,
) -> str:
    """Compute the exact canonical SHA-256 fingerprint shared with ``reme.direct.shared_embedding``.

    Matches ``reme.direct.shared_embedding.contract.ModelFingerprint.digest`` byte-for-byte
    for the verified 1024-d CPU float32 0.6B contract while remaining distinct for any other
    model, weights digest, dimension, or encoding spec.
    """
    del document_template_sha256, pooling_mode, eos_token_id, mrl_slice_before_l2, l2_normalized
    eff_weights = str(
        weights_sha256
        if weights_sha256 is not None
        else ((file_sha256 or {}).get("model.safetensors") or ""),
    ).strip().lower()
    if not eff_weights:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            "weights_sha256 (or file_sha256['model.safetensors']) is required to compute model_fingerprint",
        )
    eff_model_id = canonical_shared_model_id(model_id, eff_weights)
    payload = {
        "model_id": eff_model_id,
        "weights_sha256": eff_weights,
        "dimensions": int(dimensions),
        "max_length": int(max_length),
        "device": str(device),
        "dtype": str(dtype),
        "padding_side": str(padding_side),
        "add_eos": bool(add_eos),
        "pooling": str(pooling),
        "normalize": str(normalize),
        "query_instruct_sha256": str(query_template_sha256).lower(),
        "encoding_spec": str(encoding_spec),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(canonical.encode("utf-8"))


def compute_vector_space(
    *,
    model_id: str,
    weights_sha256: str,
    dimensions: int = DEFAULT_DIMENSIONS,
    model_fingerprint: str | None = None,
    encoding_spec: str = ENCODING_SPEC_VERSION,
) -> tuple[tuple[str, ...], str]:
    """Return a 3.4.1 ``BaseAsEmbedding`` & ``SharedEmbeddingAsEmbedding``-compatible vector space.

    Matches ``SharedEmbeddingAsEmbedding.vector_space`` and ``vector_space_id`` byte-for-byte so:
    1. Shadow indexes built offline by ``vector_migration`` and live 3.4.1 processes routed via
       ``shared_embedding`` share the exact same ``vector_space_id`` and ``embedding_store`` cache.
    2. Legacy 4B@1024 (``openai``/18883) or any other weights/spec can NEVER collide.
    """
    del model_fingerprint
    weights_clean = str(weights_sha256).strip().lower()
    eff_model_id = canonical_shared_model_id(model_id, weights_clean)
    vs = (
        SHARED_EMBEDDING_BACKEND,
        eff_model_id,
        weights_clean,
        str(int(dimensions)),
        str(encoding_spec),
    )
    vs_id = hashlib.sha256("\x1f".join(vs).encode("utf-8")).hexdigest()[:12]
    return vs, vs_id


def verify_local_model_bundle(
    model_path: str | Path | None = None,
    *,
    dimensions: int = DEFAULT_DIMENSIONS,
    max_length: int = DEFAULT_MAX_LENGTH,
    query_prefix: str = QUERY_INSTRUCT,
    document_prefix: str = DOCUMENT_PREFIX,
    inference_dtype: str = REQUIRED_DTYPE,
    expected_file_sha256: Mapping[str, str] | None = None,
    env: Mapping[str, str] | None = None,
) -> VerifiedModelIdentity:
    """Strictly verify local qwen3-0.6b-v2-mt-mrl weights, tokenizer, and pooling config.

    Always verifies every required file's SHA-256 digest on disk before allowing
    model loading, shadow indexing, querying, or index swapping.
    """
    dim = validate_mrl_dimensions(dimensions)
    eff_dtype = validate_cpu_fp32_dtype(inference_dtype)
    if max_length != DEFAULT_MAX_LENGTH:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"max_length must be {DEFAULT_MAX_LENGTH} per formal contract, got {max_length}",
        )
    if query_prefix != QUERY_INSTRUCT:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            "query_prefix does not match the verified qwen3-0.6b-v2-mt-mrl instruction template",
            details={
                "actual_sha256": sha256_text(query_prefix),
                "expected_sha256": QUERY_INSTRUCT_SHA256,
            },
        )
    if document_prefix != DOCUMENT_PREFIX:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            "document_prefix must be empty for qwen3-0.6b-v2-mt-mrl documents",
            details={"actual_sha256": sha256_text(document_prefix)},
        )

    resolved_dir = resolve_local_model_dir(model_path, env=env)
    expected_map = dict(EXPECTED_FILE_SHA256 if expected_file_sha256 is None else expected_file_sha256)

    actual_hashes: dict[str, str] = {}
    mismatches: dict[str, dict[str, str]] = {}
    missing_files: list[str] = []

    for rel_name, expected_digest in sorted(expected_map.items()):
        fp = resolved_dir / rel_name
        if not fp.is_file():
            missing_files.append(rel_name)
            continue
        actual = sha256_file(fp)
        actual_hashes[rel_name] = actual
        if actual != expected_digest.lower():
            mismatches[rel_name] = {"expected": expected_digest.lower(), "actual": actual}

    if missing_files:
        raise VectorMigrationError(
            ERR_MODEL_NOT_FOUND,
            f"Local model directory {resolved_dir} is missing required file(s): {missing_files}",
            details={"model_dir": str(resolved_dir), "missing_files": missing_files},
        )
    if mismatches:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"SHA-256 mismatch in {resolved_dir}: refusing unverified/wrong model weights ({sorted(mismatches)})",
            details={"model_dir": str(resolved_dir), "mismatches": mismatches},
        )

    # Structural verification of config.json, 1_Pooling/config.json, and tokenizer.json post_processor.
    cfg = json.loads((resolved_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "qwen3" or int(cfg.get("hidden_size", 0)) != NATIVE_HIDDEN_SIZE:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"Unexpected architecture in config.json: model_type={cfg.get('model_type')}, hidden_size={cfg.get('hidden_size')}",
            details={"model_dir": str(resolved_dir)},
        )
    pooling_cfg = json.loads((resolved_dir / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
    if not pooling_cfg.get("pooling_mode_lasttoken"):
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            "1_Pooling/config.json does not specify pooling_mode_lasttoken=true",
        )
    tok_json = json.loads((resolved_dir / "tokenizer.json").read_text(encoding="utf-8"))
    post_proc = json.dumps(tok_json.get("post_processor") or {}, sort_keys=True)
    if str(EXPECTED_EOS_TOKEN_ID) not in post_proc:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"tokenizer.json post_processor does not append expected EOS token id {EXPECTED_EOS_TOKEN_ID}",
        )

    weights_path = resolved_dir / "model.safetensors"
    weights_size = weights_path.stat().st_size
    weights_sha = actual_hashes["model.safetensors"]
    q_sha = sha256_text(query_prefix)
    d_sha = sha256_text(document_prefix)
    shared_mid = canonical_shared_model_id(CANONICAL_MODEL_ID, weights_sha)

    fingerprint = compute_model_fingerprint(
        model_id=shared_mid,
        weights_sha256=weights_sha,
        dimensions=dim,
        max_length=max_length,
        query_template_sha256=q_sha,
        device=REQUIRED_DEVICE,
        dtype=eff_dtype,
        padding_side=REQUIRED_PADDING_SIDE,
        add_eos=REQUIRED_ADD_EOS,
        pooling=REQUIRED_POOLING,
        normalize=REQUIRED_NORMALIZE,
        encoding_spec=ENCODING_SPEC_VERSION,
    )
    bundle_fp = compute_bundle_fingerprint(
        model_id=CANONICAL_MODEL_ID,
        file_sha256=actual_hashes,
        dimensions=dim,
        max_length=max_length,
        query_template_sha256=q_sha,
        document_template_sha256=d_sha,
        pooling_mode=POOLING_MODE,
        eos_token_id=EXPECTED_EOS_TOKEN_ID,
        mrl_slice_before_l2=True,
        l2_normalized=True,
        device=REQUIRED_DEVICE,
        inference_dtype=eff_dtype,
        encoding_spec=ENCODING_SPEC_VERSION,
    )
    vector_space, vector_space_id = compute_vector_space(
        model_id=shared_mid,
        weights_sha256=weights_sha,
        dimensions=dim,
        model_fingerprint=fingerprint,
        encoding_spec=ENCODING_SPEC_VERSION,
    )

    return VerifiedModelIdentity(
        model_id=CANONICAL_MODEL_ID,
        shared_model_id=shared_mid,
        model_dir=str(resolved_dir),
        weights_file=str(weights_path),
        weights_size_bytes=weights_size,
        weights_sha256=weights_sha,
        file_sha256=actual_hashes,
        dimensions=dim,
        native_hidden_size=NATIVE_HIDDEN_SIZE,
        mrl_slice_before_l2=True,
        l2_normalized=True,
        pooling_mode=POOLING_MODE,
        eos_token_id=EXPECTED_EOS_TOKEN_ID,
        max_length=max_length,
        query_prefix=query_prefix,
        query_template_sha256=q_sha,
        document_prefix=document_prefix,
        document_template_sha256=d_sha,
        inference_dtype=eff_dtype,
        device=REQUIRED_DEVICE,
        padding_side=REQUIRED_PADDING_SIDE,
        add_eos=REQUIRED_ADD_EOS,
        pooling=REQUIRED_POOLING,
        normalize=REQUIRED_NORMALIZE,
        encoding_spec=ENCODING_SPEC_VERSION,
        model_fingerprint=fingerprint,
        bundle_fingerprint=bundle_fp,
        vector_space=vector_space,
        vector_space_id=vector_space_id,
    )


def identity_from_shared_embedding(
    source: Any,
    *,
    require_canonical_weights: bool = True,
) -> VerifiedModelIdentity:
    """Build a strictly verified ``VerifiedModelIdentity`` from ``reme.direct.shared_embedding`` objects.

    Accepts any of:
    - ``VerifiedModelIdentity``
    - ``SharedEmbeddingAsEmbedding``
    - ``SharedEmbeddingClient`` / ``SyncSharedEmbeddingClient`` / ``SharedEmbeddingClientConfig``
    - ``ModelFingerprint`` (from ``reme.direct.shared_embedding.contract``)
    - ``Mapping`` returned by ``/health`` or ``ModelFingerprint.to_metadata()``
    """
    if isinstance(source, VerifiedModelIdentity):
        validate_mrl_dimensions(source.dimensions)
        validate_cpu_device(source.device)
        validate_cpu_fp32_dtype(source.inference_dtype)
        if require_canonical_weights and source.weights_sha256 != EXPECTED_WEIGHTS_SHA256:
            raise VectorMigrationError(
                ERR_MODEL_FINGERPRINT_MISMATCH,
                f"weights_sha256 {source.weights_sha256!r} does not match expected canonical 0.6B weights",
            )
        return source

    meta: dict[str, Any]
    source_vector_space: tuple[str, ...] | None = None
    source_vector_space_id: str | None = None

    if isinstance(source, Mapping):
        meta = dict(source)
    elif hasattr(source, "fingerprint") and hasattr(source.fingerprint, "to_metadata"):
        meta = dict(source.fingerprint.to_metadata())
    elif hasattr(source, "to_metadata") and callable(source.to_metadata):
        meta = dict(source.to_metadata())
    elif hasattr(source, "model_fingerprint") and hasattr(source, "weights_sha256") and hasattr(source, "vector_space"):
        # SharedEmbeddingAsEmbedding or compatible BaseAsEmbedding
        meta = {
            "model_id": getattr(source, "model_name", SHARED_CONTRACT_MODEL_ID),
            "weights_sha256": getattr(source, "weights_sha256"),
            "model_fingerprint": getattr(source, "model_fingerprint"),
            "dimensions": getattr(source, "dimensions"),
            "max_length": DEFAULT_MAX_LENGTH,
            "device": REQUIRED_DEVICE,
            "dtype": REQUIRED_DTYPE,
            "padding_side": REQUIRED_PADDING_SIDE,
            "add_eos": REQUIRED_ADD_EOS,
            "pooling": REQUIRED_POOLING,
            "normalize": REQUIRED_NORMALIZE,
            "query_instruct_sha256": QUERY_INSTRUCT_SHA256,
            "encoding_spec": ENCODING_SPEC_VERSION,
        }
        source_vector_space = tuple(getattr(source, "vector_space"))
        source_vector_space_id = str(getattr(source, "vector_space_id"))
    else:
        raise VectorMigrationError(
            ERR_VECTOR_SPACE_MISMATCH,
            f"Unsupported shared_embedding identity source: {type(source).__name__}",
        )

    dim = validate_mrl_dimensions(meta.get("dimensions"))
    device = validate_cpu_device(meta.get("device", REQUIRED_DEVICE))
    dtype = validate_cpu_fp32_dtype(meta.get("dtype", meta.get("inference_dtype", REQUIRED_DTYPE)))

    max_length = int(meta.get("max_length", DEFAULT_MAX_LENGTH))
    if max_length != DEFAULT_MAX_LENGTH:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"Unsupported max_length={max_length}; expected {DEFAULT_MAX_LENGTH}",
        )
    padding_side = str(meta.get("padding_side", REQUIRED_PADDING_SIDE))
    if padding_side != REQUIRED_PADDING_SIDE:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"Unsupported padding_side={padding_side!r}; expected {REQUIRED_PADDING_SIDE!r}",
        )
    add_eos = bool(meta.get("add_eos", REQUIRED_ADD_EOS))
    if add_eos is not REQUIRED_ADD_EOS:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"Unsupported add_eos={add_eos!r}; expected {REQUIRED_ADD_EOS!r}",
        )
    pooling = str(meta.get("pooling", REQUIRED_POOLING))
    if pooling != REQUIRED_POOLING:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"Unsupported pooling={pooling!r}; expected {REQUIRED_POOLING!r}",
        )
    normalize = str(meta.get("normalize", REQUIRED_NORMALIZE))
    if normalize != REQUIRED_NORMALIZE:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"Unsupported normalize={normalize!r}; expected {REQUIRED_NORMALIZE!r}",
        )
    q_sha = str(meta.get("query_instruct_sha256", meta.get("query_template_sha256", QUERY_INSTRUCT_SHA256))).lower()
    if q_sha != QUERY_INSTRUCT_SHA256:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            "query_instruct_sha256 does not match formal QUERY_INSTRUCT contract",
        )
    enc_spec = str(meta.get("encoding_spec", ENCODING_SPEC_VERSION))
    if enc_spec != ENCODING_SPEC_VERSION:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"Unsupported encoding_spec={enc_spec!r}; expected {ENCODING_SPEC_VERSION!r}",
        )

    raw_model_id = str(meta.get("model_id") or "").strip()
    weights_sha = str(meta.get("weights_sha256") or "").strip().lower()
    if not raw_model_id or not weights_sha:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            "shared_embedding metadata missing model_id or weights_sha256",
        )
    if require_canonical_weights and weights_sha != EXPECTED_WEIGHTS_SHA256:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"weights_sha256 {weights_sha!r} does not match expected canonical 0.6B weights",
            details={"expected": EXPECTED_WEIGHTS_SHA256, "actual": weights_sha},
        )

    shared_mid = canonical_shared_model_id(raw_model_id, weights_sha)
    expected_fp = compute_model_fingerprint(
        model_id=shared_mid,
        weights_sha256=weights_sha,
        dimensions=dim,
        max_length=max_length,
        query_template_sha256=q_sha,
        device=device,
        dtype=dtype,
        padding_side=padding_side,
        add_eos=add_eos,
        pooling=pooling,
        normalize=normalize,
        encoding_spec=enc_spec,
    )
    reported_fp = str(meta.get("model_fingerprint") or "").strip().lower()
    if reported_fp and reported_fp != expected_fp:
        raise VectorMigrationError(
            ERR_MODEL_FINGERPRINT_MISMATCH,
            f"shared_embedding model_fingerprint mismatch: reported={reported_fp}, expected={expected_fp}",
            details={"reported": reported_fp, "expected": expected_fp},
        )

    vs, vs_id = compute_vector_space(
        model_id=shared_mid,
        weights_sha256=weights_sha,
        dimensions=dim,
        model_fingerprint=expected_fp,
        encoding_spec=enc_spec,
    )
    if source_vector_space is not None and source_vector_space != vs:
        raise VectorMigrationError(
            ERR_VECTOR_SPACE_MISMATCH,
            f"shared_embedding vector_space mismatch: got {source_vector_space!r}, expected {vs!r}",
        )
    if source_vector_space_id is not None and source_vector_space_id != vs_id:
        raise VectorMigrationError(
            ERR_VECTOR_SPACE_MISMATCH,
            f"shared_embedding vector_space_id mismatch: got {source_vector_space_id!r}, expected {vs_id!r}",
        )

    return VerifiedModelIdentity(
        model_id=CANONICAL_MODEL_ID if shared_mid == SHARED_CONTRACT_MODEL_ID else raw_model_id,
        shared_model_id=shared_mid,
        model_dir="<shared_embedding_service>",
        weights_file="<shared_embedding_service>/model.safetensors",
        weights_size_bytes=EXPECTED_WEIGHTS_SIZE_BYTES if weights_sha == EXPECTED_WEIGHTS_SHA256 else 0,
        weights_sha256=weights_sha,
        file_sha256={"model.safetensors": weights_sha},
        dimensions=dim,
        native_hidden_size=NATIVE_HIDDEN_SIZE,
        mrl_slice_before_l2=True,
        l2_normalized=True,
        pooling_mode=POOLING_MODE,
        eos_token_id=EXPECTED_EOS_TOKEN_ID,
        max_length=max_length,
        query_prefix=QUERY_INSTRUCT,
        query_template_sha256=q_sha,
        document_prefix=DOCUMENT_PREFIX,
        document_template_sha256=DOCUMENT_PREFIX_SHA256,
        inference_dtype=dtype,
        device=device,
        padding_side=padding_side,
        add_eos=add_eos,
        pooling=pooling,
        normalize=normalize,
        encoding_spec=enc_spec,
        model_fingerprint=expected_fp,
        bundle_fingerprint=None,
        vector_space=vs,
        vector_space_id=vs_id,
    )


def coerce_verified_identity(identity_or_shared: Any) -> VerifiedModelIdentity:
    """Accept a ``VerifiedModelIdentity`` or any compatible ``shared_embedding`` identity source."""
    if isinstance(identity_or_shared, VerifiedModelIdentity):
        return identity_or_shared
    return identity_from_shared_embedding(identity_or_shared, require_canonical_weights=False)


def _model_ids_compatible(
    manifest_model_id: Any,
    manifest_shared_model_id: Any,
    manifest_weights_sha: Any,
    expected: VerifiedModelIdentity,
) -> bool:
    m_id = str(manifest_model_id or "").strip()
    m_shared = str(manifest_shared_model_id or "").strip()
    m_weights = str(manifest_weights_sha or "").strip().lower()
    if m_weights != expected.weights_sha256:
        return False
    eff_manifest_shared = m_shared or canonical_shared_model_id(m_id, m_weights)
    if eff_manifest_shared != expected.shared_model_id:
        return False
    if m_id == expected.model_id:
        return True
    return (
        m_id in ACCEPTED_CANONICAL_06B_MODEL_IDS
        and expected.model_id in ACCEPTED_CANONICAL_06B_MODEL_IDS
        and m_weights == EXPECTED_WEIGHTS_SHA256
    )


def verify_manifest_against_identity(
    manifest: Mapping[str, Any] | None,
    expected_identity: Any,
    *,
    index_location: str = "",
) -> None:
    """Strictly verify that an index's ``vector_space_manifest.json`` matches ``expected_identity``.

    Fail-closed on:
    - Missing manifest (e.g. legacy 4B@1024 3.4.1 index with no identity sidecar)
    - Wrong schema / store format
    - Non-1024 dimensions (including forbidden 512 bypass) or non-CPU/non-float32 contract
    - Any mismatch in model_id/shared_model_id, weights_sha256, dimensions, query/doc template SHA-256,
      pooling_mode, l2_normalized, encoding_spec, model_fingerprint, bundle_fingerprint (when both present),
      or vector_space_id.
    """
    expected = coerce_verified_identity(expected_identity)

    if not manifest or not isinstance(manifest, Mapping):
        raise VectorMigrationError(
            ERR_MANIFEST_MISSING_LEGACY_INDEX,
            (
                f"Vector index at {index_location or '<unknown>'} has no {MANIFEST_FILENAME}; "
                "refusing to assume compatibility with legacy/4B vectors even if dimensions match."
            ),
            details={"index_location": index_location},
        )

    if int(manifest.get("schema_version") or 0) != MANIFEST_SCHEMA_VERSION:
        raise VectorMigrationError(
            ERR_VECTOR_SPACE_MISMATCH,
            f"Unsupported vector_space_manifest schema_version: {manifest.get('schema_version')!r}",
            details={"index_location": index_location},
        )

    if manifest.get("format") != STORE_FORMAT_341:
        raise VectorMigrationError(
            ERR_VECTOR_SPACE_MISMATCH,
            f"Unsupported vector store format: {manifest.get('format')!r}",
            details={"index_location": index_location},
        )

    mi = manifest.get("model_identity")
    if not isinstance(mi, Mapping):
        raise VectorMigrationError(
            ERR_VECTOR_SPACE_MISMATCH,
            "vector_space_manifest is missing model_identity block",
            details={"index_location": index_location},
        )

    diffs: dict[str, dict[str, Any]] = {}
    if not _model_ids_compatible(
        mi.get("model_id"),
        mi.get("shared_model_id"),
        mi.get("weights_sha256"),
        expected,
    ):
        diffs["model_id"] = {"expected": expected.model_id, "actual": mi.get("model_id")}

    checks = (
        ("weights_sha256", expected.weights_sha256),
        ("dimensions", expected.dimensions),
        ("pooling_mode", expected.pooling_mode),
        ("eos_token_id", expected.eos_token_id),
        ("mrl_slice_before_l2", expected.mrl_slice_before_l2),
        ("l2_normalized", expected.l2_normalized),
        ("query_template_sha256", expected.query_template_sha256),
        ("document_template_sha256", expected.document_template_sha256),
        ("inference_dtype", expected.inference_dtype),
        ("model_fingerprint", expected.model_fingerprint),
        ("vector_space_id", expected.vector_space_id),
    )
    for field_name, expected_val in checks:
        actual_val = mi.get(field_name)
        if actual_val != expected_val:
            diffs[field_name] = {"expected": expected_val, "actual": actual_val}

    optional_contract_checks = (
        ("device", expected.device),
        ("padding_side", expected.padding_side),
        ("add_eos", expected.add_eos),
        ("pooling", expected.pooling),
        ("normalize", expected.normalize),
        ("encoding_spec", expected.encoding_spec),
    )
    for field_name, expected_val in optional_contract_checks:
        if field_name in mi and mi.get(field_name) != expected_val:
            diffs[field_name] = {"expected": expected_val, "actual": mi.get(field_name)}

    if mi.get("bundle_fingerprint") and expected.bundle_fingerprint:
        if mi.get("bundle_fingerprint") != expected.bundle_fingerprint:
            diffs["bundle_fingerprint"] = {
                "expected": expected.bundle_fingerprint,
                "actual": mi.get("bundle_fingerprint"),
            }

    if diffs:
        raise VectorMigrationError(
            ERR_VECTOR_SPACE_MISMATCH,
            (
                f"Vector index identity mismatch at {index_location or '<unknown>'}: "
                f"refusing to mix vectors across incompatible models/specs ({sorted(diffs)})"
            ),
            details={"index_location": index_location, "diffs": diffs},
        )