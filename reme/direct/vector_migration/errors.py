"""Typed fail-closed errors for Steno 3.4.1 -> qwen3-0.6b-v2-mt-mrl vector migration."""

from __future__ import annotations

from typing import Any


class VectorMigrationError(RuntimeError):
    """Fail-closed error with a stable machine-readable error code."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{error_code}] {message}")
        self.error_code = str(error_code)
        self.message = str(message)
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "errorCode": self.error_code,
            "error": self.message,
        }
        if self.details:
            payload["details"] = dict(self.details)
        return payload


# Canonical error codes
ERR_MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
ERR_MODEL_FINGERPRINT_MISMATCH = "MODEL_FINGERPRINT_MISMATCH"
ERR_FORBIDDEN_MODEL_OR_NETWORK = "FORBIDDEN_MODEL_OR_NETWORK"
ERR_GPU_FORBIDDEN = "GPU_FORBIDDEN"
ERR_UNSUPPORTED_DIMENSION = "UNSUPPORTED_DIMENSION"
ERR_RUNTIME_DEPENDENCY_MISSING = "RUNTIME_DEPENDENCY_MISSING"
ERR_WORKER_PROTOCOL_ERROR = "WORKER_PROTOCOL_ERROR"
ERR_INVALID_EMBEDDING_OUTPUT = "INVALID_EMBEDDING_OUTPUT"
ERR_MANIFEST_MISSING_LEGACY_INDEX = "MANIFEST_MISSING_LEGACY_INDEX"
ERR_VECTOR_SPACE_MISMATCH = "VECTOR_SPACE_MISMATCH"
ERR_INDEX_DIGEST_MISMATCH = "INDEX_DIGEST_MISMATCH"
ERR_SHADOW_BUILD_FAILED = "SHADOW_BUILD_FAILED"
ERR_SHADOW_VALIDATION_FAILED = "SHADOW_VALIDATION_FAILED"
ERR_CONCURRENT_SOURCE_CHANGE = "CONCURRENT_SOURCE_CHANGE"
ERR_CONCURRENT_INDEX_CHANGE = "CONCURRENT_INDEX_CHANGE"
ERR_SWAP_FAILED_ROLLED_BACK = "SWAP_FAILED_ROLLED_BACK"
ERR_BACKUP_NOT_FOUND = "BACKUP_NOT_FOUND"
ERR_BACKUP_CORRUPTED = "BACKUP_CORRUPTED"
ERR_ROLLBACK_CONFLICT_POST_SWAP_MUTATION = "ROLLBACK_CONFLICT_POST_SWAP_MUTATION"
ERR_LOCK_BUSY = "LOCK_BUSY"
