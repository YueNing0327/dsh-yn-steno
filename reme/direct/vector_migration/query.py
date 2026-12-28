"""Standalone identity-checked query interface over shadow or live 3.4.1 vector indexes.

Guarantees:
- Verifies ``vector_space_manifest.json`` + ``chunks_embedding_digest`` BEFORE
  serving any query.
- Refuses legacy/4B indexes without manifest or with mismatched model/weights/
  dimension/template fingerprints even when both are 1024-d.
- Encodes queries strictly with ``is_query=True`` (exact ``QUERY_INSTRUCT``),
  1024-d CPU fp32 contract, and float32 L2 normalization.
- Supports 3.4.1 ``LocalFileStore`` search filters plus optional L0 revocation
  exclusion (``exclude_revoked=True``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ...components.file_store.local_file_store import LocalFileStore
from ...schema import FileChunk
from .identity import VerifiedModelIdentity, identity_from_shared_embedding
from .shadow_index import IndexVerificationReport, LoadedJournalSnapshot, verify_vector_index


@dataclass(frozen=True)
class VectorQueryHit:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    score: float
    text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "path": self.path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "score": self.score,
            "text": self.text,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class VectorQueryResult:
    ok: bool
    query: str
    hits: list[VectorQueryHit]
    total_candidates: int
    model_id: str
    model_fingerprint: str
    vector_space_id: str
    dimensions: int
    chunks_embedding_digest: str
    metadata_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "query": self.query,
            "hits": [h.to_dict() for h in self.hits],
            "total_candidates": self.total_candidates,
            "model_id": self.model_id,
            "model_fingerprint": self.model_fingerprint,
            "vector_space_id": self.vector_space_id,
            "dimensions": self.dimensions,
            "chunks_embedding_digest": self.chunks_embedding_digest,
            "metadata_dir": self.metadata_dir,
        }


def _is_chunk_revoked(chunk: FileChunk) -> bool:
    meta = chunk.metadata or {}
    if meta.get("revoked") is True or meta.get("_REVOKED") is True:
        return True
    status = str(meta.get("status") or "").strip().lower()
    return status == "revoked"


def _resolve_querier_identity(embedder: Any) -> VerifiedModelIdentity:
    if hasattr(embedder, "identity") and isinstance(embedder.identity, VerifiedModelIdentity):
        return embedder.identity
    return identity_from_shared_embedding(embedder, require_canonical_weights=True)


class VectorIndexQuerier:
    """Read-only standalone querier bound to one verified 3.4.1 vector index directory."""

    def __init__(
        self,
        metadata_dir: str | Path,
        embedder: Any,
        *,
        store_name: str = "default",
        store_version: str = "v1",
    ) -> None:
        self.metadata_dir = Path(metadata_dir).resolve()
        self.embedder = embedder
        self._identity = _resolve_querier_identity(embedder)
        self.store_name = store_name
        self.store_version = store_version
        self.verification: IndexVerificationReport
        self._snapshot: LoadedJournalSnapshot
        self._chunks: tuple[FileChunk, ...] = ()
        self._unit_matrix: np.ndarray = np.empty((0, self._identity.dimensions), dtype=np.float32)
        self.reload()

    def reload(self) -> IndexVerificationReport:
        report, snapshot = verify_vector_index(
            self.metadata_dir,
            self._identity,
            store_name=self.store_name,
            store_version=self.store_version,
        )
        dim = self._identity.dimensions
        ordered_chunks = sorted(
            (c for c in snapshot.chunks.values() if c.embedding is not None and len(c.embedding) == dim),
            key=lambda c: (c.path, c.start_line, c.id),
        )
        if ordered_chunks:
            mat = np.stack([np.asarray(c.embedding, dtype=np.float32) for c in ordered_chunks])
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            safe = np.where(norms > 1e-12, norms, 1.0)
            unit_mat = np.where(norms > 1e-12, mat / safe, 0.0).astype(np.float32)
        else:
            unit_mat = np.empty((0, dim), dtype=np.float32)

        self.verification = report
        self._snapshot = snapshot
        self._chunks = tuple(ordered_chunks)
        self._unit_matrix = unit_mat
        return report

    def _encode_query_vec(self, q_text: str) -> np.ndarray:
        if hasattr(self.embedder, "encode_queries_sync"):
            return np.asarray(self.embedder.encode_queries_sync([q_text])[0], dtype=np.float32)
        if hasattr(self.embedder, "embed_query_numpy"):
            return np.asarray(self.embedder.embed_query_numpy(q_text), dtype=np.float32)
        if hasattr(self.embedder, "embed_query") and not hasattr(self.embedder, "aclose"):
            return np.asarray(self.embedder.embed_query(q_text), dtype=np.float32)
        raise TypeError(
            f"Embedder {type(self.embedder).__name__} does not provide synchronous query encoding; "
            "wrap async clients in SharedEmbeddingMigrationEmbedder(sync_client).",
        )

    def query(
        self,
        query: str,
        *,
        limit: int = 10,
        search_filter: dict[str, Any] | None = None,
        exclude_revoked: bool = True,
        verify_before_query: bool = False,
    ) -> VectorQueryResult:
        if verify_before_query:
            self.reload()

        q_text = str(query or "").strip()
        if limit <= 0 or not q_text or not self._chunks:
            return VectorQueryResult(
                ok=True,
                query=q_text,
                hits=[],
                total_candidates=0,
                model_id=self._identity.model_id,
                model_fingerprint=self._identity.model_fingerprint,
                vector_space_id=self._identity.vector_space_id,
                dimensions=self._identity.dimensions,
                chunks_embedding_digest=self.verification.chunks_embedding_digest,
                metadata_dir=str(self.metadata_dir),
            )

        sel_indices: list[int] = []
        for idx, chunk in enumerate(self._chunks):
            if exclude_revoked and _is_chunk_revoked(chunk):
                continue
            if search_filter and not LocalFileStore._matches_search_filter(chunk, search_filter):
                continue
            sel_indices.append(idx)

        if not sel_indices:
            return VectorQueryResult(
                ok=True,
                query=q_text,
                hits=[],
                total_candidates=0,
                model_id=self._identity.model_id,
                model_fingerprint=self._identity.model_fingerprint,
                vector_space_id=self._identity.vector_space_id,
                dimensions=self._identity.dimensions,
                chunks_embedding_digest=self.verification.chunks_embedding_digest,
                metadata_dir=str(self.metadata_dir),
            )

        q_vec = self._encode_query_vec(q_text)
        q_norm = float(np.linalg.norm(q_vec.astype(np.float64)))
        q_unit = (q_vec / q_norm).astype(np.float32) if q_norm > 1e-12 else np.zeros_like(q_vec)

        sub_mat = self._unit_matrix[sel_indices]
        scores = sub_mat @ q_unit
        order = sorted(range(len(sel_indices)), key=lambda pos: (-float(scores[pos]), pos))
        top_hits: list[VectorQueryHit] = []
        for pos in order[:limit]:
            ch = self._chunks[sel_indices[pos]]
            top_hits.append(
                VectorQueryHit(
                    chunk_id=ch.id,
                    path=ch.path,
                    start_line=int(ch.start_line),
                    end_line=int(ch.end_line),
                    score=float(scores[pos]),
                    text=ch.text,
                    metadata=dict(ch.metadata or {}),
                ),
            )

        return VectorQueryResult(
            ok=True,
            query=q_text,
            hits=top_hits,
            total_candidates=len(sel_indices),
            model_id=self._identity.model_id,
            model_fingerprint=self._identity.model_fingerprint,
            vector_space_id=self._identity.vector_space_id,
            dimensions=self._identity.dimensions,
            chunks_embedding_digest=self.verification.chunks_embedding_digest,
            metadata_dir=str(self.metadata_dir),
        )


def query_vector_index(
    metadata_dir: str | Path,
    embedder: Any,
    query: str,
    *,
    limit: int = 10,
    search_filter: dict[str, Any] | None = None,
    exclude_revoked: bool = True,
    store_name: str = "default",
    store_version: str = "v1",
) -> VectorQueryResult:
    """One-shot convenience wrapper around ``VectorIndexQuerier``."""
    querier = VectorIndexQuerier(
        metadata_dir,
        embedder,
        store_name=store_name,
        store_version=store_version,
    )
    return querier.query(
        query,
        limit=limit,
        search_filter=search_filter,
        exclude_revoked=exclude_revoked,
    )
