"""Production bridge for Steno 3.5.4. Inputs are scoped by search, then frozen at L0."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from hashlib import file_digest
import os
from pathlib import Path
from threading import Lock
from typing import Any, Mapping, Sequence

from .contracts import LiveAuthChecker, PipelineProfile, RenderReceipt
from .due_runtime import DueRequest
from .l0_auth import build_authorized_view
from .reme_adapter import evidence_map_to_records, is_steno_v3_enabled, is_steno_v3_r4_enabled

_TRUE = {"1", "true", "on", "yes"}
_LOCK = Lock()
_BACKBONE_SHA = "6307d6d4f05ff1abcb77daf262ca8be48aae4d70bed9b229251a2152aa75e558"
_PRUNER_SHA = "620b5e9f7832e0b91938dfaa14d68eb0091c7886851d7c157d80d182d26a6d4f"


def configure_read_defaults() -> bool:
    """Install managed-worker defaults once; never overwrite a user setting."""
    if not (
        os.getenv("STENO_354_ENABLED", "0").strip().lower() in _TRUE
        and os.getenv("STENO_35_GA_ENABLED", "1").strip().lower() in _TRUE
        and is_steno_v3_enabled()
        and is_steno_v3_r4_enabled()
    ):
        return False
    from ..nextgen_v12._p0b1_tracks import is_r5_d2_enabled, is_rc2_enabled
    from ..nextgen_v12.unified_recall import is_unified_index_enabled
    from .r5_d2.scorer import is_single_pool_prior_enabled
    from .v16_complete import get_complete_v16_env

    for key, value in get_complete_v16_env().items():
        os.environ.setdefault(key, value)
    return is_r5_d2_enabled() and is_rc2_enabled() and is_unified_index_enabled() and not is_single_pool_prior_enabled()


def _verified(path: Path, expected: str) -> bool:
    with path.open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest() == expected


@lru_cache(maxsize=1)
def _load_engine(backbone: Path, use_gpu: bool):
    """One model per worker. Missing optional dependencies/assets retain the pure retrieval engine."""
    from .v16_complete import StenoCompleteV16Engine

    def cpu(reason):
        return StenoCompleteV16Engine(device="cpu_fallback"), reason

    pruner = Path(__file__).parent / "weights" / "sent_pruner_v18_1_res.pt"
    if not use_gpu:
        return cpu("disabled")
    if not backbone.is_absolute() or not (backbone / "model.safetensors").is_file() or not pruner.is_file():
        return cpu("missing_v18_1_assets")
    try:
        import torch

        if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            return cpu("no_bf16_cuda")
        if not _verified(pruner, _PRUNER_SHA) or not _verified(backbone / "model.safetensors", _BACKBONE_SHA):
            return cpu("v18_1_checksum_mismatch")
        engine = StenoCompleteV16Engine(
            backbone, device="cuda", pruner_ckpt=pruner, enable_memory_view=False,
            tau_sent=0.35, enable_todo1_sentence_fill=True, max_todo1_items=6, enable_sliding_window=True,
        )
        return engine, None
    except Exception as exc:
        return cpu("v18_1_load:" + type(exc).__name__)


def run_complete(
    *,
    query: str,
    inputs: Sequence[tuple[str, Any, Mapping[str, Any]]],
    evidence_map: Mapping[str, Any],
    now: datetime,
    profile: PipelineProfile,
    cutoff_turn: int | None,
    allowed_paths,
    revoked_ids,
    scoped_filter_active: bool,
    live_auth_checker: LiveAuthChecker | None,
    request_id: str,
    due_request: DueRequest | None,
) -> tuple[RenderReceipt | None, dict[str, Any]]:
    """Only score admitted evidence. A missing dense contract delegates to existing R4."""
    from .debiased_reranker import _can_use_r5_d2, is_downstream_v2_enabled, latest_authorized_evidence_id
    from .r5_d2.scorer import SinglePoolPriorScorer
    from .reme_adapter import _calendar_zone

    if not evidence_map or any(embedding is None for _, embedding, _ in inputs):
        return None, {"reason": "no_candidates_or_query_embedding"}
    raw = evidence_map_to_records(evidence_map, calendar_zone=_calendar_zone(now, due_request))
    if any(row["id"] != cid for row, cid in zip(raw, evidence_map)):
        return None, {"reason": "source_id_mapping"}
    view = build_authorized_view(
        query=query, raw_records=raw, now=now, cutoff_turn=cutoff_turn, profile=profile,
        allowed_paths=allowed_paths, revoked_ids=revoked_ids, scoped_filter_active=scoped_filter_active,
        live_auth_checker=live_auth_checker, request_id=request_id,
    )
    rows = []
    records = {rec.record_id: rec for rec in view.records}
    if not records or any(rec.embedding is None for rec in view.records):
        return None, {"reason": "no_dense_authorized_view"}
    for text, embedding, scoped in inputs:
        admitted = {cid: evidence_map[cid] for cid in scoped if cid in records}
        if not admitted or not _can_use_r5_d2(admitted, embedding):
            return None, {"reason": "dense_d2_unavailable"}
        pool = SinglePoolPriorScorer._build_single_pool(
            admitted, text, embedding, now, pool_mode="unified5", cutoff_turn=cutoff_turn,
        )
        if not pool[1].candidates:
            return None, {"reason": "empty_unified_pool"}
        rows.append({
            "pool": pool, "query": text, "q_vec": embedding, "now": now, "evidence_map": admitted,
            "top_k": int(profile.max_primary),
            "preserve_last_id": latest_authorized_evidence_id(admitted) if is_downstream_v2_enabled() else None,
        })

    path = os.getenv("STENO_354_BACKBONE_DIR") or "~/.steno/models/qwen3-reranker-0.6b-v18.1"
    use_gpu = os.getenv("STENO_354_V17_SENT_PRUNER", "1").strip().lower() in _TRUE
    with _LOCK:
        engine, reason = _load_engine(Path(path).expanduser(), use_gpu)
    receipt, meta = engine.run_authorized_view(
        view, rows, mode="auto", refill_vectors={r.record_id: r.embedding for r in view.records},
        due_request=due_request,
    )
    # Calendar and compact matched sentences may add material after the pipeline's L4 gate.
    if receipt.commit_ok and live_auth_checker is not None:
        for rid in {span.root_id for span in receipt.trace.delivered_spans}:
            record = records.get(rid)
            if record is None or not live_auth_checker(rid, record.path, record.source_version):
                raise PermissionError("Steno 3.5.4 authorization changed before delivery")
    return receipt, {
        "complete_mode": meta["complete_mode"],
        "model": "v18.1" if meta["complete_mode"] == "v17_single_view_unified" else "cpu_w2",
        "fallback_reason": meta.get("fallback_reason", reason),
        "pool_sizes": [len(row["pool"][1].candidates) for row in rows],
        "todo1_added": meta.get("todo1_added", 0),
        "pruned_asst_turns": meta.get("pruned_asst_turns", 0),
        "elapsed_ms": meta["elapsed_ms"],
    }
