"""Pluggable Bilingual Debiased V12 GBDT Reranker Bridge for Steno v3 L2.

Clean separation of concerns:
- Runs V12 MultiPathRecallIndex (using L0 authorized turns & real embeddings) + FastVectorizedGBDT
  loaded with bilingual debiased weights (R3 Universal default, or R2 Universal).
- Outputs ONLY `dict[record_id, score]` for Steno v3 L2 Adjudicator; NEVER bypasses L2
  supersedes-monotonicity, NEVER bypasses correction-exempt AdaGReS, and NEVER touches L3/L4.
"""
from __future__ import annotations

import inspect
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from reme.twinwake.nextgen_v12.joint_reranker import (
    FastVectorizedGBDT,
    build_reranker_candidates,
    extract_joint_pool_features,
)
from reme.twinwake.nextgen_v12._p0b1_tracks import (
    ENV_DOWNSTREAM_V2,
    ENV_GA_ENABLED,
    ENV_R5_D2_ENABLED,
    adaptive_pool_size,
    is_downstream_v2_enabled,
    is_ga_enabled,
    is_p0b1_enabled,
    is_r5_d2_enabled,
)
from reme.twinwake.nextgen_v12.multipath_recall import MultiPathConfig, MultiPathRecallIndex
from reme.twinwake.nextgen_v12 import v12_bridge
from .r5_d2.features import (
    EMBED_DIM as R5_D2_EMBED_DIM,
    latest_authorized_evidence_id,
    protect_latest_authorized_in_handoff,
)
from .r5_d2.weights import is_prior_available, is_r5_d2_available
from .r5_d2.scorer import ENV_SINGLE_POOL_PRIOR, ENV_SINGLE_POOL_REF_K, get_single_pool_ref_k, is_single_pool_prior_enabled
from reme.twinwake.nextgen_v12.unified_recall import is_unified_index_enabled

_LOG = logging.getLogger(__name__)

_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_R4_PROD_PATH = _WEIGHTS_DIR / "reranker_tree_v12_r4_strict_negmono_prod.json"
DEFAULT_R3_UNIVERSAL_PATH = Path(
    os.environ.get(
        "STENO_V3_RERANKER_PATH",
        str(DEFAULT_R4_PROD_PATH),
    )
)
DEFAULT_R2_UNIVERSAL_PATH = _WEIGHTS_DIR / "reranker_tree_v12_bilingual_debiased_universal.json"

_SCORER_CACHE_LOCK = threading.Lock()
_SCORER_CACHE: dict[Path, "DebiasedV12Scorer"] = {}


def get_default_r4_scorer(model_path: str | Path | None = None) -> "DebiasedV12Scorer":
    """Return a process-wide cached `DebiasedV12Scorer` for the bundled R4 GBDT weights."""
    if model_path is None:
        env_override = os.environ.get("STENO_V3_RERANKER_PATH", "").strip()
        resolved = Path(env_override) if env_override else DEFAULT_R4_PROD_PATH
    else:
        resolved = Path(model_path)
    resolved = resolved.resolve()
    with _SCORER_CACHE_LOCK:
        scorer = _SCORER_CACHE.get(resolved)
        if scorer is None:
            scorer = DebiasedV12Scorer(resolved)
            _SCORER_CACHE[resolved] = scorer
        return scorer


def get_default_d2_h2_scorer(weights_dir: str | Path | None = None):
    """Return a process-wide cached pure-PyTorch `D2H2Scorer` (lazy torch import)."""
    from .r5_d2.scorer import get_default_d2_h2_scorer as _get_d2

    return _get_d2(weights_dir)


def get_default_single_pool_prior_scorer(weights_dir: str | Path | None = None, *, ref_stat_k: int | None = None):
    """Return a process-wide cached pure-PyTorch `SinglePoolPriorScorer` (lazy torch import)."""
    from .r5_d2.scorer import get_default_single_pool_prior_scorer as _get_sp

    return _get_sp(weights_dir, ref_stat_k=ref_stat_k)


def _can_use_r5_d2(evidence_map: Mapping[str, Any], q_vec: Any) -> bool:
    """Return True iff torch+weights are available and query/evidence carry valid 1024-d dense vectors."""
    if not is_r5_d2_available() or q_vec is None:
        return False
    try:
        arr = np.asarray(q_vec, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != R5_D2_EMBED_DIM or not bool(np.all(np.isfinite(arr))):
            return False
    except Exception:
        return False
    for ev in evidence_map.values():
        emb = getattr(getattr(ev, "chunk", None), "embedding", None)
        if emb is None:
            return False
        try:
            if len(emb) != R5_D2_EMBED_DIM:
                return False
        except TypeError:
            return False
    return True


@dataclass
class DomainIndexBundle:
    mp_index: MultiPathRecallIndex
    turns: list[dict[str, Any]]
    turn_vecs: np.ndarray | None


class DebiasedV12Scorer:
    """Stateless domain-index + bilingual debiased GBDT scorer producing L2 `external_rank_scores`."""

    def __init__(self, model_path: str | Path = DEFAULT_R3_UNIVERSAL_PATH) -> None:
        self.model_path = Path(model_path)
        self.model = FastVectorizedGBDT.load(self.model_path)

    @property
    def model_version(self) -> str:
        return str(getattr(self.model, "version", "") or self.model_path.stem)

    @staticmethod
    def _apply_dedup(
        cands: Sequence[Mapping[str, Any]],
        raw_scores: Any,
        turn_vecs: Any,
        *,
        top_k: int,
        correction_protect: bool,
    ) -> list[int]:
        order = sorted(range(len(cands)), key=lambda i: (-float(raw_scores[i]), int(cands[i]["tid"])))
        raw_top_tids = [int(cands[i]["tid"]) for i in order[:top_k]]
        deduped_tids = None
        if turn_vecs is not None and len(cands) > 1:
            sig = inspect.signature(v12_bridge._apply_adagres_dedup)
            kwargs: dict[str, Any] = {"top_k": top_k, "alpha": 0.20}
            if "correction_protect" in sig.parameters:
                kwargs["correction_protect"] = correction_protect
            deduped_tids = v12_bridge._apply_adagres_dedup(cands, raw_scores, turn_vecs, **kwargs)
        return deduped_tids or raw_top_tids

    @staticmethod
    def build_domain_index(
        turns: Sequence[Mapping[str, Any]],
        turn_vecs: np.ndarray | None,
    ) -> DomainIndexBundle:
        v12_turns: list[dict[str, Any]] = []
        for idx, t in enumerate(turns):
            tid = int(t["tid"]) if "tid" in t else (int(t["turn"]) if isinstance(t.get("turn"), int) else idx + 1)
            sess = t.get("session") or t.get("session_id")
            v12_turns.append(
                {
                    "id": tid,
                    "authorized": True,
                    "session": sess,
                    "session_id": sess,
                    "date": str(t.get("timestamp") or "")[:10],
                    "time": str(t.get("timestamp") or ""),
                    "spoken_at": str(t.get("timestamp") or ""),
                    "known_at": str(t.get("known_at") or t.get("timestamp") or ""),
                    "user": str(t.get("user") or ""),
                    "assistant": str(t.get("assistant") or ""),
                }
            )
        arr = np.asarray(turn_vecs, dtype=np.float64) if turn_vecs is not None else None
        return DomainIndexBundle(
            mp_index=MultiPathRecallIndex(v12_turns, arr),
            turns=v12_turns,
            turn_vecs=arr,
        )

    def score_query(
        self,
        *,
        mp_index: DomainIndexBundle | MultiPathRecallIndex,
        query: str,
        q_vec: np.ndarray | None,
        now_str: str,
        id_prefix: str = "t",
        top_k: int = 12,
        correction_protect: bool = True,
    ) -> dict[str, float]:
        """Return `{record_id: ordered_score}` using full 46-dim R4 features + production AdaGReS correction_protect."""
        if isinstance(mp_index, DomainIndexBundle):
            idx_obj = mp_index.mp_index
            turns = mp_index.turns
            turn_vecs = mp_index.turn_vecs
        else:
            idx_obj = mp_index
            turns = None
            turn_vecs = None

        n_vis = (
            idx_obj.count_eligible(now_str)
            if hasattr(idx_obj, "count_eligible")
            else len(getattr(idx_obj, "_raw_turns", ()))
        )
        pool_sz = adaptive_pool_size(n_vis) if is_p0b1_enabled() else 120
        cfg_eff = MultiPathConfig.for_pool(pool_sz)
        q_list = np.asarray(q_vec, dtype=np.float64).tolist() if q_vec is not None else None
        mp_res = idx_obj.retrieve(query, q_list, now_str, cfg=cfg_eff)
        cands = build_reranker_candidates(mp_res, turns, mp_res.elig_global_indices)
        if not cands:
            return {}

        feats, _ = extract_joint_pool_features(
            query,
            cands,
            mp_res.visible_idfs,
            len(mp_res.elig_global_indices),
            feature_names=self.model.features,
        )
        raw_scores = self.model.predict_batch_array(feats)
        deduped_tids = self._apply_dedup(
            cands,
            raw_scores,
            turn_vecs,
            top_k=top_k,
            correction_protect=correction_protect,
        )

        # Encode exact rank order cleanly so L2 preserves top-K order deterministically without double-dedup distortion.
        # Cap emitted tail to top-120 R4 candidates so adaptive @180/@240 pool widening never dilutes balanced_refill r4_ids.
        out: dict[str, float] = {}
        top_set: set[int] = set()
        for rank, tid in enumerate(deduped_tids):
            tid_i = int(tid)
            top_set.add(tid_i)
            out[f"{id_prefix}{tid_i}"] = 100.0 - rank * 0.1
        tail_limit = max(0, 120 - len(top_set))
        if len(cands) <= 120:
            for i, c in enumerate(cands):
                tid_i = int(c["tid"])
                if tid_i not in top_set:
                    out[f"{id_prefix}{tid_i}"] = float(raw_scores[i])
        elif tail_limit > 0:
            tail_pairs = [
                (float(raw_scores[i]), int(c["tid"]))
                for i, c in enumerate(cands)
                if int(c["tid"]) not in top_set
            ]
            tail_pairs.sort(key=lambda kv: (-kv[0], kv[1]))
            for sc_v, tid_i in tail_pairs[:tail_limit]:
                out[f"{id_prefix}{tid_i}"] = sc_v
        return out

    def score_evidence_map(
        self,
        *,
        evidence_map: Mapping[str, Any],
        query: str,
        q_vec: Any = None,
        now: datetime | None = None,
        top_k: int = 12,
        correction_protect: bool = True,
        use_r5_d2: bool | None = None,
        cutoff_turn: int | None = None,
        allowed_paths: Sequence[str] | None = None,
        revoked_ids: Sequence[str] | set[str] | None = None,
        live_auth_checker: Any = None,
    ) -> dict[str, float]:
        """Score a ReMe visible `Evidence` mapping directly, returning `{chunk_id: score}`.

        When L0 restrictions (`revoked_ids`, `live_auth_checker`, `allowed_paths`, `cutoff_turn`)
        are supplied, filters `evidence_map` strictly via L0 BEFORE adaptive pool sizing or scoring.
        When `STENO_35_R5_D2_ENABLED=1` or `STENO_35_GA_ENABLED=1` (or `use_r5_d2=True`),
        dispatches to the bundled pure-PyTorch `D2_H2` (205-d) reranker when PyTorch and
        1024-d dense embeddings are available, gracefully falling back to R4 GBDT otherwise.
        """
        if not evidence_map or not isinstance(query, str) or not query.strip():
            return {}
        eff_now = now if isinstance(now, datetime) else datetime.now(timezone.utc)
        eff_evidence_map = evidence_map
        if (
            cutoff_turn is not None
            or allowed_paths is not None
            or revoked_ids
            or live_auth_checker is not None
        ):
            from .reme_adapter import filter_authorized_evidence_map

            eff_evidence_map = filter_authorized_evidence_map(
                evidence_map,
                query=query,
                now=eff_now,
                cutoff_turn=cutoff_turn,
                allowed_paths=allowed_paths,
                revoked_ids=revoked_ids,
                live_auth_checker=live_auth_checker,
            )
            if not eff_evidence_map:
                return {}

        if is_single_pool_prior_enabled() and use_r5_d2 is not False:
            # Strict opt-in single-pool prior.pt path: NEVER silently fall back to R4.
            if not is_prior_available():
                raise RuntimeError("STENO_354_SINGLE_POOL_PRIOR=1 requested but torch or prior.pt is unavailable")
            pool_mode = "unified5" if is_unified_index_enabled() else "rc2"
            sp_scorer = get_default_single_pool_prior_scorer()
            last_id = (
                latest_authorized_evidence_id(eff_evidence_map)
                if is_downstream_v2_enabled()
                else None
            )
            return sp_scorer.score_evidence_map(
                evidence_map=eff_evidence_map,
                query=query,
                q_vec=q_vec,
                now=eff_now,
                pool_mode=pool_mode,
                cutoff_turn=cutoff_turn,
                top_k=top_k,
                correction_protect=correction_protect,
                preserve_last_id=last_id,
            )

        want_d2 = is_r5_d2_enabled() if use_r5_d2 is None else bool(use_r5_d2)
        if want_d2 and _can_use_r5_d2(eff_evidence_map, q_vec):
            try:
                d2_scorer = get_default_d2_h2_scorer()
                last_id = (
                    latest_authorized_evidence_id(eff_evidence_map)
                    if is_downstream_v2_enabled()
                    else None
                )
                return d2_scorer.score_evidence_map(
                    evidence_map=eff_evidence_map,
                    query=query,
                    q_vec=q_vec,
                    now=eff_now,
                    top_k=top_k,
                    correction_protect=correction_protect,
                    preserve_last_id=last_id,
                )
            except Exception as exc:
                _LOG.warning("R5 D2_H2 scoring unavailable (%s); falling back to R4 GBDT.", exc)

        snapshot, eff_q_vec, now_str, _cache_hit = v12_bridge._get_or_build_v12_snapshot(
            eff_evidence_map,
            now=eff_now,
            q_vec=q_vec,
        )
        n_vis = (
            snapshot.mp_index.count_eligible(now_str)
            if hasattr(snapshot.mp_index, "count_eligible")
            else len(eff_evidence_map)
        )
        pool_sz = adaptive_pool_size(n_vis) if is_p0b1_enabled() else 120
        cfg_eff = MultiPathConfig.for_pool(pool_sz)
        mp_res = snapshot.mp_index.retrieve(query, eff_q_vec, now_str, cfg=cfg_eff)
        cands = build_reranker_candidates(mp_res, None, mp_res.elig_global_indices)
        if not cands:
            return {}

        feats, _ = extract_joint_pool_features(
            query,
            cands,
            mp_res.visible_idfs,
            len(mp_res.elig_global_indices),
            feature_names=self.model.features,
        )
        raw_scores = self.model.predict_batch_array(feats)
        turn_vecs = snapshot.mp_index.turn_vecs if snapshot.has_dense_vecs else None
        deduped_tids = self._apply_dedup(
            cands,
            raw_scores,
            turn_vecs,
            top_k=top_k,
            correction_protect=correction_protect,
        )

        out: dict[str, float] = {}
        top_set: set[int] = set()
        for rank, tid in enumerate(deduped_tids):
            tid_i = int(tid)
            cid = snapshot.tid_to_cid.get(tid_i)
            if cid is not None:
                top_set.add(tid_i)
                out[cid] = 100.0 - rank * 0.1
        tail_limit = max(0, 120 - len(top_set))
        if len(cands) <= 120:
            for i, c in enumerate(cands):
                tid_i = int(c["tid"])
                if tid_i not in top_set:
                    cid = snapshot.tid_to_cid.get(tid_i)
                    if cid is not None:
                        out[cid] = float(raw_scores[i])
        elif tail_limit > 0:
            tail_pairs = []
            for i, c in enumerate(cands):
                tid_i = int(c["tid"])
                if tid_i not in top_set:
                    cid = snapshot.tid_to_cid.get(tid_i)
                    if cid is not None:
                        tail_pairs.append((float(raw_scores[i]), tid_i, cid))
            tail_pairs.sort(key=lambda kv: (-kv[0], kv[1]))
            for sc_v, _tid_i, cid in tail_pairs[:tail_limit]:
                out[cid] = sc_v
        return out
