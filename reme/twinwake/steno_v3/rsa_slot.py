"""Standardized 0-LLM Semantic Likelihood Matrix (RSA / Sinkhorn) Dual-Slot Module.

Implements the frozen 4-party RSA interface contract:
  - Slot 1 (L1 matrix/feature slot): zero-copy reuse of pre-normalized turn vectors & Stage-1
    `sem_rsa` features in `UnifiedRecallIndex` (plus optional per-turn aggregated MultiView inputs).
  - Slot 2 (`apply_rsa_slot`, default `enabled=False`): mutually exclusive stages:
      * `stage="pre_shortlist"`: de-hubs `240 -> shortlist_k` (default 32) BEFORE listwise Vernier
        pruning while locking Top `lock_head_k` seats and protecting rare evidence tracks.
      * `stage="post_score"`: tail-only fusion (`lock_head_k` locked) AFTER an independent ranker.
  - Hard invariant: NEVER mutates `PruningDecision` keep/drop probabilities or empty-set decisions.
"""
from __future__ import annotations

import math
import os
from time import perf_counter
from typing import Any, Mapping, Sequence

try:
    import numpy as _np  # type: ignore
except Exception:  # pragma: no cover
    _np = None

from .contracts import RsaSlotConfig

ENV_RSA_SLOT_ENABLED = "STENO_354_RSA_SLOT"
ENV_RSA_SLOT_STAGE = "STENO_354_RSA_SLOT_STAGE"
ENV_RSA_SLOT_SHORTLIST_K = "STENO_354_RSA_SLOT_SHORTLIST_K"
ENV_RSA_SLOT_LOCK_HEAD_K = "STENO_354_RSA_SLOT_LOCK_HEAD_K"
ENV_RSA_SLOT_WEIGHT = "STENO_354_RSA_SLOT_WEIGHT"
ENV_RSA_SLOT_SCOPE_M = "STENO_354_RSA_SLOT_SCOPE_M"
ENV_RSA_SLOT_DEDUP_L1 = "STENO_354_RSA_SLOT_DEDUP_L1"

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def resolve_rsa_slot_config(
    cfg: RsaSlotConfig | None = None,
    env: Mapping[str, str] | None = None,
) -> RsaSlotConfig:
    """Resolve `RsaSlotConfig` from explicit object or env vars (default strictly OFF)."""
    if cfg is not None:
        return cfg
    src = os.environ if env is None else env
    enabled = str(src.get(ENV_RSA_SLOT_ENABLED, "0")).strip().lower() in _TRUTHY
    if not enabled:
        return RsaSlotConfig(enabled=False)
    raw_stage = str(src.get(ENV_RSA_SLOT_STAGE, "pre_shortlist")).strip().lower()
    stage = "post_score" if raw_stage == "post_score" else "pre_shortlist"

    def _int(name: str, default: int, lo: int, hi: int) -> int:
        try:
            return max(lo, min(hi, int(str(src.get(name, default)).strip())))
        except Exception:
            return default

    def _flt(name: str, default: float, lo: float, hi: float) -> float:
        try:
            v = float(str(src.get(name, default)).strip())
            return max(lo, min(hi, v)) if math.isfinite(v) else default
        except Exception:
            return default

    dedup_l1 = str(src.get(ENV_RSA_SLOT_DEDUP_L1, "1")).strip().lower() in _TRUTHY
    return RsaSlotConfig(
        enabled=True,
        stage=stage,
        shortlist_k=_int(ENV_RSA_SLOT_SHORTLIST_K, 32, 8, 120),
        lock_head_k=_int(ENV_RSA_SLOT_LOCK_HEAD_K, 6, 0, 24),
        rsa_weight=_flt(ENV_RSA_SLOT_WEIGHT, 0.25, 0.0, 2.0),
        scope_top_m=_int(ENV_RSA_SLOT_SCOPE_M, 80, 16, 240),
        dedup_l1_rsa_weight=dedup_l1,
    )


def compute_log_sinkhorn_rsa_z(
    q_vec: Any,
    doc_vecs: Any,
    *,
    tau: float = 0.08,
    steps: int = 2,
) -> tuple[list[float], list[float]]:
    """0-LLM 2-step log-domain Sinkhorn pragmatic competition over `[q_vec; doc_vecs]` x `doc_vecs`.

    Returns `(rsa_scores, rsa_z_scores)` of length `M = len(doc_vecs)`.
    Uses pure NumPy vectorized log-sum-exp (< 8 ms for M <= 80, D = 1024).
    """
    if _np is None or q_vec is None or doc_vecs is None:
        return [], []
    q = _np.asarray(q_vec, dtype=_np.float32).reshape(-1)
    D = _np.asarray(doc_vecs, dtype=_np.float32)
    if D.ndim != 2 or D.shape[0] < 2 or q.shape[0] != D.shape[1]:
        return [], []
    qn = float(_np.linalg.norm(q))
    if not math.isfinite(qn) or qn <= 1e-9:
        return [0.0] * D.shape[0], [0.0] * D.shape[0]
    q = q / qn
    dn = _np.linalg.norm(D, axis=1, keepdims=True)
    safe_dn = _np.where(dn > 1e-9, dn, 1.0)
    U = _np.where(dn > 1e-9, D / safe_dn, 0.0)

    # Rows = [q; U] (shape M+1, dim), Cols = U (shape M, dim)
    rows = _np.vstack([q[None, :], U])
    eff_tau = max(1e-3, float(tau))
    log_m = (rows @ U.T).astype(_np.float64) / eff_tau

    # Alternating column (speaker pragmatic de-hubbing) -> row (listener) log-softmax
    # Mathematically aligned with `unified_recall.compute_sem_rsa`.
    for _ in range(max(1, int(steps))):
        cmax = _np.max(log_m, axis=0, keepdims=True)
        log_m = log_m - (cmax + _np.log(_np.sum(_np.exp(log_m - cmax), axis=0, keepdims=True)))
        rmax = _np.max(log_m, axis=1, keepdims=True)
        log_m = log_m - (rmax + _np.log(_np.sum(_np.exp(log_m - rmax), axis=1, keepdims=True)))

    q_row = _np.nan_to_num(log_m[0], nan=0.0, posinf=0.0, neginf=0.0)
    rsa_scores = [float(x) for x in q_row]

    mu = float(_np.mean(q_row))
    sd = float(_np.std(q_row))
    if sd <= 1e-9:
        rsa_z = [0.0] * len(rsa_scores)
    else:
        rsa_z = [float(max(-5.0, min(5.0, (x - mu) / sd))) for x in q_row]
    return rsa_scores, rsa_z


def apply_rsa_slot(
    ordered_ids: Sequence[str],
    base_scores: Mapping[str, float],
    *,
    q_vec: Any = None,
    vectors_by_id: Mapping[str, Any] | None = None,
    precomputed_rsa_z: Mapping[str, float] | None = None,
    cfg: RsaSlotConfig | None = None,
    protected_ids: frozenset[str] = frozenset(),
) -> tuple[list[str], dict[str, float], dict[str, Any]]:
    """Apply standardized RSA Slot 2 (`pre_shortlist` or `post_score`).

    Guarantees:
      1. When `cfg.enabled` is False: returns untouched copy with `triggered=False`.
      2. Locks Top `lock_head_k` seats verbatim (`head_retained_rate == 1.0`).
      3. Never drops `protected_ids` below their relative protection boundary.
      4. Emits standardized `rsa_slot_trace`.
    """
    t0 = perf_counter()
    eff_cfg = resolve_rsa_slot_config(cfg)
    base_order = list(ordered_ids)
    out_scores = {rid: float(base_scores.get(rid, 0.0)) for rid in base_order}
    if not eff_cfg.enabled or len(base_order) <= eff_cfg.lock_head_k + 1:
        return base_order, out_scores, {
            "enabled": bool(eff_cfg.enabled),
            "stage": eff_cfg.stage,
            "triggered": False,
            "head_retained_rate": 1.0,
            "shortlist_churn_cnt": 0,
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
        }

    scope_m = min(len(base_order), max(eff_cfg.shortlist_k, eff_cfg.scope_top_m))
    scope_ids = base_order[:scope_m]

    # Resolve RSA z-scores: prefer precomputed L1 Stage-1 RSA z if fully covering scope, else compute live
    rsa_z_map: dict[str, float] = {}
    if precomputed_rsa_z is not None and all(rid in precomputed_rsa_z for rid in scope_ids):
        for rid in scope_ids:
            v = float(precomputed_rsa_z[rid])
            rsa_z_map[rid] = v if math.isfinite(v) else 0.0
    elif _np is not None and q_vec is not None and vectors_by_id is not None:
        valid_ids = [rid for rid in scope_ids if vectors_by_id.get(rid) is not None]
        if len(valid_ids) >= 2:
            mat = _np.stack([_np.asarray(vectors_by_id[rid], dtype=_np.float32) for rid in valid_ids], axis=0)
            _, rz = compute_log_sinkhorn_rsa_z(q_vec, mat, tau=eff_cfg.tau, steps=eff_cfg.sinkhorn_steps)
            for rid, z in zip(valid_ids, rz):
                rsa_z_map[rid] = z

    if not rsa_z_map:
        return base_order, out_scores, {
            "enabled": True,
            "stage": eff_cfg.stage,
            "triggered": False,
            "reason": "no_vectors_or_precomputed_rsa",
            "head_retained_rate": 1.0,
            "shortlist_churn_cnt": 0,
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
        }

    lock_k = min(eff_cfg.lock_head_k, scope_m)
    head_ids = scope_ids[:lock_k]
    tail_ids = scope_ids[lock_k:]
    rest_ids = base_order[scope_m:]

    # Standardize base scores strictly over tail_ids to preserve head cliff and scale invariance
    tail_base = [out_scores[rid] for rid in tail_ids]
    t_mu = sum(tail_base) / max(1, len(tail_base))
    t_var = sum((x - t_mu) ** 2 for x in tail_base) / max(1, len(tail_base))
    t_sd = math.sqrt(t_var) if t_var > 1e-12 else 1.0

    # Keep tail strictly below the locked head floor so locked head seats NEVER flip
    head_floor = min((out_scores[rid] for rid in head_ids), default=0.0)
    fused_tail: list[tuple[float, int, str]] = []
    for idx, rid in enumerate(tail_ids):
        zb = (out_scores[rid] - t_mu) / t_sd
        zr = rsa_z_map.get(rid, 0.0)
        prot_bonus = 0.35 if rid in protected_ids else 0.0
        f = zb + eff_cfg.rsa_weight * zr + prot_bonus
        fused_tail.append((f, -idx, rid))
    fused_tail.sort(reverse=True)

    new_tail_ids = [rid for _, _, rid in fused_tail]
    new_order = head_ids + new_tail_ids + rest_ids

    # Map reordered tail scores monotonically below head_floor (preserving tail score range)
    tail_sorted_orig = sorted(tail_base, reverse=True)
    for rank_i, rid in enumerate(new_tail_ids):
        mapped = tail_sorted_orig[rank_i]
        if head_ids and mapped >= head_floor:
            mapped = head_floor - 1e-4 * (rank_i + 1)
        out_scores[rid] = float(mapped)

    k_chk = min(eff_cfg.shortlist_k, len(base_order))
    old_short = set(base_order[:k_chk])
    new_short = set(new_order[:k_chk])
    churn_cnt = len(new_short - old_short)
    head_retained = (
        len(set(head_ids) & set(new_order[:lock_k])) / max(1, lock_k) if lock_k > 0 else 1.0
    )

    trace = {
        "enabled": True,
        "stage": eff_cfg.stage,
        "triggered": True,
        "scope_m": scope_m,
        "shortlist_k": k_chk,
        "lock_head_k": lock_k,
        "rsa_weight": eff_cfg.rsa_weight,
        "dedup_l1_rsa_weight": eff_cfg.dedup_l1_rsa_weight,
        "head_retained_rate": round(head_retained, 4),
        "shortlist_churn_cnt": churn_cnt,
        "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
    }
    return new_order, out_scores, trace
