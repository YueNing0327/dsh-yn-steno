"""Zero-parameter Stage-1 Pre-top_cut Semantic RSA (2-step Sinkhorn) Reranker.

Strictly opt-in (`STENO_353_SEM_RSA_RERANK=1`, default `0` = zero diff):
- Operates inside `D2H2Scorer.score_evidence_map` and `SinglePoolPriorScorer.score_evidence_map`
  on the continuous `raw` score space BEFORE `top_cut` (never after the 100.0 - 0.1*rank cliff).
- Restricts Sinkhorn competition rows strictly to Stage-1 Top-N (default 80) pure dialogue
  candidates (excluding unsigned `_note_body` notes) with tau=0.08, 2 Sinkhorn steps.
- Protects head ranks `#1..#protect_head` (default 6, configurable 4|6) untouched, smoothly
  fuses `raw_new = raw + w * sigma_raw * z_sem_rsa` without ever crossing the protect-head
  ceiling, and auto-bypasses missing dense vectors or assistant-heavy doc-QA pools (BEAM).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import os
from typing import Any

import numpy as np

from ..l4_renderer import count_tokens

ENV_SEM_RSA_RERANK = "STENO_353_SEM_RSA_RERANK"
ENV_SEM_RSA_PROTECT_HEAD = "STENO_353_SEM_RSA_PROTECT_HEAD"
ENV_SEM_RSA_WEIGHT = "STENO_353_SEM_RSA_WEIGHT"
ENV_SEM_RSA_TOP_N = "STENO_353_SEM_RSA_TOP_N"
ENV_SEM_RSA_COS_FLOOR_Q = "STENO_353_SEM_RSA_COS_FLOOR_Q"

DEFAULT_SEM_RSA_PROTECT_HEAD = 6
DEFAULT_SEM_RSA_WEIGHT = 0.25
DEFAULT_SEM_RSA_TOP_N = 80
DEFAULT_SEM_RSA_TAU = 0.08
DEFAULT_SEM_RSA_STEPS = 2
DEFAULT_SEM_RSA_COS_FLOOR_Q = 0.50
MIN_PURE_DIALOGUE_FOR_FILTER = 8

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def sem_rsa_rerank_enabled() -> bool:
    return os.getenv(ENV_SEM_RSA_RERANK, "0").strip().lower() in _TRUTHY


def _parse_int_env(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return max(lo, min(hi, val))


def _parse_float_env(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    return max(lo, min(hi, val))


def get_sem_rsa_protect_head() -> int:
    return _parse_int_env(ENV_SEM_RSA_PROTECT_HEAD, DEFAULT_SEM_RSA_PROTECT_HEAD, 1, 24)


def get_sem_rsa_weight() -> float:
    return _parse_float_env(ENV_SEM_RSA_WEIGHT, DEFAULT_SEM_RSA_WEIGHT, 0.0, 2.0)


def get_sem_rsa_top_n() -> int:
    return _parse_int_env(ENV_SEM_RSA_TOP_N, DEFAULT_SEM_RSA_TOP_N, 16, 120)


def get_sem_rsa_cos_floor_q() -> float:
    return _parse_float_env(ENV_SEM_RSA_COS_FLOOR_Q, DEFAULT_SEM_RSA_COS_FLOOR_Q, 0.0, 0.90)


def _extract_dialogue_role_texts(ev: Any) -> tuple[str, str, bool]:
    """Return `(user_text, assistant_text, is_unsigned_note)` for an `evidence_map` entry."""
    if ev is None:
        return "", "", True

    source = getattr(ev, "source", None)
    if not isinstance(source, Mapping):
        source = {}
    chunk = getattr(ev, "chunk", None)
    meta = getattr(chunk, "metadata", None) if chunk is not None else None
    if not isinstance(meta, Mapping):
        meta = {}
    extra = getattr(ev, "extra", None)
    if not isinstance(extra, Mapping):
        extra = {}

    path = str(source.get("path") or getattr(chunk, "path", "") or "")
    utts = source.get("utterances") or ()

    user_parts: list[str] = []
    asst_parts: list[str] = []
    saw_utt = False
    all_unsigned = True
    if isinstance(utts, Sequence) and not isinstance(utts, (str, bytes)):
        for u in utts:
            if not isinstance(u, Mapping):
                all_unsigned = False
                continue
            saw_utt = True
            speaker = u.get("speaker")
            if speaker is not None:
                all_unsigned = False
            txt = str(u.get("text") or "").strip()
            if not txt:
                continue
            if speaker == "user":
                user_parts.append(txt)
            elif speaker in ("assistant", "system"):
                asst_parts.append(txt)

    user_text = "\n".join(user_parts).strip()
    asst_text = "\n".join(asst_parts).strip()

    explicit_note = bool(
        source.get("_note_body") or meta.get("_note_body") or extra.get("_note_body")
    )
    if explicit_note and not user_text and not asst_text:
        return "", "", True
    if not user_text and not asst_text:
        if path.lower().endswith(".md") and (all_unsigned or not saw_utt):
            return "", "", True
        if saw_utt and all_unsigned:
            return "", "", True
        body = str(getattr(ev, "body", "") or "").strip()
        if body:
            return body, "", False
        return "", "", True
    return user_text, asst_text, False


def is_evidence_unsigned_note(ev: Any) -> bool:
    """Return True iff `ev` is an unsigned `_note_body` note rather than a real dialogue turn."""
    _, _, is_note = _extract_dialogue_role_texts(ev)
    return is_note


def is_evidence_pool_assistant_heavy_doc_qa(
    evidence_map: Mapping[str, Any],
    ordered_dialogue_ids: Sequence[str],
    *,
    asst_ratio_threshold: float = 3.0,
    max_avg_user_tokens: float = 150.0,
    massive_asst_ratio_threshold: float = 2.5,
    min_massive_asst_tokens: float = 700.0,
) -> bool:
    """Mirror `stage1_guards.is_assistant_heavy_doc_qa` on `evidence_map` dialogue heads (BEAM protection)."""
    sample_texts: list[tuple[str, str]] = []
    for cid in ordered_dialogue_ids[:12]:
        u, a, is_note = _extract_dialogue_role_texts(evidence_map.get(cid))
        if not is_note and (u or a):
            sample_texts.append((u, a))
    if not sample_texts:
        return False

    total_user_chars = sum(len(u) for u, _ in sample_texts)
    total_asst_chars = sum(len(a) for _, a in sample_texts)
    asst_ratio = total_asst_chars / max(total_user_chars, 1)
    if asst_ratio < min(asst_ratio_threshold, massive_asst_ratio_threshold):
        return False
    if asst_ratio > asst_ratio_threshold:
        avg_user_tokens = sum(count_tokens(u) for u, _ in sample_texts) / len(sample_texts)
        if avg_user_tokens < max_avg_user_tokens:
            return True
    if asst_ratio >= massive_asst_ratio_threshold:
        avg_asst_tokens = sum(count_tokens(a) for _, a in sample_texts) / len(sample_texts)
        if avg_asst_tokens >= min_massive_asst_tokens:
            return True
    return False


def compute_sinkhorn_sem_rsa(
    q_unit: np.ndarray,
    cand_unit: np.ndarray,
    *,
    tau: float = DEFAULT_SEM_RSA_TAU,
    n_steps: int = DEFAULT_SEM_RSA_STEPS,
) -> np.ndarray:
    """2-step Sinkhorn semantic RSA log-posterior over Stage-1 Top-N dialogue candidates.

    Rows u: `[q_unit; cand_unit]` (M+1, D)
    Cols h: `cand_unit` (M, D)
    M[u, h] = exp(cos(u, h) / tau) with alternating listener (row) & speaker (col) normalization.
    """
    m = cand_unit.shape[0]
    if m == 0:
        return np.zeros(0, dtype=np.float64)

    q_row = q_unit.reshape(1, -1).astype(np.float32, copy=False)
    c_mat = cand_unit.astype(np.float32, copy=False)
    rows = np.concatenate([q_row, c_mat], axis=0)
    sim = (rows @ c_mat.T).astype(np.float64)

    inv_tau = 1.0 / max(float(tau), 1e-4)
    sim_scaled = (sim - sim.max(axis=1, keepdims=True)) * inv_tau
    P = np.exp(np.clip(sim_scaled, -40.0, 0.0))

    steps = max(1, int(n_steps))
    for _ in range(steps):
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
        P /= np.maximum(P.sum(axis=0, keepdims=True), 1e-12)

    q_post = P[0, :]
    q_post = q_post / max(float(q_post.sum()), 1e-12)
    return np.log(q_post + 1e-12)


def apply_sem_rsa_rerank(
    raw_scores: np.ndarray,
    pool_ids: Sequence[str],
    candidates: Sequence[Mapping[str, Any]],
    turn_vecs: np.ndarray | None,
    q_vec: Any,
    evidence_map: Mapping[str, Any],
    *,
    protect_head: int | None = None,
    weight: float | None = None,
    top_n: int | None = None,
    tau: float = DEFAULT_SEM_RSA_TAU,
    n_steps: int = DEFAULT_SEM_RSA_STEPS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply zero-parameter Sinkhorn `sem_rsa` reranking on continuous `raw` scores before `top_cut`."""
    raw_arr = np.asarray(raw_scores, dtype=np.float64)
    out = raw_arr.copy()
    n = len(pool_ids)

    eff_head = get_sem_rsa_protect_head() if protect_head is None else max(1, int(protect_head))
    eff_weight = get_sem_rsa_weight() if weight is None else max(0.0, float(weight))
    eff_top_n = get_sem_rsa_top_n() if top_n is None else max(16, int(top_n))

    if n == 0 or eff_weight <= 0.0 or len(raw_arr) != n or len(candidates) != n:
        return out, {"applied": False, "reason": "disabled_or_empty"}

    if turn_vecs is None or q_vec is None:
        return out, {"applied": False, "reason": "no_dense"}

    try:
        q_arr = np.asarray(q_vec, dtype=np.float64)
        tv_mat = np.asarray(turn_vecs, dtype=np.float32)
    except Exception:
        return out, {"applied": False, "reason": "invalid_dense"}

    if q_arr.ndim != 1 or q_arr.shape[0] == 0 or not bool(np.all(np.isfinite(q_arr))):
        return out, {"applied": False, "reason": "invalid_q_vec"}
    if tv_mat.ndim != 2 or tv_mat.shape[1] != q_arr.shape[0]:
        return out, {"applied": False, "reason": "dim_mismatch"}

    q_norm = float(np.linalg.norm(q_arr))
    if not math.isfinite(q_norm) or q_norm <= 1e-12:
        return out, {"applied": False, "reason": "zero_q_vec"}
    q_unit = (q_arr / q_norm).astype(np.float32)

    # Filter strictly to pure dialogue turns (exclude unsigned `_note_body` notes);
    # safely fall back to all visible candidates if fewer than 8 pure dialogue turns exist.
    dialogue_idxs: list[int] = []
    for idx, cid in enumerate(pool_ids):
        if not is_evidence_unsigned_note(evidence_map.get(cid)):
            dialogue_idxs.append(idx)

    fallback_all_visible = False
    if len(dialogue_idxs) < MIN_PURE_DIALOGUE_FOR_FILTER:
        dialogue_idxs = list(range(n))
        fallback_all_visible = True

    if len(dialogue_idxs) <= eff_head + 1:
        return out, {"applied": False, "reason": "too_few_dialogue"}

    # Sort pure dialogue candidates by original continuous `raw` descending
    dialogue_idxs.sort(key=lambda i: (-float(raw_arr[i]), int(candidates[i]["tid"])))
    top_dialogue_idxs = dialogue_idxs[:eff_top_n]

    # Auto-skip assistant-heavy doc-QA pools (e.g., BEAM-100K zero-regression protection)
    head_dialogue_ids = [pool_ids[i] for i in top_dialogue_idxs[:12]]
    if is_evidence_pool_assistant_heavy_doc_qa(evidence_map, head_dialogue_ids):
        return out, {"applied": False, "reason": "assistant_heavy_doc_qa"}

    # Gather valid dense vectors for the Top-N pure dialogue subset
    valid_pool_idxs: list[int] = []
    valid_vecs: list[np.ndarray] = []
    n_rows = tv_mat.shape[0]
    for p_idx in top_dialogue_idxs:
        vec_row = int(candidates[p_idx]["tid"]) - 1
        if vec_row < 0 or vec_row >= n_rows:
            continue
        v = tv_mat[vec_row]
        if not bool(np.all(np.isfinite(v))):
            continue
        nrm = float(np.linalg.norm(v))
        if nrm <= 1e-12:
            continue
        valid_pool_idxs.append(p_idx)
        valid_vecs.append(v / nrm)

    if len(valid_pool_idxs) <= eff_head + 1:
        return out, {"applied": False, "reason": "too_few_valid_vecs"}

    cand_unit = np.stack(valid_vecs, axis=0)
    rsa_logp = compute_sinkhorn_sem_rsa(q_unit, cand_unit, tau=tau, n_steps=n_steps)
    if rsa_logp.shape[0] != len(valid_pool_idxs) or not bool(np.all(np.isfinite(rsa_logp))):
        return out, {"applied": False, "reason": "nonfinite_rsa"}

    mu = float(np.mean(rsa_logp))
    sd = float(np.std(rsa_logp))
    if not math.isfinite(sd) or sd <= 1e-8:
        return out, {"applied": False, "reason": "degenerate_rsa"}
    z_rsa = np.clip((rsa_logp - mu) / sd, -3.5, 3.5)

    raw_sub = raw_arr[valid_pool_idxs]
    sigma_raw = max(float(np.std(raw_sub)), 0.10)
    head_floor = float(raw_arr[valid_pool_idxs[eff_head - 1]]) - 1e-5

    # Query cosine floor (default median): prevent isolated low-density noise turns from
    # receiving positive anti-hubness lift while still allowing downward demotion.
    q_cos = (cand_unit @ q_unit).astype(np.float64)
    cos_floor_q = get_sem_rsa_cos_floor_q()
    cos_floor = float(np.quantile(q_cos, cos_floor_q)) if cos_floor_q > 0.0 else -2.0
    cos_floored_count = 0

    for pos in range(eff_head, len(valid_pool_idxs)):
        p_idx = valid_pool_idxs[pos]
        z_eff = float(z_rsa[pos])
        if z_eff > 0.0 and float(q_cos[pos]) < cos_floor:
            z_eff = 0.0
            cos_floored_count += 1
        updated = float(raw_arr[p_idx]) + eff_weight * sigma_raw * z_eff
        if updated > head_floor:
            updated = head_floor
        if updated > 79.0:
            updated = 79.0
        elif updated < -79.0:
            updated = -79.0
        out[p_idx] = updated

    return out, {
        "applied": True,
        "n_dialogue_top_n": len(valid_pool_idxs),
        "fallback_all_visible": fallback_all_visible,
        "protect_head": eff_head,
        "weight": eff_weight,
        "top_n": eff_top_n,
        "cos_floor": round(cos_floor, 4),
        "cos_floored_count": cos_floored_count,
        "sigma_raw": round(sigma_raw, 6),
    }
