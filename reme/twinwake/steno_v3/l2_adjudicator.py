"""L2 Single Deterministic 0-LLM Adjudicator.

Design invariants:
- ZERO LLM calls (no LLMSelector, no 72-slot truncation window, no random flips).
- Position-unbiased scoring: completely eliminates legacy GBDT `rel_pos_in_chat` / `user_len_share` penalties.
- Supersedes priority invariant: a newer explicit correction never scores below the outdated item it supersedes.
- Correction-exempt AdaGReS dedup: fixes RouteB's E3 double-kill by exempting explicit correction/update pairs
  from mutual cosine similarity penalty.
- Structural RB-10.1 synergy: when Ch4 Broad cross-period coverage is active, suppresses Ch3 independent
  event stream to prevent redundant budget inflation.
"""
from __future__ import annotations

from .diagnostic_events import Stage, observed

from datetime import date
import math
import os
import re
from typing import Callable, Mapping, Sequence

try:
    import numpy as _np  # type: ignore
except Exception:  # pragma: no cover
    _np = None

from ..nextgen_v12._p0b1_tracks import is_downstream_v2_enabled
from .contracts import (
    AdjudicationPlan,
    AuthorizedView,
    ChannelKind,
    EvidenceItem,
)
from .l1_channels import bilingual_tokens, cosine_sim

_ENV_ISOLATE_UNRANKED_NOTES = "STENO_351_L2_ISOLATE_UNRANKED_NOTES"
_ENV_TAIL_MODE = "STENO_351_L2_TAIL_MODE"
_ENV_TAIL_MMR_LAMBDA = "STENO_351_TAIL_MMR_LAMBDA"
ENV_ADAGRES_CROSS_DAY_EXEMPT = "STENO_354_ADAGRES_CROSS_DAY_EXEMPT"
ENV_ADAGRES_CROSS_DAY_L2 = "STENO_354_ADAGRES_CROSS_DAY_L2"
ENV_ADAGRES_CROSS_DAY_SCALE = "STENO_354_ADAGRES_CROSS_DAY_SCALE"
ENV_ADAGRES_AGG_ONLY = "STENO_354_ADAGRES_AGG_ONLY"
DEFAULT_ADAGRES_CROSS_DAY_SCALE = 0.35
_HEAD_CLIFF_GAP = 50.0
_UPSTREAM_HANDOFF_HEAD_K = 18
_ISO_DAY_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
_AGG_INTENT_QUERY_RE = re.compile(
    r"(?:所有|全部|一共|总共|合计|总计|几次|多少次|多少|哪些|分别|汇总|总结|列出|清单|盘点|"
    r"每次|历次|各次|都有哪些|都做过|都买过|都去过|统计|"
    r"\b(?:how\s+many|all\s+the|every\s+time|list\s+all|total|sum\s+up|count|each\s+time|aggregate|summarize\s+all)\b)",
    re.IGNORECASE,
)


def _is_env_truthy(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _get_l2_tail_mode() -> str:
    mode = os.getenv(_ENV_TAIL_MODE, "").strip().lower()
    return mode if mode == "hc_mmr" else ""


def _parse_clamped_float_env(name: str, default: float, lo: float = 0.0, hi: float = 1.0) -> float:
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


def is_aggregate_query_intent(query: str | None) -> bool:
    return bool(query and _AGG_INTENT_QUERY_RE.search(query))


def adagres_cross_day_exempt_enabled(query: str | None = None) -> bool:
    raw_l2 = os.getenv(ENV_ADAGRES_CROSS_DAY_L2)
    if raw_l2 is not None and raw_l2.strip():
        on = raw_l2.strip().lower() in {"1", "true", "yes", "on"}
    else:
        on = _is_env_truthy(ENV_ADAGRES_CROSS_DAY_EXEMPT, "0")
    if not on:
        return False
    if _is_env_truthy(ENV_ADAGRES_AGG_ONLY, "0"):
        return is_aggregate_query_intent(query)
    return True


def get_adagres_cross_day_scale() -> float:
    return _parse_clamped_float_env(
        ENV_ADAGRES_CROSS_DAY_SCALE,
        DEFAULT_ADAGRES_CROSS_DAY_SCALE,
        0.0,
        1.0,
    )


def _extract_iso_day(ts: str | None) -> str | None:
    if not ts or not isinstance(ts, str):
        return None
    m = _ISO_DAY_PREFIX_RE.match(ts.strip())
    if not m:
        return None
    day_str = m.group(1)
    try:
        date.fromisoformat(day_str)
    except ValueError:
        return None
    return day_str


def _is_cross_session_cross_day(
    sess_a: str | None,
    day_a: str | None,
    sess_b: str | None,
    day_b: str | None,
) -> bool:
    return bool(
        sess_a
        and sess_b
        and sess_a != sess_b
        and day_a
        and day_b
        and day_a != day_b
    )


def _is_near_literal_copy(
    text_a: str,
    text_b: str,
    tok_a: set[str],
    tok_b: set[str],
    sim: float,
) -> bool:
    if sim >= 0.985:
        return True
    ca = "".join((text_a or "").casefold().split())
    cb = "".join((text_b or "").casefold().split())
    if ca and cb and ca == cb:
        return True
    if tok_a and tok_b:
        inter = len(tok_a & tok_b)
        union = len(tok_a | tok_b)
        if union > 0 and (inter / union) >= 0.80:
            return True
    return False


def _is_unsigned_note(item: EvidenceItem) -> bool:
    """Return True if item is an unsigned `_note_body` note (no user/assistant dialogue speaker)."""
    return (
        bool(item.metadata.get("_note_body"))
        and not (item.user_text and item.user_text.strip())
        and not (item.assistant_text and item.assistant_text.strip())
    )


def _is_exempt_note(item: EvidenceItem) -> bool:
    """Exempt due-clue and explicit correction-chain notes from unranked isolation / tail penalties."""
    return bool(item.date_clue_text) or bool(item.supersedes_ids)


def _detect_head_cliff(
    ordered: Sequence[EvidenceItem],
    scores: Mapping[str, float],
    *,
    search_limit: int,
    cliff_gap: float = _HEAD_CLIFF_GAP,
) -> int | None:
    """Detect upstream head-vs-tail score cliff (`s[k-1] - s[k] > cliff_gap`).

    Returns `k` (meaning `ordered[:k]` is the upstream head) or None if no cliff exists.
    Synthetic small-score tests and flat pools return None and gracefully bypass.
    """
    n = len(ordered)
    if n <= 1:
        return None
    upper = min(n, max(1, int(search_limit)) + 1)
    for k in range(1, upper):
        prev_s = float(scores.get(ordered[k - 1].item_id, ordered[k - 1].score))
        curr_s = float(scores.get(ordered[k].item_id, ordered[k].score))
        if (prev_s - curr_s) > cliff_gap:
            return k
    return None


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _tail_smooth_relevance(
    raw_scores: Sequence[float],
    anchor_mask: Sequence[bool] | None = None,
) -> list[float]:
    """Scale-invariant P10..P90 smooth exponential tail relevance (monotone, affine-invariant)."""
    n = len(raw_scores)
    if n == 0:
        return []
    if anchor_mask is not None:
        anchor_vals = [float(s) for s, keep in zip(raw_scores, anchor_mask) if keep]
        if len(anchor_vals) < 2:
            anchor_vals = [float(s) for s in raw_scores]
    else:
        anchor_vals = [float(s) for s in raw_scores]
    sv = sorted(anchor_vals)
    p10 = _percentile(sv, 0.10)
    p90 = _percentile(sv, 0.90)
    span = p90 - p10
    if span <= 1e-9:
        p10 = sv[0]
        p90 = sv[-1]
        span = p90 - p10
    if span <= 1e-9:
        denom = max(1.0, n / 3.0)
        return [math.exp(-i / denom) for i in range(n)]

    out: list[float] = []
    for s in raw_scores:
        t = (float(s) - p10) / span
        if t < 0.10:
            val = 0.10 * math.exp(max(-40.0, (t - 0.10) / 0.35))
        elif t <= 1.0:
            val = t
        else:
            val = 1.0 + 0.10 * (1.0 - math.exp(-min(40.0, t - 1.0)))
        out.append(val)
    return out


def _build_sim_engine(
    items: Sequence[EvidenceItem],
    *,
    cross_day_exempt: bool | None = None,
    cross_day_scale: float | None = None,
):
    """Precompute unit float32 embedding matrix + cached token sets for O(K*N) similarity updates."""
    n = len(items)
    has_emb = [_has_embedding(it.embedding) for it in items]
    eff_cross_day = adagres_cross_day_exempt_enabled() if cross_day_exempt is None else bool(cross_day_exempt)
    eff_cross_scale = (
        get_adagres_cross_day_scale()
        if cross_day_scale is None
        else max(0.0, min(1.0, float(cross_day_scale)))
    )
    sess_arr = [(it.session_id or "").strip() for it in items] if eff_cross_day else None
    day_arr = [_extract_iso_day(it.timestamp) for it in items] if eff_cross_day else None
    unit_vecs = None
    if _np is not None:
        dims = {len(it.embedding) for it, ok in zip(items, has_emb) if ok and it.embedding is not None}
        if len(dims) == 1:
            vec_dim = next(iter(dims))
            mat = _np.zeros((n, vec_dim), dtype=_np.float32)
            valid_vec = [False] * n
            for i, it in enumerate(items):
                if has_emb[i] and it.embedding is not None:
                    arr = _np.asarray(it.embedding, dtype=_np.float32)
                    nrm = float(_np.linalg.norm(arr))
                    if arr.ndim == 1 and math.isfinite(nrm) and nrm > 0.0:
                        mat[i] = arr / nrm
                        valid_vec[i] = True
            unit_vecs = (mat, valid_vec)

    tok_sets: list[set[str] | None] = [None] * n

    def _get_tok(idx: int) -> set[str]:
        ts = tok_sets[idx]
        if ts is None:
            it = items[idx]
            ts = set(bilingual_tokens(it.user_text or it.text))
            tok_sets[idx] = ts
        return ts

    def _pair_sim(i: int, j: int) -> float:
        if has_emb[i] and has_emb[j]:
            return cosine_sim(items[i].embedding, items[j].embedding)
        ta = _get_tok(i)
        tb = _get_tok(j)
        if not ta or not tb:
            return 0.0
        inter = len(ta & tb)
        union = len(ta | tb)
        return inter / union if union > 0 else 0.0

    def _maybe_scale_cross_day(ci: int, anchor_idx: int, sim: float) -> float:
        if not eff_cross_day or eff_cross_scale >= 1.0 or sim <= 0.0:
            return sim
        assert sess_arr is not None and day_arr is not None
        if _is_cross_session_cross_day(sess_arr[ci], day_arr[ci], sess_arr[anchor_idx], day_arr[anchor_idx]):
            if not _is_near_literal_copy(
                items[ci].user_text or items[ci].text,
                items[anchor_idx].user_text or items[anchor_idx].text,
                _get_tok(ci),
                _get_tok(anchor_idx),
                sim,
            ):
                return sim * eff_cross_scale
        return sim

    def update_max_sim(
        anchor_idx: int,
        target_idxs: Sequence[int],
        running_max_sim: list[float],
        correction_exempt: bool,
    ) -> None:
        anchor_item = items[anchor_idx]
        if unit_vecs is not None and unit_vecs[1][anchor_idx]:
            mat, valid_vec = unit_vecs
            dots = mat @ mat[anchor_idx]
            for ci in target_idxs:
                if correction_exempt and _is_correction_pair(items[ci], anchor_item):
                    continue
                if has_emb[ci]:
                    if valid_vec[ci]:
                        sim = float(dots[ci])
                        if sim < 0.0:
                            sim = 0.0
                        elif sim > 1.0:
                            sim = 1.0
                    else:
                        sim = 0.0
                else:
                    sim = _pair_sim(ci, anchor_idx)
                sim = _maybe_scale_cross_day(ci, anchor_idx, sim)
                if sim > running_max_sim[ci]:
                    running_max_sim[ci] = sim
        else:
            for ci in target_idxs:
                if correction_exempt and _is_correction_pair(items[ci], anchor_item):
                    continue
                sim = _pair_sim(ci, anchor_idx)
                sim = _maybe_scale_cross_day(ci, anchor_idx, sim)
                if sim > running_max_sim[ci]:
                    running_max_sim[ci] = sim

    return unit_vecs, update_max_sim


def _hc_mmr_select(
    ordered: Sequence[EvidenceItem],
    scores: Mapping[str, float],
    *,
    head_n: int,
    top_k: int,
    correction_exempt: bool,
    lam: float,
    query: str = "",
) -> tuple[list[EvidenceItem], dict[str, str]]:
    """Head-Conditioned Scale-Invariant Tail MMR.

    - Head `ordered[:head_n]` passes through in exact upstream order.
    - Tail uses affine-invariant P10..P90 smooth exponential relevance, conditioned on
      Head as repulsion anchors, with cross-register median similarity floor for unsigned notes.
    """
    n = len(ordered)
    head_items = list(ordered[:head_n])
    rem = min(max(0, top_k - head_n), max(0, n - head_n))
    if rem <= 0:
        dropped = {it.item_id: "below_primary_top_k" for it in ordered[head_n:]}
        return head_items, dropped

    tail_idxs = list(range(head_n, n))
    unsigned_flags = [_is_unsigned_note(ordered[i]) and not _is_exempt_note(ordered[i]) for i in range(n)]
    tail_raw = [float(scores.get(ordered[i].item_id, ordered[i].score)) for i in tail_idxs]
    tail_anchor_mask = [not unsigned_flags[i] for i in tail_idxs]
    tail_rel_list = _tail_smooth_relevance(tail_raw, anchor_mask=tail_anchor_mask)
    rel_by_idx = {idx: r for idx, r in zip(tail_idxs, tail_rel_list)}

    _, update_max_sim = _build_sim_engine(
        ordered,
        cross_day_exempt=adagres_cross_day_exempt_enabled(query),
    )
    running_max_sim = [0.0] * n
    for h_idx in range(head_n):
        update_max_sim(h_idx, tail_idxs, running_max_sim, correction_exempt)

    # Cross-register similarity median floor for deep-tail unsigned notes:
    # prevents style/register mismatch from granting artificial novelty to notes.
    dialogue_head_sims = sorted(running_max_sim[i] for i in tail_idxs if not unsigned_flags[i])
    note_sim_floor = _percentile(dialogue_head_sims, 0.50) if dialogue_head_sims else 0.0
    for i in tail_idxs:
        if unsigned_flags[i] and running_max_sim[i] < note_sim_floor:
            running_max_sim[i] = note_sim_floor

    active = list(tail_idxs)
    picked_tail: list[int] = []
    while len(picked_tail) < rem and active:
        best_pos = 0
        best_val = -1e18
        for pos, ci in enumerate(active):
            val = lam * rel_by_idx[ci] - (1.0 - lam) * running_max_sim[ci]
            if val > best_val:
                best_val = val
                best_pos = pos
        chosen = active.pop(best_pos)
        picked_tail.append(chosen)
        if len(picked_tail) < rem and active:
            update_max_sim(chosen, active, running_max_sim, correction_exempt)

    primary_list = head_items + [ordered[i] for i in picked_tail]
    dropped = {ordered[i].item_id: "below_primary_top_k" for i in active}
    return primary_list, dropped


def latest_authorized_dialogue_id(records: Sequence[object]) -> str | None:
    """Return the record_id of the latest L0-authorized non-daily-index turn strictly from view.records."""
    best_key: tuple[int, str, int] | None = None
    best_id: str | None = None
    for idx, rec in enumerate(records):
        if getattr(rec, "is_daily_index", False):
            continue
        turn = getattr(rec, "turn", None)
        t_val = int(turn) if turn is not None else -1
        ts = getattr(rec, "timestamp", None) or ""
        key = (t_val, ts, idx)
        if best_key is None or key > best_key:
            best_key = key
            best_id = getattr(rec, "record_id", None)
    return best_id


def _has_embedding(emb: object) -> bool:
    return emb is not None and len(emb) > 0  # type: ignore[arg-type]


def _lexical_jaccard(a: str, b: str) -> float:
    ta = set(bilingual_tokens(a))
    tb = set(bilingual_tokens(b))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union > 0 else 0.0


def _item_similarity(a: EvidenceItem, b: EvidenceItem) -> float:
    if _has_embedding(a.embedding) and _has_embedding(b.embedding):
        return cosine_sim(a.embedding, b.embedding)
    return _lexical_jaccard(a.user_text or a.text, b.user_text or b.text)


def _is_correction_pair(a: EvidenceItem, b: EvidenceItem) -> bool:
    """Return True if a and b form a verified update/correction pair that must NOT double-kill each other."""
    if b.span.root_id in a.supersedes_ids or a.span.root_id in b.supersedes_ids:
        return True
    if b.item_id in a.supersedes_ids or a.item_id in b.supersedes_ids:
        return True
    # Shared entity + explicit update metadata on either side + different turns/timestamps
    if a.entity_keys and b.entity_keys and (set(a.entity_keys) & set(b.entity_keys)):
        if (a.supersedes_ids or b.supersedes_ids) and (a.span.root_id != b.span.root_id):
            return True
    return False


def _enforce_supersedes_monotonicity(items: Sequence[EvidenceItem]) -> dict[str, float]:
    """Ensure every verified newer correction scores strictly above the outdated item it supersedes."""
    scores = {it.item_id: float(it.score) for it in items}
    by_root = {it.span.root_id: it.item_id for it in items}
    for it in items:
        if not it.supersedes_ids:
            continue
        max_old = -1e9
        for old_ref in it.supersedes_ids:
            old_id = by_root.get(old_ref, old_ref)
            if old_id in scores:
                max_old = max(max_old, scores[old_id])
        if max_old > -1e8 and scores[it.item_id] <= max_old:
            scores[it.item_id] = max_old + 1e-3
    return scores


def _adagres_select(
    candidates: Sequence[EvidenceItem],
    scores: dict[str, float],
    *,
    top_k: int,
    alpha: float,
    correction_exempt: bool,
    query: str = "",
) -> tuple[list[EvidenceItem], dict[str, str]]:
    """AdaGReS diversity selection with correction-chain exemption (fixes RouteB E3 double-kill)."""
    if not candidates or top_k <= 0:
        return [], {}

    ordered = sorted(
        candidates,
        key=lambda it: (-scores.get(it.item_id, it.score), it.turn if it.turn is not None else 0, it.item_id),
    )
    if len(ordered) <= 1 or alpha <= 0.0:
        kept = ordered[:top_k]
        dropped = {it.item_id: "below_primary_top_k" for it in ordered[top_k:]}
        return kept, dropped

    # Anchor top-30 min-max normalization matching production AdaGReS.
    # NOTE(fuse-guard / dedup2+dupRef30): Although top-30 min-max clamping and second-pass
    # single-query deduplication create a cliff on mixed-note corpora, they currently serve
    # as an empirical safety net that recovers orthogonal deep-tail or implicit secondary clues.
    # Do NOT split into an unconditioned head-unaware two-tier dedup or replace with global
    # zero-clamping until an explicit single-query multi-facet recall or head-conditioned
    # tail-diversity replacement is introduced and validated.
    anchor_n = min(30, len(ordered))
    s_top = scores[ordered[0].item_id]
    s_bot = scores[ordered[anchor_n - 1].item_id]
    span = max(1e-9, s_top - s_bot)
    norm = {it.item_id: max(0.0, min(1.0, (scores[it.item_id] - s_bot) / span)) for it in ordered}

    # Adaptive beta bounded by alpha
    top_norms = [norm[it.item_id] for it in ordered[:anchor_n]]
    mean_n = sum(top_norms) / len(top_norms)
    std_n = math.sqrt(sum((x - mean_n) ** 2 for x in top_norms) / len(top_norms))
    beta = min(alpha, max(0.0, alpha * (0.5 + std_n)))

    # Precompute unit-normalized float32 embeddings (if uniform dimension) and cached token sets
    # so incremental max_sim updates run in O(K*N) vectorized BLAS instead of O(K^2*N) per-pair numpy conversion.
    n_cand = len(ordered)
    base_scores = [norm[it.item_id] + 1e-4 * scores[it.item_id] for it in ordered]
    has_emb = [_has_embedding(it.embedding) for it in ordered]

    unit_vecs = None
    vec_dim = 0
    if _np is not None:
        dims = {len(it.embedding) for it, ok in zip(ordered, has_emb) if ok and it.embedding is not None}
        if len(dims) == 1:
            vec_dim = next(iter(dims))
            mat = _np.zeros((n_cand, vec_dim), dtype=_np.float32)
            valid_vec = [False] * n_cand
            for i, it in enumerate(ordered):
                if has_emb[i] and it.embedding is not None:
                    arr = _np.asarray(it.embedding, dtype=_np.float32)
                    nrm = float(_np.linalg.norm(arr))
                    if nrm > 0.0:
                        mat[i] = arr / nrm
                        valid_vec[i] = True
            unit_vecs = (mat, valid_vec)

    tok_sets: list[set[str] | None] = [None] * n_cand

    def _get_tok_set(idx: int) -> set[str]:
        ts = tok_sets[idx]
        if ts is None:
            it = ordered[idx]
            ts = set(bilingual_tokens(it.user_text or it.text))
            tok_sets[idx] = ts
        return ts

    def _pair_sim(i: int, j: int) -> float:
        if has_emb[i] and has_emb[j]:
            return cosine_sim(ordered[i].embedding, ordered[j].embedding)
        ta = _get_tok_set(i)
        tb = _get_tok_set(j)
        if not ta or not tb:
            return 0.0
        inter = len(ta & tb)
        union = len(ta | tb)
        return inter / union if union > 0 else 0.0

    selected_idxs: list[int] = [0]
    active_idxs: list[int] = list(range(1, n_cand))
    running_max_sim: list[float] = [0.0] * n_cand
    limit = min(top_k, n_cand)

    cross_day_on = adagres_cross_day_exempt_enabled(query)
    cross_day_scale = get_adagres_cross_day_scale() if cross_day_on else 1.0
    sess_arr = [(it.session_id or "").strip() for it in ordered] if cross_day_on else None
    day_arr = [_extract_iso_day(it.timestamp) for it in ordered] if cross_day_on else None

    def _maybe_scale_cross_day(ci: int, last_idx: int, sim: float) -> float:
        if not cross_day_on or cross_day_scale >= 1.0 or sim <= 0.0:
            return sim
        assert sess_arr is not None and day_arr is not None
        if _is_cross_session_cross_day(sess_arr[ci], day_arr[ci], sess_arr[last_idx], day_arr[last_idx]):
            if not _is_near_literal_copy(
                ordered[ci].user_text or ordered[ci].text,
                ordered[last_idx].user_text or ordered[last_idx].text,
                _get_tok_set(ci),
                _get_tok_set(last_idx),
                sim,
            ):
                return sim * cross_day_scale
        return sim

    def _update_max_sim(last_idx: int) -> None:
        last_item = ordered[last_idx]
        if unit_vecs is not None and unit_vecs[1][last_idx]:
            mat, valid_vec = unit_vecs
            # One BLAS matrix-vector dot product for all candidates
            dots = mat @ mat[last_idx]
            for ci in active_idxs:
                if correction_exempt and _is_correction_pair(ordered[ci], last_item):
                    continue
                if has_emb[ci]:
                    if valid_vec[ci]:
                        sim = float(dots[ci])
                        if sim < 0.0:
                            sim = 0.0
                        elif sim > 1.0:
                            sim = 1.0
                    else:
                        sim = 0.0
                else:
                    sim = _pair_sim(ci, last_idx)
                sim = _maybe_scale_cross_day(ci, last_idx, sim)
                if sim > running_max_sim[ci]:
                    running_max_sim[ci] = sim
        else:
            for ci in active_idxs:
                if correction_exempt and _is_correction_pair(ordered[ci], last_item):
                    continue
                sim = _pair_sim(ci, last_idx)
                sim = _maybe_scale_cross_day(ci, last_idx, sim)
                if sim > running_max_sim[ci]:
                    running_max_sim[ci] = sim

    while len(selected_idxs) < limit and active_idxs:
        _update_max_sim(selected_idxs[-1])
        best_pos = 0
        best_val = -1e18
        for pos, ci in enumerate(active_idxs):
            val = base_scores[ci] - beta * running_max_sim[ci]
            if val > best_val:
                best_val = val
                best_pos = pos
        selected_idxs.append(active_idxs.pop(best_pos))

    selected = [ordered[i] for i in selected_idxs]
    dropped = {ordered[i].item_id: "below_primary_top_k" for i in active_idxs}
    return selected, dropped


def _score_pool(profile, dialogue_items, external_rank_scores, isolate_unranked_notes, dropped):
    isolated_unranked_notes = 0
    if external_rank_scores:
        # External GBDT scores may be negative log-odds; keep unscored items strictly below scored pool.
        floor_score = min(external_rank_scores.values()) - 10.0
        base_scored = []
        for it in dialogue_items:
            if it.item_id in external_rank_scores:
                base_scored.append(
                    EvidenceItem(**{**it.__dict__, "score": float(external_rank_scores[it.item_id])})
                )
            elif isolate_unranked_notes and _is_unsigned_note(it) and not _is_exempt_note(it):
                dropped[it.item_id] = "unranked_note_isolated_from_l2"
                isolated_unranked_notes += 1
            else:
                base_scored.append(
                    EvidenceItem(**{**it.__dict__, "score": float(floor_score + it.score * 1e-3)})
                )
    else:
        base_scored = list(dialogue_items)

    if profile.enable_position_unbiased_rank:
        adj_scores = _enforce_supersedes_monotonicity(base_scored)
    else:
        adj_scores = {it.item_id: float(it.score) for it in base_scored}

    return base_scored, adj_scores, isolated_unranked_notes


def is_long_pool(profile, items, external):
    # Use the pre-injection pool, including the exact external floor and supersedes adjustment.
    base, scores, _ = _score_pool(profile, items, external, _is_env_truthy(_ENV_ISOLATE_UNRANKED_NOTES), {})
    sample = sorted(base, key=lambda it: -scores.get(it.item_id, it.score))[:12]
    return bool(sample) and sum(len(it.text) for it in sample) >= 600 * len(sample)


@observed(Stage.L2)
def adjudicate(
    view: AuthorizedView,
    *,
    dialogue_items: Sequence[EvidenceItem],
    verbatim_items: Sequence[EvidenceItem],
    event_items: Sequence[EvidenceItem],
    broad_items: Sequence[EvidenceItem],
    neighbor_items: Sequence[EvidenceItem],
    recent_items: Sequence[EvidenceItem],
    external_rank_scores: Mapping[str, float] | None = None,
    head_map: Mapping[str, tuple[str, ...]] | None = None,
    on_scored: Callable[[Sequence[EvidenceItem], Mapping[str, float]], None] | None = None,
    v4_idx: object | None = None,
    due_reserved_clues: Mapping[str, str] | None = None,
    invalidated_due_ids: frozenset[str] = frozenset(),
    status_map: Mapping[str, str] | None = None,
) -> AdjudicationPlan:
    """Single deterministic L2 adjudicator producing primary set, anchored deps, and supplements."""
    profile = view.profile
    dropped: dict[str, str] = {}

    # 1. Score & select Primary DialogueUnits (optional debiased GBDT + supersedes-monotonic + correction-exempt dedup)
    isolate_unranked_notes = _is_env_truthy(_ENV_ISOLATE_UNRANKED_NOTES, "0")
    tail_mode = _get_l2_tail_mode()
    tail_lambda = _parse_clamped_float_env(_ENV_TAIL_MMR_LAMBDA, 0.50)
    base_scored, adj_scores, isolated_unranked_notes = _score_pool(
        profile, dialogue_items, external_rank_scores, isolate_unranked_notes, dropped
    )

    from .v4_index import (
        annotate_v4_item_features,
        apply_v4_event_bridge_l2,
        build_v4_event_index,
        v4_event_bridge_enabled,
    )

    v4_bridge_on = v4_event_bridge_enabled()
    eff_v4_idx = v4_idx
    l2_top3: list[EvidenceItem] = []
    if v4_bridge_on:
        if eff_v4_idx is None:
            eff_v4_idx = build_v4_event_index(view, now_dt=view.now)
        l2_top3 = sorted(
            base_scored,
            key=lambda it: (-adj_scores.get(it.item_id, it.score), it.turn if it.turn is not None else 0, it.item_id),
        )[:3]
        base_scored = annotate_v4_item_features(base_scored, eff_v4_idx, top3_items=l2_top3)

    # Budget-aware dynamic K: short-utterance corpora (e.g. ~50 tok/row) expand primary K up to max_primary_cap
    # while long-turn corpora (e.g. BEAM ~800 tok/turn) stay cleanly at profile.max_primary (12).
    short = False
    short_avg_chars = 9999.0
    eff_top_k = profile.max_primary
    if profile.dynamic_primary_k and profile.max_primary >= 6 and base_scored:
        top_sample = sorted(base_scored, key=lambda it: -adj_scores.get(it.item_id, it.score))[:12]
        avg_chars = sum(len(it.text) for it in top_sample) / max(1, len(top_sample))
        short_avg_chars = avg_chars
        if avg_chars < 600:
            short = True
            est_k = int(10500.0 / max(120.0, avg_chars))
            eff_top_k = max(profile.max_primary, min(profile.max_primary_cap, est_k))
        elif _is_env_truthy("STENO_354_LONG_DYN_K", "0"):
            from .stage1_guards import is_assistant_heavy_doc_qa

            if not is_assistant_heavy_doc_qa(top_sample):
                eff_top_k = max(profile.max_primary, min(profile.max_primary_cap, profile.max_primary + 8))

    downstream_v2 = is_downstream_v2_enabled()

    # S2a Tier-Protected AdaGReS (multi-query only: prevents anchor_n=30 zero-clamping
    # from evicting dedup18 items ranked #31..#48 in favor of orthogonal tail noise).
    has_mq_head = downstream_v2 and any(it.metadata.get("_mq_head_tier") for it in base_scored)
    active_tail_mode: str | None = None
    active_cliff_k: int | None = None
    if has_mq_head:
        head_cands = [it for it in base_scored if it.metadata.get("_mq_head_tier")]
        tail_cands = [it for it in base_scored if not it.metadata.get("_mq_head_tier")]
        head_sel, head_drop = _adagres_select(
            head_cands,
            adj_scores,
            top_k=eff_top_k,
            alpha=profile.dedup_alpha,
            correction_exempt=profile.enable_correction_exempt_dedup,
            query=str(getattr(view, "query", "") or ""),
        )
        rem = eff_top_k - len(head_sel)
        if rem > 0 and tail_cands:
            tail_sel, tail_drop = _adagres_select(
                tail_cands,
                adj_scores,
                top_k=rem,
                alpha=profile.dedup_alpha,
                correction_exempt=profile.enable_correction_exempt_dedup,
                query=str(getattr(view, "query", "") or ""),
            )
        else:
            tail_sel = []
            tail_drop = {it.item_id: "below_primary_top_k" for it in tail_cands}
        primary_list = list(head_sel) + list(tail_sel)
        prim_dropped: dict[str, str] = {}
        prim_dropped.update(head_drop)
        prim_dropped.update(tail_drop)
    else:
        used_hc_tail = False
        if tail_mode == "hc_mmr" and profile.dedup_alpha > 0.0 and len(base_scored) > 1 and eff_top_k > 0:
            ordered_single = sorted(
                base_scored,
                key=lambda it: (-adj_scores.get(it.item_id, it.score), it.turn if it.turn is not None else 0, it.item_id),
            )
            cliff_k = _detect_head_cliff(
                ordered_single,
                adj_scores,
                search_limit=max(eff_top_k, profile.max_primary, _UPSTREAM_HANDOFF_HEAD_K) + 6,
            )
            if cliff_k is not None:
                head_n = min(eff_top_k, cliff_k)
                primary_list, prim_dropped = _hc_mmr_select(
                    ordered_single,
                    adj_scores,
                    head_n=head_n,
                    top_k=eff_top_k,
                    correction_exempt=profile.enable_correction_exempt_dedup,
                    lam=tail_lambda,
                    query=str(getattr(view, "query", "") or ""),
                )
                used_hc_tail = True
                active_tail_mode = tail_mode
                active_cliff_k = cliff_k

        if not used_hc_tail:
            # NOTE(fuse-guard / dedup2+dupRef30): Single-query second-pass AdaGReS with top-30
            # anchor normalization is intentionally preserved as a deep-tail clue safety net.
            # Do NOT split into a head-unaware two-tier dedup or remove the top-30 normalization
            # anchor until an explicit multi-facet recall or head-conditioned tail-diversity
            # replacement is validated.
            primary_list, prim_dropped = _adagres_select(
                base_scored,
                adj_scores,
                top_k=eff_top_k,
                alpha=profile.dedup_alpha,
                correction_exempt=profile.enable_correction_exempt_dedup,
                query=str(getattr(view, "query", "") or ""),
            )

    # Observe the complete HC-MMR order before separating the saturated suffix.
    saturated = ()
    if (short and active_cliff_k and os.getenv("STENO_351_DYNAMIC_STOP") == "conservative"
            and not broad_items and not any(it.metadata.get("temporal_mode") for it in event_items)):
        from .dynamic_stop import stop_index

        required = {key for root, heads in (head_map or {}).items() for key in (root, *heads)}
        for dep in verbatim_items:
            if dep.date_clue_text or dep.supersedes_ids or dep.anchor_ids:
                required.update((dep.span.root_id, *dep.supersedes_ids, *dep.anchor_ids))
        end = stop_index(view, primary_list, adj_scores, active_cliff_k, required)
        saturated = tuple(primary_list[end:])
        primary_list = primary_list[:end]
        dropped.update({it.item_id: "saturated_skip" for it in saturated})

    # Coverage-gated score-cliff anti-padding: on compact short-turn logs (avg_chars < 220,
    # n_records <= 1000) with a sharp Top-K score cliff, stop stuffing negative-score filler turns
    # past the cliff while protecting 100% of core primaries, due/correction anchors, and mega-archives.
    if (
        _is_env_truthy("STENO_TC_ANTI_PAD", "0")
        and short
        and active_cliff_k
        and short_avg_chars < 220.0
        and len(view.records) <= 1000
        and len(primary_list) > profile.max_primary
    ):
        req_keys = {key for root, heads in (head_map or {}).items() for key in (root, *heads)}
        for dep in verbatim_items:
            if dep.date_clue_text or dep.supersedes_ids or dep.anchor_ids:
                req_keys.update((dep.span.root_id, *dep.supersedes_ids, *dep.anchor_ids))
        agg_q = is_aggregate_query_intent(view.query) or bool(broad_items)
        core_n = max(profile.max_primary, active_cliff_k)
        tail_cap = 30 if agg_q else 24
        kept_head = list(primary_list[:core_n])
        kept_tail = []
        for it in primary_list[core_n:]:
            if (
                it.date_clue_text or it.supersedes_ids or it.anchor_ids
                or it.item_id in req_keys or it.span.root_id in req_keys
            ):
                kept_tail.append(it)
            elif len(kept_head) + len(kept_tail) < tail_cap and (float(adj_scores.get(it.item_id, it.score)) > -0.25 or agg_q):
                kept_tail.append(it)
            else:
                dropped[it.item_id] = "anti_pad_neg_tail"
        primary_list = kept_head + kept_tail

    # S1_v2: Record latest L0-authorized turn for fail-safe post-balanced_refill floor
    # strictly WITHOUT perturbing L2 primary ranking order.
    s1_v2_item: EvidenceItem | None = None
    if downstream_v2 and eff_top_k > profile.max_primary and view.records:
        last_id_v2 = latest_authorized_dialogue_id(view.records)
        if last_id_v2 is not None and (external_rank_scores is None or last_id_v2 in external_rank_scores):
            s1_v2_item = next((it for it in base_scored if it.item_id == last_id_v2), None)

    v4_bridged_ids: list[str] = []
    if v4_bridge_on:
        primary_list, v4_bridged_ids, v4_displaced_ids = apply_v4_event_bridge_l2(
            view,
            primary_list,
            base_scored,
            adj_scores,
            eff_top_k=eff_top_k,
            v4_idx=eff_v4_idx,
            top3_items=l2_top3,
        )
        for bid in v4_bridged_ids:
            prim_dropped.pop(bid, None)
        for did in v4_displaced_ids:
            prim_dropped[did] = "displaced_by_v4_event_bridge"
        if v4_bridged_ids:
            seen_base_ids = {it.item_id for it in base_scored}
            for pit in primary_list:
                if pit.item_id not in seen_base_ids:
                    base_scored.append(pit)
                    seen_base_ids.add(pit.item_id)
                    adj_scores.setdefault(pit.item_id, float(pit.score))

    dropped.update(prim_dropped)
    if on_scored is not None:
        # Expose exactly the second AdaGReS inputs without rerunning selection.
        on_scored(tuple(base_scored), dict(adj_scores))

    primary_roots = {it.span.root_id for it in primary_list}
    primary_ids = {it.item_id for it in primary_list}

    # 2. Separate Five4 Verbatim into anchored dependencies (including Head Resolution targets) vs P2 supplements
    required_heads: set[str] = set()
    if head_map:
        for pr in primary_roots:
            required_heads.update(head_map.get(pr, ()))

    anchored_deps: list[EvidenceItem] = []
    independent_verbatim: list[EvidenceItem] = []
    for vit in verbatim_items:
        is_anchored = (
            vit.span.root_id in primary_roots
            or vit.span.root_id in required_heads
            or any(a in primary_roots or a in primary_ids for a in vit.anchor_ids)
            or any(s in primary_roots or s in primary_ids for s in vit.supersedes_ids)
        )
        if is_anchored:
            anchored_deps.append(vit)
        elif vit.metadata.get("primary_only"):
            dropped[vit.item_id] = "unanchored_note_date" if vit.date_clue_text else "unanchored_note_only"
        else:
            independent_verbatim.append(vit)

    # 3. Structural RB-10.1 synergy: Broad coverage active -> suppress ordinary non-temporal Event stream,
    #    but NEVER suppress MemAnchor chronological timeline items (`temporal_mode=True`).
    broad_active = len(broad_items) > 0
    event_suppressed = False
    active_events: list[EvidenceItem] = []
    if broad_active:
        for ev in event_items:
            if ev.metadata.get("temporal_mode"):
                active_events.append(ev)
            else:
                event_suppressed = True
                dropped[ev.item_id] = "suppressed_by_broad_coverage"
    else:
        # Exclude ordinary events whose root_id is already in primary_items; keep MemAnchor chronological timeline items
        for ev in event_items:
            if ev.span.root_id in primary_roots and not ev.metadata.get("temporal_mode"):
                dropped[ev.item_id] = "already_in_primary"
            else:
                active_events.append(ev)

    supplements: list[EvidenceItem] = []
    supplements.extend(independent_verbatim)
    supplements.extend(broad_items)
    supplements.extend(active_events)

    # 4. P3 refill candidates (only valid non-primary neighbor/recent; NEVER resurrect rejected primary).
    # For physical neighbors, only drop those already in the core primary head (`[:max_primary]`):
    # neighbors sitting in the dynamic-K expanded tail (`[max_primary:]`) stay eligible for L3
    # Phase 3A priority packing ahead of lower-ranked tail items (L3 deduplicates via `packed_roots`).
    core_primary_roots = {it.span.root_id for it in primary_list[: max(1, int(profile.max_primary))]}
    refills: list[EvidenceItem] = []
    for item in neighbor_items:
        if item.span.root_id in core_primary_roots:
            dropped[item.item_id] = "already_in_primary"
            continue
        refills.append(item)
    for item in recent_items:
        if item.span.root_id in primary_roots:
            dropped[item.item_id] = "already_in_primary"
            continue
        refills.append(item)

    ranking_notes: dict[str, object] = {
        "mode": "0_llm_deterministic",
        "position_unbiased": profile.enable_position_unbiased_rank,
        "correction_exempt_dedup": profile.enable_correction_exempt_dedup,
        "primary_count": len(primary_list),
        "anchored_dep_count": len(anchored_deps),
        "supplement_count": len(supplements),
    }
    head_guard = os.getenv("STENO_353_M02_HEAD_LAST1_GUARD") == "1"
    if short and os.getenv("STENO_353_LAST1_UNSIGNED_FIX") == "1":
        from .recent_policy import latest_speaker
        ranking_notes["_speaker_last"] = latest_speaker(view, base_scored)
    if short and (os.getenv("STENO_353_RECENT_POLICY") in ("candidates", "display")
                  or "_speaker_last" in ranking_notes or head_guard or os.getenv("STENO_351_NEIGHBOR_GUARD") == "1"
                  or os.getenv("STENO_351_ASSISTANT_GUARD") in ("residual", "reserved")):
        ranking_notes["_guard_short"] = True
        if head_guard:
            # An unsigned note can tie a physical turn and win the legacy index tie-break.
            latest = latest_authorized_dialogue_id(
                tuple(r for r in view.records if r.user_text or r.assistant_text)
            )
            ranking_notes["_guard_latest"] = next(
                (it for it in base_scored if it.item_id == latest
                 and (external_rank_scores is None or latest in external_rank_scores)), None
            )
    from .stage1_guards import is_assistant_heavy_doc_qa, long_last1_guard_enabled, resolve_long_last1_speaker

    if not short and long_last1_guard_enabled() and view.records and not is_assistant_heavy_doc_qa(primary_list):
        long_last1 = resolve_long_last1_speaker(view, base_scored)
        if long_last1 is not None:
            ranking_notes["_long_last1"] = long_last1
    if downstream_v2:
        ranking_notes["_s1_v2_last_item"] = s1_v2_item
    if isolate_unranked_notes:
        ranking_notes["isolated_unranked_notes"] = isolated_unranked_notes
    if saturated:
        ranking_notes["saturated_skip"] = saturated
    if active_tail_mode is not None:
        ranking_notes["tail_mode"] = active_tail_mode
        ranking_notes["head_cliff_k"] = active_cliff_k
    if v4_bridged_ids:
        ranking_notes["v4_event_bridged_ids"] = tuple(v4_bridged_ids)
    if due_reserved_clues:
        from .clockwork_gate import ClockGate
        from .five4_engine import is_distress_or_venting
        from .l1_channels import _format_dialogue_text, _make_span

        due_gate = ClockGate.create(view.query, view.now, view.records)
        if is_distress_or_venting(view.query or "") or (due_gate is not None and due_gate.muted):
            for rid in due_reserved_clues:
                dropped[f"due_res:{rid}"] = "due_reserved_muted"
        else:
            retracted_due = set(invalidated_due_ids)
            if eff_v4_idx is not None and getattr(eff_v4_idx, "retracted_ids", None):
                retracted_due.update(eff_v4_idx.retracted_ids)
            # Supersedes / retraction closure: any record explicitly superseded by a newer visible record
            # or carrying a cancelled/superseded/done/revoked status is strictly rejected from T4B bypass.
            superseded_roots: set[str] = set()
            for r in view.records:
                superseded_roots.update(r.supersedes_ids)
                f54_op = str(r.extra.get("five4_op") or "").strip().lower()
                f54_tgt = str(r.extra.get("five4_target") or "").strip()
                if f54_tgt and f54_op in ("cancel", "retract", "drop", "replace", "edit", "update"):
                    superseded_roots.add(f54_tgt)
            if head_map:
                for old_root, heads in head_map.items():
                    if heads and old_root not in heads:
                        superseded_roots.add(old_root)
            for it in base_scored:
                superseded_roots.update(it.supersedes_ids)

            inactive_statuses = frozenset(
                {"cancelled", "canceled", "superseded", "retracted", "dropped", "done", "completed", "revoked", "withdrawn"}
            )
            rec_by_id = {r.record_id: r for r in view.records}
            reserved_items: list[EvidenceItem] = []
            for rid, clue_txt in list(due_reserved_clues.items())[:3]:
                st_v = str((status_map or {}).get(rid, "") or "").strip().lower()
                if rid in retracted_due or rid in superseded_roots or st_v in inactive_statuses:
                    dropped[f"due_res:{rid}"] = "due_reserved_retracted_or_superseded"
                    continue
                rec = rec_by_id.get(rid)
                if rec is None:
                    continue
                rec_st = str(rec.extra.get("status") or "").strip().lower()
                if rec_st in inactive_statuses:
                    dropped[f"due_res:{rid}"] = "due_reserved_retracted_or_superseded"
                    continue
                eff_clue = clue_txt or str(rec.extra.get("date_clue_text") or "")
                reserved_items.append(
                    EvidenceItem(
                        item_id=f"due_res:{rec.record_id}",
                        channel=ChannelKind.VERBATIM,
                        span=_make_span(rec),
                        text=_format_dialogue_text(rec, pair_enabled=profile.enable_dialogue_pairing),
                        user_text=rec.user_text,
                        assistant_text=rec.assistant_text,
                        session_id=rec.session_id,
                        turn=rec.turn,
                        timestamp=rec.timestamp,
                        known_at=rec.known_at,
                        score=float(adj_scores.get(rec.record_id, 0.0)),
                        entity_keys=rec.entity_keys,
                        supersedes_ids=rec.supersedes_ids,
                        date_clue_text=eff_clue,
                        date_clue_sources=(f"due_res:{rec.record_id}",) if eff_clue else (),
                        embedding=rec.embedding,
                        allow_assistant_compress=False,
                        is_daily_index=rec.is_daily_index,
                        metadata={"_due_reserved": True, "_note_body": bool(rec.extra.get("_note_body", False))},
                    )
                )
            if reserved_items:
                # Apply supersedes monotonicity ordering among reserved items too
                res_scores = _enforce_supersedes_monotonicity(reserved_items)
                reserved_items.sort(key=lambda it: (-res_scores.get(it.item_id, it.score), it.item_id))
                ranking_notes["_due_reserved_items"] = tuple(reserved_items)

    return AdjudicationPlan(
        primary_items=tuple(primary_list),
        anchored_dependencies=tuple(anchored_deps),
        supplement_candidates=tuple(supplements),
        refill_candidates=tuple(refills),
        broad_active=broad_active,
        event_suppressed_by_broad=event_suppressed,
        dropped_reasons=dropped,
        ranking_notes=ranking_notes,
    )
