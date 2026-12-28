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

import math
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
                if sim > running_max_sim[ci]:
                    running_max_sim[ci] = sim
        else:
            for ci in active_idxs:
                if correction_exempt and _is_correction_pair(ordered[ci], last_item):
                    continue
                sim = _pair_sim(ci, last_idx)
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
) -> AdjudicationPlan:
    """Single deterministic L2 adjudicator producing primary set, anchored deps, and supplements."""
    profile = view.profile
    dropped: dict[str, str] = {}

    # 1. Score & select Primary DialogueUnits (optional debiased GBDT + supersedes-monotonic + correction-exempt dedup)
    if external_rank_scores:
        # External GBDT scores may be negative log-odds; keep unscored items strictly below scored pool.
        floor_score = min(external_rank_scores.values()) - 10.0
        base_scored = [
            EvidenceItem(
                **{
                    **it.__dict__,
                    "score": float(external_rank_scores[it.item_id])
                    if it.item_id in external_rank_scores
                    else float(floor_score + it.score * 1e-3),
                }
            )
            for it in dialogue_items
        ]
    else:
        base_scored = list(dialogue_items)

    if profile.enable_position_unbiased_rank:
        adj_scores = _enforce_supersedes_monotonicity(base_scored)
    else:
        adj_scores = {it.item_id: float(it.score) for it in base_scored}

    # Budget-aware dynamic K: short-utterance corpora (e.g. ~50 tok/row) expand primary K up to max_primary_cap
    # while long-turn corpora (e.g. BEAM ~800 tok/turn) stay cleanly at profile.max_primary (12).
    eff_top_k = profile.max_primary
    if profile.dynamic_primary_k and profile.max_primary >= 6 and base_scored:
        top_sample = sorted(base_scored, key=lambda it: -adj_scores.get(it.item_id, it.score))[:12]
        avg_chars = sum(len(it.text) for it in top_sample) / max(1, len(top_sample))
        if avg_chars < 600:
            est_k = int(10500.0 / max(120.0, avg_chars))
            eff_top_k = max(profile.max_primary, min(profile.max_primary_cap, est_k))

    downstream_v2 = is_downstream_v2_enabled()

    # S2a Tier-Protected AdaGReS (multi-query only: prevents anchor_n=30 zero-clamping
    # from evicting dedup18 items ranked #31..#48 in favor of orthogonal tail noise).
    has_mq_head = downstream_v2 and any(it.metadata.get("_mq_head_tier") for it in base_scored)
    if has_mq_head:
        head_cands = [it for it in base_scored if it.metadata.get("_mq_head_tier")]
        tail_cands = [it for it in base_scored if not it.metadata.get("_mq_head_tier")]
        head_sel, head_drop = _adagres_select(
            head_cands,
            adj_scores,
            top_k=eff_top_k,
            alpha=profile.dedup_alpha,
            correction_exempt=profile.enable_correction_exempt_dedup,
        )
        rem = eff_top_k - len(head_sel)
        if rem > 0 and tail_cands:
            tail_sel, tail_drop = _adagres_select(
                tail_cands,
                adj_scores,
                top_k=rem,
                alpha=profile.dedup_alpha,
                correction_exempt=profile.enable_correction_exempt_dedup,
            )
        else:
            tail_sel = []
            tail_drop = {it.item_id: "below_primary_top_k" for it in tail_cands}
        primary_list = list(head_sel) + list(tail_sel)
        prim_dropped: dict[str, str] = {}
        prim_dropped.update(head_drop)
        prim_dropped.update(tail_drop)
    else:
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
        )

    # S1_v2: Record latest L0-authorized turn for fail-safe post-balanced_refill floor
    # strictly WITHOUT perturbing L2 primary ranking order.
    s1_v2_item: EvidenceItem | None = None
    if downstream_v2 and eff_top_k > profile.max_primary and view.records:
        last_id_v2 = latest_authorized_dialogue_id(view.records)
        if last_id_v2 is not None and (external_rank_scores is None or last_id_v2 in external_rank_scores):
            s1_v2_item = next((it for it in base_scored if it.item_id == last_id_v2), None)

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
    if downstream_v2:
        ranking_notes["_s1_v2_last_item"] = s1_v2_item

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
