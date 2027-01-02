"""Steno v3 End-to-End Pipeline Orchestrator (L0 -> L1 -> L2 -> L3 -> L4).

Zero monkey-patching, zero global mutable state, zero LLMSelector calls.
"""
from __future__ import annotations

from .p1_context import bind_links, with_p1_context
from .diagnostic_events import trace_scores

from dataclasses import replace
from datetime import datetime
import math
import os
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence
from uuid import uuid4

from ..nextgen_v12._p0b1_tracks import is_downstream_v2_enabled
from .contracts import (
    AuthorizedView,
    BudgetLedger,
    EvidenceItem,
    LiveAuthChecker,
    PackingPlan,
    PipelineProfile,
    PruningDecision,
    RenderReceipt,
    RsaSlotConfig,
    StageTrace,
)
from .due_runtime import DueRequest
from .five4_engine import build_links_and_status
from .l0_auth import build_authorized_view
from .l1_channels import (
    _bm25f_scores,
    build_dialogue_channel,
    build_verbatim_channel,
    cosine_sim,
    should_trigger_broad_channel,
)
from .l2_adjudicator import adjudicate
from .l3_arbiter import CompressionObservation, Pruner, arbitrate_and_pack
from .l4_renderer import commit_and_render
from .temporal_broad import build_enhanced_broad_channel, build_enhanced_event_channel


def _merge_tuples(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
    if not b:
        return a
    if not a:
        return b
    out = list(a)
    seen = set(a)
    for x in b:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return tuple(out)


def _merge_evidence_item(existing: EvidenceItem, incoming: EvidenceItem) -> EvidenceItem:
    winner, other = (incoming, existing) if incoming.score > existing.score else (existing, incoming)
    merged_meta = dict(other.metadata)
    merged_meta.update(winner.metadata)
    if existing.metadata.get("temporal_mode") or incoming.metadata.get("temporal_mode"):
        merged_meta["temporal_mode"] = True
    return replace(
        winner,
        score=max(existing.score, incoming.score),
        entity_keys=_merge_tuples(winner.entity_keys, other.entity_keys),
        supersedes_ids=_merge_tuples(winner.supersedes_ids, other.supersedes_ids),
        anchor_ids=_merge_tuples(winner.anchor_ids, other.anchor_ids),
        date_clue_text=winner.date_clue_text or other.date_clue_text,
        date_clue_sources=_merge_tuples(winner.date_clue_sources, other.date_clue_sources),
        metadata=merged_meta,
    )


def _merge_channel_items(
    item_lists: Sequence[Sequence[EvidenceItem]],
    *,
    sort_by_score: bool = True,
) -> list[EvidenceItem]:
    merged: dict[str, EvidenceItem] = {}
    for items in item_lists:
        for it in items:
            key = it.item_id
            if key in merged:
                merged[key] = _merge_evidence_item(merged[key], it)
            else:
                merged[key] = it
    out = list(merged.values())
    if sort_by_score:
        out.sort(key=lambda it: (-it.score, it.turn if it.turn is not None else 0, it.item_id))
    return out


def _fuse_dialogue_channels(
    per_query_dialogue: Sequence[tuple[Sequence[EvidenceItem], Mapping[str, float] | None]],
    *,
    max_primary: int,
    primary_weight: float = 1.0,
    primary_top_k_floor: int = 0,
    downstream_v2: bool | None = None,
) -> tuple[list[EvidenceItem], dict[str, float] | None]:
    """Merge multi-query L1 dialogue pools with scale-invariant RRF + optional primary anchoring.

    Supports all 7-Arm factorial modes:
    - Equal RRF (Standard / Arm 00 / Arm 01): primary_weight=1.0, primary_top_k_floor=0
    - Asymmetric Primary Anchoring (Arm 10 / Arm 11): primary_weight=2.0, primary_top_k_floor=6
    - Weighted RRF without seat locking (Arm 20): primary_weight=1.5, primary_top_k_floor=0

    When `downstream_v2` is active (S2a):
    1. Only externally scored items participate in RRF voting when `eff_ext` is present
       (prevents unranked L1 filler items from accumulating multi-query RRF mass).
    2. Per-query reranker `dedup18` head items (`rank < max_primary`) receive `HEAD_TIER_BONUS`
       and `_mq_head_tier=True` metadata for two-tier AdaGReS protection in L2.
    """
    use_s2a = is_downstream_v2_enabled() if downstream_v2 is None else bool(downstream_v2)
    head_tier_bonus = 0.10

    eff_primary_weight = (
        float(primary_weight)
        if isinstance(primary_weight, (int, float))
        and not isinstance(primary_weight, bool)
        and math.isfinite(float(primary_weight))
        and float(primary_weight) > 0.0
        else 1.0
    )
    eff_primary_floor = max(0, int(primary_top_k_floor)) if not isinstance(primary_top_k_floor, bool) else 0

    merged_by_key: dict[str, EvidenceItem] = {}
    rank_entries: dict[str, list[tuple[int, int, float]]] = {}  # (q_idx, rank, norm_s)
    head_tier_keys: set[str] = set()
    has_any_ext = False
    active_queries_with_signal = 0

    for q_idx, (d_items, eff_ext) in enumerate(per_query_dialogue):
        if eff_ext:
            has_any_ext = True
        local_best: dict[str, tuple[float, EvidenceItem]] = {}
        floor_ext = (min(eff_ext.values()) - 10.0) if eff_ext else 0.0
        for it in d_items:
            key = it.span.root_id or it.item_id
            if key in merged_by_key:
                merged_by_key[key] = _merge_evidence_item(merged_by_key[key], it)
            else:
                merged_by_key[key] = it

            if use_s2a:
                if eff_ext:
                    if it.item_id not in eff_ext:
                        continue
                    raw_s = float(eff_ext[it.item_id])
                else:
                    if it.score <= 0.0:
                        continue
                    raw_s = float(it.score)
            else:
                has_signal = (bool(eff_ext) and it.item_id in eff_ext) or it.score > 0.0
                if not has_signal:
                    continue
                if eff_ext:
                    raw_s = float(eff_ext[it.item_id]) if it.item_id in eff_ext else float(floor_ext + it.score * 1e-3)
                else:
                    raw_s = float(it.score)
            prev = local_best.get(key)
            if prev is None or raw_s > prev[0]:
                local_best[key] = (raw_s, it)

        if not local_best:
            continue
        active_queries_with_signal += 1
        ordered = sorted(
            local_best.items(),
            key=lambda kv: (-kv[1][0], kv[1][1].turn if kv[1][1].turn is not None else 0, kv[1][1].item_id),
        )
        s_max = ordered[0][1][0]
        s_min = ordered[-1][1][0]
        span = s_max - s_min
        for rank, (key, (raw_s, _)) in enumerate(ordered):
            norm_s = ((raw_s - s_min) / span) if span > 1e-12 else 1.0
            rank_entries.setdefault(key, []).append((q_idx, rank, norm_s))
            if use_s2a and rank < max_primary:
                head_tier_keys.add(key)

    quota_per_query = max(1, min(3, max_primary // max(1, active_queries_with_signal)))
    fused_items: list[EvidenceItem] = []
    for key, it in merged_by_key.items():
        entries = rank_entries.get(key)
        in_head = use_s2a and (key in head_tier_keys)
        if entries:
            rrf = sum(
                (eff_primary_weight if qi == 0 else 1.0) / (60.0 + r + 1.0)
                for qi, r, _ in entries
            )
            max_norm = max(ns for _, _, ns in entries)
            q0_ranks = [r for qi, r, _ in entries if qi == 0]
            if eff_primary_floor > 0 and q0_ranks and min(q0_ranks) < eff_primary_floor:
                # Protected Top-K primary anchor seats: strictly above any non-anchored item
                anchor_bonus = 0.20 + 0.05 / (1.0 + min(q0_ranks))
                fused_score = anchor_bonus + rrf + 0.002 * max_norm
            else:
                best_rank = min(r for _, r, _ in entries)
                quota_bonus = (0.05 / (1.0 + best_rank)) if best_rank < quota_per_query else 0.0
                fused_score = quota_bonus + rrf + 0.002 * max_norm
            if in_head:
                fused_score += head_tier_bonus
        else:
            fused_score = 0.0
        if in_head:
            new_meta = dict(it.metadata)
            new_meta["_mq_head_tier"] = True
            fused_items.append(replace(it, score=fused_score, metadata=new_meta))
        else:
            fused_items.append(replace(it, score=fused_score))

    fused_items.sort(key=lambda it: (-it.score, it.turn if it.turn is not None else 0, it.item_id))
    if has_any_ext:
        merged_ext = {it.item_id: it.score for it in fused_items if it.score > 0.0}
        return fused_items, (merged_ext or None)
    return fused_items, None


def _empty_render_receipt(
    *,
    request_id: str,
    profile: PipelineProfile,
    l0_admitted: int = 0,
    l0_rejected: Mapping[str, str] | None = None,
    elapsed_ms: float = 0.0,
) -> RenderReceipt:
    ledger = BudgetLedger(
        total_budget=profile.total_budget,
        p0_tokens=0,
        p1_tokens=0,
        p2_floor_requested=0,
        p2_tokens_used=0,
        p2_floor_returned=0,
        p3_refill_tokens=0,
        final_tokens=0,
        dry_run_calls=0,
        reclaimed_items=0,
        eviction_refill_recovered=0,
        compressed_items=0,
        saved_by_compression=0,
        dedup_skipped=0,
    )
    plan = PackingPlan(
        p1_primary=(),
        p1_anchored=(),
        p2_verbatim=(),
        p2_date_clues=(),
        p2_events=(),
        p2_broad=(),
        p3_neighbors=(),
        p3_recent=(),
        text_overrides={},
        dropped_reasons={},
        ledger=ledger,
    )
    trace = StageTrace(
        request_id=request_id,
        profile_name=profile.name,
        l0_admitted=l0_admitted,
        l0_rejected=dict(l0_rejected or {}),
        l1_channel_counts={},
        l2_primary_ids=(),
        l2_dropped={},
        l3_dropped={},
        delivered_spans=(),
        commit_ok=True,
        commit_reject_reason=None,
        elapsed_ms=elapsed_ms,
    )
    return RenderReceipt(
        text="",
        final_tokens=0,
        plan=plan,
        trace=trace,
        commit_ok=True,
        commit_reject_reason=None,
    )


class StenoV3Pipeline:
    """Steno v3 memory reader with request-local post-commit refill.

    STENO_BALANCED_REFILL defaults to 1. Set it to 0 to bypass the injected
    pruner, observations, side vectors and refill on the next read.
    External scores are assumed to come from R4 unless the caller supplies
    r4_ids (pass an empty iterable for non-R4 fallback). Optional refill_vectors
    are keyed by record ID and used only for graph edges, never native L2.
    """

    def __init__(
        self,
        profile: PipelineProfile | None = None,
        *,
        due_request: DueRequest | None = None,
        pruner: Pruner | None = None,
    ) -> None:
        self.pruner = pruner
        self.due_request = due_request
        self.profile = profile or PipelineProfile()

    def _finish(
        self,
        view: AuthorizedView,
        t0: float,
        *,
        dialogue_items: Sequence[EvidenceItem],
        verbatim_items: Sequence[EvidenceItem],
        event_items: Sequence[EvidenceItem],
        broad_items: Sequence[EvidenceItem],
        neighbor_items: Sequence[EvidenceItem],
        recent_items: Sequence[EvidenceItem],
        external_rank_scores: Mapping[str, float] | None,
        head_map: Mapping[str, tuple[str, ...]],
        r4_ids: Iterable[str],
        refill_vectors: Mapping[str, Sequence[float]] | None,
        vec_scores_map: Mapping[str, float] | None = None,
        request_bm25: tuple[AuthorizedView, Sequence[float]] | None = None,
        v4_idx: Any = None,
        due_reserved_clues: Mapping[str, str] | None = None,
        invalidated_due_ids: frozenset[str] = frozenset(),
        status_map: Mapping[str, str] | None = None,
        pruning_decision: PruningDecision | None = None,
        rsa_slot_config: RsaSlotConfig | None = None,
        expected_candidate_version: str | None = None,
    ) -> RenderReceipt:
        """Share one native arbitration and commit for both single and fused queries."""
        # --- Unified Hard Pruning & Budget Choke-Point (4-Party Frozen Contract v1) ---
        if (
            pruning_decision is not None
            and expected_candidate_version
            and pruning_decision.candidate_version
            and pruning_decision.candidate_version != expected_candidate_version
        ):
            raise ValueError(
                f"[PruningContractViolation] candidate_version mismatch: "
                f"expected={expected_candidate_version!r} got={pruning_decision.candidate_version!r}"
            )
        prune_hard = (
            pruning_decision is not None
            and pruning_decision.error_state is None
            and pruning_decision.authority == "hard"
            and pruning_decision.mode in ("keep", "empty")
        )
        pruning_trace: dict[str, Any] = {}
        rsa_slot_trace: dict[str, Any] = {}
        if pruning_decision is not None:
            pruning_trace = {
                "mode": pruning_decision.mode,
                "authority": pruning_decision.authority,
                "model_version": pruning_decision.model_version,
                "candidate_version": pruning_decision.candidate_version,
                "allow_due": bool(pruning_decision.allow_due),
                "allow_recent_fallback": bool(pruning_decision.allow_recent_fallback),
                "max_tokens": pruning_decision.max_tokens,
                "error_state": pruning_decision.error_state,
                "keep_count": len(pruning_decision.keep),
            }

        # Error state is NEVER silently collapsed into a valid empty decision.
        if pruning_decision is not None and pruning_decision.error_state is not None:
            pruning_trace["fallback_to_legacy_on_error"] = True

        # Hard empty restraint: zero retrieved memory delivered unless explicitly permitted.
        if prune_hard and pruning_decision.mode == "empty":
            if not pruning_decision.allow_due and not pruning_decision.allow_recent_fallback:
                elapsed_ms = (perf_counter() - t0) * 1000.0
                empty_rec = _empty_render_receipt(
                    request_id=view.request_id,
                    profile=view.profile,
                    l0_admitted=len(view.records),
                    l0_rejected=view.rejected_by_l0,
                    elapsed_ms=elapsed_ms,
                )
                return replace(
                    empty_rec,
                    trace=replace(empty_rec.trace, pruning_trace={**pruning_trace, "zero_memory_enforced": True}),
                )

        # Hard keep allowlist (turn-level and span-level) + effective max_tokens cap
        locked_span_overrides: dict[str, str] = {}
        allowed_hard_ids: set[str] | None = None
        if prune_hard:
            keep_map = pruning_decision.keep if pruning_decision.mode == "keep" else {}
            due_allowed = set((due_reserved_clues or {}).keys()) if pruning_decision.allow_due else set()
            allowed_hard_ids = set(keep_map.keys()) | due_allowed
            if not pruning_decision.allow_due:
                due_reserved_clues = None

            def _slice_item_spans(it: EvidenceItem, spans: tuple[tuple[int, int], ...]) -> tuple[EvidenceItem, str]:
                src_txt = it.text or ""
                parts: list[str] = []
                n_s = len(src_txt)
                for cs, ce in spans:
                    lo = max(0, min(n_s, int(cs)))
                    hi = max(lo, min(n_s, int(ce)))
                    if hi > lo:
                        parts.append(src_txt[lo:hi])
                sliced = "\n".join(parts)
                return replace(it, text=sliced, allow_assistant_compress=False), sliced

            filtered_dlg: list[EvidenceItem] = []
            for it in dialogue_items:
                if it.item_id not in allowed_hard_ids and it.span.root_id not in allowed_hard_ids:
                    continue
                sp_rule = keep_map.get(it.item_id)
                if sp_rule is None and it.span.root_id in keep_map:
                    sp_rule = keep_map.get(it.span.root_id)
                if sp_rule is not None:
                    it_s, ov_txt = _slice_item_spans(it, sp_rule)
                    if ov_txt:
                        locked_span_overrides[it_s.item_id] = ov_txt
                        filtered_dlg.append(it_s)
                else:
                    filtered_dlg.append(it)
            dialogue_items = filtered_dlg
            verbatim_items = [
                it for it in verbatim_items
                if it.item_id in allowed_hard_ids or it.span.root_id in allowed_hard_ids
            ]
            event_items = []
            broad_items = []
            neighbor_items = []
            if not pruning_decision.allow_recent_fallback:
                recent_items = []
            if pruning_decision.max_tokens is not None and pruning_decision.max_tokens > 0:
                eff_cap = min(int(view.profile.total_budget), int(pruning_decision.max_tokens))
                view = replace(view, profile=replace(view.profile, total_budget=eff_cap))
            pruning_trace["enforced_keep_items"] = len(dialogue_items)
            pruning_trace["span_locked_items"] = len(locked_span_overrides)

        # Optional standardized RSA Slot 2 (post_score stage; pre_shortlist runs upstream of pruning)
        from .rsa_slot import apply_rsa_slot, resolve_rsa_slot_config

        eff_rsa_cfg = resolve_rsa_slot_config(rsa_slot_config)
        if eff_rsa_cfg.enabled and eff_rsa_cfg.stage == "post_score" and external_rank_scores and not prune_hard:
            ordered_ext = [
                rid for rid, _ in sorted(external_rank_scores.items(), key=lambda kv: (-float(kv[1]), kv[0]))
            ]
            vecs_by_id = {r.record_id: r.embedding for r in view.records if r.embedding is not None}
            q_vec_opt = None
            if refill_vectors is not None and "__query__" in refill_vectors:
                q_vec_opt = refill_vectors["__query__"]
            _, new_ext, rsa_slot_trace = apply_rsa_slot(
                ordered_ext,
                external_rank_scores,
                q_vec=q_vec_opt,
                vectors_by_id=vecs_by_id or refill_vectors,
                cfg=eff_rsa_cfg,
                protected_ids=frozenset((due_reserved_clues or {}).keys()),
            )
            external_rank_scores = new_ext

        enabled = (
            False
            if prune_hard
            else (os.getenv("STENO_BALANCED_REFILL", "1").strip().lower() not in {"0", "off", "false", "no"})
        )
        eligible = frozenset(r4_ids).intersection(external_rank_scores or ()) if enabled else frozenset()
        candidates: Sequence[EvidenceItem] = ()
        scores: Mapping[str, float] = {}
        observations: dict[str, CompressionObservation] = {}

        def observe_scores(items: Sequence[EvidenceItem], values: Mapping[str, float]) -> None:
            nonlocal candidates, scores
            candidates, scores = items, values

        def observe_compression(item: EvidenceItem, observation: CompressionObservation) -> None:
            observations[item.item_id] = observation

        l1_counts = {
            "dialogue": len(dialogue_items),
            "verbatim": len(verbatim_items),
            "event": len(event_items),
            "broad": len(broad_items),
            "neighbor": len(neighbor_items),
            "recent": len(recent_items),
        }

        if external_rank_scores:
            trace_scores(external_rank_scores, external_rank_scores)

        # L2: Single deterministic 0-LLM adjudicator (with Head Resolution)
        adj = adjudicate(
            view,
            dialogue_items=dialogue_items,
            verbatim_items=verbatim_items,
            event_items=event_items,
            broad_items=broad_items,
            neighbor_items=neighbor_items,
            recent_items=recent_items,
            external_rank_scores=external_rank_scores,
            on_scored=observe_scores if eligible else None,
            head_map=head_map,
            v4_idx=v4_idx,
            due_reserved_clues=due_reserved_clues,
            invalidated_due_ids=invalidated_due_ids,
            status_map=status_map,
        )

        if vec_scores_map:
            from .narrow_recent_daily import narrow_recent_daily_enabled

            if narrow_recent_daily_enabled():
                adj = replace(adj, ranking_notes={**adj.ranking_notes, "_vec_scores": vec_scores_map})

        # L3: Single 4,500-token Budget Arbiter & Packer
        arb_kw: dict[str, Any] = {
            "pruner": self.pruner if enabled else None,
            "observer": observe_compression if enabled else None,
        }
        if locked_span_overrides:
            arb_kw["locked_text_overrides"] = locked_span_overrides
        plan = arbitrate_and_pack(view, adj, **arb_kw)

        # L4: Single-pass Renderer + Pre-Commit Live Revocation Gate
        elapsed_ms = (perf_counter() - t0) * 1000.0
        base = commit_and_render(
            view,
            plan,
            l1_counts=l1_counts,
            l2_primary_ids=tuple(it.item_id for it in adj.primary_items),
            l2_dropped=adj.dropped_reasons,
            elapsed_ms=elapsed_ms,
        )
        if pruning_trace or rsa_slot_trace:
            base = replace(
                base,
                trace=replace(base.trace, pruning_trace=pruning_trace, rsa_slot_trace=rsa_slot_trace),
            )
        if prune_hard:
            # Single unified hard choke-point: bypass balanced_refill, rc1_postpack, s1_v2,
            # assistant_guard, and hardcoded 320-charged recent backfill; verify subset & span invariants.
            if allowed_hard_ids is not None:
                bad_ids = [
                    sp.item_id
                    for sp in base.trace.delivered_spans
                    if sp.item_id not in allowed_hard_ids and sp.root_id not in allowed_hard_ids
                ]
                if bad_ids:
                    raise RuntimeError(f"[PruningContractViolation] Delivered unapproved IDs: {bad_ids[:5]}")
            if locked_span_overrides:
                delivered_by_id = {it.item_id: it for it in base.plan.p1_primary}
                for rid, expected_slice in locked_span_overrides.items():
                    if rid in base.plan.text_overrides and base.plan.text_overrides[rid] != expected_slice:
                        raise RuntimeError(f"[PruningContractViolation] Span-locked override mutated for {rid}")
                    if rid in delivered_by_id and base.plan.text_overrides.get(rid, delivered_by_id[rid].text) != expected_slice:
                        raise RuntimeError(f"[PruningContractViolation] Delivered span text mismatch for {rid}")
            return base
        downstream_v2 = is_downstream_v2_enabled()
        if not base.commit_ok or base.commit_reject_reason or not base.text:
            return base
        def finish(receipt):
            if not adj.ranking_notes.get("_guard_short"):
                return receipt
            charged = sum(it.metadata.get("_neighbor_cost", 0) for it in receipt.plan.p3_neighbors)
            if os.getenv("STENO_351_ASSISTANT_GUARD") in ("residual", "reserved"):
                from .assistant_guard import restore
                receipt, restored = restore(view, adj, receipt, 320 - charged)
                charged += restored
            if "_speaker_last" in adj.ranking_notes or os.getenv("STENO_353_RECENT_POLICY") == "display":
                from .recent_policy import supplement
                return supplement(view, adj, receipt, dialogue_items, 320 - charged)
            return receipt

        if not enabled:
            if downstream_v2:
                from .balanced_refill import apply_s1_v2_post_refill

                return finish(apply_s1_v2_post_refill(view, base, adj))
            return finish(base)
        if not observations and not (eligible and adj.primary_items):
            if downstream_v2:
                from .balanced_refill import apply_s1_v2_post_refill

                return finish(apply_s1_v2_post_refill(view, base, adj))
            return finish(base)

        from .balanced_refill import apply_s1_v2_post_refill, refill
        from .refill_rank import rank_candidates

        ranked = rank_candidates(
            candidates,
            scores,
            adj.primary_items,
            alpha=view.profile.dedup_alpha,
            correction_exempt=view.profile.enable_correction_exempt_dedup,
            query=view.query,
            eligible=eligible,
            vectors=refill_vectors,
            head=view.profile.max_primary,
            saturated_skip=adj.ranking_notes.get("saturated_skip", ()),
        )
        refilled = refill(view, base, ranked=ranked, eligible=eligible, observations=observations)
        from .rc1_postpack import apply_rc1_postpack

        postpacked = apply_rc1_postpack(
            view,
            refilled,
            vec_scores=vec_scores_map or {},
            native_r4=external_rank_scores,
            refill_vectors=refill_vectors,
            _request_bm25=request_bm25,
        )
        if downstream_v2:
            postpacked = apply_s1_v2_post_refill(view, postpacked, adj)
        return finish(postpacked)

    @with_p1_context
    def run_view(
        self,
        view: AuthorizedView,
        *,
        query_embedding: Sequence[float] | None = None,
        precomputed_vec_scores: Mapping[str, float] | None = None,
        external_rank_scores: Mapping[str, float] | None = None,
        r4_ids: Iterable[str] | None = None,
        refill_vectors: Mapping[str, Sequence[float]] | None = None,
        pruning_decision: PruningDecision | None = None,
        rsa_slot_config: RsaSlotConfig | None = None,
        expected_candidate_version: str | None = None,
    ) -> RenderReceipt:
        t0 = perf_counter()

        # Shared single-pass lexical + dense + Five4 Links/Status analysis over L0 AuthorizedView
        bm25_scores = _bm25f_scores(view.query, view.records)
        # Reuse only within this single query. A replacement view (e.g. Due
        # annotations) or a fused query still goes through RC1's normal scorer.
        request_bm25 = (view, bm25_scores) if os.getenv("STENO_353_REUSE_BM25") == "1" else None
        if precomputed_vec_scores is not None:
            vec_scores = [float(precomputed_vec_scores.get(r.record_id, 0.0)) for r in view.records]
        else:
            has_q_emb = query_embedding is not None and len(query_embedding) > 0
            vec_scores = [
                cosine_sim(query_embedding, r.embedding)
                if (has_q_emb and r.embedding is not None and len(r.embedding) > 0)
                else 0.0
                for r in view.records
            ]
        supersedes_map, head_map, status_map = build_links_and_status(view.records)
        bind_links(supersedes_map, head_map, status_map)

        # Bind provenance before Due/A1 can promote additional records. An
        # explicit empty iterable denotes native (non-R4) fallback scores.
        if r4_ids is None:
            r4_ids = external_rank_scores or ()
        from ..nextgen_v12.unified_recall import is_unified_index_enabled
        from .v4_index import (
            apply_v4_due_standalone,
            build_v4_event_index,
            v4_due_index_enabled,
            v4_event_bridge_enabled,
        )

        unified_on = is_unified_index_enabled()
        need_v4_idx = v4_due_index_enabled() or v4_event_bridge_enabled()
        request_v4_idx = build_v4_event_index(view, now_dt=view.now) if need_v4_idx else None

        v4_invalidated: frozenset[str] = frozenset()
        due_reserved_clues: dict[str, str] | None = None
        if self.due_request is not None:
            if isinstance(self.due_request, DueRequest) and request_v4_idx is not None and self.due_request.now == view.now:
                view, external_rank_scores = self.due_request.apply(
                    view, view.query, external_rank_scores, status_map, v4_idx=request_v4_idx
                )
            else:
                view, external_rank_scores = self.due_request.apply(
                    view, view.query, external_rank_scores, status_map
                )
            if unified_on and isinstance(self.due_request, DueRequest) and self.due_request.reserved_clues:
                due_reserved_clues = dict(self.due_request.reserved_clues)
        elif v4_due_index_enabled():
            view, external_rank_scores, v4_invalidated, v4_hit_ids = apply_v4_due_standalone(
                view,
                view.query,
                external_rank_scores,
                status_map,
                v4_idx=request_v4_idx,
                bypass_score_overwrite=unified_on,
            )
            if unified_on and v4_hit_ids:
                due_reserved_clues = {
                    r.record_id: str(r.extra.get("date_clue_text") or "")
                    for r in view.records
                    if r.record_id in v4_hit_ids
                }

        # L1: Four orthogonal channels consuming only L0 AuthorizedView
        # Track A3: Optional Missing-Only bilingual temporal/sub-event score enhancement
        # Pure 0-copy precheck skips full `rec_dicts` allocation when query has no temporal/sub-event cue.
        date_window_note: str | None = None
        eff_ext_scores = external_rank_scores
        if external_rank_scores and view.records:
            from .bilingual_temporal import enhance_external_scores, needs_temporal_score_enhance

            if needs_temporal_score_enhance(view.query, view.now):
                rec_dicts = [
                    {
                        "id": r.record_id,
                        "timestamp": r.timestamp,
                        "session": r.session_id,
                        "user": r.user_text,
                        "assistant": r.assistant_text,
                        "text": r.raw_text,
                    }
                    for r in view.records
                ]
                eff_ext_scores, temp_meta = enhance_external_scores(
                    query=view.query,
                    records=rec_dicts,
                    vec_scores=precomputed_vec_scores or {},
                    base_ext_scores=external_rank_scores,
                    now_dt=view.now,
                    top_k=view.profile.max_primary,
                )
                date_window_note = temp_meta.get("date_window_note")

        ext_ids = set(eff_ext_scores.keys()) if eff_ext_scores else None
        dialogue_items, neighbor_items, recent_items, top30_entropy = build_dialogue_channel(
            view,
            query_embedding=query_embedding,
            precomputed_vec_scores=precomputed_vec_scores,
            precomputed_bm25=bm25_scores,
            supersedes_map=supersedes_map,
            status_map=status_map,
            include_record_ids=ext_ids,
            external_scores=eff_ext_scores,
            v4_idx=request_v4_idx,
        )
        verbatim_items = build_verbatim_channel(
            view,
            precomputed_bm25=bm25_scores,
            supersedes_map=supersedes_map,
            head_map=head_map,
            status_map=status_map,
            invalidated_due_ids=self.due_request.invalidated_ids if self.due_request else v4_invalidated,
            v4_idx=request_v4_idx,
        )
        event_items = build_enhanced_event_channel(
            view,
            bm25_scores=bm25_scores,
            vec_scores=vec_scores,
            status_map=status_map,
            external_rank_scores=eff_ext_scores,
            date_window_note=date_window_note,
        )
        broad_trigger = should_trigger_broad_channel(
            view.query,
            top30_session_entropy=top30_entropy,
            num_records=len(view.records),
            num_sessions=len({r.session_id for r in view.records if r.session_id}),
        )
        broad_items = build_enhanced_broad_channel(
            view,
            bm25_scores=bm25_scores,
            vec_scores=vec_scores,
            top30_session_entropy=top30_entropy,
            should_trigger=broad_trigger,
        )

        vec_scores_map = {r.record_id: sc for r, sc in zip(view.records, vec_scores)}
        return self._finish(
            view,
            t0,
            dialogue_items=dialogue_items,
            verbatim_items=verbatim_items,
            event_items=event_items,
            broad_items=broad_items,
            neighbor_items=neighbor_items,
            recent_items=recent_items,
            external_rank_scores=eff_ext_scores,
            head_map=head_map,
            r4_ids=r4_ids,
            refill_vectors=refill_vectors,
            vec_scores_map=vec_scores_map,
            request_bm25=request_bm25,
            v4_idx=request_v4_idx,
            due_reserved_clues=due_reserved_clues,
            invalidated_due_ids=self.due_request.invalidated_ids if self.due_request else v4_invalidated,
            status_map=status_map,
            pruning_decision=pruning_decision,
            rsa_slot_config=rsa_slot_config,
            expected_candidate_version=expected_candidate_version,
        )

    def run(
        self,
        *,
        query: str,
        raw_records: Sequence[Mapping[str, Any]],
        now: datetime | str | None = None,
        cutoff_turn: int | None = None,
        domain: str = "default",
        auth_version: str = "v1",
        allowed_paths: Iterable[str] | None = None,
        revoked_ids: Iterable[str] | None = None,
        scoped_filter_active: bool = False,
        live_auth_checker: LiveAuthChecker | None = None,
        query_embedding: Sequence[float] | None = None,
        precomputed_vec_scores: Mapping[str, float] | None = None,
        external_rank_scores: Mapping[str, float] | None = None,
        r4_ids: Iterable[str] | None = None,
        refill_vectors: Mapping[str, Sequence[float]] | None = None,
        request_id: str | None = None,
        pruning_decision: PruningDecision | None = None,
        rsa_slot_config: RsaSlotConfig | None = None,
        expected_candidate_version: str | None = None,
    ) -> RenderReceipt:
        view = build_authorized_view(
            query=query,
            raw_records=raw_records,
            now=now,
            cutoff_turn=cutoff_turn,
            domain=domain,
            auth_version=auth_version,
            allowed_paths=allowed_paths,
            revoked_ids=revoked_ids,
            profile=self.profile,
            scoped_filter_active=scoped_filter_active,
            live_auth_checker=live_auth_checker,
            request_id=request_id,
        )
        return self.run_view(
            view,
            query_embedding=query_embedding,
            precomputed_vec_scores=precomputed_vec_scores,
            external_rank_scores=external_rank_scores,
            r4_ids=r4_ids,
            refill_vectors=refill_vectors,
            pruning_decision=pruning_decision,
            rsa_slot_config=rsa_slot_config,
            expected_candidate_version=expected_candidate_version,
        )

    @with_p1_context
    def run_multi_query_view(
        self,
        view: AuthorizedView,
        queries: Sequence[str],
        *,
        original_query: str | None = None,
        query_embeddings: Sequence[Sequence[float] | None] | None = None,
        precomputed_vec_scores_list: Sequence[Mapping[str, float] | None] | None = None,
        external_rank_scores_list: Sequence[Mapping[str, float] | None] | None = None,
        r4_ids: Iterable[str] | None = None,
        refill_vectors: Mapping[str, Sequence[float]] | None = None,
    ) -> RenderReceipt:
        t0 = perf_counter()
        active_indices = [i for i, q in enumerate(queries) if isinstance(q, str) and q.strip()]

        # 0 queries -> legal empty RenderReceipt, zero retrieval overhead
        if not active_indices:
            return _empty_render_receipt(
                request_id=view.request_id,
                profile=view.profile,
                l0_admitted=len(view.records),
                l0_rejected=view.rejected_by_l0,
                elapsed_ms=(perf_counter() - t0) * 1000.0,
            )

        # 1 query -> 100% verbatim delegation to run_view() for byte-for-byte parity
        if len(active_indices) == 1:
            idx = active_indices[0]
            q0 = queries[idx]
            sub_view = view if view.query == q0 else replace(view, query=q0)
            emb0 = query_embeddings[idx] if (query_embeddings and idx < len(query_embeddings)) else None
            vec0 = (
                precomputed_vec_scores_list[idx]
                if (precomputed_vec_scores_list and idx < len(precomputed_vec_scores_list))
                else None
            )
            ext0 = (
                external_rank_scores_list[idx]
                if (external_rank_scores_list and idx < len(external_rank_scores_list))
                else None
            )
            return self.run_view(
                sub_view,
                query_embedding=emb0,
                precomputed_vec_scores=vec0,
                external_rank_scores=ext0,
                r4_ids=r4_ids,
                refill_vectors=refill_vectors,
            )

        # >= 2 queries -> share L0 AuthorizedView + Five4 links/status once, run L1 per query, merge before L2
        supersedes_map, head_map, status_map = build_links_and_status(view.records)
        bind_links(supersedes_map, head_map, status_map)
        num_sessions = len({r.session_id for r in view.records if r.session_id})
        rec_dicts: list[dict[str, Any]] | None = None

        per_query_dialogue: list[tuple[list[EvidenceItem], Mapping[str, float] | None]] = []
        merged_vec_scores: dict[str, float] = {}
        all_verbatim: list[list[EvidenceItem]] = []
        all_events: list[list[EvidenceItem]] = []
        all_broad: list[list[EvidenceItem]] = []
        all_neighbors: list[list[EvidenceItem]] = []
        all_recent: list[list[EvidenceItem]] = []
        active_queries: list[str] = []
        from ..nextgen_v12.unified_recall import is_unified_index_enabled
        from .v4_index import (
            apply_v4_due_standalone,
            build_v4_event_index,
            v4_due_index_enabled,
            v4_event_bridge_enabled,
        )

        unified_on = is_unified_index_enabled()
        need_v4_mq = v4_due_index_enabled() or v4_event_bridge_enabled()
        v4_mq_idx = build_v4_event_index(view, now_dt=view.now) if need_v4_mq else None
        v4_mq_invalidated: frozenset[str] = (
            v4_mq_idx.retracted_ids if (v4_mq_idx is not None and v4_due_index_enabled()) else frozenset()
        )
        mq_due_reserved_clues: dict[str, str] | None = None

        for idx in active_indices:
            q_i = queries[idx]
            active_queries.append(q_i)
            sub_view = replace(view, query=q_i)
            emb_i = query_embeddings[idx] if (query_embeddings and idx < len(query_embeddings)) else None
            vec_map_i = (
                precomputed_vec_scores_list[idx]
                if (precomputed_vec_scores_list and idx < len(precomputed_vec_scores_list))
                else None
            )
            ext_map_i = (
                external_rank_scores_list[idx]
                if (external_rank_scores_list and idx < len(external_rank_scores_list))
                else None
            )

            if idx == active_indices[0] and self.due_request is not None:
                if isinstance(self.due_request, DueRequest) and v4_mq_idx is not None and self.due_request.now == view.now:
                    sub_view, ext_map_i = self.due_request.apply(
                        sub_view, q_i, ext_map_i, status_map, v4_idx=v4_mq_idx
                    )
                else:
                    sub_view, ext_map_i = self.due_request.apply(sub_view, q_i, ext_map_i, status_map)
                if unified_on and isinstance(self.due_request, DueRequest) and self.due_request.reserved_clues:
                    mq_due_reserved_clues = dict(self.due_request.reserved_clues)
            elif idx == active_indices[0] and v4_due_index_enabled() and v4_mq_idx is not None:
                sub_view, ext_map_i, v4_mq_invalidated, mq_hit_ids = apply_v4_due_standalone(
                    sub_view,
                    q_i,
                    ext_map_i,
                    status_map,
                    v4_idx=v4_mq_idx,
                    bypass_score_overwrite=unified_on,
                )
                if unified_on and mq_hit_ids:
                    mq_due_reserved_clues = {
                        r.record_id: str(r.extra.get("date_clue_text") or "")
                        for r in sub_view.records
                        if r.record_id in mq_hit_ids
                    }
            bm25_i = _bm25f_scores(q_i, view.records)
            if vec_map_i is not None:
                vec_i = [float(vec_map_i.get(r.record_id, 0.0)) for r in view.records]
            else:
                has_emb_i = emb_i is not None and len(emb_i) > 0
                vec_i = [
                    cosine_sim(emb_i, r.embedding)
                    if (has_emb_i and r.embedding is not None and len(r.embedding) > 0)
                    else 0.0
                    for r in view.records
                ]

            for r_rec, v_sc in zip(view.records, vec_i):
                if v_sc > merged_vec_scores.get(r_rec.record_id, -1.0):
                    merged_vec_scores[r_rec.record_id] = v_sc

            date_window_note_i: str | None = None
            eff_ext_i = ext_map_i
            if ext_map_i and view.records:
                from .bilingual_temporal import enhance_external_scores, needs_temporal_score_enhance

                if needs_temporal_score_enhance(q_i, view.now):
                    if rec_dicts is None:
                        rec_dicts = [
                            {
                                "id": r.record_id,
                                "timestamp": r.timestamp,
                                "session": r.session_id,
                                "user": r.user_text,
                                "assistant": r.assistant_text,
                                "text": r.raw_text,
                            }
                            for r in view.records
                        ]
                    eff_ext_i, temp_meta = enhance_external_scores(
                        query=q_i,
                        records=rec_dicts,
                        vec_scores=vec_map_i or {},
                        base_ext_scores=ext_map_i,
                        now_dt=view.now,
                        top_k=view.profile.max_primary,
                    )
                    date_window_note_i = temp_meta.get("date_window_note")

            ext_ids_i = set(eff_ext_i.keys()) if eff_ext_i else None
            d_i, n_i, r_i, ent_i = build_dialogue_channel(
                sub_view,
                query_embedding=emb_i,
                precomputed_vec_scores=vec_map_i,
                precomputed_bm25=bm25_i,
                supersedes_map=supersedes_map,
                status_map=status_map,
                include_record_ids=ext_ids_i,
                external_scores=eff_ext_i,
                v4_idx=v4_mq_idx,
            )
            v_i = build_verbatim_channel(
                sub_view,
                precomputed_bm25=bm25_i,
                supersedes_map=supersedes_map,
                head_map=head_map,
                status_map=status_map,
                # The boost belongs to q0, but all queries share the same visible cancellations.
                invalidated_due_ids=self.due_request.invalidated_ids if self.due_request else v4_mq_invalidated,
                v4_idx=v4_mq_idx,
            )
            e_i = build_enhanced_event_channel(
                sub_view,
                bm25_scores=bm25_i,
                vec_scores=vec_i,
                status_map=status_map,
                external_rank_scores=eff_ext_i,
                date_window_note=date_window_note_i,
            )
            broad_trigger_i = should_trigger_broad_channel(
                q_i,
                top30_session_entropy=ent_i,
                num_records=len(view.records),
                num_sessions=num_sessions,
            )
            b_i = build_enhanced_broad_channel(
                sub_view,
                bm25_scores=bm25_i,
                vec_scores=vec_i,
                top30_session_entropy=ent_i,
                should_trigger=broad_trigger_i,
            )

            per_query_dialogue.append((d_i, eff_ext_i))
            all_verbatim.append(v_i)
            all_events.append(e_i)
            all_broad.append(b_i)
            all_neighbors.append(n_i)
            all_recent.append(r_i)

        # Post-L1, Pre-L2 candidate pool merge (dedup + scale-invariant fair rank fusion)
        dialogue_items, merged_ext_scores = _fuse_dialogue_channels(
            per_query_dialogue,
            max_primary=view.profile.max_primary,
            primary_weight=view.profile.multi_query_primary_weight,
            primary_top_k_floor=view.profile.multi_query_primary_top_k_floor,
        )
        verbatim_items = _merge_channel_items(all_verbatim, sort_by_score=True)
        event_items = _merge_channel_items(all_events, sort_by_score=False)
        broad_items = _merge_channel_items(all_broad, sort_by_score=False)
        neighbor_items = _merge_channel_items(all_neighbors, sort_by_score=True)
        recent_items = _merge_channel_items(all_recent, sort_by_score=True)

        merged_query = (
            original_query.strip()
            if (original_query and original_query.strip())
            else " ; ".join(active_queries)
        )
        merged_view = view if view.query == merged_query else replace(view, query=merged_query)

        if r4_ids is None:
            raw_scores = external_rank_scores_list or ()
            r4_ids = (key for i in active_indices if i < len(raw_scores) for key in (raw_scores[i] or ()))
        return self._finish(
            merged_view,
            t0,
            dialogue_items=dialogue_items,
            verbatim_items=verbatim_items,
            event_items=event_items,
            broad_items=broad_items,
            neighbor_items=neighbor_items,
            recent_items=recent_items,
            external_rank_scores=merged_ext_scores,
            head_map=head_map,
            r4_ids=r4_ids,
            refill_vectors=refill_vectors,
            vec_scores_map=merged_vec_scores,
            v4_idx=v4_mq_idx,
            due_reserved_clues=mq_due_reserved_clues,
            invalidated_due_ids=self.due_request.invalidated_ids if self.due_request else v4_mq_invalidated,
            status_map=status_map,
        )

    def run_multi_query(
        self,
        *,
        queries: Sequence[str],
        raw_records: Sequence[Mapping[str, Any]],
        original_query: str | None = None,
        now: datetime | str | None = None,
        cutoff_turn: int | None = None,
        domain: str = "default",
        auth_version: str = "v1",
        allowed_paths: Iterable[str] | None = None,
        revoked_ids: Iterable[str] | None = None,
        scoped_filter_active: bool = False,
        live_auth_checker: LiveAuthChecker | None = None,
        query_embeddings: Sequence[Sequence[float] | None] | None = None,
        precomputed_vec_scores_list: Sequence[Mapping[str, float] | None] | None = None,
        external_rank_scores_list: Sequence[Mapping[str, float] | None] | None = None,
        r4_ids: Iterable[str] | None = None,
        refill_vectors: Mapping[str, Sequence[float]] | None = None,
        request_id: str | None = None,
    ) -> RenderReceipt:
        t0 = perf_counter()
        active_indices = [i for i, q in enumerate(queries) if isinstance(q, str) and q.strip()]
        if not active_indices:
            return _empty_render_receipt(
                request_id=request_id or f"req_{uuid4().hex[:12]}",
                profile=self.profile,
                elapsed_ms=(perf_counter() - t0) * 1000.0,
            )

        if len(active_indices) == 1:
            idx = active_indices[0]
            q0 = queries[idx]
            view = build_authorized_view(
                query=q0,
                raw_records=raw_records,
                now=now,
                cutoff_turn=cutoff_turn,
                domain=domain,
                auth_version=auth_version,
                allowed_paths=allowed_paths,
                revoked_ids=revoked_ids,
                profile=self.profile,
                scoped_filter_active=scoped_filter_active,
                live_auth_checker=live_auth_checker,
                request_id=request_id,
            )
            emb0 = query_embeddings[idx] if (query_embeddings and idx < len(query_embeddings)) else None
            vec0 = (
                precomputed_vec_scores_list[idx]
                if (precomputed_vec_scores_list and idx < len(precomputed_vec_scores_list))
                else None
            )
            ext0 = (
                external_rank_scores_list[idx]
                if (external_rank_scores_list and idx < len(external_rank_scores_list))
                else None
            )
            return self.run_view(
                view,
                query_embedding=emb0,
                precomputed_vec_scores=vec0,
                external_rank_scores=ext0,
                r4_ids=r4_ids,
                refill_vectors=refill_vectors,
            )

        active_queries = [queries[i] for i in active_indices]
        merged_query = (
            original_query.strip()
            if (original_query and original_query.strip())
            else " ; ".join(active_queries)
        )
        view = build_authorized_view(
            query=merged_query,
            raw_records=raw_records,
            now=now,
            cutoff_turn=cutoff_turn,
            domain=domain,
            auth_version=auth_version,
            allowed_paths=allowed_paths,
            revoked_ids=revoked_ids,
            profile=self.profile,
            scoped_filter_active=scoped_filter_active,
            live_auth_checker=live_auth_checker,
            request_id=request_id,
        )
        return self.run_multi_query_view(
            view,
            queries,
            original_query=original_query,
            query_embeddings=query_embeddings,
            precomputed_vec_scores_list=precomputed_vec_scores_list,
            external_rank_scores_list=external_rank_scores_list,
            r4_ids=r4_ids,
            refill_vectors=refill_vectors,
        )


def run_steno_v3(**kwargs: Any) -> RenderReceipt:
    """Convenience one-shot entry point for Steno v3."""
    profile = kwargs.pop("profile", None)
    return StenoV3Pipeline(profile=profile).run(**kwargs)


def run_steno_v3_multi(**kwargs: Any) -> RenderReceipt:
    """Convenience one-shot multi-query entry point for Steno v3."""
    profile = kwargs.pop("profile", None)
    return StenoV3Pipeline(profile=profile).run_multi_query(**kwargs)
