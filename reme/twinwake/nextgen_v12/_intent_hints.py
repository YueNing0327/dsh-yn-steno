"""Frozen Intent-Hint Interface & Shared Overlap/Inventory-Aware Dynamic Allocator.

Design Contract:
  - Accepts at most 2 soft preference hints per query from:
      VALID_INTENT_HINTS = (
          "date_temporal",
          "track_update",
          "entity_relation",
          "recent_anaphora",
          "broad_summary",
      )
    or empty / None.
  - NO fixed slot counts from LLM; NO disabling of any channel (positive floors preserved).
  - Overlap & inventory-aware: inspects actual novel candidate availability per channel and
    redistributes unused slots cleanly to remaining active channels / fixed backfill.
  - Exact Identity Invariant: when `hints` is empty or `None`, produces the EXACT Regime 2 (`RC2`)
    quota allocation and pool (`hints=None == hints=() == RC2` identically).
  - Pure CPU, zero LLM calls, zero external edits.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

VALID_INTENT_HINTS: tuple[str, ...] = (
    "date_temporal",
    "track_update",
    "entity_relation",
    "recent_anaphora",
    "broad_summary",
)
VALID_INTENT_HINT_SET: frozenset[str] = frozenset(VALID_INTENT_HINTS)
MAX_INTENT_HINTS: int = 2

# Soft preference weights per hint (additive priority boosts at @240, scaled by target_pool/240).
# Values are purely soft preferences; NO channel is ever disabled or hard-locked.
_HINT_SOFT_DELTAS_240: dict[str, dict[str, float]] = {
    "date_temporal": {
        "temporal": 36.0,
        "episode_cluster": 14.0,
        "ctx_episode": 10.0,
    },
    "track_update": {
        "temporal_fwd": 18.0,
        "recency_tail": 6.0,
        "episode_cluster": 12.0,
        "sess_spine": 10.0,
    },
    "entity_relation": {
        "2hop": 18.0,
        "facet": 14.0,
        "sess_spine": 14.0,
    },
    "recent_anaphora": {
        "recency_tail": 10.0,
        "episode_cluster": 18.0,
        "ctx_episode": 12.0,
        "sess_spine": 16.0,
    },
    "broad_summary": {
        "session_broad": 18.0,
        "sess_spine": 18.0,
        "facet": 10.0,
    },
}

# Mapping between quota dictionary keys and canonical channel list keys
QUOTA_TO_CHANNEL: dict[str, str] = {
    "recency_tail": "recency_tail",
    "facet": "facet_rescue",
    "ctx_episode": "ctx_episode",
    "2hop": "graph_2hop",
    "temporal": "temporal",
    "temporal_fwd": "temporal_fwd",
    "episode_cluster": "episode_cluster",
    "sess_spine": "sess_spine",
    "session_broad": "session_broad",
}

ADMISSION_ORDER: tuple[str, ...] = (
    "recency_tail",
    "facet",
    "ctx_episode",
    "2hop",
    "temporal",
    "temporal_fwd",
    "episode_cluster",
    "sess_spine",
    "session_broad",
)


def normalize_intent_hints(hints: Sequence[str] | None) -> tuple[str, ...]:
    """Validate and deduplicate up to 2 soft intent hints in canonical order."""
    if not hints:
        return ()
    if isinstance(hints, str):
        raise ValueError("intent_hints must be a sequence of hint strings, not a bare str")
    out: list[str] = []
    seen: set[str] = set()
    for raw in hints:
        h = str(raw).strip().lower()
        if not h:
            continue
        if h not in VALID_INTENT_HINT_SET:
            raise ValueError(f"Unknown intent hint {raw!r}; valid={VALID_INTENT_HINTS}")
        if h not in seen:
            seen.add(h)
            out.append(h)
        if len(out) >= MAX_INTENT_HINTS:
            break
    return tuple(out)


@dataclass(frozen=True)
class AllocationPlan:
    hints: tuple[str, ...]
    quotas: dict[str, int]
    pool_tids: tuple[int, ...]
    admitted_by_channel: dict[str, int]


class IntentHintAllocator:
    """Shared overlap/inventory-aware dynamic quota allocator supporting <=2 soft intent hints.

    When `hints` is empty/None, strictly preserves the exact Regime 2 (`RC2`) quotas and pool.
    When `hints` is non-empty, applies soft bounded preference boosts over the exact same
    channel inventory while preserving positive floors for all active channels and never
    expanding `max_pool`.
    """

    def compute_quotas(
        self,
        base_rc2_quotas: Mapping[str, int],
        *,
        target_pool: int,
        max_pool: int,
        hints: Sequence[str] | None = None,
        novel_inventory: Mapping[str, int] | None = None,
    ) -> dict[str, int]:
        norm_hints = normalize_intent_hints(hints)
        q = {k: int(v) for k, v in base_rc2_quotas.items()}
        if not norm_hints or max_pool <= 0:
            return q

        scale = float(max_pool) / 240.0
        blend = 1.0 if len(norm_hints) == 1 else 0.70

        # Compute soft boosts per auxiliary channel
        boosts: dict[str, int] = {}
        for h in norm_hints:
            for qk, delta_240 in _HINT_SOFT_DELTAS_240[h].items():
                add = int(round(delta_240 * scale * blend))
                if add > 0:
                    boosts[qk] = boosts.get(qk, 0) + add

        # Apply soft boosts, capped by available novel inventory when provided
        boosted_keys = set(boosts.keys())
        for qk, add in boosts.items():
            cur = q.get(qk, 0)
            target_v = cur + add
            if novel_inventory is not None:
                ch_name = QUOTA_TO_CHANNEL.get(qk, qk)
                avail = int(novel_inventory.get(ch_name, target_v))
                target_v = min(target_v, max(cur, avail))
            q[qk] = target_v

        # Inventory-aware surplus reclamation from unboosted auxiliary channels with excess quota
        if novel_inventory is not None:
            for qk in ADMISSION_ORDER:
                if qk in boosted_keys:
                    continue
                ch_name = QUOTA_TO_CHANNEL[qk]
                avail = int(novel_inventory.get(ch_name, q.get(qk, 0)))
                if q.get(qk, 0) > avail:
                    q[qk] = max(0, avail)

        # Enforce strict max_pool budget while keeping positive floors for all previously active channels
        bf_res = q.get("backfill_reserve", 6)
        min_core = max(1, int(math.ceil(0.18 * max_pool)))
        aux_total = sum(q.get(qk, 0) for qk in ADMISSION_ORDER)
        budget_for_aux = max(0, max_pool - min_core - bf_res)

        if aux_total > budget_for_aux:
            # First trim unboosted channels down to positive floor (>= 2 if originally > 0)
            excess = aux_total - budget_for_aux
            unboosted = [qk for qk in ADMISSION_ORDER if qk not in boosted_keys and q.get(qk, 0) > 0]
            for qk in unboosted:
                if excess <= 0:
                    break
                orig = int(base_rc2_quotas.get(qk, 0))
                floor_v = min(orig, 2) if orig > 0 else 0
                reducible = max(0, q[qk] - floor_v)
                take = min(reducible, excess)
                q[qk] -= take
                excess -= take
            # If still over budget, trim boosted channels proportionally above their base floor
            if excess > 0:
                b_list = [qk for qk in ADMISSION_ORDER if qk in boosted_keys and q.get(qk, 0) > 0]
                while excess > 0 and b_list:
                    progressed = False
                    for qk in b_list:
                        if excess <= 0:
                            break
                        floor_v = (
                            min(int(base_rc2_quotas.get(qk, 0)), 2) if base_rc2_quotas.get(qk, 0) > 0 else 1
                        )
                        if q[qk] > floor_v:
                            q[qk] -= 1
                            excess -= 1
                            progressed = True
                    if not progressed:
                        break

        aux_total = sum(q.get(qk, 0) for qk in ADMISSION_ORDER)
        q["core_base_cap"] = max(min_core, min(max_pool, max_pool - aux_total - bf_res))
        return q

    def allocate_subquery(
        self,
        *,
        ref_rc2_tids: Sequence[int],
        base_rc2_quotas: Mapping[str, int],
        channels: Mapping[str, Sequence[int]],
        backfill_tids: Sequence[int],
        target_pool: int,
        max_pool: int,
        hints: Sequence[str] | None = None,
    ) -> AllocationPlan:
        """Allocate a single sub-query pool strictly within `max_pool`.

        Identity guarantee: `hints=None` or `()` returns exact `ref_rc2_tids` verbatim.
        """
        norm_hints = normalize_intent_hints(hints)
        if not norm_hints:
            return AllocationPlan(
                hints=(),
                quotas={k: int(v) for k, v in base_rc2_quotas.items()},
                pool_tids=tuple(int(t) for t in ref_rc2_tids),
                admitted_by_channel={},
            )

        # Measure inventory after initial core seed estimate
        q_prelim = self.compute_quotas(
            base_rc2_quotas, target_pool=target_pool, max_pool=max_pool, hints=norm_hints
        )
        core_cap = q_prelim["core_base_cap"]
        seed_core = list(backfill_tids[:core_cap])
        seed_set = set(seed_core)
        novel_inv = {
            ch_name: sum(1 for t in channels.get(ch_name, ())[:max_pool] if t not in seed_set)
            for ch_name in QUOTA_TO_CHANNEL.values()
        }
        q_final = self.compute_quotas(
            base_rc2_quotas,
            target_pool=target_pool,
            max_pool=max_pool,
            hints=norm_hints,
            novel_inventory=novel_inv,
        )

        # Build pool strictly via prefix truncation + overlap-aware dedup + fixed backfill
        core_list = list(backfill_tids[: q_final["core_base_cap"]])
        selected: list[int] = list(core_list)
        selected_set: set[int] = set(core_list)
        admitted: dict[str, int] = {"base_core": len(core_list)}

        # Admit boosted channels first, then remaining channels in canonical order
        boosted_qks = {
            qk for h in norm_hints for qk in _HINT_SOFT_DELTAS_240[h].keys()
        }
        ordered_qks = [qk for qk in ADMISSION_ORDER if qk in boosted_qks] + [
            qk for qk in ADMISSION_ORDER if qk not in boosted_qks
        ]
        for qk in ordered_qks:
            lim = q_final.get(qk, 0)
            ch_name = QUOTA_TO_CHANNEL[qk]
            taken = 0
            if lim > 0:
                for tid in channels.get(ch_name, ())[:max_pool]:
                    if len(selected) >= max_pool or taken >= lim:
                        break
                    if tid in selected_set:
                        continue
                    selected_set.add(tid)
                    selected.append(int(tid))
                    taken += 1
            admitted[ch_name] = taken

        # Fixed backfill for any remaining slots up to max_pool
        bf_taken = 0
        for tid in backfill_tids:
            if len(selected) >= max_pool:
                break
            if tid not in selected_set:
                selected_set.add(tid)
                selected.append(int(tid))
                bf_taken += 1
        admitted["base_backfill"] = bf_taken

        assert len(selected) <= max_pool
        return AllocationPlan(
            hints=norm_hints,
            quotas=q_final,
            pool_tids=tuple(selected),
            admitted_by_channel=admitted,
        )


__all__ = [
    "ADMISSION_ORDER",
    "AllocationPlan",
    "IntentHintAllocator",
    "MAX_INTENT_HINTS",
    "QUOTA_TO_CHANNEL",
    "VALID_INTENT_HINTS",
    "VALID_INTENT_HINT_SET",
    "normalize_intent_hints",
]
