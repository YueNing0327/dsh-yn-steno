"""Balanced, request-local refill of a committed Steno packet.

The native receipt is the rollback point. L4 alone produces text and bills
the whole packet. Every successful edit is invertible to the preceding
receipt; induction therefore preserves all of BaseDelivered.
"""
from __future__ import annotations

from .diagnostic_events import Stage, observed

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from itertools import islice
from math import isfinite
import os
import re
from typing import Literal, Mapping, Sequence

from ..nextgen_v12._p0b1_tracks import is_downstream_v2_enabled
from ..rb_v10_distill_bala.bala_packer import render_kept_spans, verify_substring_fidelity
from . import l1_channels, l3_arbiter, l4_renderer
from .contracts import (
    TOTAL_BUDGET,
    AdjudicationPlan,
    AuthorizedRecord,
    AuthorizedView,
    ChannelKind,
    EvidenceItem,
    PackingPlan,
    RenderReceipt,
)
from .l3_arbiter import CompressionObservation
from .l4_renderer import DisplayOverrides, _format_item_block, count_tokens
from .refill_checks import DIALOGUE_CHANNELS, compact_projection, delivered_items, only_insertion, only_replacements
from .refill_rank import RankedCandidates

_COMPACT_MIN = 3900
_TOP_UNDELIVERED = 24
_MAX_ADDED = 8
_PREFILTER_SLACK = 8


_PARTIAL_MAX = 16
_PARTIAL_DENOM = 32


def _p2_monotone_enabled() -> bool:
    en34 = os.getenv("STENO_34_ENABLED", "1").strip().lower()
    if en34 in {"0", "off", "false", "no"}:
        return False
    p2 = os.getenv("STENO_34_P2_MONOTONE", "1").strip().lower()
    return p2 not in {"0", "off", "false", "no"}


def _p2_slim_enabled() -> bool:
    return os.getenv("STENO_354_P2_SLIM", "0").strip().lower() in {"1", "true", "yes", "on"}


def _is_doc_qa_packet(items: Sequence[EvidenceItem]) -> bool:
    from .stage1_guards import is_assistant_heavy_doc_qa

    return is_assistant_heavy_doc_qa(items)


def target_s3_count(raw_fit: int, offers: int) -> int:
    """Strictly monotonic S3 target: clamps `16 < raw_fit < offers` to 16 instead of cliff-discarding to 0."""
    if not 0 <= raw_fit <= offers:
        raise ValueError("Invalid sentence counts")
    if raw_fit == 0 or raw_fit == offers:
        return raw_fit
    if offers > _PARTIAL_DENOM * _PARTIAL_MAX:
        return 0
    min_needed = (offers + _PARTIAL_DENOM - 1) // _PARTIAL_DENOM
    if raw_fit < min_needed:
        return 0
    return min(raw_fit, _PARTIAL_MAX)


def approve_sentences(count: int, offers: int) -> bool:
    """A rejected partial S3 prefix voids the entire transaction, including S2."""
    if not 0 <= count <= offers:
        raise ValueError("Invalid sentence counts")
    return count in (0, offers) or (count <= _PARTIAL_MAX and _PARTIAL_DENOM * count >= offers)


def dialogue_mode(pool_size: int, positives: int, offers: int) -> Literal["off", "frontier", "all"]:
    if offers >= 20:
        return "all"
    if offers and 0 < 4 * positives <= 3 * pool_size:
        return "frontier"
    return "off"


def _utc(timestamp: str | None) -> datetime | None:
    # Unlike ordinary display ordering, a naive timestamp is not evidence of recency.
    if not isinstance(timestamp, str):
        return None
    try:
        value = datetime.fromisoformat(timestamp)
        return value.astimezone(timezone.utc) if value.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def _authorized(item: EvidenceItem, record: AuthorizedRecord | None, view: AuthorizedView) -> bool:
    return (
        item.channel == ChannelKind.DIALOGUE and record is not None
        and item.span == l1_channels._make_span(record)
        and (item.user_text, item.assistant_text, item.turn, item.timestamp, item.known_at)
        == (record.user_text, record.assistant_text, record.turn, record.timestamp, record.known_at)
        and item.text == l1_channels._format_dialogue_text(record, pair_enabled=view.profile.enable_dialogue_pairing)
        and (not item.date_clue_text or item.date_clue_text == record.extra.get("date_clue_text"))
    )


@dataclass(frozen=True, slots=True)
class _Dialogue:
    item: EvidenceItem
    cost: int
    score: float

    @property
    def density(self) -> float:
        return self.score / max(24, self.cost) ** 0.65


def _dialogues(
    view: AuthorizedView,
    old: tuple[EvidenceItem, ...],
    candidates: tuple[EvidenceItem, ...],
    ranked: RankedCandidates,
    eligible: frozenset[str],
) -> list[_Dialogue]:
    records = {record.record_id: record for record in view.records}
    offers = []
    for item in candidates[:_TOP_UNDELIVERED]:
        if item.item_id not in eligible or not _authorized(item, records.get(item.item_id), view):
            continue
        score = ranked.scores[item.item_id]
        if not isfinite(score):
            raise ValueError("Non-finite dialogue score")
        offers.append(_Dialogue(item, count_tokens(_format_item_block(item, {}) + "\n\n"), score))

    mode = dialogue_mode(ranked.pool_size, len(ranked.positive_ids), len(offers))
    if mode == "off":
        return []
    offers.sort(key=lambda offer: -offer.density)  # Stable in shadow rank order.
    if mode == "all":
        return offers
    dates = [_utc(it.timestamp) for it in old if it.channel in DIALOGUE_CHANNELS and it.user_text]
    if not dates or None in dates:
        return []
    cutoff = max(date for date in dates if date is not None)
    # Reserve two attempts, not two successes. Never promote a substitute on rejection.
    frontier = (
        offer for offer in offers
        if offer.item.item_id in ranked.positive_ids
        and (time := _utc(offer.item.timestamp)) is not None
        and time > cutoff
    )
    return list(islice(frontier, 2))


class _Packed:
    """Apply the same fragment, root and verbatim exclusions as L3, plus correction ordering."""

    def __init__(
        self, view: AuthorizedView, old: tuple[EvidenceItem, ...], candidates: tuple[EvidenceItem, ...]
    ) -> None:
        self.roots: set[str] = set()
        self.coordinates: list[EvidenceItem] = []
        self.words: set[str] = set()
        self.ids: set[str] = set()
        self.newer: dict[str, set[str]] = {}
        for item in old:
            self.add(item)
        for record in view.records:
            for key in record.supersedes_ids:
                self.newer.setdefault(key, set()).add(record.record_id)
        for item in candidates:
            for key in item.supersedes_ids:
                self.newer.setdefault(key, set()).add(item.item_id)

    def add(self, item: EvidenceItem) -> None:
        l3_arbiter._register_packed(item, self.roots, self.coordinates, self.words)
        self.ids.add(item.item_id)

    def blocked(self, item: EvidenceItem, plan: PackingPlan) -> bool:
        key = item.item_id
        return (
            key in self.ids or key in plan.text_overrides
            or l3_arbiter._is_duplicate_of_packed(item, self.roots, self.coordinates, self.words)
            or not set(item.supersedes_ids).isdisjoint(self.ids | self.roots)
            or not self.newer.get(key, set()).issubset(self.roots)
            or (item.metadata.get("status_tag") == "superseded" and key not in self.newer)
        )


def _fold(item: EvidenceItem, observation: CompressionObservation, indices: tuple[int, ...]) -> str:
    text, segments = render_kept_spans(item.assistant_text, observation.spans, indices)
    if not verify_substring_fidelity(item.assistant_text, segments):
        raise ValueError("Sentence source mismatch")
    return f"用户：{item.user_text}\n助手：{text}" if item.user_text else f"助手：{text}"


def _sentences(
    plan: PackingPlan, observations: Mapping[str, CompressionObservation]
) -> list[tuple[float, int, int]]:
    offers = []
    for rank, item in enumerate(plan.p1_primary):
        proposal = observations.get(item.item_id)
        if proposal is None or not item.allow_assistant_compress:
            continue
        kept = set(proposal.kept_indices)
        if (
            "```" in item.assistant_text or "[...]" in item.assistant_text
            or len(proposal.scores) != len(proposal.spans)
            or not all(map(isfinite, proposal.scores))
            or not set(proposal.anchor_indices) <= kept < set(range(len(proposal.spans)))
            or _fold(item, proposal, proposal.kept_indices) != plan.text_overrides.get(item.item_id)
        ):
            continue
        offers.extend((-score, rank, i) for i, score in enumerate(proposal.scores) if i not in kept)
    return sorted(offers)


def _render(view: AuthorizedView, base: RenderReceipt, plan: PackingPlan) -> RenderReceipt:
    trace = base.trace
    return l4_renderer.commit_and_render(
        view, plan, l1_counts=trace.l1_channel_counts, l2_primary_ids=trace.l2_primary_ids,
        l2_dropped=trace.l2_dropped, elapsed_ms=trace.elapsed_ms,
    )


def _denied_ids(result: RenderReceipt) -> set[str]:
    return {key for key, reason in result.plan.dropped_reasons.items() if reason == "commit_gate_revoked"}


class _Revoked(Exception):
    """A previously delivered source failed a live check. Never return the cached base."""

    def __init__(self, denied: set[str]) -> None:
        super().__init__("Live authorization changed")
        self.denied = denied


class _Transaction:
    """Single ledger: the latest accepted L4 bill is the sole balance, including any ellipsis refunds."""

    def __init__(self, view: AuthorizedView, base: RenderReceipt, packed: _Packed) -> None:
        self.view = view
        self.base = self.current = base
        self.packed = packed
        self.cap = min(TOTAL_BUDGET, view.profile.total_budget)
        self.trials = 0
        self.compacted_tokens = base.final_tokens
        self.sentence_tokens = 0

    @property
    def room(self) -> int:
        return self.cap - self.current.final_tokens

    def trial(self, draft: PackingPlan) -> RenderReceipt | None:
        self.trials += 1
        result = _render(self.view, self.base, draft)
        if result.commit_reject_reason:
            denied = _denied_ids(result)
            if denied & self.packed.ids:
                raise _Revoked(denied)
            return None
        return result if result.commit_ok and result.final_tokens <= self.cap else None

    def compact(self, old: tuple[EvidenceItem, ...]) -> None:
        changes = compact_projection(self.base, old)
        if not changes:
            return
        plan = self.base.plan
        overrides = DisplayOverrides(plan.text_overrides, frozenset(changes))
        result = self.trial(replace(plan, text_overrides=overrides))
        if (
            result is not None and result.final_tokens < self.base.final_tokens
            and only_replacements(self.base, result, changes)
        ):
            self.current = result
            self.compacted_tokens = result.final_tokens

    def restore(
        self, offers: list[tuple[float, int, int]], observations: Mapping[str, CompressionObservation]
    ) -> int:
        """Pack-A: extend the original sentence coordinates; stop on the first failure.

        Under Steno 3.4 P2 monotone soft-gating (`STENO_34_P2_MONOTONE=1`), checkpoints
        `self.current` at `_PARTIAL_MAX` (16) so that fitting `17..offers-1` cleanly clamps
        to 16 and returns surplus room to S2 rather than cliff-rolling back the whole packet to 0.
        """
        selected = {key: proposal.kept_indices for key, proposal in observations.items()}
        count = 0
        ckpt_16: RenderReceipt | None = None
        ckpt_16_selected: dict[str, tuple[int, ...]] | None = None
        for _, rank, index in offers:
            if not self.room:
                break
            plan = self.current.plan
            item = plan.p1_primary[rank]
            key = item.item_id
            indices = tuple(sorted((*selected[key], index)))
            overrides = plan.text_overrides
            updated = {**overrides, key: _fold(item, observations[key], indices)}
            if isinstance(overrides, DisplayOverrides):
                updated = DisplayOverrides(updated, overrides.compact_ids, overrides.ts_overrides)
            result = self.trial(replace(plan, text_overrides=updated))
            if result is None or result.text.count("【作答契约】") != 1:
                break
            if not only_replacements(self.current, result, {key: _format_item_block(item, updated)}):
                break
            self.current = result
            selected[key] = indices
            count += 1
            if count == _PARTIAL_MAX:
                ckpt_16 = result
                ckpt_16_selected = dict(selected)
        if (
            _p2_monotone_enabled()
            and ckpt_16 is not None
            and ckpt_16_selected is not None
            and _PARTIAL_MAX < count < len(offers)
            and target_s3_count(count, len(offers)) == _PARTIAL_MAX
        ):
            self.current = ckpt_16
            selected = ckpt_16_selected
            count = _PARTIAL_MAX
        self.sentence_tokens = self.current.final_tokens - self.compacted_tokens
        self._restored_selected: dict[str, set[int]] = {
            k: set(v) for k, v in selected.items()
        }
        return count

    def append(self, offers: list[_Dialogue], pairs: list[tuple[EvidenceItem, EvidenceItem]]) -> int:
        count = 0
        for offer in offers:
            item, plan = offer.item, self.current.plan
            if self.packed.blocked(item, plan) or offer.cost > self.room + _PREFILTER_SLACK:
                continue
            dropped = dict(plan.dropped_reasons)
            dropped.pop(item.item_id, None)
            draft = replace(plan, p1_primary=(*plan.p1_primary, item), dropped_reasons=dropped)
            result = self.trial(draft)
            if (
                result is None or not only_insertion(self.current, result, item)
                or l4_renderer._detect_self_contradictions(draft.p1_primary, self.view.query) != pairs
            ):
                continue
            self.current = result
            self.packed.add(item)
            count += 1
            if count == _MAX_ADDED:
                break
        return count

    def recheck(self, result: RenderReceipt) -> RenderReceipt:
        if self.view.live_auth_checker is None:
            return result
        checked = _render(self.view, self.base, result.plan)
        if checked.commit_reject_reason or not checked.commit_ok:
            if denied := _denied_ids(checked):
                raise _Revoked(denied)
            return checked
        if (
            checked.text != result.text or checked.final_tokens != result.final_tokens
            or checked.trace.delivered_spans != result.trace.delivered_spans
        ):
            raise ValueError("Live commit drift")
        return checked

    def restore_residual_density(
        self,
        offers: list[tuple[float, int, int]],
        observations: Mapping[str, CompressionObservation],
    ) -> int:
        """Strictly monotonic post-S2 residual sentence restoration (3.5.0 downstream_v2).

        Runs AFTER `append()` so dialogue refill is never starved, removes the `offers > 512`
        cliff, and reinvests remaining `compact()` + slack room in rank-weighted density order
        using 2 speculative batch commits followed by up to 4 fine-grained single-sentence fills.
        """
        if not offers or self.room < 4:
            return 0
        selected: dict[str, set[int]] = {}
        prev_selected = getattr(self, "_restored_selected", None)
        for item in self.current.plan.p1_primary:
            prop = observations.get(item.item_id)
            if prop is not None and item.item_id in self.current.plan.text_overrides:
                if prev_selected and item.item_id in prev_selected:
                    selected[item.item_id] = set(prev_selected[item.item_id])
                else:
                    selected[item.item_id] = set(prop.kept_indices)
        if not selected:
            return 0

        ranked_offers: list[tuple[tuple[float, int, int], int, int, int]] = []
        for neg_sc, rank, idx in offers:
            item = self.current.plan.p1_primary[rank]
            key = item.item_id
            if key not in selected or idx in selected[key]:
                continue
            prop = observations[key]
            sc = max(0.05, -neg_sc)
            st_tok = max(1, count_tokens(prop.spans[idx].text))
            density = (sc + 0.25 / (1.0 + rank / 4.0)) / (max(4, st_tok) ** 0.65)
            ranked_offers.append(((-density, rank, idx), rank, idx, st_tok))
        ranked_offers.sort(key=lambda x: x[0])

        pre_tok = self.current.final_tokens
        restored = 0
        picked_set: set[tuple[int, int]] = set()

        # Up to 2 speculative batch commits (minimizes L4 render trials while filling >95% of slack)
        for safety_margin in (6, 2):
            if self.room < 6:
                break
            est_room = self.room
            batch_picks: dict[str, list[int]] = {}
            batch_pairs: list[tuple[int, int]] = []
            used_est = 0
            for _prio, rank, idx, st_tok in ranked_offers:
                if (rank, idx) in picked_set:
                    continue
                if st_tok + 1 <= est_room - used_est - safety_margin:
                    key = self.current.plan.p1_primary[rank].item_id
                    batch_picks.setdefault(key, []).append(idx)
                    batch_pairs.append((rank, idx))
                    used_est += st_tok
                    if est_room - used_est < 6:
                        break
            if not batch_picks:
                continue
            plan = self.current.plan
            overrides = plan.text_overrides
            updated: dict[str, str] | DisplayOverrides = dict(overrides)
            repl_map: dict[str, str] = {}
            for item in plan.p1_primary:
                k = item.item_id
                if k in batch_picks:
                    new_idx = tuple(sorted(selected[k] | set(batch_picks[k])))
                    updated[k] = _fold(item, observations[k], new_idx)
                    repl_map[k] = _format_item_block(item, updated)
            if isinstance(overrides, DisplayOverrides):
                updated = DisplayOverrides(updated, overrides.compact_ids, overrides.ts_overrides)
            result = self.trial(replace(plan, text_overrides=updated))
            if (
                result is not None
                and result.text.count("【作答契约】") == 1
                and only_replacements(self.current, result, repl_map)
            ):
                self.current = result
                for k, idxs in batch_picks.items():
                    selected[k].update(idxs)
                    restored += len(idxs)
                picked_set.update(batch_pairs)
            else:
                break

        # Fine-grained top-up (bounded to at most 4 consecutive misses for low latency)
        consecutive_skip = 0
        for _prio, rank, idx, st_tok in ranked_offers:
            if self.room < 4 or consecutive_skip >= 4:
                break
            if (rank, idx) in picked_set or st_tok > self.room + 6:
                continue
            plan = self.current.plan
            item = plan.p1_primary[rank]
            key = item.item_id
            new_idx = tuple(sorted(selected[key] | {idx}))
            overrides = plan.text_overrides
            updated = {**overrides, key: _fold(item, observations[key], new_idx)}
            if isinstance(overrides, DisplayOverrides):
                updated = DisplayOverrides(updated, overrides.compact_ids, overrides.ts_overrides)
            result = self.trial(replace(plan, text_overrides=updated))
            if (
                result is None
                or result.text.count("【作答契约】") != 1
                or not only_replacements(self.current, result, {key: _format_item_block(item, updated)})
            ):
                consecutive_skip += 1
                continue
            self.current = result
            selected[key].add(idx)
            picked_set.add((rank, idx))
            restored += 1
            consecutive_skip = 0

        self.sentence_tokens += self.current.final_tokens - pre_tok
        self._restored_selected = selected
        return restored

    def settle(self, restored: int, offered: int, added: int, *, bypass_s3_cliff: bool = False) -> RenderReceipt:
        # The gate evaluates the finished transaction. Rollback is a fresh
        # authorization of the base, never a second draw on compact_room.
        if not restored and not added:
            return self.recheck(self.base)
        result = self.recheck(self.current)
        if not result.commit_ok or result.commit_reject_reason:
            return result
        if not bypass_s3_cliff and not approve_sentences(restored, offered):
            return self.recheck(self.base)

        # Charge original room first. A shorter run of ellipses can refund
        # tokens, so derive the split from exact bills, never summed estimates.
        original_room = self.cap - self.base.final_tokens
        saved = self.base.final_tokens - self.compacted_tokens
        spent = result.final_tokens - self.compacted_tokens
        used = max(0, spent - original_room)
        sentence_share = min(used, max(0, self.sentence_tokens - original_room))
        dialogue_share = used - sentence_share
        unspent = saved - sentence_share - dialogue_share
        if unspent < 0 or self.room != unspent + max(0, original_room - spent):
            raise ValueError("Unbalanced refill ledger")
        ledger = result.plan.ledger
        final = replace(
            ledger,
            final_tokens=result.final_tokens,
            dry_run_calls=ledger.dry_run_calls + self.trials,
            saved_by_compression=max(0, ledger.saved_by_compression - max(0, self.sentence_tokens)),
        )
        return replace(result, plan=replace(result.plan, ledger=final))


@observed(Stage.REFILL)
def refill(
    view: AuthorizedView,
    base: RenderReceipt,
    *,
    ranked: RankedCandidates,
    eligible: frozenset[str],
    observations: Mapping[str, CompressionObservation],
) -> RenderReceipt:
    """Try one balanced transaction; no new retrieval, vector encoding, or L3 allocation."""
    if (
        not base.commit_ok or base.commit_reject_reason or not base.text
        or base.trace.request_id != view.request_id or not view.profile.include_contract
        or not base.text.endswith(l4_renderer.ANTI_FABRICATION_CONTRACT)
        or base.final_tokens > min(TOTAL_BUDGET, view.profile.total_budget)
    ):
        return base
    encoder = l4_renderer._get_cl100k_encoder()
    if encoder is None or encoder.name != "cl100k_base":
        return base
    old = delivered_items(base)
    if old is None:
        return base
    delivered = {item.span.root_id for item in old}
    candidates = tuple(item for item in ranked.items if item.span.root_id not in delivered)
    packed = _Packed(view, old, candidates)
    dialogues = _dialogues(view, old, candidates, ranked, eligible)
    pairs = l4_renderer._detect_self_contradictions(base.plan.p1_primary, view.query)
    # A frame omitted by L4 for lack of space cannot be reintroduced as a side effect of S3.
    frame_overflow = pairs and base.final_tokens == base.plan.ledger.final_tokens
    sentences = [] if frame_overflow else _sentences(base.plan, observations)
    transaction = _Transaction(view, base, packed)
    try:
        if base.final_tokens >= _COMPACT_MIN and (
            sentences or any(not packed.blocked(offer.item, base.plan) for offer in dialogues)
        ):
            transaction.compact(old)
        if (
            is_downstream_v2_enabled() and len(sentences) > _PARTIAL_DENOM * _PARTIAL_MAX
        ) or (
            _p2_slim_enabled()
            and dialogues
            and not _is_doc_qa_packet(base.plan.p1_primary)
        ):
            # Cliff regime (offers > 512) or opt-in P2 slim: preserve S2 dialogue refill first so
            # ordinary assistant sentence re-expansion does not crowd out missed dialogue turns,
            # then monotonically reinvest residual slack in rank-weighted sentence density order.
            added = transaction.append(dialogues, pairs)
            restored = transaction.restore_residual_density(sentences, observations)
            return transaction.settle(restored, len(sentences), added, bypass_s3_cliff=True)
        restored = transaction.restore(sentences, observations)
        added = transaction.append(dialogues, pairs)
        return transaction.settle(restored, len(sentences), added)
    except _Revoked as error:
        # Latch denials even if a later callback would return True again.
        roots = {item.span.root_id for item in old if item.item_id in error.denied}
        checker = view.live_auth_checker

        def allowed(root: str, path: str, version: str) -> bool:
            return root not in roots and checker is not None and checker(root, path, version)

        return _render(replace(view, live_auth_checker=allowed), base, base.plan)


def _drop_from_overrides(overrides: Mapping[str, str], victim_id: str) -> Mapping[str, str]:
    new_dict = {k: v for k, v in overrides.items() if k != victim_id}
    if isinstance(overrides, DisplayOverrides):
        new_compact = overrides.compact_ids - {victim_id}
        new_ts = {k: v for k, v in overrides.ts_overrides.items() if k != victim_id}
        return DisplayOverrides(new_dict, new_compact, new_ts)
    return new_dict


_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T ]|$)")
_EXACT_MIDNIGHT_Z_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T00:00:00Z$")
_EXACT_MIDNIGHT_PLUS00_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T00:00:00\+00:00$")
_EXACT_MIN_TZ_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}):00(Z|[+-]\d{2}:\d{2})$")


def _extract_iso_date(ts: str | None) -> str | None:
    if not isinstance(ts, str) or not ts:
        return None
    m = _ISO_DATE_PREFIX_RE.match(ts)
    return m.group(1) if m else None


def _sanitize_ts_overrides_for_s1_v2(
    existing_dialogue: Sequence[EvidenceItem],
    last_item: EvidenceItem,
    overrides: Mapping[str, str],
) -> Mapping[str, str]:
    """Revert unsafe L1A/L1B timestamp shorthand overrides when S1_v2 inserts `last-1`.

    When `rc1_postpack` applied timestamp compaction (`ts_overrides` non-empty) over a
    same-day dialogue packet and `S1_v2` appends a cross-day `last-1`—or when `last-1`
    breaks package-wide L1A/L1B bijective decoding invariants (format/timezone/anchor)—
    drop `ts_overrides` back to canonical full timestamps while preserving `compact_ids`.
    """
    if not isinstance(overrides, DisplayOverrides) or not overrides.ts_overrides:
        return overrides

    existing_dates = {
        d for it in existing_dialogue if (d := _extract_iso_date(it.timestamp)) is not None
    }
    last_date = _extract_iso_date(last_item.timestamp)
    if len(existing_dates) == 1 and last_date not in existing_dates:
        return DisplayOverrides(dict(overrides), overrides.compact_ids, {})

    all_dlg = (*existing_dialogue, last_item)
    ts_list = [it.timestamp for it in all_dlg if isinstance(it.timestamp, str) and it.timestamp]
    if len(ts_list) != len(all_dlg):
        return DisplayOverrides(dict(overrides), overrides.compact_ids, {})

    if all(_EXACT_MIDNIGHT_Z_RE.match(t) for t in ts_list) or all(
        _EXACT_MIDNIGHT_PLUS00_RE.match(t) for t in ts_list
    ):
        return overrides

    tzs: set[str] = set()
    for t in ts_list:
        m = _EXACT_MIN_TZ_RE.match(t)
        if not m:
            return DisplayOverrides(dict(overrides), overrides.compact_ids, {})
        tzs.add(m.group(3))
    if len(tzs) == 1 and all_dlg:
        anchor = min(
            all_dlg,
            key=lambda x: (x.timestamp or "", x.turn if x.turn is not None else 0, x.item_id),
        )
        if anchor.item_id not in overrides.ts_overrides:
            return overrides

    return DisplayOverrides(dict(overrides), overrides.compact_ids, {})


@observed(Stage.S1)
def apply_s1_v2_post_refill(
    view: AuthorizedView,
    rec: RenderReceipt,
    adj: AdjudicationPlan,
) -> RenderReceipt:
    """S1_v2 fail-safe post-postpack floor for the latest L0-authorized turn (`last-1`).

    Runs strictly AFTER `balanced_refill.refill` and `rc1_postpack.apply_rc1_postpack`
    (so neither `balanced_refill` nor `rc1_postpack`'s frontier `cutoff` is prematurely
    pinned by `last-1`). Reverts unsafe `ts_overrides` when inserting a cross-day or
    format-incompatible `last-1` to preserve L1A/L1B bijective decoding.
    Never evicts Top-`max_primary` (dedup18) or multi-query `_mq_head_tier` items; fails closed.
    """
    if not rec.commit_ok or rec.commit_reject_reason or not rec.text:
        return rec
    last_item = adj.ranking_notes.get("_s1_v2_last_item") if isinstance(adj.ranking_notes, Mapping) else None
    if last_item is None or len(adj.primary_items) <= view.profile.max_primary:
        return rec

    plan = rec.plan
    all_packed = (
        *plan.p1_primary,
        *plan.p1_anchored,
        *plan.p2_verbatim,
        *plan.p2_events,
        *plan.p2_broad,
        *plan.p3_neighbors,
        *plan.p3_recent,
    )
    if any(it.span.root_id == last_item.span.root_id for it in all_packed):
        return rec

    other_dialogue = tuple(
        it
        for it in (
            *plan.p1_anchored,
            *plan.p2_verbatim,
            *plan.p2_events,
            *plan.p2_broad,
            *plan.p3_neighbors,
            *plan.p3_recent,
        )
        if it.channel in DIALOGUE_CHANNELS
    )
    budget = int(view.profile.total_budget)

    def _try_commit(
        cand_p1: tuple[EvidenceItem, ...],
        cand_ovr: Mapping[str, str],
        cand_drop: dict[str, str],
    ) -> RenderReceipt | None:
        draft = replace(plan, p1_primary=cand_p1, text_overrides=cand_ovr, dropped_reasons=cand_drop)
        out = l4_renderer.commit_and_render(
            view,
            draft,
            l1_counts=rec.trace.l1_channel_counts,
            l2_primary_ids=rec.trace.l2_primary_ids,
            l2_dropped=rec.trace.l2_dropped,
            elapsed_ms=rec.trace.elapsed_ms,
        )
        contract_ok = (not view.profile.include_contract) or (out.text.count("【作答契约】") == 1)
        if out.commit_ok and not out.commit_reject_reason and out.final_tokens <= budget and contract_ok:
            return out
        return None

    def _safe_ovr(cur_p1: Sequence[EvidenceItem], cur_ovr: Mapping[str, str]) -> Mapping[str, str]:
        existing_dlg = tuple(it for it in cur_p1 if it.channel in DIALOGUE_CHANNELS) + other_dialogue
        return _sanitize_ts_overrides_for_s1_v2(existing_dlg, last_item, cur_ovr)

    cand_p1 = list(plan.p1_primary)
    cand_ovr: Mapping[str, str] = plan.text_overrides
    cand_drop = dict(plan.dropped_reasons)
    cand_drop.pop(last_item.item_id, None)

    # Attempt 0: append into spare post-refill slack (0 evictions)
    out0 = _try_commit((*cand_p1, last_item), _safe_ovr(cand_p1, cand_ovr), cand_drop)
    if out0 is not None:
        return out0

    # Attempt 1..3: swap lowest-rank UNPROTECTED tail items (strictly index >= max_primary & not _mq_head_tier)
    min_protected = int(view.profile.max_primary)
    evicted = 0
    while evicted < 3 and len(cand_p1) > min_protected:
        victim_idx = None
        for idx in range(len(cand_p1) - 1, min_protected - 1, -1):
            if not cand_p1[idx].metadata.get("_mq_head_tier"):
                victim_idx = idx
                break
        if victim_idx is None:
            break
        victim = cand_p1.pop(victim_idx)
        cand_ovr = _drop_from_overrides(cand_ovr, victim.item_id)
        cand_drop[victim.item_id] = "s1_recency_floor_evicted"
        evicted += 1
        out_k = _try_commit((*cand_p1, last_item), _safe_ovr(cand_p1, cand_ovr), cand_drop)
        if out_k is not None:
            return out_k

    return rec
