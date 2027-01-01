"""Request-local due retrieval over a store-scoped, authorized snapshot."""

from __future__ import annotations

import os
import re
from dataclasses import replace
from datetime import date, datetime, time, tzinfo
from threading import Lock
from typing import Any, Iterable, Mapping

from .clockwork_gate import ClockGate
from .contracts import AuthorizedRecord, AuthorizedView
from .due_time_index import DueRowParser, DueTimeIndex, apply_due_time_boost
from .p1_context import calendar_bind_enabled


def due_enabled() -> bool:
    return os.getenv("STENO_DUE_INDEX_ENABLED", "1").strip().lower() not in {"0", "false", "off", "no"}


def daily_date(path: str, daily_dir: str) -> date | None:
    """Only a canonical calendar journal has a day; never infer it from mtime or a prose date."""
    prefix = daily_dir.replace("\\", "/").rstrip("/") + "/"
    if not path.startswith(prefix):
        return None
    match = re.fullmatch(r"(\d{4}-\d{2}-\d{2})(?:/[^/]+)?\.md", path[len(prefix):], re.I)
    if match:
        try:
            return date.fromisoformat(match[1])
        except ValueError:
            pass
    return None


def _local_stamp(timestamp: str | None, path: str, zone: tzinfo | None, daily_dir: str) -> datetime | None:
    if timestamp:
        try:
            stamp = datetime.fromisoformat(timestamp)
            if stamp.utcoffset() is None:
                return None
            return stamp.astimezone(zone)
        except (TypeError, ValueError, OverflowError):
            return None
    day = daily_date(path, daily_dir)
    return datetime.combine(day, time.min, tzinfo=zone) if day else None


def _row(
    rec: AuthorizedRecord,
    now: datetime,
    daily_dir: str,
    parent_turns: frozenset[tuple[str, int]] | set[tuple[str, int]] = frozenset(),
):
    if rec.is_daily_index or rec.extra.get("_uncertain_timestamp"):
        return None
    timestamp = None if rec.extra.get("_path_date") else rec.timestamp
    if timestamp:
        # A multi-instant transcript does not prove when an individual utterance occurred.
        if rec.known_at and rec.known_at != timestamp and not rec.extra.get("_note_body"):
            return None
    elif rec.known_at or rec.user_text or rec.assistant_text:
        return None
    stamp = _local_stamp(timestamp, rec.path, now.tzinfo, daily_dir)
    if stamp is None or stamp > now or stamp.year in (1, 9999):
        return None
    raw_sturn = rec.extra.get("source_turn")
    source_turn = int(raw_sturn) if isinstance(raw_sturn, int) and not isinstance(raw_sturn, bool) else None
    invalidation_only = bool(
        parent_turns
        and rec.extra.get("_note_body")
        and not rec.user_text
        and source_turn is not None
        and (rec.session_id or "", source_turn) in parent_turns
    )
    return dict(
        id=rec.record_id,
        path=rec.path,
        session_id=rec.session_id,
        timestamp=stamp.isoformat(),
        turn=rec.turn,
        start_line=rec.start_line,
        source_turn=source_turn,
        invalidation_only=invalidation_only,
        date_only=not timestamp,
        user=rec.user_text,
        assistant=rec.assistant_text,
        text=rec.raw_text,
        supersedes_ids=rec.supersedes_ids,
        five4_target=rec.extra.get("five4_target"),
        five4_op=rec.extra.get("five4_op"),
    )


class DueSnapshotCache:
    """One immutable index per store. Rebuild when *visible* inputs change, not per query."""

    def __init__(self):
        self._lock = Lock()
        self._key = None
        self._index = None
        self._parser = DueRowParser()

    def prepare(self, raw_records: Iterable[Mapping[str, Any]], zone: tzinfo, daily_dir: str) -> None:
        """Warm pure row analysis only. No membership, time cutoff, or invalidation is decided here."""
        bind_calendar = calendar_bind_enabled()
        for rec in raw_records:
            extra = rec.get("extra") or {}
            timestamp = None if extra.get("_path_date") else rec.get("timestamp")
            stamp = _local_stamp(timestamp, str(rec.get("path") or ""), zone, daily_dir)
            if stamp is None:
                continue
            with self._lock:
                self._parser.prepare(
                    {
                        "timestamp": stamp.isoformat(),
                        "date_only": not timestamp,
                        "user": rec.get("user"),
                        "assistant": rec.get("assistant"),
                        "text": rec.get("text"),
                        "supersedes_ids": rec.get("supersedes_ids"),
                        "five4_target": extra.get("five4_target") or rec.get("five4_target"),
                        "five4_op": extra.get("five4_op") or rec.get("five4_op"),
                    },
                    bind_calendar=bind_calendar,
                )

    def get(self, view: AuthorizedView, now: datetime, daily_dir: str) -> DueTimeIndex:
        bind_calendar = calendar_bind_enabled()
        key = (
            bind_calendar,
            view.domain,
            view.auth_version,
            view.allowed_paths,
            view.scoped_filter_active,
            view.cutoff_turn,
            view.revoked_ids,
            daily_dir,
            now.date(),
            now.tzinfo,
            now.utcoffset(),
            # L0 has already applied the exact instant. Direct callers can pass a different cutoff.
            None if now == view.now else now.isoformat(),
            tuple(
                (
                    r.record_id,
                    r.source_version,
                    r.is_daily_index,
                    r.user_text,
                    r.assistant_text,
                    r.raw_text,
                    r.timestamp,
                    r.known_at,
                    r.path,
                    r.session_id,
                    r.turn,
                    r.start_line,
                    r.extra.get("source_turn"),
                    r.extra.get("_uncertain_timestamp"),
                    r.extra.get("_path_date"),
                    r.extra.get("_note_body"),
                    r.supersedes_ids,
                    r.extra.get("five4_target"),
                    r.extra.get("five4_op"),
                )
                for r in view.records
            ),
        )
        with self._lock:
            if self._key != key:
                parent_turns = {
                    (rec.session_id or "", rec.turn)
                    for rec in view.records
                    if rec.user_text and not rec.extra.get("_note_body") and rec.turn is not None
                }
                rows = [
                    row
                    for rec in view.records
                    if (row := _row(rec, now, daily_dir, parent_turns)) is not None
                ]
                index = DueTimeIndex()
                index.ingest_records(rows, parser=self._parser, bind_calendar=bind_calendar)
                self._index = index
                self._key = key
            return self._index


class DueRequest:
    """Only q0 gets the original date boost; never mutate cached evidence or other query scores."""

    def __init__(self, cache: DueSnapshotCache, now: datetime, daily_dir: str):
        self.cache = cache
        self.now = now
        self.daily_dir = daily_dir
        self.hits: set[str] = set()
        self.invalidated_ids: frozenset[str] = frozenset()
        self.reserved_clues: dict[str, str] = {}

    def apply(
        self,
        view: AuthorizedView,
        query: str,
        scores: Mapping[str, float] | None,
        statuses,
        *,
        v4_idx: Any = None,
    ):
        self.hits.clear()
        self.invalidated_ids = frozenset()
        self.reserved_clues = {}
        if not view.records or self.now.year in (1, 9999):
            return view, scores
        index = self.cache.get(view, self.now, self.daily_dir)
        # Clockwork must respect the same snapshot even if no positive due hits remain.
        self.invalidated_ids = index.invalidated_ids
        excluded = frozenset(rid for rid, st in (statuses or {}).items() if st in ("cancelled", "superseded"))
        gate = ClockGate.create(query, self.now, view.records)
        if gate and gate.arm == "full":
            excluded = excluded.union(rid for rid, status in (statuses or {}).items()
                                      if status in {"completed", "revoked", "withdrawn"})
        from ..nextgen_v12.unified_recall import is_unified_index_enabled
        from .five4_engine import is_distress_or_venting
        from .v4_index import (
            MAX_COMBINED_DUE_HITS,
            apply_v4_due_incremental,
            arbitrate_due_reserved_clues,
            build_v4_event_index,
            v4_due_index_enabled,
            v4_due_shield_enabled,
        )

        bypass_due = is_unified_index_enabled()
        eff_v4_idx = (
            (v4_idx if v4_idx is not None else build_v4_event_index(view, now_dt=self.now))
            if v4_due_index_enabled()
            else None
        )
        if eff_v4_idx is not None and eff_v4_idx.retracted_ids:
            self.invalidated_ids = self.invalidated_ids | eff_v4_idx.retracted_ids
            excluded = excluded | eff_v4_idx.retracted_ids

        shield_on = v4_due_shield_enabled()
        note_body_ids = (
            frozenset(r.record_id for r in view.records if r.extra.get("_note_body"))
            if shield_on
            else frozenset()
        )
        native_excluded = (
            excluded | (eff_v4_idx.other_day_due_ids if eff_v4_idx is not None else frozenset()) | note_body_ids
            if shield_on
            else excluded
        )

        if bypass_due:
            # Strict T4B bypass contract: inherit distress/venting & ClockGate.muted gates,
            # evaluate native and v4 independently on the same frozen snapshot (zero cascaded peak),
            # and merge via order-independent arbiter `f(A, B) == f(B, A)`.
            if is_distress_or_venting(query or "") or (gate is not None and gate.muted):
                return view, scores
            _, native_clues = apply_due_time_boost(
                index,
                query,
                self.now,
                scores or {},
                exclude_ids=native_excluded,
                gate=gate,
                bypass_score_overwrite=True,
            )
            v4_clues: dict[str, str] = {}
            if eff_v4_idx is not None:
                _, v4_clues, _ = apply_v4_due_incremental(
                    eff_v4_idx,
                    query=query,
                    base_scores=scores,
                    ranked={},
                    clues={},
                    exclude_ids=excluded,
                    gate=gate,
                    bypass_score_overwrite=True,
                )
            due_lim = gate.limit if (gate is not None and gate.arm == "full") else MAX_COMBINED_DUE_HITS
            unified_clues = arbitrate_due_reserved_clues(
                native_clues,
                v4_clues,
                view=view,
                v4_idx=eff_v4_idx,
                exclude_ids=excluded,
                limit=due_lim,
            )
            if not unified_clues:
                return view, scores
            hit_ids = set(unified_clues.keys())
            self.hits = hit_ids
            self.reserved_clues = dict(unified_clues)
            records = tuple(
                replace(
                    r,
                    extra={
                        **r.extra,
                        "date_clue_text": unified_clues.get(r.record_id, r.extra.get("date_clue_text", "")),
                        "_due_hit": True,
                    },
                )
                if r.record_id in hit_ids else r for r in view.records
            )
            return replace(view, records=records), scores

        ranked, clues = apply_due_time_boost(
            index,
            query,
            self.now,
            scores or {},
            exclude_ids=native_excluded,
            gate=gate,
            bypass_score_overwrite=False,
        )
        aux_hits: set[str] = set()
        if eff_v4_idx is not None:
            ranked, clues, aux_hits = apply_v4_due_incremental(
                eff_v4_idx,
                query=query,
                base_scores=scores,
                ranked=ranked,
                clues=clues,
                exclude_ids=excluded,
                gate=gate,
                bypass_score_overwrite=False,
            )
        if not clues and not aux_hits:
            return view, scores
        hit_ids = set(clues) | aux_hits
        self.hits = hit_ids
        records = tuple(
            replace(
                r,
                extra={
                    **r.extra,
                    "date_clue_text": clues.get(r.record_id, r.extra.get("date_clue_text", "")),
                    "_due_hit": True,
                },
            )
            if r.record_id in hit_ids else r for r in view.records
        )
        return replace(view, records=records), ranked
