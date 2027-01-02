"""Steno 3.5.3 Write-10 v4 0-LLM Deterministic Read-Side Engine (all switches default OFF = 0).

Implements three strictly opt-in, zero-diff-when-off capabilities aligned with the
Write-10 v4 lightly-structured schema (`ev`, `due: {d, s, prev}`, `fc`, `ot`, `schema_version`):

1. Zero-loss v4 metadata passthrough (active when any of STENO_353_STAGE1_BUGFIX,
   STENO_353_V4_DUE_INDEX, or STENO_353_V4_EVENT_BRIDGE is enabled):
   - Cleanly carries `ev`, `due`, `fc`, `ot`, `schema_version` across
     `reme_adapter.py -> l0_auth.py -> l1_channels.py`, with 100% backward compatibility for v3.
2. STENO_353_V4_DUE_INDEX=1 (default 0) — Strict Incremental + Precise Retraction Due Engine:
   - Never replaces or deletes valid native `apply_due_time_boost` hits.
   - Never applies lexical topic-overlap hard filtering that would break proactive greetings.
   - Never attaches a custom C-position banner (uses standard light clue format).
   - Strictly filters every note by `known_at <= now`, `timestamp <= now`, and
     `publish_seq <= cutoff_turn` before building per-`ev` latest state:
     * Precise activation: latest `due.s in ("active", "rescheduled")` & `due.d == today_iso`
       incrementally boosts resolved real user dialogue `ot` turns (`peak + 0.30`, max 3 distinct
       `ev` per day, skipping any `ev` already hit natively).
     * Precise retraction: latest `due.s in ("cancelled", "done")` or rescheduled away from
       `today_iso` (`due.prev == today_iso` or prior `due.d == today_iso` with `due.d != today_iso`)
       retracts all historical turns & notes of that `ev` from both `DueTimeIndex` and `ClockGate`.
3. STENO_353_V4_EVENT_BRIDGE=1 (default 0) — Zero-Churn Same-`ev` Closure + GBDT v4 Features:
   - If L2 Top-6 selects an older turn of some `ev`, and a causally visible update/reschedule/cancel
     (`op in ("edit", "replace", "cancel", ...)` with strictly later `ot`) exists for that `ev`,
     gently promotes the latest source turn into `#7..#10` (max 2 per query, Top-6 untouched,
     zero global reshuffling).
   - Anchors multi-turn `ot` pointers onto real dialogue turns and exposes standardized v4 runtime
     features in `EvidenceItem.metadata` (`v4_ev`, `v4_fc`, `v4_due_active_today`,
     `v4_due_retracted`, `v4_is_latest_ev_state`, `v4_same_ev_as_top3`) for Route A+B GBDT ranking.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime
import os
import re
from typing import Any, Mapping, Sequence

from .contracts import (
    AuthorizedRecord,
    AuthorizedView,
    ChannelKind,
    EvidenceItem,
)
from .l0_auth import normalize_path, parse_iso_timestamp
from .stage1_guards import stage1_bugfix_enabled

ENV_V4_DUE_INDEX = "STENO_353_V4_DUE_INDEX"
ENV_V4_EVENT_BRIDGE = "STENO_353_V4_EVENT_BRIDGE"
ENV_V4_DUE_SHIELD = "STENO_354_DUE_V4_SHIELD"
ENV_V4_DUE_FULL_CHAIN = "STENO_354_V4_DUE_FULL_CHAIN"
ENV_V4_BIDIR_BRIDGE = "STENO_354_V4_BIDIR_BRIDGE"

V4_FACET_ENUM: frozenset[str] = frozenset({"due", "pref", "rule", "fact", "rel", "log"})
V4_DUE_STATUS_ENUM: frozenset[str] = frozenset({"active", "rescheduled", "cancelled", "done"})

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_CANCEL_OPS = frozenset({"cancel", "drop", "retract", "delete", "revoke"})
_CANCEL_STATUSES = frozenset({"cancelled", "canceled", "dropped", "done", "completed", "revoked"})
_BRIDGE_UPDATE_OPS = frozenset({"edit", "replace", "cancel", "retract", "drop", "update"})

MAX_V4_DUE_EVENTS_PER_DAY = 1
MAX_V4_DUE_TURNS_PER_EVENT = 1
MAX_COMBINED_DUE_HITS = 3
MIN_V4_DUE_LEAD_DAYS = 2
MAX_V4_DUE_LEAD_DAYS = 400
V4_DUE_INCREMENTAL_BOOST = 0.30

MAX_V4_BRIDGE_ITEMS = 2
V4_BRIDGE_PROTECT_HEAD = 6
V4_BRIDGE_SLOT_LIMIT = 10


def _is_env_on(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in _TRUTHY


def v4_due_index_enabled() -> bool:
    return _is_env_on(ENV_V4_DUE_INDEX)


def v4_event_bridge_enabled() -> bool:
    return _is_env_on(ENV_V4_EVENT_BRIDGE)


def v4_due_shield_enabled() -> bool:
    """Opt-in Track 2 shield (default OFF = 0): blocks legacy DueTimeIndex false alarms on
    turns whose v4 `due` events exclusively point to OTHER days, forbids note-ID fallback in
    high-precision due slots, and pairs latest_due + earliest commitment turn (max 2 turns/ev).
    """
    return _is_env_on(ENV_V4_DUE_SHIELD)


def v4_due_full_chain_enabled() -> bool:
    """Opt-in 3.5.4 Switch S2 (default OFF = 0): strictly for ALREADY-PASSED high-precision
    v4 due-today activations (zero extra false alarms), deliver up to 3 real dialogue turns
    (latest + earliest + middle) of the event chain instead of truncating to 1 turn.
    """
    return _is_env_on(ENV_V4_DUE_FULL_CHAIN)


def v4_bidir_bridge_enabled() -> bool:
    """Opt-in 3.5.4 Switch S3 (default OFF = 0): compact bidirectional same-ev closure
    (2 <= ev turns <= 5), also pulling the earliest origin turn when Top-4 hits a later update.
    """
    return _is_env_on(ENV_V4_BIDIR_BRIDGE)


def v4_metadata_passthrough_enabled() -> bool:
    return stage1_bugfix_enabled() or v4_due_index_enabled() or v4_event_bridge_enabled()


# ---------------------------------------------------------------------------
# Field Coercion & Zero-Loss Extraction (v3 Backward-Compatible)
# ---------------------------------------------------------------------------

def _coerce_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            return int(s)
    return None


def _coerce_str(val: Any) -> str | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        return s if s else None
    return None


def _validate_iso_date(val: Any) -> str | None:
    if type(val) is not str or not _ISO_DATE_RE.match(val):
        return None
    try:
        date.fromisoformat(val)
    except ValueError:
        return None
    return val


def normalize_v4_ev(raw: Any) -> str | None:
    s = _coerce_str(raw)
    if not s:
        return None
    return s.lower()


def normalize_v4_fc(raw: Any) -> str | None:
    s = _coerce_str(raw)
    if not s:
        return None
    low = s.lower()
    return low if low in V4_FACET_ENUM else None


def normalize_v4_due(raw: Any) -> dict[str, str] | None:
    if not isinstance(raw, Mapping):
        return None
    d_val = _validate_iso_date(raw.get("d"))
    s_raw = _coerce_str(raw.get("s"))
    if not d_val or not s_raw:
        return None
    s_val = s_raw.lower()
    if s_val not in V4_DUE_STATUS_ENUM:
        return None
    out: dict[str, str] = {"d": d_val, "s": s_val}
    prev_val = _validate_iso_date(raw.get("prev"))
    if prev_val and prev_val != d_val:
        out["prev"] = prev_val
    return out


def normalize_v4_ot(raw: Any) -> tuple[int, ...]:
    if raw is None or isinstance(raw, bool):
        return ()
    if isinstance(raw, int):
        return (raw,)
    if isinstance(raw, (list, tuple, set)):
        vals: list[int] = []
        for x in raw:
            iv = _coerce_int(x)
            if iv is not None:
                vals.append(iv)
        if vals:
            return tuple(sorted(set(vals)))
    return ()


def extract_v4_fields(*mappings: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract normalized Write-10 v4 fields (`ev`, `due`, `fc`, `ot`, `schema_version`).

    Returns only fields that are validly present so v3 records produce `{}` with
    zero spurious keys and graceful `None` / empty fallbacks.
    """
    out: dict[str, Any] = {}

    for m in mappings:
        if not isinstance(m, Mapping):
            continue
        if "ev" not in out:
            ev = normalize_v4_ev(m.get("ev") if m.get("ev") is not None else m.get("v4_ev"))
            if ev is not None:
                out["ev"] = ev
        if "due" not in out:
            due = normalize_v4_due(m.get("due"))
            if due is not None:
                out["due"] = due
        if "fc" not in out:
            fc = normalize_v4_fc(m.get("fc"))
            if fc is not None:
                out["fc"] = fc
        if "ot" not in out:
            ot = normalize_v4_ot(m.get("ot"))
            if ot:
                out["ot"] = ot
        if "schema_version" not in out:
            sv = _coerce_str(m.get("schema_version"))
            if sv is not None:
                out["schema_version"] = sv

    if "ot" in out and out["ot"]:
        # Ensure origin_turn fallback is always aligned with ot[-1] if caller omitted it
        out.setdefault("origin_turn", out["ot"][-1])

    return out


# ---------------------------------------------------------------------------
# Causal v4 Event & Due State Machine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _V4NoteEntry:
    rec: AuthorizedRecord
    ev: str
    due: dict[str, str] | None
    fc: str | None
    ot: tuple[int, ...]
    publish_seq: int
    max_ot: int
    op: str
    status: str
    resolved_user_rids: tuple[str, ...]
    all_linked_rids: tuple[str, ...]


@dataclass(frozen=True)
class V4DueActivation:
    ev: str
    due_date: str
    due_status: str
    target_rids: tuple[str, ...]
    clue_text: str
    publish_seq: int
    max_ot: int
    note_record_id: str
    all_ev_rids: frozenset[str]


@dataclass(frozen=True)
class V4EventState:
    ev: str
    fc: str | None
    latest_note: _V4NoteEntry
    latest_due_note: _V4NoteEntry | None
    active_today: bool
    retracted_today: bool
    all_ev_rids: frozenset[str]
    latest_state_rids: frozenset[str]
    active_today_rids: frozenset[str]
    bridge_target_rid: str | None
    bridge_max_ot: int
    bridge_is_update: bool


@dataclass(frozen=True)
class V4EventIndex:
    today_iso: str
    states_by_ev: Mapping[str, V4EventState]
    rid_to_evs: Mapping[str, tuple[str, ...]]
    rid_primary_ev: Mapping[str, str]
    rid_primary_fc: Mapping[str, str | None]
    retracted_ids: frozenset[str]
    active_today_activations: tuple[V4DueActivation, ...]
    active_today_target_ids: frozenset[str]
    latest_state_target_ids: frozenset[str]
    dialogue_records_by_id: Mapping[str, AuthorizedRecord]
    other_day_due_ids: frozenset[str] = frozenset()


def _is_causally_visible(
    rec: AuthorizedRecord,
    clock: datetime,
    cutoff_turn: int | None,
    *,
    is_note: bool,
) -> bool:
    if rec.timestamp:
        ts_dt = parse_iso_timestamp(rec.timestamp)
        if ts_dt is not None and ts_dt > clock:
            return False
    if rec.known_at:
        kn_dt = parse_iso_timestamp(rec.known_at)
        if kn_dt is None or kn_dt > clock:
            return False
    if cutoff_turn is not None:
        if is_note:
            pub_seq = _coerce_int(rec.extra.get("publish_seq"))
            if pub_seq is None:
                pub_seq = _coerce_int(rec.extra.get("source_turn"))
            if pub_seq is None:
                pub_seq = rec.turn
            if pub_seq is None or pub_seq > cutoff_turn:
                return False
        else:
            if rec.turn is not None and rec.turn > cutoff_turn:
                return False
    return True


def _is_real_dialogue_record(rec: AuthorizedRecord) -> bool:
    if rec.is_daily_index:
        return False
    if rec.extra.get("_note_body") and not (rec.user_text and rec.user_text.strip()):
        return False
    return bool((rec.user_text and rec.user_text.strip()) or (rec.assistant_text and rec.assistant_text.strip()))


def _clue_summary_text(fallback_rec: AuthorizedRecord | None, note_rec: AuthorizedRecord) -> str:
    """Build concise light-clue summary strictly preferring real user turn verbatim.

    Enforces Write-10 v4's "never replace spoken verbatim with LLM note paraphrase"
    invariant so paraphrased tokens from notes never leak into `p2_date_clues`.
    """
    if fallback_rec is not None:
        u = (fallback_rec.user_text or "").strip()
        if u:
            return u[:80]
    raw = (note_rec.raw_text or "").strip()
    if raw:
        return raw[:80]
    item = _coerce_str(note_rec.extra.get("five4_item")) or ""
    if item:
        return item[:80]
    return note_rec.record_id


def _is_high_precision_due_activation(
    latest_due: _V4NoteEntry,
    all_ev_entries: Sequence[_V4NoteEntry],
    dialogue_by_id: Mapping[str, AuthorizedRecord],
    due_date_iso: str,
) -> bool:
    """High-precision filter preventing casual same-day / next-day / non-commitment over-triggering.

    Invariants:
    1. Strict facet `fc == "due"` (never activate `fact`/`log`/`pref`/`rule`/`rel`).
    2. Prospective lead time `2 <= (due_date - spoken_date).days <= 400` (eliminates
       same-day `delta=0` and casual "tomorrow..." `delta=1` chatter while matching
       native `DueTimeIndex`'s `min_delta=2` for non-explicit-syntax dates).
    3. Verbatim commitment signal (`_STRICT_SCHED_RE`, `_BOOKED`, `_DEADLINE`, or `_DELEGATE`)
       on the resolved user turns (or earlier turns of the same `ev` when `due.s == "rescheduled"`),
       with zero past-recap / tentative-hedge / hypothetical / cancel / inactive phrasing
       on the latest due turn.
    """
    if latest_due.fc != "due":
        return False

    sp_dt = parse_iso_timestamp(latest_due.rec.timestamp)
    if sp_dt is None:
        return False
    try:
        due_d = date.fromisoformat(due_date_iso)
    except ValueError:
        return False
    delta_days = (due_d - sp_dt.date()).days
    if delta_days < MIN_V4_DUE_LEAD_DAYS or delta_days > MAX_V4_DUE_LEAD_DAYS:
        return False

    from .clockwork_gate import _BOOKED, _DEADLINE, _DELEGATE, _INACTIVE
    from .due_time_index import (
        _CANCEL_CUE_RE,
        _PURE_DATE_PAST_RECAP_RE,
        _STRICT_SCHED_RE,
        _TENTATIVE_HEDGE_RE,
        _is_hypothetical_text,
    )

    latest_texts = [
        dialogue_by_id[rid].user_text
        for rid in latest_due.resolved_user_rids
        if rid in dialogue_by_id and dialogue_by_id[rid].user_text
    ]
    latest_join = "\n".join(latest_texts) if latest_texts else (latest_due.rec.raw_text or "")
    if not latest_join.strip():
        return False

    if (
        _PURE_DATE_PAST_RECAP_RE.search(latest_join)
        or _TENTATIVE_HEDGE_RE.search(latest_join)
        or _is_hypothetical_text(latest_join)
        or _CANCEL_CUE_RE.search(latest_join)
        or _INACTIVE.search(latest_join)
    ):
        return False

    def _has_commitment_cue(txt: str) -> bool:
        return bool(
            _STRICT_SCHED_RE.search(txt)
            or _BOOKED.search(txt)
            or _DEADLINE.search(txt)
            or _DELEGATE.search(txt)
        )

    if _has_commitment_cue(latest_join):
        return True

    # Rescheduled appointments often say e.g. "顺延两天到周五早上再开" without repeating
    # the original event noun; inherit verified commitment cue from earlier turns of the same ev.
    if latest_due.due is not None and latest_due.due.get("s") == "rescheduled":
        for prev_e in all_ev_entries:
            if prev_e is latest_due:
                continue
            prev_texts = [
                dialogue_by_id[rid].user_text
                for rid in prev_e.resolved_user_rids
                if rid in dialogue_by_id and dialogue_by_id[rid].user_text
            ]
            if prev_texts and _has_commitment_cue("\n".join(prev_texts)):
                return True

    return False


def build_v4_event_index(
    view: AuthorizedView,
    now_dt: datetime | None = None,
) -> V4EventIndex:
    """Build deterministic causal v4 event + due state table from L0 AuthorizedView.

    Enforces `known_at <= now`, `timestamp <= now`, and `publish_seq <= cutoff_turn`
    so future or unpublished v4 notes can NEVER leak into activation, retraction,
    event bridging, or GBDT features.
    """
    clock = now_dt if now_dt is not None else view.now
    cutoff = view.cutoff_turn
    today_iso = clock.date().isoformat() if 1 < clock.year < 9998 else ""

    # 1. Index causally visible real dialogue turns & record lookup tables
    dialogue_by_id: dict[str, AuthorizedRecord] = {}
    dialogue_by_sess_turn: dict[tuple[str, int], list[AuthorizedRecord]] = defaultdict(list)
    dialogue_by_turn: dict[int, list[AuthorizedRecord]] = defaultdict(list)
    rids_by_path: dict[str, list[str]] = defaultdict(list)
    all_rids: set[str] = set()

    for rec in view.records:
        all_rids.add(rec.record_id)
        if rec.path:
            rids_by_path[normalize_path(rec.path)].append(rec.record_id)
        if not _is_real_dialogue_record(rec):
            continue
        if not _is_causally_visible(rec, clock, cutoff, is_note=False):
            continue
        dialogue_by_id[rec.record_id] = rec
        if rec.turn is not None:
            dialogue_by_sess_turn[(rec.session_id or "", rec.turn)].append(rec)
            dialogue_by_turn[rec.turn].append(rec)

    def _pick_best_dialogue(cands: Sequence[AuthorizedRecord]) -> AuthorizedRecord | None:
        if not cands:
            return None
        # Prefer pure user-bearing dialogue turns over assistant-only turns
        for c in cands:
            if c.user_text and c.user_text.strip():
                return c
        return cands[0]

    def _resolve_note_targets(
        rec: AuthorizedRecord,
        ot: tuple[int, ...],
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        user_rids: list[str] = []
        linked_rids: list[str] = [rec.record_id]
        sess = rec.session_id or ""

        # Resolve ot turns newest-first (ot[-1] is the final confirmed turn).
        # Strict L0 causality: when a note carries an explicit `session_id`, NEVER fall back
        # to guessing across another session by global turn number; require a unique visible
        # `(session_id, orig_turn)` match within `cutoff_turn`.
        for t in reversed(ot):
            if cutoff is not None and t > cutoff:
                continue
            if sess:
                sess_cands = dialogue_by_sess_turn.get((sess, t), ())
                cand = sess_cands[0] if len(sess_cands) == 1 else None
            else:
                by_t = dialogue_by_turn.get(t, ())
                cand = by_t[0] if len(by_t) == 1 else None
            if cand is not None:
                if cand.record_id not in user_rids:
                    user_rids.append(cand.record_id)
                if cand.record_id not in linked_rids:
                    linked_rids.append(cand.record_id)

        origin_root = _coerce_str(
            rec.extra.get("origin_root_id")
            or rec.extra.get("source_record_id")
            or rec.extra.get("origin_id")
        )
        if origin_root and origin_root in dialogue_by_id:
            if origin_root not in user_rids:
                user_rids.append(origin_root)
            if origin_root not in linked_rids:
                linked_rids.append(origin_root)

        # Follow explicit supersedes / five4_target links for thorough retraction
        ref_targets: list[str] = list(rec.supersedes_ids)
        for key in ("five4_target", "target_record_id", "related_target_id", "related_target_path"):
            v = _coerce_str(rec.extra.get(key))
            if v and v not in ref_targets:
                ref_targets.append(v)
        for ref in ref_targets:
            if ref in all_rids and ref not in linked_rids:
                linked_rids.append(ref)
            norm_ref = normalize_path(ref)
            for matched in rids_by_path.get(norm_ref, ()):
                if matched not in linked_rids:
                    linked_rids.append(matched)

        return tuple(user_rids), tuple(linked_rids)

    # 2. Collect all causally visible v4 notes grouped by canonical `ev`
    notes_by_ev: dict[str, list[_V4NoteEntry]] = defaultdict(list)
    for rec in view.records:
        ev = normalize_v4_ev(rec.extra.get("ev") if rec.extra.get("ev") is not None else rec.extra.get("v4_ev"))
        if not ev:
            continue
        if not _is_causally_visible(rec, clock, cutoff, is_note=True):
            continue

        ot = normalize_v4_ot(rec.extra.get("ot"))
        if not ot:
            for k in ("origin_turn", "source_turn"):
                iv = _coerce_int(rec.extra.get(k))
                if iv is not None:
                    ot = (iv,)
                    break
            if not ot and rec.turn is not None:
                ot = (rec.turn,)

        if cutoff is not None and ot and max(ot) > cutoff:
            continue

        pub_seq = _coerce_int(rec.extra.get("publish_seq"))
        if pub_seq is None:
            pub_seq = _coerce_int(rec.extra.get("source_turn"))
        if pub_seq is None:
            pub_seq = rec.turn if rec.turn is not None else -1
        max_ot = ot[-1] if ot else -1

        due_obj = normalize_v4_due(rec.extra.get("due"))
        fc_val = normalize_v4_fc(rec.extra.get("fc"))
        op_val = (_coerce_str(rec.extra.get("op")) or _coerce_str(rec.extra.get("five4_op")) or "").lower()
        st_val = (_coerce_str(rec.extra.get("status")) or "").lower()

        user_rids, linked_rids = _resolve_note_targets(rec, ot)
        notes_by_ev[ev].append(
            _V4NoteEntry(
                rec=rec,
                ev=ev,
                due=due_obj,
                fc=fc_val,
                ot=ot,
                publish_seq=pub_seq,
                max_ot=max_ot,
                op=op_val,
                status=st_val,
                resolved_user_rids=user_rids,
                all_linked_rids=linked_rids,
            )
        )

    if not notes_by_ev:
        return V4EventIndex(
            today_iso=today_iso,
            states_by_ev={},
            rid_to_evs={},
            rid_primary_ev={},
            rid_primary_fc={},
            retracted_ids=frozenset(),
            active_today_activations=(),
            active_today_target_ids=frozenset(),
            latest_state_target_ids=frozenset(),
            dialogue_records_by_id=dialogue_by_id,
        )

    # 3. Compute per-`ev` deterministic state machine
    states_by_ev: dict[str, V4EventState] = {}
    retracted_all: set[str] = set()
    active_today_targets_all: set[str] = set()
    latest_state_targets_all: set[str] = set()
    activations: list[V4DueActivation] = []

    # Track per-rid ev associations with priority tuple for choosing primary ev/fc
    rid_ev_prio: dict[str, list[tuple[tuple[int, int, int, int, str], str, str | None]]] = defaultdict(list)

    for ev, entries in notes_by_ev.items():
        entries.sort(key=lambda e: (e.publish_seq, e.max_ot, e.rec.timestamp or "", e.rec.record_id))
        latest = entries[-1]

        all_ev_rids_set: set[str] = set()
        for e in entries:
            all_ev_rids_set.update(e.all_linked_rids)
        all_ev_rids = frozenset(all_ev_rids_set)

        latest_targets = set(latest.resolved_user_rids)
        latest_targets.add(latest.rec.record_id)
        latest_state_rids = frozenset(latest_targets)
        latest_state_targets_all.update(latest_state_rids)

        # Due state machine: consider notes carrying a due object or explicit cancel/drop transition
        due_entries = [
            e for e in entries
            if e.due is not None or e.op in _CANCEL_OPS or e.status in _CANCEL_STATUSES
        ]
        latest_due: _V4NoteEntry | None = due_entries[-1] if due_entries else None

        active_today = False
        retracted_today = False
        ev_active_targets: tuple[str, ...] = ()

        if latest_due is not None:
            ldue = latest_due.due
            prior_due_dates: set[str] = set()
            for de in due_entries[:-1]:
                if de.due is not None:
                    prior_due_dates.add(de.due["d"])
                    if "prev" in de.due:
                        prior_due_dates.add(de.due["prev"])
            if ldue is not None and "prev" in ldue:
                prior_due_dates.add(ldue["prev"])

            is_cancelled_or_done = (
                (ldue is not None and ldue["s"] in ("cancelled", "done"))
                or latest_due.op in _CANCEL_OPS
                or latest_due.status in _CANCEL_STATUSES
            )
            is_rescheduled_away_from_today = (
                bool(today_iso)
                and ldue is not None
                and ldue["d"] != today_iso
                and (
                    (ldue["s"] == "rescheduled" and ldue.get("prev") == today_iso)
                    or (today_iso in prior_due_dates)
                )
            )
            if is_cancelled_or_done or is_rescheduled_away_from_today:
                retracted_today = True
                retracted_all.update(all_ev_rids)
            elif (
                today_iso
                and ldue is not None
                and ldue["s"] in ("active", "rescheduled")
                and ldue["d"] == today_iso
                and _is_high_precision_due_activation(latest_due, entries, dialogue_by_id, today_iso)
            ):
                shield_on = v4_due_shield_enabled()
                full_chain_on = v4_due_full_chain_enabled()
                if shield_on or full_chain_on:
                    latest_real = [r for r in latest_due.resolved_user_rids if r in dialogue_by_id]
                    all_real = sorted(
                        [r for r in all_ev_rids if r in dialogue_by_id and dialogue_by_id[r].user_text],
                        key=lambda r: (dialogue_by_id[r].turn if dialogue_by_id[r].turn is not None else 0, r),
                    )
                    if not latest_real and not all_real:
                        if shield_on:
                            ev_active_targets = ()
                        else:
                            active_today = True
                            ev_active_targets = (latest_due.rec.record_id,)
                            active_today_targets_all.update(ev_active_targets)
                    else:
                        active_today = True
                        chosen: list[str] = []
                        primary_rid = latest_real[0] if latest_real else all_real[-1]
                        chosen.append(primary_rid)
                        if all_real and all_real[0] != primary_rid:
                            chosen.append(all_real[0])
                        if full_chain_on and len(all_real) >= 3:
                            # Include representative middle turn (captures intermediate details/confirmations)
                            mid_rid = all_real[len(all_real) // 2]
                            if mid_rid not in chosen:
                                chosen.append(mid_rid)
                        max_t = 3 if full_chain_on else 2
                        ev_active_targets = tuple(chosen[:max_t])
                        active_today_targets_all.update(ev_active_targets)
                        active_today_targets_all.add(latest_due.rec.record_id)
                else:
                    active_today = True
                    # Prefer primary real user dialogue turn from ot (ot[-1], max 1 turn), fallback to note
                    if latest_due.resolved_user_rids:
                        ev_active_targets = latest_due.resolved_user_rids[:MAX_V4_DUE_TURNS_PER_EVENT]
                        active_today_targets_all.update(latest_due.resolved_user_rids)
                    else:
                        ev_active_targets = (latest_due.rec.record_id,)
                        active_today_targets_all.update(ev_active_targets)
                    active_today_targets_all.add(latest_due.rec.record_id)

                if active_today and ev_active_targets:
                    primary_fb = dialogue_by_id.get(ev_active_targets[0])
                    summary = _clue_summary_text(primary_fb, latest_due.rec)
                    clue_text = f"[{today_iso} (今日事项)] {summary}"
                    activations.append(
                        V4DueActivation(
                            ev=ev,
                            due_date=today_iso,
                            due_status=ldue["s"],
                            target_rids=ev_active_targets,
                            clue_text=clue_text,
                            publish_seq=latest_due.publish_seq,
                            max_ot=latest_due.max_ot,
                            note_record_id=latest_due.rec.record_id,
                            all_ev_rids=all_ev_rids,
                        )
                    )

        # Resolve latest fc (walk backwards in case latest note omitted fc)
        ev_fc = latest.fc
        if ev_fc is None:
            for e in reversed(entries):
                if e.fc is not None:
                    ev_fc = e.fc
                    break

        bridge_is_update = latest.op in _BRIDGE_UPDATE_OPS
        bridge_target_rid = (
            latest.resolved_user_rids[0]
            if latest.resolved_user_rids
            else None
        )

        st = V4EventState(
            ev=ev,
            fc=ev_fc,
            latest_note=latest,
            latest_due_note=latest_due,
            active_today=active_today,
            retracted_today=retracted_today,
            all_ev_rids=all_ev_rids,
            latest_state_rids=latest_state_rids,
            active_today_rids=frozenset(ev_active_targets),
            bridge_target_rid=bridge_target_rid,
            bridge_max_ot=latest.max_ot,
            bridge_is_update=bridge_is_update,
        )
        states_by_ev[ev] = st

        # Anchor all ot turns + note records to this ev
        for e in entries:
            for rid in (*e.resolved_user_rids, e.rec.record_id):
                is_lat = 1 if rid in latest_state_rids else 0
                is_act = 1 if (active_today and (rid in ev_active_targets or rid == e.rec.record_id)) else 0
                prio = (is_act, is_lat, e.publish_seq, e.max_ot, ev)
                rid_ev_prio[rid].append((prio, ev, e.fc or ev_fc))

    # Deterministically order activations (newest confirmed commitment first)
    activations.sort(key=lambda a: (-a.publish_seq, -a.max_ot, a.ev))

    rid_to_evs: dict[str, tuple[str, ...]] = {}
    rid_primary_ev: dict[str, str] = {}
    rid_primary_fc: dict[str, str | None] = {}
    for rid, items in rid_ev_prio.items():
        items.sort(key=lambda x: x[0], reverse=True)
        seen_ev: list[str] = []
        for _, ev_name, _ in items:
            if ev_name not in seen_ev:
                seen_ev.append(ev_name)
        rid_to_evs[rid] = tuple(seen_ev)
        rid_primary_ev[rid] = items[0][1]
        rid_primary_fc[rid] = items[0][2]

    # Compute other_day_due_ids: dialogue rids whose v4 due events ALL explicitly point to
    # due.d != today_iso (and NONE point to today_iso), used by STENO_354_DUE_V4_SHIELD=1 to
    # suppress legacy DueTimeIndex false alarms contradicted by v4.
    rids_with_today_due: set[str] = set()
    rids_with_other_day_due: set[str] = set()
    if today_iso:
        for st in states_by_ev.values():
            ld = st.latest_due_note
            if ld is None or ld.due is None:
                continue
            if ld.due["d"] == today_iso and not st.retracted_today:
                rids_with_today_due.update(st.all_ev_rids)
            elif ld.due["d"] != today_iso:
                rids_with_other_day_due.update(st.all_ev_rids)
    other_day_due_ids = frozenset(rids_with_other_day_due - rids_with_today_due)

    return V4EventIndex(
        today_iso=today_iso,
        states_by_ev=states_by_ev,
        rid_to_evs=rid_to_evs,
        rid_primary_ev=rid_primary_ev,
        rid_primary_fc=rid_primary_fc,
        retracted_ids=frozenset(retracted_all),
        active_today_activations=tuple(activations),
        active_today_target_ids=frozenset(active_today_targets_all),
        latest_state_target_ids=frozenset(latest_state_targets_all),
        dialogue_records_by_id=dialogue_by_id,
        other_day_due_ids=other_day_due_ids,
    )


@dataclass(frozen=True)
class RequestContextSnapshot:
    """Immutable post-L0 request-level read-only snapshot built once per request (RFC v2 §2.1)."""

    visible_dialogue_turns: tuple[AuthorizedRecord, ...]
    visible_notes: tuple[AuthorizedRecord, ...]
    v4_event_index: V4EventIndex
    due_reserved_items: Mapping[str, str]


def build_request_context_snapshot(
    view: AuthorizedView,
    *,
    now_dt: datetime | None = None,
    v4_idx: V4EventIndex | None = None,
    due_reserved_items: Mapping[str, str] | None = None,
) -> RequestContextSnapshot:
    """Construct one immutable request-level snapshot reusing a single `V4EventIndex`."""
    idx = v4_idx if v4_idx is not None else build_v4_event_index(view, now_dt=now_dt or view.now)
    dialogues: list[AuthorizedRecord] = []
    notes: list[AuthorizedRecord] = []
    for rec in view.records:
        if _is_real_dialogue_record(rec):
            dialogues.append(rec)
        elif rec.extra.get("_note_body"):
            notes.append(rec)
    return RequestContextSnapshot(
        visible_dialogue_turns=tuple(dialogues),
        visible_notes=tuple(notes),
        v4_event_index=idx,
        due_reserved_items=dict(due_reserved_items or {}),
    )


def arbitrate_due_reserved_clues(
    clues_a: Mapping[str, str],
    clues_b: Mapping[str, str],
    *,
    view: AuthorizedView | None = None,
    v4_idx: V4EventIndex | None = None,
    exclude_ids: frozenset[str] = frozenset(),
    limit: int = MAX_COMBINED_DUE_HITS,
) -> dict[str, str]:
    """Order-independent unified T4B due arbiter: `f(A, B) == f(B, A)` with zero cascaded peak.

    Deduplicates native and v4 due candidates on the same frozen snapshot by canonical event key,
    drops any retracted/excluded IDs, prefers real dialogue turns over unsigned notes, and caps
    at `<= limit` deterministically regardless of input ordering.
    """
    from .clockwork_gate import event_key

    blocked = set(exclude_ids)
    if v4_idx is not None and v4_idx.retracted_ids:
        blocked.update(v4_idx.retracted_ids)

    rec_by_id: dict[str, AuthorizedRecord] = (
        {r.record_id: r for r in view.records} if view is not None else {}
    )
    dlg_ids = set(v4_idx.dialogue_records_by_id.keys()) if v4_idx is not None else set()

    # Merge (rid -> best deterministic clue) symmetrically: f(A, B) == f(B, A)
    shield_on = v4_due_shield_enabled()
    merged: dict[str, str] = {}
    for src in (clues_a, clues_b):
        for rid, clue in src.items():
            if not rid or rid in blocked:
                continue
            if shield_on:
                rec_chk = rec_by_id.get(rid)
                if rec_chk is not None and (rec_chk.extra.get("_note_body") or not _is_real_dialogue_record(rec_chk)):
                    continue
            prev = merged.get(rid)
            if prev is None:
                merged[rid] = clue or ""
            else:
                # Symmetric deterministic choice: prefer non-empty, longer, lexicographically smaller clue
                cand_c = clue or ""
                if (bool(cand_c), len(cand_c), prev) > (bool(prev), len(prev), cand_c):
                    merged[rid] = cand_c

    if not merged or limit <= 0:
        return {}

    def _sort_key(item: tuple[str, str]) -> tuple[int, int, int, str]:
        rid, clue = item
        rec = rec_by_id.get(rid)
        is_dlg = 1 if (
            rid in dlg_ids
            or (rec is not None and _is_real_dialogue_record(rec))
        ) else 0
        is_today = 1 if "今日事项" in clue else 0
        turn_v = rec.turn if (rec is not None and rec.turn is not None) else -1
        return (-is_today, -is_dlg, -turn_v, rid)

    ordered = sorted(merged.items(), key=_sort_key)
    selected: dict[str, str] = {}
    ev_counts: dict[str, int] = {}
    full_chain_on = v4_due_full_chain_enabled()
    max_per_ev = 3 if full_chain_on else (2 if v4_due_shield_enabled() else 1)
    eff_limit = max(limit, 5) if full_chain_on else limit
    for rid, clue in ordered:
        if len(selected) >= eff_limit:
            break
        ev_k = (
            f"ev:{v4_idx.rid_primary_ev[rid]}"
            if (v4_idx is not None and rid in v4_idx.rid_primary_ev)
            else (f"ck:{event_key(clue)}" if clue else f"rid:{rid}")
        )
        if ev_counts.get(ev_k, 0) >= max_per_ev:
            continue
        ev_counts[ev_k] = ev_counts.get(ev_k, 0) + 1
        selected[rid] = clue
    return selected


# ---------------------------------------------------------------------------
# Feature 2: Strict Incremental + Precise Retraction v4 Due Overlay
# ---------------------------------------------------------------------------

def apply_v4_due_incremental(
    v4_idx: V4EventIndex,
    *,
    query: str,
    base_scores: Mapping[str, float] | None,
    ranked: Mapping[str, float],
    clues: Mapping[str, str],
    exclude_ids: frozenset[str] = frozenset(),
    gate=None,
    max_events: int = MAX_V4_DUE_EVENTS_PER_DAY,
    bypass_score_overwrite: bool = False,
) -> tuple[dict[str, float], dict[str, str], set[str]]:
    """Incrementally add v4 active-today turns without replacing/deleting native hits.

    Returns `(out_ranked, out_clues, aux_due_hit_ids)` where `aux_due_hit_ids` are
    secondary `ot` turns boosted into `ranked` without duplicating `date_clue_text`.
    When `bypass_score_overwrite=True` (Unified 5-Track T4B bypass mode), computes exact
    `out_clues` and `aux_due_hits` without overwriting `out_ranked` with `peak + 0.30`.
    """
    out_ranked = dict(ranked)
    out_clues = dict(clues)
    aux_due_hits: set[str] = set()

    if not v4_idx.active_today_activations:
        return out_ranked, out_clues, aux_due_hits

    from .five4_engine import is_distress_or_venting

    if is_distress_or_venting(query or ""):
        return out_ranked, out_clues, aux_due_hits
    if gate is not None and gate.arm == "full" and gate.muted:
        return out_ranked, out_clues, aux_due_hits

    native_hit_rids = set(out_clues.keys())
    native_dialogue_hits = native_hit_rids & set(v4_idx.dialogue_records_by_id.keys())
    blocked = exclude_ids | v4_idx.retracted_ids
    peak_base = max((base_scores or {}).values(), default=1.0)
    combined_room = max(0, MAX_COMBINED_DUE_HITS - len(native_hit_rids))
    eff_max_events = min(max_events, combined_room)

    added_evs = 0
    shield_pair = v4_due_shield_enabled()
    full_chain_on = v4_due_full_chain_enabled()
    multi_turn_emit = shield_pair or full_chain_on
    max_clue_sub = 3 if full_chain_on else 2
    for act in v4_idx.active_today_activations:
        if added_evs >= eff_max_events:
            break
        # Do not stack if native DueTimeIndex already hit a real dialogue turn of this ev
        # (unless shield/full_chain pairing adds the missing turns from act.target_rids).
        if set(act.target_rids) <= native_hit_rids:
            continue
        if (native_dialogue_hits & act.all_ev_rids) and not multi_turn_emit:
            continue
        eligible_targets = [
            rid for rid in act.target_rids
            if rid not in blocked and (not multi_turn_emit or rid not in native_hit_rids)
        ]
        if not eligible_targets:
            continue

        ev_boost = peak_base + V4_DUE_INCREMENTAL_BOOST - 0.01 * added_evs
        for sub_idx, rid in enumerate(eligible_targets):
            if not bypass_score_overwrite:
                sc = ev_boost - 0.002 * sub_idx
                out_ranked[rid] = max(out_ranked.get(rid, 0.0), sc)
            if sub_idx == 0 or (bypass_score_overwrite and multi_turn_emit and sub_idx < max_clue_sub):
                if rid not in out_clues:
                    out_clues[rid] = act.clue_text
            else:
                aux_due_hits.add(rid)
        added_evs += 1

    return out_ranked, out_clues, aux_due_hits


def apply_v4_due_standalone(
    view: AuthorizedView,
    query: str,
    scores: Mapping[str, float] | None,
    statuses: Mapping[str, str] | None,
    *,
    v4_idx: V4EventIndex | None = None,
    bypass_score_overwrite: bool | None = None,
) -> tuple[AuthorizedView, Mapping[str, float] | None, frozenset[str], set[str]]:
    """Apply v4 due engine directly on `AuthorizedView` when `DueRequest` is not attached."""
    from ..nextgen_v12.unified_recall import is_unified_index_enabled

    eff_bypass = is_unified_index_enabled() if bypass_score_overwrite is None else bool(bypass_score_overwrite)
    idx = v4_idx if v4_idx is not None else build_v4_event_index(view, now_dt=view.now)
    excluded = frozenset(rid for rid, st in (statuses or {}).items() if st in ("cancelled", "superseded"))
    from .clockwork_gate import ClockGate

    gate = ClockGate.create(query, view.now, view.records)
    if gate and gate.arm == "full":
        excluded = excluded.union(
            rid for rid, st in (statuses or {}).items()
            if st in {"completed", "revoked", "withdrawn"}
        )

    ranked, clues, aux_hits = apply_v4_due_incremental(
        idx,
        query=query,
        base_scores=scores,
        ranked=scores or {},
        clues={},
        exclude_ids=excluded,
        gate=gate,
        bypass_score_overwrite=eff_bypass,
    )
    if not clues and not aux_hits:
        return view, scores, idx.retracted_ids, set()

    hit_ids = set(clues.keys()) | aux_hits
    records = tuple(
        replace(
            r,
            extra={
                **r.extra,
                "date_clue_text": clues.get(r.record_id, r.extra.get("date_clue_text", "")),
                "_due_hit": True,
            },
        )
        if r.record_id in hit_ids
        else r
        for r in view.records
    )
    out_scores = scores if eff_bypass else ranked
    return replace(view, records=records), out_scores, idx.retracted_ids, hit_ids


# ---------------------------------------------------------------------------
# Feature 3: Zero-Churn Same-`ev` Bridge + Standardized GBDT v4 Metadata Features
# ---------------------------------------------------------------------------

def annotate_v4_item_features(
    items: Sequence[EvidenceItem],
    v4_idx: V4EventIndex,
    *,
    top3_items: Sequence[EvidenceItem] | None = None,
) -> list[EvidenceItem]:
    """Attach standardized v4 runtime features to `EvidenceItem.metadata` for Route A+B GBDT.

    Features written:
    - `v4_ev`: canonical event key `str | None`
    - `v4_fc`: facet `str | None`
    - `v4_due_active_today`: `bool`
    - `v4_due_retracted`: `bool`
    - `v4_is_latest_ev_state`: `bool`
    - `v4_same_ev_as_top3`: `bool` (shares an `ev` with another item in Top-3)
    """
    if not items:
        return []

    ref_top3 = list(top3_items[:3]) if top3_items is not None else list(items[:3])
    top3_ev_holders: dict[str, set[str]] = defaultdict(set)
    for t_it in ref_top3:
        t_rid = t_it.span.root_id or t_it.item_id
        for ev_name in v4_idx.rid_to_evs.get(t_rid, ()):
            top3_ev_holders[ev_name].add(t_rid)

    out: list[EvidenceItem] = []
    for it in items:
        rid = it.span.root_id or it.item_id
        evs = v4_idx.rid_to_evs.get(rid, ())
        primary_ev = v4_idx.rid_primary_ev.get(rid)
        primary_fc = v4_idx.rid_primary_fc.get(rid)

        due_active = rid in v4_idx.active_today_target_ids
        due_retracted = rid in v4_idx.retracted_ids
        is_latest = rid in v4_idx.latest_state_target_ids
        same_as_top3 = any(
            bool(top3_ev_holders.get(ev_name, set()) - {rid})
            for ev_name in evs
        )

        new_meta = dict(it.metadata)
        new_meta["v4_ev"] = primary_ev
        new_meta["v4_fc"] = primary_fc
        new_meta["v4_due_active_today"] = due_active
        new_meta["v4_due_retracted"] = due_retracted
        new_meta["v4_is_latest_ev_state"] = is_latest
        new_meta["v4_same_ev_as_top3"] = same_as_top3
        out.append(replace(it, metadata=new_meta))
    return out


def apply_v4_event_bridge_l2(
    view: AuthorizedView,
    primary_list: Sequence[EvidenceItem],
    base_scored: Sequence[EvidenceItem],
    adj_scores: Mapping[str, float],
    *,
    eff_top_k: int,
    v4_idx: V4EventIndex | None = None,
    top3_items: Sequence[EvidenceItem] | None = None,
) -> tuple[list[EvidenceItem], list[str], list[str]]:
    """Zero-churn same-`ev` latest state closure in L2.

    If Top-6 (`primary_list[:6]`) selects an older source turn of some `ev`, and a
    causally visible update/reschedule/cancel (`op in ("edit", "replace", "cancel", ...)`,
    strictly later `ot`) exists for that `ev`, gently places the latest source turn at
    seats `#7..#10` (indices 6..9), max 2 items per query, NEVER touching Top-6 and
    NEVER reshuffling remaining items.

    Returns `(new_primary_list, bridged_ids, displaced_tail_ids)`.
    """
    idx = v4_idx if v4_idx is not None else build_v4_event_index(view, now_dt=view.now)
    if not idx.states_by_ev or not primary_list:
        return list(primary_list), [], []

    from .l1_channels import _format_dialogue_text, _make_span

    protect_n = min(V4_BRIDGE_PROTECT_HEAD, len(primary_list))
    top_head = list(primary_list[:protect_n])
    top_head_roots = {it.span.root_id or it.item_id for it in top_head}
    top10_roots = {it.span.root_id or it.item_id for it in primary_list[:V4_BRIDGE_SLOT_LIMIT]}

    base_by_root = {it.span.root_id: it for it in base_scored}
    base_by_id = {it.item_id: it for it in base_scored}

    bridged_items: list[EvidenceItem] = []
    bridged_roots: set[str] = set()
    seen_evs: set[str] = set()

    for head_it in top_head:
        if len(bridged_items) >= MAX_V4_BRIDGE_ITEMS:
            break
        h_rid = head_it.span.root_id or head_it.item_id
        h_turn = head_it.turn
        if h_turn is None:
            ot_m = normalize_v4_ot(head_it.metadata.get("ot"))
            h_turn = ot_m[-1] if ot_m else _coerce_int(head_it.metadata.get("origin_turn"))

        for ev_name in idx.rid_to_evs.get(h_rid, ()):
            if len(bridged_items) >= MAX_V4_BRIDGE_ITEMS:
                break
            if ev_name in seen_evs:
                continue
            seen_evs.add(ev_name)

            st = idx.states_by_ev.get(ev_name)
            if st is None or not st.bridge_is_update or not st.bridge_target_rid:
                continue
            target_rid = st.bridge_target_rid
            if target_rid in top_head_roots or target_rid in top10_roots or target_rid in bridged_roots:
                continue
            # Require strictly later ot than the selected Top-6 turn
            if h_turn is not None and st.bridge_max_ot <= h_turn:
                continue

            cand_item = base_by_root.get(target_rid) or base_by_id.get(target_rid)
            if cand_item is None:
                rec = idx.dialogue_records_by_id.get(target_rid)
                if rec is None:
                    continue
                cand_meta: dict[str, Any] = {
                    "_note_body": bool(rec.extra.get("_note_body", False)),
                    "_v4_event_bridged": True,
                }
                cand_item = EvidenceItem(
                    item_id=rec.record_id,
                    channel=ChannelKind.DIALOGUE,
                    span=_make_span(rec),
                    text=_format_dialogue_text(rec, pair_enabled=view.profile.enable_dialogue_pairing),
                    user_text=rec.user_text,
                    assistant_text=rec.assistant_text,
                    session_id=rec.session_id,
                    turn=rec.turn,
                    timestamp=rec.timestamp,
                    known_at=rec.known_at,
                    score=float(adj_scores.get(rec.record_id, 0.0)),
                    entity_keys=rec.entity_keys,
                    supersedes_ids=rec.supersedes_ids,
                    embedding=rec.embedding,
                    allow_assistant_compress=bool(rec.assistant_text),
                    is_daily_index=rec.is_daily_index,
                    metadata=cand_meta,
                )
                cand_item = annotate_v4_item_features([cand_item], idx, top3_items=top3_items)[0]

            bridged_items.append(cand_item)
            bridged_roots.add(target_rid)

    # Opt-in Switch S3: compact bidirectional origin closure (2 <= ev turns <= 5) for Top-4
    if v4_bidir_bridge_enabled() and len(bridged_items) < MAX_V4_BRIDGE_ITEMS:
        for head_it in top_head[:4]:
            if len(bridged_items) >= MAX_V4_BRIDGE_ITEMS:
                break
            h_rid = head_it.span.root_id or head_it.item_id
            for ev_name in idx.rid_to_evs.get(h_rid, ()):
                if len(bridged_items) >= MAX_V4_BRIDGE_ITEMS:
                    break
                st = idx.states_by_ev.get(ev_name)
                if st is None:
                    continue
                dlg_rids = sorted(
                    [r for r in st.all_ev_rids if r in idx.dialogue_records_by_id and idx.dialogue_records_by_id[r].user_text],
                    key=lambda r: (idx.dialogue_records_by_id[r].turn if idx.dialogue_records_by_id[r].turn is not None else 0, r),
                )
                if not (2 <= len(dlg_rids) <= 5):
                    continue
                for trid in (dlg_rids[0], dlg_rids[-1]):
                    if trid in top_head_roots or trid in top10_roots or trid in bridged_roots:
                        continue
                    cand_item = base_by_root.get(trid) or base_by_id.get(trid)
                    if cand_item is None:
                        rec = idx.dialogue_records_by_id.get(trid)
                        if rec is None:
                            continue
                        cand_item = EvidenceItem(
                            item_id=rec.record_id,
                            channel=ChannelKind.DIALOGUE,
                            span=_make_span(rec),
                            text=_format_dialogue_text(rec, pair_enabled=view.profile.enable_dialogue_pairing),
                            user_text=rec.user_text,
                            assistant_text=rec.assistant_text,
                            session_id=rec.session_id,
                            turn=rec.turn,
                            timestamp=rec.timestamp,
                            known_at=rec.known_at,
                            score=float(adj_scores.get(rec.record_id, 0.0)),
                            entity_keys=rec.entity_keys,
                            supersedes_ids=rec.supersedes_ids,
                            embedding=rec.embedding,
                            allow_assistant_compress=bool(rec.assistant_text),
                            is_daily_index=rec.is_daily_index,
                            metadata={"_note_body": False, "_v4_event_bridged": True},
                        )
                        cand_item = annotate_v4_item_features([cand_item], idx, top3_items=top3_items)[0]
                    bridged_items.append(cand_item)
                    bridged_roots.add(trid)
                    break

    if not bridged_items:
        return list(primary_list), [], []

    # Place bridged items gently at seats #7..#10 (immediately after Top-6), preserving exact order elsewhere
    tail_rest = [
        it for it in primary_list[protect_n:]
        if (it.span.root_id or it.item_id) not in bridged_roots
    ]
    combined = top_head + bridged_items + tail_rest

    displaced_ids: list[str] = []
    cap = max(eff_top_k, protect_n + len(bridged_items))
    if len(combined) > cap:
        displaced_ids = [it.item_id for it in combined[cap:]]
        combined = combined[:cap]

    bridged_ids = [it.item_id for it in bridged_items]
    return combined, bridged_ids, displaced_ids
