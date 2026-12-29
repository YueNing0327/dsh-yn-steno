"""Opt-in request observer. Ranks are one-based, tokens are package totals.
Flags: neighbor=1, recent=2, dialogue=4, override=8, user intact=16.
Only numeric state survives the observe_exits context.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from enum import IntEnum
from functools import wraps
import os
from typing import NamedTuple


class Stage(IntEnum):
    SCORE, L1, MERGE, L2, L3, L4, REFILL, POSTPACK, S1 = range(1, 10)


class Action(IntEnum):
    KEEP, DROP, RESTORE, DELIVERED = range(1, 5)


class Reason(IntEnum):
    UNKNOWN = 0
    PRESENT = 1
    HANDOFF_CUT = 2
    NOT_GENERATED = 3
    BELOW_PRIMARY_TOP_K = 4
    UNRANKED_NOTE_ISOLATED_FROM_L2 = 5
    UNANCHORED_NOTE_DATE = 6
    UNANCHORED_NOTE_ONLY = 7
    SUPPRESSED_BY_BROAD_COVERAGE = 8
    ALREADY_IN_PRIMARY = 9
    DEDUP_PRIMARY_DUPLICATE = 10
    P1_EXCEEDED_CAP = 11
    P1_GIANT_ANTICOLLAPSE = 12
    DEDUP_COVERED_BY_PRIMARY = 13
    ANCHORED_EXCEEDED_BUDGET = 14
    DEDUP_COVERED_BY_P1 = 15
    P2_EVENT_EXCEEDED_BUDGET = 16
    DEDUP_BROAD_COVERED_BY_P1 = 17
    P2_BROAD_BUCKET_CAP = 18
    P2_BROAD_EXCEEDED_BUDGET = 19
    DEDUP_COVERED = 20
    P2_VERBATIM_EXCEEDED_BUDGET = 21
    P3_NEIGHBOR_EXCEEDED_BUDGET = 22
    P3_RECENT_EXCEEDED_BUDGET = 23
    COMMIT_GATE_REVOKED = 24
    COMMIT_REJECT = 25
    NOT_RENDERED = 26
    REFILL_REMOVED = 27
    POSTPACK_REMOVED = 28
    S1_REMOVED = 29
    DELIVERED = 30
    ABSENT_POOL = 31
    NEIGHBOR_NO_PACKED_ANCHOR = 32
    SATURATED_SKIP = 33
    BUDGET_DEFERRED = 34


class Event(NamedTuple):
    root_no: int
    stage: int
    action: int
    reason: int
    rank_before: int
    rank_after: int
    tokens_before: int
    tokens_after: int
    assistant_chars_before: int
    assistant_chars_after: int
    flags_before: int
    flags_after: int


_current = ContextVar("exit_trace", default=None)
_FIELDS = ("p1_primary", "p1_anchored", "p2_verbatim", "p2_events", "p2_broad", "p3_neighbors", "p3_recent")
_FLAGS = {"neighbor": 1, "recent": 2, "dialogue": 4}
_MISSING = {Stage.MERGE: Reason.NOT_GENERATED, Stage.L4: Reason.NOT_RENDERED,
            Stage.REFILL: Reason.REFILL_REMOVED, Stage.POSTPACK: Reason.POSTPACK_REMOVED,
            Stage.S1: Reason.S1_REMOVED}
_ZERO = (0, 0, 0)


class ExitTrace:
    def __init__(self):
        self.events = []
        self.outcomes = {}
        self.errors = 0
        self._roots = {}
        self._live = {}
        self._tokens = 0
        self._aliases = {}

    def number(self, key):
        return self._roots.setdefault(key, len(self._roots) + 1)

    def emit(self, n, stage, action, reason, after, tokens):
        rank, chars, flags = self._live.get(n, _ZERO)
        self.events.append(Event(n, int(stage), int(action), int(reason), rank, after[0],
                                 self._tokens, tokens, chars, after[1], flags, after[2]))

    def snapshot(self, stage, items, *, drops=None, overrides=None, receipt=None, tokens=0):
        live = {}
        spans = None
        if receipt is not None:
            tokens = receipt.final_tokens
            spans = {s.item_id: s for s in receipt.trace.delivered_spans} if receipt.commit_ok else {}
        for rank, item in enumerate(items, 1):
            n = self.number(item.span.root_id)
            key = item.item_id
            flags = _FLAGS.get(item.channel.value, 0)
            self._aliases[key] = (n, flags)
            if spans is not None and key not in spans:
                continue
            chars = len(item.assistant_text or "")
            if overrides and key in overrides:
                flags |= 8
                chars = len(overrides[key].partition("助手：")[2])
            if spans is not None and spans[key].user_verbatim_intact:
                flags |= 16
            state = (rank, chars, flags)
            if stage == Stage.L1:
                self.emit(n, stage, Action.KEEP, Reason.PRESENT, state, tokens)
            if n not in live or chars > live[n][1]:
                live[n] = state
        if stage == Stage.L1:
            return
        reasons = {}
        for key, code in (drops or {}).items():
            if key not in self._aliases:
                continue
            n, flags = self._aliases[key]
            reason = Reason.__members__.get(code.upper(), Reason.UNKNOWN)
            if n not in reasons or flags == 4:
                reasons[n] = reason
            if n in live or flags == 1:
                self.emit(n, stage, Action.DROP, reason, (0, 0, flags), tokens)
        for n in self._live.keys() - live.keys():
            reason = reasons.get(n, _MISSING.get(stage, Reason.UNKNOWN))
            if receipt is not None and not receipt.commit_ok:
                reason = Reason.COMMIT_REJECT
            self.emit(n, stage, Action.DROP, reason, _ZERO, tokens)
            self.outcomes[n] = int(reason)
        for n, state in live.items():
            restored = n in self.outcomes and n not in self._live
            action = Action.DELIVERED if receipt is not None else Action.KEEP
            reason = Reason.DELIVERED if receipt is not None else Reason.PRESENT
            self.emit(n, stage, Action.RESTORE if restored else action, reason, state, tokens)
            self.outcomes[n] = int(reason)
        self._live, self._tokens = live, tokens

    def record(self, stage, result, args, kwargs):
        if stage == Stage.L1:
            self.snapshot(stage, result[0] + result[1] + result[2])
        elif stage == Stage.L2:
            self.snapshot(Stage.MERGE, (x for k, group in kwargs.items() if k.endswith("_items") for x in group))
            self.snapshot(stage, result.primary_items + result.anchored_dependencies +
                          result.supplement_candidates + result.refill_candidates, drops=result.dropped_reasons)
        else:
            plan = result if stage == Stage.L3 else result.plan
            drops = None
            if stage == Stage.L3:
                adj = args[1] if len(args) > 1 else kwargs["adj"]
                drops = dict(plan.dropped_reasons)
                roots = {item.span.root_id for item in plan.p1_primary}
                packed = {item.item_id for item in plan.p3_neighbors}
                for item in adj.refill_candidates:
                    if (item.channel.value == "neighbor" and item.item_id not in packed
                            and item.anchor_ids and roots.isdisjoint(item.anchor_ids)):
                        drops.setdefault(item.item_id, "neighbor_no_packed_anchor")
            elif stage == Stage.L4:
                drops = {k: v for k, v in plan.dropped_reasons.items() if v == "commit_gate_revoked"}
            items = (x for field in _FIELDS for x in getattr(plan, field))
            self.snapshot(stage, items, overrides=plan.text_overrides, tokens=plan.ledger.final_tokens,
                          drops=drops,
                          receipt=None if stage == Stage.L3 else result)


@contextmanager
def observe_exits():
    trace = ExitTrace() if os.getenv("STENO_351_TRACE_EXIT", "0") == "1" else None
    token = _current.set(trace)
    try:
        yield trace
    finally:
        _current.reset(token)
        if trace is not None:
            trace._roots.clear()
            trace._aliases.clear()


def trace_scores(pool, values):
    trace = _current.get()
    if trace is None:
        return
    try:
        ranks = {key: i for i, key in enumerate(sorted(values, key=values.get, reverse=True), 1)}
        for key in pool:
            n = trace.number(key)
            rank = ranks.get(key, 0)
            state = (rank, 0, 0)
            reason = Reason.PRESENT if rank else Reason.HANDOFF_CUT
            trace.emit(n, Stage.SCORE, Action.KEEP if rank else Action.DROP, reason, state, 0)
            trace.outcomes[n] = int(reason)
            if rank:
                trace._live[n] = state
    except Exception:
        trace.errors += 1


def observed(stage):
    """Only record the accepted result, never speculative nested renders."""
    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            trace = _current.get()
            if trace is None:
                return function(*args, **kwargs)
            token = _current.set(None)
            try:
                result = function(*args, **kwargs)
            finally:
                _current.reset(token)
            try:
                trace.record(stage, result, args, kwargs)
            except Exception:
                trace.errors += 1
            return result
        return call
    return decorate
