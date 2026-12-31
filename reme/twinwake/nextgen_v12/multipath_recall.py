#!/usr/bin/env python3
"""NextGen V12 Production Multi-Path Heterogeneous Recall Engine (Audit-R8 Hardened).

Security & Engineering Guarantees:
  - Zero third-party hard dependencies: uses NumPy BLAS/vectorized fast path when installed,
    and seamlessly falls back to 100% pure-Python standard library on bare CPython 3.12+.
  - Exact integer nanosecond UTC eligibility (`authorized is True`, `spoken_at <= now_ns`,
    `known_at <= now_ns`, rejects future 1 ns / 100 ns and NaN/Inf/float/bool/None `now_ns`).
  - Zero full-corpus pre-build in `MultiPathRecallIndex.__init__`; zero bypass switches.
  - Deeply frozen immutable `turn_record` copies inside `_VerifiedVisibleSnapshot` so caller
    in-place dict mutations cannot leak post-revocation text or bypass duplicate-ID checks.
  - Empty-slot `__slots__ = ("__weakref__",)` `WeakKeyDictionary`-backed `TrustedTokCache`
    immune to `copy`/`deepcopy`/`pickle`/`__init__` re-entry/`object.__setattr__`.
  - Full-chain duplicate `turn_id` rejection, strict rejection of invalid `None`/`NaN`/`Inf`/
    `10**400`/`bool` vector elements, `max_pool <= 0` safe empty return, read-only `visible_idfs`
    & `MultiPathResult`, and bounded LRU snapshot cache (`max_snapshots=8`).
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
import math
import numbers
from threading import Lock
import time
from types import MappingProxyType
from typing import Any, Sequence
import weakref

from ._frontier_tracks import (
    FrontierHyperParams,
    RC2HyperParams,
    SessionAuxData,
    SnapshotEpisodeAux,
    compute_frontier_fusion,
    compute_frontier_quotas,
    compute_rc2_fusion,
    compute_rc2_quotas,
    extract_temporal_anchors_rc2,
    retrieve_episode_cluster,
    retrieve_episode_cluster_rc2,
    retrieve_explicit_temporal_fast,
    retrieve_explicit_temporal_rc2,
    retrieve_session_spine,
    score_local_episode_ctx,
    score_sessions_hierarchical,
)
from ._intent_hints import (
    AllocationPlan,
    IntentHintAllocator,
    MAX_INTENT_HINTS,
    VALID_INTENT_HINTS,
    VALID_INTENT_HINT_SET,
    normalize_intent_hints,
)
from ._p0b1_tracks import (
    ENV_DOWNSTREAM_V2,
    ENV_FIX4_LEX_GRAPH,
    ENV_FRONTIER_ENABLED,
    ENV_FRONTIER_RECENCY_K,
    ENV_GA_ENABLED,
    ENV_MV_SEG_BOOST,
    ENV_MV_SIDECAR_PATH,
    ENV_P0B1_ENABLED,
    ENV_R4_GUARD,
    ENV_R5_D2_ENABLED,
    ENV_RC2_ENABLED,
    FacetRescueTrackClean,
    TemporalForwardUpdateTrackClean,
    adaptive_pool_size,
    canonical_p0b1_quotas,
    get_frontier_recency_k,
    get_mv_sidecar_path,
    is_downstream_v2_enabled,
    is_fix4_lex_graph_enabled,
    is_frontier_enabled,
    is_ga_enabled,
    is_mv_seg_boost_enabled,
    is_p0b1_enabled,
    is_r4_guard_enabled,
    is_r5_d2_enabled,
    is_rc2_enabled,
    steno_35_mode_override,
    weighted_interleave_union_capped,
)
from ._recall_temporal import (
    BROAD_SUMMARY_RE,
    _has_explicit_negated_cue,
    extract_temporal_anchors,
    has_broad_summary_cue,
    has_ordering_cue,
    has_temporal_cue,
)
from ._recall_tracks import (
    EntityPassageGraph2HopClean,
    FieldedBM25FClean,
    SessionBroadTrackClean,
    TemporalAnchorTrackClean,
    _canonical_quotas_for_pool,
)
from ._recall_utils import (
    NS_PER_MINUTE,
    _FIELD_MISSING,
    _HAS_NUMPY,
    _ISO_DATE_EXACT_RE,
    _SENT_SPLIT_RE,
    _SNAPSHOT_STATE_FIELDS,
    _deep_freeze,
    _parse_utc_date,
    _pjr_tokenize_lexical,
    _pjr_tokenize_lexical_cached,
    _py_dot,
    _py_mean_vec,
    _py_norm,
    _py_unit_vec,
    _safe_float,
    _safe_str,
    _sanitize_vec_1d,
    _sanitize_vec_2d,
    _snapshot_field_sig,
    _validate_now_str_strict,
    _validate_py_scalar_float,
    _validate_q_vec_1d_standalone,
    _validate_turn_vecs_2d,
    _validate_turns_sequence,
    _validate_unique_raw_turn_ids,
    _vec_dim,
    compute_turn_content_fingerprint,
    explain_turn_ineligibility,
    filter_eligible_indices,
    floor_utc_ns_to_minute,
    is_turn_eligible,
    np,
    parse_ascii_int_id,
    parse_exact_utc_ns,
    parse_utc_minute_ns,
    tokenize_lexical,
)

__all__ = [
    "AllocationPlan",
    "ENV_DOWNSTREAM_V2",
    "ENV_FIX4_LEX_GRAPH",
    "ENV_FRONTIER_ENABLED",
    "ENV_FRONTIER_RECENCY_K",
    "ENV_GA_ENABLED",
    "ENV_MV_SEG_BOOST",
    "ENV_MV_SIDECAR_PATH",
    "ENV_P0B1_ENABLED",
    "ENV_R4_GUARD",
    "ENV_R5_D2_ENABLED",
    "ENV_RC2_ENABLED",
    "EntityPassageGraph2HopClean",
    "FacetRescueTrackClean",
    "FieldedBM25FClean",
    "FrontierHyperParams",
    "IntentHintAllocator",
    "MAX_INTENT_HINTS",
    "MultiPathCandidate",
    "MultiPathConfig",
    "MultiPathConfigClean",
    "MultiPathRecallIndex",
    "MultiPathRecallIndexClean",
    "MultiPathResult",
    "NS_PER_MINUTE",
    "RC2HyperParams",
    "SessionAuxData",
    "SessionBroadTrackClean",
    "SnapshotEpisodeAux",
    "TemporalAnchorTrackClean",
    "TemporalForwardUpdateTrackClean",
    "TrustedTokCache",
    "VALID_INTENT_HINTS",
    "VALID_INTENT_HINT_SET",
    "_FIELD_MISSING",
    "_HAS_NUMPY",
    "_ISO_DATE_EXACT_RE",
    "_SENT_SPLIT_RE",
    "_SNAPSHOT_STATE_FIELDS",
    "_VerifiedVisibleSnapshot",
    "_canonical_quotas_for_pool",
    "_deep_freeze",
    "_parse_utc_date",
    "_pjr_tokenize_lexical",
    "_py_dot",
    "_py_mean_vec",
    "_py_norm",
    "_py_unit_vec",
    "_safe_float",
    "_safe_str",
    "_sanitize_vec_1d",
    "_sanitize_vec_2d",
    "_snapshot_field_sig",
    "_validate_now_str_strict",
    "_validate_py_scalar_float",
    "_validate_q_vec_1d_standalone",
    "_validate_turn_vecs_2d",
    "_validate_turns_sequence",
    "_validate_unique_raw_turn_ids",
    "_vec_dim",
    "adaptive_pool_size",
    "canonical_p0b1_quotas",
    "compute_turn_content_fingerprint",
    "explain_turn_ineligibility",
    "extract_temporal_anchors",
    "filter_eligible_indices",
    "floor_utc_ns_to_minute",
    "get_frontier_recency_k",
    "get_mv_sidecar_path",
    "has_broad_summary_cue",
    "has_ordering_cue",
    "has_temporal_cue",
    "is_downstream_v2_enabled",
    "is_fix4_lex_graph_enabled",
    "is_frontier_enabled",
    "is_ga_enabled",
    "is_mv_seg_boost_enabled",
    "is_p0b1_enabled",
    "is_r4_guard_enabled",
    "is_r5_d2_enabled",
    "is_rc2_enabled",
    "is_turn_eligible",
    "normalize_intent_hints",
    "np",
    "parse_ascii_int_id",
    "parse_exact_utc_ns",
    "parse_utc_minute_ns",
    "steno_35_mode_override",
    "tokenize_lexical",
    "weighted_interleave_union_capped",
]


@dataclass(frozen=True)
class MultiPathConfigClean:
    """Frozen configuration for Iter 4.7 audit-green multi-path recall.

    [A13] Both `MultiPathConfigClean(max_pool=160)` and `MultiPathConfigClean.for_pool(160)`
    resolve identically via `_canonical_quotas_for_pool(max_pool)`.
    """

    use_bm25f: bool = True
    use_2hop: bool = True
    use_temporal: bool = True
    use_session_broad: bool = True
    max_pool: int = 120
    quota_2hop: int | None = None
    quota_temporal: int | None = None
    quota_session_broad: int | None = None
    seed_top_k: int = 10
    # Iter 4 winning G2_sym_2step_ppr defaults
    use_sym_norm: bool = True
    ppr_steps: int = 2
    ppr_alpha: float = 0.25
    use_coherence_gate: bool = False
    coh_lambda: float = 0.5
    q_align_lambda: float = 0.5

    def __post_init__(self) -> None:
        q2, qt, qs = _canonical_quotas_for_pool(self.max_pool)
        if self.quota_2hop is None:
            object.__setattr__(self, "quota_2hop", q2)
        if self.quota_temporal is None:
            object.__setattr__(self, "quota_temporal", qt)
        if self.quota_session_broad is None:
            object.__setattr__(self, "quota_session_broad", qs)

    @classmethod
    def for_pool(cls, max_pool: int, **overrides: Any) -> "MultiPathConfigClean":
        """Canonical frozen quota presets to prevent cross-experiment quota drift (A13)."""
        q2, qt, qs = _canonical_quotas_for_pool(max_pool)
        base: dict[str, Any] = {
            "max_pool": max_pool,
            "quota_2hop": q2,
            "quota_temporal": qt,
            "quota_session_broad": qs,
        }
        base.update(overrides)
        return cls(**base)


@dataclass(frozen=True)
class MultiPathCandidate:
    """Truly immutable candidate record with separated independent `sources`, `entry_source`,
    explicit global/local indices, read-only `MappingProxyType` `turn_record`/`features`, and
    content fingerprint (N01/A17)."""

    turn_idx: int
    turn_id: int
    session: str
    sources: tuple[str, ...] = field(default_factory=tuple)
    entry_source: str = ""
    features: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    global_turn_idx: int = -1
    visible_local_idx: int = -1
    turn_record: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    content_fingerprint: str = ""
    winning_span: Mapping[str, Any] | None = None


# ---------------------------------------------------------------------------
# Empty-Slot WeakKeyDictionary TrustedTokCache (Audit-R8 P0-N01 Sealed)
# ---------------------------------------------------------------------------

_TOK_CACHE_MINT_TOKEN = object()
_TRUSTED_TOK_CACHE_STORE: weakref.WeakKeyDictionary[
    "TrustedTokCache",
    MappingProxyType[int, tuple[str, tuple[str, ...], tuple[str, ...], frozenset[str], frozenset[str], frozenset[str]]],
] = weakref.WeakKeyDictionary()


class TrustedTokCache(Mapping):
    """Sealed empty-slot token cache backed by module-private WeakKeyDictionary.

    Zero instance data slots (`__slots__ = ("__weakref__",)`), so even
    `object.__setattr__(cache, "_data", ...)` raises `AttributeError`.
    Also blocks re-initialization, shallow/deep copy, and pickle reduction.
    """

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        data: Mapping[
            int,
            tuple[str, tuple[str, ...], tuple[str, ...], frozenset[str], frozenset[str], frozenset[str]],
        ],
        _mint_token: object = None,
    ) -> None:
        if self in _TRUSTED_TOK_CACHE_STORE:
            raise TypeError("[N01] TrustedTokCache cannot be re-initialized")
        if _mint_token is not _TOK_CACHE_MINT_TOKEN:
            raise TypeError("[N01] TrustedTokCache can only be minted by MultiPathRecallIndex")
        _TRUSTED_TOK_CACHE_STORE[self] = MappingProxyType(dict(data))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("TrustedTokCache is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("TrustedTokCache is immutable")

    def __copy__(self) -> Any:
        raise TypeError("[N01] TrustedTokCache cannot be shallow-copied")

    def __deepcopy__(self, memo: Any) -> Any:
        raise TypeError("[N01] TrustedTokCache cannot be deep-copied")

    def __reduce__(self) -> Any:
        raise TypeError("[N01] TrustedTokCache cannot be pickled or reduced")

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise TypeError("[N01] TrustedTokCache cannot be pickled or reduced")

    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def _backing(self) -> MappingProxyType:
        backing = _TRUSTED_TOK_CACHE_STORE.get(self)
        if backing is None:
            raise TypeError("[N01] Unminted TrustedTokCache instance")
        return backing

    def __getitem__(
        self,
        key: int,
    ) -> tuple[str, tuple[str, ...], tuple[str, ...], frozenset[str], frozenset[str], frozenset[str]]:
        return self._backing()[key]

    def __iter__(self):
        return iter(self._backing())

    def __len__(self) -> int:
        return len(self._backing())

    def __repr__(self) -> str:
        backing = _TRUSTED_TOK_CACHE_STORE.get(self)
        return f"TrustedTokCache(len={len(backing) if backing is not None else 0})"


def is_trusted_tok_cache(obj: Any) -> bool:
    """Return True iff `obj` is an authentic minted TrustedTokCache registered in WeakKeyDictionary."""
    return type(obj) is TrustedTokCache and obj in _TRUSTED_TOK_CACHE_STORE


def _mint_trusted_tok_cache(
    data: Mapping[int, tuple[str, tuple[str, ...], tuple[str, ...], frozenset[str], frozenset[str], frozenset[str]]],
) -> TrustedTokCache:
    return TrustedTokCache(data, _TOK_CACHE_MINT_TOKEN)


@dataclass(frozen=True)
class MultiPathResult:
    """Immutable retrieval output with read-only visible-snapshot IDFs & channel telemetry."""

    candidates: tuple[MultiPathCandidate, ...]
    turn_ids: tuple[int, ...]
    pool_size: int
    track_counts: Mapping[str, int]
    temporal_triggered: bool
    session_broad_triggered: bool
    session_entropy: float
    elapsed_ms: float
    visible_idfs: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    elig_global_indices: tuple[int, ...] = field(default_factory=tuple)
    independent_channel_hits: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    track_diagnostics: Mapping[str, Mapping[str, int]] = field(default_factory=lambda: MappingProxyType({}))
    effective_now_ns: int | None = None
    visible_tok_cache: TrustedTokCache | None = None
    from_cache_hit: bool = False


_SNAPSHOT_FACTORY_TOKEN = object()


class MultiPathRecallIndexClean:
    """Strictly lazy visible-snapshot multi-path recall index (Audit-R8 Hardened, Dual-Mode).

    - Zero full-corpus pre-build in `__init__`; zero bypass switches.
    - Bounded `OrderedDict` LRU snapshot cache (`max_snapshots=8` default).
    - Live eligibility, duplicate-ID, and content-mutation detection on every call.
    """

    def __init__(
        self,
        turns: Sequence[dict[str, Any]],
        turn_vecs: Any,
        *,
        passage_norm_beta: float = 0.5,
        max_snapshots: int = 8,
    ) -> None:
        self._raw_turns = _validate_turns_sequence(turns)
        self.n_docs = len(self._raw_turns)
        clean_vecs, dense_dim = _validate_turn_vecs_2d(turn_vecs, self.n_docs)
        self._raw_turn_vecs = clean_vecs
        self._has_dense_vecs: bool = turn_vecs is not None
        self._dense_dim: int | None = dense_dim

        self.passage_norm_beta = float(passage_norm_beta)
        self._max_snapshots = max(1, int(max_snapshots))
        self._is_snapshot = False
        self._snapshot_now_ns: int | None = None
        self.local_to_global: tuple[int, ...] = tuple(range(self.n_docs))
        self._snapshot_cache: OrderedDict[
            tuple[tuple[int, ...], tuple[Any, ...], bool, bool, bool, bool],
            MultiPathRecallIndexClean,
        ] = OrderedDict()
        self._mv_sidecar_cache: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._mv_sidecar_cache_lock = Lock()
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_evictions = 0
        self._visible_tok_cache: TrustedTokCache | None = None
        self._tok_cache_built: bool = False
        self._last_tok_cache_hit: bool = False
        self._snap_fp_cache: dict[int, str] = {}
        self._snap_record_cache: dict[int, MappingProxyType] = {}
        self._snap_readonly_idfs: MappingProxyType | None = None
        self._snap_sent_sets_cache: dict[int, tuple[tuple[frozenset[str], ...], tuple[frozenset[str], ...]]] = {}

        # ZERO full-corpus pre-build in parent index
        self.turns: Any = self._raw_turns
        self.turn_vecs: Any = None
        self.turn_ids: list[int] = []
        self.turn_sessions: list[str] = []
        self.bm25f: Any = None
        self.graph_2hop: Any = None
        self.temporal: Any = None
        self.session_broad: Any = None

    def _get_self_tok_cache_with_hit(self) -> tuple[TrustedTokCache, bool]:
        if self._tok_cache_built and self._visible_tok_cache is not None:
            return self._visible_tok_cache, True
        self._visible_tok_cache = _mint_trusted_tok_cache(_token_rows(self.turns, self.turn_ids))
        self._tok_cache_built = True
        return self._visible_tok_cache, False

    def _get_self_tok_cache(self) -> TrustedTokCache:
        tok_cache, _ = self._get_self_tok_cache_with_hit()
        return tok_cache

    @property
    def last_tok_cache_hit(self) -> bool:
        """Return whether the most recent `get_visible_tok_cache_with_status` call hit cache."""
        return self._last_tok_cache_hit

    def get_cache_stats(self) -> dict[str, int]:
        """Return snapshot LRU cache size, capacity, hit/miss, and eviction counts."""
        return {
            "size": len(self._snapshot_cache),
            "max_snapshots": self._max_snapshots,
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "evictions": self._cache_evictions,
        }

    def clear_cache(self) -> None:
        """Clear all cached verified visible snapshots."""
        self._snapshot_cache.clear()
        with self._mv_sidecar_cache_lock:
            self._mv_sidecar_cache.clear()

    @staticmethod
    def _slice_visible_vecs(
        all_turn_vecs: Any,
        elig_clean: Sequence[int],
        *,
        expected_dim: int | None = None,
    ) -> Any:
        if all_turn_vecs is None:
            return None
        if len(elig_clean) == 0:
            if _HAS_NUMPY:
                d = expected_dim
                if (
                    d is None
                    and type(all_turn_vecs) is np.ndarray
                    and all_turn_vecs.ndim == 2
                    and all_turn_vecs.shape[1] > 0
                ):
                    d = int(all_turn_vecs.shape[1])
                elif d is None and type(all_turn_vecs) in (list, tuple) and len(all_turn_vecs) > 0:
                    try:
                        cand_d = len(all_turn_vecs[0])
                        if cand_d > 0:
                            d = int(cand_d)
                    except TypeError:
                        d = None
                if d is not None and d > 0:
                    z = np.zeros((0, d), dtype=np.float64)
                    z.setflags(write=False)
                    return z
                return ()
            return ()
        if (
            _HAS_NUMPY
            and type(all_turn_vecs) is np.ndarray
            and all_turn_vecs.ndim == 2
            and all_turn_vecs.shape[1] > 0
            and all_turn_vecs.dtype == np.float64
            and not all_turn_vecs.flags.writeable
            and len(elig_clean) == all_turn_vecs.shape[0]
            and elig_clean == tuple(range(all_turn_vecs.shape[0]))
        ):
            return all_turn_vecs
        if _HAS_NUMPY and type(all_turn_vecs) is np.ndarray:
            if all_turn_vecs.ndim != 2 or all_turn_vecs.shape[1] == 0:
                raise ValueError(f"[A07] Invalid 2D turn_vecs shape {all_turn_vecs.shape}")
            if max(elig_clean) >= all_turn_vecs.shape[0]:
                raise ValueError(
                    f"[A07] turn_vecs row count {all_turn_vecs.shape[0]} < max visible index {max(elig_clean)}",
                )
            sliced_np = np.array(all_turn_vecs[list(elig_clean)], dtype=np.float64, copy=True)
            sliced_np.setflags(write=False)
            return sliced_np
        if len(all_turn_vecs) <= max(elig_clean):
            raise ValueError(
                f"[A07] turn_vecs row count {len(all_turn_vecs)} <= max visible index {max(elig_clean)}",
            )
        return tuple(all_turn_vecs[i] for i in elig_clean)

    def _normalize_elig(self, elig_indices: Sequence[int] | None) -> list[int]:
        if elig_indices is None:
            return list(range(self.n_docs))
        seen: set[int] = set()
        out: list[int] = []
        for raw_i in elig_indices:
            if isinstance(raw_i, bool) or not isinstance(raw_i, numbers.Integral):
                continue
            i = int(raw_i)
            if 0 <= i < self.n_docs and i not in seen:
                seen.add(i)
                out.append(i)
        return out

    def _verify_elig_for_now(
        self,
        elig_clean: list[int],
        now_str: Any,
    ) -> tuple[list[int], int | None, tuple[Any, ...]]:
        """Live boundary eligibility + duplicate-ID + exact structured content-state signature verification."""
        if not isinstance(now_str, str):
            return [], None, ()
        now_ns = parse_exact_utc_ns(now_str)
        if now_ns is None:
            return [], None, ()
        raw_turns = self._raw_turns
        verified: list[int] = []
        seen_tids: set[int] = set()
        state_entries = []

        def add_signature(tid, turn):
            fields = tuple(_snapshot_field_sig(turn.get(k, _FIELD_MISSING)) for k in _SNAPSHOT_STATE_FIELDS)
            state_entries.append((tid, fields))

        for i in elig_clean:
            t = raw_turns[i]
            if explain_turn_ineligibility(t, now_ns) is not None:
                continue
            tid = parse_ascii_int_id(t["id"])
            if tid in seen_tids:
                raise ValueError(f"[R5-N01] Duplicate visible turn_id detected: {tid}")
            seen_tids.add(tid)
            verified.append(i)
            if not self._is_snapshot:
                add_signature(tid, t)
        # All three callers discard the sub-snapshot key on a complete frozen view.
        # Only defer hashing for immutable turns; every timestamp, permission and ID is still checked.
        if self._is_snapshot and (len(verified) != self.n_docs or verified != list(range(self.n_docs))):
            for i in verified:
                add_signature(parse_ascii_int_id(raw_turns[i]["id"]), raw_turns[i])
        return verified, now_ns, tuple(state_entries)

    @classmethod
    def from_visible_subset(
        cls,
        all_turns: Sequence[dict[str, Any]],
        all_turn_vecs: Any,
        elig_indices: Sequence[int],
        *,
        now_str: Any = None,
        passage_norm_beta: float = 0.5,
    ) -> "MultiPathRecallIndexClean":
        """Construct an isolated verified visible snapshot with zero bypass switches."""
        turns_list = _validate_turns_sequence(all_turns, label="all_turns")
        n_all = len(turns_list)
        clean_all_vecs, parent_dense_dim = _validate_turn_vecs_2d(all_turn_vecs, n_all)
        now_ns = _validate_now_str_strict(now_str)
        seen: set[int] = set()
        seen_tids: set[int] = set()
        elig_clean: list[int] = []
        for raw_i in elig_indices:
            if isinstance(raw_i, bool) or not isinstance(raw_i, numbers.Integral):
                continue
            i = int(raw_i)
            if 0 <= i < n_all and i not in seen:
                t = all_turns[i]
                if explain_turn_ineligibility(t, now_ns) is not None:
                    continue
                tid = parse_ascii_int_id(t["id"])
                if tid in seen_tids:
                    raise ValueError(f"[R5-N01] Duplicate visible turn_id detected: {tid}")
                seen_tids.add(tid)
                seen.add(i)
                elig_clean.append(i)
        vis_turns = [all_turns[i] for i in elig_clean]
        vis_vecs = cls._slice_visible_vecs(clean_all_vecs, elig_clean, expected_dim=parent_dense_dim)
        return _VerifiedVisibleSnapshot(
            vis_turns,
            vis_vecs,
            passage_norm_beta=passage_norm_beta,
            local_to_global=tuple(elig_clean),
            snapshot_now_ns=now_ns,
            inherited_dense_dim=parent_dense_dim,
            _factory_token=_SNAPSHOT_FACTORY_TOKEN,
        )

    def _get_visible_snapshot(
        self,
        elig_key: tuple[int, ...],
        now_ns: int | None,
        state_sig: tuple[Any, ...],
    ) -> tuple["MultiPathRecallIndexClean", bool]:
        # Static tracks depend ONLY on verified visible turns (`elig_key` + `state_sig`) and
        # mode flags — never on wall-clock `now_ns` (causality is re-verified live on every
        # call in `_verify_elig_for_now` before reaching this cache).
        cache_key = (
            elig_key,
            state_sig,
            is_p0b1_enabled(),
            is_fix4_lex_graph_enabled(),
            is_frontier_enabled(),
            is_rc2_enabled(),
        )
        snap = self._snapshot_cache.get(cache_key)
        if snap is not None:
            self._snapshot_cache.move_to_end(cache_key)
            self._cache_hits += 1
            return snap, True
        self._cache_misses += 1
        vis_turns = [self._raw_turns[i] for i in elig_key]
        vis_vecs = self._slice_visible_vecs(
            self._raw_turn_vecs,
            elig_key,
            expected_dim=self._dense_dim,
        )
        snap = _VerifiedVisibleSnapshot(
            vis_turns,
            vis_vecs,
            passage_norm_beta=self.passage_norm_beta,
            local_to_global=elig_key,
            snapshot_now_ns=now_ns,
            inherited_dense_dim=self._dense_dim,
            _factory_token=_SNAPSHOT_FACTORY_TOKEN,
        )
        self._snapshot_cache[cache_key] = snap
        while len(self._snapshot_cache) > self._max_snapshots:
            self._snapshot_cache.popitem(last=False)
            self._cache_evictions += 1
        return snap, False

    def get_visible_tok_cache_with_status(
        self,
        elig_indices: Sequence[int] | None = None,
        now_str: Any = None,
    ) -> tuple[TrustedTokCache, bool]:
        """Return `(TrustedTokCache, cache_hit)` strictly scoped to verified visible turns."""
        if not self._is_snapshot:
            _validate_turns_sequence(self._raw_turns)
        _validate_now_str_strict(now_str)
        if elig_indices is None:
            if self._is_snapshot:
                elig_clean = list(range(self.n_docs))
            else:
                self._last_tok_cache_hit = False
                return _mint_trusted_tok_cache({}), False
        else:
            elig_clean = self._normalize_elig(elig_indices)
            if not elig_clean:
                self._last_tok_cache_hit = False
                return _mint_trusted_tok_cache({}), False

        elig_verified, now_ns, state_sig = self._verify_elig_for_now(elig_clean, now_str)
        if not elig_verified:
            self._last_tok_cache_hit = False
            return _mint_trusted_tok_cache({}), False

        if self._is_snapshot and len(elig_verified) == self.n_docs and elig_verified == list(range(self.n_docs)):
            tok_cache, hit = self._get_self_tok_cache_with_hit()
            self._last_tok_cache_hit = hit
            return tok_cache, hit
        snap, _ = self._get_visible_snapshot(tuple(elig_verified), now_ns, state_sig)
        tok_cache, hit = getattr(snap, "_get_self_tok_cache_with_hit")()
        self._last_tok_cache_hit = hit
        return tok_cache, hit

    def get_visible_tok_cache(
        self,
        elig_indices: Sequence[int] | None = None,
        now_str: Any = None,
    ) -> TrustedTokCache:
        """Return a `TrustedTokCache` strictly scoped to verified visible turns."""
        tok_cache, _ = self.get_visible_tok_cache_with_status(elig_indices, now_str)
        return tok_cache

    def get_visible_idfs(
        self,
        elig_indices: Sequence[int] | None = None,
        now_str: Any = None,
    ) -> Mapping[str, float]:
        """Return read-only IDF lookup strictly computed over verified visible turns."""
        if not self._is_snapshot:
            _validate_turns_sequence(self._raw_turns)
        _validate_now_str_strict(now_str)
        if elig_indices is None:
            if self._is_snapshot:
                elig_clean = list(range(self.n_docs))
            else:
                return MappingProxyType({})
        else:
            elig_clean = self._normalize_elig(elig_indices)
            if not elig_clean:
                return MappingProxyType({})
        elig_verified, now_ns, state_sig = self._verify_elig_for_now(elig_clean, now_str)
        if not elig_verified:
            return MappingProxyType({})
        if self._is_snapshot and len(elig_verified) == self.n_docs and elig_verified == list(range(self.n_docs)):
            return (
                self._snap_readonly_idfs
                if self._snap_readonly_idfs is not None
                else MappingProxyType(dict(self.bm25f.idfs))
            )
        snap, _ = self._get_visible_snapshot(tuple(elig_verified), now_ns, state_sig)
        snap_ro_idfs = getattr(snap, "_snap_readonly_idfs", None)
        return snap_ro_idfs if snap_ro_idfs is not None else MappingProxyType(dict(snap.bm25f.idfs))

    @staticmethod
    def _weighted_interleave_union(
        order_dense: list[int],
        order_lex: list[int],
        limit: int,
        *,
        valid_lex: set[int] | None = None,
        dense_step: int = 2,
        lex_step: int = 1,
    ) -> list[int]:
        if limit <= 0:
            return []
        out: list[int] = []
        seen: set[int] = set()
        ia, ib = 0, 0
        na, nb = len(order_dense), len(order_lex)
        while len(out) < limit and (ia < na or ib < nb):
            taken_a = 0
            while taken_a < dense_step and ia < na and len(out) < limit:
                x = order_dense[ia]
                ia += 1
                if x not in seen:
                    seen.add(x)
                    out.append(x)
                    taken_a += 1
            taken_b = 0
            while taken_b < lex_step and ib < nb and len(out) < limit:
                y = order_lex[ib]
                ib += 1
                if (valid_lex is None or y in valid_lex) and y not in seen:
                    seen.add(y)
                    out.append(y)
                    taken_b += 1
            if ia >= na and (valid_lex is not None and ib >= nb):
                break
        return out

    def _get_sent_sets_cached(self, local_idx: int) -> tuple[tuple[frozenset[str], ...], tuple[frozenset[str], ...]]:
        cached = self._snap_sent_sets_cache.get(local_idx)
        if cached is not None:
            return cached
        t_vis = self.turns[local_idx]
        u_txt = _safe_str(t_vis.get("user"))
        a_txt = _safe_str(t_vis.get("assistant"))[:800]
        val = _sent_sets_for_texts_cached(u_txt, a_txt)
        self._snap_sent_sets_cache[local_idx] = val
        return val

    def _get_safe_record_cached(self, local_idx: int) -> tuple[str, MappingProxyType]:
        rec = self._snap_record_cache.get(local_idx)
        if rec is not None:
            return self._snap_fp_cache[local_idx], rec
        t_vis = self.turns[local_idx]
        tid = self.turn_ids[local_idx]
        u_txt = _safe_str(t_vis.get("user"))
        a_txt = _safe_str(t_vis.get("assistant"))
        c_fp = compute_turn_content_fingerprint(tid, u_txt, a_txt)
        u_sents, a_sents = self._get_sent_sets_cached(local_idx)
        safe_record = MappingProxyType(
            {
                "id": tid,
                "session": self.turn_sessions[local_idx],
                "user": u_txt,
                "assistant": a_txt,
                "content_fingerprint": c_fp,
                "_u_sent_sets": u_sents,
                "_a_sent_sets": a_sents,
            },
        )
        self._snap_fp_cache[local_idx] = c_fp
        self._snap_record_cache[local_idx] = safe_record
        return c_fp, safe_record

    def _score_stage1_dense_and_lex(
        self,
        query: Any,
        q_clean: Any,
        cfg: MultiPathConfigClean,
    ) -> tuple[Any, Any, str, list[int], list[int], set[int], Any, Any, Any, list[int]]:
        n_docs = self.n_docs
        if _HAS_NUMPY and isinstance(self.turn_vecs, np.ndarray):
            dense_raw = self.turn_vecs @ q_clean
            dense_scores: Any = np.nan_to_num(dense_raw.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
            if cfg.use_bm25f:
                lex_scores: Any = self.bm25f.score_all(query)
                lex_name = "bm25f"
            else:
                lex_scores = self.bm25f.score_single_field(query)
                lex_name = "bm25"

            dense_order_arr = np.argsort(-dense_scores, kind="mergesort")
            lex_order_arr = np.argsort(-lex_scores, kind="mergesort")
            dense_order = dense_order_arr.tolist()
            lex_order = lex_order_arr.tolist()
            lex_pos_set = set(np.flatnonzero(lex_scores > 0.0).tolist())

            dense_rank_arr: Any = np.empty(n_docs, dtype=np.int32)
            dense_rank_arr[dense_order_arr] = np.arange(1, n_docs + 1, dtype=np.int32)
            lex_rank_arr: Any = np.empty(n_docs, dtype=np.int32)
            lex_rank_arr[lex_order_arr] = np.arange(1, n_docs + 1, dtype=np.int32)

            d_lo, d_hi = float(dense_scores.min()), float(dense_scores.max())
            l_lo, l_hi = float(lex_scores.min()), float(lex_scores.max())
            d_span = (d_hi - d_lo) if (d_hi - d_lo) > 1e-9 else 1.0
            l_span = (l_hi - l_lo) if (l_hi - l_lo) > 1e-9 else 1.0
            dn = (dense_scores - d_lo) / d_span
            ln = np.where(lex_scores > 0.0, (lex_scores - l_lo) / l_span, 0.0)
            base_rel: Any = 0.65 * dn + 0.35 * ln
            stage1_order = np.argsort(-base_rel, kind="mergesort").tolist()
        else:
            turn_vecs_seq: Sequence[Any] = self.turn_vecs if self.turn_vecs is not None else ()
            dense_scores = [v if math.isfinite(v) else 0.0 for v in (_py_dot(tv, q_clean) for tv in turn_vecs_seq)]
            if cfg.use_bm25f:
                lex_scores = self.bm25f.score_all(query)
                lex_name = "bm25f"
            else:
                lex_scores = self.bm25f.score_single_field(query)
                lex_name = "bm25"

            dense_order = sorted(range(n_docs), key=lambda i: -dense_scores[i])
            lex_order = sorted(range(n_docs), key=lambda i: -lex_scores[i])
            lex_pos_set = {i for i, v in enumerate(lex_scores) if v > 0.0}

            dense_rank_arr = [0] * n_docs
            for rk, i in enumerate(dense_order, 1):
                dense_rank_arr[i] = rk
            lex_rank_arr = [0] * n_docs
            for rk, i in enumerate(lex_order, 1):
                lex_rank_arr[i] = rk

            d_lo, d_hi = min(dense_scores), max(dense_scores)
            l_lo, l_hi = min(lex_scores), max(lex_scores)
            d_span = (d_hi - d_lo) if (d_hi - d_lo) > 1e-9 else 1.0
            l_span = (l_hi - l_lo) if (l_hi - l_lo) > 1e-9 else 1.0
            base_rel = [
                0.65 * ((dense_scores[i] - d_lo) / d_span)
                + 0.35 * (((lex_scores[i] - l_lo) / l_span) if lex_scores[i] > 0.0 else 0.0)
                for i in range(n_docs)
            ]
            stage1_order = sorted(range(n_docs), key=lambda i: -base_rel[i])
        return (
            dense_scores,
            lex_scores,
            lex_name,
            dense_order,
            lex_order,
            lex_pos_set,
            dense_rank_arr,
            lex_rank_arr,
            base_rel,
            stage1_order,
        )

    @staticmethod
    def _append_track_cands(
        cands: Sequence[int],
        max_pool: int,
        selected_set: set[int],
        entry_source: dict[int, str],
        source_name: str,
        track_counts: dict[str, int],
        count_key: str,
        *,
        limit: int | None = None,
    ) -> None:
        taken = 0
        for i in cands:
            if len(selected_set) >= max_pool:
                break
            if limit is not None and taken >= limit:
                break
            if i in selected_set:
                continue
            selected_set.add(i)
            entry_source[i] = source_name
            track_counts[count_key] += 1
            taken += 1

    def _get_or_build_mv_visible_inputs(self) -> tuple[list[Any], dict[int, str], dict[int, int]]:
        """Lazily build verified-visible `TurnInput` list and SHA-256 map strictly inside snapshot."""
        cached = getattr(self, "_mv_visible_cache", None)
        if cached is not None:
            return cached
        lock = getattr(self, "_mv_visible_lock", None)
        if lock is None:
            lock = Lock()
            self._mv_visible_lock = lock
        with lock:
            cached = getattr(self, "_mv_visible_cache", None)
            if cached is not None:
                return cached
            from ..steno_v3.multiview_sidecar import TurnInput, compute_source_sha256

            t_inputs: list[Any] = []
            sha_by_tid: dict[int, str] = {}
            tid_to_local: dict[int, int] = {}
            for local_i, t_vis in enumerate(self.turns):
                tid = int(self.turn_ids[local_i])
                u_txt = _safe_str(t_vis.get("user"))
                a_txt = _safe_str(t_vis.get("assistant"))
                sess = self.turn_sessions[local_i]
                path_v = _safe_str(t_vis.get("path"))
                sl = int(t_vis.get("start_line") or tid) if not isinstance(t_vis.get("start_line"), bool) else tid
                el = int(t_vis.get("end_line") or tid) if not isinstance(t_vis.get("end_line"), bool) else tid
                d_tag = _safe_str(t_vis.get("date") or _safe_str(t_vis.get("spoken_at"))[:10])
                ti = TurnInput(
                    chunk_id=f"{path_v}:t{tid}" if path_v else f"t{tid}",
                    turn_id=tid,
                    session_id=sess,
                    path=path_v,
                    user_text=u_txt,
                    assistant_text=a_txt,
                    start_line=sl,
                    end_line=el,
                    date_tag=d_tag,
                )
                t_inputs.append(ti)
                sha_by_tid[tid] = compute_source_sha256(u_txt, a_txt)
                tid_to_local[tid] = local_i
            val = (t_inputs, sha_by_tid, tid_to_local)
            self._mv_visible_cache = val
            return val

    def _resolve_mv_attachment(
        self,
        *,
        q_clean: Any,
        mv_sidecar: Any = None,
        loaded_mv_sidecar: Any = None,
        mv_path_key: str | None = None,
        q_vec_512: Any = None,
    ) -> tuple[bool, Any, dict[int, int] | None]:
        """Resolve optional P0-B2 v2 read-only sidecar attachment with strict fail-safe fallback.

        Returns `(mv_requested, mv_score_result_or_none, tid_to_local_or_none)`.
        NEVER raises on missing, corrupt, wrong-dim, or sha256-mismatched sidecars.
        """
        import os
        from pathlib import Path

        env_path = get_mv_sidecar_path()
        raw_arg = loaded_mv_sidecar if loaded_mv_sidecar is not None else mv_sidecar
        if isinstance(raw_arg, str) and not raw_arg.strip():
            raw_arg = None
        mv_requested = (raw_arg is not None) or bool(env_path)
        if not mv_requested:
            return False, None, None

        try:
            from ..steno_v3.multiview_sidecar import (
                derive_mrl_qvec_512,
                is_valid_loaded_sidecar,
                load_sidecar_for_path,
                score_multiview_features_v2,
            )

            # 1. Resolve 512-d unit query vector (explicit q_vec_512 or MRL prefix slice of q_clean)
            if q_vec_512 is not None:
                try:
                    q512_len = len(q_vec_512)
                except TypeError:
                    q512_len = 0
                q512 = derive_mrl_qvec_512(q_vec_512, dim=512) if q512_len == 512 else None
            elif getattr(self, "_has_dense_vecs", True):
                q512 = derive_mrl_qvec_512(q_clean, dim=512)
            else:
                q512 = None
            if q512 is None:
                return True, None, None

            # 2. Resolve loaded sidecar (pre-loaded tuple OR read-only SQLite file path)
            loaded: Any = None
            if raw_arg is not None and not isinstance(raw_arg, (str, Path)):
                if is_valid_loaded_sidecar(raw_arg, expected_dim=512):
                    loaded = raw_arg
                else:
                    return True, None, None
            else:
                db_path_str = str(raw_arg) if raw_arg is not None else env_path
                p = Path(db_path_str)
                try:
                    st = os.stat(p)
                except OSError:
                    return True, None, None
                eff_path_key = mv_path_key
                if eff_path_key is None:
                    eff_path_key = _safe_str(self.turns[0].get("path")) if self.n_docs > 0 else ""
                c_key = (str(p), str(eff_path_key), int(st.st_mtime_ns), int(st.st_size))
                cache = getattr(self, "_mv_sidecar_cache", None)
                lock = getattr(self, "_mv_sidecar_cache_lock", None)
                if cache is not None and lock is not None:
                    with lock:
                        if c_key in cache:
                            cache.move_to_end(c_key)
                            loaded = cache[c_key]
                if loaded is None:
                    loaded = load_sidecar_for_path(
                        p,
                        str(eff_path_key),
                        expected_model_space_id=None,
                        expected_dim=512,
                    )
                    if loaded is None:
                        return True, None, None
                    if cache is not None and lock is not None:
                        with lock:
                            cache[c_key] = loaded
                            cache.move_to_end(c_key)
                            while len(cache) > 8:
                                cache.popitem(last=False)

            t_inputs, sha_by_tid, tid_to_local = self._get_or_build_mv_visible_inputs()
            mv_res = score_multiview_features_v2(
                visible_turns=t_inputs,
                query_vec_512=q512,
                loaded_sidecar=loaded,
                precomputed_sha_by_tid=sha_by_tid,
            )
            return True, mv_res, tid_to_local
        except Exception:
            return True, None, None

    def _retrieve_on_full_snapshot(
        self,
        query: Any,
        q_vec: Any,
        now_str: Any,
        cfg: MultiPathConfigClean,
        *,
        effective_now_ns: int | None = None,
        from_cache_hit: bool = False,
        mv_sidecar: Any = None,
        loaded_mv_sidecar: Any = None,
        mv_path_key: str | None = None,
        q_vec_512: Any = None,
        mv_seg_boost: bool | None = None,
        intent_hints: Sequence[str] | None = None,
    ) -> MultiPathResult:
        t0 = time.perf_counter()
        n_docs = self.n_docs
        readonly_idfs = (
            self._snap_readonly_idfs
            if self._snap_readonly_idfs is not None
            else (MappingProxyType(dict(self.bm25f.idfs)) if self.bm25f is not None else MappingProxyType({}))
        )
        if n_docs == 0 or cfg.max_pool <= 0:
            return MultiPathResult(
                (),
                (),
                0,
                MappingProxyType({}),
                False,
                False,
                0.0,
                0.0,
                visible_idfs=readonly_idfs,
                elig_global_indices=self.local_to_global,
                effective_now_ns=effective_now_ns,
                from_cache_hit=from_cache_hit,
            )

        max_pool = min(cfg.max_pool, n_docs)
        vis_tok_cache = self._get_self_tok_cache()
        dim = _vec_dim(self.turn_vecs)
        if getattr(self, "_has_dense_vecs", True):
            q_clean = _sanitize_vec_1d(q_vec, dim)
        else:
            if q_vec is not None:
                # Lexical-only mode (turn_vecs=None): still strictly validate q_vec is a finite 1D vector,
                # without imposing a synthetic dim==1 constraint from the zero-vector placeholder.
                _validate_q_vec_1d_standalone(q_vec)
            q_clean = _sanitize_vec_1d(None, dim)

        (
            dense_scores,
            lex_scores,
            lex_name,
            dense_order,
            lex_order,
            lex_pos_set,
            dense_rank_arr,
            lex_rank_arr,
            base_rel,
            stage1_order,
        ) = self._score_stage1_dense_and_lex(query, q_clean, cfg)

        elig_indices = list(range(n_docs))
        elig_set = set(elig_indices)
        rc2_on = is_rc2_enabled()
        frontier_on = is_frontier_enabled()
        p0b1_on = is_p0b1_enabled()
        r4_guard_on = is_r4_guard_enabled()
        norm_hints = normalize_intent_hints(intent_hints)

        # Optional P0-B2 v2 read-only sidecar attachment (default OFF)
        mv_requested, mv_res, mv_tid_to_local = self._resolve_mv_attachment(
            q_clean=q_clean,
            mv_sidecar=mv_sidecar,
            loaded_mv_sidecar=loaded_mv_sidecar,
            mv_path_key=mv_path_key,
            q_vec_512=q_vec_512,
        )
        mv_seg_boost_eff = (
            bool(mv_seg_boost) if mv_seg_boost is not None else is_mv_seg_boost_enabled()
        )
        mv_seg_cands_local: list[int] = []
        mv_seg_score_map: dict[int, float] = {}
        if mv_seg_boost_eff and mv_res is not None and mv_tid_to_local is not None:
            from ..steno_v3.multiview_sidecar import build_mv_seg_top2_order

            base_rel_by_tid = {self.turn_ids[i]: float(base_rel[i]) for i in range(n_docs)}
            seg_tids, seg_scores_tid = build_mv_seg_top2_order(mv_res, base_rel_by_tid=base_rel_by_tid, limit=400)
            for tid in seg_tids:
                loc = mv_tid_to_local.get(tid)
                if loc is not None:
                    mv_seg_cands_local.append(loc)
                    mv_seg_score_map[loc] = float(seg_scores_tid.get(tid, 0.0))

        # Frontier / RC2-specific state (populated only when FRONTIER=1 or RC2=1)
        aux: SnapshotEpisodeAux | None = None
        d_unit: Any = None
        ctx5_scores: Any = None
        ctx9_scores: Any = None
        ctx_blend: Any = None
        ctx_order: list[int] = []
        q_anc: dict[str, Any] = {}
        now_ord: int | None = None
        has_explicit_q_time = False
        q_ctx = 0
        q_ep = 0
        q_spine = 0
        q_mv_seg = 0
        q_rec = 0

        if rc2_on:
            aux = self._get_or_build_episode_aux()
            d_unit, ctx5_scores, ctx9_scores, ctx_blend, ctx_order = score_local_episode_ctx(
                aux,
                dense_scores,
                q_clean,
                has_dense_vecs=getattr(self, "_has_dense_vecs", True),
            )
            now_date = _parse_utc_date(now_str)
            now_ord = now_date.toordinal() if now_date is not None else None
            q_anc = extract_temporal_anchors_rc2(query, now_date, respect_negation=True)
            has_explicit_q_time = bool(
                q_anc["intervals"] or q_anc["months"] or q_anc["years"] or q_anc["weekdays"]
            )
            has_temp_any = has_explicit_q_time or has_temporal_cue(query) or has_ordering_cue(query)
            has_broad_cue = has_broad_summary_cue(query) and not _has_explicit_negated_cue(query, BROAD_SUMMARY_RE)

            req_mv_seg_q = (
                (16 if cfg.max_pool >= 240 else (8 if cfg.max_pool >= 180 else (4 if cfg.max_pool >= 120 else 0)))
                if mv_seg_cands_local
                else 0
            )
            fq = compute_rc2_quotas(
                cfg.max_pool,
                max_pool,
                has_explicit_q_time=has_explicit_q_time,
                has_temp_any=has_temp_any,
                has_broad_cue=has_broad_cue,
                recency_k=get_frontier_recency_k(),
                use_2hop=cfg.use_2hop,
                use_temporal=cfg.use_temporal,
                use_session_broad=cfg.use_session_broad,
                mv_seg_quota=req_mv_seg_q,
            )
            if norm_hints:
                fq = IntentHintAllocator().compute_quotas(
                    fq,
                    target_pool=cfg.max_pool,
                    max_pool=max_pool,
                    hints=norm_hints,
                )
            core_base_cap = fq["core_base_cap"]
            q_facet = fq["facet"]
            q_2hop = fq["2hop"]
            q_temp = fq["temporal"]
            q_fwd = fq["temporal_fwd"]
            q_broad = fq["session_broad"]
            q_ctx = fq["ctx_episode"]
            q_ep = fq["episode_cluster"]
            q_spine = fq.get("sess_spine", 0)
            q_mv_seg = fq.get("mv_seg", 0)
            q_rec = fq["recency_tail"]

            eff_soft_cap = 3
            if len(aux.sess_turns) < 6:
                eff_soft_cap = 0
            else:
                top30 = stage1_order[:30]
                if top30:
                    cnts = Counter(self.turn_sessions[i] for i in top30)
                    if (max(cnts.values()) / float(len(top30))) <= 0.50:
                        eff_soft_cap = 0

            base_core, overflow_core = weighted_interleave_union_capped(
                dense_order,
                lex_order,
                core_base_cap,
                turn_sessions=self.turn_sessions,
                session_soft_cap=eff_soft_cap,
                valid_lex=lex_pos_set,
            )
            selected_set = set(base_core)
            entry_source: dict[int, str] = {i: "base_core" for i in base_core}
            track_counts = {
                "base_core": len(base_core),
                "recency_tail": 0,
                "facet_rescue": 0,
                "ctx_episode": 0,
                "2hop": 0,
                "temporal": 0,
                "temporal_fwd": 0,
                "episode_cluster": 0,
                "sess_spine": 0,
                "session_broad": 0,
                "base_backfill": 0,
            }
            if q_mv_seg > 0:
                track_counts["mv_seg"] = 0
        elif frontier_on:
            aux = self._get_or_build_episode_aux()
            d_unit, ctx5_scores, ctx9_scores, ctx_blend, ctx_order = score_local_episode_ctx(
                aux,
                dense_scores,
                q_clean,
                has_dense_vecs=getattr(self, "_has_dense_vecs", True),
            )
            now_date = _parse_utc_date(now_str)
            q_anc = extract_temporal_anchors(query, now_date, respect_negation=True)
            has_explicit_q_time = bool(
                q_anc["intervals"] or q_anc["months"] or q_anc["years"] or q_anc["weekdays"]
            )
            has_temp_any = has_explicit_q_time or has_temporal_cue(query) or has_ordering_cue(query)
            has_broad_cue = has_broad_summary_cue(query) and not _has_explicit_negated_cue(query, BROAD_SUMMARY_RE)

            fq = compute_frontier_quotas(
                cfg.max_pool,
                max_pool,
                has_explicit_q_time=has_explicit_q_time,
                has_temp_any=has_temp_any,
                has_broad_cue=has_broad_cue,
                recency_k=get_frontier_recency_k(),
                use_2hop=cfg.use_2hop,
                use_temporal=cfg.use_temporal,
                use_session_broad=cfg.use_session_broad,
            )
            core_base_cap = fq["core_base_cap"]
            q_facet = fq["facet"]
            q_2hop = fq["2hop"]
            q_temp = fq["temporal"]
            q_fwd = fq["temporal_fwd"]
            q_broad = fq["session_broad"]
            q_ctx = fq["ctx_episode"]
            q_ep = fq["episode_cluster"]
            q_rec = fq["recency_tail"]

            eff_soft_cap = 3
            if len(set(self.turn_sessions)) < 6:
                eff_soft_cap = 0
            else:
                top30 = stage1_order[:30]
                if top30:
                    cnts = Counter(self.turn_sessions[i] for i in top30)
                    if (max(cnts.values()) / float(len(top30))) <= 0.50:
                        eff_soft_cap = 0

            base_core, overflow_core = weighted_interleave_union_capped(
                dense_order,
                lex_order,
                core_base_cap,
                turn_sessions=self.turn_sessions,
                session_soft_cap=eff_soft_cap,
                valid_lex=lex_pos_set,
            )
            selected_set = set(base_core)
            entry_source: dict[int, str] = {i: "base_core" for i in base_core}
            track_counts = {
                "base_core": len(base_core),
                "recency_tail": 0,
                "facet_rescue": 0,
                "ctx_episode": 0,
                "2hop": 0,
                "temporal": 0,
                "temporal_fwd": 0,
                "episode_cluster": 0,
                "session_broad": 0,
                "base_backfill": 0,
            }
        elif p0b1_on:
            cq = canonical_p0b1_quotas(cfg.max_pool)
            q_facet = cq["facet"]
            q_2hop = cq["2hop"] if cfg.use_2hop else 0
            q_temp = cq["temporal"] if cfg.use_temporal else 0
            q_fwd = cq["temporal_fwd"]
            q_broad = cq["session_broad"] if cfg.use_session_broad else 0
            bf_reserve = cq["backfill_reserve"]
            reserved = q_facet + q_2hop + q_temp + q_fwd + q_broad + bf_reserve
            if reserved < max_pool:
                core_base_cap = max_pool - reserved
            else:
                core_base_cap = max(1, int(math.ceil(0.45 * max_pool)))
            core_base_cap = min(max_pool, max(0, core_base_cap))

            eff_soft_cap = 3
            if len(set(self.turn_sessions)) < 6:
                eff_soft_cap = 0
            else:
                top30 = stage1_order[:30]
                if top30:
                    cnts = Counter(self.turn_sessions[i] for i in top30)
                    if (max(cnts.values()) / float(len(top30))) <= 0.50:
                        eff_soft_cap = 0

            base_core, overflow_core = weighted_interleave_union_capped(
                dense_order,
                lex_order,
                core_base_cap,
                turn_sessions=self.turn_sessions,
                session_soft_cap=eff_soft_cap,
                valid_lex=lex_pos_set,
            )
            selected_set = set(base_core)
            entry_source = {i: "base_core" for i in base_core}
            track_counts = {
                "base_core": len(base_core),
                "facet_rescue": 0,
                "2hop": 0,
                "temporal": 0,
                "temporal_fwd": 0,
                "session_broad": 0,
                "base_backfill": 0,
            }
        else:
            q_facet = 0
            q_fwd = 0
            q_2hop = int(cfg.quota_2hop or 0) if cfg.use_2hop else 0
            q_temp = int(cfg.quota_temporal or 0) if cfg.use_temporal else 0
            q_broad = int(cfg.quota_session_broad or 0) if cfg.use_session_broad else 0
            reserved = q_2hop + q_temp + q_broad
            if reserved < max_pool:
                core_base_cap = max_pool - reserved
            else:
                core_base_cap = max(1, int(math.ceil(0.50 * max_pool)))
            core_base_cap = min(max_pool, max(0, core_base_cap))
            base_core = self._weighted_interleave_union(dense_order, lex_order, core_base_cap, valid_lex=lex_pos_set)
            overflow_core: list[int] = []
            selected_set = set(base_core)
            entry_source = {i: "base_core" for i in base_core}
            track_counts = {
                "base_core": len(base_core),
                "2hop": 0,
                "temporal": 0,
                "session_broad": 0,
                "base_backfill": 0,
            }

        dense_top_set = set(dense_order[:max_pool])
        lex_top_set = {i for i in lex_order[:max_pool] if i in lex_pos_set}

        # Frontier M4: Working-Memory Recency Tail Anchor (last K visible turns)
        recency_score_map: dict[int, float] = {}
        rec_indep_hits: set[int] = set()
        excl_rec: set[int] = set(selected_set)
        if frontier_on and q_rec > 0 and aux is not None:
            rec_cands = list(aux.latest_order[:q_rec])
            for r_i, idx in enumerate(rec_cands):
                recency_score_map[idx] = 1.0 / (1.0 + 0.5 * r_i)
            rec_indep_hits = set(rec_cands)
            self._append_track_cands(
                rec_cands,
                max_pool,
                selected_set,
                entry_source,
                "recency_tail",
                track_counts,
                "recency_tail",
                limit=q_rec,
            )

        # Track 1B: Pre-R4 Bilingual Facet / Sub-Clause Rescue (P0-B1 Arm 2)
        facet_score_map: dict[int, float] = {}
        facet_indep_hits: set[int] = set()
        facets_extracted: list[str] = []
        excl_facet: set[int] = set(selected_set)
        if p0b1_on and q_facet > 0:
            facet_track = getattr(self, "_facet_track", None) or FacetRescueTrackClean()
            cands_facet, facet_score_map, facets_extracted, facet_indep_hits = facet_track.retrieve(
                query,
                self.bm25f,
                dense_scores,
                self.turn_sessions,
                elig_indices,
                max_candidates=q_facet,
                exclude_indices=selected_set,
                max_facets=4,
            )
            self._append_track_cands(
                cands_facet,
                max_pool,
                selected_set,
                entry_source,
                "facet_rescue",
                track_counts,
                "facet_rescue",
                limit=q_facet,
            )

        # Frontier M2b: Local-Episode Context-Smoothed Dense Track (`ctx_episode`)
        ctx_indep_hits: set[int] = set()
        excl_ctx: set[int] = set(selected_set)
        if frontier_on and q_ctx > 0 and ctx_order:
            ctx_indep_hits = set(ctx_order[: max(q_ctx, 20)])
            ctx_cands = [i for i in ctx_order[: max(q_ctx * 4, 80)] if i not in selected_set]
            self._append_track_cands(
                ctx_cands,
                max_pool,
                selected_set,
                entry_source,
                "ctx_episode",
                track_counts,
                "ctx_episode",
                limit=q_ctx,
            )

        # Track 2: 2-Hop PPR
        act_map: dict[int, float] = {}
        bridge_cnt_map: dict[int, int] = {}
        bridge_ents_per_doc: dict[int, set[str]] = {}
        top1_seed_idx = stage1_order[0] if stage1_order else None
        excl_2hop: set[int] = set(selected_set)

        if cfg.use_2hop and q_2hop > 0:
            seeds = stage1_order[: cfg.seed_top_k]
            seed_scs = [float(base_rel[i]) for i in seeds]
            cands_2hop, act_map, bridge_cnt_map, bridge_ents_per_doc = self.graph_2hop.expand(
                query,
                elig_set,
                seeds,
                seed_scs,
                turn_vecs=self.turn_vecs,
                q_vec=q_clean,
                max_candidates=q_2hop,
                exclude_indices=selected_set,
                use_sym_norm=cfg.use_sym_norm,
                ppr_steps=cfg.ppr_steps,
                ppr_alpha=cfg.ppr_alpha,
                use_coherence_gate=cfg.use_coherence_gate,
                coh_lambda=cfg.coh_lambda,
                q_align_lambda=cfg.q_align_lambda,
            )
            self._append_track_cands(
                cands_2hop, max_pool, selected_set, entry_source, "graph_2hop", track_counts, "2hop", limit=q_2hop
            )

        # Track 3 (+ Frontier M2c / RC2 R1): Temporal Anchor
        temp_score_map: dict[int, float] = {}
        temp_triggered, temp_indep_hits, excl_temp = False, set(), set(selected_set)
        if cfg.use_temporal and q_temp > 0:
            if rc2_on and has_explicit_q_time and aux is not None:
                cands_temp, temp_score_map, temp_indep_hits = retrieve_explicit_temporal_rc2(
                    self.temporal,
                    aux,
                    q_anc,
                    now_ord,
                    base_rel,
                    ctx_blend,
                    stage1_order,
                    max_candidates=q_temp,
                    exclude_indices=selected_set,
                )
                temp_triggered = True
            elif frontier_on and has_explicit_q_time and aux is not None:
                cands_temp, temp_score_map, temp_indep_hits = retrieve_explicit_temporal_fast(
                    self.temporal,
                    aux,
                    q_anc,
                    base_rel,
                    ctx_blend,
                    stage1_order,
                    max_candidates=q_temp,
                    exclude_indices=selected_set,
                )
                temp_triggered = True
            else:
                cands_temp, temp_score_map, temp_triggered, temp_indep_hits = self.temporal.retrieve(
                    query,
                    now_str,
                    elig_indices,
                    base_rel,
                    max_candidates=q_temp,
                    exclude_indices=selected_set,
                )
            self._append_track_cands(
                cands_temp,
                max_pool,
                selected_set,
                entry_source,
                "temporal",
                track_counts,
                "temporal",
                limit=q_temp,
            )

        # Track 4: Anchor-Anchored Temporal-Forward State-Update Track (P0-B1 Arm 3)
        temp_fwd_score_map: dict[int, float] = {}
        temp_fwd_indep_hits: set[int] = set()
        excl_fwd: set[int] = set(selected_set)
        if p0b1_on and q_fwd > 0:
            tf_track = self._get_or_build_temporal_fwd()
            cands_fwd, temp_fwd_score_map, temp_fwd_indep_hits = tf_track.retrieve(
                query,
                stage1_order,
                base_rel,
                max_candidates=q_fwd,
                exclude_indices=selected_set,
                cos_thresh=0.62,
            )
            self._append_track_cands(
                cands_fwd,
                max_pool,
                selected_set,
                entry_source,
                "temporal_fwd",
                track_counts,
                "temporal_fwd",
                limit=q_fwd,
            )

        # RC2 R4a: Zero-Cost Hierarchical Session-Centroid Scoring (strictly inside snapshot!)
        doc_sess_cent: Any = None
        sc_aux: SessionAuxData | None = None
        sess_scores_hier: Any = None
        top_sids: list[int] = []
        if rc2_on and aux is not None:
            sc_aux = aux.get_session_aux(shared_broad=self.session_broad)
            if self.session_broad is not None and sc_aux.centroids is not None:
                can_share = not (
                    _HAS_NUMPY
                    and aux.has_vecs
                    and isinstance(aux.turn_norms, np.ndarray)
                    and aux.turn_norms.size > 0
                    and float(np.max(np.abs(aux.turn_norms - 1.0))) > 1e-4
                )
                if can_share:
                    self.session_broad.bind_session_aux(sc_aux)
            doc_sess_cent, sess_scores_hier, top_sids = score_sessions_hierarchical(
                sc_aux,
                q_clean,
                lex_scores,
                base_rel,
                selected_set,
                temp_score_map,
                has_explicit_q_time=has_explicit_q_time,
            )

        # Frontier M3 (+ RC2 R3 dynamic hot-session cap & gap<=10): Precision Episode-Cluster Track
        ep_cluster_score_map: dict[int, float] = {}
        ep_indep_hits: set[int] = set()
        excl_ep: set[int] = set(selected_set)
        if frontier_on and q_ep > 0 and aux is not None:
            if rc2_on:
                ep_cands, ep_cluster_score_map, ep_indep_hits = retrieve_episode_cluster_rc2(
                    aux,
                    base_rel,
                    ctx_blend,
                    stage1_order,
                    selected_set,
                    entry_source,
                    temp_score_map,
                    facet_score_map,
                    target_pool=cfg.max_pool,
                    has_explicit_q_time=has_explicit_q_time,
                    max_candidates=q_ep,
                )
            else:
                ep_cands, ep_cluster_score_map, ep_indep_hits = retrieve_episode_cluster(
                    aux,
                    base_rel,
                    ctx_blend,
                    stage1_order,
                    selected_set,
                    entry_source,
                    temp_score_map,
                    facet_score_map,
                    target_pool=cfg.max_pool,
                    has_explicit_q_time=has_explicit_q_time,
                    max_candidates=q_ep,
                )
            self._append_track_cands(
                ep_cands,
                max_pool,
                selected_set,
                entry_source,
                "episode_cluster",
                track_counts,
                "episode_cluster",
                limit=q_ep,
            )

        # RC2 R4b: Dominant-Session Spine Completion Track (`@240` only)
        spine_score_map: dict[int, float] = {}
        spine_indep_hits: set[int] = set()
        excl_spine: set[int] = set(selected_set)
        if rc2_on and q_spine > 0 and aux is not None and sc_aux is not None and sess_scores_hier is not None:
            sp_cands, spine_score_map, spine_indep_hits = retrieve_session_spine(
                aux,
                sc_aux,
                sess_scores_hier,
                top_sids,
                base_rel,
                ctx_blend,
                selected_set,
                temp_score_map,
                max_candidates=q_spine,
            )
            self._append_track_cands(
                sp_cands,
                max_pool,
                selected_set,
                entry_source,
                "sess_spine",
                track_counts,
                "sess_spine",
                limit=q_spine,
            )

        # Track 5: Session Broad (Dual-Trigger when P0-B1 enabled; explicit-broad-only when Frontier/RC2 enabled)
        sess_score_map: dict[int, float] = {}
        sess_triggered = False
        sess_entropy = 0.0
        sess_indep_hits: set[int] = set()
        excl_sess: set[int] = set(selected_set)
        if cfg.use_session_broad and q_broad > 0:
            cands_sess, sess_score_map, sess_triggered, sess_entropy, sess_indep_hits = self.session_broad.retrieve(
                query,
                q_clean,
                elig_indices,
                stage1_order,
                base_rel,
                max_candidates=q_broad,
                exclude_indices=selected_set,
            )
            self._append_track_cands(
                cands_sess,
                max_pool,
                selected_set,
                entry_source,
                "session_broad",
                track_counts,
                "session_broad",
                limit=q_broad,
            )

        # Optional P0-B2 v2 `V_Seg` top-2-per-segment nomination boost (`STENO_35_MV_SEG_BOOST=1`)
        mv_seg_indep_hits: set[int] = set()
        excl_mv_seg: set[int] = set(selected_set)
        if q_mv_seg > 0 and mv_seg_cands_local:
            mv_seg_indep_hits = set(mv_seg_cands_local[: max(q_mv_seg, 24)])
            self._append_track_cands(
                mv_seg_cands_local,
                max_pool,
                selected_set,
                entry_source,
                "mv_seg",
                track_counts,
                "mv_seg",
                limit=q_mv_seg,
            )

        # Pass 2 Controlled Backfill: drain overflow_core FIRST, then standard uncapped interleave
        if len(selected_set) < max_pool and overflow_core:
            for i in overflow_core:
                if len(selected_set) >= max_pool:
                    break
                if i not in selected_set:
                    selected_set.add(i)
                    entry_source[i] = "base_backfill"
                    track_counts["base_backfill"] += 1

        if len(selected_set) < max_pool:
            full_base = self._weighted_interleave_union(dense_order, lex_order, max_pool, valid_lex=lex_pos_set)
            for i in full_base:
                if len(selected_set) >= max_pool:
                    break
                if i not in selected_set:
                    selected_set.add(i)
                    entry_source[i] = "base_backfill"
                    track_counts["base_backfill"] += 1

        # Pool ordering: RC2 R5 fusion when RC2 enabled, Frontier M5 when Frontier enabled, else base_rel
        fusion_scores: dict[int, float] = {}
        channel_consensus_map: dict[int, float] = {}
        if rc2_on and selected_set:
            pool_indices, fusion_scores, channel_consensus_map = compute_rc2_fusion(
                list(selected_set),
                dense_scores,
                lex_scores,
                ctx5_scores,
                ctx9_scores,
                base_rel,
                facet_score_map=facet_score_map,
                act_map=act_map,
                temp_score_map=temp_score_map,
                temp_fwd_score_map=temp_fwd_score_map,
                ep_cluster_score_map=ep_cluster_score_map,
                spine_score_map=spine_score_map,
                doc_sess_cent=doc_sess_cent,
                recency_score_map=recency_score_map,
                has_explicit_q_time=has_explicit_q_time,
                facets_count=len(facets_extracted),
                mv_seg_score_map=mv_seg_score_map if q_mv_seg > 0 else None,
            )
        elif frontier_on and selected_set:
            pool_indices, fusion_scores, channel_consensus_map = compute_frontier_fusion(
                list(selected_set),
                dense_scores,
                lex_scores,
                ctx5_scores,
                ctx9_scores,
                base_rel,
                facet_score_map=facet_score_map,
                act_map=act_map,
                temp_score_map=temp_score_map,
                temp_fwd_score_map=temp_fwd_score_map,
                ep_cluster_score_map=ep_cluster_score_map,
                recency_score_map=recency_score_map,
                has_explicit_q_time=has_explicit_q_time,
                facets_count=len(facets_extracted),
            )
        else:
            pool_indices = sorted(selected_set, key=lambda i: float(base_rel[i]), reverse=True)
        n_pool = len(pool_indices)
        if n_pool == 0:
            return MultiPathResult(
                (),
                (),
                0,
                MappingProxyType(track_counts),
                temp_triggered,
                sess_triggered,
                sess_entropy,
                (time.perf_counter() - t0) * 1000.0,
                visible_idfs=readonly_idfs,
                elig_global_indices=self.local_to_global,
                effective_now_ns=effective_now_ns,
                visible_tok_cache=vis_tok_cache,
                from_cache_hit=from_cache_hit,
            )

        span_map, latest_map, contrast_map = self.graph_2hop.compute_entity_temporal_features(
            query,
            pool_indices,
            elig_indices,
            top1_seed_idx,
            bridge_ents_per_doc,
        )

        stat_indices = pool_indices[:120] if (r4_guard_on and n_pool > 120) else pool_indices
        n_stat = len(stat_indices)
        if _HAS_NUMPY and isinstance(dense_scores, np.ndarray):
            p_idx_arr = np.asarray(stat_indices, dtype=np.int32)
            p_dense = dense_scores[p_idx_arr]
            p_lex = lex_scores[p_idx_arr]
            d_mean, d_std = float(p_dense.mean()), float(p_dense.std())
            b_mean, b_std = float(p_lex.mean()), float(p_lex.std())
            d_max, b_max = float(p_dense.max()), float(p_lex.max())
        else:
            p_dense_l = [float(dense_scores[i]) for i in stat_indices]
            p_lex_l = [float(lex_scores[i]) for i in stat_indices]
            d_mean = sum(p_dense_l) / n_stat
            b_mean = sum(p_lex_l) / n_stat
            d_std = math.sqrt(sum((x - d_mean) ** 2 for x in p_dense_l) / n_stat)
            b_std = math.sqrt(sum((x - b_mean) ** 2 for x in p_lex_l) / n_stat)
            d_max, b_max = max(p_dense_l), max(p_lex_l)

        graph_indep_set = {idx for idx, v in act_map.items() if v > 0.0}
        sess_indep_eff = sess_indep_hits if sess_triggered else set()
        if rc2_on:
            indep_dict: dict[str, int] = {
                "dense": len(dense_top_set),
                lex_name: len(lex_top_set),
                "recency_tail": len(rec_indep_hits),
                "facet_rescue": len(facet_indep_hits),
                "ctx_episode": len(ctx_indep_hits),
                "graph_2hop": len(graph_indep_set),
                "temporal": len(temp_indep_hits),
                "temporal_fwd": len(temp_fwd_indep_hits),
                "episode_cluster": len(ep_indep_hits),
                "sess_spine": len(spine_indep_hits),
                "session_broad": len(sess_indep_eff),
            }
            if q_mv_seg > 0:
                indep_dict["mv_seg"] = len(mv_seg_indep_hits)
            independent_channel_hits = MappingProxyType(indep_dict)
        elif frontier_on:
            independent_channel_hits = MappingProxyType(
                {
                    "dense": len(dense_top_set),
                    lex_name: len(lex_top_set),
                    "recency_tail": len(rec_indep_hits),
                    "facet_rescue": len(facet_indep_hits),
                    "ctx_episode": len(ctx_indep_hits),
                    "graph_2hop": len(graph_indep_set),
                    "temporal": len(temp_indep_hits),
                    "temporal_fwd": len(temp_fwd_indep_hits),
                    "episode_cluster": len(ep_indep_hits),
                    "session_broad": len(sess_indep_eff),
                },
            )
        elif p0b1_on:
            independent_channel_hits = MappingProxyType(
                {
                    "dense": len(dense_top_set),
                    lex_name: len(lex_top_set),
                    "facet_rescue": len(facet_indep_hits),
                    "graph_2hop": len(graph_indep_set),
                    "temporal": len(temp_indep_hits),
                    "temporal_fwd": len(temp_fwd_indep_hits),
                    "session_broad": len(sess_indep_eff),
                },
            )
        else:
            independent_channel_hits = MappingProxyType(
                {
                    "dense": len(dense_top_set),
                    lex_name: len(lex_top_set),
                    "graph_2hop": len(graph_indep_set),
                    "temporal": len(temp_indep_hits),
                    "session_broad": len(sess_indep_eff),
                },
            )

        def _build_track_diag(
            quota_v: int,
            indep_set: set[int],
            excl_before: set[int],
            admitted_v: int,
        ) -> MappingProxyType:
            novel = len(indep_set - excl_before)
            overlap = len(indep_set & excl_before)
            capped = max(0, novel - admitted_v)
            return MappingProxyType(
                {
                    "quota": quota_v,
                    "independent_hits": len(indep_set),
                    "novel_available": novel,
                    "overlap_with_prior": overlap,
                    "admitted_new": admitted_v,
                    "quota_capped": capped,
                },
            )

        if rc2_on:
            sb_diag = dict(_build_track_diag(q_broad, sess_indep_eff, excl_sess, track_counts["session_broad"]))
            sb_diag["crowded_monopoly"] = int(getattr(self.session_broad, "_last_crowded_monopoly", False))
            fr_diag = dict(_build_track_diag(q_facet, facet_indep_hits, excl_facet, track_counts["facet_rescue"]))
            fr_diag["facets_count"] = len(facets_extracted)
            td_dict: dict[str, MappingProxyType] = {
                "recency_tail": _build_track_diag(q_rec, rec_indep_hits, excl_rec, track_counts["recency_tail"]),
                "facet_rescue": MappingProxyType(fr_diag),
                "ctx_episode": _build_track_diag(q_ctx, ctx_indep_hits, excl_ctx, track_counts["ctx_episode"]),
                "2hop": _build_track_diag(q_2hop, graph_indep_set, excl_2hop, track_counts["2hop"]),
                "temporal": _build_track_diag(q_temp, temp_indep_hits, excl_temp, track_counts["temporal"]),
                "temporal_fwd": _build_track_diag(
                    q_fwd, temp_fwd_indep_hits, excl_fwd, track_counts["temporal_fwd"]
                ),
                "episode_cluster": _build_track_diag(
                    q_ep, ep_indep_hits, excl_ep, track_counts["episode_cluster"]
                ),
                "sess_spine": _build_track_diag(
                    q_spine, spine_indep_hits, excl_spine, track_counts["sess_spine"]
                ),
                "session_broad": MappingProxyType(sb_diag),
            }
            if q_mv_seg > 0:
                td_dict["mv_seg"] = _build_track_diag(
                    q_mv_seg, mv_seg_indep_hits, excl_mv_seg, track_counts["mv_seg"]
                )
            track_diagnostics = MappingProxyType(td_dict)
        elif frontier_on:
            sb_diag = dict(_build_track_diag(q_broad, sess_indep_eff, excl_sess, track_counts["session_broad"]))
            sb_diag["crowded_monopoly"] = int(getattr(self.session_broad, "_last_crowded_monopoly", False))
            fr_diag = dict(_build_track_diag(q_facet, facet_indep_hits, excl_facet, track_counts["facet_rescue"]))
            fr_diag["facets_count"] = len(facets_extracted)
            track_diagnostics = MappingProxyType(
                {
                    "recency_tail": _build_track_diag(q_rec, rec_indep_hits, excl_rec, track_counts["recency_tail"]),
                    "facet_rescue": MappingProxyType(fr_diag),
                    "ctx_episode": _build_track_diag(q_ctx, ctx_indep_hits, excl_ctx, track_counts["ctx_episode"]),
                    "2hop": _build_track_diag(q_2hop, graph_indep_set, excl_2hop, track_counts["2hop"]),
                    "temporal": _build_track_diag(q_temp, temp_indep_hits, excl_temp, track_counts["temporal"]),
                    "temporal_fwd": _build_track_diag(
                        q_fwd, temp_fwd_indep_hits, excl_fwd, track_counts["temporal_fwd"]
                    ),
                    "episode_cluster": _build_track_diag(
                        q_ep, ep_indep_hits, excl_ep, track_counts["episode_cluster"]
                    ),
                    "session_broad": MappingProxyType(sb_diag),
                },
            )
        elif p0b1_on:
            sb_diag = dict(_build_track_diag(q_broad, sess_indep_eff, excl_sess, track_counts["session_broad"]))
            sb_diag["crowded_monopoly"] = int(getattr(self.session_broad, "_last_crowded_monopoly", False))
            fr_diag = dict(_build_track_diag(q_facet, facet_indep_hits, excl_facet, track_counts["facet_rescue"]))
            fr_diag["facets_count"] = len(facets_extracted)
            track_diagnostics = MappingProxyType(
                {
                    "facet_rescue": MappingProxyType(fr_diag),
                    "2hop": _build_track_diag(q_2hop, graph_indep_set, excl_2hop, track_counts["2hop"]),
                    "temporal": _build_track_diag(q_temp, temp_indep_hits, excl_temp, track_counts["temporal"]),
                    "temporal_fwd": _build_track_diag(
                        q_fwd, temp_fwd_indep_hits, excl_fwd, track_counts["temporal_fwd"]
                    ),
                    "session_broad": MappingProxyType(sb_diag),
                },
            )
        else:
            track_diagnostics = MappingProxyType(
                {
                    "2hop": _build_track_diag(q_2hop, graph_indep_set, excl_2hop, track_counts["2hop"]),
                    "temporal": _build_track_diag(q_temp, temp_indep_hits, excl_temp, track_counts["temporal"]),
                    "session_broad": _build_track_diag(q_broad, sess_indep_eff, excl_sess, track_counts["session_broad"]),
                },
            )

        candidates: list[MultiPathCandidate] = []
        inv_nd = 1.0 / float(max(1, n_docs))
        for local_i in pool_indices:
            g_i = self.local_to_global[local_i]
            tid = self.turn_ids[local_i]
            d_val = float(dense_scores[local_i])
            l_val = float(lex_scores[local_i])
            d_rk = int(dense_rank_arr[local_i])
            l_rk = int(lex_rank_arr[local_i])

            srcs: list[str] = []
            if local_i in dense_top_set:
                srcs.append("dense")
            if local_i in lex_top_set:
                srcs.append(lex_name)
            if frontier_on and local_i in rec_indep_hits:
                srcs.append("recency_tail")
            if p0b1_on and local_i in facet_indep_hits:
                srcs.append("facet_rescue")
            if frontier_on and local_i in ctx_indep_hits:
                srcs.append("ctx_episode")
            if local_i in graph_indep_set:
                srcs.append("graph_2hop")
            if local_i in temp_indep_hits:
                srcs.append("temporal")
            if p0b1_on and local_i in temp_fwd_indep_hits:
                srcs.append("temporal_fwd")
            if frontier_on and local_i in ep_indep_hits:
                srcs.append("episode_cluster")
            if rc2_on and local_i in spine_indep_hits:
                srcs.append("sess_spine")
            if q_mv_seg > 0 and local_i in mv_seg_indep_hits:
                srcs.append("mv_seg")
            if local_i in sess_indep_eff:
                srcs.append("session_broad")
            if not srcs:
                srcs.append("dense")

            c_fp, safe_record = self._get_safe_record_cached(local_i)
            feat_dict: dict[str, float] = {
                "dense_cos": d_val,
                "dense_z": (d_val - d_mean) / d_std if d_std > 1e-9 else 0.0,
                "dense_top1_gap": d_max - d_val,
                "dense_rank_pct": 1.0 - (d_rk - 1) * inv_nd,
                "bm25f_score": l_val,
                "bm25f_z": (l_val - b_mean) / b_std if b_std > 1e-9 else 0.0,
                "bm25f_top1_gap": b_max - l_val,
                "bm25f_rank_pct": (1.0 - (l_rk - 1) * inv_nd) if l_val > 0.0 else 0.0,
                "graph_2hop_act": float(act_map.get(local_i, 0.0)),
                "bridge_entity_count": float(bridge_cnt_map.get(local_i, 0)),
                "temporal_kernel_score": float(temp_score_map.get(local_i, 0.0)),
                "session_agg_score": float(sess_score_map.get(local_i, 0.0)),
                "channel_hit_count": float(min(5, len(srcs)) if p0b1_on else len(srcs)),
                "entity_temporal_span": float(span_map.get(local_i, 0.0)),
                "is_entity_latest_mention": float(latest_map.get(local_i, 0.0)),
                "seed_to_cand_time_contrast": float(contrast_map.get(local_i, 0.0)),
            }
            if p0b1_on:
                feat_dict["dense_rank"] = float(d_rk)
                feat_dict["bm25f_rank"] = float(l_rk) if l_val > 0.0 else 0.0
                feat_dict["facet_match_score"] = float(facet_score_map.get(local_i, 0.0))
                feat_dict["temporal_fwd_score"] = float(temp_fwd_score_map.get(local_i, 0.0))
            if frontier_on:
                c5_v = float(ctx5_scores[local_i]) if ctx5_scores is not None else 0.0
                c9_v = float(ctx9_scores[local_i]) if ctx9_scores is not None else 0.0
                du_v = float(d_unit[local_i]) if d_unit is not None else d_val
                feat_dict["ctx5_cos"] = c5_v if math.isfinite(c5_v) else 0.0
                feat_dict["ctx9_cos"] = c9_v if math.isfinite(c9_v) else 0.0
                lift_v = c5_v - du_v
                feat_dict["ctx_lift"] = lift_v if math.isfinite(lift_v) else 0.0
                feat_dict["temp_kernel"] = float(temp_score_map.get(local_i, 0.0))
                feat_dict["ep_cluster_score"] = float(ep_cluster_score_map.get(local_i, 0.0))
                feat_dict["recency_score"] = float(recency_score_map.get(local_i, 0.0))
                feat_dict["channel_consensus"] = float(channel_consensus_map.get(local_i, 0.0))
                feat_dict["fusion_score"] = float(fusion_scores.get(local_i, 0.0))
            if rc2_on:
                sc_v = float(doc_sess_cent[local_i]) if doc_sess_cent is not None else 0.0
                sp_v = float(spine_score_map.get(local_i, 0.0))
                feat_dict["sess_centroid_cos"] = sc_v if math.isfinite(sc_v) else 0.0
                feat_dict["sess_spine_score"] = sp_v if math.isfinite(sp_v) else 0.0

            win_span_proxy: Mapping[str, Any] | None = None
            if mv_requested:
                mv_f = mv_res.features_by_turn.get(tid) if mv_res is not None else None
                if mv_f is None or mv_f.mv_present == 0:
                    feat_dict["mv_present"] = 0.0
                    feat_dict["mv_s_u"] = math.nan
                    feat_dict["mv_s_qa"] = math.nan
                    feat_dict["mv_s_a_sub_valid"] = 0.0
                    feat_dict["mv_s_a_sub_raw"] = math.nan
                    feat_dict["mv_s_a_sub_z"] = math.nan
                    feat_dict["mv_a_sub_hit_count"] = 0.0
                    feat_dict["mv_s_seg"] = math.nan
                else:
                    feat_dict["mv_present"] = 1.0
                    feat_dict["mv_s_u"] = float(mv_f.mv_s_u) if mv_f.mv_s_u is not None else math.nan
                    feat_dict["mv_s_qa"] = float(mv_f.mv_s_qa) if mv_f.mv_s_qa is not None else math.nan
                    feat_dict["mv_s_a_sub_valid"] = float(mv_f.mv_s_a_sub_valid)
                    feat_dict["mv_s_a_sub_raw"] = (
                        float(mv_f.mv_s_a_sub_raw) if mv_f.mv_s_a_sub_raw is not None else math.nan
                    )
                    feat_dict["mv_s_a_sub_z"] = (
                        float(mv_f.mv_s_a_sub_z) if mv_f.mv_s_a_sub_z is not None else math.nan
                    )
                    feat_dict["mv_a_sub_hit_count"] = float(mv_f.mv_a_sub_hit_count)
                    feat_dict["mv_s_seg"] = float(mv_f.mv_s_seg) if mv_f.mv_s_seg is not None else math.nan
                    if mv_f.mv_s_a_sub_valid == 1 and mv_f.mv_win_span is not None:
                        wsp = mv_f.mv_win_span
                        win_span_proxy = MappingProxyType(
                            {
                                "view_kind": wsp.view_kind,
                                "role": wsp.role,
                                "sub_idx": int(wsp.sub_idx),
                                "char_start": int(wsp.char_start),
                                "char_end": int(wsp.char_end),
                                "start_line": int(wsp.start_line),
                                "end_line": int(wsp.end_line),
                                "view_score": float(wsp.view_score),
                            }
                        )
            feats = MappingProxyType(feat_dict)
            candidates.append(
                MultiPathCandidate(
                    turn_idx=g_i,
                    turn_id=tid,
                    session=self.turn_sessions[local_i],
                    sources=tuple(srcs),
                    entry_source=entry_source.get(local_i, "base_core"),
                    features=feats,
                    global_turn_idx=g_i,
                    visible_local_idx=local_i,
                    turn_record=safe_record,
                    content_fingerprint=c_fp,
                    winning_span=win_span_proxy,
                ),
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return MultiPathResult(
            candidates=tuple(candidates),
            turn_ids=tuple(c.turn_id for c in candidates),
            pool_size=len(candidates),
            track_counts=MappingProxyType(track_counts),
            temporal_triggered=temp_triggered,
            session_broad_triggered=sess_triggered,
            session_entropy=sess_entropy,
            elapsed_ms=elapsed_ms,
            visible_idfs=readonly_idfs,
            elig_global_indices=self.local_to_global,
            independent_channel_hits=independent_channel_hits,
            track_diagnostics=track_diagnostics,
            effective_now_ns=effective_now_ns,
            visible_tok_cache=vis_tok_cache,
            from_cache_hit=from_cache_hit,
        )

    def count_eligible(self, now_str: str, elig_indices: Sequence[int] | None = None) -> int:
        """Return exact L0-eligible turn count at `now_str` (strictly post-auth/post-clock)."""
        if not isinstance(now_str, str):
            raise TypeError(f"[Contract] now_str must be a UTC ISO-8601 str, got {type(now_str).__name__}")
        if parse_exact_utc_ns(now_str) is None:
            raise ValueError(f"[Contract] Invalid UTC ISO-8601 now_str: {now_str!r}")
        if not self._is_snapshot:
            _validate_turns_sequence(self._raw_turns)
        elig_clean = list(range(self.n_docs)) if elig_indices is None else self._normalize_elig(elig_indices)
        elig_verified, _now_ns, _state_sig = self._verify_elig_for_now(elig_clean, now_str)
        return len(elig_verified)

    def retrieve(
        self,
        query: Any,
        q_vec: Any,
        now_str: Any,
        elig_indices: Sequence[int] | None = None,
        *,
        cfg: MultiPathConfigClean | None = None,
        mv_sidecar: Any = None,
        loaded_mv_sidecar: Any = None,
        mv_path_key: str | None = None,
        q_vec_512: Any = None,
        mv_seg_boost: bool | None = None,
        intent_hints: Sequence[str] | None = None,
    ) -> MultiPathResult:
        """Run multi-path retrieval strictly over verified eligible turns."""
        # Strict upfront contract validation BEFORE any max_pool<=0 or empty-candidate early exit
        if not isinstance(now_str, str):
            raise TypeError(f"[Contract] now_str must be a UTC ISO-8601 str, got {type(now_str).__name__}")
        now_ns_checked = parse_exact_utc_ns(now_str)
        if now_ns_checked is None:
            raise ValueError(f"[Contract] Invalid UTC ISO-8601 now_str: {now_str!r}")
        if intent_hints is not None:
            normalize_intent_hints(intent_hints)
        if q_vec is not None:
            expected_dim = getattr(self, "_dense_dim", None)
            if (
                expected_dim is None
                and self._is_snapshot
                and getattr(self, "_has_dense_vecs", True)
                and self.n_docs > 0
            ):
                expected_dim = _vec_dim(self.turn_vecs)
            if expected_dim is not None:
                _sanitize_vec_1d(q_vec, expected_dim)
            else:
                _validate_q_vec_1d_standalone(q_vec)
        if not self._is_snapshot:
            _validate_turns_sequence(self._raw_turns)

        if cfg is not None and cfg.max_pool <= 0:
            return MultiPathResult(
                (),
                (),
                0,
                MappingProxyType({}),
                False,
                False,
                0.0,
                0.0,
                visible_idfs=MappingProxyType({}),
                elig_global_indices=(),
                effective_now_ns=now_ns_checked,
            )

        if elig_indices is None:
            elig_clean = list(range(self.n_docs))
        else:
            elig_clean = self._normalize_elig(elig_indices)

        elig_verified, now_ns, state_sig = self._verify_elig_for_now(elig_clean, now_str)
        if cfg is None:
            if is_p0b1_enabled():
                eff_cfg = MultiPathConfigClean.for_pool(adaptive_pool_size(len(elig_verified)))
            else:
                eff_cfg = MultiPathConfigClean()
        else:
            eff_cfg = cfg
        if eff_cfg.max_pool <= 0 or not elig_verified:
            return MultiPathResult(
                (),
                (),
                0,
                MappingProxyType({}),
                False,
                False,
                0.0,
                0.0,
                visible_idfs=MappingProxyType({}),
                elig_global_indices=(),
                effective_now_ns=now_ns,
            )

        if self._is_snapshot and len(elig_verified) == self.n_docs and elig_verified == list(range(self.n_docs)):
            return self._retrieve_on_full_snapshot(
                query,
                q_vec,
                now_str,
                eff_cfg,
                effective_now_ns=now_ns,
                from_cache_hit=False,
                mv_sidecar=mv_sidecar,
                loaded_mv_sidecar=loaded_mv_sidecar,
                mv_path_key=mv_path_key,
                q_vec_512=q_vec_512,
                mv_seg_boost=mv_seg_boost,
                intent_hints=intent_hints,
            )

        snap, hit = self._get_visible_snapshot(tuple(elig_verified), now_ns, state_sig)
        return getattr(snap, "_retrieve_on_full_snapshot")(
            query,
            q_vec,
            now_str,
            eff_cfg,
            effective_now_ns=now_ns,
            from_cache_hit=hit,
            mv_sidecar=mv_sidecar,
            loaded_mv_sidecar=loaded_mv_sidecar,
            mv_path_key=mv_path_key,
            q_vec_512=q_vec_512,
            mv_seg_boost=mv_seg_boost,
            intent_hints=intent_hints,
        )


class _VerifiedVisibleSnapshot(MultiPathRecallIndexClean):
    """Internal-only verified visible snapshot with deeply frozen immutable `turn_record` copies."""

    def __init__(
        self,
        vis_turns: Sequence[dict[str, Any]],
        vis_vecs: Any,
        *,
        passage_norm_beta: float,
        local_to_global: tuple[int, ...],
        snapshot_now_ns: int | None,
        inherited_dense_dim: int | None = None,
        _factory_token: object = None,
    ) -> None:
        if _factory_token is not _SNAPSHOT_FACTORY_TOKEN:
            raise TypeError("[A01] _VerifiedVisibleSnapshot cannot be instantiated directly")
        turns_list = list(vis_turns)
        if len(turns_list) > 0:
            if type(snapshot_now_ns) is not int:
                raise ValueError("[A01] Non-empty visible snapshot requires exact int snapshot_now_ns")
            for t in turns_list:
                reason = explain_turn_ineligibility(t, snapshot_now_ns)
                if reason is not None:
                    raise ValueError(f"[A01] Ineligible turn rejected in verified snapshot: {reason}")

        frozen_turns: tuple[Mapping[str, Any], ...] = tuple(_deep_freeze(t) for t in turns_list)

        self._raw_turns = frozen_turns  # type: ignore[assignment]
        self.n_docs = len(frozen_turns)
        clean_vis_vecs, vis_dim = _validate_turn_vecs_2d(vis_vecs, self.n_docs)
        self._raw_turn_vecs = clean_vis_vecs
        self._has_dense_vecs = vis_vecs is not None
        self._dense_dim = vis_dim if vis_dim is not None else (inherited_dense_dim if self._has_dense_vecs else None)
        self.passage_norm_beta = float(passage_norm_beta)
        self._max_snapshots = 8
        self._is_snapshot = True
        self._snapshot_now_ns: int | None = snapshot_now_ns
        self._snapshot_now_min_ns: int | None = (
            floor_utc_ns_to_minute(snapshot_now_ns) if type(snapshot_now_ns) is int else None
        )
        self.local_to_global: tuple[int, ...] = tuple(local_to_global)
        self._snapshot_cache = OrderedDict()
        self._mv_sidecar_cache = OrderedDict()
        self._mv_sidecar_cache_lock = Lock()
        self._mv_visible_cache = None
        self._mv_visible_lock = Lock()
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_evictions = 0
        self._visible_tok_cache: TrustedTokCache | None = None
        self._tok_cache_built: bool = False
        self._last_tok_cache_hit: bool = False
        self._snap_fp_cache: dict[int, str] = {}
        self._snap_record_cache: dict[int, MappingProxyType] = {}
        self._snap_sent_sets_cache: dict[int, tuple[tuple[frozenset[str], ...], tuple[frozenset[str], ...]]] = {}

        self.turns = frozen_turns
        self.turn_vecs = _sanitize_vec_2d(clean_vis_vecs, self.n_docs, expected_dim=self._dense_dim)
        self.turn_ids = [parse_ascii_int_id(t["id"]) for t in self.turns]
        if len(set(self.turn_ids)) != len(self.turn_ids):
            seen_tids: set[int] = set()
            dup_tids = sorted({tid for tid in self.turn_ids if tid in seen_tids or seen_tids.add(tid)})
            raise ValueError(f"[R5-N01] Duplicate turn_id detected in visible turns: {dup_tids}")
        self.turn_sessions = [
            _safe_str(t.get("session") or t.get("session_id") or t.get("date") or _safe_str(t.get("time"))[:10] or f"t{i}")
            for i, t in enumerate(self.turns)
        ]
        # This is deliberately *after* all the ordinary eligibility, vector and duplicate-ID checks.
        seed = _prepared_tracks.get()
        if seed is not None and seed.matches(self.turns, self.turn_sessions, self.turn_vecs, self.passage_norm_beta):
            tracks = seed.tracks
            self._visible_tok_cache = _mint_trusted_tok_cache(seed.token_rows)
            self._tok_cache_built = True
        else:
            tracks = _build_tracks(self.turns, self.turn_sessions, self.turn_vecs, self.passage_norm_beta)
        self.bm25f, self.graph_2hop, self.temporal, self.session_broad = tracks
        self._snap_readonly_idfs = MappingProxyType(dict(self.bm25f.idfs))
        self._facet_track = FacetRescueTrackClean()
        self._temporal_fwd: TemporalForwardUpdateTrackClean | None = None
        self._temporal_fwd_lock = Lock()
        self._episode_aux: SnapshotEpisodeAux | None = None
        self._episode_aux_lock = Lock()

    def _get_or_build_temporal_fwd(self) -> TemporalForwardUpdateTrackClean:
        tf = self._temporal_fwd
        if tf is not None:
            return tf
        with self._temporal_fwd_lock:
            tf = self._temporal_fwd
            if tf is None:
                tf = TemporalForwardUpdateTrackClean(
                    self.turns,
                    self.turn_sessions,
                    self.turn_vecs,
                    has_dense_vecs=self._has_dense_vecs,
                )
                self._temporal_fwd = tf
            return tf

    def _get_or_build_episode_aux(self) -> SnapshotEpisodeAux:
        aux = self._episode_aux
        if aux is not None:
            return aux
        with self._episode_aux_lock:
            aux = self._episode_aux
            if aux is None:
                aux = SnapshotEpisodeAux(
                    self.turns,
                    self.turn_sessions,
                    self.turn_ids,
                    self.turn_vecs,
                    has_dense_vecs=self._has_dense_vecs,
                )
                self._episode_aux = aux
            return aux


@lru_cache(maxsize=65536)
def _sent_sets_for_texts_cached(
    u_txt: str,
    a_txt800: str,
) -> tuple[tuple[frozenset[str], ...], tuple[frozenset[str], ...]]:
    u_sents = (
        tuple(frozenset(_pjr_tokenize_lexical_cached(s)) for s in _SENT_SPLIT_RE.split(u_txt) if len(s) >= 2)
        if u_txt
        else ()
    )
    a_sents = (
        tuple(frozenset(_pjr_tokenize_lexical_cached(s)) for s in _SENT_SPLIT_RE.split(a_txt800) if len(s) >= 2)
        if a_txt800
        else ()
    )
    return (u_sents, a_sents)


@lru_cache(maxsize=65536)
def _token_row_cached(
    tid: int,
    u_txt: str,
    a_txt: str,
) -> tuple[str, tuple[str, ...], tuple[str, ...], frozenset[str], frozenset[str], frozenset[str]]:
    fp = compute_turn_content_fingerprint(tid, u_txt, a_txt)
    ut = _pjr_tokenize_lexical_cached(u_txt)
    at = _pjr_tokenize_lexical_cached(a_txt[:800])
    us = frozenset(ut)
    as_ = frozenset(at)
    alls = us | as_
    return (fp, ut, at, us, alls, as_)


def _token_rows(turns, turn_ids):
    cache: dict[
        int,
        tuple[str, tuple[str, ...], tuple[str, ...], frozenset[str], frozenset[str], frozenset[str]],
    ] = {}
    for i, t in enumerate(turns):
        tid = turn_ids[i]
        u_txt = _safe_str(t.get("user"))
        a_txt = _safe_str(t.get("assistant"))
        cache[tid] = _token_row_cached(tid, u_txt, a_txt)
    return cache


def _build_tracks(turns, sessions, vectors, beta):
    return (
        FieldedBM25FClean(turns),
        EntityPassageGraph2HopClean(turns, sessions, turn_vecs=vectors, passage_norm_beta=beta),
        TemporalAnchorTrackClean(turns, sessions),
        SessionBroadTrackClean(turns, vectors, sessions),
    )


def _track_inputs(turns, sessions):
    # The tracks read text, turn ID, head date, UTC calendar day, session and dense vectors.
    # Never key by count, store generation or the caller's assertion of visibility alone.
    return tuple(
        (t["id"], t["user"], t["assistant"], t["date"], _parse_utc_date(t["spoken_at"]), session)
        for t, session in zip(turns, sessions)
    )


class _PreparedTracks:
    """Store-local raw index material, not a verified snapshot or a list of eligible IDs."""

    def __init__(self, turns, vectors):
        sessions = [
            _safe_str(t.get("session") or t.get("session_id") or t.get("date") or f"t{i}")
            for i, t in enumerate(turns)
        ]
        self.p0b1_enabled = is_p0b1_enabled()
        self.fix4_enabled = is_fix4_lex_graph_enabled()
        self.frontier_enabled = is_frontier_enabled()
        self.rc2_enabled = is_rc2_enabled()
        self.inputs = _track_inputs(turns, sessions)
        self.vectors = _sanitize_vec_2d(vectors, len(turns))
        self.tracks = _build_tracks(turns, sessions, self.vectors, 0.5)
        self.token_rows = _token_rows(turns, [t["id"] for t in turns])

    def matches(self, turns, sessions, vectors, beta):
        if (
            self.p0b1_enabled != is_p0b1_enabled()
            or self.fix4_enabled != is_fix4_lex_graph_enabled()
            or self.frontier_enabled != is_frontier_enabled()
            or self.rc2_enabled != is_rc2_enabled()
            or beta != 0.5
            or len(turns) != len(self.inputs)
            or self.inputs != _track_inputs(turns, sessions)
        ):
            return False
        if _HAS_NUMPY:
            return self.vectors.shape == vectors.shape and np.array_equal(
                self.vectors.view(np.uint64), vectors.view(np.uint64),
            )
        return self.vectors == vectors


# Set only around the real store's R4 call. No extra public constructor arguments / trust switches.
_prepared_tracks: ContextVar[_PreparedTracks | None] = ContextVar("steno_prepared_tracks", default=None)


MultiPathConfig = MultiPathConfigClean
MultiPathRecallIndex = MultiPathRecallIndexClean
