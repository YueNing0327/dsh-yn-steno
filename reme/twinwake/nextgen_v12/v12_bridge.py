"""ReMe TwinWake <-> NextGen V12 Retrieval Bridge.

Bridges ReMe's full visible `Evidence` snapshot (post-`_scoped_retrieval`, pre-`_pack`)
to `ReMeTwinWakeV12Adapter` with:
  - Bidirectional `int tid <-> str chunk.id` mapping.
  - Explicit `authorized=True` (ReMe visibility/allowlist already enforced upstream).
  - Strict UTC timestamp normalization for dated transcripts and undated `.md` notes
    (anchored to `now - 1s` when undated, clamped `<= now_utc`).
  - Safe dense embedding alignment (passes dense vectors iff query + all chunks share
    a finite real embedding dimension; otherwise runs lexical/graph/temporal/session-broad).
  - Zero-crash outer fail-safe fallback preserving native ReMe candidate ordering and
    returning structured `v12_trace` telemetry for `response.metadata["twinwake"]["trace"]`.
"""

from __future__ import annotations

import array
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from hashlib import blake2b
import math
import os
import re
import threading
import time
from typing import Any

from ...steps.index._ranking import is_daily_index_path
from .multipath_recall import MultiPathRecallIndex, _HAS_NUMPY, np
from .reme_adapter import (
    ENV_TOGGLE_NAME,
    ReMeTwinWakeV12Adapter,
    is_v12_retrieval_enabled,
)
from .retrieval_engine import MODEL_VERSION

_PATH_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_DEFAULT_ADAPTER: ReMeTwinWakeV12Adapter | None = None
_ADAPTER_LOCK = threading.Lock()
_SNAPSHOT_CACHE_MAXSIZE = 8
_SNAPSHOT_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class _CachedV12Snapshot:
    mp_index: MultiPathRecallIndex
    tid_to_cid: dict[int, str]
    cid_to_tid: dict[str, int]
    has_dense_vecs: bool
    built_now_utc: datetime
    built_now_str: str
    has_clamped_time: bool


@dataclass
class _InFlightV12Build:
    event: threading.Event
    snapshot: _CachedV12Snapshot | None = None
    error: BaseException | None = None


_V12_SNAPSHOT_CACHE: OrderedDict[tuple[Any, ...], _CachedV12Snapshot] = OrderedDict()
_V12_SNAPSHOT_INFLIGHT: dict[tuple[Any, ...], _InFlightV12Build] = {}
_UNIFIED_SNAPSHOT_CACHE: OrderedDict[tuple[Any, ...], _CachedV12Snapshot] = OrderedDict()
_UNIFIED_SNAPSHOT_INFLIGHT: dict[tuple[Any, ...], _InFlightV12Build] = {}
_V12_SNAPSHOT_CACHE_EPOCH: int = 0
_V12_SNAPSHOT_CACHE_STATS: dict[str, int] = {"hits": 0, "misses": 0, "evictions": 0, "coalesced": 0}
_VEC_DIGEST_CACHE_MAXSIZE = 32768
_VEC_DIGEST_CACHE_LOCK = threading.Lock()
# Maps id(readonly_ndarray) -> (ndarray_ref, 16-byte blake2b digest).
# Holding ndarray_ref inside the bounded LRU guarantees id() cannot be reused while cached,
# and only writeable==False ndarrays are eligible so in-place mutation is physically impossible.
_READONLY_VEC_DIGEST_CACHE: OrderedDict[int, tuple[Any, bytes]] = OrderedDict()


def get_v12_adapter() -> ReMeTwinWakeV12Adapter:
    """Return the process-wide cached `ReMeTwinWakeV12Adapter` instance."""
    global _DEFAULT_ADAPTER
    with _ADAPTER_LOCK:
        if _DEFAULT_ADAPTER is None:
            _DEFAULT_ADAPTER = ReMeTwinWakeV12Adapter()
        return _DEFAULT_ADAPTER


def clear_v12_snapshot_cache() -> None:
    """Clear the process-wide V12 & Unified5 index snapshot LRU caches."""
    global _V12_SNAPSHOT_CACHE_EPOCH
    with _SNAPSHOT_CACHE_LOCK:
        _V12_SNAPSHOT_CACHE_EPOCH += 1
        _V12_SNAPSHOT_CACHE.clear()
        _UNIFIED_SNAPSHOT_CACHE.clear()
        _V12_SNAPSHOT_CACHE_STATS["hits"] = 0
        _V12_SNAPSHOT_CACHE_STATS["misses"] = 0
        _V12_SNAPSHOT_CACHE_STATS["evictions"] = 0
        _V12_SNAPSHOT_CACHE_STATS["coalesced"] = 0


def get_v12_snapshot_cache_stats() -> dict[str, int]:
    """Return current V12 index snapshot LRU cache size and hit/miss/eviction counters."""
    with _SNAPSHOT_CACHE_LOCK:
        return {
            "size": len(_V12_SNAPSHOT_CACHE),
            "maxsize": _SNAPSHOT_CACHE_MAXSIZE,
            "hits": _V12_SNAPSHOT_CACHE_STATS["hits"],
            "misses": _V12_SNAPSHOT_CACHE_STATS["misses"],
            "evictions": _V12_SNAPSHOT_CACHE_STATS["evictions"],
            "coalesced": _V12_SNAPSHOT_CACHE_STATS["coalesced"],
        }


def reset_v12_adapter() -> None:
    """Reset the process-wide cached adapter and snapshot cache (useful for tests or weight reload)."""
    global _DEFAULT_ADAPTER
    with _ADAPTER_LOCK:
        if _DEFAULT_ADAPTER is not None:
            _DEFAULT_ADAPTER.reset_engine()
        _DEFAULT_ADAPTER = None
    clear_v12_snapshot_cache()


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc_iso(dt: datetime) -> str:
    return _to_utc(dt).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _extract_path_date_utc(path: str, now_utc: datetime) -> datetime | None:
    match = _PATH_DATE_RE.search(path)
    if not match:
        return None
    try:
        parsed_day = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None
    candidate = datetime(parsed_day.year, parsed_day.month, parsed_day.day, tzinfo=timezone.utc)
    if candidate <= now_utc:
        return candidate
    return None


def _coerce_finite_vec(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if _HAS_NUMPY and isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.shape[0] == 0 or raw.dtype.kind not in ("i", "u", "f"):
            return None
        arr = np.asarray(raw, dtype=np.float64)
        if not bool(np.all(np.isfinite(arr))):
            return None
        return arr.tolist()
    tolist = getattr(raw, "tolist", None)
    if callable(tolist):
        raw = tolist()
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    out: list[float] = []
    for item in raw:
        if isinstance(item, bool):
            return None
        try:
            val = float(item)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(val):
            return None
        out.append(val)
    return out


def _coerce_finite_vec_fast(raw: Any, expected_dim: int) -> Any:
    """Fast-path 1D vector validation returning a 1D np.ndarray (when NumPy is available) or list[float]."""
    if raw is None:
        return None
    if _HAS_NUMPY and isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.shape[0] != expected_dim or raw.dtype.kind not in ("i", "u", "f"):
            return None
        if not bool(np.all(np.isfinite(raw))):
            return None
        return raw
    vec = _coerce_finite_vec(raw)
    if vec is None or len(vec) != expected_dim:
        return None
    return vec


def _hash_embedding(hasher: Any, raw: Any) -> None:
    if raw is None:
        hasher.update(b"\x00N")
        return
    if _HAS_NUMPY and isinstance(raw, np.ndarray):
        if not raw.flags.writeable:
            key = id(raw)
            with _VEC_DIGEST_CACHE_LOCK:
                cached = _READONLY_VEC_DIGEST_CACHE.get(key)
                if cached is not None and cached[0] is raw:
                    _READONLY_VEC_DIGEST_CACHE.move_to_end(key)
                    hasher.update(cached[1])
                    return
            eh = blake2b(digest_size=16)
            eh.update(b"\x00A")
            eh.update(raw.dtype.str.encode("ascii"))
            eh.update(f":{raw.shape}:".encode("ascii"))
            arr = raw if raw.flags.c_contiguous else np.ascontiguousarray(raw)
            eh.update(memoryview(arr))
            dig = b"\x00H" + eh.digest()
            with _VEC_DIGEST_CACHE_LOCK:
                _READONLY_VEC_DIGEST_CACHE[key] = (raw, dig)
                _READONLY_VEC_DIGEST_CACHE.move_to_end(key)
                while len(_READONLY_VEC_DIGEST_CACHE) > _VEC_DIGEST_CACHE_MAXSIZE:
                    _READONLY_VEC_DIGEST_CACHE.popitem(last=False)
            hasher.update(dig)
            return
        hasher.update(b"\x00A")
        hasher.update(raw.dtype.str.encode("ascii"))
        hasher.update(f":{raw.shape}:".encode("ascii"))
        arr = raw if raw.flags.c_contiguous else np.ascontiguousarray(raw)
        hasher.update(memoryview(arr))
        return
    if isinstance(raw, (list, tuple)):
        hasher.update(b"\x00L")
        hasher.update(f"{len(raw)}:".encode("ascii"))
        try:
            buf = array.array("d", raw)
            hasher.update(memoryview(buf))
            return
        except (TypeError, ValueError, OverflowError):
            pass
    hasher.update(b"\x00R")
    hasher.update(repr(raw).encode("utf-8", errors="replace"))


def _compute_evidence_snapshot_key(
    evidence: Mapping[str, Any],
    *,
    now_utc: datetime,
    q_dim: int | None,
    cutoff_turn: int | None = None,
) -> tuple[str, int | None, str, bool, bool, bool, bool]:
    """Build a strict content+scope+vector+date+mode+cutoff+session-tail+v4 fingerprint for visible `evidence`."""
    from ._p0b1_tracks import is_fix4_lex_graph_enabled, is_frontier_enabled, is_p0b1_enabled, is_rc2_enabled

    h = blake2b(digest_size=24)
    h.update(f"{len(evidence)}|{q_dim}|{cutoff_turn}|".encode("ascii"))
    include_vecs = q_dim is not None
    # Track per-session last visible turn coordinate to prevent mid-session cutoff centroid cross-talk
    sess_last_coord: dict[str, tuple[int, str, str]] = {}

    for cid, entry in evidence.items():
        h.update(b"\x1e")
        cid_s = str(cid)
        h.update(cid_s.encode("utf-8", errors="replace"))
        source = getattr(entry, "source", None)
        is_src_map = isinstance(source, Mapping)
        path = str(source.get("path", "")) if is_src_map else ""
        h.update(b"\x1f")
        h.update(path.encode("utf-8", errors="replace"))
        first_time = getattr(entry, "first_time", None)
        last_time = getattr(entry, "last_time", None)
        ft_iso = _format_utc_iso(first_time) if isinstance(first_time, datetime) else ""
        lt_iso = _format_utc_iso(last_time) if isinstance(last_time, datetime) else ""
        h.update(b"\x1f")
        if ft_iso:
            h.update(ft_iso.encode("ascii"))
        h.update(b"\x1f")
        if lt_iso:
            h.update(lt_iso.encode("ascii"))

        # Resolve session & turn coordinate + hash v4 metadata fields
        sess_val = ""
        turn_val = -1
        if is_src_map:
            for _sk in ("session", "session_id", "conversation_id"):
                _sv = source.get(_sk)
                if isinstance(_sv, str) and _sv.strip():
                    sess_val = _sv.strip()
                    break
            raw_t = source.get("turn")
            if isinstance(raw_t, int) and not isinstance(raw_t, bool):
                turn_val = raw_t
        if not sess_val:
            sess_val = path.strip() or cid_s
        coord = (turn_val, lt_iso or ft_iso, cid_s)
        prev_coord = sess_last_coord.get(sess_val)
        if prev_coord is None or coord > prev_coord:
            sess_last_coord[sess_val] = coord

        chunk = getattr(entry, "chunk", None)
        meta = getattr(chunk, "metadata", None) if chunk is not None else None
        is_meta_map = isinstance(meta, Mapping)
        for v4_k in ("ev", "v4_ev", "ot", "due", "fc", "publish_seq", "origin_turn", "source_turn", "_note_body", "turn"):
            mv = meta.get(v4_k) if is_meta_map else None
            sv = source.get(v4_k) if is_src_map else None
            val = mv if mv is not None else sv
            if val is not None:
                h.update(b"\x1b")
                h.update(f"{v4_k}={val!r}".encode("utf-8", errors="replace"))

        utterances = source.get("utterances") if is_src_map else None
        if isinstance(utterances, Sequence):
            for utt in utterances:
                if not isinstance(utt, Mapping):
                    continue
                h.update(b"\x1d")
                h.update(str(utt.get("speaker") or "").encode("ascii", errors="replace"))
                h.update(b":")
                h.update(str(utt.get("text") or "").encode("utf-8", errors="replace"))
        else:
            h.update(b"\x1c")
            h.update(str(getattr(entry, "body", "") or "").encode("utf-8", errors="replace"))
        if include_vecs:
            _hash_embedding(h, getattr(chunk, "embedding", None))

    # Hash per-session last visible turn summary
    for sess_k in sorted(sess_last_coord.keys()):
        h.update(b"\x1a")
        h.update(f"{sess_k}:{sess_last_coord[sess_k]!r}".encode("utf-8", errors="replace"))

    return (
        h.hexdigest(),
        q_dim,
        now_utc.date().isoformat(),
        is_p0b1_enabled(),
        is_fix4_lex_graph_enabled(),
        is_frontier_enabled(),
        is_rc2_enabled(),
    )


def _extract_turn_texts(entry: Any) -> tuple[str, str]:
    user_parts: list[str] = []
    asst_parts: list[str] = []
    source = getattr(entry, "source", None)
    utterances = source.get("utterances") if isinstance(source, Mapping) else None
    if isinstance(utterances, Sequence):
        for utt in utterances:
            if not isinstance(utt, Mapping):
                continue
            text = str(utt.get("text") or "").strip()
            if not text:
                continue
            speaker = utt.get("speaker")
            if speaker in ("assistant", "system"):
                asst_parts.append(text)
            else:
                user_parts.append(text)
    if not user_parts and not asst_parts:
        body = str(getattr(entry, "body", "") or "").strip()
        if body:
            user_parts.append(body)
    return "\n".join(user_parts), "\n".join(asst_parts)


def project_evidence_to_v12_turns(
    evidence: Mapping[str, Any],
    *,
    now: datetime,
    q_vec: Any = None,
) -> tuple[list[dict[str, Any]], list[list[float]] | None, list[float] | None, dict[int, str], dict[str, int], str]:
    """Project ReMe visible `Evidence` mapping into strict V12 `turns` + optional dense vectors.

    Returns `(turns, turn_vecs, clean_q_vec, tid_to_cid, cid_to_tid, now_str)`.
    Undated `.md` notes are anchored deterministically to a path date (if `<= now`) or `now - 1s`
    so they are never dropped or rejected by V12's strict UTC eligibility contract.
    """
    now_utc = _to_utc(now)
    now_str = _format_utc_iso(now_utc)
    anchor_utc = now_utc - timedelta(seconds=1)

    turns: list[dict[str, Any]] = []
    tid_to_cid: dict[int, str] = {}
    cid_to_tid: dict[str, int] = {}

    clean_q_vec = _coerce_finite_vec(q_vec)
    q_dim = len(clean_q_vec) if clean_q_vec is not None else None
    candidate_vecs: list[list[float]] | None = [] if q_dim is not None else None
    valid_vec_count = 0

    for tid, (cid, entry) in enumerate(evidence.items(), start=1):
        tid_to_cid[tid] = cid
        cid_to_tid[cid] = tid

        source = getattr(entry, "source", None)
        path = str(source.get("path", "")) if isinstance(source, Mapping) else ""
        sess_val = ""
        if isinstance(source, Mapping):
            for _sk in ("session", "session_id", "conversation_id"):
                _sv = source.get(_sk)
                if isinstance(_sv, str) and _sv.strip():
                    sess_val = _sv.strip()
                    break
        if not sess_val:
            sess_val = path.strip() if path and path.strip() else f"chunk_{tid}"
        first_time = getattr(entry, "first_time", None)
        last_time = getattr(entry, "last_time", None)

        if isinstance(first_time, datetime):
            spoken_dt = min(_to_utc(first_time), now_utc)
        elif isinstance(last_time, datetime):
            spoken_dt = min(_to_utc(last_time), now_utc)
        else:
            spoken_dt = _extract_path_date_utc(path, now_utc) or anchor_utc

        if isinstance(last_time, datetime):
            known_dt = max(min(_to_utc(last_time), now_utc), spoken_dt)
        else:
            known_dt = spoken_dt

        spoken_str = _format_utc_iso(spoken_dt)
        known_str = _format_utc_iso(known_dt)
        user_text, asst_text = _extract_turn_texts(entry)

        turns.append(
            {
                "id": tid,
                "user": user_text,
                "assistant": asst_text,
                "spoken_at": spoken_str,
                "known_at": known_str,
                "time": spoken_str,
                "date": spoken_str[:10],
                "session": sess_val,
                "session_id": sess_val,
                "authorized": True,
            },
        )

        if candidate_vecs is not None and q_dim is not None:
            chunk = getattr(entry, "chunk", None)
            emb = _coerce_finite_vec(getattr(chunk, "embedding", None))
            if emb is not None and len(emb) == q_dim:
                candidate_vecs.append(emb)
                valid_vec_count += 1
            else:
                # Per-row zero-pad instead of wiping all corpus dense vectors on 1 unembedded chunk
                candidate_vecs.append([0.0] * q_dim)

    if candidate_vecs is None or len(candidate_vecs) != len(turns) or valid_vec_count == 0:
        turn_vecs: list[list[float]] | None = None
        eff_q_vec: list[float] | None = None
    else:
        turn_vecs = candidate_vecs
        eff_q_vec = clean_q_vec

    return turns, turn_vecs, eff_q_vec, tid_to_cid, cid_to_tid, now_str


def _project_evidence_for_snapshot(
    evidence: Mapping[str, Any],
    *,
    now_utc: datetime,
    clean_q_vec: list[float] | None,
) -> tuple[list[dict[str, Any]], Any, list[float] | None, dict[int, str], dict[str, int], str, bool]:
    now_str = _format_utc_iso(now_utc)
    anchor_utc = now_utc - timedelta(seconds=1)

    turns: list[dict[str, Any]] = []
    tid_to_cid: dict[int, str] = {}
    cid_to_tid: dict[str, int] = {}

    q_dim = len(clean_q_vec) if clean_q_vec is not None else None
    candidate_vecs: list[Any] | None = [] if q_dim is not None else None
    valid_vec_count = 0
    has_clamped_time = False

    for tid, (cid, entry) in enumerate(evidence.items(), start=1):
        tid_to_cid[tid] = cid
        cid_to_tid[cid] = tid

        source = getattr(entry, "source", None)
        path = str(source.get("path", "")) if isinstance(source, Mapping) else ""
        sess_val = ""
        if isinstance(source, Mapping):
            for _sk in ("session", "session_id", "conversation_id"):
                _sv = source.get(_sk)
                if isinstance(_sv, str) and _sv.strip():
                    sess_val = _sv.strip()
                    break
        if not sess_val:
            sess_val = path.strip() if path and path.strip() else f"chunk_{tid}"
        first_time = getattr(entry, "first_time", None)
        last_time = getattr(entry, "last_time", None)

        if isinstance(first_time, datetime):
            ft_utc = _to_utc(first_time)
            if ft_utc > now_utc:
                has_clamped_time = True
            spoken_dt = min(ft_utc, now_utc)
        elif isinstance(last_time, datetime):
            lt_utc = _to_utc(last_time)
            if lt_utc > now_utc:
                has_clamped_time = True
            spoken_dt = min(lt_utc, now_utc)
        else:
            spoken_dt = _extract_path_date_utc(path, now_utc) or anchor_utc

        if isinstance(last_time, datetime):
            lt_utc = _to_utc(last_time)
            if lt_utc > now_utc:
                has_clamped_time = True
            known_dt = max(min(lt_utc, now_utc), spoken_dt)
        else:
            known_dt = spoken_dt

        spoken_str = _format_utc_iso(spoken_dt)
        known_str = _format_utc_iso(known_dt)
        user_text, asst_text = _extract_turn_texts(entry)

        turns.append(
            {
                "id": tid,
                "user": user_text,
                "assistant": asst_text,
                "spoken_at": spoken_str,
                "known_at": known_str,
                "time": spoken_str,
                "date": spoken_str[:10],
                "session": sess_val,
                "session_id": sess_val,
                "authorized": True,
            },
        )

        if candidate_vecs is not None and q_dim is not None:
            chunk = getattr(entry, "chunk", None)
            emb = _coerce_finite_vec_fast(getattr(chunk, "embedding", None), q_dim)
            if emb is not None:
                candidate_vecs.append(emb)
                valid_vec_count += 1
            else:
                candidate_vecs.append(np.zeros(q_dim, dtype=np.float64) if _HAS_NUMPY else [0.0] * q_dim)

    if candidate_vecs is None or len(candidate_vecs) != len(turns) or valid_vec_count == 0:
        turn_vecs: Any = None
        eff_q_vec: list[float] | None = None
    elif _HAS_NUMPY:
        turn_vecs = np.asarray(candidate_vecs, dtype=np.float64)
        eff_q_vec = clean_q_vec
    else:
        turn_vecs = candidate_vecs
        eff_q_vec = clean_q_vec

    return turns, turn_vecs, eff_q_vec, tid_to_cid, cid_to_tid, now_str, has_clamped_time


def _snapshot_time_ok(cached: _CachedV12Snapshot, now_utc: datetime, now_str: str) -> bool:
    return now_str == cached.built_now_str if cached.has_clamped_time else now_utc >= cached.built_now_utc


def _build_v12_snapshot_uncached(
    evidence: Mapping[str, Any],
    *,
    now_utc: datetime,
    clean_q_vec: list[float] | None,
) -> tuple[_CachedV12Snapshot, list[float] | None]:
    turns, turn_vecs, eff_q_vec, tid_to_cid, cid_to_tid, built_now_str, has_clamped_time = (
        _project_evidence_for_snapshot(
            evidence,
            now_utc=now_utc,
            clean_q_vec=clean_q_vec,
        )
    )
    mp_index = MultiPathRecallIndex.from_visible_subset(
        turns,
        turn_vecs,
        list(range(len(turns))),
        now_str=built_now_str,
    )
    snapshot = _CachedV12Snapshot(
        mp_index=mp_index,
        tid_to_cid=tid_to_cid,
        cid_to_tid=cid_to_tid,
        has_dense_vecs=turn_vecs is not None,
        built_now_utc=now_utc,
        built_now_str=built_now_str,
        has_clamped_time=has_clamped_time,
    )
    return snapshot, eff_q_vec


def _get_or_build_v12_snapshot(
    evidence: Mapping[str, Any],
    *,
    now: datetime,
    q_vec: Any,
    cutoff_turn: int | None = None,
) -> tuple[_CachedV12Snapshot, list[float] | None, str, bool]:
    now_utc = _to_utc(now)
    now_str = _format_utc_iso(now_utc)
    clean_q_vec = _coerce_finite_vec(q_vec)
    q_dim = len(clean_q_vec) if clean_q_vec is not None else None
    cache_key = _compute_evidence_snapshot_key(
        evidence, now_utc=now_utc, q_dim=q_dim, cutoff_turn=cutoff_turn
    )

    # Singleflight per cache_key: different snapshots never block each other,
    # concurrent identical-snapshot misses share one build, and failures/cancellations
    # always clean up and wake waiters so callers can safely retry without deadlocks.
    while True:
        inflight: _InFlightV12Build | None = None
        is_builder = False
        build_epoch = 0
        with _SNAPSHOT_CACHE_LOCK:
            cached = _V12_SNAPSHOT_CACHE.get(cache_key)
            if cached is not None and _snapshot_time_ok(cached, now_utc, now_str):
                _V12_SNAPSHOT_CACHE.move_to_end(cache_key)
                _V12_SNAPSHOT_CACHE_STATS["hits"] += 1
                eff_q_vec = clean_q_vec if cached.has_dense_vecs else None
                return cached, eff_q_vec, now_str, True

            existing_inflight = _V12_SNAPSHOT_INFLIGHT.get(cache_key)
            if existing_inflight is not None:
                inflight = existing_inflight
            else:
                build_epoch = _V12_SNAPSHOT_CACHE_EPOCH
                inflight = _InFlightV12Build(event=threading.Event())
                _V12_SNAPSHOT_INFLIGHT[cache_key] = inflight
                is_builder = True

        if not is_builder and inflight is not None:
            inflight.event.wait()
            snap = inflight.snapshot
            if snap is not None and _snapshot_time_ok(snap, now_utc, now_str):
                with _SNAPSHOT_CACHE_LOCK:
                    if _V12_SNAPSHOT_CACHE.get(cache_key) is snap:
                        _V12_SNAPSHOT_CACHE.move_to_end(cache_key)
                    _V12_SNAPSHOT_CACHE_STATS["hits"] += 1
                    _V12_SNAPSHOT_CACHE_STATS["coalesced"] += 1
                eff_q_vec = clean_q_vec if snap.has_dense_vecs else None
                return snap, eff_q_vec, now_str, True
            # Builder failed, was cancelled, or produced a timestamp-incompatible snapshot:
            # fall through and attempt a clean build on the next iteration.
            continue

        try:
            snapshot, eff_q_vec = _build_v12_snapshot_uncached(
                evidence,
                now_utc=now_utc,
                clean_q_vec=clean_q_vec,
            )
        except BaseException as exc:
            if inflight is not None:
                inflight.error = exc
            raise
        else:
            with _SNAPSHOT_CACHE_LOCK:
                _V12_SNAPSHOT_CACHE_STATS["misses"] += 1
                if _V12_SNAPSHOT_CACHE_EPOCH == build_epoch:
                    _V12_SNAPSHOT_CACHE[cache_key] = snapshot
                    _V12_SNAPSHOT_CACHE.move_to_end(cache_key)
                    while len(_V12_SNAPSHOT_CACHE) > _SNAPSHOT_CACHE_MAXSIZE:
                        _V12_SNAPSHOT_CACHE.popitem(last=False)
                        _V12_SNAPSHOT_CACHE_STATS["evictions"] += 1
            if inflight is not None:
                inflight.snapshot = snapshot
            return snapshot, eff_q_vec, now_str, False
        finally:
            if inflight is not None:
                with _SNAPSHOT_CACHE_LOCK:
                    if _V12_SNAPSHOT_INFLIGHT.get(cache_key) is inflight:
                        _V12_SNAPSHOT_INFLIGHT.pop(cache_key, None)
                inflight.event.set()


def _build_unified_v12_snapshot(
    evidence: Mapping[str, Any],
    *,
    now: datetime,
    q_vec: Any,
    cutoff_turn: int | None = None,
) -> tuple[_CachedV12Snapshot, list[float] | None, str]:
    """Project L0-authorized `evidence` into a `UnifiedRecallIndex` snapshot carrying v4 & note metadata."""
    from .unified_recall import UnifiedRecallIndex

    now_utc = _to_utc(now)
    now_str = _format_utc_iso(now_utc)
    clean_q_vec = _coerce_finite_vec(q_vec)
    turns, turn_vecs, eff_q_vec, tid_to_cid, cid_to_tid, built_now_str, has_clamped_time = (
        _project_evidence_for_snapshot(
            evidence,
            now_utc=now_utc,
            clean_q_vec=clean_q_vec,
        )
    )
    # Enrich projected turns with v4 metadata, orig_turn, and unsigned-note markers for T3/T1 safety
    for tid, (cid, entry) in enumerate(evidence.items(), start=1):
        t = turns[tid - 1]
        source = getattr(entry, "source", None)
        if not isinstance(source, Mapping):
            source = {}
        chunk = getattr(entry, "chunk", None)
        meta = getattr(chunk, "metadata", None) if chunk is not None else {}
        if not isinstance(meta, Mapping):
            meta = {}
        path = str(source.get("path") or (getattr(chunk, "path", "") if chunk is not None else ""))
        t["path"] = path
        if is_daily_index_path(path):
            t["is_daily_index"] = True
        utts = source.get("utterances") or ()
        is_unsigned = bool(
            path.lower().endswith(".md")
            and (
                not utts
                or all(isinstance(u, Mapping) and u.get("speaker") is None for u in utts)
            )
        )
        if is_unsigned or meta.get("_note_body") or source.get("_note_body"):
            t["_note_body"] = True
        orig_t = source.get("turn")
        if isinstance(orig_t, int) and not isinstance(orig_t, bool):
            t["orig_turn"] = orig_t
            t["turn"] = orig_t
        sl = source.get("start_line")
        if isinstance(sl, int) and not isinstance(sl, bool):
            t["start_line"] = sl
        for v4_k in ("ev", "v4_ev", "ot", "due", "fc", "publish_seq", "origin_turn", "source_turn", "schema_version"):
            val = meta.get(v4_k) if meta.get(v4_k) is not None else source.get(v4_k)
            if val is not None:
                t[v4_k] = val

    u_index = UnifiedRecallIndex(turns, turn_vecs)
    # Expose `turn_vecs` on the index object for SinglePoolPriorScorer Pool construction
    u_index.turn_vecs = turn_vecs  # type: ignore[attr-defined]
    snapshot = _CachedV12Snapshot(
        mp_index=u_index,  # type: ignore[arg-type]
        tid_to_cid=tid_to_cid,
        cid_to_tid=cid_to_tid,
        has_dense_vecs=turn_vecs is not None,
        built_now_utc=now_utc,
        built_now_str=built_now_str,
        has_clamped_time=has_clamped_time,
    )
    return snapshot, eff_q_vec, now_str


def _get_or_build_unified_v12_snapshot(
    evidence: Mapping[str, Any],
    *,
    now: datetime,
    q_vec: Any,
    cutoff_turn: int | None = None,
) -> tuple[_CachedV12Snapshot, list[float] | None, str, bool]:
    """Process-wide singleflight LRU cache for `UnifiedRecallIndex` with safe Layer-3 prefix seeding.

    - Exact corpus/cutoff hit -> O(1) return (0 ms rebuild).
    - Monotonic prefix append (e.g. live chat growing turn-by-turn) -> seeds the previous verified
      `_UnifiedVerifiedSnapshot` into the new `UnifiedRecallIndex`, where `can_prefix_reuse_for()`
      cryptographically validates every prefix turn/vector/timestamp before O(Delta) incremental reuse.
    - Any edit, revocation, reschedule, or mismatch falls back cleanly to a full rebuild.
    """
    now_utc = _to_utc(now)
    now_str = _format_utc_iso(now_utc)
    clean_q_vec = _coerce_finite_vec(q_vec)
    q_dim = len(clean_q_vec) if clean_q_vec is not None else None
    cache_key = ("unified5",) + _compute_evidence_snapshot_key(
        evidence, now_utc=now_utc, q_dim=q_dim, cutoff_turn=cutoff_turn
    )

    while True:
        inflight: _InFlightV12Build | None = None
        is_builder = False
        build_epoch = 0
        prefix_seed_snap = None
        with _SNAPSHOT_CACHE_LOCK:
            cached = _UNIFIED_SNAPSHOT_CACHE.get(cache_key)
            if cached is not None and _snapshot_time_ok(cached, now_utc, now_str):
                _UNIFIED_SNAPSHOT_CACHE.move_to_end(cache_key)
                _V12_SNAPSHOT_CACHE_STATS["hits"] += 1
                eff_q_vec = clean_q_vec if cached.has_dense_vecs else None
                return cached, eff_q_vec, now_str, True

            existing_inflight = _UNIFIED_SNAPSHOT_INFLIGHT.get(cache_key)
            if existing_inflight is not None:
                inflight = existing_inflight
            else:
                build_epoch = _V12_SNAPSHOT_CACHE_EPOCH
                inflight = _InFlightV12Build(event=threading.Event())
                _UNIFIED_SNAPSHOT_INFLIGHT[cache_key] = inflight
                is_builder = True
                # Look for the largest strictly shorter cached unified snapshot as a Layer-3 prefix seed
                ev_len = len(evidence)
                best_n = 0
                for prev_cached in reversed(_UNIFIED_SNAPSHOT_CACHE.values()):
                    prev_n = len(prev_cached.tid_to_cid)
                    if best_n < prev_n < ev_len:
                        prev_idx = prev_cached.mp_index
                        prev_lock = getattr(prev_idx, "_lock", None)
                        prev_sc = getattr(prev_idx, "_snapshot_cache", None)
                        if prev_lock is not None and prev_sc:
                            with prev_lock:
                                for vsnap in reversed(prev_sc.values()):
                                    if getattr(vsnap, "n_docs", 0) == prev_n:
                                        prefix_seed_snap = vsnap
                                        best_n = prev_n
                                        break

        if not is_builder and inflight is not None:
            inflight.event.wait()
            snap = inflight.snapshot
            if snap is not None and _snapshot_time_ok(snap, now_utc, now_str):
                with _SNAPSHOT_CACHE_LOCK:
                    if _UNIFIED_SNAPSHOT_CACHE.get(cache_key) is snap:
                        _UNIFIED_SNAPSHOT_CACHE.move_to_end(cache_key)
                    _V12_SNAPSHOT_CACHE_STATS["hits"] += 1
                    _V12_SNAPSHOT_CACHE_STATS["coalesced"] += 1
                eff_q_vec = clean_q_vec if snap.has_dense_vecs else None
                return snap, eff_q_vec, now_str, True
            continue

        try:
            snapshot, eff_q_vec, built_now_str = _build_unified_v12_snapshot(
                evidence,
                now=now,
                q_vec=q_vec,
                cutoff_turn=cutoff_turn,
            )
            if prefix_seed_snap is not None and hasattr(snapshot.mp_index, "seed_prefix_snapshot"):
                snapshot.mp_index.seed_prefix_snapshot(prefix_seed_snap)
        except BaseException as exc:
            if inflight is not None:
                inflight.error = exc
            raise
        else:
            with _SNAPSHOT_CACHE_LOCK:
                _V12_SNAPSHOT_CACHE_STATS["misses"] += 1
                if _V12_SNAPSHOT_CACHE_EPOCH == build_epoch:
                    _UNIFIED_SNAPSHOT_CACHE[cache_key] = snapshot
                    _UNIFIED_SNAPSHOT_CACHE.move_to_end(cache_key)
                    while len(_UNIFIED_SNAPSHOT_CACHE) > _SNAPSHOT_CACHE_MAXSIZE:
                        _UNIFIED_SNAPSHOT_CACHE.popitem(last=False)
                        _V12_SNAPSHOT_CACHE_STATS["evictions"] += 1
            if inflight is not None:
                inflight.snapshot = snapshot
            return snapshot, eff_q_vec, built_now_str, False
        finally:
            if inflight is not None:
                with _SNAPSHOT_CACHE_LOCK:
                    if _UNIFIED_SNAPSHOT_INFLIGHT.get(cache_key) is inflight:
                        _UNIFIED_SNAPSHOT_INFLIGHT.pop(cache_key, None)
                inflight.event.set()


def _make_trace(
    *,
    v12_enabled: bool,
    v12_fallback: bool,
    fallback_reason: str | None,
    order_changed: bool,
    pool_size: int,
    latency_ms: float,
    backend: str,
    model_version: str = MODEL_VERSION,
    snapshot_cache_hit: bool = False,
) -> dict[str, Any]:
    return {
        "v12_enabled": v12_enabled,
        "v12_fallback": v12_fallback,
        "fallback_reason": fallback_reason,
        "order_changed": order_changed,
        "pool_size": int(pool_size),
        "latency_ms": round(float(latency_ms), 4),
        "backend": str(backend),
        "model_version": str(model_version),
        "snapshot_cache_hit": bool(snapshot_cache_hit),
    }


def _resolve_adagres_alpha(env: Mapping[str, str] | None = None) -> float:
    src = os.environ if env is None else env
    raw = src.get("REME_TWINWAKE_V12_ADAGRES_ALPHA")
    if raw is None or not str(raw).strip():
        return 0.20
    try:
        val = float(str(raw).strip())
        return val if math.isfinite(val) and val >= 0.0 else 0.0
    except ValueError:
        return 0.20


_AGG_INTENT_QUERY_RE = re.compile(
    r"(?:所有|全部|一共|总共|合计|总计|几次|多少次|多少|哪些|分别|汇总|总结|列出|清单|盘点|"
    r"每次|历次|各次|都有哪些|都做过|都买过|都去过|统计|"
    r"\b(?:how\s+many|all\s+the|every\s+time|list\s+all|total|sum\s+up|count|each\s+time|aggregate|summarize\s+all)\b)",
    re.IGNORECASE,
)


def _is_aggregate_query_intent(query: str | None) -> bool:
    return bool(query and _AGG_INTENT_QUERY_RE.search(query))


def _is_upstream_cross_day_enabled(query: str | None = None) -> bool:
    raw_up = os.getenv("STENO_354_ADAGRES_CROSS_DAY_UPSTREAM")
    if raw_up is not None and raw_up.strip():
        on = raw_up.strip().lower() in {"1", "true", "yes", "on"}
    else:
        on = os.getenv("STENO_354_ADAGRES_CROSS_DAY_EXEMPT", "0").strip().lower() in {"1", "true", "yes", "on"}
    if not on:
        return False
    agg_only = os.getenv("STENO_354_ADAGRES_AGG_ONLY", "0").strip().lower() in {"1", "true", "yes", "on"}
    if agg_only:
        return _is_aggregate_query_intent(query)
    return True


def _is_cand_correction_pair(ca: Mapping[str, Any], cb: Mapping[str, Any]) -> bool:
    sa = ca.get("supersedes_ids") or ()
    sb = cb.get("supersedes_ids") or ()
    if not sa and not sb:
        return False
    id_a = {str(x) for x in (ca.get("id"), ca.get("root_id"), ca.get("tid"), f"t{ca.get('tid')}") if x is not None}
    id_b = {str(x) for x in (cb.get("id"), cb.get("root_id"), cb.get("tid"), f"t{cb.get('tid')}") if x is not None}
    if any(str(x) in id_b for x in sa) or any(str(x) in id_a for x in sb):
        return True
    return False


def _apply_adagres_dedup(
    candidates: Sequence[Mapping[str, Any]] | None,
    scores: Sequence[float] | None,
    turn_vecs: Any,
    *,
    top_k: int,
    alpha: float,
    correction_protect: bool = False,
    query: str = "",
) -> list[int] | None:
    """Apply closed-form AdaGReS semantic redundancy penalty over V12 candidates (pure CPU, O(KN))."""
    if alpha <= 0.0 or top_k <= 1 or candidates is None or scores is None:
        return None
    if len(candidates) <= 1 or len(candidates) != len(scores):
        return None
    if turn_vecs is None or not _HAS_NUMPY or np is None:
        return None
    try:
        mat = np.asarray(turn_vecs, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
            return None
        n = len(candidates)
        if n <= 1:
            return None
        score_arr = np.asarray([float(x) for x in scores], dtype=np.float64)
        order = np.argsort(-score_arr, kind="stable")
        tids = [int(candidates[int(i)]["tid"]) for i in order]
        score_arr = score_arr[order]
        idxs = [tid - 1 for tid in tids]
        if any(idx < 0 or idx >= mat.shape[0] for idx in idxs):
            return None
        vecs = mat[idxs]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        vecs = vecs / norms
        sim_mat = np.clip(vecs @ vecs.T, -1.0, 1.0)

        s_hi = float(score_arr[0])
        s_lo = float(score_arr[min(n - 1, 29)])
        norm_scores = np.clip((score_arr - s_lo) / max(1e-6, s_hi - s_lo), 0.0, 1.0)

        n_top = min(n, 30)
        if n_top < 3:
            return tids[:top_k]
        tri = sim_mat[:n_top, :n_top][np.triu_indices(n_top, k=1)]
        sim_std = float(np.std(tri))
        beta_star = (
            min(1.0, max(0.0, float(np.std(norm_scores[:n_top])) / max(0.05, sim_std)))
            if sim_std > 1e-6
            else 0.0
        )
        beta = alpha * beta_star
        if beta <= 1e-9:
            return tids[:top_k]

        cross_day_on = _is_upstream_cross_day_enabled(query)
        cross_day_scale = 0.35
        ord_cands = [candidates[int(i)] for i in order] if (cross_day_on or correction_protect) else []
        if cross_day_on:
            raw_sc = os.getenv("STENO_354_ADAGRES_CROSS_DAY_SCALE")
            if raw_sc is not None and raw_sc.strip():
                try:
                    sc_v = float(raw_sc.strip())
                    if math.isfinite(sc_v):
                        cross_day_scale = max(0.0, min(1.0, sc_v))
                except ValueError:
                    pass
            sess_list = [str(c.get("session") or c.get("session_id") or "").strip() for c in ord_cands]
            day_list: list[str] = []
            for c in ord_cands:
                raw_d = str(c.get("date") or c.get("timestamp") or c.get("time") or "").strip()[:10]
                if len(raw_d) == 10 and raw_d[4] == "-" and raw_d[7] == "-":
                    try:
                        date.fromisoformat(raw_d)
                        day_list.append(raw_d)
                    except ValueError:
                        day_list.append("")
                else:
                    day_list.append("")
            text_list = [str(c.get("user") or c.get("text") or "").strip() for c in ord_cands]
            compact_list = ["".join(t.casefold().split()) for t in text_list]
            tok_list = [
                set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", t.casefold()))
                for t in text_list
            ]

        has_any_supersedes = bool(correction_protect and any(c.get("supersedes_ids") for c in ord_cands))
        limit = min(int(top_k), n)
        used = np.zeros(n, dtype=bool)
        max_sim = np.zeros(n, dtype=np.float32)
        chosen: list[int] = []
        for step in range(limit):
            if step == 0:
                best = 0
            else:
                vals = norm_scores + 1e-4 * score_arr - beta * max_sim
                vals = np.where(used, -1e18, vals)
                best = int(np.argmax(vals))
            chosen.append(tids[best])
            used[best] = True
            if (not cross_day_on or cross_day_scale >= 1.0) and not has_any_supersedes:
                np.maximum(max_sim, sim_mat[:, best], out=max_sim)
            else:
                col = sim_mat[:, best].copy()
                if has_any_supersedes:
                    cb_obj = ord_cands[best]
                    for ci in range(n):
                        if not used[ci] and _is_cand_correction_pair(ord_cands[ci], cb_obj):
                            col[ci] = np.float32(0.0)
                if cross_day_on and cross_day_scale < 1.0:
                    sb = sess_list[best]
                    db = day_list[best]
                    cb = compact_list[best]
                    tb = tok_list[best]
                    if sb and db:
                        for ci in range(n):
                            if used[ci] or col[ci] <= 0.0:
                                continue
                            sc = sess_list[ci]
                            dc = day_list[ci]
                            if sc and dc and sc != sb and dc != db:
                                s_val = float(col[ci])
                                near_dup = s_val >= 0.985 or (bool(cb) and compact_list[ci] == cb)
                                if not near_dup and tb and tok_list[ci]:
                                    inter = len(tb & tok_list[ci])
                                    union = len(tb | tok_list[ci])
                                    if union > 0 and (inter / union) >= 0.80:
                                        near_dup = True
                                if not near_dup:
                                    col[ci] = np.float32(s_val * cross_day_scale)
                np.maximum(max_sim, col, out=max_sim)
        return chosen
    except Exception:
        return None


def run_v12_retrieval_bridge(
    *,
    query: str,
    evidence: Mapping[str, Any],
    native_selected: Sequence[str],
    now: datetime,
    top_k: int,
    q_vec: Any = None,
    adapter: ReMeTwinWakeV12Adapter | None = None,
    env: Mapping[str, str] | None = None,
    daily_dir: str = "daily",
) -> tuple[list[str], dict[str, Any]]:
    """Run NextGen V12 retrieval over full visible `evidence` with zero-crash fallback.

    Returns `(selected_chunk_ids, v12_trace)`.
    When `REME_TWINWAKE_V12_RETRIEVAL != '1'` or on any bridge/runtime/weight error,
    preserves `native_selected` untouched and reports honest fallback telemetry.
    """
    t0 = time.perf_counter()
    native_list = list(native_selected)
    v12_enabled = is_v12_retrieval_enabled(env)
    if not v12_enabled:
        return native_list, _make_trace(
            v12_enabled=False,
            v12_fallback=True,
            fallback_reason="disabled_by_env",
            order_changed=False,
            pool_size=len(evidence),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend="native_rrf_fallback",
        )

    if not evidence or top_k <= 0:
        return native_list, _make_trace(
            v12_enabled=True,
            v12_fallback=True,
            fallback_reason="empty_candidates",
            order_changed=False,
            pool_size=len(evidence),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend="native_rrf_fallback",
        )

    try:
        eff_adapter = adapter if adapter is not None else get_v12_adapter()
        daily_index_count = sum(
            1 for entry in evidence.values() if is_daily_index_path(entry.chunk.path, daily_dir)
        )
        snapshot_cache_hit = False
        if isinstance(eff_adapter, ReMeTwinWakeV12Adapter):
            snapshot, eff_q_vec, now_str, snapshot_cache_hit = _get_or_build_v12_snapshot(
                evidence,
                now=now,
                q_vec=q_vec,
            )
            tid_to_cid = snapshot.tid_to_cid
            cid_to_tid = snapshot.cid_to_tid
            native_tids = [cid_to_tid[cid] for cid in native_list if cid in cid_to_tid]
            retrieve_top_k = min(len(tid_to_cid), int(top_k) + daily_index_count)
            res = eff_adapter.retrieve(
                None,
                None,
                query,
                eff_q_vec,
                now_str,
                mp_index=snapshot.mp_index,
                top_k=retrieve_top_k,
                enabled=True,
                fallback_fn=lambda: native_tids,
                compute_baseline_diff=False,
            )
        else:
            turns, turn_vecs, eff_q_vec, tid_to_cid, cid_to_tid, now_str = project_evidence_to_v12_turns(
                evidence,
                now=now,
                q_vec=q_vec,
            )
            native_tids = [cid_to_tid[cid] for cid in native_list if cid in cid_to_tid]
            retrieve_top_k = min(len(turns), int(top_k) + daily_index_count)
            res = eff_adapter.retrieve(
                turns,
                turn_vecs,
                query,
                eff_q_vec,
                now_str,
                top_k=retrieve_top_k,
                enabled=True,
                fallback_fn=lambda: native_tids,
            )
        rt = res.get("runtime_trace") or {}
        if rt.get("v12_fallback", True):
            return native_list, _make_trace(
                v12_enabled=True,
                v12_fallback=True,
                fallback_reason=str(rt.get("fallback_reason") or "adapter_fallback"),
                order_changed=False,
                pool_size=int(rt.get("pool_size", len(evidence))),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend=str(rt.get("backend") or "native_rrf_fallback"),
                model_version=str(rt.get("model_version") or MODEL_VERSION),
                snapshot_cache_hit=snapshot_cache_hit,
            )

        raw_top_tids = res.get("top_k_tids") or ()
        adagres_alpha = _resolve_adagres_alpha(env)
        if isinstance(eff_adapter, ReMeTwinWakeV12Adapter) and adagres_alpha > 0.0:
            deduped_tids = _apply_adagres_dedup(
                res.get("candidates"),
                res.get("scores"),
                getattr(snapshot.mp_index, "_raw_turn_vecs", None),
                top_k=retrieve_top_k,
                alpha=adagres_alpha,
                query=query,
            )
            if deduped_tids:
                raw_top_tids = deduped_tids

        mapped: list[str] = []
        seen_cids: set[str] = set()
        for raw_tid in raw_top_tids:
            cid = tid_to_cid.get(int(raw_tid))
            if cid is not None and cid in evidence and cid not in seen_cids:
                seen_cids.add(cid)
                mapped.append(cid)

        if not mapped:
            return native_list, _make_trace(
                v12_enabled=True,
                v12_fallback=True,
                fallback_reason="empty_v12_output",
                order_changed=False,
                pool_size=int(rt.get("pool_size", len(evidence))),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend="native_rrf_fallback",
                model_version=str(rt.get("model_version") or MODEL_VERSION),
                snapshot_cache_hit=snapshot_cache_hit,
            )

        mapped = sorted(
            mapped,
            key=lambda key: is_daily_index_path(evidence[key].chunk.path, daily_dir),
        )[: int(top_k)]

        return mapped, _make_trace(
            v12_enabled=True,
            v12_fallback=False,
            fallback_reason=None,
            order_changed=mapped != native_list,
            pool_size=int(rt.get("pool_size", len(evidence))),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=str(rt.get("backend") or "pure_python"),
            model_version=str(rt.get("model_version") or MODEL_VERSION),
            snapshot_cache_hit=snapshot_cache_hit,
        )
    except Exception as exc:
        return native_list, _make_trace(
            v12_enabled=True,
            v12_fallback=True,
            fallback_reason=f"bridge_error:{type(exc).__name__}: {exc}",
            order_changed=False,
            pool_size=len(evidence),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend="native_rrf_fallback",
        )


__all__ = [
    "ENV_TOGGLE_NAME",
    "clear_v12_snapshot_cache",
    "get_v12_adapter",
    "get_v12_snapshot_cache_stats",
    "is_v12_retrieval_enabled",
    "project_evidence_to_v12_turns",
    "reset_v12_adapter",
    "run_v12_retrieval_bridge",
]
