#!/usr/bin/env python3
"""Steno 3.5.0 Precision-Recall Frontier Native Tracks (`M2-M5`, Pure CPU, Zero New Vectors, Zero LLM).

Built strictly inside `_VerifiedVisibleSnapshot` over caller-verified visible turns
(`authorized=True`, `spoken_at <= now_ns`, `known_at <= now_ns`). Zero full-corpus pre-build
and zero future/revoked turn leakage.

Implements:
  - `SnapshotEpisodeAux`: Lazy snapshot-local same-session Gaussian gather weights for
    exact `<0.2ms` `ctx5`/`ctx9` dense smoothing + `O(1)` adjacent-turn coherence `adj_cos`
    + chronological session bounds & recency order.
  - M2 (`score_local_episode_ctx` + `retrieve_explicit_temporal_fast`): Local-episode smoothed
    dense + adaptive explicit-temporal quota & episode-aware temporal ranking.
  - M3 (`retrieve_episode_cluster`): Strictly bracketed interior gap-fill (`gap <= 5`) +
    coherence-gated local episode window (`+-1..2`) replacing noisy SessionBroad on non-broad queries.
  - M4 (`recency_tail`): Working-memory recency tail (`K = STENO_35_FRONTIER_RECENCY_K`, default 2).
  - M5 (`compute_frontier_fusion`): Two-tier sharp-primary / adaptive-auxiliary RRF + z-score
    pool fusion ordering and orthogonal provenance features for next-gen `joint3` / R5 rerankers.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from hashlib import blake2b
import math
from threading import Lock
from typing import Any

from ._p0b1_tracks import canonical_p0b1_quotas
from ._recall_temporal import extract_temporal_anchors
from ._recall_utils import (
    _HAS_NUMPY,
    _py_dot,
    _py_mean_vec,
    _py_norm,
    _py_unit_vec,
    np,
    parse_exact_utc_ns,
    parse_utc_minute_ns,
)


@dataclass(frozen=True)
class FrontierHyperParams:
    """General-purpose precision-recall frontier hyperparameters."""

    bracket_max_gap: int = 5
    episode_radius: int = 2
    explicit_temp_quota_240: int = 72
    explicit_temp_quota_180: int = 40
    explicit_temp_quota_120: int = 24
    episode_quota_240: int = 38
    episode_quota_180: int = 12
    episode_quota_120: int = 8
    ctx_track_quota_240: int = 10
    ctx_track_quota_180: int = 0
    ctx_track_quota_120: int = 0


DEFAULT_FRONTIER_HP = FrontierHyperParams()


@dataclass(frozen=True)
class RC2HyperParams:
    """Frozen `v3.5.0-recall-rc2` (`A8_RC2_FULL`) hyperparameters for R1–R5."""

    same_month_floor: float = 0.70
    now_frame_weight: float = 0.25
    future_proj_weight: float = 0.92
    temp_quota_240: int = 108
    ep_quota_240_exp: int = 44
    ep_quota_240_nonexp: int = 56
    ctx_quota_240_nonexp: int = 16
    spine_quota_240_exp: int = 14
    spine_quota_240_nonexp: int = 22
    spine_top_k_sess: int = 4
    r3_extra_bracket_gap: int = 10


DEFAULT_RC2_HP = RC2HyperParams()


class SessionAuxData:
    """Lazy zero-cost session centroid & mapping cache built strictly inside `_VerifiedVisibleSnapshot`."""

    def __init__(self, aux: "SnapshotEpisodeAux", *, shared_broad: Any = None) -> None:
        self.sess_names: tuple[str, ...] = tuple(sorted(aux.sess_turns.keys()))
        self.n_sessions: int = len(self.sess_names)
        self.sess_to_sid: dict[str, int] = {s: i for i, s in enumerate(self.sess_names)}
        self.reused_from_broad: bool = False

        broad_sv = getattr(shared_broad, "_sess_vecs_val", None) if shared_broad is not None else None
        broad_s2id = getattr(shared_broad, "sess_to_id", None) if shared_broad is not None else None
        can_reuse_broad = (
            broad_sv is not None
            and isinstance(broad_s2id, Mapping)
            and all(s in broad_s2id for s in self.sess_names)
        )

        if _HAS_NUMPY:
            self.doc_sid: Any = np.array(
                [self.sess_to_sid[s] for s in aux.turn_sessions], dtype=np.int32
            )
            self.sess_idx_arrays: tuple[Any, ...] = tuple(
                np.asarray(aux.sess_turns[s], dtype=np.int32) for s in self.sess_names
            )
            self.sess_lens: Any = np.array([len(a) for a in self.sess_idx_arrays], dtype=np.float64)
            if aux.has_vecs and aux.unit_vecs is not None and self.n_sessions > 0:
                if can_reuse_broad and isinstance(broad_sv, np.ndarray):
                    order = [int(broad_s2id[s]) for s in self.sess_names]
                    self.centroids: Any = np.asarray(broad_sv[order], dtype=np.float32)
                    self.reused_from_broad = True
                else:
                    dim = aux.unit_vecs.shape[1]
                    cents = np.zeros((self.n_sessions, dim), dtype=np.float32)
                    for sid, arr in enumerate(self.sess_idx_arrays):
                        mv = aux.unit_vecs[arr].mean(axis=0)
                        nrm = float(np.linalg.norm(mv))
                        if nrm > 1e-9:
                            cents[sid] = mv / nrm
                    self.centroids = cents
            else:
                self.centroids = None
        else:
            self.doc_sid = tuple(self.sess_to_sid[s] for s in aux.turn_sessions)
            self.sess_idx_arrays = tuple(tuple(aux.sess_turns[s]) for s in self.sess_names)
            self.sess_lens = tuple(float(len(a)) for a in self.sess_idx_arrays)
            if aux.py_unit_vecs is not None and self.n_sessions > 0 and len(aux.py_unit_vecs) > 0:
                if can_reuse_broad and isinstance(broad_sv, (list, tuple)):
                    self.centroids = tuple(tuple(broad_sv[int(broad_s2id[s])]) for s in self.sess_names)
                    self.reused_from_broad = True
                else:
                    dim = len(aux.py_unit_vecs[0])
                    cents_py: list[tuple[float, ...]] = []
                    for arr in self.sess_idx_arrays:
                        mv = _py_mean_vec([aux.py_unit_vecs[idx] for idx in arr], dim)
                        cents_py.append(tuple(_py_unit_vec(mv)))
                    self.centroids = tuple(cents_py)
            else:
                self.centroids = None


_SESS_EPISODE_CACHE_MAXSIZE = 4096
_SESS_EPISODE_CACHE_LOCK = Lock()
_SESS_EPISODE_CACHE: OrderedDict[tuple[tuple[int, ...], bytes], tuple[Any, Any, dict[int, Any]]] = OrderedDict()
_CTX5_OFFSETS = (-2, -1, 0, 1, 2)
_CTX5_RAW_WS = tuple(math.exp(-0.5 * (d / 1.4) ** 2) for d in _CTX5_OFFSETS)
_CTX9_OFFSETS = (-4, -3, -2, -1, 0, 1, 2, 3, 4)
_CTX9_RAW_WS = tuple(math.exp(-0.5 * (d / 2.5) ** 2) for d in _CTX9_OFFSETS)
_ADJ_DS = (-3, -2, -1, 1, 2, 3)


def _compute_session_ctx_and_adj_cached(
    sess_tids: tuple[int, ...],
    sess_unit_vecs: Any,
) -> tuple[Any, Any, dict[int, Any]]:
    """Exact bit-for-bit per-session (w5_rel, w9_rel, adj_cos_rel) cache.

    Pure function of the session's ordered turn IDs and unit vectors: 100% independent
    of cutoff_turn, other sessions, or query ordering (0.0 ULP drift).
    """
    m = len(sess_tids)
    # Content-addressed digest over contiguous float32 bytes of this session's unit vectors
    arr = np.ascontiguousarray(sess_unit_vecs, dtype=np.float32)
    h = blake2b(memoryview(arr), digest_size=12).digest()
    ckey = (sess_tids, h)
    with _SESS_EPISODE_CACHE_LOCK:
        hit = _SESS_EPISODE_CACHE.get(ckey)
        if hit is not None:
            _SESS_EPISODE_CACHE.move_to_end(ckey)
            return hit

    def _one_ctx(offsets: tuple[int, ...], raw_ws: tuple[float, ...]) -> Any:
        k = len(offsets)
        w_rel = np.zeros((k, m), dtype=np.float32)
        acc = np.zeros_like(arr)
        for row_i, (d, rw) in enumerate(zip(offsets, raw_ws)):
            if d == 0:
                w_rel[row_i, :] = rw
                acc += rw * arr
            elif d > 0 and m > d:
                w_rel[row_i, : m - d] = rw
                acc[: m - d] += rw * arr[d:]
            elif d < 0 and m > -d:
                ad = -d
                w_rel[row_i, ad:] = rw
                acc[ad:] += rw * arr[: m - ad]
        c_norms = np.linalg.norm(acc, axis=1)
        inv_cn = np.where(c_norms > 1e-9, 1.0 / np.where(c_norms > 1e-9, c_norms, 1.0), 0.0).astype(np.float32)
        w_rel *= inv_cn[None, :]
        return w_rel

    w5 = _one_ctx(_CTX5_OFFSETS, _CTX5_RAW_WS)
    w9 = _one_ctx(_CTX9_OFFSETS, _CTX9_RAW_WS)
    adj_rel: dict[int, Any] = {}
    for d in _ADJ_DS:
        a = np.zeros(m, dtype=np.float32)
        if m > abs(d):
            if d > 0:
                a[: m - d] = np.sum(arr[: m - d] * arr[d:], axis=1)
            else:
                ad = -d
                a[ad:] = np.sum(arr[ad:] * arr[: m - ad], axis=1)
        adj_rel[d] = a

    val = (w5, w9, adj_rel)
    with _SESS_EPISODE_CACHE_LOCK:
        _SESS_EPISODE_CACHE[ckey] = val
        while len(_SESS_EPISODE_CACHE) > _SESS_EPISODE_CACHE_MAXSIZE:
            _SESS_EPISODE_CACHE.popitem(last=False)
    return val


class SnapshotEpisodeAux:
    """Snapshot-local episode structures built lazily strictly over verified visible turns.

    Enables O(N) vectorized `ctx5` / `ctx9` local-episode cosine smoothing in <0.2ms/query
    (via linearity of dot product) and O(1) adjacent-turn coherence lookup `adj_cos`.
    """

    def __init__(
        self,
        turns: Sequence[Mapping[str, Any]],
        turn_sessions: Sequence[str],
        turn_ids: Sequence[int],
        turn_vecs: Any = None,
        *,
        has_dense_vecs: bool = True,
    ) -> None:
        self.n_docs: int = len(turns)
        self.turn_sessions: tuple[str, ...] = tuple(turn_sessions)
        self.turn_ids: tuple[int, ...] = tuple(turn_ids)

        spoken_ns: list[int] = []
        for idx, t in enumerate(turns):
            ns = parse_utc_minute_ns(t.get("spoken_at"))
            spoken_ns.append(int(ns) if ns is not None else idx)
        self.spoken_ns: tuple[int, ...] = tuple(spoken_ns)

        sess_turns: dict[str, list[int]] = defaultdict(list)
        for idx, s in enumerate(self.turn_sessions):
            sess_turns[s].append(idx)
        self.sess_turns: dict[str, tuple[int, ...]] = {}
        pos_in_sess = [0] * self.n_docs
        for s, idxs in sess_turns.items():
            idxs.sort(key=lambda i: (spoken_ns[i], i))
            self.sess_turns[s] = tuple(idxs)
            for p, idx in enumerate(idxs):
                pos_in_sess[idx] = p
        self.pos_in_sess: tuple[int, ...] = tuple(pos_in_sess)

        # Latest visible turns first (for M4 working-memory recency tail)
        self.latest_order: tuple[int, ...] = tuple(
            sorted(range(self.n_docs), key=lambda i: (spoken_ns[i], i), reverse=True)
        )

        # Unit float32 turn vectors & norms (NumPy vectorized path)
        self._sess_aux: SessionAuxData | None = None
        self._sess_aux_lock = Lock()
        self.py_unit_vecs: tuple[tuple[float, ...], ...] | None = None
        self.has_vecs: bool = bool(
            has_dense_vecs
            and _HAS_NUMPY
            and isinstance(turn_vecs, np.ndarray)
            and turn_vecs.ndim == 2
            and turn_vecs.shape[0] == self.n_docs
            and self.n_docs > 0
        )
        if not self.has_vecs and has_dense_vecs and not _HAS_NUMPY and turn_vecs and len(turn_vecs) == self.n_docs:
            self.py_unit_vecs = tuple(tuple(_py_unit_vec(v)) for v in turn_vecs)
        if self.has_vecs:
            tv32 = np.asarray(turn_vecs, dtype=np.float32)
            norms = np.linalg.norm(tv32, axis=1)
            safe_n = np.where(norms > 1e-9, norms, 1.0).astype(np.float32)
            self.turn_norms: Any = safe_n
            unit = tv32 / safe_n[:, None]
            self.unit_vecs: Any = np.where((norms > 1e-9)[:, None], unit, np.float32(0.0))

            # Precompute Gaussian gather tables for ctx5 (r=2, sigma=1.4), ctx9 (r=4, sigma=2.5),
            # and O(1) adjacent-turn coherence cos(v_p, v_{p+d}) via exact per-session cache.
            n = self.n_docs
            ctx5_idx = np.zeros((5, n), dtype=np.int32)
            ctx5_w = np.zeros((5, n), dtype=np.float32)
            ctx9_idx = np.zeros((9, n), dtype=np.int32)
            ctx9_w = np.zeros((9, n), dtype=np.float32)
            adj_cos: dict[int, Any] = {d: np.zeros(n, dtype=np.float32) for d in _ADJ_DS}
            tids = self.turn_ids

            for idxs in self.sess_turns.values():
                m = len(idxs)
                idx_arr = np.asarray(idxs, dtype=np.int32)
                s_tids = tuple(tids[i] for i in idxs)
                w5_s, w9_s, adj_s = _compute_session_ctx_and_adj_cached(s_tids, self.unit_vecs[idx_arr])
                for row_i, d in enumerate(_CTX5_OFFSETS):
                    if d == 0:
                        ctx5_idx[row_i, idx_arr] = idx_arr
                    elif d > 0:
                        if m > d:
                            ctx5_idx[row_i, idx_arr[: m - d]] = idx_arr[d:]
                        ctx5_idx[row_i, idx_arr[max(0, m - d) :]] = idx_arr[max(0, m - d) :]
                    else:
                        ad = -d
                        ctx5_idx[row_i, idx_arr[: min(m, ad)]] = idx_arr[: min(m, ad)]
                        if m > ad:
                            ctx5_idx[row_i, idx_arr[ad:]] = idx_arr[: m - ad]
                    ctx5_w[row_i, idx_arr] = w5_s[row_i]
                for row_i, d in enumerate(_CTX9_OFFSETS):
                    if d == 0:
                        ctx9_idx[row_i, idx_arr] = idx_arr
                    elif d > 0:
                        if m > d:
                            ctx9_idx[row_i, idx_arr[: m - d]] = idx_arr[d:]
                        ctx9_idx[row_i, idx_arr[max(0, m - d) :]] = idx_arr[max(0, m - d) :]
                    else:
                        ad = -d
                        ctx9_idx[row_i, idx_arr[: min(m, ad)]] = idx_arr[: min(m, ad)]
                        if m > ad:
                            ctx9_idx[row_i, idx_arr[ad:]] = idx_arr[: m - ad]
                    ctx9_w[row_i, idx_arr] = w9_s[row_i]
                for d in _ADJ_DS:
                    adj_cos[d][idx_arr] = adj_s[d]

            self.ctx5_idx, self.ctx5_w = ctx5_idx, ctx5_w
            self.ctx9_idx, self.ctx9_w = ctx9_idx, ctx9_w
            self.adj_cos = adj_cos
        else:
            self.turn_norms = np.ones(self.n_docs, dtype=np.float32) if _HAS_NUMPY else [1.0] * self.n_docs
            self.unit_vecs = None
            self.ctx5_idx = self.ctx5_w = None
            self.ctx9_idx = self.ctx9_w = None
            self.adj_cos = {}

    def _build_ctx_gather(self, radius: int, sigma: float) -> tuple[Any, Any]:
        """Build (K, N) gather indices & normalized weights so `(w * d_unit[idx]).sum(0) == ctx_unit @ q_unit`."""
        n = self.n_docs
        offsets = list(range(-radius, radius + 1))
        k = len(offsets)
        raw_ws = [math.exp(-0.5 * (d / sigma) ** 2) for d in offsets]
        idx_mat = np.zeros((k, n), dtype=np.int32)
        w_mat = np.zeros((k, n), dtype=np.float32)

        for idxs in self.sess_turns.values():
            m = len(idxs)
            for p, loc in enumerate(idxs):
                for row_i, (d, rw) in enumerate(zip(offsets, raw_ws)):
                    qp = p + d
                    if 0 <= qp < m:
                        idx_mat[row_i, loc] = idxs[qp]
                        w_mat[row_i, loc] = rw
                    else:
                        idx_mat[row_i, loc] = loc
                        w_mat[row_i, loc] = 0.0

        acc = np.zeros_like(self.unit_vecs)
        for row_i in range(k):
            acc += w_mat[row_i][:, None] * self.unit_vecs[idx_mat[row_i]]
        c_norms = np.linalg.norm(acc, axis=1)
        inv_cn = np.where(c_norms > 1e-9, 1.0 / np.where(c_norms > 1e-9, c_norms, 1.0), 0.0).astype(np.float32)
        w_mat *= inv_cn[None, :]
        return idx_mat, w_mat

    def score_ctx_dense(self, dense_unit_scores: Any) -> tuple[Any, Any]:
        """Exact `ctx5` and `ctx9` cosines in <0.15ms via linear dot-product gather."""
        if not self.has_vecs or self.ctx5_idx is None:
            if _HAS_NUMPY:
                z = np.zeros(self.n_docs, dtype=np.float64)
                return z, z
            z_py = [0.0] * self.n_docs
            return z_py, list(z_py)
        d32 = np.asarray(dense_unit_scores, dtype=np.float32)
        c5 = np.sum(self.ctx5_w * d32[self.ctx5_idx], axis=0, dtype=np.float64)
        c9 = np.sum(self.ctx9_w * d32[self.ctx9_idx], axis=0, dtype=np.float64)
        return c5, c9

    def get_session_aux(self, *, shared_broad: Any = None) -> SessionAuxData:
        """Lazily build session centroids strictly over this snapshot's verified visible turns."""
        sc = self._sess_aux
        if sc is not None:
            return sc
        with self._sess_aux_lock:
            sc = self._sess_aux
            if sc is None:
                sc = SessionAuxData(self, shared_broad=shared_broad)
                self._sess_aux = sc
            return sc


def _norm_z_clip(arr: Any) -> Any:
    """Distribution-normalized [0, 1] score robust to single-outlier compression (mu +/- 3*sd)."""
    if _HAS_NUMPY and isinstance(arr, np.ndarray):
        if arr.size < 2:
            return np.full(arr.shape, 0.5, dtype=np.float64)
        mu = float(arr.mean())
        sd = float(arr.std())
        if sd <= 1e-9:
            return np.full(arr.shape, 0.5, dtype=np.float64)
        return np.clip((arr - (mu - 3.0 * sd)) / (6.0 * sd), 0.0, 1.0)
    vals = [float(x) for x in arr]
    if len(vals) < 2:
        return [0.5] * len(vals)
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))
    if sd <= 1e-9:
        return [0.5] * len(vals)
    lo, span = mu - 3.0 * sd, 6.0 * sd
    return [max(0.0, min(1.0, (x - lo) / span)) for x in vals]


def _norm_pos_z(arr: Any) -> Any:
    """Positive-only [0, 1] z-normalization (zeros stay 0, resists single-outlier BM25 compression)."""
    if _HAS_NUMPY and isinstance(arr, np.ndarray):
        mask = arr > 0.0
        pos = arr[mask]
        if pos.size == 0:
            return np.zeros_like(arr, dtype=np.float64)
        if pos.size == 1:
            return np.where(mask, 0.75, 0.0)
        mu = float(pos.mean())
        sd = float(pos.std())
        if sd <= 1e-9:
            return np.where(mask, 0.75, 0.0)
        return np.where(mask, np.clip((arr - (mu - 2.5 * sd)) / (5.5 * sd), 0.05, 1.0), 0.0)
    vals = [float(x) for x in arr]
    pos_py = [v for v in vals if v > 0.0]
    if not pos_py:
        return [0.0] * len(vals)
    if len(pos_py) == 1:
        return [0.75 if v > 0.0 else 0.0 for v in vals]
    mu = sum(pos_py) / len(pos_py)
    sd = math.sqrt(sum((x - mu) ** 2 for x in pos_py) / len(pos_py))
    if sd <= 1e-9:
        return [0.75 if v > 0.0 else 0.0 for v in vals]
    lo, span = mu - 2.5 * sd, 5.5 * sd
    return [max(0.05, min(1.0, (v - lo) / span)) if v > 0.0 else 0.0 for v in vals]


def score_local_episode_ctx(
    aux: SnapshotEpisodeAux,
    dense_scores: Any,
    q_clean: Any,
    *,
    has_dense_vecs: bool,
) -> tuple[Any, Any, Any, Any, list[int]]:
    """Compute M2a local-episode smoothed dense scores `(d_unit, ctx5, ctx9, ctx_blend, ctx_order)`."""
    n_docs = aux.n_docs
    if not has_dense_vecs or not aux.has_vecs or n_docs == 0:
        if _HAS_NUMPY:
            z = np.zeros(n_docs, dtype=np.float64)
            return z, z, z, z, list(range(n_docs))
        z_py = [0.0] * n_docs
        return z_py, list(z_py), list(z_py), list(z_py), list(range(n_docs))

    dense_arr = np.asarray(dense_scores, dtype=np.float64)
    qn = float(np.linalg.norm(q_clean))
    if qn <= 1e-9 or not math.isfinite(qn):
        z = np.zeros(n_docs, dtype=np.float64)
        return z, z, z, z, list(range(n_docs))

    d_unit = (dense_arr / aux.turn_norms) / qn
    ctx5, ctx9 = aux.score_ctx_dense(d_unit)
    ctx_blend = 0.55 * ctx5 + 0.45 * ctx9
    ctx_order = np.argsort(-ctx_blend, kind="mergesort").tolist()
    return d_unit, ctx5, ctx9, ctx_blend, ctx_order


def compute_frontier_quotas(
    target_pool: int,
    max_pool: int,
    *,
    has_explicit_q_time: bool,
    has_temp_any: bool,
    has_broad_cue: bool,
    recency_k: int,
    use_2hop: bool = True,
    use_temporal: bool = True,
    use_session_broad: bool = True,
    hp: FrontierHyperParams = DEFAULT_FRONTIER_HP,
) -> dict[str, int]:
    """Compute dynamic Frontier precision quotas strictly bounded within `max_pool`."""
    cq = canonical_p0b1_quotas(target_pool)
    q_facet = cq["facet"]
    q_2hop = cq["2hop"] if use_2hop else 0
    q_temp = (cq["temporal"] if has_temp_any else 0) if use_temporal else 0
    q_fwd = cq["temporal_fwd"]
    # Reclaim low-SNR SessionBroad slots unless explicit broad-summary query
    if not use_session_broad or not has_broad_cue:
        q_broad = 0
    else:
        q_broad = min(cq["session_broad"], 8)
    bf_reserve = cq["backfill_reserve"]
    q_rec = max(0, int(recency_k))

    if target_pool >= 240:
        q_ctx = hp.ctx_track_quota_240
        q_ep = hp.episode_quota_240
        bf_reserve = min(bf_reserve, 8)
        if has_explicit_q_time and use_temporal:
            q_temp = hp.explicit_temp_quota_240
            q_2hop = min(q_2hop, 12)
            q_fwd = min(q_fwd, 12)
            bf_reserve = 8
    elif target_pool >= 180:
        q_ctx = hp.ctx_track_quota_180
        q_ep = hp.episode_quota_180
        bf_reserve = min(bf_reserve, 12)
        if has_explicit_q_time and use_temporal:
            q_temp = hp.explicit_temp_quota_180
            q_2hop = min(q_2hop, 12)
            bf_reserve = 8
    elif target_pool >= 120:
        q_ctx = hp.ctx_track_quota_120
        q_ep = hp.episode_quota_120
        bf_reserve = min(bf_reserve, 8)
        if has_explicit_q_time and use_temporal:
            q_temp = hp.explicit_temp_quota_120
            q_2hop = min(q_2hop, 10)
            bf_reserve = 6
    else:
        scale = max(0.0, float(target_pool)) / 120.0
        q_ctx = max(0, int(round(hp.ctx_track_quota_120 * scale)))
        q_ep = max(1, int(round(hp.episode_quota_120 * scale))) if target_pool >= 10 else 0
        bf_reserve = min(bf_reserve, max(0, int(round(8 * scale))))
        if has_explicit_q_time and use_temporal:
            q_temp = max(1, int(round(hp.explicit_temp_quota_120 * scale)))
            q_2hop = min(q_2hop, max(0, int(round(10 * scale))))
            bf_reserve = max(0, int(round(6 * scale)))

    reserved = q_facet + q_2hop + q_temp + q_fwd + q_broad + q_ctx + q_ep + q_rec + bf_reserve
    min_core_frac = 0.36 if has_explicit_q_time else 0.56
    min_core = max(1, int(math.ceil(min_core_frac * max_pool)))
    core_base_cap = (max_pool - reserved) if (max_pool - reserved) >= min_core else min_core
    core_base_cap = min(max_pool, max(0, core_base_cap))

    return {
        "core_base_cap": core_base_cap,
        "facet": q_facet,
        "2hop": q_2hop,
        "temporal": q_temp,
        "temporal_fwd": q_fwd,
        "session_broad": q_broad,
        "ctx_episode": q_ctx,
        "episode_cluster": q_ep,
        "recency_tail": q_rec,
        "backfill_reserve": bf_reserve,
    }


def retrieve_explicit_temporal_fast(
    temporal_track: Any,
    aux: SnapshotEpisodeAux,
    q_anc: Mapping[str, Any],
    base_rel: Any,
    ctx_blend: Any,
    stage1_order: Sequence[int],
    *,
    max_candidates: int,
    exclude_indices: set[int],
) -> tuple[list[int], dict[int, float], set[int]]:
    """M2c: Fast direct temporal kernel + episode-aware temporal ranking for explicit-time queries."""
    n_docs = aux.n_docs
    q_ints = q_anc["intervals"]
    q_mos = q_anc["months"]
    q_yrs = q_anc["years"]
    q_wds = q_anc["weekdays"]

    utt_ord = temporal_track.utt_ord
    m_ints = temporal_track.mentioned_intervals
    utt_mo = temporal_track.utt_month
    m_mos = temporal_track.mentioned_months
    utt_yr = temporal_track.utt_year
    m_yrs = temporal_track.mentioned_years
    utt_wd = temporal_track.utt_weekday
    m_wds = temporal_track.mentioned_weekdays
    idist = temporal_track._interval_dist

    raw_tmap: dict[int, float] = {}
    for idx in range(n_docs):
        best_k = 0.0
        if q_ints:
            u_o = utt_ord[idx]
            for qs, qe, qtau in q_ints:
                if u_o is not None:
                    d_u = idist(qs, qe, u_o, u_o)
                    val_k = 1.0 if d_u == 0 else math.exp(-d_u / float(qtau))
                    if val_k > best_k:
                        best_k = val_k
                for ds, de, dtau in m_ints[idx]:
                    d_m = idist(qs, qe, ds, de)
                    tau = float(max(qtau, dtau))
                    val_k = 1.0 if d_m == 0 else math.exp(-d_m / tau)
                    if val_k > best_k:
                        best_k = val_k
        sym_b = 0.0
        if q_mos and ((utt_mo[idx] in q_mos) or bool(m_mos[idx] & q_mos)):
            sym_b += 0.55
        if q_yrs and ((utt_yr[idx] in q_yrs) or bool(m_yrs[idx] & q_yrs)):
            sym_b += 0.30
        if q_wds and ((utt_wd[idx] in q_wds) or bool(m_wds[idx] & q_wds)):
            sym_b += 0.35
        k_val = best_k if best_k >= min(1.0, sym_b) else min(1.0, sym_b)
        if k_val > 0.01:
            raw_tmap[idx] = k_val

    if not raw_tmap:
        return [], {}, set()

    br_n = _norm_z_clip(base_rel)
    cx_n = _norm_z_clip(ctx_blend)
    init_t_scored = [
        (0.45 * tv + 0.35 * float(br_n[loc]) + 0.20 * float(cx_n[loc]), loc)
        for loc, tv in raw_tmap.items()
    ]
    init_t_scored.sort(key=lambda kv: (-kv[0], kv[1]))
    top_t_anchors = init_t_scored[: min(24, len(init_t_scored))]

    t_anchor_by_sess: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for a_sc, a_loc in top_t_anchors:
        s = aux.turn_sessions[a_loc]
        t_anchor_by_sess[s].append((aux.pos_in_sess[a_loc], a_sc))

    for a_loc in stage1_order[:25]:
        s = aux.turn_sessions[a_loc]
        if s in t_anchor_by_sess or a_loc in raw_tmap:
            t_anchor_by_sess[s].append((aux.pos_in_sess[a_loc], float(br_n[a_loc])))

    final_t_ranked: list[tuple[float, int]] = []
    for loc, tv in raw_tmap.items():
        s = aux.turn_sessions[loc]
        p = aux.pos_in_sess[loc]
        ep_prox = 0.0
        a_list = t_anchor_by_sess.get(s)
        if a_list:
            best_p = 0.0
            sum_p = 0.0
            for ap, asc in a_list:
                dist = abs(p - ap)
                w_d = asc * math.exp(-dist / 4.0)
                if w_d > best_p:
                    best_p = w_d
                sum_p += w_d
            ep_prox = min(1.0, 0.70 * best_p + 0.15 * min(2.0, sum_p - best_p))
        sc = 0.34 * tv + 0.24 * float(br_n[loc]) + 0.20 * float(cx_n[loc]) + 0.22 * ep_prox
        final_t_ranked.append((sc, loc))
    final_t_ranked.sort(key=lambda kv: (-kv[0], kv[1]))

    # [A17] Independent hit set frozen before exclude_indices
    indep_hits = {loc for _, loc in final_t_ranked[: max(max_candidates, 24)]}
    cands = [loc for _, loc in final_t_ranked if loc not in exclude_indices][:max_candidates]
    return cands, raw_tmap, indep_hits


def retrieve_episode_cluster(
    aux: SnapshotEpisodeAux,
    base_rel: Any,
    ctx_blend: Any,
    stage1_order: Sequence[int],
    selected_set: set[int],
    entry_source: Mapping[int, str],
    temp_score_map: Mapping[int, float],
    facet_score_map: Mapping[int, float],
    *,
    target_pool: int,
    has_explicit_q_time: bool,
    max_candidates: int,
    hp: FrontierHyperParams = DEFAULT_FRONTIER_HP,
) -> tuple[list[int], dict[int, float], set[int]]:
    """M3: Strictly bracketed interior gap-fill + coherence-gated local episode cluster."""
    if max_candidates <= 0 or aux.n_docs == 0:
        return [], {}, set()

    br_n = _norm_z_clip(base_rel)
    cx_n = _norm_z_clip(ctx_blend)

    anchor_k = 40 if target_pool >= 240 else (28 if target_pool >= 180 else 20)
    anchors_scored: dict[int, float] = {}
    for r_i, loc in enumerate(stage1_order[:anchor_k]):
        anchors_scored[loc] = float(br_n[loc]) / (1.0 + 0.04 * r_i)
    for loc in selected_set:
        es = entry_source.get(loc, "")
        if es == "temporal":
            tv = float(temp_score_map.get(loc, 0.5))
            sc = 0.55 * tv + 0.45 * float(br_n[loc])
            if sc > anchors_scored.get(loc, 0.0):
                anchors_scored[loc] = sc
        elif es == "facet_rescue":
            sc = 0.70 * float(facet_score_map.get(loc, 0.5)) + 0.30 * float(br_n[loc])
            if sc > anchors_scored.get(loc, 0.0):
                anchors_scored[loc] = sc

    anc_by_sess: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for loc, asc in anchors_scored.items():
        s = aux.turn_sessions[loc]
        anc_by_sess[s].append((aux.pos_in_sess[loc], loc, asc))

    ep_cluster_score_map: dict[int, float] = {}

    # 3A: Strictly Bracketed Interior Gap-Fill (gap 1..bracket_max_gap between two anchors in same session)
    for s, alist in anc_by_sess.items():
        if len(alist) < 2:
            continue
        alist.sort(key=lambda x: x[0])
        st = aux.sess_turns[s]
        for (p1, _l1, sc1), (p2, _l2, sc2) in zip(alist, alist[1:]):
            gap = p2 - p1 - 1
            if 1 <= gap <= hp.bracket_max_gap:
                end_w = 0.5 * (sc1 + sc2)
                gap_decay = 1.0 / (1.0 + 0.25 * (gap - 1))
                for mid_p in range(p1 + 1, p2):
                    cand = st[mid_p]
                    t_bonus = 1.25 if temp_score_map.get(cand, 0.0) >= 0.70 else 1.0
                    sc = (1.35 * end_w * gap_decay + 0.35 * float(cx_n[cand])) * t_bonus
                    if sc > ep_cluster_score_map.get(cand, 0.0):
                        ep_cluster_score_map[cand] = sc

    # 3B: Coherence-Gated Local Episode Window (+-1..episode_radius)
    rad = hp.episode_radius
    for s, alist in anc_by_sess.items():
        st = aux.sess_turns[s]
        m_st = len(st)
        cluster_mult = 1.0 + 0.12 * min(4, len(alist) - 1)
        for p, loc, asc in alist:
            for d in range(-rad, rad + 1):
                if d == 0:
                    continue
                np_i = p + d
                if 0 <= np_i < m_st:
                    cand = st[np_i]
                    coh = float(aux.adj_cos[d][loc]) if (d in aux.adj_cos) else 0.5
                    coh_pos = max(0.0, coh)
                    dist_w = 1.0 if abs(d) == 1 else (0.72 if abs(d) == 2 else 0.50)
                    t_bonus = 1.25 if temp_score_map.get(cand, 0.0) >= 0.70 else 1.0
                    sc = asc * cluster_mult * dist_w * (0.40 + 0.35 * coh_pos + 0.25 * float(cx_n[cand])) * t_bonus
                    if sc > ep_cluster_score_map.get(cand, 0.0):
                        ep_cluster_score_map[cand] = sc

    all_ep_ranked = sorted(((sc, loc) for loc, sc in ep_cluster_score_map.items()), key=lambda kv: (-kv[0], kv[1]))
    indep_hits = {loc for _, loc in all_ep_ranked[: max(max_candidates, 24)]}

    ep_cands: list[int] = []
    ep_s_cnt: dict[str, int] = defaultdict(int)
    per_sess_lim = 8 if has_explicit_q_time else 6
    for _, loc in all_ep_ranked:
        if loc in selected_set:
            continue
        if len(ep_cands) >= max_candidates:
            break
        s = aux.turn_sessions[loc]
        if ep_s_cnt[s] >= per_sess_lim:
            continue
        ep_cands.append(loc)
        ep_s_cnt[s] += 1

    return ep_cands, ep_cluster_score_map, indep_hits


def compute_frontier_fusion(
    pool_list: Sequence[int],
    dense_scores: Any,
    lex_scores: Any,
    ctx5_scores: Any,
    ctx9_scores: Any,
    base_rel: Any,
    *,
    facet_score_map: Mapping[int, float],
    act_map: Mapping[int, float],
    temp_score_map: Mapping[int, float],
    temp_fwd_score_map: Mapping[int, float],
    ep_cluster_score_map: Mapping[int, float],
    recency_score_map: Mapping[int, float],
    has_explicit_q_time: bool,
    facets_count: int,
) -> tuple[list[int], dict[int, float], dict[int, float]]:
    """M5: Two-tier sharp-primary / adaptive-auxiliary RRF + z-score fusion ordering.

    Returns `(ordered_pool_indices, fusion_scores_by_loc, channel_consensus_by_loc)`.
    """
    if not pool_list:
        return [], {}, {}

    use_np = _HAS_NUMPY and isinstance(dense_scores, np.ndarray)
    if use_np:
        p_arr = np.asarray(pool_list, dtype=np.int32)
        d_sub = np.asarray(dense_scores, dtype=np.float64)[p_arr]
        l_sub = np.asarray(lex_scores, dtype=np.float64)[p_arr]
        c5_sub = np.asarray(ctx5_scores, dtype=np.float64)[p_arr]
        c9_sub = np.asarray(ctx9_scores, dtype=np.float64)[p_arr]
        dn_p = _norm_z_clip(d_sub)
        ln_p = _norm_pos_z(l_sub)
        c5n_p = _norm_z_clip(c5_sub)
        c9n_p = _norm_z_clip(c9_sub)

        d_p_ord = np.argsort(-d_sub, kind="mergesort").tolist()
        l_p_ord = np.argsort(-l_sub, kind="mergesort").tolist()
        c_p_ord = np.argsort(-(0.55 * c5_sub + 0.45 * c9_sub), kind="mergesort").tolist()
    else:
        d_sub_l = [float(dense_scores[loc]) for loc in pool_list]
        l_sub_l = [float(lex_scores[loc]) for loc in pool_list]
        c5_sub_l = [float(ctx5_scores[loc]) for loc in pool_list]
        c9_sub_l = [float(ctx9_scores[loc]) for loc in pool_list]
        dn_p = _norm_z_clip(d_sub_l)
        ln_p = _norm_pos_z(l_sub_l)
        c5n_p = _norm_z_clip(c5_sub_l)
        c9n_p = _norm_z_clip(c9_sub_l)

        d_p_ord = sorted(range(len(pool_list)), key=lambda j: (-d_sub_l[j], j))
        l_p_ord = sorted(range(len(pool_list)), key=lambda j: (-l_sub_l[j], j))
        c_p_ord = sorted(range(len(pool_list)), key=lambda j: (-(0.55 * c5_sub_l[j] + 0.45 * c9_sub_l[j]), j))
        l_sub = l_sub_l

    def _rank_map(score_dict: Mapping[int, float]) -> dict[int, int]:
        items = [(float(score_dict[loc]), loc) for loc in pool_list if float(score_dict.get(loc, 0.0)) > 0.0]
        items.sort(key=lambda kv: (-kv[0], kv[1]))
        return {loc: rk for rk, (_, loc) in enumerate(items, 1)}

    rk_facet = _rank_map(facet_score_map)
    rk_2hop = _rank_map(act_map)
    rk_temp = _rank_map(temp_score_map)
    rk_tfwd = _rank_map(temp_fwd_score_map)
    rk_ep = _rank_map(ep_cluster_score_map)
    rk_rec = _rank_map(recency_score_map)

    rk_dense_p = {pool_list[int(j)]: rk for rk, j in enumerate(d_p_ord, 1)}
    rk_lex_p = {pool_list[int(j)]: rk for rk, j in enumerate(l_p_ord, 1) if float(l_sub[int(j)]) > 0.0}
    rk_ctx_p = {pool_list[int(j)]: rk for rk, j in enumerate(c_p_ord, 1)}

    w_temp = 1.05 if (has_explicit_q_time and temp_score_map) else 0.15
    w_facet = 0.60 if facets_count >= 2 else 0.0
    w_ep = 0.70 if has_explicit_q_time else 0.40
    w_ctx = 0.50 if has_explicit_q_time else 0.30

    k_prim = 7.0
    k_aux = 14.0 if has_explicit_q_time else 22.0
    fusion_scores: dict[int, float] = {}
    channel_consensus: dict[int, float] = {}

    for j, loc in enumerate(pool_list):
        sc = 1.45 / (k_prim + rk_dense_p[loc])
        ch_hits = 1 if rk_dense_p[loc] <= 40 else 0

        if loc in rk_lex_p:
            sc += 1.25 / (k_prim + rk_lex_p[loc])
            if rk_lex_p[loc] <= 40:
                ch_hits += 1
        if w_ctx > 0.0 and loc in rk_ctx_p:
            sc += w_ctx / (k_aux + rk_ctx_p[loc])
            if rk_ctx_p[loc] <= 40:
                ch_hits += 1
        if w_facet > 0.0 and loc in rk_facet:
            sc += w_facet / (k_aux + rk_facet[loc])
            if rk_facet[loc] <= 24:
                ch_hits += 1
        if loc in rk_2hop:
            sc += 0.40 / (k_aux + rk_2hop[loc])
            if rk_2hop[loc] <= 24:
                ch_hits += 1
        if loc in rk_temp:
            sc += w_temp / (k_aux + rk_temp[loc])
            if rk_temp[loc] <= 40:
                ch_hits += 1
        if loc in rk_tfwd:
            sc += 0.30 / (k_aux + rk_tfwd[loc])
            if rk_tfwd[loc] <= 16:
                ch_hits += 1
        if w_ep > 0.0 and loc in rk_ep:
            sc += w_ep / (k_aux + rk_ep[loc])
            if rk_ep[loc] <= 24:
                ch_hits += 1
        if loc in rk_rec:
            sc += 0.20 / (k_aux + rk_rec[loc])

        z_blend = 0.045 * (
            0.55 * float(dn_p[j]) + 0.35 * float(ln_p[j]) + 0.06 * float(c5n_p[j]) + 0.04 * float(c9n_p[j])
        )
        consensus_bonus = 0.005 * max(0, ch_hits - 1)
        f_sc = sc + z_blend + consensus_bonus
        fusion_scores[loc] = f_sc if math.isfinite(f_sc) else 0.0
        channel_consensus[loc] = float(ch_hits)

    ordered = sorted(pool_list, key=lambda i: (-fusion_scores[i], -float(base_rel[i]), i))
    return ordered, fusion_scores, channel_consensus


# ---------------------------------------------------------------------------
# Steno 3.5.0-recall-rc2 Native Tracks (R1–R5 / A8_RC2_FULL)
# ---------------------------------------------------------------------------


def _shift_interval_prev_year(qs: int, qe: int) -> tuple[int, int]:
    """Shift a calendar interval back by exactly 1 calendar year (handling leap days cleanly)."""
    ds = date.fromordinal(qs)
    de = date.fromordinal(qe)
    try:
        ps = date(ds.year - 1, ds.month, ds.day)
    except ValueError:
        ps = date(ds.year - 1, ds.month, 28)
    try:
        pe = date(de.year - 1, de.month, de.day)
    except ValueError:
        pe = date(de.year - 1, de.month, 28)
    return ps.toordinal(), pe.toordinal()


def extract_temporal_anchors_rc2(
    text: Any,
    anchor_date: date | None,
    *,
    respect_negation: bool = True,
) -> dict[str, Any]:
    """Parse temporal anchors + per-interval month metadata `(qs, qe, qtau, mo)` for RC2 R1."""
    anc = extract_temporal_anchors(text, anchor_date, respect_negation=respect_negation)
    meta: list[tuple[int, int, int, int | None]] = []
    for qs, qe, qtau in anc["intervals"]:
        ds = date.fromordinal(qs)
        de = date.fromordinal(qe)
        mo = ds.month if ds.month == de.month else None
        meta.append((qs, qe, qtau, mo))
    anc["interval_meta"] = meta
    return anc


def compute_rc2_quotas(
    target_pool: int,
    max_pool: int,
    *,
    has_explicit_q_time: bool,
    has_temp_any: bool,
    has_broad_cue: bool,
    recency_k: int,
    use_2hop: bool = True,
    use_temporal: bool = True,
    use_session_broad: bool = True,
    mv_seg_quota: int = 0,
    hp_frontier: FrontierHyperParams = DEFAULT_FRONTIER_HP,
    hp_rc2: RC2HyperParams = DEFAULT_RC2_HP,
) -> dict[str, int]:
    """R2: `@240`-only dead-weight quota reallocation (leaves `@120/@180` 100% untouched)."""
    fq = compute_frontier_quotas(
        target_pool,
        max_pool,
        has_explicit_q_time=has_explicit_q_time,
        has_temp_any=has_temp_any,
        has_broad_cue=has_broad_cue,
        recency_k=recency_k,
        use_2hop=use_2hop,
        use_temporal=use_temporal,
        use_session_broad=use_session_broad,
        hp=hp_frontier,
    )
    if target_pool < 240:
        fq["sess_spine"] = 0
        if mv_seg_quota > 0 and max_pool > 0:
            q_mv = min(int(mv_seg_quota), max(0, fq["core_base_cap"] - max(1, int(math.ceil(0.35 * max_pool)))))
            fq["mv_seg"] = q_mv
            fq["core_base_cap"] = max(1, fq["core_base_cap"] - q_mv)
        else:
            fq["mv_seg"] = 0
        return fq

    q_rec = fq["recency_tail"]
    q_broad = fq["session_broad"]
    bf_reserve = 6
    if has_explicit_q_time and use_temporal:
        q_2hop = 4 if use_2hop else 0
        q_fwd = 4
        q_facet = 10
        q_ctx = 10
        q_temp = hp_rc2.temp_quota_240
        q_ep = hp_rc2.ep_quota_240_exp
        q_spine = hp_rc2.spine_quota_240_exp
        if q_spine > 0:
            q_temp = max(88, q_temp - q_spine // 2)
            q_ep = max(36, q_ep - (q_spine - q_spine // 2))
        q_mv = max(0, int(mv_seg_quota))
        reserved = q_facet + q_2hop + q_temp + q_fwd + q_broad + q_ctx + q_ep + q_spine + q_mv + q_rec + bf_reserve
        min_core = max(1, int(math.ceil(0.24 * max_pool)))
        core_base_cap = max(min_core, max_pool - reserved)
    else:
        q_2hop = 6 if use_2hop else 0
        q_fwd = 6
        q_facet = 12
        q_ctx = hp_rc2.ctx_quota_240_nonexp
        q_temp = fq["temporal"]
        q_ep = hp_rc2.ep_quota_240_nonexp
        q_spine = hp_rc2.spine_quota_240_nonexp
        if q_spine > 0:
            q_ep = max(38, q_ep - q_spine // 2)
        q_mv = max(0, int(mv_seg_quota))
        reserved = q_facet + q_2hop + q_temp + q_fwd + q_broad + q_ctx + q_ep + q_spine + q_mv + q_rec + bf_reserve
        min_core = max(1, int(math.ceil(0.46 * max_pool)))
        core_base_cap = max(min_core, max_pool - reserved)

    core_base_cap = min(max_pool, max(0, core_base_cap))
    return {
        "core_base_cap": core_base_cap,
        "facet": q_facet,
        "2hop": q_2hop,
        "temporal": q_temp,
        "temporal_fwd": q_fwd,
        "session_broad": q_broad,
        "ctx_episode": q_ctx,
        "episode_cluster": q_ep,
        "sess_spine": q_spine,
        "mv_seg": q_mv,
        "recency_tail": q_rec,
        "backfill_reserve": bf_reserve,
    }


def retrieve_explicit_temporal_rc2(
    temporal_track: Any,
    aux: SnapshotEpisodeAux,
    q_anc: Mapping[str, Any],
    now_ord: int | None,
    base_rel: Any,
    ctx_blend: Any,
    stage1_order: Sequence[int],
    *,
    max_candidates: int,
    exclude_indices: set[int],
    hp: RC2HyperParams = DEFAULT_RC2_HP,
) -> tuple[list[int], dict[int, float], set[int]]:
    """R1: T1 (future-interval past-year projection) + T2 (`now_date` de-pollution) + T3 (monotonic kernel)."""
    n_docs = aux.n_docs
    q_ints = list(q_anc["intervals"])
    q_mos = set(q_anc["months"])
    q_yrs = set(q_anc["years"])
    q_wds = set(q_anc["weekdays"])
    meta = q_anc.get("interval_meta") or [
        (
            qs,
            qe,
            qtau,
            date.fromordinal(qs).month if date.fromordinal(qs).month == date.fromordinal(qe).month else None,
        )
        for qs, qe, qtau in q_ints
    ]

    utt_ord = temporal_track.utt_ord
    m_ints = temporal_track.mentioned_intervals
    utt_mo = temporal_track.utt_month
    m_mos = temporal_track.mentioned_months
    utt_yr = temporal_track.utt_year
    m_yrs = temporal_track.mentioned_years
    utt_wd = temporal_track.utt_weekday
    m_wds = temporal_track.mentioned_weekdays
    idist = temporal_track._interval_dist

    # T2: Detect reference-clock `now_date` point interval `(now_ord, now_ord)`
    has_other_int = False
    if now_ord is not None and len(meta) >= 2:
        has_other_int = any(not (qs == now_ord and qe == now_ord) for qs, qe, _, _ in meta)

    # T1: Keep future interval (`qs > now_ord + 30`) as `ment_only` and project past-year interval for `utt_ord`
    weighted_ints: list[tuple[int, int, int, float, str]] = []
    target_mos: set[int] = set()

    for qs, qe, qtau, mo_opt in meta:
        is_now_frame = bool(has_other_int and now_ord is not None and qs == now_ord and qe == now_ord)
        w = hp.now_frame_weight if is_now_frame else 1.0
        if now_ord is not None and qs > now_ord + 30 and not is_now_frame:
            weighted_ints.append((qs, qe, qtau, w, "ment_only"))
            p_qs, p_qe = _shift_interval_prev_year(qs, qe)
            if p_qs <= now_ord:
                weighted_ints.append((p_qs, p_qe, qtau, hp.future_proj_weight, "both"))
                if mo_opt is not None:
                    target_mos.add(mo_opt)
        else:
            weighted_ints.append((qs, qe, qtau, w, "both"))
            if not is_now_frame and mo_opt is not None:
                target_mos.add(mo_opt)

    has_ints = bool(weighted_ints)
    raw_tmap: dict[int, float] = {}
    sm_floor = hp.same_month_floor

    for idx in range(n_docs):
        best_k = 0.0
        if has_ints:
            u_o = utt_ord[idx]
            for qs, qe, qtau, w_i, mode in weighted_ints:
                if u_o is not None and mode != "ment_only":
                    d_u = idist(qs, qe, u_o, u_o)
                    val_k = w_i * (1.0 if d_u == 0 else math.exp(-d_u / float(qtau)))
                    if val_k > best_k:
                        best_k = val_k
                if mode != "utt_only":
                    for ds, de, dtau in m_ints[idx]:
                        d_m = idist(qs, qe, ds, de)
                        tau = float(max(qtau, dtau))
                        val_k = w_i * (1.0 if d_m == 0 else math.exp(-d_m / tau))
                        if val_k > best_k:
                            best_k = val_k

        if has_ints:
            # T3: Monotonic exact-interval kernel (removes bare-year 0.30 pollution; caps same_month at sm_floor)
            sym_b = 0.0
            if target_mos and ((utt_mo[idx] in target_mos) or bool(m_mos[idx] & target_mos)):
                sym_b = sm_floor
            if q_wds and ((utt_wd[idx] in q_wds) or bool(m_wds[idx] & q_wds)):
                sym_b = max(sym_b, 0.35)
            k_val = best_k if best_k >= sym_b else sym_b
        else:
            eff_mos = target_mos if has_other_int else q_mos
            sym_b = 0.0
            if eff_mos and ((utt_mo[idx] in eff_mos) or bool(m_mos[idx] & eff_mos)):
                sym_b += 0.55
            if q_yrs and ((utt_yr[idx] in q_yrs) or bool(m_yrs[idx] & q_yrs)):
                sym_b += 0.30
            if q_wds and ((utt_wd[idx] in q_wds) or bool(m_wds[idx] & q_wds)):
                sym_b += 0.35
            k_val = best_k if best_k >= min(1.0, sym_b) else min(1.0, sym_b)

        if k_val > 0.02:
            raw_tmap[idx] = k_val

    if not raw_tmap:
        return [], {}, set()

    br_n = _norm_z_clip(base_rel)
    cx_n = _norm_z_clip(ctx_blend)
    init_t_scored = [
        (0.45 * tv + 0.35 * float(br_n[loc]) + 0.20 * float(cx_n[loc]), loc)
        for loc, tv in raw_tmap.items()
    ]
    init_t_scored.sort(key=lambda kv: (-kv[0], kv[1]))
    top_t_anchors = init_t_scored[: min(24, len(init_t_scored))]

    t_anchor_by_sess: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for a_sc, a_loc in top_t_anchors:
        t_anchor_by_sess[aux.turn_sessions[a_loc]].append((aux.pos_in_sess[a_loc], a_sc))
    for a_loc in stage1_order[:25]:
        s = aux.turn_sessions[a_loc]
        if s in t_anchor_by_sess or a_loc in raw_tmap:
            t_anchor_by_sess[s].append((aux.pos_in_sess[a_loc], float(br_n[a_loc])))

    final_t_ranked: list[tuple[float, int]] = []
    for loc, tv in raw_tmap.items():
        s = aux.turn_sessions[loc]
        p = aux.pos_in_sess[loc]
        ep_prox = 0.0
        a_list = t_anchor_by_sess.get(s)
        if a_list:
            best_p = 0.0
            sum_p = 0.0
            for ap, asc in a_list:
                dist = abs(p - ap)
                w_d = asc * math.exp(-dist / 4.0)
                if w_d > best_p:
                    best_p = w_d
                sum_p += w_d
            ep_prox = min(1.0, 0.70 * best_p + 0.15 * min(2.0, sum_p - best_p))
        sc = 0.34 * tv + 0.24 * float(br_n[loc]) + 0.20 * float(cx_n[loc]) + 0.22 * ep_prox
        final_t_ranked.append((sc, loc))
    final_t_ranked.sort(key=lambda kv: (-kv[0], kv[1]))

    indep_hits = {loc for _, loc in final_t_ranked[: max(max_candidates, 24)]}
    cands = [loc for _, loc in final_t_ranked if loc not in exclude_indices][:max_candidates]
    return cands, raw_tmap, indep_hits


def score_sessions_hierarchical(
    sc: SessionAuxData,
    q_clean: Any,
    lex_scores: Any,
    base_rel: Any,
    selected_set: set[int],
    temp_score_map: Mapping[int, float],
    *,
    has_explicit_q_time: bool,
) -> tuple[Any, Any, list[int]]:
    """R4: Zero-cost hierarchical session centroid scoring strictly over visible turns."""
    n_docs = len(sc.doc_sid)
    n_sess = sc.n_sessions
    if n_sess == 0 or sc.centroids is None:
        if _HAS_NUMPY:
            return np.zeros(n_docs, dtype=np.float64), np.zeros(n_sess, dtype=np.float64), []
        return [0.0] * n_docs, [0.0] * n_sess, []

    if _HAS_NUMPY and isinstance(sc.centroids, np.ndarray):
        q32 = np.asarray(q_clean, dtype=np.float32)
        qn = float(np.linalg.norm(q32))
        q32 = q32 / max(1e-9, qn)
        s_cent = (sc.centroids @ q32).astype(np.float64)
        doc_sess_cent = s_cent[sc.doc_sid]

        br_arr = np.asarray(base_rel, dtype=np.float64)
        lex_arr = np.asarray(lex_scores, dtype=np.float64)

        s_top3_br = np.zeros(n_sess, dtype=np.float64)
        s_bm25_sum = np.zeros(n_sess, dtype=np.float64)
        s_anc_cnt = np.zeros(n_sess, dtype=np.float64)
        s_temp_max = np.zeros(n_sess, dtype=np.float64)

        for loc in selected_set:
            s_anc_cnt[sc.doc_sid[loc]] += 1.0
        if has_explicit_q_time and temp_score_map:
            for loc, tv in temp_score_map.items():
                sid = sc.doc_sid[loc]
                if tv > s_temp_max[sid]:
                    s_temp_max[sid] = tv

        for sid, arr in enumerate(sc.sess_idx_arrays):
            br_s = br_arr[arr]
            k3 = min(3, br_s.size)
            if br_s.size <= 3:
                s_top3_br[sid] = float(br_s.mean())
            else:
                s_top3_br[sid] = float(np.partition(br_s, -k3)[-k3:].mean())
            s_bm25_sum[sid] = float(lex_arr[arr].sum())

        cent_n = _norm_z_clip(s_cent)
        top3_n = _norm_z_clip(s_top3_br)
        bm_n = _norm_pos_z(s_bm25_sum)
        anc_n = np.clip(s_anc_cnt / np.maximum(4.0, np.sqrt(sc.sess_lens) * 1.5), 0.0, 1.0)

        if has_explicit_q_time and temp_score_map:
            sess_scores = 0.26 * top3_n + 0.16 * cent_n + 0.14 * bm_n + 0.22 * anc_n + 0.22 * s_temp_max
        else:
            sess_scores = 0.32 * top3_n + 0.22 * cent_n + 0.18 * bm_n + 0.28 * anc_n

        top_sids = np.argsort(-sess_scores, kind="mergesort").tolist()
        return doc_sess_cent, sess_scores, top_sids

    # Pure-Python fallback
    q_unit = _py_unit_vec([float(x) for x in q_clean])
    s_cent_py = [_py_dot(c, q_unit) for c in sc.centroids]
    doc_sess_cent_py = [s_cent_py[sc.doc_sid[i]] for i in range(n_docs)]
    s_top3_py = [0.0] * n_sess
    s_bm25_py = [0.0] * n_sess
    s_anc_py = [0.0] * n_sess
    s_tmax_py = [0.0] * n_sess
    for loc in selected_set:
        s_anc_py[sc.doc_sid[loc]] += 1.0
    if has_explicit_q_time and temp_score_map:
        for loc, tv in temp_score_map.items():
            sid = sc.doc_sid[loc]
            if tv > s_tmax_py[sid]:
                s_tmax_py[sid] = tv
    for sid, arr in enumerate(sc.sess_idx_arrays):
        brs = sorted((float(base_rel[i]) for i in arr), reverse=True)
        k3 = min(3, len(brs))
        s_top3_py[sid] = sum(brs[:k3]) / max(1, k3)
        s_bm25_py[sid] = sum(float(lex_scores[i]) for i in arr)
    cent_n_py = _norm_z_clip(s_cent_py)
    top3_n_py = _norm_z_clip(s_top3_py)
    bm_n_py = _norm_pos_z(s_bm25_py)
    anc_n_py = [min(1.0, max(0.0, s_anc_py[s] / max(4.0, math.sqrt(sc.sess_lens[s]) * 1.5))) for s in range(n_sess)]
    if has_explicit_q_time and temp_score_map:
        sess_scores_py = [
            0.26 * top3_n_py[s] + 0.16 * cent_n_py[s] + 0.14 * bm_n_py[s] + 0.22 * anc_n_py[s] + 0.22 * s_tmax_py[s]
            for s in range(n_sess)
        ]
    else:
        sess_scores_py = [
            0.32 * top3_n_py[s] + 0.22 * cent_n_py[s] + 0.18 * bm_n_py[s] + 0.28 * anc_n_py[s]
            for s in range(n_sess)
        ]
    top_sids_py = sorted(range(n_sess), key=lambda s: (-sess_scores_py[s], s))
    return doc_sess_cent_py, sess_scores_py, top_sids_py


def retrieve_episode_cluster_rc2(
    aux: SnapshotEpisodeAux,
    base_rel: Any,
    ctx_blend: Any,
    stage1_order: Sequence[int],
    selected_set: set[int],
    entry_source: Mapping[int, str],
    temp_score_map: Mapping[int, float],
    facet_score_map: Mapping[int, float],
    *,
    target_pool: int,
    has_explicit_q_time: bool,
    max_candidates: int,
    hp: RC2HyperParams = DEFAULT_RC2_HP,
) -> tuple[list[int], dict[int, float], set[int]]:
    """R3: Dynamic hot-session cap + `gap <= 10` on `>= 5`-hit sessions inside M3 `episode_cluster`."""
    if max_candidates <= 0 or aux.n_docs == 0:
        return [], {}, set()

    br_n = _norm_z_clip(base_rel)
    cx_n = _norm_z_clip(ctx_blend)

    anchor_k = 40 if target_pool >= 240 else (28 if target_pool >= 180 else 20)
    anchors_scored: dict[int, float] = {}
    for r_i, loc in enumerate(stage1_order[:anchor_k]):
        anchors_scored[loc] = float(br_n[loc]) / (1.0 + 0.04 * r_i)
    for loc in selected_set:
        es = entry_source.get(loc, "")
        if es == "temporal":
            tv = float(temp_score_map.get(loc, 0.5))
            sc = 0.55 * tv + 0.45 * float(br_n[loc])
            if sc > anchors_scored.get(loc, 0.0):
                anchors_scored[loc] = sc
        elif es == "facet_rescue":
            sc = 0.70 * float(facet_score_map.get(loc, 0.5)) + 0.30 * float(br_n[loc])
            if sc > anchors_scored.get(loc, 0.0):
                anchors_scored[loc] = sc

    anc_by_sess: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for loc, asc in anchors_scored.items():
        anc_by_sess[aux.turn_sessions[loc]].append((aux.pos_in_sess[loc], loc, asc))

    pool_cnt_by_sess = Counter(aux.turn_sessions[loc] for loc in selected_set)
    ep_cluster_score_map: dict[int, float] = {}

    # 3A: Bracketed gap-fill (`gap <= 10` on hot `>= 5`-hit sessions at `@240`, else `gap <= 5`)
    for s, alist in anc_by_sess.items():
        if len(alist) < 2:
            continue
        alist.sort(key=lambda x: x[0])
        st = aux.sess_turns[s]
        max_g = hp.r3_extra_bracket_gap if (pool_cnt_by_sess[s] >= 5 and target_pool >= 240) else 5
        for (p1, _l1, sc1), (p2, _l2, sc2) in zip(alist, alist[1:]):
            gap = p2 - p1 - 1
            if 1 <= gap <= max_g:
                end_w = 0.5 * (sc1 + sc2)
                gap_decay = 1.0 / (1.0 + 0.25 * (gap - 1))
                for mid_p in range(p1 + 1, p2):
                    cand = st[mid_p]
                    t_bonus = 1.25 if temp_score_map.get(cand, 0.0) >= 0.70 else 1.0
                    sc = (1.35 * end_w * gap_decay + 0.35 * float(cx_n[cand])) * t_bonus
                    if sc > ep_cluster_score_map.get(cand, 0.0):
                        ep_cluster_score_map[cand] = sc

    # 3B: Coherence-gated +-1..2 neighbors
    for s, alist in anc_by_sess.items():
        st = aux.sess_turns[s]
        m_st = len(st)
        cluster_mult = 1.0 + 0.12 * min(4, len(alist) - 1)
        for p, loc, asc in alist:
            for d in (-2, -1, 1, 2):
                np_i = p + d
                if 0 <= np_i < m_st:
                    cand = st[np_i]
                    coh = float(aux.adj_cos[d][loc]) if (d in aux.adj_cos) else 0.5
                    coh_pos = max(0.0, coh)
                    dist_w = 1.0 if abs(d) == 1 else 0.72
                    t_bonus = 1.25 if temp_score_map.get(cand, 0.0) >= 0.70 else 1.0
                    sc = asc * cluster_mult * dist_w * (0.40 + 0.35 * coh_pos + 0.25 * float(cx_n[cand])) * t_bonus
                    if sc > ep_cluster_score_map.get(cand, 0.0):
                        ep_cluster_score_map[cand] = sc

    all_ep_ranked = sorted(((sc, loc) for loc, sc in ep_cluster_score_map.items()), key=lambda kv: (-kv[0], kv[1]))
    indep_hits = {loc for _, loc in all_ep_ranked[: max(max_candidates, 24)]}

    ep_cands: list[int] = []
    ep_s_cnt: dict[str, int] = defaultdict(int)
    base_lim = 8 if has_explicit_q_time else 6
    for _, loc in all_ep_ranked:
        if loc in selected_set:
            continue
        if len(ep_cands) >= max_candidates:
            break
        s = aux.turn_sessions[loc]
        dyn_lim = base_lim + (min(10, max(0, pool_cnt_by_sess[s] - 5) * 2) if target_pool >= 240 else 0)
        if ep_s_cnt[s] >= dyn_lim:
            continue
        ep_cands.append(loc)
        ep_s_cnt[s] += 1

    return ep_cands, ep_cluster_score_map, indep_hits


def retrieve_session_spine(
    aux: SnapshotEpisodeAux,
    sc: SessionAuxData,
    sess_scores: Any,
    top_sids: Sequence[int],
    base_rel: Any,
    ctx_blend: Any,
    selected_set: set[int],
    temp_score_map: Mapping[int, float],
    *,
    max_candidates: int,
    top_k_sess: int = 4,
) -> tuple[list[int], dict[int, float], set[int]]:
    """R4: Dominant-Session Spine Completion — pulls bracketed & high-signal turns inside top sessions."""
    if max_candidates <= 0 or not top_sids:
        return [], {}, set()

    br_n = _norm_z_clip(base_rel)
    cx_n = _norm_z_clip(ctx_blend)
    spine_score_map: dict[int, float] = {}

    chosen_sids = list(top_sids[:top_k_sess])
    per_sess_cands: list[tuple[int, list[tuple[float, int]]]] = []

    for rank_i, sid in enumerate(chosen_sids):
        s_name = sc.sess_names[sid]
        s_sc = float(sess_scores[sid])
        if s_sc <= 0.35:
            continue
        st = aux.sess_turns[s_name]
        anchor_ps = sorted(aux.pos_in_sess[loc] for loc in st if loc in selected_set)
        if len(anchor_ps) < 2 and rank_i >= 2:
            continue
        ranked_in_s: list[tuple[float, int]] = []
        rank_mult = 1.0 / (1.0 + 0.14 * rank_i)
        for p, loc in enumerate(st):
            if loc in selected_set:
                continue
            in_span = bool(anchor_ps and anchor_ps[0] < p < anchor_ps[-1])
            min_d = min((abs(p - ap) for ap in anchor_ps), default=99)
            prox = math.exp(-min_d / 6.0) if min_d < 99 else 0.0
            span_b = 0.30 if in_span else 0.0
            t_b = 0.22 * float(temp_score_map.get(loc, 0.0))
            val = rank_mult * s_sc * (0.36 * float(br_n[loc]) + 0.28 * float(cx_n[loc]) + 0.36 * prox + span_b + t_b)
            spine_score_map[loc] = val
            ranked_in_s.append((val, loc))
        ranked_in_s.sort(key=lambda kv: (-kv[0], kv[1]))
        if ranked_in_s:
            step = 3 if (rank_i == 0 and len(anchor_ps) >= 10) else (2 if rank_i == 0 else 1)
            per_sess_cands.append((step, ranked_in_s))

    if not per_sess_cands:
        return [], spine_score_map, set()

    out: list[int] = []
    seen: set[int] = set()
    cursors = [0] * len(per_sess_cands)
    while len(out) < max_candidates:
        progressed = False
        for si, (step, lst) in enumerate(per_sess_cands):
            taken = 0
            while taken < step and cursors[si] < len(lst) and len(out) < max_candidates:
                _, loc = lst[cursors[si]]
                cursors[si] += 1
                if loc not in seen and loc not in selected_set:
                    seen.add(loc)
                    out.append(loc)
                    taken += 1
                    progressed = True
        if not progressed:
            break
    ranked_all = sorted(((v, k) for k, v in spine_score_map.items()), key=lambda kv: (-kv[0], kv[1]))
    indep_hits = set(out[:max_candidates]) | {loc for _, loc in ranked_all[: max(max_candidates, 24)]}
    return out[:max_candidates], spine_score_map, indep_hits


def compute_rc2_fusion(
    pool_list: Sequence[int],
    dense_scores: Any,
    lex_scores: Any,
    ctx5_scores: Any,
    ctx9_scores: Any,
    base_rel: Any,
    *,
    facet_score_map: Mapping[int, float],
    act_map: Mapping[int, float],
    temp_score_map: Mapping[int, float],
    temp_fwd_score_map: Mapping[int, float],
    ep_cluster_score_map: Mapping[int, float],
    spine_score_map: Mapping[int, float],
    doc_sess_cent: Any,
    recency_score_map: Mapping[int, float],
    has_explicit_q_time: bool,
    facets_count: int,
    mv_seg_score_map: Mapping[int, float] | None = None,
) -> tuple[list[int], dict[int, float], dict[int, float]]:
    """R5: Refined M5+ fusion with `sess_centroid_cos`, `sess_spine_score`, & calibrated `temp_kernel`."""
    if not pool_list:
        return [], {}, {}

    use_np = _HAS_NUMPY and isinstance(dense_scores, np.ndarray)
    if use_np:
        p_arr = np.asarray(pool_list, dtype=np.int32)
        d_sub = np.asarray(dense_scores, dtype=np.float64)[p_arr]
        l_sub = np.asarray(lex_scores, dtype=np.float64)[p_arr]
        c5_sub = np.asarray(ctx5_scores, dtype=np.float64)[p_arr]
        c9_sub = np.asarray(ctx9_scores, dtype=np.float64)[p_arr]
        sc_sub = (
            np.asarray(doc_sess_cent, dtype=np.float64)[p_arr]
            if doc_sess_cent is not None
            else np.zeros(len(pool_list), dtype=np.float64)
        )
        dn_p = _norm_z_clip(d_sub)
        ln_p = _norm_pos_z(l_sub)
        c5n_p = _norm_z_clip(c5_sub)
        c9n_p = _norm_z_clip(c9_sub)
        scn_p = _norm_z_clip(sc_sub)

        d_p_ord = np.argsort(-d_sub, kind="mergesort").tolist()
        l_p_ord = np.argsort(-l_sub, kind="mergesort").tolist()
        c_p_ord = np.argsort(-(0.55 * c5_sub + 0.45 * c9_sub), kind="mergesort").tolist()
    else:
        d_sub_l = [float(dense_scores[loc]) for loc in pool_list]
        l_sub_l = [float(lex_scores[loc]) for loc in pool_list]
        c5_sub_l = [float(ctx5_scores[loc]) for loc in pool_list]
        c9_sub_l = [float(ctx9_scores[loc]) for loc in pool_list]
        sc_sub_l = [float(doc_sess_cent[loc]) for loc in pool_list] if doc_sess_cent is not None else [0.0] * len(pool_list)
        dn_p = _norm_z_clip(d_sub_l)
        ln_p = _norm_pos_z(l_sub_l)
        c5n_p = _norm_z_clip(c5_sub_l)
        c9n_p = _norm_z_clip(c9_sub_l)
        scn_p = _norm_z_clip(sc_sub_l)

        d_p_ord = sorted(range(len(pool_list)), key=lambda j: (-d_sub_l[j], j))
        l_p_ord = sorted(range(len(pool_list)), key=lambda j: (-l_sub_l[j], j))
        c_p_ord = sorted(range(len(pool_list)), key=lambda j: (-(0.55 * c5_sub_l[j] + 0.45 * c9_sub_l[j]), j))
        l_sub = l_sub_l

    def _rank_map(score_dict: Mapping[int, float]) -> dict[int, int]:
        items = [(float(score_dict[loc]), loc) for loc in pool_list if float(score_dict.get(loc, 0.0)) > 0.0]
        items.sort(key=lambda kv: (-kv[0], kv[1]))
        return {loc: rk for rk, (_, loc) in enumerate(items, 1)}

    rk_facet = _rank_map(facet_score_map)
    rk_2hop = _rank_map(act_map)
    temp_items = [
        (float(temp_score_map[loc]) + 0.15 * float(dn_p[j]), loc)
        for j, loc in enumerate(pool_list)
        if float(temp_score_map.get(loc, 0.0)) > 0.0
    ]
    temp_items.sort(key=lambda kv: (-kv[0], kv[1]))
    rk_temp = {loc: rk for rk, (_, loc) in enumerate(temp_items, 1)}

    rk_tfwd = _rank_map(temp_fwd_score_map)
    rk_ep = _rank_map(ep_cluster_score_map)
    rk_spine = _rank_map(spine_score_map)
    rk_rec = _rank_map(recency_score_map)
    rk_mvseg = _rank_map(mv_seg_score_map) if mv_seg_score_map else {}

    rk_dense_p = {pool_list[int(j)]: rk for rk, j in enumerate(d_p_ord, 1)}
    rk_lex_p = {pool_list[int(j)]: rk for rk, j in enumerate(l_p_ord, 1) if float(l_sub[int(j)]) > 0.0}
    rk_ctx_p = {pool_list[int(j)]: rk for rk, j in enumerate(c_p_ord, 1)}

    w_temp = 1.25 if (has_explicit_q_time and temp_score_map) else 0.15
    w_facet = 0.60 if facets_count >= 2 else 0.0
    w_ep = 0.72 if has_explicit_q_time else 0.42
    w_spine = 0.42 if spine_score_map else 0.0
    w_ctx = 0.55 if has_explicit_q_time else 0.32
    w_mvseg = 0.35 if rk_mvseg else 0.0

    k_prim = 7.0
    k_aux = 12.0 if has_explicit_q_time else 20.0
    fusion_scores: dict[int, float] = {}
    channel_consensus: dict[int, float] = {}

    for j, loc in enumerate(pool_list):
        sc = 1.45 / (k_prim + rk_dense_p[loc])
        ch_hits = 1 if rk_dense_p[loc] <= 40 else 0

        if loc in rk_lex_p:
            sc += 1.25 / (k_prim + rk_lex_p[loc])
            if rk_lex_p[loc] <= 40:
                ch_hits += 1
        if w_ctx > 0.0 and loc in rk_ctx_p:
            sc += w_ctx / (k_aux + rk_ctx_p[loc])
            if rk_ctx_p[loc] <= 40:
                ch_hits += 1
        if w_facet > 0.0 and loc in rk_facet:
            sc += w_facet / (k_aux + rk_facet[loc])
            if rk_facet[loc] <= 24:
                ch_hits += 1
        if loc in rk_2hop:
            sc += 0.38 / (k_aux + rk_2hop[loc])
            if rk_2hop[loc] <= 24:
                ch_hits += 1
        if loc in rk_temp:
            sc += w_temp / (k_aux + rk_temp[loc])
            if rk_temp[loc] <= 48:
                ch_hits += 1
        if loc in rk_tfwd:
            sc += 0.28 / (k_aux + rk_tfwd[loc])
            if rk_tfwd[loc] <= 16:
                ch_hits += 1
        if w_ep > 0.0 and loc in rk_ep:
            sc += w_ep / (k_aux + rk_ep[loc])
            if rk_ep[loc] <= 32:
                ch_hits += 1
        if w_spine > 0.0 and loc in rk_spine:
            sc += w_spine / (k_aux + rk_spine[loc])
            if rk_spine[loc] <= 24:
                ch_hits += 1
        if w_mvseg > 0.0 and loc in rk_mvseg:
            sc += w_mvseg / (k_aux + rk_mvseg[loc])
            if rk_mvseg[loc] <= 24:
                ch_hits += 1
        if loc in rk_rec:
            sc += 0.20 / (k_aux + rk_rec[loc])

        t_val = float(temp_score_map.get(loc, 0.0))
        t_cont = (0.032 * t_val) if (has_explicit_q_time and t_val >= 0.45) else 0.0
        z_blend = 0.045 * (
            0.50 * float(dn_p[j])
            + 0.32 * float(ln_p[j])
            + 0.07 * float(c5n_p[j])
            + 0.05 * float(c9n_p[j])
            + 0.06 * float(scn_p[j])
        )
        consensus_bonus = 0.005 * max(0, ch_hits - 1)
        f_sc = sc + z_blend + consensus_bonus + t_cont
        fusion_scores[loc] = f_sc if math.isfinite(f_sc) else 0.0
        channel_consensus[loc] = float(ch_hits)

    ordered = sorted(pool_list, key=lambda i: (-fusion_scores[i], -float(base_rel[i]), i))
    return ordered, fusion_scores, channel_consensus
