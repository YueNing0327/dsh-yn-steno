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

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from ._p0b1_tracks import canonical_p0b1_quotas
from ._recall_utils import _HAS_NUMPY, np, parse_exact_utc_ns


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
            ns = parse_exact_utc_ns(t.get("spoken_at"))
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
        self.has_vecs: bool = bool(
            has_dense_vecs
            and _HAS_NUMPY
            and isinstance(turn_vecs, np.ndarray)
            and turn_vecs.ndim == 2
            and turn_vecs.shape[0] == self.n_docs
            and self.n_docs > 0
        )
        if self.has_vecs:
            tv32 = np.asarray(turn_vecs, dtype=np.float32)
            norms = np.linalg.norm(tv32, axis=1)
            safe_n = np.where(norms > 1e-9, norms, 1.0).astype(np.float32)
            self.turn_norms: Any = safe_n
            unit = tv32 / safe_n[:, None]
            self.unit_vecs: Any = np.where((norms > 1e-9)[:, None], unit, np.float32(0.0))

            # Precompute Gaussian gather tables for ctx5 (r=2, sigma=1.4) and ctx9 (r=4, sigma=2.5)
            self.ctx5_idx, self.ctx5_w = self._build_ctx_gather(radius=2, sigma=1.4)
            self.ctx9_idx, self.ctx9_w = self._build_ctx_gather(radius=4, sigma=2.5)

            # Precompute O(1) adjacent-turn coherence cos(v_p, v_{p+d}) for d in {-3,-2,-1,+1,+2,+3}
            self.adj_cos: dict[int, Any] = {}
            for d in (-3, -2, -1, 1, 2, 3):
                arr = np.zeros(self.n_docs, dtype=np.float32)
                for idxs in self.sess_turns.values():
                    m = len(idxs)
                    if m <= abs(d):
                        continue
                    if d > 0:
                        src = np.asarray(idxs[:-d], dtype=np.int32)
                        dst = np.asarray(idxs[d:], dtype=np.int32)
                    else:
                        src = np.asarray(idxs[-d:], dtype=np.int32)
                        dst = np.asarray(idxs[: m + d], dtype=np.int32)
                    arr[src] = np.sum(self.unit_vecs[src] * self.unit_vecs[dst], axis=1)
                self.adj_cos[d] = arr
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
