"""NumPy-only L0-admitted feature projection and pool verification for R5 D2_H2 (205-d).

Strictly zero PyTorch imports at module level so importing in no-torch environments never fails.
All transformations preserve exact numerical parity with the sealed R5 / RC1 / RC2 / D2_H2
feature pipeline (ZERO online feature changes).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import sha256
import inspect
import json
import re
from types import MappingProxyType
from typing import Any

import numpy as np

from ...nextgen_v12 import _reranker_features as rf
from ...nextgen_v12 import v12_bridge
from ...nextgen_v12._reranker_features import (
    FEATURE_NAMES_V3_FULL,
    build_reranker_candidates,
    extract_joint_pool_features,
)
from ...nextgen_v12.multipath_recall import parse_exact_utc_ns
from ....steps.index._ranking import is_daily_index_path

# ---------------------------------------------------------------------------
# Constants matching sealed prior / delta / full / D2_H2 checkpoints
# ---------------------------------------------------------------------------

EMBED_DIM: int = 1024
CLIENT_K: int = 18
EXTRA_CONTEXT: int = 12
BINS: int = 192

PRIOR_SCHEMA: str = "steno-pu-relevance-5"
DELTA_SCHEMA: str = "341-b1-delta-v1"
RC1_SCHEMA: str = "recall350-acf3753fabef6bb41d3858965fc655f00d57bffd"
PAIR_VERSION: str = "four-neighbor-affirmative-v1"
REAL_TAG: str = "authorized-positive-bags-only-1"

TOKEN_RUN = re.compile(r"[\u3400-\u9fff]+|[a-z]+|[0-9]+")
_OLD = re.compile(
    r"最初|原本|起初|原先|先前|上次|当时|最早|草案|之前|旧|当初|一开始|original|former|previous|used to",
    re.I,
)
_NEW = re.compile(
    r"刚|后来|现在|目前|最新|调整|换成|最终|更新|改|纠正|更正|取代|替换|以.+为准|current|instead|changed|latest",
    re.I,
)
_REFERENCE = re.compile(
    r"改|上面|这件|那件|前面|他|她|这个|那个|上一|刚才|后来|更正|决定|replace|instead|actually|changed|earlier",
    re.I,
)
_OFFER = re.compile(r"建议|推荐|方案|提议|主意|意见|advise|recommend|suggest|proposal", re.I)
_UNCERTAIN = re.compile(
    r"不确定|没问|不清楚|还没|有人问|确认一下|打听|好像|听说|似乎|待定|忘|maybe|perhaps|unsure",
    re.I,
)
_TERM = re.compile(r"[\u3400-\u9fff]+|[^\W_]+", re.UNICODE)
_QUERY_STOP = frozenset(
    "a an and are about as at by did do does for from had has have he her his i if in is it me my of on or "
    "she that the they this to was were what when where which who why with would you your".split()
)

EXCLUDE = frozenset(
    {
        "bm25f_peak_med",
        "bm25f_peak_top5",
        "cap_entity_hit_rate",
        "dense_peak_med",
        "dense_peak_top5",
        "len_ratio_pool",
        "rel_pos_in_chat",
        "same_sess_high_cnt",
        "seed_to_cand_time_contrast",
        "session_agg_score",
        "user_len_share",
        "same_sess_rank_in_sess",
        "is_entity_latest_mention",
        "entity_temporal_span",
    }
)
REGULAR: tuple[str, ...] = tuple(k for k in FEATURE_NAMES_V3_FULL if k not in EXCLUDE)
DIRECT: tuple[str, ...] = (
    "dense_z",
    "dense_minmax",
    "bm25f_z",
    "bm25f_minmax",
    "q_content_cov",
    "q_idf_cov",
    "max_sent_cov",
    "min_span_prox",
    "num_year_hit_rate",
    "dbsf_fusion_z",
)
DIRECT_INDEX: tuple[int, ...] = tuple(REGULAR.index(k) for k in DIRECT)
CONTEXT: int = 1 + 12 + EXTRA_CONTEXT + 12
INPUT_DIM: int = len(REGULAR) + CONTEXT

NEIGHBORS: int = 4
LOCAL: int = 22
EDGES: int = 24
_RANK_IDX: list[int] = [REGULAR.index(k) for k in DIRECT]

_WORDS: int = 19
_REAL_BASE: tuple[str, ...] = (
    "dense_z",
    "dense_minmax",
    "dense_rr",
    "bm25f_z",
    "bm25f_minmax",
    "bm25f_rr",
    "q_content_cov",
    "q_idf_cov",
    "max_sent_cov",
    "min_span_prox",
    "num_year_hit_rate",
    "channel_hit_count",
    "dense_dbsf",
    "bm25f_dbsf",
    "dbsf_fusion_z",
    "sa_rrf_norm",
)
_REAL_INDICES: list[int] = [REGULAR.index(k) for k in _REAL_BASE]
REAL_DIM: int = len(_REAL_BASE) + CONTEXT + _WORDS + 6
ROLE_INDEX: int = REAL_DIM - _WORDS - 6 + 8

# P0-B1 route projection names (33 columns)
TRACKS: dict[str, str] = {"facet_rescue": "facet_match_score", "temporal_fwd": "temporal_fwd_score"}
OLD_ROUTES: tuple[str, ...] = ("dense", "bm25f", "graph_2hop", "temporal", "session_broad")
ROUTE_METRICS: tuple[str, ...] = (
    "available",
    "independent",
    "entry",
    "score",
    "positive",
    "relative",
    "density",
    "quota",
    "overlap",
    "clipped",
)
ROUTE_NAMES: tuple[str, ...] = (
    OLD_ROUTES
    + (
        "heavy",
        "visible",
        "width",
        "dense_rank_pct",
        "bm25f_rank_pct",
        "same_session_share",
        "facets",
        "backfill",
    )
    + tuple(route + "_" + name for route in TRACKS for name in ROUTE_METRICS)
)
SIDE_NAMES: tuple[str, ...] = (
    "old_member",
    "delta_s",
    "delta_dense_z",
    "delta_bm_z",
    "delta_dense_rr",
    "delta_bm_rr",
    "old_heavy",
    "old_dense_pct",
    "old_bm_pct",
    "old_gap",
    "old_width",
)
COMMON_NAMES: tuple[str, ...] = (
    "anchor_s",
    "margin18",
    "margin36",
    "support",
    "dense_only",
    "lex_only",
    "answer_in_top18",
    "answer_in_top36",
    "answer_lex_balance",
)
DELTA_WIDTH: int = REAL_DIM + len(COMMON_NAMES) + len(SIDE_NAMES) + len(ROUTE_NAMES)

# RC1 sidecar columns (46 columns)
RC1_NUMERIC: tuple[str, ...] = (
    "dense_rank",
    "bm25f_rank",
    "facet_match_score",
    "temporal_fwd_score",
    "ctx5_cos",
    "ctx9_cos",
    "ctx_lift",
    "temp_kernel",
    "ep_cluster_score",
    "recency_score",
    "channel_consensus",
    "fusion_score",
)
RC1_ENTRY: tuple[str, ...] = (
    "base_core",
    "recency_tail",
    "facet_rescue",
    "ctx_episode",
    "graph_2hop",
    "temporal",
    "temporal_fwd",
    "episode_cluster",
    "session_broad",
    "base_backfill",
    "other",
)
RC1_VOTES: tuple[str, ...] = (
    "dense",
    "bm25f",
    "recency_tail",
    "facet_rescue",
    "ctx_episode",
    "graph_2hop",
    "temporal",
    "temporal_fwd",
    "episode_cluster",
    "session_broad",
    "dense_fallback",
)
RC1_EXTRA: tuple[str, ...] = (
    RC1_NUMERIC
    + tuple("present_" + key for key in RC1_NUMERIC)
    + tuple("entry_" + key for key in RC1_ENTRY)
    + tuple("hit_" + key for key in RC1_VOTES)
)
RC1_DELTA_SOURCES: frozenset[str] = frozenset(("recency_tail", "ctx_episode", "episode_cluster"))

# RC2 session & MV sidecar schema
SESSION_NAMES: tuple[str, ...] = (
    "sess_centroid_cos",
    "sess_spine_score",
    "present_sess_centroid_cos",
    "present_sess_spine_score",
    "hit_sess_spine",
    "entry_sess_spine",
)
MV_FEATURE_KEYS: tuple[str, ...] = (
    "mv_present",
    "mv_s_u",
    "mv_s_qa",
    "mv_s_a_sub_valid",
    "mv_s_a_sub_raw",
    "mv_s_a_sub_z",
    "mv_a_sub_hit_count",
    "mv_s_seg",
)
MV_CONTINUOUS: tuple[int, ...] = (1, 2, 4, 5, 7)
MV13: tuple[str, ...] = MV_FEATURE_KEYS + tuple("finite_" + MV_FEATURE_KEYS[i] for i in MV_CONTINUOUS)

RC1_WIDTH: int = DELTA_WIDTH + len(RC1_EXTRA)  # 177
N_SESSION: int = 6
N_MV: int = 6

# D2_H2 16-d query-relative provenance & prior alignment features (total width = 205)
D2_EXTRA_NAMES: tuple[str, ...] = (
    "z_neg_log_dense_rank",
    "z_neg_log_bm25f_rank",
    "z_facet_match_score",
    "z_temporal_fwd_score",
    "z_ctx5_cos",
    "z_ctx9_cos",
    "z_ctx_lift",
    "z_temp_kernel",
    "z_ep_cluster_score",
    "z_recency_score",
    "z_channel_consensus",
    "z_fusion_score",
    "z_sess_centroid_cos",
    "z_sess_spine_score",
    "r5_minus_prior_aligned",
    "novel_x_rc2_signal",
)
D2_WIDTH: int = RC1_WIDTH + N_SESSION + N_MV + len(D2_EXTRA_NAMES)  # 205


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def hash_items(value: Any) -> str:
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# Base standalone feature extractors (exact port from standalone.py)
# ---------------------------------------------------------------------------


def matching_features(query: str, candidates: Sequence[Mapping[str, Any]]) -> np.ndarray:
    rows = [(c["user"] + "\n" + c["assistant"][:800]).casefold() for c in candidates]
    terms = TOKEN_RUN.findall(query[:384].casefold())
    result = []
    for n in (1, 2, 3):
        grams = sorted({s[j : j + n] for s in terms for j in range(len(s) - n + 1)})
        hit = np.asarray([[g in s for g in grams] for s in rows], dtype=np.float32)
        df = hit.sum(axis=0)
        idf = np.log1p(len(rows) / (df + 1.0))
        for weight in (
            np.ones_like(df),
            idf * (df > 0),
            idf * (df >= 2),
            idf * ((df >= 2) & (df <= 0.45 * len(rows))),
        ):
            result.append((hit @ weight) / max(float(weight.sum()), 1e-6))
    return np.stack(result, axis=1)


def context_features(query: str, candidates: Sequence[Mapping[str, Any]], vectors: np.ndarray | None) -> np.ndarray:
    rows = [(c["user"] + "\n" + c["assistant"][:800]).casefold() for c in candidates]
    spans = TOKEN_RUN.findall(query[:384].casefold())
    atoms = sorted(
        {
            s[j : j + n]
            for s in spans
            for n in range(2, min(len(s), 6) + 1)
            for j in range(len(s) - n + 1)
        },
        key=lambda t: (-len(t), t),
    )
    keep: list[str] = []
    indicators: list[np.ndarray] = []
    for token in atoms:
        if any(token in longer for longer in keep):
            continue
        match = np.array([token in s for s in rows])
        if 2 <= match.sum() <= 0.85 * len(rows):
            keep.append(token)
            indicators.append(match)
    hit = np.array(indicators, dtype=np.float64).reshape(len(keep), len(rows)).T
    df = hit.sum(axis=0)
    z = np.zeros((len(rows), EXTRA_CONTEXT), dtype=np.float32)
    z[:, 0] = hit.sum(axis=1)
    z[:, 1] = z[:, 0] / max(len(keep), 1)
    z[:, 2] = hit @ (df >= 0.08 * len(rows))
    z[:, 3] = hit @ (df >= 0.22 * len(rows))
    z[:, 4] = hit @ np.log1p(df)
    z[:, 5] = hit @ np.array([len(t) >= 3 for t in keep], dtype=np.float64)

    idx = [int(c["tid"]) - 1 for c in candidates]
    vec = np.asarray(vectors[idx] if vectors is not None else np.zeros((len(idx), 1)), dtype=np.float64)
    vec = vec - vec.mean(0)
    affinity = vec @ vec.T
    y = np.array([c["dense_score"] for c in candidates])
    y -= y.mean()
    for col, values in enumerate(
        (
            affinity @ y,
            np.linalg.solve(affinity + 0.15 * np.eye(len(y)), y),
            y / np.maximum(0.01, np.sqrt(np.diag(affinity))),
        ),
        start=6,
    ):
        z[:, col] = (values - values.mean()) / max(1.0e-6, values.std())

    def negative(s: str) -> bool:
        return bool(re.search(r"不|没|未|勿|无|非|否|拒|撤|弃|取消|作废|\b(?:not|never|no)\b", s))

    z[:, 9] = [negative(s) for s in rows]
    z[:, 10] = z[:, 9] * (1.0 if negative(query.casefold()) else -1.0)
    z[:, 11] = [("?" in s or "？" in s) for s in rows]
    return z


def _body(ev: Any) -> str:
    source = getattr(ev, "source", {}) or {}
    u = source.get("utterances") or ()
    parts = [
        str(part.get("text", "")).strip()
        for part in u
        if part.get("speaker") not in ("assistant", "system")
    ]
    return (" ".join(parts) or str(getattr(ev, "body", "") or "")).casefold()[:1600]


def discourse(query: str, evidence: Mapping[str, Any], q: Any, keys: Sequence[str]) -> np.ndarray:
    eligible: dict[tuple[Any, int], Any] = {}
    for ev in evidence.values():
        src = getattr(ev, "source", {}) or {}
        end = src.get("end_line")
        if not src.get("path") or not isinstance(end, int) or end < 1:
            continue
        key = (src["path"], end)
        eligible[key] = ev if key not in eligible else None
    spans = TOKEN_RUN.findall(query[:384].casefold())
    terms = {s[i : i + 2] for s in spans for i in range(len(s) - 1)}

    def matches(body: str) -> float:
        return sum(t in body for t in terms) / max(1, len(terms))

    ask_past = float(bool(_OLD.search(query)))
    ask_new = float(bool(_NEW.search(query)))
    qvec = np.asarray(q, dtype=np.float32) if q is not None else None
    out = np.zeros((len(keys), 12), dtype=np.float32)
    for j, key in enumerate(keys):
        ev = evidence[key]
        user = _body(ev)
        old = float(bool(_OLD.search(user)))
        new = float(bool(_NEW.search(user)))
        ref = float(bool(_REFERENCE.search(user)))
        coverage = matches(user)
        out[j, :7] = (coverage, old, new, old * ask_past, new * ask_past, new * ask_new, old * ask_new)
        src = getattr(ev, "source", {}) or {}
        start = src.get("start_line")
        if not isinstance(start, int):
            continue
        prev = eligible.get((src.get("path"), start - 1))
        if prev is None or not ref:
            continue
        before = getattr(prev, "last_time", None)
        here = getattr(ev, "first_time", None)
        if before is None or here is None or before > here:
            continue
        pc = matches(_body(prev))
        vec = getattr(getattr(prev, "chunk", None), "embedding", None)
        pcos = 0.0
        if qvec is not None and vec is not None and qvec.ndim == 1 and len(qvec) == len(vec):
            pcos = float(np.clip(np.dot(qvec, np.asarray(vec, dtype=np.float32)), -1.0, 1.0))
        out[j, 7:] = (pc, pcos, pc * new, pcos * new, pc * (1.0 - coverage))
    return out


def _clock_allowed(when: Any, limit: Any) -> bool:
    if not isinstance(when, datetime) or not isinstance(limit, datetime):
        return False
    try:
        return when <= limit
    except (ValueError, TypeError):
        return False


def linked_inputs(
    pool: "Pool",
    ev_map: Mapping[str, Any],
    query: str,
    q: Any,
    now: datetime,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[str | None]]]:
    q_arr = np.asarray(q, dtype=np.float32)
    q_terms = {s[j : j + 2] for s in TOKEN_RUN.findall(query[:360].casefold()) for j in range(len(s) - 1)}
    denom = max(1, len(q_terms))
    available: dict[str, tuple[tuple[Any, Any], int, int]] = {}
    forward: dict[tuple[tuple[Any, Any], int], str | None] = {}
    backward: dict[tuple[tuple[Any, Any], int], str | None] = {}
    for k, ev in ev_map.items():
        src = getattr(ev, "source", None)
        if not isinstance(src, Mapping):
            continue
        path = src.get("path")
        left, right = src.get("start_line"), src.get("end_line")
        if (
            not path
            or not isinstance(left, int)
            or not isinstance(right, int)
            or left <= 0
            or right < left
            or not _clock_allowed(getattr(ev, "last_time", None), now)
        ):
            continue
        group = (path, src.get("session") or src.get("session_id") or "")
        available[k] = (group, left, right)
        for mapping, position in ((forward, left), (backward, right)):
            coord = (group, position)
            mapping[coord] = k if coord not in mapping else None

    def adjacent(k: str, sign: int) -> str | None:
        if k not in available:
            return None
        group, start, end = available[k]
        other = backward.get((group, start - 1)) if sign < 0 else forward.get((group, end + 1))
        if other is None:
            return None
        before, after = (other, k) if sign < 0 else (k, other)
        if not _clock_allowed(getattr(ev_map[before], "last_time", None), getattr(ev_map[after], "first_time", None)):
            return None
        return other

    past = bool(_OLD.search(query))
    current = bool(_NEW.search(query))
    no = bool(re.search("不|没|未|否|拒|弃|撤|删|消|not|never", query, re.I))
    advice = bool(_OFFER.search(query))
    cache: dict[str, tuple[tuple[Any, ...], set[str], np.ndarray]] = {}

    def describe(k: str) -> tuple[tuple[Any, ...], set[str], np.ndarray]:
        if k in cache:
            return cache[k]
        ev = ev_map[k]
        user = _body(ev)
        src = getattr(ev, "source", {}) or {}
        assistant = " ".join(
            str(part.get("text", ""))
            for part in src.get("utterances", ()) or ()
            if isinstance(part, Mapping) and part.get("speaker") == "assistant"
        ).casefold()[:800]
        old = bool(_OLD.search(user))
        new = bool(_NEW.search(user))
        reject = bool(re.search("不|没|未|否|拒|弃|撤|删|消|not|never", user, re.I))
        ref = bool(_REFERENCE.search(user))
        ask = "?" in user or "？" in user
        suggest = bool(_OFFER.search(assistant))
        uncertain = bool(_UNCERTAIN.search(user))
        u = {t for t in q_terms if t in user}
        a = {t for t in q_terms if t in assistant}
        vec = np.asarray(ev.chunk.embedding, dtype=np.float32)
        c = float(q_arr @ vec)
        values = (
            len(u) / denom,
            len(a) / denom,
            len(u | a) / denom,
            c,
            old,
            new,
            reject,
            ref,
            ask,
            suggest,
            uncertain,
            advice,
            past,
            current,
            no,
            old * past,
            new * current,
            no * reject,
            advice * suggest,
            advice * ask,
            len(u - a) / denom,
            len(a - u) / denom,
        )
        cache[k] = (values, u | a, vec)
        return cache[k]

    rows = len(pool.ids)
    local = np.zeros((rows, LOCAL), dtype=np.float32)
    edges = np.zeros((rows, NEIGHBORS, EDGES), dtype=np.float32)
    mask = np.zeros((rows, NEIGHBORS), dtype=bool)
    related: list[list[str | None]] = []
    for i, k in enumerate(pool.ids):
        vals, terms, vec = describe(k)
        local[i] = vals
        links: list[str | None] = []
        for sign in (-1, 1):
            other: str | None = k
            for step in (1, 2):
                edge_i = len(links)
                other = adjacent(other, sign) if other is not None else None
                links.append(other)
                if other is None:
                    continue
                brief, near_terms, near_vec = describe(other)
                joint = len(terms | near_terms) / denom
                inter = len(terms & near_terms) / denom
                edges[i, edge_i] = (
                    *brief[:11],
                    float(vec @ near_vec),
                    joint,
                    inter,
                    joint - vals[2],
                    joint - brief[2],
                    brief[3] - vals[3],
                    float(sign < 0),
                    float(step == 1),
                    float(vals[7]) * brief[2],
                    float(brief[7]) * vals[2],
                    float(brief[4]) * past,
                    float(brief[5]) * current,
                    float(brief[6]) * no,
                )
                mask[i, edge_i] = True
        related.append(links)
    if not np.isfinite(local).all() or not np.isfinite(edges).all():
        raise ValueError("bad authorized context")
    return local, edges, mask, related


def tokens(text: str) -> list[str]:
    answer: list[str] = []
    for token in _TERM.findall(text.casefold()):
        if "\u3400" <= token[0] <= "\u9fff":
            answer.extend(token[i : i + 2] for i in range(max(1, len(token) - 1)))
        elif token not in _QUERY_STOP:
            answer.append(token)
    return answer


def term_features(pool: "Pool", query: str) -> np.ndarray:
    qwords = tokens(query[:1024])[:100]
    words = list(dict.fromkeys(qwords))
    q_idx = set(words)
    pairs = set(zip(qwords, qwords[1:]))
    qlinks = {t for t in words if any(c.isdigit() for c in t)}
    n = len(pool.ids)
    m = np.zeros((n, len(words)), np.float32)
    features = np.zeros((n, _WORDS), dtype=np.float32)
    for i, c in enumerate(pool.candidates):
        u = str(c.get("user") or "")
        a = str(c.get("assistant") or "")
        body = (u + " " + a).strip()[:2700]
        doc = tokens(body)
        found = set(doc) & q_idx
        m[i] = [float(w in found) for w in words]
        ds = set(zip(doc, doc[1:]))
        segments = re.split(r"[.!?。！？;；\n]+", body)[:24]
        best = max((len(set(tokens(t)) & q_idx) for t in segments), default=0)
        name, sep, _rest = body.partition(":")
        named = bool(sep and len(name) <= 50 and set(tokens(name)) & q_idx)
        features[i, :12] = (
            len(pairs & ds) / max(1, len(pairs)),
            best / max(1, len(words)),
            len(found & qlinks) / max(1, len(qlinks)),
            float(len(found) >= 2),
            float(len(found) >= 3),
            float(named),
            float("?" in body or "？" in body),
            float(bool(u)),
            float(bool(a)),
            float(bool(_OLD.search(body))),
            float(bool(_NEW.search(body))),
            float(bool(_UNCERTAIN.search(body))),
        )
    df = m.sum(0)
    idf = np.log1p(n / (df + 1.0))
    for j, w in enumerate(
        (
            np.ones_like(df),
            idf,
            idf * idf,
            idf * (df >= 1),
            idf * (df >= 2),
            idf * (df <= 0.15 * n),
            idf * ((df >= 2) & (df < 0.40 * n)),
        )
    ):
        features[:, 12 + j] = (m @ w) / max(1.0, float(w.sum()))
    return features


@dataclass
class Pool:
    candidates: list[dict[str, Any]]
    ids: list[str]
    vectors: np.ndarray | None
    joint: np.ndarray

    def inputs(self, query: str, evidence_map: Mapping[str, Any], q_vec: Any) -> np.ndarray:
        basic = self.joint[:, [FEATURE_NAMES_V3_FULL.index(k) for k in REGULAR]]
        context = context_features(query, self.candidates, self.vectors)
        cos = np.array([c["dense_score"] for c in self.candidates])[:, None]
        lexical = matching_features(query, self.candidates)
        cross = discourse(query, evidence_map, q_vec, self.ids)
        x = np.concatenate([basic, cos, lexical, context, cross], axis=1).astype(np.float32)
        if x.shape != (len(self.ids), INPUT_DIM) or not np.isfinite(x).all():
            raise ValueError("invalid ranking features")
        return x

    def ordered_scores(
        self,
        values: Sequence[float] | np.ndarray,
        top_k: int,
        correction_protect: bool = True,
    ) -> dict[str, float]:
        cands = self.candidates
        indices = sorted(range(len(cands)), key=lambda i: (-float(values[i]), int(cands[i]["tid"])))
        tids = None
        if self.vectors is not None and len(cands) > 1:
            dedup = v12_bridge._apply_adagres_dedup
            kwargs: dict[str, Any] = {"top_k": top_k, "alpha": 0.20}
            if "correction_protect" in inspect.signature(dedup).parameters:
                kwargs["correction_protect"] = correction_protect
            tids = dedup(cands, values, self.vectors, **kwargs)
        tids = tids or [int(cands[i]["tid"]) for i in indices[:top_k]]
        index = {int(c["tid"]): cid for c, cid in zip(cands, self.ids)}
        scores = {index[int(tid)]: 100.0 - 0.1 * rank for rank, tid in enumerate(tids)}
        for cid, value in zip(self.ids, values):
            scores.setdefault(cid, float(value))
        return scores


# ---------------------------------------------------------------------------
# P0-B1 / RC1 / RC2 result projections & pair verification
# ---------------------------------------------------------------------------


def strip_new(result: Any) -> Any:
    xs = []
    for item in result.candidates:
        routes_t = tuple(r for r in item.sources if r not in TRACKS)
        features = dict(item.features)
        for name in TRACKS.values():
            features.pop(name, None)
        features["channel_hit_count"] = float(len(routes_t))
        xs.append(replace(item, sources=routes_t, features=MappingProxyType(features)))
    return replace(result, candidates=tuple(xs))


def routes_matrix(result: Any, rows: Sequence[Mapping[str, Any]], wide: bool) -> np.ndarray:
    n = len(rows)
    result_matrix = np.zeros((n, len(ROUTE_NAMES)), np.float32)
    nvis = len(result.elig_global_indices)
    heavy = rf._compute_channel_pool_stats(rows, max(1, nvis), 48)["heavy_mask"]
    sessions: dict[Any, int] = {}
    for c in result.candidates:
        sessions[c.session] = sessions.get(c.session, 0) + 1
    diagnostics = result.track_diagnostics
    positive_scores = {
        key: np.sort(
            np.asarray(
                [
                    float(c.features.get(field, 0.0))
                    for c in result.candidates
                    if field in c.features and key in c.sources and c.features[field] > 0
                ]
            )
        )
        for key, field in TRACKS.items()
    }
    for i, item in enumerate(result.candidates):
        require(int(rows[i]["tid"]) == item.turn_id, "permutation")
        fields = item.features
        one = [float(key in item.sources) for key in OLD_ROUTES]
        one.extend(
            [
                float(heavy is None or i in heavy),
                np.log1p(nvis),
                n / 120.0,
                fields["dense_rank_pct"],
                fields["bm25f_rank_pct"],
                sessions[item.session] / n,
                diagnostics.get("facet_rescue", {}).get("facets_count", 0),
                float(item.entry_source == "base_backfill"),
            ]
        )
        for key, field in TRACKS.items():
            emitted = wide and field in fields
            hit = key in item.sources
            diag = diagnostics.get(key, {})
            score = float(fields.get(field, 0.0))
            ranked = positive_scores[key]
            active = emitted and hit and score > 0
            rank = 1 + len(ranked) - np.searchsorted(ranked, score, side="right")
            one.extend(
                [
                    float(emitted),
                    float(hit),
                    float(item.entry_source == key),
                    score,
                    float(active),
                    float(1 / np.log2(rank + 1)) if active else 0.0,
                    diag.get("independent_hits", 0) / n,
                    diag.get("quota", 0) / n,
                    diag.get("overlap_with_prior", 0) / n,
                    diag.get("quota_capped", 0) / n,
                ]
            )
        result_matrix[i] = one
    require(bool(np.isfinite(result_matrix).all()), "nonfinite side data")
    return result_matrix


def split_rc1_result(mp: Any) -> tuple[Any, np.ndarray]:
    matrix = np.zeros((len(mp.candidates), len(RC1_EXTRA)), np.float32)
    n = len(mp.elig_global_indices)
    k = min(n, 120 if n <= 300 else 180 if n <= 800 else 240)
    legacy = []
    for i, c in enumerate(mp.candidates):
        vals = c.features
        raw = np.array([vals.get(key, 0.0) for key in RC1_NUMERIC], np.float64)
        require(
            bool(np.isfinite(raw).all()) and "dense_rank" in vals and "fusion_score" in vals,
            "expected full recall-rc1 fields",
        )
        category = c.entry_source if c.entry_source in RC1_ENTRY else "other"
        src = set(c.sources)
        hit = "dense" in src and 0 < raw[0] <= k
        fallback = "dense" in src and not hit
        votes = [key in src for key in RC1_VOTES]
        votes[0] = hit
        votes[-1] = fallback
        matrix[i, :12] = raw
        matrix[i, 12:24] = [key in vals for key in RC1_NUMERIC]
        matrix[i, 24 + RC1_ENTRY.index(category)] = 1
        matrix[i, 35:] = votes
        reduced = tuple(key for key in c.sources if key not in RC1_DELTA_SOURCES)
        stable = {key: x for key, x in vals.items() if key not in RC1_NUMERIC or key in TRACKS.values()}
        stable["channel_hit_count"] = float(len(reduced))
        legacy.append(replace(c, sources=reduced, features=MappingProxyType(stable)))
    require(bool(np.isfinite(matrix).all()), "bad frontier values")
    return replace(mp, candidates=tuple(legacy)), matrix


def bind_rc1(snapshot: Any, mp: Any, extras: np.ndarray) -> str:
    h = sha256()
    h.update(RC1_SCHEMA.encode())
    for c in mp.candidates:
        key = str(snapshot.tid_to_cid[int(c.turn_id)])
        h.update(repr((key, int(c.turn_id), c.content_fingerprint, c.global_turn_idx)).encode())
    h.update(np.ascontiguousarray(extras, dtype="<f4").tobytes())
    return h.hexdigest()


def project_rc2_result(mp: Any) -> tuple[Any, np.ndarray]:
    require("mv_seg" not in mp.track_diagnostics, "segment boost must be off")
    sessions = np.empty((len(mp.candidates), len(SESSION_NAMES)), np.float32)
    old = []
    for i, item in enumerate(mp.candidates):
        f = item.features
        require("mv_seg" not in item.sources and item.entry_source != "mv_seg", "mv changed first stage")
        require("sess_centroid_cos" in f and "sess_spine_score" in f, "not a full RC2 pool")
        a = float(f["sess_centroid_cos"])
        b = float(f["sess_spine_score"])
        require(bool(np.isfinite(a) and np.isfinite(b)), "bad session values")
        sessions[i] = (
            a,
            b,
            1.0,
            1.0,
            float("sess_spine" in item.sources),
            float(item.entry_source == "sess_spine"),
        )
        sources = tuple(x for x in item.sources if x != "sess_spine")
        fields = {k: v for k, v in f.items() if not k.startswith("mv_") and k not in SESSION_NAMES[:2]}
        fields["channel_hit_count"] = float(len(sources))
        old.append(replace(item, features=MappingProxyType(fields), sources=sources))
    return replace(mp, candidates=tuple(old)), sessions


def verify_pool_pair(
    old: tuple[Any, Any],
    new: tuple[Any, Any],
    now: datetime,
    evidence_map: Mapping[str, Any],
    q_vec: Any,
    projected: Any,
) -> str:
    one, a = old
    two, b = new
    stamp = parse_exact_utc_ns(v12_bridge._format_utc_iso(now))
    require(stamp is not None and a.effective_now_ns == b.effective_now_ns == stamp, "wrong clock")
    require(tuple(a.elig_global_indices) == tuple(b.elig_global_indices), "different visible history")
    require(
        bool(
            one.has_dense_vecs
            and two.has_dense_vecs
            and q_vec is not None
            and len(q_vec) == EMBED_DIM
            and np.isfinite(q_vec).all()
        ),
        "requires authorized 1024-d query",
    )
    require(dict(one.tid_to_cid) == dict(two.tid_to_cid), "source order mismatch")
    require(
        len(evidence_map) == len(a.elig_global_indices) and set(one.tid_to_cid.values()) == set(evidence_map),
        "unverified evidence scope",
    )
    prior = {int(c.turn_id): c for c in a.candidates}
    require(
        len(prior) == len(a.candidates) and len(set(b.turn_ids)) == len(b.candidates),
        "duplicate candidates",
    )
    for col in (a, b):
        require(
            all(
                c.content_fingerprint
                and c.global_turn_idx == col.elig_global_indices[c.visible_local_idx]
                and one.tid_to_cid[int(c.turn_id)] in evidence_map
                for c in col.candidates
            ),
            "invalid provenance",
        )
    for c in b.candidates:
        orig = prior.get(int(c.turn_id))
        if orig is not None:
            require(
                c.content_fingerprint == orig.content_fingerprint
                and c.global_turn_idx == orig.global_turn_idx
                and c.features["dense_cos"] == orig.features["dense_cos"],
                "stale reference",
            )
    require(not b.track_diagnostics.get("mv_seg"), "segment boost")

    def key(c: Any) -> tuple[Any, ...]:
        return (
            int(c.turn_id),
            two.tid_to_cid[int(c.turn_id)],
            c.content_fingerprint,
            c.global_turn_idx,
            c.entry_source,
            tuple(c.sources),
            {k: float(v) for k, v in c.features.items() if not k.startswith("mv_")},
        )

    return hash_items((stamp, tuple(b.elig_global_indices), [key(c) for c in b.candidates]))


# ---------------------------------------------------------------------------
# S1 Stage 1a: Handoff last-1 protection (strictly <=120, never displaces head)
# ---------------------------------------------------------------------------


def latest_authorized_evidence_id(evidence_map: Mapping[str, Any]) -> str | None:
    """Return chunk_id of the latest L0-authorized non-daily-index record from `evidence_map`."""
    best_key: tuple[int, str, int] | None = None
    best_id: str | None = None
    for idx, (cid, ev) in enumerate(evidence_map.items()):
        src = getattr(ev, "source", None)
        if not isinstance(src, Mapping):
            src = {}
        chunk = getattr(ev, "chunk", None)
        path = str(src.get("path") or (getattr(chunk, "path", "") if chunk is not None else ""))
        if path and is_daily_index_path(path):
            continue
        turn = src.get("turn")
        t_val = int(turn) if isinstance(turn, int) and not isinstance(turn, bool) else -1
        ts = src.get("time")
        if ts is None:
            first_time = getattr(ev, "first_time", None)
            last_time = getattr(ev, "last_time", None)
            if isinstance(first_time, datetime):
                ts = first_time.isoformat()
            elif isinstance(last_time, datetime):
                ts = last_time.isoformat()
        ts_str = str(ts or "")
        key = (t_val, ts_str, idx)
        if best_key is None or key > best_key:
            best_key = key
            best_id = str(cid)
    return best_id


def protect_latest_authorized_in_handoff(
    base_scores_120: Mapping[str, float],
    *,
    pool_ids: Sequence[str],
    raw_scores: Sequence[float],
    authorized_last_id: str | None,
    head_k: int = CLIENT_K,
) -> dict[str, float]:
    """S1 Stage 1a: preserve latest L0-authorized turn past <=120 cap without displacing Top-`head_k`.

    Invariants:
    - Top-`head_k` AdaGReS head scores (`100.0 - 0.1*i`) are NEVER modified or displaced.
    - `authorized_last_id` is ONLY preserved if already in `pool_ids` (L0-authorized & in RC2 pool).
    - Output size remains strictly `<= 120`.
    """
    scores_120 = dict(base_scores_120)
    if authorized_last_id is None or authorized_last_id in scores_120 or len(scores_120) < 120:
        return scores_120
    raw_by_id = dict(zip(pool_ids, (float(v) for v in raw_scores), strict=True))
    if authorized_last_id not in raw_by_id:
        return scores_120
    items = list(scores_120.items())
    tail = items[head_k:]
    if tail:
        victim_id = min(
            tail,
            key=lambda kv: (kv[1], -int(kv[0][1:]) if len(kv[0]) > 1 and kv[0][1:].isdigit() else 0),
        )[0]
        del scores_120[victim_id]
        scores_120[authorized_last_id] = raw_by_id[authorized_last_id]
    return scores_120
