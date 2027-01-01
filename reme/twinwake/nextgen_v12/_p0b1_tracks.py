#!/usr/bin/env python3
"""Steno 3.5.0 P0-B1 / Frontier / RC2 Native Multi-Path Pool Upgrade Tracks & Helpers (Pure CPU).

Environment switches (4-mode clean matrix):
  - Default (`RC2=0`, `FRONTIER=0`, `P0B1=0`, `FIX4=0`, `MV=""`):
    100% exact Steno v3.4.1 baseline parity (safe for frozen R4 and all upstream tests).
  - `STENO_35_P0B1_ENABLED=1` (with `RC2=0`, `FRONTIER=0`, `FIX4=0`):
    Frozen P0-B1 Preset (adaptive `@120/@180/@240`, crowded-only two-pass soft cap + dual SessionBroad,
    Track 1B bilingual FacetRescue, Track 4 temporal-forward state-update `@240` quota 14,
    `EntityPassageGraph2HopClean` `max_df <= 250` cap, Top-120 R4 emit cap).
  - `STENO_35_FRONTIER_ENABLED=1` (with `RC2=0`):
    Full `v3.5.0-recall-rc1` Precision-Recall Frontier (`M1-M5`), automatically enabling P0-B1
    adaptive pool and M1 Fix 4 lexical/graph hygiene (unless `STENO_35_FIX4_LEX_GRAPH=0` is
    explicitly set) plus M2/M3/M4/M5.
  - `STENO_35_RC2_ENABLED=1`:
    Full `v3.5.0-recall-rc2` (`A8_RC2_FULL`: R1–R5 on top of Frontier + P0-B1 + Fix4),
    automatically activating Frontier + P0-B1 + Fix4 (unless `STENO_35_FIX4_LEX_GRAPH=0`),
    respecting `STENO_35_FRONTIER_RECENCY_K` (default `2`), and emitting 14 finite float keys.
  - `STENO_35_MV_SIDECAR_PATH` (default `""`):
    Optional read-only P0-B2 v2 multi-view SQLite sidecar path for calibrated `mv_*` feature
    attachment (never overwrites original R4 signals).
  - `STENO_35_MV_SEG_BOOST=0|1` (default `0`):
    Optional `mv_seg_top2` segment nomination boost when a v2 multi-view sidecar is attached.
  - `STENO_35_R4_GUARD=0|1` (default `0`):
    Opt-in Arm 4a R4 Zero-Drift Guardrails (`ref_stat_k=120`, `coarse_top_k=80`, top-6 specialized-track `heavy_mask`).
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
import math
import os
import re
from typing import Any

from ._recall_utils import (
    _HAS_NUMPY,
    _extract_query_entities,
    _extract_turn_entities,
    _extract_turn_entities_items,
    _extract_turn_entities_with_keys,
    _py_dot,
    _py_unit_vec,
    _resolve_steno_35_env,
    _safe_str,
    np,
    parse_exact_utc_ns,
    parse_utc_minute_ns,
    steno_35_mode_override,
    tokenize_lexical,
)

ENV_GA_ENABLED = "STENO_35_GA_ENABLED"
ENV_R5_D2_ENABLED = "STENO_35_R5_D2_ENABLED"
ENV_DOWNSTREAM_V2 = "STENO_35_DOWNSTREAM_V2"
ENV_P0B1_ENABLED = "STENO_35_P0B1_ENABLED"
ENV_R4_GUARD = "STENO_35_R4_GUARD"
ENV_FIX4_LEX_GRAPH = "STENO_35_FIX4_LEX_GRAPH"
ENV_TRACK4_QUOTA_240 = "STENO_35_TRACK4_QUOTA_240"
ENV_FRONTIER_ENABLED = "STENO_35_FRONTIER_ENABLED"
ENV_FRONTIER_RECENCY_K = "STENO_35_FRONTIER_RECENCY_K"
ENV_RC2_ENABLED = "STENO_35_RC2_ENABLED"
ENV_MV_SIDECAR_PATH = "STENO_35_MV_SIDECAR_PATH"
ENV_MV_SEG_BOOST = "STENO_35_MV_SEG_BOOST"

_TRUTHY = frozenset({"1", "true", "on", "yes"})
SPECIALIZED_TRACKS = frozenset(
    {
        "facet_rescue",
        "graph_2hop",
        "temporal",
        "temporal_fwd",
        "session_broad",
        "ctx_episode",
        "episode_cluster",
        "recency_tail",
        "sess_spine",
        "mv_seg",
    }
)
DEFAULT_TRACK4_QUOTA_240 = 14
DEFAULT_FRONTIER_RECENCY_K = 2


def is_ga_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when the unified Steno 3.5.0 GA stack (RC2 + D2_H2 + S123a_v2_pr) is enabled (default False)."""
    src = _resolve_steno_35_env(env)
    raw = str(src.get(ENV_GA_ENABLED, "0")).strip().lower()
    return raw in _TRUTHY


def is_r5_d2_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when R5 D2_H2 (205-d) reranker is enabled via STENO_35_R5_D2_ENABLED or STENO_35_GA_ENABLED."""
    src = _resolve_steno_35_env(env)
    raw = src.get(ENV_R5_D2_ENABLED)
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() in _TRUTHY
    return is_ga_enabled(src)


def is_downstream_v2_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when S123a_v2_pr downstream fixes are enabled via STENO_35_DOWNSTREAM_V2 or STENO_35_GA_ENABLED."""
    src = _resolve_steno_35_env(env)
    raw = src.get(ENV_DOWNSTREAM_V2)
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() in _TRUTHY
    return is_ga_enabled(src)


def is_rc2_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when Steno 3.5.0-recall-rc2 (R1-R5 / A8_RC2_FULL) is enabled (default False).

    Enabled when STENO_35_RC2_ENABLED=1 or implied by STENO_35_GA_ENABLED=1 (unless
    STENO_35_RC2_ENABLED is explicitly set to a falsy value).
    """
    src = _resolve_steno_35_env(env)
    raw = src.get(ENV_RC2_ENABLED)
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() in _TRUTHY
    return is_ga_enabled(src)


def is_frontier_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when Frontier (M1-M5) is explicitly enabled or implied by STENO_35_RC2_ENABLED=1."""
    src = _resolve_steno_35_env(env)
    if is_rc2_enabled(src):
        return True
    raw = str(src.get(ENV_FRONTIER_ENABLED, "0")).strip().lower()
    return raw in _TRUTHY


def get_mv_sidecar_path(env: Mapping[str, str] | None = None) -> str:
    """Return configured P0-B2 v2 multi-view SQLite sidecar path, or empty string when disabled."""
    src = _resolve_steno_35_env(env)
    return str(src.get(ENV_MV_SIDECAR_PATH, "") or "").strip()


def is_mv_seg_boost_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when opt-in `mv_seg_top2` sidecar nomination boost is enabled (default False)."""
    src = _resolve_steno_35_env(env)
    raw = str(src.get(ENV_MV_SEG_BOOST, "0")).strip().lower()
    return raw in _TRUTHY


def is_p0b1_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when P0-B1 is explicitly enabled or implied by STENO_35_FRONTIER_ENABLED=1 (default False)."""
    src = _resolve_steno_35_env(env)
    if is_frontier_enabled(src):
        return True
    raw = str(src.get(ENV_P0B1_ENABLED, "0")).strip().lower()
    return raw in _TRUTHY


def is_r4_guard_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when opt-in Arm 4a R4 Zero-Drift Guardrails are enabled (default False)."""
    src = _resolve_steno_35_env(env)
    raw = str(src.get(ENV_R4_GUARD, "0")).strip().lower()
    return raw in _TRUTHY


def is_fix4_lex_graph_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when Fix 4 lexical/graph hygiene is enabled.

    Default is False (exact v3.4.1 / frozen R4 parity). When STENO_35_FRONTIER_ENABLED=1,
    defaults to True unless STENO_35_FIX4_LEX_GRAPH is explicitly overridden (e.g. '0').
    """
    src = _resolve_steno_35_env(env)
    raw_opt = src.get(ENV_FIX4_LEX_GRAPH)
    if raw_opt is not None and str(raw_opt).strip() != "":
        return str(raw_opt).strip().lower() in _TRUTHY
    return is_frontier_enabled(src)


def get_track4_quota_240(env: Mapping[str, str] | None = None) -> int:
    """Resolve `@240` Track 4 temporal-forward quota (default 14, clamped to [0, 32])."""
    src = _resolve_steno_35_env(env)
    raw = src.get(ENV_TRACK4_QUOTA_240)
    if raw is None or not str(raw).strip():
        return DEFAULT_TRACK4_QUOTA_240
    try:
        return max(0, min(32, int(str(raw).strip())))
    except ValueError:
        return DEFAULT_TRACK4_QUOTA_240


def get_frontier_recency_k(env: Mapping[str, str] | None = None) -> int:
    """Resolve Frontier M4 working-memory recency tail count K (default 2, clamped to [0, 16])."""
    src = _resolve_steno_35_env(env)
    raw = src.get(ENV_FRONTIER_RECENCY_K)
    if raw is None or not str(raw).strip():
        return DEFAULT_FRONTIER_RECENCY_K
    try:
        return max(0, min(16, int(str(raw).strip())))
    except ValueError:
        return DEFAULT_FRONTIER_RECENCY_K


# ---------------------------------------------------------------------------
# Arm 1 Helpers: Adaptive Pool Sizing, Canonical Quotas, Two-Pass Soft Cap
# ---------------------------------------------------------------------------


def adaptive_pool_size(n_visible_docs: int) -> int:
    """Adaptive pool sizing: when STENO_354_UNIFIED_POOL_240=1 (3.5.4 H3), cap uniformly at 240
    (eliminates small-corpus 120 truncation); otherwise preserve legacy 3.5.0 parity (@120/@180/@240)."""
    if os.getenv("STENO_354_UNIFIED_POOL_240", "0").strip().lower() in {"1", "true", "yes", "on"}:
        return min(max(1, int(n_visible_docs)), 240)
    if n_visible_docs <= 300:
        return 120
    if n_visible_docs <= 800:
        return 180
    return 240


def canonical_p0b1_quotas(max_pool: int) -> dict[str, int]:
    """Canonical P0-B1 track quotas + Pass-2 controlled backfill reserve per pool tier."""
    if max_pool >= 240:
        q_fwd = get_track4_quota_240()
        base_core = max(1, 240 - 24 - 24 - 20 - q_fwd - 20 - 28)
        return {
            "base_core": base_core,
            "facet": 24,
            "2hop": 24,
            "temporal": 20,
            "temporal_fwd": q_fwd,
            "session_broad": 20,
            "backfill_reserve": 28,
        }
    if max_pool >= 180:
        return {
            "base_core": 76,
            "facet": 18,
            "2hop": 18,
            "temporal": 16,
            "temporal_fwd": 16,
            "session_broad": 16,
            "backfill_reserve": 20,
        }
    if max_pool >= 120:
        return {
            "base_core": 52,
            "facet": 12,
            "2hop": 12,
            "temporal": 12,
            "temporal_fwd": 12,
            "session_broad": 12,
            "backfill_reserve": 8,
        }
    scale = max(0.0, float(max_pool)) / 120.0
    return {
        "base_core": max(1, int(round(52 * scale))),
        "facet": max(0, int(round(12 * scale))),
        "2hop": max(0, int(round(12 * scale))),
        "temporal": max(0, int(round(12 * scale))),
        "temporal_fwd": max(0, int(round(12 * scale))),
        "session_broad": max(0, int(round(12 * scale))),
        "backfill_reserve": max(0, int(round(8 * scale))),
    }


def weighted_interleave_union_capped(
    order_dense: list[int],
    order_lex: list[int],
    limit: int,
    *,
    turn_sessions: Sequence[str],
    session_soft_cap: int = 0,
    valid_lex: set[int] | None = None,
    dense_step: int = 2,
    lex_step: int = 1,
) -> tuple[list[int], list[int]]:
    """Two-pass session-capped 2:1 dense/lex interleave returning `(pass1, overflow)`.

    - Pass 1 caps each session at `session_soft_cap` (`M=3`) when crowding occurs so one
      noisy session cannot starve dispersed sessions.
    - Skipped high-scoring items are preserved in exact priority order in `overflow` and
      drained FIRST during Pass-2 Controlled Backfill.
    """
    if limit <= 0:
        return [], []
    out: list[int] = []
    overflow: list[int] = []
    seen: set[int] = set()
    sess_cnt: dict[str, int] = {}
    ia, ib = 0, 0
    na, nb = len(order_dense), len(order_lex)

    def _try_admit(idx: int) -> bool:
        if idx in seen:
            return False
        seen.add(idx)
        if session_soft_cap > 0:
            s = turn_sessions[idx]
            c = sess_cnt.get(s, 0)
            if c >= session_soft_cap:
                overflow.append(idx)
                return False
            sess_cnt[s] = c + 1
        out.append(idx)
        return True

    while len(out) < limit and (ia < na or ib < nb):
        taken_a = 0
        while taken_a < dense_step and ia < na and len(out) < limit:
            x = order_dense[ia]
            ia += 1
            if _try_admit(x):
                taken_a += 1
        taken_b = 0
        while taken_b < lex_step and ib < nb and len(out) < limit:
            y = order_lex[ib]
            ib += 1
            if (valid_lex is None or y in valid_lex) and _try_admit(y):
                taken_b += 1
        if ia >= na and (valid_lex is not None and ib >= nb):
            break
    return out, overflow


# ---------------------------------------------------------------------------
# Internal Scoring Helpers (strictly scoped to FacetRescue; Stage 1 stays min-max)
# ---------------------------------------------------------------------------


def _facet_norm_dense(scores: Any) -> Any:
    """Distribution-normalized dense score strictly for Track 1B FacetRescue blending."""
    if _HAS_NUMPY and isinstance(scores, np.ndarray):
        if scores.size < 2:
            return np.full(scores.shape, 0.5, dtype=np.float64)
        mu = float(scores.mean())
        sd = float(scores.std())
        if sd <= 1e-9:
            return np.full(scores.shape, 0.5, dtype=np.float64)
        return np.clip((scores - (mu - 3.0 * sd)) / (6.0 * sd), 0.0, 1.0)
    vals = [float(x) for x in scores]
    if len(vals) < 2:
        return [0.5] * len(vals)
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))
    if sd <= 1e-9:
        return [0.5] * len(vals)
    lo, span = mu - 3.0 * sd, 6.0 * sd
    return [max(0.0, min(1.0, (x - lo) / span)) for x in vals]


def _facet_norm_lex_positive(lex_scores: Any) -> Any:
    """Positive-only BM25F normalization strictly for Track 1B FacetRescue blending."""
    if _HAS_NUMPY and isinstance(lex_scores, np.ndarray):
        pos_mask = lex_scores > 0.0
        pos = lex_scores[pos_mask]
        if pos.size == 0:
            return np.zeros_like(lex_scores, dtype=np.float64)
        if pos.size == 1:
            return np.where(pos_mask, 0.75, 0.0)
        mu, sd = float(pos.mean()), float(pos.std())
        if sd <= 1e-9:
            return np.where(pos_mask, 0.75, 0.0)
        lo, span = mu - 3.0 * sd, 6.0 * sd
        return np.where(pos_mask, np.clip((lex_scores - lo) / span, 0.05, 1.0), 0.0)
    pos_py = [float(v) for v in lex_scores if v > 0.0]
    if not pos_py:
        return [0.0] * len(lex_scores)
    if len(pos_py) == 1:
        return [0.75 if v > 0.0 else 0.0 for v in lex_scores]
    mu = sum(pos_py) / len(pos_py)
    sd = math.sqrt(sum((x - mu) ** 2 for x in pos_py) / len(pos_py))
    if sd <= 1e-9:
        return [0.75 if v > 0.0 else 0.0 for v in lex_scores]
    lo, span = mu - 3.0 * sd, 6.0 * sd
    return [max(0.05, min(1.0, (float(v) - lo) / span)) if v > 0.0 else 0.0 for v in lex_scores]


# ---------------------------------------------------------------------------
# Arm 2: Track 1B — Pre-R4 Deterministic Bilingual Facet / Sub-Clause Splitter
# ---------------------------------------------------------------------------

_ZH_FRAME_PREFIX_RE = re.compile(
    r"^(?:请问|帮我(?:查一下|看看|找一下|总结一下|回忆一下|整理一下|列一下)?|"
    r"我想知道|我之前(?:买的|说的|提到的|订的|计划的)?|你能告诉我|告诉我|对比一下|比较一下)[，,：:\s]*",
)
_ZH_FRAME_SUFFIX_RE = re.compile(
    r"[？?。！!\s]*(?:分别(?:是什么|有哪些|是多少|叫什么|在哪|怎么样)?|各自(?:是什么|是多少|怎么样)?|"
    r"都有哪些|是什么(?:型号|牌子|名字|情况)?|怎么样|哪个先|谁先|先发生)[？?。！!\s]*$",
)
_EN_FRAME_PREFIX_RE = re.compile(
    r"^(?:can you (?:tell me|check|compare|list)|could you (?:tell me|check|compare)|"
    r"please (?:tell me|compare|list)|what (?:are|were|did i say about|happened with)|"
    r"compare (?:what i said about|my)?|tell me about)\s+",
    re.IGNORECASE,
)
_EN_FRAME_SUFFIX_RE = re.compile(
    r"[\?\.\!\s]*(?:respectively|first|earlier|later)[\?\.\!\s]*$",
    re.IGNORECASE,
)

_NUMBERED_LINE_RE = re.compile(r"^\s*(?:\d+[.、)）]|[①②③④⑤⑥⑦⑧⑨]|[-*•])\s*(.+?)\s*$")
_BOTH_AND_RE = re.compile(r"\bboth\s+(.{3,80}?)\s+and\s+(.{3,80}?)(?:\?|$|,|\.)", re.IGNORECASE)
_BETWEEN_AND_RE = re.compile(r"\bbetween\s+(.{3,80}?)\s+and\s+(.{3,80}?)(?:\?|$|,|\.)", re.IGNORECASE)
_ZH_ORDER_RE = re.compile(r"(?:先|早|前).{0,8}?[：:，,\s](.{2,40}?)(?:还是|和|与)(.{2,40}?)[？?。]?$")
_EN_ORDER_RE = re.compile(
    r"\b(?:which|what)\b.{0,40}?\b(?:first|earlier)\b[,:\s]+(.{3,60}?)\s+or\s+(.{3,60}?)\??$",
    re.IGNORECASE,
)

_ZH_CLAUSE_SPLIT_RE = re.compile(
    r"(?:、|；|;|以及关于|以及|还有|外加|另外|同时|还是|"
    r"与(?=.{1,24}(?:分别|各自|对比|比较|哪个|什么|各|吗|呢|\?|？|$))|"
    r"和(?=.{1,24}(?:分别|各自|对比|比较|哪个|什么|各|吗|呢|\?|？|$)))",
)
_EN_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*;\s*|\s+\bas\s+well\s+as\b\s+|\s+\bcompared\s+(?:to|with)\b\s+|\s+\bvs\.?\b\s+|"
    r"\s+\band\s+also\b\s+|,\s+\band\b\s+|\s+\band\b\s+(?=(?:my|the|our|his|her|their|what|when|where|how|[A-Z]))|"
    r"\s+\bor\b\s+(?=(?:my|the|our|his|her|their|[A-Z])))",
    re.IGNORECASE,
)


class FacetRescueTrackClean:
    """Pre-R4 zero-LLM deterministic bilingual multi-facet / sub-clause recall track."""

    @staticmethod
    def _strip_frames(text: str) -> str:
        s = text.strip()
        s = _ZH_FRAME_PREFIX_RE.sub("", s)
        s = _ZH_FRAME_SUFFIX_RE.sub("", s)
        s = _EN_FRAME_PREFIX_RE.sub("", s)
        s = _EN_FRAME_SUFFIX_RE.sub("", s)
        return s.strip(" ,，;；:：?？!！。.")

    @staticmethod
    def _max_token_idf(clause: str, bm25f: Any) -> float:
        toks = tokenize_lexical(clause)
        if not toks:
            return 0.0
        idfs = bm25f.idfs
        postings = bm25f.postings
        best = 0.0
        for t in toks:
            if t in postings:
                v = idfs.get(t, 0.0)
                if v > best:
                    best = v
        return best

    @classmethod
    def _filter_clauses(
        cls,
        raw_clauses: Sequence[str],
        bm25f: Any,
        *,
        max_facets: int = 4,
        min_idf: float = 1.2,
    ) -> list[str]:
        scored: list[tuple[int, float, str]] = []
        seen: set[str] = set()
        for pos, raw in enumerate(raw_clauses):
            c = cls._strip_frames(raw)
            if len(c) < 2:
                continue
            key = c.lower()
            if key in seen:
                continue
            midf = cls._max_token_idf(c, bm25f)
            if midf >= min_idf:
                seen.add(key)
                scored.append((pos, midf, c))
        if len(scored) < 2:
            return []
        if len(scored) > max_facets:
            scored.sort(key=lambda x: (-x[1], x[0]))
            scored = sorted(scored[:max_facets], key=lambda x: x[0])
        return [c for _, _, c in scored]

    @classmethod
    def extract_facets(
        cls,
        query: Any,
        bm25f: Any,
        *,
        max_facets: int = 4,
    ) -> list[str]:
        """Three-tier deterministic bilingual facet decomposition (<= max_facets)."""
        q_str = _safe_str(query).strip()
        if not q_str or bm25f is None or not bm25f.postings:
            return []

        # Tier 1: Numbered / Bulleted lines & Structured Templates
        lines = [ln for ln in q_str.splitlines() if ln.strip()]
        if len(lines) >= 2:
            numbered = []
            for ln in lines:
                m = _NUMBERED_LINE_RE.match(ln)
                if m and len(m.group(1).strip()) >= 3:
                    numbered.append(m.group(1).strip())
            if len(numbered) >= 2:
                res = cls._filter_clauses(numbered, bm25f, max_facets=max_facets)
                if len(res) >= 2:
                    return res

        for pat in (_BOTH_AND_RE, _BETWEEN_AND_RE, _EN_ORDER_RE, _ZH_ORDER_RE):
            m = pat.search(q_str)
            if m:
                res = cls._filter_clauses([m.group(1), m.group(2)], bm25f, max_facets=max_facets)
                if len(res) >= 2:
                    return res

        # Tier 2: Bilingual Syntactic Conjunctive / Enumeration Split
        stripped = cls._strip_frames(q_str)
        parts: list[str] = []
        if any("\u4e00" <= ch <= "\u9fff" for ch in stripped):
            parts = [p.strip() for p in _ZH_CLAUSE_SPLIT_RE.split(stripped) if p and p.strip()]
        if len(parts) < 2:
            parts = [p.strip() for p in _EN_CLAUSE_SPLIT_RE.split(stripped) if p and p.strip()]
        if len(parts) < 2 and "," in stripped:
            comma_parts = [p.strip() for p in stripped.split(",") if p.strip()]
            if len(comma_parts) >= 3:
                parts = comma_parts
        if len(parts) >= 2:
            res = cls._filter_clauses(parts, bm25f, max_facets=max_facets)
            if len(res) >= 2:
                return res

        # Tier 3: Low-Co-Occurrence Entity-Group Decomposition (Jaccard < 0.15)
        idfs = bm25f.idfs
        postings = bm25f.postings
        cand_toks: set[str] = set()

        for e in _extract_query_entities(q_str):
            for t in tokenize_lexical(e):
                if t in postings and idfs.get(t, 0.0) >= 2.0:
                    cand_toks.add(t)
        q_all_toks = tokenize_lexical(q_str)
        has_cjk_bigrams = any(len(t) == 2 and "\u4e00" <= t[0] <= "\u9fff" for t in q_all_toks)
        for t in q_all_toks:
            if t not in postings or idfs.get(t, 0.0) < 2.0:
                continue
            if has_cjk_bigrams and len(t) == 1 and "\u4e00" <= t[0] <= "\u9fff":
                continue
            if len(t) == 1 and not t.isdigit():
                continue
            cand_toks.add(t)

        if len(cand_toks) < 2:
            return []

        top_toks = sorted(cand_toks, key=lambda t: (-idfs.get(t, 0.0), t))[:8]
        psets: list[set[int]] = []
        for t in top_toks:
            idxs = postings[t][0]
            psets.append(set(idxs.tolist() if (_HAS_NUMPY and isinstance(idxs, np.ndarray)) else idxs))

        k = len(top_toks)
        parent = list(range(k))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(k):
            si = psets[i]
            if not si:
                continue
            for j in range(i + 1, k):
                sj = psets[j]
                if not sj:
                    continue
                inter = len(si & sj)
                if inter == 0:
                    continue
                union = len(si) + len(sj) - inter
                if union > 0 and (inter / float(union)) >= 0.15:
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[rj] = ri

        comps: dict[int, list[str]] = defaultdict(list)
        for i, t in enumerate(top_toks):
            comps[_find(i)].append(t)

        if len(comps) < 2:
            return []

        comp_scored = sorted(
            comps.values(),
            key=lambda ts: (-max(idfs.get(t, 0.0) for t in ts), -len(ts), ts[0]),
        )[:max_facets]
        return [" ".join(ts) for ts in comp_scored]

    def retrieve(
        self,
        query: Any,
        bm25f: Any,
        dense_scores: Any,
        turn_sessions: Sequence[str],
        elig_indices: Sequence[int],
        *,
        max_candidates: int = 24,
        exclude_indices: set[int] | None = None,
        max_facets: int = 4,
    ) -> tuple[list[int], dict[int, float], list[str], set[int]]:
        """Score each facet with `bm25f.score_all(facet)` + Stage 1 dense norm and admit round-robin."""
        facets = self.extract_facets(query, bm25f, max_facets=max_facets)
        if len(facets) < 2 or max_candidates <= 0 or not elig_indices:
            return [], {}, facets, set()

        dense_norm = _facet_norm_dense(dense_scores)
        excl = exclude_indices or set()
        per_facet_ranked: list[list[tuple[int, float]]] = []
        facet_score_map: dict[int, float] = {}
        top_keep = max(max_candidates, 32)
        use_np = _HAS_NUMPY and isinstance(dense_norm, np.ndarray)
        elig_set = set(elig_indices) if len(elig_indices) < bm25f.n_docs else None

        for f_text in facets:
            raw_lex = bm25f.score_all(f_text)
            lex_n = _facet_norm_lex_positive(raw_lex)
            scored: list[tuple[int, float]] = []
            if use_np and isinstance(lex_n, np.ndarray):
                pos_idxs = np.flatnonzero(lex_n > 0.0)
                if pos_idxs.size == 0:
                    continue
                if elig_set is not None:
                    pos_list = [int(i) for i in pos_idxs.tolist() if int(i) in elig_set]
                    if not pos_list:
                        continue
                    pos_idxs = np.asarray(pos_list, dtype=np.int32)
                comb = 0.65 * lex_n[pos_idxs] + 0.35 * dense_norm[pos_idxs]
                if pos_idxs.size > top_keep:
                    part = np.argpartition(-comb, top_keep - 1)[:top_keep]
                    sub_idxs = pos_idxs[part].tolist()
                    sub_vals = comb[part].tolist()
                else:
                    sub_idxs = pos_idxs.tolist()
                    sub_vals = comb.tolist()
                pairs = sorted(zip(sub_idxs, sub_vals), key=lambda kv: (-kv[1], kv[0]))
                scored = pairs
                for idx, sc in pairs:
                    if sc > facet_score_map.get(idx, 0.0):
                        facet_score_map[idx] = sc
            else:
                for idx in elig_indices:
                    lv = float(lex_n[idx])
                    if lv <= 0.0:
                        continue
                    sc = 0.65 * lv + 0.35 * float(dense_norm[idx])
                    scored.append((idx, sc))
                    if sc > facet_score_map.get(idx, 0.0):
                        facet_score_map[idx] = sc
                scored.sort(key=lambda kv: (-kv[1], kv[0]))
                scored = scored[:top_keep]
            if scored:
                per_facet_ranked.append(scored)

        if not per_facet_ranked:
            return [], {}, facets, set()

        # [A17] Freeze independent hits BEFORE applying exclude_indices
        indep_hits: set[int] = set()
        for lst in per_facet_ranked:
            for idx, _ in lst[:16]:
                indep_hits.add(idx)

        # Round-robin novel admission across facets, max 1 hit per session per round
        selected: list[int] = []
        selected_set: set[int] = set()
        cursors = [0] * len(per_facet_ranked)
        for _ in range(max_candidates):
            if len(selected) >= max_candidates:
                break
            progressed = False
            round_sessions: set[str] = set()
            for fi, lst in enumerate(per_facet_ranked):
                if len(selected) >= max_candidates:
                    break
                while cursors[fi] < len(lst):
                    cand, _ = lst[cursors[fi]]
                    cursors[fi] += 1
                    if cand in excl or cand in selected_set:
                        continue
                    s = turn_sessions[cand]
                    if s in round_sessions and cursors[fi] < len(lst):
                        continue
                    selected.append(cand)
                    selected_set.add(cand)
                    round_sessions.add(s)
                    progressed = True
                    break
            if not progressed:
                for lst in per_facet_ranked:
                    for cand, _ in lst:
                        if len(selected) >= max_candidates:
                            break
                        if cand not in excl and cand not in selected_set:
                            selected.append(cand)
                            selected_set.add(cand)
                break

        return selected[:max_candidates], facet_score_map, facets, indep_hits


# ---------------------------------------------------------------------------
# Arm 3: Track 4 — Anchor-Anchored Temporal-Forward State-Update Track
# ---------------------------------------------------------------------------

_STATE_UPDATE_CUE_RE = re.compile(
    r"(?:改为|改成|改到|换成|换了|改期|推迟|延后|顺延|提前|取消|作废|不再|停用|放弃|算了|其实|后来|"
    r"最后决定|最新|更新为|已经改|现在用|搬到|离职|分手|结婚|退掉|不做了|改回|不用再|免交|改交|交接|转交|"
    r"\bswitched\s+to\b|\bchanged\s+to\b|\bupdated\s+to\b|\brescheduled\b|\bcancel(?:led|ed)\b|"
    r"\bactually\b|\binstead\b|\bno\s+longer\b|\bmoved\s+to\b|\bdecided\s+to\b|\bquit\b|\bstopped\b|"
    r"\bpostponed\b|\breplaced\b)",
    re.IGNORECASE,
)


@lru_cache(maxsize=65536)
def _has_state_update_cue_cached(u_txt: str, a_txt300: str) -> bool:
    return bool(_STATE_UPDATE_CUE_RE.search(u_txt) or _STATE_UPDATE_CUE_RE.search(a_txt300))


class TemporalForwardUpdateTrackClean:
    """Anchor-anchored temporal-forward state-update track built strictly inside `_VerifiedVisibleSnapshot`.

    Three sub-paths:
      - 4A Entity-Thread Forward (soft-IDF timeline allowing core entities up to max(80, 18% N))
      - 4B Cross-Session High-Sim Forward (`cos(v_c, v_a) >= 0.62`, strictly later & different session)
      - 4C Visible Same-Session Local Window (`p+1, p+2, p-1`, strictly within visible snapshot)
    """

    def __init__(
        self,
        turns: Sequence[Mapping[str, Any]],
        turn_sessions: Sequence[str],
        turn_vecs: Any = None,
        *,
        has_dense_vecs: bool = True,
    ) -> None:
        self.n_docs = len(turns)
        self.turn_sessions = list(turn_sessions)
        self.has_dense_vecs = bool(has_dense_vecs and turn_vecs is not None and self.n_docs > 0)

        spoken_ns: list[int] = []
        upd_cues: list[bool] = []
        df_cnt: Counter[str] = Counter()
        per_turn_ents: list[tuple[str, ...]] = []

        for idx, t in enumerate(turns):
            ns = parse_utc_minute_ns(t.get("spoken_at"))
            spoken_ns.append(int(ns) if ns is not None else idx)
            u_txt = _safe_str(t.get("user"))
            a_txt = _safe_str(t.get("assistant"))[:300]
            upd_cues.append(_has_state_update_cue_cached(u_txt, a_txt))

            ekeys = _extract_turn_entities_with_keys(t)[1]
            per_turn_ents.append(ekeys)
            df_cnt.update(ekeys)

        self.turn_spoken_ns: tuple[int, ...] = tuple(spoken_ns)
        self.has_update_cue: tuple[bool, ...] = tuple(upd_cues)

        # Soft-IDF entity inverted timeline (retains personal core entities up to max(80, 18% N))
        max_df_fwd = max(80, int(0.18 * self.n_docs))
        valid_fwd = {e for e, c in df_cnt.items() if 2 <= c <= max_df_fwd}
        raw_ent_turns: dict[str, list[int]] = {}
        for idx, ekeys in enumerate(per_turn_ents):
            for e in ekeys:
                if e in valid_fwd:
                    lst = raw_ent_turns.get(e)
                    if lst is None:
                        raw_ent_turns[e] = [idx]
                    else:
                        lst.append(idx)

        is_monotonic = all(spoken_ns[i] <= spoken_ns[i + 1] for i in range(self.n_docs - 1))
        self.ent_timeline: dict[str, list[int]] = {}
        self._ent_keys_cache: dict[str, list[tuple[int, int]]] = {}
        self.ent_idf: dict[str, float] = {}
        n_docs = self.n_docs
        _log = math.log
        for e, idxs in raw_ent_turns.items():
            df = len(idxs)
            ordered = idxs if is_monotonic else sorted(idxs, key=lambda i: (spoken_ns[i], i))
            self.ent_timeline[e] = ordered
            self.ent_idf[e] = _log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

        self._per_turn_raw_ents: list[tuple[str, ...]] = per_turn_ents
        self._turn_ents_cache: dict[int, tuple[str, ...]] = {}

        # Chronological visible-only session index
        sess_map: dict[str, list[int]] = defaultdict(list)
        for idx, s in enumerate(self.turn_sessions):
            sess_map[s].append(idx)
        self.sess_turns: dict[str, list[int]] = {}
        self.turn_pos_in_sess: list[int] = [0] * self.n_docs
        for s, idxs in sess_map.items():
            ordered = idxs if is_monotonic else sorted(idxs, key=lambda i: (spoken_ns[i], i))
            self.sess_turns[s] = ordered
            for pos, idx in enumerate(ordered):
                self.turn_pos_in_sess[idx] = pos

        # Pre-normalized float32 unit vectors for fast, low-bandwidth CPU BLAS dot products in 4A & 4B
        self._unit_vecs: Any = None
        if self.has_dense_vecs:
            if _HAS_NUMPY and isinstance(turn_vecs, np.ndarray) and turn_vecs.ndim == 2 and turn_vecs.shape[0] == self.n_docs:
                tv32 = np.asarray(turn_vecs, dtype=np.float32)
                norms = np.linalg.norm(tv32, axis=1, keepdims=True)
                self._unit_vecs = np.divide(
                    tv32,
                    np.where(norms > 1e-9, norms, 1.0).astype(np.float32),
                    dtype=np.float32,
                )
                self._unit_vecs = np.where(norms > 1e-9, self._unit_vecs, np.float32(0.0))
            elif not _HAS_NUMPY and turn_vecs is not None:
                self._unit_vecs = [_py_unit_vec(v) for v in turn_vecs]

    def _get_ent_keys(self, e: str) -> list[tuple[int, int]]:
        keys = self._ent_keys_cache.get(e)
        if keys is None:
            spoken_ns = self.turn_spoken_ns
            keys = [(spoken_ns[i], i) for i in self.ent_timeline[e]]
            self._ent_keys_cache[e] = keys
        return keys

    def _get_turn_ents(self, idx: int) -> tuple[str, ...]:
        cached = self._turn_ents_cache.get(idx)
        if cached is None:
            ent_idf = self.ent_idf
            kept = [e for e in self._per_turn_raw_ents[idx] if e in ent_idf]
            kept.sort(key=lambda e: (-ent_idf[e], e))
            cached = tuple(kept[:12])
            self._turn_ents_cache[idx] = cached
        return cached

    def _cos_pair(self, i: int, j: int) -> float:
        if self._unit_vecs is None:
            return 0.0
        if _HAS_NUMPY and isinstance(self._unit_vecs, np.ndarray):
            v = float(np.dot(self._unit_vecs[i], self._unit_vecs[j]))
            return v if math.isfinite(v) else 0.0
        v = _py_dot(self._unit_vecs[i], self._unit_vecs[j])
        return v if math.isfinite(v) else 0.0

    def retrieve(
        self,
        query: Any,
        stage1_order: Sequence[int],
        base_rel: Any,
        *,
        max_candidates: int = 14,
        exclude_indices: set[int] | None = None,
        cos_thresh: float = 0.62,
        max_anchors: int = 10,
        max_per_session: int = 2,
    ) -> tuple[list[int], dict[int, float], set[int]]:
        """Run 4A + 4B + 4C forward state-update rescue with strict session cap and A17 tracking."""
        if self.n_docs < 2 or max_candidates <= 0 or not stage1_order:
            return [], {}, set()

        excl = exclude_indices or set()

        # Select up to K_a=10 session-diverse anchors (max 2 per session, base_rel > 0)
        anchors: list[int] = []
        a_sess_cnt: dict[str, int] = {}
        for idx in stage1_order:
            if float(base_rel[idx]) <= 0.0:
                continue
            s = self.turn_sessions[idx]
            if a_sess_cnt.get(s, 0) >= 2:
                continue
            anchors.append(idx)
            a_sess_cnt[s] = a_sess_cnt.get(s, 0) + 1
            if len(anchors) >= max_anchors:
                break
        if not anchors:
            return [], {}, set()

        # Budgets: 60% 4A, 20% 4B, 20% 4C
        b_4a = max(1, int(round(0.60 * max_candidates)))
        b_4b = max(1, int(round(0.20 * max_candidates))) if self._unit_vecs is not None else 0
        b_4c = max(0, max_candidates - b_4a - b_4b)

        # Sub-Path 4A: Entity-Thread Forward Jump
        q_ents = [e for e in _extract_query_entities(query) if e in self.ent_idf]
        scores_4a: dict[int, float] = {}
        for a in anchors:
            a_key = (self.turn_spoken_ns[a], a)
            cand_ents = list(self._get_turn_ents(a))
            if q_ents:
                seen_e = set(cand_ents)
                for qe in q_ents:
                    if qe not in seen_e:
                        cand_ents.append(qe)
                        seen_e.add(qe)
                cand_ents.sort(key=lambda e: (-self.ent_idf[e], e))
                cand_ents = cand_ents[:12]

            for e in cand_ents:
                keys = self._get_ent_keys(e)
                pos = bisect_right(keys, a_key)
                if pos >= len(keys):
                    continue
                tl = self.ent_timeline[e]
                later = tl[pos:]
                latest_idx = later[-1]
                idf = self.ent_idf[e]

                inspect_set: set[int] = set(later[-2:])
                upd_found = 0
                for c in reversed(later):
                    if self.has_update_cue[c]:
                        inspect_set.add(c)
                        upd_found += 1
                        if upd_found >= 4:
                            break

                for c in inspect_set:
                    upd_w = 0.35 if self.has_update_cue[c] else 0.0
                    cos_w = 0.20 * max(0.0, self._cos_pair(c, a))
                    lat_mult = 1.25 if c == latest_idx else 1.0
                    sc = idf * (0.45 + upd_w + cos_w) * lat_mult
                    if sc > scores_4a.get(c, 0.0):
                        scores_4a[c] = sc

        ranked_4a = sorted(scores_4a.items(), key=lambda kv: (-kv[1], kv[0]))

        # Sub-Path 4B: Cross-Session High-Sim Forward Jump
        scores_4b: dict[int, float] = {}
        a5 = anchors[:5]
        if b_4b > 0 and self._unit_vecs is not None and a5:
            if _HAS_NUMPY and isinstance(self._unit_vecs, np.ndarray):
                sim_mat = self._unit_vecs @ self._unit_vecs[a5].T
                for col, a in enumerate(a5):
                    a_ns = self.turn_spoken_ns[a]
                    a_sess = self.turn_sessions[a]
                    col_sims = sim_mat[:, col]
                    hi_idxs = np.flatnonzero(col_sims >= cos_thresh)
                    if hi_idxs.size == 0:
                        continue
                    later_diff: list[tuple[int, int, float]] = []
                    for c in hi_idxs.tolist():
                        if self.turn_spoken_ns[c] > a_ns and self.turn_sessions[c] != a_sess:
                            later_diff.append((self.turn_spoken_ns[c], c, float(col_sims[c])))
                    if not later_diff:
                        continue
                    later_diff.sort(key=lambda x: (x[0], x[1]))
                    latest2 = {x[1] for x in later_diff[-2:]}
                    for _, c, sim_v in later_diff:
                        if self.has_update_cue[c] or c in latest2:
                            sc = sim_v * (1.25 if self.has_update_cue[c] else 1.0)
                            if sc > scores_4b.get(c, 0.0):
                                scores_4b[c] = sc
            else:
                for a in a5:
                    a_ns = self.turn_spoken_ns[a]
                    a_sess = self.turn_sessions[a]
                    later_diff_py: list[tuple[int, int, float]] = []
                    for c in range(self.n_docs):
                        if self.turn_spoken_ns[c] > a_ns and self.turn_sessions[c] != a_sess:
                            sim_v = self._cos_pair(c, a)
                            if sim_v >= cos_thresh:
                                later_diff_py.append((self.turn_spoken_ns[c], c, sim_v))
                    if not later_diff_py:
                        continue
                    later_diff_py.sort(key=lambda x: (x[0], x[1]))
                    latest2 = {x[1] for x in later_diff_py[-2:]}
                    for _, c, sim_v in later_diff_py:
                        if self.has_update_cue[c] or c in latest2:
                            sc = sim_v * (1.25 if self.has_update_cue[c] else 1.0)
                            if sc > scores_4b.get(c, 0.0):
                                scores_4b[c] = sc

        ranked_4b = sorted(scores_4b.items(), key=lambda kv: (-kv[1], kv[0]))

        # Sub-Path 4C: Visible Same-Session Local Window (p+1, p+2, p-1)
        scores_4c: dict[int, float] = {}
        for a in a5:
            s = self.turn_sessions[a]
            st = self.sess_turns[s]
            p = self.turn_pos_in_sess[a]
            rel_w = 0.5 + 0.5 * max(0.0, min(1.0, float(base_rel[a])))
            for delta, base_w in ((1, 1.0), (2, 0.75), (-1, 0.60)):
                np_idx = p + delta
                if 0 <= np_idx < len(st):
                    c = st[np_idx]
                    sc = base_w * rel_w * (1.30 if self.has_update_cue[c] else 1.0)
                    if sc > scores_4c.get(c, 0.0):
                        scores_4c[c] = sc

        ranked_4c = sorted(scores_4c.items(), key=lambda kv: (-kv[1], kv[0]))

        combined_scores: dict[int, float] = {}
        for m in (scores_4a, scores_4b, scores_4c):
            for c, v in m.items():
                if v > combined_scores.get(c, 0.0):
                    combined_scores[c] = v

        # [A17] Freeze independent hits BEFORE exclude_indices
        indep_hits: set[int] = set()
        for lst, cap in ((ranked_4a, b_4a * 2), (ranked_4b, max(4, b_4b * 2)), (ranked_4c, max(4, b_4c * 2))):
            for c, _ in lst[:cap]:
                indep_hits.add(c)

        selected: list[int] = []
        selected_set: set[int] = set()
        sess_admit_cnt: dict[str, int] = {}

        def _claim(ranked: list[tuple[int, float]], budget: int) -> None:
            taken = 0
            for c, _ in ranked:
                if taken >= budget or len(selected) >= max_candidates:
                    break
                if c in excl or c in selected_set:
                    continue
                s = self.turn_sessions[c]
                if sess_admit_cnt.get(s, 0) >= max_per_session:
                    continue
                selected.append(c)
                selected_set.add(c)
                sess_admit_cnt[s] = sess_admit_cnt.get(s, 0) + 1
                taken += 1

        _claim(ranked_4a, b_4a)
        _claim(ranked_4b, b_4b)
        _claim(ranked_4c, b_4c)

        if len(selected) < max_candidates:
            _claim(ranked_4a, max_candidates - len(selected))
        if len(selected) < max_candidates:
            _claim(ranked_4b, max_candidates - len(selected))
        if len(selected) < max_candidates:
            _claim(ranked_4c, max_candidates - len(selected))

        return selected[:max_candidates], combined_scores, indep_hits


# ---------------------------------------------------------------------------
# Arm 4a Helpers: Opt-in R4 Zero-Drift Guardrail (`STENO_35_R4_GUARD=1`)
# ---------------------------------------------------------------------------


def _normalize_with_ref_slice(vals: Sequence[float], ref_k: int) -> list[float]:
    """Exact `frexp`/`ldexp` unit-max scaling anchored strictly on `vals[:ref_k]`."""
    n = len(vals)
    if n == 0:
        return []
    ref = vals[:ref_k] if (0 < ref_k < n) else vals
    scale = max(abs(v) for v in ref)
    if scale <= 0.0 or not math.isfinite(scale):
        scale = max(abs(v) for v in vals)
        if scale <= 0.0 or not math.isfinite(scale):
            return [0.0] * n
        ref = vals
    _, exp = math.frexp(scale)
    shifted_ref = [math.ldexp(v, -exp) for v in ref]
    s_max = max(abs(x) for x in shifted_ref)
    if s_max <= 0.0 or not math.isfinite(s_max):
        return [0.0] * n
    return [math.ldexp(v, -exp) / s_max for v in vals]


def _damped_z_with_ref_slice(
    vals: Sequence[float],
    ref_k: int,
    *,
    eps: float,
    z_lo: float,
    z_hi: float,
) -> list[float]:
    """Smooth-damped z-score whose mean/std are computed strictly on `vals[:ref_k]`."""
    n = len(vals)
    if n < 2:
        return [0.0] * n
    ref = vals[:ref_k] if (0 < ref_k < n) else vals
    if len(ref) < 2:
        ref = vals
    v_max = max(ref)
    v_min = min(ref)
    if v_max == v_min or not (math.isfinite(v_max) and math.isfinite(v_min)):
        return [0.0] * n
    mean = sum(ref) / len(ref)
    var = sum((x - mean) ** 2 for x in ref) / len(ref)
    std = math.sqrt(max(0.0, var) + eps * eps)
    return [max(z_lo, min(z_hi, (x - mean) / std)) for x in vals]
