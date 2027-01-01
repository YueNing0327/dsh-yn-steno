#!/usr/bin/env python3
"""Steno 3.5.4 Unified 5-Track Orthogonal Recall Index v2 (`STENO_354_UNIFIED_INDEX=0|1`).

Strictly opt-in (default OFF = 0) with 100% zero-diff compatibility when disabled.

Implements RFC v2 §2:
  - 5 Orthogonal Main Tracks with exact closed-form quota accounting (`@120 / @180 / @240`):
      * T1 `dense_sem`: 0.6B frozen cosine + fixed Stage-1 Top-64/80 pure-dialogue 2-step
        log-domain Sinkhorn `sem_rsa` (`tau=0.08`, 0 params, `<8 ms/q`), emitting
        `sem_rsa_score`, `sem_rsa_z`, `sem_rsa_lift`, `in_rsa_top80`.
      * T2 `lex_bm25f`: Non-overlapping dual assistant window (`<1500` full coverage,
        `>=1500` front 900 + back 600 disjoint) + cached `asst_head_tf / asst_tail_tf /
        asst_tail_nums`, sharing static Layer-1 tokenization caches.
      * T3 `entity_event_2hop`: Dual-track DF (plain Chinese/lexical `df/N<=0.08, df<=30`
        with colloquial verb filter; strong proper/code/v4 anchors `df/N<=0.25, df<=120`;
        small-corpus floor `max(6, ...)`) + out-edge Top-24 truncation + `df^-0.85` decay;
        v4 `ev`/`ot` act strictly as virtual edges linking verified REAL dialogue turns
        (strictly validating `publish_seq <= cutoff_turn`, `max(ot) <= cutoff_turn`, unique
        `(session_id, orig_turn)` mapping; unsigned notes NEVER enter the graph as nodes).
      * T4 `temporal_due`: 4A preserves `has_ordering_cue` (`<=10` seats) and elastic
        explicit-date quota (`@120: 24 / @180: 42 / @240: 64`, ablatable `36/64/101`);
        4B (`due_day`) runs through L0->L2/L3 bypass reserved slots outside the 240 pool.
      * T5 `session_ctx`: Single canonical `SessionAuxData` shared with `SessionBroadTrackClean`
        (zero duplicate centroid computation); sub-tracks (`recency_tail K=2`, `ctx_episode`,
        purified `episode_spine`, high-entropy `>=0.97` or explicit-summary `session_broad <= 6`)
        individually accounted, casting at most 1 consensus vote for the entire T5 family.
  - Exact quota closure: `sum(track_counts.values()) == len(candidates) == min(target_pool, n_vis)`,
    100% unused auxiliary seats returned to Core-2 (`T1+T2`), plus `drop_tracks` ablation
    supporting Equal-Seat Core-2 and true drop-and-refill ablation.
  - Three-layer safe cache (Layer 1 static content-addressed parse / Layer 2 authorized
    snapshot with v4 fields & `cutoff_turn` in state signature / Layer 3 derived index with
    safe prefix-append reuse and automatic full-rebuild fallback, `<1e-12` parity).
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
import math
import numbers
from threading import Lock
import time
from types import MappingProxyType
from typing import Any

from ._frontier_tracks import (
    SessionAuxData,
    SnapshotEpisodeAux,
    _norm_pos_z,
    _norm_z_clip,
    extract_temporal_anchors_rc2,
    retrieve_episode_cluster_rc2,
    retrieve_explicit_temporal_rc2,
    retrieve_session_spine,
    score_local_episode_ctx,
    score_sessions_hierarchical,
)
from ._p0b1_tracks import (
    adaptive_pool_size,
    get_frontier_recency_k,
    weighted_interleave_union_capped,
)
from ._recall_temporal import (
    BROAD_SUMMARY_RE,
    _has_explicit_negated_cue,
    has_broad_summary_cue,
    has_ordering_cue,
    has_temporal_cue,
)
from ._recall_tracks import (
    FieldedBM25FClean,
    SessionBroadTrackClean,
    TemporalAnchorTrackClean,
    _split_nonoverlap_asst_windows,
)
from ._recall_utils import (
    CHAT_GENERIC_STOP,
    _CAMEL_OR_CODE_RE,
    _CAP_ENTITY_RE,
    _FIELD_MISSING,
    _HAS_NUMPY,
    _NUM_UNIT_RE,
    _QUOTED_RE,
    _SNAPSHOT_STATE_FIELDS,
    _deep_freeze,
    _is_cjk_stop_token,
    _parse_utc_date,
    _py_dot,
    _py_unit_vec,
    _resolve_steno_35_env,
    _safe_float,
    _safe_str,
    _sanitize_vec_1d,
    _sanitize_vec_2d,
    _snapshot_field_sig,
    _tokenize_lexical_cached,
    _validate_now_str_strict,
    _validate_q_vec_1d_standalone,
    _validate_turn_vecs_2d,
    _validate_turns_sequence,
    _vec_dim,
    compute_turn_content_fingerprint,
    explain_turn_ineligibility,
    np,
    parse_ascii_int_id,
    parse_exact_utc_ns,
    parse_utc_minute_ns,
    tokenize_lexical,
)
from .multipath_recall import (
    MultiPathCandidate,
    MultiPathRecallIndexClean,
    MultiPathResult,
    TrustedTokCache,
    _mint_trusted_tok_cache,
    _sent_sets_for_texts_cached,
    _token_rows,
)

ENV_UNIFIED_INDEX = "STENO_354_UNIFIED_INDEX"
ENV_DROP_TRACKS = "STENO_354_DROP_TRACKS"
ENV_TEMP_QUOTA_240 = "STENO_354_TEMP_QUOTA_240"
ENV_T5_QUOTA_240 = "STENO_354_T5_QUOTA_240"
ENV_RSA_SLOT_ENABLED = "STENO_354_RSA_SLOT"
ENV_RSA_SLOT_DEDUP_L1 = "STENO_354_RSA_SLOT_DEDUP_L1"
ENV_UNIFIED_MV_SIDECAR = "STENO_354_UNIFIED_MV_SIDECAR"

_TRUTHY = frozenset({"1", "true", "on", "yes"})

# Extended snapshot signature fields including v4 event/due/cutoff metadata (RFC v2 P0-3)
_UNIFIED_STATE_FIELDS: tuple[str, ...] = _SNAPSHOT_STATE_FIELDS + (
    "ev",
    "v4_ev",
    "ot",
    "due",
    "fc",
    "publish_seq",
    "origin_turn",
    "source_turn",
    "turn",
    "orig_turn",
    "_note_body",
    "is_daily_index",
    "schema_version",
)

MAX_V4_EV_VIRTUAL_DEGREE = 12

# Bilingual generic high-frequency word filter (Chinese colloquial verbs/fillers + English generic nouns/verbs)
_BILINGUAL_GENERIC_FILTER: frozenset[str] = frozenset(
    {
        # Chinese colloquial verbs & conversational fillers
        "觉得", "知道", "看到", "想要", "打算", "准备", "开始", "结束", "喜欢", "希望",
        "告诉", "记得", "忘记", "听说", "好像", "感觉", "发现", "认为", "以为", "应该",
        "需要", "说话", "聊天", "讨论", "帮忙", "看看", "问问", "想想", "试试", "弄好",
        "搞定", "过来", "过去", "回来", "出去", "进去", "起来", "下来", "出来",
        "东西", "事情", "问题", "方法", "时候", "地方", "今天", "明天", "昨天", "最近",
        "刚才", "一直", "一起", "一下", "一点", "自己", "我们", "你们", "他们", "大家",
        "怎么", "什么", "为什么", "可以", "不能", "没有", "已经", "还是", "或者", "因为",
        "所以", "如果", "但是", "不过", "虽然", "而且", "然后", "其实", "可能", "大概",
        "确认", "提醒", "安排", "计划", "记录", "联系", "处理", "解决", "完成", "继续",
        "进行", "使用", "了解", "关注", "考虑", "选择", "建议", "推荐", "参加", "举行",
        # English generic high-frequency nouns/verbs that cause hub explosion in plain 2-hop
        "project", "projects", "week", "weeks", "month", "months", "year", "years",
        "day", "days", "code", "codes", "coding", "thing", "things", "time", "times",
        "work", "works", "working", "worked", "plan", "plans", "planning", "task", "tasks",
        "item", "items", "file", "files", "data", "info", "list", "update", "updates",
        "updated", "change", "changes", "changed", "check", "checked", "make", "made",
        "need", "needs", "needed", "want", "wants", "wanted", "know", "knew", "think",
        "thought", "look", "looked", "help", "helped", "talk", "talked", "tell", "told",
        "ask", "asked", "give", "gave", "take", "took", "come", "came", "going", "went",
        "done", "today", "tomorrow", "yesterday", "later", "soon", "still", "also",
        "just", "really", "actually", "maybe", "sure", "okay", "thanks", "please",
        "hello", "great", "good", "nice", "issue", "issues", "problem", "problems",
        "idea", "ideas", "note", "notes", "meeting", "meetings", "session", "sessions",
        "chat", "user", "assistant", "system", "report", "reports", "status", "summary",
        "review", "detail", "details", "record", "records", "entry", "entries", "turn",
        "line", "text", "page", "part", "step", "point", "place", "home", "life",
        "people", "person", "friend", "friends", "family", "team", "group", "company",
        "office", "email", "call", "send", "sent", "read", "write", "wrote", "start",
        "started", "finish", "finished", "keep", "kept", "move", "moved", "try", "tried",
        "use", "used", "using", "version", "order", "number", "name", "type", "level",
    }
)
_COLLOQUIAL_VERB_FILTER = _BILINGUAL_GENERIC_FILTER


def is_unified_index_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True iff `STENO_354_UNIFIED_INDEX` is explicitly enabled (default False)."""
    src = _resolve_steno_35_env(env)
    return str(src.get(ENV_UNIFIED_INDEX, "0")).strip().lower() in _TRUTHY


def is_unified_mv_sidecar_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True iff Track 3A `STENO_354_UNIFIED_MV_SIDECAR` is explicitly enabled (default False)."""
    src = _resolve_steno_35_env(env)
    return str(src.get(ENV_UNIFIED_MV_SIDECAR, "0")).strip().lower() in _TRUTHY


def _normalize_drop_tracks(raw: Sequence[str] | frozenset[str] | set[str] | str | None) -> frozenset[str]:
    if raw is None:
        return frozenset()
    if isinstance(raw, str):
        items = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    else:
        items = [str(tok).strip().lower() for tok in raw if str(tok).strip()]
    out: set[str] = set()
    for tok in items:
        if tok in ("t1", "dense", "dense_sem"):
            out.add("dense_sem")
        elif tok in ("rsa", "sem_rsa"):
            out.add("sem_rsa")
        elif tok in ("t2", "lex", "bm25", "bm25f", "lex_bm25f"):
            out.add("lex_bm25f")
        elif tok in ("t3", "2hop", "graph_2hop", "entity_event_2hop"):
            out.add("entity_event_2hop")
        elif tok in ("v4_ev", "v4_virtual_edge", "v4_edge"):
            out.add("v4_virtual_edge")
        elif tok in ("t4", "t4a", "temporal", "temporal_due"):
            out.add("temporal_due")
        elif tok in ("ordering", "ordering_cue"):
            out.add("ordering_cue")
        elif tok in ("explicit_time", "explicit_temp"):
            out.add("explicit_time")
        elif tok in ("t5", "session_ctx"):
            out.add("session_ctx")
        elif tok in ("recency", "recency_tail"):
            out.add("recency_tail")
        elif tok in ("ctx", "ctx_episode"):
            out.add("ctx_episode")
        elif tok in ("episode", "episode_cluster", "sess_spine", "episode_spine"):
            out.add("episode_spine")
        elif tok in ("broad", "session_broad"):
            out.add("session_broad")
        else:
            out.add(tok)
    return frozenset(out)


def get_drop_tracks_from_env(env: Mapping[str, str] | None = None) -> frozenset[str]:
    src = _resolve_steno_35_env(env)
    return _normalize_drop_tracks(src.get(ENV_DROP_TRACKS, ""))


def get_unified_temp_quota_240(env: Mapping[str, str] | None = None) -> int:
    src = _resolve_steno_35_env(env)
    raw = src.get(ENV_TEMP_QUOTA_240)
    if raw is None or not str(raw).strip():
        return 64
    try:
        return max(0, min(120, int(str(raw).strip())))
    except ValueError:
        return 64


def get_unified_t5_quota_240(env: Mapping[str, str] | None = None) -> int:
    src = _resolve_steno_35_env(env)
    raw = src.get(ENV_T5_QUOTA_240)
    if raw is None or not str(raw).strip():
        return 36
    try:
        return max(0, min(80, int(str(raw).strip())))
    except ValueError:
        return 36


@dataclass(frozen=True)
class UnifiedRecallConfig:
    """Frozen configuration for Unified 5-Track Orthogonal Recall Index v2."""

    max_pool: int | None = None
    drop_tracks: frozenset[str] = frozenset()
    explicit_temp_quota_240: int | None = None
    t5_quota_240: int | None = None
    recency_k: int | None = None
    rsa_top_k: int = 80
    rsa_tau: float = 0.08
    rsa_iters: int = 2
    broad_entropy_threshold: float = 0.97
    broad_max_seats: int = 6
    ordering_cue_max_seats: int = 10
    seed_top_k: int = 10
    ppr_steps: int = 2
    ppr_alpha: float = 0.25
    out_edge_cap: int = 24
    max_v4_ev_degree: int = MAX_V4_EV_VIRTUAL_DEGREE
    degree_gamma: float = 0.85
    asst_head_cap: int = 900
    asst_tail_cap: int = 600
    dedup_l1_rsa_weight: bool = False
    enable_mv_sidecar: bool = False
    mv_sidecar_quota_pct: float = 0.10
    mv_sidecar_max_seats: int = 24

    def __post_init__(self) -> None:
        object.__setattr__(self, "drop_tracks", _normalize_drop_tracks(self.drop_tracks))

    @classmethod
    def for_pool(cls, max_pool: int, **overrides: Any) -> "UnifiedRecallConfig":
        return cls(max_pool=int(max_pool), **overrides)

    def resolved_drop_tracks(self, env: Mapping[str, str] | None = None) -> frozenset[str]:
        return self.drop_tracks | get_drop_tracks_from_env(env)

    def resolved_dedup_l1_rsa_weight(self, env: Mapping[str, str] | None = None) -> bool:
        if self.dedup_l1_rsa_weight:
            return True
        src = _resolve_steno_35_env(env)
        slot_on = str(src.get(ENV_RSA_SLOT_ENABLED, "0")).strip().lower() in _TRUTHY
        if not slot_on:
            return False
        dedup_val = str(src.get(ENV_RSA_SLOT_DEDUP_L1, "1")).strip().lower()
        return dedup_val in _TRUTHY

    def resolved_temp_quota_240(self, env: Mapping[str, str] | None = None) -> int:
        if self.explicit_temp_quota_240 is not None:
            return max(0, min(120, int(self.explicit_temp_quota_240)))
        return get_unified_temp_quota_240(env)

    def resolved_t5_quota_240(self, env: Mapping[str, str] | None = None) -> int:
        if self.t5_quota_240 is not None:
            return max(0, min(80, int(self.t5_quota_240)))
        return get_unified_t5_quota_240(env)

    def resolved_recency_k(self, env: Mapping[str, str] | None = None) -> int:
        if self.recency_k is not None:
            return max(0, min(16, int(self.recency_k)))
        return get_frontier_recency_k(env)


# ---------------------------------------------------------------------------
# Exact Closed-Form Quota Allocator (`@120 / @180 / @240`)
# ---------------------------------------------------------------------------


def compute_unified_quotas(
    target_pool: int,
    max_pool: int,
    *,
    has_explicit_q_time: bool,
    has_ordering_cue: bool,
    has_broad_eligible: bool,
    dense_temporal_match: bool = False,
    drop_tracks: frozenset[str] = frozenset(),
    explicit_temp_quota_240: int = 64,
    t5_quota_240: int = 36,
    recency_k: int = 2,
    ordering_cue_max_seats: int = 10,
    broad_max_seats: int = 6,
) -> dict[str, int]:
    """Compute exact closed-form 5-track quotas strictly summing to `max_pool`.

    Guarantees:
      - `core_base_cap + t3 + t4a + t5 == max_pool` ALWAYS (zero dangling seats).
      - Every T5 sub-track cap (`recency_tail`, `ctx_episode`, `episode_spine`, `session_broad`)
        sums to `<= t5` (zero sub-cap > parent-cap violations).
      - Any track in `drop_tracks` receives 0 seats and 100% of its seats return to `core_base_cap`.
      - Under default settings, Core-2 (`T1+T2`) holds `>= ceil(0.55 * max_pool)`.
    """
    eff_max = max(0, int(max_pool))
    if eff_max == 0:
        return {
            "core_base_cap": 0,
            "t3": 0,
            "t4a": 0,
            "t5": 0,
            "recency_tail": 0,
            "ctx_episode": 0,
            "episode_spine": 0,
            "session_broad": 0,
        }

    dropped = _normalize_drop_tracks(drop_tracks)
    tp = max(1, int(target_pool))
    exp_q240 = max(0, min(120, int(explicit_temp_quota_240)))
    t5_q240 = max(0, min(80, int(t5_quota_240)))
    ord_cap = max(0, int(ordering_cue_max_seats))
    broad_cap = max(0, int(broad_max_seats))
    rec_k = max(0, int(recency_k))

    if has_explicit_q_time:
        if tp >= 240:
            if dense_temporal_match and exp_q240 == 64:
                # Density-aware elastic temporal borrow when >=120 turns fall inside the explicit
                # temporal window (e.g. full-month/year query on a multi-thousand-turn log):
                # 10 (T3) + 88 (T4A) + 46 (T5) = 144 -> Core-2 = 96 (40%, ~1.66x RC2's 58).
                q_t3 = 10
                q_t4a = 88
                q_t5 = min(46, max(t5_q240, 46) if t5_q240 >= 32 else t5_q240)
            else:
                q_t3 = 20
                q_t4a = exp_q240
                # Standard explicit-time @240: 20 + 64 + 24 = 108 -> Core-2 = 132 (exact 55% floor)
                default_t5 = 24 if exp_q240 == 64 else 26
                q_t5 = min(default_t5, t5_q240)
        elif tp >= 180:
            q_t3 = 12 if dense_temporal_match else 16
            q_t4a = 52 if dense_temporal_match else 42
            q_t5 = min(26 if dense_temporal_match else 18, t5_q240)
        elif tp >= 120:
            q_t3 = 8 if dense_temporal_match else 10
            q_t4a = 28 if dense_temporal_match else 24
            q_t5 = min(16 if dense_temporal_match else 12, t5_q240)
        else:
            scale = tp / 120.0
            q_t3 = int(round(10 * scale))
            q_t4a = int(round(24 * scale))
            q_t5 = int(round(12 * scale))
    else:
        if tp >= 240:
            q_t3 = 20
            q_t4a = ord_cap if has_ordering_cue else 0
            q_t5 = t5_q240
        elif tp >= 180:
            q_t3 = 18
            q_t4a = ord_cap if has_ordering_cue else 0
            q_t5 = min(34, t5_q240)
        elif tp >= 120:
            q_t3 = 14
            q_t4a = ord_cap if has_ordering_cue else 0
            q_t5 = min(22, t5_q240)
        else:
            scale = tp / 120.0
            q_t3 = int(round(14 * scale))
            q_t4a = int(round(ord_cap * scale)) if has_ordering_cue else 0
            q_t5 = int(round(22 * scale))

    # Apply drop_tracks ablations (100% returned to Core-2)
    if "entity_event_2hop" in dropped:
        q_t3 = 0
    if "temporal_due" in dropped:
        q_t4a = 0
    elif has_explicit_q_time and "explicit_time" in dropped:
        q_t4a = ord_cap if (has_ordering_cue and "ordering_cue" not in dropped) else 0
    elif (not has_explicit_q_time) and "ordering_cue" in dropped:
        q_t4a = 0
    if "session_ctx" in dropped:
        q_t5 = 0

    # If all T5 sub-tracks are individually dropped, collapse T5 to 0
    if (
        "recency_tail" in dropped
        and "ctx_episode" in dropped
        and "episode_spine" in dropped
        and "session_broad" in dropped
    ):
        q_t5 = 0

    # Enforce Core-2 >= 55% floor on standard queries; allow elastic temporal borrow when explicit
    # query time anchors match a dense temporal window (>=120 turns) or explicit >64 ablation at @240.
    allow_wide_temp_ablation = bool(has_explicit_q_time and tp >= 240 and exp_q240 > 64 and eff_max >= 240)
    if allow_wide_temp_ablation:
        min_core = max(1, eff_max - (q_t3 + q_t4a + q_t5))
    elif has_explicit_q_time and dense_temporal_match and tp >= 240:
        min_core = max(1, int(math.ceil(0.40 * eff_max)))
    else:
        min_core = max(1, int(math.ceil(0.55 * eff_max)))
    max_aux = max(0, eff_max - min_core)
    aux_sum = q_t3 + q_t4a + q_t5
    if aux_sum > max_aux and aux_sum > 0:
        ratio = max_aux / float(aux_sum)
        q_t3 = int(math.floor(q_t3 * ratio))
        q_t4a = int(math.floor(q_t4a * ratio))
        q_t5 = int(math.floor(q_t5 * ratio))
        rem_aux = max_aux - (q_t3 + q_t4a + q_t5)
        for key in ("t4a", "t5", "t3"):
            if rem_aux <= 0:
                break
            if key == "t4a" and q_t4a > 0:
                q_t4a += 1
                rem_aux -= 1
            elif key == "t5" and q_t5 > 0:
                q_t5 += 1
                rem_aux -= 1
            elif key == "t3" and q_t3 > 0:
                q_t3 += 1
                rem_aux -= 1

    core_base_cap = eff_max - (q_t3 + q_t4a + q_t5)

    # T5 sub-track quotas strictly bounded by q_t5
    q_rec = 0 if ("recency_tail" in dropped or q_t5 == 0) else min(rec_k, q_t5)
    rem_t5 = max(0, q_t5 - q_rec)
    q_broad = (
        0
        if ("session_broad" in dropped or not has_broad_eligible or rem_t5 == 0)
        else min(broad_cap, rem_t5)
    )
    rem_after_broad = max(0, rem_t5 - q_broad)
    if "ctx_episode" in dropped or rem_after_broad == 0:
        q_ctx = 0
    elif "episode_spine" in dropped:
        q_ctx = rem_after_broad
    else:
        q_ctx = min(min(5, max(2, rem_after_broad // 6)), rem_after_broad)
    q_ep_spine = 0 if ("episode_spine" in dropped) else max(0, rem_after_broad - q_ctx)

    return {
        "core_base_cap": core_base_cap,
        "t3": q_t3,
        "t4a": q_t4a,
        "t5": q_t5,
        "recency_tail": q_rec,
        "ctx_episode": q_ctx,
        "episode_spine": q_ep_spine,
        "session_broad": q_broad,
    }


# ---------------------------------------------------------------------------
# T1 Sub-Module: Fixed Stage-1 Top-64/80 Pure-Dialogue 2-Step Sinkhorn `sem_rsa`
# ---------------------------------------------------------------------------


def compute_sem_rsa(
    q_unit: Any,
    unit_vecs: Any,
    stage1_order: Sequence[int],
    is_note_flags: Sequence[bool],
    is_daily_flags: Sequence[bool],
    *,
    top_k: int = 80,
    tau: float = 0.08,
    iters: int = 2,
) -> tuple[Any, Any, Any, Any, tuple[int, ...]]:
    """Compute 2-step log-domain Sinkhorn pragmatic `sem_rsa` strictly on Stage-1 Top-K pure dialogue.

    Guarantees:
      - Excludes unsigned notes and daily-index records from the competitive set.
      - Fixed competition cardinality `<= top_k` (64/80), completely invariant to `@120/@180/@240`.
      - Zero learned parameters, numerically stable log-domain Sinkhorn (`tau=0.08`), `<8 ms/q`.
      - Returns `(sem_rsa_score, sem_rsa_z, sem_rsa_lift, in_rsa_top80, rsa_indices)`.
    """
    n_docs = len(is_note_flags)
    if _HAS_NUMPY:
        rsa_score = np.zeros(n_docs, dtype=np.float64)
        rsa_z = np.zeros(n_docs, dtype=np.float64)
        rsa_lift = np.zeros(n_docs, dtype=np.float64)
        in_top80 = np.zeros(n_docs, dtype=np.float64)
    else:
        rsa_score = [0.0] * n_docs
        rsa_z = [0.0] * n_docs
        rsa_lift = [0.0] * n_docs
        in_top80 = [0.0] * n_docs

    if n_docs == 0 or unit_vecs is None or q_unit is None or top_k <= 0 or tau <= 0.0:
        return rsa_score, rsa_z, rsa_lift, in_top80, ()

    rsa_idxs: list[int] = []
    for loc in stage1_order:
        if is_note_flags[loc] or is_daily_flags[loc]:
            continue
        rsa_idxs.append(loc)
        if len(rsa_idxs) >= top_k:
            break

    m = len(rsa_idxs)
    if m < 2:
        if m == 1:
            in_top80[rsa_idxs[0]] = 1.0
        return rsa_score, rsa_z, rsa_lift, in_top80, tuple(rsa_idxs)

    inv_tau = 1.0 / float(tau)
    if _HAS_NUMPY and isinstance(unit_vecs, np.ndarray):
        q32 = np.asarray(q_unit, dtype=np.float32)
        qn = float(np.linalg.norm(q32))
        if qn <= 1e-9 or not math.isfinite(qn):
            return rsa_score, rsa_z, rsa_lift, in_top80, ()
        q32 = q32 / qn

        idx_arr = np.asarray(rsa_idxs, dtype=np.int32)
        V = unit_vecs[idx_arr]  # (M, D) float32 unit-normalized
        s_q = (V @ q32).astype(np.float64)  # (M,)
        C = (V @ V.T).astype(np.float64)  # (M, M)

        # Augmented competition matrix: row 0 = query, rows 1..M = candidate peers
        L = np.empty((m + 1, m), dtype=np.float64)
        L[0, :] = s_q * inv_tau
        L[1:, :] = C * inv_tau

        for _ in range(max(1, int(iters))):
            # Speaker step (column log-softmax): penalizes generic hubs similar to many peers
            col_max = L.max(axis=0, keepdims=True)
            L -= col_max + np.log(np.sum(np.exp(L - col_max), axis=0, keepdims=True))
            # Listener step (row log-softmax): normalizes query/peer distribution over candidates
            row_max = L.max(axis=1, keepdims=True)
            L -= row_max + np.log(np.sum(np.exp(L - row_max), axis=1, keepdims=True))

        raw_rsa = np.nan_to_num(L[0, :], nan=0.0, posinf=0.0, neginf=0.0)
        mu_r = float(raw_rsa.mean())
        sd_r = float(raw_rsa.std())
        z_r = np.clip((raw_rsa - mu_r) / sd_r, -5.0, 5.0) if sd_r > 1e-9 else np.zeros(m, dtype=np.float64)

        mu_d = float(s_q.mean())
        sd_d = float(s_q.std())
        z_d = np.clip((s_q - mu_d) / sd_d, -5.0, 5.0) if sd_d > 1e-9 else np.zeros(m, dtype=np.float64)
        lift = np.clip(z_r - z_d, -5.0, 5.0)

        rsa_score[idx_arr] = raw_rsa
        rsa_z[idx_arr] = z_r
        rsa_lift[idx_arr] = lift
        in_top80[idx_arr] = 1.0
        return rsa_score, rsa_z, rsa_lift, in_top80, tuple(rsa_idxs)

    # Pure-Python fallback
    q_u = _py_unit_vec([float(x) for x in q_unit])
    V_py = [unit_vecs[i] for i in rsa_idxs]
    s_q_py = [_py_dot(v, q_u) for v in V_py]
    L_py = [[x * inv_tau for x in s_q_py]]
    for i in range(m):
        vi = V_py[i]
        L_py.append([_py_dot(vi, V_py[j]) * inv_tau for j in range(m)])

    for _ in range(max(1, int(iters))):
        for j in range(m):
            cm = max(L_py[r][j] for r in range(m + 1))
            lse = cm + math.log(sum(math.exp(L_py[r][j] - cm) for r in range(m + 1)))
            for r in range(m + 1):
                L_py[r][j] -= lse
        for r in range(m + 1):
            rm = max(L_py[r])
            lse = rm + math.log(sum(math.exp(L_py[r][j] - rm) for j in range(m)))
            for j in range(m):
                L_py[r][j] -= lse

    raw_py = L_py[0]
    mu_r = sum(raw_py) / m
    sd_r = math.sqrt(sum((x - mu_r) ** 2 for x in raw_py) / m)
    mu_d = sum(s_q_py) / m
    sd_d = math.sqrt(sum((x - mu_d) ** 2 for x in s_q_py) / m)
    for k_i, loc in enumerate(rsa_idxs):
        zr = max(-5.0, min(5.0, (raw_py[k_i] - mu_r) / sd_r)) if sd_r > 1e-9 else 0.0
        zd = max(-5.0, min(5.0, (s_q_py[k_i] - mu_d) / sd_d)) if sd_d > 1e-9 else 0.0
        rsa_score[loc] = raw_py[k_i]
        rsa_z[loc] = zr
        rsa_lift[loc] = max(-5.0, min(5.0, zr - zd))
        in_top80[loc] = 1.0
    return rsa_score, rsa_z, rsa_lift, in_top80, tuple(rsa_idxs)


# ---------------------------------------------------------------------------
# T3: Dual-Track DF + Out-Edge Top-24 + `df^-0.85` + V4 Virtual-Edge Graph
# ---------------------------------------------------------------------------


def _is_unsigned_note_turn(turn: Mapping[str, Any]) -> bool:
    if bool(turn.get("_note_body")):
        u = _safe_str(turn.get("user")).strip()
        a = _safe_str(turn.get("assistant")).strip()
        if not u and not a:
            return True
        # Projected notes where v12_bridge copied note body into `user` still carry `_note_body=True`
        return True
    return False


def _is_daily_index_turn(turn: Mapping[str, Any]) -> bool:
    if bool(turn.get("is_daily_index")):
        return True
    p = _safe_str(turn.get("path")).replace("\\", "/").lower()
    return p.endswith("/index.md") or "/daily_index" in p or p.endswith("daily_index.md")


def _coerce_opt_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, numbers.Integral):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            return int(s)
    return None


def _coerce_ot_tuple(raw: Any) -> tuple[int, ...]:
    if raw is None or isinstance(raw, bool):
        return ()
    if isinstance(raw, numbers.Integral):
        return (int(raw),)
    if isinstance(raw, (list, tuple, set)):
        vals: list[int] = []
        for x in raw:
            iv = _coerce_opt_int(x)
            if iv is not None:
                vals.append(iv)
        if vals:
            return tuple(sorted(set(vals)))
    return ()


@lru_cache(maxsize=65536)
def _extract_dual_track_entities_packed_cached(
    u: str,
    a_raw: str,
    head_cap: int = 900,
    tail_cap: int = 600,
) -> tuple[
    tuple[tuple[str, float], ...],
    tuple[tuple[str, float], ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Static Layer-1 cache returning `(plain_items, strong_items, plain_keys, strong_keys)`."""
    a_head, a_tail = _split_nonoverlap_asst_windows(a_raw, head_cap=head_cap, tail_cap=tail_cap)
    a = f"{a_head}\n{a_tail}" if a_tail else a_head
    strong: dict[str, float] = {}
    plain: dict[str, float] = {}

    def _add(target: dict[str, float], key: str, w: float, *, filter_colloquial: bool) -> None:
        k = key.strip().lower()
        if not k or len(k) < 2 or k in CHAT_GENERIC_STOP:
            return
        if filter_colloquial and (k in _COLLOQUIAL_VERB_FILTER or _is_cjk_stop_token(k)):
            return
        if k.isdigit() and len(k) < 3:
            return
        if w > target.get(k, 0.0):
            target[k] = w

    for text, role_mult in ((u, 1.6), (a, 0.55)):
        if not text:
            continue
        for m in _CAP_ENTITY_RE.finditer(text):
            phrase = m.group(0).strip()
            low = phrase.lower()
            if " " in low:
                _add(strong, low, 2.4 * role_mult, filter_colloquial=False)
                for part in low.split():
                    if len(part) >= 3 and part not in CHAT_GENERIC_STOP:
                        _add(strong, part, 1.5 * role_mult, filter_colloquial=False)
            else:
                start = m.start()
                is_sent_start = (start == 0) or (start >= 2 and text[start - 2] in ".!?\n")
                has_internal_cap_or_digit = any(ch.isupper() or ch.isdigit() for ch in phrase[1:])
                if (not is_sent_start or has_internal_cap_or_digit) and len(low) >= 3:
                    _add(strong, low, 1.9 * role_mult, filter_colloquial=False)
                elif len(low) >= 4:
                    _add(plain, low, 1.1 * role_mult, filter_colloquial=True)

        for m in _CAMEL_OR_CODE_RE.findall(text):
            _add(strong, m, 2.2 * role_mult, filter_colloquial=False)
        for m in _QUOTED_RE.findall(text):
            q_low = " ".join(m.lower().split())
            if 2 <= len(q_low) <= 36:
                _add(strong, q_low, 2.2 * role_mult, filter_colloquial=False)
        for m in _NUM_UNIT_RE.findall(text):
            num_low = " ".join(m.lower().split())
            if len(num_low) >= 3:
                _add(strong, num_low, 1.6 * role_mult, filter_colloquial=False)

        for tok in _tokenize_lexical_cached(text, True):
            if tok in CHAT_GENERIC_STOP or tok in strong:
                continue
            is_cjk = "\u4e00" <= tok[0] <= "\u9fff"
            if (is_cjk and len(tok) >= 2) or (not is_cjk and len(tok) >= 4):
                _add(plain, tok, 1.0 * role_mult, filter_colloquial=True)

    # Remove any key already promoted to strong from plain
    for sk in strong:
        plain.pop(sk, None)

    return tuple(plain.items()), tuple(strong.items()), tuple(plain.keys()), tuple(strong.keys())


def _extract_dual_track_entities_cached(
    u: str,
    a_raw: str,
    head_cap: int = 900,
    tail_cap: int = 600,
) -> tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]]:
    """Static Layer-1 cache returning `(plain_items, strong_items)` for a REAL dialogue turn."""
    p_items, s_items, _, _ = _extract_dual_track_entities_packed_cached(u, a_raw, head_cap, tail_cap)
    return p_items, s_items


class _LazyGraphE2P(Mapping):
    """Read-only lazy proxy for `UnifiedEntityEventGraph2Hop.e2p`."""

    __slots__ = ("_owner",)

    def __init__(self, owner: "UnifiedEntityEventGraph2Hop") -> None:
        self._owner = owner

    def __len__(self) -> int:
        return self._owner._active_entity_count + len(self._owner.v4_virtual_keys)

    def __bool__(self) -> bool:
        return (self._owner._active_entity_count > 0) or bool(self._owner.v4_virtual_keys)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self._owner._is_active_entity(key)

    def __iter__(self):
        return self._owner._iter_active_entities()

    def __getitem__(self, key: str) -> list[tuple[int, float]]:
        res = self._owner._get_e2p(key)
        if res is None:
            raise KeyError(key)
        return res


class _LazyGraphP2E:
    """Read-only lazy sequence proxy for `UnifiedEntityEventGraph2Hop.p2e`."""

    __slots__ = ("_owner",)

    def __init__(self, owner: "UnifiedEntityEventGraph2Hop") -> None:
        self._owner = owner

    def __len__(self) -> int:
        return self._owner.n_docs

    def __getitem__(self, idx: int) -> list[tuple[str, float]]:
        return self._owner._get_p2e(idx)


class _LazyGraphSortedTurns(Mapping):
    """Read-only lazy proxy for `UnifiedEntityEventGraph2Hop.e_sorted_turns`."""

    __slots__ = ("_owner",)

    def __init__(self, owner: "UnifiedEntityEventGraph2Hop") -> None:
        self._owner = owner

    def __len__(self) -> int:
        return self._owner._active_entity_count + len(self._owner.v4_virtual_keys)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self._owner._is_active_entity(key)

    def __iter__(self):
        return self._owner._iter_active_entities()

    def __getitem__(self, key: str) -> list[int]:
        res = self._owner._get_e_sorted_turns(key)
        if res is None:
            raise KeyError(key)
        return res

    def get(self, key: str, default: Any = None) -> Any:
        res = self._owner._get_e_sorted_turns(key)
        return default if res is None else res


class _LazyGraphDegPenalty(Mapping):
    """Read-only lazy proxy for `UnifiedEntityEventGraph2Hop.e_deg_penalty`."""

    __slots__ = ("_owner",)

    def __init__(self, owner: "UnifiedEntityEventGraph2Hop") -> None:
        self._owner = owner

    def __len__(self) -> int:
        return self._owner._active_entity_count + len(self._owner.v4_virtual_keys)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self._owner._is_active_entity(key)

    def __iter__(self):
        return self._owner._iter_active_entities()

    def __getitem__(self, key: str) -> float:
        if not self._owner._is_active_entity(key):
            raise KeyError(key)
        return self._owner._get_e_deg_penalty(key)

    def get(self, key: str, default: Any = None) -> Any:
        if not self._owner._is_active_entity(key):
            return default
        return self._owner._get_e_deg_penalty(key)


class UnifiedEntityEventGraph2Hop:
    """T3 Unified 2-Hop Entity & V4 Virtual-Event Graph over verified REAL dialogue turns.

    Safety & Structural Invariants (RFC v2 P0-3 & P0-7):
      - Unsigned notes NEVER enter the graph as passage nodes (`is_note_flags[idx] == False` for all edges).
      - Dual-track DF:
          * Plain lexical / CJK bigrams: `max_df_plain = max(6, min(30, int(0.08 * n_dialogue)))`
          * Strong proper/code/v4 anchors: `max_df_strong = max(6, min(120, int(0.25 * n_dialogue)))`
      - Smooth hub damping: out-edge Top-24 truncation + `df ** -0.85` (never hard-deletes hubs).
      - V4 `ev`/`ot` virtual edges strictly verify `publish_seq <= cutoff_turn`, `max(ot) <= cutoff_turn`,
        and unique `(session_id, orig_turn) -> local_idx` mapping onto real dialogue turns.
      - Track R3 optimization: `O(Delta)` prefix-append incremental entity/weight maintenance +
        on-demand lazy `e2p`/`p2e` construction (`<1e-13` exact mathematical parity).
    """

    def __init__(
        self,
        turns: Sequence[Mapping[str, Any]],
        turn_sessions: Sequence[str],
        is_note_flags: Sequence[bool],
        is_daily_flags: Sequence[bool],
        *,
        cutoff_turn: int | None = None,
        now_ns: int | None = None,
        v4_event_index: Any = None,
        out_edge_cap: int = 24,
        max_v4_ev_degree: int = MAX_V4_EV_VIRTUAL_DEGREE,
        degree_gamma: float = 0.85,
        passage_norm_beta: float = 0.5,
        asst_head_cap: int = 900,
        asst_tail_cap: int = 600,
        enable_v4_virtual_edges: bool = True,
        reuse_from: "UnifiedEntityEventGraph2Hop | None" = None,
    ) -> None:
        self.n_docs = len(turns)
        self.turn_sessions = list(turn_sessions)
        self.is_note_flags = tuple(bool(x) for x in is_note_flags)
        self.is_daily_flags = tuple(bool(x) for x in is_daily_flags)
        self.out_edge_cap = max(1, int(out_edge_cap))
        self.max_v4_ev_degree = max(2, int(max_v4_ev_degree))
        self.degree_gamma = float(degree_gamma)
        self.passage_norm_beta = float(passage_norm_beta)
        self._asst_head_cap = int(asst_head_cap)
        self._asst_tail_cap = int(asst_tail_cap)
        self._enable_v4_virtual_edges = bool(enable_v4_virtual_edges)

        can_reuse = (
            reuse_from is not None
            and reuse_from.n_docs <= self.n_docs
            and reuse_from._asst_head_cap == self._asst_head_cap
            and reuse_from._asst_tail_cap == self._asst_tail_cap
            and reuse_from.out_edge_cap == self.out_edge_cap
            and reuse_from.max_v4_ev_degree == self.max_v4_ev_degree
            and reuse_from.degree_gamma == self.degree_gamma
            and reuse_from.passage_norm_beta == self.passage_norm_beta
        )

        if can_reuse:
            assert reuse_from is not None
            old_n = reuse_from.n_docs
            tail_dialogue = sum(
                1 for i in range(old_n, self.n_docs) if not self.is_note_flags[i] and not self.is_daily_flags[i]
            )
            n_dialogue = reuse_from.n_dialogue + tail_dialogue
        else:
            old_n = 0
            n_dialogue = sum(
                1 for i in range(self.n_docs) if not self.is_note_flags[i] and not self.is_daily_flags[i]
            )

        self.n_dialogue = n_dialogue
        self.max_df_plain = max(6, min(30, int(0.08 * n_dialogue)))
        self.max_df_strong = max(6, min(120, int(0.25 * n_dialogue)))
        self._n_docs_p1 = max(1, n_dialogue) + 1.0
        self._ln_n_docs_p1 = math.log(self._n_docs_p1)

        # Require identical DF caps for O(Delta) incremental weight reuse; otherwise fast lazy full rebuild.
        can_reuse_inc = (
            can_reuse
            and reuse_from is not None
            and reuse_from.max_df_plain == self.max_df_plain
            and reuse_from.max_df_strong == self.max_df_strong
        )

        t_sessions = self.turn_sessions
        note_flags = self.is_note_flags
        daily_flags = self.is_daily_flags
        _RAW_W_SCALE = 1_000_000
        _LOG_W_SCALE = 100_000_000_000

        def _active_plist(
            e: str,
            raw_p_m: Mapping[str, list[tuple[int, float]]],
            raw_s_m: Mapping[str, list[tuple[int, float]]],
        ) -> list[tuple[int, float]] | None:
            lp = raw_p_m.get(e)
            ls = raw_s_m.get(e)
            cp = len(lp) if lp is not None else 0
            cs = len(ls) if ls is not None else 0
            up = 2 <= cp <= self.max_df_plain
            us = 2 <= cs <= self.max_df_strong
            if not up and not us:
                return None
            if up and not us:
                plist = lp  # type: ignore[assignment]
            elif us and not up:
                plist = ls  # type: ignore[assignment]
            else:
                assert lp is not None and ls is not None
                merged: list[tuple[int, float]] = []
                i_p = i_s = 0
                np_len, ns_len = len(lp), len(ls)
                while i_p < np_len and i_s < ns_len:
                    if lp[i_p][0] <= ls[i_s][0]:
                        merged.append(lp[i_p])
                        i_p += 1
                    else:
                        merged.append(ls[i_s])
                        i_s += 1
                if i_p < np_len:
                    merged.extend(lp[i_p:])
                if i_s < ns_len:
                    merged.extend(ls[i_s:])
                plist = merged
            s0 = t_sessions[plist[0][0]]
            if not any(t_sessions[idx_i] != s0 for idx_i, _ in plist):
                return None
            return plist

        if can_reuse_inc:
            assert reuse_from is not None
            sess_turn_candidates = dict(reuse_from._sess_turn_candidates)
            copied_st_keys: set[tuple[str, int]] = set()
            unique_sess_turn = dict(reuse_from._unique_sess_turn)
            v4_source_indices = list(reuse_from._v4_source_indices)

            per_turn_plain = list(reuse_from._per_turn_plain)
            per_turn_strong = list(reuse_from._per_turn_strong)
            raw_plain = dict(reuse_from._raw_plain_postings)
            raw_strong = dict(reuse_from._raw_strong_postings)
            copied_plain_e: set[str] = set()
            copied_strong_e: set[str] = set()

            if _HAS_NUMPY:
                base_raw_w_q = np.zeros(self.n_docs, dtype=np.int64)
                base_df_log_w_q = np.zeros(self.n_docs, dtype=np.int64)
                if old_n > 0:
                    base_raw_w_q[:old_n] = reuse_from._base_raw_w_q[:old_n]
                    base_df_log_w_q[:old_n] = reuse_from._base_df_log_w_q[:old_n]
            else:
                base_raw_w_q = list(reuse_from._base_raw_w_q) + [0] * (self.n_docs - old_n)
                base_df_log_w_q = list(reuse_from._base_df_log_w_q) + [0] * (self.n_docs - old_n)
            active_entity_count = reuse_from._active_entity_count

            dirty_entities: set[str] = set()
            tail_plain_updates: list[tuple[int, tuple[tuple[str, float], ...]]] = []
            tail_strong_updates: list[tuple[int, tuple[tuple[str, float], ...]]] = []

            for idx in range(old_n, self.n_docs):
                t = turns[idx]
                if t.get("ev") is not None or t.get("v4_ev") is not None:
                    v4_source_indices.append(idx)
                if note_flags[idx] or daily_flags[idx]:
                    per_turn_plain.append(())
                    per_turn_strong.append(())
                    continue
                orig_t = _coerce_opt_int(t.get("orig_turn"))
                if orig_t is None:
                    orig_t = _coerce_opt_int(t.get("turn"))
                if orig_t is None:
                    orig_t = _coerce_opt_int(t.get("start_line"))
                if orig_t is not None:
                    st_key = (t_sessions[idx], orig_t)
                    if st_key not in sess_turn_candidates:
                        sess_turn_candidates[st_key] = [idx]
                        copied_st_keys.add(st_key)
                        unique_sess_turn[st_key] = idx
                    else:
                        if st_key not in copied_st_keys:
                            sess_turn_candidates[st_key] = list(sess_turn_candidates[st_key])
                            copied_st_keys.add(st_key)
                        sess_turn_candidates[st_key].append(idx)
                        unique_sess_turn.pop(st_key, None)

                p_items, s_items, p_keys, s_keys = _extract_dual_track_entities_packed_cached(
                    _safe_str(t.get("user")),
                    _safe_str(t.get("assistant")),
                    asst_head_cap,
                    asst_tail_cap,
                )
                per_turn_plain.append(p_items)
                per_turn_strong.append(s_items)
                if p_items:
                    tail_plain_updates.append((idx, p_items))
                    dirty_entities.update(p_keys)
                if s_items:
                    tail_strong_updates.append((idx, s_items))
                    dirty_entities.update(s_keys)

            # Step A: subtract old contribution of dirty entities (exact int64 fixed-point -> 0 ULP drift)
            old_active_map: dict[str, bool] = {}
            for e in dirty_entities:
                old_pl = _active_plist(e, raw_plain, raw_strong)
                if old_pl is not None:
                    old_active_map[e] = True
                    log_df_old = math.log(len(old_pl) + 0.5)
                    for idx_i, w_i in old_pl:
                        base_raw_w_q[idx_i] -= int(round(w_i * _RAW_W_SCALE))
                        base_df_log_w_q[idx_i] -= int(round(w_i * log_df_old * _LOG_W_SCALE))
                else:
                    old_active_map[e] = False

            # Step B: apply tail updates to copy-on-write raw postings
            for idx, p_items in tail_plain_updates:
                for e, w in p_items:
                    if e not in raw_plain:
                        raw_plain[e] = [(idx, w)]
                        copied_plain_e.add(e)
                    else:
                        if e not in copied_plain_e:
                            raw_plain[e] = list(raw_plain[e])
                            copied_plain_e.add(e)
                        raw_plain[e].append((idx, w))
            for idx, s_items in tail_strong_updates:
                for e, w in s_items:
                    if e not in raw_strong:
                        raw_strong[e] = [(idx, w)]
                        copied_strong_e.add(e)
                    else:
                        if e not in copied_strong_e:
                            raw_strong[e] = list(raw_strong[e])
                            copied_strong_e.add(e)
                        raw_strong[e].append((idx, w))

            # Step C: add new contribution of dirty entities & update active count
            for e in dirty_entities:
                new_pl = _active_plist(e, raw_plain, raw_strong)
                was_act = old_active_map[e]
                if new_pl is not None:
                    if not was_act:
                        active_entity_count += 1
                    log_df_new = math.log(len(new_pl) + 0.5)
                    for idx_i, w_i in new_pl:
                        base_raw_w_q[idx_i] += int(round(w_i * _RAW_W_SCALE))
                        base_df_log_w_q[idx_i] += int(round(w_i * log_df_new * _LOG_W_SCALE))
                elif was_act:
                    active_entity_count -= 1
        else:
            sess_turn_candidates = defaultdict(list)
            v4_source_indices = []
            per_turn_plain = []
            per_turn_strong = []
            raw_plain = {}
            raw_strong = {}

            for idx, t in enumerate(turns):
                if t.get("ev") is not None or t.get("v4_ev") is not None:
                    v4_source_indices.append(idx)
                if note_flags[idx] or daily_flags[idx]:
                    per_turn_plain.append(())
                    per_turn_strong.append(())
                    continue
                orig_t = _coerce_opt_int(t.get("orig_turn"))
                if orig_t is None:
                    orig_t = _coerce_opt_int(t.get("turn"))
                if orig_t is None:
                    orig_t = _coerce_opt_int(t.get("start_line"))
                if orig_t is not None:
                    sess_turn_candidates[(t_sessions[idx], orig_t)].append(idx)

                p_items, s_items, _, _ = _extract_dual_track_entities_packed_cached(
                    _safe_str(t.get("user")),
                    _safe_str(t.get("assistant")),
                    asst_head_cap,
                    asst_tail_cap,
                )
                per_turn_plain.append(p_items)
                per_turn_strong.append(s_items)
                if p_items:
                    for e, w in p_items:
                        lst = raw_plain.get(e)
                        if lst is None:
                            raw_plain[e] = [(idx, w)]
                        else:
                            lst.append((idx, w))
                if s_items:
                    for e, w in s_items:
                        lst = raw_strong.get(e)
                        if lst is None:
                            raw_strong[e] = [(idx, w)]
                        else:
                            lst.append((idx, w))

            unique_sess_turn = {k: idxs[0] for k, idxs in sess_turn_candidates.items() if len(idxs) == 1}

            base_raw_w_q = np.zeros(self.n_docs, dtype=np.int64) if _HAS_NUMPY else [0] * self.n_docs
            base_df_log_w_q = np.zeros(self.n_docs, dtype=np.int64) if _HAS_NUMPY else [0] * self.n_docs
            active_entity_count = 0
            max_p = self.max_df_plain
            max_s = self.max_df_strong
            cand_es = {e for e, lst in raw_plain.items() if 2 <= len(lst) <= max_p} | {
                e for e, lst in raw_strong.items() if 2 <= len(lst) <= max_s
            }
            for e in cand_es:
                pl = _active_plist(e, raw_plain, raw_strong)
                if pl is None:
                    continue
                active_entity_count += 1
                log_df = math.log(len(pl) + 0.5)
                for idx_i, w_i in pl:
                    base_raw_w_q[idx_i] += int(round(w_i * _RAW_W_SCALE))
                    base_df_log_w_q[idx_i] += int(round(w_i * log_df * _LOG_W_SCALE))

        self._sess_turn_candidates = sess_turn_candidates
        self._unique_sess_turn = unique_sess_turn
        self.unique_sess_turn_map: Mapping[tuple[str, int], int] = MappingProxyType(unique_sess_turn)
        self._v4_source_indices = v4_source_indices
        self._per_turn_plain = per_turn_plain
        self._per_turn_strong = per_turn_strong
        self._raw_plain_postings = raw_plain
        self._raw_strong_postings = raw_strong
        self._base_raw_w_q = base_raw_w_q
        self._base_df_log_w_q = base_df_log_w_q
        self._active_entity_count = active_entity_count

        # Pass 1b: Build v4 `ev`/`ot` virtual edges linking ONLY real dialogue turns (scans only v4 notes!)
        v4_ev_turns: dict[str, set[int]] = defaultdict(set)
        if enable_v4_virtual_edges:
            for idx in v4_source_indices:
                t = turns[idx]
                ev_raw = t.get("ev") if t.get("ev") is not None else t.get("v4_ev")
                ev = _safe_str(ev_raw).strip().lower()
                if not ev:
                    continue
                if now_ns is not None and explain_turn_ineligibility(t, now_ns) is not None:
                    continue
                pub_seq = _coerce_opt_int(t.get("publish_seq"))
                if pub_seq is None:
                    pub_seq = _coerce_opt_int(t.get("source_turn"))
                if pub_seq is None:
                    pub_seq = _coerce_opt_int(t.get("turn"))
                if cutoff_turn is not None and (pub_seq is None or pub_seq > cutoff_turn):
                    continue
                ot = _coerce_ot_tuple(t.get("ot"))
                if not ot:
                    ot_single = _coerce_opt_int(t.get("origin_turn"))
                    if ot_single is not None:
                        ot = (ot_single,)
                if not ot:
                    continue
                if cutoff_turn is not None and max(ot) > cutoff_turn:
                    continue
                note_sess = t_sessions[idx]
                for ot_t in ot:
                    if cutoff_turn is not None and ot_t > cutoff_turn:
                        continue
                    target_loc = unique_sess_turn.get((note_sess, ot_t))
                    if target_loc is not None and not note_flags[target_loc] and not daily_flags[target_loc]:
                        v4_ev_turns[ev].add(target_loc)

            if v4_event_index is not None:
                states_by_ev = getattr(v4_event_index, "states_by_ev", None) or {}
                dlg_by_id = getattr(v4_event_index, "dialogue_records_by_id", None) or {}
                for ev_name, st in states_by_ev.items():
                    ev_key = _safe_str(ev_name).strip().lower()
                    if not ev_key:
                        continue
                    for rid in getattr(st, "all_ev_rids", ()):
                        rec = dlg_by_id.get(rid)
                        if rec is None or rec.turn is None:
                            continue
                        if cutoff_turn is not None and rec.turn > cutoff_turn:
                            continue
                        target_loc = unique_sess_turn.get((rec.session_id or "", rec.turn))
                        if target_loc is not None and not note_flags[target_loc] and not daily_flags[target_loc]:
                            v4_ev_turns[ev_key].add(target_loc)

        v4_virtual_keys: set[str] = set()
        v4_linked_turns: set[int] = set()
        v4_raw_df: dict[str, int] = {}
        v4_e2p: dict[str, list[tuple[int, float]]] = {}
        v4_sorted_turns: dict[str, list[int]] = {}
        v4_turn_to_edges: dict[int, list[tuple[str, float]]] = defaultdict(list)

        if _HAS_NUMPY:
            p_weight_arr = (
                base_raw_w_q.astype(np.float64) * (self._ln_n_docs_p1 / _RAW_W_SCALE)
                - base_df_log_w_q.astype(np.float64) * (1.0 / _LOG_W_SCALE)
            )
        else:
            ln_n_scaled = self._ln_n_docs_p1 / _RAW_W_SCALE
            inv_log_scale = 1.0 / _LOG_W_SCALE
            p_weight_arr = [
                base_raw_w_q[i] * ln_n_scaled - base_df_log_w_q[i] * inv_log_scale
                for i in range(self.n_docs)
            ]

        n_docs_p1 = self._n_docs_p1
        for ev_name, loc_set in v4_ev_turns.items():
            raw_deg = len(loc_set)
            if 2 <= raw_deg <= self.max_df_strong:
                vkey = f"__v4_ev__:{ev_name}"
                capped_locs = sorted(loc_set)[-self.max_v4_ev_degree :]
                v4_virtual_keys.add(vkey)
                v4_raw_df[vkey] = raw_deg
                idf = math.log(n_docs_p1 / (raw_deg + 0.5))
                ew = 3.0 * idf
                v4_e2p[vkey] = [(loc, ew) for loc in capped_locs]
                v4_sorted_turns[vkey] = capped_locs
                v4_linked_turns.update(capped_locs)
                for loc in capped_locs:
                    v4_turn_to_edges[loc].append((vkey, ew))
                    p_weight_arr[loc] += ew

        self.v4_virtual_keys: frozenset[str] = frozenset(v4_virtual_keys)
        self.v4_linked_turns: frozenset[int] = frozenset(v4_linked_turns)
        self._v4_raw_df = v4_raw_df
        self._v4_e2p = v4_e2p
        self._v4_sorted_turns = v4_sorted_turns
        self._v4_turn_to_edges = v4_turn_to_edges

        # Lazy caches populated ONLY for the handful of entities/passages actually touched by expand()
        self._active_plist_cache: dict[str, list[tuple[int, float]] | None] = {}
        self._e2p_cache: dict[str, list[tuple[int, float]]] = {}
        self._p2e_cache: dict[int, list[tuple[str, float]]] = {}
        self._e_sorted_turns_cache: dict[str, list[int]] = {}
        self._e_deg_penalty_cache: dict[str, float] = {}
        self._e_idf_cache: dict[str, float] = {}

        self.e2p: Mapping[str, list[tuple[int, float]]] = _LazyGraphE2P(self)
        self.p2e: Any = _LazyGraphP2E(self)
        self.e_sorted_turns: Mapping[str, list[int]] = _LazyGraphSortedTurns(self)
        self.e_deg_penalty: Mapping[str, float] = _LazyGraphDegPenalty(self)
        self.p_weight_sum = p_weight_arr.tolist() if _HAS_NUMPY else p_weight_arr

        # Vectorized passage degree normalization (100% parity with median scaling)
        if _HAS_NUMPY:
            pos_mask = p_weight_arr > 1e-12
            p_deg_np = np.zeros(self.n_docs, dtype=np.float64)
            if np.any(pos_mask):
                pos_vals_np = np.power(p_weight_arr[pos_mask], -self.passage_norm_beta)
                med_inv = float(np.median(pos_vals_np))
                if med_inv > 1e-12:
                    pos_vals_np = pos_vals_np * (1.0 / med_inv)
                p_deg_np[pos_mask] = pos_vals_np
            self.p_deg_inv_beta: Any = p_deg_np
        else:
            p_deg = [0.0] * self.n_docs
            pos_vals: list[float] = []
            for idx_p, w_p in enumerate(p_weight_arr):
                if w_p > 1e-12:
                    val_p = w_p ** (-self.passage_norm_beta)
                    p_deg[idx_p] = val_p
                    pos_vals.append(val_p)
            if pos_vals:
                pos_vals.sort()
                m_pos = len(pos_vals)
                med_inv = (
                    pos_vals[m_pos >> 1]
                    if (m_pos & 1)
                    else 0.5 * (pos_vals[(m_pos >> 1) - 1] + pos_vals[m_pos >> 1])
                )
                if med_inv > 1e-12:
                    inv_med = 1.0 / med_inv
                    for idx_p in range(self.n_docs):
                        if p_deg[idx_p] > 0.0:
                            p_deg[idx_p] *= inv_med
            self.p_deg_inv_beta = p_deg

    def _resolve_active_plist(self, e: str) -> list[tuple[int, float]] | None:
        if e in self._active_plist_cache:
            return self._active_plist_cache[e]
        lp = self._raw_plain_postings.get(e)
        ls = self._raw_strong_postings.get(e)
        cp = len(lp) if lp is not None else 0
        cs = len(ls) if ls is not None else 0
        up = 2 <= cp <= self.max_df_plain
        us = 2 <= cs <= self.max_df_strong
        if not up and not us:
            self._active_plist_cache[e] = None
            return None
        if up and not us:
            plist = lp  # type: ignore[assignment]
        elif us and not up:
            plist = ls  # type: ignore[assignment]
        else:
            assert lp is not None and ls is not None
            merged: list[tuple[int, float]] = []
            i_p = i_s = 0
            np_len, ns_len = len(lp), len(ls)
            while i_p < np_len and i_s < ns_len:
                if lp[i_p][0] <= ls[i_s][0]:
                    merged.append(lp[i_p])
                    i_p += 1
                else:
                    merged.append(ls[i_s])
                    i_s += 1
            if i_p < np_len:
                merged.extend(lp[i_p:])
            if i_s < ns_len:
                merged.extend(ls[i_s:])
            plist = merged
        t_sessions = self.turn_sessions
        s0 = t_sessions[plist[0][0]]
        if not any(t_sessions[idx_i] != s0 for idx_i, _ in plist):
            self._active_plist_cache[e] = None
            return None
        self._active_plist_cache[e] = plist
        return plist

    def _is_active_entity(self, e: str) -> bool:
        if e in self._v4_e2p:
            return True
        return self._resolve_active_plist(e) is not None

    def _iter_active_entities(self):
        max_p = self.max_df_plain
        max_s = self.max_df_strong
        cand_es = {e for e, lst in self._raw_plain_postings.items() if 2 <= len(lst) <= max_p} | {
            e for e, lst in self._raw_strong_postings.items() if 2 <= len(lst) <= max_s
        }
        for e in cand_es:
            if self._resolve_active_plist(e) is not None:
                yield e
        for vkey in self._v4_e2p:
            yield vkey

    def _get_e_idf(self, e: str) -> float:
        val = self._e_idf_cache.get(e)
        if val is not None:
            return val
        if e in self._v4_raw_df:
            df = self._v4_raw_df[e]
        else:
            pl = self._resolve_active_plist(e)
            if pl is None:
                return 0.0
            df = len(pl)
        val = math.log(self._n_docs_p1 / (df + 0.5))
        self._e_idf_cache[e] = val
        return val

    def _get_e_deg_penalty(self, e: str) -> float:
        val = self._e_deg_penalty_cache.get(e)
        if val is not None:
            return val
        if e in self._v4_raw_df:
            df = self._v4_raw_df[e]
        else:
            pl = self._resolve_active_plist(e)
            if pl is None:
                return 0.0
            df = len(pl)
        val = df ** (-self.degree_gamma)
        self._e_deg_penalty_cache[e] = val
        return val

    def _get_e2p(self, e: str) -> list[tuple[int, float]] | None:
        if e in self._v4_e2p:
            return self._v4_e2p[e]
        cached = self._e2p_cache.get(e)
        if cached is not None:
            return cached
        pl = self._resolve_active_plist(e)
        if pl is None:
            return None
        idf = self._get_e_idf(e)
        weighted = [(idx, w * idf) for idx, w in pl]
        if len(weighted) > self.out_edge_cap:
            out_edges = sorted(weighted, key=lambda kv: (-kv[1], -kv[0]))[: self.out_edge_cap]
        else:
            out_edges = weighted
        self._e2p_cache[e] = out_edges
        return out_edges

    def _get_e_sorted_turns(self, e: str) -> list[int] | None:
        if e in self._v4_sorted_turns:
            return self._v4_sorted_turns[e]
        cached = self._e_sorted_turns_cache.get(e)
        if cached is not None:
            return cached
        pl = self._resolve_active_plist(e)
        if pl is None:
            return None
        out = [idx for idx, _ in pl]
        self._e_sorted_turns_cache[e] = out
        return out

    def _get_p2e(self, p_idx: int) -> list[tuple[str, float]]:
        cached = self._p2e_cache.get(p_idx)
        if cached is not None:
            return cached
        if self.is_note_flags[p_idx] or self.is_daily_flags[p_idx]:
            self._p2e_cache[p_idx] = []
            return []
        edges: list[tuple[str, float]] = []
        raw_plain = self._raw_plain_postings
        raw_strong = self._raw_strong_postings
        max_p = self.max_df_plain
        max_s = self.max_df_strong
        for e, w in self._per_turn_plain[p_idx]:
            lp = raw_plain.get(e)
            if lp is not None and 2 <= len(lp) <= max_p and self._resolve_active_plist(e) is not None:
                edges.append((e, w * self._get_e_idf(e)))
        for e, w in self._per_turn_strong[p_idx]:
            ls = raw_strong.get(e)
            if ls is not None and 2 <= len(ls) <= max_s and self._resolve_active_plist(e) is not None:
                edges.append((e, w * self._get_e_idf(e)))
        v4_edges = self._v4_turn_to_edges.get(p_idx)
        if v4_edges:
            edges.extend(v4_edges)
        self._p2e_cache[p_idx] = edges
        return edges

    def expand(
        self,
        query: Any,
        elig_set: set[int],
        seed_indices: Sequence[int],
        seed_scores: Sequence[float],
        turn_vecs: Any = None,
        *,
        top_bridge_entities: int = 48,
        max_candidates: int = 26,
        exclude_indices: set[int] | None = None,
        ppr_steps: int = 2,
        ppr_alpha: float = 0.25,
    ) -> tuple[list[int], dict[int, float], dict[int, int], dict[int, set[str]], set[int]]:
        """Run 2-hop bipartite entity + v4 virtual-edge PPR strictly over REAL dialogue turns."""
        real_seeds = [
            (idx, _safe_float(sc, 0.0))
            for idx, sc in zip(seed_indices, seed_scores)
            if not self.is_note_flags[idx] and not self.is_daily_flags[idx]
        ]
        if not real_seeds or not self.e2p or max_candidates <= 0:
            return [], {}, {}, {}, set()

        q_toks = set(tokenize_lexical(query))
        seed_idxs = [idx for idx, _ in real_seeds]
        seed_scs = [sc for _, sc in real_seeds]
        seed_set = set(seed_idxs)
        s_max, s_min = max(seed_scs), min(seed_scs)
        denom = (s_max - s_min) if (s_max - s_min) > 1e-9 else 1.0

        p0 = {
            p_idx: (0.4 + 0.6 * ((sc - s_min) / denom)) / (1.0 + 0.25 * rank_i)
            for rank_i, (p_idx, sc) in enumerate(zip(seed_idxs, seed_scs, strict=True))
        }
        p0_sum = sum(p0.values())
        if p0_sum <= 1e-12:
            return [], {}, {}, {}, set()
        p0_norm = {k: v / p0_sum for k, v in p0.items()}

        def _step(
            p_dist: dict[int, float],
            *,
            allow_seed_targets: bool,
            apply_novelty: bool,
        ) -> tuple[dict[int, float], dict[int, set[str]], set[int]]:
            e_act: dict[str, float] = defaultdict(float)
            e_src_sess: dict[str, set[str]] = defaultdict(set)
            for p_idx, p_val in p_dist.items():
                if p_val <= 0.0:
                    continue
                p_norm = float(self.p_deg_inv_beta[p_idx])
                p_norm = p_norm if p_norm > 0.0 else 1.0
                p_sess = self.turn_sessions[p_idx]
                base_w = p_val * p_norm
                for e, ew in self._get_p2e(p_idx):
                    nov = (1.15 if e not in q_toks else 0.95) if apply_novelty else 1.0
                    e_act[e] += base_w * ew * self._get_e_deg_penalty(e) * nov
                    e_src_sess[e].add(p_sess)
            if not e_act:
                return {}, {}, set()
            top_ents = sorted(e_act.items(), key=lambda kv: (-kv[1], kv[0]))[:top_bridge_entities]
            next_p: dict[int, float] = defaultdict(float)
            b_ents_doc: dict[int, set[str]] = defaultdict(set)
            v4_hits: set[int] = set()
            for e, ea in top_ents:
                if ea <= 0.0:
                    continue
                is_v4 = e in self.v4_virtual_keys
                src_sess = e_src_sess[e]
                edges_e = self._get_e2p(e)
                if not edges_e:
                    continue
                for p_idx, ew in edges_e:
                    if p_idx not in elig_set or self.is_note_flags[p_idx] or self.is_daily_flags[p_idx]:
                        continue
                    if (not allow_seed_targets) and (p_idx in seed_set):
                        continue
                    p_sess = self.turn_sessions[p_idx]
                    cross_mult = 1.0 if (is_v4 or p_sess not in src_sess) else 0.45
                    p_norm_out = float(self.p_deg_inv_beta[p_idx])
                    p_norm_out = p_norm_out if p_norm_out > 0.0 else 1.0
                    next_p[p_idx] += ea * ew * cross_mult * p_norm_out
                    b_ents_doc[p_idx].add(e)
                    if is_v4:
                        v4_hits.add(p_idx)
            return dict(next_p), dict(b_ents_doc), v4_hits

        hop1_raw, bridge_ents, v4_hits_all = _step(
            p0_norm, allow_seed_targets=(ppr_steps >= 2), apply_novelty=True
        )
        if not hop1_raw:
            return [], {}, {}, {}, set()

        if ppr_steps >= 2:
            top_h1 = sorted(hop1_raw.items(), key=lambda kv: (-kv[1], kv[0]))[:32]
            top_h1_sum = sum(v for _, v in top_h1) or 1.0
            p1 = {k: ppr_alpha * v for k, v in p0_norm.items()}
            for k, v in top_h1:
                p1[k] = p1.get(k, 0.0) + (1.0 - ppr_alpha) * (v / top_h1_sum)
            hop2_raw, b_ents_h2, v4_hits_2 = _step(p1, allow_seed_targets=False, apply_novelty=False)
            v4_hits_all |= v4_hits_2
            h1_ns = {k: v for k, v in hop1_raw.items() if k not in seed_set}
            h1_max = max(h1_ns.values()) if h1_ns else 1.0
            h2_max = max(hop2_raw.values()) if hop2_raw else 1.0
            raw_act: dict[int, float] = {}
            for k in set(h1_ns.keys()) | set(hop2_raw.keys()):
                v1 = (h1_ns.get(k, 0.0) / h1_max) if h1_max > 1e-12 else 0.0
                v2 = (hop2_raw.get(k, 0.0) / h2_max) if h2_max > 1e-12 else 0.0
                raw_act[k] = (1.0 - ppr_alpha) * v2 + ppr_alpha * v1
                if k in b_ents_h2:
                    bridge_ents.setdefault(k, set()).update(b_ents_h2[k])
            for s in seed_set:
                bridge_ents.pop(s, None)
        else:
            raw_act = {k: v for k, v in hop1_raw.items() if k not in seed_set}

        pos_act = {idx: v for idx, v in raw_act.items() if v > 0.0}
        if not pos_act:
            return [], {}, {}, bridge_ents, v4_hits_all
        max_c = max(pos_act.values())
        norm_act = {idx: v / max_c for idx, v in pos_act.items()} if max_c > 1e-12 else pos_act
        bridge_cnt = {idx: len(es) for idx, es in bridge_ents.items()}

        excl = exclude_indices or set()
        ranked = sorted(
            (idx for idx in norm_act if idx not in excl),
            key=lambda idx: (-norm_act[idx], -bridge_cnt.get(idx, 0), idx),
        )
        return ranked[:max_candidates], norm_act, bridge_cnt, bridge_ents, v4_hits_all

    def compute_entity_temporal_features(
        self,
        query: Any,
        pool_indices: Sequence[int],
        elig_indices: Sequence[int],
        top1_seed_idx: int | None,
        bridge_ents_per_doc: Mapping[int, set[str]],
    ) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
        if not pool_indices or not elig_indices:
            return {}, {}, {}
        n_elig = len(elig_indices)
        denom_pos = float(max(n_elig - 1, 1))
        pos_in_elig = {idx: pos for pos, idx in enumerate(elig_indices)}
        elig_set = set(elig_indices)
        seed_rel_pos = (
            (pos_in_elig[top1_seed_idx] / denom_pos)
            if (top1_seed_idx is not None and top1_seed_idx in pos_in_elig)
            else 0.5
        )
        p_q, s_q = _extract_dual_track_entities_cached(_safe_str(query), "")
        q_ents = {k for k in ({k for k, _ in p_q} | {k for k, _ in s_q}) if self._is_active_entity(k)}
        ent_stats_cache: dict[str, tuple[float, int, int]] = {}

        def _get_stats(e: str) -> tuple[float, int, int]:
            st = ent_stats_cache.get(e)
            if st is not None:
                return st
            occ = [ti for ti in self.e_sorted_turns.get(e, ()) if ti in elig_set]
            cnt = len(occ)
            if cnt == 0:
                res = (0.0, -1, 0)
            elif cnt == 1:
                res = (0.0, occ[0], 1)
            else:
                span = max(0.0, min(1.0, (pos_in_elig[occ[-1]] - pos_in_elig[occ[0]]) / denom_pos))
                res = (span, occ[-1], cnt)
            ent_stats_cache[e] = res
            return res

        span_map: dict[int, float] = {}
        latest_map: dict[int, float] = {}
        contrast_map: dict[int, float] = {}
        for idx in pool_indices:
            contrast_map[idx] = abs((pos_in_elig.get(idx, 0) / denom_pos) - seed_rel_pos)
            rel_ents: set[str] = set()
            if q_ents:
                for e, _ in self.p2e[idx]:
                    if e in q_ents:
                        rel_ents.add(e)
            b_es = bridge_ents_per_doc.get(idx)
            if b_es:
                rel_ents |= b_es
            if not rel_ents:
                span_map[idx] = 0.0
                latest_map[idx] = 0.0
                continue
            max_span = 0.0
            is_latest = 0.0
            for e in rel_ents:
                sp, lat_i, cnt = _get_stats(e)
                if sp > max_span:
                    max_span = sp
                if cnt >= 2 and lat_i == idx:
                    is_latest = 1.0
            span_map[idx] = max_span
            latest_map[idx] = is_latest
        return span_map, latest_map, contrast_map


# ---------------------------------------------------------------------------
# 5-Track Orthogonal Fusion (Same-Family At Most 1 Consensus Vote)
# ---------------------------------------------------------------------------


def compute_unified_fusion(
    pool_list: Sequence[int],
    dense_scores: Any,
    lex_scores: Any,
    ctx5_scores: Any,
    ctx9_scores: Any,
    base_rel: Any,
    *,
    rsa_z_scores: Any,
    act_map: Mapping[int, float],
    temp_score_map: Mapping[int, float],
    ep_cluster_score_map: Mapping[int, float],
    spine_score_map: Mapping[int, float],
    doc_sess_cent: Any,
    recency_score_map: Mapping[int, float],
    broad_indep_hits: set[int],
    has_explicit_q_time: bool,
    dedup_l1_rsa_weight: bool = False,
    mv_rescue_map: Mapping[int, float] | None = None,
) -> tuple[list[int], dict[int, float], dict[int, float]]:
    """Compute orthogonal 5-track fusion with strict <=1 consensus vote per track family."""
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

    rk_2hop = _rank_map(act_map)
    temp_items = [
        (float(temp_score_map[loc]) + 0.15 * float(dn_p[j]), loc)
        for j, loc in enumerate(pool_list)
        if float(temp_score_map.get(loc, 0.0)) > 0.0
    ]
    temp_items.sort(key=lambda kv: (-kv[0], kv[1]))
    rk_temp = {loc: rk for rk, (_, loc) in enumerate(temp_items, 1)}
    rk_ep = _rank_map(ep_cluster_score_map)
    rk_spine = _rank_map(spine_score_map)
    rk_rec = _rank_map(recency_score_map)
    rk_mv = _rank_map(mv_rescue_map) if mv_rescue_map else {}

    rk_dense_p = {pool_list[int(j)]: rk for rk, j in enumerate(d_p_ord, 1)}
    rk_lex_p = {pool_list[int(j)]: rk for rk, j in enumerate(l_p_ord, 1) if float(l_sub[int(j)]) > 0.0}
    rk_ctx_p = {pool_list[int(j)]: rk for rk, j in enumerate(c_p_ord, 1)}

    w_temp = 1.20 if (has_explicit_q_time and temp_score_map) else 0.18
    w_ep = 0.65 if has_explicit_q_time else 0.42
    w_spine = 0.38 if spine_score_map else 0.0
    w_ctx = 0.50 if has_explicit_q_time else 0.30

    k_prim = 7.0
    k_aux = 12.0 if has_explicit_q_time else 20.0
    fusion_scores: dict[int, float] = {}
    channel_consensus: dict[int, float] = {}

    for j, loc in enumerate(pool_list):
        # Track-family consensus votes (strictly <= 1 vote per family: T1, T2, T3, T4, T5)
        t1_vote = 1 if rk_dense_p[loc] <= 40 else 0
        t2_vote = 1 if (loc in rk_lex_p and rk_lex_p[loc] <= 40) else 0
        t3_vote = 1 if (loc in rk_2hop and rk_2hop[loc] <= 24) else 0
        t4_vote = 1 if (loc in rk_temp and rk_temp[loc] <= 48) else 0
        t5_vote = 1 if (
            (loc in rk_ctx_p and rk_ctx_p[loc] <= 40)
            or (loc in rk_ep and rk_ep[loc] <= 32)
            or (loc in rk_spine and rk_spine[loc] <= 24)
            or (loc in broad_indep_hits)
            or (loc in rk_rec)
        ) else 0
        family_votes = t1_vote + t2_vote + t3_vote + t4_vote + t5_vote

        sc = 1.45 / (k_prim + rk_dense_p[loc])
        if loc in rk_lex_p:
            sc += 1.25 / (k_prim + rk_lex_p[loc])
        if loc in rk_2hop:
            sc += 0.42 / (k_aux + rk_2hop[loc])
        if loc in rk_temp:
            sc += w_temp / (k_aux + rk_temp[loc])
        if rk_mv and loc in rk_mv:
            sc += 0.38 / (k_aux + rk_mv[loc])

        # T5 sub-tracks contribute max-capped family contribution so sub-tracks never double-vote
        t5_sub = 0.0
        if w_ctx > 0.0 and loc in rk_ctx_p:
            t5_sub = max(t5_sub, w_ctx / (k_aux + rk_ctx_p[loc]))
        if w_ep > 0.0 and loc in rk_ep:
            t5_sub = max(t5_sub, w_ep / (k_aux + rk_ep[loc]))
        if w_spine > 0.0 and loc in rk_spine:
            t5_sub = max(t5_sub, w_spine / (k_aux + rk_spine[loc]))
        if loc in rk_rec:
            t5_sub = max(t5_sub, 0.20 / (k_aux + rk_rec[loc]))
        sc += t5_sub

        t_val = float(temp_score_map.get(loc, 0.0))
        t_cont = (0.032 * t_val) if (has_explicit_q_time and t_val >= 0.45) else 0.0
        rsa_bonus = (
            0.0
            if (dedup_l1_rsa_weight or rsa_z_scores is None)
            else 0.008 * max(-2.0, min(2.0, float(rsa_z_scores[loc])))
        )
        z_blend = 0.045 * (
            0.50 * float(dn_p[j])
            + 0.32 * float(ln_p[j])
            + 0.07 * float(c5n_p[j])
            + 0.05 * float(c9n_p[j])
            + 0.06 * float(scn_p[j])
        )
        consensus_bonus = 0.005 * max(0, family_votes - 1)
        f_sc = sc + z_blend + consensus_bonus + t_cont + rsa_bonus
        fusion_scores[loc] = f_sc if math.isfinite(f_sc) else 0.0
        channel_consensus[loc] = float(family_votes)

    ordered = sorted(pool_list, key=lambda i: (-fusion_scores[i], -float(base_rel[i]), i))
    return ordered, fusion_scores, channel_consensus


# ---------------------------------------------------------------------------
# Layer 2 & 3 Verified Snapshot & UnifiedRecallIndex v2
# ---------------------------------------------------------------------------


def _vector_row_digest(vec_row: Any) -> bytes:
    if vec_row is None:
        return b""
    h = blake2b(digest_size=12)
    if _HAS_NUMPY and isinstance(vec_row, np.ndarray):
        arr = vec_row if vec_row.flags.c_contiguous else np.ascontiguousarray(vec_row)
        h.update(memoryview(arr))
    else:
        h.update(repr(tuple(vec_row)).encode("ascii", errors="replace"))
    return h.digest()


class _UnifiedVerifiedSnapshot:
    """Layer-2/3 verified visible snapshot holding the 5-track orthogonal structures."""

    def __init__(
        self,
        vis_turns: Sequence[Mapping[str, Any]],
        vis_vecs: Any,
        *,
        local_to_global: tuple[int, ...],
        snapshot_now_ns: int | None,
        cutoff_turn: int | None,
        inherited_dense_dim: int | None,
        cfg: UnifiedRecallConfig,
        v4_event_index: Any = None,
        state_sig: tuple[Any, ...] = (),
        reuse_from: "_UnifiedVerifiedSnapshot | None" = None,
    ) -> None:
        frozen_turns: tuple[Mapping[str, Any], ...] = tuple(_deep_freeze(t) for t in vis_turns)
        self.turns = frozen_turns
        self.n_docs = len(frozen_turns)
        clean_vecs, vis_dim = _validate_turn_vecs_2d(vis_vecs, self.n_docs)
        self._has_dense_vecs = vis_vecs is not None
        self._dense_dim = vis_dim if vis_dim is not None else (inherited_dense_dim if self._has_dense_vecs else None)
        self.turn_vecs = _sanitize_vec_2d(clean_vecs, self.n_docs, expected_dim=self._dense_dim)
        self.local_to_global = tuple(local_to_global)
        self.snapshot_now_ns = snapshot_now_ns
        self.cutoff_turn = cutoff_turn
        self.state_sig = state_sig
        self.cfg_sig = (
            cfg.asst_head_cap,
            cfg.asst_tail_cap,
            cfg.out_edge_cap,
            cfg.max_v4_ev_degree,
            cfg.degree_gamma,
            "v4_virtual_edge" not in cfg.drop_tracks,
        )

        self.turn_ids: list[int] = [parse_ascii_int_id(t["id"]) for t in self.turns]
        if len(set(self.turn_ids)) != len(self.turn_ids):
            raise ValueError("[R5-N01] Duplicate turn_id detected in unified visible snapshot")
        self.turn_sessions: list[str] = [
            _safe_str(
                t.get("session")
                or t.get("session_id")
                or t.get("date")
                or _safe_str(t.get("time"))[:10]
                or f"t{i}"
            )
            for i, t in enumerate(self.turns)
        ]
        self.is_note_flags: tuple[bool, ...] = tuple(_is_unsigned_note_turn(t) for t in self.turns)
        self.is_daily_flags: tuple[bool, ...] = tuple(_is_daily_index_turn(t) for t in self.turns)
        self.spoken_ns: tuple[int, ...] = tuple(
            int(ns) if (ns := parse_utc_minute_ns(t.get("spoken_at") or t.get("time"))) is not None else idx
            for idx, t in enumerate(self.turns)
        )
        self.reused_prefix: bool = reuse_from is not None

        # T2: Non-overlapping dual assistant window BM25F (uses Layer-1 static cache + O(Delta) prefix reuse)
        self.bm25f = FieldedBM25FClean(
            self.turns,
            asst_char_cap=cfg.asst_head_cap,
            nonoverlap_dual_asst=True,
            asst_tail_cap=cfg.asst_tail_cap,
            use_cjk_stop_override=True,
            reuse_from=reuse_from.bm25f if reuse_from is not None else None,
        )
        self._readonly_idfs = self.bm25f.idfs

        # T3: Dual-track DF + Out-Edge Top-24 + df^-0.85 + V4 virtual edges (O(Delta) prefix reuse + lazy e2p/p2e)
        self.graph_2hop = UnifiedEntityEventGraph2Hop(
            self.turns,
            self.turn_sessions,
            self.is_note_flags,
            self.is_daily_flags,
            cutoff_turn=cutoff_turn,
            now_ns=snapshot_now_ns,
            v4_event_index=v4_event_index,
            out_edge_cap=cfg.out_edge_cap,
            max_v4_ev_degree=cfg.max_v4_ev_degree,
            degree_gamma=cfg.degree_gamma,
            asst_head_cap=cfg.asst_head_cap,
            asst_tail_cap=cfg.asst_tail_cap,
            enable_v4_virtual_edges=("v4_virtual_edge" not in cfg.drop_tracks),
            reuse_from=reuse_from.graph_2hop if reuse_from is not None else None,
        )

        # T4A: Temporal index (uses Layer-1 `_document_anchors` cache + O(Delta) prefix reuse)
        self.temporal = TemporalAnchorTrackClean(
            self.turns,
            self.turn_sessions,
            reuse_from=reuse_from.temporal if reuse_from is not None else None,
        )

        # T5: Single canonical EpisodeAux + SessionAuxData shared with SessionBroadTrackClean
        self.episode_aux = SnapshotEpisodeAux(
            self.turns,
            self.turn_sessions,
            self.turn_ids,
            self.turn_vecs,
            has_dense_vecs=self._has_dense_vecs,
        )
        self.session_aux: SessionAuxData = self.episode_aux.get_session_aux()
        self.session_broad = SessionBroadTrackClean(
            self.turns,
            self.turn_vecs,
            self.turn_sessions,
            session_aux=self.session_aux,
        )
        if self.session_aux.centroids is not None:
            self.session_broad.bind_session_aux(self.session_aux)

        # Reuse per-turn immutable record/fingerprint caches on strict prefix append
        self._fp_cache: dict[int, str] = {}
        self._record_cache: dict[int, MappingProxyType] = {}
        self._sent_sets_cache: dict[int, tuple[tuple[frozenset[str], ...], tuple[frozenset[str], ...]]] = {}
        if reuse_from is not None:
            self._fp_cache.update(reuse_from._fp_cache)
            self._record_cache.update(reuse_from._record_cache)
            self._sent_sets_cache.update(reuse_from._sent_sets_cache)
        self._tok_cache: TrustedTokCache | None = None

    def get_tok_cache(self) -> TrustedTokCache:
        if self._tok_cache is None:
            self._tok_cache = _mint_trusted_tok_cache(_token_rows(self.turns, self.turn_ids))
        return self._tok_cache

    def _get_safe_record_cached(self, local_idx: int) -> tuple[str, MappingProxyType]:
        rec = self._record_cache.get(local_idx)
        if rec is not None:
            return self._fp_cache[local_idx], rec
        t_vis = self.turns[local_idx]
        tid = self.turn_ids[local_idx]
        u_txt = _safe_str(t_vis.get("user"))
        a_txt = _safe_str(t_vis.get("assistant"))
        c_fp = compute_turn_content_fingerprint(tid, u_txt, a_txt)
        sent_sets = self._sent_sets_cache.get(local_idx)
        if sent_sets is None:
            sent_sets = _sent_sets_for_texts_cached(u_txt, a_txt[:800])
            self._sent_sets_cache[local_idx] = sent_sets
        u_sents, a_sents = sent_sets
        safe_record = MappingProxyType(
            {
                "id": tid,
                "session": self.turn_sessions[local_idx],
                "user": u_txt,
                "assistant": a_txt,
                "content_fingerprint": c_fp,
                "_u_sent_sets": u_sents,
                "_a_sent_sets": a_sents,
            }
        )
        self._fp_cache[local_idx] = c_fp
        self._record_cache[local_idx] = safe_record
        return c_fp, safe_record

    def can_prefix_reuse_for(
        self,
        new_elig: tuple[int, ...],
        new_state_sig: tuple[Any, ...],
        new_turns: Sequence[Mapping[str, Any]],
        cutoff_turn: int | None,
        cfg_sig: tuple[Any, ...],
        v4_event_index: Any,
    ) -> bool:
        """Strictly verify whether `new_elig` is a safe monotonic prefix extension of `self`.

        Returns False (forcing full from-scratch rebuild) on ANY:
          - revocation, edit, reschedule, deletion, or out-of-order insertion in the prefix
          - config mismatch
          - non-monotonic cutoff regression
        Note: `FieldedBM25FClean`, `TemporalAnchorTrackClean`, and `UnifiedEntityEventGraph2Hop`
        all safely handle monotonic `cutoff_turn` growth and live v4 virtual-edge re-resolution
        while automatically falling back inside `UnifiedEntityEventGraph2Hop` if DF thresholds shift.
        """
        old_n = self.n_docs
        new_n = len(new_elig)
        if old_n == 0 or new_n <= old_n:
            return False
        if self.cfg_sig != cfg_sig:
            return False
        if self.cutoff_turn is not None and cutoff_turn is not None and cutoff_turn < self.cutoff_turn:
            return False
        if new_elig[:old_n] != self.local_to_global or new_state_sig[:old_n] != self.state_sig:
            return False
        # Verify monotonic timestamps & stable DF thresholds on appended tail
        prev_max_ns = max(self.spoken_ns) if self.spoken_ns else 0
        tail_dialogue = 0
        for idx_t in range(old_n, new_n):
            t = new_turns[idx_t]
            ns = parse_utc_minute_ns(t.get("spoken_at") or t.get("time"))
            if ns is not None and int(ns) < prev_max_ns:
                return False
            if ns is not None and int(ns) > prev_max_ns:
                prev_max_ns = int(ns)
            if not _is_unsigned_note_turn(t) and not _is_daily_index_turn(t):
                tail_dialogue += 1
        new_n_dialogue = self.graph_2hop.n_dialogue + tail_dialogue
        new_max_p = max(6, min(30, int(0.08 * new_n_dialogue)))
        new_max_s = max(6, min(120, int(0.25 * new_n_dialogue)))
        if new_max_p != self.graph_2hop.max_df_plain or new_max_s != self.graph_2hop.max_df_strong:
            return False
        return True


class UnifiedRecallIndex:
    """Unified 5-Track Orthogonal Recall Index v2 with 3-Layer Safe Cache & Ablation Controls."""

    def __init__(
        self,
        turns: Sequence[Mapping[str, Any]],
        turn_vecs: Any,
        *,
        max_snapshots: int = 8,
    ) -> None:
        self._raw_turns = _validate_turns_sequence(turns)
        self.n_docs = len(self._raw_turns)
        clean_vecs, dense_dim = _validate_turn_vecs_2d(turn_vecs, self.n_docs)
        self._raw_turn_vecs = clean_vecs
        self._has_dense_vecs: bool = turn_vecs is not None
        self._dense_dim: int | None = dense_dim
        self._raw_vec_digests: tuple[bytes, ...] | None = (
            tuple(_vector_row_digest(clean_vecs[i]) for i in range(self.n_docs))
            if clean_vecs is not None
            else None
        )
        self._max_snapshots = max(1, int(max_snapshots))
        self._lock = Lock()
        self._snapshot_cache: OrderedDict[tuple[Any, ...], _UnifiedVerifiedSnapshot] = OrderedDict()
        self._mv_plan_cache: Any = None
        self._stats = {
            "layer2_hits": 0,
            "layer2_misses": 0,
            "layer2_evictions": 0,
            "layer3_incremental_reuses": 0,
            "layer3_full_rebuilds": 0,
        }

    def get_cache_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._snapshot_cache),
                "max_snapshots": self._max_snapshots,
                **self._stats,
            }

    def clear_cache(self) -> None:
        with self._lock:
            self._snapshot_cache.clear()
            for k in self._stats:
                self._stats[k] = 0

    def seed_prefix_snapshot(self, prev_snap: _UnifiedVerifiedSnapshot) -> None:
        """Seed a prior verified snapshot as a Layer-3 prefix candidate (strictly verified on use)."""
        if not isinstance(prev_snap, _UnifiedVerifiedSnapshot) or prev_snap.n_docs == 0:
            return
        if prev_snap.n_docs >= self.n_docs:
            return
        seed_key = ("__seed_prefix__", prev_snap.local_to_global, prev_snap.cutoff_turn, prev_snap.cfg_sig)
        with self._lock:
            if seed_key not in self._snapshot_cache:
                self._snapshot_cache[seed_key] = prev_snap
                while len(self._snapshot_cache) > self._max_snapshots:
                    self._snapshot_cache.popitem(last=False)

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
        elig_clean: Sequence[int],
        now_str: str,
        cutoff_turn: int | None,
    ) -> tuple[list[int], int, tuple[Any, ...]]:
        now_ns = _validate_now_str_strict(now_str)
        raw_turns = self._raw_turns
        verified: list[int] = []
        seen_tids: set[int] = set()
        state_entries: list[Any] = []
        for i in elig_clean:
            t = raw_turns[i]
            if explain_turn_ineligibility(t, now_ns) is not None:
                continue
            if cutoff_turn is not None:
                if _is_unsigned_note_turn(t):
                    pub_seq = _coerce_opt_int(t.get("publish_seq"))
                    if pub_seq is None:
                        pub_seq = _coerce_opt_int(t.get("source_turn"))
                    if pub_seq is None:
                        pub_seq = _coerce_opt_int(t.get("turn"))
                    if pub_seq is not None and pub_seq > cutoff_turn:
                        continue
                    ot = _coerce_ot_tuple(t.get("ot"))
                    if ot and max(ot) > cutoff_turn:
                        continue
                else:
                    turn_i = _coerce_opt_int(t.get("orig_turn"))
                    if turn_i is None:
                        turn_i = _coerce_opt_int(t.get("turn"))
                    if turn_i is not None and turn_i > cutoff_turn:
                        continue
            tid = parse_ascii_int_id(t["id"])
            if tid in seen_tids:
                raise ValueError(f"[R5-N01] Duplicate visible turn_id detected: {tid}")
            seen_tids.add(tid)
            verified.append(i)
            fields = tuple(_snapshot_field_sig(t.get(k, _FIELD_MISSING)) for k in _UNIFIED_STATE_FIELDS)
            vdig = self._raw_vec_digests[i] if self._raw_vec_digests is not None else b""
            state_entries.append((tid, fields, vdig))
        return verified, now_ns, tuple(state_entries)

    def _get_or_build_snapshot(
        self,
        elig_key: tuple[int, ...],
        now_ns: int,
        state_sig: tuple[Any, ...],
        *,
        cutoff_turn: int | None,
        cfg: UnifiedRecallConfig,
        v4_event_index: Any = None,
    ) -> tuple[_UnifiedVerifiedSnapshot, bool]:
        v4_sig = (
            tuple(sorted((ev, tuple(sorted(st.all_ev_rids))) for ev, st in v4_event_index.states_by_ev.items()))
            if v4_event_index is not None and getattr(v4_event_index, "states_by_ev", None)
            else ()
        )
        cfg_sig = (
            cfg.asst_head_cap,
            cfg.asst_tail_cap,
            cfg.out_edge_cap,
            cfg.max_v4_ev_degree,
            cfg.degree_gamma,
            "v4_virtual_edge" not in cfg.drop_tracks,
        )
        cache_key = (elig_key, state_sig, cutoff_turn, cfg_sig, v4_sig)
        with self._lock:
            snap = self._snapshot_cache.get(cache_key)
            if snap is not None:
                self._snapshot_cache.move_to_end(cache_key)
                self._stats["layer2_hits"] += 1
                return snap, True

            self._stats["layer2_misses"] += 1
            vis_turns = [self._raw_turns[i] for i in elig_key]
            vis_vecs = MultiPathRecallIndexClean._slice_visible_vecs(
                self._raw_turn_vecs, elig_key, expected_dim=self._dense_dim
            )

            # Layer 3 safe prefix-append candidate search (strictly falls back to full build on any violation)
            reuse_candidate: _UnifiedVerifiedSnapshot | None = None
            for prev_snap in reversed(self._snapshot_cache.values()):
                if prev_snap.can_prefix_reuse_for(
                    elig_key, state_sig, vis_turns, cutoff_turn, cfg_sig, v4_event_index
                ):
                    reuse_candidate = prev_snap
                    break

            snap = _UnifiedVerifiedSnapshot(
                vis_turns,
                vis_vecs,
                local_to_global=elig_key,
                snapshot_now_ns=now_ns,
                cutoff_turn=cutoff_turn,
                inherited_dense_dim=self._dense_dim,
                cfg=cfg,
                v4_event_index=v4_event_index,
                state_sig=state_sig,
                reuse_from=reuse_candidate,
            )
            if reuse_candidate is not None:
                self._stats["layer3_incremental_reuses"] += 1
            else:
                self._stats["layer3_full_rebuilds"] += 1

            self._snapshot_cache[cache_key] = snap
            while len(self._snapshot_cache) > self._max_snapshots:
                self._snapshot_cache.popitem(last=False)
                self._stats["layer2_evictions"] += 1
            return snap, False

    def count_eligible(
        self,
        now_str: str,
        elig_indices: Sequence[int] | None = None,
        *,
        cutoff_turn: int | None = None,
    ) -> int:
        _validate_turns_sequence(self._raw_turns)
        elig_clean = self._normalize_elig(elig_indices)
        verified, _now_ns, _sig = self._verify_elig_for_now(elig_clean, now_str, cutoff_turn)
        return len(verified)

    def retrieve(
        self,
        query: Any,
        q_vec: Any,
        now_str: Any,
        elig_indices: Sequence[int] | None = None,
        *,
        cfg: UnifiedRecallConfig | None = None,
        cutoff_turn: int | None = None,
        v4_event_index: Any = None,
        loaded_mv_sidecar: Any = None,
        q_vec_512: Any = None,
    ) -> MultiPathResult:
        """Run unified 5-track orthogonal recall over L0-verified visible turns."""
        t0 = time.perf_counter()
        now_ns_checked = _validate_now_str_strict(now_str)
        if q_vec is not None:
            if self._dense_dim is not None:
                _sanitize_vec_1d(q_vec, self._dense_dim)
            else:
                _validate_q_vec_1d_standalone(q_vec)
        _validate_turns_sequence(self._raw_turns)

        eff_cfg = cfg if cfg is not None else UnifiedRecallConfig()
        if eff_cfg.max_pool is not None and eff_cfg.max_pool <= 0:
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

        elig_clean = self._normalize_elig(elig_indices)
        elig_verified, now_ns, state_sig = self._verify_elig_for_now(elig_clean, now_str, cutoff_turn)
        if not elig_verified:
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

        snap, from_cache_hit = self._get_or_build_snapshot(
            tuple(elig_verified),
            now_ns,
            state_sig,
            cutoff_turn=cutoff_turn,
            cfg=eff_cfg,
            v4_event_index=v4_event_index,
        )
        return self._retrieve_on_snapshot(
            snap,
            query,
            q_vec,
            now_str,
            eff_cfg,
            effective_now_ns=now_ns,
            from_cache_hit=from_cache_hit,
            t0=t0,
            loaded_mv_sidecar=loaded_mv_sidecar,
            q_vec_512=q_vec_512,
        )

    @staticmethod
    def _append_cands(
        cands: Sequence[int],
        max_pool: int,
        selected_set: set[int],
        entry_source: dict[int, str],
        source_name: str,
        track_counts: dict[str, int],
        count_key: str,
        *,
        limit: int,
    ) -> int:
        taken = 0
        for i in cands:
            if len(selected_set) >= max_pool or taken >= limit:
                break
            if i in selected_set:
                continue
            selected_set.add(i)
            entry_source[i] = source_name
            track_counts[count_key] += 1
            taken += 1
        return taken

    def _retrieve_on_snapshot(
        self,
        snap: _UnifiedVerifiedSnapshot,
        query: Any,
        q_vec: Any,
        now_str: str,
        cfg: UnifiedRecallConfig,
        *,
        effective_now_ns: int,
        from_cache_hit: bool,
        t0: float,
        loaded_mv_sidecar: Any = None,
        q_vec_512: Any = None,
    ) -> MultiPathResult:
        n_docs = snap.n_docs
        target_pool = cfg.max_pool if cfg.max_pool is not None else adaptive_pool_size(n_docs)
        max_pool = min(target_pool, n_docs)
        if max_pool <= 0:
            return MultiPathResult(
                (),
                (),
                0,
                MappingProxyType({}),
                False,
                False,
                0.0,
                0.0,
                visible_idfs=snap._readonly_idfs,
                elig_global_indices=snap.local_to_global,
                effective_now_ns=effective_now_ns,
                from_cache_hit=from_cache_hit,
            )

        dropped = cfg.resolved_drop_tracks()
        drop_t1 = "dense_sem" in dropped
        drop_t2 = "lex_bm25f" in dropped
        if drop_t1 and drop_t2:
            drop_t1 = False  # Core-2 safety: never disable both T1 and T2 simultaneously

        dim = _vec_dim(snap.turn_vecs)
        if snap._has_dense_vecs and not drop_t1:
            q_clean = _sanitize_vec_1d(q_vec, dim)
        else:
            q_clean = _sanitize_vec_1d(None, dim)

        # Stage 1: Core-2 (T1 Dense + T2 Non-Overlap BM25F)
        if _HAS_NUMPY and isinstance(snap.turn_vecs, np.ndarray):
            if drop_t1:
                dense_scores: Any = np.zeros(n_docs, dtype=np.float64)
            else:
                dense_raw = snap.turn_vecs @ q_clean
                dense_scores = np.nan_to_num(
                    dense_raw.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0
                )
            lex_scores: Any = (
                np.zeros(n_docs, dtype=np.float64) if drop_t2 else snap.bm25f.score_all(query)
            )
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
            base_rel: Any = (ln if drop_t1 else (dn if drop_t2 else 0.65 * dn + 0.35 * ln))
            stage1_order = np.argsort(-base_rel, kind="mergesort").tolist()
        else:
            if drop_t1 or snap.turn_vecs is None:
                dense_scores = [0.0] * n_docs
            else:
                dense_scores = [
                    v if math.isfinite(v) else 0.0 for v in (_py_dot(tv, q_clean) for tv in snap.turn_vecs)
                ]
            lex_scores = [0.0] * n_docs if drop_t2 else snap.bm25f.score_all(query)
            dense_order = sorted(range(n_docs), key=lambda i: (-dense_scores[i], i))
            lex_order = sorted(range(n_docs), key=lambda i: (-lex_scores[i], i))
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
                ((lex_scores[i] - l_lo) / l_span if lex_scores[i] > 0.0 else 0.0)
                if drop_t1
                else (
                    (dense_scores[i] - d_lo) / d_span
                    if drop_t2
                    else 0.65 * ((dense_scores[i] - d_lo) / d_span)
                    + 0.35 * (((lex_scores[i] - l_lo) / l_span) if lex_scores[i] > 0.0 else 0.0)
                )
                for i in range(n_docs)
            ]
            stage1_order = sorted(range(n_docs), key=lambda i: (-base_rel[i], i))

        # T1b: Fixed Stage-1 Top-64/80 Pure-Dialogue 2-Step Sinkhorn `sem_rsa`
        aux = snap.episode_aux
        sc_aux = snap.session_aux
        if (not drop_t1) and ("sem_rsa" not in dropped) and snap._has_dense_vecs:
            unit_src = aux.unit_vecs if aux.has_vecs else aux.py_unit_vecs
            rsa_scores, rsa_z, rsa_lift, in_rsa_top80, rsa_indices = compute_sem_rsa(
                q_clean,
                unit_src,
                stage1_order,
                snap.is_note_flags,
                snap.is_daily_flags,
                top_k=cfg.rsa_top_k,
                tau=cfg.rsa_tau,
                iters=cfg.rsa_iters,
            )
        else:
            if _HAS_NUMPY:
                rsa_scores = np.zeros(n_docs, dtype=np.float64)
                rsa_z = np.zeros(n_docs, dtype=np.float64)
                rsa_lift = np.zeros(n_docs, dtype=np.float64)
                in_rsa_top80 = np.zeros(n_docs, dtype=np.float64)
            else:
                rsa_scores = [0.0] * n_docs
                rsa_z = [0.0] * n_docs
                rsa_lift = [0.0] * n_docs
                in_rsa_top80 = [0.0] * n_docs
            rsa_indices = ()

        # T5 local-episode context scores (ctx5/ctx9)
        d_unit, ctx5_scores, ctx9_scores, ctx_blend, ctx_order = score_local_episode_ctx(
            aux,
            dense_scores,
            q_clean,
            has_dense_vecs=snap._has_dense_vecs and not drop_t1,
        )

        # Query temporal & broad-summary analysis
        q_str = _safe_str(query).strip()
        now_date = _parse_utc_date(now_str)
        now_ord = now_date.toordinal() if now_date is not None else None
        q_anc = extract_temporal_anchors_rc2(q_str, now_date, respect_negation=True)
        has_explicit_q_time = bool(
            q_anc["intervals"] or q_anc["months"] or q_anc["years"] or q_anc["weekdays"]
        )
        is_ordering_q = has_ordering_cue(q_str)
        has_broad_cue = has_broad_summary_cue(q_str) and not _has_explicit_negated_cue(q_str, BROAD_SUMMARY_RE)

        # Compute Stage-1 Top-30 normalized session entropy (strictly for >=0.97 broad trigger & soft cap)
        top30 = stage1_order[:30]
        n_active_sess = len(aux.sess_turns)
        if top30 and n_active_sess > 1:
            cnts30 = Counter(snap.turn_sessions[i] for i in top30)
            tot30 = float(len(top30))
            ent = -sum((c / tot30) * math.log(c / tot30) for c in cnts30.values() if c > 0)
            max_ent = math.log(min(len(top30), n_active_sess))
            sess_entropy = ent / max_ent if max_ent > 1e-9 else 0.0
            top1_share = max(cnts30.values()) / tot30
        else:
            sess_entropy = 0.0
            top1_share = 1.0 if top30 else 0.0

        broad_eligible = (
            bool(q_str)
            and not _has_explicit_negated_cue(q_str, BROAD_SUMMARY_RE)
            and (has_broad_cue or (sess_entropy >= cfg.broad_entropy_threshold))
        )

        # Density-aware temporal match check (<0.1ms O(N) integer scan): distinguish dense
        # full-month/year intervals (>=120 exact matching turns) from sparse/future intervals.
        dense_temporal_match = False
        if has_explicit_q_time and target_pool >= 120:
            ivs = q_anc.get("intervals") or ()
            q_months = set(q_anc.get("months") or ())
            q_years = set(q_anc.get("years") or ())
            q_wds = set(q_anc.get("weekdays") or ())
            utt_ord = snap.temporal.utt_ord
            utt_month = snap.temporal.utt_month
            utt_year = snap.temporal.utt_year
            utt_wd = snap.temporal.utt_weekday
            t_match_cnt = 0
            for i_t in range(n_docs):
                o_t = utt_ord[i_t]
                hit_t = False
                if o_t is not None and ivs:
                    for iv in ivs:
                        if iv[0] <= o_t <= iv[1]:
                            hit_t = True
                            break
                if not hit_t and q_months and utt_month[i_t] in q_months:
                    hit_t = True
                if not hit_t and q_years and utt_year[i_t] in q_years:
                    hit_t = True
                if not hit_t and q_wds and utt_wd[i_t] in q_wds:
                    hit_t = True
                if hit_t:
                    t_match_cnt += 1
                    if t_match_cnt >= 120:
                        dense_temporal_match = True
                        break

        # Compute exact closed-form quotas summing to max_pool
        uq = compute_unified_quotas(
            target_pool,
            max_pool,
            has_explicit_q_time=has_explicit_q_time,
            has_ordering_cue=is_ordering_q,
            has_broad_eligible=broad_eligible,
            dense_temporal_match=dense_temporal_match,
            drop_tracks=dropped,
            explicit_temp_quota_240=cfg.resolved_temp_quota_240(),
            t5_quota_240=cfg.resolved_t5_quota_240(),
            recency_k=cfg.resolved_recency_k(),
            ordering_cue_max_seats=cfg.ordering_cue_max_seats,
            broad_max_seats=cfg.broad_max_seats,
        )

        core_base_cap = uq["core_base_cap"]
        q_t3 = uq["t3"]
        q_t4a = uq["t4a"]
        q_t5 = uq["t5"]
        q_rec = uq["recency_tail"]
        q_ctx = uq["ctx_episode"]
        q_ep_spine = uq["episode_spine"]
        q_broad = uq["session_broad"]

        # Optional Track 3A Quota-Isolated MultiView Sidecar (`<=10%` & `<=24` tail seats, 1 vote/turn)
        mv_enabled = (
            loaded_mv_sidecar is not None
            and (cfg.enable_mv_sidecar or is_unified_mv_sidecar_enabled())
            and "mv_sidecar" not in dropped
        )
        fast_mv: Any = None
        q_mv = 0
        if mv_enabled:
            from ..steno_v3.multiview_sidecar import is_valid_loaded_sidecar
            from ._mv_sidecar_fast import UnifiedMVPlanCache, score_compiled_plan

            eff_q512 = q_vec_512 if q_vec_512 is not None else q_clean
            if eff_q512 is not None and is_valid_loaded_sidecar(loaded_mv_sidecar, expected_dim=512):
                if self._mv_plan_cache is None:
                    self._mv_plan_cache = UnifiedMVPlanCache(max_entries=16)
                mv_plan = self._mv_plan_cache.get_or_compile(snap, loaded_mv_sidecar)
                if bool(mv_plan.is_fresh_mask.any()):
                    fast_mv = score_compiled_plan(mv_plan, eff_q512)
                    raw_q_mv = min(
                        max(0, int(cfg.mv_sidecar_max_seats)),
                        int(math.floor(max(0.0, min(0.10, float(cfg.mv_sidecar_quota_pct))) * max_pool)),
                    )
                    q_mv = raw_q_mv
                    min_core_floor = max(1, int(math.ceil(0.45 * max_pool)))
                    if raw_q_mv > 0 and core_base_cap > min_core_floor:
                        core_base_cap -= min(raw_q_mv, core_base_cap - min_core_floor)

        # Core-2 Admission (T1+T2 2:1 interleave with crowded-only soft cap M=3)
        eff_soft_cap = 3 if (n_active_sess >= 6 and top1_share > 0.50) else 0
        if drop_t2:
            base_core, overflow_core = weighted_interleave_union_capped(
                dense_order,
                [],
                core_base_cap,
                turn_sessions=snap.turn_sessions,
                session_soft_cap=eff_soft_cap,
                valid_lex=set(),
            )
        elif drop_t1:
            base_core, overflow_core = weighted_interleave_union_capped(
                lex_order,
                [],
                core_base_cap,
                turn_sessions=snap.turn_sessions,
                session_soft_cap=eff_soft_cap,
                valid_lex=set(),
            )
        else:
            base_core, overflow_core = weighted_interleave_union_capped(
                dense_order,
                lex_order,
                core_base_cap,
                turn_sessions=snap.turn_sessions,
                session_soft_cap=eff_soft_cap,
                valid_lex=lex_pos_set,
            )

        selected_set: set[int] = set(base_core)
        entry_source: dict[int, str] = {i: "base_core" for i in base_core}
        track_counts: dict[str, int] = {
            "base_core": len(base_core),
            "recency_tail": 0,
            "entity_event_2hop": 0,
            "temporal_due": 0,
            "ordering_cue": 0,
            "ctx_episode": 0,
            "episode_spine": 0,
            "session_broad": 0,
            "base_backfill": 0,
        }

        dense_top_set = set(dense_order[:max_pool]) if not drop_t1 else set()
        lex_top_set = {i for i in lex_order[:max_pool] if i in lex_pos_set} if not drop_t2 else set()
        elig_indices = list(range(n_docs))
        elig_set = set(elig_indices)

        # T5-Sub1: Recency tail (guaranteed inside T5 budget; prefers real dialogue turns)
        recency_score_map: dict[int, float] = {}
        rec_indep_hits: set[int] = set()
        excl_rec = set(selected_set)
        t5_used = 0
        if q_rec > 0:
            rec_cands = [
                i for i in aux.latest_order if not snap.is_note_flags[i] and not snap.is_daily_flags[i]
            ][:q_rec]
            if not rec_cands:
                rec_cands = list(aux.latest_order[:q_rec])
            for r_i, idx in enumerate(rec_cands):
                recency_score_map[idx] = 1.0 / (1.0 + 0.5 * r_i)
            rec_indep_hits = set(rec_cands)
            t5_used += self._append_cands(
                rec_cands, max_pool, selected_set, entry_source, "recency_tail", track_counts, "recency_tail", limit=q_rec
            )

        # T3: Unified Dual-Track Entity + V4 Virtual-Edge 2-Hop PPR
        act_map: dict[int, float] = {}
        bridge_cnt_map: dict[int, int] = {}
        bridge_ents_per_doc: dict[int, set[str]] = {}
        v4_bridge_hits: set[int] = set()
        top1_seed_idx = stage1_order[0] if stage1_order else None
        excl_t3 = set(selected_set)
        if q_t3 > 0:
            seeds = stage1_order[: cfg.seed_top_k]
            seed_scs = [float(base_rel[i]) for i in seeds]
            cands_t3, act_map, bridge_cnt_map, bridge_ents_per_doc, v4_bridge_hits = snap.graph_2hop.expand(
                query,
                elig_set,
                seeds,
                seed_scs,
                turn_vecs=snap.turn_vecs,
                max_candidates=q_t3,
                exclude_indices=selected_set,
                ppr_steps=cfg.ppr_steps,
                ppr_alpha=cfg.ppr_alpha,
            )
            self._append_cands(
                cands_t3,
                max_pool,
                selected_set,
                entry_source,
                "entity_event_2hop",
                track_counts,
                "entity_event_2hop",
                limit=q_t3,
            )

        # T4A: Historical Temporal (explicit-date elastic borrow OR ordering_cue <=10; 0 otherwise)
        temp_score_map: dict[int, float] = {}
        temp_triggered = False
        temp_indep_hits: set[int] = set()
        ordering_indep_hits: set[int] = set()
        excl_t4 = set(selected_set)
        if q_t4a > 0:
            if has_explicit_q_time and "explicit_time" not in dropped:
                cands_t4, temp_score_map, temp_indep_hits = retrieve_explicit_temporal_rc2(
                    snap.temporal,
                    aux,
                    q_anc,
                    now_ord,
                    base_rel,
                    ctx_blend,
                    stage1_order,
                    max_candidates=q_t4a,
                    exclude_indices=selected_set,
                )
                temp_triggered = bool(temp_score_map)
                self._append_cands(
                    cands_t4,
                    max_pool,
                    selected_set,
                    entry_source,
                    "temporal_due",
                    track_counts,
                    "temporal_due",
                    limit=q_t4a,
                )
            elif is_ordering_q and "ordering_cue" not in dropped:
                cands_ord, temp_score_map, temp_triggered, ordering_indep_hits = snap.temporal.retrieve(
                    query,
                    now_str,
                    elig_indices,
                    base_rel,
                    max_candidates=q_t4a,
                    exclude_indices=selected_set,
                )
                temp_indep_hits = set(ordering_indep_hits)
                self._append_cands(
                    cands_ord,
                    max_pool,
                    selected_set,
                    entry_source,
                    "ordering_cue",
                    track_counts,
                    "ordering_cue",
                    limit=q_t4a,
                )

        # T5: Hierarchical Session Centroids (Single canonical SessionAuxData)
        doc_sess_cent, sess_scores_hier, top_sids = score_sessions_hierarchical(
            sc_aux,
            q_clean,
            lex_scores,
            base_rel,
            selected_set,
            temp_score_map,
            has_explicit_q_time=has_explicit_q_time,
        )

        # T5-Sub2: ctx_episode
        ctx_indep_hits: set[int] = set()
        excl_ctx = set(selected_set)
        eff_q_ctx = min(q_ctx, max(0, q_t5 - t5_used))
        if eff_q_ctx > 0 and ctx_order:
            ctx_indep_hits = set(ctx_order[: max(eff_q_ctx, 20)])
            ctx_cands = [i for i in ctx_order[: max(eff_q_ctx * 4, 80)] if i not in selected_set]
            t5_used += self._append_cands(
                ctx_cands, max_pool, selected_set, entry_source, "ctx_episode", track_counts, "ctx_episode", limit=eff_q_ctx
            )

        # T5-Sub3: Purified episode_spine (episode_cluster + sess_spine within unified T5 budget)
        ep_cluster_score_map: dict[int, float] = {}
        spine_score_map: dict[int, float] = {}
        ep_spine_indep_hits: set[int] = set()
        excl_ep_spine = set(selected_set)
        # Allow episode_spine to borrow unused ctx_episode seats within q_t5 (never exceeding q_t5 - q_broad)
        eff_q_ep_spine = (
            0
            if ("episode_spine" in dropped)
            else min(max(q_ep_spine, q_t5 - t5_used - q_broad), max(0, q_t5 - t5_used))
        )
        if eff_q_ep_spine > 0:
            q_ep_part = max(1, eff_q_ep_spine - min(5, eff_q_ep_spine // 5))
            # Map unified T4A (`temporal_due` / `ordering_cue` / high temporal match) -> `temporal`,
            # and promote verified orthogonal multi-track anchors in multi-hit sessions (`>=2` hits,
            # enabling 3A bracket gap-fill without flooding singletons) + Top-8 T3 entity bridges.
            ep_entry_source: dict[int, str] = {}
            ep_aux_anchor_scores: dict[int, float] = {}
            max_act = max(act_map.values()) if act_map else 0.0
            anchor_k = 40 if target_pool >= 240 else (28 if target_pool >= 180 else 20)
            s1_head = set(stage1_order[:anchor_k])
            sess_sel_cnt = Counter(snap.turn_sessions[loc] for loc in selected_set)
            t3_singletons: list[tuple[float, int]] = []
            for loc in selected_set:
                es = entry_source.get(loc, "")
                if es in ("temporal_due", "ordering_cue", "temporal") or float(temp_score_map.get(loc, 0.0)) >= 0.50:
                    ep_entry_source[loc] = "temporal"
                else:
                    ep_entry_source[loc] = es
                    if (not has_explicit_q_time) and (loc not in s1_head):
                        in_d = loc in dense_top_set
                        in_l = loc in lex_top_set
                        act_v = float(act_map.get(loc, 0.0))
                        act_n = (act_v / max_act) if max_act > 1e-9 else 0.0
                        if in_d and in_l and sess_sel_cnt[snap.turn_sessions[loc]] >= 2:
                            ep_entry_source[loc] = "facet_rescue"
                            ep_aux_anchor_scores[loc] = max(0.55, min(1.0, 0.65 * float(base_rel[loc]) + 0.35 * act_n))
                        elif es == "entity_event_2hop" and act_v > 0.0:
                            t3_singletons.append((0.40 * float(base_rel[loc]) + 0.60 * act_n, loc))
            if not has_explicit_q_time:
                t3_singletons.sort(key=lambda kv: (-kv[0], kv[1]))
                for raw_sc, loc in t3_singletons[:8]:
                    ep_entry_source[loc] = "facet_rescue"
                    ep_aux_anchor_scores[loc] = min(1.0, 0.50 + 0.40 * raw_sc)
            ep_cands, ep_cluster_score_map, ep_ih = retrieve_episode_cluster_rc2(
                aux,
                base_rel,
                ctx_blend,
                stage1_order,
                selected_set,
                ep_entry_source,
                temp_score_map,
                ep_aux_anchor_scores,
                target_pool=target_pool,
                has_explicit_q_time=has_explicit_q_time,
                max_candidates=q_ep_part,
            )
            added_ep = self._append_cands(
                ep_cands,
                max_pool,
                selected_set,
                entry_source,
                "episode_spine",
                track_counts,
                "episode_spine",
                limit=q_ep_part,
            )
            t5_used += added_ep
            rem_sp = min(eff_q_ep_spine - added_ep, max(0, q_t5 - t5_used))
            sp_ih: set[int] = set()
            if rem_sp > 0 and sess_scores_hier is not None:
                sp_cands, spine_score_map, sp_ih = retrieve_session_spine(
                    aux,
                    sc_aux,
                    sess_scores_hier,
                    top_sids,
                    base_rel,
                    ctx_blend,
                    selected_set,
                    temp_score_map,
                    max_candidates=rem_sp,
                )
                t5_used += self._append_cands(
                    sp_cands,
                    max_pool,
                    selected_set,
                    entry_source,
                    "episode_spine",
                    track_counts,
                    "episode_spine",
                    limit=rem_sp,
                )
            ep_spine_indep_hits = ep_ih | sp_ih

        # T5-Sub4: High-entropy (>=0.97) or explicit-summary session_broad (<=6 seats, single SessionAuxData)
        sess_score_map: dict[int, float] = {}
        sess_triggered = False
        sess_indep_hits: set[int] = set()
        excl_broad = set(selected_set)
        eff_q_broad = min(q_broad, max(0, q_t5 - t5_used))
        if eff_q_broad > 0 and broad_eligible:
            cands_broad, sess_score_map, sess_triggered, _ent_sb, sess_indep_hits = snap.session_broad.retrieve(
                query,
                q_clean,
                elig_indices,
                stage1_order,
                base_rel,
                max_candidates=eff_q_broad,
                entropy_threshold=cfg.broad_entropy_threshold,
                exclude_indices=selected_set,
                top1_share_threshold=1.01,  # Strictly disable crowded-monopoly trigger in unified v2
            )
            if sess_triggered:
                t5_used += self._append_cands(
                    cands_broad,
                    max_pool,
                    selected_set,
                    entry_source,
                    "session_broad",
                    track_counts,
                    "session_broad",
                    limit=eff_q_broad,
                )
            else:
                sess_indep_hits = set()

        # Track 3A: Quota-isolated MultiView Sidecar tail rescue (sidecar-only misses, <=10% & <=24, 1 vote/turn)
        mv_rescue_map: dict[int, float] = {}
        mv_indep_hits: set[int] = set()
        excl_mv = set(selected_set)
        if fast_mv is not None and q_mv > 0:
            track_counts["mv_sidecar"] = 0
            r_arr = fast_mv.mv_turn_rescue_z
            mv_scored = [
                (float(r_arr[loc]), loc)
                for loc in range(n_docs)
                if not snap.is_note_flags[loc]
                and not snap.is_daily_flags[loc]
                and math.isfinite(float(r_arr[loc]))
                and float(r_arr[loc]) > 0.0
            ]
            mv_scored.sort(key=lambda kv: (-kv[0], kv[1]))
            for sc_v, loc in mv_scored[: max(q_mv * 3, 48)]:
                mv_rescue_map[loc] = sc_v
                mv_indep_hits.add(loc)
            mv_novel = [loc for _, loc in mv_scored if loc not in selected_set]
            self._append_cands(
                mv_novel,
                max_pool,
                selected_set,
                entry_source,
                "mv_sidecar",
                track_counts,
                "mv_sidecar",
                limit=q_mv,
            )

        # 100% Return All Unused Auxiliary Seats to Core-2 (`overflow_core` first, then full Core-2 interleave)
        if len(selected_set) < max_pool and overflow_core:
            self._append_cands(
                overflow_core,
                max_pool,
                selected_set,
                entry_source,
                "base_backfill",
                track_counts,
                "base_backfill",
                limit=max_pool - len(selected_set),
            )
        if len(selected_set) < max_pool:
            if drop_t2:
                full_base = dense_order[:max_pool]
            elif drop_t1:
                full_base = lex_order[:max_pool]
            else:
                full_base = MultiPathRecallIndexClean._weighted_interleave_union(
                    dense_order, lex_order, max_pool, valid_lex=lex_pos_set
                )
            self._append_cands(
                full_base,
                max_pool,
                selected_set,
                entry_source,
                "base_backfill",
                track_counts,
                "base_backfill",
                limit=max_pool - len(selected_set),
            )
        # Final safety closure if lex_pos_set was sparse under drop_t1
        if len(selected_set) < max_pool:
            self._append_cands(
                stage1_order,
                max_pool,
                selected_set,
                entry_source,
                "base_backfill",
                track_counts,
                "base_backfill",
                limit=max_pool - len(selected_set),
            )

        # Orthogonal 5-Track Pool Ordering (same-family <= 1 consensus vote)
        pool_indices, fusion_scores, channel_consensus_map = compute_unified_fusion(
            list(selected_set),
            dense_scores,
            lex_scores,
            ctx5_scores,
            ctx9_scores,
            base_rel,
            rsa_z_scores=rsa_z,
            act_map=act_map,
            temp_score_map=temp_score_map,
            ep_cluster_score_map=ep_cluster_score_map,
            spine_score_map=spine_score_map,
            doc_sess_cent=doc_sess_cent,
            recency_score_map=recency_score_map,
            broad_indep_hits=sess_indep_hits,
            has_explicit_q_time=has_explicit_q_time,
            dedup_l1_rsa_weight=cfg.resolved_dedup_l1_rsa_weight(),
            mv_rescue_map=mv_rescue_map if mv_rescue_map else None,
        )

        n_pool = len(pool_indices)
        span_map, latest_map, contrast_map = snap.graph_2hop.compute_entity_temporal_features(
            query, pool_indices, elig_indices, top1_seed_idx, bridge_ents_per_doc
        )

        # Pool statistics (using ref_stat_k=120 slice when pool > 120 for zero distribution drift)
        stat_indices = pool_indices[:120] if n_pool > 120 else pool_indices
        n_stat = len(stat_indices)
        if _HAS_NUMPY and isinstance(dense_scores, np.ndarray):
            p_arr = np.asarray(stat_indices, dtype=np.int32)
            p_d = dense_scores[p_arr]
            p_l = lex_scores[p_arr]
            d_mean, d_std, d_max = float(p_d.mean()), float(p_d.std()), float(p_d.max())
            b_mean, b_std, b_max = float(p_l.mean()), float(p_l.std()), float(p_l.max())
        else:
            p_d_l = [float(dense_scores[i]) for i in stat_indices]
            p_l_l = [float(lex_scores[i]) for i in stat_indices]
            d_mean = sum(p_d_l) / n_stat
            b_mean = sum(p_l_l) / n_stat
            d_std = math.sqrt(sum((x - d_mean) ** 2 for x in p_d_l) / n_stat)
            b_std = math.sqrt(sum((x - b_mean) ** 2 for x in p_l_l) / n_stat)
            d_max, b_max = max(p_d_l), max(p_l_l)

        graph_indep_set = {idx for idx, v in act_map.items() if v > 0.0}

        def _diag(q_v: int, indep_s: set[int], excl_b: set[int], adm_v: int) -> MappingProxyType:
            novel = len(indep_s - excl_b)
            overlap = len(indep_s & excl_b)
            return MappingProxyType(
                {
                    "quota": q_v,
                    "independent_hits": len(indep_s),
                    "novel_available": novel,
                    "overlap_with_prior": overlap,
                    "admitted_new": adm_v,
                    "quota_capped": max(0, novel - adm_v),
                }
            )

        track_diagnostics = MappingProxyType(
            {
                "core_2": MappingProxyType(
                    {
                        "quota": core_base_cap,
                        "admitted_base": track_counts["base_core"],
                        "admitted_backfill": track_counts["base_backfill"],
                        "total_seats": track_counts["base_core"] + track_counts["base_backfill"],
                    }
                ),
                "entity_event_2hop": _diag(q_t3, graph_indep_set, excl_t3, track_counts["entity_event_2hop"]),
                "temporal_due": _diag(
                    q_t4a,
                    temp_indep_hits,
                    excl_t4,
                    track_counts["temporal_due"] + track_counts["ordering_cue"],
                ),
                "recency_tail": _diag(q_rec, rec_indep_hits, excl_rec, track_counts["recency_tail"]),
                "ctx_episode": _diag(q_ctx, ctx_indep_hits, excl_ctx, track_counts["ctx_episode"]),
                "episode_spine": _diag(
                    q_ep_spine, ep_spine_indep_hits, excl_ep_spine, track_counts["episode_spine"]
                ),
                "session_broad": _diag(q_broad, sess_indep_hits, excl_broad, track_counts["session_broad"]),
                "sem_rsa": MappingProxyType({"competition_size": len(rsa_indices), "top_k": cfg.rsa_top_k}),
            }
        )

        independent_channel_hits = MappingProxyType(
            {
                "dense": len(dense_top_set),
                "bm25f": len(lex_top_set),
                "entity_event_2hop": len(graph_indep_set),
                "temporal_due": len(temp_indep_hits),
                "recency_tail": len(rec_indep_hits),
                "ctx_episode": len(ctx_indep_hits),
                "episode_spine": len(ep_spine_indep_hits),
                "session_broad": len(sess_indep_hits),
            }
        )

        inv_nd = 1.0 / float(max(1, n_docs))
        candidates: list[MultiPathCandidate] = []
        for local_i in pool_indices:
            g_i = snap.local_to_global[local_i]
            tid = snap.turn_ids[local_i]
            d_val = float(dense_scores[local_i])
            l_val = float(lex_scores[local_i])
            d_rk = int(dense_rank_arr[local_i])
            l_rk = int(lex_rank_arr[local_i])

            srcs: list[str] = []
            if local_i in dense_top_set:
                srcs.append("dense")
            if local_i in lex_top_set:
                srcs.append("bm25f")
            if local_i in graph_indep_set:
                srcs.append("graph_2hop")
            if local_i in temp_indep_hits:
                srcs.append("temporal")
            if local_i in rec_indep_hits:
                srcs.append("recency_tail")
            if local_i in ctx_indep_hits:
                srcs.append("ctx_episode")
            if local_i in ep_spine_indep_hits:
                srcs.append("episode_spine")
            if local_i in sess_indep_hits:
                srcs.append("session_broad")
            if local_i in mv_indep_hits:
                srcs.append("mv_sidecar")
            if not srcs:
                srcs.append("dense")

            c_fp, safe_record = snap._get_safe_record_cached(local_i)
            c5_v = float(ctx5_scores[local_i])
            c9_v = float(ctx9_scores[local_i])
            du_v = float(d_unit[local_i])
            lift_v = c5_v - du_v
            sc_v = float(doc_sess_cent[local_i]) if doc_sess_cent is not None else 0.0
            sp_v = float(spine_score_map.get(local_i, 0.0))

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
                "channel_hit_count": float(channel_consensus_map.get(local_i, 1.0)),
                "entity_temporal_span": float(span_map.get(local_i, 0.0)),
                "is_entity_latest_mention": float(latest_map.get(local_i, 0.0)),
                "seed_to_cand_time_contrast": float(contrast_map.get(local_i, 0.0)),
                # Unified 5-Track orthogonal signals
                "dense_rank": float(d_rk),
                "bm25f_rank": float(l_rk) if l_val > 0.0 else 0.0,
                "sem_rsa_score": float(rsa_scores[local_i]),
                "sem_rsa_z": float(rsa_z[local_i]),
                "sem_rsa_lift": float(rsa_lift[local_i]),
                "in_rsa_top80": float(in_rsa_top80[local_i]),
                "v4_ev_bridge_hit": 1.0 if local_i in v4_bridge_hits else 0.0,
                "ctx5_cos": c5_v if math.isfinite(c5_v) else 0.0,
                "ctx9_cos": c9_v if math.isfinite(c9_v) else 0.0,
                "ctx_lift": lift_v if math.isfinite(lift_v) else 0.0,
                "temp_kernel": float(temp_score_map.get(local_i, 0.0)),
                "ep_cluster_score": float(ep_cluster_score_map.get(local_i, 0.0)),
                "sess_centroid_cos": sc_v if math.isfinite(sc_v) else 0.0,
                "sess_spine_score": sp_v if math.isfinite(sp_v) else 0.0,
                "recency_score": float(recency_score_map.get(local_i, 0.0)),
                "channel_consensus": float(channel_consensus_map.get(local_i, 0.0)),
                "fusion_score": float(fusion_scores.get(local_i, 0.0)),
            }
            wsp_proxy = None
            if fast_mv is not None:
                if bool(fast_mv.plan.is_fresh_mask[local_i]):
                    av = int(fast_mv.mv_s_a_sub_valid[local_i])
                    feat_dict["mv_present"] = 1.0
                    feat_dict["mv_s_u"] = float(fast_mv.mv_s_u[local_i])
                    feat_dict["mv_s_qa"] = float(fast_mv.mv_s_qa[local_i])
                    feat_dict["mv_s_a_sub_valid"] = float(av)
                    feat_dict["mv_s_a_sub_raw"] = float(fast_mv.mv_s_a_sub_raw[local_i]) if av else math.nan
                    feat_dict["mv_s_a_sub_z"] = float(fast_mv.mv_s_a_sub_z[local_i]) if av else math.nan
                    feat_dict["mv_a_sub_hit_count"] = float(fast_mv.mv_a_sub_hit_count[local_i]) if av else 0.0
                    feat_dict["mv_s_seg"] = float(fast_mv.mv_s_seg[local_i])
                    rz_v = float(fast_mv.mv_turn_rescue_z[local_i])
                    feat_dict["mv_rescue_z"] = rz_v if math.isfinite(rz_v) else 0.0
                    wsp_proxy = fast_mv.get_winning_span_proxy(local_i) if av else None
                else:
                    feat_dict["mv_present"] = 0.0
                    feat_dict["mv_rescue_z"] = 0.0
            candidates.append(
                MultiPathCandidate(
                    turn_idx=g_i,
                    turn_id=tid,
                    session=snap.turn_sessions[local_i],
                    sources=tuple(srcs),
                    entry_source=entry_source.get(local_i, "base_core"),
                    features=MappingProxyType(feat_dict),
                    global_turn_idx=g_i,
                    visible_local_idx=local_i,
                    turn_record=safe_record,
                    content_fingerprint=c_fp,
                    winning_span=wsp_proxy,
                )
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
            visible_idfs=snap._readonly_idfs,
            elig_global_indices=snap.local_to_global,
            independent_channel_hits=independent_channel_hits,
            track_diagnostics=track_diagnostics,
            effective_now_ns=effective_now_ns,
            visible_tok_cache=snap.get_tok_cache(),
            from_cache_hit=from_cache_hit,
        )


__all__ = [
    "ENV_DROP_TRACKS",
    "ENV_T5_QUOTA_240",
    "ENV_TEMP_QUOTA_240",
    "ENV_UNIFIED_INDEX",
    "UnifiedEntityEventGraph2Hop",
    "UnifiedRecallConfig",
    "UnifiedRecallIndex",
    "compute_sem_rsa",
    "compute_unified_fusion",
    "compute_unified_quotas",
    "get_drop_tracks_from_env",
    "get_unified_t5_quota_240",
    "get_unified_temp_quota_240",
    "is_unified_index_enabled",
]
