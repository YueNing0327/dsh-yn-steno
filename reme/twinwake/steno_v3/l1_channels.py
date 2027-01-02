"""L1 Four Orthogonal Evidence Channels (No 72-slot zero-sum fighting).

Channels:
- Ch1 DialoguePair: User+Assistant paired dialogue units + 2-hop cross-session entity expansion (RouteA session).
- Ch2 Verbatim (Five4): Authorized user verbatim, 5-field update/correction links, and date clues.
- Ch3 Event (MemCell): Out-of-body state changes, instructions, preferences, cancellations/reschedules.
- Ch4 Broad (MapReduce): Early/Mid/Late 3-period traceable fact coverage for macro/summary queries.

All channels consume ONLY L0 `AuthorizedView` (never touch raw disk or bypass auth/cutoff).
"""
from __future__ import annotations

from .diagnostic_events import Stage, observed

from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache
from hashlib import blake2b
import math
import re
import threading
from typing import Any, Mapping, Sequence

from .contracts import (
    AuthorizedRecord,
    AuthorizedView,
    ChannelKind,
    EvidenceItem,
    SpanRef,
)

_EN_WORD_RE = re.compile(r"[a-z0-9_]+(?:[-/.][a-z0-9_]+)*", re.IGNORECASE)
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")
_DATE_TOKEN_RE = re.compile(r"\d{4}[-/年]\d{1,2}(?:[-/月]\d{1,2}[日号]?)?|\d{1,2}月\d{1,2}[日号]")

_BROAD_SUMMARY_RE = re.compile(
    r"(?:\bsummar(?:y|ize|ise)\b|\brecap\b|\boverview\b|\bover\s+time\b|\bso\s+far\b|"
    r"\bprogressed\b|\bdeveloped\b|\bthroughout\b|\bour\s+conversations?\b|"
    r"总结|概括|回顾|梳理|脉络|进展|历程|整体|所有.*阶段|一路下来)",
    re.IGNORECASE,
)
_BROAD_NEGATED_RE = re.compile(r"(?:不要总结|别总结|无需概括|\bno\s+summary\b|\bdon't\s+summarize\b)", re.IGNORECASE)

_EVENT_UPDATE_RE = re.compile(
    r"(?:改为|改成|换成|改期|推迟|延后|提前到|取消|作废|不再|停用|更新为|最新决定|记住|以后都|务必|不要再|"
    r"\bchanged\s+to\b|\bswitched\s+to\b|\brescheduled\b|\bcancel(?:led|ed)\b|\bupdated\s+to\b|"
    r"\binstead\s+of\b|\bno\s+longer\b|\bfrom\s+now\s+on\b|\balways\b|\bnever\b|\bprefer\b)",
    re.IGNORECASE,
)

# Explicit state-changing Five4 operations (excludes routine capture ops: new / add / confirm).
_FIVE4_SUPERS_OPS = frozenset({"edit", "replace", "cancel", "retract", "drop", "update"})


def bilingual_tokens(text: str) -> list[str]:
    """Fast bilingual tokenizer (EN words + CJK unigrams/bigrams + dates)."""
    if not text:
        return []
    lower = text.lower()
    tokens: list[str] = []
    tokens.extend(_EN_WORD_RE.findall(lower))
    for seq in _CJK_SEQ_RE.findall(text):
        n = len(seq)
        if n == 1:
            tokens.append(seq)
        else:
            for i in range(n):
                tokens.append(seq[i])
                if i + 1 < n:
                    tokens.append(seq[i : i + 2])
    return tokens


try:
    import numpy as _np  # type: ignore
except Exception:  # pragma: no cover
    _np = None


def cosine_sim(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if a is None or b is None or len(a) == 0 or len(a) != len(b):
        return 0.0
    if _np is not None:
        va = _np.asarray(a, dtype=_np.float32)
        vb = _np.asarray(b, dtype=_np.float32)
        na = float(_np.linalg.norm(va))
        nb = float(_np.linalg.norm(vb))
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        val = float(_np.dot(va, vb)) / (na * nb)
        return max(0.0, min(1.0, val))
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    val = dot / (math.sqrt(na) * math.sqrt(nb))
    return max(0.0, min(1.0, val))


_BM25F_TOKENIZER_CONFIG_ID = "bilingual_v1_u1.85_e0.90_a0.72_acap900"
_BM25F_DOC_CACHE_MAXSIZE = 32768
_BM25F_DOC_CACHE_LOCK = threading.Lock()
# Key: (tokenizer_config_id, record_id, source_version, fields_blake2b)
# Value: (weighted_tf_map, weighted_len)
_BM25F_DOC_CACHE: OrderedDict[tuple[str, str, str, str], tuple[dict[str, float], float]] = OrderedDict()
_BM25F_DOC_CACHE_STATS: dict[str, int] = {"hits": 0, "misses": 0, "evictions": 0}


def clear_bm25f_doc_cache() -> None:
    """Clear the L1 BM25F per-document term-frequency LRU cache."""
    with _BM25F_DOC_CACHE_LOCK:
        _BM25F_DOC_CACHE.clear()
        _BM25F_DOC_CACHE_STATS["hits"] = 0
        _BM25F_DOC_CACHE_STATS["misses"] = 0
        _BM25F_DOC_CACHE_STATS["evictions"] = 0


def get_bm25f_doc_cache_stats() -> dict[str, int]:
    """Return L1 BM25F per-document TF LRU cache size, capacity, hit/miss/eviction counters."""
    with _BM25F_DOC_CACHE_LOCK:
        return {
            "size": len(_BM25F_DOC_CACHE),
            "maxsize": _BM25F_DOC_CACHE_MAXSIZE,
            "hits": _BM25F_DOC_CACHE_STATS["hits"],
            "misses": _BM25F_DOC_CACHE_STATS["misses"],
            "evictions": _BM25F_DOC_CACHE_STATS["evictions"],
        }


@lru_cache(maxsize=32768)
def _bm25f_doc_cache_key(
    record_id: str, source_version: str, u_text: str, e_text: str, a_text: str,
) -> tuple[str, str, str, str]:
    h = blake2b(digest_size=12)
    h.update(u_text.encode("utf-8", errors="replace"))
    h.update(b"\x1f")
    h.update(e_text.encode("utf-8", errors="replace"))
    h.update(b"\x1f")
    h.update(a_text.encode("utf-8", errors="replace"))
    return (_BM25F_TOKENIZER_CONFIG_ID, record_id, source_version, h.hexdigest())


def _compute_doc_bm25f_entry(u_text: str, e_text: str, a_text: str) -> tuple[dict[str, float], float]:
    u_toks = bilingual_tokens(u_text) if u_text else []
    e_toks = bilingual_tokens(e_text) if e_text else []
    a_toks = bilingual_tokens(a_text) if a_text else []

    u_tf = Counter(u_toks)
    if not e_toks and not a_toks:
        weighted_tf = {t: 1.85 * count for t, count in u_tf.items()}
    else:
        e_tf, a_tf = Counter(e_toks), Counter(a_toks)
        weighted_tf = {
            t: 1.85 * u_tf.get(t, 0) + 0.90 * e_tf.get(t, 0) + 0.72 * a_tf.get(t, 0)
            for t in set(u_tf) | set(e_tf) | set(a_tf)
        }
    w_len = 1.85 * len(u_toks) + 0.90 * len(e_toks) + 0.72 * len(a_toks) + 1.0
    return (weighted_tf, w_len)


def _get_or_build_doc_bm25f_entry(rec: AuthorizedRecord) -> tuple[dict[str, float], float]:
    u_text = rec.user_text or rec.raw_text
    e_text = " ".join(rec.entity_keys) if rec.entity_keys else ""
    a_text = rec.assistant_text[:900] if rec.assistant_text else ""
    return _document_terms(rec.record_id, rec.source_version, u_text, e_text, a_text)


def _document_terms(
    record_id: str, source_version: str, u_text: str, e_text: str, a_text: str,
) -> tuple[dict[str, float], float]:
    """Only one document's static terms. Never include visibility, scores or corpus statistics."""
    key = _bm25f_doc_cache_key(record_id, source_version, u_text, e_text, a_text)

    with _BM25F_DOC_CACHE_LOCK:
        cached = _BM25F_DOC_CACHE.get(key)
        if cached is not None:
            _BM25F_DOC_CACHE.move_to_end(key)
            _BM25F_DOC_CACHE_STATS["hits"] += 1
            return cached

    entry = _compute_doc_bm25f_entry(u_text, e_text, a_text)

    with _BM25F_DOC_CACHE_LOCK:
        _BM25F_DOC_CACHE_STATS["misses"] += 1
        _BM25F_DOC_CACHE[key] = entry
        _BM25F_DOC_CACHE.move_to_end(key)
        while len(_BM25F_DOC_CACHE) > _BM25F_DOC_CACHE_MAXSIZE:
            _BM25F_DOC_CACHE.popitem(last=False)
            _BM25F_DOC_CACHE_STATS["evictions"] += 1

    return entry


def _bm25f_scores(query: str, records: Sequence[AuthorizedRecord]) -> list[float]:
    """Field-weighted BM25F (user=1.85, entity/header=0.90, assistant=0.72), zero position bias.

    Reuses per-document field TFs keyed by `(tokenizer_config, record_id, source_version, content_digest)`
    while always computing global corpus statistics (`n_docs`, `df`, `avg_len`, `idf`) strictly over
    the current visible `records`.
    """
    q_tokens = bilingual_tokens(query)
    if not q_tokens or not records:
        return [0.0] * len(records)

    q_set = set(q_tokens)
    n_docs = len(records)
    df: dict[str, int] = defaultdict(int)
    doc_entries: list[tuple[dict[str, float], float] | None] = [None] * n_docs
    misses: list[tuple[int, tuple[str, str, str, str], str, str, str]] = []

    # Single lock acquisition for batch cache lookup (preserves exact hit/miss stats).
    cache = _BM25F_DOC_CACHE
    cache_get = cache.get
    with _BM25F_DOC_CACHE_LOCK:
        hits = 0
        for idx, rec in enumerate(records):
            u_text = rec.user_text or rec.raw_text
            e_text = " ".join(rec.entity_keys) if rec.entity_keys else ""
            a_text = rec.assistant_text[:900] if rec.assistant_text else ""
            key = _bm25f_doc_cache_key(rec.record_id, rec.source_version, u_text, e_text, a_text)
            cached = cache_get(key)
            if cached is not None:
                doc_entries[idx] = cached
                hits += 1
            else:
                misses.append((idx, key, u_text, e_text, a_text))
        if hits:
            _BM25F_DOC_CACHE_STATS["hits"] += hits

    if misses:
        computed = [(idx, key, _compute_doc_bm25f_entry(u_t, e_t, a_t)) for idx, key, u_t, e_t, a_t in misses]
        with _BM25F_DOC_CACHE_LOCK:
            _BM25F_DOC_CACHE_STATS["misses"] += len(computed)
            for idx, key, entry in computed:
                doc_entries[idx] = entry
                cache[key] = entry
                cache.move_to_end(key)
            while len(cache) > _BM25F_DOC_CACHE_MAXSIZE:
                cache.popitem(last=False)
                _BM25F_DOC_CACHE_STATS["evictions"] += 1

    total_len = 0.0
    for entry in doc_entries:
        assert entry is not None
        weighted_tf, w_len = entry
        for t in q_set:
            if t in weighted_tf:
                df[t] += 1
        total_len += w_len

    avg_len = max(1.0, total_len / n_docs)
    k1 = 1.2
    b = 0.75
    k1_p1 = k1 + 1.0
    one_m_b = 1.0 - b
    b_over_avg = b / avg_len
    q_idf_pairs = [
        (t, math.log(1.0 + (n_docs - f_df + 0.5) / (f_df + 0.5)))
        for t in q_tokens
        if (f_df := df.get(t, 0)) > 0
    ]
    if not q_idf_pairs:
        return [0.0] * n_docs
    scores: list[float] = []
    for entry in doc_entries:
        assert entry is not None
        weighted_tf, w_len = entry
        s = 0.0
        k1_norm = k1 * (one_m_b + b_over_avg * w_len)
        for t, idf in q_idf_pairs:
            tf = weighted_tf.get(t, 0.0)
            if tf > 0.0:
                s += idf * (tf * k1_p1) / (tf + k1_norm)
        scores.append(s)
    return scores


def _format_dialogue_text(rec: AuthorizedRecord, *, pair_enabled: bool) -> str:
    if pair_enabled and rec.user_text and rec.assistant_text:
        return f"用户：{rec.user_text}\n助手：{rec.assistant_text}"
    if rec.user_text and not rec.assistant_text:
        return f"用户：{rec.user_text}"
    if rec.assistant_text and not rec.user_text:
        return f"助手：{rec.assistant_text}"
    return rec.raw_text


def _make_span(rec: AuthorizedRecord) -> SpanRef:
    return SpanRef(
        root_id=rec.record_id,
        path=rec.path,
        start_line=rec.start_line,
        end_line=rec.end_line,
        source_version=rec.source_version,
    )


@observed(Stage.L1)
def build_dialogue_channel(
    view: AuthorizedView,
    *,
    query_embedding: Sequence[float] | None = None,
    precomputed_vec_scores: Mapping[str, float] | None = None,
    precomputed_bm25: Sequence[float] | None = None,
    supersedes_map: Mapping[str, tuple[str, ...]] | None = None,
    status_map: Mapping[str, str] | None = None,
    include_record_ids: set[str] | None = None,
    external_scores: Mapping[str, float] | None = None,
    max_pool: int = 120,
    v4_idx: Any = None,
) -> tuple[list[EvidenceItem], list[EvidenceItem], list[EvidenceItem], float]:
    """L1-Ch1: Paired User+Assistant dialogue channel with 2-hop cross-session entity expansion.

    Returns: (dialogue_items, neighbor_refills, recent_refills, top30_session_entropy)
    """
    records = view.records
    if not records:
        return [], [], [], 0.0

    bm25 = list(precomputed_bm25) if precomputed_bm25 is not None else _bm25f_scores(view.query, records)
    if precomputed_vec_scores is not None:
        vec = [float(precomputed_vec_scores.get(r.record_id, 0.0)) for r in records]
    else:
        has_q_emb = query_embedding is not None and len(query_embedding) > 0
        vec = [
            cosine_sim(query_embedding, r.embedding)
            if (has_q_emb and r.embedding is not None and len(r.embedding) > 0)
            else 0.0
            for r in records
        ]

    # Rank-based RRF60 fusion (scale-invariant, zero position bias)
    # Python's stable reverse sort keeps the original record order on ties.
    has_vec = any(v > 0.0 for v in vec)
    bm25_order = sorted(range(len(records)), key=bm25.__getitem__, reverse=True)
    vec_order = sorted(range(len(records)), key=vec.__getitem__, reverse=True) if has_vec else ()
    bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_order)}
    vec_rank = {idx: r + 1 for r, idx in enumerate(vec_order)}

    # Min-max normalized weighted fusion (0.68 dense + 0.32 BM25F) + RRF stability boost; zero position bias
    max_bm = max(bm25) if bm25 else 0.0
    max_vc = max(vec) if vec else 0.0
    min_vc = min((v for v in vec if v > 0.0), default=0.0) if has_vec else 0.0
    vc_span = max(1e-9, max_vc - min_vc)

    note_view = any(r.extra.get("_note_body") for r in records)
    fused: list[float] = []
    for i in range(len(records)):
        n_bm = (bm25[i] / max_bm) if max_bm > 1e-9 else 0.0
        if has_vec:
            n_vc = max(0.0, (vec[i] - min_vc) / vc_span) if vec[i] > 0.0 else 0.0
            rrf = (1.0 / (60.0 + vec_rank[i])) * 1.4 + ((1.0 / (60.0 + bm25_rank[i])) * 0.6 if bm25[i] > 0.0 else 0.0)
            base = 0.68 * n_vc + 0.32 * n_bm + 2.5 * rrf
            # The desktop reader also projects unranked originals linked from notes.
            # A position in the zero-score tail is not a retrieval hit for those records.
            if note_view and vec[i] <= 0.0 and bm25[i] <= 0.0:
                if not include_record_ids or records[i].record_id not in include_record_ids:
                    base = 0.0
        else:
            rrf = (1.0 / (60.0 + bm25_rank[i])) if bm25[i] > 0.0 else 0.0
            base = n_bm + 2.0 * rrf
        if records[i].is_daily_index:
            base *= 0.65
        fused.append(base)

    # 2-Hop cross-session entity expansion using L0 reliable session_id (RouteA)
    ordered = sorted(range(len(records)), key=fused.__getitem__, reverse=True)
    two_hop_bonus = [0.0] * len(records)
    # Only seed entities can expand. For each, the best two distinct seed
    # sessions suffice: at most one is disallowed for any given candidate.
    seeds: dict[str, list[int]] = defaultdict(list)
    for idx in ordered[:10]:
        if fused[idx] <= 0.0:
            continue
        for entity in records[idx].entity_keys:
            group = seeds[entity]
            if len(group) == 2 or idx in group:
                continue
            # An unknown session excludes the seed itself, not every anonymous record.
            session = records[idx].session_id
            if group and session and records[group[0]].session_id == session:
                continue
            group.append(idx)
    if seeds:
        occurrences: dict[str, list[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            for entity in rec.entity_keys:
                if entity in seeds:
                    occurrences[entity].append(idx)
        for entity, group in seeds.items():
            indices = occurrences[entity]
            if len({records[i].session_id for i in indices if records[i].session_id}) < 2:
                continue
            for seed in group:
                bonus = 0.35 * fused[seed]
                session = records[seed].session_id
                for idx in indices:
                    if idx == seed or (session and records[idx].session_id == session):
                        continue
                    if bonus > two_hop_bonus[idx]:
                        two_hop_bonus[idx] = bonus
    final_scores = [score + bonus for score, bonus in zip(fused, two_hop_bonus)] if seeds else fused

    # Compute normalized session entropy over top-30 for Ch4 Broad trigger
    ranked_all = sorted(range(len(records)), key=final_scores.__getitem__, reverse=True) if seeds else ordered
    top30 = [i for i in ranked_all[:30] if final_scores[i] > 0.0]
    sess_counts: dict[str, int] = defaultdict(int)
    for i in top30:
        sess_key = records[i].session_id or f"anon_{i}"
        sess_counts[sess_key] += 1
    if len(sess_counts) >= 2 and top30:
        total_t = float(len(top30))
        ent = -sum((c / total_t) * math.log(c / total_t) for c in sess_counts.values())
        norm_entropy = ent / math.log(len(sess_counts))
    else:
        norm_entropy = 0.0

    dialogue_items: list[EvidenceItem] = []
    neighbor_items: list[EvidenceItem] = []
    recent_items: list[EvidenceItem] = []
    pair_enabled = view.profile.enable_dialogue_pairing

    # Both endpoints must survive L0. Only positive hits may seed physical
    # neighbors; do not demote independently relevant (especially due) notes.
    neighbor_anchors: dict[tuple[str, str], list[str]] = defaultdict(list)
    if view.profile.neighbor_ids and not view.scoped_filter_active:
        for idx in ranked_all[:view.profile.neighbor_seed_limit]:
            seed = records[idx]
            if (bm25[idx] <= 0 and vec[idx] <= 0) or not seed.path or seed.is_daily_index:
                continue
            for key in view.profile.neighbor_ids.get(seed.record_id, ()):
                neighbor_anchors[seed.path, key].append(seed.record_id)

    selected_indices = list(ranked_all[:max_pool])
    seen_idx = set(selected_indices)
    for idx in ranked_all[max_pool:]:
        rec_extra = records[idx].extra
        if (
            (include_record_ids and records[idx].record_id in include_record_ids)
            or rec_extra.get("is_neighbor")
            or rec_extra.get("is_recent")
        ) and idx not in seen_idx:
            selected_indices.append(idx)
            seen_idx.add(idx)

    if neighbor_anchors:
        selected_indices.extend(
            idx for idx in ranked_all[max_pool:]
            if idx not in seen_idx and (records[idx].path, records[idx].record_id) in neighbor_anchors
        )
    for idx in selected_indices:
        rec = records[idx]
        anchors = neighbor_anchors.get((rec.path, rec.record_id))
        if anchors or rec.extra.get("is_neighbor"):
            neighbor_items.append(
                EvidenceItem(
                    item_id=f"nbr:{rec.record_id}",
                    anchor_ids=tuple(anchors or ()),
                    channel=ChannelKind.NEIGHBOR,
                    span=_make_span(rec),
                    text=_format_dialogue_text(rec, pair_enabled=pair_enabled),
                    user_text=rec.user_text,
                    assistant_text=rec.assistant_text,
                    session_id=rec.session_id,
                    turn=rec.turn,
                    timestamp=rec.timestamp,
                    known_at=rec.known_at,
                    score=final_scores[idx],
                    entity_keys=rec.entity_keys,
                    supersedes_ids=rec.supersedes_ids,
                    embedding=rec.embedding,
                    allow_assistant_compress=bool(rec.assistant_text),
                    is_daily_index=rec.is_daily_index,
                )
            )
            if idx not in seen_idx or rec.extra.get("is_neighbor"):
                continue
        if rec.extra.get("is_recent"):
            recent_items.append(
                EvidenceItem(
                    item_id=f"rec:{rec.record_id}",
                    channel=ChannelKind.RECENT,
                    span=_make_span(rec),
                    text=_format_dialogue_text(rec, pair_enabled=pair_enabled),
                    user_text=rec.user_text,
                    assistant_text=rec.assistant_text,
                    session_id=rec.session_id,
                    turn=rec.turn,
                    timestamp=rec.timestamp,
                    known_at=rec.known_at,
                    score=final_scores[idx],
                    entity_keys=rec.entity_keys,
                    supersedes_ids=rec.supersedes_ids,
                    embedding=rec.embedding,
                    allow_assistant_compress=bool(rec.assistant_text),
                    is_daily_index=rec.is_daily_index,
                )
            )
            continue

        sup_ids = tuple(dict.fromkeys((*rec.supersedes_ids, *((supersedes_map or {}).get(rec.record_id, ())))))
        # A due note may have no lexical overlap with the current message.
        due_hit = rec.extra.get("_due_hit")
        if final_scores[idx] <= 0.0 and not sup_ids and not due_hit:
            continue

        st_tag = (status_map or {}).get(rec.record_id)
        item_meta: dict[str, Any] = {
            "two_hop_bonus": two_hop_bonus[idx],
            "status_tag": st_tag,
            "_note_body": rec.extra.get("_note_body", False),
        }
        from .stage1_guards import stage1_bugfix_enabled
        from .v4_index import v4_metadata_passthrough_enabled

        if stage1_bugfix_enabled():
            item_meta["vec_score"] = float(vec[idx])
            item_meta["bm25_score"] = float(bm25[idx])
            item_meta["supersedes_ids"] = sup_ids
            if rec.extra.get("five4_op") is not None:
                item_meta["five4_op"] = rec.extra.get("five4_op")
            if rec.extra.get("five4_target") is not None:
                item_meta["five4_target"] = rec.extra.get("five4_target")
            if rec.extra.get("origin_turn") is not None:
                item_meta["origin_turn"] = rec.extra.get("origin_turn")
            if rec.extra.get("source_turn") is not None:
                item_meta["source_turn"] = rec.extra.get("source_turn")
            origin_root = (
                rec.extra.get("origin_root_id")
                or rec.extra.get("source_record_id")
                or rec.extra.get("origin_id")
            )
            if origin_root is not None:
                item_meta["origin_root_id"] = origin_root
        if v4_metadata_passthrough_enabled():
            for v4_k in ("ev", "due", "fc", "ot", "schema_version"):
                v4_v = rec.extra.get(v4_k)
                if v4_v is not None:
                    item_meta[v4_k] = v4_v
            if not stage1_bugfix_enabled():
                for orig_k in ("five4_op", "five4_target", "origin_turn", "source_turn", "publish_seq"):
                    orig_v = rec.extra.get(orig_k)
                    if orig_v is not None:
                        item_meta.setdefault(orig_k, orig_v)
        dialogue_items.append(
            EvidenceItem(
                item_id=rec.record_id,
                channel=ChannelKind.DIALOGUE,
                span=_make_span(rec),
                text=_format_dialogue_text(rec, pair_enabled=pair_enabled),
                user_text=rec.user_text,
                assistant_text=rec.assistant_text,
                session_id=rec.session_id,
                turn=rec.turn,
                timestamp=rec.timestamp,
                known_at=rec.known_at,
                score=final_scores[idx],
                entity_keys=rec.entity_keys,
                supersedes_ids=sup_ids,
                embedding=rec.embedding,
                allow_assistant_compress=bool(rec.assistant_text),
                is_daily_index=rec.is_daily_index,
                date_clue_text=rec.extra["date_clue_text"] if due_hit else "",
                metadata=item_meta,
            )
        )

    from .recent_policy import dual_route, enabled
    if enabled():
        from .l2_adjudicator import is_long_pool
        if not is_long_pool(view.profile, dialogue_items, external_scores):
            dialogue_items = dual_route(view, dialogue_items, final_scores, supersedes_map, status_map)
            # In both modes display is deferred until after RN. No legacy 3C back door.
            recent_items = []
    from .v4_index import annotate_v4_item_features, build_v4_event_index, v4_event_bridge_enabled

    if v4_event_bridge_enabled() and dialogue_items:
        eff_v4_idx = v4_idx if v4_idx is not None else build_v4_event_index(view, now_dt=view.now)
        dialogue_items = annotate_v4_item_features(dialogue_items, eff_v4_idx)
    return dialogue_items, neighbor_items, recent_items, norm_entropy


def build_verbatim_channel(
    view: AuthorizedView,
    *,
    precomputed_bm25: Sequence[float] | None = None,
    supersedes_map: Mapping[str, tuple[str, ...]] | None = None,
    head_map: Mapping[str, tuple[str, ...]] | None = None,
    status_map: Mapping[str, str] | None = None,
    invalidated_due_ids: frozenset[str] = frozenset(),
    v4_idx: Any = None,
) -> list[EvidenceItem]:
    """L1-Ch2: Five4 authorized user verbatim, Clockwork (due/cancel-mute), and Links head resolution.

    Silent when scoped_filter_active is True (respects desktop _SCOPED safety boundary).
    """
    if not view.profile.enable_verbatim_channel or view.scoped_filter_active:
        return []

    from .clockwork_gate import ClockGate, event_key
    from .five4_engine import (
        evaluate_clockwork_clue,
        is_distress_or_venting,
        match_user_interaction_rule,
        resolve_dates_v3,
    )

    all_records = view.records
    if not all_records:
        return []

    bm25_all = list(precomputed_bm25) if precomputed_bm25 is not None else _bm25f_scores(view.query, all_records)
    q_dates = set(_DATE_TOKEN_RE.findall(view.query or ""))
    query_target_dates = resolve_dates_v3(view.query or "", view.now)
    suppress_due = is_distress_or_venting(view.query or "")
    gate = ClockGate.create(view.query, view.now, view.records)
    full = gate is not None and gate.arm == "full"
    head_targets: set[str] = set()
    for heads in (head_map or {}).values():
        head_targets.update(heads)

    items: list[EvidenceItem] = []
    for rec, sc in zip(all_records, bm25_all):
        note_text = rec.raw_text if rec.extra.get("_note_body") else ""
        if not (rec.user_text or rec.assistant_text or note_text):
            continue
        is_unsigned_note = bool(note_text and not rec.user_text)
        st = (status_map or {}).get(rec.record_id)
        linked = supersedes_map.get(rec.record_id, ()) if supersedes_map else ()
        five4_op_norm = str(rec.extra.get("five4_op") or "").strip().lower()
        has_five4 = bool(
            five4_op_norm in _FIVE4_SUPERS_OPS
            or rec.extra.get("five4_target")
            or (not five4_op_norm and rec.extra.get("five4_item"))
        )
        date_clue = ""
        if rec.record_id not in invalidated_due_ids and (rec.timestamp or rec.extra.get("date_clue_text")):
            date_clue = evaluate_clockwork_clue(
                rec,
                now_dt=view.now,
                status=st,
                query_target_dates=query_target_dates,
                suppress_due_for_empathy=suppress_due,
                gate=gate,
            )
            # Suppress unsolicited Clockwork "(明日事项)" on zero-overlap chitchat queries;
            # explicit A1 date_clue_text and query-relevant records still pass through.
            if (
                date_clue
                and not full
                and not rec.extra.get("date_clue_text")
                and "(明日事项)" in date_clue
                and sc <= 0.0
            ):
                date_clue = ""
        rule_hit = "我说" in (rec.user_text or note_text) and match_user_interaction_rule(rec, view.query or "")
        date_hit = bool(q_dates) and any(
            d in (rec.user_text or note_text) or d in (rec.timestamp or "") for d in q_dates
        )
        is_update = bool(rec.supersedes_ids or linked or has_five4 or rec.record_id in head_targets)

        # Precision-only gate: Ch2 Verbatim fires ONLY on verified Five4/update/head-resolution,
        # active Clockwork due-date clues, user interaction rules, or explicit query date hits.
        if not (is_update or date_clue or rule_hit or date_hit):
            continue

        # Unsigned notes (_note_body without user_text) may only enter P2 independently via
        # explicit A1 due clues, matched interaction rules, explicit query date hits, or
        # query-targeted conflict clues; update/supersedes/inferred-date notes are strictly
        # primary-anchored (never reserve p2_floor=600 on their own).
        primary_only = bool(
            is_unsigned_note
            and not (
                (rec.extra.get("date_clue_text") and (not full or date_clue))
                or rule_hit
                or date_hit
                or (date_clue and query_target_dates)
            )
        )
        boost = 0.0
        if is_update:
            boost += 0.25
        if date_hit or date_clue:
            boost += 0.20
        if rule_hit:
            boost += 0.35

        sup_ids = tuple(dict.fromkeys((*rec.supersedes_ids, *linked)))
        anchors: list[str] = list(sup_ids)
        target = str(rec.extra.get("five4_target") or "").strip()
        if target and target not in anchors:
            anchors.append(target)

        group_id = f"f4grp:{rec.record_id}" if (date_clue or anchors) else None
        vid = f"v54:{rec.record_id}"
        vtext = rec.user_text or note_text or f"助手：{rec.assistant_text}"
        v_meta: dict[str, Any] = {
            "primary_only": primary_only,
            "five4_op": rec.extra.get("five4_op"),
            "five4_item": rec.extra.get("five4_item"),
            "status_tag": st,
        }
        from .stage1_guards import stage1_bugfix_enabled
        from .v4_index import v4_metadata_passthrough_enabled

        if stage1_bugfix_enabled():
            v_meta["_note_body"] = bool(rec.extra.get("_note_body", False))
            v_meta["bm25_score"] = float(sc)
            v_meta["supersedes_ids"] = sup_ids
            if rec.extra.get("five4_target") is not None:
                v_meta["five4_target"] = rec.extra.get("five4_target")
            if rec.extra.get("origin_turn") is not None:
                v_meta["origin_turn"] = rec.extra.get("origin_turn")
            if rec.extra.get("source_turn") is not None:
                v_meta["source_turn"] = rec.extra.get("source_turn")
            origin_root = (
                rec.extra.get("origin_root_id")
                or rec.extra.get("source_record_id")
                or rec.extra.get("origin_id")
            )
            if origin_root is not None:
                v_meta["origin_root_id"] = origin_root
        if v4_metadata_passthrough_enabled():
            for v4_k in ("ev", "due", "fc", "ot", "schema_version"):
                v4_v = rec.extra.get(v4_k)
                if v4_v is not None:
                    v_meta[v4_k] = v4_v
        items.append(
            EvidenceItem(
                item_id=vid,
                channel=ChannelKind.VERBATIM,
                span=_make_span(rec),
                text=vtext,
                user_text=rec.user_text,
                assistant_text="" if rec.user_text else rec.assistant_text,
                session_id=rec.session_id,
                turn=rec.turn,
                timestamp=rec.timestamp,
                known_at=rec.known_at,
                score=sc + boost,
                entity_keys=rec.entity_keys,
                supersedes_ids=sup_ids,
                anchor_ids=tuple(anchors),
                atomic_group_id=group_id,
                date_clue_text=date_clue,
                date_clue_sources=(vid,) if date_clue else (),
                embedding=rec.embedding,
                allow_assistant_compress=False,  # User verbatim is NEVER truncated
                is_daily_index=rec.is_daily_index,
                metadata=v_meta,
            )
        )

    items.sort(key=lambda it: (-it.score, it.turn if it.turn is not None else -1, it.item_id))
    # Enforce max_date_clues=2 cap (prioritize explicit query-date conflicts & newest due items)
    # so conversational chitchat / restraint turns are never flooded with 【今日事项线索】.
    clue_indices = [i for i, it in enumerate(items) if it.date_clue_text]
    clue_limit = gate.limit if full else 2
    if len(clue_indices) > clue_limit or (full and len(clue_indices) > 1):
        clue_indices.sort(
            key=lambda i: (
                0 if "今日事项" in items[i].date_clue_text else (1 if "日程冲突线索" in items[i].date_clue_text else 2),
                -(items[i].turn if items[i].turn is not None else -1),
                -items[i].score,
            )
        )
        if full:
            # Keep distinct appointments ahead of duplicate mentions of the same event.
            seen_keys = set()
            selected = []
            for i in clue_indices:
                key = event_key(items[i].date_clue_text)
                if key not in seen_keys and len(selected) < clue_limit:
                    selected.append(i)
                    seen_keys.add(key)
            discard = [i for i in clue_indices if i not in selected]
        else:
            discard = clue_indices[clue_limit:]
        for i in discard:
            it = items[i]
            items[i] = EvidenceItem(
                item_id=it.item_id,
                channel=it.channel,
                span=it.span,
                text=it.text,
                user_text=it.user_text,
                assistant_text=it.assistant_text,
                session_id=it.session_id,
                turn=it.turn,
                timestamp=it.timestamp,
                known_at=it.known_at,
                score=it.score,
                entity_keys=it.entity_keys,
                supersedes_ids=it.supersedes_ids,
                anchor_ids=it.anchor_ids,
                atomic_group_id=it.atomic_group_id if it.anchor_ids else None,
                date_clue_text="",
                date_clue_sources=(),
                embedding=it.embedding,
                allow_assistant_compress=it.allow_assistant_compress,
                is_daily_index=it.is_daily_index,
                metadata=it.metadata,
            )
    if len(items) > 28:
        kept_clues = [it for it in items if it.date_clue_text]
        kept_independent = [it for it in items if not it.date_clue_text and not it.metadata.get("primary_only")]
        kept_primary_only = [it for it in items if not it.date_clue_text and it.metadata.get("primary_only")]
        items = (kept_clues + kept_independent + kept_primary_only)[:28]
    from .v4_index import annotate_v4_item_features, build_v4_event_index, v4_event_bridge_enabled

    if v4_event_bridge_enabled() and items:
        eff_v4_idx = v4_idx if v4_idx is not None else build_v4_event_index(view, now_dt=view.now)
        items = annotate_v4_item_features(items, eff_v4_idx)
    return items


def build_event_channel(view: AuthorizedView) -> list[EvidenceItem]:
    """L1-Ch3: Independent Event/State Evolution channel (audit-clean MemCell equivalent).

    Captures out-of-body status updates, directives, preferences, and reschedules bound strictly
    to physical L0 spans (zero fabricated facts).
    """
    if not view.profile.enable_event_channel:
        return []

    records = view.records
    if not records:
        return []

    bm25 = _bm25f_scores(view.query, records)
    items: list[EvidenceItem] = []
    for rec, sc in zip(records, bm25):
        text_body = rec.user_text or rec.raw_text
        is_unsigned_note = bool(rec.extra.get("_note_body") and not rec.user_text)
        five4_op_norm = str(rec.extra.get("five4_op") or "").strip().lower()
        raw_declared = str(rec.extra.get("status") or "").strip() if is_unsigned_note else ""
        declared = raw_declared if (raw_declared and raw_declared.lower() != "active") else None
        if is_unsigned_note:
            explicit_event = bool(rec.extra.get("event_type") or declared)
            lexical_event = False
        else:
            explicit_event = bool(
                rec.extra.get("event_type")
                or rec.supersedes_ids
                or five4_op_norm in _FIVE4_SUPERS_OPS
            )
            lexical_event = bool(_EVENT_UPDATE_RE.search(text_body))
        if not (explicit_event or lexical_event):
            continue
        if sc <= 0.0 and not explicit_event:
            continue

        ts_prefix = f"[{rec.timestamp[:10]}] " if rec.timestamp else ""
        ev_label = str(rec.extra.get("event_type") or rec.extra.get("five4_op") or "状态演进")
        summary_line = f"{ts_prefix}({ev_label}) {text_body}"
        items.append(
            EvidenceItem(
                item_id=f"ev:{rec.record_id}",
                channel=ChannelKind.EVENT,
                span=_make_span(rec),
                text=summary_line,
                user_text=rec.user_text,
                assistant_text="",
                session_id=rec.session_id,
                turn=rec.turn,
                timestamp=rec.timestamp,
                known_at=rec.known_at,
                score=sc + (0.30 if explicit_event else 0.10),
                entity_keys=rec.entity_keys,
                supersedes_ids=rec.supersedes_ids,
                anchor_ids=rec.supersedes_ids,
                allow_assistant_compress=False,
                is_daily_index=rec.is_daily_index,
                metadata={"event_type": ev_label},
            )
        )

    # Order chronologically for readable state evolution after selecting top-20 by relevance
    items.sort(key=lambda it: (-it.score, it.item_id))
    top_events = items[:20]
    top_events.sort(key=lambda it: (it.timestamp or "", it.turn if it.turn is not None else 0, it.item_id))
    return top_events


_BROAD_EXTRA_STRICT_RE = re.compile(
    r"(?:\bacross\s+(?:all|my|our)\b|\bhow\s+many\s+(?:different|unique)\b|"
    r"\ball\s+(?:my|the)\s+(?:sessions|conversations|plans|projects|events|movies|series)\b|"
    r"\bbetween\s+[A-Z][a-z]+\s+and\s+(?:early\s+|late\s+)?[A-Z][a-z]+\b|"
    r"\bfrom\s+[A-Z][a-z]+\s+through\s+[A-Z][a-z]+\b)",
    re.IGNORECASE,
)


def should_trigger_broad_channel(
    query: str, *, top30_session_entropy: float, num_records: int, num_sessions: int = 0
) -> bool:
    """Strict explicit cross-period/summary gate for Ch4 Broad (Cut 4A: no pure high-entropy fallback)."""
    if num_records < 3:
        return False
    q = query or ""
    if _BROAD_NEGATED_RE.search(q):
        return False
    return bool(_BROAD_SUMMARY_RE.search(q) or _BROAD_EXTRA_STRICT_RE.search(q))


def build_broad_channel(
    view: AuthorizedView,
    *,
    top30_session_entropy: float,
    per_segment_limit: int = 2,
) -> list[EvidenceItem]:
    """L1-Ch4: Cross-Period Early / Mid / Late traceable coverage (audit-clean MapReduce equivalent).

    Partitions L0 authorized records chronologically into 3 buckets and selects the most relevant
    verbatim-backed facts from each period, preserving real physical timestamps (zero unknown dates).
    """
    if not view.profile.enable_broad_channel:
        return []
    records = view.records
    if not should_trigger_broad_channel(
        view.query,
        top30_session_entropy=top30_session_entropy,
        num_records=len(records),
        num_sessions=len({r.session_id for r in records if r.session_id}),
    ):
        return []

    ordered = sorted(
        records,
        key=lambda r: (r.timestamp or "", r.turn if r.turn is not None else 0, r.record_id),
    )
    n = len(ordered)
    c1 = max(1, n // 3)
    c2 = max(c1 + 1, (2 * n) // 3)
    buckets = (
        ("早期(1/3)", ordered[:c1]),
        ("中期(2/3)", ordered[c1:c2]),
        ("近期(3/3)", ordered[c2:]),
    )

    broad_items: list[EvidenceItem] = []
    for seg_label, seg_records in buckets:
        if not seg_records:
            continue
        seg_scores = _bm25f_scores(view.query, seg_records)
        ranked = sorted(range(len(seg_records)), key=lambda i: (-seg_scores[i], i))
        picked = 0
        for i in ranked:
            if picked >= per_segment_limit:
                break
            rec = seg_records[i]
            # Even if lexical overlap is modest, guarantee at least 1 representative anchor per period
            if seg_scores[i] <= 0.0 and picked > 0:
                continue
            body = (rec.user_text or rec.raw_text).strip()
            if not body:
                continue
            ts_str = rec.timestamp[:10] if rec.timestamp else f"Turn#{rec.turn}" if rec.turn is not None else "历史记录"
            broad_items.append(
                EvidenceItem(
                    item_id=f"broad:{seg_label}:{rec.record_id}",
                    channel=ChannelKind.BROAD,
                    span=_make_span(rec),
                    text=f"[{seg_label} | {ts_str}] {body}",
                    user_text=rec.user_text,
                    assistant_text="",
                    session_id=rec.session_id,
                    turn=rec.turn,
                    timestamp=rec.timestamp,
                    known_at=rec.known_at,
                    score=seg_scores[i] + 0.05,
                    entity_keys=rec.entity_keys,
                    supersedes_ids=rec.supersedes_ids,
                    allow_assistant_compress=False,
                    is_daily_index=rec.is_daily_index,
                    metadata={"segment": seg_label},
                )
            )
            picked += 1

    return broad_items
