"""Track R1 (3.5.4 Research): 0-LLM Deterministic Complex Query Decomposer (`STENO_354_AUTO_SUBQUERY=0|1`).

Strictly bounded & opt-in (default OFF = 0):
- Zero external LLM calls, zero benchmark-specific vocabulary.
- Triggers ONLY on explicit bilingual comparison / multi-item / multi-event queries
  (0% trigger rate on regular single-topic questions).
- Hard cap: returns `[original_query, sub_1, sub_2]` (at most 2 sub-queries, <= 3 total).
- Designed to feed existing asymmetric anchored RRF (`primary_weight=2.0`, `primary_top_k_floor=6`)
  so the original query's Top-6 seats are never displaced.
"""
from __future__ import annotations

import os
import re
from typing import Mapping

from .bilingual_temporal import extract_sub_events, _salient_tokens

ENV_AUTO_SUBQUERY = "STENO_354_AUTO_SUBQUERY"
_TRUTHY = frozenset({"1", "true", "on", "yes"})
MAX_SUB_QUERIES = 2


def is_auto_subquery_enabled(env: Mapping[str, str] | None = None) -> bool:
    src = os.environ if env is None else env
    return str(src.get(ENV_AUTO_SUBQUERY, "0")).strip().lower() in _TRUTHY


# Explicit ZH comparison / multi-item patterns (never fires on simple "我喜欢A和B" casual mentions without multi-item intent)
_ZH_COMPARE_RE = re.compile(
    r"(?:对比|比较|区分|区别)[^？?。！\n]{0,6}?(?:一下)?\s*(.{2,36}?)\s*(?:和|与|跟|以及|vs\.?|VS\.?)\s*(.{2,36}?)(?:这|的|哪个|谁|有什么|分别|各自|怎么|呢|吗|[？?。！]|$)",
)
_ZH_RESPECTIVELY_RE = re.compile(
    r"(.{2,32}?)\s*(?:和|与|跟|、|以及)\s*(.{2,32}?)\s*(?:分别|各自|各是|都是什么|有什么区别|哪个更|谁更|谁先|哪个先)",
)
_ZH_BOTH_RE = re.compile(
    r"(?:把|将|帮我把|帮我查一下|查一下|列一下|汇总一下|总结一下)\s*(.{2,32}?)\s*(?:和|与|跟|以及)\s*(.{2,32}?)\s*(?:都|分别|各自|的情况|的进度|的安排|的计划|的预算|的时间|列出来|整理出来)",
)

# Explicit EN comparison / multi-item patterns
_EN_COMPARE_RE = re.compile(
    r"\b(?:compare|contrast|difference(?:s)?\s+between|distinguish\s+between)\s+(.{3,64}?)\s+(?:and|with|vs\.?|versus|to)\s+(.{3,64}?)(?:\?|$|,|\.)",
    re.IGNORECASE,
)
_EN_VS_RE = re.compile(
    r"(?:^|[:,]\s*|between\s+)(.{3,48}?)\s+\b(?:vs\.?|versus)\b\s+(.{3,48}?)(?:\?|$|,|\.)",
    re.IGNORECASE,
)
_EN_BOTH_RE = re.compile(
    r"\bboth\s+(.{3,56}?)\s+\band\b\s+(.{3,56}?)(?:\?|$|,|\.)",
    re.IGNORECASE,
)

_CLEAN_TRIM_ZH = re.compile(
    r"^(?:请问|帮我|麻烦|你能|可以|我想知道|查一下|看看|告诉我|关于|针对|对于|我之前说的|之前提到的|我们聊过的)+",
)
_CLEAN_TRIM_EN = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+|tell\s+me\s+|what\s+(?:is|are|was|were)\s+|about\s+|the\s+)+",
    re.IGNORECASE,
)
_TRAILING_PUNCT = " \t\r\n?？!！.,，。;；:：\"'()[]（）【】"


def _clean_clause(raw: str) -> str:
    s = (raw or "").strip(_TRAILING_PUNCT)
    s = _CLEAN_TRIM_ZH.sub("", s).strip(_TRAILING_PUNCT)
    s = _CLEAN_TRIM_EN.sub("", s).strip(_TRAILING_PUNCT)
    return s


def _is_valid_subclause(clause: str, orig_norm: str) -> bool:
    if len(clause) < 2 or len(clause) > 90:
        return False
    c_norm = clause.casefold()
    if c_norm == orig_norm:
        return False
    return bool(_salient_tokens(clause))


def decompose_complex_query(
    query: str,
    *,
    max_sub_queries: int = MAX_SUB_QUERIES,
) -> list[str]:
    """Return `[query]` for normal queries, or `[query, sub_1, ...]` (<= 1 + max_sub_queries) for explicit multi-item queries."""
    q = (query or "").strip()
    if not q or max_sub_queries <= 0:
        return [q] if q else []

    orig_norm = q.casefold()
    candidates: list[str] = []

    # 1. Reuse existing high-precision temporal/comparison/numbered sub-event extractor
    sub_events = extract_sub_events(q)
    if len(sub_events) >= 2:
        candidates.extend(sub_events)

    # 2. Explicit comparison / respectively / both patterns (ZH & EN)
    if not candidates:
        for pat in (
            _ZH_COMPARE_RE,
            _ZH_RESPECTIVELY_RE,
            _ZH_BOTH_RE,
            _EN_COMPARE_RE,
            _EN_VS_RE,
            _EN_BOTH_RE,
        ):
            m = pat.search(q)
            if m:
                a, b = _clean_clause(m.group(1)), _clean_clause(m.group(2))
                if a and b and a.casefold() != b.casefold():
                    candidates.extend([a, b])
                    break

    if len(candidates) < 2:
        return [q]

    cleaned: list[str] = []
    seen_norms: set[str] = set()
    for raw in candidates:
        c = _clean_clause(raw)
        if not _is_valid_subclause(c, orig_norm):
            continue
        c_norm = c.casefold()
        if c_norm in seen_norms:
            continue
        seen_norms.add(c_norm)
        cleaned.append(c)
        if len(cleaned) >= max_sub_queries:
            break

    if len(cleaned) < 2:
        return [q]
    return [q, *cleaned]
