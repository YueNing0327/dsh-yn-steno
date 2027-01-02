"""Deterministic bilingual (EN + ZH) verbatim sentence splitter with exact character offsets.

Guarantees 100% verbatim substrings (`text[s['start']:s['end']] == s['text']`) with zero train/inference skew.
"""
from __future__ import annotations

import re
from typing import Any

_ABBR_RX = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No|Vol|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$",
    re.I,
)
_SPLIT_CAND_RX = re.compile(
    r"(?:\r?\n+|[。！？；]+|[!?]+(?=\s|$)|(?<!\d)\.(?=\s+[\"'(\[\u4e00-\u9fffA-Z0-9]|$))"
)
_CLAUSE_SPLIT_RX = re.compile(r"(?:[，,；;：:]\s*|\s+)")

_DATE_OR_TIME_RX = re.compile(
    r"(?:\d{4}[-/年.]\d{1,2}(?:[-/月.]\d{1,2})?|\d{1,2}月\d{1,2}[日号]|\d{1,2}:\d{2}|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}|"
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|yesterday|tomorrow|today|last week|next week)\b|"
    r"昨天|今天|明天|前天|后天|上周|下周|月底|月初|星期[一二三四五六日天]|周[一二三四五六日天])",
    re.I,
)
_UPDATE_CUE_RX = re.compile(
    r"(?:改[成到为期]|更新|不再|取消|撤销|取代|换成|推迟|延后|更正|更名为|最新|现在|目前|其实|反而|已经|"
    r"\b(?:update[ds]?|chang(?:e[ds]?|ing)|replac(?:e[ds]?|ing)|cancel(?:l?ed)?|instead|no longer|actually|now|currently|moved to|switched to)\b)",
    re.I,
)


def _split_long_span(text: str, base_start: int, max_chars: int = 360) -> list[tuple[int, int, str]]:
    """Split an overly long unpunctuated span cleanly on clause or space boundaries."""
    out: list[tuple[int, int, str]] = []
    n = len(text)
    pos = 0
    while pos < n:
        if n - pos <= max_chars:
            seg = text[pos:].strip()
            if seg:
                lpad = text.find(seg, pos)
                out.append((base_start + lpad, base_start + lpad + len(seg), seg))
            break
        window = text[pos : pos + max_chars]
        cut = -1
        for m in _CLAUSE_SPLIT_RX.finditer(window):
            if m.end() >= max_chars // 2:
                cut = m.end()
        if cut <= 0:
            cut = max_chars
        raw_seg = text[pos : pos + cut]
        seg = raw_seg.strip()
        if seg:
            lpad = text.find(seg, pos, pos + cut)
            out.append((base_start + lpad, base_start + lpad + len(seg), seg))
        pos += cut
    return out


def split_sentences_with_spans(
    text: str,
    *,
    min_chars: int = 12,
    max_chars: int = 360,
    max_sents: int = 128,
) -> list[dict[str, Any]]:
    """Split `text` into verbatim sentence spans `[{idx, start, end, text, ...}, ...]`."""
    if not text or not text.strip():
        return []
    n = len(text)
    raw_spans: list[tuple[int, int]] = []
    start = 0
    for m in _SPLIT_CAND_RX.finditer(text):
        end = m.end()
        seg_so_far = text[start:end].rstrip()
        if seg_so_far.endswith(".") and _ABBR_RX.search(seg_so_far):
            continue
        raw_spans.append((start, end))
        start = end
    if start < n:
        raw_spans.append((start, n))

    cleaned: list[tuple[int, int, str]] = []
    for s0, e0 in raw_spans:
        sub = text[s0:e0]
        stripped = sub.strip()
        if not stripped:
            continue
        l_off = sub.find(stripped)
        a = s0 + l_off
        b = a + len(stripped)
        if len(stripped) > max_chars:
            cleaned.extend(_split_long_span(stripped, a, max_chars=max_chars))
        else:
            cleaned.append((a, b, stripped))

    if not cleaned:
        return []

    merged: list[tuple[int, int, str]] = []
    for a, b, seg in cleaned:
        if merged and len(seg) < min_chars and (b - merged[-1][0]) <= max_chars + 60:
            pa, _, _ = merged[-1]
            merged[-1] = (pa, b, text[pa:b].strip())
        elif not merged and len(seg) < min_chars and len(cleaned) > 1:
            merged.append((a, b, seg))
        else:
            if merged and len(merged[-1][2]) < min_chars and (b - merged[-1][0]) <= max_chars + 60:
                pa, _, _ = merged[-1]
                merged[-1] = (pa, b, text[pa:b].strip())
            else:
                merged.append((a, b, seg))

    if len(merged) > max_sents:
        k = max_sents
        grouped: list[tuple[int, int, str]] = []
        m_len = len(merged)
        for gi in range(k):
            i0 = (gi * m_len) // k
            i1 = ((gi + 1) * m_len) // k
            if i0 >= i1:
                continue
            a = merged[i0][0]
            b = merged[i1 - 1][1]
            grouped.append((a, b, text[a:b].strip()))
        merged = grouped

    out: list[dict[str, Any]] = []
    tot = len(merged)
    for idx, (a, b, seg) in enumerate(merged):
        out.append({
            "idx": idx,
            "start": a,
            "end": b,
            "text": seg,
            "char_len": len(seg),
            "rel_pos": round(idx / max(1, tot - 1), 4) if tot > 1 else 0.0,
            "has_digit": int(any(ch.isdigit() for ch in seg)),
            "has_date_time": int(bool(_DATE_OR_TIME_RX.search(seg))),
            "has_update_cue": int(bool(_UPDATE_CUE_RX.search(seg))),
        })
    return out


def split_dialogue_turn(
    user_text: str,
    assistant_text: str,
    *,
    max_sents: int = 128,
) -> tuple[str, list[dict[str, Any]]]:
    """Build canonical turn text & role-tagged verbatim sentence spans for a (user, assistant) turn."""
    u = (user_text or "").strip()
    a = (assistant_text or "").strip()
    if u and a:
        u_prefix = "User: "
        a_prefix = "\nAssistant: "
        full = u_prefix + u + a_prefix + a
        u_raw = split_sentences_with_spans(u, max_sents=max(4, max_sents // 3))
        a_raw = split_sentences_with_spans(a, max_sents=max(4, max_sents - len(u_raw)))
        sents: list[dict[str, Any]] = []
        u_off = len(u_prefix)
        for s in u_raw:
            sents.append({**s, "start": s["start"] + u_off, "end": s["end"] + u_off, "role": "user"})
        a_off = len(u_prefix) + len(u) + len(a_prefix)
        for s in a_raw:
            sents.append({**s, "start": s["start"] + a_off, "end": s["end"] + a_off, "role": "assistant"})
        tot = len(sents)
        for i, s in enumerate(sents):
            s["idx"] = i
            s["rel_pos"] = round(i / max(1, tot - 1), 4) if tot > 1 else 0.0
        return full, sents
    if u:
        u_prefix = "User: "
        full = u_prefix + u
        raw = split_sentences_with_spans(u, max_sents=max_sents)
        u_off = len(u_prefix)
        return full, [{**s, "start": s["start"] + u_off, "end": s["end"] + u_off, "role": "user"} for s in raw]
    if a:
        a_prefix = "Assistant: "
        full = a_prefix + a
        raw = split_sentences_with_spans(a, max_sents=max_sents)
        a_off = len(a_prefix)
        return full, [{**s, "start": s["start"] + a_off, "end": s["end"] + a_off, "role": "assistant"} for s in raw]
    return "", []
