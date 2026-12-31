"""Steno 3.5.3 Stage 1 opt-in guards and bugfixes (all default OFF = 0).

Four strictly independent switches, each with <= 3 hyperparameters and 100%
bit-exact zero diff when disabled:
1. STENO_353_STAGE1_BUGFIX:
   - Propagate Write-10 provenance/five4/raw retrieval scores into metadata.
   - Register p2_events (temporal) & p2_broad roots into packed_roots.
   - Deduplicate _note_body derived notes against already-packed P1 source turns.
2. STENO_353_M02_TIERED_PACK:
   - Long-turn pressure elastic p2_floor reduction (600 -> 250) when P2 has no
     high-confidence due/state-change/temporal evidence, giving skipped L2
     primaries priority over low-priority P2 expansion.
   - Tiered rendering for seats >= 7 (Top-6 untouched): verbatim user text
     preserved 100%; fold/omit long assistant text unless user explicitly
     references/depends on assistant facts (retaining necessary negation/time
     anchors). Saved tokens are strictly shielded for rescuing L2-planned
     primaries only (never non-L2 background candidates).
3. STENO_353_LONG_LAST1_GUARD:
   - Remove the short=True blind spot on long-turn corpora for the immediately
     preceding authorized real dialogue turn (excluding _note_body), granting a
     soft-capped protection seat after Top-6 with assistant folding allowed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
import re
from typing import Any, Mapping, Sequence

from ..rb_v10_distill_bala.bala_packer import render_kept_spans
from ..rb_v10_distill_bala.sentence_split import split_sentences
from .balanced_refill import _utc
from .contracts import (
    AuthorizedRecord,
    AuthorizedView,
    ChannelKind,
    EvidenceItem,
)
from .l1_channels import _format_dialogue_text, _make_span, bilingual_tokens
from .l4_renderer import _format_item_block, count_tokens
from .recent_policy import _speaker

# ---------------------------------------------------------------------------
# Environment flags & bounded hyperparameter parsers (<= 3 per switch)
# ---------------------------------------------------------------------------

ENV_STAGE1_BUGFIX = "STENO_353_STAGE1_BUGFIX"

ENV_M02_TIERED_PACK = "STENO_353_M02_TIERED_PACK"
ENV_M02_LOW_P2_FLOOR = "STENO_353_M02_LOW_P2_FLOOR"
ENV_M02_PROTECT_HEAD = "STENO_353_M02_PROTECT_HEAD"

ENV_LONG_LAST1_GUARD = "STENO_353_LONG_LAST1_GUARD"
ENV_LONG_LAST1_MAX_TOK = "STENO_353_LONG_LAST1_MAX_TOK"
ENV_LONG_LAST1_SEAT = "STENO_353_LONG_LAST1_SEAT"

DEFAULT_M02_LOW_P2_FLOOR = 250
DEFAULT_M02_PROTECT_HEAD = 6
DEFAULT_LONG_LAST1_MAX_TOK = 320
DEFAULT_LONG_LAST1_SEAT = 6

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _is_env_on(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in _TRUTHY


def _parse_int_env(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return max(lo, min(hi, val))


def stage1_bugfix_enabled() -> bool:
    return _is_env_on(ENV_STAGE1_BUGFIX)


def m02_tiered_pack_enabled() -> bool:
    return _is_env_on(ENV_M02_TIERED_PACK)


def get_m02_low_p2_floor() -> int:
    return _parse_int_env(ENV_M02_LOW_P2_FLOOR, DEFAULT_M02_LOW_P2_FLOOR, 0, 600)


def get_m02_protect_head() -> int:
    return _parse_int_env(ENV_M02_PROTECT_HEAD, DEFAULT_M02_PROTECT_HEAD, 4, 12)


def long_last1_guard_enabled() -> bool:
    return _is_env_on(ENV_LONG_LAST1_GUARD)


def get_long_last1_max_tok() -> int:
    return _parse_int_env(ENV_LONG_LAST1_MAX_TOK, DEFAULT_LONG_LAST1_MAX_TOK, 80, 600)


def get_long_last1_seat() -> int:
    return _parse_int_env(ENV_LONG_LAST1_SEAT, DEFAULT_LONG_LAST1_SEAT, 4, 12)


# ---------------------------------------------------------------------------
# Switch 1: Write-10 provenance passthrough & _note_body source dedup
# ---------------------------------------------------------------------------

def _coerce_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            return int(s)
    return None


def _coerce_str(val: Any) -> str | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        return s if s else None
    return None


def extract_origin_fields(*mappings: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract Write-10 origin provenance fields from metadata/source mappings."""
    out: dict[str, Any] = {}
    for key in ("origin_turn", "source_turn", "publish_seq"):
        for m in mappings:
            if not isinstance(m, Mapping):
                continue
            v = _coerce_int(m.get(key))
            if v is not None:
                out[key] = v
                break

    for alias in ("origin_root_id", "source_record_id", "origin_id"):
        if "origin_root_id" in out:
            break
        for m in mappings:
            if not isinstance(m, Mapping):
                continue
            s = _coerce_str(m.get(alias))
            if s is not None:
                out["origin_root_id"] = s
                break

    # Fallback: extract origin_turn / origin_root_id from Write-10 `src` pointer list
    if "origin_turn" not in out or "origin_root_id" not in out:
        for m in mappings:
            if not isinstance(m, Mapping):
                continue
            src_list = m.get("src")
            if not isinstance(src_list, (list, tuple)) or not src_list:
                continue
            first = src_list[0]
            if not isinstance(first, Mapping):
                continue
            if "origin_turn" not in out:
                t = _coerce_int(first.get("turn_seq"))
                if t is None:
                    t = _coerce_int(first.get("turn"))
                if t is not None:
                    out["origin_turn"] = t
            if "origin_root_id" not in out:
                rid = _coerce_str(first.get("record_id") or first.get("source_id") or first.get("msg_id"))
                if rid is not None:
                    out["origin_root_id"] = rid
            break
    return out


def is_real_dialogue_item(item: EvidenceItem) -> bool:
    """Return True for a real spoken dialogue turn (not an unsigned _note_body note)."""
    if item.metadata.get("_note_body") and not (item.user_text and item.user_text.strip()):
        return False
    return bool((item.user_text and item.user_text.strip()) or (item.assistant_text and item.assistant_text.strip()))


def find_note_body_packed_source(
    cand: EvidenceItem,
    records_by_id: Mapping[str, AuthorizedRecord],
    packed_dialogue_roots: set[str],
    packed_dialogue_turns: Mapping[tuple[str, int], str],
) -> str | None:
    """If `cand` is an unsigned _note_body derived note whose source original turn
    is already packed in P1, return that packed source turn's `root_id`; else None.

    Strictly matches provenance origin (`origin_root_id` or `(session_id, origin_turn/source_turn)`),
    NEVER `supersedes_ids` or `five4_target`, so newer update notes are never conflated
    with the older turns they supersede.
    """
    rec = records_by_id.get(cand.span.root_id)
    is_note = bool(cand.metadata.get("_note_body")) or (rec is not None and bool(rec.extra.get("_note_body")))
    if not is_note or (cand.user_text and cand.user_text.strip()):
        return None

    extra = rec.extra if rec is not None else {}
    origin_root = _coerce_str(
        cand.metadata.get("origin_root_id")
        or extra.get("origin_root_id")
        or extra.get("source_record_id")
        or extra.get("origin_id")
    )
    if origin_root and origin_root in packed_dialogue_roots:
        return origin_root

    origin_turn = _coerce_int(cand.metadata.get("origin_turn"))
    if origin_turn is None:
        origin_turn = _coerce_int(extra.get("origin_turn"))
    if origin_turn is None:
        origin_turn = _coerce_int(cand.metadata.get("source_turn"))
    if origin_turn is None:
        origin_turn = _coerce_int(extra.get("source_turn"))

    if origin_turn is not None:
        sess = cand.session_id or (rec.session_id if rec is not None else None) or ""
        if sess:
            matched = packed_dialogue_turns.get((sess, origin_turn))
            if matched is not None:
                return matched
    return None


# ---------------------------------------------------------------------------
# Switch 2: M02 Long-Turn Tiered Packing & Elastic P2 Floor
# ---------------------------------------------------------------------------

_HIGH_CONF_OPS = frozenset({"update", "cancel", "retract", "correct", "supersede", "drop"})
_HIGH_CONF_STATUS = frozenset({"latest_update", "cancelled", "superseded"})

_USER_DEPENDS_ON_ASSISTANT_RE = re.compile(
    r"(?:推荐|建议|方案|哪种|哪个|哪家|哪款|帮我(?:选|算|查|找|列|写|安排|定|确认|对比|分析)|"
    r"给我(?:推荐|列|算|看|查)|多少钱|多少|怎么(?:做|办|选|配|改|弄)|"
    r"刚才(?:那个|说的)|这个|那个|上面|前面|你(?:说的|提的|给的|推荐的|帮我|刚说)|"
    r"第[一二三四五1-5]个|就(?:按|选|用|定)(?:这个|那个|它)|"
    r"\b(?:recommend(?:ed|ation)?|suggest(?:ed|ion)?|which\s+one|what\s+(?:is|are|should|would)|"
    r"how\s+(?:much|many|do|should)|that\s+one|this\s+one|the\s+(?:first|second|third)\s+one|"
    r"option\s*[a-d1-4]|you\s+(?:said|mentioned|recommended|suggested)|above|earlier|compare)\b)",
    re.IGNORECASE,
)

_NEGATION_OR_TIME_ANCHOR_RE = re.compile(
    r"(?:不要|不能|不可|不行|不是|并非|未|没有|没法|取消|作废|不再|禁止|过敏|忌|避免|改为|改成|更正|纠正|"
    r"\d{4}[-/年]\d{1,2}(?:[-/月]\d{1,2}[日号]?)?|\d{1,2}月\d{1,2}[日号]|\d{1,2}:\d{2}|"
    r"昨天|今天|明天|上周|本周|下周|改期|截止|到期|"
    r"\b(?:not|never|no\s+longer|cannot|can't|won't|don't|doesn't|didn't|cancelled|canceled|"
    r"avoid|allergic|instead\s+of|rather\s+than|actually|correction|rescheduled|deadline|"
    r"yesterday|today|tomorrow|week\s+\d+)\b|"
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}\b)",
    re.IGNORECASE,
)


def has_high_conf_p2(supplements: Sequence[EvidenceItem]) -> bool:
    """Return True if P2 candidates contain high-confidence due, state-change, or temporal evidence."""
    for it in supplements:
        if it.date_clue_text:
            return True
        if it.supersedes_ids:
            return True
        op = str(it.metadata.get("five4_op") or "").strip().lower()
        if op in _HIGH_CONF_OPS:
            return True
        st = str(it.metadata.get("status_tag") or "").strip().lower()
        if st in _HIGH_CONF_STATUS:
            return True
        if it.channel == ChannelKind.EVENT and it.metadata.get("temporal_mode"):
            return True
        if it.channel == ChannelKind.BROAD and float(it.score) >= 0.60:
            return True
        if it.channel == ChannelKind.EVENT and not it.metadata.get("temporal_mode") and float(it.score) >= 0.85:
            return True
    return False


def is_assistant_heavy_doc_qa(
    primary_items: Sequence[EvidenceItem],
    *,
    asst_ratio_threshold: float = 3.0,
    max_avg_user_tokens: float = 150.0,
    massive_asst_ratio_threshold: float = 2.5,
    min_massive_asst_tokens: float = 700.0,
) -> bool:
    """Return True when Top-12 real dialogue turns exhibit doc-QA asymmetry
    (e.g., BEAM-100K: either short-user/long-asst with ratio > 3.0 & avg_u < 150,
    or long-passage doc-QA with ratio >= 2.5 & avg_asst >= 700 tok — vs M02 long-turn
    conversations where ratio <= 1.80 and avg_asst <= 402 tok).

    Automatically bypasses M02_TIERED_PACK, LONG_LAST1_GUARD, and NARROW_RECENT_DAILY
    so assistant-heavy doc-QA corpora suffer zero regression.
    """
    real_sample = [it for it in primary_items[:12] if is_real_dialogue_item(it)]
    if not real_sample:
        return False
    total_user_chars = sum(len((it.user_text or "").strip()) for it in real_sample)
    total_asst_chars = sum(len((it.assistant_text or "").strip()) for it in real_sample)
    asst_ratio = total_asst_chars / max(total_user_chars, 1)
    if asst_ratio < min(asst_ratio_threshold, massive_asst_ratio_threshold):
        return False
    if asst_ratio > asst_ratio_threshold:
        avg_user_tokens = sum(count_tokens((it.user_text or "").strip()) for it in real_sample) / len(real_sample)
        if avg_user_tokens < max_avg_user_tokens:
            return True
    if asst_ratio >= massive_asst_ratio_threshold:
        avg_asst_tokens = sum(count_tokens((it.assistant_text or "").strip()) for it in real_sample) / len(real_sample)
        if avg_asst_tokens >= min_massive_asst_tokens:
            return True
    return False


def is_long_turn_pressure(
    core_primary_items: Sequence[EvidenceItem],
    p0_tokens: int,
    p1_cap_default: int,
) -> bool:
    """Return True when the primary pool exhibits long-turn / budget-pressure characteristics."""
    if not core_primary_items:
        return False
    sample = core_primary_items[:12]
    avg_chars = sum(len(it.text) for it in sample) / max(1, len(sample))
    if avg_chars >= 600:
        return True
    demand = p0_tokens + sum(count_tokens(_format_item_block(it, {}) + "\n\n") for it in core_primary_items)
    return demand > p1_cap_default


def user_depends_on_assistant(user_text: str) -> bool:
    return bool(_USER_DEPENDS_ON_ASSISTANT_RE.search(user_text or ""))


def tiered_compact_body(
    item: EvidenceItem,
    query: str,
    *,
    current_text: str | None = None,
) -> str | None:
    """Build a tiered-rendered body for seat >= 7 under budget pressure.

    Invariants:
    - 100% verbatim `item.user_text` is ALWAYS preserved.
    - When `user_text` does NOT explicitly reference/depend on assistant facts:
      omit long assistant text (keeping at most 1 compact unique negation/time-anchor
      sentence if assistant introduces one absent from `user_text`).
    - When `user_text` explicitly references/depends on assistant facts:
      fold assistant text tightly to 1-2 essential factual/negation/time-anchor/query
      verbatim sentences (<= 64 tokens) instead of dropping it blindly.
    """
    if not item.allow_assistant_compress or not item.user_text.strip() or not item.assistant_text.strip():
        return None
    cur_body = current_text if current_text is not None else item.text
    cur_tok = count_tokens(cur_body)
    user_only = f"用户：{item.user_text}"
    user_only_tok = count_tokens(user_only)
    if cur_tok <= user_only_tok + 12:
        return None

    spans = split_sentences(item.assistant_text)
    q_terms = set(bilingual_tokens(query or ""))
    u_lower = item.user_text.casefold()
    u_anchors = {m.group(0).casefold() for m in _NEGATION_OR_TIME_ANCHOR_RE.finditer(item.user_text)}

    if not user_depends_on_assistant(item.user_text):
        # Check if assistant carries any unique negation or time anchor absent from user_text
        anchor_candidates: list[tuple[int, int, int, str]] = []
        for sp in spans:
            st = sp.text.strip()
            if not st:
                continue
            st_tok = count_tokens(st)
            if st_tok > 48:
                continue
            hits = {m.group(0).casefold() for m in _NEGATION_OR_TIME_ANCHOR_RE.finditer(st)} - u_anchors
            if not hits or st.casefold() in u_lower:
                continue
            q_ov = len(q_terms.intersection(bilingual_tokens(st))) if q_terms else 0
            anchor_candidates.append((q_ov, len(hits), -st_tok, st))
        if anchor_candidates:
            anchor_candidates.sort(reverse=True)
            candidate = f"{user_only}\n助手：{anchor_candidates[0][3]}"
            if count_tokens(candidate) < cur_tok - 8:
                return candidate
        return user_only if user_only_tok < cur_tok - 8 else None

    # User depends on / references assistant: keep compact verbatim factual/anchor/query slice (<= 64 tok)
    if not spans:
        return None
    scored: list[tuple[float, int, int]] = []
    for sp in spans:
        st = sp.text.strip()
        if not st:
            continue
        st_tok = count_tokens(st)
        if st_tok > 64:
            continue
        q_ov = len(q_terms.intersection(bilingual_tokens(st))) if q_terms else 0
        has_anchor = 1.0 if _NEGATION_OR_TIME_ANCHOR_RE.search(st) else 0.0
        has_num = 1.0 if any(ch.isdigit() for ch in st) else 0.0
        score = 2.0 * q_ov + 1.5 * has_anchor + 0.6 * has_num + (0.2 if sp.idx == 0 else 0.0)
        scored.append((score, -st_tok, sp.idx))
    if not scored:
        return None
    scored.sort(reverse=True)
    chosen: list[int] = []
    used = 0
    for _, neg_tok, idx in scored:
        t = -neg_tok
        if used + t <= 64 and len(chosen) < 2:
            chosen.append(idx)
            used += t
    if not chosen:
        return None
    rendered, _ = render_kept_spans(item.assistant_text, spans, sorted(chosen))
    candidate = f"{user_only}\n助手：{rendered}"
    return candidate if count_tokens(candidate) < cur_tok - 8 else None


# ---------------------------------------------------------------------------
# Switch 3: Long-Turn Last-1 Real Dialogue Turn Soft Protection
# ---------------------------------------------------------------------------

def resolve_long_last1_speaker(
    view: AuthorizedView,
    pool: Sequence[EvidenceItem],
) -> EvidenceItem | None:
    """Resolve the immediately preceding authorized real dialogue turn (excluding _note_body).

    Strictly enforces L0 causality (`timestamp <= view.now`, `known_at <= view.now`,
    `turn <= cutoff_turn`, non-revoked, non-daily-index, non-_note_body).
    Uses UTC timestamp ordering first when timestamps exist so cross-session turns
    with per-session turn numbering still select the true chronological last turn.
    """
    best_key: tuple[int, float, int, int] | None = None
    best_rec: AuthorizedRecord | None = None
    for idx, r in enumerate(view.records):
        if not _speaker(view, r):
            continue
        ts_dt = _utc(r.timestamp)
        if r.timestamp and ts_dt is not None and ts_dt > view.now:
            continue
        if r.known_at:
            kn_dt = _utc(r.known_at)
            if kn_dt is None or kn_dt > view.now:
                continue
        has_ts = 1 if ts_dt is not None else 0
        ts_epoch = ts_dt.timestamp() if ts_dt is not None else 0.0
        turn_val = r.turn if r.turn is not None else -1
        key = (has_ts, ts_epoch, turn_val, idx)
        if best_key is None or key > best_key:
            best_key = key
            best_rec = r

    if best_rec is None:
        return None
    for it in pool:
        if it.item_id == best_rec.record_id:
            return it
    return EvidenceItem(
        item_id=best_rec.record_id,
        channel=ChannelKind.DIALOGUE,
        span=_make_span(best_rec),
        text=_format_dialogue_text(best_rec, pair_enabled=view.profile.enable_dialogue_pairing),
        user_text=best_rec.user_text,
        assistant_text=best_rec.assistant_text,
        session_id=best_rec.session_id,
        turn=best_rec.turn,
        timestamp=best_rec.timestamp,
        known_at=best_rec.known_at,
        entity_keys=best_rec.entity_keys,
        supersedes_ids=best_rec.supersedes_ids,
        embedding=best_rec.embedding,
        allow_assistant_compress=bool(best_rec.assistant_text),
        is_daily_index=best_rec.is_daily_index,
        metadata={"_long_last1_guard": True},
    )
