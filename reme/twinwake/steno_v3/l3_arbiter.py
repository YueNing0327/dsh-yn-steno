"""L3 Single Budget Arbiter & Single-Pass Packer.

Core guarantees:
1. Single global hard budget (`profile.total_budget`, default 4,500) checked via `l4_renderer.dry_run_tokens`.
2. Four-tier elastic borrow/return:
   - P0: Fixed headers & anti-fabrication contract.
   - P1: Primary DialogueUnits + anchored correction/update dependencies (protected by `total_budget - p2_floor`).
   - P2: Elastic supplement zone (default floor 600, can expand organically into unused P1 space up to 4,500).
         Includes Five4 verbatim, atomic date clues (zero orphan dates), Ch4 Broad, and Ch3 Events.
   - P3: Surplus refill zone (unused P2 space automatically returned to authorized `neighbor` / `recent`).
3. Single-pass long-assistant compression (RB-10.1/V11 style):
   - NEVER truncates user verbatim text; NEVER lowers RB-10.1 pressure threshold below 3,800 due to P2 reserve.
   - Only folds long assistant replies (> 120 tokens, > 3 sentences) when budget pressure is real,
     locking first/last sentences, temporal cues, and query-matched sentences (100% verbatim substring fidelity).
4. Three-layer deduplication:
   - (1) inline-date-stripped user text match, (2) same-path span and content coverage,
     (3) root_id dedup across P1/P2/P3.
5. Fixes Seat2 BackPack space-waste bug: skipping an oversized item NEVER aborts smaller subsequent items,
   and post-eviction slack triggers a priority-order retry pass.
"""
from __future__ import annotations

from .diagnostic_events import Stage, observed

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import logging
import os
from math import isfinite
from pathlib import Path
import re
from typing import TYPE_CHECKING, Callable, Protocol, Sequence

from ..nextgen_v12._p0b1_tracks import is_downstream_v2_enabled
from .contracts import (
    MAX_SUPPLEMENT_FLOOR,
    AdjudicationPlan,
    AuthorizedView,
    BudgetLedger,
    ChannelKind,
    EvidenceItem,
    PackingPlan,
)
from .l1_channels import bilingual_tokens
from .l4_renderer import (
    ANTI_FABRICATION_CONTRACT,
    _POLAR_VERIFY_Q_RE,
    _detect_self_contradictions,
    _format_item_block,
    _new_draft_counter,
    _tc_clean_asst_enabled,
    clean_assistant_safe,
    count_tokens,
    dry_run_tokens,
    render_draft,
    strip_inline_dates,
)

if TYPE_CHECKING:
    from ..rb_v10_distill_bala.sentence_split import SentenceSpan

_LOG = logging.getLogger(__name__)

# Universal Phase 3A priority neighbor guardrails (when dynamic-K expanded primaries also compete for slack).
MAX_PRIORITY_P3_NEIGHBORS: int = 6
MIN_PRIORITY_P3_NEIGHBORS: int = 2
PRIORITY_P3_NEIGHBOR_BUDGET_SHARE: float = 0.45

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])\s*")
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_WS_RE = re.compile(r"\s+")
_G8_SENT_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])\s+|\n+")
_G8_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]{1,}|[\u4e00-\u9fff]{2,}")
_G8_NUM_DATE_AMT_RE = re.compile(
    r"(?:\$\s*\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s*(?:%|percent|dollars?|usd|eur|gbp|km|miles?|lbs?|kg|"
    r"hours?|hrs?|mins?|minutes?|days?|weeks?|months?|years?|元|块|万|千|亿|小时|分钟|天|周|个月|年|公里|米|斤|公斤)\b|"
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?\b|"
    r"\b\d{4}[-/年]\d{1,2}(?:[-/月]\d{1,2}[日号]?)?|\d{1,2}月\d{1,2}[日号]|\b\d{1,2}:\d{2}(?:\s*(?:am|pm))?\b|"
    r"\b\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th)?\b)",
    re.IGNORECASE,
)
_G8_PROPER_PHRASE_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+|[A-Z]{2,}[A-Z0-9]*)\b")
_G8_CAP_WORD_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_G8_EN_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "your", "have", "are", "was", "were",
    "will", "would", "could", "should", "can", "may", "might", "must", "shall", "not", "but",
    "you", "they", "them", "their", "our", "his", "her", "its", "she", "him", "who", "whom",
    "what", "which", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "only", "own", "same", "than", "too", "very", "just", "also",
    "about", "above", "after", "again", "against", "between", "into", "through", "during", "before",
    "under", "over", "then", "once", "here", "there", "these", "those", "been", "being", "has",
    "had", "having", "does", "did", "doing", "make", "made", "get", "got", "use", "used", "using",
    "like", "well", "even", "back", "still", "way", "take", "want", "need", "help", "let", "know",
    "sure", "yes", "please", "thank", "thanks", "hello", "great", "good", "best", "feel", "free",
    "hope", "based", "however", "therefore", "furthermore", "additionally", "overall", "summary",
    "note", "remember", "important", "consider", "include", "including", "example", "examples",
})


def _g8_norm_ws(s: str) -> str:
    return _WS_RE.sub(" ", s).strip()


def _g8_split_sents(text: str) -> list[str]:
    if not text:
        return []
    return [p.strip() for p in _G8_SENT_SPLIT_RE.split(text) if p.strip()]


def _g8_extract_delta_text(full_text: str, pruned_text: str) -> str:
    if not full_text:
        return ""
    p_norm = _g8_norm_ws(pruned_text).lower()
    out: list[str] = []
    for s in _g8_split_sents(full_text):
        sn = _g8_norm_ws(s).lower()
        if not sn or sn in p_norm:
            continue
        sn_clean = re.sub(r"^[\-\*\•\d\.\)\s#]+", "", sn).strip()
        if sn_clean and len(sn_clean) >= 6 and sn_clean in p_norm:
            continue
        out.append(s)
    return "\n".join(out)


def _g8_extract_content_words(text: str) -> set[str]:
    out: set[str] = set()
    for m in _G8_WORD_RE.finditer(text.lower()):
        w = m.group(0).strip("'-")
        if w and (len(w) >= 3 or "\u4e00" <= w[0] <= "\u9fff") and w not in _G8_EN_STOPWORDS:
            out.add(w)
    return out


def _g8_extract_num_date_amt(text: str) -> set[str]:
    return {_g8_norm_ws(m.group(0)).lower() for m in _G8_NUM_DATE_AMT_RE.finditer(text) if m.group(0).strip()}


def _g8_extract_proper_nouns(text: str) -> set[str]:
    out: set[str] = set()
    for m in _G8_PROPER_PHRASE_RE.finditer(text):
        tok = _g8_norm_ws(m.group(0))
        if tok.lower() not in _G8_EN_STOPWORDS and len(tok) >= 2:
            out.add(tok.lower())
    for s in _g8_split_sents(text):
        words = s.split()
        if len(words) <= 1:
            continue
        mid = " ".join(words[1:])
        for m in _G8_CAP_WORD_RE.finditer(mid):
            w = m.group(0).lower()
            if w not in _G8_EN_STOPWORDS:
                out.add(w)
    return out


def _compute_unfold_new_info_proxy(
    item: EvidenceItem,
    pruned_text: str,
    p1_primary: Sequence[EvidenceItem],
    text_overrides: dict[str, str],
    query: str,
) -> int:
    """Compute NewInfo_proxy(full \\ pruned, packed_p1) for Phase 3b G8 unfold gating."""
    delta_txt = _g8_extract_delta_text(item.text, pruned_text)
    if not delta_txt:
        return 0
    base_txt = "\n".join(text_overrides.get(it.item_id, it.text) for it in p1_primary)
    q_words = _g8_extract_content_words(query or "")
    d_pn = _g8_extract_proper_nouns(delta_txt)
    d_nda = _g8_extract_num_date_amt(delta_txt)
    d_w = _g8_extract_content_words(delta_txt)
    b_pn = _g8_extract_proper_nouns(base_txt)
    b_nda = _g8_extract_num_date_amt(base_txt)
    b_w = _g8_extract_content_words(base_txt)
    return len(d_pn - b_pn) + len(d_nda - b_nda) + len((q_words & d_w) - b_w)
_TEMPORAL_CUE_RE = re.compile(
    r"(?:\d{4}[-/年]\d{1,2}(?:[-/月]\d{1,2}[日号]?)?|\d{1,2}月\d{1,2}[日号]|\d{1,2}:\d{2}|"
    r"昨天|今天|明天|上周|本周|下周|改期|改为|改成|截止|到期|取消|"
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?\b|"
    r"\bWeek\s+\d+\b|\b\d+\s+(?:days?|weeks?|months?)\b|"
    r"\b(?:yesterday|today|tomorrow|deadline|rescheduled|cancelled|updated|changed|milestone|testing\s+period|final\s+deployment)\b)",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _load_rb10_pruner():
    """Load audit-clean zero-100K-leak OOD RB-10.1/10.2 Stacked-GBDT sentence pruner + bala_pack."""
    try:
        from ..rb_v10_distill_bala.bala_packer import bala_pack
        from ..rb_v10_distill_bala.features import extract_block_features, has_time_anchor
        from ..rb_v10_distill_bala.json_tree import PureJsonStackedGBDT
        from ..rb_v10_distill_bala.sentence_split import split_sentences

        wdir = Path(__file__).resolve().parent.parent / "rb_v10_distill_bala" / "weights"
        wpath = wdir / "student_pruner_stacked_gbdt_500k1m_ood.json"
        if not wpath.is_file():
            wpath = wdir / "student_pruner_stacked_gbdt.json"
        if wpath.is_file():
            return PureJsonStackedGBDT.load(wpath), extract_block_features, split_sentences, bala_pack, has_time_anchor
        _LOG.warning("RB-10.1 pruner weights not found at %s; falling back to lexical folding.", wpath)
    except Exception as exc:
        _LOG.warning("Failed to load RB-10.1 pruner (%s); falling back to lexical folding.", exc)
    return None


class Pruner(Protocol):
    """Score each source sentence once; L3 still controls the adjustments and Bala quota."""

    def __call__(
        self, query: str, spans: tuple[SentenceSpan, ...], *, same_turn_user: str
    ) -> Sequence[float]: ...


@dataclass(frozen=True, slots=True)
class CompressionObservation:
    """Coordinates and adjusted scores from the *accepted* original-text Bala proposal."""

    spans: tuple[SentenceSpan, ...]
    scores: tuple[float, ...]
    kept_indices: tuple[int, ...]
    anchor_indices: tuple[int, ...]


CompressionObserver = Callable[[EvidenceItem, CompressionObservation], None]


@dataclass(slots=True)
class _Prediction:
    spans: tuple[SentenceSpan, ...]
    features: list[list[float]]
    scores: list[float]
    reliable: bool


class _CompressionRequest:
    """Quota retries share prediction, never a previous quota's compressed text."""

    def __init__(self, pruner: Pruner | None, observer: CompressionObserver | None) -> None:
        self.pruner = pruner
        self.observer = observer
        self.predictions: dict[tuple[str, str], _Prediction] = {}
        self.proposals: dict[str, list[tuple[str, CompressionObservation]]] = defaultdict(list)

    def publish(self, primary: Sequence[EvidenceItem], overrides: dict[str, str]) -> None:
        if self.observer is None:
            return
        for item in primary:
            actual = overrides.get(item.item_id)
            for proposed, observation in self.proposals.get(item.item_id, ()):
                # Equal text at two quotas need not identify the same source indices.
                # Keep proposal objects alive until all evictions and unfolds have settled.
                if proposed is actual:
                    self.observer(item, observation)
                    break


def _compress_long_assistant(
    item: EvidenceItem,
    query: str,
    target_ratio: float = 0.62,
    *,
    max_asst_tokens: int | None = None,
    min_asst_trigger: int = 120,
    request: _CompressionRequest | None = None,
) -> str | None:
    """Fold ONLY long assistant replies using RB-10.1 38KB Stacked-GBDT (with clean lexical fallback).

    100% verbatim substring fidelity; user text is NEVER truncated.
    """
    if not item.allow_assistant_compress or not item.assistant_text:
        return None
    orig_asst_tok = count_tokens(item.assistant_text)
    if orig_asst_tok <= min_asst_trigger:
        return None

    from .temporal_broad import is_temporal_order_query

    temporal_q = is_temporal_order_query(query)
    asst_work = clean_assistant_safe(item.assistant_text) if _tc_clean_asst_enabled() else item.assistant_text
    if "```" in asst_work and (temporal_q or max_asst_tokens is not None):
        asst_work = _CODE_BLOCK_RE.sub(
            lambda m: "[code block omitted]" if count_tokens(m.group(0)) >= 55 else m.group(0),
            asst_work,
        )
        folded_tok = count_tokens(asst_work)
        target_chk = max(45, int(orig_asst_tok * target_ratio))
        if max_asst_tokens is not None:
            target_chk = min(target_chk, max(40, int(max_asst_tokens)))
        if folded_tok <= target_chk and folded_tok < orig_asst_tok - 10:
            return f"用户：{item.user_text}\n助手：{asst_work}" if item.user_text else f"助手：{asst_work}"

    custom = request.pruner if request is not None else None
    if custom is None:
        rb10 = _load_rb10_pruner()
    else:
        from ..rb_v10_distill_bala import bala_pack, extract_block_features, has_time_anchor, split_sentences

        rb10 = (None, extract_block_features, split_sentences, bala_pack, has_time_anchor)
    if rb10 is not None:
        pruner, extract_feats, split_fn, bala_pack_fn, has_time_anchor_fn = rb10
        previous = request.predictions.get((item.item_id, asst_work)) if request is not None else None
        spans = previous.spans if previous else split_fn(asst_work)
        if len(spans) <= 2:
            if asst_work != item.assistant_text:
                return f"用户：{item.user_text}\n助手：{asst_work}" if item.user_text else f"助手：{asst_work}"
            return None
        if previous:
            feats, base_scores, reliable = previous.features, previous.scores, previous.reliable
        else:
            if request is not None:
                spans = tuple(spans)
            feats = extract_feats(query, spans, same_turn_user=item.user_text or "")
            reliable = True
            try:
                if custom is None:
                    raw_scores, _ = pruner.predict_block(feats)
                else:
                    raw_scores = custom(query, spans, same_turn_user=item.user_text or "")
                base_scores = [float(x) for x in raw_scores]
                if request is not None and (len(base_scores) != len(spans) or not all(map(isfinite, base_scores))):
                    raise ValueError("Expected one finite score per sentence")
            except Exception:
                # Preserve native folding on model failure, but never offer fallback scores for refill.
                reliable = False
                base_scores = [0.5] * len(spans)
            if request is not None:
                request.predictions[item.item_id, asst_work] = _Prediction(spans, feats, base_scores, reliable)

        target_tok = max(45, int(orig_asst_tok * target_ratio))
        if max_asst_tokens is not None:
            eff_max = max(max_asst_tokens, 260) if temporal_q else max_asst_tokens
            target_tok = min(target_tok, max(40, int(eff_max)))

        # Track A1 universal fact-preservation scoring + Bala submodular packing
        adj_scores: list[float] = []
        hard_anchors: list[int] = []
        time_anchors: list[int] = []
        q_match_anchors: list[int] = []
        for i, sp in enumerate(spans):
            f = feats[i]
            s = sp.text
            q_cov, q_num_ov = f[2], f[4]
            is_turn, is_boiler, is_list = f[16], f[17], f[18]
            has_time = (f[20] > 0.0) or bool(_TEMPORAL_CUE_RE.search(s)) or has_time_anchor_fn(s)
            has_num_unit, pn_dens = f[21] > 0.0, f[22]
            sc = max(0.0, base_scores[i])
            if has_time:
                sc += 0.60 if temporal_q else 0.42
                time_anchors.append(i)
            if q_num_ov > 0.0:
                sc += 0.45 * q_num_ov
                q_match_anchors.append(i)
            if q_cov > 0.0:
                sc += 0.30 * q_cov
                if q_cov >= 0.35:
                    q_match_anchors.append(i)
            if has_num_unit:
                sc += 0.18
            if pn_dens > 0.0:
                sc += 0.16 * min(1.0, pn_dens * 4.0)
            if is_list > 0.0:
                sc += 0.18
            if is_turn > 0.0:
                sc += 0.12
            if is_boiler > 0.0:
                sc = max(0.01, sc - 0.35)
            adj_scores.append(sc)

        q_match_anchors = sorted(set(q_match_anchors), key=lambda idx: (-adj_scores[idx], idx))
        time_anchors = sorted(set(time_anchors), key=lambda idx: (-adj_scores[idx], idx))
        if temporal_q:
            hard_anchors.extend(time_anchors)
            hard_anchors.extend(q_match_anchors)
        else:
            hard_anchors.extend(q_match_anchors[:3])
            hard_anchors.extend(time_anchors[:6])
        if feats[0][17] <= 0.0:
            hard_anchors.append(0)

        pack_res = bala_pack_fn(
            asst_work,
            adj_scores,
            target_tok,
            spans=spans,
            hard_anchor_indices=hard_anchors,
            lock_boundaries=False,
            lock_time_anchors=False,
            bridge_single_gaps=True,
            novelty_weight=0.25,
            cost_exponent=0.65,
            token_counter=count_tokens,
        )
        folded_asst = pack_res.text
        if not folded_asst or count_tokens(folded_asst) >= orig_asst_tok - 10:
            return None
        folded = f"用户：{item.user_text}\n助手：{folded_asst}" if item.user_text else f"助手：{folded_asst}"
        if (
            request is not None
            and request.observer is not None
            and reliable
            and asst_work == item.assistant_text
            and "```" not in asst_work
            and "[...]" not in asst_work
            and pack_res.fidelity_ok
            and pack_res.new_tokens <= target_tok
            and set(pack_res.anchor_indices) <= set(pack_res.kept_indices)
        ):
            observation = CompressionObservation(
                spans, tuple(adj_scores), pack_res.kept_indices, pack_res.anchor_indices
            )
            request.proposals[item.item_id].append((folded, observation))
        return folded

    sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(asst_work) if s.strip()]
    if len(sents) <= 2:
        return None
    model_scores = None

    q_toks = set(bilingual_tokens(query))
    scored: list[tuple[int, float, int, bool, bool]] = []
    for idx, s in enumerate(sents):
        is_first = idx == 0
        is_last = idx == len(sents) - 1
        has_time = bool(_TEMPORAL_CUE_RE.search(s))
        lock_time = has_time and (temporal_q or max_asst_tokens is None)
        locked = is_first or (is_last and max_asst_tokens is None) or lock_time
        time_bonus = 0.65 if (has_time and temporal_q) else (0.35 if has_time else 0.0)
        if model_scores is not None and idx < len(model_scores):
            util = model_scores[idx] + time_bonus
        else:
            s_toks = set(bilingual_tokens(s))
            overlap = len(q_toks & s_toks) / max(1, len(q_toks)) if q_toks else 0.0
            util = overlap + time_bonus
        scored.append((idx, util, count_tokens(s), locked, has_time))

    target_tok = max(45, int(orig_asst_tok * target_ratio))
    if max_asst_tokens is not None:
        eff_max = max(max_asst_tokens, 260) if temporal_q else max_asst_tokens
        target_tok = min(target_tok, max(40, int(eff_max)))

    date_cap = 320 if temporal_q else target_tok
    chosen_indices: set[int] = set()
    used_tok = 0
    locked_items = [x for x in scored if x[3]]
    locked_items.sort(key=lambda x: (0 if x[4] else 1, x[0]))
    for idx, _, t, _, _ in locked_items:
        if used_tok + t <= date_cap or not chosen_indices:
            chosen_indices.add(idx)
            used_tok += t

    unlocked = [x for x in scored if x[0] not in chosen_indices]
    unlocked.sort(key=lambda x: (-x[1], x[0]))
    for idx, _, t, _, _ in unlocked:
        if used_tok + t <= target_tok:
            chosen_indices.add(idx)
            used_tok += t

    kept_sents = [sents[i] for i in sorted(chosen_indices)]
    folded_asst = " ".join(kept_sents)
    if count_tokens(folded_asst) >= orig_asst_tok - 10:
        return None

    if item.user_text:
        return f"用户：{item.user_text}\n助手：{folded_asst}"
    return f"助手：{folded_asst}"


def _covers_fragment(packed: EvidenceItem, cand: EvidenceItem) -> bool:
    outer, inner = packed.span, cand.span
    if outer.path != inner.path or inner.start_line < outer.start_line:
        return False
    last = max(inner.start_line, inner.end_line)
    if last > max(outer.start_line, outer.end_line):
        return False
    if (
        outer.char_start is not None and outer.char_end is not None
        and inner.char_start is not None and inner.char_end is not None
    ):
        return outer.char_start <= inner.char_start <= inner.char_end <= outer.char_end and cand.text in packed.text

    # Markdown can split one physical line into several chunks without column offsets.
    # In that case compare whole lines, not arbitrary substrings ("ALPHA" vs "not ALPHA").
    if cand.text == packed.text:
        return True
    start = inner.start_line - outer.start_line
    stop = last - outer.start_line + 1
    return "\n" in packed.text and packed.text.split("\n")[start:stop] == cand.text.split("\n")


def _is_duplicate_of_packed(
    cand: EvidenceItem,
    packed_roots: set[str],
    packed_coords: list[EvidenceItem],
    packed_user_texts: set[str],
) -> bool:
    """Three-layer deduplication: root_id -> covered fragment -> stripped user verbatim."""
    if cand.span.root_id in packed_roots:
        return True
    if cand.span.path and cand.span.start_line > 0:
        for packed in packed_coords:
            if _covers_fragment(packed, cand):
                return True
    if cand.user_text:
        u_clean = strip_inline_dates(cand.user_text).strip()
        if u_clean:
            if len(u_clean) < 12:
                if u_clean in packed_user_texts:
                    return True
            elif any(u_clean in existing for existing in packed_user_texts):
                return True
    return False


def _register_packed(
    item: EvidenceItem,
    packed_roots: set[str],
    packed_coords: list[EvidenceItem],
    packed_user_texts: set[str],
) -> None:
    packed_roots.add(item.span.root_id)
    if item.span.path and item.span.start_line > 0:
        packed_coords.append(item)
    if item.user_text:
        u_clean = strip_inline_dates(item.user_text).strip()
        if u_clean:
            packed_user_texts.add(u_clean)


def _physical_neighbor(view, item, anchors):
    if view.scoped_filter_active or not item.session_id or item.turn is None:
        return False
    def admitted(it):
        return it.span.root_id not in view.revoked_ids and any(
            r.record_id == it.span.root_id and not r.is_daily_index
            and (r.session_id, r.turn, r.path, r.source_version, r.user_text, r.assistant_text)
            == (it.session_id, it.turn, it.span.path, it.span.source_version, it.user_text, it.assistant_text)
            for r in view.records
        )
    return any(
        a.span.root_id in item.anchor_ids and a.session_id == item.session_id
        and a.span.path == item.span.path and a.turn is not None and abs(a.turn - item.turn) == 1
        and admitted(a) and admitted(item) for a in anchors
    )


def _compact_bodies(item, query):
    """Offer a complete relevant sentence before falling back to verbatim user alone."""
    if not item.allow_assistant_compress or not item.user_text or not item.assistant_text:
        return
    user = "用户：" + item.user_text
    terms = set(bilingual_tokens(query))
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(item.assistant_text) if s.strip() and count_tokens(s) <= 64]
    if sentences:
        best = max(sentences, key=lambda s: len(terms.intersection(bilingual_tokens(s))))
        yield user + "\n助手：" + best
    yield user


def _arbitrate_and_pack_once(
    view: AuthorizedView,
    adj: AdjudicationPlan,
    *,
    pruner: Pruner | None = None,
    observer: CompressionObserver | None = None,
    locked_text_overrides: Mapping[str, str] | None = None,
) -> PackingPlan:
    """Pack once. An optional observer sees only final, source-reversible P1 folds."""
    request = _CompressionRequest(pruner, observer) if pruner is not None or observer is not None else None
    profile = view.profile
    total_budget = int(profile.total_budget)
    include_contract = bool(profile.include_contract)

    from .stage1_guards import (
        find_note_body_packed_source,
        get_long_last1_max_tok,
        get_long_last1_seat,
        get_m02_low_p2_floor,
        get_m02_protect_head,
        has_high_conf_p2,
        is_assistant_heavy_doc_qa,
        is_long_turn_pressure,
        is_real_dialogue_item,
        long_last1_guard_enabled,
        m02_tiered_pack_enabled,
        stage1_bugfix_enabled,
        tiered_compact_body,
    )

    from .narrow_recent_daily import apply_narrow_recent_daily, narrow_recent_daily_enabled

    use_stage1_bugfix = stage1_bugfix_enabled()
    use_m02_tiered = m02_tiered_pack_enabled()
    use_long_last1 = long_last1_guard_enabled()
    use_narrow_recent = narrow_recent_daily_enabled()
    use_p2_slim = os.getenv("STENO_354_P2_SLIM", "0").strip().lower() in {"1", "true", "yes", "on"}
    doc_qa_bypass = (use_m02_tiered or use_long_last1 or use_narrow_recent or use_p2_slim) and is_assistant_heavy_doc_qa(adj.primary_items)
    if doc_qa_bypass:
        use_m02_tiered = False
        use_long_last1 = False
        use_narrow_recent = False
        use_p2_slim = False
    if use_m02_tiered and os.getenv("STENO_354_TIERED_LONG_ASST_ONLY", "0").strip().lower() in {"1", "true", "yes", "on"}:
        _sample_r = [it for it in adj.primary_items[:12] if is_real_dialogue_item(it)]
        _avg_asst = (
            sum(len((it.assistant_text or "").strip()) for it in _sample_r) / len(_sample_r)
            if _sample_r
            else 0.0
        )
        if _avg_asst < 200.0:
            use_m02_tiered = False
    m02_protect_head = get_m02_protect_head() if use_m02_tiered else 6
    p0_tokens = count_tokens(ANTI_FABRICATION_CONTRACT) if include_contract else 0

    # Determine P2 elastic floor: 0 when scoped filter active or no P2 candidates at all.
    # NOTE(fuse-guard / p2Floor): Intentionally keep the fixed on-demand p2_floor reservation.
    # Beyond protecting P2 supplements, reserving this margin up front prevents Phase 1 from
    # deferring compression and starving downstream balanced_refill density recovery; offline
    # ablations confirmed that shrinking p2_floor by estimated P2 size hurts long-turn fidelity.
    has_p2_work = len(adj.supplement_candidates) > 0
    p2_has_high_conf = has_high_conf_p2(adj.supplement_candidates) if ((use_m02_tiered or use_p2_slim) and has_p2_work) else True
    if view.scoped_filter_active or not has_p2_work:
        p2_floor = 0
    else:
        p2_floor = max(0, min(int(profile.supplement_floor), MAX_SUPPLEMENT_FLOOR, total_budget // 3))
        if (
            (use_m02_tiered or use_p2_slim)
            and not p2_has_high_conf
            and is_long_turn_pressure(
                adj.primary_items[: max(1, int(profile.max_primary))],
                p0_tokens,
                total_budget - p2_floor,
            )
        ):
            low_floor = min(get_m02_low_p2_floor(), 120) if use_p2_slim else get_m02_low_p2_floor()
            p2_floor = max(0, min(p2_floor, low_floor, total_budget // 3))

    p1_cap = total_budget - p2_floor

    p1_primary: list[EvidenceItem] = []
    p1_anchored: list[EvidenceItem] = []
    p2_verbatim: list[EvidenceItem] = []
    p2_date_clues: list[tuple[str, tuple[str, ...]]] = []
    p2_events: list[EvidenceItem] = []
    p2_broad: list[EvidenceItem] = []
    p3_neighbors: list[EvidenceItem] = []
    p3_recent: list[EvidenceItem] = []
    text_overrides: dict[str, str] = dict(locked_text_overrides) if locked_text_overrides else {}
    dropped: dict[str, str] = {}

    packed_roots: set[str] = set()
    packed_coords: list[EvidenceItem] = []
    packed_user_texts: set[str] = set()
    records_by_id = {r.record_id: r for r in view.records} if use_stage1_bugfix else {}
    packed_dialogue_roots: set[str] = set()
    packed_dialogue_turns: dict[tuple[str, int], str] = {}

    def _register_item(it: EvidenceItem) -> None:
        _register_packed(it, packed_roots, packed_coords, packed_user_texts)
        if use_stage1_bugfix and is_real_dialogue_item(it):
            packed_dialogue_roots.add(it.span.root_id)
            if it.session_id and it.turn is not None:
                packed_dialogue_turns[(it.session_id, it.turn)] = it.span.root_id

    def _note_dup_source(cand: EvidenceItem) -> str | None:
        if not use_stage1_bugfix:
            return None
        return find_note_body_packed_source(cand, records_by_id, packed_dialogue_roots, packed_dialogue_turns)

    def _is_dup_item(cand: EvidenceItem) -> bool:
        if _is_duplicate_of_packed(cand, packed_roots, packed_coords, packed_user_texts):
            return True
        return _note_dup_source(cand) is not None

    dry_runs = 0
    dedup_skipped = 0
    compressed_items = 0
    saved_by_compression = 0
    eviction_refill_recovered = 0

    # Refill can retry the very same rejected draft. Cache only plain primary drafts
    # within this request; adj retains every primary, so object identities stay valid.
    primary_costs: dict[tuple[int, ...], int] = {}
    draft_counter = _new_draft_counter() if os.getenv("STENO_353_DRAFT_BPE", "1") != "0" else None

    def measure() -> int:
        nonlocal dry_runs
        key = None
        if not any(
            (text_overrides, p1_anchored, p2_verbatim, p2_date_clues, p2_events, p2_broad, p3_neighbors, p3_recent)
        ):
            key = tuple(map(id, p1_primary))
            if key in primary_costs:
                return primary_costs[key]
        dry_runs += 1
        tokens = dry_run_tokens(
            p1_primary=p1_primary,
            p1_anchored=p1_anchored,
            p2_verbatim=p2_verbatim,
            p2_date_clues=p2_date_clues,
            p2_events=p2_events,
            p2_broad=p2_broad,
            p3_neighbors=p3_neighbors,
            p3_recent=p3_recent,
            text_overrides=text_overrides,
            include_contract=include_contract,
            _draft_counter=draft_counter,
        )

        if key is not None:
            primary_costs[key] = tokens
        return tokens

    # Universal two-stage primary split: only defer dynamic-K tail (`#max_primary+1..eff_top_k`)
    # to Phase 3B when eligible physical neighbor candidates exist to claim Phase 3A priority.
    # When no neighbors exist, all primaries stay contiguous in Phase 1 (0 overhead, 100% bit-parity).
    has_neighbor_cands = any(it.channel == ChannelKind.NEIGHBOR for it in adj.refill_candidates)
    core_k = max(1, int(profile.max_primary))
    if has_neighbor_cands and len(adj.primary_items) > core_k:
        core_primary_items = adj.primary_items[:core_k]
        expanded_primary_items = adj.primary_items[core_k:]
    else:
        core_primary_items = adj.primary_items
        expanded_primary_items = ()

    guard_short = adj.ranking_notes.get("_guard_short", False)
    head_guard = guard_short and os.getenv("STENO_353_M02_HEAD_LAST1_GUARD") == "1"
    neighbor_guard = guard_short and os.getenv("STENO_351_NEIGHBOR_GUARD") == "1"
    latest = adj.ranking_notes.get("_guard_latest")
    # No intervention on a short, affordable core. In particular, don't turn
    # the recency floor into an unconditional re-ranking of every request.
    if head_guard:
        demand = p0_tokens + sum(count_tokens(_format_item_block(it, {}) + "\n\n")
                                 for it in core_primary_items[:core_k])
        head_guard = demand > p1_cap
    if head_guard and latest and all(it.item_id != latest.item_id for it in core_primary_items[:6]):
        core_primary_items = (*core_primary_items[:6], latest,
                              *(it for it in core_primary_items[6:] if it.item_id != latest.item_id))
        expanded_primary_items = tuple(it for it in expanded_primary_items if it.item_id != latest.item_id)

    soft_long_last1_id: str | None = None
    long_last1_max_tok = get_long_last1_max_tok() if use_long_last1 else 320
    if use_long_last1 and not guard_short:
        long_last1 = adj.ranking_notes.get("_long_last1")
        long_last1_seat = get_long_last1_seat()
        if (
            long_last1 is not None
            and all(it.span.root_id != long_last1.span.root_id for it in core_primary_items[:long_last1_seat])
        ):
            core_primary_items = (
                *core_primary_items[:long_last1_seat],
                long_last1,
                *(it for it in core_primary_items[long_last1_seat:] if it.span.root_id != long_last1.span.root_id),
            )
            expanded_primary_items = tuple(
                it for it in expanded_primary_items if it.span.root_id != long_last1.span.root_id
            )
            soft_long_last1_id = long_last1.item_id

    expanded_primary_roots = {it.span.root_id for it in expanded_primary_items}
    space_reason = "budget_deferred" if adj.ranking_notes.get("saturated_skip") else "p1_exceeded_cap"
    skipped_primary_for_space: list[EvidenceItem] = []
    stage1b_compressed: set[str] = set()
    tiered_budget_shield = 0

    def _try_stage1b_fit(budget_limit: int) -> bool:
        nonlocal compressed_items, saved_by_compression
        for pass_idx in (0, 1):
            for rank_idx in range(len(p1_primary) - 1, -1, -1):
                prev = p1_primary[rank_idx]
                tag = f"{prev.item_id}:p{pass_idx}"
                if not prev.allow_assistant_compress or tag in stage1b_compressed:
                    continue
                if pass_idx == 0:
                    if rank_idx >= 8:
                        ratio, max_asst, min_trig = 0.18, 90, 70
                    elif rank_idx >= 4:
                        ratio, max_asst, min_trig = 0.30, 160, 80
                    elif rank_idx >= 2:
                        ratio, max_asst, min_trig = 0.45, 260, 100
                    else:
                        ratio, max_asst, min_trig = 0.60, 380, 120
                else:
                    ratio = 0.35 if rank_idx < 4 else (0.20 if rank_idx < 8 else 0.12)
                    max_asst = 220 if rank_idx < 4 else (110 if rank_idx < 8 else 65)
                    min_trig = 70
                folded_prev = _compress_long_assistant(
                    prev,
                    view.query,
                    target_ratio=ratio,
                    max_asst_tokens=max_asst,
                    min_asst_trigger=min_trig,
                    request=request,
                )
                stage1b_compressed.add(tag)
                if folded_prev is not None:
                    prev_cur = text_overrides.get(prev.item_id, prev.text)
                    orig_t = count_tokens(prev_cur)
                    new_t = count_tokens(folded_prev)
                    if new_t < orig_t - 8:
                        text_overrides[prev.item_id] = folded_prev
                        compressed_items += 1
                        saved_by_compression += max(0, orig_t - new_t)
                        if measure() <= budget_limit:
                            return True
        return False

    def _fit_core_gap(item: EvidenceItem, limit: int) -> bool:
        """Cover a measured shortfall with the fewest large assistant folds.

        Only change the draft after Stage 1B; never undo its decisions. Keep
        all user text, prioritize the first six, and leave P2 untouched.
        """
        nonlocal compressed_items, saved_by_compression, dry_runs
        current = next(_compact_bodies(item, view.query), None)
        if current is None:
            return False
        text_overrides[item.item_id] = current
        deficit = measure() - limit
        choices = []
        for rank, prev in enumerate(p1_primary[:-1]):
            if not prev.allow_assistant_compress or not prev.user_text:
                continue
            old = text_overrides.get(prev.item_id, prev.text)
            size = count_tokens(old)
            if size <= count_tokens(prev.user_text) + 65:
                continue
            body = next(_compact_bodies(prev, view.query), None)
            if body is not None and size - count_tokens(body) > 24:
                choices.append((rank < 6, count_tokens(body) - size, -rank, prev.item_id, body))
        proposed = {}
        for _, delta, _, key, body in sorted(choices):
            proposed[key] = body
            deficit += delta
            if deficit > 0:
                continue
            trial = {**text_overrides, **proposed}
            dry_runs += 1
            exact = dry_run_tokens(
                p1_primary=p1_primary, p1_anchored=(), p2_verbatim=(), p2_date_clues=(),
                p2_events=(), p2_broad=(), p3_neighbors=(), p3_recent=(),
                text_overrides=trial, include_contract=include_contract,
                _draft_counter=draft_counter,
            )
            if exact <= limit:
                saved_by_compression += measure() - exact + max(0, count_tokens(item.text) - count_tokens(current))
                compressed_items += len(proposed) + 1
                text_overrides.update(proposed)
                return True
        return False

    def _try_tiered_fit(item: EvidenceItem, budget_limit: int) -> bool:
        """Tiered rendering for seats >= m02_protect_head (Top-6 untouched), atomic rollback on miss."""
        nonlocal compressed_items, saved_by_compression, tiered_budget_shield, dry_runs
        if not use_m02_tiered or not profile.enable_compression_proposals:
            return False
        saved_overrides = dict(text_overrides)
        saved_comp = compressed_items
        saved_saved_tok = saved_by_compression
        dry_runs += 1
        baseline_without_cand = dry_run_tokens(
            p1_primary=p1_primary[:-1],
            p1_anchored=p1_anchored,
            p2_verbatim=p2_verbatim,
            p2_date_clues=p2_date_clues,
            p2_events=p2_events,
            p2_broad=p2_broad,
            p3_neighbors=p3_neighbors,
            p3_recent=p3_recent,
            text_overrides=saved_overrides,
            include_contract=include_contract,
            _draft_counter=draft_counter,
        )

        # Try tiered-rendering candidate itself if it sits at seat >= m02_protect_head
        if len(p1_primary) - 1 >= m02_protect_head:
            cur_txt = text_overrides.get(item.item_id, item.text)
            t_body = tiered_compact_body(item, view.query, current_text=cur_txt)
            if t_body is not None:
                orig_t = count_tokens(cur_txt)
                new_t = count_tokens(t_body)
                text_overrides[item.item_id] = t_body
                compressed_items += 1
                saved_by_compression += max(0, orig_t - new_t)
                cur_after = measure()
                if cur_after <= budget_limit:
                    if baseline_without_cand > cur_after:
                        tiered_budget_shield += baseline_without_cand - cur_after
                    return True

        # Progressively fold already-packed tail seats >= m02_protect_head (NEVER touch Top-6)
        for rank_idx in range(len(p1_primary) - 2, m02_protect_head - 1, -1):
            prev = p1_primary[rank_idx]
            cur_txt = text_overrides.get(prev.item_id, prev.text)
            t_body = tiered_compact_body(prev, view.query, current_text=cur_txt)
            if t_body is None:
                continue
            orig_t = count_tokens(cur_txt)
            new_t = count_tokens(t_body)
            text_overrides[prev.item_id] = t_body
            compressed_items += 1
            saved_by_compression += max(0, orig_t - new_t)
            cur_after = measure()
            if cur_after <= budget_limit:
                if baseline_without_cand > cur_after:
                    tiered_budget_shield += baseline_without_cand - cur_after
                return True

        # Atomic rollback: never leak folded tokens if candidate still couldn't be rescued
        text_overrides.clear()
        text_overrides.update(saved_overrides)
        compressed_items = saved_comp
        saved_by_compression = saved_saved_tok
        return False

    def _pack_primary_slice(
        items_slice: Sequence[EvidenceItem],
        budget_limit: int,
        *,
        record_skipped: bool,
        base_tokens: int,
    ) -> None:
        nonlocal dedup_skipped, compressed_items, saved_by_compression, tiered_budget_shield
        if not items_slice:
            return
        # Fast speculative prefix batching to avoid retokenizing a growing draft for every item.
        estimated = base_tokens
        spec_items: list[EvidenceItem] = []
        spec_roots = set(packed_roots)
        spec_coords = list(packed_coords)
        spec_user_texts = set(packed_user_texts)
        spec_dlg_roots = set(packed_dialogue_roots) if use_stage1_bugfix else set()
        spec_dlg_turns = dict(packed_dialogue_turns) if use_stage1_bugfix else {}
        consumed = 0
        for item in items_slice:
            if soft_long_last1_id is not None and item.item_id == soft_long_last1_id:
                break
            if _is_duplicate_of_packed(item, spec_roots, spec_coords, spec_user_texts):
                break
            if use_stage1_bugfix and find_note_body_packed_source(item, records_by_id, spec_dlg_roots, spec_dlg_turns) is not None:
                break
            estimated += count_tokens(_format_item_block(item, text_overrides) + "\n\n")
            if estimated > budget_limit:
                break
            spec_items.append(item)
            _register_packed(item, spec_roots, spec_coords, spec_user_texts)
            if use_stage1_bugfix and is_real_dialogue_item(item):
                spec_dlg_roots.add(item.span.root_id)
                if item.session_id and item.turn is not None:
                    spec_dlg_turns[(item.session_id, item.turn)] = item.span.root_id
            consumed += 1

        if spec_items:
            p1_primary.extend(spec_items)
            if measure() > budget_limit:
                # Pop only speculative items until confirmed <= budget_limit; replay from first unconfirmed item.
                p1_primary.pop()
                consumed -= 1
                while consumed > 0 and measure() > budget_limit:
                    p1_primary.pop()
                    consumed -= 1
            for confirmed in spec_items[:consumed]:
                _register_item(confirmed)

        for item in items_slice[consumed:]:
            if _is_dup_item(item):
                dedup_skipped += 1
                dropped[item.item_id] = "dedup_primary_duplicate"
                continue
            # Switch 3: Soft-cap the protected long-turn last-1 seat so it never grabs a giant budget block
            if (
                soft_long_last1_id is not None
                and item.item_id == soft_long_last1_id
                and profile.enable_compression_proposals
                and item.allow_assistant_compress
                and item.item_id not in text_overrides
            ):
                full_block_tok = count_tokens(_format_item_block(item, text_overrides) + "\n\n")
                if full_block_tok > long_last1_max_tok:
                    asst_cap = max(45, long_last1_max_tok - count_tokens(item.user_text) - 24)
                    prefold = _compress_long_assistant(
                        item,
                        view.query,
                        target_ratio=0.30,
                        max_asst_tokens=asst_cap,
                        min_asst_trigger=40,
                        request=None,
                    )
                    chosen_prefold = None
                    if prefold is not None and count_tokens(_format_item_block(item, {item.item_id: prefold}) + "\n\n") <= long_last1_max_tok:
                        chosen_prefold = prefold
                    else:
                        for cbody in _compact_bodies(item, view.query):
                            if count_tokens(_format_item_block(item, {item.item_id: cbody}) + "\n\n") <= long_last1_max_tok:
                                chosen_prefold = cbody
                                break
                        if chosen_prefold is None and prefold is not None:
                            chosen_prefold = prefold
                    if chosen_prefold is not None:
                        orig_t = count_tokens(item.text)
                        new_t = count_tokens(chosen_prefold)
                        if new_t < orig_t - 4:
                            text_overrides[item.item_id] = chosen_prefold
                            compressed_items += 1
                            saved_by_compression += max(0, orig_t - new_t)

            prev_tok_before_item = measure() if tiered_budget_shield > 0 else 0
            p1_primary.append(item)
            cur_tok_after_item = measure()
            if cur_tok_after_item <= budget_limit:
                if tiered_budget_shield > 0 and cur_tok_after_item > prev_tok_before_item:
                    tiered_budget_shield = max(0, tiered_budget_shield - (cur_tok_after_item - prev_tok_before_item))
                _register_item(item)
                continue

            # Stage 1A: Single-item 62% long-assistant folding (keeps 100% verbatim user text)
            if profile.enable_compression_proposals and item.allow_assistant_compress:
                prev_ovr = text_overrides.get(item.item_id)
                folded = _compress_long_assistant(item, view.query, target_ratio=0.62, request=request)
                if folded is not None and (prev_ovr is None or count_tokens(folded) < count_tokens(prev_ovr) - 4):
                    orig_t = count_tokens(prev_ovr if prev_ovr is not None else item.text)
                    new_t = count_tokens(folded)
                    text_overrides[item.item_id] = folded
                    if measure() <= budget_limit:
                        compressed_items += 1
                        saved_by_compression += max(0, orig_t - new_t)
                        _register_item(item)
                        continue
                    if prev_ovr is not None:
                        text_overrides[item.item_id] = prev_ovr
                    else:
                        text_overrides.pop(item.item_id, None)

            # Stage 1B (Track A1 Two-Pass Tail-First Progressive Reallocation)
            if profile.enable_compression_proposals and _try_stage1b_fit(budget_limit):
                _register_item(item)
                continue

            # Stage 1B may have exhausted both passes on earlier items while this
            # candidate is again at full size. Retry only the rejected core row.
            if (head_guard and record_skipped and profile.enable_compression_proposals
                    and len(p1_primary) <= core_k + 1):
                for body in _compact_bodies(item, view.query):
                    text_overrides[item.item_id] = body
                    if measure() <= budget_limit:
                        compressed_items += 1
                        saved_by_compression += max(0, count_tokens(item.text) - count_tokens(body))
                        _register_item(item)
                        break
                if item.span.root_id in packed_roots:
                    continue

                if _fit_core_gap(item, budget_limit):
                    _register_item(item)
                    continue

            # Switch 2: Tiered rendering for seats >= 7 to rescue L2-planned primary
            if use_m02_tiered and record_skipped and _try_tiered_fit(item, budget_limit):
                _register_item(item)
                continue

            # Still doesn't fit -> skip this oversized item and continue trying smaller primaries
            p1_primary.pop()
            text_overrides.pop(item.item_id, None)
            if record_skipped:
                skipped_primary_for_space.append(item)
            dropped[item.item_id] = space_reason

    # Phase 1: Pack Core Primary DialogueUnits (`#1..max_primary`) up to p1_cap
    _pack_primary_slice(core_primary_items, p1_cap, record_skipped=True, base_tokens=p0_tokens)

    # Cut 2 (D5-L1b): Phase 1 Giant-Turn Anti-Collapse Hard Guard (0% gold FER)
    # If any compressed item still > 2,000 tok AND collapsed p1_primary below 12 seats while
    # subsequent primaries were skipped for space, evict the giant(s) and pack the skipped primaries.
    if len(p1_primary) < 12 and skipped_primary_for_space:
        giants = [
            it for it in p1_primary
            if count_tokens(text_overrides.get(it.item_id, it.text)) > 2000
        ]
        if giants:
            giant_ids = {g.item_id for g in giants}
            p1_primary = [it for it in p1_primary if it.item_id not in giant_ids]
            for g in giants:
                text_overrides.pop(g.item_id, None)
                dropped[g.item_id] = "p1_giant_anticollapse"
            packed_roots.clear()
            packed_coords.clear()
            packed_user_texts.clear()
            if use_stage1_bugfix:
                packed_dialogue_roots.clear()
                packed_dialogue_turns.clear()
            for it in p1_primary:
                _register_item(it)
            retry_skipped = list(skipped_primary_for_space)
            skipped_primary_for_space = []
            for item in retry_skipped:
                if _is_dup_item(item):
                    dedup_skipped += 1
                    dropped[item.item_id] = "dedup_primary_duplicate"
                    continue
                p1_primary.append(item)
                if measure() <= p1_cap:
                    _register_item(item)
                    dropped.pop(item.item_id, None)
                    continue
                if profile.enable_compression_proposals and item.allow_assistant_compress:
                    folded = _compress_long_assistant(item, view.query, target_ratio=0.62, request=request)
                    if folded is not None:
                        orig_t = count_tokens(item.text)
                        new_t = count_tokens(folded)
                        text_overrides[item.item_id] = folded
                        if measure() <= p1_cap:
                            compressed_items += 1
                            saved_by_compression += max(0, orig_t - new_t)
                            _register_item(item)
                            dropped.pop(item.item_id, None)
                            continue
                        text_overrides.pop(item.item_id, None)
                if profile.enable_compression_proposals and _try_stage1b_fit(p1_cap):
                    _register_item(item)
                    dropped.pop(item.item_id, None)
                    continue
                p1_primary.pop()
                text_overrides.pop(item.item_id, None)
                skipped_primary_for_space.append(item)
                dropped[item.item_id] = space_reason

    # Surface DueRuntime date clues attached to delivered P1 dialogue turns into 【今日事项线索】
    # (preserves 100% verbatim [user @ ts] integrity while ensuring due hits are visible to the model).
    from .clockwork_gate import ClockGate, event_key

    gate = ClockGate.create(view.query, view.now, view.records)
    seen_p1_clues: set[str] = set()

    def _show_clue(item: EvidenceItem) -> bool:
        if not item.date_clue_text:
            return False
        if not gate:
            return True
        record = gate.by_id.get(item.span.root_id)
        decision = gate.decide(item.date_clue_text, record, item.metadata.get("status_tag"))
        if not decision.allow_banner or len(p2_date_clues) >= decision.max_active:
            return False
        # Consult the live list so a rolled-back cost trial does not consume a slot.
        key = event_key(item.date_clue_text)
        return all(key != event_key(text) for text, _ in p2_date_clues)

    def _surface_p1_clues(items_iter: Sequence[EvidenceItem]) -> None:
        for p1_it in items_iter:
            if not _show_clue(p1_it) or p1_it.date_clue_text in seen_p1_clues or len(p2_date_clues) >= 2:
                continue
            p2_date_clues.append((p1_it.date_clue_text, (p1_it.span.root_id,)))
            if measure() <= total_budget:
                seen_p1_clues.add(p1_it.date_clue_text)
            else:
                p2_date_clues.pop()

    _surface_p1_clues(p1_primary)

    def _pack_anchored_deps(deps: Sequence[EvidenceItem]) -> None:
        nonlocal dedup_skipped
        for dep in deps:
            dup_standard = _is_duplicate_of_packed(dep, packed_roots, packed_coords, packed_user_texts)
            note_src_root = None if dup_standard else _note_dup_source(dep)
            if dup_standard or note_src_root is not None:
                # Even if verbatim text is already covered in P1 primary, bind date clue strictly to root_id
                cite_root = dep.span.root_id if dup_standard else note_src_root
                if _show_clue(dep) and dep.date_clue_text not in seen_p1_clues and len(p2_date_clues) < 2:
                    p2_date_clues.append((dep.date_clue_text, (cite_root,)))
                    if measure() <= total_budget:
                        seen_p1_clues.add(dep.date_clue_text)
                    else:
                        p2_date_clues.pop()
                dedup_skipped += 1
                dropped[dep.item_id] = (
                    "dedup_covered_by_primary" if dup_standard else "dedup_note_body_covered_by_p1"
                )
                continue
            p1_anchored.append(dep)
            added_clue = False
            if _show_clue(dep):
                p2_date_clues.append((dep.date_clue_text, (dep.item_id,)))
                added_clue = True
            if measure() <= total_budget:
                _register_item(dep)
            else:
                if added_clue:
                    p2_date_clues.pop()
                    # Retry verbatim without date clue before giving up
                    if measure() <= total_budget:
                        _register_item(dep)
                        continue
                p1_anchored.pop()
                dropped[dep.item_id] = "anchored_exceeded_budget"

    # Pack anchored dependencies bound to core primaries; defer any whose root sits in expanded_primary
    # until Phase 3B so full User+Assistant dialogue turns take precedence over verbatim excerpts.
    core_anchored_deps = [d for d in adj.anchored_dependencies if d.span.root_id not in expanded_primary_roots]
    deferred_anchored_deps = [d for d in adj.anchored_dependencies if d.span.root_id in expanded_primary_roots]
    _pack_anchored_deps(core_anchored_deps)

    # T4B bypass reserved due items (Unified 5-Track mode): delivered directly via L0->L2->L3
    # reserved slot without distorting primary ranking scores or consuming the 240 recall pool.
    due_reserved_items = adj.ranking_notes.get("_due_reserved_items")
    if due_reserved_items:
        _pack_anchored_deps(due_reserved_items)

    tokens_after_p1 = measure()
    p1_tokens_total = tokens_after_p1

    # --- Phase 2: Pack P2 Elastic Supplement Zone ---
    # When dynamic-K expanded primaries compete for post-core space, Phase 2 first claims its
    # guaranteed `p2_floor` (default 600), leaving surplus room for Phase 3A (priority physical
    # neighbors) and Phase 3B (expanded dynamic-K primaries), then expands organically into any
    # remaining slack in Phase 3C. When `expanded_primary_items` is empty, Phase 2 runs up to
    # `total_budget` in one pass (100% backward compatible).
    defer_low_pri_p2_for_skipped = bool(
        (use_m02_tiered or use_p2_slim) and skipped_primary_for_space and not p2_has_high_conf
    )
    p2_phase_cap = (
        min(total_budget, tokens_after_p1 + p2_floor)
        if (expanded_primary_items or defer_low_pri_p2_for_skipped)
        else total_budget
    )

    broad_cands = [it for it in adj.supplement_candidates if it.channel == ChannelKind.BROAD]
    verb_cands = [it for it in adj.supplement_candidates if it.channel == ChannelKind.VERBATIM]
    temp_event_cands = [it for it in adj.supplement_candidates if it.channel == ChannelKind.EVENT and it.metadata.get("temporal_mode")]
    ord_event_cands = [it for it in adj.supplement_candidates if it.channel == ChannelKind.EVENT and not it.metadata.get("temporal_mode")]

    pending_date_window_note = ""
    broad_seg_counts: dict[str, int] = defaultdict(int)
    broad_packed_roots: set[str] = set()

    deferred_temp_events: list[EvidenceItem] = []
    deferred_broad: list[EvidenceItem] = []
    deferred_verb: list[EvidenceItem] = []
    deferred_ord_events: list[EvidenceItem] = []

    def _pack_p2_zone(
        t_ev: Sequence[EvidenceItem],
        b_cands: Sequence[EvidenceItem],
        v_cands: Sequence[EvidenceItem],
        o_ev: Sequence[EvidenceItem],
        limit: int,
        *,
        defer_expanded_roots: bool,
        defer_on_cap: bool,
    ) -> None:
        nonlocal dedup_skipped, pending_date_window_note
        for eit in t_ev:
            if defer_expanded_roots and eit.span.root_id in expanded_primary_roots:
                deferred_temp_events.append(eit)
                continue
            if eit.span.root_id in packed_roots or _note_dup_source(eit) is not None:
                txt = eit.text or ""
                if not pending_date_window_note and "\n" in txt and not txt.startswith("["):
                    pending_date_window_note = txt[: txt.index("\n") + 1]
                dedup_skipped += 1
                dropped[eit.item_id] = "dedup_covered_by_p1"
                continue
            eit_use = eit
            if pending_date_window_note and not (eit.text or "").startswith(pending_date_window_note):
                eit_use = replace(eit, text=pending_date_window_note + (eit.text or ""))
            p2_events.append(eit_use)
            if measure() > limit:
                p2_events.pop()
                if defer_on_cap:
                    deferred_temp_events.append(eit)
                else:
                    dropped[eit.item_id] = "p2_event_exceeded_budget"
            else:
                pending_date_window_note = ""
                if use_stage1_bugfix:
                    packed_roots.add(eit_use.span.root_id)

        for bit in b_cands:
            if defer_expanded_roots and bit.span.root_id in expanded_primary_roots:
                deferred_broad.append(bit)
                continue
            if bit.span.root_id in packed_roots or bit.span.root_id in broad_packed_roots or _note_dup_source(bit) is not None:
                dedup_skipped += 1
                dropped[bit.item_id] = "dedup_broad_covered_by_p1"
                continue
            seg = str(bit.metadata.get("segment") or "")
            if seg and broad_seg_counts[seg] >= 3:
                dropped[bit.item_id] = "p2_broad_bucket_cap"
                continue
            p2_broad.append(bit)
            if measure() <= limit:
                if seg:
                    broad_seg_counts[seg] += 1
                broad_packed_roots.add(bit.span.root_id)
                if use_stage1_bugfix:
                    packed_roots.add(bit.span.root_id)
            else:
                p2_broad.pop()
                if defer_on_cap:
                    deferred_broad.append(bit)
                else:
                    dropped[bit.item_id] = "p2_broad_exceeded_budget"

        for vit in v_cands:
            if defer_expanded_roots and vit.span.root_id in expanded_primary_roots:
                deferred_verb.append(vit)
                continue
            if _is_dup_item(vit):
                dedup_skipped += 1
                dropped[vit.item_id] = "dedup_covered"
                continue
            p2_verbatim.append(vit)
            added_clue = False
            if _show_clue(vit):
                p2_date_clues.append((vit.date_clue_text, (vit.item_id,)))
                added_clue = True
            if measure() <= limit:
                _register_item(vit)
            else:
                # Atomic date-clue fallback: never emit orphan date clue; try salvaging verbatim alone
                if added_clue:
                    p2_date_clues.pop()
                    if measure() <= limit:
                        _register_item(vit)
                        continue
                p2_verbatim.pop()
                if defer_on_cap:
                    deferred_verb.append(vit)
                else:
                    dropped[vit.item_id] = "p2_verbatim_exceeded_budget"

        for eit in o_ev:
            if defer_expanded_roots and eit.span.root_id in expanded_primary_roots:
                deferred_ord_events.append(eit)
                continue
            if eit.span.root_id in packed_roots or _note_dup_source(eit) is not None:
                dedup_skipped += 1
                dropped[eit.item_id] = "dedup_covered"
                continue
            p2_events.append(eit)
            if measure() <= limit:
                packed_roots.add(eit.span.root_id)
            else:
                p2_events.pop()
                if defer_on_cap:
                    deferred_ord_events.append(eit)
                else:
                    dropped[eit.item_id] = "p2_event_exceeded_budget"

    _pack_p2_zone(
        temp_event_cands,
        broad_cands,
        verb_cands,
        ord_event_cands,
        p2_phase_cap,
        defer_expanded_roots=bool(expanded_primary_items),
        defer_on_cap=p2_phase_cap < total_budget,
    )

    tokens_after_p2 = measure()
    p2_tokens_used = max(0, tokens_after_p2 - tokens_after_p1)

    # --- Phase 3: Universal Priority Surplus Packing ---
    # Order when dynamic-K expanded primaries exist:
    #   3A: Core continuous physical neighbors (`p3_neighbors`, anchored to core P1, bounded by fair share)
    #   3B: Elastic dynamic-K expanded primaries (`#max_primary+1 .. eff_top_k`) + skipped core recovery + G8 unfold
    #   3C: Remaining `p3_neighbors` -> deferred overflow P2 -> `p3_recent`
    reclaimed_items = 0
    recents = [it for it in adj.refill_candidates if it.channel == ChannelKind.RECENT]

    def _prioritize_neighbors(
        cands: Sequence[EvidenceItem],
        anchor_rank: dict[str, int],
        anchor_turn: dict[str, int],
    ) -> list[EvidenceItem]:
        def _key(pair: tuple[int, EvidenceItem]) -> tuple[int, int, int, float, int]:
            orig_idx, nit = pair
            if not nit.anchor_ids:
                return (0, 0, 0, -float(nit.score), orig_idx)
            best_sr = len(anchor_rank)
            best_dist = 999
            for aid in nit.anchor_ids:
                if aid in anchor_rank:
                    sr = anchor_rank[aid]
                    st = anchor_turn.get(aid)
                    dist = abs(nit.turn - st) if (nit.turn is not None and st is not None) else 1
                    if (sr, dist) < (best_sr, best_dist):
                        best_sr = sr
                        best_dist = dist
            dist_tier = 0 if best_dist <= 1 else 1
            return (dist_tier, best_sr, best_dist, -float(nit.score), orig_idx)

        return [nit for _, nit in sorted(enumerate(cands), key=_key)]

    remaining_neighbors: list[EvidenceItem] = []
    tried_neighbor_ids: set[str] = set()

    if expanded_primary_items:
        # Phase 3A: Admit priority physical neighbors anchored to core P1 BEFORE dynamic-K tail `#19..#48`.
        # Zero-cost no-op when no neighbor candidates exist (flat single-span corpora).
        core_rank_by_root = {it.span.root_id: idx for idx, it in enumerate(p1_primary)}
        core_turn_by_root = {it.span.root_id: it.turn for it in p1_primary if it.turn is not None}
        core_neighbors = [
            it for it in adj.refill_candidates
            if it.channel == ChannelKind.NEIGHBOR and (not it.anchor_ids or core_rank_by_root.keys() & it.anchor_ids)
        ]
        if core_neighbors:
            ordered_nbrs = _prioritize_neighbors(core_neighbors, core_rank_by_root, core_turn_by_root)
            cur_before_3a = measure()
            rem_before_3a = max(0, total_budget - cur_before_3a)
            p3a_budget_cap = cur_before_3a + int(rem_before_3a * PRIORITY_P3_NEIGHBOR_BUDGET_SHARE)
            admitted_3a = 0
            for nit in ordered_nbrs:
                tried_neighbor_ids.add(nit.item_id)
                if _is_dup_item(nit):
                    dedup_skipped += 1
                    dropped[nit.item_id] = "dedup_covered"
                    continue
                if admitted_3a >= MAX_PRIORITY_P3_NEIGHBORS:
                    remaining_neighbors.append(nit)
                    continue
                p3_neighbors.append(nit)
                cand_tok = measure()
                within_share = (admitted_3a < MIN_PRIORITY_P3_NEIGHBORS) or (cand_tok <= p3a_budget_cap)
                if cand_tok <= total_budget and within_share:
                    _register_item(nit)
                    reclaimed_items += 1
                    admitted_3a += 1
                else:
                    p3_neighbors.pop()
                    remaining_neighbors.append(nit)

            # Retry a single near miss after ordinary Phase 3A, before any elastic tail.
            if neighbor_guard and profile.enable_compression_proposals:
                before = measure()
                for nit in remaining_neighbors:
                    if (_is_duplicate_of_packed(nit, packed_roots, packed_coords, packed_user_texts)
                            or not _physical_neighbor(view, nit, p1_primary[:6])):
                        continue
                    p3_neighbors.append(nit)
                    for body in _compact_bodies(nit, view.query):
                        text_overrides[nit.item_id] = body
                        cost = measure() - before
                        if 0 < cost <= min(160, total_budget - before):
                            p3_neighbors[-1] = replace(nit, metadata={**nit.metadata, "_neighbor_cost": cost})
                            _register_packed(nit, packed_roots, packed_coords, packed_user_texts)
                            reclaimed_items += 1
                            remaining_neighbors.remove(nit)
                            break
                    else:
                        text_overrides.pop(nit.item_id, None)
                        p3_neighbors.pop()
                        continue
                    break

        # Phase 3B: Pack elastic dynamic-K tail (`expanded_primary_items`) into `p1_primary` up to `total_budget`
        tok_before_3b = measure()
        prev_p1_len = len(p1_primary)
        _pack_primary_slice(expanded_primary_items, total_budget, record_skipped=False, base_tokens=tok_before_3b)
        if len(p1_primary) > prev_p1_len:
            _surface_p1_clues(p1_primary[prev_p1_len:])
        if deferred_anchored_deps:
            _pack_anchored_deps(deferred_anchored_deps)
        p1_tokens_total += max(0, measure() - tok_before_3b)

    # Post-eviction small-item recovery for core primary items that only missed p1_cap but fit now in total_budget
    if profile.allow_eviction_refill and skipped_primary_for_space:
        tok_before_rec = measure()
        for item in skipped_primary_for_space:
            if _is_dup_item(item):
                continue
            prev_tok_rec = measure() if tiered_budget_shield > 0 else 0
            p1_primary.append(item)
            cur_rec = measure()
            if cur_rec <= total_budget:
                if tiered_budget_shield > 0 and cur_rec > prev_tok_rec:
                    tiered_budget_shield = max(0, tiered_budget_shield - (cur_rec - prev_tok_rec))
                _register_item(item)
                dropped.pop(item.item_id, None)
                eviction_refill_recovered += 1
                continue
            if profile.enable_compression_proposals and item.allow_assistant_compress:
                folded = _compress_long_assistant(
                    item, view.query, target_ratio=0.25, max_asst_tokens=100, min_asst_trigger=60, request=request
                )
                if folded is not None:
                    orig_t = count_tokens(item.text)
                    new_t = count_tokens(folded)
                    text_overrides[item.item_id] = folded
                    if measure() <= total_budget:
                        compressed_items += 1
                        saved_by_compression += max(0, orig_t - new_t)
                        _register_item(item)
                        dropped.pop(item.item_id, None)
                        eviction_refill_recovered += 1
                        continue
                    text_overrides.pop(item.item_id, None)
            if use_m02_tiered and _try_tiered_fit(item, total_budget):
                _register_item(item)
                dropped.pop(item.item_id, None)
                eviction_refill_recovered += 1
                continue
            p1_primary.pop()
        p1_tokens_total += max(0, measure() - tok_before_rec)

    surplus_budget_cap = total_budget - tiered_budget_shield if (use_m02_tiered and tiered_budget_shield > 0) else total_budget

    if not expanded_primary_items:
        # Original Phase 3b pre-unfold path when no dynamic-K expanded tail exists
        primary_roots = {item.span.root_id for item in p1_primary}
        neighbors = [
            it for it in adj.refill_candidates
            if it.channel == ChannelKind.NEIGHBOR and (not it.anchor_ids or primary_roots.intersection(it.anchor_ids))
        ]
        admitted_pre_neighbors = 0
        for nit in neighbors:
            if admitted_pre_neighbors < 2:
                if _is_dup_item(nit):
                    dedup_skipped += 1
                    dropped[nit.item_id] = "dedup_covered"
                    continue
                p3_neighbors.append(nit)
                if measure() <= surplus_budget_cap:
                    _register_item(nit)
                    reclaimed_items += 1
                    admitted_pre_neighbors += 1
                    continue
                p3_neighbors.pop()
            remaining_neighbors.append(nit)
    else:
        # Also allow any neighbor anchored to a newly packed expanded primary in Phase 3C surplus
        all_primary_roots = {item.span.root_id for item in p1_primary}
        for nit in adj.refill_candidates:
            if (
                nit.channel == ChannelKind.NEIGHBOR
                and nit.item_id not in tried_neighbor_ids
                and (not nit.anchor_ids or all_primary_roots.intersection(nit.anchor_ids))
            ):
                remaining_neighbors.append(nit)

    # Cut 3 (L2 Phase 3b G8 Unfold Risk Control): only allow unfolding rank <= 1 compressed items
    # whose excluded delta carries positive NewInfo_proxy against packed P1.
    if text_overrides:
        cur_tok = measure()
        if cur_tok < total_budget - 30:
            for rank_idx, item in enumerate(p1_primary):
                if rank_idx > 1:
                    break
                if item.item_id not in text_overrides:
                    continue
                if _compute_unfold_new_info_proxy(
                    item, text_overrides[item.item_id], p1_primary, text_overrides, view.query
                ) <= 0:
                    continue
                saved_override = text_overrides.pop(item.item_id)
                new_tok = measure()
                if new_tok <= total_budget:
                    inc = max(0, new_tok - cur_tok)
                    p1_tokens_total += inc
                    if tiered_budget_shield > 0 and inc > 0:
                        tiered_budget_shield = max(0, tiered_budget_shield - inc)
                    cur_tok = new_tok
                    if cur_tok >= total_budget - 30:
                        break
                else:
                    text_overrides[item.item_id] = saved_override

    # Dead rule for Switch 2: tokens freed by tiered rendering are strictly shielded for
    # L2-planned primaries only — never spent on non-L2 background candidates in Phase 3C / Arm B.
    surplus_budget_cap = total_budget - tiered_budget_shield if (use_m02_tiered and tiered_budget_shield > 0) else total_budget

    # Arm B (STENO_353_NARROW_RECENT_DAILY=1): Ultra-narrow pure-intraday recent dialogue seat
    if use_narrow_recent:
        def _rebuild_packed_state() -> None:
            packed_roots.clear()
            packed_coords.clear()
            packed_user_texts.clear()
            if use_stage1_bugfix:
                packed_dialogue_roots.clear()
                packed_dialogue_turns.clear()
            for _it in (*p1_primary, *p1_anchored, *p2_verbatim, *p3_neighbors, *p3_recent):
                _register_item(_it)
            for _it in p2_events:
                packed_roots.add(_it.span.root_id)
            if use_stage1_bugfix:
                for _it in p2_broad:
                    packed_roots.add(_it.span.root_id)

        rec_added, _, _ = apply_narrow_recent_daily(
            view=view,
            adj=adj,
            p1_primary=p1_primary,
            p1_anchored=p1_anchored,
            p2_date_clues=p2_date_clues,
            p3_neighbors=p3_neighbors,
            p3_recent=p3_recent,
            text_overrides=text_overrides,
            dropped=dropped,
            packed_roots=packed_roots,
            is_dup=_is_dup_item,
            register=_register_item,
            rebuild_packed=_rebuild_packed_state,
            measure=measure,
            total_budget=surplus_budget_cap,
            core_k=core_k,
        )
        reclaimed_items += rec_added

    # Phase 3C: Surplus refill — remaining neighbors, deferred overflow P2, then `p3_recent`
    for nit in remaining_neighbors:
        if _is_dup_item(nit):
            dedup_skipped += 1
            dropped[nit.item_id] = "dedup_covered"
            continue
        p3_neighbors.append(nit)
        if measure() <= surplus_budget_cap:
            _register_item(nit)
            reclaimed_items += 1
        else:
            p3_neighbors.pop()
            dropped[nit.item_id] = "p3_neighbor_exceeded_budget"

    if deferred_temp_events or deferred_broad or deferred_verb or deferred_ord_events:
        tok_before_p2b = measure()
        _pack_p2_zone(
            deferred_temp_events,
            deferred_broad,
            deferred_verb,
            deferred_ord_events,
            surplus_budget_cap,
            defer_expanded_roots=False,
            defer_on_cap=False,
        )
        p2_tokens_used += max(0, measure() - tok_before_p2b)

    for rit in recents:
        if _is_dup_item(rit):
            dedup_skipped += 1
            dropped[rit.item_id] = "dedup_covered"
            continue
        p3_recent.append(rit)
        if measure() <= surplus_budget_cap:
            _register_item(rit)
            reclaimed_items += 1
        else:
            p3_recent.pop()
            dropped[rit.item_id] = "p3_recent_exceeded_budget"

    final_tokens = measure()
    p2_floor_returned = max(0, p2_floor - p2_tokens_used)
    p3_refill_tokens = max(0, final_tokens - p1_tokens_total - p2_tokens_used)

    ledger = BudgetLedger(
        total_budget=total_budget,
        p0_tokens=p0_tokens,
        p1_tokens=p1_tokens_total,
        p2_floor_requested=p2_floor,
        p2_tokens_used=p2_tokens_used,
        p2_floor_returned=p2_floor_returned,
        p3_refill_tokens=p3_refill_tokens,
        final_tokens=final_tokens,
        dry_run_calls=dry_runs,
        reclaimed_items=reclaimed_items,
        eviction_refill_recovered=eviction_refill_recovered,
        compressed_items=compressed_items,
        saved_by_compression=saved_by_compression,
        dedup_skipped=dedup_skipped,
    )

    if request is not None:
        request.publish(p1_primary, text_overrides)
    return PackingPlan(
        p1_primary=tuple(p1_primary),
        p1_anchored=tuple(p1_anchored),
        p2_verbatim=tuple(p2_verbatim),
        p2_date_clues=tuple(p2_date_clues),
        p2_events=tuple(p2_events),
        p2_broad=tuple(p2_broad),
        p3_neighbors=tuple(p3_neighbors),
        p3_recent=tuple(p3_recent),
        text_overrides=text_overrides,
        dropped_reasons=dropped,
        ledger=ledger,
    )


@observed(Stage.L3)
def arbitrate_and_pack(
    view: AuthorizedView,
    adj: AdjudicationPlan,
    *,
    pruner: Pruner | None = None,
    observer: CompressionObserver | None = None,
    locked_text_overrides: Mapping[str, str] | None = None,
) -> PackingPlan:
    """Pack once, with opt-in S3_preframe polar conflict-frame budget reservation under downstream_v2."""
    if not is_downstream_v2_enabled() or not _POLAR_VERIFY_Q_RE.search(view.query or ""):
        return _arbitrate_and_pack_once(
            view, adj, pruner=pruner, observer=observer, locked_text_overrides=locked_text_overrides
        )

    pending_obs: list[tuple[EvidenceItem, CompressionObservation]] = []
    rec_obs = (lambda it, obs: pending_obs.append((it, obs))) if observer is not None else None
    plan = _arbitrate_and_pack_once(
        view, adj, pruner=pruner, observer=rec_obs, locked_text_overrides=locked_text_overrides
    )

    cpairs = _detect_self_contradictions(plan.p1_primary, view.query) if plan.p1_primary else []
    if cpairs:
        with_text, _ = render_draft(
            p1_primary=plan.p1_primary,
            p1_anchored=plan.p1_anchored,
            p2_verbatim=plan.p2_verbatim,
            p2_date_clues=plan.p2_date_clues,
            p2_events=plan.p2_events,
            p2_broad=plan.p2_broad,
            p3_neighbors=plan.p3_neighbors,
            p3_recent=plan.p3_recent,
            text_overrides=plan.text_overrides,
            include_contract=view.profile.include_contract,
            contradiction_pairs=cpairs,
        )
        with_tok = count_tokens(with_text)
        orig_budget = int(view.profile.total_budget)
        if with_tok > orig_budget:
            frame_overhead = max(0, with_tok - plan.ledger.final_tokens)
            reserved_budget = orig_budget - frame_overhead - 2
            if reserved_budget >= 1500:
                retry_obs: list[tuple[EvidenceItem, CompressionObservation]] = []
                retry_rec = (lambda it, obs: retry_obs.append((it, obs))) if observer is not None else None
                reserved_view = replace(view, profile=replace(view.profile, total_budget=reserved_budget))
                retry_plan = _arbitrate_and_pack_once(
                    reserved_view, adj, pruner=pruner, observer=retry_rec, locked_text_overrides=locked_text_overrides
                )
                retry_cpairs = (
                    _detect_self_contradictions(retry_plan.p1_primary, view.query)
                    if retry_plan.p1_primary
                    else []
                )
                if retry_cpairs:
                    chk_text, _ = render_draft(
                        p1_primary=retry_plan.p1_primary,
                        p1_anchored=retry_plan.p1_anchored,
                        p2_verbatim=retry_plan.p2_verbatim,
                        p2_date_clues=retry_plan.p2_date_clues,
                        p2_events=retry_plan.p2_events,
                        p2_broad=retry_plan.p2_broad,
                        p3_neighbors=retry_plan.p3_neighbors,
                        p3_recent=retry_plan.p3_recent,
                        text_overrides=retry_plan.text_overrides,
                        include_contract=view.profile.include_contract,
                        contradiction_pairs=retry_cpairs,
                    )
                    if count_tokens(chk_text) <= orig_budget:
                        fixed_ledger = replace(retry_plan.ledger, total_budget=orig_budget)
                        plan = replace(retry_plan, ledger=fixed_ledger)
                        pending_obs = retry_obs

    if observer is not None:
        for it, obs in pending_obs:
            observer(it, obs)
    return plan
