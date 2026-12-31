"""Steno 3.5.3 Arm B: Ultra-Narrow Pure-Intraday Recent Dialogue Seat (`STENO_353_NARROW_RECENT_DAILY=1`).

Precision-tightened evolution of P0v2 designed to capture daily gains (`daily +8`) while
hard-blocking long-distance regression (`long -8`):
- Strictly 24-hour window ONLY (`0 <= now - ts <= 24h`, non-filler, authorized, <= cutoff_turn).
- Hard Long-Distance Interception: 0 triggers (exact baseline fallback) unless ONE of two
  strict intraday conditions holds:
    1. Explicit near-time / continuation / strong back-reference cue in query (e.g.
       "今天/刚才/刚刚/昨天/昨晚/这事/上面说的/刚才那个", excluding future-only cues)
       AND non-filler turns exist within 24h (with positive relevance guard on bare "今天");
    2. Strictly within 24h, recent session passes hard long-distance guard (not overridden
       by clearly stronger >24h Top-3 primary hits) AND meets strict dual gate:
       - uncovered 24h turn has high-distinctiveness entity/number/rare-term overlap +
         competitive relative cosine (near corpus peak), OR
       - Top-6 primary ALREADY anchors in the latest 24h session and an uncovered factual
         tail turn in that same 24h session spikes above corpus median.
- Adaptive single-pair cap (default 520 tok, M02-compatible, fact-fragment fallback),
  displacing ONLY lowest-ranked unprotected tail items strictly outside Top-6, strictly
  <= 4,500 tokens, zero global mutable state, exact `mark()/rewind()` round-trip parity.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta
import os
import re
from typing import Callable, Mapping, Sequence

from ..rb_v10_distill_bala.bala_packer import render_kept_spans
from ..rb_v10_distill_bala.sentence_split import split_sentences
from .balanced_refill import _utc
from .contracts import (
    AdjudicationPlan,
    AuthorizedRecord,
    AuthorizedView,
    ChannelKind,
    EvidenceItem,
)
from .five4_engine import chronology_key, is_distress_or_venting
from .l1_channels import _format_dialogue_text, _make_span, bilingual_tokens
from .l4_renderer import _format_item_block, count_tokens
from .recent_policy import _FILLER, _key as _norm_pair_key, _speaker

ENV_NARROW_RECENT_DAILY = "STENO_353_NARROW_RECENT_DAILY"
ENV_NARROW_RECENT_BUDGET = "STENO_353_NARROW_RECENT_BUDGET"
ENV_NARROW_RECENT_PAIR_CAP = "STENO_353_NARROW_RECENT_PAIR_CAP"

DEFAULT_NARROW_BUDGET = 760
DEFAULT_NARROW_PAIR_CAP = 520
DEFAULT_MAX_FALLBACK_SWAPS = 2


def narrow_recent_daily_enabled() -> bool:
    return os.getenv(ENV_NARROW_RECENT_DAILY, "0").strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_env(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return max(lo, min(hi, val))


# Strong near-time / continuation / back-reference cues (NO future-only "明天/本周/下周"!)
_STRONG_ANAPHORA_OR_NEAR_RE = re.compile(
    r"(?:刚才|刚刚|前面说|上面说|之前说|刚说|刚提|刚聊|刚才那个|刚那个|这事|这件事|那件事|"
    r"那个方案|那家店|那位|那条|那后来|后来呢|怎么样了|进展如何|结果呢|"
    r"继续(?:刚才|之前|聊|说)|接着(?:聊|说)|你(?:刚才|刚刚|前面|之前)(?:说|提|给|推荐)|"
    r"昨天|昨晚|昨日|昨儿|"
    r"\b(?:just\s+now|earlier\s+(?:we|you|i)|that\s+one|continue\s+from|follow\s+up\s+on|"
    r"regarding\s+that|about\s+that|we\s+(?:just\s+)?discussed|you\s+(?:just\s+)?mentioned|"
    r"yesterday|last\s+night)\b)",
    re.IGNORECASE,
)

_TODAY_ONLY_RE = re.compile(
    r"(?:今天|今日|今晚|今早|这两天|\b(?:today|tonight|this\s+(?:morning|afternoon|evening))\b)",
    re.IGNORECASE,
)

_RECALL_OR_TASK_RE = re.compile(
    r"(?:[?？]|什么|哪个|哪家|哪天|哪里|哪儿|几点|几号|多少|怎么|有没有|是否|是不是|记得|忘了|提醒|"
    r"安排|计划|预约|会议|订单|快递|航班|车次|酒店|医生|复诊|截止|到期|确认|改到|改成|改为|取消|预算|价格|地址|电话|"
    r"\b(?:what|which|when|where|who|how|did|have|remember|remind|schedule|plan|appointment|"
    r"meeting|order|flight|hotel|deadline|confirm|cancel|budget|price|address)\b)",
    re.IGNORECASE,
)

_FACT_SIGNAL_RE = re.compile(
    r"(?:\d+(?:[.:/-]\d+)*(?:年|月|日|号|点|分|元|块|万|千|亿|个|件|次|小时|分钟|天|周|个月|公里|米|斤|公斤|%|mg|ml|gb|tb|usd|eur|km|hrs?|mins?)?|"
    r"星期[一二三四五六日天]|周[一二三四五六日天]|《[^》\n]{1,48}》|[`“「][^`”」\n]{1,48}[`”」]|"
    r"已(?:完成|取消|提交|确认|关闭|开通|更新|预订|预定|通过|发送|安排|定好|约好|购买|付款|签收)|"
    r"改为|改成|延期至|推迟到|更正|纠正|说错|前提是|必须先|依赖|方案|步骤|规格|型号|地址|电话|邮箱|预算|费用|价格|清单|配置|参数|航班|车次|酒店|剂量|处方|决定|确定|承诺|保证|"
    r"\b(?:confirmed|completed|cancelled|canceled|rescheduled|postponed|approved|rejected|"
    r"booked|shipped|submitted|changed\s+to|switched\s+to|decided|agreed|address|price|budget|"
    r"model|spec|dosage|flight|hotel|depends?\s+on|prerequisite|correction|instead\s+of)\b)",
    re.IGNORECASE,
)

_HYPO_OFFER_RE = re.compile(
    r"(?:下次(?:可以|我(?:可以|能)?)|如果(?:你)?(?:需要|想|愿意|有需要|想要)|需要的话|有需要(?:的话|可以|随时)|"
    r"要不要(?:我)?(?:帮你|为你)?|我(?:也)?可以(?:帮你|为你|替你|给您|给你)|可以(?:帮你|为你|替你)(?:订|预订|预定|查|查询|安排|预约|准备|整理|写|发|联系|推荐|筛选)|"
    r"随时(?:告诉我|找我|联系我|叫我)|建议(?:你|您)(?:可以|考虑|试试)?|不妨(?:试试|考虑)|或许可以|也许可以|到时候(?:我)?可以|"
    r"\b(?:next\s+time\s+i\s+(?:can|could)|if\s+you(?:'d)?\s+(?:need|want|like)|"
    r"let\s+me\s+know\s+if\s+you|would\s+you\s+like\s+me\s+to|shall\s+i|want\s+me\s+to|"
    r"i\s+(?:could|can|would(?:\s+be\s+happy\s+to)?)\s+(?:help|book|check|schedule|order|arrange|draft|send|look\s+up|find|set\s+up)|"
    r"feel\s+free\s+to|happy\s+to\s+help)\b)",
    re.IGNORECASE,
)

_THIRD_PARTY_RE = re.compile(
    r"(?:(?:替|帮|给)(?:我)?(?:朋友|同事|同学|室友|邻居|哥哥?|姐姐?|弟弟?|妹妹?|亲戚|老板|客户|闺蜜|哥们)|"
    r"我(?:的)?(?:朋友|同事|同学|室友|邻居|表哥|表姐|表弟|表妹|堂哥|堂姐|亲戚|闺蜜|哥们)(?:他|她|要|想|打算|准备|说|在|的)|"
    r"\b(?:for\s+my\s+(?:friend|colleague|coworker|roommate|brother|sister|cousin|boss|client)|"
    r"my\s+(?:friend|colleague|coworker|roommate|brother|sister|cousin)(?:'s|\s+(?:is|was|wants|needs|plans|has|had)))\b)",
    re.IGNORECASE,
)
_SELF_QUERY_RE = re.compile(
    r"(?:^|[\s，。！？,?!])(?:我|我的|咱们|我们|\b(?:i|my|mine|me|we|our)\b)",
    re.IGNORECASE,
)

_NUM_NONTRIVIAL_RE = re.compile(
    r"(?:\d{4}[-/年]\d{1,2}(?:[-/月]\d{1,2}[日号]?)?|\d{1,2}月\d{1,2}[日号]|\d{1,2}:\d{2}|"
    r"\$\s*\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s*(?:%|元|块|万|千|亿|小时|分钟|天|周|个月|年|公里|米|斤|公斤|mg|ml|gb|tb|usd|eur|km|hrs?|mins?)|"
    r"\b\d{2,}(?:,\d{3})*(?:\.\d+)?\b|\b\d+\.\d+\b)",
    re.IGNORECASE,
)
_QUOTED_OR_CODE_RE = re.compile(
    r"(?:《([^》\n]{2,32})》|[“「]([^”」\n]{2,32})[”」]|`([^`\n]{2,32})`|"
    r"\b[A-Za-z]{1,6}[-_]?\d+[A-Za-z0-9_-]*\b|\b[A-Z]{2,}[A-Z0-9]*\b)"
)
_ENUM_PREFIX_RE = re.compile(r"(?m)^\s*\d{1,3}[.)、]\s+")

_CJK_STOP = frozenset({
    "什么", "怎么", "时候", "可以", "这个", "那个", "还是", "需要", "一下", "现在", "今天", "明天", "昨天",
    "之前", "最近", "一直", "感觉", "觉得", "想要", "打算", "就是", "已经", "自己", "还有", "没有", "不是",
    "这样", "那样", "真的", "一个", "一点", "一些", "这次", "那次", "上次", "如果", "然后", "但是", "所以",
    "因为", "可能", "比较", "其实", "帮忙", "问问", "到底", "怎么样", "一起", "知道", "记得", "当时", "以前",
    "刚才", "事情", "能不能", "适合", "这边", "准备", "要不要", "不能", "应该", "继续", "再说", "你好", "谢谢",
    "好的", "收到", "明白", "我们", "你们", "他们", "她们", "它们", "请问", "麻烦", "帮我", "告诉我",
})
_EN_STOP = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "your", "have", "are", "was", "were",
    "will", "would", "could", "should", "can", "may", "might", "must", "shall", "not", "but",
    "you", "they", "them", "their", "our", "his", "her", "its", "she", "him", "who", "whom",
    "what", "which", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "only", "own", "same", "than", "too", "very", "just", "also",
    "about", "after", "again", "before", "between", "into", "through", "during", "under", "over",
    "then", "once", "here", "there", "these", "those", "been", "being", "has", "had", "having",
    "does", "did", "doing", "make", "made", "get", "got", "use", "used", "using", "like", "well",
    "even", "back", "still", "way", "take", "want", "need", "help", "let", "know", "sure", "yes",
    "please", "thank", "thanks", "hello", "great", "good", "best", "feel", "free", "hope", "hi",
})


def _salient_tokens(text: str) -> set[str]:
    if not text:
        return set()
    out: set[str] = set()
    for tok in bilingual_tokens(text):
        if tok in _EN_STOP or tok in _CJK_STOP:
            continue
        if any("\u4e00" <= ch <= "\u9fff" for ch in tok):
            if len(tok) >= 2:
                out.add(tok)
        elif len(tok) >= 3 or any(ch.isdigit() for ch in tok):
            out.add(tok)
    return out


def _salient_numbers(text: str) -> set[str]:
    if not text:
        return set()
    cleaned = _ENUM_PREFIX_RE.sub("", text)
    return {re.sub(r"\s+", "", m.group(0)).casefold() for m in _NUM_NONTRIVIAL_RE.finditer(cleaned)}


def _quoted_or_codes(text: str) -> set[str]:
    if not text:
        return set()
    out: set[str] = set()
    for m in _QUOTED_OR_CODE_RE.finditer(text):
        val = next((g for g in m.groups() if g), m.group(0)).strip().casefold()
        if val and val not in _EN_STOP and val not in _CJK_STOP and len(val) >= 2:
            out.add(val)
    return out


def _is_non_filler(rec: AuthorizedRecord) -> bool:
    key = _norm_pair_key(rec)
    return any(
        s and not _FILLER.fullmatch(s) and (len(s) >= 4 or any(c.isdigit() for c in s))
        for s in key
    )


def _is_chitchat_query(query: str) -> bool:
    q = (query or "").strip()
    if not q:
        return True
    cleaned = re.sub(r"[\W_]+", "", q.casefold())
    if not cleaned or _FILLER.fullmatch(cleaned):
        return True
    return len(cleaned) < 4 and not any(c.isdigit() for c in cleaned)


def _is_hypothetical_offer_dominated(text: str) -> bool:
    if not text or not text.strip():
        return False
    spans = split_sentences(text)
    if not spans:
        return bool(_HYPO_OFFER_RE.search(text)) and not bool(_FACT_SIGNAL_RE.search(text))
    hypo_tok = 0
    fact_non_hypo = 0
    total_tok = 0
    for sp in spans:
        st = sp.text.strip()
        if not st:
            continue
        t = count_tokens(st)
        total_tok += t
        if _HYPO_OFFER_RE.search(st):
            hypo_tok += t
        elif _FACT_SIGNAL_RE.search(_ENUM_PREFIX_RE.sub("", st)):
            fact_non_hypo += 1
    if hypo_tok == 0:
        return False
    if fact_non_hypo == 0:
        return True
    return (hypo_tok / max(1, total_tok)) >= 0.45


def _is_cross_subject_mismatch(rec: AuthorizedRecord, query: str) -> bool:
    u = rec.user_text or ""
    if not _THIRD_PARTY_RE.search(u):
        return False
    if _THIRD_PARTY_RE.search(query or ""):
        return False
    q_ent = _quoted_or_codes(query or "")
    r_ent = _quoted_or_codes(u + "\n" + (rec.assistant_text or ""))
    if q_ent and (q_ent & r_ent):
        return False
    if _SELF_QUERY_RE.search(query or ""):
        return True
    q_num = _salient_numbers(query or "")
    r_num = _salient_numbers(u)
    return not (q_num and (q_num & r_num))


def _targeted_corpus_df(records: Sequence[AuthorizedRecord], target_tokens: set[str]) -> tuple[Counter[str], int]:
    if not target_tokens:
        return Counter(), max(1, len(records))
    df: Counter[str] = Counter()
    tok_list = tuple(target_tokens)
    n = 0
    for r in records:
        if r.is_daily_index or r.extra.get("_note_body"):
            continue
        n += 1
        blob = ((r.user_text or "") + " " + (r.assistant_text or "")[:400]).lower()
        for t in tok_list:
            if t in blob:
                df[t] += 1
    return df, max(1, n)


def _build_recent_fact_fragment(cand: EvidenceItem, pair_cap: int) -> str | None:
    """For an oversized recent pair (> pair_cap), preserve verbatim user + concrete non-hypothetical
    factual assistant sentences if <= pair_cap; skip generic lectures atomically.
    """
    if not cand.user_text.strip() or not cand.assistant_text.strip():
        return None
    spans = split_sentences(cand.assistant_text)
    if not spans:
        return None
    fact_idxs = [
        sp.idx
        for sp in spans
        if sp.text.strip()
        and not _HYPO_OFFER_RE.search(sp.text)
        and _FACT_SIGNAL_RE.search(_ENUM_PREFIX_RE.sub("", sp.text))
    ]
    if not fact_idxs:
        return None
    prefix = f"用户：{cand.user_text}\n助手："
    base_tok = count_tokens(prefix) + 12
    if base_tok >= pair_cap - 16:
        return None
    chosen: list[int] = []
    used = base_tok
    for idx in fact_idxs:
        st_tok = count_tokens(spans[idx].text.strip())
        if used + st_tok > pair_cap - 8:
            continue
        chosen.append(idx)
        used += st_tok
    if not chosen:
        return None
    rendered, _ = render_kept_spans(cand.assistant_text, spans, sorted(chosen))
    body = prefix + rendered
    return body if count_tokens(_format_item_block(cand, {cand.item_id: body}) + "\n\n") <= pair_cap else None


def _compute_protect_floor(p1_primary: Sequence[EvidenceItem], adj: AdjudicationPlan, core_k: int) -> int:
    n = len(p1_primary)
    floor = min(n, 6)
    cliff_k = adj.ranking_notes.get("head_cliff_k")
    if isinstance(cliff_k, int) and cliff_k > 0:
        if n > cliff_k:
            floor = max(floor, min(n, cliff_k))
    elif n > core_k:
        floor = max(floor, min(n, core_k))
    return floor


def _eligible_tail_victims(
    p1_primary: Sequence[EvidenceItem],
    *,
    protect_floor: int,
    p1_anchored: Sequence[EvidenceItem],
    p2_date_clues: Sequence[tuple[str, tuple[str, ...]]],
    p3_neighbors: Sequence[EvidenceItem],
) -> list[int]:
    protected_roots: set[str] = {it.span.root_id for it in p1_primary[:protect_floor]}
    for it in (*p1_primary, *p1_anchored, *p3_neighbors):
        protected_roots.update(it.anchor_ids)
        protected_roots.update(it.date_clue_sources)
        protected_roots.update(it.supersedes_ids)
    for _, cited in p2_date_clues:
        protected_roots.update(cited)

    victims: list[int] = []
    for idx in range(len(p1_primary) - 1, protect_floor - 1, -1):
        it = p1_primary[idx]
        if (
            it.span.root_id in protected_roots
            or it.item_id in protected_roots
            or it.metadata.get("_mq_head_tier")
            or it.atomic_group_id
            or it.anchor_ids
            or it.supersedes_ids
            or it.date_clue_text
        ):
            continue
        victims.append(idx)
    return victims


def apply_narrow_recent_daily(
    *,
    view: AuthorizedView,
    adj: AdjudicationPlan,
    p1_primary: list[EvidenceItem],
    p1_anchored: list[EvidenceItem],
    p2_date_clues: list[tuple[str, tuple[str, ...]]],
    p3_neighbors: list[EvidenceItem],
    p3_recent: list[EvidenceItem],
    text_overrides: dict[str, str],
    dropped: dict[str, str],
    packed_roots: set[str],
    is_dup: Callable[[EvidenceItem], bool],
    register: Callable[[EvidenceItem], None],
    rebuild_packed: Callable[[], None],
    measure: Callable[[], int],
    total_budget: int,
    core_k: int,
) -> tuple[int, int, int]:
    """Arm B: Ultra-narrow pure-intraday (<=24h) recent dialogue seat with hard long-distance guard.

    Returns `(added_count, recent_tokens_spent, evicted_count)`.
    """
    if view.scoped_filter_active or not view.records:
        return 0, 0, 0

    recent_budget = _parse_int_env(ENV_NARROW_RECENT_BUDGET, DEFAULT_NARROW_BUDGET, 0, 1100)
    pair_cap = _parse_int_env(ENV_NARROW_RECENT_PAIR_CAP, DEFAULT_NARROW_PAIR_CAP, 60, 750)
    if recent_budget <= 0:
        return 0, 0, 0

    query = view.query or ""
    if is_distress_or_venting(query) or _is_chitchat_query(query):
        return 0, 0, 0

    # 1. Strictly collect authorized speaker records <= view.now and <= cutoff_turn
    speakers: list[tuple[int, AuthorizedRecord, object]] = []
    window_24h_raw: list[tuple[object, int, int, AuthorizedRecord, tuple[str, str]]] = []
    for i, r in enumerate(view.records):
        if not _speaker(view, r):
            continue
        ts = _utc(r.timestamp)
        if ts is None or view.now < ts:
            continue
        if r.known_at:
            known = _utc(r.known_at)
            if not known or known > view.now:
                continue
        speakers.append((i, r, ts))
        # HARD 24-HOUR BOUNDARY ONLY (zero >24h last10 bleed into long-distance queries!)
        if (view.now - ts) <= timedelta(hours=24) and _is_non_filler(r):
            if _is_hypothetical_offer_dominated(r.assistant_text) and (
                not r.user_text.strip() or _FILLER.fullmatch(re.sub(r"[\W_]+", "", r.user_text.casefold()))
            ):
                continue
            if _is_cross_subject_mismatch(r, query):
                continue
            window_24h_raw.append((ts, r.turn if r.turn is not None else -1, i, r, _norm_pair_key(r)))

    if not window_24h_raw:
        return 0, 0, 0

    latest_rec = max(window_24h_raw, key=lambda x: (x[0], x[1], x[2]))[3]
    latest_sess = latest_rec.session_id

    # Deduplicate against already packed dialogue turns (strictly uncovered 24h turns)
    window_24h_raw.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    seen_keys: set[tuple[str, str]] = set()
    for it in (*p1_primary, *p1_anchored, *p3_neighbors, *p3_recent):
        seen_keys.add(tuple(re.sub(r"[\W_]+", "", s.casefold()) for s in (it.user_text, it.assistant_text)))

    uncovered_24h: list[tuple[object, int, int, AuthorizedRecord]] = []
    for ts, turn, idx, rec, pkey in window_24h_raw:
        if rec.record_id in packed_roots or pkey in seen_keys:
            continue
        seen_keys.add(pkey)
        uncovered_24h.append((ts, turn, idx, rec))

    if not uncovered_24h:
        return 0, 0, 0

    # 2. Compute corpus-calibrated dense stats & high-distinctiveness lexical overlap
    vec_map = adj.ranking_notes.get("_vec_scores")
    if not isinstance(vec_map, Mapping):
        vec_map = {}

    all_spk_vecs = (
        sorted(float(vec_map.get(r.record_id, 0.0)) for _, r, _ in speakers if r.record_id in vec_map)
        if vec_map
        else []
    )
    has_dense = len(all_spk_vecs) >= 4
    med_all = all_spk_vecs[len(all_spk_vecs) // 2] if has_dense else 0.0
    max_all = all_spk_vecs[-1] if has_dense else 0.0

    # Inspect Top-6 primary age & session anchoring (critical long-distance discriminator!)
    top6 = p1_primary[:6]
    top6_recent_count = 0
    top6_same_sess_count = 0
    top3_old_vecs: list[float] = []
    for idx_p, it in enumerate(top6):
        its = _utc(it.timestamp)
        is_24h = its is not None and timedelta(0) <= (view.now - its) <= timedelta(hours=24)
        if is_24h:
            top6_recent_count += 1
            if latest_sess and it.session_id == latest_sess:
                top6_same_sess_count += 1
        elif idx_p < 3 and has_dense:
            top3_old_vecs.append(float(vec_map.get(it.span.root_id, 0.0)))

    q_salient = _salient_tokens(query)
    q_nums = _salient_numbers(query)
    q_ents = _quoted_or_codes(query)
    q_strong_rare: set[str] = set()
    q_cjk_rare: set[str] = set()
    if q_salient:
        df, n_docs = _targeted_corpus_df(view.records, q_salient)
        max_rare_df = max(2, int(0.015 * n_docs))
        for t in q_salient:
            if 0 < df.get(t, 0) <= max_rare_df:
                if any("\u4e00" <= ch <= "\u9fff" for ch in t):
                    q_cjk_rare.add(t)
                elif len(t) >= 4 or any(ch.isdigit() for ch in t):
                    q_strong_rare.add(t)

    turn_overlap: dict[str, float] = {}
    turn_strong_entity_hit: dict[str, bool] = {}
    for _, _, _, rec in uncovered_24h:
        txt = (rec.user_text or "") + "\n" + (rec.assistant_text or "")
        num_hit = len(q_nums & _salient_numbers(txt)) if q_nums else 0
        ent_hit = len(q_ents & _quoted_or_codes(txt)) if q_ents else 0
        r_toks = _salient_tokens(txt)
        strong_rare_hit = len(q_strong_rare & r_toks) if q_strong_rare else 0
        cjk_rare_hit = len(q_cjk_rare & r_toks) if q_cjk_rare else 0
        tok_hit = len(q_salient & r_toks) if q_salient else 0
        v_rec = float(vec_map.get(rec.record_id, 0.0)) if has_dense else 1.0

        # Dual gate: high-distinctiveness entity/number/rare overlap AND competitive cosine
        ent_match = (num_hit > 0) or (ent_hit > 0) or (strong_rare_hit > 0) or (cjk_rare_hit >= 2)
        cos_competitive = (not has_dense) or (
            v_rec >= med_all + 0.12 and v_rec >= max_all - 0.05 and v_rec >= 0.65
        )
        turn_strong_entity_hit[rec.record_id] = bool(ent_match and cos_competitive)
        turn_overlap[rec.record_id] = min(
            1.0,
            0.45 * num_hit + 0.45 * ent_hit + 0.40 * strong_rare_hit + 0.22 * cjk_rare_hit + 0.05 * tok_hit,
        )

    max_24h_vec = max((float(vec_map.get(e[3].record_id, 0.0)) for e in uncovered_24h), default=0.0) if has_dense else 1.0
    max_24h_ov = max(turn_overlap.values(), default=0.0)

    # 3. Strict Intraday Trigger Gate (Hard Long-Distance Interception!)
    # Condition 1: Explicit near-time / continuation / strong back-reference cue + 24h non-filler turns
    has_strong_near_cue = bool(_STRONG_ANAPHORA_OR_NEAR_RE.search(query))
    has_today_cue = bool(_TODAY_ONLY_RE.search(query) and _RECALL_OR_TASK_RE.search(query))
    if has_today_cue and not has_strong_near_cue:
        # Guard bare "今天" against NAT Y / N0 / no_due_control and long-distance queries:
        # require either real 24h overlap, Top-6 already touching 24h, or strong 24h semantic match
        if top6_recent_count == 0 and max_24h_ov < 0.25 and (not has_dense or max_24h_vec < max(0.62, med_all + 0.10)):
            has_today_cue = False

    cond1_active = has_strong_near_cue or has_today_cue

    # Condition 2: Hard long-distance guard + high-confidence uncovered 24h session tail
    cond2_entity_active = False
    cond2_same_sess_active = False
    if not cond1_active:
        # Hard Long-Distance Block: if ALL Top-6 primary items are >24h old AND Top-3 old turns
        # clearly outscore every uncovered 24h turn, this is a long-distance query -> 0 trigger!
        max_old_top3_vec = max(top3_old_vecs, default=0.0)
        long_dist_blocked = (
            top6_recent_count == 0
            and has_dense
            and len(top3_old_vecs) >= 2
            and max_24h_vec < max_old_top3_vec - 0.02
        )
        if not long_dist_blocked:
            if any(turn_strong_entity_hit.values()):
                cond2_entity_active = True
            elif top6_same_sess_count >= 1 and latest_sess and has_dense:
                # Top-6 is ALREADY anchored in the latest 24h session -> recover its missing
                # factual sibling tail turn(s) when cosine spikes above corpus median
                same_sess_cands = [
                    e for e in uncovered_24h
                    if e[3].session_id == latest_sess
                    and float(vec_map.get(e[3].record_id, 0.0)) >= max(0.68, med_all + 0.10)
                    and float(vec_map.get(e[3].record_id, 0.0)) >= max_all - 0.06
                    and _FACT_SIGNAL_RE.search(_ENUM_PREFIX_RE.sub("", (e[3].user_text or "") + " " + (e[3].assistant_text or "")))
                ]
                if same_sess_cands:
                    cond2_same_sess_active = True

    if not (cond1_active or cond2_entity_active or cond2_same_sess_active):
        return 0, 0, 0

    # 4. Select candidate pool tightly scoped to the winning 24h session
    if cond2_same_sess_active:
        cand_entries = [
            e for e in uncovered_24h
            if e[3].session_id == latest_sess
            and float(vec_map.get(e[3].record_id, 0.0)) >= max(0.66, med_all + 0.08)
        ]
        cand_entries.sort(
            key=lambda e: (float(vec_map.get(e[3].record_id, 0.0)), e[0], e[1]),
            reverse=True,
        )
        ordered_recs = [e[3] for e in cand_entries[:2]]
        max_pairs = 2
    elif cond2_entity_active:
        # Restrict strictly to sessions containing a dual-gate hit turn (max 2 pairs)
        hit_sessions = {
            e[3].session_id for e in uncovered_24h if turn_strong_entity_hit.get(e[3].record_id)
        }
        cand_entries = [
            e for e in uncovered_24h
            if turn_strong_entity_hit.get(e[3].record_id)
            or (e[3].session_id in hit_sessions and turn_overlap.get(e[3].record_id, 0.0) >= 0.25)
        ]
        cand_entries.sort(
            key=lambda e: (
                turn_strong_entity_hit.get(e[3].record_id, False),
                turn_overlap.get(e[3].record_id, 0.0),
                float(vec_map.get(e[3].record_id, 0.0)) if has_dense else 0.0,
                e[0],
                e[1],
            ),
            reverse=True,
        )
        ordered_recs = [e[3] for e in cand_entries[:2]]
        max_pairs = 2
    else:
        # Condition 1: rank 24h sessions by relevance (preferring latest_sess on anaphora/near cue)
        sessions: dict[str, list[tuple[object, int, int, AuthorizedRecord]]] = defaultdict(list)
        for entry in uncovered_24h:
            skey = entry[3].session_id or f"date:{(entry[3].timestamp or '')[:10]}"
            sessions[skey].append(entry)

        def _turn_score(rec: AuthorizedRecord) -> float:
            v = max(0.0, float(vec_map.get(rec.record_id, 0.0))) if has_dense else 0.0
            ov = turn_overlap.get(rec.record_id, 0.0)
            fact_b = 0.10 if _FACT_SIGNAL_RE.search(_ENUM_PREFIX_RE.sub("", (rec.user_text or "") + " " + (rec.assistant_text or ""))) else 0.0
            hypo_p = -0.25 if _is_hypothetical_offer_dominated(rec.assistant_text) else 0.0
            return 0.50 * v + 0.40 * ov + fact_b + hypo_p

        scored_sessions = []
        for skey, entries in sessions.items():
            t_scores = sorted((_turn_score(e[3]) for e in entries), reverse=True)
            s_score = 0.70 * t_scores[0] + 0.30 * (sum(t_scores[:2]) / len(t_scores[:2]))
            if skey == latest_sess:
                s_score += 0.08
            scored_sessions.append((s_score, max(e[0] for e in entries), skey, entries))
        scored_sessions.sort(key=lambda x: (x[0], x[1]), reverse=True)

        win_entries = scored_sessions[0][3]
        win_entries.sort(
            key=lambda e: (turn_overlap.get(e[3].record_id, 0.0) >= 0.35, e[0], e[1]),
            reverse=True,
        )
        ordered_recs = [e[3] for e in win_entries[:3]]
        max_pairs = 3 if has_strong_near_cue else 2

    # 5. Adaptive token-budgeted atomic packing with strict post-Top-6 tail displacement
    budget_cap = min(total_budget, 4500)
    added_count = 0
    recent_spent = 0
    evicted_total = 0
    fallback_evicted = 0

    for rec in ordered_recs:
        if added_count >= max_pairs or recent_spent >= recent_budget:
            break
        if rec.record_id in packed_roots:
            continue

        cand = EvidenceItem(
            item_id=f"rec:{rec.record_id}",
            channel=ChannelKind.RECENT,
            span=_make_span(rec),
            text=_format_dialogue_text(rec, pair_enabled=view.profile.enable_dialogue_pairing),
            user_text=rec.user_text,
            assistant_text=rec.assistant_text,
            session_id=rec.session_id,
            turn=rec.turn,
            timestamp=rec.timestamp,
            known_at=rec.known_at,
            score=float(vec_map.get(rec.record_id, 0.0)) if has_dense else 0.0,
            entity_keys=rec.entity_keys,
            supersedes_ids=rec.supersedes_ids,
            embedding=rec.embedding,
            allow_assistant_compress=False,
            is_daily_index=rec.is_daily_index,
            metadata={"_narrow_recent_daily": True},
        )
        if is_dup(cand):
            continue

        pair_tok = count_tokens(_format_item_block(cand, {}) + "\n\n")
        cand_override: str | None = None
        if pair_tok > pair_cap:
            frag = _build_recent_fact_fragment(cand, pair_cap)
            if frag is None:
                continue
            cand_override = frag
            pair_tok = count_tokens(_format_item_block(cand, {cand.item_id: frag}) + "\n\n")
        if recent_spent + pair_tok > recent_budget and added_count > 0:
            continue
        if pair_tok > recent_budget:
            continue

        before_recent = list(p3_recent)
        p3_recent.append(cand)
        p3_recent.sort(key=lambda it: chronology_key(it.timestamp, it.turn, it.item_id))
        if cand_override is not None:
            text_overrides[cand.item_id] = cand_override

        if measure() <= budget_cap:
            register(cand)
            added_count += 1
            recent_spent += pair_tok
            continue

        cliff_k = adj.ranking_notes.get("head_cliff_k")
        using_fallback = isinstance(cliff_k, int) and cliff_k > 6 and len(p1_primary) <= cliff_k
        protect_floor = _compute_protect_floor(p1_primary, adj, core_k)
        victims = _eligible_tail_victims(
            p1_primary,
            protect_floor=protect_floor,
            p1_anchored=p1_anchored,
            p2_date_clues=p2_date_clues,
            p3_neighbors=p3_neighbors,
        )
        if using_fallback:
            rem_fb = max(0, DEFAULT_MAX_FALLBACK_SWAPS - fallback_evicted)
            victims = victims[:rem_fb]

        removed_log: list[tuple[int, EvidenceItem, str | None]] = []
        fit_ok = False
        for v_idx in victims:
            v_item = p1_primary.pop(v_idx)
            v_ovr = text_overrides.pop(v_item.item_id, None)
            removed_log.append((v_idx, v_item, v_ovr))
            if measure() <= budget_cap:
                fit_ok = True
                break

        if fit_ok:
            for _, v_item, _ in removed_log:
                dropped[v_item.item_id] = "narrow_recent_daily_displaced"
            evicted_total += len(removed_log)
            if using_fallback:
                fallback_evicted += len(removed_log)
            added_count += 1
            recent_spent += pair_tok
            rebuild_packed()
        else:
            for v_idx, v_item, v_ovr in reversed(removed_log):
                p1_primary.insert(v_idx, v_item)
                if v_ovr is not None:
                    text_overrides[v_item.item_id] = v_ovr
            p3_recent[:] = before_recent
            if cand_override is not None:
                text_overrides.pop(cand.item_id, None)

    return added_count, recent_spent, evicted_total
