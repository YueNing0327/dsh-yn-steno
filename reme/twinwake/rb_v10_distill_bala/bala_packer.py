"""Bala Cost-Scaled Greedy Submodular Evidence Packer + RAAP-v1 Substring Fidelity.

Key properties:
1. Hard anchor locks:
   - First sentence (index 0) and last sentence (index N-1) are locked when budget permits.
   - All sentences containing explicit time anchors (dates/timestamps/calendar refs) are hard-locked.
   - Caller may also pass custom `hard_anchor_indices`.
2. Cost-scaled greedy submodular selection (Bala-style):
   - Marginal gain = alpha * importance(i) + (1 - alpha) * novelty(i | S)
   - Divided by token_cost(i)^gamma (cost-scaled greedy, submodular diminishing returns
     via covered content-token set).
3. Single-sentence gap bridging:
   - If i and i+2 are selected and i+1 fits within `token_budget`, automatically bridge i+1
     so discourse continuity is preserved without fragmented `[...]` markers.
4. Strict `token_budget` hard ceiling:
   - Output token count is guaranteed <= token_budget (unless even a single hard anchor
     exceeds budget, in which case we still guarantee strict budget compliance by
     dropping non-essential anchors in priority order).
5. RAAP-v1 100% exact substring fidelity:
   - Kept contiguous sentence ranges are sliced directly from `original_text[start:end]`.
   - Skipped gaps are joined with ` [...] `.
   - Zero character mutation inside any kept segment; `verify_substring_fidelity()` asserts
     every non-ellipsis segment is an exact substring of `original_text` in strictly
     increasing offset order.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Callable, Sequence

from .features import has_time_anchor, tokenize_content
from .sentence_split import SentenceSpan, count_tokens_approx, split_sentences

ELLIPSIS = "[...]"


@dataclass(frozen=True)
class PackResult:
    text: str
    pruned: bool
    orig_tokens: int
    new_tokens: int
    kept_indices: tuple[int, ...]
    anchor_indices: tuple[int, ...]
    bridged_indices: tuple[int, ...]
    total_sentences: int
    segments: tuple[str, ...]
    fidelity_ok: bool


def render_kept_spans(
    original_text: str,
    spans: Sequence[SentenceSpan],
    kept_indices: Sequence[int],
) -> tuple[str, tuple[str, ...]]:
    """Slice contiguous kept sentence spans directly from `original_text` (zero mutation)."""
    if not kept_indices or not spans:
        return "", ()
    ordered = sorted(set(kept_indices))
    groups: list[tuple[int, int]] = []
    g_start = ordered[0]
    g_end = ordered[0]
    for idx in ordered[1:]:
        if idx == g_end + 1:
            g_end = idx
        else:
            groups.append((g_start, g_end))
            g_start = idx
            g_end = idx
    groups.append((g_start, g_end))

    segments: list[str] = []
    for s_idx, e_idx in groups:
        char_start = spans[s_idx].start
        char_end = spans[e_idx].end
        segments.append(original_text[char_start:char_end])

    # Leading / trailing ellipsis if start or end was trimmed
    parts: list[str] = []
    if groups[0][0] > 0:
        parts.append(ELLIPSIS)
    for k, seg in enumerate(segments):
        if k > 0:
            parts.append(ELLIPSIS)
        parts.append(seg)
    if groups[-1][1] < len(spans) - 1:
        parts.append(ELLIPSIS)

    return " ".join(parts), tuple(segments)


def verify_substring_fidelity(original_text: str, segments: Sequence[str]) -> bool:
    """Verify RAAP-v1 100% exact substring fidelity in strictly non-decreasing order."""
    cursor = 0
    for seg in segments:
        if not seg:
            return False
        pos = original_text.find(seg, cursor)
        if pos < 0:
            return False
        cursor = pos + len(seg)
    return True


def bala_pack(
    original_text: str,
    scores: Sequence[float],
    token_budget: int,
    *,
    spans: Sequence[SentenceSpan] | None = None,
    hard_anchor_indices: Sequence[int] | None = None,
    lock_boundaries: bool = True,
    lock_time_anchors: bool = True,
    bridge_single_gaps: bool = True,
    novelty_weight: float = 0.25,
    cost_exponent: float = 0.7,
    token_counter: Callable[[str], int] = count_tokens_approx,
) -> PackResult:
    """Pack high-utility non-redundant sentences under a strict token budget."""
    if spans is None:
        spans = split_sentences(original_text)
    n = len(spans)
    orig_tokens = token_counter(original_text)

    if n == 0:
        return PackResult(
            text="",
            pruned=False,
            orig_tokens=0,
            new_tokens=0,
            kept_indices=(),
            anchor_indices=(),
            bridged_indices=(),
            total_sentences=0,
            segments=(),
            fidelity_ok=True,
        )

    if len(scores) != n:
        raise ValueError(f"scores length {len(scores)} != spans length {n}")

    # Fast path: already fits within budget -> zero perturbation
    if orig_tokens <= token_budget:
        all_idx = tuple(range(n))
        return PackResult(
            text=original_text,
            pruned=False,
            orig_tokens=orig_tokens,
            new_tokens=orig_tokens,
            kept_indices=all_idx,
            anchor_indices=all_idx,
            bridged_indices=(),
            total_sentences=n,
            segments=(original_text,),
            fidelity_ok=True,
        )

    # Precompute token sets, inverted token index (for O(1) novelty updates), and costs per sentence
    sent_tok_sets = [set(tokenize_content(sp.text)) for sp in spans]
    sent_tok_lens = [len(s) for s in sent_tok_sets]
    uncovered_cnt = list(sent_tok_lens)
    tok_to_sents: dict[str, list[int]] = {}
    for i, tset in enumerate(sent_tok_sets):
        for tok in tset:
            lst = tok_to_sents.get(tok)
            if lst is None:
                tok_to_sents[tok] = [i]
            else:
                lst.append(i)
    sent_costs = [max(1, token_counter(sp.text)) for sp in spans]
    gap_costs = [
        token_counter(original_text[spans[i].end : spans[i + 1].start]) if spans[i + 1].start > spans[i].end else 0
        for i in range(n - 1)
    ]
    ellipsis_cost = max(2, token_counter(f" {ELLIPSIS}"))

    # Step 1: Collect prioritized hard anchors
    # Priority order: caller anchors > time anchors > first sentence > last sentence
    anchor_priority: list[int] = []
    seen_a: set[int] = set()

    def _add_anchor(idx: int) -> None:
        if 0 <= idx < n and idx not in seen_a:
            seen_a.add(idx)
            anchor_priority.append(idx)

    if hard_anchor_indices:
        for idx in hard_anchor_indices:
            _add_anchor(idx)
    if lock_time_anchors:
        # Sort time anchors by score descending so highest-value time anchors win if budget is tight
        time_idxs = [i for i, sp in enumerate(spans) if has_time_anchor(sp.text)]
        time_idxs.sort(key=lambda i: (-float(scores[i]), i))
        for idx in time_idxs:
            _add_anchor(idx)
    if lock_boundaries:
        _add_anchor(0)
        if n > 1:
            _add_anchor(n - 1)

    selected: set[int] = set()
    locked_kept: list[int] = []
    covered_tokens: set[str] = set()
    cur_tokens = 0
    upper_tokens = 0
    tokens_exact = True

    def _cover(idx: int) -> None:
        new_toks = sent_tok_sets[idx] - covered_tokens
        if not new_toks:
            return
        covered_tokens.update(new_toks)
        for tok in new_toks:
            for j in tok_to_sents[tok]:
                uncovered_cnt[j] -= 1

    def _fits(cand_set: set[int]) -> tuple[bool, int]:
        rendered, _ = render_kept_spans(original_text, spans, sorted(cand_set))
        tks = token_counter(rendered)
        return (tks <= token_budget, tks)

    def _sync_exact_tokens() -> None:
        nonlocal cur_tokens, upper_tokens, tokens_exact
        if not tokens_exact:
            if selected:
                rendered, _ = render_kept_spans(original_text, spans, sorted(selected))
                cur_tokens = token_counter(rendered)
            else:
                cur_tokens = 0
            upper_tokens = cur_tokens
            tokens_exact = True

    def _try_add(idx: int) -> bool:
        """Exact budget check using safe upper/lower bounds to avoid redundant token_counter calls."""
        nonlocal selected, cur_tokens, upper_tokens, tokens_exact
        left_adj = (idx - 1) in selected
        right_adj = (idx + 1) in selected
        # Safe upper bound on token delta when inserting `idx`
        delta_ub = (
            sent_costs[idx]
            + (gap_costs[idx - 1] if left_adj else 0)
            + (gap_costs[idx] if right_adj else 0)
            + (ellipsis_cost * 2 if not selected else ellipsis_cost)
            + 2
        )
        if upper_tokens + delta_ub <= token_budget:
            selected.add(idx)
            upper_tokens += delta_ub
            tokens_exact = False
            return True

        _sync_exact_tokens()
        if cur_tokens + delta_ub <= token_budget:
            selected.add(idx)
            upper_tokens = cur_tokens + delta_ub
            tokens_exact = False
            return True

        # Safe lower bound on token delta when inserting `idx` into non-empty `selected`.
        # - Isolated interior sentence adds `" [...]"` + `spans[idx].text` (never shrinks).
        # - Extending one side removes 0 ellipses (only at most 1-token BPE boundary merge).
        # - Bridging both sides or covering boundary 0 / n-1 removes 1 `" [...]"` separator.
        if selected:
            if left_adj and right_adj:
                min_delta = sent_costs[idx] - ellipsis_cost - 2
            elif left_adj or right_adj:
                if idx == 0 or idx == n - 1:
                    min_delta = sent_costs[idx] - ellipsis_cost - 1
                else:
                    min_delta = sent_costs[idx] - 1
            elif idx == 0 or idx == n - 1:
                min_delta = sent_costs[idx] - 1
            else:
                min_delta = sent_costs[idx] + ellipsis_cost - 2
            if cur_tokens + min_delta > token_budget:
                return False

        cand = selected | {idx}
        ok, tks = _fits(cand)
        if ok:
            selected = cand
            cur_tokens = tks
            upper_tokens = tks
            tokens_exact = True
            return True
        return False

    for idx in anchor_priority:
        if _try_add(idx):
            locked_kept.append(idx)
            _cover(idx)

    # Step 2: Exact CELF (Cost-Effective Lazy Forward) submodular greedy packing.
    # Because `uncovered_cnt[i]` is monotonically non-increasing as `covered_tokens` grows,
    # each candidate's marginal ratio can only decrease; a max-heap with lazy O(1)
    # recomputation via `uncovered_cnt` is mathematically bit-exact identical to full-scan
    # greedy while reducing worst-case complexity from O(N^2) to O(N log N).
    alpha = 1.0 - novelty_weight
    denoms = [c ** cost_exponent for c in sent_costs]
    base_gains = [alpha * max(0.0, float(scores[i])) for i in range(n)]

    heap: list[tuple[float, int, int]] = []
    for i in range(n):
        if i in selected:
            continue
        u = uncovered_cnt[i]
        nov = (u / sent_tok_lens[i]) if sent_tok_lens[i] else 0.0
        ratio = (base_gains[i] + novelty_weight * nov) / denoms[i]
        heap.append((-ratio, i, u))
    heapq.heapify(heap)

    max_possible_save = ellipsis_cost + 4
    while heap:
        _neg_r, cand_idx, cached_u = heapq.heappop(heap)
        if tokens_exact and selected and cur_tokens + sent_costs[cand_idx] - max_possible_save > token_budget:
            continue
        u_now = uncovered_cnt[cand_idx]
        if u_now != cached_u:
            nov = (u_now / sent_tok_lens[cand_idx]) if sent_tok_lens[cand_idx] else 0.0
            ratio = (base_gains[cand_idx] + novelty_weight * nov) / denoms[cand_idx]
            heapq.heappush(heap, (-ratio, cand_idx, u_now))
            continue
        if _try_add(cand_idx):
            _cover(cand_idx)

    # Step 3: Single-sentence gap bridging (if i and i+2 kept, try adding i+1)
    bridged: list[int] = []
    if bridge_single_gaps and len(selected) >= 2:
        ordered = sorted(selected)
        gap_cands: list[int] = []
        for a, b in zip(ordered, ordered[1:]):
            if b - a == 2:
                gap_cands.append(a + 1)
        # Prioritize gaps with highest score
        gap_cands.sort(key=lambda i: (-float(scores[i]), i))
        for g in gap_cands:
            cand = selected | {g}
            ok, _ = _fits(cand)
            if ok:
                selected = cand
                bridged.append(g)

    # Edge fallback: if nothing fit (extremely tiny budget), keep shortest highest-score sentence if possible
    if not selected:
        cands = sorted(range(n), key=lambda i: (sent_costs[i], -float(scores[i])))
        for i in cands:
            ok, _ = _fits({i})
            if ok:
                selected.add(i)
                break

    final_kept = tuple(sorted(selected))
    rendered, segments = render_kept_spans(original_text, spans, final_kept)
    new_tokens = token_counter(rendered)
    fidelity_ok = verify_substring_fidelity(original_text, segments)

    return PackResult(
        text=rendered,
        pruned=(len(final_kept) < n),
        orig_tokens=orig_tokens,
        new_tokens=new_tokens,
        kept_indices=final_kept,
        anchor_indices=tuple(sorted(locked_kept)),
        bridged_indices=tuple(sorted(bridged)),
        total_sentences=n,
        segments=segments,
        fidelity_ok=fidelity_ok,
    )
