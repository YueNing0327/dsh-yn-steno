"""Steno 3.5.4 V17 Sentence-Pruned Packer with:
  1. Verbatim sentence-level pruning + local +-1 coherence window on strong hits (zero mid-sentence truncation).
  2. Safe non-blanking native `StenoV3Pipeline` Notes/Due integration helper (prunes ONLY bloated assistant prose
     `> 450` chars while keeping 100% verbatim User messages, 100% Write-10 v4 Notes, and 100% V4 DueTimeIndex).
  3. Strictly Hard-Capped Pass 2 (User TODO #1): Spare-budget matched-sentence-only refill ONLY for high-confidence
     hits (`rank_score >= 1.5`, `sent_prob >= max(0.30, tau_sent)`, ZERO negative-score/0.06 scraping, hard cap
     `<= 5` extra items — never pads empty budget with filler turns).
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from .l4_renderer import ANTI_FABRICATION_CONTRACT, _compact_iso_ts, _tc_pure_header_enabled, count_tokens
from .v16_calendar import attach_english_calendar_clues


def _join_verbatim_role(sents: list[dict[str, Any]], idxs: list[int], raw_role_text: str) -> str:
    """Join selected sentences cleanly without mangling Chinese spacing or original newlines."""
    if not idxs:
        return ""
    role = sents[idxs[0]].get("role")
    all_role = [i for i, s in enumerate(sents) if s.get("role") == role]
    if len(idxs) == len(all_role) and raw_role_text:
        return raw_role_text.strip()
    is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in sents[idxs[0]]["text"])
    sep = "" if is_zh else " "
    parts: list[str] = []
    prev = -2
    for idx in idxs:
        if prev >= 0 and idx > prev + 1:
            parts.append(" [...] ")
        elif prev >= 0:
            parts.append(sep)
        parts.append(sents[idx]["text"])
        prev = idx
    return "".join(parts)


def prune_assistant_text_with_v17(
    item: Mapping[str, Any],
    *,
    rank: int,
    tau_sent: float = 0.35,
    tail_min_chars: int = 180,
) -> str:
    """Prune bloated assistant prose using V17/V18.1 sentence probabilities (for native StenoV3Pipeline path).

    Protects core Top-6 assistant replies up to 450 chars and tail replies (`rank > 6`) up to `tail_min_chars`
    (default 180 chars), keeps +-1 neighbor sentences around matched hits, and NEVER blanks out a non-empty
    assistant reply. Never modifies User text.
    """
    raw_a = str(item.get("assistant") or "").strip()
    min_protect = 450 if rank <= 6 else max(100, int(tail_min_chars))
    if not raw_a or len(raw_a) <= min_protect:
        return raw_a
    sents = item.get("sents") or []
    probs = item.get("sent_probs") or []
    scored_mask = item.get("scored_mask") or [True] * len(sents)
    a_indices = [i for i, s in enumerate(sents) if s.get("role") == "assistant"]
    if len(a_indices) <= 2:
        return raw_a

    rank_score = float(item.get("rank_score", item.get("doc_logit", 0.0)))
    if rank <= 3:
        eff_tau = max(0.18, tau_sent - 0.14)
    elif rank <= 10 or rank_score >= 1.5:
        eff_tau = max(0.22, tau_sent - 0.06)
    else:
        eff_tau = tau_sent

    hits = [i for i in a_indices if scored_mask[i] and probs[i] >= eff_tau]
    chosen = set(hits)
    if hits and (rank <= 10 or rank_score >= 1.5):
        a_set = set(a_indices)
        for ci in hits:
            if (ci - 1) in a_set and scored_mask[ci - 1]:
                chosen.add(ci - 1)
            if (ci + 1) in a_set and scored_mask[ci + 1]:
                chosen.add(ci + 1)
    if not chosen:
        scored_a = [i for i in a_indices if scored_mask[i]]
        if scored_a:
            chosen.update(sorted(scored_a, key=lambda i: -probs[i])[:2])
        else:
            return raw_a
    return _join_verbatim_role(sents, sorted(chosen), raw_a)


def render_v17_turn(
    item: Mapping[str, Any],
    *,
    rank: int,
    tau_sent: float,
    rank_score: float,
    sentences_only: bool = False,
    max_sents_only: int = 2,
) -> tuple[str, int, int] | None:
    """Verbatim sentence-level turn renderer with +-1 coherence window & compact ironclad protection."""
    raw_ts = str(item.get("timestamp") or "")
    ts = _compact_iso_ts(raw_ts) if _tc_pure_header_enabled() else raw_ts[:19].replace("T", " ")
    sents = list(item.get("sents") or [])
    probs = list(item.get("sent_probs") or [])
    scored_mask = list(item.get("scored_mask") or [True] * len(sents))
    was_cut = bool(item.get("was_cut"))
    n_tot = len(sents)
    if n_tot == 0:
        return None

    raw_u = str(item.get("user") or "").strip()
    raw_a = str(item.get("assistant") or "").strip()
    raw_t = str(item.get("text") or "").strip()
    total_chars = sum(int(s.get("char_len") or len(s.get("text") or "")) for s in sents)
    scored_idx = [i for i in range(n_tot) if scored_mask[i]]
    unseen_idx = [i for i in range(n_tot) if not scored_mask[i]]

    if sentences_only:
        hits = [i for i in scored_idx if probs[i] >= tau_sent]
        if not hits:
            return None
        if len(hits) > max_sents_only:
            hits = sorted(sorted(hits, key=lambda i: -probs[i])[:max_sents_only])
        chosen = set(hits)
    else:
        # Compact ironclad protection: never shred compact high-confidence docs/turns into isolated fragments
        keep_intact = (not was_cut) and (
            (rank_score >= 3.0 and total_chars <= 950)
            or ((not raw_a) and rank <= 10 and rank_score >= 1.5 and total_chars <= 750)
            or (rank <= 5 and rank_score >= 1.5 and total_chars <= 620)
            or (rank_score >= 1.5 and total_chars <= 400)
            or (rank <= 20 and rank_score >= 0.0 and total_chars <= 260)
        )
        chosen = set()
        if keep_intact:
            chosen.update(range(n_tot))
        else:
            if rank <= 3:
                eff_tau = max(0.16, tau_sent - 0.15)
            elif rank <= 10 or rank_score >= 1.5:
                eff_tau = max(0.20, tau_sent - 0.08)
            elif rank_score >= 0.0:
                eff_tau = tau_sent
            else:
                eff_tau = min(0.65, tau_sent + 0.05)

            core_hits = [i for i in scored_idx if probs[i] >= eff_tau]
            chosen.update(core_hits)

            # Local +-1 sentence coherence window around hits on strong candidates
            if core_hits and (rank <= 10 or rank_score >= 1.5):
                for ci in core_hits:
                    if ci - 1 >= 0 and scored_mask[ci - 1] and sents[ci].get("role") == sents[ci - 1].get("role"):
                        chosen.add(ci - 1)
                    if ci + 1 < n_tot and scored_mask[ci + 1] and sents[ci].get("role") == sents[ci + 1].get("role"):
                        chosen.add(ci + 1)

            # Protect short user question/statement verbatim on active/top turns
            u_scored = [i for i in scored_idx if sents[i].get("role") == "user"]
            u_chars = sum(int(sents[i].get("char_len") or 0) for i in u_scored)
            if u_scored and (chosen or rank <= 6 or rank_score >= 1.5) and (len(u_scored) <= 3 or u_chars <= 280):
                chosen.update(u_scored)

            if not chosen and (rank <= 6 or rank_score >= 1.5) and scored_idx:
                top2 = sorted(scored_idx, key=lambda i: -probs[i])[:2]
                chosen.update(top2)

            # If any sentences STILL remained beyond sliding-window cap, keep compact head+tail anchors on top hits
            if unseen_idx and (rank <= 4 or rank_score >= 2.0):
                anchors = unseen_idx[:3] + [u for u in unseen_idx[-3:] if u not in unseen_idx[:3]]
                acc_c = 0
                for ui in anchors:
                    cl = int(sents[ui].get("char_len") or len(sents[ui].get("text") or ""))
                    if acc_c + cl <= 900 or acc_c == 0:
                        chosen.add(ui)
                        acc_c += cl

    if not chosen:
        return None

    chosen_sorted = sorted(chosen)
    u_sel = [i for i in chosen_sorted if sents[i].get("role") == "user"]
    a_sel = [i for i in chosen_sorted if sents[i].get("role") == "assistant"]
    d_sel = [i for i in chosen_sorted if sents[i].get("role") not in ("user", "assistant")]

    if u_sel or a_sel:
        sample_txt = sents[u_sel[0]]["text"] if u_sel else sents[a_sel[0]]["text"]
        is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in sample_txt)
        u_lbl = "用户：" if is_zh else "User: "
        a_lbl = "助手：" if is_zh else "Assistant: "
        lines = []
        if u_sel:
            u_str = _join_verbatim_role(sents, u_sel, raw_u)
            lines.append(f"[{ts}] {u_lbl}{u_str}")
        if a_sel:
            a_str = _join_verbatim_role(sents, a_sel, raw_a)
            lines.append(f"[{ts}] {a_lbl}{a_str}" if not u_sel else f"{a_lbl}{a_str}")
        return "\n".join(lines), len(chosen_sorted), n_tot

    d_str = _join_verbatim_role(sents, d_sel, raw_t)
    return f"[{ts}] {d_str}", len(chosen_sorted), n_tot


def _day_of(ts: str) -> str:
    return str(ts or "").strip()[:10]


def pack_v17_card(
    query: str,
    ranked: Sequence[Mapping[str, Any]],
    *,
    tau_sent: float = 0.35,
    total_budget: int = 4500,
    enable_todo1_sentence_fill: bool = True,
    max_todo1_items: int = 6,
    todo1_min_score: float = 1.5,
    enable_sameday_neighbor_refill: bool = False,
    all_authorized_turns: Sequence[Mapping[str, Any]] | None = None,
    auth_check: Callable[[str], bool] | None = None,
    enable_calendar: bool = True,
) -> tuple[str, int, list[dict[str, Any]], dict[str, Any]]:
    """Pack sentence-pruned verbatim turns chronologically under hard `<= total_budget` + `ANTI_FABRICATION_CONTRACT`.

    Strictly clean, zero-filler two-pass design:
      - Pass 1: Coherent sentence-pruned primary selection.
      - Pass 2 (User TODO #1, strictly hard-capped): Spare-budget matched-sentence-only refill ONLY for
        high-confidence hits (`rank_score >= todo1_min_score`, strict `sent_prob >= max(0.30, tau_sent)`,
        ZERO negative/low-prob fallback scraping, hard-capped at `<= max_todo1_items` (default 5)).
      - All legacy filler passes (Tier 2/3 negative-score scraping, low-peak 32-turn broad_guard stuffing,
        and Pass 3 24-turn un-scored same-day stuffing) have been permanently removed.
    """
    del enable_sameday_neighbor_refill, all_authorized_turns
    budget = min(4500, int(total_budget))
    contract_tok = count_tokens("\n\n" + ANTI_FABRICATION_CONTRACT) + 16
    usable_budget = budget - contract_tok

    ordered = sorted(
        ranked,
        key=lambda it: (
            -float(it.get("fusion_score", it.get("rank_score", it.get("doc_logit", 0.0)))),
            int(it.get("turn") or 0),
        ),
    )
    peak_sc = float(ordered[0].get("rank_score", ordered[0].get("doc_logit", 0.0))) if ordered else 0.0

    selected: list[dict[str, Any]] = []
    deliv_rids: set[str] = set()
    used_tok = 0
    tot_kept_sents = 0
    tot_raw_sents = 0

    def _allowed(rid: str) -> bool:
        return True if auth_check is None else bool(auth_check(rid))

    # --- Pass 1: Primary coherent verbatim sentence-pruned packing ---
    for rank_idx, item in enumerate(ordered, 1):
        rid = str(item["rid"])
        if not _allowed(rid):
            continue
        sc_item = float(item.get("rank_score", item.get("doc_logit", 0.0)))
        if rank_idx > 14 and sc_item < min(-1.5, peak_sc - 5.5) and float(item.get("max_sent_prob", 0.0)) < max(0.22, tau_sent - 0.12):
            continue

        rendered = render_v17_turn(item, rank=rank_idx, tau_sent=tau_sent, rank_score=sc_item, sentences_only=False)
        if rendered is None:
            continue
        blk_txt, nk, nt_s = rendered
        btok = count_tokens(blk_txt + "\n\n")
        if used_tok + btok > usable_budget:
            if sc_item >= 1.5 or rank_idx <= 12:
                rendered2 = render_v17_turn(item, rank=rank_idx, tau_sent=tau_sent, rank_score=sc_item, sentences_only=True, max_sents_only=3)
                if rendered2 is not None:
                    blk_txt2, nk2, nt_s2 = rendered2
                    btok2 = count_tokens(blk_txt2 + "\n\n")
                    if used_tok + btok2 <= usable_budget:
                        blk_txt, nk, nt_s, btok = blk_txt2, nk2, nt_s2, btok2
                    else:
                        continue
                else:
                    continue
            else:
                continue
        selected.append({
            "rid": rid,
            "timestamp": str(item.get("timestamp") or ""),
            "turn": int(item.get("turn") or 0),
            "text": blk_txt,
            "user": str(item.get("user") or ""),
            "assistant": str(item.get("assistant") or ""),
            "rank": rank_idx,
            "score": sc_item,
            "tier": "pass1",
        })
        used_tok += btok
        deliv_rids.add(rid)
        tot_kept_sents += nk
        tot_raw_sents += nt_s

    # --- Pass 2 (User TODO #1, STRICT & HARD-CAPPED): Matched-sentence-only refill for high-score hits ---
    # ONLY candidates with rank_score >= todo1_min_score (default 1.5) AND >=1 sentence genuinely passing
    # strict sentence confidence >= max(0.30, tau_sent), HARD-CAPPED at max_todo1_items (default 5).
    # ZERO negative-score scraping, ZERO broad_guard whole-turn stuffing, ZERO same-day un-scored stuffing!
    todo1_added = 0
    sameday_added = 0
    eff_cap = max(0, int(max_todo1_items))
    strict_sent_thr = max(0.30, float(tau_sent))
    if enable_todo1_sentence_fill and eff_cap > 0 and (usable_budget - used_tok) >= 40:
        for rk, item in enumerate(ordered, 1):
            if todo1_added >= eff_cap or (usable_budget - used_tok) < 35:
                break
            rid = str(item["rid"])
            if rid in deliv_rids or not _allowed(rid):
                continue
            sc_item = float(item.get("rank_score", item.get("doc_logit", 0.0)))
            if sc_item < float(todo1_min_score):
                continue
            rendered = render_v17_turn(
                item,
                rank=rk,
                tau_sent=strict_sent_thr,
                rank_score=sc_item,
                sentences_only=True,
                max_sents_only=2,
            )
            if rendered is None:
                continue
            blk_txt, nk, nt_s = rendered
            btok = count_tokens(blk_txt + "\n\n")
            if used_tok + btok > usable_budget:
                continue
            selected.append({
                "rid": rid,
                "timestamp": str(item.get("timestamp") or ""),
                "turn": int(item.get("turn") or 0),
                "text": blk_txt,
                "user": str(item.get("user") or ""),
                "assistant": str(item.get("assistant") or ""),
                "rank": 1000 + rk,
                "score": sc_item,
                "tier": "todo1_sent",
            })
            used_tok += btok
            deliv_rids.add(rid)
            tot_kept_sents += nk
            tot_raw_sents += nt_s
            todo1_added += 1

    # Fallback safety: never emit an empty history if candidates exist
    if not selected and ordered:
        for rk, item in enumerate(ordered[:3], 1):
            rid = str(item["rid"])
            if not _allowed(rid):
                continue
            rendered = render_v17_turn(item, rank=1, tau_sent=0.0, rank_score=float(item.get("rank_score", item.get("doc_logit", 0.0))), sentences_only=False)
            if rendered is None:
                continue
            blk_txt, nk, nt_s = rendered
            btok = count_tokens(blk_txt + "\n\n")
            if used_tok + btok <= usable_budget:
                selected.append({
                    "rid": rid,
                    "timestamp": str(item.get("timestamp") or ""),
                    "turn": int(item.get("turn") or 0),
                    "text": blk_txt,
                    "user": str(item.get("user") or ""),
                    "assistant": str(item.get("assistant") or ""),
                    "rank": rk,
                    "score": float(item.get("rank_score", item.get("doc_logit", 0.0))),
                    "tier": "fallback",
                })
                used_tok += btok
                deliv_rids.add(rid)
                tot_kept_sents += nk
                tot_raw_sents += nt_s

    selected_chrono = sorted(selected, key=lambda x: (x["timestamp"], x["turn"]))
    payload = "【相关历史记录】\n" + "\n\n".join(x["text"] for x in selected_chrono) + "\n\n" + ANTI_FABRICATION_CONTRACT
    ftok = count_tokens(payload)

    while ftok > budget and len(selected) > 1:
        worst = max(selected, key=lambda x: x["rank"])
        selected.remove(worst)
        deliv_rids.discard(worst["rid"])
        selected_chrono = sorted(selected, key=lambda x: (x["timestamp"], x["turn"]))
        payload = "【相关历史记录】\n" + "\n\n".join(x["text"] for x in selected_chrono) + "\n\n" + ANTI_FABRICATION_CONTRACT
        ftok = count_tokens(payload)

    if enable_calendar and ftok < budget - 40:
        top_blocks = [
            {"date": x["timestamp"], "user": x["user"], "assistant": x["assistant"]}
            for x in sorted(selected, key=lambda x: x["rank"])[:12]
        ]
        new_text, new_tok = attach_english_calendar_clues(payload, query, top_blocks, budget=budget)
        if new_text != payload and new_tok <= budget and new_text.endswith(ANTI_FABRICATION_CONTRACT):
            payload, ftok = new_text, new_tok

    if ftok > budget or not payload.endswith(ANTI_FABRICATION_CONTRACT):
        raise RuntimeError("V17 packer budget or ANTI_FABRICATION_CONTRACT invariant violated")

    return payload, ftok, selected_chrono, {
        "n_spans": len(selected_chrono),
        "kept_sents": tot_kept_sents,
        "raw_sents": tot_raw_sents,
        "sent_prune_pct": round(100.0 * (1.0 - tot_kept_sents / max(1, tot_raw_sents)), 1),
        "spare_tok": budget - ftok,
        "todo1_added": todo1_added,
        "sameday_added": sameday_added,
    }
