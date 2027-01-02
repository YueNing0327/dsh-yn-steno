"""Steno 3.5.4 + V17 Unified Complete Runtime.

Unifies ALL verified Steno 3.5.4 improvements in one clean, security-preserving entrypoint:
  1. 3.5.4 Non-Reranker Upgrade Suite (`W2_lam78` + `R3` zero-diff incremental cache):
     - Unified 5-Track Recall (`UnifiedRecallIndex`) + R3 incremental caching
     - Scale-Preserving Pre-Cliff Fusion (`w=0.45`) + Doc-QA Pure-Top guard
     - Tail-MMR (`lambda=0.78`) diversity
     - V4 Due Full-Chain protection
  2. V17 Single-View `Qwen3-Reranker-0.6B` + Zero-Benchmark 3-Member Residual Sentence Pruner:
     - View 1 (`main`, native frozen 0.6B) is the default active single GPU pass (pure native `doc_logit` ordering)
     - View 2 (`memory` / reserved 3.6 conditional RSA hook) entry preserved & STRICTLY LOCKED OFF
     - View 3 (`lora`), 40-weight hand-tuned graph diffusion, and legacy fitted block pruner REMOVED
     - Ultra-long sliding-window second pass automatically scores clipped tails (`> 1024` tokens) on top mega-turns
     - Native `StenoV3Pipeline` integration for Notes/Due scenes (100% verbatim User, Notes & V4 Due protection)
     - User TODO #1: Spare-budget matched-sentence-only refill above fusion-score threshold
     - Zero-parameter same-day adjacent short-turn refill when >1,000 spare tokens remain on compact short logs
     - Automatic CPU fallback to `W2_lam78` when no BF16 CUDA GPU is available
  3. Deterministic Zero-LLM English Weekday & Calendar Reference (`v16_calendar`)

Enforces all Steno security invariants: L0 authorization, live revocation re-check, verbatim User preservation,
hard `<= min(4500, total_budget)` visible billing, and exact `ANTI_FABRICATION_CONTRACT` preservation.
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import AuthorizedView, DeliveredSpan, RenderReceipt
from .debiased_reranker import get_default_d2_h2_scorer
from .due_runtime import DueRequest
from .l4_renderer import ANTI_FABRICATION_CONTRACT, count_tokens
from .pipeline import StenoV3Pipeline
from .v16_calendar import attach_english_calendar_clues
from .v17_packer import pack_v17_card, prune_assistant_text_with_v17, render_v17_turn
from .v17_rerank_pruner import DEFAULT_V17_WEIGHTS, StenoV17RerankPruner

COMPLETE_V16_BASE_ENV: dict[str, str] = {
    "STENO_BALANCED_REFILL": "1",
    "STENO_34_ENABLED": "1",
    "STENO_34_L1_MODE": "bijective",
    "STENO_34_P2_MONOTONE": "1",
    "STENO_35_GA_ENABLED": "1",
    "STENO_351_L2_ISOLATE_UNRANKED_NOTES": "1",
    "STENO_351_L2_TAIL_MODE": "hc_mmr",
    "STENO_351_TAIL_MMR_LAMBDA": "0.78",
    "STENO_351_ASSISTANT_GUARD": "residual",
    "STENO_353_LAST1_UNSIGNED_FIX": "1",
    "STENO_351_REFILL_SYNC_TAIL": "0",
    "STENO_351_STAGE1B_ATOMIC_ROLLBACK": "0",
    "STENO_351_READ_RELATED_TARGET": "0",
    "STENO_351_DUE_QUERY_TIEBREAK": "0",
    "STENO_353_NARROW_ENV": "1",
    "STENO_353_REUSE_BM25": "1",
    "STENO_353_DRAFT_BPE": "1",
    "STENO_353_DUE_PREFILTER": "1",
    "STENO_353_STAGE1_BUGFIX": "1",
    "STENO_353_V4_DUE_INDEX": "1",
    "STENO_353_V4_EVENT_BRIDGE": "1",
    "STENO_353_LONG_LAST1_GUARD": "1",
    "STENO_353_NARROW_RECENT_DAILY": "1",
    "STENO_353_M02_TIERED_PACK": "1",
    "STENO_353_SEM_RSA_RERANK": "0",
    "STENO_354_UNIFIED_INDEX": "1",
    "STENO_354_SINGLE_POOL_PRIOR": "0",
    "STENO_354_SINGLE_POOL_REF_K": "0",
    "STENO_354_ADAGRES_CROSS_DAY_EXEMPT": "0",
    "STENO_354_PRECLIFF_FUSION": "1",
    "STENO_354_PRECLIFF_U5_WEIGHT": "0.45",
    "STENO_354_PRECLIFF_NO_CLIFF": "0",
    "STENO_354_PRECLIFF_DOCQA_PURE_TOP": "1",
    "STENO_354_V4_DUE_FULL_CHAIN": "1",
    "STENO_354_L4_CONTRACT_V2": "0",
    "STENO_354_V17_SENT_PRUNER": "1",
    "STENO_354_V17_MEMORY_VIEW": "0",
    "STENO_354_V17_UNIFIED_TODO1": "1",
    "STENO_354_UNIFIED_POOL_240": "1",
    "STENO_354_D2_EMIT_200": "0",
    "STENO_TC_PURE_HEADER": "1",
    "STENO_TC_CLEAN_ASST": "1",
    "STENO_TC_ANTI_PAD": "0",
}


def get_complete_v16_env() -> dict[str, str]:
    """Return a copy of the verified Steno 3.5.4 + V17 unified environment defaults."""
    return dict(COMPLETE_V16_BASE_ENV)


def detect_scene(evidence_map: Mapping[str, Any], candidate_ids: Sequence[str]) -> str:
    """Detect physical turn-length regime for candidate pool sizing & routing:
      - `v17_single_view` : Default clean Single-View 0.6B + 3-Member Residual Sentence Pruner
      - `cpu_w2`          : Ultra-dense mega-doc regime (`mean_asst >= 900` or `mean_turn >= 1200`)
    """
    if not candidate_ids:
        return "v17_single_view"
    asst_lens: list[int] = []
    turn_lens: list[int] = []
    for cid in candidate_ids[:48]:
        ev = evidence_map.get(cid)
        if ev is None:
            continue
        src = getattr(ev, "source", None) or {}
        utts = src.get("utterances") or ()
        u_txt = "\n".join(
            str(u.get("text") or "")
            for u in utts
            if str(u.get("speaker") or "").strip().lower() == "user"
        ).strip()
        a_txt = "\n".join(
            str(u.get("text") or "")
            for u in utts
            if str(u.get("speaker") or "").strip().lower() == "assistant"
        ).strip()
        at = count_tokens(a_txt) if a_txt else 0
        ut = count_tokens(u_txt) if u_txt else 0
        asst_lens.append(at)
        turn_lens.append(ut + at)
    if not asst_lens:
        return "v17_single_view"
    mean_asst = sum(asst_lens) / len(asst_lens)
    mean_turn = sum(turn_lens) / len(turn_lens)
    if mean_asst >= 900.0 or mean_turn >= 1200.0:
        return "cpu_w2"
    return "v17_single_view"


def _compute_conf_boost_fusion(
    pool_ids: Sequence[str],
    d2_sc: Mapping[str, float],
    v17_logits: Mapping[str, float],
    turn_by_rid: Mapping[str, int],
    *,
    rrf_k: float = 20.0,
    alpha: float = 0.85,
    tau_mid: float = 1.0,
) -> tuple[dict[str, float], list[str]]:
    """Scale-invariant, zero-overfit asymmetric confidence-gated fusion of 3.5.4 D2 + 0.6B doc_logit.

    Preserves 3.5.4 D2 multi-signal backbone (temporal / recency / correction / notes / multi-hop):
      - When 0.6B is uncertain or negative (`doc_logit <= 0`), adds 0 (NEVER penalizes D2 anchors).
      - When 0.6B is confident (`doc_logit > 0`), smoothly promotes semantic hits via sigmoid confidence gate.
    """
    d2_order = sorted(pool_ids, key=lambda r: (-float(d2_sc.get(r, -1e6)), int(turn_by_rid.get(r, 0))))
    d2_rank = {r: rk for rk, r in enumerate(d2_order, 1)}
    scored_ids = [r for r in pool_ids if r in v17_logits]
    v17_order = sorted(scored_ids, key=lambda r: (-float(v17_logits[r]), int(turn_by_rid.get(r, 0))))
    v17_rank = {r: rk for rk, r in enumerate(v17_order, 1)}

    fused: dict[str, float] = {}
    for r in pool_ids:
        base_rrf = 1.0 / (rrf_k + d2_rank[r])
        dl = v17_logits.get(r)
        if dl is not None and dl > 0.0:
            conf = 1.0 / (1.0 + math.exp(-(float(dl) - tau_mid)))
            fused[r] = base_rrf + alpha * conf * (1.0 / (rrf_k + v17_rank[r]))
        else:
            fused[r] = base_rrf

    fused_order = sorted(pool_ids, key=lambda r: (-fused[r], int(turn_by_rid.get(r, 0))))
    return fused, fused_order


def _median_sorted(sorted_vals: Sequence[float]) -> float:
    m = len(sorted_vals)
    mid = m // 2
    if m % 2 == 1:
        return float(sorted_vals[mid])
    return 0.5 * (float(sorted_vals[mid - 1]) + float(sorted_vals[mid]))


def compute_lowscore_pool_prominence(sc_by_rid: Mapping[str, float]) -> dict[str, float]:
    """Compute robust within-pool relative prominence for an all-negative score pool.

    Uses tail median (`bg`) starting at `min(18, n // 2)` (compatible with short histories
    such as 15-30 turn chats) and MAD floored at `1.0` (`scale = max(mad, 1.0)`) to avoid
    flat-floor division-by-zero instability.
    """
    vals = sorted((float(v) for v in sc_by_rid.values() if math.isfinite(float(v))), reverse=True)
    n = len(vals)
    if n < 4:
        s1 = vals[0] if vals else float("-inf")
        return {
            "n": float(n),
            "s1": s1,
            "bg": s1,
            "mad": 0.0,
            "scale": 1.0,
            "prom1": 0.0,
            "prom3": 0.0,
            "z1": 0.0,
        }
    tail_start = min(18, n // 2)
    tail_asc = sorted(vals[tail_start:])
    bg = _median_sorted(tail_asc)
    abs_devs = sorted(abs(v - bg) for v in tail_asc)
    mad = _median_sorted(abs_devs)
    scale = max(mad, 1.0)
    s1 = vals[0]
    s3 = sum(vals[:3]) / 3.0
    prom1 = s1 - bg
    prom3 = s3 - bg
    z1 = prom1 / scale
    return {
        "n": float(n),
        "s1": s1,
        "bg": bg,
        "mad": mad,
        "scale": scale,
        "prom1": prom1,
        "prom3": prom3,
        "z1": z1,
    }


def is_lowscore_head_prominent(
    sc_by_rid: Mapping[str, float],
    *,
    min_prom1: float = 3.5,
    min_prom3: float = 3.0,
    min_z1: float = 3.5,
) -> bool:
    """Return True iff an all-negative score pool still shows a clear multi-item head peak above its tail.

    Requires BOTH top-1 prominence (`prom1`, `z1`) and top-3 mean prominence (`prom3`) so a
    single noisy outlier cannot disable the lean 8-slot anti-fabrication cap on flat pools.
    """
    stats = compute_lowscore_pool_prominence(sc_by_rid)
    if stats["n"] < 4:
        return False
    return (
        stats["prom1"] >= min_prom1
        and stats["prom3"] >= min_prom3
        and stats["z1"] >= min_z1
    )


def _map_fused_order_to_d2_scale(
    fused_order: Sequence[str],
    d2_sc: Mapping[str, float],
    *,
    top_k: int = 18,
) -> tuple[dict[str, float], np.ndarray]:
    """Map `fused_order` cleanly onto native D2 score distribution (preserving negative tail & spread).

    Why: Raw RRF scores `1/(20+r)` squash all tail ranks into `[0.007, 0.025]` (strictly positive,
    550x narrower than `floor_score = min - 10`), breaking downstream `_tail_smooth_relevance`,
    `bilingual_temporal` additive boosts, `STENO_TC_ANTI_PAD`, and tail-vs-note budget balance.
    """
    d2_tail = sorted((float(v) for v in d2_sc.values() if float(v) < 50.0), reverse=True)
    if not d2_tail:
        d2_tail = [0.0 - 0.1 * i for i in range(max(1, len(fused_order)))]
    tail_hi = d2_tail[0]
    tail_lo = d2_tail[-1]

    raw_vals: list[float] = []
    for rk, rid in enumerate(fused_order):
        if rk < top_k:
            # Monotonic pre-cliff head value (strictly above tail_hi) for `raw_scores` metadata
            raw_vals.append(tail_hi + 0.5 + 0.05 * (top_k - rk))
        else:
            t_idx = rk - top_k
            if t_idx < len(d2_tail):
                raw_vals.append(d2_tail[t_idx])
            else:
                raw_vals.append(tail_lo - 0.01 * (t_idx - len(d2_tail) + 1))

    raw_arr = np.asarray(raw_vals, dtype=np.float64)
    handoff: dict[str, float] = {
        fused_order[rk]: 100.0 - 0.1 * rk for rk in range(min(top_k, len(fused_order)))
    }
    for idx in range(min(120, len(fused_order))):
        handoff.setdefault(fused_order[idx], float(raw_arr[idx]))
    return handoff, raw_arr


class StenoCompleteV16Engine:
    """Unified Steno 3.5.4 + V17 Complete Engine.

    Supports:
      - `device="cuda"` / `"auto"` with local `Qwen3-Reranker-0.6B` + `sent_pruner_v17_res.pt`
      - `device="cpu_fallback"` (zero GPU required: full 3.5.4 `W2_lam78` + `R3` cache + calendar)
    """

    def __init__(
        self,
        backbone_dir: str | Path | None = None,
        *,
        device: str = "auto",
        pruner_ckpt: str | Path | None = None,
        enable_memory_view: bool = False,
        tau_sent: float = 0.35,
        enable_todo1_sentence_fill: bool = True,
        max_todo1_items: int = 6,
        enable_sameday_neighbor_refill: bool = False,
        enable_sliding_window: bool = True,
        ext_dir: str | Path | None = None,  # kept as ignored kwarg for caller compat
    ) -> None:
        del ext_dir
        if enable_memory_view:
            raise RuntimeError(
                "View 2 (conditional memory / 3.6 RSA view) entry is preserved, "
                "but strictly locked OFF in Steno 3.5.4."
            )
        self.enable_memory_view = False
        self._backbone_dir = Path(backbone_dir) if backbone_dir is not None else None
        self._pruner_ckpt = Path(pruner_ckpt) if pruner_ckpt is not None else DEFAULT_V17_WEIGHTS
        self._tau_sent = float(tau_sent)
        self._enable_todo1 = bool(enable_todo1_sentence_fill)
        self._max_todo1_items = max(0, int(max_todo1_items))
        self._enable_sameday = bool(enable_sameday_neighbor_refill)
        self._enable_sliding = bool(enable_sliding_window)
        self._v17: StenoV17RerankPruner | None = None
        self._device = device

        if device == "auto":
            try:
                import torch
                use_gpu = (
                    self._backbone_dir is not None
                    and self._backbone_dir.is_dir()
                    and self._pruner_ckpt.is_file()
                    and torch.cuda.is_available()
                    and torch.cuda.is_bf16_supported()
                )
                self._device = "cuda" if use_gpu else "cpu_fallback"
            except Exception:
                self._device = "cpu_fallback"

        if self._device in ("cuda", "cpu") and self._backbone_dir is not None:
            self._v17 = StenoV17RerankPruner(
                self._backbone_dir,
                self._pruner_ckpt,
                device=self._device,
                enable_memory_view=False,
                use_cal_rank=False,  # Proven +10 Qs stronger across 6 OOD suites!
                enable_sliding_window=self._enable_sliding,
            )

    @property
    def has_reranker(self) -> bool:
        return self._v17 is not None

    def _attach_calendar_if_ok(
        self,
        receipt: RenderReceipt,
        view: AuthorizedView,
        records: Mapping[str, Any],
        enable_calendar: bool,
    ) -> RenderReceipt:
        if not enable_calendar or not receipt.commit_ok or receipt.commit_reject_reason:
            return receipt
        top_blocks = [
            {
                "date": records[sp.root_id].timestamp,
                "user": records[sp.root_id].user_text,
                "assistant": records[sp.root_id].assistant_text,
            }
            for sp in receipt.trace.delivered_spans[:12]
            if sp.root_id in records
        ]
        budget = min(4500, view.profile.total_budget)
        new_text, new_tok = attach_english_calendar_clues(
            receipt.text, view.query, top_blocks, budget=budget
        )
        if new_text != receipt.text and new_tok <= budget and new_text.endswith(ANTI_FABRICATION_CONTRACT):
            return replace(
                receipt,
                text=new_text,
                final_tokens=new_tok,
                plan=replace(receipt.plan, ledger=replace(receipt.plan.ledger, final_tokens=new_tok)),
            )
        return receipt

    def _attach_todo1_matched_sentences_unified(
        self,
        receipt: RenderReceipt,
        view: AuthorizedView,
        records: Mapping[str, Any],
        fused_order: Sequence[str],
        ranked_by_rid: Mapping[str, tuple[int, Mapping[str, Any]]],
        auth_check: Any,
        *,
        todo1_min_score: float = 1.5,
    ) -> tuple[RenderReceipt, int]:
        """Unified Mainline TODO #1: Attach up to `max_todo1_items` (default 6) verbatim matched-sentence-only
        clues from undelivered high-signal candidates in the 120-item scored pool.

        Enforces all Steno invariants: live L0 auth re-check, hard `<= min(4500, total_budget)`,
        and exact `ANTI_FABRICATION_CONTRACT` suffix preservation.
        """
        import os

        if (
            not self._enable_todo1
            or self._max_todo1_items <= 0
            or os.getenv("STENO_354_V17_UNIFIED_TODO1", "1").strip().lower() in {"0", "false", "off", "no"}
            or not receipt.commit_ok
            or receipt.commit_reject_reason
            or not receipt.text.endswith(ANTI_FABRICATION_CONTRACT)
        ):
            return receipt, 0

        budget = min(4500, int(view.profile.total_budget))
        if budget - int(receipt.final_tokens) < 40:
            return receipt, 0

        delivered_rids = {str(sp.root_id) for sp in receipt.trace.delivered_spans if sp.root_id}
        strict_tau = max(0.30, float(self._tau_sent))
        base_body = receipt.text[: -len(ANTI_FABRICATION_CONTRACT)].rstrip()
        header = "\n\n【补充命中句】\n"

        added_blocks: list[str] = []
        added_spans: list[DeliveredSpan] = []

        for fused_rk, rid in enumerate(fused_order[:120], 1):
            if len(added_blocks) >= self._max_todo1_items:
                break
            if rid in delivered_rids or rid not in ranked_by_rid or not auth_check(rid):
                continue
            _, item = ranked_by_rid[rid]
            dl = float(item.get("doc_logit", -9.0))
            max_p = float(item.get("max_sent_prob") or 0.0)
            if max_p < strict_tau:
                continue
            # Clean dual relevance gate: strong 0.6B hit (>= 1.5) OR Top-36 fused turn with sharp sentence hit
            if not (dl >= float(todo1_min_score) or (fused_rk <= 36 and dl >= 0.0 and max_p >= max(0.40, strict_tau))):
                continue

            rendered = render_v17_turn(
                item,
                rank=fused_rk,
                tau_sent=strict_tau,
                rank_score=dl,
                sentences_only=True,
                max_sents_only=2,
            )
            if rendered is None:
                continue
            blk_txt, _, _ = rendered
            cand_blocks = added_blocks + [blk_txt]
            cand_text = base_body + header + "\n".join(cand_blocks) + "\n\n" + ANTI_FABRICATION_CONTRACT
            cand_tok = count_tokens(cand_text)
            if cand_tok > budget:
                continue

            rec_obj = records[rid]
            added_blocks.append(blk_txt)
            delivered_rids.add(rid)
            added_spans.append(
                DeliveredSpan(
                    item_id=f"todo1:{rid}",
                    channel="dialogue",
                    root_id=rid,
                    source_version=rec_obj.source_version,
                    char_start=0,
                    char_end=0,
                    user_verbatim_intact=True,
                )
            )

        if not added_blocks:
            return receipt, 0

        new_text = base_body + header + "\n".join(added_blocks) + "\n\n" + ANTI_FABRICATION_CONTRACT
        new_tok = count_tokens(new_text)
        if new_tok > budget or not new_text.endswith(ANTI_FABRICATION_CONTRACT):
            return receipt, 0

        # Final L0 re-check right before commit
        for sp in added_spans:
            if not auth_check(sp.root_id):
                raise PermissionError(f"live authorization changed before todo1 commit: {sp.root_id}")

        new_receipt = replace(
            receipt,
            text=new_text,
            final_tokens=new_tok,
            plan=replace(receipt.plan, ledger=replace(receipt.plan.ledger, final_tokens=new_tok)),
            trace=replace(receipt.trace, delivered_spans=(*receipt.trace.delivered_spans, *added_spans)),
        )
        return new_receipt, len(added_blocks)

    def run_authorized_view(
        self,
        view: AuthorizedView,
        subqueries: Sequence[Mapping[str, Any]],
        *,
        mode: str = "auto",
        refill_vectors: Mapping[str, np.ndarray] | None = None,
        due_request: DueRequest | None = None,
        enable_calendar: bool = True,
        top_n: int = 120,
    ) -> tuple[RenderReceipt, dict[str, Any]]:
        """Execute unified Steno 3.5.4 + V17 pipeline on an `AuthorizedView`.

        Modes:
          - `"auto"`            : Uses `v17_single_view` on GPU (or `cpu_w2` fallback without GPU)
          - `"v17_single_view"` : Single-View 0.6B + 3-Member Residual Sentence Pruner + Sliding Window + TODO #1 + Calendar
          - `"cpu_w2"`          : Zero-GPU 3.5.4 `W2_lam78` (`Unified5 + Pre-Cliff + Tail-MMR + Due Full-Chain`) + Calendar
        """
        t0 = time.perf_counter()
        rows = list(subqueries)
        if not rows:
            raise ValueError("subqueries must be non-empty")

        if mode == "short_3view":
            raise RuntimeError(
                "Legacy 3-view / LoRA / 40-weight graph mode has been removed in Steno 3.5.4 V17. "
                "Use mode='auto' or mode='v17_single_view'."
            )

        records = {r.record_id: r for r in view.records}
        # Strict L0 pre-check on live_auth_checker & revoked_ids
        for q in rows:
            snap, mp = q["pool"]
            ids = [snap.tid_to_cid[int(c.turn_id)] for c in mp.candidates]
            if not set(ids) <= set(records):
                raise PermissionError("out-of-scope candidate in pool")
            for key in ids:
                if key in view.revoked_ids:
                    raise PermissionError(f"revoked candidate: {key}")
                if view.live_auth_checker is not None:
                    rec = records[key]
                    if not view.live_auth_checker(key, rec.path, rec.source_version):
                        raise PermissionError(f"withdrawn candidate: {key}")

        def _d2_scores(q):
            d2 = get_default_d2_h2_scorer()
            snap, mp = q["pool"]
            k120 = min(120, len(mp.candidates))
            old120 = replace(mp, candidates=mp.candidates[:k120], turn_ids=mp.turn_ids[:k120])
            return d2.score_evidence_map(
                evidence_map=q["evidence_map"],
                query=q["query"],
                q_vec=q["q_vec"],
                now=q["now"],
                old_pool=(snap, old120),
                new_pool=(snap, mp),
                top_k=int(q.get("top_k", 18)),
                correction_protect=True,
                preserve_last_id=q.get("preserve_last_id"),
            )

        eff_mode = mode
        if eff_mode == "auto":
            if not self.has_reranker:
                eff_mode = "cpu_w2"
            else:
                q0 = rows[0]
                snap0, mp0 = q0["pool"]
                ids0 = [snap0.tid_to_cid[int(c.turn_id)] for c in mp0.candidates]
                eff_mode = detect_scene(q0["evidence_map"], ids0)

        if eff_mode in ("v17_single_view", "v17_pack") and self._v17 is not None:
            q0 = rows[0]
            snap, mp = q0["pool"]
            d2_sc = _d2_scores(q0)
            pool_ids = [snap.tid_to_cid[int(c.turn_id)] for c in mp.candidates]
            pool_ids.sort(key=lambda rid: -float(d2_sc.get(rid, -1e6)))
            # Full 120-candidate 0.6B reranking + sentence-level pruning (aligns 1:1 with D2 emit_cap=120)
            eff_top_n = min(int(top_n), 120, len(pool_ids))

            cands: list[dict[str, Any]] = []
            for rid in pool_ids[:eff_top_n]:
                rec = records[rid]
                cands.append({
                    "rid": rid,
                    "timestamp": rec.timestamp,
                    "user": rec.user_text,
                    "assistant": rec.assistant_text,
                    "text": rec.raw_text,
                    "turn": int((rec.extra or {}).get("turn") or rec.start_line or 0),
                    "session_id": str((rec.extra or {}).get("session_id") or rec.path or ""),
                })

            now_iso = q0["now"].isoformat() if hasattr(q0["now"], "isoformat") else str(q0["now"])
            try:
                ranked = self._v17.score_and_prune_candidates(
                    q0["query"], now_iso, cands, use_memory_view=False
                )
            except RuntimeError as exc:
                if mode != "auto":
                    raise
                # Only the optional GPU pass may degrade; never retry an authorization failure.
                receipt, stats = self.run_authorized_view(
                    view, rows, mode="cpu_w2", refill_vectors=refill_vectors,
                    due_request=due_request, enable_calendar=enable_calendar, top_n=top_n,
                )
                stats["fallback_reason"] = "v18_1_inference:" + type(exc).__name__
                stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                return receipt, stats

            # Live L0 authorization re-check before packing/commit
            def _is_auth(rid: str) -> bool:
                if rid not in records or rid in view.revoked_ids:
                    return False
                if view.live_auth_checker is not None:
                    rec = records[rid]
                    return bool(view.live_auth_checker(rid, rec.path, rec.source_version))
                return True

            for item in ranked:
                if not _is_auth(str(item["rid"])):
                    raise PermissionError("live authorization changed before commit")

            has_notes = any(
                (not r.user_text and not r.assistant_text and bool(r.raw_text))
                or bool((r.extra or {}).get("_note_body"))
                for r in view.records
            )

            # --- Unified Native StenoV3Pipeline + Confidence-Gated 0.6B Fusion + Safe V17 Pruning ---
            # Preserves ALL Steno 3.5.4 invariants & protections (`dynamic_primary_k`, `p2_floor`,
            # `Tail-MMR 0.78`, Write-10 v4 Notes, V4 DueTimeIndex, L0/L3/L4) while fusing 0.6B semantics
            # WITHOUT overwriting D2 temporal/correction/recency anchors and pruning bloated assistants safely.
            sc_by_rid = {str(it["rid"]): float(it["doc_logit"]) for it in ranked}
            turn_by_rid = {
                rid: int((records[rid].extra or {}).get("turn") or records[rid].start_line or idx)
                for idx, rid in enumerate(pool_ids)
            }
            fused_sc, fused_order = _compute_conf_boost_fusion(pool_ids, d2_sc, sc_by_rid, turn_by_rid)

            if eff_mode != "v17_pack":
                import os
                from .r5_d2.features import protect_latest_authorized_in_handoff

                top_k_val = int(q0.get("top_k", 18))
                handoff, raw_arr = _map_fused_order_to_d2_scale(fused_order, d2_sc, top_k=top_k_val)
                if q0.get("preserve_last_id") is not None and q0["preserve_last_id"] in fused_sc:
                    handoff = protect_latest_authorized_in_handoff(
                        handoff,
                        pool_ids=fused_order,
                        raw_scores=raw_arr,
                        authorized_last_id=q0["preserve_last_id"],
                        head_k=top_k_val,
                    )

                fused_rank_by_rid = {rid: rk for rk, rid in enumerate(fused_order, 1)}
                ranked_by_rid = {str(it["rid"]): (fused_rank_by_rid.get(str(it["rid"]), rk), it) for rk, it in enumerate(ranked, 1)}
                unified_todo1_on = (
                    self._enable_todo1
                    and os.getenv("STENO_354_V17_UNIFIED_TODO1", "1").strip().lower() not in {"0", "false", "off", "no"}
                )
                tail_asst_min = 180 if unified_todo1_on else 450
                pruned_records = []
                pruned_asst_cnt = 0
                for r in view.records:
                    if r.assistant_text and not (r.extra or {}).get("_note_body") and r.record_id in ranked_by_rid:
                        rk, it = ranked_by_rid[r.record_id]
                        a_new = prune_assistant_text_with_v17(
                            it, rank=rk, tau_sent=self._tau_sent, tail_min_chars=tail_asst_min
                        )
                        if a_new != r.assistant_text.strip():
                            pruned_asst_cnt += 1
                        pruned_records.append(replace(r, assistant_text=a_new))
                    else:
                        pruned_records.append(r)

                # Relevance-gated anti-stuffing when unified TODO #1 is active:
                # - Low-score pool (max_logit <= -1.5): distinguish truly flat/desert pools from
                #   all-negative pools with a strong within-pool head peak above the tail median:
                #   * Flat/desert pool: cap primary to <= 8, disable dynamic K, block deep-negative refill
                #     (Layer-1 L2 cliff-window fix ensures Top-8 order is preserved without AdaGReS eviction).
                #   * Head-prominent all-negative pool: preserve up to Top-18 primary slots while keeping
                #     dynamic K disabled and the lean low-score refill list (never blindly stuffing 4,500t tail).
                # - Normal pool: only let balanced_refill draw from Top-18 + non-deep-negative turns (>= -2.5),
                #   never blindly stuffing 4,500 tokens with irrelevant tail; any high-signal undelivered hits
                #   are cleanly rescued right after as compact matched-sentence-only blocks (<= 6 items).
                eff_profile = view.profile
                eff_r4_ids: tuple[str, ...] = tuple(handoff.keys())
                lowscore_regime = "normal"
                if unified_todo1_on and sc_by_rid:
                    max_logit = max(sc_by_rid.values())
                    last_id = q0.get("preserve_last_id")
                    if max_logit <= -1.5:
                        head_prominent = is_lowscore_head_prominent(sc_by_rid)
                        low_max_primary = (
                            min(top_k_val, int(eff_profile.max_primary))
                            if head_prominent
                            else min(8, int(eff_profile.max_primary))
                        )
                        lowscore_regime = "lowscore_prominent_18" if head_prominent else "lowscore_flat_8"
                        eff_profile = replace(
                            eff_profile,
                            max_primary=low_max_primary,
                            dynamic_primary_k=False,
                        )
                        desert_r4 = [rid for rid in fused_order[: min(8, len(fused_order))] if rid in handoff]
                        if last_id and last_id in handoff and last_id not in desert_r4:
                            desert_r4.append(last_id)
                        eff_r4_ids = tuple(desert_r4)
                    else:
                        rel_r4 = [
                            rid
                            for rk, rid in enumerate(fused_order[:120], 1)
                            if rid in handoff and (rk <= top_k_val or rid == last_id or sc_by_rid.get(rid, -9.0) >= -2.5)
                        ]
                        if rel_r4:
                            eff_r4_ids = tuple(rel_r4)
                        n_rel = sum(1 for rid in fused_order[:120] if sc_by_rid.get(rid, -9.0) >= -2.5)
                        eff_profile = replace(
                            eff_profile,
                            max_primary_cap=max(top_k_val, min(int(eff_profile.max_primary_cap), n_rel + 12)),
                        )

                pruned_view = replace(view, records=tuple(pruned_records), profile=eff_profile)
                base_pipe = StenoV3Pipeline(pruned_view.profile, due_request=due_request)
                # Keep the primary 0.6B score and every secondary query's D2 votes in one packing pass.
                secondary = [_d2_scores(q) for q in rows[1:]]
                if secondary:
                    eff_r4_ids = tuple(dict.fromkeys((*eff_r4_ids, *(rid for sc in secondary for rid in sc))))
                receipt = base_pipe.run_multi_query_view(
                    pruned_view,
                    [q["query"] for q in rows],
                    original_query=view.query,
                    query_embeddings=[q["q_vec"] for q in rows],
                    external_rank_scores_list=[handoff, *secondary],
                    r4_ids=eff_r4_ids,
                    refill_vectors=refill_vectors,
                )
                receipt, todo1_added = self._attach_todo1_matched_sentences_unified(
                    receipt,
                    view,
                    records,
                    fused_order,
                    ranked_by_rid,
                    _is_auth,
                )
                before_event_calendar = receipt
                receipt = self._attach_calendar_if_ok(receipt, view, records, enable_calendar)
                if os.getenv("STENO_EVENT_RESTORE") == "1":
                    from .event_restore import restore_event_text
                    receipt = restore_event_text(before_event_calendar, receipt, view, fused_order)
                return receipt, {
                    "complete_mode": "v17_single_view_unified",
                    "lowscore_regime": lowscore_regime,
                    "selected_turns": len(receipt.trace.delivered_spans),
                    "pruned_asst_turns": pruned_asst_cnt,
                    "todo1_added": todo1_added,
                    "final_tokens": receipt.final_tokens,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "calendar_enabled": enable_calendar,
                    "fused_top18": fused_order[:18],
                }

            # --- Path B: Clean Standalone V17 Packer (Zero Filler Hacks + Hard-Capped <=5 Matched Sentences) ---
            ranked_fused = [
                {**it, "fusion_score": float(fused_sc.get(str(it["rid"]), 0.0))}
                for it in ranked
            ]
            ranked_fused.sort(key=lambda it: (-float(it["fusion_score"]), int(it.get("turn") or 0)))
            budget = min(4500, view.profile.total_budget)
            payload, final_tok, picked, pstats = pack_v17_card(
                view.query,
                ranked_fused,
                tau_sent=self._tau_sent,
                total_budget=budget,
                enable_todo1_sentence_fill=self._enable_todo1,
                max_todo1_items=self._max_todo1_items,
                auth_check=_is_auth,
                enable_calendar=enable_calendar,
            )

            # Final dynamic L0 authorization check on picked items right before commit
            for item in picked:
                if not _is_auth(str(item["rid"])):
                    raise PermissionError("live authorization changed at commit")

            # Construct verified RenderReceipt envelope via StenoV3Pipeline metadata
            base_pipe = StenoV3Pipeline(view.profile, due_request=due_request)
            base_receipt = base_pipe.run_multi_query_view(
                view,
                [q0["query"]],
                original_query=view.query,
                query_embeddings=[q0["q_vec"]],
                external_rank_scores_list=[d2_sc],
                r4_ids=tuple(d2_sc.keys()),
                refill_vectors=refill_vectors,
            )
            spans: list[DeliveredSpan] = []
            for item in picked:
                rid = str(item["rid"])
                rec = records[rid]
                u_txt = str(item.get("user") or "").strip()
                pos = payload.find(u_txt) if u_txt else -1
                if pos >= 0:
                    c_start, c_end, u_ok = pos, pos + len(u_txt), True
                else:
                    c_start, c_end, u_ok = 0, 0, not bool(u_txt)
                spans.append(
                    DeliveredSpan(
                        item_id=rid,
                        channel="dialogue",
                        root_id=rid,
                        source_version=rec.source_version,
                        char_start=c_start,
                        char_end=c_end,
                        user_verbatim_intact=u_ok,
                    )
                )

            final_receipt = replace(
                base_receipt,
                text=payload,
                final_tokens=final_tok,
                plan=replace(base_receipt.plan, ledger=replace(base_receipt.plan.ledger, final_tokens=final_tok)),
                trace=replace(base_receipt.trace, delivered_spans=tuple(spans)),
            )
            return final_receipt, {
                "complete_mode": "v17_single_view",
                "selected_turns": len(picked),
                "final_tokens": final_tok,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "calendar_enabled": enable_calendar,
                "fused_top18": fused_order[:18],
                **pstats,
            }

        # CPU fallback: Verified 3.5.4 W2_lam78 (Unified5 + D2H2 Pre-Cliff + Tail-MMR 0.78 + Due Full-Chain)
        scores_list = [_d2_scores(q) for q in rows]
        pipe = StenoV3Pipeline(view.profile, due_request=due_request)
        receipt = pipe.run_multi_query_view(
            view,
            [q["query"] for q in rows],
            original_query=view.query,
            query_embeddings=[q["q_vec"] for q in rows],
            external_rank_scores_list=scores_list,
            r4_ids=tuple(dict.fromkeys(k for m in scores_list for k in m)),
            refill_vectors=refill_vectors,
        )
        receipt = self._attach_calendar_if_ok(receipt, view, records, enable_calendar)
        return receipt, {
            "complete_mode": "cpu_w2",
            "final_tokens": receipt.final_tokens,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
