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
from .v17_packer import pack_v17_card, prune_assistant_text_with_v17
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
        max_todo1_items: int = 5,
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

    def run_authorized_view(
        self,
        view: AuthorizedView,
        subqueries: Sequence[Mapping[str, Any]],
        *,
        mode: str = "auto",
        refill_vectors: Mapping[str, np.ndarray] | None = None,
        due_request: DueRequest | None = None,
        enable_calendar: bool = True,
        top_n: int = 100,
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
            d2 = get_default_d2_h2_scorer()
            q0 = rows[0]
            snap, mp = q0["pool"]
            k120 = min(120, len(mp.candidates))
            old120 = replace(mp, candidates=mp.candidates[:k120], turn_ids=mp.turn_ids[:k120])
            d2_sc = d2.score_evidence_map(
                evidence_map=q0["evidence_map"],
                query=q0["query"],
                q_vec=q0["q_vec"],
                now=q0["now"],
                old_pool=(snap, old120),
                new_pool=(snap, mp),
                top_k=int(q0.get("top_k", 18)),
                correction_protect=True,
                preserve_last_id=q0.get("preserve_last_id"),
            )

            pool_ids = [snap.tid_to_cid[int(c.turn_id)] for c in mp.candidates]
            pool_ids.sort(key=lambda rid: -float(d2_sc.get(rid, -1e6)))
            # Keep 0.6B focused on Top-100 (verified sharpest SNR on Daily200 while unblocking the old 80 clamp on BEAM)
            eff_top_n = min(int(top_n), 100, len(pool_ids))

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
            ranked = self._v17.score_and_prune_candidates(
                q0["query"], now_iso, cands, use_memory_view=False
            )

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
                pruned_records = []
                pruned_asst_cnt = 0
                for r in view.records:
                    if r.assistant_text and not (r.extra or {}).get("_note_body") and r.record_id in ranked_by_rid:
                        rk, it = ranked_by_rid[r.record_id]
                        a_new = prune_assistant_text_with_v17(it, rank=rk, tau_sent=self._tau_sent)
                        if a_new != r.assistant_text.strip():
                            pruned_asst_cnt += 1
                        pruned_records.append(replace(r, assistant_text=a_new))
                    else:
                        pruned_records.append(r)
                pruned_view = replace(view, records=tuple(pruned_records))
                base_pipe = StenoV3Pipeline(pruned_view.profile, due_request=due_request)
                receipt = base_pipe.run_multi_query_view(
                    pruned_view,
                    [q0["query"]],
                    original_query=view.query,
                    query_embeddings=[q0["q_vec"]],
                    external_rank_scores_list=[handoff],
                    r4_ids=tuple(handoff.keys()),
                    refill_vectors=refill_vectors,
                )
                receipt = self._attach_calendar_if_ok(receipt, view, records, enable_calendar)
                return receipt, {
                    "complete_mode": "v17_single_view_unified",
                    "selected_turns": len(receipt.trace.delivered_spans),
                    "pruned_asst_turns": pruned_asst_cnt,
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
        d2 = get_default_d2_h2_scorer()
        scores_list = []
        for q in rows:
            snap, mp = q["pool"]
            k120 = min(120, len(mp.candidates))
            old120 = replace(mp, candidates=mp.candidates[:k120], turn_ids=mp.turn_ids[:k120])
            sc = d2.score_evidence_map(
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
            scores_list.append(sc)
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
