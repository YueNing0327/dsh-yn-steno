"""Steno 3.5.4 + V16 Unified Complete Runtime ("完全体").

Unifies ALL verified improvements in one clean, opt-in, security-preserving entrypoint:
  1. 3.5.4 Non-Reranker Upgrade Suite (`W2_lam78` + `R3` 2.2x zero-diff incremental cache):
     - Unified 5-Track Recall (`UnifiedRecallIndex`) + R3 incremental caching
     - Scale-Preserving Pre-Cliff Fusion (w=0.45) + Doc-QA Pure-Top guard
     - Tail-MMR (`lambda=0.78`) diversity
     - V4 Due Full-Chain protection
  2. V15/V16 Local `Qwen3-Reranker-0.6B` Integration (`extensions/steno15_v16`):
     - Full 3-view (`main` + `memory` + `lora` + `student14_rank`) for short-turn / multi-hop / Chinese / due scenes
     - Fast 1-view (`V4-Top80` + `main` + `student11`, 8x faster & +29 pp sharper at Top-12) for long-assistant dialogues
     - Automatic CPU fallback to `W2_lam78` when no BF16 CUDA GPU is available
  3. V16 Scene-Aware Adaptive Minimal-Sufficient-Set Pruning & Smart Cross-Granularity Assistant Folding
  4. V16 Deterministic Zero-LLM English Weekday & Calendar Reference

Enforces all Steno security invariants: L0 authorization, live revocation re-check, verbatim User preservation,
hard `<= min(4500, total_budget)` visible billing, and exact `ANTI_FABRICATION_CONTRACT` preservation.
"""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import AuthorizedView, DeliveredSpan, PipelineProfile, RenderReceipt
from .due_runtime import DueRequest
from .l0_auth import verify_commit_authorization
from .l4_renderer import ANTI_FABRICATION_CONTRACT, count_tokens
from .pipeline import StenoV3Pipeline
from .v16_calendar import attach_english_calendar_clues
from .v16_pruner import (
    ASST_PAST_TARGET_RX,
    choose_v16_short_drop_ids,
    extract_query_terms,
    fold_assistant_smart_v2,
    select_and_pack_long_assistant,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EXT_STENO15_DIR = REPO_ROOT / "extensions" / "steno15_v16"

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
    "STENO_354_SINGLE_POOL_PRIOR": "1",
    "STENO_354_SINGLE_POOL_REF_K": "0",
    "STENO_354_ADAGRES_CROSS_DAY_EXEMPT": "0",
    "STENO_354_PRECLIFF_FUSION": "1",
    "STENO_354_PRECLIFF_U5_WEIGHT": "0.45",
    "STENO_354_PRECLIFF_NO_CLIFF": "0",
    "STENO_354_PRECLIFF_DOCQA_PURE_TOP": "1",
    "STENO_354_V4_DUE_FULL_CHAIN": "1",
    "STENO_354_L4_CONTRACT_V2": "0",
}


def get_complete_v16_env() -> dict[str, str]:
    """Return a copy of the verified Steno 3.5.4 + V16 unified environment defaults."""
    return dict(COMPLETE_V16_BASE_ENV)


def detect_scene(evidence_map: Mapping[str, Any], candidate_ids: Sequence[str]) -> str:
    """Detect optimal routing regime from candidate turn-length physics:
      - `cpu_w2`       : Mega-DocQA / ultra-long turns exceeding 0.6B's 1024-token window (`mean_asst >= 550` or `mean_turn >= 650`)
      - `long_fast_06b`: Long-assistant conversational dialogues (`85 <= mean_asst < 550` & >=35% turns >=120t)
      - `short_3view`  : Short-turn / multi-hop / Chinese / bilingual dialogues (`mean_asst < 85`)
    """
    if not candidate_ids:
        return "short_3view"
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
        return "short_3view"
    mean_asst = sum(asst_lens) / len(asst_lens)
    mean_turn = sum(turn_lens) / len(turn_lens)
    long_ratio = sum(1 for x in asst_lens if x >= 120) / len(asst_lens)
    if mean_asst >= 550.0 or mean_turn >= 650.0:
        return "cpu_w2"
    if mean_asst >= 85.0 and long_ratio >= 0.35:
        return "long_fast_06b"
    return "short_3view"


class StenoCompleteV16Engine:
    """Unified Steno 3.5.4 + V16 Complete Engine ("完全体").

    Supports:
      - `device="cuda"` with local `Qwen3-Reranker-0.6B` backbone (full 0.6B rerank + V16 pruning + calendar)
      - `device="cpu_fallback"` (zero GPU required: full 3.5.4 `W2_lam78` + `R3` 2x cache + V16 calendar)
    """

    def __init__(
        self,
        backbone_dir: str | Path | None = None,
        *,
        device: str = "auto",
        ext_dir: str | Path | None = None,
    ) -> None:
        self._ext_dir = Path(ext_dir) if ext_dir is not None else EXT_STENO15_DIR
        self._backbone_dir = Path(backbone_dir) if backbone_dir is not None else None
        self._online = None
        self._steno15 = None
        self._device = device

        if device == "auto":
            try:
                import torch
                use_gpu = (
                    self._backbone_dir is not None
                    and self._backbone_dir.is_dir()
                    and torch.cuda.is_available()
                    and torch.cuda.is_bf16_supported()
                )
                self._device = "cuda" if use_gpu else "cpu_fallback"
            except Exception:
                self._device = "cpu_fallback"

        if self._device in ("cuda", "cpu") and self._backbone_dir is not None:
            ext_str = str(self._ext_dir)
            if ext_str not in sys.path:
                sys.path.insert(0, ext_str)
            import steno15  # type: ignore
            from steno15.scorer import Online  # type: ignore

            self._steno15 = steno15
            self._online = Online(self._backbone_dir, device=self._device)

    @property
    def has_reranker(self) -> bool:
        return self._online is not None

    def score_fast_long_06b(
        self,
        *,
        pool: tuple[Any, Any],
        evidence_map: Mapping[str, Any],
        query: str,
        q_vec: np.ndarray,
        now: Any,
        cutoff_turn: int | None = None,
        top_n: int = 80,
        top_k: int = 18,
        preserve_last_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Fast 1-view Qwen3-Reranker-0.6B + Student11 scoring over V4-Top80 (8x faster, +29pp multi-session Top-12).

        Returns `(ranked_top_n, calibrated_handoff)` where `calibrated_handoff` uses Steno's exact
        positive `top_cut` + `protect_latest_authorized_in_handoff` contract for `StenoV3Pipeline`.
        """
        if self._online is None or self._steno15 is None:
            raise RuntimeError("0.6B reranker engine not loaded")
        from steno15 import native_v4, student11_head  # type: ignore
        from steno15.extract135 import extract_native135  # type: ignore
        from .r5_d2.models import top_cut
        from .r5_d2.features import protect_latest_authorized_in_handoff

        snap, mp = pool
        po, ids, x, _ = extract_native135(
            snapshot=snap, mp=mp, evidence_map=evidence_map,
            query=query, q_vec=q_vec, now=now, cutoff_turn=cutoff_turn,
        )
        v4_scores, _, _ = native_v4.predict(self._online._base, x)
        v4_order = sorted(range(len(ids)), key=lambda i: -float(v4_scores[i]))
        top_idx = v4_order[: min(int(top_n), len(v4_order))]

        now_iso = now.isoformat() if hasattr(now, "isoformat") else str(now)
        q_prompt = f"[{now_iso}] {query}"
        pairs: list[tuple[str, str]] = []
        cand_meta: dict[int, tuple[str, str, str, str, int]] = {}
        for i in top_idx:
            cid = ids[i]
            ev = evidence_map[cid]
            src = getattr(ev, "source", None) or {}
            utts = src.get("utterances") or ()
            u = "\n".join(str(r.get("text") or "") for r in utts if str(r.get("speaker") or "").lower() == "user").strip()
            a = "\n".join(str(r.get("text") or "") for r in utts if str(r.get("speaker") or "").lower() == "assistant").strip()
            if not u and not a:
                u = str(getattr(ev, "body", "") or "")
            if u and a:
                role, body = "dialogue", f"User: {u}\nAssistant: {a}"
            elif u:
                role, body = "user", u
            else:
                role, body = "assistant", a
            when = ev.first_time
            ts = when.isoformat() if hasattr(when, "isoformat") else str(when)
            pairs.append((q_prompt, f"[{ts}] {role}: {body}"))
            cand_meta[i] = (u, a, ts, str(src.get("session") or ""), int(src.get("turn") or i))

        with self._online._lock:
            self._online._switch.verify_off()
            h, logit, cut = self._online._encode(pairs)
            rk_log, kp = student11_head.predict(self._online._head, h, logit, cut)

        # Combine 0.6B b_score on Top-N with shifted V4 scores on tail so `top_cut` has all pool candidates cleanly ordered
        b_vals = [0.55 * float(logit[pos]) + 0.45 * float(rk_log[pos]) for pos in range(len(top_idx))]
        min_b = min(b_vals) if b_vals else 0.0
        v4_max = float(np.max(v4_scores)) if len(v4_scores) else 0.0
        combined_raw = np.asarray(v4_scores, dtype=np.float64) - v4_max + (min_b - 2.0)

        out: list[dict[str, Any]] = []
        for pos, i in enumerate(top_idx):
            cid = ids[i]
            u, a, ts, sess, turn_no = cand_meta[i]
            b_sc = b_vals[pos]
            combined_raw[i] = b_sc
            out.append({
                "rid": cid,
                "turn": turn_no,
                "session_id": sess,
                "time": ts,
                "user": u,
                "assistant": a,
                "v4": float(v4_scores[i]),
                "main_logit": float(logit[pos]),
                "main_rank_logits": float(rk_log[pos]),
                "main_kp": float(kp[pos]),
                "main_keep_prob": float(kp[pos]),
                "has06": True,
                "b_score": b_sc,
            })
        out.sort(key=lambda r: (-r["b_score"], r["turn"]))
        handoff = top_cut(po, combined_raw, int(top_k), query=query)
        if preserve_last_id is not None:
            handoff = protect_latest_authorized_in_handoff(
                handoff, pool_ids=ids, raw_scores=combined_raw,
                authorized_last_id=preserve_last_id, head_k=int(top_k),
            )
        return out, handoff

    def run_authorized_view(
        self,
        view: AuthorizedView,
        subqueries: Sequence[Mapping[str, Any]],
        *,
        mode: str = "auto",
        refill_vectors: Mapping[str, np.ndarray] | None = None,
        due_request: DueRequest | None = None,
        enable_calendar: bool = True,
    ) -> tuple[RenderReceipt, dict[str, Any]]:
        """Execute unified Steno 3.5.4 + V16 pipeline on an `AuthorizedView`.

        Modes:
          - `"auto"`         : Detects long-assistant vs short-turn scene automatically (or CPU `W2_lam78` fallback)
          - `"short_3view"`  : Full 3-view 0.6B rerank + `W2` Tail-MMR/Due + V16 Near-Lossless Pruner + `format15` + Calendar
          - `"long_fast_06b"`: Fast 1-view 0.6B rerank (V4-Top80) + Smart Assistant Folding + Native L4 + Calendar
          - `"cpu_w2"`       : Zero-GPU 3.5.4 `W2_lam78` (`Unified5 + Pre-Cliff + Tail-MMR + Due Full-Chain`) + Calendar
        """
        t0 = time.perf_counter()
        rows = list(subqueries)
        if not rows:
            raise ValueError("subqueries must be non-empty")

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

        if eff_mode == "long_fast_06b" and self.has_reranker and len(rows) == 1:
            q0 = rows[0]
            ranked, calibrated_handoff = self.score_fast_long_06b(
                pool=q0["pool"],
                evidence_map=q0["evidence_map"],
                query=q0["query"],
                q_vec=q0["q_vec"],
                now=q0["now"],
                cutoff_turn=q0.get("cutoff_turn"),
                top_n=80,
                top_k=int(q0.get("top_k", 18)),
                preserve_last_id=q0.get("preserve_last_id"),
            )
            # Re-verify live authorization immediately before commit
            if view.live_auth_checker is not None:
                for item in ranked:
                    rec = records[item["rid"]]
                    if item["rid"] in view.revoked_ids or not view.live_auth_checker(item["rid"], rec.path, rec.source_version):
                        raise PermissionError("live authorization changed before commit")

            has_notes = any(
                (not r.user_text and not r.assistant_text and bool(r.raw_text))
                or bool((r.extra or {}).get("_note_body"))
                for r in view.records
            )
            if has_notes or due_request is not None:
                # Notes / Due-aware long-assistant path: fold ONLY bloated Assistant prose (keep 100% verbatim User,
                # 100% Write-10 v4 Notes, and 100% V4 Due Full-Chain inside native StenoV3Pipeline!)
                rank_by_rid = {str(x["rid"]): idx for idx, x in enumerate(ranked, 1)}
                qt_set = extract_query_terms(view.query)
                is_asst_q = bool(ASST_PAST_TARGET_RX.search(view.query))
                folded_records = []
                for r in view.records:
                    if r.assistant_text and not (r.extra or {}).get("_note_body"):
                        rk = rank_by_rid.get(r.record_id, 999)
                        a_new = fold_assistant_smart_v2(
                            r.assistant_text,
                            r.user_text,
                            qt_set,
                            is_asst_query=is_asst_q,
                            rank=rk,
                        )
                        folded_records.append(replace(r, assistant_text=a_new))
                    else:
                        folded_records.append(r)
                folded_view = replace(view, records=tuple(folded_records))
                base_pipe = StenoV3Pipeline(folded_view.profile, due_request=due_request)
                receipt = base_pipe.run_multi_query_view(
                    folded_view,
                    [q0["query"]],
                    original_query=view.query,
                    query_embeddings=[q0["q_vec"]],
                    external_rank_scores_list=[calibrated_handoff],
                    r4_ids=tuple(calibrated_handoff.keys()),
                    refill_vectors=refill_vectors,
                )
                if enable_calendar and receipt.commit_ok and not receipt.commit_reject_reason:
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
                        receipt = replace(
                            receipt,
                            text=new_text,
                            final_tokens=new_tok,
                            plan=replace(receipt.plan, ledger=replace(receipt.plan.ledger, final_tokens=new_tok)),
                        )
                return receipt, {
                    "mode": "long_fast_06b_notes_due",
                    "selected_turns": len(receipt.trace.delivered_spans),
                    "final_tokens": receipt.final_tokens,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "calendar_enabled": enable_calendar,
                }

            budget = min(4500, view.profile.total_budget)
            payload, final_tok, picked = select_and_pack_long_assistant(
                view.query,
                ranked,
                total_budget=budget,
                add_calendar=enable_calendar,
            )
            if final_tok > budget or not payload.endswith(ANTI_FABRICATION_CONTRACT):
                raise RuntimeError("long_fast_06b budget or contract invariant violated")

            # Build a lightweight verified receipt via StenoV3Pipeline envelope (single delivery!)
            base_pipe = StenoV3Pipeline(view.profile, due_request=due_request)
            receipt = base_pipe.run_multi_query_view(
                view,
                [q0["query"]],
                original_query=view.query,
                query_embeddings=[q0["q_vec"]],
                external_rank_scores_list=[calibrated_handoff],
                r4_ids=tuple(calibrated_handoff.keys()),
                refill_vectors=refill_vectors,
            )
            # Final dynamic auth check on picked items
            picked_rids = {x["rid"] for x in picked}
            for rid in picked_rids:
                rec = records[rid]
                if rid in view.revoked_ids:
                    raise PermissionError("revoked item at commit")
                if view.live_auth_checker is not None and not view.live_auth_checker(rid, rec.path, rec.source_version):
                    raise PermissionError("live authorization changed at commit")

            # Build accurate delivered spans matching chronologically rendered `picked` items
            ordered_picked = sorted(picked, key=lambda x: (str(x.get("time") or ""), int(x.get("turn") or 0)))
            spans: list[DeliveredSpan] = []
            for item in ordered_picked:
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
                receipt,
                text=payload,
                final_tokens=final_tok,
                plan=replace(receipt.plan, ledger=replace(receipt.plan.ledger, final_tokens=final_tok)),
                trace=replace(receipt.trace, delivered_spans=tuple(spans)),
            )
            stats = {
                "mode": "long_fast_06b",
                "selected_turns": len(picked),
                "final_tokens": final_tok,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "calendar_enabled": enable_calendar,
            }
            return final_receipt, stats

        if eff_mode == "short_3view" and self.has_reranker:
            from steno15.bridge import run_view  # type: ignore

            prev_refill = os.environ.get("STENO_BALANCED_REFILL")
            os.environ["STENO_BALANCED_REFILL"] = "1"
            try:
                receipt, stats = run_view(
                    self._online,
                    view,
                    rows,
                    mode="v16_champ",
                    compact=True,
                    refill_vectors=refill_vectors,
                    due_request=due_request,
                )
            finally:
                if prev_refill is None:
                    os.environ.pop("STENO_BALANCED_REFILL", None)
                else:
                    os.environ["STENO_BALANCED_REFILL"] = prev_refill

            if enable_calendar and receipt.commit_ok and not receipt.commit_reject_reason:
                # Extract top surviving block metadata for deterministic English calendar reference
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
                    receipt = replace(
                        receipt,
                        text=new_text,
                        final_tokens=new_tok,
                        plan=replace(receipt.plan, ledger=replace(receipt.plan.ledger, final_tokens=new_tok)),
                    )
            stats["complete_mode"] = "short_3view"
            stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return receipt, stats

        # CPU fallback: Verified 3.5.4 W2_lam78 (Unified5 + D2H2 Pre-Cliff + Tail-MMR 0.78 + Due Full-Chain)
        from .debiased_reranker import get_default_d2_h2_scorer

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
        if enable_calendar and receipt.commit_ok and not receipt.commit_reject_reason:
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
                receipt = replace(
                    receipt,
                    text=new_text,
                    final_tokens=new_tok,
                    plan=replace(receipt.plan, ledger=replace(receipt.plan.ledger, final_tokens=new_tok)),
                )
        return receipt, {
            "complete_mode": "cpu_w2",
            "final_tokens": receipt.final_tokens,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
