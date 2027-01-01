"""Self-contained CPU/GPU inference scorer for Steno 3.5.0 R5 D2_H2 (205-d).

Guarantees:
- Strict lazy PyTorch import (importing this module never fails in no-torch environments).
- Verifies exact SHA-256 of ALL 4 bundled `.pt` weight files (`prior.pt`, `delta.pt`,
  `full.pt`, `d2_h2.pt`) on load; fails closed on any corruption or mismatch.
- Zero hardcoded external paths; 100% self-contained inside `reme.twinwake.steno_v3.r5_d2`.
- Bit-exact numerical parity with the sealed `pilot_d2/d2_scorer.py` reference.
"""
from __future__ import annotations

from ..diagnostic_events import trace_scores

from collections.abc import Mapping
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
from time import perf_counter
from typing import Any

import numpy as np

from ...nextgen_v12 import _reranker_features as rf
from ...nextgen_v12 import v12_bridge
from ...nextgen_v12._p0b1_tracks import (
    ENV_FIX4_LEX_GRAPH,
    ENV_FRONTIER_ENABLED,
    ENV_FRONTIER_RECENCY_K,
    ENV_GA_ENABLED,
    ENV_MV_SEG_BOOST,
    ENV_MV_SIDECAR_PATH,
    ENV_P0B1_ENABLED,
    ENV_RC2_ENABLED,
    adaptive_pool_size,
    steno_35_mode_override,
)
from ...nextgen_v12._recall_utils import _resolve_steno_35_env
from ...nextgen_v12.multipath_recall import MultiPathConfig, parse_exact_utc_ns
from ...nextgen_v12.unified_recall import UnifiedRecallConfig, is_unified_index_enabled
from .features import (
    CLIENT_K,
    D2_WIDTH,
    DELTA_SCHEMA,
    DIRECT,
    EMBED_DIM,
    MV13,
    PAIR_VERSION,
    PRIOR_SCHEMA,
    RC1_EXTRA,
    RC1_SCHEMA,
    REAL_DIM,
    REAL_TAG,
    REGULAR,
    ROUTE_NAMES,
    Pool,
    QueryFeatureCache,
    _REAL_BASE,
    bind_rc1,
    hash_items,
    project_rc2_result,
    protect_latest_authorized_in_handoff,
    require,
    routes_matrix,
    split_rc1_result,
    strip_new,
    verify_pool_pair,
)
from .models import (
    _import_torch,
    align_prior_to_r5,
    assemble,
    background_scores,
    build_delta_head,
    build_group_head,
    build_positive_head,
    build_rank_net,
    build_residual_head,
    capture,
    pool_zscore,
    projected_rc1,
    sides,
    top_cut,
)
from .sem_rsa import (
    apply_sem_rsa_rerank,
    is_evidence_pool_assistant_heavy_doc_qa,
    sem_rsa_rerank_enabled,
)
from .weights import (
    DELTA_SHA256,
    FULL_SHA256,
    PRIOR_SHA256,
    resolve_weights_dir,
    verify_prior_weight,
    verify_weights_dir,
)

ENV_SINGLE_POOL_PRIOR = "STENO_354_SINGLE_POOL_PRIOR"
ENV_SINGLE_POOL_REF_K = "STENO_354_SINGLE_POOL_REF_K"
_TRUTHY_ENV = frozenset({"1", "true", "on", "yes"})


def is_single_pool_prior_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True iff `STENO_354_SINGLE_POOL_PRIOR` is explicitly enabled (default False)."""
    src = _resolve_steno_35_env(env)
    return str(src.get(ENV_SINGLE_POOL_PRIOR, "0")).strip().lower() in _TRUTHY_ENV


def get_single_pool_ref_k(env: Mapping[str, str] | None = None) -> int:
    """Resolve `STENO_354_SINGLE_POOL_REF_K` (default 0 = Arm B0 full-pool stats; 120 = Arm B1 slice)."""
    src = _resolve_steno_35_env(env)
    raw = src.get(ENV_SINGLE_POOL_REF_K)
    if raw is None or not str(raw).strip():
        return 0
    try:
        return max(0, min(240, int(str(raw).strip())))
    except ValueError:
        return 0

_BASELINE_341_OVERRIDE: dict[str, str] = {
    ENV_GA_ENABLED: "0",
    ENV_RC2_ENABLED: "0",
    ENV_FRONTIER_ENABLED: "0",
    ENV_P0B1_ENABLED: "0",
    ENV_FIX4_LEX_GRAPH: "0",
    ENV_MV_SEG_BOOST: "0",
    ENV_MV_SIDECAR_PATH: "",
}

_RC2_CLEAN_OVERRIDE: dict[str, str] = {
    ENV_RC2_ENABLED: "1",
    ENV_FIX4_LEX_GRAPH: "",
    ENV_FRONTIER_RECENCY_K: "2",
    ENV_MV_SEG_BOOST: "0",
    ENV_MV_SIDECAR_PATH: "",
}

_D2_CACHE_LOCK = threading.Lock()
_D2_SCORER_CACHE: dict[Path, "D2H2Scorer"] = {}
_SINGLE_POOL_CACHE_LOCK = threading.Lock()
_SINGLE_POOL_SCORER_CACHE: dict[tuple[Path, int], "SinglePoolPriorScorer"] = {}


def _all_finite(module) -> bool:
    torch, _nn = _import_torch()
    return all(bool(torch.isfinite(t).all()) for t in module.state_dict().values())


class D2H2Scorer:
    """Pure-PyTorch 205-d R5 D2_H2 reranker with fail-closed SHA-256 weight verification."""

    def __init__(self, weights_dir: str | Path | None = None) -> None:
        torch, _nn = _import_torch()
        self.weights_dir = resolve_weights_dir(weights_dir).resolve()
        # Fail-closed SHA-256 verification of ALL 4 bundled .pt weights on load
        self.weight_digests = verify_weights_dir(self.weights_dir)

        # 1. Load prior.pt (RankNet + GroupHead + PositiveHead)
        prior_rec = torch.load(self.weights_dir / "prior.pt", map_location="cpu", weights_only=True)
        require(
            prior_rec.get("schema") == PRIOR_SCHEMA
            and tuple(prior_rec["features"]) == REGULAR
            and prior_rec["edges"] == PAIR_VERSION
            and prior_rec["real_tag"] == REAL_TAG,
            "unsupported prior.pt checkpoint",
        )
        self.net = build_rank_net().eval()
        self.group_head = build_group_head().eval()
        self.relevance = build_positive_head().eval()
        for mod, key in ((self.net, "backbone"), (self.group_head, "head"), (self.relevance, "positive")):
            mod.load_state_dict(prior_rec[key], strict=True)
            require(_all_finite(mod), f"nonfinite prior.pt parameters in {key}")
        self.kind = str(prior_rec["kind"])
        self.strength = float(prior_rec["strength"])
        require(self.kind in ("positive", "protected", "sparse") and 0.0 < self.strength <= 3.0, "invalid calibration")

        # 2. Load delta.pt (341-b1-delta-v1 DeltaHead)
        delta_rec = torch.load(self.weights_dir / "delta.pt", map_location="cpu", weights_only=True)
        require(
            delta_rec["schema"] == DELTA_SCHEMA
            and delta_rec["parent"] == PRIOR_SHA256
            and tuple(delta_rec["routes"]) == ROUTE_NAMES
            and bool(delta_rec["use_new_routes"]),
            "wrong delta.pt contract",
        )
        self.delta_head = build_delta_head().eval()
        self.delta_head.load_state_dict(delta_rec["state"], strict=True)
        require(_all_finite(self.delta_head), "nonfinite delta.pt parameters")

        # 3. Validate full.pt (RC1 full parent checkpoint integrity)
        full_rec = torch.load(self.weights_dir / "full.pt", map_location="cpu", weights_only=True)
        require(
            full_rec["schema"] == RC1_SCHEMA
            and full_rec["mode"] == "full"
            and full_rec["parent"] == DELTA_SHA256
            and tuple(full_rec["names"]) == RC1_EXTRA,
            "wrong full.pt contract",
        )
        require(
            all(bool(torch.isfinite(t).all()) for t in full_rec["state"].values()),
            "nonfinite full.pt parameters",
        )

        # 4. Load d2_h2.pt (205-d residual head)
        d2_rec = torch.load(self.weights_dir / "d2_h2.pt", map_location="cpu", weights_only=True)
        self.variant = str(d2_rec["variant"])
        self.amp = float(d2_rec["amp"])
        self.prior_alpha = float(d2_rec.get("prior_alpha", 0.0))
        self.width = int(d2_rec["width"])
        require(
            self.variant == "D2_H2"
            and self.width == D2_WIDTH
            and d2_rec.get("parent") == FULL_SHA256,
            "wrong d2_h2.pt contract",
        )
        self.head = build_residual_head(self.width).eval()
        self.head.load_state_dict(d2_rec["state"], strict=True)
        require(_all_finite(self.head), "nonfinite d2_h2.pt parameters")

        self.weight = self.weight_digests["d2_h2.pt"]
        self.model_version = f"rc2-{self.variant}-{self.weight[:12]}"

    def _extract_pool(
        self,
        pair: tuple[Any, Any],
        evidence_map: Mapping[str, Any],
        query: str,
        q_vec: Any,
        now: datetime,
        wide: bool,
        *,
        cache: QueryFeatureCache | None = None,
    ) -> tuple[Pool | None, np.ndarray | None, np.ndarray, np.ndarray]:
        snapshot, result = pair
        legacy = strip_new(result) if wide else result
        rows = rf.build_reranker_candidates(legacy, None, legacy.elig_global_indices)
        keys = [snapshot.tid_to_cid[int(c["tid"])] for c in rows]
        require(
            len(set(keys)) == len(keys) == len(result.candidates) <= 240 and all(k in evidence_map for k in keys),
            "wrong pool",
        )
        if not keys:
            return (
                None,
                np.empty((0, REAL_DIM), np.float32),
                np.empty(0, np.float32),
                np.empty((0, len(ROUTE_NAMES)), np.float32),
            )
        joint, _ = rf.extract_joint_pool_features(
            query,
            rows,
            legacy.visible_idfs,
            len(legacy.elig_global_indices),
            feature_names=rf.FEATURE_NAMES_V3_FULL,
        )
        vecs = np.asarray(snapshot.mp_index.turn_vecs) if snapshot.has_dense_vecs else None
        pool = Pool(rows, keys, vecs, joint)
        prior, features = capture(self.net, self.group_head, pool, evidence_map, query, q_vec, now, cache=cache)
        return (
            pool,
            None if features is None else features[0].numpy(),
            prior[0].numpy(),
            routes_matrix(result, rows, wide),
        )

    @staticmethod
    def _build_dual_pools(
        evidence_map: Mapping[str, Any],
        query: str,
        q_vec: Any,
        now: datetime,
    ) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
        """Thread-safely construct `(old_pool_341, new_pool_rc2)` using ContextVar mode overrides."""
        with steno_35_mode_override(_BASELINE_341_OVERRIDE):
            snap_old, eff_q_old, now_str_old, _ = v12_bridge._get_or_build_v12_snapshot(
                evidence_map, now=now, q_vec=q_vec
            )
            mp_old = snap_old.mp_index.retrieve(
                query, eff_q_old, now_str_old, cfg=MultiPathConfig.for_pool(120)
            )
        with steno_35_mode_override(_RC2_CLEAN_OVERRIDE):
            snap_new, eff_q_new, now_str_new, _ = v12_bridge._get_or_build_v12_snapshot(
                evidence_map, now=now, q_vec=q_vec
            )
            cap = adaptive_pool_size(len(evidence_map))
            mp_new = snap_new.mp_index.retrieve(
                query,
                eff_q_new,
                now_str_new,
                cfg=MultiPathConfig.for_pool(cap),
                intent_hints=(),
                mv_seg_boost=False,
            )
        return (snap_old, mp_old), (snap_new, mp_new)

    def score_evidence_map(
        self,
        *,
        evidence_map: Mapping[str, Any],
        query: str,
        q_vec: Any,
        now: datetime | None = None,
        old_pool: tuple[Any, Any] | None = None,
        new_pool: tuple[Any, Any] | None = None,
        sidecar: Any = None,
        top_k: int = CLIENT_K,
        correction_protect: bool = True,
        trace: dict[str, Any] | None = None,
        preserve_last_id: str | None = None,
    ) -> dict[str, float]:
        torch, _nn = _import_torch()
        with torch.inference_mode():
            t0 = perf_counter()
            require(correction_protect and 0 < top_k <= 120, "invalid correction")
            require(sidecar is None, "no sidecar")
            if not evidence_map or not isinstance(query, str) or not query.strip():
                return {}
            eff_now = now if isinstance(now, datetime) else datetime.now(timezone.utc)
            if old_pool is None or new_pool is None:
                auto_old, auto_new = self._build_dual_pools(evidence_map, query, q_vec, eff_now)
                if old_pool is None:
                    old_pool = auto_old
                if new_pool is None:
                    new_pool = auto_new

            snapshot, mp = new_pool
            legacy, session = project_rc2_result(mp)
            signature = verify_pool_pair(old_pool, new_pool, eff_now, evidence_map, q_vec, legacy)
            extra_pool, extra = split_rc1_result(legacy)
            rc_sig = bind_rc1(snapshot, legacy, extra)
            if not mp.candidates:
                if trace is not None:
                    trace.update(
                        pool_ids=[],
                        raw=[],
                        dense=True,
                        emitted_count=0,
                        mode=self.variant,
                        arm=self.variant,
                        model=self.model_version,
                        rank_sha=signature,
                        pool_sha=signature,
                        sidecar_sha=rc_sig,
                        mv_present=0,
                        sidecar=False,
                        inference_ms=(perf_counter() - t0) * 1e3,
                    )
                return {}

            mv = np.zeros((len(session), len(MV13)), np.float32)
            shared_cache = QueryFeatureCache(query)

            def encode(pair: tuple[Any, Any], wide: bool):
                pool, x, b, r = self._extract_pool(
                    pair, evidence_map, query, q_vec, eff_now, wide, cache=shared_cache
                )
                require(pool is not None and x is not None, "no dense path")
                f, p, side = [torch.from_numpy(v)[None] for v in (x, b, r)]
                return pool, (f, background_scores(self.relevance, self.strength, self.kind, f, p), side)

            current, rows = encode((snapshot, extra_pool), True)
            original, values = encode(old_pool, False)
            require(
                current.ids == [snapshot.tid_to_cid[int(c.turn_id)] for c in mp.candidates],
                "changed sequence",
            )
            old_map = {key: i for i, key in enumerate(original.ids)}
            matching = torch.tensor([[old_map.get(k, -1) for k in current.ids]], dtype=torch.long)

            seed_131, anchor = assemble(self.relevance, rows, values, matching)
            reference = anchor + self.delta_head(seed_131)
            extra_t = torch.from_numpy(extra)[None]
            rc1_side = projected_rc1(extra_t, "full")
            base_177 = torch.cat((seed_131, rc1_side), -1)

            sess_t = torch.from_numpy(session)[None]
            mv_t = torch.from_numpy(mv)[None]
            valid = reference > -100.0
            side12 = sides(sess_t, mv_t, valid, False)

            # Build exact 16-d D2 query-relative provenance & prior alignment features
            num12 = extra_t[..., :12].clone()
            num12[..., 0] = -torch.log1p(num12[..., 0].clamp_min(0.0))
            num12[..., 1] = -torch.log1p(num12[..., 1].clamp_min(0.0))
            z14 = pool_zscore(torch.cat((num12, sess_t[..., :2]), dim=-1), valid)

            x_raw = rows[0]  # (1, N, 78)
            prior_aligned = align_prior_to_r5(x_raw[..., -6], reference, valid)
            r5_minus_prior = ((reference - prior_aligned) * valid.float()).clamp(-4.0, 4.0).unsqueeze(-1)
            old_member = (matching >= 0).float()
            ortho_z = z14[..., [3, 6, 7, 8, 11, 13]].clamp_min(0.0).mean(dim=-1, keepdim=True)
            novel_x_rc2 = (((old_member < 0.5).float() * valid.float()).unsqueeze(-1) * ortho_z).clamp(0.0, 4.0)

            feats_205 = torch.cat((base_177, side12, z14, r5_minus_prior, novel_x_rc2), dim=-1)
            if self.prior_alpha > 0.0:
                base_anchor = torch.where(
                    old_member > 0.5,
                    (1.0 - self.prior_alpha) * reference + self.prior_alpha * prior_aligned,
                    reference,
                )
            else:
                base_anchor = reference

            raw_t = base_anchor + self.amp * self.head(feats_205).squeeze(-1).tanh() * valid
            raw = raw_t[0].numpy().astype(np.float64)
            require(bool(np.isfinite(raw).all()) and float(np.max(np.abs(raw))) < 80.0, "invalid score")

            # Opt-in 3.5.4 Switch S1 for Unified5 + D2H2Scorer: scale-preserving pre-cliff fusion
            if (
                len(raw) >= 2
                and os.getenv("STENO_354_PRECLIFF_FUSION", "0").strip().lower() in {"1", "true", "yes", "on"}
            ):
                raw_w = os.getenv("STENO_354_PRECLIFF_U5_WEIGHT", "0.35").strip()
                try:
                    u5_w = max(0.0, min(1.0, float(raw_w)))
                except ValueError:
                    u5_w = 0.35
                u5_by_tid = {
                    int(c.turn_id): float(c.features.get("fusion_score", 0.0))
                    for c in mp.candidates
                    if "fusion_score" in c.features
                }
                if len(u5_by_tid) == len(current.candidates):
                    u5_arr = np.asarray(
                        [u5_by_tid[int(c["tid"])] for c in current.candidates],
                        dtype=np.float64,
                    )
                    mu_d = float(np.mean(raw))
                    sd_d = float(np.std(raw))
                    sd_u = float(np.std(u5_arr))
                    if sd_d > 1e-9 and sd_u > 1e-9:
                        z_d = np.clip((raw - mu_d) / sd_d, -4.5, 4.5)
                        z_u = np.clip((u5_arr - float(np.mean(u5_arr))) / sd_u, -4.5, 4.5)
                        raw = np.clip(mu_d + sd_d * ((1.0 - u5_w) * z_d + u5_w * z_u), -79.0, 79.0)

            sem_rsa_meta: dict[str, Any] | None = None
            if sem_rsa_rerank_enabled():
                raw, sem_rsa_meta = apply_sem_rsa_rerank(
                    raw,
                    current.ids,
                    current.candidates,
                    current.vectors,
                    q_vec,
                    evidence_map,
                )
                require(bool(np.isfinite(raw).all()) and float(np.max(np.abs(raw))) < 80.0, "invalid sem_rsa score")

            skip_topcut_docqa = False
            if (
                len(raw) >= 2
                and os.getenv("STENO_354_PRECLIFF_DOCQA_PURE_TOP", "0").strip().lower() in _TRUTHY_ENV
            ):
                raw_ord_ids = [
                    current.ids[i]
                    for i in sorted(
                        range(len(current.ids)),
                        key=lambda i: (-float(raw[i]), int(current.candidates[i]["tid"])),
                    )
                ]
                skip_topcut_docqa = is_evidence_pool_assistant_heavy_doc_qa(evidence_map, raw_ord_ids)

            emit_cap = 200 if os.getenv("STENO_354_D2_EMIT_200", "0").strip().lower() in _TRUTHY_ENV else 120
            if skip_topcut_docqa:
                order_dq = sorted(
                    range(len(current.ids)),
                    key=lambda i: (-float(raw[i]), int(current.candidates[i]["tid"])),
                )[:emit_cap]
                scores = {current.ids[i]: float(raw[i]) for i in order_dq}
            else:
                scores = top_cut(current, raw, top_k, query=query, emit_cap=emit_cap)
            require(set(scores) <= set(current.ids) and len(scores) == min(len(current.ids), emit_cap), "scope")

            if preserve_last_id is not None:
                scores = protect_latest_authorized_in_handoff(
                    scores,
                    pool_ids=current.ids,
                    raw_scores=raw,
                    authorized_last_id=preserve_last_id,
                    head_k=top_k,
                )

            if trace is not None:
                trace.update(
                    model=self.model_version,
                    weight_sha=self.weight,
                    mode=self.variant,
                    arm=self.variant,
                    pool_ids=list(current.ids),
                    raw=raw.tolist(),
                    dense=True,
                    emitted_count=len(scores),
                    ref_raw=reference[0].numpy().tolist(),
                    sidecar=False,
                    sidecar_sha=rc_sig,
                    pool_sha=signature,
                    rank_sha=hash_items((signature, raw.tolist())),
                    mv_sha=None,
                    mv_present=0,
                    mv_finite=[0] * 5,
                    inference_ms=(perf_counter() - t0) * 1000.0,
                )
                if sem_rsa_meta is not None:
                    trace["sem_rsa"] = sem_rsa_meta
            trace_scores(current.ids, scores)
            return scores


def get_default_d2_h2_scorer(weights_dir: str | Path | None = None) -> D2H2Scorer:
    """Return a process-wide cached `D2H2Scorer` for the bundled `r5_d2` weights."""
    resolved = resolve_weights_dir(weights_dir).resolve()
    with _D2_CACHE_LOCK:
        scorer = _D2_SCORER_CACHE.get(resolved)
        if scorer is None:
            scorer = D2H2Scorer(resolved)
            _D2_SCORER_CACHE[resolved] = scorer
        return scorer


def reset_d2_h2_scorer_cache() -> None:
    """Clear the cached `D2H2Scorer` instances (useful for tests)."""
    with _D2_CACHE_LOCK:
        _D2_SCORER_CACHE.clear()


def _verify_single_pool_and_hash(
    pair: tuple[Any, Any],
    now: datetime,
    evidence_map: Mapping[str, Any],
    q_vec: Any,
    *,
    cutoff_turn: int | None = None,
) -> str:
    snapshot, mp = pair
    stamp = parse_exact_utc_ns(v12_bridge._format_utc_iso(now))
    require(stamp is not None and mp.effective_now_ns == stamp, "wrong clock")
    require(
        bool(
            snapshot.has_dense_vecs
            and q_vec is not None
            and len(q_vec) == EMBED_DIM
            and np.isfinite(q_vec).all()
        ),
        "requires authorized 1024-d query",
    )
    if cutoff_turn is None:
        require(
            len(evidence_map) == len(mp.elig_global_indices)
            and set(snapshot.tid_to_cid.values()) == set(evidence_map),
            "unverified evidence scope",
        )
    else:
        require(
            len(mp.elig_global_indices) <= len(evidence_map)
            and set(snapshot.tid_to_cid.values()) == set(evidence_map),
            "unverified evidence scope",
        )
    require(len(set(mp.turn_ids)) == len(mp.candidates), "duplicate candidates")
    for c in mp.candidates:
        require(
            bool(
                c.content_fingerprint
                and c.global_turn_idx == mp.elig_global_indices[c.visible_local_idx]
                and snapshot.tid_to_cid[int(c.turn_id)] in evidence_map
            ),
            "invalid provenance",
        )

    def _cand_key(c: Any) -> tuple[Any, ...]:
        return (
            int(c.turn_id),
            snapshot.tid_to_cid[int(c.turn_id)],
            c.content_fingerprint,
            c.global_turn_idx,
            c.entry_source,
            tuple(c.sources),
            {k: float(v) for k, v in c.features.items() if not k.startswith("mv_")},
        )

    return hash_items((stamp, tuple(mp.elig_global_indices), [_cand_key(c) for c in mp.candidates]))


class SinglePoolPriorScorer:
    """Single-pool frozen `prior.pt` adapter with `ref_stat_k=120` slice normalization.

    Guarantees (RFC v2 P0-4 & Deliverable 3):
      - Explicitly anchors `b_i^{prior} == background_scores(self.relevance, self.strength, self.kind, f, base)`.
      - Eliminates `@120 -> @240` pool distribution shift via `ref_stat_k=120` reference slicing.
      - Supports Arm B (`pool_mode="rc2"` single RC2 pool) and Arm C (`pool_mode="unified5"`
        Unified 5-Track single pool), NEVER running dual-pool 3.4.1 build.
      - Strictly records `requested_model / executed_model / fallback_reason / feature_schema_hash / pool_hash`
        in `trace` and NEVER silently falls back to R4.
    """

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        *,
        ref_stat_k: int | None = None,
    ) -> None:
        torch, _nn = _import_torch()
        self.weights_dir = resolve_weights_dir(weights_dir).resolve()
        self.prior_sha = verify_prior_weight(self.weights_dir)
        eff_init_k = get_single_pool_ref_k() if ref_stat_k is None else int(ref_stat_k)
        self.ref_stat_k = max(0, eff_init_k)

        prior_rec = torch.load(self.weights_dir / "prior.pt", map_location="cpu", weights_only=True)
        require(
            prior_rec.get("schema") == PRIOR_SCHEMA
            and tuple(prior_rec["features"]) == REGULAR
            and prior_rec["edges"] == PAIR_VERSION
            and prior_rec["real_tag"] == REAL_TAG,
            "unsupported prior.pt checkpoint",
        )
        self.net = build_rank_net().eval()
        self.group_head = build_group_head().eval()
        self.relevance = build_positive_head().eval()
        for mod, key in ((self.net, "backbone"), (self.group_head, "head"), (self.relevance, "positive")):
            mod.load_state_dict(prior_rec[key], strict=True)
            require(_all_finite(mod), f"nonfinite prior.pt parameters in {key}")
        self.kind = str(prior_rec["kind"])
        self.strength = float(prior_rec["strength"])
        require(self.kind in ("positive", "protected", "sparse") and 0.0 < self.strength <= 3.0, "invalid calibration")

        self.weight = self.prior_sha
        self.model_version = f"single-pool-prior-{self.prior_sha[:12]}"

    @staticmethod
    def feature_schema_hash(*, ref_stat_k: int, pool_mode: str) -> str:
        return hash_items(
            (
                PRIOR_SCHEMA,
                PAIR_VERSION,
                REAL_TAG,
                list(REGULAR),
                list(DIRECT),
                list(_REAL_BASE),
                int(ref_stat_k),
                str(pool_mode),
            )
        )

    @staticmethod
    def _build_single_pool(
        evidence_map: Mapping[str, Any],
        query: str,
        q_vec: Any,
        now: datetime,
        *,
        pool_mode: str,
        unified_cfg: UnifiedRecallConfig | None = None,
        cutoff_turn: int | None = None,
        v4_event_index: Any = None,
    ) -> tuple[Any, Any]:
        if pool_mode == "unified5":
            snap, eff_q, now_str, _ = v12_bridge._get_or_build_unified_v12_snapshot(
                evidence_map, now=now, q_vec=q_vec, cutoff_turn=cutoff_turn
            )
            eff_cfg = unified_cfg if unified_cfg is not None else UnifiedRecallConfig.for_pool(
                adaptive_pool_size(len(evidence_map))
            )
            mp = snap.mp_index.retrieve(
                query,
                eff_q,
                now_str,
                cfg=eff_cfg,
                cutoff_turn=cutoff_turn,
                v4_event_index=v4_event_index,
            )
            return snap, mp

        # Arm B: single RC2 pool (no legacy 3.4.1 old_pool build)
        with steno_35_mode_override(_RC2_CLEAN_OVERRIDE):
            snap_new, eff_q_new, now_str_new, _ = v12_bridge._get_or_build_v12_snapshot(
                evidence_map, now=now, q_vec=q_vec, cutoff_turn=cutoff_turn
            )
            cap = adaptive_pool_size(len(evidence_map))
            mp_new = snap_new.mp_index.retrieve(
                query,
                eff_q_new,
                now_str_new,
                cfg=MultiPathConfig.for_pool(cap),
                intent_hints=(),
                mv_seg_boost=False,
            )
            return snap_new, mp_new

    def score_evidence_map(
        self,
        *,
        evidence_map: Mapping[str, Any],
        query: str,
        q_vec: Any,
        now: datetime | None = None,
        pool: tuple[Any, Any] | None = None,
        pool_mode: str = "auto",
        unified_cfg: UnifiedRecallConfig | None = None,
        cutoff_turn: int | None = None,
        v4_event_index: Any = None,
        ref_stat_k: int | None = None,
        top_k: int = CLIENT_K,
        correction_protect: bool = True,
        trace: dict[str, Any] | None = None,
        preserve_last_id: str | None = None,
    ) -> dict[str, float]:
        torch, _nn = _import_torch()
        t0 = perf_counter()
        resolved_mode = (
            ("unified5" if is_unified_index_enabled() else "rc2")
            if pool_mode == "auto"
            else str(pool_mode).strip().lower()
        )
        eff_ref_k = self.ref_stat_k if ref_stat_k is None else max(0, int(ref_stat_k))
        model_ref_k = eff_ref_k if eff_ref_k > 0 else None
        arm_label = ("C" if eff_ref_k > 0 else "C0") if resolved_mode == "unified5" else ("B1" if eff_ref_k > 0 else "B0")
        requested_model = f"single-pool-prior-{resolved_mode}"
        schema_hash = self.feature_schema_hash(ref_stat_k=eff_ref_k, pool_mode=resolved_mode)
        executed_model = f"{requested_model}-{self.prior_sha[:12]}"

        try:
            require(resolved_mode in ("rc2", "unified5"), f"unsupported pool_mode: {resolved_mode}")
            require(correction_protect and 0 < top_k <= 120, "invalid correction")
            if not evidence_map or not isinstance(query, str) or not query.strip():
                if trace is not None:
                    trace.update(
                        requested_model=requested_model,
                        executed_model=executed_model,
                        fallback_reason=None,
                        feature_schema_hash=schema_hash,
                        pool_hash="",
                        ref_stat_k=eff_ref_k,
                        pool_mode=resolved_mode,
                        model=executed_model,
                        weight_sha=self.prior_sha,
                        pool_ids=[],
                        raw=[],
                        emitted_count=0,
                        inference_ms=(perf_counter() - t0) * 1000.0,
                    )
                return {}

            eff_now = now if isinstance(now, datetime) else datetime.now(timezone.utc)
            if pool is None:
                pool = self._build_single_pool(
                    evidence_map,
                    query,
                    q_vec,
                    eff_now,
                    pool_mode=resolved_mode,
                    unified_cfg=unified_cfg,
                    cutoff_turn=cutoff_turn,
                    v4_event_index=v4_event_index,
                )

            snapshot, mp = pool
            pool_hash = _verify_single_pool_and_hash(
                pool, eff_now, evidence_map, q_vec, cutoff_turn=cutoff_turn
            )
            if not mp.candidates:
                if trace is not None:
                    trace.update(
                        requested_model=requested_model,
                        executed_model=executed_model,
                        fallback_reason=None,
                        feature_schema_hash=schema_hash,
                        pool_hash=pool_hash,
                        ref_stat_k=eff_ref_k,
                        pool_mode=resolved_mode,
                        model=executed_model,
                        weight_sha=self.prior_sha,
                        pool_ids=[],
                        raw=[],
                        emitted_count=0,
                        inference_ms=(perf_counter() - t0) * 1000.0,
                    )
                return {}

            with torch.inference_mode():
                # Strip RC2/new-track projection only for RC2 pool if present; Unified pool already has clean canonical features
                mp_for_rf = mp
                if resolved_mode == "rc2":
                    legacy_proj, _ = project_rc2_result(mp)
                    extra_pool, _ = split_rc1_result(legacy_proj)
                    mp_for_rf = strip_new(extra_pool)

                rows = rf.build_reranker_candidates(mp_for_rf, None, mp_for_rf.elig_global_indices)
                keys = [snapshot.tid_to_cid[int(c["tid"])] for c in rows]
                require(
                    len(set(keys)) == len(keys) == len(mp.candidates) <= 240
                    and all(k in evidence_map for k in keys),
                    "wrong single pool",
                )
                joint, _ = rf.extract_joint_pool_features(
                    query,
                    rows,
                    mp_for_rf.visible_idfs,
                    len(mp_for_rf.elig_global_indices),
                    feature_names=rf.FEATURE_NAMES_V3_FULL,
                    ref_stat_k=eff_ref_k,
                )
                vecs = np.asarray(snapshot.mp_index.turn_vecs) if snapshot.has_dense_vecs else None
                pool_obj = Pool(rows, keys, vecs, joint)
                shared_cache = QueryFeatureCache(query)
                base_t, feat_t = capture(
                    self.net,
                    self.group_head,
                    pool_obj,
                    evidence_map,
                    query,
                    q_vec,
                    eff_now,
                    cache=shared_cache,
                    ref_stat_k=model_ref_k,
                )
                require(feat_t is not None, "no dense path for single-pool prior")

                # Explicit mathematical anchor: b_i^{prior} == background_scores(relevance, strength, kind, f, base)
                b_prior_t = background_scores(self.relevance, self.strength, self.kind, feat_t, base_t)
                raw = b_prior_t[0].numpy().astype(np.float64)
                require(bool(np.isfinite(raw).all()) and float(np.max(np.abs(raw))) < 80.0, "invalid prior score")

                # Opt-in 3.5.4 Switch S1: Pre-cliff continuous fusion of Unified5 native fusion_score + raw prior
                precliff_on = (
                    resolved_mode == "unified5"
                    and os.getenv("STENO_354_PRECLIFF_FUSION", "0").strip().lower() in {"1", "true", "yes", "on"}
                )
                precliff_no_cliff = False
                if precliff_on and len(raw) >= 2:
                    raw_w = os.getenv("STENO_354_PRECLIFF_U5_WEIGHT", "0.55").strip()
                    try:
                        u5_w = max(0.0, min(1.0, float(raw_w)))
                    except ValueError:
                        u5_w = 0.55
                    u5_by_tid = {
                        int(c.turn_id): float(c.features.get("fusion_score", 0.0))
                        for c in mp.candidates
                    }
                    u5_arr = np.asarray(
                        [u5_by_tid.get(int(c["tid"]), 0.0) for c in pool_obj.candidates],
                        dtype=np.float64,
                    )
                    mu_p = float(np.mean(raw))
                    sd_p = float(np.std(raw))
                    sd_u = float(np.std(u5_arr))
                    if sd_p > 1e-9 and sd_u > 1e-9:
                        z_p = np.clip((raw - mu_p) / sd_p, -4.5, 4.5)
                        z_u = np.clip((u5_arr - float(np.mean(u5_arr))) / sd_u, -4.5, 4.5)
                        raw = np.clip(mu_p + sd_p * ((1.0 - u5_w) * z_p + u5_w * z_u), -79.0, 79.0)
                    elif sd_u > 1e-9:
                        raw = np.clip((u5_arr - float(np.mean(u5_arr))) / sd_u, -4.5, 4.5)
                    precliff_no_cliff = (
                        os.getenv("STENO_354_PRECLIFF_NO_CLIFF", "0").strip().lower() in {"1", "true", "yes", "on"}
                    )

                sem_rsa_meta: dict[str, Any] | None = None
                if sem_rsa_rerank_enabled():
                    raw, sem_rsa_meta = apply_sem_rsa_rerank(
                        raw,
                        pool_obj.ids,
                        pool_obj.candidates,
                        pool_obj.vectors,
                        q_vec,
                        evidence_map,
                    )
                    require(bool(np.isfinite(raw).all()) and float(np.max(np.abs(raw))) < 80.0, "invalid sem_rsa score")

                skip_topcut_docqa = False
                if (
                    not precliff_no_cliff
                    and len(raw) >= 2
                    and os.getenv("STENO_354_PRECLIFF_DOCQA_PURE_TOP", "0").strip().lower() in _TRUTHY_ENV
                ):
                    raw_ord_ids = [
                        pool_obj.ids[i]
                        for i in sorted(
                            range(len(pool_obj.ids)),
                            key=lambda i: (-float(raw[i]), int(pool_obj.candidates[i]["tid"])),
                        )
                    ]
                    skip_topcut_docqa = is_evidence_pool_assistant_heavy_doc_qa(evidence_map, raw_ord_ids)

                if precliff_no_cliff or skip_topcut_docqa:
                    order_pc = sorted(
                        range(len(pool_obj.ids)),
                        key=lambda i: (-float(raw[i]), int(pool_obj.candidates[i]["tid"])),
                    )[:120]
                    scores = {pool_obj.ids[i]: float(raw[i]) for i in order_pc}
                else:
                    scores = top_cut(pool_obj, raw, top_k, query=query)
                require(set(scores) <= set(pool_obj.ids) and len(scores) == min(len(pool_obj.ids), 120), "scope")

                if preserve_last_id is not None:
                    scores = protect_latest_authorized_in_handoff(
                        scores,
                        pool_ids=pool_obj.ids,
                        raw_scores=raw,
                        authorized_last_id=preserve_last_id,
                        head_k=top_k,
                    )

                if trace is not None:
                    trace.update(
                        requested_model=requested_model,
                        executed_model=executed_model,
                        fallback_reason=None,
                        feature_schema_hash=schema_hash,
                        pool_hash=pool_hash,
                        ref_stat_k=eff_ref_k,
                        pool_mode=resolved_mode,
                        model=executed_model,
                        weight_sha=self.prior_sha,
                        mode=f"SINGLE_POOL_PRIOR_{resolved_mode.upper()}",
                        arm=arm_label,
                        pool_ids=list(pool_obj.ids),
                        raw=raw.tolist(),
                        base_raw=base_t[0].numpy().tolist(),
                        dense=True,
                        emitted_count=len(scores),
                        rank_sha=hash_items((pool_hash, raw.tolist())),
                        inference_ms=(perf_counter() - t0) * 1000.0,
                    )
                    if sem_rsa_meta is not None:
                        trace["sem_rsa"] = sem_rsa_meta
                trace_scores(pool_obj.ids, scores)
                return scores
        except Exception as exc:
            if trace is not None:
                trace.update(
                    requested_model=requested_model,
                    executed_model=None,
                    fallback_reason=f"fail_closed:{type(exc).__name__}:{exc}",
                    feature_schema_hash=schema_hash,
                    pool_hash="",
                    ref_stat_k=eff_ref_k,
                    pool_mode=resolved_mode,
                    inference_ms=(perf_counter() - t0) * 1000.0,
                )
            raise


def get_default_single_pool_prior_scorer(
    weights_dir: str | Path | None = None,
    *,
    ref_stat_k: int | None = None,
) -> SinglePoolPriorScorer:
    """Return a process-wide cached `SinglePoolPriorScorer` for bundled `prior.pt`."""
    resolved = resolve_weights_dir(weights_dir).resolve()
    eff_k = get_single_pool_ref_k() if ref_stat_k is None else max(0, int(ref_stat_k))
    key = (resolved, eff_k)
    with _SINGLE_POOL_CACHE_LOCK:
        scorer = _SINGLE_POOL_SCORER_CACHE.get(key)
        if scorer is None:
            scorer = SinglePoolPriorScorer(resolved, ref_stat_k=eff_k)
            _SINGLE_POOL_SCORER_CACHE[key] = scorer
        return scorer


def reset_single_pool_prior_scorer_cache() -> None:
    """Clear the cached `SinglePoolPriorScorer` instances (useful for tests)."""
    with _SINGLE_POOL_CACHE_LOCK:
        _SINGLE_POOL_SCORER_CACHE.clear()
