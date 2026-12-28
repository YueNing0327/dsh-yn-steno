"""Steno 3.5.0 P0-B1 Native Production Unit Tests (T1-T8).

Verifies:
  - T0: Default env switches (`STENO_35_P0B1_ENABLED=0`, `STENO_35_FRONTIER_ENABLED=0`,
        `STENO_35_FIX4_LEX_GRAPH=0`, `STENO_35_R4_GUARD=0`) default to exact v3.4.1 parity.
  - T1: Track 1B Bilingual FacetRescue (ZH + EN) rescues dispersed multi-clause evidence.
  - T2: Track 4 Temporal-Forward rescues terse later B2 state-update & visible follow-up
        while strictly enforcing L0 visibility (0 leakage on revoked / future turns).
  - T3: Opt-in Arm 4a R4 Zero-Drift Guardrail (`STENO_35_R4_GUARD=0` default OFF vs `1` ON:
        `< 1e-9` shift across all 15 pool-normalized features `@120 -> @240` + `heavy_mask`
        admitting `>= 80` including top-6 novel specialized-track hits).
  - T4: `STENO_35_P0B1_ENABLED=0` exact v3.4.1 parity rollback (exact schema, scores, pool,
        and snapshot-cache isolation across `0 -> 1 -> 0` toggles).
  - T5: `EntityPassageGraph2HopClean` `max_df <= 250` cap at large N (`N > 1,000`) when P0-B1
        is enabled, with exact rollback when disabled.
  - T6: `LocalHFAsEmbedding` CPU `bfloat16` dtype selection (`STENO_EMBED_CPU_BF16=1|0` +
        safe fallback to `torch.float32` when unsupported).
  - T7: Arm 1 adaptive pool sizing (`@120/@180/@240`), crowded-only soft cap (`top1_share > 0.50`),
        Pass-2 backfill, and dual-trigger `SessionBroad`.
  - T8: `rc1_postpack.py` NumPy `refill_vectors` safety + R4 top-120 emit cap.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from reme.components.as_embedding.local_hf_as_embedding import (
    _is_cpu_bf16_supported,
    _select_inference_dtype,
)
from reme.twinwake.nextgen_v12 import (
    _recall_tracks as rt_mod,
    _reranker_features as rf_mod,
)
from reme.twinwake.nextgen_v12.multipath_recall import (
    MultiPathConfig,
    MultiPathRecallIndex,
    adaptive_pool_size,
    is_fix4_lex_graph_enabled,
    is_frontier_enabled,
    is_p0b1_enabled,
    is_r4_guard_enabled,
)
from reme.twinwake.steno_v3.debiased_reranker import DEFAULT_R4_PROD_PATH, DebiasedV12Scorer


def _iso(base: datetime, hours: float) -> str:
    return (base + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


# ---------------------------------------------------------------------------
# T0: Default env switches keep exact v3.4.1 baseline parity
# ---------------------------------------------------------------------------
def test_t0_default_env_switches_are_safe_v341_parity() -> None:
    assert is_frontier_enabled({}) is False
    assert is_p0b1_enabled({}) is False
    assert is_fix4_lex_graph_enabled({}) is False
    assert is_r4_guard_enabled({}) is False
    # Explicit P0B1=1 leaves frontier & fix4 OFF
    assert is_p0b1_enabled({"STENO_35_P0B1_ENABLED": "1"}) is True
    assert is_frontier_enabled({"STENO_35_P0B1_ENABLED": "1"}) is False
    assert is_fix4_lex_graph_enabled({"STENO_35_P0B1_ENABLED": "1"}) is False
    # Frontier=1 auto-enables P0B1 + Fix4 unless Fix4 explicitly overridden to 0
    assert is_frontier_enabled({"STENO_35_FRONTIER_ENABLED": "1"}) is True
    assert is_p0b1_enabled({"STENO_35_FRONTIER_ENABLED": "1"}) is True
    assert is_fix4_lex_graph_enabled({"STENO_35_FRONTIER_ENABLED": "1"}) is True
    assert is_fix4_lex_graph_enabled({"STENO_35_FRONTIER_ENABLED": "1", "STENO_35_FIX4_LEX_GRAPH": "0"}) is False


# ---------------------------------------------------------------------------
# T1: FacetRescue (ZH + EN) rescues dispersed multi-clause evidence
# ---------------------------------------------------------------------------
def test_t1_facet_rescue_zh_and_en() -> None:
    base = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
    now_str = _iso(base, 24 * 60)
    rng = np.random.default_rng(42)
    dim = 32

    v_facet1 = _unit(rng.normal(size=dim))
    v_facet2 = _unit(rng.normal(size=dim))
    v_facet2 = _unit(v_facet2 - np.dot(v_facet2, v_facet1) * v_facet1)
    q_vec = _unit(0.98 * v_facet1 - 0.15 * v_facet2)

    turns = []
    vecs = []

    for i in range(1, 201):
        turns.append({
            "id": i,
            "authorized": True,
            "session": f"s_other_{i % 25}",
            "spoken_at": _iso(base, i),
            "known_at": _iso(base, i),
            "date": _iso(base, i)[:10],
            "time": _iso(base, i),
            "user": f"日常散步做饭阅读与周末天气随记第 {i} 条",
            "assistant": f"普通生活记录 {i}。",
        })
        vecs.append(_unit(rng.normal(size=dim)))

    for i in range(201, 256):
        turns.append({
            "id": i,
            "authorized": True,
            "session": f"s_dist_{i % 15}",
            "spoken_at": _iso(base, 300 + i),
            "known_at": _iso(base, 300 + i),
            "date": _iso(base, 300 + i)[:10],
            "time": _iso(base, 300 + i),
            "user": (
                f"外接 4K 显示器色域面板参数型号评测 {i}；"
                f"Tokyo boutique hotels breakfast location review {i}"
            ),
            "assistant": f"关于 4K 显示器色域面板型号与 Tokyo boutique hotels 评测第 {i} 条。",
        })
        vecs.append(_unit(0.92 * v_facet1 + rng.normal(scale=0.07, size=dim)))

    for j in range(1, 19):
        turns.append({
            "id": 260 + j,
            "authorized": True,
            "session": f"s_bg_{j}",
            "spoken_at": _iso(base, 600 + j),
            "known_at": _iso(base, 600 + j),
            "date": _iso(base, 600 + j)[:10],
            "time": _iso(base, 600 + j),
            "user": f"偶尔听说过工学椅和 Kyoto ryokans 的概念 {j}，也看过一些 Kyoto ryokans 照片。",
            "assistant": f"简单了解 {j}。",
        })
        vecs.append(_unit(-0.15 * v_facet1 + 0.50 * v_facet2 + 0.30 * rng.normal(size=dim)))

    turns.append({
        "id": 301,
        "authorized": True,
        "session": "s_zh_mon",
        "spoken_at": _iso(base, 700),
        "known_at": _iso(base, 700),
        "date": _iso(base, 700)[:10],
        "time": _iso(base, 700),
        "user": "我新买了戴尔 U2723QE 外接 4K 显示器，色域面板型号非常满意。",
        "assistant": "好的，记录了戴尔 U2723QE 显示器。",
    })
    vecs.append(_unit(0.97 * v_facet1 + 0.05 * rng.normal(size=dim)))

    turns.append({
        "id": 302,
        "authorized": True,
        "session": "s_zh_chair",
        "spoken_at": _iso(base, 720),
        "known_at": _iso(base, 720),
        "date": _iso(base, 720)[:10],
        "time": _iso(base, 720),
        "user": "书房添置了一把赫曼米勒 Aeron 工学椅，这款工学椅坐感很棒。",
        "assistant": "已记下赫曼米勒 Aeron 工学椅。",
    })
    vecs.append(_unit(0.95 * v_facet2 + 0.05 * rng.normal(size=dim)))

    turns.append({
        "id": 303,
        "authorized": True,
        "session": "s_en_kyoto",
        "spoken_at": _iso(base, 740),
        "known_at": _iso(base, 740),
        "date": _iso(base, 740)[:10],
        "time": _iso(base, 740),
        "user": "We booked Hiiragiya Kyoto ryokans for autumn foliage, our favorite Kyoto ryokans stay.",
        "assistant": "Noted your Kyoto ryokans booking at Hiiragiya.",
    })
    vecs.append(_unit(0.95 * v_facet2 + 0.05 * rng.normal(size=dim)))

    mat = np.vstack(vecs).astype(np.float64)
    q_zh = "我之前买的那台外接4K显示器色域面板和工学椅分别是什么型号？"
    q_en = "Compare what I said about Tokyo boutique hotels breakfast location and Kyoto ryokans"
    cfg40 = MultiPathConfig.for_pool(40)

    idx = MultiPathRecallIndex(turns, mat)
    with patch.dict(os.environ, {"STENO_35_P0B1_ENABLED": "0", "STENO_35_FRONTIER_ENABLED": "0"}):
        res_zh_off = idx.retrieve(q_zh, q_vec, now_str, cfg=cfg40)
        res_en_off = idx.retrieve(q_en, q_vec, now_str, cfg=cfg40)
    assert 302 not in res_zh_off.turn_ids
    assert 303 not in res_en_off.turn_ids

    with patch.dict(os.environ, {"STENO_35_P0B1_ENABLED": "1", "STENO_35_FRONTIER_ENABLED": "0"}):
        res_zh_on = idx.retrieve(q_zh, q_vec, now_str, cfg=cfg40)
        res_en_on = idx.retrieve(q_en, q_vec, now_str, cfg=cfg40)
    assert 302 in res_zh_on.turn_ids
    assert 303 in res_en_on.turn_ids
    assert res_zh_on.track_diagnostics["facet_rescue"]["facets_count"] >= 2
    assert res_en_on.track_diagnostics["facet_rescue"]["facets_count"] >= 2


# ---------------------------------------------------------------------------
# T2: Track 4 Temporal-Forward + Strict L0 Visibility Zero-Leakage
# ---------------------------------------------------------------------------
def test_t2_track4_temporal_forward_and_l0_zero_leakage() -> None:
    base = datetime(2026, 2, 1, 10, 0, tzinfo=timezone.utc)
    now_str = _iso(base, 24 * 30)
    rng = np.random.default_rng(123)
    dim = 32

    v_anchor = _unit(rng.normal(size=dim))
    v_orth = _unit(rng.normal(size=dim))
    v_orth = _unit(v_orth - np.dot(v_orth, v_anchor) * v_anchor)

    turns = []
    vecs = []

    for i in range(1, 201):
        turns.append({
            "id": i,
            "authorized": True,
            "session": f"sess_{i % 30}",
            "spoken_at": _iso(base, i * 2),
            "known_at": _iso(base, i * 2),
            "date": _iso(base, i * 2)[:10],
            "time": _iso(base, i * 2),
            "user": f"每周二上午十点评审会议室安排与例行汇报记录 {i}",
            "assistant": f"收到第 {i} 条常规汇报。",
        })
        vecs.append(_unit(0.75 * v_anchor + 0.35 * rng.normal(size=dim)))

    for i in range(201, 261):
        turns.append({
            "id": i,
            "authorized": True,
            "session": f"sess_atlas_{i % 20}",
            "spoken_at": _iso(base, 450 + i),
            "known_at": _iso(base, 450 + i),
            "date": _iso(base, 450 + i)[:10],
            "time": _iso(base, 450 + i),
            "user": f"AtlasV9 常规代码编译日志检查 {i}",
            "assistant": f"AtlasV9 构建正常 {i}。",
        })
        vecs.append(_unit(0.10 * v_anchor + 0.80 * rng.normal(size=dim)))

    # Initial anchor (Day 5)
    turns.append({
        "id": 300,
        "authorized": True,
        "session": "S_proj",
        "spoken_at": _iso(base, 24 * 5),
        "known_at": _iso(base, 24 * 5),
        "date": _iso(base, 24 * 5)[:10],
        "time": _iso(base, 24 * 5),
        "user": "关于 AtlasV9 迁移项目，我们定在每周二上午十点进行核心架构评审。",
        "assistant": "好的，已记录 AtlasV9 迁移项目每周二上午十点进行核心架构评审。",
    })
    vecs.append(_unit(0.99 * v_anchor + 0.02 * rng.normal(size=dim)))

    # Terse later state-update (Day 25, different session, orthogonal vec)
    turns.append({
        "id": 301,
        "authorized": True,
        "session": "S_update",
        "spoken_at": _iso(base, 24 * 25),
        "known_at": _iso(base, 24 * 25),
        "date": _iso(base, 24 * 25)[:10],
        "time": _iso(base, 24 * 25),
        "user": "AtlasV9 后来改成周四下午了。",
        "assistant": "明白，已经更新为周四下午。",
    })
    vecs.append(_unit(-0.10 * v_anchor + 0.95 * v_orth))

    # REVOKED turn right after 300 in SAME session (MUST NEVER LEAK!)
    turns.append({
        "id": 302,
        "authorized": False,
        "session": "S_proj",
        "spoken_at": _iso(base, 24 * 5 + 1),
        "known_at": _iso(base, 24 * 5 + 1),
        "date": _iso(base, 24 * 5 + 1)[:10],
        "time": _iso(base, 24 * 5 + 1),
        "user": "AtlasV9 秘密取消了，不要外传。",
        "assistant": "收到。",
    })
    vecs.append(_unit(0.99 * v_anchor))

    # FUTURE turn (Day 35 > Day 30 now_str, MUST NEVER LEAK!)
    turns.append({
        "id": 303,
        "authorized": True,
        "session": "S_future",
        "spoken_at": _iso(base, 24 * 35),
        "known_at": _iso(base, 24 * 35),
        "date": _iso(base, 24 * 35)[:10],
        "time": _iso(base, 24 * 35),
        "user": "AtlasV9 未来决定全部作废并改成下月。",
        "assistant": "好的。",
    })
    vecs.append(_unit(0.99 * v_anchor))

    # Visible same-session immediate follow-up
    turns.append({
        "id": 304,
        "authorized": True,
        "session": "S_proj",
        "spoken_at": _iso(base, 24 * 5 + 2),
        "known_at": _iso(base, 24 * 5 + 2),
        "date": _iso(base, 24 * 5 + 2)[:10],
        "time": _iso(base, 24 * 5 + 2),
        "user": "补充一下，算了先不通知外包团队。",
        "assistant": "明白。",
    })
    vecs.append(_unit(-0.20 * v_anchor + 0.92 * v_orth))

    mat = np.vstack(vecs).astype(np.float64)
    q = "迁移项目的核心架构评审安排在什么时间？"
    cfg60 = MultiPathConfig.for_pool(60)
    idx = MultiPathRecallIndex(turns, mat)

    with patch.dict(os.environ, {"STENO_35_P0B1_ENABLED": "0", "STENO_35_FRONTIER_ENABLED": "0"}):
        res_off = idx.retrieve(q, v_anchor, now_str, cfg=cfg60)
    assert 300 in res_off.turn_ids
    assert 301 not in res_off.turn_ids

    with patch.dict(os.environ, {"STENO_35_P0B1_ENABLED": "1", "STENO_35_FRONTIER_ENABLED": "0"}):
        res_on = idx.retrieve(q, v_anchor, now_str, cfg=cfg60)
    assert 300 in res_on.turn_ids
    assert 301 in res_on.turn_ids
    assert 304 in res_on.turn_ids
    assert 302 not in res_on.turn_ids, "SECURITY VIOLATION: revoked turn leaked!"
    assert 303 not in res_on.turn_ids, "SECURITY VIOLATION: future turn leaked!"


# ---------------------------------------------------------------------------
# T3: Arm 4a R4 Zero-Drift Guardrail Opt-In (`STENO_35_R4_GUARD=0|1`)
# ---------------------------------------------------------------------------
def test_t3_r4_guardrail_opt_in_zero_drift() -> None:
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("STENO_35_R4_GUARD", None)
        assert is_r4_guard_enabled() is False

    rng = np.random.default_rng(2026)
    n_base, n_wide = 120, 240
    cands_240 = []
    for i in range(n_wide):
        if i < n_base:
            d_sc = float(0.85 - 0.0025 * i + rng.normal(0.0, 0.01))
            b_sc = float(max(0.0, 8.0 - 0.06 * i + rng.normal(0.0, 0.4))) if i % 2 == 0 else 0.0
            es = "base_core"
        else:
            d_sc = float(0.30 - 0.003 * (i - n_base)) if i != 180 else -0.99
            b_sc = 25.0 if i == 150 else float(max(0.0, 1.5 - 0.01 * (i - n_base)))
            es = "facet_rescue" if i < 160 else ("temporal_fwd" if i < 200 else "base_backfill")
        cands_240.append({
            "tid": i + 1,
            "turn_idx": i,
            "session": f"s_{i % 25}",
            "sources": ("dense", "bm25f") if b_sc > 0 else ("dense",),
            "entry_source": es,
            "dense_score": d_sc,
            "dense_rank": i + 1,
            "bm25f_score": b_sc,
            "bm25f_rank": (i + 1) if b_sc > 0 else 1000,
            "in_dense": True,
            "in_bm25f": b_sc > 0,
            "graph_2hop_act": 0.0,
            "bridge_entity_count": 0.0,
            "temporal_kernel_score": 0.0,
            "session_agg_score": 0.2,
            "channel_hit_count": 2.0 if b_sc > 0 else 1.0,
            "entity_temporal_span": 0.0,
            "is_entity_latest_mention": 0.0,
            "seed_to_cand_time_contrast": 0.0,
            "user": f"项目预算审查 alpha beta token_{i % 10}",
            "assistant": f"这是回复内容 {i}，包含一些常规说明。",
            "rel_pos": i / float(n_wide),
        })

    cands_120 = cands_240[:n_base]
    query = "项目预算审查 alpha beta"
    idfs = {"项目": 2.1, "预算": 3.4, "审查": 3.0, "alpha": 4.2, "beta": 3.8}

    with patch.dict(os.environ, {"STENO_35_R4_GUARD": "0"}):
        f120_off, _ = rf_mod.extract_joint_pool_features(query, cands_120, idfs, 1000)
        f240_off, _ = rf_mod.extract_joint_pool_features(query, cands_240, idfs, 1000)
    assert float(np.max(np.abs(f120_off[:, 0] - f240_off[:120, 0]))) > 0.1

    with patch.dict(os.environ, {"STENO_35_R4_GUARD": "1"}):
        assert is_r4_guard_enabled() is True
        f120_on, _ = rf_mod.extract_joint_pool_features(query, cands_120, idfs, 1000)
        f240_on, _ = rf_mod.extract_joint_pool_features(query, cands_240, idfs, 1000)
        ps_240 = rf_mod._compute_channel_pool_stats(cands_240, 1000, 48)

    for col_idx in (0, 1, 2, 6, 7, 8, 16, 17, 18, 20, 29, 42, 43, 44, 45):
        diff = float(np.max(np.abs(f120_on[:, col_idx] - f240_on[:120, col_idx])))
        assert diff < 1e-9, f"Drift violation on col {col_idx}: {diff}"

    hm = ps_240["heavy_mask"]
    assert hm is not None and len(hm) >= 80
    assert len([i for i in hm if cands_240[i]["entry_source"] == "facet_rescue"]) >= 6
    assert len([i for i in hm if cands_240[i]["entry_source"] == "temporal_fwd"]) >= 6


# ---------------------------------------------------------------------------
# T4: STENO_35_P0B1_ENABLED=0 Exact v3.4.1 Parity Rollback
# ---------------------------------------------------------------------------
def test_t4_p0b1_disabled_exact_341_rollback() -> None:
    base = datetime(2026, 3, 1, 8, 0, tzinfo=timezone.utc)
    now_str = _iso(base, 24 * 60)
    rng = np.random.default_rng(777)
    dim = 32

    turns = []
    vecs = []
    for i in range(1, 361):
        turns.append({
            "id": i,
            "tid": i,
            "authorized": True,
            "session": f"sess_{i % 12}",
            "timestamp": _iso(base, i * 2),
            "spoken_at": _iso(base, i * 2),
            "known_at": _iso(base, i * 2),
            "date": _iso(base, i * 2)[:10],
            "time": _iso(base, i * 2),
            "user": f"第 {i} 条记录：关于项目预算、东京酒店和笔记本型号的讨论 alpha_{i % 7}",
            "assistant": f"这是回复 {i}，确认了预算与酒店行程 alpha_{i % 7}。",
        })
        vecs.append(_unit(rng.normal(size=dim)))
    mat = np.vstack(vecs).astype(np.float64)
    q = "东京酒店和笔记本型号的预算分别是多少？"
    qv = _unit(rng.normal(size=dim))

    scorer = DebiasedV12Scorer(DEFAULT_R4_PROD_PATH)

    with patch.dict(
        os.environ,
        {"STENO_35_P0B1_ENABLED": "0", "STENO_35_FRONTIER_ENABLED": "0", "STENO_35_R4_GUARD": "0"},
    ):
        assert is_p0b1_enabled() is False
        b_off1 = scorer.build_domain_index(turns, mat)
        mp_off1 = b_off1.mp_index.retrieve(q, qv, now_str)
        r4_off1 = scorer.score_query(mp_index=b_off1, query=q, q_vec=qv, now_str=now_str, top_k=18)

    assert mp_off1.pool_size == 120
    assert set(mp_off1.track_counts.keys()) == {"base_core", "2hop", "temporal", "session_broad", "base_backfill"}
    assert "facet_rescue" not in mp_off1.track_diagnostics
    assert "temporal_fwd" not in mp_off1.track_diagnostics
    assert "facet_match_score" not in mp_off1.candidates[0].features
    assert "ctx5_cos" not in mp_off1.candidates[0].features

    with patch.dict(
        os.environ,
        {"STENO_35_P0B1_ENABLED": "1", "STENO_35_FRONTIER_ENABLED": "0", "STENO_35_R4_GUARD": "0"},
    ):
        assert is_p0b1_enabled() is True
        mp_on = b_off1.mp_index.retrieve(q, qv, now_str)
        assert mp_on.pool_size == 180
        assert "facet_rescue" in mp_on.track_diagnostics
        assert "temporal_fwd" in mp_on.track_diagnostics
        assert "dense_rank" in mp_on.candidates[0].features
        assert "bm25f_rank" in mp_on.candidates[0].features
        assert "facet_match_score" in mp_on.candidates[0].features
        assert "temporal_fwd_score" in mp_on.candidates[0].features

    with patch.dict(
        os.environ,
        {"STENO_35_P0B1_ENABLED": "0", "STENO_35_FRONTIER_ENABLED": "0", "STENO_35_R4_GUARD": "0"},
    ):
        mp_off2 = b_off1.mp_index.retrieve(q, qv, now_str)
        r4_off2 = scorer.score_query(mp_index=b_off1, query=q, q_vec=qv, now_str=now_str, top_k=18)

    assert mp_off1.turn_ids == mp_off2.turn_ids
    assert dict(mp_off1.track_counts) == dict(mp_off2.track_counts)
    for c1, c2 in zip(mp_off1.candidates, mp_off2.candidates):
        assert c1.turn_id == c2.turn_id
        assert c1.sources == c2.sources
        assert c1.entry_source == c2.entry_source
        assert dict(c1.features) == dict(c2.features)
    assert r4_off1 == r4_off2


# ---------------------------------------------------------------------------
# T5: EntityPassageGraph2HopClean max_df <= 250 Cap at Large N
# ---------------------------------------------------------------------------
def test_t5_graph_2hop_max_df_cap_at_large_n() -> None:
    n = 5000
    turns = []
    sessions = []
    for i in range(n):
        if i < 300:
            user = f"MegaHubEntity common log {i}"
        elif i < 500:
            user = f"CoreProjectAlpha milestone {i}"
        else:
            user = f"Routine item {i}"
        turns.append({
            "id": i + 1,
            "user": user,
            "assistant": "ok",
            "spoken_at": "2026-11-01T10:00:00Z",
            "known_at": "2026-11-01T10:00:00Z",
            "date": "2026-11-01",
            "session": f"sess_{i % 250}",
            "authorized": True,
        })
        sessions.append(f"sess_{i % 250}")

    with patch.dict(os.environ, {"STENO_35_P0B1_ENABLED": "1", "STENO_35_FRONTIER_ENABLED": "0", "STENO_35_FIX4_LEX_GRAPH": "0"}):
        g_def = rt_mod.EntityPassageGraph2HopClean(turns, sessions)
    assert g_def.max_df == 55 and g_def.max_df <= 250

    with patch.dict(os.environ, {"STENO_35_P0B1_ENABLED": "1", "STENO_35_FRONTIER_ENABLED": "0", "STENO_35_FIX4_LEX_GRAPH": "1"}):
        g_on = rt_mod.EntityPassageGraph2HopClean(turns, sessions)
    assert g_on.max_df == 250
    assert "coreprojectalpha" in g_on.e2p and len(g_on.e2p["coreprojectalpha"]) == 200
    assert "megahubentity" not in g_on.e2p

    with patch.dict(os.environ, {"STENO_35_P0B1_ENABLED": "0", "STENO_35_FRONTIER_ENABLED": "0", "STENO_35_FIX4_LEX_GRAPH": "1"}):
        g_off = rt_mod.EntityPassageGraph2HopClean(turns, sessions)
    assert g_off.max_df == 1250
    assert "megahubentity" in g_off.e2p and len(g_off.e2p["megahubentity"]) == 300


# ---------------------------------------------------------------------------
# T6: LocalHFAsEmbedding CPU bfloat16 Dtype Selection & Safe Fallback
# ---------------------------------------------------------------------------
def test_t6_local_hf_cpu_bf16_dtype_selection() -> None:
    bf16_tok = object()
    fp32_tok = object()

    def _mock_torch(*, cuda_bf16: bool = False, mkldnn_bf16: bool | None = True, cpu_cap: str = "AVX512"):
        ops = SimpleNamespace(
            mkldnn=SimpleNamespace(_is_mkldnn_bf16_supported=(lambda: mkldnn_bf16))
            if mkldnn_bf16 is not None
            else SimpleNamespace()
        )
        backends = SimpleNamespace(cpu=SimpleNamespace(get_cpu_capability=lambda: cpu_cap))
        cuda = SimpleNamespace(is_bf16_supported=lambda: cuda_bf16)
        return SimpleNamespace(bfloat16=bf16_tok, float32=fp32_tok, ops=ops, backends=backends, cuda=cuda)

    t_bf16 = _mock_torch(mkldnn_bf16=True)
    assert _is_cpu_bf16_supported(t_bf16) is True
    assert _select_inference_dtype(t_bf16, "cpu", env={}) is bf16_tok
    assert _select_inference_dtype(t_bf16, "cpu", env={"STENO_EMBED_CPU_BF16": "1"}) is bf16_tok
    assert _select_inference_dtype(t_bf16, "cpu", env={"STENO_EMBED_CPU_BF16": "0"}) is fp32_tok

    t_no_bf16 = _mock_torch(mkldnn_bf16=False, cpu_cap="AVX2")
    assert _is_cpu_bf16_supported(t_no_bf16) is False
    assert _select_inference_dtype(t_no_bf16, "cpu", env={"STENO_EMBED_CPU_BF16": "1"}) is fp32_tok

    t_avx2 = _mock_torch(mkldnn_bf16=None, cpu_cap="AVX2")
    assert _is_cpu_bf16_supported(t_avx2) is False
    assert _select_inference_dtype(t_avx2, "cpu", env={"STENO_EMBED_CPU_BF16": "1"}) is fp32_tok

    assert _select_inference_dtype(_mock_torch(cuda_bf16=True), "cuda:0", env={"STENO_EMBED_CPU_BF16": "0"}) is bf16_tok
    assert _select_inference_dtype(_mock_torch(cuda_bf16=False), "cuda:0", env={"STENO_EMBED_CPU_BF16": "1"}) is fp32_tok


# ---------------------------------------------------------------------------
# T7: Adaptive Pool Tiers + Crowded-Only Soft Cap + Dual SessionBroad
# ---------------------------------------------------------------------------
def test_t7_adaptive_pool_and_crowded_session_broad() -> None:
    assert adaptive_pool_size(50) == 120
    assert adaptive_pool_size(300) == 120
    assert adaptive_pool_size(301) == 180
    assert adaptive_pool_size(800) == 180
    assert adaptive_pool_size(801) == 240

    base = datetime(2026, 4, 1, 9, 0, tzinfo=timezone.utc)
    now_str = _iso(base, 24 * 30)
    rng = np.random.default_rng(99)
    dim = 16
    v_dom = _unit(rng.normal(size=dim))

    turns = []
    vecs = []
    for i in range(1, 26):
        turns.append({
            "id": i,
            "authorized": True,
            "session": "S_crowd",
            "spoken_at": _iso(base, i),
            "known_at": _iso(base, i),
            "date": _iso(base, i)[:10],
            "time": _iso(base, i),
            "user": f"QuantumProject status check {i}",
            "assistant": f"Checked {i}.",
        })
        vecs.append(_unit(0.96 * v_dom + 0.05 * rng.normal(size=dim)))

    for i in range(26, 61):
        turns.append({
            "id": i,
            "authorized": True,
            "session": f"S_other_{i % 7}",
            "spoken_at": _iso(base, 50 + i),
            "known_at": _iso(base, 50 + i),
            "date": _iso(base, 50 + i)[:10],
            "time": _iso(base, 50 + i),
            "user": f"QuantumProject milestone note {i}",
            "assistant": f"Noted {i}.",
        })
        vecs.append(_unit(0.55 * v_dom + 0.45 * rng.normal(size=dim)))

    mat = np.vstack(vecs).astype(np.float64)
    idx = MultiPathRecallIndex(turns, mat)
    with patch.dict(os.environ, {"STENO_35_P0B1_ENABLED": "1", "STENO_35_FRONTIER_ENABLED": "0"}):
        res_on = idx.retrieve("QuantumProject status", v_dom, now_str, cfg=MultiPathConfig.for_pool(40))
    assert res_on.session_broad_triggered is True
    assert res_on.track_diagnostics["session_broad"]["crowded_monopoly"] == 1
    assert res_on.track_counts["base_backfill"] > 0

    with patch.dict(os.environ, {"STENO_35_P0B1_ENABLED": "0", "STENO_35_FRONTIER_ENABLED": "0"}):
        res_off = idx.retrieve("QuantumProject status", v_dom, now_str, cfg=MultiPathConfig.for_pool(40))
    assert res_off.session_broad_triggered is False


# ---------------------------------------------------------------------------
# T8: rc1_postpack.py NumPy refill_vectors safety + R4 top-120 emit cap
# ---------------------------------------------------------------------------
def test_t8_rc1_postpack_numpy_refill_vectors_and_r4_emit_cap() -> None:
    from reme.twinwake.steno_v3 import PipelineProfile, StenoV3Pipeline

    base = datetime(2026, 5, 1, 9, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(314)
    dim = 16
    v_q = _unit(rng.normal(size=dim)).astype(np.float32)

    records = []
    rvecs = {}
    vec_scores = {}
    for i in range(1, 35):
        ts = _iso(base, i * 24)
        rid = f"t{i}"
        vec = _unit(0.85 * v_q + 0.25 * rng.normal(size=dim)).astype(np.float32) if i in (2, 30) else _unit(rng.normal(size=dim)).astype(np.float32)
        u_txt = (
            "ProjectNebula launch date is June 10"
            if i == 2
            else ("Actually ProjectNebula launch date was rescheduled to July 5." if i == 30 else f"Daily log entry {i}")
        )
        records.append({
            "id": rid,
            "tid": i,
            "turn": i,
            "session": f"s_{i}",
            "timestamp": ts,
            "known_at": ts,
            "user": u_txt,
            "assistant": f"Noted entry {i}.",
        })
        rvecs[rid] = vec
        vec_scores[rid] = float(np.dot(vec, v_q))

    pipe = StenoV3Pipeline(profile=PipelineProfile(max_primary=12))
    with patch.dict(os.environ, {"STENO_34_ENABLED": "1", "STENO_BALANCED_REFILL": "1"}):
        rec = pipe.run(
            query="When is ProjectNebula launch date?",
            raw_records=records,
            now=_iso(base, 40 * 24),
            precomputed_vec_scores=vec_scores,
            refill_vectors=rvecs,
        )
    assert rec.commit_ok and rec.final_tokens <= 4500

    big_turns = []
    big_vecs = []
    for i in range(1, 361):
        ts = _iso(base, i)
        big_turns.append({
            "id": i,
            "tid": i,
            "session": f"s_{i % 15}",
            "timestamp": ts,
            "known_at": ts,
            "user": f"Entry {i} alpha budget discussion",
            "assistant": f"Ack {i}.",
        })
        big_vecs.append(_unit(rng.normal(size=dim)))
    mat = np.vstack(big_vecs).astype(np.float64)
    scorer = DebiasedV12Scorer(DEFAULT_R4_PROD_PATH)
    with patch.dict(os.environ, {"STENO_35_P0B1_ENABLED": "1", "STENO_35_FRONTIER_ENABLED": "0"}):
        b = scorer.build_domain_index(big_turns, mat)
        mp_res = b.mp_index.retrieve("alpha budget", _unit(rng.normal(size=dim)), _iso(base, 500))
        assert mp_res.pool_size == 180
        sc_map = scorer.score_query(mp_index=b, query="alpha budget", q_vec=_unit(rng.normal(size=dim)), now_str=_iso(base, 500), top_k=18)
        assert len(sc_map) == 120
